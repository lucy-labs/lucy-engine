/* === 23. LUCY DEEPSEEK-V4.1-FLASH (DS41, 748B-A16B) SM70 KERNELS ===
/*
 * DeepSeek-V4.1-Flash-1214 (DS41) sm_70 Kernels + PTX Inline Assembly Helpers
 *   - PTX bfe.u32 / lop3.b32 / prmt.b32 hardware bitfield & FP8/FP4/L2D3 unpackers
 *   - Fused mHC Sinkhorn-Knopp (4x4 doubly-stochastic, 20 iters in registers!)
 *   - 384-Expert Top-6 Router (norm + 1.5x scale)
 *   - Clamped SwiGLU (per-layer clamp)
 *   - Custom 3-bit g32 Packed Expert GEMV (10 weights per u32, PTX bfe.u32 accelerated)
 */

__device__ __forceinline__ uint32_t ptx_bfe_u32(uint32_t x, uint32_t bit_pos, uint32_t width) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(bit_pos), "r"(width));
    return out;
}

template <int IMM>
__device__ __forceinline__ uint32_t ptx_lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return out;
}

__device__ __forceinline__ uint32_t ptx_prmt_b32(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}

/* PTX L2D3 6-bit x 4 hardware bitfield unpack (24 bits -> 4 codebook indices 0..63) */
__device__ __forceinline__ void ptx_l2d3_unpack4_6bit(
    uint32_t pack24, uint32_t& i0, uint32_t& i1, uint32_t& i2, uint32_t& i3
) {
    i0 = ptx_bfe_u32(pack24, 0,  6);
    i1 = ptx_bfe_u32(pack24, 6,  6);
    i2 = ptx_bfe_u32(pack24, 12, 6);
    i3 = ptx_bfe_u32(pack24, 18, 6);
}

/* PTX FP8 E4M3 (bias=7) x2 -> __half2 (bias=15) via prmt.b32 + lop3.b32 */
__device__ __forceinline__ __half2 ptx_fp8_e4m3_to_f16x2(uint16_t two_fp8) {
    /* Spread 2 bytes [b1, b0] into upper byte of each 16-bit lane: [b1, 0, b0, 0] */
    uint32_t raw  = ptx_prmt_b32((uint32_t)two_fp8, 0u, 0x1404u);
    uint32_t sign = ptx_lop3_b32<0xC0>(raw, 0x80008000u, 0u);
    uint32_t body = ptx_lop3_b32<0xC0>(raw, 0x7F007F00u, 0u);
    /* Shift exponent+mantissa right by 1 into FP16 positions and add bias diff (8 << 10 = 0x2000) */
    uint32_t f16  = ptx_lop3_b32<0xFC>(sign, (body >> 1), 0u);
    /* Zero-safe bias adjustment per lane */
    uint32_t lo = (body & 0x7F00u) ? ((f16 & 0xFFFFu) + 0x2000u) : (sign & 0x8000u);
    uint32_t hi = (body & 0x7F000000u) ? (((f16 >> 16) & 0xFFFFu) + 0x2000u) : ((sign >> 16) & 0x8000u);
    uint32_t packed = ptx_prmt_b32(lo, hi, 0x5410u);
    return *reinterpret_cast<const __half2*>(&packed);
}

/* PTX FP4 E2M1 x2 -> __half2 via bfe.u32 + register LUT */
__device__ __forceinline__ __half2 ptx_fp4_e2m1_to_f16x2(uint8_t two_fp4) {
    static constexpr uint16_t kFp4Lut[16] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
    };
    uint32_t lo = kFp4Lut[ptx_bfe_u32((uint32_t)two_fp4, 0, 4)];
    uint32_t hi = kFp4Lut[ptx_bfe_u32((uint32_t)two_fp4, 4, 4)];
    uint32_t packed = ptx_prmt_b32(lo, hi, 0x5410u);
    return *reinterpret_cast<const __half2*>(&packed);
}

__global__ void sm70_ds41_mhc_sinkhorn_mix_kernel(
    const __half* __restrict__ hyper_in,  /* [M, 4, H] */
    const float* __restrict__ h_raw_4x4,  /* [M, 16] pre-sinkhorn logits */
    const float* __restrict__ pre_w_4,    /* [M, 4] */
    __half* __restrict__ hyper_mixed,     /* [M, 4, H] */
    __half* __restrict__ branch_in,       /* [M, H] */
    int32_t M, int32_t H, int32_t sinkhorn_iters, float eps
) {
    int32_t m = blockIdx.y;
    int32_t tid = threadIdx.x;
    int32_t col = blockIdx.x * blockDim.x + tid;
    if (m >= M) return;

    /* Compute 4x4 doubly-stochastic Sinkhorn matrix in shared memory (once per block) */
    __shared__ float P[4][4];
    __shared__ float PW[4];
    if (tid == 0) {
        const float* hr = h_raw_4x4 + (size_t)m * 16;
        float maxv = -1e30f;
        for (int i = 0; i < 16; ++i) if (hr[i] > maxv) maxv = hr[i];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) P[r][c] = expf(hr[r * 4 + c] - maxv);
        }
        for (int it = 0; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float s = P[r][0] + P[r][1] + P[r][2] + P[r][3] + eps;
                float inv = 1.0f / s;
                P[r][0] *= inv; P[r][1] *= inv; P[r][2] *= inv; P[r][3] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float s = P[0][c] + P[1][c] + P[2][c] + P[3][c] + eps;
                float inv = 1.0f / s;
                P[0][c] *= inv; P[1][c] *= inv; P[2][c] *= inv; P[3][c] *= inv;
            }
        }
        const float* pw = pre_w_4 + (size_t)m * 4;
        for (int s = 0; s < 4; ++s) PW[s] = 1.0f / (1.0f + expf(-pw[s]));
    }
    __syncthreads();
    if (col >= H) return;

    float x[4];
    size_t base = (size_t)m * 4 * H + col;
    #pragma unroll
    for (int s = 0; s < 4; ++s) x[s] = __half2float(hyper_in[base + (size_t)s * H]);

    float b_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float y = P[r][0] * x[0] + P[r][1] * x[1] + P[r][2] * x[2] + P[r][3] * x[3];
        hyper_mixed[base + (size_t)r * H] = __float2half(y);
        b_acc = fmaf(PW[r], x[r], b_acc);
    }
    branch_in[(size_t)m * H + col] = __float2half(b_acc);
}

__global__ void sm70_ds41_router_top6_kernel(
    const __half* __restrict__ logits, /* [M, 384] */
    const float* __restrict__ bias,    /* [384] or nullptr */
    int32_t* __restrict__ topk_ids,    /* [M, 6] */
    float* __restrict__ topk_w,        /* [M, 6] */
    int32_t M, int32_t num_experts, float route_scale
) {
    int32_t m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    const __half* row = logits + (size_t)m * num_experts;
    float scores[384];
    float sel[384];
    for (int i = 0; i < num_experts; ++i) {
        float s = 1.0f / (1.0f + expf(-__half2float(row[i])));
        scores[i] = s;
        sel[i] = bias ? (s + bias[i]) : s;
    }
    int32_t tids[6];
    float tw[6];
    float wsum = 0.0f;
    for (int k = 0; k < 6; ++k) {
        int best = 0; float bv = -1e30f;
        for (int i = 0; i < num_experts; ++i) {
            if (sel[i] > bv) { bv = sel[i]; best = i; }
        }
        tids[k] = best;
        tw[k] = scores[best];
        wsum += scores[best];
        sel[best] = -1e30f;
    }
    float inv = route_scale / fmaxf(wsum, 1e-20f);
    for (int k = 0; k < 6; ++k) {
        topk_ids[m * 6 + k] = tids[k];
        topk_w[m * 6 + k] = tw[k] * inv;
    }
}

__global__ void sm70_ds41_swiglu_clamp_kernel(
    const __half* __restrict__ gate, const __half* __restrict__ up,
    __half* __restrict__ out, int32_t n, float clamp_lim
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    if (clamp_lim > 0.0f) {
        g = fminf(g, clamp_lim);
        u = fmaxf(fminf(u, clamp_lim), -clamp_lim);
    }
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

/* Custom 3-bit g32 packed GEMV: 10 signed-offset 3-bit weights (0..7) per uint32 */
__global__ void sm70_ds41_q3_g32_gemv_kernel(
    const __half* __restrict__ x,          /* [K] */
    const uint32_t* __restrict__ q3_words, /* [N, ceil(K/10)] */
    const __half* __restrict__ scales,     /* [N, K/32] */
    const __half* __restrict__ zeros,      /* [N, K/32] */
    __half* __restrict__ y,                /* [N] */
    int32_t N, int32_t K
) {
    int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t lane = threadIdx.x;
    if (n >= N) return;
    int32_t words_per_row = (K + 9) / 10;
    int32_t groups = K >> 5;
    const uint32_t* wrow = q3_words + (size_t)n * words_per_row;
    const __half* srow = scales + (size_t)n * groups;
    const __half* zrow = zeros + (size_t)n * groups;
    float acc = 0.0f;
    for (int32_t widx = lane; widx < words_per_row; widx += 32) {
        uint32_t pack = __ldg(&wrow[widx]);
        int32_t k0 = widx * 10;
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            int32_t k = k0 + j;
            if (k < K) {
                int32_t g = k >> 5;
                float q = (float)ptx_bfe_u32(pack, (uint32_t)(j * 3), 3u);
                float sc = __half2float(__ldg(&srow[g]));
                float zp = __half2float(__ldg(&zrow[g]));
                acc = fmaf(__half2float(__ldg(&x[k])), (q - zp) * sc, acc);
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[n] = __float2half(acc);
}

extern "C" {
v100_status_t v100_sm70_ds41_mhc_sinkhorn_mix_f16(
    const void* hyper_in, const float* h_raw_4x4, const float* pre_w_4,
    void* hyper_mixed, void* branch_in, int32_t M, int32_t H, int32_t sinkhorn_iters, float eps, void* st
) {
    dim3 g((H + 255) / 256, M);
    sm70_ds41_mhc_sinkhorn_mix_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hyper_in, h_raw_4x4, pre_w_4, (__half*)hyper_mixed, (__half*)branch_in,
        M, H, sinkhorn_iters, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_router_top6_f16(
    const void* logits, const float* bias, int32_t* topk_ids, float* topk_w,
    int32_t M, int32_t num_experts, float route_scale, void* st
) {
    sm70_ds41_router_top6_kernel<<<M, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits, bias, topk_ids, topk_w, M, num_experts, route_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_swiglu_clamp_f16(
    const void* gate, const void* up, void* out, int32_t n, float clamp_lim, void* st
) {
    sm70_ds41_swiglu_clamp_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gate, (const __half*)up, (__half*)out, n, clamp_lim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_q3_g32_gemv_f16(
    const void* x, const uint32_t* q3_words, const void* scales, const void* zeros,
    void* y, int32_t N, int32_t K, void* st
) {
    dim3 b(32, 4);
    dim3 g((N + 3) / 4);
    sm70_ds41_q3_g32_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, q3_words, (const __half*)scales, (const __half*)zeros, (__half*)y, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
