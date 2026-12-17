static thread_local cublasHandle_t g_q4_f16_cublas[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};

static inline cublasHandle_t get_q4_cublas(int dev, cudaStream_t st) {
    if (dev < 0 || dev >= 8) dev = 0;
    if (!g_q4_f16_cublas[dev]) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || !h) return nullptr;
        g_q4_f16_cublas[dev] = h;
#ifdef LUCY_NO_WMMA
        cublasSetMathMode(g_q4_f16_cublas[dev], CUBLAS_DEFAULT_MATH);
#else
        cublasSetMathMode(g_q4_f16_cublas[dev], CUBLAS_TENSOR_OP_MATH);
#endif
    }
    cublasSetStream(g_q4_f16_cublas[dev], st);
    return g_q4_f16_cublas[dev];
}

__device__ __forceinline__ uint32_t sm70_ldg_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ int2 sm70_ldg_cs_int2(const int2* p) {
    int2 v;
    asm("ld.global.cs.nc.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 sm70_ldg_cs_uint4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__global__ void sm70_f16_gemv_smallm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K
) {
    int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t m = blockIdx.y;
    int32_t lane = threadIdx.x;
    if (n >= N || m >= M) return;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * K);
        const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)n * K);
        int32_t k8 = K >> 3;
        for (int32_t i = lane; i < k8; i += 32) {
            uint4 xv = __ldg(&x4[i]);
            uint4 wv = __ldg(&w4[i]);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                float2 wf = __half22float2(wh[j]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        const __half2* x2 = reinterpret_cast<const __half2*>(x + (size_t)m * K);
        const __half2* w2 = reinterpret_cast<const __half2*>(w + (size_t)n * K);
        int32_t k2 = K >> 1;
        for (int32_t i = lane; i < k2; i += 32) {
            float2 xf = __half22float2(__ldg(&x2[i]));
            float2 wf = __half22float2(__ldg(&w2[i]));
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
        if ((K & 1) && lane == 0) {
            acc = fmaf(__half2float(x[(size_t)m * K + K - 1]), __half2float(w[(size_t)n * K + K - 1]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)m * N + n] = __float2half(acc);
}

template <int TM>
__global__ void sm70_f16_gemv_multim_reuse_w_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k8; i += 32) {
        uint4 wv = __ldg(&w4[i]);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 h = __hmul2(wh[0], xh[0]);
            h = __hfma2(wh[1], xh[1], h);
            h = __hfma2(wh[2], xh[2], h);
            h = __hfma2(wh[3], xh[3], h);
            float2 hf = __half22float2(h);
            acc[m] += hf.x + hf.y;
        }
    }
#else
    for (int32_t i = lane; i < k8; i += 32) {
        uint4 wv = __ldg(&w4[i]);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(wh[j]);
            wf[j * 2 + 0] = f.x;
            wf[j * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                acc[m] = fmaf(xf.x, wf[j * 2 + 0], fmaf(xf.y, wf[j * 2 + 1], acc[m]));
            }
        }
    }
#endif
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) y[(size_t)m * N + n] = __float2half(v);
    }
}

__global__ void sm70_f16_gemv_skinny_m1_kernel(
    const __half* __restrict__ x, const __half* __restrict__ w, __half* __restrict__ y, int32_t N, int32_t K
) {
    int32_t n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    int32_t k8 = K >> 3;
    float acc = 0.0f;
    for (int32_t i = tid; i < k8; i += 256) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldg(&w4[i]);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    __shared__ float sb[8];
    int lane = tid & 31, wid = tid >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) sb[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (int w_i = 0; w_i < 8; ++w_i) t += sb[w_i];
        y[n] = __float2half(t);
    }
}

__global__ void sm70_qwen4_hc_up_mix_m1_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const __half* __restrict__ up_w,
    __half* __restrict__ mixed_out
) {
    __shared__ float s_lr[320];
    int tid = threadIdx.x + threadIdx.y * 32;
    for (int i = tid; i < 320; i += 128) s_lr[i] = __half2float(hc_lr[i]);
    __syncthreads();
    int d = blockIdx.x * 4 + threadIdx.y;
    int lane = threadIdx.x;
    if (d >= 2560) return;
    float mixed = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4* w4 = reinterpret_cast<const uint4*>(up_w + ((size_t)s * 2560 + d) * 320);
        float acc = 0.0f;
        for (int i = lane; i < 40; i += 32) {
            uint4 wv = __ldg(&w4[i]);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            int base = i << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(wh[j]);
                acc = fmaf(s_lr[base + j * 2], wf.x, acc);
                acc = fmaf(s_lr[base + j * 2 + 1], wf.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float g = 1.0f / (1.0f + expf(-acc));
            mixed = fmaf(g, __half2float(hnorm[(size_t)s * 2560 + d]), mixed);
        }
    }
    if (lane == 0) mixed_out[d] = __float2half(mixed * 0.25f);
}

__global__ void sm70_scale_silu_inplace_kernel(__half* __restrict__ x, float scale, int32_t num_elems) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_elems) return;
    float v = __half2float(x[i]) * scale;
    x[i] = __float2half(v / (1.0f + expf(-v)));
}

__global__ void sm70_qwen4_expand_hc_kernel(
    const __half* __restrict__ x_in, __half* __restrict__ hyper_out,
    int32_t M, int32_t hc_count, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (i >= H || m >= M) return;
    __half v = x_in[(size_t)m * H + i];
    for (int32_t s = 0; s < hc_count; ++s) {
        hyper_out[((size_t)m * hc_count + s) * H + i] = v;
    }
}

__global__ void sm70_qwen4_ple_gate_kernel(
    const __half* __restrict__ key_normed,
    const __half* __restrict__ query_normed,
    const __half* __restrict__ value_f16,
    __half* __restrict__ gated_out,
    int32_t M, int32_t hc_count, int32_t H
) {
    int32_t s = blockIdx.x;
    int32_t m = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (s >= hc_count || m >= M) return;
    size_t off = ((size_t)m * hc_count + s) * H;
    const __half* k = key_normed + off;
    const __half* q = query_normed + off;
    float dot = 0.0f;
    for (int32_t i = tid; i < H; i += blockDim.x) {
        dot = fmaf(__half2float(k[i]), __half2float(q[i]), dot);
    }
    __shared__ float sb[8];
    int lane = tid & 31, wid = tid >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) sb[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += sb[w];
        float g = t * rsqrtf((float)H);
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        sb[0] = 1.0f / (1.0f + expf(-gs));
    }
    __syncthreads();
    float sig = sb[0];
    const __half* v = value_f16 + (size_t)m * H;
    __half* out = gated_out + off;
    for (int32_t i = tid; i < H; i += blockDim.x) {
        out[i] = __float2half(sig * __half2float(v[i]));
    }
}

__global__ void sm70_qwen4_ple_dilated_conv_decode_batch_kernel(
    const __half* __restrict__ gated_val,
    const __half* __restrict__ gated_normed,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ hyper_io,
    int32_t B, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (c >= C || b >= B) return;
    __half* st = conv_state + (size_t)b * 9 * C;
    float x_now = __half2float(gated_normed[(size_t)b * C + c]);
    float x_m9  = __half2float(st[(size_t)0 * C + c]);
    float x_m6  = __half2float(st[(size_t)3 * C + c]);
    float x_m3  = __half2float(st[(size_t)6 * C + c]);
    const __half* cw = conv_w + (size_t)c * 4;
    float acc = x_m9  * __half2float(cw[0])
              + x_m6  * __half2float(cw[1])
              + x_m3  * __half2float(cw[2])
              + x_now * __half2float(cw[3]);
    float silu = acc / (1.0f + expf(-acc));
    for (int k = 0; k < 8; ++k) st[(size_t)k * C + c] = st[(size_t)(k + 1) * C + c];
    st[(size_t)8 * C + c] = __float2half(x_now);
    size_t idx = (size_t)b * C + c;
    hyper_io[idx] = __float2half(__half2float(hyper_io[idx]) + __half2float(gated_val[idx]) + silu);
}

__global__ void sm70_qwen4_ple_dilated_conv_prefill_kernel(
    const __half* __restrict__ gated_val,
    const __half* __restrict__ gated_normed,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ hyper_io,
    int32_t S, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __half2float(conv_w[(size_t)c * 4 + 0]);
    float w1 = __half2float(conv_w[(size_t)c * 4 + 1]);
    float w2 = __half2float(conv_w[(size_t)c * 4 + 2]);
    float w3 = __half2float(conv_w[(size_t)c * 4 + 3]);
    float hist[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) hist[k] = __half2float(conv_state[(size_t)k * C + c]);
    for (int32_t t = 0; t < S; ++t) {
        size_t idx = (size_t)t * C + c;
        float x_now = __half2float(gated_normed[idx]);
        float acc = hist[0] * w0 + hist[3] * w1 + hist[6] * w2 + x_now * w3;
        float silu = acc / (1.0f + expf(-acc));
        hyper_io[idx] = __float2half(__half2float(hyper_io[idx]) + __half2float(gated_val[idx]) + silu);
        #pragma unroll
        for (int k = 0; k < 8; ++k) hist[k] = hist[k + 1];
        hist[8] = x_now;
    }
    #pragma unroll
    for (int k = 0; k < 9; ++k) conv_state[(size_t)k * C + c] = __float2half(hist[k]);
}

__global__ void sm70_qwen4_shared_gate_add_kernel(
    __half* __restrict__ moe_io,
    const __half* __restrict__ shared_out,
    const __half* __restrict__ gate_scalar,
    int32_t M, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (i >= H || m >= M) return;
    float g = __half2float(gate_scalar[m]);
    float sig = 1.0f / (1.0f + expf(-g));
    size_t idx = (size_t)m * H + i;
    moe_io[idx] = __float2half(__half2float(moe_io[idx]) + sig * __half2float(shared_out[idx]));
}

__global__ void __launch_bounds__(128, 6) sm70_qwen4_moe_gate_up_swiglu_ep4_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ gate_qw,
    const uint32_t* __restrict__ gate_qz,
    const __half* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_qw,
    const uint32_t* __restrict__ up_qz,
    const __half* __restrict__ up_sc,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t K, int32_t N
) {
    int32_t slot = blockIdx.y;
    if (slot >= M * top_k) return;
    int32_t le = topk_ids[slot] - e_start;
    if (le < 0 || le >= e_local) return;
    int32_t m = slot / top_k;
    int32_t tx = threadIdx.x;
    int32_t ty = threadIdx.y;
    int32_t n_pack = blockIdx.x * 8 + tx;
    int32_t n_packs = N >> 3;
    int32_t n_groups = K >> 5;

    size_t qw_stride = (size_t)K * n_packs;
    size_t qz_stride = (size_t)n_groups * n_packs;
    size_t sc_stride = (size_t)n_groups * N;
    const uint32_t* gqw = gate_qw + (size_t)le * qw_stride;
    const uint32_t* gqz = gate_qz + (size_t)le * qz_stride;
    const __half*   gsc = gate_sc + (size_t)le * sc_stride;
    const uint32_t* uqw = up_qw   + (size_t)le * qw_stride;
    const uint32_t* uqz = up_qz   + (size_t)le * qz_stride;
    const __half*   usc = up_sc   + (size_t)le * sc_stride;
    const __half*   xm  = x_f16   + (size_t)m * K;

    float ga[8] = {0,0,0,0,0,0,0,0};
    float ua[8] = {0,0,0,0,0,0,0,0};
    if (n_pack < n_packs) {
        for (int32_t g = ty; g < n_groups; g += 16) {
            float xsum = 0.0f;
            float graw[8] = {0,0,0,0,0,0,0,0};
            float uraw[8] = {0,0,0,0,0,0,0,0};
            int32_t k0 = g << 5;
            for (int32_t kk = 0; kk < 32; ++kk) {
                int32_t k_idx = k0 + kk;
                float xv = __half2float(__ldg(&xm[k_idx]));
                xsum += xv;
                uint32_t qwg = sm70_ldg_cs_u32(&gqw[(size_t)k_idx * n_packs + n_pack]);
                uint32_t qwu = sm70_ldg_cs_u32(&uqw[(size_t)k_idx * n_packs + n_pack]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t sh = awq_gemm_shift(j);
                    graw[j] = fmaf(xv, (float)((qwg >> sh) & 0xFu), graw[j]);
                    uraw[j] = fmaf(xv, (float)((qwu >> sh) & 0xFu), uraw[j]);
                }
            }

            uint32_t qzg = sm70_ldg_cs_u32(&gqz[(size_t)g * n_packs + n_pack]);
            uint4 scg4 = sm70_ldg_cs_uint4(reinterpret_cast<const uint4*>(gsc + (size_t)g * N + (n_pack << 3)));
            const __half* scg_h = reinterpret_cast<const __half*>(&scg4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float sc = __half2float(scg_h[j]);
                float zp = (float)((qzg >> awq_gemm_shift(j)) & 0xFu) * sc;
                ga[j] = fmaf(graw[j], sc, ga[j] - xsum * zp);
            }
            uint32_t qzu = sm70_ldg_cs_u32(&uqz[(size_t)g * n_packs + n_pack]);
            uint4 scu4 = sm70_ldg_cs_uint4(reinterpret_cast<const uint4*>(usc + (size_t)g * N + (n_pack << 3)));
            const __half* scu_h = reinterpret_cast<const __half*>(&scu4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float sc = __half2float(scu_h[j]);
                float zp = (float)((qzu >> awq_gemm_shift(j)) & 0xFu) * sc;
                ua[j] = fmaf(uraw[j], sc, ua[j] - xsum * zp);
            }
        }
    }
    __shared__ float s_ga[16][8][8];
    __shared__ float s_ua[16][8][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { s_ga[ty][tx][j] = ga[j]; s_ua[ty][tx][j] = ua[j]; }
    __syncthreads();
    if (ty == 0 && n_pack < n_packs) {
        __half* out_row = mid_f16 + (size_t)slot * N + (n_pack << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) { gv += s_ga[r][tx][j]; uv += s_ua[r][tx][j]; }
            float sg = gv / (1.0f + expf(-gv));
            out_row[j] = __float2half(sg * uv);
        }
    }
}

__global__ void __launch_bounds__(160, 6) sm70_qwen4_moe_down_accum_ep4_kernel(
    const __half* __restrict__ mid_f16,
    const uint32_t* __restrict__ down_qw,
    const uint32_t* __restrict__ down_qz,
    const __half* __restrict__ down_sc,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t K_inter, int32_t H
) {
    int32_t m = blockIdx.y;
    int32_t tx = threadIdx.x;
    int32_t ty = threadIdx.y;
    int32_t n_pack = blockIdx.x * 8 + tx;
    int32_t n_packs = H >> 3;
    if (m >= M) return;

    int32_t n_groups = K_inter >> 5;
    size_t qw_stride = (size_t)K_inter * n_packs;
    size_t qz_stride = (size_t)n_groups * n_packs;
    size_t sc_stride = (size_t)n_groups * H;
    float total[8] = {0,0,0,0,0,0,0,0};

    if (n_pack < n_packs) {
        for (int32_t tk = 0; tk < top_k; ++tk) {
            int32_t slot = m * top_k + tk;
            int32_t le = topk_ids[slot] - e_start;
            if (le < 0 || le >= e_local) continue;
            float rw = topk_weights[slot];
            const uint32_t* dqw = down_qw + (size_t)le * qw_stride;
            const uint32_t* dqz = down_qz + (size_t)le * qz_stride;
            const __half*   dsc = down_sc + (size_t)le * sc_stride;
            const __half*   xm  = mid_f16 + (size_t)slot * K_inter;
            float acc[8] = {0,0,0,0,0,0,0,0};
            for (int32_t g = ty; g < n_groups; g += 20) {
                float xsum = 0.0f;
                float raw[8] = {0,0,0,0,0,0,0,0};
                int32_t k0 = g << 5;
                for (int32_t kk = 0; kk < 32; ++kk) {
                    int32_t k_idx = k0 + kk;
                    float xv = __half2float(__ldg(&xm[k_idx]));
                    xsum += xv;
                    uint32_t qw = sm70_ldg_cs_u32(&dqw[(size_t)k_idx * n_packs + n_pack]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        raw[j] = fmaf(xv, (float)((qw >> awq_gemm_shift(j)) & 0xFu), raw[j]);
                    }
                }
                uint32_t qz = sm70_ldg_cs_u32(&dqz[(size_t)g * n_packs + n_pack]);
                uint4 sc4 = sm70_ldg_cs_uint4(reinterpret_cast<const uint4*>(dsc + (size_t)g * H + (n_pack << 3)));
                const __half* sch = reinterpret_cast<const __half*>(&sc4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sc = __half2float(sch[j]);
                    float zp = (float)((qz >> awq_gemm_shift(j)) & 0xFu) * sc;
                    acc[j] = fmaf(raw[j], sc, acc[j] - xsum * zp);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) total[j] = fmaf(rw, acc[j], total[j]);
        }
    }
    __shared__ float s_tot[20][8][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_tot[ty][tx][j] = total[j];
    __syncthreads();
    if (ty == 0 && n_pack < n_packs) {
        __half* out_row = y_f16 + (size_t)m * H + (n_pack << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 20; ++r) sum += s_tot[r][tx][j];
            out_row[j] = __float2half(sum);
        }
    }
}

__global__ void sm70_awq_g32_dequant_nk_f16_kernel(
    const uint32_t* __restrict__ qweight,
    const uint32_t* __restrict__ qzeros,
    const __half* __restrict__ scales,
    __half* __restrict__ w_nk_out,
    int32_t K, int32_t N
) {
    int32_t n_pack = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t k_idx  = blockIdx.y;
    int32_t n_packs = N >> 3;
    if (n_pack >= n_packs || k_idx >= K) return;
    int32_t g = k_idx >> 5;
    uint32_t qw = __ldg(&qweight[(size_t)k_idx * n_packs + n_pack]);
    uint32_t qz = __ldg(&qzeros[(size_t)g * n_packs + n_pack]);
    const __half* scp = scales + (size_t)g * N + (n_pack << 3);
    int32_t n_base = n_pack << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t sh = awq_gemm_shift(j);
        float q = (float)((qw >> sh) & 0xFu);
        float z = (float)((qz >> sh) & 0xFu);
        float s = __half2float(__ldg(&scp[j]));
        w_nk_out[(size_t)(n_base + j) * K + k_idx] = __float2half((q - z) * s);
    }
}

__global__ void sm70_gather_rows_f16_kernel(
    const __half* __restrict__ x_in, const int32_t* __restrict__ idx,
    __half* __restrict__ x_out, int32_t M_e, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y;
    if (i >= H || row >= M_e) return;
    x_out[(size_t)row * H + i] = x_in[(size_t)idx[row] * H + i];
}

__global__ void sm70_scatter_add_weighted_f32_kernel(
    const __half* __restrict__ src, const int32_t* __restrict__ idx,
    const float* __restrict__ w, float* __restrict__ y_f32, int32_t M_e, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y;
    if (i >= H || row >= M_e) return;
    atomicAdd(&y_f32[(size_t)idx[row] * H + i], w[row] * __half2float(src[(size_t)row * H + i]));
}

__global__ void sm70_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void sm70_f16_gemv_skinny_batch_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (n >= N || m >= M) return;
    const int32_t k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    float acc = 0.0f;
    for (int32_t i = tid; i < k8; i += 256) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldg(&w4[i]);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) tot += s_w[w_i];
        y[(size_t)m * N + n] = __float2half(tot);
    }
}

#ifndef LUCY_NO_WMMA
__global__ void __launch_bounds__(128, 4)
sm70_f16_wmma_m16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int k_tiles = K >> 6;

    __shared__ union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int a_m = tid >> 3;
    const int a_c = (tid & 7) << 3;
    const int b_r0 = tid >> 3;
    const int b_r1 = b_r0 + 16;
    const int b_c = (tid & 7) << 3;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 6;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (a_m < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;

        uint4 w0 = make_uint4(0, 0, 0, 0);
        if (n0 + b_r0 < N) w0 = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + b_r0) * K + k0 + b_c));
        *reinterpret_cast<uint4*>(&sm.ab.B[b_r0][b_c]) = w0;

        uint4 w1 = make_uint4(0, 0, 0, 0);
        if (n0 + b_r1 < N) w1 = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + b_r1) * K + k0 + b_c));
        *reinterpret_cast<uint4*>(&sm.ab.B[b_r1][b_c]) = w1;

        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm.ab.A[0][wk * 32 + ks], 72);
            wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][wk * 32 + ks], 72);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    if (wk == 0) {
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        if (r_loc < M) {
            const int nb = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = nb + j;
                if (n < N) {
                    float v = sm.C[0][wn][r_loc][c_off + j] + sm.C[1][wn][r_loc][c_off + j];
                    Y[(size_t)r_loc * N + n] = __float2half(v);
                }
            }
        }
    }
}

template <int BM_W>
__global__ void __launch_bounds__(BM_W * 64, 3)
sm70_f16_wmma_mn32_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    constexpr int BM = BM_W * 16;
    const int n0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int k_tiles = K >> 5;

    __shared__ union {
        struct {
            __half A[BM][40];
            __half B[32][40];
        } ab;
        float C[BM_W * 2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int a_m = tid >> 2;
    const int a_c = (tid & 3) << 3;
    const int b_r = tid >> 2;
    const int b_c = (tid & 3) << 3;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 5;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (a_m < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;

        if (tid < 128) {
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (n0 + b_r < N) wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + b_r) * K + k0 + b_c));
            *reinterpret_cast<uint4*>(&sm.ab.B[b_r][b_c]) = wv;
        }
        __syncthreads();

        if (wm * 16 < M) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa0, &sm.ab.A[wm * 16][0], 40);
            wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 16][0], 40);
            wmma::mma_sync(fc, fa0, fb0, fc);
            wmma::load_matrix_sync(fa1, &sm.ab.A[wm * 16][16], 40);
            wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 16][16], 40);
            wmma::mma_sync(fc, fa1, fb1, fc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 3;
    const int m = wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 16 + c_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = nb + j;
            if (n < N) Y[(size_t)m * N + n] = __float2half(sm.C[wid][r_loc][c_off + j]);
        }
    }
}
__global__ void __launch_bounds__(256, 3)
sm70_f16_wmma_64x64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    __shared__ union {
        struct { __half A[64][40]; __half B[64][40]; } ab;
        float C[8][16][32];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    const int r = tid >> 2;
    const int c = (tid & 3) << 3;
    const int k_tiles = K >> 5;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 5;
        uint4 xv = make_uint4(0, 0, 0, 0), wv = make_uint4(0, 0, 0, 0);
        if (m0 + r < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + r) * K + k0 + c));
        if (n0 + r < N) wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + r) * K + k0 + c));
        *reinterpret_cast<uint4*>(&sm.ab.A[r][c]) = xv;
        *reinterpret_cast<uint4*>(&sm.ab.B[r][c]) = wv;
        __syncthreads();
        if (m0 + wm * 16 < M) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb00, fb01, fb10, fb11;
            wmma::load_matrix_sync(fa0, &sm.ab.A[wm * 16][0], 40);
            wmma::load_matrix_sync(fb00, &sm.ab.B[wn * 32 + 0][0], 40);
            wmma::load_matrix_sync(fb01, &sm.ab.B[wn * 32 + 16][0], 40);
            wmma::mma_sync(fc0, fa0, fb00, fc0);
            wmma::mma_sync(fc1, fa0, fb01, fc1);
            wmma::load_matrix_sync(fa1, &sm.ab.A[wm * 16][16], 40);
            wmma::load_matrix_sync(fb10, &sm.ab.B[wn * 32 + 0][16], 40);
            wmma::load_matrix_sync(fb11, &sm.ab.B[wn * 32 + 16][16], 40);
            wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::mma_sync(fc1, fa1, fb11, fc1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0],  fc0, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.C[wid][0][16], fc1, 32, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 4;
    const int m = m0 + wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 32 + c_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int n = nb + j;
            if (n < N) Y[(size_t)m * N + n] = __float2half(sm.C[wid][r_loc][c_off + j]);
        }
    }
}
#endif

extern "C" {
v100_status_t v100_sm70_f16_linear_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (M == 1 && N <= 8 && (K & 7) == 0) {
        sm70_f16_gemv_skinny_m1_kernel<<<N, 256, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifdef LUCY_TARGET_SM60
    if (M >= 2 && M <= 16 && (K & 7) == 0) {
#else
    if (M >= 2 && M <= 8 && (K & 7) == 0) {
#endif
        dim3 b(32, 4);
        dim3 g((N + 3) / 4, 1);
        switch (M) {
            case 2: sm70_f16_gemv_multim_reuse_w_kernel<2><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 3: sm70_f16_gemv_multim_reuse_w_kernel<3><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 4: sm70_f16_gemv_multim_reuse_w_kernel<4><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 5: sm70_f16_gemv_multim_reuse_w_kernel<5><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 6: sm70_f16_gemv_multim_reuse_w_kernel<6><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 7: sm70_f16_gemv_multim_reuse_w_kernel<7><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 8: sm70_f16_gemv_multim_reuse_w_kernel<8><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
#ifdef LUCY_TARGET_SM60
            case 9: sm70_f16_gemv_multim_reuse_w_kernel<9><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 10: sm70_f16_gemv_multim_reuse_w_kernel<10><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 11: sm70_f16_gemv_multim_reuse_w_kernel<11><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 12: sm70_f16_gemv_multim_reuse_w_kernel<12><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 13: sm70_f16_gemv_multim_reuse_w_kernel<13><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 14: sm70_f16_gemv_multim_reuse_w_kernel<14><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 15: sm70_f16_gemv_multim_reuse_w_kernel<15><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
            case 16: sm70_f16_gemv_multim_reuse_w_kernel<16><<<g, b, 0, cst>>>((const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, N, K); break;
#endif
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (N <= 8) {
        int32_t off = 0;
        while (off < M) {
            int32_t sub = (M - off) > 65535 ? 65535 : (M - off);
            const __half* xp = (const __half*)x_f16 + (size_t)off * K;
            __half* yp = (__half*)y_f16 + (size_t)off * N;
            if ((K & 7) == 0) {
                sm70_f16_gemv_skinny_batch_kernel<<<dim3(N, sub), 256, 0, cst>>>(
                    xp, (const __half*)w_f16, yp, sub, N, K);
            } else {
                dim3 b(32, 4);
                dim3 g((N + 3) / 4, sub);
                sm70_f16_gemv_smallm_kernel<<<g, b, 0, cst>>>(
                    xp, (const __half*)w_f16, yp, sub, N, K);
            }
            off += sub;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 128) {
#ifndef LUCY_NO_WMMA
        if (M >= 48 && N >= 64 && (K & 31) == 0) {
            sm70_f16_wmma_64x64_kernel<<<dim3((N + 63) >> 6, (M + 63) >> 6), 256, 0, cst>>>(
                (const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, M, N, K);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        if (M > 8 && (K & 63) == 0) {
            int32_t gn = (N + 31) >> 5;
            int32_t off = 0;
            while (off < M) {
                int32_t sub = (M - off) > 64 ? 64 : (M - off);
                const __half* xp = (const __half*)x_f16 + (size_t)off * K;
                __half* yp = (__half*)y_f16 + (size_t)off * N;
                if (sub <= 16) {
                    sm70_f16_wmma_m16_kernel<<<gn, 128, 0, cst>>>(xp, (const __half*)w_f16, yp, sub, N, K);
                } else if (sub <= 32) {
                    sm70_f16_wmma_mn32_kernel<2><<<gn, 128, 0, cst>>>(xp, (const __half*)w_f16, yp, sub, N, K);
                } else {
                    sm70_f16_wmma_mn32_kernel<4><<<gn, 256, 0, cst>>>(xp, (const __half*)w_f16, yp, sub, N, K);
                }
                off += sub;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
#endif
#ifndef LUCY_NO_WMMA
        dim3 b(32, 4);
        dim3 g((N + 3) / 4, M);
        sm70_f16_gemv_smallm_kernel<<<g, b, 0, cst>>>(
            (const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, M, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
        if (M == 1) {
            dim3 b(32, 4);
            dim3 g((N + 3) / 4, 1);
            sm70_f16_gemv_smallm_kernel<<<g, b, 0, cst>>>(
                (const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, 1, N, K);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        // On sm_60, M >= 2 falls through to cuBLAS GEMM.
#endif
    }
    int dev = 0; cudaGetDevice(&dev);
    cublasHandle_t h = get_q4_cublas(dev, cst);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cs = CUBLAS_STATUS_NOT_INITIALIZED;
    if (h) {
#ifdef LUCY_NO_WMMA
#ifdef LUCY_TARGET_SM60
        {
            static int s_f16_cublas = -1;
            if (s_f16_cublas < 0) {
                const char* ev = getenv("LUCY_SM60_FP16_CUBLAS");
                s_f16_cublas = (ev && ev[0] == '0') ? 0 : 1;
            }
            const bool use_f16_compute = s_f16_cublas && (M >= 64) && (
                (M >= 128 && N <= 16384) ||
                (M == 64 && N > 2048 && N <= 16384) ||
                (M == 64 && N >= 65536)
            );
            if (use_f16_compute) {
                const __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
                cs = cublasGemmEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha_h,
                    w_f16, CUDA_R_16F, K,
                    x_f16, CUDA_R_16F, K,
                    &beta_h,
                    y_f16, CUDA_R_16F, N,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT
                );
            }
        }
        if (cs != CUBLAS_STATUS_SUCCESS)
#endif
        cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            w_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f16, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
#else
        cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            w_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f16, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (cs != CUBLAS_STATUS_SUCCESS) {
            cs = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K, &alpha,
                w_f16, CUDA_R_16F, K,
                x_f16, CUDA_R_16F, K,
                &beta,
                y_f16, CUDA_R_16F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            );
        }
#endif
    }
    if (cs == CUBLAS_STATUS_SUCCESS) return V100_OK;
#ifndef LUCY_NO_WMMA
    if (N >= 64 && (K & 31) == 0) {
        sm70_f16_wmma_64x64_kernel<<<dim3((N + 63) >> 6, (M + 63) >> 6), 256, 0, cst>>>(
            (const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, M, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    {
        int32_t off = 0;
        while (off < M) {
            int32_t sub = (M - off) > 65535 ? 65535 : (M - off);
            dim3 b(32, 4);
            dim3 g((N + 3) / 4, sub);
            sm70_f16_gemv_smallm_kernel<<<g, b, 0, cst>>>(
                (const __half*)x_f16 + (size_t)off * K, (const __half*)w_f16,
                (__half*)y_f16 + (size_t)off * N, sub, N, K);
            off += sub;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
}

v100_status_t v100_sm70_f16_linear_f32_out(
    const void* x_f16, const void* w_f16, float* y_f32,
    int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    cublasHandle_t h = get_q4_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
#ifdef LUCY_NO_WMMA
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
#else
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    cublasStatus_t cs = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_f16, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, algo
    );
#ifndef LUCY_NO_WMMA
    if (cs != CUBLAS_STATUS_SUCCESS) {
        cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            w_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f32, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
    }
#endif
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_f16_linear_tc_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    cublasHandle_t h = get_q4_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
#ifdef LUCY_NO_WMMA
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
#else
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    cublasStatus_t cs = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_f16, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y_f16, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, algo
    );
#ifndef LUCY_NO_WMMA
    if (cs != CUBLAS_STATUS_SUCCESS) {
        cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            w_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f16, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
    }
#endif
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_scale_silu_inplace_f16(void* x_f16, float scale, int32_t num_elems, void* st) {
    sm70_scale_silu_inplace_kernel<<<(num_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)x_f16, scale, num_elems);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_expand_hc_f16(
    const void* x_in, void* hyper_out, int32_t M, int32_t hc_count, int32_t H, void* st
) {
    dim3 g((H + 255) / 256, M);
    sm70_qwen4_expand_hc_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_in, (__half*)hyper_out, M, hc_count, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_ple_gate_f16(
    const void* key_normed, const void* query_normed, const void* value_f16, void* gated_out,
    int32_t M, int32_t hc_count, int32_t H, void* st
) {
    dim3 g(hc_count, M);
    sm70_qwen4_ple_gate_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)key_normed, (const __half*)query_normed, (const __half*)value_f16,
        (__half*)gated_out, M, hc_count, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_ple_dilated_conv_add_f16(
    const void* gated_val, const void* gated_normed, void* conv_state, const void* conv_w,
    void* hyper_io, int32_t M, int32_t C, int32_t is_prefill, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (is_prefill) {
        sm70_qwen4_ple_dilated_conv_prefill_kernel<<<(C + 255) / 256, 256, 0, cst>>>(
            (const __half*)gated_val, (const __half*)gated_normed, (__half*)conv_state,
            (const __half*)conv_w, (__half*)hyper_io, M, C);
    } else {
        dim3 g((C + 255) / 256, M);
        sm70_qwen4_ple_dilated_conv_decode_batch_kernel<<<g, 256, 0, cst>>>(
            (const __half*)gated_val, (const __half*)gated_normed, (__half*)conv_state,
            (const __half*)conv_w, (__half*)hyper_io, M, C);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_shared_gate_add_f16(
    void* moe_io, const void* shared_out, const void* gate_scalar, int32_t M, int32_t H, void* st
) {
    dim3 g((H + 255) / 256, M);
    sm70_qwen4_shared_gate_add_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)moe_io, (const __half*)shared_out, (const __half*)gate_scalar, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_moe_ep4_decode_f16(
    const void* x_f16,
    const uint32_t* gate_qw, const uint32_t* gate_qz, const void* gate_sc,
    const uint32_t* up_qw,   const uint32_t* up_qz,   const void* up_sc,
    const uint32_t* down_qw, const uint32_t* down_qz, const void* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t I, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b1(8, 16);
    dim3 g1(((I >> 3) + 7) / 8, M * top_k);
    sm70_qwen4_moe_gate_up_swiglu_ep4_kernel<<<g1, b1, 0, cst>>>(
        (const __half*)x_f16, gate_qw, gate_qz, (const __half*)gate_sc,
        up_qw, up_qz, (const __half*)up_sc, topk_ids, (__half*)mid_f16,
        M, top_k, e_start, e_local, H, I);
    dim3 b2(8, 20);
    dim3 g2(((H >> 3) + 7) / 8, M);
    sm70_qwen4_moe_down_accum_ep4_kernel<<<g2, b2, 0, cst>>>(
        (const __half*)mid_f16, down_qw, down_qz, (const __half*)down_sc,
        topk_ids, topk_weights, (__half*)y_f16,
        M, top_k, e_start, e_local, I, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_awq_g32_dequant_nk_f16(
    const uint32_t* qweight, const uint32_t* qzeros, const void* scales,
    void* w_nk_out, int32_t K, int32_t N, void* st
) {
    int32_t n_packs = N >> 3;
    dim3 g((n_packs + 31) / 32, K);
    sm70_awq_g32_dequant_nk_f16_kernel<<<g, 32, 0, static_cast<cudaStream_t>(st)>>>(
        qweight, qzeros, (const __half*)scales, (__half*)w_nk_out, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gather_rows_f16(
    const void* x_in, const int32_t* idx, void* x_out, int32_t M_e, int32_t H, void* st
) {
    dim3 g((H + 255) / 256, M_e);
    sm70_gather_rows_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_in, idx, (__half*)x_out, M_e, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_scatter_add_weighted_f32(
    const void* src, const int32_t* idx, const float* w, float* y_f32, int32_t M_e, int32_t H, void* st
) {
    dim3 g((H + 255) / 256, M_e);
    sm70_scatter_add_weighted_f32_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)src, idx, w, y_f32, M_e, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_f32_to_f16(const float* src, void* dst, int32_t n, void* st) {
    sm70_f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        src, (__half*)dst, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_memset_zero(void* dst, size_t bytes, void* st) {
    return (cudaMemsetAsync(dst, 0, bytes, static_cast<cudaStream_t>(st)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_add_f32_to_f16_kernel(__half* __restrict__ dst_inout, const float* __restrict__ add_f32, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_inout[i] = __float2half(__half2float(dst_inout[i]) + add_f32[i]);
}
__global__ void sm70_add_f32_pair_to_f16_kernel(
    const float* __restrict__ a_f32, const float* __restrict__ b_f32, __half* __restrict__ dst_f16, int32_t n
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_f16[i] = __float2half(a_f32[i] + b_f32[i]);
}
extern "C" {
v100_status_t v100_sm70_add_f32_to_f16(void* dst_f16_inout, const float* add_f32, int32_t n, void* st) {
    if (n <= 0) return V100_OK;
    sm70_add_f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)dst_f16_inout, add_f32, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_add_f32_pair_to_f16(const float* a_f32, const float* b_f32, void* dst_f16, int32_t n, void* st) {
    if (n <= 0) return V100_OK;
    sm70_add_f32_pair_to_f16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        a_f32, b_f32, (__half*)dst_f16, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_p2p128_hc_inject_m1_graph_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* const* __restrict__ peer_done_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
    __shared__ uint32_t s_seq;
    __shared__ float s_iw[4];
    int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t seq = *d_ar_seq;
        s_seq = seq;
        __threadfence_system();
        local_flags[bank] = seq;
        __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            volatile uint32_t* pf = peer_flags[p] + bank;
            while (*pf < seq) {}
        }
        __threadfence_system();
    }
    if (tid < 4) {
        float rw = __half2float(inject_raw[tid]) * 0.25f;
        s_iw[tid] = 2.0f / (1.0f + expf(-rw));
    }
    __syncthreads();

    #ifdef LUCY_TARGET_SM60
    uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + tid);
#else
    uint4 acc_u = reinterpret_cast<const uint4*>(peer_srcs[0])[tid];
#endif
    __half2* acc = reinterpret_cast<__half2*>(&acc_u);
    for (int p = 1; p < world_size; ++p) {
        #ifdef LUCY_TARGET_SM60
        uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + tid);
#else
        uint4 pv = reinterpret_cast<const uint4*>(peer_srcs[p])[tid];
#endif
        const __half2* ph = reinterpret_cast<const __half2*>(&pv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float iw = s_iw[s];
        uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + (size_t)s * 2560) + tid;
        uint4 hv = *h_ptr;
        __half2* hh = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __half22float2(acc[i]);
            float2 hf = __half22float2(hh[i]);
            hh[i] = __floats2half2_rn(fmaf(bf.x, iw, hf.x), fmaf(bf.y, iw, hf.y));
        }
        *h_ptr = hv;
    }
    if (tid == 0) {
        *d_ar_seq = s_seq + 1;
    }
}

__global__ void sm70_qwen35_gqa_prep_kv_m1_indirect_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t max_seq, const int32_t* __restrict__ d_pos,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    const int32_t pos = *d_pos;
    const int32_t blk = blockIdx.x;
    const int32_t d = threadIdx.x;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;
    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + (size_t)h * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[(size_t)h * head_dim + d] = qp[head_dim + d];
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float qn = qv * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        sh_x[d] = qn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            qn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        q_out[(size_t)h * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kvh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[(size_t)kvh * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float kn = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        sh_x[d] = kn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        size_t kv_off = ((size_t)kvh * max_seq + pos) * head_dim + d;
        k_cache[kv_off] = __float2half(kn);
        v_cache[kv_off] = v_proj_out[(size_t)kvh * head_dim + d];
    }
}

__global__ void sm70_qwen35_gqa_decode_gated_m1_indirect_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out_f16,
    int32_t max_seq, const int32_t* __restrict__ d_pos,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float scale
) {
    const int32_t seq_len = (*d_pos) + 1;
    const int32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t tid = threadIdx.x;
    const __half* q_row = q_in + (size_t)qh * head_dim;
    const __half* k_base = k_cache + (size_t)kvh * max_seq * head_dim;
    const __half* v_base = v_cache + (size_t)kvh * max_seq * head_dim;
    __shared__ float sh_q[256], sh_red[8], sh_max, sh_sum;
    sh_q[tid] = __half2float(q_row[tid]);
    __syncthreads();
    int lane = tid & 31, wid = tid >> 5;
    float m_run = -1e30f, l_run = 0.0f, acc = 0.0f;
    for (int32_t t = 0; t < seq_len; ++t) {
        float qk = sh_q[tid] * __half2float(k_base[(size_t)t * head_dim + tid]);
        qk = warp_reduce_sum(qk);
        if (lane == 0) sh_red[wid] = qk;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = s * scale;
        }
        __syncthreads();
        float score = sh_red[0];
        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        acc = acc * alpha + p * __half2float(v_base[(size_t)t * head_dim + tid]);
        m_run = m_new;
    }
    float g = __half2float(gate_in[(size_t)qh * head_dim + tid]);
    float sig = 1.0f / (1.0f + expf(-g));
    out_f16[(size_t)qh * head_dim + tid] = __float2half((acc / fmaxf(l_run, 1e-6f)) * sig);
}

__global__ void sm70_inc_i32_kernel(int32_t* p) { if (threadIdx.x == 0) (*p) += 1; }

extern "C" {
v100_status_t v100_sm70_p2p128_hc_inject_smallm_graph(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t M, int32_t bank, int32_t rank, int32_t world_size, void* st
);
v100_status_t v100_sm70_p2p128_hc_inject_m1_graph(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t bank, int32_t rank, int32_t world_size, void* st
) {
    if (g_lucy_ddio_mode || world_size <= 1) {
        return v100_sm70_p2p128_hc_inject_smallm_graph(
            hyper_io, inject_raw, peer_srcs_bank0, peer_srcs_bank1,
            local_flags, peer_flags, peer_done_flags, d_ar_seq, 1, bank, rank, world_size, st);
    }
    const __half* const* srcs = reinterpret_cast<const __half* const*>(bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    sm70_p2p128_hc_inject_m1_graph_kernel<<<1, 320, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)hyper_io, (const __half*)inject_raw, srcs, local_flags, peer_flags, peer_done_flags,
        d_ar_seq, bank, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_prep_kv_m1_indirect(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc, void* vc, int32_t max_seq, const int32_t* d_pos,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    sm70_qwen35_gqa_prep_kv_m1_indirect_kernel<<<nqh + nkvh, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (__half*)kc, (__half*)vc, max_seq, d_pos, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_decode_gated_m1_indirect(
    const void* qi, const void* gi, const void* kc, const void* vc, void* out,
    int32_t max_seq, const int32_t* d_pos, int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    sm70_qwen35_gqa_decode_gated_m1_indirect_kernel<<<nqh, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qi, (const __half*)gi, (const __half*)kc, (const __half*)vc, (__half*)out,
        max_seq, d_pos, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_inc_i32(int32_t* d_p, void* st) {
    sm70_inc_i32_kernel<<<1, 1, 0, static_cast<cudaStream_t>(st)>>>(d_p);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_hc_up_mix_m1_f16(
    const void* hnorm, const void* hc_lr, const void* up_w, void* mixed_out, void* st
) {
    dim3 b(32, 4);
    dim3 g(2560 / 4);
    sm70_qwen4_hc_up_mix_m1_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_q4_graph_begin_capture(void* st) {
    return (cudaStreamBeginCapture(static_cast<cudaStream_t>(st), cudaStreamCaptureModeThreadLocal) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_q4_graph_end_instantiate(void* st, void** out_exec) {
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(static_cast<cudaStream_t>(st), &g);
    if (e != cudaSuccess || !g) return V100_ERR_CUDA;
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (e != cudaSuccess || !exec) return V100_ERR_CUDA;
    *out_exec = static_cast<void*>(exec);
    return V100_OK;
}
v100_status_t v100_sm70_q4_graph_launch(void* exec, void* st) {
    if (!exec) return V100_ERR_CUDA;
    return (cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(st)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
int v100_sm70_mem_free_mb(void) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return (int)(free_b >> 20);
}

v100_status_t v100_sm70_q4_graph_destroy(void* exec) {
    if (!exec) return V100_OK;
    return (cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_qwen35_gqa_prep_kv_prefill_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    int32_t blk = blockIdx.x;
    int32_t t = blockIdx.y;
    int32_t d = threadIdx.x;
    if (t >= S) return;
    int32_t pos = pos_offset + t;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;
    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + ((size_t)t * num_q_heads + h) * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[((size_t)t * num_q_heads + h) * head_dim + d] = qp[head_dim + d];
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float qn = qv * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        sh_x[d] = qn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            qn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        q_out[((size_t)t * num_q_heads + h) * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kvh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float kn = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        sh_x[d] = kn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        size_t kv_off = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
        k_cache[kv_off] = __float2half(kn);
        v_cache[kv_off] = v_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d];
    }
}
extern "C" {
v100_status_t v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc, void* vc, int32_t S, int32_t pos_offset,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    dim3 g(nqh + nkvh, S);
    sm70_qwen35_gqa_prep_kv_prefill_kernel<<<g, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (__half*)kc, (__half*)vc, S, pos_offset, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_qwen4_mtp_add_embed_kernel(
    const __half* __restrict__ h4,
    const __half* __restrict__ e1,
    __half* __restrict__ out4,
    int32_t H
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float ev = __half2float(e1[d]);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        out4[(size_t)s * H + d] = __float2half(__half2float(h4[(size_t)s * H + d]) + ev);
    }
}

__global__ void sm70_qwen4_moe_fp16_gate_up_ep4_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ gate_up_w,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t I
) {
    int32_t slot = blockIdx.y;
    if (slot >= M * top_k) return;
    int32_t le = topk_ids[slot] - e_start;
    if (le < 0 || le >= e_local) return;
    int32_t m = slot / top_k;
    int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t lane = threadIdx.x;
    if (n >= I) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16 + (size_t)m * H);
    const __half* e_base = gate_up_w + (size_t)le * (2 * (size_t)I * H);
    const uint4* wg4 = reinterpret_cast<const uint4*>(e_base + (size_t)n * H);
    const uint4* wu4 = reinterpret_cast<const uint4*>(e_base + (size_t)(I + n) * H);
    int32_t k8 = H >> 3;
    float ga = 0.0f, ua = 0.0f;
    for (int32_t i = lane; i < k8; i += 32) {
        uint4 xv = __ldg(&x4[i]);
        uint4 gv = __ldg(&wg4[i]);
        uint4 uv = __ldg(&wu4[i]);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* gh = reinterpret_cast<const __half2*>(&gv);
        const __half2* uh = reinterpret_cast<const __half2*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 gf = __half22float2(gh[j]);
            float2 uf = __half22float2(uh[j]);
            ga = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, ga));
            ua = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, ua));
        }
    }
    ga = warp_reduce_sum(ga);
    ua = warp_reduce_sum(ua);
    if (lane == 0) {
        float sg = ga / (1.0f + expf(-ga));
        mid_f16[(size_t)slot * I + n] = __float2half(sg * ua);
    }
}

__global__ void sm70_qwen4_moe_fp16_down_ep4_kernel(
    const __half* __restrict__ mid_f16,
    const __half* __restrict__ down_w,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t I, int32_t H
) {
    int32_t m = blockIdx.y;
    int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t lane = threadIdx.x;
    if (m >= M || n >= H) return;
    int32_t k8 = I >> 3;
    float total = 0.0f;
    for (int32_t tk = 0; tk < top_k; ++tk) {
        int32_t slot = m * top_k + tk;
        int32_t le = topk_ids[slot] - e_start;
        if (le < 0 || le >= e_local) continue;
        float rw = topk_weights[slot];
        const uint4* x4 = reinterpret_cast<const uint4*>(mid_f16 + (size_t)slot * I);
        const uint4* w4 = reinterpret_cast<const uint4*>(down_w + ((size_t)le * H + n) * I);
        float acc = 0.0f;
        for (int32_t i = lane; i < k8; i += 32) {
            uint4 xv = __ldg(&x4[i]);
            uint4 wv = __ldg(&w4[i]);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                float2 wf = __half22float2(wh[j]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        total = fmaf(rw, warp_reduce_sum(acc), total);
    }
    if (lane == 0) y_f16[(size_t)m * H + n] = __float2half(total);
}

extern "C" {
v100_status_t v100_sm70_qwen4_mtp_add_embed_f16(const void* h4, const void* e1, void* out4, int32_t H, void* st) {
    sm70_qwen4_mtp_add_embed_kernel<<<(H + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)h4, (const __half*)e1, (__half*)out4, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_moe_fp16_ep4_f16(
    const void* x_f16, const void* gate_up_w, const void* down_w,
    const int32_t* topk_ids, const float* topk_weights, void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t I, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4);
    dim3 g1((I + 3) / 4, M * top_k);
    sm70_qwen4_moe_fp16_gate_up_ep4_kernel<<<g1, b, 0, cst>>>(
        (const __half*)x_f16, (const __half*)gate_up_w, topk_ids, (__half*)mid_f16, M, top_k, e_start, e_local, H, I);
    dim3 g2((H + 3) / 4, M);
    sm70_qwen4_moe_fp16_down_ep4_kernel<<<g2, b, 0, cst>>>(
        (const __half*)mid_f16, (const __half*)down_w, topk_ids, topk_weights, (__half*)y_f16, M, top_k, e_start, e_local, I, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_memcpy_d2d(void* dst, const void* src, size_t bytes, void* st) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(st)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_p2p128_hc_inject_smallm_graph_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* const* __restrict__ peer_done_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t M, int32_t bank, int32_t rank, int32_t world_size
) {
    __shared__ uint32_t s_seq;
    __shared__ float s_iw[64];
    int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t seq = *d_ar_seq;
        s_seq = seq;
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + bank)), "r"(seq) : "memory");
#else
        __threadfence_system(); *((volatile uint32_t*)(local_flags + bank)) = seq;
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pf) : "memory"); } while (v < seq);
#else
        do { v = *((volatile uint32_t*)pf); } while (v < seq); __threadfence_system();
#endif
        }
    }
    for (int i = tid; i < M * 4; i += blockDim.x) {
        float rw = __half2float(inject_raw[i]) * 0.25f;
        s_iw[i] = 2.0f / (1.0f + expf(-rw));
    }
    __syncthreads();
    for (int m = 0; m < M; ++m) {
        int32_t idx = m * 320 + tid;
        #ifdef LUCY_TARGET_SM60
        uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx);
#else
        uint4 acc_u = reinterpret_cast<const uint4*>(peer_srcs[0])[idx];
#endif
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        for (int p = 1; p < world_size; ++p) {
            #ifdef LUCY_TARGET_SM60
            uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
#else
            uint4 pv = reinterpret_cast<const uint4*>(peer_srcs[p])[idx];
#endif
            const __half2* ph = reinterpret_cast<const __half2*>(&pv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float iw = s_iw[m * 4 + s];
            uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2560) + tid;
            uint4 hv = *h_ptr;
            __half2* hh = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 bf = __half22float2(acc[i]);
                float2 hf = __half22float2(hh[i]);
                hh[i] = __floats2half2_rn(fmaf(bf.x, iw, hf.x), fmaf(bf.y, iw, hf.y));
            }
            *h_ptr = hv;
        }
    }
    __syncthreads();
    if (tid == 0) {
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + 2 + bank)), "r"(s_seq) : "memory");
#else
        __threadfence_system(); *((volatile uint32_t*)(local_flags + 2 + bank)) = s_seq;
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pdf = peer_done_flags[p] + bank;
            uint32_t v;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pdf) : "memory"); } while (v < s_seq);
#else
        do { v = *((volatile uint32_t*)pdf); } while (v < s_seq); __threadfence_system();
#endif
        }
        *d_ar_seq = s_seq + 1;
    }
}

__global__ void sm70_qwen35_gqa_prep_kv_prefill_indirect_kernel(
    const __half* __restrict__ q_proj_out, const __half* __restrict__ k_proj_out, const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w, const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out, __half* __restrict__ gate_out, __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int32_t S, const int32_t* __restrict__ d_pos_off,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    int32_t blk = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (t >= S) return;
    int32_t pos = (*d_pos_off) + t;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;
    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + ((size_t)t * num_q_heads + h) * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[((size_t)t * num_q_heads + h) * head_dim + d] = qp[head_dim + d];
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) { float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i]; sh_red[0] = rsqrtf(s / (float)head_dim + eps); }
        __syncthreads();
        float qn = qv * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        sh_x[d] = qn; __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            qn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        q_out[((size_t)t * num_q_heads + h) * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kvh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) { float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i]; sh_red[0] = rsqrtf(s / (float)head_dim + eps); }
        __syncthreads();
        float kn = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        sh_x[d] = kn; __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        size_t kv_off = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
        k_cache[kv_off] = __float2half(kn);
        v_cache[kv_off] = v_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d];
    }
}

__global__ void sm70_qwen35_gqa_verify_causal_gated_indirect_kernel(
    const __half* __restrict__ q_in, const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache, __half* __restrict__ out_f16,
    int32_t S, const int32_t* __restrict__ d_pos_off,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale
) {
    int32_t qh = blockIdx.x, qi = blockIdx.y, tid = threadIdx.x;
    if (qh >= num_q_heads || qi >= S) return;
    int32_t pos_off = *d_pos_off;
    int32_t seq_len = pos_off + qi + 1;
    int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const __half* q_row = q_in + ((size_t)qi * num_q_heads + qh) * head_dim;
    int lane = tid & 31, wid = tid >> 5;
    if (head_dim == 256) {
        float q_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = __half2float(q_row[lane + i * 32]);
        float m_w = -1e30f, l_w = 0.0f;
        float acc_w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_w[i] = 0.0f;
        for (int32_t t = wid; t < seq_len; t += 8) {
            size_t kv_base = ((size_t)t * num_kv_heads + kvh) * 256;
            const __half* k_row = k_cache + kv_base;
            const __half* v_row = v_cache + kv_base;
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk += q_reg[i] * __half2float(k_row[lane + i * 32]);
            float score = __shfl_sync(0xffffffffu, warp_reduce_sum(qk), 0) * scale;
            float m_new = fmaxf(m_w, score);
            float alpha = expf(m_w - m_new);
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_w[i] = acc_w[i] * alpha + p * __half2float(v_row[lane + i * 32]);
            m_w = m_new;
        }
        __shared__ float sh_m[8];
        __shared__ float sh_l[8];
        __shared__ float sh_acc[8 * 256];
        if (lane == 0) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sh_acc[wid * 256 + lane + i * 32] = acc_w[i];
        __syncthreads();
        float m_all = sh_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, sh_m[w]);
        float l_all = 0.0f, out_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ws = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_all) : 0.0f;
            l_all += sh_l[w] * ws;
            out_v += sh_acc[w * 256 + tid] * ws;
        }
        float g = __half2float(gate_in[((size_t)qi * num_q_heads + qh) * 256 + tid]);
        out_f16[((size_t)qi * num_q_heads + qh) * 256 + tid] = __float2half((out_v / fmaxf(l_all, 1e-6f)) / (1.0f + expf(-g)));
        return;
    }
    __shared__ float sh_q[256], sh_red[8];
    sh_q[tid] = __half2float(q_row[tid]);
    __syncthreads();
    float m_run = -1e30f, l_run = 0.0f, acc = 0.0f;
    for (int32_t t = 0; t < seq_len; ++t) {
        size_t kv_off = ((size_t)t * num_kv_heads + kvh) * head_dim + tid;
        float qk = warp_reduce_sum(sh_q[tid] * __half2float(k_cache[kv_off]));
        if (lane == 0) sh_red[wid] = qk;
        __syncthreads();
        if (tid == 0) { float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i]; sh_red[0] = s * scale; }
        __syncthreads();
        float score = sh_red[0];
        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        acc = acc * alpha + p * __half2float(v_cache[kv_off]);
        m_run = m_new;
    }
    float g = __half2float(gate_in[((size_t)qi * num_q_heads + qh) * head_dim + tid]);
    out_f16[((size_t)qi * num_q_heads + qh) * head_dim + tid] = __float2half((acc / fmaxf(l_run, 1e-6f)) / (1.0f + expf(-g)));
}

__global__ void sm70_p2p128_2560_arrive_graph_kernel(
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    const uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
    if (threadIdx.x == 0) {
        uint32_t seq = *d_ar_seq;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + bank)), "r"(seq) : "memory");
#else
        __threadfence_system(); *((volatile uint32_t*)(local_flags + bank)) = seq;
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pf) : "memory"); } while (v < seq);
#else
            do { v = *((volatile uint32_t*)pf); } while (v < seq); __threadfence_system();
#endif
        }
    }
}

__global__ void sm70_p2p128_hc_inject_2560_multiblk_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t world_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int col = threadIdx.x;
    float iw[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float rw = __half2float(__ldg(&inject_raw[m * 4 + s])) * 0.25f;
        iw[s] = 2.0f / (1.0f + __expf(-rw));
    }
    const int32_t idx = m * 320 + col;
    uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx);
    __half2* acc = reinterpret_cast<__half2*>(&acc_u);
    for (int p = 1; p < world_size; ++p) {
        uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
        const __half2* ph = reinterpret_cast<const __half2*>(&pv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = iw[s];
        uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2560) + col;
        uint4 hv = *h_ptr;
        __half2* hh = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __half22float2(acc[i]);
            float2 hf = __half22float2(hh[i]);
            hh[i] = __floats2half2_rn(fmaf(bf.x, w, hf.x), fmaf(bf.y, w, hf.y));
        }
        *h_ptr = hv;
    }
}

__global__ void sm70_p2p128_2560_done_graph_kernel(
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_done_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
    if (threadIdx.x == 0) {
        uint32_t s_seq = *d_ar_seq;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + 2 + bank)), "r"(s_seq) : "memory");
#else
        __threadfence_system(); *((volatile uint32_t*)(local_flags + 2 + bank)) = s_seq;
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pdf = peer_done_flags[p] + bank;
            uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pdf) : "memory"); } while (v < s_seq);
#else
            do { v = *((volatile uint32_t*)pdf); } while (v < s_seq); __threadfence_system();
#endif
        }
        *d_ar_seq = s_seq + 1;
    }
}

extern "C" {
v100_status_t v100_sm70_p2p128_hc_inject_smallm_graph(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t M, int32_t bank, int32_t rank, int32_t world_size, void* st
) {
    if (M <= 0) return V100_OK;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* const* srcs = reinterpret_cast<const __half* const*>(bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    if (world_size <= 1) {
        sm70_p2p128_hc_inject_2560_multiblk_kernel<<<M, 320, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, 1);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (g_lucy_ddio_mode) {
        if (lucy_can_use_stream_memops()) {
            (void)peer_done_flags; (void)d_ar_seq;
            CUdeviceptr pf[4] = {0};
            sm60_lookup_peer_ptrs(peer_flags, world_size, pf);
            int ob = bank ^ 1;
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(16 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
            sm70_p2p128_hc_inject_2560_multiblk_kernel<<<M, 320, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(20 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
        } else {
            sm60_ddio_graph_arrive_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
            sm70_p2p128_hc_inject_2560_multiblk_kernel<<<M, 320, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            sm60_ddio_graph_done_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
        }
    } else if (M >= 16) {
        sm70_p2p128_2560_arrive_graph_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
        sm70_p2p128_hc_inject_2560_multiblk_kernel<<<M, 320, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
        sm70_p2p128_2560_done_graph_kernel<<<1, 32, 0, cst>>>(local_flags, peer_done_flags, d_ar_seq, bank, rank, world_size);
    } else {
        sm70_p2p128_hc_inject_smallm_graph_kernel<<<1, 320, 0, cst>>>(
            (__half*)hyper_io, (const __half*)inject_raw, srcs, local_flags, peer_flags, peer_done_flags, d_ar_seq, M, bank, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc, void* vc, int32_t S, const int32_t* d_pos_off,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    dim3 g(nqh + nkvh, S);
    sm70_qwen35_gqa_prep_kv_prefill_indirect_kernel<<<g, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (__half*)kc, (__half*)vc, S, d_pos_off, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
    const void* qi, const void* gi, const void* kc, const void* vc, void* out,
    int32_t S, const int32_t* d_pos_off, int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    dim3 g(nqh, S);
    sm70_qwen35_gqa_verify_causal_gated_indirect_kernel<<<g, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qi, (const __half*)gi, (const __half*)kc, (const __half*)vc, (__half*)out,
        S, d_pos_off, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
#include "qsa_sparse_prefill.cuh"
