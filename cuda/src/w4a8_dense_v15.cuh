#pragma once

__device__ __forceinline__ int32_t sm70_v15_unpack_lo4(uint32_t u) {
    return (int32_t)(((u & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
}
__device__ __forceinline__ int32_t sm70_v15_unpack_hi4(uint32_t u) {
    return (int32_t)((((u >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
}

__global__ void sm70_v15_quant_x_q32_kernel(
    const __half* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc, int32_t M, int32_t K
) {
    int32_t m = blockIdx.y;
    int32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t lane = threadIdx.x;
    int32_t nblk = K >> 5;
    if (m >= M || blk >= nblk) return;
    int32_t idx = m * K + (blk << 5) + lane;
    float v = __half2float(x[idx]);
    float av = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    float sc = av / 127.0f;
    float inv = (av > 1e-8f) ? (127.0f / av) : 0.0f;
    int32_t q = __float2int_rn(v * inv);
    if (q > 127) q = 127; if (q < -127) q = -127;
    xq[idx] = (int8_t)q;
    if (lane == 0) xsc[m * nblk + blk] = sc;
}

template <int TM>
__global__ void sm70_v15_w4a8_g128_linear_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const uint32_t* __restrict__ qw, const __half* __restrict__ wsc,
    __half* __restrict__ y, int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k32 = K >> 5;
    const int32_t kg = K >> 7;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(qw + (size_t)n * (K >> 3));
    const __half* wsc_row = wsc + (size_t)n * kg;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t b = lane; b < k32; b += 32) {
        uint4 wu = __ldg(&w_u4[b]);
        int32_t w0 = sm70_v15_unpack_lo4(wu.x), w1 = sm70_v15_unpack_hi4(wu.x);
        int32_t w2 = sm70_v15_unpack_lo4(wu.y), w3 = sm70_v15_unpack_hi4(wu.y);
        int32_t w4 = sm70_v15_unpack_lo4(wu.z), w5 = sm70_v15_unpack_hi4(wu.z);
        int32_t w6 = sm70_v15_unpack_lo4(wu.w), w7 = sm70_v15_unpack_hi4(wu.w);
        float ws = __half2float(__ldg(&wsc_row[b >> 2]));
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int4* x16 = reinterpret_cast<const int4*>(xq + (size_t)m * K);
            int4 x0 = __ldg(&x16[b * 2 + 0]);
            int4 x1 = __ldg(&x16[b * 2 + 1]);
            int32_t s = 0;
            s = __dp4a(w0, x0.x, s); s = __dp4a(w1, x0.y, s);
            s = __dp4a(w2, x0.z, s); s = __dp4a(w3, x0.w, s);
            s = __dp4a(w4, x1.x, s); s = __dp4a(w5, x1.y, s);
            s = __dp4a(w6, x1.z, s); s = __dp4a(w7, x1.w, s);
            acc[m] = fmaf((float)s, ws * __ldg(&xsc[(size_t)m * k32 + b]), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) y[(size_t)m * N + n] = __float2half(v);
    }
}

__global__ void sm70_v15_w4a8_g128_dequant_f16_kernel(
    const uint32_t* __restrict__ qw, const __half* __restrict__ wsc,
    __half* __restrict__ out_f16, int32_t N, int32_t K
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t k8 = (int64_t)(K >> 3);
    int64_t total = (int64_t)N * k8;
    if (idx >= total) return;
    int32_t n = (int32_t)(idx / k8);
    int32_t p = (int32_t)(idx % k8);
    int32_t g = p >> 4;
    float sc = __half2float(wsc[(size_t)n * (K >> 7) + g]);
    uint32_t u = qw[idx];
    int32_t lo = sm70_v15_unpack_lo4(u);
    int32_t hi = sm70_v15_unpack_hi4(u);
    const int8_t* blo = reinterpret_cast<const int8_t*>(&lo);
    const int8_t* bhi = reinterpret_cast<const int8_t*>(&hi);
    __half* dst = out_f16 + (size_t)n * K + (size_t)p * 8;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        dst[b]     = __float2half((float)blo[b] * sc);
        dst[4 + b] = __float2half((float)bhi[b] * sc);
    }
}

__global__ void sm70_v15_quant_f16_to_w4a8_g128_kernel(
    const __half* __restrict__ w_f16, uint32_t* __restrict__ qw, __half* __restrict__ wsc,
    int32_t N, int32_t K
) {
    int32_t n = blockIdx.y;
    int32_t g = blockIdx.x;
    int32_t lane = threadIdx.x;
    int32_t kg = K >> 7;
    if (n >= N || g >= kg) return;
    const __half* src = w_f16 + (size_t)n * K + (size_t)g * 128;
    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = __half2float(src[lane + i * 32]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sc = fmaxf(amax / 7.0f, 1e-8f);
    float inv = 1.0f / sc;
    if (lane == 0) wsc[(size_t)n * kg + g] = __float2half(sc);
    __shared__ int8_t s_q[128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(vals[i] * inv);
        if (q < -8) q = -8; if (q > 7) q = 7;
        s_q[lane + i * 32] = (int8_t)q;
    }
    __syncwarp();
    if (lane < 16) {
        uint32_t u = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int qlo = (int)s_q[lane * 8 + b];
            int qhi = (int)s_q[lane * 8 + 4 + b];
            uint32_t bv = (uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4);
            u |= (bv << (b * 8));
        }
        qw[(size_t)n * (K >> 3) + (size_t)g * 16 + lane] = u;
    }
}

static int8_t* g_v15_xq[16] = {nullptr};
static float* g_v15_xsc[16] = {nullptr};
static size_t g_v15_xq_cap[16] = {0};

static bool ensure_v15_xbuf(int dev, size_t need_x) {
    if (dev < 0 || dev >= 16) return false;
    if (g_v15_xq[dev] && g_v15_xq_cap[dev] >= need_x) return true;
    size_t alloc_x = (need_x < 65536) ? 65536 : need_x;
    if (g_v15_xq[dev]) cudaFree(g_v15_xq[dev]);
    if (g_v15_xsc[dev]) cudaFree(g_v15_xsc[dev]);
    if (cudaMalloc(&g_v15_xq[dev], alloc_x) != cudaSuccess) return false;
    if (cudaMalloc(&g_v15_xsc[dev], (alloc_x >> 5) * sizeof(float)) != cudaSuccess) return false;
    g_v15_xq_cap[dev] = alloc_x;
    return true;
}

extern "C" {
v100_status_t v100_sm70_quant_f16_to_w4a8_g128(
    const void* w_f16, uint32_t* qw, void* wsc_f16, int32_t N, int32_t K, void* st
) {
    if ((K & 127) != 0) return V100_ERR_CUDA;
    dim3 g(K >> 7, N);
    sm70_v15_quant_f16_to_w4a8_g128_kernel<<<g, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)w_f16, qw, (__half*)wsc_f16, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w4a8_g128_linear_f16(
    const void* x_f16, const void* qw, const void* wsc_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st
) {
    if ((K & 127) != 0) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (M > 8) {
        size_t need = (size_t)N * (size_t)K * sizeof(__half);
        __half* w_tmp = get_w8_deq_scratch(need);
        if (!w_tmp) return V100_ERR_CUDA;
        int64_t total = (int64_t)N * (int64_t)(K >> 3);
        int threads = 256;
        int blocks = (int)((total + threads - 1) / threads);
        sm70_v15_w4a8_g128_dequant_f16_kernel<<<blocks, threads, 0, cst>>>(
            (const uint32_t*)qw, (const __half*)wsc_f16, w_tmp, N, K);
        return v100_sm70_f16_linear_f16(x_f16, w_tmp, y_f16, M, N, K, st);
    }
    int dev = 0;
    cudaGetDevice(&dev);
    if (!ensure_v15_xbuf(dev, (size_t)M * (size_t)K)) return V100_ERR_CUDA;
    dim3 qb(((K >> 5) + 3) / 4, M);
    dim3 qt(32, 4);
    sm70_v15_quant_x_q32_kernel<<<qb, qt, 0, cst>>>((const __half*)x_f16, g_v15_xq[dev], g_v15_xsc[dev], M, K);
    dim3 gb((N + 3) / 4, 1);
    dim3 gt(32, 4);
    switch (M) {
        case 1: sm70_v15_w4a8_g128_linear_kernel<1><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 2: sm70_v15_w4a8_g128_linear_kernel<2><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 3: sm70_v15_w4a8_g128_linear_kernel<3><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 4: sm70_v15_w4a8_g128_linear_kernel<4><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 5: sm70_v15_w4a8_g128_linear_kernel<5><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 6: sm70_v15_w4a8_g128_linear_kernel<6><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 7: sm70_v15_w4a8_g128_linear_kernel<7><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        case 8: sm70_v15_w4a8_g128_linear_kernel<8><<<gb, gt, 0, cst>>>(g_v15_xq[dev], g_v15_xsc[dev], (const uint32_t*)qw, (const __half*)wsc_f16, (__half*)y_f16, N, K); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
