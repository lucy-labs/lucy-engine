#pragma once

// 1. Fused HC down + scale_silu + optional HC inject (3 kernels -> 1 kernel, -160 launches/step!)
// Grid: ((HC_LR + 3)/4 + (need_inj ? 1 : 0), 1), Block: (32, 4)
template <int TM>
__global__ void sm70_v15_w8a16_hc_down_silu_inj_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ down_i8, const __half* __restrict__ down_sc, __half* __restrict__ lr_out,
    const int8_t* __restrict__ inj_i8,  const __half* __restrict__ inj_sc,  __half* __restrict__ inj_out,
    int32_t hc_lr, int32_t hc, int32_t K, float inv_hc
) {
    const int32_t down_blocks = (hc_lr + 3) >> 2;
    const int32_t lane = threadIdx.x;
    const int32_t wid  = threadIdx.y;
    const int32_t k16 = K >> 4;

    if (blockIdx.x < down_blocks) {
        const int32_t n = blockIdx.x * 4 + wid;
        if (n >= hc_lr) return;
        const int4* w16 = reinterpret_cast<const int4*>(down_i8 + (size_t)n * K);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        for (int32_t i = lane; i < k16; i += 32) {
            int4 wi = __ldg(&w16[i]);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
                uint4 xv0 = __ldg(&xptr[0]);
                uint4 xv1 = __ldg(&xptr[1]);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh0[j]);
                    acc[m] = fmaf(xf.x, wf[j*2], fmaf(xf.y, wf[j*2+1], acc[m]));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh1[j]);
                    acc[m] = fmaf(xf.x, wf[8+j*2], fmaf(xf.y, wf[8+j*2+1], acc[m]));
                }
            }
        }
        const float sc = __half2float(__ldg(&down_sc[n])) * inv_hc;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float v = warp_reduce_sum(acc[m]) * sc;
            if (lane == 0) {
                float sv = v / (1.0f + __expf(-v));
                lr_out[(size_t)m * hc_lr + n] = __float2half(sv);
            }
        }
    } else if (inj_i8 != nullptr) {
        const int32_t n = wid;
        if (n >= hc) return;
        const int4* w16 = reinterpret_cast<const int4*>(inj_i8 + (size_t)n * K);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        for (int32_t i = lane; i < k16; i += 32) {
            int4 wi = __ldg(&w16[i]);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
                uint4 xv0 = __ldg(&xptr[0]);
                uint4 xv1 = __ldg(&xptr[1]);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh0[j]);
                    acc[m] = fmaf(xf.x, wf[j*2], fmaf(xf.y, wf[j*2+1], acc[m]));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xh1[j]);
                    acc[m] = fmaf(xf.x, wf[8+j*2], fmaf(xf.y, wf[8+j*2+1], acc[m]));
                }
            }
        }
        const float sc = __half2float(__ldg(&inj_sc[n]));
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float v = warp_reduce_sum(acc[m]) * sc;
            if (lane == 0) inj_out[(size_t)m * hc + n] = __float2half(v);
        }
    }
}

// 2. Fused dual W8A16 linear (in_qkv + in_z -> 1 kernel, -30 launches/step)
template <int TM>
__global__ void sm70_v15_w8a16_dual_gemv_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    int32_t K
) {
    const int32_t b0 = (N0 + 3) >> 2;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int32_t k16 = K >> 4;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n, N;
    if (blockIdx.x < b0) {
        n = blockIdx.x * 4 + wid; N = N0; wp = w0; scp = sc0; yp = y0;
    } else {
        n = (blockIdx.x - b0) * 4 + wid; N = N1; wp = w1; scp = sc1; yp = y1;
    }
    if (n >= N) return;
    const int4* w16 = reinterpret_cast<const int4*>(wp + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xptr[0]); uint4 xv1 = __ldg(&xptr[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh0[j]); acc[m] = fmaf(xf.x, wf[j*2], fmaf(xf.y, wf[j*2+1], acc[m])); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh1[j]); acc[m] = fmaf(xf.x, wf[8+j*2], fmaf(xf.y, wf[8+j*2+1], acc[m])); }
        }
    }
    const float sc = __half2float(__ldg(&scp[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) yp[(size_t)m * N + n] = __float2half(v);
    }
}

// 3. Fused triple W8A16 linear (q + k + v -> 1 kernel, -20 launches/step)
template <int TM>
__global__ void sm70_v15_w8a16_triple_gemv_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    const int8_t* __restrict__ w2, const __half* __restrict__ sc2, __half* __restrict__ y2, int32_t N2,
    int32_t K
) {
    const int32_t b0 = (N0 + 3) >> 2;
    const int32_t b1 = (N1 + 3) >> 2;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int32_t k16 = K >> 4;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n, N;
    if (blockIdx.x < b0) {
        n = blockIdx.x * 4 + wid; N = N0; wp = w0; scp = sc0; yp = y0;
    } else if (blockIdx.x < b0 + b1) {
        n = (blockIdx.x - b0) * 4 + wid; N = N1; wp = w1; scp = sc1; yp = y1;
    } else {
        n = (blockIdx.x - b0 - b1) * 4 + wid; N = N2; wp = w2; scp = sc2; yp = y2;
    }
    if (n >= N) return;
    const int4* w16 = reinterpret_cast<const int4*>(wp + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xptr[0]); uint4 xv1 = __ldg(&xptr[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh0[j]); acc[m] = fmaf(xf.x, wf[j*2], fmaf(xf.y, wf[j*2+1], acc[m])); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh1[j]); acc[m] = fmaf(xf.x, wf[8+j*2], fmaf(xf.y, wf[8+j*2+1], acc[m])); }
        }
    }
    const float sc = __half2float(__ldg(&scp[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) yp[(size_t)m * N + n] = __float2half(v);
    }
}

// 4. Fused sh_down + shared_gate_add (2 kernels -> 1 kernel, -40 launches/step)
template <int TM>
__global__ void sm70_v15_w8a16_sh_down_gate_add_kernel(
    const __half* __restrict__ sh_g,
    const int8_t* __restrict__ w_i8, const __half* __restrict__ w_sc,
    const __half* __restrict__ sh_gs,
    __half* __restrict__ moe_io,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * 4 + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k16 = K >> 4;
    const int4* w16 = reinterpret_cast<const int4*>(w_i8 + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(sh_g + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xptr[0]); uint4 xv1 = __ldg(&xptr[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh0[j]); acc[m] = fmaf(xf.x, wf[j*2], fmaf(xf.y, wf[j*2+1], acc[m])); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 xf = __half22float2(xh1[j]); acc[m] = fmaf(xf.x, wf[8+j*2], fmaf(xf.y, wf[8+j*2+1], acc[m])); }
        }
    }
    const float sc = __half2float(__ldg(&w_sc[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            float gs = __half2float(__ldg(&sh_gs[m]));
            float sig = 1.0f / (1.0f + __expf(-gs));
            float cur = __half2float(moe_io[(size_t)m * N + n]);
            moe_io[(size_t)m * N + n] = __float2half(cur + v * sig);
        }
    }
}

template <int TM, int SK>
__global__ void sm70_v15_w8a16_hc_down_silu_inj_sk_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ down_i8, const int8_t* __restrict__ inj_i8,
    float* __restrict__ partial,
    int32_t hc_lr, int32_t hc, int32_t K, int32_t stride_n
) {
    const int32_t down_blocks = (hc_lr + 3) >> 2;
    const int32_t lane = threadIdx.x;
    const int32_t wid = threadIdx.y;
    const int32_t sk = blockIdx.y;
    const int32_t k16_tot = K >> 4;
    const int32_t k_per = (k16_tot + SK - 1) / SK;
    const int32_t k0 = sk * k_per;
    const int32_t k1 = min(k16_tot, k0 + k_per);
    const int8_t* wp;
    int32_t out_n;
    if (blockIdx.x < down_blocks) {
        int32_t n = blockIdx.x * 4 + wid;
        if (n >= hc_lr) return;
        wp = down_i8 + (size_t)n * K;
        out_n = n;
    } else if (inj_i8 != nullptr) {
        int32_t n = wid;
        if (n >= hc) return;
        wp = inj_i8 + (size_t)n * K;
        out_n = hc_lr + n;
    } else {
        return;
    }
    const uint4* w16 = reinterpret_cast<const uint4*>(wp);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t i = k0 + lane; i < k1; i += 32) {
        uint4 wi = __ldg(&w16[i]);
        uint32_t ws[4] = {wi.x, wi.y, wi.z, wi.w};
        float2 fw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1; lucy_i8x4_to_h2x2(ws[j], h0, h1);
            fw[j * 2 + 0] = __half22float2(h0);
            fw[j * 2 + 1] = __half22float2(h1);
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xptr[0]), xv1 = __ldg(&xptr[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                acc[m] = fmaf(xf.x, fw[j].x, fmaf(xf.y, fw[j].y, acc[m]));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                acc[m] = fmaf(xf.x, fw[4 + j].x, fmaf(xf.y, fw[4 + j].y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) partial[((size_t)sk * TM + m) * stride_n + out_n] = v;
    }
}

template <int SK>
__global__ void sm70_v15_hc_down_silu_inj_reduce_kernel(
    const float* __restrict__ partial,
    const __half* __restrict__ down_sc, __half* __restrict__ lr_out,
    const __half* __restrict__ inj_sc, __half* __restrict__ inj_out,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t stride_n, float inv_hc
) {
    const int32_t m = blockIdx.x;
    const int32_t t = threadIdx.x;
    if (m >= M) return;
    if (t < hc_lr) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SK; ++s) sum += partial[((size_t)s * M + m) * stride_n + t];
        float v = sum * __half2float(__ldg(&down_sc[t])) * inv_hc;
        lr_out[(size_t)m * hc_lr + t] = __float2half(v / (1.0f + __expf(-v)));
    } else if (inj_sc != nullptr && t < hc_lr + hc) {
        int32_t j = t - hc_lr;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SK; ++s) sum += partial[((size_t)s * M + m) * stride_n + (hc_lr + j)];
        inj_out[(size_t)m * hc + j] = __float2half(sum * __half2float(__ldg(&inj_sc[j])));
    }
}

static float* s_hc_sk_buf[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
static float* get_hc_sk_scratch(cudaStream_t cst) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (!s_hc_sk_buf[dev]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cst, &cs);
        if (cs != cudaStreamCaptureStatusNone) return nullptr;
        if (cudaMalloc(&s_hc_sk_buf[dev], 8 * 8 * 512 * sizeof(float)) != cudaSuccess) return nullptr;
    }
    return s_hc_sk_buf[dev];
}

extern "C" {
v100_status_t v100_sm70_w8a16_hc_down_silu_inj_f16(
    const void* x, const void* down_i8, const void* down_sc, void* lr_out,
    const void* inj_i8, const void* inj_sc, void* inj_out,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, void* st
) {
    if (M <= 0 || M > 8 || (K & 15) != 0) {
        v100_sm70_w8a16_linear_f16(x, down_i8, down_sc, lr_out, M, hc_lr, K, st);
        v100_sm70_scale_silu_inplace_f16(lr_out, 1.0f / (float)hc, M * hc_lr, st);
        if (inj_i8) v100_sm70_w8a16_linear_f16(x, inj_i8, inj_sc, inj_out, M, hc, K, st);
        return V100_OK;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    float inv_hc = 1.0f / (float)hc;
    const int32_t stride_n = hc_lr + (inj_i8 ? hc : 0);
    float* sk_buf = (K >= 4096 && stride_n <= 512) ? get_hc_sk_scratch(cst) : nullptr;
    if (sk_buf) {
        dim3 b(32, 4);
        dim3 g(((hc_lr + 3) >> 2) + (inj_i8 ? 1 : 0), 8);
        switch (M) {
            case 1: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<1, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 2: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<2, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 3: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<3, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 4: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<4, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 5: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<5, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 6: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<6, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 7: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<7, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 8: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<8, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
        }
        int rthr = ((stride_n + 31) >> 5) << 5;
        sm70_v15_hc_down_silu_inj_reduce_kernel<8><<<M, rthr, 0, cst>>>(
            sk_buf, (const __half*)down_sc, (__half*)lr_out, (const __half*)inj_sc, (__half*)inj_out, M, hc_lr, hc, stride_n, inv_hc);
    } else {
        dim3 b(32, 4);
        dim3 g(((hc_lr + 3) >> 2) + (inj_i8 ? 1 : 0), 1);
        switch (M) {
            case 1: sm70_v15_w8a16_hc_down_silu_inj_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 2: sm70_v15_w8a16_hc_down_silu_inj_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 3: sm70_v15_w8a16_hc_down_silu_inj_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 4: sm70_v15_w8a16_hc_down_silu_inj_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 5: sm70_v15_w8a16_hc_down_silu_inj_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 6: sm70_v15_w8a16_hc_down_silu_inj_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 7: sm70_v15_w8a16_hc_down_silu_inj_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 8: sm70_v15_w8a16_hc_down_silu_inj_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_dual_linear_f16(
    const void* x, const void* w0, const void* sc0, void* y0, int32_t N0,
    const void* w1, const void* sc1, void* y1, int32_t N1, int32_t M, int32_t K, void* st
) {
    if (M <= 0 || M > 8 || (K & 15) != 0) {
        v100_sm70_w8a16_linear_f16(x, w0, sc0, y0, M, N0, K, st);
        return v100_sm70_w8a16_linear_f16(x, w1, sc1, y1, M, N1, K, st);
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4); dim3 g(((N0 + 3) >> 2) + ((N1 + 3) >> 2), 1);
    switch (M) {
        case 1: sm70_v15_w8a16_dual_gemv_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 2: sm70_v15_w8a16_dual_gemv_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 3: sm70_v15_w8a16_dual_gemv_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 4: sm70_v15_w8a16_dual_gemv_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 5: sm70_v15_w8a16_dual_gemv_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 6: sm70_v15_w8a16_dual_gemv_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 7: sm70_v15_w8a16_dual_gemv_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 8: sm70_v15_w8a16_dual_gemv_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_triple_linear_f16(
    const void* x, const void* w0, const void* sc0, void* y0, int32_t N0,
    const void* w1, const void* sc1, void* y1, int32_t N1,
    const void* w2, const void* sc2, void* y2, int32_t N2, int32_t M, int32_t K, void* st
) {
    if (M <= 0 || M > 8 || (K & 15) != 0) {
        v100_sm70_w8a16_linear_f16(x, w0, sc0, y0, M, N0, K, st);
        v100_sm70_w8a16_linear_f16(x, w1, sc1, y1, M, N1, K, st);
        return v100_sm70_w8a16_linear_f16(x, w2, sc2, y2, M, N2, K, st);
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4); dim3 g(((N0 + 3) >> 2) + ((N1 + 3) >> 2) + ((N2 + 3) >> 2), 1);
    switch (M) {
        case 1: sm70_v15_w8a16_triple_gemv_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 2: sm70_v15_w8a16_triple_gemv_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 3: sm70_v15_w8a16_triple_gemv_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 4: sm70_v15_w8a16_triple_gemv_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 5: sm70_v15_w8a16_triple_gemv_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 6: sm70_v15_w8a16_triple_gemv_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 7: sm70_v15_w8a16_triple_gemv_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 8: sm70_v15_w8a16_triple_gemv_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_sh_down_gate_add_f16(
    const void* sh_g, const void* w_i8, const void* w_sc, const void* sh_gs, void* moe_io,
    int32_t M, int32_t N, int32_t K, void* st
) {
    if (M <= 0 || (K & 15) != 0) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4); dim3 g((N + 3) >> 2, 1);
    for (int32_t off = 0; off < M; off += 8) {
        int32_t sub = (M - off) > 8 ? 8 : (M - off);
        const __half* p_shg = (const __half*)sh_g + (size_t)off * K;
        const __half* p_gs  = (const __half*)sh_gs + (size_t)off;
        __half* p_io        = (__half*)moe_io + (size_t)off * N;
        switch (sub) {
            case 1: sm70_v15_w8a16_sh_down_gate_add_kernel<1><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 2: sm70_v15_w8a16_sh_down_gate_add_kernel<2><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 3: sm70_v15_w8a16_sh_down_gate_add_kernel<3><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 4: sm70_v15_w8a16_sh_down_gate_add_kernel<4><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 5: sm70_v15_w8a16_sh_down_gate_add_kernel<5><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 6: sm70_v15_w8a16_sh_down_gate_add_kernel<6><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 7: sm70_v15_w8a16_sh_down_gate_add_kernel<7><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 8: sm70_v15_w8a16_sh_down_gate_add_kernel<8><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

// Batched 16B vectorized copy across n_bufs layers with optional slot offset
__global__ void sm70_v15_batch_copy_slot_u4_kernel(
    void* const* __restrict__ dst_arr,
    void* const* __restrict__ src_arr,
    int32_t n_bufs,
    int32_t n_u4,
    int64_t dst_byte_off,
    int64_t src_byte_off
) {
    int32_t b = blockIdx.y;
    if (b >= n_bufs) return;
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(dst_arr[b]) + dst_byte_off);
    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(src_arr[b]) + src_byte_off);
    int32_t stride = gridDim.x * blockDim.x;
    for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        dst[i] = src[i];
    }
}

v100_status_t v100_sm70_batch_copy_slot_u4(
    void* const* dst_arr, void* const* src_arr,
    int32_t n_bufs, int32_t bytes_per_buf,
    int32_t dst_slot_off, int32_t src_slot_off, void* st
) {
    if (n_bufs <= 0 || bytes_per_buf <= 0 || (bytes_per_buf & 15) != 0) return V100_ERR_CUDA;
    int32_t n_u4 = bytes_per_buf >> 4;
    int32_t gx = (n_u4 + 255) >> 8;
    if (gx > 256) gx = 256;
    dim3 g(gx, n_bufs);
    int64_t doff = static_cast<int64_t>(dst_slot_off) * bytes_per_buf;
    int64_t soff = static_cast<int64_t>(src_slot_off) * bytes_per_buf;
    sm70_v15_batch_copy_slot_u4_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        dst_arr, src_arr, n_bufs, n_u4, doff, soff
    );
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
