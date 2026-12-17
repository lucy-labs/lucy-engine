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
#ifdef LUCY_TARGET_SM60
        for (int32_t i = lane; i < k16; i += 32) {
            int4 wi = __ldg(&w16[i]);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.x, wh[0], wh[1]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.z, wh[4], wh[5]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.w, wh[6], wh[7]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
                acc[m] += sm60_hfma2_dot16(wh, xptr);
            }
        }
        const float sc = __half2float(__ldg(&down_sc[n])) * inv_hc * 16.0f;
#else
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
#endif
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
#ifdef LUCY_TARGET_SM60
        for (int32_t i = lane; i < k16; i += 32) {
            int4 wi = __ldg(&w16[i]);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.x, wh[0], wh[1]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.z, wh[4], wh[5]);
            sm60_i8x4_to_h2x2_div16((uint32_t)wi.w, wh[6], wh[7]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
                acc[m] += sm60_hfma2_dot16(wh, xptr);
            }
        }
        const float sc = __half2float(__ldg(&inj_sc[n])) * 16.0f;
#else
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
#endif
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
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xptr);
        }
    }
    const float sc = __half2float(__ldg(&scp[n])) * 16.0f;
#else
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
#endif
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
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xptr);
        }
    }
    const float sc = __half2float(__ldg(&scp[n])) * 16.0f;
#else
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
#endif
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
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k16; i += 32) {
        int4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16((uint32_t)wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(sh_g + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xptr);
        }
    }
    const float sc = __half2float(__ldg(&w_sc[n])) * 16.0f;
#else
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
#endif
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
#ifdef LUCY_TARGET_SM60
    for (int32_t i = k0 + lane; i < k1; i += 32) {
        uint4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xptr);
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * 16.0f;
        if (lane == 0) partial[((size_t)sk * TM + m) * stride_n + out_n] = v;
    }
#else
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
#endif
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
        if (cudaMalloc(&s_hc_sk_buf[dev], 16 * 64 * 512 * sizeof(float)) != cudaSuccess) return nullptr;
    }
    return s_hc_sk_buf[dev];
}

#ifdef LUCY_TARGET_SM60
template <int BM>
__global__ void __launch_bounds__(128, 8)
sm60_v15_w8a16_dual_sx_bn32_rn2_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    int32_t M, int32_t K
) {
    __shared__ uint4 sX[BM][16];
    const int32_t b0 = (N0 + 31) >> 5;
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 8 + tk;
    const int m0 = blockIdx.y * BM;
    const int m_lim = min(BM, M - m0);
    const int8_t* wp; const __half* scp; __half* yp; int32_t n0, N;
    if (blockIdx.x < b0) {
        n0 = blockIdx.x * 32 + tn; N = N0; wp = w0; scp = sc0; yp = y0;
    } else {
        n0 = (blockIdx.x - b0) * 32 + tn; N = N1; wp = w1; scp = sc1; yp = y1;
    }
    const int32_t n1 = n0 + 16;
    const bool v0 = (n0 < N), v1 = (n1 < N);
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const int load_total = BM * 16;
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 4, lk = idx & 15;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int k_u4 = (k0 >> 4) + tk;
        uint4 wi0 = v0 ? __ldg(reinterpret_cast<const uint4*>(wp + (size_t)n0 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        uint4 wi1 = v1 ? __ldg(reinterpret_cast<const uint4*>(wp + (size_t)n1 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        __half2 wh0[8], wh1[8];
        sm60_i8x4_to_h2x2_div16(wi0.x, wh0[0], wh0[1]); sm60_i8x4_to_h2x2_div16(wi0.y, wh0[2], wh0[3]);
        sm60_i8x4_to_h2x2_div16(wi0.z, wh0[4], wh0[5]); sm60_i8x4_to_h2x2_div16(wi0.w, wh0[6], wh0[7]);
        sm60_i8x4_to_h2x2_div16(wi1.x, wh1[0], wh1[1]); sm60_i8x4_to_h2x2_div16(wi1.y, wh1[2], wh1[3]);
        sm60_i8x4_to_h2x2_div16(wi1.z, wh1[4], wh1[5]); sm60_i8x4_to_h2x2_div16(wi1.w, wh1[6], wh1[7]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0 = __hmul2(wh0[0], xh0[0]), h1 = __hmul2(wh1[0], xh0[0]);
            h0 = __hfma2(wh0[1], xh0[1], h0); h1 = __hfma2(wh1[1], xh0[1], h1);
            h0 = __hfma2(wh0[2], xh0[2], h0); h1 = __hfma2(wh1[2], xh0[2], h1);
            h0 = __hfma2(wh0[3], xh0[3], h0); h1 = __hfma2(wh1[3], xh0[3], h1);
            h0 = __hfma2(wh0[4], xh1[0], h0); h1 = __hfma2(wh1[4], xh1[0], h1);
            h0 = __hfma2(wh0[5], xh1[1], h0); h1 = __hfma2(wh1[5], xh1[1], h1);
            h0 = __hfma2(wh0[6], xh1[2], h0); h1 = __hfma2(wh1[6], xh1[2], h1);
            h0 = __hfma2(wh0[7], xh1[3], h0); h1 = __hfma2(wh1[7], xh1[3], h1);
            float2 f0 = __half22float2(h0); float2 f1 = __half22float2(h1);
            acc0[m] += f0.x + f0.y; acc1[m] += f1.x + f1.y;
        }
        __syncthreads();
    }
    if (v0) {
        float sc = __half2float(__ldg(&scp[n0])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc0[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) yp[(size_t)(m0 + m) * N + n0] = __float2half(v * sc);
        }
    }
    if (v1) {
        float sc = __half2float(__ldg(&scp[n1])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc1[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) yp[(size_t)(m0 + m) * N + n1] = __float2half(v * sc);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(128, (BM <= 4) ? 8 : 6)
sm60_v15_w8a16_triple_sx_bn32_rn2_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    const int8_t* __restrict__ w2, const __half* __restrict__ sc2, __half* __restrict__ y2, int32_t N2,
    int32_t M, int32_t K
) {
    __shared__ uint4 sX[BM][16];
    const int32_t b0 = (N0 + 31) >> 5;
    const int32_t b1 = (N1 + 31) >> 5;
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 8 + tk;
    const int m0 = blockIdx.y * BM;
    const int m_lim = min(BM, M - m0);
    const int8_t* wp; int32_t n0, N;
    if (blockIdx.x < b0) {
        n0 = blockIdx.x * 32 + tn; N = N0; wp = w0;
    } else if (blockIdx.x < b0 + b1) {
        n0 = (blockIdx.x - b0) * 32 + tn; N = N1; wp = w1;
    } else {
        n0 = (blockIdx.x - b0 - b1) * 32 + tn; N = N2; wp = w2;
    }
    const int32_t n1 = n0 + 16;
    const bool v0 = (n0 < N), v1 = (n1 < N);
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const int load_total = BM * 16;
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 4, lk = idx & 15;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int k_u4 = (k0 >> 4) + tk;
        uint4 wi0 = v0 ? __ldg(reinterpret_cast<const uint4*>(wp + (size_t)n0 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        uint4 wi1 = v1 ? __ldg(reinterpret_cast<const uint4*>(wp + (size_t)n1 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        __half2 wh0[8], wh1[8];
        sm60_i8x4_to_h2x2_div16(wi0.x, wh0[0], wh0[1]); sm60_i8x4_to_h2x2_div16(wi0.y, wh0[2], wh0[3]);
        sm60_i8x4_to_h2x2_div16(wi0.z, wh0[4], wh0[5]); sm60_i8x4_to_h2x2_div16(wi0.w, wh0[6], wh0[7]);
        sm60_i8x4_to_h2x2_div16(wi1.x, wh1[0], wh1[1]); sm60_i8x4_to_h2x2_div16(wi1.y, wh1[2], wh1[3]);
        sm60_i8x4_to_h2x2_div16(wi1.z, wh1[4], wh1[5]); sm60_i8x4_to_h2x2_div16(wi1.w, wh1[6], wh1[7]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0 = __hmul2(wh0[0], xh0[0]), h1 = __hmul2(wh1[0], xh0[0]);
            h0 = __hfma2(wh0[1], xh0[1], h0); h1 = __hfma2(wh1[1], xh0[1], h1);
            h0 = __hfma2(wh0[2], xh0[2], h0); h1 = __hfma2(wh1[2], xh0[2], h1);
            h0 = __hfma2(wh0[3], xh0[3], h0); h1 = __hfma2(wh1[3], xh0[3], h1);
            h0 = __hfma2(wh0[4], xh1[0], h0); h1 = __hfma2(wh1[4], xh1[0], h1);
            h0 = __hfma2(wh0[5], xh1[1], h0); h1 = __hfma2(wh1[5], xh1[1], h1);
            h0 = __hfma2(wh0[6], xh1[2], h0); h1 = __hfma2(wh1[6], xh1[2], h1);
            h0 = __hfma2(wh0[7], xh1[3], h0); h1 = __hfma2(wh1[7], xh1[3], h1);
            float2 f0 = __half22float2(h0); float2 f1 = __half22float2(h1);
            acc0[m] += f0.x + f0.y; acc1[m] += f1.x + f1.y;
        }
        __syncthreads();
    }
    const __half* scp = (blockIdx.x < b0) ? sc0 : ((blockIdx.x < b0 + b1) ? sc1 : sc2);
    __half* yp = (blockIdx.x < b0) ? y0 : ((blockIdx.x < b0 + b1) ? y1 : y2);
    if (v0) {
        float sc = __half2float(__ldg(&scp[n0])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc0[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) yp[(size_t)(m0 + m) * N + n0] = __float2half(v * sc);
        }
    }
    if (v1) {
        float sc = __half2float(__ldg(&scp[n1])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc1[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) yp[(size_t)(m0 + m) * N + n1] = __float2half(v * sc);
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(128, 8)
sm60_v15_w8a16_sh_down_gate_add_sx_bn32_rn2_kernel(
    const __half* __restrict__ sh_g,
    const int8_t* __restrict__ w_i8, const __half* __restrict__ w_sc,
    const __half* __restrict__ sh_gs,
    __half* __restrict__ moe_io,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ uint4 sX[BM][16];
    __shared__ float sSig[BM];
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 8 + tk;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * 32 + tn;
    const int n1 = n0 + 16;
    const int m_lim = min(BM, M - m0);
    if (tid < BM) {
        float gs = (tid < m_lim) ? __half2float(__ldg(&sh_gs[m0 + tid])) : 0.0f;
        sSig[tid] = 1.0f / (1.0f + __expf(-gs));
    }
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const int load_total = BM * 16;
    const bool v0 = (n0 < N), v1 = (n1 < N);
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 4, lk = idx & 15;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(sh_g + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int k_u4 = (k0 >> 4) + tk;
        uint4 wi0 = v0 ? __ldg(reinterpret_cast<const uint4*>(w_i8 + (size_t)n0 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        uint4 wi1 = v1 ? __ldg(reinterpret_cast<const uint4*>(w_i8 + (size_t)n1 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        __half2 wh0[8], wh1[8];
        sm60_i8x4_to_h2x2_div16(wi0.x, wh0[0], wh0[1]); sm60_i8x4_to_h2x2_div16(wi0.y, wh0[2], wh0[3]);
        sm60_i8x4_to_h2x2_div16(wi0.z, wh0[4], wh0[5]); sm60_i8x4_to_h2x2_div16(wi0.w, wh0[6], wh0[7]);
        sm60_i8x4_to_h2x2_div16(wi1.x, wh1[0], wh1[1]); sm60_i8x4_to_h2x2_div16(wi1.y, wh1[2], wh1[3]);
        sm60_i8x4_to_h2x2_div16(wi1.z, wh1[4], wh1[5]); sm60_i8x4_to_h2x2_div16(wi1.w, wh1[6], wh1[7]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0 = __hmul2(wh0[0], xh0[0]), h1 = __hmul2(wh1[0], xh0[0]);
            h0 = __hfma2(wh0[1], xh0[1], h0); h1 = __hfma2(wh1[1], xh0[1], h1);
            h0 = __hfma2(wh0[2], xh0[2], h0); h1 = __hfma2(wh1[2], xh0[2], h1);
            h0 = __hfma2(wh0[3], xh0[3], h0); h1 = __hfma2(wh1[3], xh0[3], h1);
            h0 = __hfma2(wh0[4], xh1[0], h0); h1 = __hfma2(wh1[4], xh1[0], h1);
            h0 = __hfma2(wh0[5], xh1[1], h0); h1 = __hfma2(wh1[5], xh1[1], h1);
            h0 = __hfma2(wh0[6], xh1[2], h0); h1 = __hfma2(wh1[6], xh1[2], h1);
            h0 = __hfma2(wh0[7], xh1[3], h0); h1 = __hfma2(wh1[7], xh1[3], h1);
            float2 f0 = __half22float2(h0); float2 f1 = __half22float2(h1);
            acc0[m] += f0.x + f0.y; acc1[m] += f1.x + f1.y;
        }
        __syncthreads();
    }
    if (v0) {
        float sc = __half2float(__ldg(&w_sc[n0])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc0[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) {
                float cur = __half2float(moe_io[(size_t)(m0 + m) * N + n0]);
                moe_io[(size_t)(m0 + m) * N + n0] = __float2half(fmaf(v * sc, sSig[m], cur));
            }
        }
    }
    if (v1) {
        float sc = __half2float(__ldg(&w_sc[n1])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc1[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) {
                float cur = __half2float(moe_io[(size_t)(m0 + m) * N + n1]);
                moe_io[(size_t)(m0 + m) * N + n1] = __float2half(fmaf(v * sc, sSig[m], cur));
            }
        }
    }
}

template <int BM, int SK>
__global__ void __launch_bounds__(128, 8)
sm60_v15_w8a16_hc_down_silu_inj_sx_sk_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ down_i8, const int8_t* __restrict__ inj_i8,
    float* __restrict__ partial,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, int32_t stride_n
) {
    __shared__ uint4 sX[BM][16];
    const int32_t down_blocks = (hc_lr + 15) >> 4;
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 8 + tk;
    const int sk = blockIdx.y;
    const int m0 = blockIdx.z * BM;
    const int m_lim = min(BM, M - m0);
    const int32_t k_per = K / SK;
    const int32_t k_start = sk * k_per;
    const int32_t k_end = k_start + k_per;
    const int8_t* wp = nullptr;
    int32_t out_n = -1;
    if (blockIdx.x < down_blocks) {
        int32_t n = blockIdx.x * 16 + tn;
        if (n < hc_lr) { wp = down_i8 + (size_t)n * K; out_n = n; }
    } else if (inj_i8 != nullptr) {
        int32_t n = tn;
        if (n < hc) { wp = inj_i8 + (size_t)n * K; out_n = hc_lr + n; }
    }
    const bool valid = (wp != nullptr);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    const int load_total = BM * 16;
    for (int32_t k0 = k_start; k0 < k_end; k0 += 128) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 4, lk = idx & 15;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (valid) {
            uint4 wi = __ldg(reinterpret_cast<const uint4*>(wp + k0) + tk);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 h = __hmul2(wh[0], xh0[0]);
                h = __hfma2(wh[1], xh0[1], h); h = __hfma2(wh[2], xh0[2], h); h = __hfma2(wh[3], xh0[3], h);
                h = __hfma2(wh[4], xh1[0], h); h = __hfma2(wh[5], xh1[1], h); h = __hfma2(wh[6], xh1[2], h); h = __hfma2(wh[7], xh1[3], h);
                float2 f = __half22float2(h);
                acc[m] += f.x + f.y;
            }
        }
        __syncthreads();
    }
    if (valid) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) {
                partial[((size_t)sk * M + (m0 + m)) * stride_n + out_n] = v * 16.0f;
            }
        }
    }
}
#endif


#ifndef LUCY_NO_WMMA
template <int SK>
__global__ void __launch_bounds__(128, 6)
sm70_v15_w8a16_hc_down_silu_inj_wmma16_sk_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ down_i8,
    const int8_t* __restrict__ inj_i8,
    float* __restrict__ partial,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, int32_t stride_n
) {
    using namespace nvcuda;
    const int down_tiles = (hc_lr + 15) >> 4;
    const int sk = blockIdx.y;
    const int m0 = blockIdx.z * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int k_tiles = K >> 6;
    const int kt0 = (k_tiles * sk) / SK;
    const int kt1 = (k_tiles * (sk + 1)) / SK;

    const int8_t* wp;
    int n0, n_lim, out_base;
    if (blockIdx.x < down_tiles) {
        wp = down_i8; n0 = blockIdx.x * 16; n_lim = hc_lr; out_base = n0;
    } else if (inj_i8 != nullptr) {
        wp = inj_i8; n0 = 0; n_lim = hc; out_base = hc_lr;
    } else return;

    __shared__ union {
        struct { __half A[16][72]; __half B[16][72]; } ab;
        float C[4][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int a_m = tid >> 3;
    const int a_c = (tid & 7) << 3;
    const int b_r = tid >> 2;
    const int b_c = (tid & 3) << 4;
    const bool a_valid = (m0 + a_m) < M;
    const bool b_valid = (tid < 64) && ((n0 + b_r) < n_lim);
    const int8_t* w_row = wp + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = X + (size_t)(m0 + a_m) * K + a_c;

    if (kt0 < kt1) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? __ldg(reinterpret_cast<const uint4*>(w_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        for (int kt = kt0; kt < kt1; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            if (tid < 64) {
                __half2 h[8];
                if (b_valid) {
                    lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                    lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
                }
                __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) bd[j] = h[j];
            }
            __syncthreads();
            if (kt + 1 < kt1) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = __ldg(reinterpret_cast<const uint4*>(w_row + nk0));
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm.ab.A[0][wid * 16], 72);
            wmma::load_matrix_sync(fb, &sm.ab.B[0][wid * 16], 72);
            wmma::mma_sync(fc, fa, fb, fc);
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int ml = idx >> 4; int c = idx & 15; int m = m0 + ml;
        if (m < M && (n0 + c) < n_lim) {
            float v = sm.C[0][ml][c] + sm.C[1][ml][c] + sm.C[2][ml][c] + sm.C[3][ml][c];
            partial[((size_t)sk * M + m) * stride_n + (out_base + c)] = v;
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm70_v15_w8a16_dual_wmma16_pipe_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    int32_t M, int32_t K
) {
    using namespace nvcuda;
    const int b0 = (N0 + 31) >> 5;
    const int8_t* W; const __half* S; __half* Y; int32_t n0, N;
    if (blockIdx.x < b0) {
        W = w0; S = sc0; Y = y0; N = N0; n0 = blockIdx.x * 32;
    } else {
        W = w1; S = sc1; Y = y1; N = N1; n0 = (blockIdx.x - b0) * 32;
    }
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wn = wid & 1, wk = wid >> 1;
    const int k_tiles = K >> 6;
    __shared__ union {
        struct { __half A[16][72]; __half B[32][72]; } ab;
        float C[2][2][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const int b_r = tid >> 2, b_c = (tid & 3) << 4;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = W + (size_t)(n0 + b_r) * K + b_c;
    uint4 xv = (a_m < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + a_c)) : make_uint4(0, 0, 0, 0);
    uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row)) : make_uint4(0, 0, 0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
        __half2 h[8];
        if (b_valid) {
            lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
            lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
        }
        __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) bd[j] = h[j];
        __syncthreads();
        if (kt + 1 < k_tiles) {
            const int nk0 = (kt + 1) << 6;
            if (a_m < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + nk0 + a_c));
            if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
        }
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
        const int r_loc = lane >> 1, c_off = (lane & 1) << 3;
        if (r_loc < M) {
            const int nb = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = nb + j;
                if (n < N) Y[(size_t)r_loc * N + n] = __float2half((sm.C[0][wn][r_loc][c_off + j] + sm.C[1][wn][r_loc][c_off + j]) * __half2float(__ldg(&S[n])));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm70_v15_w8a16_triple_wmma16_pipe_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    const int8_t* __restrict__ w2, const __half* __restrict__ sc2, __half* __restrict__ y2, int32_t N2,
    int32_t M, int32_t K
) {
    using namespace nvcuda;
    const int b0 = (N0 + 31) >> 5;
    const int b1 = (N1 + 31) >> 5;
    const int8_t* W; const __half* S; __half* Y; int32_t n0, N;
    if (blockIdx.x < b0) {
        W = w0; S = sc0; Y = y0; N = N0; n0 = blockIdx.x * 32;
    } else if (blockIdx.x < b0 + b1) {
        W = w1; S = sc1; Y = y1; N = N1; n0 = (blockIdx.x - b0) * 32;
    } else {
        W = w2; S = sc2; Y = y2; N = N2; n0 = (blockIdx.x - b0 - b1) * 32;
    }
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wn = wid & 1, wk = wid >> 1;
    const int k_tiles = K >> 6;
    __shared__ union {
        struct { __half A[16][72]; __half B[32][72]; } ab;
        float C[2][2][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const int b_r = tid >> 2, b_c = (tid & 3) << 4;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = W + (size_t)(n0 + b_r) * K + b_c;
    uint4 xv = (a_m < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + a_c)) : make_uint4(0, 0, 0, 0);
    uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row)) : make_uint4(0, 0, 0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
        __half2 h[8];
        if (b_valid) {
            lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
            lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
        }
        __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) bd[j] = h[j];
        __syncthreads();
        if (kt + 1 < k_tiles) {
            const int nk0 = (kt + 1) << 6;
            if (a_m < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + nk0 + a_c));
            if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
        }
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
        const int r_loc = lane >> 1, c_off = (lane & 1) << 3;
        if (r_loc < M) {
            const int nb = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = nb + j;
                if (n < N) Y[(size_t)r_loc * N + n] = __float2half((sm.C[0][wn][r_loc][c_off + j] + sm.C[1][wn][r_loc][c_off + j]) * __half2float(__ldg(&S[n])));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm70_v15_w8a16_sh_down_gate_add_wmma16_kernel(
    const __half* __restrict__ sh_g,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const __half* __restrict__ sh_gs,
    __half* __restrict__ moe_io,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wn = wid & 1, wk = wid >> 1;
    const int k_tiles = K >> 6;
    __shared__ union {
        struct { __half A[16][72]; __half B[32][72]; } ab;
        float C[2][2][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const int b_r = tid >> 2, b_c = (tid & 3) << 4;
    const bool a_valid = (m0 + a_m) < M;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = W + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = sh_g + (size_t)(m0 + a_m) * K + a_c;
    if (k_tiles > 0) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row)) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row)) : make_uint4(0, 0, 0, 0);
        for (int kt = 0; kt < k_tiles; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            __half2 h[8];
            if (b_valid) {
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
            __syncthreads();
            if (kt + 1 < k_tiles) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
            }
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
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    if (wk == 0) {
        const int r_loc = lane >> 1, c_off = (lane & 1) << 3;
        const int m = m0 + r_loc;
        if (m < M) {
            float gs = __half2float(__ldg(&sh_gs[m]));
            float sig = 1.0f / (1.0f + __expf(-gs));
            const int nb = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = nb + j;
                if (n < N) {
                    float v = (sm.C[0][wn][r_loc][c_off + j] + sm.C[1][wn][r_loc][c_off + j]) * __half2float(__ldg(&S[n]));
                    float cur = __half2float(moe_io[(size_t)m * N + n]);
                    moe_io[(size_t)m * N + n] = __float2half(cur + v * sig);
                }
            }
        }
    }
}
#endif

extern "C" {
v100_status_t v100_sm70_w8a16_hc_down_silu_inj_f16(
    const void* x, const void* down_i8, const void* down_sc, void* lr_out,
    const void* inj_i8, const void* inj_sc, void* inj_out,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, void* st
) {
#ifndef LUCY_NO_WMMA
    if (M >= 5 && M <= 64 && (K & 63) == 0 && K >= 4096 && hc <= 16) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        const int32_t stride_n = hc_lr + (inj_i8 ? hc : 0);
        float* sk_buf = (stride_n <= 512) ? get_hc_sk_scratch(cst) : nullptr;
        if (sk_buf) {
            float inv_hc = 1.0f / (float)hc;
            dim3 g(((hc_lr + 15) >> 4) + (inj_i8 ? 1 : 0), 16, (M + 15) >> 4);
            sm70_v15_w8a16_hc_down_silu_inj_wmma16_sk_kernel<16><<<g, 128, 0, cst>>>(
                (const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8,
                sk_buf, M, hc_lr, hc, K, stride_n);
            int rthr = ((stride_n + 31) >> 5) << 5;
            sm70_v15_hc_down_silu_inj_reduce_kernel<16><<<M, rthr, 0, cst>>>(
                sk_buf, (const __half*)down_sc, (__half*)lr_out, (const __half*)inj_sc, (__half*)inj_out,
                M, hc_lr, hc, stride_n, inv_hc);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
    }
#endif
#ifdef LUCY_TARGET_SM60
    {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        const int32_t stride_n = hc_lr + (inj_i8 ? hc : 0);
        if (M >= 4 && M <= 64 && K >= 4096 && (K & 1023) == 0 && stride_n <= 512) {
            float* sk_buf = get_hc_sk_scratch(cst);
            if (sk_buf) {
                float inv_hc = 1.0f / (float)hc;
                int32_t gx = ((hc_lr + 15) >> 4) + (inj_i8 ? 1 : 0);
                if (M == 4) {
                    sm60_v15_w8a16_hc_down_silu_inj_sx_sk_kernel<4, 8><<<dim3(gx, 8, 1), dim3(8, 16), 0, cst>>>(
                        (const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, M, hc_lr, hc, K, stride_n);
                } else {
                    sm60_v15_w8a16_hc_down_silu_inj_sx_sk_kernel<8, 8><<<dim3(gx, 8, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                        (const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, M, hc_lr, hc, K, stride_n);
                }
                int rthr = ((stride_n + 31) >> 5) << 5;
                sm70_v15_hc_down_silu_inj_reduce_kernel<8><<<M, rthr, 0, cst>>>(
                    sk_buf, (const __half*)down_sc, (__half*)lr_out, (const __half*)inj_sc, (__half*)inj_out, M, hc_lr, hc, stride_n, inv_hc);
                return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
            }
        }
    }
    if (M <= 0 || M > 16 || (K & 15) != 0) {
#else
    if (M <= 0 || M > 8 || (K & 15) != 0) {
#endif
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
#ifdef LUCY_TARGET_SM60
            case 9: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<9, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 10: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<10, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 11: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<11, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 12: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<12, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 13: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<13, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 14: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<14, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 15: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<15, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
            case 16: sm70_v15_w8a16_hc_down_silu_inj_sk_kernel<16, 8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const int8_t*)inj_i8, sk_buf, hc_lr, hc, K, stride_n); break;
#endif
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
#ifdef LUCY_TARGET_SM60
            case 9: sm70_v15_w8a16_hc_down_silu_inj_kernel<9><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 10: sm70_v15_w8a16_hc_down_silu_inj_kernel<10><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 11: sm70_v15_w8a16_hc_down_silu_inj_kernel<11><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 12: sm70_v15_w8a16_hc_down_silu_inj_kernel<12><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 13: sm70_v15_w8a16_hc_down_silu_inj_kernel<13><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 14: sm70_v15_w8a16_hc_down_silu_inj_kernel<14><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 15: sm70_v15_w8a16_hc_down_silu_inj_kernel<15><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
            case 16: sm70_v15_w8a16_hc_down_silu_inj_kernel<16><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)down_i8, (const __half*)down_sc, (__half*)lr_out, (const int8_t*)inj_i8, (const __half*)inj_sc, (__half*)inj_out, hc_lr, hc, K, inv_hc); break;
#endif
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_dual_linear_f16(
    const void* x, const void* w0, const void* sc0, void* y0, int32_t N0,
    const void* w1, const void* sc1, void* y1, int32_t N1, int32_t M, int32_t K, void* st
) {
    if (lucy_is_sm100_plus() && M == 1 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w0) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w1) & 31u) == 0)) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        dim3 b(32, 4); dim3 g(((N0 + 15) >> 4) + ((N1 + 15) >> 4), 1);
        sm121_v15_w8a16_dual_gemv_256b_m1_r4_kernel<<<g, b, 0, cst>>>(
            (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
            (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (lucy_is_sm100_plus() && M >= 2 && M <= 8 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w0) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w1) & 31u) == 0) && (M < 8 || lucy_sm121_m8_use_gemv())) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        dim3 b(32, 4); dim3 g(((N0 + 3) >> 2) + ((N1 + 3) >> 2), 1);
        switch (M) {
            case 2: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 3: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 4: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 5: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 6: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 7: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
            case 8: sm121_v15_w8a16_dual_gemv_256b_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M >= 8 && M <= 16 && (K & 63) == 0 && (N0 + N1) >= 1024) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        int32_t gn = ((N0 + 31) >> 5) + ((N1 + 31) >> 5);
        sm70_v15_w8a16_dual_wmma16_pipe_kernel<<<gn, 128, 0, cst>>>(
            (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
            (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, M, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
#ifdef LUCY_TARGET_SM60
    if (M >= 4 && M <= 48 && (K & 127) == 0) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        int32_t gx = ((N0 + 31) >> 5) + ((N1 + 31) >> 5);
        if (M == 4) {
            sm60_v15_w8a16_dual_sx_bn32_rn2_kernel<4><<<dim3(gx, 1), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, M, K);
        } else if (M <= 24) {
            sm60_v15_w8a16_dual_sx_bn32_rn2_kernel<8><<<dim3(gx, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, M, K);
        } else {
            sm60_v15_w8a16_dual_sx_bn32_rn2_kernel<16><<<dim3(gx, (M + 15) >> 4), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, M, K);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 0 || M > 16 || (K & 15) != 0) {
#else
    if (M <= 0 || M > 8 || (K & 15) != 0) {
#endif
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
#ifdef LUCY_TARGET_SM60
        case 9: sm70_v15_w8a16_dual_gemv_kernel<9><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 10: sm70_v15_w8a16_dual_gemv_kernel<10><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 11: sm70_v15_w8a16_dual_gemv_kernel<11><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 12: sm70_v15_w8a16_dual_gemv_kernel<12><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 13: sm70_v15_w8a16_dual_gemv_kernel<13><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 14: sm70_v15_w8a16_dual_gemv_kernel<14><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 15: sm70_v15_w8a16_dual_gemv_kernel<15><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
        case 16: sm70_v15_w8a16_dual_gemv_kernel<16><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, K); break;
#endif
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_triple_linear_f16(
    const void* x, const void* w0, const void* sc0, void* y0, int32_t N0,
    const void* w1, const void* sc1, void* y1, int32_t N1,
    const void* w2, const void* sc2, void* y2, int32_t N2, int32_t M, int32_t K, void* st
) {
    if (lucy_is_sm100_plus() && M == 1 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w0) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w1) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w2) & 31u) == 0)) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        dim3 b(32, 4); dim3 g(((N0 + 15) >> 4) + ((N1 + 15) >> 4) + ((N2 + 15) >> 4), 1);
        sm121_v15_w8a16_triple_gemv_256b_m1_r4_kernel<<<g, b, 0, cst>>>(
            (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
            (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1,
            (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (lucy_is_sm100_plus() && M >= 2 && M <= 8 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w0) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w1) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(w2) & 31u) == 0) && (M < 8 || lucy_sm121_m8_use_gemv())) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        dim3 b(32, 4); dim3 g(((N0 + 3) >> 2) + ((N1 + 3) >> 2) + ((N2 + 3) >> 2), 1);
        switch (M) {
            case 2: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 3: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 4: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 5: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 6: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 7: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
            case 8: sm121_v15_w8a16_triple_gemv_256b_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M >= 8 && M <= 16 && (K & 63) == 0 && (N0 + N1 + N2) >= 1024) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        int32_t gn = ((N0 + 31) >> 5) + ((N1 + 31) >> 5) + ((N2 + 31) >> 5);
        sm70_v15_w8a16_triple_wmma16_pipe_kernel<<<gn, 128, 0, cst>>>(
            (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
            (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1,
            (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, M, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
#ifdef LUCY_TARGET_SM60
    if (M >= 4 && M <= 48 && (K & 127) == 0) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        int32_t gx = ((N0 + 31) >> 5) + ((N1 + 31) >> 5) + ((N2 + 31) >> 5);
        if (M == 4) {
            sm60_v15_w8a16_triple_sx_bn32_rn2_kernel<4><<<dim3(gx, 1), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1,
                (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, M, K);
        } else if (M <= 24) {
            sm60_v15_w8a16_triple_sx_bn32_rn2_kernel<8><<<dim3(gx, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1,
                (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, M, K);
        } else {
            sm60_v15_w8a16_triple_sx_bn32_rn2_kernel<16><<<dim3(gx, (M + 15) >> 4), dim3(8, 16), 0, cst>>>(
                (const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0,
                (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1,
                (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, M, K);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 0 || M > 16 || (K & 15) != 0) {
#else
    if (M <= 0 || M > 8 || (K & 15) != 0) {
#endif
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
#ifdef LUCY_TARGET_SM60
        case 9: sm70_v15_w8a16_triple_gemv_kernel<9><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 10: sm70_v15_w8a16_triple_gemv_kernel<10><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 11: sm70_v15_w8a16_triple_gemv_kernel<11><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 12: sm70_v15_w8a16_triple_gemv_kernel<12><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 13: sm70_v15_w8a16_triple_gemv_kernel<13><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 14: sm70_v15_w8a16_triple_gemv_kernel<14><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 15: sm70_v15_w8a16_triple_gemv_kernel<15><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
        case 16: sm70_v15_w8a16_triple_gemv_kernel<16><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)w0, (const __half*)sc0, (__half*)y0, N0, (const int8_t*)w1, (const __half*)sc1, (__half*)y1, N1, (const int8_t*)w2, (const __half*)sc2, (__half*)y2, N2, K); break;
#endif
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_sh_down_gate_add_f16(
    const void* sh_g, const void* w_i8, const void* w_sc, const void* sh_gs, void* moe_io,
    int32_t M, int32_t N, int32_t K, void* st
) {
    if (M <= 0 || (K & 15) != 0) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (lucy_is_sm100_plus() && M == 1 && (K & 511) == 0 && ((reinterpret_cast<uintptr_t>(w_i8) & 15u) == 0)) {
        dim3 b(32, 4); dim3 g((N + 15) >> 4, 1);
        sm121_v15_w8a16_sh_down_gate_add_128b_m1_r4_kernel<<<g, b, 0, cst>>>(
            (const __half*)sh_g, (const int8_t*)w_i8, (const __half*)w_sc, (const __half*)sh_gs, (__half*)moe_io, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M >= 6 && M <= 64 && (K & 63) == 0) {
        dim3 gw((N + 31) >> 5, (M + 15) >> 4);
        sm70_v15_w8a16_sh_down_gate_add_wmma16_kernel<<<gw, 128, 0, cst>>>(
            (const __half*)sh_g, (const int8_t*)w_i8, (const __half*)w_sc,
            (const __half*)sh_gs, (__half*)moe_io, M, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    dim3 b(32, 4); dim3 g((N + 3) >> 2, 1);
#ifdef LUCY_TARGET_SM60
    if (M >= 4 && (K & 127) == 0) {
        if (M == 4) {
            sm60_v15_w8a16_sh_down_gate_add_sx_bn32_rn2_kernel<4><<<dim3((N + 31) >> 5, 1), dim3(8, 16), 0, cst>>>(
                (const __half*)sh_g, (const int8_t*)w_i8, (const __half*)w_sc, (const __half*)sh_gs, (__half*)moe_io, M, N, K);
        } else {
            sm60_v15_w8a16_sh_down_gate_add_sx_bn32_rn2_kernel<8><<<dim3((N + 31) >> 5, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                (const __half*)sh_g, (const int8_t*)w_i8, (const __half*)w_sc, (const __half*)sh_gs, (__half*)moe_io, M, N, K);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    for (int32_t off = 0; off < M; off += 16) {
        int32_t sub = (M - off) > 16 ? 16 : (M - off);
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
            case 9: sm70_v15_w8a16_sh_down_gate_add_kernel<9><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 10: sm70_v15_w8a16_sh_down_gate_add_kernel<10><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 11: sm70_v15_w8a16_sh_down_gate_add_kernel<11><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 12: sm70_v15_w8a16_sh_down_gate_add_kernel<12><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 13: sm70_v15_w8a16_sh_down_gate_add_kernel<13><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 14: sm70_v15_w8a16_sh_down_gate_add_kernel<14><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 15: sm70_v15_w8a16_sh_down_gate_add_kernel<15><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
            case 16: sm70_v15_w8a16_sh_down_gate_add_kernel<16><<<g, b, 0, cst>>>(p_shg, (const int8_t*)w_i8, (const __half*)w_sc, p_gs, p_io, N, K); break;
        }
    }
#else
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
#endif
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
