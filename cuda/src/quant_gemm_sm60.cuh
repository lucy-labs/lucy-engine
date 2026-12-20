#pragma once
// Unified Quantization Layer Tier-1: SM60 (Pascal P100) Zero-Scratch Native HFMA2 Tiled Engine
// Eliminates P100 2.69 GiB LM Head HBM dequantization and provides M>=9 W8A16/Int4Affine 0-scratch GEMM.
#include "quant_traits.cuh"

// Half-warp (16 lanes) per output row, 8 output rows per 128-thread CTA.
// Each k-tile (BK=128) loads X[BM][128] once into SMEM, then each lane reads 8 weights ONCE
// and reuses them across all BM tokens using native Pascal __hfma2 (or FP32 FMA on non-SM60).
template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm60_q_w8a16_hfma2_tiled_kernel(
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int tid = (int)threadIdx.y * 32 + (int)threadIdx.x;
    const int hw = tid >> 4;        // 0..7 output rows
    const int slane = tid & 15;     // 0..15 -> 8 K-elements/lane -> 128 K/tile
    const int32_t n = (int32_t)blockIdx.x * 8 + hw;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (m0 >= M) return;
    const int m_cnt = (M - m0 < BM) ? (M - m0) : BM;
    const bool n_valid = (n < N);

    __shared__ __align__(16) uint4 sh_x[BM][16];
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t* w_row = n_valid ? (w_i8 + (size_t)n * (size_t)K) : nullptr;
    for (int32_t k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < BM * 16; idx += 128) {
            const int lm = idx >> 4;
            const int lk = idx & 15;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (lm < m_cnt && (k0 + (lk << 3)) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + lm) * (size_t)K + (size_t)(k0 + (lk << 3))));
            }
            sh_x[lm][lk] = xv;
        }
        __syncthreads();

        const int32_t k_off = k0 + (slane << 3);
        if (n_valid && k_off < K) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(w_row + k_off));
            __half2 w0, w1, w2, w3;
            q_w8_unpack4_norm128_to_h2x2(raw.x, w0, w1);
            q_w8_unpack4_norm128_to_h2x2(raw.y, w2, w3);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const uint4 xv = sh_x[m][slane];
                    const __half2* hv = reinterpret_cast<const __half2*>(&xv);
#ifdef LUCY_TARGET_SM60
                    __half2 h = __hmul2(w0, hv[0]);
                    h = __hfma2(w1, hv[1], h);
                    h = __hfma2(w2, hv[2], h);
                    h = __hfma2(w3, hv[3], h);
                    const float2 hf = __half22float2(h);
                    float ps = hf.x + hf.y;
                    if (!isfinite(ps)) {
                        const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                        const float2 wf2 = __half22float2(w2), wf3 = __half22float2(w3);
                        const float2 xf0 = __half22float2(hv[0]), xf1 = __half22float2(hv[1]);
                        const float2 xf2 = __half22float2(hv[2]), xf3 = __half22float2(hv[3]);
                        ps = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                             fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                             fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                             fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                    }
                    acc[m] += ps;
#else
                    const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                    const float2 wf2 = __half22float2(w2), wf3 = __half22float2(w3);
                    const float2 xf0 = __half22float2(hv[0]), xf1 = __half22float2(hv[1]);
                    const float2 xf2 = __half22float2(hv[2]), xf3 = __half22float2(hv[3]);
                    float a = acc[m];
                    a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                    a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                    a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                    a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                    acc[m] = a;
#endif
                }
            }
        }
        __syncthreads();
    }

    const float sc = n_valid ? (__half2float(__ldg(&w_sc[n])) * 128.0f) : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (n_valid && slane == 0) {
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + m) * (size_t)N + (size_t)n, v * sc, out_scale, softcap);
            }
        }
    }
}

template <int GS, int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm60_q_int4_hfma2_tiled_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int tid = (int)threadIdx.y * 32 + (int)threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;
    const int32_t n = (int32_t)blockIdx.x * 8 + hw;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (m0 >= M) return;
    const int m_cnt = (M - m0 < BM) ? (M - m0) : BM;
    const bool n_valid = (n < N);
    const int32_t k8 = K >> 3;
    const int32_t n_groups = K / GS;
    constexpr int GS_SHIFT = (GS == 32) ? 5 : ((GS == 64) ? 6 : 7);

    __shared__ __align__(16) uint4 sh_x[BM][16];
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint32_t* qw_row = n_valid ? (qw + (size_t)n * (size_t)k8) : nullptr;
    const __half2* wm_row = n_valid ? (wmeta + (size_t)n * (size_t)n_groups) : nullptr;

    for (int32_t k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < BM * 16; idx += 128) {
            const int lm = idx >> 4;
            const int lk = idx & 15;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (lm < m_cnt && (k0 + (lk << 3)) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + lm) * (size_t)K + (size_t)(k0 + (lk << 3))));
            }
            sh_x[lm][lk] = xv;
        }
        __syncthreads();

        const int32_t k_off = k0 + (slane << 3);
        if (n_valid && k_off < K) {
            const uint32_t wword = __ldg(qw_row + (size_t)(k_off >> 3));
            const __half2 m2 = __ldg(wm_row + (size_t)(k_off >> GS_SHIFT));
            __half2 w0, w1, w2, w3;
            q_int4_unpack8_to_h2x4(wword, __low2half2(m2), __high2half2(m2), w0, w1, w2, w3);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const uint4 xv = sh_x[m][slane];
                    const __half2* hv = reinterpret_cast<const __half2*>(&xv);
#ifdef LUCY_TARGET_SM60
                    __half2 h = __hmul2(w0, hv[0]);
                    h = __hfma2(w1, hv[1], h);
                    h = __hfma2(w2, hv[2], h);
                    h = __hfma2(w3, hv[3], h);
                    const float2 hf = __half22float2(h);
                    float ps = hf.x + hf.y;
                    if (!isfinite(ps)) {
                        const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                        const float2 wf2 = __half22float2(w2), wf3 = __half22float2(w3);
                        const float2 xf0 = __half22float2(hv[0]), xf1 = __half22float2(hv[1]);
                        const float2 xf2 = __half22float2(hv[2]), xf3 = __half22float2(hv[3]);
                        ps = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                             fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                             fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                             fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                    }
                    acc[m] += ps;
#else
                    const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                    const float2 wf2 = __half22float2(w2), wf3 = __half22float2(w3);
                    const float2 xf0 = __half22float2(hv[0]), xf1 = __half22float2(hv[1]);
                    const float2 xf2 = __half22float2(hv[2]), xf3 = __half22float2(hv[3]);
                    float a = acc[m];
                    a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                    a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                    a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                    a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                    acc[m] = a;
#endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (n_valid && slane == 0) {
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + m) * (size_t)N + (size_t)n, v, out_scale, softcap);
            }
        }
    }
}

// Safe unaligned / arbitrary-K scalar fallback (F16 or F32_OUT)
template <bool F32_OUT>
__global__ void sm60_q_w8a16_scalar_fallback_kernel(
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int32_t n = (int32_t)blockIdx.x * blockDim.y + (int32_t)threadIdx.y;
    const int32_t m = (int32_t)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (n >= N || m >= M) return;
    const __half* xr = x_f16 + (size_t)m * (size_t)K;
    const int8_t* wr = w_i8 + (size_t)n * (size_t)K;
    float acc = 0.0f;
    for (int32_t k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(xr[k]), (float)wr[k], acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        const float sc = __half2float(__ldg(&w_sc[n]));
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)n, acc * sc, out_scale, softcap);
    }
}

template <bool F32_OUT>
__global__ void sm60_q_int4_scalar_fallback_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K, int32_t gs,
    float out_scale, float softcap
) {
    const int32_t n = (int32_t)blockIdx.x * blockDim.y + (int32_t)threadIdx.y;
    const int32_t m = (int32_t)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (n >= N || m >= M) return;
    const __half* xr = x_f16 + (size_t)m * (size_t)K;
    const uint32_t* qr = qw + (size_t)n * (size_t)(K >> 3);
    const __half2* mr = wmeta + (size_t)n * (size_t)(K / gs);
    float acc = 0.0f;
    for (int32_t k8 = lane; k8 < (K >> 3); k8 += 32) {
        const int32_t k_off = k8 << 3;
        const uint32_t word = qr[k8];
        const __half2 m2 = mr[k_off / gs];
        __half2 w0, w1, w2, w3;
        q_int4_unpack8_to_h2x4(word, __low2half2(m2), __high2half2(m2), w0, w1, w2, w3);
        const float2 f0 = __half22float2(w0), f1 = __half22float2(w1);
        const float2 f2 = __half22float2(w2), f3 = __half22float2(w3);
        acc = fmaf(f0.x, __half2float(xr[k_off + 0]), acc);
        acc = fmaf(f0.y, __half2float(xr[k_off + 1]), acc);
        acc = fmaf(f1.x, __half2float(xr[k_off + 2]), acc);
        acc = fmaf(f1.y, __half2float(xr[k_off + 3]), acc);
        acc = fmaf(f2.x, __half2float(xr[k_off + 4]), acc);
        acc = fmaf(f2.y, __half2float(xr[k_off + 5]), acc);
        acc = fmaf(f3.x, __half2float(xr[k_off + 6]), acc);
        acc = fmaf(f3.y, __half2float(xr[k_off + 7]), acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)n, acc, out_scale, softcap);
    }
}

// SM60 (Pascal) Grouped MXFP4 MoE fallback for v100_sm70_q_moe_mxfp4_wmma_f16 (0 spill, FP32 accumulate)
template <bool STAGE_W1>
__global__ void __launch_bounds__(128, 4)
sm60_q_moe_mxfp4_grp16_stage_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ sc_u8,
    const lucy_q_moe_grp16_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    void* __restrict__ y_out,
    int32_t N, int32_t K, float clamp_scale, int32_t max_groups
) {
    int32_t num_groups = *d_num_groups;
    if (num_groups <= 0) return;
    if (num_groups > max_groups) num_groups = max_groups;

    const int tid = (int)threadIdx.y * 32 + (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t k_blk = K >> 5;

    __shared__ lucy_q_moe_grp16_t sh_grp;

    for (int32_t gidx = (int32_t)blockIdx.y; gidx < num_groups; gidx += (int32_t)gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int32_t cnt = (sh_grp.count < 0) ? 0 : ((sh_grp.count > 16) ? 16 : sh_grp.count);
        if (cnt > 0 && sh_grp.le >= 0 && row < N) {
            const size_t ridx = (size_t)sh_grp.le * (size_t)N + (size_t)row;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_u8 + ridx * (size_t)(K >> 1));
            const uint8_t* s_row = sc_u8 + ridx * (size_t)k_blk;
            float acc[16];
            #pragma unroll
            for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

            for (int32_t g = lane; g < k_blk; g += 32) {
                const uint8_t eb = __ldg(s_row + g);
                if (eb == 255u) continue;
                const float sc = (eb == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)eb << 23);
                const uint4 q4 = __ldg(w_u4 + g);
                const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
                float bdot[16];
                #pragma unroll
                for (int c = 0; c < 16; ++c) bdot[c] = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    __half2 h0, h1, h2, h3;
                    q_mxfp4x4_e2m1_to_h2x2(qw[b] & 0xFFFFu, h0, h1);
                    q_mxfp4x4_e2m1_to_h2x2(qw[b] >> 16,     h2, h3);
                    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    const int32_t k_off = (g << 5) + (b << 3);
                    for (int c = 0; c < cnt; ++c) {
                        const int32_t xr = STAGE_W1 ? sh_grp.tok[c] : sh_grp.slot[c];
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)xr * (size_t)K + (size_t)k_off));
                        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                        const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                        float s = bdot[c];
                        s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
                        s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
                        s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
                        s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
                        bdot[c] = s;
                    }
                }
                for (int c = 0; c < cnt; ++c) acc[c] = fmaf(bdot[c], sc, acc[c]);
            }
            for (int c = 0; c < cnt; ++c) {
                float v = acc[c];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    const size_t oidx = (size_t)sh_grp.slot[c] * (size_t)N + (size_t)row;
                    if (STAGE_W1) {
                        static_cast<__half*>(y_out)[oidx] = __float2half(q_clamped_relu2_f32(v, clamp_scale));
                    } else {
                        static_cast<float*>(y_out)[oidx] = v;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---- Tier-2 SM60 FP8 E4M3 4-mode Tiled GEMV/GEMM (BM=8, 0-scratch, fixes P100 M=2..127 P0!) ----
template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm60_q_fp8_tiled_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    float scale_scalar, int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* __restrict__ y_out, int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int lane = (int)threadIdx.x;
    const int wid = (int)threadIdx.y;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (row >= N || m0 >= M) return;
    const int32_t m_cnt = (M - m0 < BM) ? (M - m0) : BM;
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const uint8_t* w_row = w_fp8 + (size_t)row * (size_t)K;
    const bool vec4 = ((((uintptr_t)w_row) & 3u) == 0u) && ((K & 3) == 0);

    float tot[BM];
    #pragma unroll
    for (int i = 0; i < BM; ++i) tot[i] = 0.0f;

    for (int32_t kb = 0; kb < n_kblk; ++kb) {
        const int32_t k0 = kb * k_step;
        const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
        float blk[BM];
        #pragma unroll
        for (int i = 0; i < BM; ++i) blk[i] = 0.0f;
        if (vec4 && ((k0 & 3) == 0) && ((k1 & 3) == 0)) {
            for (int32_t k = k0 + lane * 4; k < k1; k += 128) {
                uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(w_row + k));
                __half2 h01, h23;
                q_fp8x4_e4m3_to_biased_h2x2(w4, h01, h23);
                float2 wf0 = __half22float2(h01), wf1 = __half22float2(h23);
                #pragma unroll
                for (int i = 0; i < BM; ++i) {
                    if (i < m_cnt) {
                        const __half* xp = x_f16 + (size_t)(m0 + i) * (size_t)K + (size_t)k;
                        blk[i] = fmaf(wf0.x, __half2float(__ldg(xp)),
                                 fmaf(wf0.y, __half2float(__ldg(xp + 1)),
                                 fmaf(wf1.x, __half2float(__ldg(xp + 2)),
                                 fmaf(wf1.y, __half2float(__ldg(xp + 3)), blk[i]))));
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < BM; ++i) blk[i] *= 256.0f;
        } else {
            for (int32_t k = k0 + lane; k < k1; k += 32) {
                const float wv = q_fp8_e4m3_to_f32(__ldg(w_row + k));
                #pragma unroll
                for (int i = 0; i < BM; ++i) {
                    if (i < m_cnt) blk[i] = fmaf(wv, __half2float(__ldg(x_f16 + (size_t)(m0 + i) * (size_t)K + (size_t)k)), blk[i]);
                }
            }
        }
        const float sc = q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, row, kb, blk_n, n_kblk);
        #pragma unroll
        for (int i = 0; i < BM; ++i) {
            if (i < m_cnt) {
                float v = blk[i];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0) tot[i] = fmaf(v, sc, tot[i]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < BM; ++i) {
            if (i < m_cnt) {
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + i) * (size_t)N + (size_t)row, tot[i], out_scale, softcap);
            }
        }
    }
}

// ---- Tier-2 SM60 NVFP4 E2M1 Tiled GEMV/GEMM (BM=8, 2^-4 x16 exact shift, fixes P100 M=2..127 P0!) ----
template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm60_q_nvfp4_tiled_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s8_e4m3,
    float scale_2,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int lane = (int)threadIdx.x;
    const int wid = (int)threadIdx.y;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (row >= N || m0 >= M) return;
    const int32_t m_cnt = (M - m0 < BM) ? (M - m0) : BM;
    const int32_t k16 = K >> 4;
    const uint8_t* w_row = w_u8 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* s_row = s8_e4m3 + (size_t)row * (size_t)k16;

    float acc[BM];
    #pragma unroll
    for (int i = 0; i < BM; ++i) acc[i] = 0.0f;

    for (int32_t g = lane; g < k16; g += 32) {
        const __half2 sc2 = q_fp8_e4m3_to_shift4_h2(__ldg(s_row + g));
        const uint8_t* wp = w_row + (size_t)g * 8u;
        uint32_t w0 = q_load_u32_safe(wp);
        uint32_t w1 = q_load_u32_safe(wp + 4);
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        q_mxfp4x4_e2m1_to_h2x2(w0 & 0xFFFFu, h0, h1);
        q_mxfp4x4_e2m1_to_h2x2(w0 >> 16,     h2, h3);
        q_mxfp4x4_e2m1_to_h2x2(w1 & 0xFFFFu, h4, h5);
        q_mxfp4x4_e2m1_to_h2x2(w1 >> 16,     h6, h7);
        const __half2 hs[8] = {
            __hmul2(h0, sc2), __hmul2(h1, sc2), __hmul2(h2, sc2), __hmul2(h3, sc2),
            __hmul2(h4, sc2), __hmul2(h5, sc2), __hmul2(h6, sc2), __hmul2(h7, sc2)
        };
        #pragma unroll
        for (int i = 0; i < BM; ++i) {
            if (i < m_cnt) {
                const __half* xp = x_f16 + (size_t)(m0 + i) * (size_t)K + (size_t)g * 16u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 wf = __half22float2(hs[j]);
                    acc[i] = fmaf(wf.x, __half2float(__ldg(xp + 2 * j)),
                             fmaf(wf.y, __half2float(__ldg(xp + 2 * j + 1)), acc[i]));
                }
            }
        }
    }
    const float epi_sc = scale_2 * 16.0f;
    #pragma unroll
    for (int i = 0; i < BM; ++i) {
        if (i < m_cnt) {
            float v = acc[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + i) * (size_t)N + (size_t)row, v * epi_sc, out_scale, softcap);
            }
        }
    }
}

// ---- Tier-2 SM60 Grouped FP8 Block MoE Fallback ----
__global__ void __launch_bounds__(128, 4)
sm60_q_moe_fp8_block_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    int32_t scale_mode,
    const lucy_q_moe_grp16_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16,
    int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, int32_t max_groups
) {
    int32_t num_groups = *d_num_groups;
    if (num_groups <= 0) return;
    if (num_groups > max_groups) num_groups = max_groups;
    const int lane = (int)threadIdx.x;
    const int wid = (int)threadIdx.y;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const int32_t n_nblk = (scale_mode >= 2 && blk_n > 0) ? ((N + blk_n - 1) / blk_n) : N;
    __shared__ lucy_q_moe_grp16_t sh_grp;

    for (int32_t gidx = (int32_t)blockIdx.y; gidx < num_groups; gidx += (int32_t)gridDim.y) {
        if (wid == 0 && lane == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int32_t cnt = (sh_grp.count < 0) ? 0 : ((sh_grp.count > 16) ? 16 : sh_grp.count);
        if (cnt > 0 && sh_grp.le >= 0 && row < N) {
            const uint8_t* w_row = w_fp8 + ((size_t)sh_grp.le * (size_t)N + (size_t)row) * (size_t)K;
            const void* e_sc_ptr = scale_ptr;
            if (scale_ptr) {
                if (scale_mode == 1) e_sc_ptr = static_cast<const float*>(scale_ptr) + (size_t)sh_grp.le * (size_t)N;
                else if (scale_mode == 2) e_sc_ptr = static_cast<const float*>(scale_ptr) + (size_t)sh_grp.le * (size_t)n_nblk * (size_t)n_kblk;
                else if (scale_mode == 3) e_sc_ptr = static_cast<const uint8_t*>(scale_ptr) + (size_t)sh_grp.le * (size_t)n_nblk * (size_t)n_kblk;
            }
            for (int32_t i = 0; i < cnt; ++i) {
                const __half* xr = x_f16 + (size_t)sh_grp.tok[i] * (size_t)K;
                float total = 0.0f;
                for (int32_t kb = 0; kb < n_kblk; ++kb) {
                    const int32_t k0 = kb * k_step;
                    const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
                    float blk = 0.0f;
                    for (int32_t k = k0 + lane; k < k1; k += 32) {
                        blk = fmaf(q_fp8_e4m3_to_f32(__ldg(w_row + k)), __half2float(__ldg(xr + k)), blk);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) blk += __shfl_xor_sync(0xffffffffu, blk, off);
                    if (lane == 0) {
                        total = fmaf(blk, q_fp8_load_scale(e_sc_ptr, 1.0f, scale_mode, row, kb, blk_n, n_kblk), total);
                    }
                }
                if (lane == 0) {
                    y_f16[(size_t)sh_grp.slot[i] * (size_t)N + (size_t)row] = __float2half(total);
                }
            }
        }
        __syncthreads();
    }
}
