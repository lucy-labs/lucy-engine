#pragma once
// Muse-Glimmer-1.5-30B (QAD fractional_q4 + Gated SWA/NoPE MQA + DFlash-2) SM70/SM60 kernels
#include "lucy_ptx_common.cuh"
#include <cublas_v2.h>
#include <mutex>

struct MgThreadCublas {
    cublasHandle_t h[16] = {nullptr};
    cudaStream_t last_st[16] = {nullptr};
    bool st_set[16] = {false};
    ~MgThreadCublas() {
        for (int d = 0; d < 16; ++d) {
            if (h[d]) {
                cublasDestroy(h[d]);
                h[d] = nullptr;
            }
        }
    }
};

static inline cublasHandle_t mg_get_cublas(int dev, cudaStream_t st) {
    if (dev < 0 || dev >= 16) return nullptr;
    thread_local MgThreadCublas tl;
    if (!tl.h[dev]) {
        if (cublasCreate(&tl.h[dev]) != CUBLAS_STATUS_SUCCESS) return nullptr;
#ifndef LUCY_TARGET_SM60
        if (cublasSetMathMode(tl.h[dev], CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(tl.h[dev]);
            tl.h[dev] = nullptr;
            return nullptr;
        }
#endif
        tl.st_set[dev] = false;
    }
    if (!tl.st_set[dev] || tl.last_st[dev] != st) {
        if (cublasSetStream(tl.h[dev], st) != CUBLAS_STATUS_SUCCESS) return nullptr;
        tl.last_st[dev] = st;
        tl.st_set[dev] = true;
    }
    return tl.h[dev];
}

__global__ void sm70_mg_scale_softcap_f32_kernel(
    float* __restrict__ y, int64_t total, float out_scale, float softcap
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = y[i] * out_scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    y[i] = v;
}

// Unpack 8x uint4 codes packed in u32 (byte j: lo4=q[j], hi4=q[4+j], q in 0..15)
// into 4x __half2 weights w = q * scale + bias (where bias = offset * scale).
// Uses native IEEE-754 0x6400 bit-trick + sm_50+ prmt/lop3 (works natively on sm_60 & sm_70+).
__device__ __forceinline__ void mg_fq4_unpack8_to_h2x4(
    uint32_t u, __half2 sc2, __half2 bias2,
    __half2& w01, __half2& w23, __half2& w45, __half2& w67
) {
    const __half2 neg1024 = __float2half2_rn(-1024.0f);
    uint32_t u01 = ptx_prmt_b32(u, 0u, 0x4140u);
    uint32_t u23 = ptx_prmt_b32(u, 0u, 0x4342u);
    uint32_t h01 = ptx_lop3_b32<0xEA>(u01, 0x000F000Fu, 0x64006400u);
    uint32_t h23 = ptx_lop3_b32<0xEA>(u23, 0x000F000Fu, 0x64006400u);
    uint32_t h45 = ptx_lop3_b32<0xEA>(u01 >> 4, 0x000F000Fu, 0x64006400u);
    uint32_t h67 = ptx_lop3_b32<0xEA>(u23 >> 4, 0x000F000Fu, 0x64006400u);
    w01 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h01), neg1024), sc2, bias2);
    w23 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h23), neg1024), sc2, bias2);
    w45 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h45), neg1024), sc2, bias2);
    w67 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h67), neg1024), sc2, bias2);
}

// Multi-token W4A16 native HFMA2 GEMV (1 warp = 1 output row n, 4 warps/block)
// Works identically at full HBM2 bandwidth on both V100 (sm_70) and P100 (sm_60).
template <int TM, bool F32_OUT>
__global__ void sm70_mg_fq4_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M_actual, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k32 = K >> 5;
    const int32_t kg = K >> 7;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(qw + (size_t)n * (K >> 3));
    const __half2* wm_row = wmeta + (size_t)n * kg;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();
    for (int32_t b = lane; b < k32; b += 32) {
        uint4 wu = lucy_ld_stream_v4_u32(&w_u4[b], l2_pol);
        __half2 m2 = __ldg(&wm_row[b >> 2]);
        __half2 sc2 = __low2half2(m2);
        __half2 bias2 = __high2half2(m2);
        const uint32_t words[4] = {wu.x, wu.y, wu.z, wu.w};
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            __half2 w0, w1, w2, w3;
            mg_fq4_unpack8_to_h2x4(words[s4], sc2, bias2, w0, w1, w2, w3);
#ifdef LUCY_TARGET_SM60
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < M_actual) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_f16 + (size_t)m * K + ((size_t)b << 5));
                    uint4 xv = __ldg(&x_u4[s4]);
                    const __half2* hv = reinterpret_cast<const __half2*>(&xv);
                    __half2 h = __hmul2(w0, hv[0]);
                    h = __hfma2(w1, hv[1], h);
                    h = __hfma2(w2, hv[2], h);
                    h = __hfma2(w3, hv[3], h);
                    float2 hf = __half22float2(h);
                    acc[m] += hf.x + hf.y;
                }
            }
#else
            float2 wf0 = __half22float2(w0);
            float2 wf1 = __half22float2(w1);
            float2 wf2 = __half22float2(w2);
            float2 wf3 = __half22float2(w3);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < M_actual) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_f16 + (size_t)m * K + ((size_t)b << 5));
                    uint4 xv = __ldg(&x_u4[s4]);
                    const __half2* hv = reinterpret_cast<const __half2*>(&xv);
                    float2 xf0 = __half22float2(hv[0]);
                    float2 xf1 = __half22float2(hv[1]);
                    float2 xf2 = __half22float2(hv[2]);
                    float2 xf3 = __half22float2(hv[3]);
                    float a = acc[m];
                    a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                    a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                    a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                    a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                    acc[m] = a;
                }
            }
#endif
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        if (m < M_actual) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if (F32_OUT) {
                    v *= out_scale;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    static_cast<float*>(y_out)[(size_t)m * N + n] = v;
                } else {
                    static_cast<__half*>(y_out)[(size_t)m * N + n] = __float2half(v);
                }
            }
        }
    }
}

#ifdef LUCY_NO_WMMA
// Pascal sm_60 high-throughput fused FQ4 -> native __hfma2 tiled kernel (zero HBM dequant scratch!).
// 4 warps (128 threads) = 8 half-warps (BN=8 output rows), BK=128 (matches FQ4 group size=128),
// BM=8 or 16 tokens cached in 2-4 KB shared memory -> high SM occupancy & 1x FQ4 HBM read per BM tokens!
template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm60_mg_fq4_hfma2_tiled_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    const int32_t m_rem = M - m0;
    if (m_rem <= 0) return;
    const int32_t m_cnt = (m_rem < BM) ? m_rem : BM;
    const int32_t tid = threadIdx.y * 32 + threadIdx.x;
    const int32_t sub_id = tid >> 4;   // 0..7 -> 8 output rows per CTA
    const int32_t slane = tid & 15;    // 0..15 -> 8 K-elems per lane (16*8 = 128 = BK)
    const int32_t n = (int32_t)blockIdx.x * 8 + sub_id;
    const bool n_valid = (n < N);
    const int32_t kg = K >> 7;
    const uint32_t* qw_row = n_valid ? (qw + (size_t)n * (size_t)(K >> 3)) : qw;
    const __half2* wm_row = n_valid ? (wmeta + (size_t)n * (size_t)kg) : wmeta;

    __shared__ uint4 sh_x[BM][16];
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int32_t g = 0; g < kg; ++g) {
        const size_t k_off = (size_t)g << 7;
        #pragma unroll
        for (int idx = tid; idx < BM * 16; idx += 128) {
            int lm = idx >> 4;
            int lk = idx & 15;
            if (lm < m_cnt) {
                const uint4* xr = reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + lm) * (size_t)K + k_off);
                sh_x[lm][lk] = __ldg(xr + lk);
            }
        }
        __syncthreads();
        if (n_valid) {
            uint32_t wword = __ldg(qw_row + (size_t)g * 16 + slane);
            __half2 m2 = __ldg(wm_row + g);
            __half2 sc2 = __low2half2(m2);
            __half2 bias2 = __high2half2(m2);
            __half2 w0, w1, w2, w3;
            mg_fq4_unpack8_to_h2x4(wword, sc2, bias2, w0, w1, w2, w3);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    uint4 xv = sh_x[m][slane];
                    const __half2* hv = reinterpret_cast<const __half2*>(&xv);
#ifdef LUCY_TARGET_SM60
                    __half2 h = __hmul2(w0, hv[0]);
                    h = __hfma2(w1, hv[1], h);
                    h = __hfma2(w2, hv[2], h);
                    h = __hfma2(w3, hv[3], h);
                    float2 hf = __half22float2(h);
                    acc[m] += hf.x + hf.y;
#else
                    float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                    float2 wf2 = __half22float2(w2), wf3 = __half22float2(w3);
                    float2 xf0 = __half22float2(hv[0]), xf1 = __half22float2(hv[1]);
                    float2 xf2 = __half22float2(hv[2]), xf3 = __half22float2(hv[3]);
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
                if (F32_OUT) {
                    v *= out_scale;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    static_cast<float*>(y_out)[(size_t)(m0 + m) * (size_t)N + (size_t)n] = v;
                } else {
                    static_cast<__half*>(y_out)[(size_t)(m0 + m) * (size_t)N + (size_t)n] = __float2half(v);
                }
            }
        }
    }
}
#endif

#ifndef LUCY_NO_WMMA
// High-throughput 1-pass pipelined Marlin PTX FQ4 -> FP16 WMMA for M = 5..32
// (BM=16, BN=32, BK=128, 4 warps = 128 threads, 13.0 KB smem -> 4 blocks/SM, 128-bit uint4 weight loads).
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_mg_fq4_wmma_m16_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = blockIdx.x << 5;
    const int32_t m0 = blockIdx.y << 4;
    if (n0 >= N || m0 >= M) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int ks_base = wk << 6;
    const int32_t kg = K >> 7;
    const int32_t k32 = K >> 5;
    const int32_t m_lim = (M - m0) < 16 ? (M - m0) : 16;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[16][136];
            __half B[32][136];
        } ab;
        float C[2][2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int r_b = tid >> 2;
    const int c4 = tid & 3;
    const int32_t n_b = n0 + r_b;
    const bool b_ok = (n_b < N);
    const uint4* qw4 = reinterpret_cast<const uint4*>(qw) + (size_t)(b_ok ? n_b : 0) * k32 + c4;
    const __half2* wm_p = wmeta + (size_t)(b_ok ? n_b : 0) * kg;

    const int ra0 = tid >> 4;
    const int ca0 = (tid & 15) << 3;
    const int ra1 = (tid + 128) >> 4;
    const bool a0_ok = (ra0 < m_lim);
    const bool a1_ok = (ra1 < m_lim);
    const __half* xa0 = x_f16 + (size_t)(a0_ok ? (m0 + ra0) : 0) * K + ca0;
    const __half* xa1 = x_f16 + (size_t)(a1_ok ? (m0 + ra1) : 0) * K + ca0;

    if (kg > 0) {
        uint4 xv0 = a0_ok ? __ldg(reinterpret_cast<const uint4*>(xa0)) : make_uint4(0, 0, 0, 0);
        uint4 xv1 = a1_ok ? __ldg(reinterpret_cast<const uint4*>(xa1)) : make_uint4(0, 0, 0, 0);
        uint4 wu = b_ok ? lucy_ld_stream_v4_u32(qw4, l2_pol) : make_uint4(0, 0, 0, 0);
        uint32_t mraw = ((c4 == 0) && b_ok) ? *reinterpret_cast<const uint32_t*>(wm_p) : 0u;
        for (int32_t g = 0; g < kg; ++g) {
            *reinterpret_cast<uint4*>(&sm.ab.A[ra0][ca0]) = xv0;
            *reinterpret_cast<uint4*>(&sm.ab.A[ra1][ca0]) = xv1;
            uint32_t mb = __shfl_sync(0xFFFFFFFFu, mraw, lane & ~3);
            __half2 m2 = *reinterpret_cast<const __half2*>(&mb);
            __half2 sc2 = __low2half2(m2);
            __half2 bias2 = __high2half2(m2);
            const uint32_t ws[4] = {wu.x, wu.y, wu.z, wu.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                __half2 w01, w23, w45, w67;
                if (b_ok) {
                    mg_fq4_unpack8_to_h2x4(ws[s], sc2, bias2, w01, w23, w45, w67);
                } else {
                    w01 = __float2half2_rn(0.0f); w23 = w01; w45 = w01; w67 = w01;
                }
                *reinterpret_cast<uint4*>(&sm.ab.B[r_b][(c4 * 4 + s) << 3]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&w01),
                    *reinterpret_cast<const uint32_t*>(&w23),
                    *reinterpret_cast<const uint32_t*>(&w45),
                    *reinterpret_cast<const uint32_t*>(&w67));
            }
            __syncthreads();
            if (g + 1 < kg) {
                const int32_t ng = g + 1;
                const int32_t nk0 = ng << 7;
                if (a0_ok) xv0 = __ldg(reinterpret_cast<const uint4*>(xa0 + nk0));
                if (a1_ok) xv1 = __ldg(reinterpret_cast<const uint4*>(xa1 + nk0));
                if (b_ok) wu = lucy_ld_stream_v4_u32(qw4 + (size_t)ng * 4, l2_pol);
                if ((c4 == 0) && b_ok) mraw = *reinterpret_cast<const uint32_t*>(wm_p + ng);
            }
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[0][ks_base + ks], 136);
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks_base + ks], 136);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    if (wk == 0) {
        int r_base = lane >> 1;
        int c_base = (lane & 1) << 3;
        int32_t nb = n0 + wn * 16 + c_base;
        if (r_base < m_lim) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t n = nb + j;
                if (n < N) {
                    float v = sm.C[0][wn][r_base][c_base + j] + sm.C[1][wn][r_base][c_base + j];
                    if (F32_OUT) {
                        v *= out_scale;
                        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                        static_cast<float*>(y_out)[(size_t)(m0 + r_base) * N + n] = v;
                    } else {
                        static_cast<__half*>(y_out)[(size_t)(m0 + r_base) * N + n] = __float2half(v);
                    }
                }
            }
        }
    }
}

// High-batch 1-pass pipelined Marlin PTX FQ4 -> FP16 WMMA for M = 17..64
// (BM=32, BN=32, BK=128, 4 warps = 2x2 tiles of 16x16, 17.4 KB smem -> 4 blocks/SM,
//  zero K-split smem reduction, 2x weight reuse vs BM=16, 4.5x less HBM vs dequant+cuBLAS).
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_mg_fq4_wmma_m32_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = blockIdx.x << 5;
    const int32_t m0 = blockIdx.y << 5;
    if (n0 >= N || m0 >= M) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int32_t kg = K >> 7;
    const int32_t k32 = K >> 5;
    const int32_t m_lim = (M - m0) < 32 ? (M - m0) : 32;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[32][136];
            __half B[32][136];
        } ab;
        float C[2][2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int r_b = tid >> 2;
    const int c4 = tid & 3;
    const int32_t n_b = n0 + r_b;
    const bool b_ok = (n_b < N);
    const uint4* qw4 = reinterpret_cast<const uint4*>(qw) + (size_t)(b_ok ? n_b : 0) * k32 + c4;
    const __half2* wm_p = wmeta + (size_t)(b_ok ? n_b : 0) * kg;

    const int ra0 = tid >> 4;
    const int ca = (tid & 15) << 3;
    const int ra1 = ra0 + 8;
    const int ra2 = ra0 + 16;
    const int ra3 = ra0 + 24;
    const bool a0_ok = (ra0 < m_lim);
    const bool a1_ok = (ra1 < m_lim);
    const bool a2_ok = (ra2 < m_lim);
    const bool a3_ok = (ra3 < m_lim);
    const __half* xa0 = x_f16 + (size_t)(a0_ok ? (m0 + ra0) : 0) * K + ca;
    const __half* xa1 = x_f16 + (size_t)(a1_ok ? (m0 + ra1) : 0) * K + ca;
    const __half* xa2 = x_f16 + (size_t)(a2_ok ? (m0 + ra2) : 0) * K + ca;
    const __half* xa3 = x_f16 + (size_t)(a3_ok ? (m0 + ra3) : 0) * K + ca;

    if (kg > 0) {
        uint4 xv0 = a0_ok ? __ldg(reinterpret_cast<const uint4*>(xa0)) : make_uint4(0, 0, 0, 0);
        uint4 xv1 = a1_ok ? __ldg(reinterpret_cast<const uint4*>(xa1)) : make_uint4(0, 0, 0, 0);
        uint4 xv2 = a2_ok ? __ldg(reinterpret_cast<const uint4*>(xa2)) : make_uint4(0, 0, 0, 0);
        uint4 xv3 = a3_ok ? __ldg(reinterpret_cast<const uint4*>(xa3)) : make_uint4(0, 0, 0, 0);
        uint4 wu = b_ok ? lucy_ld_stream_v4_u32(qw4, l2_pol) : make_uint4(0, 0, 0, 0);
        uint32_t mraw = ((c4 == 0) && b_ok) ? *reinterpret_cast<const uint32_t*>(wm_p) : 0u;
        for (int32_t g = 0; g < kg; ++g) {
            *reinterpret_cast<uint4*>(&sm.ab.A[ra0][ca]) = xv0;
            *reinterpret_cast<uint4*>(&sm.ab.A[ra1][ca]) = xv1;
            *reinterpret_cast<uint4*>(&sm.ab.A[ra2][ca]) = xv2;
            *reinterpret_cast<uint4*>(&sm.ab.A[ra3][ca]) = xv3;
            uint32_t mb = __shfl_sync(0xFFFFFFFFu, mraw, lane & ~3);
            __half2 m2 = *reinterpret_cast<const __half2*>(&mb);
            __half2 sc2 = __low2half2(m2);
            __half2 bias2 = __high2half2(m2);
            const uint32_t ws[4] = {wu.x, wu.y, wu.z, wu.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                __half2 w01, w23, w45, w67;
                if (b_ok) {
                    mg_fq4_unpack8_to_h2x4(ws[s], sc2, bias2, w01, w23, w45, w67);
                } else {
                    w01 = __float2half2_rn(0.0f); w23 = w01; w45 = w01; w67 = w01;
                }
                *reinterpret_cast<uint4*>(&sm.ab.B[r_b][(c4 * 4 + s) << 3]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&w01),
                    *reinterpret_cast<const uint32_t*>(&w23),
                    *reinterpret_cast<const uint32_t*>(&w45),
                    *reinterpret_cast<const uint32_t*>(&w67));
            }
            __syncthreads();
            if (g + 1 < kg) {
                const int32_t ng = g + 1;
                const int32_t nk0 = ng << 7;
                if (a0_ok) xv0 = __ldg(reinterpret_cast<const uint4*>(xa0 + nk0));
                if (a1_ok) xv1 = __ldg(reinterpret_cast<const uint4*>(xa1 + nk0));
                if (a2_ok) xv2 = __ldg(reinterpret_cast<const uint4*>(xa2 + nk0));
                if (a3_ok) xv3 = __ldg(reinterpret_cast<const uint4*>(xa3 + nk0));
                if (b_ok) wu = lucy_ld_stream_v4_u32(qw4 + (size_t)ng * 4, l2_pol);
                if ((c4 == 0) && b_ok) mraw = *reinterpret_cast<const uint32_t*>(wm_p + ng);
            }
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wm][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncwarp();
    int r_base = lane >> 1;
    int c_base = (lane & 1) << 3;
    int32_t row = m0 + wm * 16 + r_base;
    int32_t nb = n0 + wn * 16 + c_base;
    if (row < M) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t n = nb + j;
            if (n < N) {
                float v = sm.C[wm][wn][r_base][c_base + j];
                if (F32_OUT) {
                    v *= out_scale;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    static_cast<float*>(y_out)[(size_t)row * N + n] = v;
                } else {
                    static_cast<__half*>(y_out)[(size_t)row * N + n] = __float2half(v);
                }
            }
        }
    }
}
#endif

__global__ void sm70_mg_fq4_dequant_f16_kernel(
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    __half* __restrict__ w_out,
    int32_t N, int32_t K
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t k8 = K >> 3;
    const int64_t total = (int64_t)N * (int64_t)k8;
    if (idx >= total) return;
    const int32_t n = (int32_t)(idx / k8);
    const int32_t p = (int32_t)(idx - (int64_t)n * k8);
    const int32_t g = p >> 4;
    const int32_t kg = K >> 7;
    __half2 m2 = __ldg(&wmeta[(size_t)n * kg + g]);
    __half2 w01, w23, w45, w67;
    mg_fq4_unpack8_to_h2x4(qw[idx], __low2half2(m2), __high2half2(m2), w01, w23, w45, w67);
    uint4 out_v = make_uint4(
        *reinterpret_cast<const uint32_t*>(&w01),
        *reinterpret_cast<const uint32_t*>(&w23),
        *reinterpret_cast<const uint32_t*>(&w45),
        *reinterpret_cast<const uint32_t*>(&w67));
    reinterpret_cast<uint4*>(w_out)[idx] = out_v;
}

// Embedding lookup directly from FQ4 table: emits raw (for DFlash-2) and weightless-RMSNorm (for target).
__global__ void sm70_mg_fq4_embed_lookup_kernel(
    const int32_t* __restrict__ d_tok_ids,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    __half* __restrict__ out_raw,
    __half* __restrict__ out_normed,
    int32_t M, int32_t vocab_size, int32_t H, float eps
) {
    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (m >= M) return;
    int32_t tok = d_tok_ids[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const int32_t k8 = H >> 3;
    const int32_t kg = H >> 7;
    const uint32_t* qrow = qw + (size_t)tok * k8;
    const __half2* mrow = wmeta + (size_t)tok * kg;
    __half* dst_raw = out_raw ? (out_raw + (size_t)m * H) : nullptr;
    __half* dst_nrm = out_normed ? (out_normed + (size_t)m * H) : nullptr;
    __half* tmp_dst = dst_raw ? dst_raw : dst_nrm;

    float sq = 0.0f;
    for (int32_t p = tid; p < k8; p += blockDim.x) {
        __half2 m2 = __ldg(&mrow[p >> 4]);
        __half2 w01, w23, w45, w67;
        mg_fq4_unpack8_to_h2x4(qrow[p], __low2half2(m2), __high2half2(m2), w01, w23, w45, w67);
        if (tmp_dst) {
            uint4 v = make_uint4(
                *reinterpret_cast<const uint32_t*>(&w01),
                *reinterpret_cast<const uint32_t*>(&w23),
                *reinterpret_cast<const uint32_t*>(&w45),
                *reinterpret_cast<const uint32_t*>(&w67));
            reinterpret_cast<uint4*>(tmp_dst)[p] = v;
        }
        if (dst_nrm) {
            float2 f0 = __half22float2(w01), f1 = __half22float2(w23);
            float2 f2 = __half22float2(w45), f3 = __half22float2(w67);
            sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        }
    }
    if (!dst_nrm) return;
    __shared__ float s_red[8];
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int32_t d = tid; d < H; d += blockDim.x) {
        dst_nrm[d] = __float2half(__half2float(tmp_dst[d]) * inv);
    }
}

__global__ void sm70_mg_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x_f32,
    const __half* __restrict__ w_f16,
    __half* __restrict__ y_f16,
    int32_t M, int32_t H, float eps
) {
    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (m >= M) return;
    const float* xrow = x_f32 + (size_t)m * H;
    __half* yrow = y_f16 + (size_t)m * H;
    float sq = 0.0f;
    for (int32_t d = tid; d < H; d += blockDim.x) {
        float v = xrow[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[8];
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int32_t d = tid; d < H; d += blockDim.x) {
        yrow[d] = __float2half(xrow[d] * inv * __half2float(w_f16[d]));
    }
}

__global__ void sm70_mg_post_norm_add_f16_to_f32_kernel(
    const __half* __restrict__ branch_f16,
    const __half* __restrict__ w_f16,
    float* __restrict__ res_f32,
    int32_t M, int32_t H, float eps
) {
    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (m >= M) return;
    const __half* brow = branch_f16 + (size_t)m * H;
    float* rrow = res_f32 + (size_t)m * H;
    float sq = 0.0f;
    for (int32_t d = tid; d < H; d += blockDim.x) {
        float v = __half2float(brow[d]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[8];
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int32_t d = tid; d < H; d += blockDim.x) {
        rrow[d] += __half2float(brow[d]) * inv * __half2float(w_f16[d]);
    }
}

__global__ void sm70_mg_f32_to_f16_tap_kernel(
    const float* __restrict__ src_f32,
    __half* __restrict__ dst_tap_f16,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (m >= M || d >= H) return;
    dst_tap_f16[((size_t)m * n_taps + tap_idx) * H + d] = __float2half(src_f32[(size_t)m * H + d]);
}

// Fused weightless QK-Norm (Q * qk_scale, K * 1.0) + optional HF half-split RoPE + KV cache write.
// blockIdx.x in [0..n_qh-1]: Q heads (in-place); blockIdx.x == n_qh: K + V (1 local KV head -> cache).
__global__ void sm70_mg_qk_norm_rope_kv_write_kernel(
    __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps
) {
    const int32_t bh = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (m >= M || tid >= hd) return;
    const int32_t base_pos = d_pos ? *d_pos : pos_fallback;
    const int32_t pos = base_pos + m;
    const bool is_k = (bh == n_qh);
    const __half* src_row = is_k
        ? (k_f16 + (size_t)m * hd)
        : (q_f16 + ((size_t)m * n_qh + bh) * hd);
    float v = __half2float(src_row[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)hd + eps) * (is_k ? 1.0f : qk_scale);
    }
    __syncthreads();
    float nv = v * s_red[0];
    if (use_rope) {
        s_buf[tid] = nv;
        __syncthreads();
        int32_t half_d = hd >> 1;
        int32_t pair = (tid < half_d) ? tid : (tid - half_d);
        double angle = (double)pos / pow((double)theta, (double)(2 * pair) / (double)hd);
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        float c = (float)c_d, s = (float)s_d;
        nv = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    }
    if (is_k) {
        int32_t slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        k_cache[(size_t)slot * hd + tid] = __float2half(nv);
        v_cache[(size_t)slot * hd + tid] = v_f16[(size_t)m * hd + tid];
    } else {
        q_f16[((size_t)m * n_qh + bh) * hd + tid] = __float2half(nv);
    }
}

// Fused 8:1 local MQA Causal/SWA Attention + Sigmoid Attention Output Gate.
// 8 warps/block (256 threads), each warp holds hd=128 (4 dims/lane) and scans keys strided by 8.
__global__ void sm70_mg_mqa_attn_gated_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_pos,
    int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd,
    int32_t sliding_window, int32_t ring_cap
) {
    const int32_t h = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (h >= n_qh || m >= M) return;

    const int32_t base_pos = d_pos ? *d_pos : pos_fallback;
    const int32_t k_end = base_pos + m;
    const int32_t k_start = (sliding_window > 0 && (k_end + 1) > sliding_window)
        ? (k_end + 1 - sliding_window) : 0;

    const float scale = rsqrtf((float)hd);
    const __half* qrow = q_f16 + ((size_t)m * n_qh + h) * hd;
    const int32_t d0 = lane * 4;
    float q0 = __half2float(qrow[d0 + 0]) * scale;
    float q1 = __half2float(qrow[d0 + 1]) * scale;
    float q2 = __half2float(qrow[d0 + 2]) * scale;
    float q3 = __half2float(qrow[d0 + 3]) * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int32_t kpos = k_start + wid; kpos <= k_end; kpos += 8) {
        int32_t slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        const __half2* kp = reinterpret_cast<const __half2*>(k_cache + (size_t)slot * hd + d0);
        const __half2* vp = reinterpret_cast<const __half2*>(v_cache + (size_t)slot * hd + d0);
        float2 kf0 = __half22float2(__ldg(&kp[0]));
        float2 kf1 = __half22float2(__ldg(&kp[1]));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = warp_reduce_sum(dot);
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
        float p = __expf(score - new_m);
        float2 vf0 = __half22float2(__ldg(&vp[0]));
        float2 vf1 = __half22float2(__ldg(&vp[1]));
        l_w = l_w * alpha + p;
        a0 = a0 * alpha + p * vf0.x;
        a1 = a1 * alpha + p * vf0.y;
        a2 = a2 * alpha + p * vf1.x;
        a3 = a3 * alpha + p * vf1.y;
        m_w = new_m;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_acc[wid][d0 + 0] = a0;
    sm_acc[wid][d0 + 1] = a1;
    sm_acc[wid][d0 + 2] = a2;
    sm_acc[wid][d0 + 3] = a3;
    __syncthreads();

    if (tid < hd) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float L = 0.0f;
        float A = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                L += sm_l[w] * sc;
                A += sm_acc[w][tid] * sc;
            }
        }
        float out_v = (L > 0.0f) ? (A / L) : 0.0f;
        size_t oidx = ((size_t)m * n_qh + h) * hd + tid;
        float gv = __half2float(gate_f16[oidx]);
        float sig = 1.0f / (1.0f + __expf(-gv));
        out_f16[oidx] = __float2half(out_v * sig);
    }
}

// GQA-generalized (n_kv >= 1: n_kv=2 for TP1, n_kv=1 for TP2/TP4) weightless QK-Norm + optional RoPE + KV cache write.
__global__ void sm70_mg_qk_norm_rope_kv_write_gqa_kernel(
    __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps
) {
    const int32_t bh = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (m >= M || tid >= hd || bh >= n_qh + n_kv) return;
    const int32_t base_pos = d_pos ? *d_pos : pos_fallback;
    const int32_t pos = base_pos + m;
    const bool is_k = (bh >= n_qh);
    const int32_t kvh = is_k ? (bh - n_qh) : 0;
    const __half* src_row = is_k
        ? (k_f16 + ((size_t)m * n_kv + kvh) * hd)
        : (q_f16 + ((size_t)m * n_qh + bh) * hd);
    float v = __half2float(src_row[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)hd + eps) * (is_k ? 1.0f : qk_scale);
    }
    __syncthreads();
    float nv = v * s_red[0];
    if (use_rope) {
        s_buf[tid] = nv;
        __syncthreads();
        int32_t half_d = hd >> 1;
        int32_t pair = (tid < half_d) ? tid : (tid - half_d);
        double angle = (double)pos / pow((double)theta, (double)(2 * pair) / (double)hd);
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        float c = (float)c_d, s = (float)s_d;
        nv = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    }
    if (is_k) {
        int32_t slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t dst_off = ((size_t)slot * n_kv + kvh) * hd + tid;
        k_cache[dst_off] = __float2half(nv);
        v_cache[dst_off] = v_f16[((size_t)m * n_kv + kvh) * hd + tid];
    } else {
        q_f16[((size_t)m * n_qh + bh) * hd + tid] = __float2half(nv);
    }
}

// GQA-generalized (n_kv >= 1) Causal/SWA Attention + Sigmoid Gate.
__global__ void sm70_mg_mqa_attn_gated_gqa_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_pos,
    int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t sliding_window, int32_t ring_cap
) {
    const int32_t h = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (h >= n_qh || m >= M) return;
    const int32_t kvh = h / (n_qh / n_kv);

    const int32_t base_pos = d_pos ? *d_pos : pos_fallback;
    const int32_t k_end = base_pos + m;
    const int32_t k_start = (sliding_window > 0 && (k_end + 1) > sliding_window)
        ? (k_end + 1 - sliding_window) : 0;

    const float scale = rsqrtf((float)hd);
    const __half* qrow = q_f16 + ((size_t)m * n_qh + h) * hd;
    const int32_t d0 = lane * 4;
    float q0 = __half2float(qrow[d0 + 0]) * scale;
    float q1 = __half2float(qrow[d0 + 1]) * scale;
    float q2 = __half2float(qrow[d0 + 2]) * scale;
    float q3 = __half2float(qrow[d0 + 3]) * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int32_t kpos = k_start + wid; kpos <= k_end; kpos += 8) {
        int32_t slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        size_t kv_off = ((size_t)slot * n_kv + kvh) * hd + d0;
        const __half2* kp = reinterpret_cast<const __half2*>(k_cache + kv_off);
        const __half2* vp = reinterpret_cast<const __half2*>(v_cache + kv_off);
        float2 kf0 = __half22float2(__ldg(&kp[0]));
        float2 kf1 = __half22float2(__ldg(&kp[1]));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = warp_reduce_sum(dot);
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
        float p = __expf(score - new_m);
        float2 vf0 = __half22float2(__ldg(&vp[0]));
        float2 vf1 = __half22float2(__ldg(&vp[1]));
        l_w = l_w * alpha + p;
        a0 = a0 * alpha + p * vf0.x;
        a1 = a1 * alpha + p * vf0.y;
        a2 = a2 * alpha + p * vf1.x;
        a3 = a3 * alpha + p * vf1.y;
        m_w = new_m;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_acc[wid][d0 + 0] = a0;
    sm_acc[wid][d0 + 1] = a1;
    sm_acc[wid][d0 + 2] = a2;
    sm_acc[wid][d0 + 3] = a3;
    __syncthreads();

    if (tid < hd) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float L = 0.0f;
        float A = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                L += sm_l[w] * sc;
                A += sm_acc[w][tid] * sc;
            }
        }
        float out_v = (L > 0.0f) ? (A / L) : 0.0f;
        size_t oidx = ((size_t)m * n_qh + h) * hd + tid;
        float gv = __half2float(gate_f16[oidx]);
        float sig = 1.0f / (1.0f + __expf(-gv));
        out_f16[oidx] = __float2half(out_v * sig);
    }
}

// DFlash-2 context KV writer (with learned k_norm weight + RoPE -> SWA ring buffer)
__global__ void sm70_mg_dflash_ctx_kv_write_kernel(
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ k_ring,
    __half* __restrict__ v_ring,
    int32_t pos_start, int32_t M, int32_t n_kv, int32_t hd, int32_t ring_cap,
    float theta, float eps
) {
    const int32_t kv = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (kv >= n_kv || m >= M || tid >= hd) return;
    const int32_t pos = pos_start + m;
    const int32_t slot = pos % ring_cap;
    const size_t src_off = ((size_t)m * n_kv + kv) * hd;
    const size_t dst_off = ((size_t)slot * n_kv + kv) * hd;
    float v = __half2float(k_f16[src_off + tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    float nv = v * s_red[0] * __half2float(k_norm_w[tid]);
    s_buf[tid] = nv;
    __syncthreads();
    int32_t half_d = hd >> 1;
    int32_t pair = (tid < half_d) ? tid : (tid - half_d);
    double angle = (double)pos / pow((double)theta, (double)(2 * pair) / (double)hd);
    double s_d, c_d;
    sincos(angle, &s_d, &c_d);
    float c = (float)c_d, s = (float)s_d;
    float out_k = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    k_ring[dst_off + tid] = __float2half(out_k);
    v_ring[dst_off + tid] = v_f16[src_off + tid];
}

// DFlash-2 non-causal SWA ring-buffer attention (8 warps/block parallel online softmax)
__global__ void sm70_mg_dflash_attn_ring_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    const __half* __restrict__ kn_f16,
    const __half* __restrict__ vn_f16,
    __half* __restrict__ out_f16,
    int32_t B, int32_t c_len, int32_t c_lo, int32_t pos_start,
    int32_t win, int32_t ring_cap, int32_t n_qh, int32_t n_kv, int32_t hd
) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (h >= n_qh || b >= B) return;
    const int32_t kvh = h / (n_qh / n_kv);
    const int32_t q_pos = pos_start + b;
    const int32_t total_k = c_len + B;
    const float scale = rsqrtf((float)hd);
    const __half* qrow = q_f16 + ((size_t)b * n_qh + h) * hd;
    const int32_t d0 = lane * 4;
    float q0 = __half2float(qrow[d0 + 0]) * scale;
    float q1 = __half2float(qrow[d0 + 1]) * scale;
    float q2 = __half2float(qrow[d0 + 2]) * scale;
    float q3 = __half2float(qrow[d0 + 3]) * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t ki = wid; ki < total_k; ki += 8) {
        int32_t k_pos = (ki < c_len) ? (c_lo + ki) : (pos_start + (ki - c_len));
        int32_t diff = q_pos - k_pos;
        if (diff < 0) diff = -diff;
        if (diff >= win) continue;
        const __half* kptr;
        const __half* vptr;
        if (ki < c_len) {
            int32_t slot = k_pos % ring_cap;
            kptr = k_ring + ((size_t)slot * n_kv + kvh) * hd;
            vptr = v_ring + ((size_t)slot * n_kv + kvh) * hd;
        } else {
            int32_t bi = ki - c_len;
            kptr = kn_f16 + ((size_t)bi * n_kv + kvh) * hd;
            vptr = vn_f16 + ((size_t)bi * n_kv + kvh) * hd;
        }
        const __half2* kp = reinterpret_cast<const __half2*>(kptr + d0);
        const __half2* vp = reinterpret_cast<const __half2*>(vptr + d0);
        float2 kf0 = __half22float2(__ldg(&kp[0]));
        float2 kf1 = __half22float2(__ldg(&kp[1]));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = warp_reduce_sum(dot);
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
        float p = __expf(score - new_m);
        float2 vf0 = __half22float2(__ldg(&vp[0]));
        float2 vf1 = __half22float2(__ldg(&vp[1]));
        l_w = l_w * alpha + p;
        a0 = a0 * alpha + p * vf0.x;
        a1 = a1 * alpha + p * vf0.y;
        a2 = a2 * alpha + p * vf1.x;
        a3 = a3 * alpha + p * vf1.y;
        m_w = new_m;
    }
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_acc[wid][d0 + 0] = a0;
    sm_acc[wid][d0 + 1] = a1;
    sm_acc[wid][d0 + 2] = a2;
    sm_acc[wid][d0 + 3] = a3;
    __syncthreads();
    if (tid < hd) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float L = 0.0f, A = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                L += sm_l[w] * sc;
                A += sm_acc[w][tid] * sc;
            }
        }
        out_f16[((size_t)b * n_qh + h) * hd + tid] = __float2half((L > 0.0f) ? (A / L) : 0.0f);
    }
}

// DFlash-2 output dynamic conv directly from FP16 AllReduce output -> FP32 residual accumulate
__global__ void sm70_mg_dflash_dyn_conv_f16_add_f32_kernel(
    const __half* __restrict__ x_f16,
    const float* __restrict__ dyn,
    const __half* __restrict__ base,
    float* __restrict__ residual_io,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || d >= H) return;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const float* drow = dyn + (size_t)b * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + drow[g];
    float acc = k0 * __half2float(x_f16[(size_t)b * H + d]);
    if (b > 0) {
        float k1 = __half2float(base[H + d]) + drow[groups + g];
        acc = fmaf(k1, __half2float(x_f16[(size_t)(b - 1) * H + d]), acc);
    }
    if (isfinite(acc)) residual_io[(size_t)b * H + d] += acc;
}


__global__ void sm70_mg_split_qkvg_kernel(
    const __half* __restrict__ qkvg,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    __half* __restrict__ g_out,
    int32_t M, int32_t nq, int32_t nkv
) {
    const int32_t tot = nq + nkv + nkv + nq;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t m = blockIdx.y;
    if (m >= M || c >= tot) return;
    __half val = qkvg[(size_t)m * tot + c];
    if (c < nq) {
        q_out[(size_t)m * nq + c] = val;
    } else if (c < nq + nkv) {
        k_out[(size_t)m * nkv + (c - nq)] = val;
    } else if (c < nq + 2 * nkv) {
        v_out[(size_t)m * nkv + (c - nq - nkv)] = val;
    } else {
        g_out[(size_t)m * nq + (c - nq - 2 * nkv)] = val;
    }
}

__global__ void sm70_mg_fused_gu_swiglu_kernel(
    const __half* __restrict__ gu,
    __half* __restrict__ out,
    int32_t M, int32_t inter
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t m = blockIdx.y;
    if (m >= M || i >= inter) return;
    const __half* row = gu + (size_t)m * (2 * inter);
    float g = __half2float(row[i]);
    float u = __half2float(row[inter + i]);
    float sv = g / (1.0f + expf(-g));
    out[(size_t)m * inter + i] = __float2half(sv * u);
}

extern "C" {

v100_status_t v100_sm70_mg_fq4_linear_f16(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K, void* st
) {
    if (!x_f16 || !qw || !wmeta_h2 || !y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0)
        return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* xp = static_cast<const __half*>(x_f16);
    const __half2* wm = static_cast<const __half2*>(wmeta_h2);
#ifndef LUCY_NO_WMMA
    if (M <= 4) {
        dim3 gb((N + 3) / 4, 1);
        dim3 gt(32, 4);
        switch (M) {
            case 1: sm70_mg_fq4_gemv_kernel<1, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 2: sm70_mg_fq4_gemv_kernel<2, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 3: sm70_mg_fq4_gemv_kernel<3, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 4: sm70_mg_fq4_gemv_kernel<4, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 16) {
        dim3 blk(32, 4);
        dim3 grd((N + 31) >> 5, (M + 15) >> 4);
        sm70_mg_fq4_wmma_m16_kernel<false><<<grd, blk, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 64) {
        dim3 blk(32, 4);
        dim3 grd((N + 31) >> 5, (M + 31) >> 5);
        sm70_mg_fq4_wmma_m32_kernel<false><<<grd, blk, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#else
    if (M <= 4) {
        dim3 gb((N + 3) / 4, 1);
        dim3 gt(32, 4);
        switch (M) {
            case 1: sm70_mg_fq4_gemv_kernel<1, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 2: sm70_mg_fq4_gemv_kernel<2, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 3: sm70_mg_fq4_gemv_kernel<3, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
            case 4: sm70_mg_fq4_gemv_kernel<4, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 8) {
        dim3 gb((N + 7) >> 3, 1);
        dim3 gt(32, 4);
        sm60_mg_fq4_hfma2_tiled_kernel<8, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 24) {
        dim3 gb((N + 7) >> 3, (M + 15) >> 4);
        dim3 gt(32, 4);
        sm60_mg_fq4_hfma2_tiled_kernel<16, false><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f16, M, N, K, 1.0f, 0.0f);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    const size_t row_bytes = (size_t)K * sizeof(__half);
    if (!ws_f16 || ws_bytes < row_bytes) return V100_ERR_INVALID_ARG;
    int32_t max_n_chunk = (int32_t)(ws_bytes / row_bytes);
    if (max_n_chunk > N) max_n_chunk = N;
    if (max_n_chunk <= 0) return V100_ERR_INVALID_ARG;
    int dev = 0;
    cudaGetDevice(&dev);
    cublasHandle_t h = mg_get_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
#ifdef LUCY_TARGET_SM60
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
#else
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    for (int32_t n0 = 0; n0 < N; n0 += max_n_chunk) {
        int32_t sub_n = (N - n0) < max_n_chunk ? (N - n0) : max_n_chunk;
        const uint32_t* qw_sub = qw + (size_t)n0 * (size_t)(K >> 3);
        const __half2* wm_sub = wm + (size_t)n0 * (size_t)(K >> 7);
        int64_t total = (int64_t)sub_n * (int64_t)(K >> 3);
        int blocks = (int)((total + 255) / 256);
        sm70_mg_fq4_dequant_f16_kernel<<<blocks, 256, 0, cst>>>(qw_sub, wm_sub, static_cast<__half*>(ws_f16), sub_n, K);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
#ifdef LUCY_TARGET_SM60
        static const bool s_sm60_fp16 = []() {
            const char* ev = getenv("LUCY_SM60_FP16_GEMM");
            return !(ev && (ev[0] == '0' || ev[0] == 'f' || ev[0] == 'F' || ev[0] == 'n' || ev[0] == 'N' || ((ev[0] == 'o' || ev[0] == 'O') && (ev[1] == 'f' || ev[1] == 'F'))));
        }();
        cublasStatus_t cs;
        if (s_sm60_fp16) {
            const __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
            cs = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                sub_n, M, K,
                &alpha_h,
                ws_f16, CUDA_R_16F, K,
                x_f16, CUDA_R_16F, K,
                &beta_h,
                static_cast<__half*>(y_f16) + n0, CUDA_R_16F, N,
                CUBLAS_COMPUTE_16F, algo
            );
        } else {
            cs = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                sub_n, M, K,
                &alpha,
                ws_f16, CUDA_R_16F, K,
                x_f16, CUDA_R_16F, K,
                &beta,
                static_cast<__half*>(y_f16) + n0, CUDA_R_16F, N,
                CUBLAS_COMPUTE_32F, algo
            );
        }
#else
        cublasStatus_t cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            sub_n, M, K,
            &alpha,
            ws_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            static_cast<__half*>(y_f16) + n0, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, algo
        );
#endif
        if (cs != CUBLAS_STATUS_SUCCESS) return V100_ERR_CUDA;
    }
    return V100_OK;
}

v100_status_t v100_sm70_mg_fq4_lmhead_f32(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    float* y_f32, int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap, void* st
) {
    if (!x_f16 || !qw || !wmeta_h2 || !y_f32 || M <= 0 || M > 64 || N <= 0 || K <= 0 || (K & 127) != 0)
        return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* xp = static_cast<const __half*>(x_f16);
    const __half2* wm = static_cast<const __half2*>(wmeta_h2);
#ifndef LUCY_NO_WMMA
    if (M <= 4) {
        dim3 gb((N + 3) / 4, 1);
        dim3 gt(32, 4);
        switch (M) {
            case 1: sm70_mg_fq4_gemv_kernel<1, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 2: sm70_mg_fq4_gemv_kernel<2, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 3: sm70_mg_fq4_gemv_kernel<3, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 4: sm70_mg_fq4_gemv_kernel<4, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 16) {
        dim3 blk(32, 4);
        dim3 grd((N + 31) >> 5, (M + 15) >> 4);
        sm70_mg_fq4_wmma_m16_kernel<true><<<grd, blk, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 blk(32, 4);
    dim3 grd((N + 31) >> 5, (M + 31) >> 5);
    sm70_mg_fq4_wmma_m32_kernel<true><<<grd, blk, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    if (M <= 4) {
        dim3 gb((N + 3) / 4, 1);
        dim3 gt(32, 4);
        switch (M) {
            case 1: sm70_mg_fq4_gemv_kernel<1, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 2: sm70_mg_fq4_gemv_kernel<2, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 3: sm70_mg_fq4_gemv_kernel<3, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
            case 4: sm70_mg_fq4_gemv_kernel<4, true><<<gb, gt, 0, cst>>>(xp, qw, wm, y_f32, M, N, K, out_scale, softcap); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 8) {
        dim3 gb((N + 7) >> 3, 1);
        dim3 gt(32, 4);
        sm60_mg_fq4_hfma2_tiled_kernel<8, true><<<gb, gt, 0, cst>>>(
            xp, qw, wm, y_f32, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 gb((N + 7) >> 3, (M + 15) >> 4);
    dim3 gt(32, 4);
    sm60_mg_fq4_hfma2_tiled_kernel<16, true><<<gb, gt, 0, cst>>>(
        xp, qw, wm, y_f32, M, N, K, out_scale, softcap);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    return V100_OK;
#endif
}

v100_status_t v100_sm70_mg_fq4_embed_lookup_f16(
    const int32_t* d_tok_ids, const uint32_t* qw, const void* wmeta_h2,
    void* out_raw_f16, void* out_normed_f16,
    int32_t M, int32_t vocab_size, int32_t H, float eps, void* st
) {
    if (!d_tok_ids || !qw || !wmeta_h2 || M <= 0 || vocab_size <= 0 || H <= 0 || (H & 127) != 0)
        return V100_ERR_INVALID_ARG;
    sm70_mg_fq4_embed_lookup_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        d_tok_ids, qw, static_cast<const __half2*>(wmeta_h2),
        static_cast<__half*>(out_raw_f16), static_cast<__half*>(out_normed_f16),
        M, vocab_size, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_rmsnorm_f32_to_f16(
    const float* x_f32, const void* w_f16, void* y_f16,
    int32_t M, int32_t H, float eps, void* st
) {
    if (!x_f32 || !w_f16 || !y_f16 || M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    sm70_mg_rmsnorm_f32_to_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_f32, static_cast<const __half*>(w_f16), static_cast<__half*>(y_f16), M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_post_norm_add_f16_to_f32(
    const void* branch_f16, const void* w_f16, float* res_f32,
    int32_t M, int32_t H, float eps, void* st
) {
    if (!branch_f16 || !w_f16 || !res_f32 || M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    sm70_mg_post_norm_add_f16_to_f32_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(branch_f16), static_cast<const __half*>(w_f16), res_f32, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_f32_to_f16_tap(
    const float* src_f32, void* dst_tap_f16,
    int32_t M, int32_t H, int32_t n_taps, int32_t tap_idx, void* st
) {
    if (!src_f32 || !dst_tap_f16 || M <= 0 || H <= 0 || n_taps <= 0 || tap_idx < 0 || tap_idx >= n_taps)
        return V100_ERR_INVALID_ARG;
    dim3 g((H + 255) / 256, M);
    sm70_mg_f32_to_f16_tap_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        src_f32, static_cast<__half*>(dst_tap_f16), M, H, n_taps, tap_idx);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st
) {
    if (!q_f16 || !k_f16 || !v_f16 || !k_cache || !v_cache || M <= 0 || n_qh <= 0 || hd != 128)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh + 1, M);
    sm70_mg_qk_norm_rope_kv_write_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(q_f16), static_cast<const __half*>(k_f16), static_cast<const __half*>(v_f16),
        static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
        d_pos, pos_fallback, M, n_qh, hd, ring_cap, use_rope, theta, qk_scale, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_mqa_attn_gated_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t hd, int32_t sliding_window, int32_t ring_cap, void* st
) {
    if (!q_f16 || !gate_f16 || !k_cache || !v_cache || !out_f16 || M <= 0 || n_qh <= 0 || hd != 128)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh, M);
    sm70_mg_mqa_attn_gated_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(q_f16), static_cast<const __half*>(gate_f16),
        static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
        static_cast<__half*>(out_f16), d_pos, pos_fallback, M, n_qh, hd, sliding_window, ring_cap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_dflash_ctx_kv_write_f16(
    const void* k_f16, const void* v_f16, const void* k_norm_w,
    void* k_ring, void* v_ring,
    int32_t pos_start, int32_t M, int32_t n_kv, int32_t hd, int32_t ring_cap,
    float theta, float eps, void* st
) {
    if (!k_f16 || !v_f16 || !k_norm_w || !k_ring || !v_ring || M <= 0 || n_kv <= 0 || hd != 128 || ring_cap <= 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_kv, M);
    sm70_mg_dflash_ctx_kv_write_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(k_f16), static_cast<const __half*>(v_f16),
        static_cast<const __half*>(k_norm_w), static_cast<__half*>(k_ring), static_cast<__half*>(v_ring),
        pos_start, M, n_kv, hd, ring_cap, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_dflash_attn_ring_f16(
    const void* q_f16, const void* k_ring, const void* v_ring,
    const void* kn_f16, const void* vn_f16, void* out_f16,
    int32_t B, int32_t c_len, int32_t c_lo, int32_t pos_start,
    int32_t win, int32_t ring_cap, int32_t n_qh, int32_t n_kv, int32_t hd, void* st
) {
    if (!q_f16 || !k_ring || !v_ring || !kn_f16 || !vn_f16 || !out_f16 || B <= 0 || n_qh <= 0 || n_kv <= 0 || hd != 128 || ring_cap <= 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh, B);
    sm70_mg_dflash_attn_ring_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(q_f16), static_cast<const __half*>(k_ring), static_cast<const __half*>(v_ring),
        static_cast<const __half*>(kn_f16), static_cast<const __half*>(vn_f16),
        static_cast<__half*>(out_f16), B, c_len, c_lo, pos_start, win, ring_cap, n_qh, n_kv, hd);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_dflash_dyn_conv_f16_add_f32(
    const void* x_f16, const float* dyn_p, const void* base,
    float* res_f32, int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    if (!x_f16 || !dyn_p || !base || !res_f32 || B <= 0 || H <= 0 || gs <= 0) return V100_ERR_INVALID_ARG;
    dim3 g((H + 255) / 256, B);
    sm70_mg_dflash_dyn_conv_f16_add_f32_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(x_f16), dyn_p, static_cast<const __half*>(base), res_f32,
        B, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_mg_split_qkvg_f16(
    const void* qkvg, void* q_out, void* k_out, void* v_out, void* g_out,
    int32_t M, int32_t nq, int32_t nkv, void* st
) {
    if (!qkvg || !q_out || !k_out || !v_out || !g_out || M <= 0 || nq <= 0 || nkv <= 0) return V100_ERR_INVALID_ARG;
    int32_t tot = nq + 2 * nkv + nq;
    dim3 g((tot + 255) / 256, M);
    sm70_mg_split_qkvg_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(qkvg), static_cast<__half*>(q_out),
        static_cast<__half*>(k_out), static_cast<__half*>(v_out), static_cast<__half*>(g_out),
        M, nq, nkv);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_fused_gu_swiglu_f16(
    const void* gu, void* out, int32_t M, int32_t inter, void* st
) {
    if (!gu || !out || M <= 0 || inter <= 0) return V100_ERR_INVALID_ARG;
    dim3 g((inter + 255) / 256, M);
    sm70_mg_fused_gu_swiglu_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(gu), static_cast<__half*>(out), M, inter);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_gqa_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st
) {
    if (!q_f16 || !k_f16 || !v_f16 || !k_cache || !v_cache || M <= 0 || n_qh <= 0 || n_kv <= 0 || hd != 128)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh + n_kv, M);
    sm70_mg_qk_norm_rope_kv_write_gqa_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(q_f16), static_cast<const __half*>(k_f16), static_cast<const __half*>(v_f16),
        static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
        d_pos, pos_fallback, M, n_qh, n_kv, hd, ring_cap, use_rope, theta, qk_scale, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_pos, int32_t pos_fallback,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd, int32_t sliding_window, int32_t ring_cap, void* st
) {
    if (!q_f16 || !gate_f16 || !k_cache || !v_cache || !out_f16 || M <= 0 || n_qh <= 0 || n_kv <= 0 || (n_qh % n_kv) != 0 || hd != 128)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh, M);
    sm70_mg_mqa_attn_gated_gqa_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(q_f16), static_cast<const __half*>(gate_f16),
        static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
        static_cast<__half*>(out_f16), d_pos, pos_fallback, M, n_qh, n_kv, hd, sliding_window, ring_cap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

} // extern "C"

// Lightweight 16-byte GPU-side NVLink P2P system barrier for M=16 1-pass AllReduce inside CUDA Graph.
// Zero L2 cache thrashing (16 B flags vs 13.6 MB LL8B inbox).
__global__ void sm70_mg_p2p_sys_barrier_kernel(
    uint32_t* __restrict__ my_bar,
    uint32_t* const* __restrict__ peer_bars,
    uint32_t* __restrict__ timeout_cnt,
    const uint32_t* __restrict__ d_base_seq,
    uint32_t seq_off,
    int32_t rank,
    int32_t world_size
) {
    const int32_t tid = threadIdx.x;
    if (tid == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (timeout_cnt && (*(const volatile uint32_t*)timeout_cnt) != 0u) {
        return;
    }
    const uint32_t target = (*d_base_seq) + seq_off;
    if (tid < world_size) {
        uint32_t* dst = peer_bars[tid] + rank;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(dst), "r"(target) : "memory");
#else
        *(volatile uint32_t*)dst = target;
        __threadfence_system();
#endif
    }
    if (tid < world_size) {
        const volatile uint32_t* src = my_bar + tid;
        uint32_t spins = 0;
        while (true) {
            uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(src) : "memory");
#else
            v = *src;
#endif
            if ((int32_t)(v - target) >= 0) break;
            if (++spins > 200000000u) {
                if (timeout_cnt) atomicAdd(timeout_cnt, 1u);
                break;
            }
        }
    }
    __syncthreads();
}

extern "C" {

v100_status_t v100_sm70_mg_fq4_lmhead_ws_f32(
    const void* x_f16, const uint32_t* qw, const void* wmeta_h2,
    float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap, void* st
) {
#ifndef LUCY_NO_WMMA
    (void)ws_f16; (void)ws_bytes;
    return v100_sm70_mg_fq4_lmhead_f32(x_f16, qw, wmeta_h2, y_f32, M, N, K, out_scale, softcap, st);
#else
    if (M <= 4 || !ws_f16) {
        return v100_sm70_mg_fq4_lmhead_f32(x_f16, qw, wmeta_h2, y_f32, M, N, K, out_scale, softcap, st);
    }
    if (!x_f16 || !qw || !wmeta_h2 || !y_f32 || M <= 0 || M > 64 || N <= 0 || K <= 0 || (K & 127) != 0)
        return V100_ERR_INVALID_ARG;
    const size_t row_bytes = (size_t)K * sizeof(__half);
    if (ws_bytes < row_bytes) return V100_ERR_INVALID_ARG;
    int32_t max_n_chunk = (int32_t)(ws_bytes / row_bytes);
    if (max_n_chunk > N) max_n_chunk = N;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half2* wm = static_cast<const __half2*>(wmeta_h2);
    int dev = 0;
    cudaGetDevice(&dev);
    cublasHandle_t h = mg_get_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
    for (int32_t n0 = 0; n0 < N; n0 += max_n_chunk) {
        int32_t sub_n = (N - n0) < max_n_chunk ? (N - n0) : max_n_chunk;
        const uint32_t* qw_sub = qw + (size_t)n0 * (size_t)(K >> 3);
        const __half2* wm_sub = wm + (size_t)n0 * (size_t)(K >> 7);
        int64_t total = (int64_t)sub_n * (int64_t)(K >> 3);
        int blocks = (int)((total + 255) / 256);
        sm70_mg_fq4_dequant_f16_kernel<<<blocks, 256, 0, cst>>>(qw_sub, wm_sub, static_cast<__half*>(ws_f16), sub_n, K);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        cublasStatus_t cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            sub_n, M, K,
            &alpha,
            ws_f16, CUDA_R_16F, K,
            x_f16, CUDA_R_16F, K,
            &beta,
            y_f32 + n0, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
        if (cs != CUBLAS_STATUS_SUCCESS) return V100_ERR_CUDA;
    }
    if (out_scale != 1.0f || softcap > 0.0f) {
        int64_t total = (int64_t)M * (int64_t)N;
        int blocks = (int)((total + 255) / 256);
        sm70_mg_scale_softcap_f32_kernel<<<blocks, 256, 0, cst>>>(y_f32, total, out_scale, softcap);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    }
    return V100_OK;
#endif
}

v100_status_t v100_sm70_mg_p2p_nvlink_ok(int32_t dev_a, int32_t dev_b) {
    if (dev_a == dev_b) return V100_OK;
    const char* ddio = getenv("LUCY_FORCE_DDIO");
    if (ddio && ddio[0] == '1') return V100_ERR_UNSUPPORTED;
#if defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM61) || defined(LUCY_NVLINK_DISABLED) || defined(LUCY_PCIE_DDIO)
    return V100_ERR_UNSUPPORTED;
#else
    int maj_a = 0, maj_b = 0;
    if (cudaDeviceGetAttribute(&maj_a, cudaDevAttrComputeCapabilityMajor, dev_a) != cudaSuccess) return V100_ERR_CUDA;
    if (cudaDeviceGetAttribute(&maj_b, cudaDevAttrComputeCapabilityMajor, dev_b) != cudaSuccess) return V100_ERR_CUDA;
    if (maj_a < 7 || maj_b < 7) return V100_ERR_UNSUPPORTED;
    int can = 0, atom_ok = 0;
    if (cudaDeviceCanAccessPeer(&can, dev_a, dev_b) != cudaSuccess || !can) return V100_ERR_UNSUPPORTED;
    if (cudaDeviceGetP2PAttribute(&atom_ok, cudaDevP2PAttrNativeAtomicSupported, dev_a, dev_b) != cudaSuccess || !atom_ok)
        return V100_ERR_UNSUPPORTED;
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(dev_a) != cudaSuccess) return V100_ERR_CUDA;
    cudaError_t pe = cudaDeviceEnablePeerAccess(dev_b, 0);
    if (pe == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); pe = cudaSuccess; }
    if (prev_dev >= 0 && prev_dev != dev_a) cudaSetDevice(prev_dev);
    return (pe == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

v100_status_t v100_sm70_mg_p2p_sys_barrier(
    uint32_t* my_bar, uint32_t** peer_bars, uint32_t* timeout_cnt,
    const uint32_t* d_base_seq, uint32_t seq_off, int32_t rank, int32_t world_size, void* st
) {
#if defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM61) || defined(LUCY_NVLINK_DISABLED) || defined(LUCY_PCIE_DDIO)
    (void)my_bar; (void)peer_bars; (void)timeout_cnt; (void)d_base_seq;
    (void)seq_off; (void)rank; (void)world_size; (void)st;
    return V100_ERR_UNSUPPORTED;
#endif
    if (!my_bar || !peer_bars || !d_base_seq || world_size < 2 || world_size > 4 || rank < 0 || rank >= world_size)
        return V100_ERR_INVALID_ARG;
    sm70_mg_p2p_sys_barrier_kernel<<<1, 32, 0, static_cast<cudaStream_t>(st)>>>(
        my_bar, peer_bars, timeout_cnt, d_base_seq, seq_off, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

} // extern "C"

// ==========================================================================
// Wave 1 Continuous Batching & Utility Kernels (Multi-slot GQA + Argmax + Pinned)
// ==========================================================================

__global__ void sm70_mg_qk_norm_rope_kv_write_gqa_batch_kernel(
    __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps
) {
    const int32_t bh = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (m >= M || tid >= hd || bh >= n_qh + n_kv) return;
    const int32_t slot_id = d_slot_ids[m];
    const int32_t pos = d_pos_arr[m];
    if (slot_id < 0 || pos < 0) return;
    const bool is_k = (bh >= n_qh);
    const int32_t kvh = is_k ? (bh - n_qh) : 0;
    const __half* src_row = is_k
        ? (k_f16 + ((size_t)m * n_kv + kvh) * hd)
        : (q_f16 + ((size_t)m * n_qh + bh) * hd);
    float v = __half2float(src_row[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)hd + eps) * (is_k ? 1.0f : qk_scale);
    }
    __syncthreads();
    float nv = v * s_red[0];
    if (use_rope) {
        s_buf[tid] = nv;
        __syncthreads();
        int32_t half_d = hd >> 1;
        int32_t pair = (tid < half_d) ? tid : (tid - half_d);
        double angle = (double)pos / pow((double)theta, (double)(2 * pair) / (double)hd);
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        float c = (float)c_d, s = (float)s_d;
        nv = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    }
    if (is_k) {
        int32_t pos_slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        if (pos_slot >= kv_cap) return;
        size_t slot_off = (size_t)slot_id * (size_t)kv_cap * (size_t)n_kv * (size_t)hd;
        size_t dst_off = slot_off + ((size_t)pos_slot * n_kv + kvh) * hd + tid;
        k_cache[dst_off] = __float2half(nv);
        v_cache[dst_off] = v_f16[((size_t)m * n_kv + kvh) * hd + tid];
    } else {
        q_f16[((size_t)m * n_qh + bh) * hd + tid] = __float2half(nv);
    }
}

__global__ void sm70_mg_mqa_attn_gated_gqa_batch_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t sliding_window, int32_t ring_cap
) {
    const int32_t h = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (h >= n_qh || m >= M) return;
    const int32_t slot_id = d_slot_ids[m];
    const int32_t k_end = d_pos_arr[m];
    if (slot_id < 0 || k_end < 0) return;
    const int32_t kvh = h / (n_qh / n_kv);
    const size_t slot_off = (size_t)slot_id * (size_t)kv_cap * (size_t)n_kv * (size_t)hd;
    const int32_t k_start = (sliding_window > 0 && (k_end + 1) > sliding_window)
        ? (k_end + 1 - sliding_window) : 0;

    const float scale = rsqrtf((float)hd);
    const __half* qrow = q_f16 + ((size_t)m * n_qh + h) * hd;
    const int32_t d0 = lane * 4;
    float q0 = __half2float(qrow[d0 + 0]) * scale;
    float q1 = __half2float(qrow[d0 + 1]) * scale;
    float q2 = __half2float(qrow[d0 + 2]) * scale;
    float q3 = __half2float(qrow[d0 + 3]) * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int32_t kpos = k_start + wid; kpos <= k_end; kpos += 8) {
        int32_t pos_slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        if (pos_slot >= kv_cap) continue;
        size_t kv_off = slot_off + ((size_t)pos_slot * n_kv + kvh) * hd + d0;
        const __half2* kp = reinterpret_cast<const __half2*>(k_cache + kv_off);
        const __half2* vp = reinterpret_cast<const __half2*>(v_cache + kv_off);
        float2 kf0 = __half22float2(__ldg(&kp[0]));
        float2 kf1 = __half22float2(__ldg(&kp[1]));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        float score = warp_reduce_sum(dot);
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
        float p = __expf(score - new_m);
        float2 vf0 = __half22float2(__ldg(&vp[0]));
        float2 vf1 = __half22float2(__ldg(&vp[1]));
        l_w = l_w * alpha + p;
        a0 = a0 * alpha + p * vf0.x;
        a1 = a1 * alpha + p * vf0.y;
        a2 = a2 * alpha + p * vf1.x;
        a3 = a3 * alpha + p * vf1.y;
        m_w = new_m;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_acc[wid][d0 + 0] = a0;
    sm_acc[wid][d0 + 1] = a1;
    sm_acc[wid][d0 + 2] = a2;
    sm_acc[wid][d0 + 3] = a3;
    __syncthreads();

    if (tid < hd) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float L = 0.0f;
        float A = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                L += sm_l[w] * sc;
                A += sm_acc[w][tid] * sc;
            }
        }
        float out_v = (L > 0.0f) ? (A / L) : 0.0f;
        size_t oidx = ((size_t)m * n_qh + h) * hd + tid;
        float gv = __half2float(gate_f16[oidx]);
        float sig = 1.0f / (1.0f + __expf(-gv));
        out_f16[oidx] = __float2half(out_v * sig);
    }
}

__global__ void sm70_mg_argmax_batch_f32_kernel(
    const float* __restrict__ logits,
    int32_t M, int32_t N,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const float* row = logits + (size_t)m * (size_t)N;
    float best_v = -3.402823466e38f;
    int32_t best_i = 0;
    for (int32_t i = tid; i < N; i += blockDim.x) {
        float v = row[i];
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float fv = (lane < 8) ? s_v[lane] : -3.402823466e38f;
        int32_t fi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, fv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_ids[m] = fi;
            out_vals[m] = fv;
        }
    }
}

extern "C" {

v100_status_t v100_sm70_mg_qk_norm_rope_kv_write_gqa_batch_f16(
    void* q_f16, const void* k_f16, const void* v_f16,
    void* k_cache, void* v_cache,
    const int32_t* d_slot_ids, const int32_t* d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t ring_cap,
    int32_t use_rope, float theta, float qk_scale, float eps, void* st
) {
    if (!q_f16 || !k_f16 || !v_f16 || !k_cache || !v_cache || !d_slot_ids || !d_pos_arr
        || M <= 0 || n_qh <= 0 || n_kv <= 0 || hd != 128 || kv_cap <= 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh + n_kv, M);
    sm70_mg_qk_norm_rope_kv_write_gqa_batch_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(q_f16), static_cast<const __half*>(k_f16), static_cast<const __half*>(v_f16),
        static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
        d_slot_ids, d_pos_arr, M, n_qh, n_kv, hd, kv_cap, ring_cap, use_rope, theta, qk_scale, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_mqa_attn_gated_gqa_batch_f16(
    const void* q_f16, const void* gate_f16,
    const void* k_cache, const void* v_cache, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_pos_arr,
    int32_t M, int32_t n_qh, int32_t n_kv, int32_t hd,
    int32_t kv_cap, int32_t sliding_window, int32_t ring_cap, void* st
) {
    if (!q_f16 || !gate_f16 || !k_cache || !v_cache || !out_f16 || !d_slot_ids || !d_pos_arr
        || M <= 0 || n_qh <= 0 || n_kv <= 0 || (n_qh % n_kv) != 0 || hd != 128 || kv_cap <= 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_qh, M);
    sm70_mg_mqa_attn_gated_gqa_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(q_f16), static_cast<const __half*>(gate_f16),
        static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
        static_cast<__half*>(out_f16), d_slot_ids, d_pos_arr, M, n_qh, n_kv, hd, kv_cap, sliding_window, ring_cap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_argmax_batch_f32(
    const float* logits_f32, int32_t M, int32_t N,
    int32_t* out_ids, float* out_vals, void* st
) {
    if (!logits_f32 || !out_ids || !out_vals || M <= 0 || N <= 0)
        return V100_ERR_INVALID_ARG;
    sm70_mg_argmax_batch_f32_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, M, N, out_ids, out_vals);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_host_alloc_pinned(void** out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0) return V100_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    return (cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_host_free_pinned(void* ptr) {
    if (!ptr) return V100_OK;
    return (cudaFreeHost(ptr) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_mg_mem_info(int32_t dev_id, size_t* free_bytes, size_t* total_bytes) {
    if (!free_bytes || !total_bytes) return V100_ERR_INVALID_ARG;
    if (cudaSetDevice(dev_id) != cudaSuccess) return V100_ERR_CUDA;
    return (cudaMemGetInfo(free_bytes, total_bytes) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

} // extern "C"
