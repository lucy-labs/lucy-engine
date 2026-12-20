#pragma once
// Unified Quantization Layer Tier-1: SM70+ (Volta) Zero-Scratch WMMA16 Tiled Engine
// Supports W8A16 & Int4Affine(GS=32/64/128), BM/BN in {(16,32), (32,32), (64,64)}, F16 & F32_OUT.
#include "quant_traits.cuh"

#ifndef LUCY_NO_WMMA
#include <mma.h>

// --------------------------------------------------------------------------
// W8A16 WMMA16: M<=16 (BM=16, BN=32, BK=64, 4 warps = 128 threads, 6.75 KiB SMEM)
// 2 N-warps x 2 K-split warps -> 0 scratch, 0 spill.
// --------------------------------------------------------------------------
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_q_w8a16_wmma_m16n32_kernel(
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x << 5;
    const int32_t m0 = (int32_t)blockIdx.y << 4;
    if (n0 >= N || m0 >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int m_lim = (M - m0 < 16) ? (M - m0) : 16;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][16][32];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        // Load A[16][64] (128 uint4 loads -> 1/thread)
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < m_lim && (k0 + c8) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
            }
            *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
        }
        // Load & unpack B[32][64] (256 uint2 loads -> 2/thread)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int32_t n_abs = n0 + r;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (n_abs < N && (k0 + c8) < K) {
                const uint2 raw = lucy_ld_stream_v2_u32(
                    reinterpret_cast<const uint2*>(w_i8 + (size_t)n_abs * (size_t)K + (size_t)(k0 + c8)), l2_pol);
                __half2 h01, h23, h45, h67;
                q_w8_unpack4_norm128_to_h2x2(raw.x, h01, h23);
                q_w8_unpack4_norm128_to_h2x2(raw.y, h45, h67);
                bv = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
            }
            *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
        }
        __syncthreads();

        const int ks0 = wk << 5;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm.ab.A[0][ks0 + ks], 72);
            wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.C[wk][0][wn * 16], fc, 32, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        if (r < m_lim && (n0 + c) < N) {
            const float sc = __half2float(__ldg(&w_sc[n0 + c])) * 128.0f;
            const float v = (sm.C[0][r][c] + sm.C[1][r][c]) * sc;
            q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), v, out_scale, softcap);
        }
    }
}

// --------------------------------------------------------------------------
// W8A16 WMMA16: M>=17 (BM=32,BN=32 -> 4 warps/9 KiB; BM=64,BN=64 -> 8 warps/18 KiB)
// Zero K-split, zero scratch, 0 spill.
// --------------------------------------------------------------------------
template <int BM, int BN, bool F32_OUT>
__global__ void __launch_bounds__((BM == 64) ? 256 : 128, 2)
sm70_q_w8a16_wmma_tiled_kernel(
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x * BN;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (n0 >= N || m0 >= M) return;
    const int tid = (int)threadIdx.x;
    const int nthreads = (BM == 64) ? 256 : 128;
    const int wid = tid >> 5;
    const int wm = wid >> 1; // 0..1 (BM=32) or 0..3 (BM=64)
    const int wn = wid & 1;  // 0..1
    const int m_lim = (M - m0 < BM) ? (M - m0) : BM;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[BM][72];
            __half B[BN][72];
        } ab;
        float C[BM][BN];
    } sm;

    constexpr int N_SUB = (BN == 64) ? 2 : 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[N_SUB];
    #pragma unroll
    for (int j = 0; j < N_SUB; ++j) wmma::fill_fragment(fc[j], 0.0f);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        for (int idx = tid; idx < BM * 8; idx += nthreads) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < m_lim && (k0 + c8) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
            }
            *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
        }
        for (int idx = tid; idx < BN * 8; idx += nthreads) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int32_t n_abs = n0 + r;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (n_abs < N && (k0 + c8) < K) {
                const uint2 raw = lucy_ld_stream_v2_u32(
                    reinterpret_cast<const uint2*>(w_i8 + (size_t)n_abs * (size_t)K + (size_t)(k0 + c8)), l2_pol);
                __half2 h01, h23, h45, h67;
                q_w8_unpack4_norm128_to_h2x2(raw.x, h01, h23);
                q_w8_unpack4_norm128_to_h2x2(raw.y, h45, h67);
                bv = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
            }
            *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 72);
            #pragma unroll
            for (int j = 0; j < N_SUB; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.ab.B[(wn * N_SUB + j) * 16][ks], 72);
                wmma::mma_sync(fc[j], fa, fb, fc[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < N_SUB; ++j) {
        wmma::store_matrix_sync(&sm.C[wm * 16][(wn * N_SUB + j) * 16], fc[j], BN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += nthreads) {
        const int r = idx / BN;
        const int c = idx % BN;
        if (r < m_lim && (n0 + c) < N) {
            const float sc = __half2float(__ldg(&w_sc[n0 + c])) * 128.0f;
            const float v = sm.C[r][c] * sc;
            q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), v, out_scale, softcap);
        }
    }
}

// --------------------------------------------------------------------------
// Int4Affine (GS in {32, 64, 128}) WMMA16 Zero-Scratch Engine (BM=16/32/64, BN=32/64)
// --------------------------------------------------------------------------
template <int GS, bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_q_int4_wmma_m16n32_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x << 5;
    const int32_t m0 = (int32_t)blockIdx.y << 4;
    if (n0 >= N || m0 >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int m_lim = (M - m0 < 16) ? (M - m0) : 16;
    const int32_t k8 = K >> 3;
    const int32_t n_groups = K / GS;
    constexpr int GS_SHIFT = (GS == 32) ? 5 : ((GS == 64) ? 6 : 7);

    __shared__ __align__(32) union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][16][32];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < m_lim && (k0 + c8) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
            }
            *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int32_t n_abs = n0 + r;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (n_abs < N && (k0 + c8) < K) {
                const uint32_t word = __ldg(qw + (size_t)n_abs * (size_t)k8 + (size_t)((k0 + c8) >> 3));
                const __half2 m2 = __ldg(wmeta + (size_t)n_abs * (size_t)n_groups + (size_t)((k0 + c8) >> GS_SHIFT));
                __half2 w01, w23, w45, w67;
                q_int4_unpack8_to_h2x4(word, __low2half2(m2), __high2half2(m2), w01, w23, w45, w67);
                bv = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&w01),
                    *reinterpret_cast<const uint32_t*>(&w23),
                    *reinterpret_cast<const uint32_t*>(&w45),
                    *reinterpret_cast<const uint32_t*>(&w67));
            }
            *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
        }
        __syncthreads();

        const int ks0 = wk << 5;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm.ab.A[0][ks0 + ks], 72);
            wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&sm.C[wk][0][wn * 16], fc, 32, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        if (r < m_lim && (n0 + c) < N) {
            const float v = sm.C[0][r][c] + sm.C[1][r][c];
            q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), v, out_scale, softcap);
        }
    }
}

template <int GS, int BM, int BN, bool F32_OUT>
__global__ void __launch_bounds__((BM == 64) ? 256 : 128, 2)
sm70_q_int4_wmma_tiled_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x * BN;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (n0 >= N || m0 >= M) return;
    const int tid = (int)threadIdx.x;
    const int nthreads = (BM == 64) ? 256 : 128;
    const int wid = tid >> 5;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int m_lim = (M - m0 < BM) ? (M - m0) : BM;
    const int32_t k8 = K >> 3;
    const int32_t n_groups = K / GS;
    constexpr int GS_SHIFT = (GS == 32) ? 5 : ((GS == 64) ? 6 : 7);

    __shared__ __align__(32) union {
        struct {
            __half A[BM][72];
            __half B[BN][72];
        } ab;
        float C[BM][BN];
    } sm;

    constexpr int N_SUB = (BN == 64) ? 2 : 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[N_SUB];
    #pragma unroll
    for (int j = 0; j < N_SUB; ++j) wmma::fill_fragment(fc[j], 0.0f);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        for (int idx = tid; idx < BM * 8; idx += nthreads) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < m_lim && (k0 + c8) < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
            }
            *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
        }
        for (int idx = tid; idx < BN * 8; idx += nthreads) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int32_t n_abs = n0 + r;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (n_abs < N && (k0 + c8) < K) {
                const uint32_t word = __ldg(qw + (size_t)n_abs * (size_t)k8 + (size_t)((k0 + c8) >> 3));
                const __half2 m2 = __ldg(wmeta + (size_t)n_abs * (size_t)n_groups + (size_t)((k0 + c8) >> GS_SHIFT));
                __half2 w01, w23, w45, w67;
                q_int4_unpack8_to_h2x4(word, __low2half2(m2), __high2half2(m2), w01, w23, w45, w67);
                bv = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&w01),
                    *reinterpret_cast<const uint32_t*>(&w23),
                    *reinterpret_cast<const uint32_t*>(&w45),
                    *reinterpret_cast<const uint32_t*>(&w67));
            }
            *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 72);
            #pragma unroll
            for (int j = 0; j < N_SUB; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.ab.B[(wn * N_SUB + j) * 16][ks], 72);
                wmma::mma_sync(fc[j], fa, fb, fc[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < N_SUB; ++j) {
        wmma::store_matrix_sync(&sm.C[wm * 16][(wn * N_SUB + j) * 16], fc[j], BN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += nthreads) {
        const int r = idx / BN;
        const int c = idx % BN;
        if (r < m_lim && (n0 + c) < N) {
            q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), sm.C[r][c], out_scale, softcap);
        }
    }
}


// --------------------------------------------------------------------------
// Mxfp4E8m0 Grouped MoE WMMA16 Engine (BM=16, BN=32, BK=64, 4 warps = 128 threads)
// On-the-fly per-row e_row_max + BIAS=11 (max |w| <= 12288 < 65504, 0 overflow, 0 spill).
// STAGE_W1=true:  h_lat_f16[tok] @ w1_u8[le]^T -> clamped_relu2 -> mid_f16[slot]
// STAGE_W1=false: mid_f16[slot]  @ w2_u8[le]^T -> FP32          -> y_grp_f32[slot]
// --------------------------------------------------------------------------
template <bool STAGE_W1>
__global__ void __launch_bounds__(128, 4)
sm70_q_moe_mxfp4_wmma_stage_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ sc_u8,
    const lucy_q_moe_grp16_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    void* __restrict__ y_out,
    int32_t N, int32_t K, float clamp_scale, int32_t max_groups
) {
    using namespace nvcuda;
    int32_t num_groups = *d_num_groups;
    if (num_groups <= 0) return;
    if (num_groups > max_groups) num_groups = max_groups;

    const int32_t n0 = (int32_t)blockIdx.x << 5;
    if (n0 >= N) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int32_t k_blk = K >> 5;
    const int32_t k8 = K >> 3;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ lucy_q_moe_grp16_t sh_grp;
    __shared__ uint8_t sh_emax[32];
    __shared__ uint8_t sh_wide[32];
    __shared__ int32_t sh_tile_wide;
    __shared__ __align__(32) union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][16][32];
    } sm;

    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_u8);

    for (int32_t gidx = (int32_t)blockIdx.y; gidx < num_groups; gidx += (int32_t)gridDim.y) {
        if (tid == 0) {
            sh_grp = groups[gidx];
            sh_tile_wide = 0;
        }
        __syncthreads();
        const int32_t cnt = (sh_grp.count < 0) ? 0 : ((sh_grp.count > 16) ? 16 : sh_grp.count);
        if (cnt == 0 || sh_grp.le < 0) {
            __syncthreads();
            continue;
        }
        const size_t e_row_base = (size_t)sh_grp.le * (size_t)N;

        // 1. Compute exact per-row e_row_max & e_row_min across all k_blk MXFP4 blocks (4 lanes/row).
        // Rows with e_max - e_min <= 34 have diff >= -23, so E2M1 * 2^diff is exact in FP16 subnormal/normal.
        // Rows with e_max - e_min >= 35 are flagged in sh_wide[r] for exact FP32 block-scaled fallback.
        {
            const int r = wid * 8 + (lane >> 2);
            const int sl = lane & 3;
            int32_t best = -1;
            int32_t low = 256;
            if (n0 + r < N) {
                const uint8_t* sr = sc_u8 + (e_row_base + (size_t)(n0 + r)) * (size_t)k_blk;
                for (int32_t g = sl; g < k_blk; g += 4) {
                    const uint8_t e = __ldg(sr + g);
                    if (e != 255u) {
                        if ((int32_t)e > best) best = (int32_t)e;
                        if ((int32_t)e < low)  low  = (int32_t)e;
                    }
                }
            }
            int32_t o2 = __shfl_xor_sync(0xffffffffu, best, 2);
            int32_t l2 = __shfl_xor_sync(0xffffffffu, low, 2);
            if (o2 > best) best = o2;
            if (l2 < low)  low  = l2;
            int32_t o1 = __shfl_xor_sync(0xffffffffu, best, 1);
            int32_t l1 = __shfl_xor_sync(0xffffffffu, low, 1);
            if (o1 > best) best = o1;
            if (l1 < low)  low  = l1;
            const uint8_t is_wide = (sl == 0 && best >= 0 && low <= 254 && (best - low) >= 35) ? 1u : 0u;
            if (sl == 0) {
                sh_emax[r] = (best < 0) ? 255u : (uint8_t)best;
                sh_wide[r] = is_wide;
            }
            const uint32_t wmask = __ballot_sync(0xffffffffu, is_wide != 0u);
            if (lane == 0 && wmask != 0u) atomicOr(&sh_tile_wide, 1);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);

        for (int32_t k0 = 0; k0 < K; k0 += 64) {
            // Load A[16][64] (1 uint4 / thread)
            {
                const int r = tid >> 3;
                const int c8 = (tid & 7) << 3;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt && (k0 + c8) < K) {
                    const int32_t x_row = STAGE_W1 ? sh_grp.tok[r] : sh_grp.slot[r];
                    xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)x_row * (size_t)K + (size_t)(k0 + c8)));
                }
                *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
            }
            // Load & unpack B[32][64] (2 uint32 = 16 FP4 weights / thread)
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                const int32_t n_abs = n0 + r;
                uint4 bv = make_uint4(0u, 0u, 0u, 0u);
                if (n_abs < N && (k0 + c8) < K) {
                    const size_t ridx = e_row_base + (size_t)n_abs;
                    const uint32_t word = lucy_ld_stream_u32(w_u32 + ridx * (size_t)k8 + (size_t)((k0 + c8) >> 3), l2_pol);
                    const uint8_t e_blk = __ldg(sc_u8 + ridx * (size_t)k_blk + (size_t)((k0 + c8) >> 5));
                    const __half2 sc2 = q_mxfp4_shifted_scale_h2(e_blk, sh_emax[r]);
                    __half2 h01, h23, h45, h67;
                    q_mxfp4x4_e2m1_to_h2x2(word & 0xFFFFu, h01, h23);
                    q_mxfp4x4_e2m1_to_h2x2(word >> 16,     h45, h67);
                    h01 = __hmul2(h01, sc2);
                    h23 = __hmul2(h23, sc2);
                    h45 = __hmul2(h45, sc2);
                    h67 = __hmul2(h67, sc2);
                    bv = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23),
                        *reinterpret_cast<const uint32_t*>(&h45),
                        *reinterpret_cast<const uint32_t*>(&h67));
                }
                *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
            }
            __syncthreads();

            const int ks0 = wk << 5;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[0][ks0 + ks], 72);
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(&sm.C[wk][0][wn * 16], fc, 32, wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (r < cnt && (n0 + c) < N && !sh_wide[c]) {
                const float v = (sm.C[0][r][c] + sm.C[1][r][c]) * q_mxfp4_row_epilogue_scale(sh_emax[c]);
                const size_t oidx = (size_t)sh_grp.slot[r] * (size_t)N + (size_t)(n0 + c);
                if (STAGE_W1) {
                    static_cast<__half*>(y_out)[oidx] = __float2half(q_clamped_relu2_f32(v, clamp_scale));
                } else {
                    static_cast<float*>(y_out)[oidx] = v;
                }
            }
        }
        if (sh_tile_wide) {
            // Exact FP32 block-scaled fallback for rare rows with E8M0 exponent span >= 35
            for (int c = 0; c < 32; ++c) {
                if (!sh_wide[c] || (n0 + c) >= N) continue;
                const size_t ridx = e_row_base + (size_t)(n0 + c);
                const uint8_t* wr = w_u8 + ridx * (size_t)(K >> 1);
                const uint8_t* sr = sc_u8 + ridx * (size_t)k_blk;
                for (int32_t m = wid; m < cnt; m += 4) {
                    const int32_t x_row = STAGE_W1 ? sh_grp.tok[m] : sh_grp.slot[m];
                    const __half* xr = x_f16 + (size_t)x_row * (size_t)K;
                    float acc = 0.0f;
                    for (int32_t b = 0; b < k_blk; ++b) {
                        const uint8_t eb = __ldg(sr + b);
                        if (eb == 255u) continue;
                        const float sc = (eb == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)eb << 23);
                        const uint8_t pk = __ldg(wr + ((size_t)b << 4) + (size_t)(lane >> 1));
                        const uint32_t nib = (lane & 1) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0xFu);
                        const uint32_t mag = nib & 7u;
                        const uint32_t wbits = ((nib & 8u) << 28) | ((mag <= 1u) ? (mag ? 0x3F000000u : 0u) : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
                        float p = __half2float(__ldg(xr + ((size_t)b << 5) + (size_t)lane)) * __uint_as_float(wbits);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
                        if (lane == 0) acc = fmaf(p, sc, acc);
                    }
                    if (lane == 0) {
                        const size_t oidx = (size_t)sh_grp.slot[m] * (size_t)N + (size_t)(n0 + c);
                        if (STAGE_W1) {
                            static_cast<__half*>(y_out)[oidx] = __float2half(q_clamped_relu2_f32(acc, clamp_scale));
                        } else {
                            static_cast<float*>(y_out)[oidx] = acc;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}


// ---- Tier-2 SM70 FP8 E4M3 (4-mode, biased_h2 x2^-8, 128-K FP32 promotion, 0-scratch) ----
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_q_fp8_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    float scale_scalar, int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* __restrict__ y_out, int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t m = (int32_t)blockIdx.y;
    if (row >= N || m >= M) return;

    const uint64_t l2_pol = lucy_l2_evict_first_policy();
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const uint8_t* w_row = w_fp8 + (size_t)row * (size_t)K;
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;
    const bool vec16 = ((((uintptr_t)w_row | (uintptr_t)x_row) & 15u) == 0u) && ((K & 15) == 0);

    float total = 0.0f;
    for (int32_t kb = 0; kb < n_kblk; ++kb) {
        const int32_t k0 = kb * k_step;
        const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
        float blk_acc = 0.0f;
        if (vec16 && ((k0 & 15) == 0) && ((k1 & 15) == 0)) {
            for (int32_t k = k0 + lane * 16; k < k1; k += 512) {
                uint4 wv = lucy_ld_stream_v4_u32(reinterpret_cast<const uint4*>(w_row + k), l2_pol);
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_row + k));
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_row + k + 8));
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                const __half2* xp0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xp1 = reinterpret_cast<const __half2*>(&xv1);
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    __half2 h01, h23;
                    q_fp8x4_e4m3_to_biased_h2x2(ws[g], h01, h23);
                    float2 wf0 = __half22float2(h01), wf1 = __half22float2(h23);
                    float2 xf0 = __half22float2(xp0[g * 2]), xf1 = __half22float2(xp0[g * 2 + 1]);
                    blk_acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, blk_acc))));
                }
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    __half2 h01, h23;
                    q_fp8x4_e4m3_to_biased_h2x2(ws[2 + g], h01, h23);
                    float2 wf0 = __half22float2(h01), wf1 = __half22float2(h23);
                    float2 xf0 = __half22float2(xp1[g * 2]), xf1 = __half22float2(xp1[g * 2 + 1]);
                    blk_acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, blk_acc))));
                }
            }
            blk_acc *= 256.0f;
        } else {
            for (int32_t k = k0 + lane; k < k1; k += 32) {
                blk_acc = fmaf(q_fp8_e4m3_to_f32(__ldg(w_row + k)), __half2float(__ldg(x_row + k)), blk_acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) blk_acc += __shfl_xor_sync(0xffffffffu, blk_acc, off);
        if (lane == 0) {
            const float sc = q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, row, kb, blk_n, n_kblk);
            total = fmaf(blk_acc, sc, total);
        }
    }
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)row, total, out_scale, softcap);
    }
}

// SM70 FP8 E4M3 0-scratch WMMA16 (BM in {16, 32, 64}, BN=32, BK=64, 128-K FP32 block promotion)
template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 2)
sm70_q_fp8_wmma_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    float scale_scalar, int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* __restrict__ y_out, int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    constexpr int MT = BM / 16;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[BM][72];
            __half B[32][72];
        } ab;
        float C[2][BM][32];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_tot[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) wmma::fill_fragment(f_tot[t], 0.0f);

    const bool per_k_promo = (scale_mode >= 2 && blk_k > 0);
    // When per_k_promo, accumulate per K-block and promote in FP32 via sm.C; else accumulate across full K
    for (int32_t kb = 0; kb < (per_k_promo ? n_kblk : 1); ++kb) {
        const int32_t kb_start = per_k_promo ? (kb * k_step) : 0;
        const int32_t kb_end = per_k_promo ? ((kb_start + k_step < K) ? (kb_start + k_step) : K) : K;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_blk[MT];
        if (per_k_promo) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) wmma::fill_fragment(f_blk[t], 0.0f);
        }
        for (int32_t k0 = kb_start; k0 < kb_end; k0 += 64) {
            const int32_t k_lim = (k0 + 64 < kb_end) ? (k0 + 64) : kb_end;
            // Load A[BM][64]
            for (int idx = tid; idx < BM * 8; idx += 128) {
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (m0 + r < M && k0 + c8 < k_lim) {
                    if (k0 + c8 + 8 <= k_lim && ((((uintptr_t)(x_f16 + (size_t)(m0 + r) * K + k0 + c8)) & 15u) == 0u)) {
                        xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
                    } else {
                        __half tmp[8] = {0,0,0,0,0,0,0,0};
                        for (int j = 0; j < 8; ++j) if (k0 + c8 + j < k_lim) tmp[j] = __ldg(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8 + j));
                        xv = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
                *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
            }
            // Load B[32][64] biased FP8 -> FP16 (0 multiplies!)
            for (int idx = tid; idx < 32 * 8; idx += 128) {
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                uint4 bv = make_uint4(0u, 0u, 0u, 0u);
                if (n0 + r < N && k0 + c8 < k_lim) {
                    uint32_t w0 = 0u, w1 = 0u;
                    const uint8_t* wp = w_fp8 + (size_t)(n0 + r) * (size_t)K + (size_t)(k0 + c8);
                    if (k0 + c8 + 8 <= k_lim && ((((uintptr_t)wp) & 7u) == 0u)) {
                        uint2 u2 = lucy_ld_stream_v2_u32(reinterpret_cast<const uint2*>(wp), l2_pol);
                        w0 = u2.x; w1 = u2.y;
                    } else {
                        uint8_t tb[8] = {0,0,0,0,0,0,0,0};
                        for (int j = 0; j < 8; ++j) if (k0 + c8 + j < k_lim) tb[j] = __ldg(wp + j);
                        w0 = *reinterpret_cast<const uint32_t*>(tb);
                        w1 = *reinterpret_cast<const uint32_t*>(tb + 4);
                    }
                    __half2 h01, h23, h45, h67;
                    q_fp8x4_e4m3_to_biased_h2x2(w0, h01, h23);
                    q_fp8x4_e4m3_to_biased_h2x2(w1, h45, h67);
                    bv = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
                        *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
                }
                *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
            }
            __syncthreads();
            const int ks0 = wk << 5;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
                #pragma unroll
                for (int t = 0; t < MT; ++t) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &sm.ab.A[t * 16][ks0 + ks], 72);
                    if (per_k_promo) wmma::mma_sync(f_blk[t], fa, fb, f_blk[t]);
                    else             wmma::mma_sync(f_tot[t], fa, fb, f_tot[t]);
                }
            }
            __syncthreads();
        }
        if (per_k_promo) {
            // Promote f_blk into f_tot with per-(n_blk, k_blk) scale * 256.0f
            // Note: all 16 rows of wn*16..wn*16+15 lie in at most 2 blk_n blocks; store to sm.C, scale, reload!
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                wmma::store_matrix_sync(&sm.C[wk][t * 16][wn * 16], f_blk[t], 32, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < BM * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const float sc = (n0 + c < N) ? (q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, n0 + c, kb, blk_n, n_kblk) * 256.0f) : 0.0f;
                sm.C[0][r][c] = (sm.C[0][r][c] + sm.C[1][r][c]) * sc;
            }
            __syncthreads();
            if (wk == 0) {
                #pragma unroll
                for (int t = 0; t < MT; ++t) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_add;
                    wmma::load_matrix_sync(f_add, &sm.C[0][t * 16][wn * 16], 32, wmma::mem_row_major);
                    #pragma unroll
                    for (int e = 0; e < f_tot[t].num_elements; ++e) f_tot[t].x[e] += f_add.x[e];
                }
            }
            __syncthreads();
        }
    }

    if (per_k_promo) {
        if (wk == 0) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) wmma::store_matrix_sync(&sm.C[0][t * 16][wn * 16], f_tot[t], 32, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < BM * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (m0 + r < M && n0 + c < N) {
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), sm.C[0][r][c], out_scale, softcap);
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < MT; ++t) wmma::store_matrix_sync(&sm.C[wk][t * 16][wn * 16], f_tot[t], 32, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (m0 + r < M && n0 + c < N) {
                const float sc = q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, n0 + c, 0, blk_n, 1) * 256.0f;
                const float v = (sm.C[0][r][c] + sm.C[1][r][c]) * sc;
                q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), v, out_scale, softcap);
            }
        }
    }
}

// ---- Tier-2 SM70 NVFP4 E2M1 (2^-4 x16 zero-loss FP16 shift, 0-scratch) ----
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm70_q_nvfp4_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s8_e4m3,
    float scale_2,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + wid;
    const int32_t m = (int32_t)blockIdx.y;
    if (row >= N || m >= M) return;

    const uint64_t l2_pol = lucy_l2_evict_first_policy();
    const int32_t k16 = K >> 4;
    const uint8_t* w_row = w_u8 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* s_row = s8_e4m3 + (size_t)row * (size_t)k16;
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;

    float acc = 0.0f;
    for (int32_t g = lane; g < k16; g += 32) {
        const uint8_t s8 = __ldg(s_row + g);
        const __half2 sc2 = q_fp8_e4m3_to_shift4_h2(s8);
        const uint8_t* wp = w_row + (size_t)g * 8u;
        uint32_t w0, w1;
        if ((((uintptr_t)wp) & 7u) == 0u) {
            uint2 u2 = lucy_ld_stream_v2_u32(reinterpret_cast<const uint2*>(wp), l2_pol);
            w0 = u2.x; w1 = u2.y;
        } else {
            w0 = q_load_u32_safe(wp);
            w1 = q_load_u32_safe(wp + 4);
        }
        __half2 h0, h1, h2, h3, h4, h5, h6, h7;
        q_mxfp4x4_e2m1_to_h2x2(w0 & 0xFFFFu, h0, h1);
        q_mxfp4x4_e2m1_to_h2x2(w0 >> 16,     h2, h3);
        q_mxfp4x4_e2m1_to_h2x2(w1 & 0xFFFFu, h4, h5);
        q_mxfp4x4_e2m1_to_h2x2(w1 >> 16,     h6, h7);
        const __half* xp_h = x_row + (size_t)g * 16u;
        const bool x_al4 = (((uintptr_t)xp_h) & 3u) == 0u;
        const __half2 w0s = __hmul2(h0, sc2), w1s = __hmul2(h1, sc2);
        const __half2 w2s = __hmul2(h2, sc2), w3s = __hmul2(h3, sc2);
        const __half2 w4s = __hmul2(h4, sc2), w5s = __hmul2(h5, sc2);
        const __half2 w6s = __hmul2(h6, sc2), w7s = __hmul2(h7, sc2);
        const __half2 hs[8] = {w0s, w1s, w2s, w3s, w4s, w5s, w6s, w7s};
        if (x_al4) {
            const __half2* xp = reinterpret_cast<const __half2*>(xp_h);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 wf = __half22float2(hs[j]);
                float2 xf = __half22float2(__ldg(xp + j));
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 wf = __half22float2(hs[j]);
                acc = fmaf(wf.x, __half2float(__ldg(xp_h + 2 * j)),
                      fmaf(wf.y, __half2float(__ldg(xp_h + 2 * j + 1)), acc));
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)row, acc * (scale_2 * 16.0f), out_scale, softcap);
    }
}

template <int BM, bool F32_OUT>
__global__ void __launch_bounds__(128, 2)
sm70_q_nvfp4_wmma_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s8_e4m3,
    float scale_2,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    using namespace nvcuda;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    const int32_t m0 = (int32_t)blockIdx.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    constexpr int MT = BM / 16;
    const int32_t k16 = K >> 4;
    const int32_t k_half = K >> 1;
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ __align__(32) union {
        struct {
            __half A[BM][72];
            __half B[32][72];
        } ab;
        float C[2][BM][32];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) wmma::fill_fragment(fc[t], 0.0f);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        for (int idx = tid; idx < BM * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < M && k0 + c8 < K) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m0 + r) * (size_t)K + (size_t)(k0 + c8)));
            }
            *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
        }
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (n0 + r < N && k0 + c8 < K) {
                const uint8_t s8 = __ldg(s8_e4m3 + (size_t)(n0 + r) * (size_t)k16 + (size_t)((k0 + c8) >> 4));
                const __half2 sc2 = q_fp8_e4m3_to_shift4_h2(s8);
                const uint32_t word = lucy_ld_stream_u32(reinterpret_cast<const uint32_t*>(w_u8 + (size_t)(n0 + r) * (size_t)k_half + (size_t)((k0 + c8) >> 1)), l2_pol);
                __half2 h01, h23, h45, h67;
                q_mxfp4x4_e2m1_to_h2x2(word & 0xFFFFu, h01, h23);
                q_mxfp4x4_e2m1_to_h2x2(word >> 16,     h45, h67);
                h01 = __hmul2(h01, sc2); h23 = __hmul2(h23, sc2);
                h45 = __hmul2(h45, sc2); h67 = __hmul2(h67, sc2);
                bv = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            }
            *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
        }
        __syncthreads();
        const int ks0 = wk << 5;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sm.ab.A[t * 16][ks0 + ks], 72);
                wmma::mma_sync(fc[t], fa, fb, fc[t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) wmma::store_matrix_sync(&sm.C[wk][t * 16][wn * 16], fc[t], 32, wmma::mem_row_major);
    __syncthreads();
    const float epi_sc = scale_2 * 16.0f;
    for (int idx = tid; idx < BM * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        if (m0 + r < M && n0 + c < N) {
            const float v = (sm.C[0][r][c] + sm.C[1][r][c]) * epi_sc;
            q_epilogue_store<F32_OUT>(y_out, (size_t)(m0 + r) * (size_t)N + (size_t)(n0 + c), v, out_scale, softcap);
        }
    }
}

// ---- Tier-2 SM70 Grouped FP8 Block MoE WMMA16 (M_tile=16, lucy_q_moe_grp16_t) ----
__global__ void __launch_bounds__(128, 2)
sm70_q_moe_fp8_block_wmma_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    int32_t scale_mode,
    const lucy_q_moe_grp16_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16,
    int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, int32_t max_groups
) {
    using namespace nvcuda;
    int32_t num_groups = *d_num_groups;
    if (num_groups <= 0) return;
    if (num_groups > max_groups) num_groups = max_groups;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    if (n0 >= N) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const int32_t n_nblk = (scale_mode >= 2 && blk_n > 0) ? ((N + blk_n - 1) / blk_n) : N;
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const bool per_k_promo = (scale_mode >= 2 && blk_k > 0);
    const uint64_t l2_pol = lucy_l2_evict_first_policy();

    __shared__ lucy_q_moe_grp16_t sh_grp;
    __shared__ __align__(32) union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][16][32];
    } sm;

    for (int32_t gidx = (int32_t)blockIdx.y; gidx < num_groups; gidx += (int32_t)gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int32_t cnt = (sh_grp.count < 0) ? 0 : ((sh_grp.count > 16) ? 16 : sh_grp.count);
        if (cnt == 0 || sh_grp.le < 0) { __syncthreads(); continue; }
        const size_t e_w_base = (size_t)sh_grp.le * (size_t)N * (size_t)K;
        const void* e_sc_ptr = scale_ptr;
        if (scale_ptr) {
            if (scale_mode == 1) e_sc_ptr = static_cast<const float*>(scale_ptr) + (size_t)sh_grp.le * (size_t)N;
            else if (scale_mode == 2) e_sc_ptr = static_cast<const float*>(scale_ptr) + (size_t)sh_grp.le * (size_t)n_nblk * (size_t)n_kblk;
            else if (scale_mode == 3) e_sc_ptr = static_cast<const uint8_t*>(scale_ptr) + (size_t)sh_grp.le * (size_t)n_nblk * (size_t)n_kblk;
        }
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_tot;
        wmma::fill_fragment(f_tot, 0.0f);

        for (int32_t kb = 0; kb < (per_k_promo ? n_kblk : 1); ++kb) {
            const int32_t kb_start = per_k_promo ? (kb * k_step) : 0;
            const int32_t kb_end = per_k_promo ? ((kb_start + k_step < K) ? (kb_start + k_step) : K) : K;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_blk;
            if (per_k_promo) wmma::fill_fragment(f_blk, 0.0f);
            for (int32_t k0 = kb_start; k0 < kb_end; k0 += 64) {
                const int32_t k_lim = (k0 + 64 < kb_end) ? (k0 + 64) : kb_end;
                {
                    const int r = tid >> 3;
                    const int c8 = (tid & 7) << 3;
                    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                    if (r < cnt && k0 + c8 < k_lim) {
                        const __half* xp = x_f16 + (size_t)sh_grp.tok[r] * (size_t)K + (size_t)(k0 + c8);
                        if (k0 + c8 + 8 <= k_lim && ((((uintptr_t)xp) & 15u) == 0u)) {
                            xv = __ldg(reinterpret_cast<const uint4*>(xp));
                        } else {
                            __half tmp[8] = {0,0,0,0,0,0,0,0};
                            for (int j = 0; j < 8; ++j) if (k0 + c8 + j < k_lim) tmp[j] = __ldg(xp + j);
                            xv = *reinterpret_cast<const uint4*>(tmp);
                        }
                    }
                    *reinterpret_cast<uint4*>(&sm.ab.A[r][c8]) = xv;
                }
                for (int it = 0; it < 2; ++it) {
                    const int idx = tid + it * 128;
                    const int r = idx >> 3;
                    const int c8 = (idx & 7) << 3;
                    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
                    if (n0 + r < N && k0 + c8 < k_lim) {
                        const uint8_t* wp = w_fp8 + e_w_base + (size_t)(n0 + r) * (size_t)K + (size_t)(k0 + c8);
                        uint32_t w0 = 0u, w1 = 0u;
                        if (k0 + c8 + 8 <= k_lim && ((((uintptr_t)wp) & 7u) == 0u)) {
                            uint2 u2 = lucy_ld_stream_v2_u32(reinterpret_cast<const uint2*>(wp), l2_pol);
                            w0 = u2.x; w1 = u2.y;
                        } else {
                            uint8_t tb[8] = {0,0,0,0,0,0,0,0};
                            for (int j = 0; j < 8; ++j) if (k0 + c8 + j < k_lim) tb[j] = __ldg(wp + j);
                            w0 = *reinterpret_cast<const uint32_t*>(tb);
                            w1 = *reinterpret_cast<const uint32_t*>(tb + 4);
                        }
                        __half2 h01, h23, h45, h67;
                        q_fp8x4_e4m3_to_biased_h2x2(w0, h01, h23);
                        q_fp8x4_e4m3_to_biased_h2x2(w1, h45, h67);
                        bv = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
                            *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
                    }
                    *reinterpret_cast<uint4*>(&sm.ab.B[r][c8]) = bv;
                }
                __syncthreads();
                const int ks0 = wk << 5;
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[0][ks0 + ks], 72);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks0 + ks], 72);
                    if (per_k_promo) wmma::mma_sync(f_blk, fa, fb, f_blk);
                    else             wmma::mma_sync(f_tot, fa, fb, f_tot);
                }
                __syncthreads();
            }
            if (per_k_promo) {
                wmma::store_matrix_sync(&sm.C[wk][0][wn * 16], f_blk, 32, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < 16 * 32; idx += 128) {
                    const int r = idx >> 5;
                    const int c = idx & 31;
                    const float sc = (n0 + c < N) ? (q_fp8_load_scale(e_sc_ptr, 1.0f, scale_mode, n0 + c, kb, blk_n, n_kblk) * 256.0f) : 0.0f;
                    sm.C[0][r][c] = (sm.C[0][r][c] + sm.C[1][r][c]) * sc;
                }
                __syncthreads();
                if (wk == 0) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f_add;
                    wmma::load_matrix_sync(f_add, &sm.C[0][0][wn * 16], 32, wmma::mem_row_major);
                    #pragma unroll
                    for (int e = 0; e < f_tot.num_elements; ++e) f_tot.x[e] += f_add.x[e];
                }
                __syncthreads();
            }
        }
        if (per_k_promo) {
            if (wk == 0) wmma::store_matrix_sync(&sm.C[0][0][wn * 16], f_tot, 32, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                if (r < cnt && n0 + c < N) {
                    y_f16[(size_t)sh_grp.slot[r] * (size_t)N + (size_t)(n0 + c)] = __float2half(sm.C[0][r][c]);
                }
            }
        } else {
            wmma::store_matrix_sync(&sm.C[wk][0][wn * 16], f_tot, 32, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 16 * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                if (r < cnt && n0 + c < N) {
                    const float sc = q_fp8_load_scale(e_sc_ptr, 1.0f, scale_mode, n0 + c, 0, blk_n, 1) * 256.0f;
                    y_f16[(size_t)sh_grp.slot[r] * (size_t)N + (size_t)(n0 + c)] = __float2half((sm.C[0][r][c] + sm.C[1][r][c]) * sc);
                }
            }
        }
        __syncthreads();
    }
}

#endif // !LUCY_NO_WMMA
