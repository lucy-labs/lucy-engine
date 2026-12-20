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

#endif // !LUCY_NO_WMMA
