#pragma once
// Unified Quantization Layer Tier-2: Ada Lovelace (sm_89) Native FP8 E4M3 & NVFP4 Kernels
// Flat header under cuda/src/ for check_abi_parity.py compatibility (AGENTS.md).
#include "quant_traits.cuh"
#include <cuda_fp16.h>
#include <stdint.h>


__device__ __forceinline__ __half2 q_sm89_e4m3x2_to_h2(uint16_t b2) {
    // Guard E4M3FN NaN (0x7F / 0xFF) -> 0x00 before hardware cvt
    uint32_t w = (uint32_t)b2;
    uint32_t m7 = w & 0x7F7Fu;
    uint32_t nan_b = (m7 + 0x0101u) & 0x8080u;
    if (nan_b) {
        uint32_t zmask = nan_b | (nan_b - (nan_b >> 7));
        w &= ~zmask;
    }
    uint16_t clean = (uint16_t)w;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u32) : "h"(clean));
    return *reinterpret_cast<const __half2*>(&out_u32);
#else
    return __floats2half2_rn(q_fp8_e4m3_to_f32((uint8_t)(clean & 0xFFu)), q_fp8_e4m3_to_f32((uint8_t)(clean >> 8)));
#endif
}

__device__ __forceinline__ uint16_t q_sm89_f32x2_to_e4m3x2(float a, float b) {
    // Clamp to [-448, 448], guard NaN -> 0.0 for safe online activation quant
    float ca = (a == a) ? fminf(fmaxf(a, -448.0f), 448.0f) : 0.0f;
    float cb = (b == b) ? fminf(fmaxf(b, -448.0f), 448.0f) : 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(ca), "f"(cb));
    return out;
#else
    return (uint16_t)((uint32_t)q_f32_to_fp8_e4m3_rne(ca) | ((uint32_t)q_f32_to_fp8_e4m3_rne(cb) << 8));
#endif
}

// SM89 4-row/warp FP8 E4M3 GEMV (M <= 8) with hardware cvt.rn.f16x2.e4m3x2 & L2::evict_first
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm89_q_fp8_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    float scale_scalar,
    int32_t scale_mode,
    int32_t blk_n,
    int32_t blk_k,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    const int m = (int)blockIdx.y;
    if (row >= N || m >= M) return;

    const uint64_t pol = lucy_l2_evict_first_policy();
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const uint8_t* w_row = w_fp8 + (size_t)row * (size_t)K;
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;
    const bool vec16 = (((uintptr_t)w_row | (uintptr_t)x_row) & 15u) == 0u && ((K & 15) == 0);

    float total = 0.0f;
    for (int32_t kb = 0; kb < n_kblk; ++kb) {
        const int32_t k0 = kb * k_step;
        const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
        float blk_acc = 0.0f;
        if (vec16 && ((k0 & 15) == 0) && ((k1 & 15) == 0)) {
            for (int32_t k = k0 + lane * 16; k < k1; k += 512) {
                uint4 wv = lucy_ld_stream_v4_u32(reinterpret_cast<const uint4*>(w_row + k), pol);
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_row + k));
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_row + k + 8));
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                const __half2* xp0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xp1 = reinterpret_cast<const __half2*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(q_sm89_e4m3x2_to_h2(wp[j]));
                    float2 xf = __half22float2(xp0[j]);
                    blk_acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, blk_acc));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(q_sm89_e4m3x2_to_h2(wp[4 + j]));
                    float2 xf = __half22float2(xp1[j]);
                    blk_acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, blk_acc));
                }
            }
        } else {
            for (int32_t k = k0 + lane; k < k1; k += 32) {
                blk_acc = fmaf(q_fp8_e4m3_to_f32(__ldg(w_row + k)), __half2float(__ldg(x_row + k)), blk_acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            blk_acc += __shfl_xor_sync(0xffffffffu, blk_acc, off);
        }
        if (lane == 0) {
            const float sc = q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, row, kb, blk_n, n_kblk);
            total = fmaf(blk_acc, sc, total);
        }
    }
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)row, total, out_scale, softcap);
    }
}

// SM89/SM121 Native FP8 W8A8 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
// Online 1x128 activation E4M3 quantization + 128-K FP32 block-scale promotion (2x Ada / 2x Blackwell FP8 TC)
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 2)
sm89_q_fp8_w8a8_mma_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ scale_ptr,
    float scale_scalar,
    int32_t scale_mode,
    int32_t blk_n,
    int32_t blk_k,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // Tile: BM=32, BN=32, BK=128 (4 warps: 2 along M (16 each) x 2 along N (16 each = 2x n=8))
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1; // 0..1
    const int wn = wid & 1;  // 0..1
    const int32_t m0 = (int32_t)blockIdx.y * 32;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    if (m0 >= M || n0 >= N) return;

    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const int32_t k_blk_div = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const uint64_t pol = lucy_l2_evict_first_policy();

    __shared__ uint8_t sh_a[32][128];
    __shared__ uint8_t sh_b[32][128];
    __shared__ float sh_ax_sc[32];

    // Each warp computes 16 (M) x 16 (N) = 2x m16n8 accumulators (8 floats total per lane)
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int group_id = lane >> 2;      // 0..7
    const int tid_in_grp = lane & 3;     // 0..3

    for (int32_t k0 = 0; k0 < K; k0 += 128) {
        // 1. Online 1x128 X -> FP8 E4M3 quantization (4 threads per row, 32 rows -> 128 threads)
        {
            const int r = tid >> 2;
            const int sub = tid & 3;
            const int32_t mr = m0 + r;
            float vals[32];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int32_t kc = k0 + sub * 32 + j;
                float v = (mr < M && kc < K) ? __half2float(__ldg(x_f16 + (size_t)mr * (size_t)K + (size_t)kc)) : 0.0f;
                if (!(v == v)) v = 0.0f;
                vals[j] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float sc_x = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
            const float inv_x = (sc_x > 0.0f) ? (1.0f / sc_x) : 0.0f;
            if (sub == 0) sh_ax_sc[r] = sc_x;
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(&sh_a[r][sub * 32]);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst16[j] = q_sm89_f32x2_to_e4m3x2(vals[2 * j] * inv_x, vals[2 * j + 1] * inv_x);
            }
        }
        // 2. Load W[32][128] FP8 into sh_b (32 bytes per thread = 4096 bytes / 128 threads)
        {
            const int r = tid >> 2;
            const int c32 = (tid & 3) * 32;
            const int32_t nr = n0 + r;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (nr < N) {
                const uint8_t* src = w_fp8 + (size_t)nr * (size_t)K + (size_t)(k0 + c32);
                if (k0 + c32 + 32 <= K && (((uintptr_t)src) & 15u) == 0u) {
                    v0 = lucy_ld_stream_v4_u32(reinterpret_cast<const uint4*>(src), pol);
                    v1 = lucy_ld_stream_v4_u32(reinterpret_cast<const uint4*>(src + 16), pol);
                    // Scrub any 0x7F/0xFF NaN bytes in each u32 word
                    uint32_t* p0 = reinterpret_cast<uint32_t*>(&v0);
                    uint32_t* p1 = reinterpret_cast<uint32_t*>(&v1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t m7 = p0[i] & 0x7F7F7F7Fu;
                        uint32_t nb = (m7 + 0x01010101u) & 0x80808080u;
                        p0[i] &= ~(nb | (nb - (nb >> 7)));
                        uint32_t m7b = p1[i] & 0x7F7F7F7Fu;
                        uint32_t nbb = (m7b + 0x01010101u) & 0x80808080u;
                        p1[i] &= ~(nbb | (nbb - (nbb >> 7)));
                    }
                } else {
                    uint8_t* dst = &sh_b[r][c32];
                    for (int j = 0; j < 32; ++j) {
                        uint8_t b = (k0 + c32 + j < K) ? __ldg(src + j) : 0u;
                        dst[j] = ((b & 0x7Fu) == 0x7Fu) ? 0u : b;
                    }
                }
                if (k0 + c32 + 32 <= K && (((uintptr_t)src) & 15u) == 0u) {
                    *reinterpret_cast<uint4*>(&sh_b[r][c32]) = v0;
                    *reinterpret_cast<uint4*>(&sh_b[r][c32 + 16]) = v1;
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_b[r][c32]) = v0;
                *reinterpret_cast<uint4*>(&sh_b[r][c32 + 16]) = v1;
            }
        }
        __syncthreads();

        float blk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float blk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int mr0 = wm * 16 + group_id;
        const int mr1 = wm * 16 + group_id + 8;
        const int nr_lo = wn * 16 + group_id;
        const int nr_hi = wn * 16 + 8 + group_id;

        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            const int kc0 = ks + tid_in_grp * 4;
            const int kc1 = ks + 16 + tid_in_grp * 4;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[mr0][kc0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[mr1][kc0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[mr0][kc1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[mr1][kc1]);

            uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_lo][kc0]);
            uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_lo][kc1]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(blk0[0]), "+f"(blk0[1]), "+f"(blk0[2]), "+f"(blk0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1)
            );

            uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_hi][kc0]);
            uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_hi][kc1]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(blk1[0]), "+f"(blk1[1]), "+f"(blk1[2]), "+f"(blk1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1)
            );
        }

        // 128-K FP32 block promotion
        const int32_t kb = (scale_mode >= 2) ? (k0 / k_blk_div) : 0;
        const float sx0 = sh_ax_sc[mr0];
        const float sx1 = sh_ax_sc[mr1];
        const int32_t c0 = n0 + wn * 16 + tid_in_grp * 2;
        const int32_t c1 = c0 + 1;
        const int32_t c2 = c0 + 8;
        const int32_t c3 = c2 + 1;
        const float sw0 = (c0 < N) ? q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, c0, kb, blk_n, n_kblk) : 0.0f;
        const float sw1 = (c1 < N) ? q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, c1, kb, blk_n, n_kblk) : 0.0f;
        const float sw2 = (c2 < N) ? q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, c2, kb, blk_n, n_kblk) : 0.0f;
        const float sw3 = (c3 < N) ? q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, c3, kb, blk_n, n_kblk) : 0.0f;

        acc0[0] = fmaf(blk0[0], sx0 * sw0, acc0[0]);
        acc0[1] = fmaf(blk0[1], sx0 * sw1, acc0[1]);
        acc0[2] = fmaf(blk0[2], sx1 * sw0, acc0[2]);
        acc0[3] = fmaf(blk0[3], sx1 * sw1, acc0[3]);
        acc1[0] = fmaf(blk1[0], sx0 * sw2, acc1[0]);
        acc1[1] = fmaf(blk1[1], sx0 * sw3, acc1[1]);
        acc1[2] = fmaf(blk1[2], sx1 * sw2, acc1[2]);
        acc1[3] = fmaf(blk1[3], sx1 * sw3, acc1[3]);
        __syncthreads();
    }

    const int32_t om0 = m0 + wm * 16 + group_id;
    const int32_t om1 = om0 + 8;
    const int32_t on0 = n0 + wn * 16 + tid_in_grp * 2;
    const int32_t on1 = on0 + 1;
    const int32_t on2 = on0 + 8;
    const int32_t on3 = on2 + 1;
    if (om0 < M) {
        if (on0 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on0, acc0[0], out_scale, softcap);
        if (on1 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on1, acc0[1], out_scale, softcap);
        if (on2 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on2, acc1[0], out_scale, softcap);
        if (on3 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on3, acc1[1], out_scale, softcap);
    }
    if (om1 < M) {
        if (on0 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on0, acc0[2], out_scale, softcap);
        if (on1 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on1, acc0[3], out_scale, softcap);
        if (on2 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on2, acc1[2], out_scale, softcap);
        if (on3 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on3, acc1[3], out_scale, softcap);
    }
#else
    // Portable FP32 fallback for pre-sm_89 PTX builds so output is never silently unwritten
    const int tid = (int)threadIdx.x;
    const int32_t m0 = (int32_t)blockIdx.y * 32;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int32_t r = m0 + (idx >> 5);
        const int32_t c = n0 + (idx & 31);
        if (r >= M || c >= N) continue;
        const __half* xr = x_f16 + (size_t)r * (size_t)K;
        const uint8_t* wr = w_fp8 + (size_t)c * (size_t)K;
        float total = 0.0f;
        for (int32_t kb = 0; kb < n_kblk; ++kb) {
            const int32_t k0 = kb * k_step;
            const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
            float acc = 0.0f;
            for (int32_t k = k0; k < k1; ++k) {
                acc = fmaf(q_fp8_e4m3_to_f32(__ldg(wr + k)), __half2float(__ldg(xr + k)), acc);
            }
            total = fmaf(acc, q_fp8_load_scale(scale_ptr, scale_scalar, scale_mode, c, kb, blk_n, n_kblk), total);
        }
        q_epilogue_store<F32_OUT>(y_out, (size_t)r * (size_t)N + (size_t)c, total, out_scale, softcap);
    }
#endif
}

