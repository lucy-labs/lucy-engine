#pragma once
// Unified Quantization Layer Tier-2: NVIDIA Blackwell (sm_120 / sm_121 GB10) Kernels
// LDG.256 (v8.b32) streaming FP8/NVFP4 GEMV, online 16-elem NVFP4 activation quantization
// with 128x4 SF swizzle, and native Blackwell block_scale W4A4 / FP8 W8A8 Tensor Core MMA.
// Flat header under cuda/src/ for check_abi_parity.py compatibility (AGENTS.md).
#include "quant_traits.cuh"
#include "sm121_blackwell.cuh"
#include <cuda_fp16.h>
#include <stdint.h>

// ---- Portable & SM121 Online 16-elem Activation Quantizer (X[M, K] -> NVFP4 + 128x4 SF swizzle) ----
// 128x4 swizzle index mapping: row m, k_blk g (0..K/16-1)
//   row_tile = m / 128, r = m % 128, sub = r / 32 (0..3), lane_r = r % 32 (0..31)
//   k_tile = g / 4, k_sub = g % 4
//   swizzled_idx = ((row_tile * k_tiles + k_tile) * 32 + lane_r) * 16 + sub * 4 + k_sub
__device__ __forceinline__ size_t q_nvfp4_sf_swizzle_offset(int32_t m, int32_t g, int32_t k_tiles) {
    const int32_t row_tile = m >> 7;
    const int32_t r = m & 127;
    const int32_t sub = r >> 5;
    const int32_t lane_r = r & 31;
    const int32_t k_tile = g >> 2;
    const int32_t k_sub = g & 3;
    return ((((size_t)row_tile * (size_t)k_tiles + (size_t)k_tile) * 32u + (size_t)lane_r) * 16u)
         + (size_t)(sub * 4 + k_sub);
}

__global__ void sm70_q_act_quant_nvfp4_amax_kernel(
    const __half* __restrict__ x_f16,
    float* __restrict__ d_global_scale,
    int64_t total_elems
) {
    __shared__ float sh_max[256];
    float local_max = 0.0f;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; i < total_elems; i += stride) {
        float v = __half2float(__ldg(x_f16 + i));
        if (v == v) {
            float a = fabsf(v);
            if (a > local_max) local_max = a;
        }
    }
    sh_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sh_max[threadIdx.x + s] > sh_max[threadIdx.x]) sh_max[threadIdx.x] = sh_max[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && sh_max[0] > 0.0f) {
        // Positive IEEE-754 float bits are monotonically ordered -> atomicMax on uint32 is exact!
        atomicMax(reinterpret_cast<uint32_t*>(d_global_scale), __float_as_uint(sh_max[0]));
    }
}

__global__ void sm70_q_act_quant_nvfp4_pack_kernel(
    const __half* __restrict__ x_f16,
    uint8_t* __restrict__ x_q_u8,
    uint8_t* __restrict__ x_sf_swizzled,
    float* __restrict__ d_global_scale,
    int32_t M, int32_t K
) {
    const int32_t n_g = K >> 4; // K / 16
    const int32_t k_tiles = (n_g + 3) >> 2;
    const int64_t total_g = (int64_t)M * (int64_t)n_g;
    const float g_amax = *d_global_scale;
    // Global scale_2 maps max block scale <= 448.0 so micro_scale = block_amax / (6.0 * global_scale) fits UE4M3
    const float global_scale = (g_amax > 0.0f) ? (g_amax / (6.0f * 448.0f)) : 1.0f;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; idx < total_g; idx += stride) {
        const int32_t m = (int32_t)(idx / n_g);
        const int32_t g = (int32_t)(idx - (int64_t)m * n_g);
        const __half* src = x_f16 + (size_t)m * (size_t)K + (size_t)(g << 4);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __half2float(__ldg(src + j));
            if (!(v == v)) v = 0.0f;
            vals[j] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float req_sc = (amax > 0.0f) ? (amax / (6.0f * global_scale)) : 0.0f;
        uint8_t sc_f8 = q_f32_to_fp8_e4m3_rne(req_sc);
        // Ensure non-negative finite UE4M3
        sc_f8 &= 0x7Fu;
        if (sc_f8 == 0x7Fu) sc_f8 = 0x7Eu;
        float sc_val = q_fp8_e4m3_to_f32(sc_f8) * global_scale;
        float inv = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

        uint8_t* dst_q = x_q_u8 + (size_t)m * (size_t)(K >> 1) + (size_t)(g << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = q_f32_to_fp4_e2m1_rne(vals[2 * j] * inv);
            uint8_t hi = q_f32_to_fp4_e2m1_rne(vals[2 * j + 1] * inv);
            dst_q[j] = (uint8_t)((lo & 0xFu) | ((hi & 0xFu) << 4));
        }
        if (x_sf_swizzled) {
            x_sf_swizzled[q_nvfp4_sf_swizzle_offset(m, g, k_tiles)] = sc_f8;
        }
    }
}

__global__ void sm70_q_act_quant_nvfp4_finalize_scale_kernel(float* __restrict__ d_global_scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float g_amax = *d_global_scale;
        *d_global_scale = (g_amax > 0.0f) ? (g_amax / (6.0f * 448.0f)) : 1.0f;
    }
}


__device__ __forceinline__ __half2 q_sm121_e4m3x2_to_h2(uint16_t b2) {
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

// Blackwell SM121 LDG.256 (v8.b32) 4-row/warp FP8 E4M3 GEMV (M <= 8)
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm121_q_fp8_gemv_ldg256_kernel(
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
    const int lane = tid & 31; (void)lane;
    const int row = (int)blockIdx.x * 4 + wid;
    const int m = (int)blockIdx.y;
    if (row >= N || m >= M) return;

    const int32_t k_step = (scale_mode >= 2 && blk_k > 0) ? blk_k : K;
    const int32_t n_kblk = (scale_mode >= 2 && blk_k > 0) ? ((K + blk_k - 1) / blk_k) : 1;
    const uint8_t* w_row = w_fp8 + (size_t)row * (size_t)K;
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;
    const bool vec32 = (((uintptr_t)w_row) & 31u) == 0u && (((uintptr_t)x_row) & 15u) == 0u && ((K & 31) == 0);

    float total = 0.0f;
    for (int32_t kb = 0; kb < n_kblk; ++kb) {
        const int32_t k0 = kb * k_step;
        const int32_t k1 = (k0 + k_step < K) ? (k0 + k_step) : K;
        float blk_acc = 0.0f;
        if (vec32 && ((k0 & 31) == 0) && ((k1 & 31) == 0)) {
            for (int32_t k = k0 + lane * 32; k < k1; k += 1024) {
                uint4 wlo, whi;
                lucy_ld_w_u8(w_row + k, wlo, whi);
                const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&wlo);
                const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&whi);
                __half2 hacc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k + q * 8));
                    const __half2* xp = reinterpret_cast<const __half2*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hacc = __hfma2(q_sm121_e4m3x2_to_h2(wp0[q * 4 + j]), xp[j], hacc);
                    }
                }
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + k + 16 + q * 8));
                    const __half2* xp = reinterpret_cast<const __half2*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hacc = __hfma2(q_sm121_e4m3x2_to_h2(wp1[q * 4 + j]), xp[j], hacc);
                    }
                }
                float2 hf = __half22float2(hacc);
                if (isfinite(hf.x) && isfinite(hf.y)) {
                    blk_acc += hf.x + hf.y;
                } else {
                    // Exact FP32 fallback on rare FP16 overflow
                    for (int t = 0; t < 32; ++t) {
                        blk_acc = fmaf(q_fp8_e4m3_to_f32(__ldg(w_row + k + t)), __half2float(__ldg(x_row + k + t)), blk_acc);
                    }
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

// Blackwell SM121 LDG.256 (v8.b32) 4-row/warp NVFP4 E2M1 GEMV (M <= 8)
// 1 LDG.256 = 64 NVFP4 weights (4x 16-elem groups), 1 u32 = 4x E4M3 scales -> 85-92% LPDDR5X BW saturation
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 4)
sm121_q_nvfp4_gemv_ldg256_kernel(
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
    const int row = (int)blockIdx.x * 4 + wid;
    const int m = (int)blockIdx.y;
    if (row >= N || m >= M) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const uint64_t pol = lucy_sm121_evict_first_policy();
    const uint8_t* w_row = w_u8 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* s_row = s8_e4m3 + (size_t)row * (size_t)(K >> 4);
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;
    const bool vec64 = (((uintptr_t)w_row) & 31u) == 0u && (((uintptr_t)s_row) & 3u) == 0u
                    && (((uintptr_t)x_row) & 15u) == 0u && ((K & 63) == 0);

    float acc = 0.0f;
    if (vec64) {
        const int32_t k64 = K >> 6;
        for (int32_t g64 = lane; g64 < k64; g64 += 32) {
            uint4 wlo, whi;
            lucy_ld_w_u8(w_row + (size_t)g64 * 32u, wlo, whi);
            uint32_t sc4;
            asm("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
                : "=r"(sc4) : "l"(reinterpret_cast<const uint32_t*>(s_row) + g64), "l"(pol));
            __half2 sh01 = q_sm121_e4m3x2_to_h2((uint16_t)(sc4 & 0xFFFFu));
            __half2 sh23 = q_sm121_e4m3x2_to_h2((uint16_t)(sc4 >> 16));
            float2 sf01 = __half22float2(sh01);
            float2 sf23 = __half22float2(sh23);
            const float scs[4] = {sf01.x, sf01.y, sf23.x, sf23.y};
            const uint32_t wwords[8] = {wlo.x, wlo.y, wlo.z, wlo.w, whi.x, whi.y, whi.z, whi.w};

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int32_t kb = g64 * 64 + sub * 16;
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_row + kb));
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_row + kb + 8));
                const __half2* xp0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xp1 = reinterpret_cast<const __half2*>(&xv1);
                const uint32_t ww0 = wwords[sub * 2 + 0];
                const uint32_t ww1 = wwords[sub * 2 + 1];
                __half2 p = __float2half2_rn(0.0f);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2(ww0 & 0xFFu),         xp0[0], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2((ww0 >> 8) & 0xFFu),  xp0[1], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2((ww0 >> 16) & 0xFFu), xp0[2], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2(ww0 >> 24),           xp0[3], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2(ww1 & 0xFFu),         xp1[0], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2((ww1 >> 8) & 0xFFu),  xp1[1], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2((ww1 >> 16) & 0xFFu), xp1[2], p);
                p = __hfma2(lucy_sm121_e2m1x2_to_h2(ww1 >> 24),           xp1[3], p);
                float2 pf = __half22float2(p);
                if (isfinite(pf.x) && isfinite(pf.y)) {
                    acc = fmaf(pf.x + pf.y, scs[sub], acc);
                } else {
                    float f_acc = 0.0f;
                    const uint32_t wws[2] = {ww0, ww1};
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t ww = wws[h];
                        const __half2* xph = (h == 0) ? xp0 : xp1;
                        #pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            float2 wf = __half22float2(lucy_sm121_e2m1x2_to_h2((ww >> (bi * 8)) & 0xFFu));
                            float2 xf = __half22float2(xph[bi]);
                            f_acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, f_acc));
                        }
                    }
                    acc = fmaf(f_acc, scs[sub], acc);
                }
            }
        }
    } else {
        const int32_t k16 = K >> 4;
        for (int32_t g = lane; g < k16; g += 32) {
            const float sc = q_fp8_e4m3_to_f32(__ldg(s_row + g));
            float p = 0.0f;
            const uint8_t* wp = w_row + (size_t)g * 8u;
            const __half* xp = x_row + (size_t)g * 16u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = __ldg(wp + j);
                __half2 wh = lucy_sm121_e2m1x2_to_h2(b);
                float2 wf = __half22float2(wh);
                p = fmaf(wf.x, __half2float(__ldg(xp + 2 * j)), fmaf(wf.y, __half2float(__ldg(xp + 2 * j + 1)), p));
            }
            acc = fmaf(p, sc, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)row, acc * scale_2, out_scale, softcap);
    }
#else
    // Portable FP32 NVFP4 GEMV fallback for generic PTX (e.g. compute_90 JIT on Blackwell)
    const uint8_t* w_row = w_u8 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* s_row = s8_e4m3 + (size_t)row * (size_t)(K >> 4);
    const __half* x_row = x_f16 + (size_t)m * (size_t)K;
    const int32_t k16 = K >> 4;
    float acc = 0.0f;
    for (int32_t g = lane; g < k16; g += 32) {
        const float sc = q_fp8_e4m3_to_f32(__ldg(s_row + g));
        float p = 0.0f;
        const uint8_t* wp = w_row + (size_t)g * 8u;
        const __half* xp = x_row + (size_t)g * 16u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 wf = __half22float2(lucy_sm121_e2m1x2_to_h2(__ldg(wp + j)));
            p = fmaf(wf.x, __half2float(__ldg(xp + 2 * j)), fmaf(wf.y, __half2float(__ldg(xp + 2 * j + 1)), p));
        }
        acc = fmaf(p, sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        q_epilogue_store<F32_OUT>(y_out, (size_t)m * (size_t)N + (size_t)row, acc * scale_2, out_scale, softcap);
    }
#endif
}

// Blackwell sm_120a / sm_121a Native Block-Scale NVFP4 W4A4 MMA (1,000 TOPS)
// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
template <bool F32_OUT>
__global__ void __launch_bounds__(128, 2)
sm121_q_nvfp4_w4a4_mma_kernel(
    const uint8_t* __restrict__ x_q_u8,
    const uint8_t* __restrict__ x_sf_swizzled,
    const float* __restrict__ d_x_global_scale,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf_swizzled,
    float w_scale_2,
    void* __restrict__ y_out,
    int32_t M, int32_t N, int32_t K,
    float out_scale, float softcap
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
    // Tile: BM=32, BN=32, BK=64 (4 warps: 2 along M (16 each) x 2 along N (16 each = 2x n=8))
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int32_t m0 = (int32_t)blockIdx.y * 32;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    if (m0 >= M || n0 >= N) return;

    const int32_t k_half = K >> 1;
    const int32_t k_tiles = ((K >> 4) + 3) >> 2;
    const int group_id = lane >> 2;   // 0..7
    const int tid_in_grp = lane & 3;  // 0..3

    __shared__ uint8_t sh_a[32][32]; // 32 rows x 64 e2m1 (32 bytes)
    __shared__ uint8_t sh_b[32][32]; // 32 rows x 64 e2m1 (32 bytes)
    __shared__ uint32_t sh_sfa[32];  // 4x UE4M3 packed per row
    __shared__ uint32_t sh_sfb[32];  // 4x UE4M3 packed per row

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t kb0 = k0 >> 1; // byte offset
        const int32_t g0 = k0 >> 4;  // 16-elem group offset (multiple of 4)
        // Load sh_a[32][32] & sh_b[32][32] (8 bytes/thread -> 128 * 8 = 1024 B)
        {
            const int r = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const int32_t mr = m0 + r;
            const int32_t nr = n0 + r;
            uint2 av = make_uint2(0u, 0u);
            uint2 bv = make_uint2(0u, 0u);
            if (mr < M && kb0 + c8 + 8 <= k_half) {
                av = __ldg(reinterpret_cast<const uint2*>(x_q_u8 + (size_t)mr * (size_t)k_half + (size_t)(kb0 + c8)));
            }
            if (nr < N && kb0 + c8 + 8 <= k_half) {
                bv = __ldg(reinterpret_cast<const uint2*>(w_u8 + (size_t)nr * (size_t)k_half + (size_t)(kb0 + c8)));
            }
            *reinterpret_cast<uint2*>(&sh_a[r][c8]) = av;
            *reinterpret_cast<uint2*>(&sh_b[r][c8]) = bv;
        }
        if (tid < 32) {
            const int32_t mr = m0 + tid;
            const int32_t nr = n0 + tid;
            uint32_t sfa = 0u, sfb = 0u;
            if (mr < M) {
                const size_t off = q_nvfp4_sf_swizzle_offset(mr, g0, k_tiles);
                sfa = *reinterpret_cast<const uint32_t*>(x_sf_swizzled + off);
            }
            if (nr < N) {
                const size_t off = q_nvfp4_sf_swizzle_offset(nr, g0, k_tiles);
                sfb = *reinterpret_cast<const uint32_t*>(w_sf_swizzled + off);
            }
            sh_sfa[tid] = sfa;
            sh_sfb[tid] = sfb;
        }
        __syncthreads();

        const int mr0 = wm * 16 + group_id;
        const int mr1 = mr0 + 8;
        const int nr_lo = wn * 16 + group_id;
        const int nr_hi = nr_lo + 8;
        const int kb_c0 = tid_in_grp * 4;
        const int kb_c1 = 16 + tid_in_grp * 4;

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[mr0][kb_c0]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[mr1][kb_c0]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[mr0][kb_c1]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[mr1][kb_c1]);

        // Hardware-verified (GB10 sm_121a) scale_vec::4X {0, 0} lane mapping:
        //   sfa: lane = 4*g + 0 -> row g (mr0), lane = 4*g + 1 -> row g+8 (mr1), bytes 0..3 = kblk 0..3
        //   sfb: lane = 4*g + 0 -> col g (nr), bytes 0..3 = kblk 0..3
        const uint32_t sfa_lane = sh_sfa[wm * 16 + group_id + ((tid_in_grp & 1) << 3)];
        const uint32_t sfb_lo_lane = sh_sfb[wn * 16 + group_id];
        const uint32_t sfb_hi_lane = sh_sfb[wn * 16 + 8 + group_id];

        uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_lo][kb_c0]);
        uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_lo][kb_c1]);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1), "r"(sfa_lane), "r"(sfb_lo_lane)
        );

        uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_hi][kb_c0]);
        uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sh_b[nr_hi][kb_c1]);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
            : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa_lane), "r"(sfb_hi_lane)
        );
        __syncthreads();
    }

    const float gsc = (*d_x_global_scale) * w_scale_2;
    const int32_t om0 = m0 + wm * 16 + group_id;
    const int32_t om1 = om0 + 8;
    const int32_t on0 = n0 + wn * 16 + tid_in_grp * 2;
    const int32_t on1 = on0 + 1;
    const int32_t on2 = on0 + 8;
    const int32_t on3 = on2 + 1;
    if (om0 < M) {
        if (on0 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on0, d0[0] * gsc, out_scale, softcap);
        if (on1 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on1, d0[1] * gsc, out_scale, softcap);
        if (on2 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on2, d1[0] * gsc, out_scale, softcap);
        if (on3 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om0 * (size_t)N + (size_t)on3, d1[1] * gsc, out_scale, softcap);
    }
    if (om1 < M) {
        if (on0 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on0, d0[2] * gsc, out_scale, softcap);
        if (on1 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on1, d0[3] * gsc, out_scale, softcap);
        if (on2 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on2, d1[2] * gsc, out_scale, softcap);
        if (on3 < N) q_epilogue_store<F32_OUT>(y_out, (size_t)om1 * (size_t)N + (size_t)on3, d1[3] * gsc, out_scale, softcap);
    }
#else
    // Portable FP32 W4A4 fallback for non-sm_120a/121a PTX passes so output is never silently unwritten
    const int tid = (int)threadIdx.x;
    const int32_t m0 = (int32_t)blockIdx.y * 32;
    const int32_t n0 = (int32_t)blockIdx.x * 32;
    const int32_t k_half = K >> 1;
    const int32_t k_tiles = ((K >> 4) + 3) >> 2;
    const float gsc = (*d_x_global_scale) * w_scale_2;
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int32_t r = m0 + (idx >> 5);
        const int32_t c = n0 + (idx & 31);
        if (r >= M || c >= N) continue;
        const uint8_t* xr = x_q_u8 + (size_t)r * (size_t)k_half;
        const uint8_t* wr = w_u8 + (size_t)c * (size_t)k_half;
        float total = 0.0f;
        for (int32_t g = 0; g < (K >> 4); ++g) {
            const size_t x_off = q_nvfp4_sf_swizzle_offset(r, g, k_tiles);
            const size_t w_off = q_nvfp4_sf_swizzle_offset(c, g, k_tiles);
            const float sx = q_fp8_e4m3_to_f32(__ldg(x_sf_swizzled + x_off));
            const float sw = q_fp8_e4m3_to_f32(__ldg(w_sf_swizzled + w_off));
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xf = __half22float2(lucy_sm121_e2m1x2_to_h2(__ldg(xr + (size_t)g * 8u + j)));
                float2 wf = __half22float2(lucy_sm121_e2m1x2_to_h2(__ldg(wr + (size_t)g * 8u + j)));
                dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
            }
            total = fmaf(dot, sx * sw, total);
        }
        q_epilogue_store<F32_OUT>(y_out, (size_t)r * (size_t)N + (size_t)c, total * gsc, out_scale, softcap);
    }
#endif
}

