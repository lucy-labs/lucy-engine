#pragma once
#include <atomic>
// Unified Quantization Layer Tier-1: C ABI Auto-Dispatch (SM60 / SM70+ / F16 & F32_OUT)
#include "quant_traits.cuh"
#include "quant_gemm_sm70.cuh"
#include "quant_gemm_sm60.cuh"

static constexpr int32_t LUCY_Q_MAX_DIM = (1 << 29); // 536M: prevents 32-bit signed grid/K-loop overflow

static inline uint32_t lucy_q_ceil_div_u32(int32_t x, uint32_t d) {
    return 1u + ((uint32_t)x - 1u) / d;
}

template <bool F32_OUT>
static inline v100_status_t q_dispatch_w8a16_impl(
    const void* x_f16, const int8_t* w_i8, const void* w_sc_f16, void* y_out,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, void* st
) {
    if (!x_f16 || !w_i8 || !w_sc_f16 || !y_out
        || M <= 0 || M > 65535 || N <= 0 || N > LUCY_Q_MAX_DIM || K <= 0 || K > LUCY_Q_MAX_DIM)
        return V100_ERR_INVALID_ARG;
    // Base alignment for scalar/vectorized loads & stores (FP16=2B, FP32=4B)
    if (((((uintptr_t)x_f16) & 1u) != 0u)
        || ((((uintptr_t)w_sc_f16) & 1u) != 0u)
        || (F32_OUT ? ((((uintptr_t)y_out) & 3u) != 0u) : ((((uintptr_t)y_out) & 1u) != 0u)))
        return V100_ERR_INVALID_ARG;

    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const bool aligned = ((K & 7) == 0)
        && ((((uintptr_t)x_f16) & 15u) == 0u)
        && ((((uintptr_t)w_i8) & 7u) == 0u);
    if (!aligned) {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
        sm60_q_w8a16_scalar_fallback_kernel<F32_OUT><<<g, b, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    // M <= 8 fast path: delegate to tuned 4-row/warp GEMV in qsa_sparse_prefill.cuh.
    // Requires K % 16 == 0, 16B-aligned w_i8, identity epilogue, and on SM60 N % 4 == 0 for M >= 4
    // (avoids sm60_w8a16_sx_bn32_rn2_kernel partial-warp tail shuffle mask divergence).
    const bool gemv16_ok = ((K & 15) == 0) && ((((uintptr_t)w_i8) & 15u) == 0u);
#ifdef LUCY_TARGET_SM60
    const bool sm60_tail_ok = (M < 4) || ((N & 3) == 0);
#else
    const bool sm60_tail_ok = true;
#endif
    if (M <= 8 && gemv16_ok && sm60_tail_ok && (!F32_OUT || (out_scale == 1.0f && softcap <= 0.0f))) {
        if (!F32_OUT) {
            return v100_sm70_w8a16_linear_f16(x_f16, w_i8, w_sc_f16, y_out, M, N, K, st);
        } else {
            return v100_sm70_w8a16_linear_f32_out(x_f16, w_i8, w_sc_f16, static_cast<float*>(y_out), M, N, K, st);
        }
    }
#ifndef LUCY_NO_WMMA
    if (M <= 16) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 16u));
        sm70_q_w8a16_wmma_m16n32_kernel<F32_OUT><<<g, 128, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
    } else if (M <= 32) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
        sm70_q_w8a16_wmma_tiled_kernel<32, 32, F32_OUT><<<g, 128, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
    } else {
        dim3 g(lucy_q_ceil_div_u32(N, 64u), lucy_q_ceil_div_u32(M, 64u));
        sm70_q_w8a16_wmma_tiled_kernel<64, 64, F32_OUT><<<g, 256, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    if (M <= 8) {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 8u), lucy_q_ceil_div_u32(M, 8u));
        sm60_q_w8a16_hfma2_tiled_kernel<8, F32_OUT><<<g, b, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
    } else {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 8u), lucy_q_ceil_div_u32(M, 16u));
        sm60_q_w8a16_hfma2_tiled_kernel<16, F32_OUT><<<g, b, 0, cst>>>(
            static_cast<const __half*>(x_f16), w_i8, static_cast<const __half*>(w_sc_f16),
            y_out, M, N, K, out_scale, softcap);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

template <int GS, bool F32_OUT>
static inline v100_status_t q_dispatch_int4_gs_impl(
    const __half* x_f16, const uint32_t* qw_u32, const __half2* wmeta_h2, void* y_out,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, cudaStream_t cst
) {
#ifndef LUCY_NO_WMMA
    if (M <= 16) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 16u));
        sm70_q_int4_wmma_m16n32_kernel<GS, F32_OUT><<<g, 128, 0, cst>>>(
            x_f16, qw_u32, wmeta_h2, y_out, M, N, K, out_scale, softcap);
    } else if (M <= 32) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
        sm70_q_int4_wmma_tiled_kernel<GS, 32, 32, F32_OUT><<<g, 128, 0, cst>>>(
            x_f16, qw_u32, wmeta_h2, y_out, M, N, K, out_scale, softcap);
    } else {
        dim3 g(lucy_q_ceil_div_u32(N, 64u), lucy_q_ceil_div_u32(M, 64u));
        sm70_q_int4_wmma_tiled_kernel<GS, 64, 64, F32_OUT><<<g, 256, 0, cst>>>(
            x_f16, qw_u32, wmeta_h2, y_out, M, N, K, out_scale, softcap);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    if (M <= 8) {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 8u), lucy_q_ceil_div_u32(M, 8u));
        sm60_q_int4_hfma2_tiled_kernel<GS, 8, F32_OUT><<<g, b, 0, cst>>>(
            x_f16, qw_u32, wmeta_h2, y_out, M, N, K, out_scale, softcap);
    } else {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 8u), lucy_q_ceil_div_u32(M, 16u));
        sm60_q_int4_hfma2_tiled_kernel<GS, 16, F32_OUT><<<g, b, 0, cst>>>(
            x_f16, qw_u32, wmeta_h2, y_out, M, N, K, out_scale, softcap);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

template <bool F32_OUT>
static inline v100_status_t q_dispatch_int4_impl(
    const void* x_f16, const uint32_t* qw_u32, const void* wmeta_h2, void* y_out,
    void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K, int32_t group_size,
    float out_scale, float softcap, void* st
) {
    if (!x_f16 || !qw_u32 || !wmeta_h2 || !y_out
        || M <= 0 || M > 65535 || N <= 0 || N > LUCY_Q_MAX_DIM || K <= 0 || K > LUCY_Q_MAX_DIM
        || (group_size != 32 && group_size != 64 && group_size != 128)
        || (K % group_size) != 0)
        return V100_ERR_INVALID_ARG;
    // Base alignment: x_f16=2B, qw_u32=4B, wmeta_h2=4B, y_out=4B(F32)/2B(F16)
    if (((((uintptr_t)x_f16) & 1u) != 0u)
        || ((((uintptr_t)qw_u32) & 3u) != 0u)
        || ((((uintptr_t)wmeta_h2) & 3u) != 0u)
        || (F32_OUT ? ((((uintptr_t)y_out) & 3u) != 0u) : ((((uintptr_t)y_out) & 1u) != 0u)))
        return V100_ERR_INVALID_ARG;

    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const bool x_al16 = ((((uintptr_t)x_f16) & 15u) == 0u);
    const bool qw_al16 = ((((uintptr_t)qw_u32) & 15u) == 0u);
    const bool ws_al16 = (ws_f16 != nullptr) && ((((uintptr_t)ws_f16) & 15u) == 0u);
    if (!x_al16) {
        dim3 b(32, 4);
        dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
        sm60_q_int4_scalar_fallback_kernel<F32_OUT><<<g, b, 0, cst>>>(
            static_cast<const __half*>(x_f16), qw_u32, static_cast<const __half2*>(wmeta_h2),
            y_out, M, N, K, group_size, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    // GS=128 delegated kernels in muse_glimmer_sm70.cuh require 16B-aligned qw (uint4 loads).
    // On SM70+, M<=16 also delegates to the tuned 0-scratch sm70_mg_fq4_wmma_m16_kernel (zero regression),
    // while M>=33 uses our faster BM=64,BN=64 tiled WMMA16 kernel.
#ifndef LUCY_NO_WMMA
    if (group_size == 128 && qw_al16 && M <= 16) {
        if (!F32_OUT) {
            return v100_sm70_mg_fq4_linear_f16(x_f16, qw_u32, wmeta_h2, y_out, nullptr, 0, M, N, K, st);
        } else {
            return v100_sm70_mg_fq4_lmhead_f32(x_f16, qw_u32, wmeta_h2, static_cast<float*>(y_out), M, N, K, out_scale, softcap, st);
        }
    }
#else
    if (group_size == 128 && qw_al16 && M <= 4) {
        if (!F32_OUT) {
            return v100_sm70_mg_fq4_linear_f16(x_f16, qw_u32, wmeta_h2, y_out, nullptr, 0, M, N, K, st);
        } else {
            return v100_sm70_mg_fq4_lmhead_f32(x_f16, qw_u32, wmeta_h2, static_cast<float*>(y_out), M, N, K, out_scale, softcap, st);
        }
    }
#endif
    // Large-M (M >= 128) with caller-supplied 16B-aligned workspace: dequant(0x6400) + cuBLAS peak GEMM
    // Works across all group sizes (32/64/128) on both SM70 (TensorOp) and SM60 (Pascal FP16 GEMM).
    if (M >= 128 && ws_al16 && ws_bytes >= (size_t)N * (size_t)K * 2u
        && (!F32_OUT || (out_scale == 1.0f && softcap <= 0.0f))) {
        const int64_t total = (int64_t)N * (int64_t)(K >> 3);
        const int64_t blks64 = (total + 255) / 256;
        const int blocks = (int)(blks64 < 4096 ? blks64 : 4096);
        const __half2* wmp = static_cast<const __half2*>(wmeta_h2);
        __half* wsp = static_cast<__half*>(ws_f16);
        if (group_size == 32) {
            sm70_q_int4_dequant_f16_kernel<32><<<blocks, 256, 0, cst>>>(qw_u32, wmp, wsp, N, K);
        } else if (group_size == 64) {
            sm70_q_int4_dequant_f16_kernel<64><<<blocks, 256, 0, cst>>>(qw_u32, wmp, wsp, N, K);
        } else {
            sm70_q_int4_dequant_f16_kernel<128><<<blocks, 256, 0, cst>>>(qw_u32, wmp, wsp, N, K);
        }
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        if (!F32_OUT) {
            return v100_sm70_vis_gemm_f16(x_f16, ws_f16, y_out, M, N, K, 0, st);
        } else {
            return v100_sm70_vis_gemm_f16_to_f32(x_f16, ws_f16, static_cast<float*>(y_out), M, N, K, 0, st);
    }
    }
    (void)ws_f16; (void)ws_bytes; (void)ws_al16;
    const __half* xp = static_cast<const __half*>(x_f16);
    const __half2* mp = static_cast<const __half2*>(wmeta_h2);
    if (group_size == 32) return q_dispatch_int4_gs_impl<32, F32_OUT>(xp, qw_u32, mp, y_out, M, N, K, out_scale, softcap, cst);
    if (group_size == 64) return q_dispatch_int4_gs_impl<64, F32_OUT>(xp, qw_u32, mp, y_out, M, N, K, out_scale, softcap, cst);
    return q_dispatch_int4_gs_impl<128, F32_OUT>(xp, qw_u32, mp, y_out, M, N, K, out_scale, softcap, cst);
}


static inline bool lucy_is_sm89_exact() {
#if defined(LUCY_TARGET_SM89)
    return true;
#elif defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM70)
    return false;
#else
    static std::atomic<int> s_sm_p1[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int enc = s_sm_p1[dev].load(std::memory_order_relaxed);
    if (enc == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess
            && maj >= 0 && min >= 0) {
            enc = maj * 10 + min + 1;
        } else {
            enc = 1;
        }
        s_sm_p1[dev].store(enc, std::memory_order_relaxed);
    }
    return (enc - 1) >= 89;
#endif
}

static inline bool lucy_sm121_nvfp4_w4a4_enabled() {
    static std::atomic<int> s_en_p1;
    int enc = s_en_p1.load(std::memory_order_relaxed);
    if (enc == 0) {
        const char* env = getenv("LUCY_SM121_NVFP4_W4A4");
        enc = (env && env[0] == '0') ? 1 : 2;
        s_en_p1.store(enc, std::memory_order_relaxed);
    }
    return enc == 2;
}

template <bool F32_OUT>
static inline v100_status_t q_dispatch_fp8_impl(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, float scale_scalar,
    int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* y_out, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_fp8 || !y_out || N <= 0 || K <= 0 || M > LUCY_Q_MAX_DIM || N > LUCY_Q_MAX_DIM || K > LUCY_Q_MAX_DIM) {
        return V100_ERR_INVALID_ARG;
    }
    if (scale_mode < 0 || scale_mode > 3) return V100_ERR_INVALID_ARG;
    if (scale_mode >= 1 && !scale_ptr) return V100_ERR_INVALID_ARG;
    if (scale_mode >= 2 && (blk_n <= 0 || blk_k <= 0)) return V100_ERR_INVALID_ARG;
    if (scale_mode == 0 && !isfinite(scale_scalar)) return V100_ERR_INVALID_ARG;
    if (F32_OUT && (!isfinite(out_scale) || !isfinite(softcap) || softcap < 0.0f)) return V100_ERR_INVALID_ARG;
    (void)ws_f16; (void)ws_bytes;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* xp = static_cast<const __half*>(x_f16);

#if defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM61) || defined(LUCY_NO_WMMA)
    dim3 b(32, 4);
    dim3 g(lucy_q_ceil_div_u32(N, 4u), lucy_q_ceil_div_u32(M, 8u));
    sm60_q_fp8_tiled_kernel<8, F32_OUT><<<g, b, 0, cst>>>(
        xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    if (M <= 8) {
        #if defined(LUCY_TARGET_SM121) || defined(LUCY_TARGET_SM120) || defined(LUCY_TARGET_SM100)
        if (lucy_is_sm100_plus()) {
            dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
            sm121_q_fp8_gemv_ldg256_kernel<F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        #endif
        if (lucy_is_sm89_exact()) {
            dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
            sm89_q_fp8_gemv_kernel<F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
        sm70_q_fp8_gemv_kernel<F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    // SM89 / SM121 native FP8 W8A8 MMA when M >= 16 and (K & 127) == 0 and (scale_mode < 2 || blk_k == 128)
    if ((lucy_is_sm89_exact() || lucy_is_sm100_plus()) && M >= 16 && (K & 127) == 0 && (scale_mode < 2 || blk_k == 128)) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
        sm89_q_fp8_w8a8_mma_kernel<F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    // SM70+ 0-scratch WMMA16 (BM=16 / 32 / 64)
    if (M <= 16) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 16u));
        sm70_q_fp8_wmma_kernel<16, F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
    } else if (M <= 32) {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
        sm70_q_fp8_wmma_kernel<32, F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
    } else {
        dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 64u));
        sm70_q_fp8_wmma_kernel<64, F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_out, M, N, K, out_scale, softcap);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

template <bool F32_OUT>
static inline v100_status_t q_dispatch_nvfp4_impl(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* s8_e4m3, float scale_2,
    const uint8_t* sf_swizzled_opt, void* y_out, void* ws_f16, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_u8 || !s8_e4m3 || !y_out || N <= 0 || K <= 0 || (K & 15) != 0
        || M > LUCY_Q_MAX_DIM || N > LUCY_Q_MAX_DIM || K > LUCY_Q_MAX_DIM || !isfinite(scale_2)) {
        return V100_ERR_INVALID_ARG;
    }
    if (F32_OUT && (!isfinite(out_scale) || !isfinite(softcap) || softcap < 0.0f)) return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* xp = static_cast<const __half*>(x_f16);

#if defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM61) || defined(LUCY_NO_WMMA)
    (void)sf_swizzled_opt; (void)ws_f16; (void)ws_bytes;
    dim3 b(32, 4);
    dim3 g(lucy_q_ceil_div_u32(N, 4u), lucy_q_ceil_div_u32(M, 8u));
    sm60_q_nvfp4_tiled_kernel<8, F32_OUT><<<g, b, 0, cst>>>(
        xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    if (M <= 8) {
        #if defined(LUCY_TARGET_SM121) || defined(LUCY_TARGET_SM120) || defined(LUCY_TARGET_SM100)
        if (lucy_is_sm100_plus()) {
            dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
            sm121_q_nvfp4_gemv_ldg256_kernel<F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        #endif
        dim3 g(lucy_q_ceil_div_u32(N, 4u), (uint32_t)M);
        sm70_q_nvfp4_gemv_kernel<F32_OUT><<<g, 128, 0, cst>>>(
            xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    // SM121a W4A4 fast path when sf_swizzled_opt + ws_f16 provided and M >= 32 and (K & 63) == 0
    #if defined(LUCY_TARGET_SM121) || defined(LUCY_TARGET_SM120)
    if (lucy_is_sm100_plus() && lucy_sm121_nvfp4_w4a4_enabled() && !F32_OUT
        && sf_swizzled_opt != nullptr && ws_f16 != nullptr && M >= 32 && (K & 63) == 0) {
        const size_t xq_bytes = (((size_t)M * (size_t)(K >> 1) + 255u) & ~255u);
        const size_t m_tiles = ((size_t)M + 127u) >> 7;
        const size_t k_tiles = (((size_t)(K >> 4)) + 3u) >> 2;
        const size_t xsf_bytes = ((m_tiles * k_tiles * 512u + 255u) & ~255u);
        const size_t need_ws = xq_bytes + xsf_bytes + 256u;
        if (ws_bytes >= need_ws && (((uintptr_t)ws_f16) & 15u) == 0u
            && (((uintptr_t)w_u8) & 7u) == 0u && (((uintptr_t)sf_swizzled_opt) & 3u) == 0u) {
            uint8_t* xq = static_cast<uint8_t*>(ws_f16);
            uint8_t* xsf = xq + xq_bytes;
            float* d_gsc = reinterpret_cast<float*>(xsf + xsf_bytes);
            v100_status_t qrc = v100_sm70_q_act_quant_nvfp4_f16(x_f16, xq, xsf, d_gsc, M, K, st);
            if (qrc != V100_OK) return qrc;
            dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
            sm121_q_nvfp4_w4a4_mma_kernel<F32_OUT><<<g, 128, 0, cst>>>(
                xq, xsf, d_gsc, w_u8, sf_swizzled_opt, scale_2, y_out, M, N, K, out_scale, softcap);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
    }
    #endif
    (void)sf_swizzled_opt; (void)ws_f16; (void)ws_bytes;
    // SM70+ 0-scratch W4A16 WMMA16 (2^-4 x16 zero-loss shift, K multiple of 16, pad-safe)
    if ((K & 63) == 0 && ((((uintptr_t)x_f16 | (uintptr_t)w_u8) & 15u) == 0u)) {
        if (M <= 16) {
            dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 16u));
            sm70_q_nvfp4_wmma_kernel<16, F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
        } else if (M <= 32) {
            dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 32u));
            sm70_q_nvfp4_wmma_kernel<32, F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
        } else {
            dim3 g(lucy_q_ceil_div_u32(N, 32u), lucy_q_ceil_div_u32(M, 64u));
            sm70_q_nvfp4_wmma_kernel<64, F32_OUT><<<g, 128, 0, cst>>>(
                xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 b(32, 4);
    dim3 g(lucy_q_ceil_div_u32(N, 4u), lucy_q_ceil_div_u32(M, 8u));
    sm60_q_nvfp4_tiled_kernel<8, F32_OUT><<<g, b, 0, cst>>>(
        xp, w_u8, s8_e4m3, scale_2, y_out, M, N, K, out_scale, softcap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

extern "C" {


v100_status_t v100_sm70_q_linear_w8a16_f16(
    const void* x_f16, const int8_t* w_i8, const void* w_sc_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st
) {
    return q_dispatch_w8a16_impl<false>(x_f16, w_i8, w_sc_f16, y_f16, M, N, K, 1.0f, 0.0f, st);
}

v100_status_t v100_sm70_q_linear_w8a16_f32(
    const void* x_f16, const int8_t* w_i8, const void* w_sc_f16, float* y_f32,
    int32_t M, int32_t N, int32_t K, float out_scale, float softcap, void* st
) {
    return q_dispatch_w8a16_impl<true>(x_f16, w_i8, w_sc_f16, y_f32, M, N, K, out_scale, softcap, st);
}

v100_status_t v100_sm70_q_linear_int4_affine_f16(
    const void* x_f16, const uint32_t* qw_u32, const void* wmeta_h2, void* y_f16,
    void* ws_f16, size_t ws_bytes, int32_t M, int32_t N, int32_t K, int32_t group_size, void* st
) {
    return q_dispatch_int4_impl<false>(x_f16, qw_u32, wmeta_h2, y_f16, ws_f16, ws_bytes, M, N, K, group_size, 1.0f, 0.0f, st);
}

v100_status_t v100_sm70_q_linear_int4_affine_f32(
    const void* x_f16, const uint32_t* qw_u32, const void* wmeta_h2, float* y_f32,
    void* ws_f16, size_t ws_bytes, int32_t M, int32_t N, int32_t K, int32_t group_size,
    float out_scale, float softcap, void* st
) {
    return q_dispatch_int4_impl<true>(x_f16, qw_u32, wmeta_h2, y_f32, ws_f16, ws_bytes, M, N, K, group_size, out_scale, softcap, st);
}

v100_status_t v100_sm70_q_moe_mxfp4_wmma_f16(
    const void* h_lat_f16, const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const void* groups, const int32_t* d_num_groups,
    void* mid_f16, float* y_grp_f32,
    int32_t n_inter, int32_t k_lat, float clamp_scale, int32_t max_groups, void* st
) {
    if (!h_lat_f16 || !w1_u8 || !sc1_u8 || !w2_u8 || !sc2_u8
        || !groups || !d_num_groups || !mid_f16 || !y_grp_f32
        || n_inter <= 0 || n_inter > LUCY_Q_MAX_DIM || (n_inter & 31) != 0
        || k_lat <= 0 || k_lat > LUCY_Q_MAX_DIM || (k_lat & 31) != 0
        || !(clamp_scale > 0.0f) || max_groups <= 0 || max_groups > 65535)
        return V100_ERR_INVALID_ARG;
    if (((((uintptr_t)h_lat_f16) | ((uintptr_t)w1_u8) | ((uintptr_t)w2_u8) | ((uintptr_t)mid_f16)) & 15u) != 0u
        || (((((uintptr_t)groups) | ((uintptr_t)d_num_groups) | ((uintptr_t)y_grp_f32)) & 3u) != 0u))
        return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const lucy_q_moe_grp16_t* gptr = static_cast<const lucy_q_moe_grp16_t*>(groups);
    const uint32_t gy = (max_groups < 128) ? (uint32_t)max_groups : 128u;
#ifndef LUCY_NO_WMMA
    {
        dim3 g1(lucy_q_ceil_div_u32(n_inter, 32u), gy);
        sm70_q_moe_mxfp4_wmma_stage_kernel<true><<<g1, 128, 0, cst>>>(
            static_cast<const __half*>(h_lat_f16), w1_u8, sc1_u8,
            gptr, d_num_groups, mid_f16, n_inter, k_lat, clamp_scale, max_groups);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        dim3 g2(lucy_q_ceil_div_u32(k_lat, 32u), gy);
        sm70_q_moe_mxfp4_wmma_stage_kernel<false><<<g2, 128, 0, cst>>>(
            static_cast<const __half*>(mid_f16), w2_u8, sc2_u8,
            gptr, d_num_groups, y_grp_f32, k_lat, n_inter, clamp_scale, max_groups);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#else
    {
        dim3 b(32, 4);
        dim3 g1(lucy_q_ceil_div_u32(n_inter, 4u), gy);
        sm60_q_moe_mxfp4_grp16_stage_kernel<true><<<g1, b, 0, cst>>>(
            static_cast<const __half*>(h_lat_f16), w1_u8, sc1_u8,
            gptr, d_num_groups, mid_f16, n_inter, k_lat, clamp_scale, max_groups);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        dim3 g2(lucy_q_ceil_div_u32(k_lat, 4u), gy);
        sm60_q_moe_mxfp4_grp16_stage_kernel<false><<<g2, b, 0, cst>>>(
            static_cast<const __half*>(mid_f16), w2_u8, sc2_u8,
            gptr, d_num_groups, y_grp_f32, k_lat, n_inter, clamp_scale, max_groups);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
}


v100_status_t v100_sm70_q_linear_fp8_f16(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, float scale_scalar,
    int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, void* st
) {
    return q_dispatch_fp8_impl<false>(x_f16, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_f16, ws_f16, ws_bytes, m, n, k, 1.0f, 0.0f, st);
}

v100_status_t v100_sm70_q_linear_fp8_f32(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, float scale_scalar,
    int32_t scale_mode, int32_t blk_n, int32_t blk_k,
    float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, float out_scale, float softcap, void* st
) {
    return q_dispatch_fp8_impl<true>(x_f16, w_fp8, scale_ptr, scale_scalar, scale_mode, blk_n, blk_k, y_f32, ws_f16, ws_bytes, m, n, k, out_scale, softcap, st);
}

v100_status_t v100_sm70_q_linear_nvfp4_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* s8_e4m3, float scale_2,
    const uint8_t* sf_swizzled_opt, void* y_f16, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, void* st
) {
    return q_dispatch_nvfp4_impl<false>(x_f16, w_u8, s8_e4m3, scale_2, sf_swizzled_opt, y_f16, ws_f16, ws_bytes, m, n, k, 1.0f, 0.0f, st);
}

v100_status_t v100_sm70_q_linear_nvfp4_f32(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* s8_e4m3, float scale_2,
    const uint8_t* sf_swizzled_opt, float* y_f32, void* ws_f16, size_t ws_bytes,
    int32_t m, int32_t n, int32_t k, float out_scale, float softcap, void* st
) {
    return q_dispatch_nvfp4_impl<true>(x_f16, w_u8, s8_e4m3, scale_2, sf_swizzled_opt, y_f32, ws_f16, ws_bytes, m, n, k, out_scale, softcap, st);
}

v100_status_t v100_sm70_q_act_quant_nvfp4_f16(
    const void* x_f16, uint8_t* x_q_u8, uint8_t* x_sf_swizzled, float* d_global_scale,
    int32_t m, int32_t k, void* st
) {
    if (m <= 0) return V100_OK;
    if (!x_f16 || !x_q_u8 || !d_global_scale || k <= 0 || (k & 15) != 0
        || m > LUCY_Q_MAX_DIM || k > LUCY_Q_MAX_DIM) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (cudaMemsetAsync(d_global_scale, 0, sizeof(float), cst) != cudaSuccess) return V100_ERR_CUDA;
    int64_t total_elems = (int64_t)m * (int64_t)k;
    int64_t blks1 = 1 + (total_elems - 1) / 256;
    int g1 = (int)(blks1 < 1024 ? blks1 : 1024);
    sm70_q_act_quant_nvfp4_amax_kernel<<<g1, 256, 0, cst>>>(static_cast<const __half*>(x_f16), d_global_scale, total_elems);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    int64_t total_g = (int64_t)m * (int64_t)(k >> 4);
    int64_t blks2 = 1 + (total_g - 1) / 256;
    int g2 = (int)(blks2 < 4096 ? blks2 : 4096);
    sm70_q_act_quant_nvfp4_pack_kernel<<<g2, 256, 0, cst>>>(
        static_cast<const __half*>(x_f16), x_q_u8, x_sf_swizzled, d_global_scale, m, k);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    sm70_q_act_quant_nvfp4_finalize_scale_kernel<<<1, 1, 0, cst>>>(d_global_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_q_moe_fp8_block_f16(
    const void* x_f16, const uint8_t* w_fp8, const void* scale_ptr, int32_t scale_mode,
    const void* groups, const int32_t* d_num_groups, void* y_f16,
    int32_t n, int32_t k, int32_t blk_n, int32_t blk_k, int32_t max_groups, void* st
) {
    if (!x_f16 || !w_fp8 || !groups || !d_num_groups || !y_f16
        || n <= 0 || k <= 0 || n > LUCY_Q_MAX_DIM || k > LUCY_Q_MAX_DIM
        || max_groups <= 0 || max_groups > 65535 || scale_mode < 0 || scale_mode > 3) {
        return V100_ERR_INVALID_ARG;
    }
    if (scale_mode >= 1 && !scale_ptr) return V100_ERR_INVALID_ARG;
    if (scale_mode >= 2 && (blk_n <= 0 || blk_k <= 0)) return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const lucy_q_moe_grp16_t* gptr = static_cast<const lucy_q_moe_grp16_t*>(groups);
    const uint32_t gy = (max_groups < 128) ? (uint32_t)max_groups : 128u;
#ifndef LUCY_NO_WMMA
    dim3 g(lucy_q_ceil_div_u32(n, 32u), gy);
    sm70_q_moe_fp8_block_wmma_kernel<<<g, 128, 0, cst>>>(
        static_cast<const __half*>(x_f16), w_fp8, scale_ptr, scale_mode,
        gptr, d_num_groups, static_cast<__half*>(y_f16), n, k, blk_n, blk_k, max_groups);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#else
    dim3 b(32, 4);
    dim3 g(lucy_q_ceil_div_u32(n, 4u), gy);
    sm60_q_moe_fp8_block_kernel<<<g, b, 0, cst>>>(
        static_cast<const __half*>(x_f16), w_fp8, scale_ptr, scale_mode,
        gptr, d_num_groups, static_cast<__half*>(y_f16), n, k, blk_n, blk_k, max_groups);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
}

} // extern "C"

