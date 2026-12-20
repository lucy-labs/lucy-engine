#pragma once
// Unified Quantization Layer Tier-1: Compile-Time Codec & Epilogue Traits
// Flat header under cuda/src/ for check_abi_parity.py compatibility (AGENTS.md).
#include "lucy_ptx_common.cuh"
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Unified Epilogue store (F16 or F32 with optional out_scale & tanh softcap)
template <bool F32_OUT>
__device__ __forceinline__ void q_epilogue_store(
    void* __restrict__ y_out, size_t idx, float v, float out_scale, float softcap
) {
    if (F32_OUT) {
        v *= out_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        static_cast<float*>(y_out)[idx] = v;
    } else {
        static_cast<__half*>(y_out)[idx] = __float2half(v);
    }
}

// W8A16 exact 0-ULP bit-trick: 4x int8_t [-128..127] -> 2x __half2 in [-1.0, +127/128]
// Uses IEEE-754 FP16 exponent 2^3=8.0 (0x4800, ULP=1/128): (0x4800 | (b^0x80)) - 9.0 == b / 128.0 exact!
// Keeping weights in [-1, 1) prevents weight-side FP16 overflow in SM70 WMMA16 (FP32 accumulate)
// and SM60 __hfma2 (paired with a non-finite partial-sum FP32 fallback for extreme activations);
// epilogue multiplies accumulator by (128.0f * w_sc[n]) once in FP32.
__device__ __forceinline__ void q_w8_unpack4_norm128_to_h2x2(
    uint32_t w_i8x4, __half2& h01, __half2& h23
) {
    const uint32_t u = w_i8x4 ^ 0x80808080u;
    const uint32_t p01 = ptx_prmt_b32(u, 0x48004800u, 0x5150u);
    const uint32_t p23 = ptx_prmt_b32(u, 0x48004800u, 0x5352u);
    const __half2 neg9 = __float2half2_rn(-9.0f);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&p01), neg9);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&p23), neg9);
}

// Int4Affine (FQ4 gs=128 / AWQ gs=64 / Q4A gs=32): unpack 8x uint4 codes
// Packed u32 layout: byte j has lo4 = q[j], hi4 = q[4+j] (q in 0..15).
// w = q * scale + bias (wmeta __half2 = {scale, bias}). Exact 0x6400 bit-trick.
__device__ __forceinline__ void q_int4_unpack8_to_h2x4(
    uint32_t u, __half2 sc2, __half2 bias2,
    __half2& w01, __half2& w23, __half2& w45, __half2& w67
) {
    const __half2 neg1024 = __float2half2_rn(-1024.0f);
    const uint32_t u01 = ptx_prmt_b32(u, 0u, 0x4140u);
    const uint32_t u23 = ptx_prmt_b32(u, 0u, 0x4342u);
    const uint32_t h01 = ptx_lop3_b32<0xEA>(u01, 0x000F000Fu, 0x64006400u);
    const uint32_t h23 = ptx_lop3_b32<0xEA>(u23, 0x000F000Fu, 0x64006400u);
    const uint32_t h45 = ptx_lop3_b32<0xEA>(u01 >> 4, 0x000F000Fu, 0x64006400u);
    const uint32_t h67 = ptx_lop3_b32<0xEA>(u23 >> 4, 0x000F000Fu, 0x64006400u);
    w01 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h01), neg1024), sc2, bias2);
    w23 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h23), neg1024), sc2, bias2);
    w45 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h45), neg1024), sc2, bias2);
    w67 = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&h67), neg1024), sc2, bias2);
}

// Mxfp4E8m0 exact PTX E2M1 unpack (4 nibbles in low 16 bits -> 2x __half2)
__device__ __forceinline__ void q_mxfp4x4_e2m1_to_h2x2(
    uint32_t pk16, __half2& h01, __half2& h23
) {
    const uint32_t pk_sh4 = pk16 << 4;
    const uint32_t t01 = ptx_prmt_b32(pk16, pk_sh4, 0x0040u);
    const uint32_t t23 = ptx_prmt_b32(pk16, pk_sh4, 0x1050u);
    const uint32_t s01 = t01 & 0x80008000u;
    const uint32_t s23 = t23 & 0x80008000u;
    const uint32_t u01 = ptx_lop3_b32<0xF8>(s01, t01 >> 3, 0x0E000E00u);
    const uint32_t u23 = ptx_lop3_b32<0xF8>(s23, t23 >> 3, 0x0E000E00u);
    const uint32_t c16384_u = 0x74007400u;
    const __half2 c16384 = *reinterpret_cast<const __half2*>(&c16384_u);
    h01 = __hmul2(*reinterpret_cast<const __half2*>(&u01), c16384);
    h23 = __hmul2(*reinterpret_cast<const __half2*>(&u23), c16384);
}

// Mxfp4E8m0 Per-Row Overflow-Free Scale Shift (BIAS=11 -> max |w| = 6*2^11 = 12288 < 65504)
// Handles e==255 (MXFP4 NaN->0), e==0 (2^-127), and subnormal exact power-of-2 down to 2^-24.
__device__ __forceinline__ __half2 q_mxfp4_shifted_scale_h2(uint8_t e_blk, uint8_t e_row_max) {
    if (e_blk == 255u || e_row_max == 255u) return __float2half2_rn(0.0f);
    const int diff = (int)e_blk - (int)e_row_max + 11;
    if (diff < -24) return __float2half2_rn(0.0f);
    uint16_t hbits;
    if (diff >= -14) {
        const int clamped = (diff > 15) ? 15 : diff;
        hbits = (uint16_t)((clamped + 15) << 10);
    } else {
        hbits = (uint16_t)(1u << (diff + 24));
    }
    const uint32_t h2bits = ((uint32_t)hbits << 16) | (uint32_t)hbits;
    return *reinterpret_cast<const __half2*>(&h2bits);
}

__device__ __forceinline__ float q_mxfp4_row_epilogue_scale(uint8_t e_row_max) {
    if (e_row_max == 255u) return 0.0f;
    return ldexpf(1.0f, (int)e_row_max - 138); // 2^(e_row_max - 127 - 11)
}

__device__ __forceinline__ float q_clamped_relu2_f32(float x, float scale) {
    const float c = scale * tanhf(x / scale);
    const float r = isnan(c) ? c : ((c > 0.0f) ? c : 0.0f);
    return r * r;
}

// Fast 0x6400 vectorized Int4Affine (GS in {32, 64, 128}) dequantization to FP16 workspace
// (used only when caller explicitly supplies a 16B-aligned workspace for large-M >= 128 GEMM).
template <int GS>
__global__ void sm70_q_int4_dequant_f16_kernel(
    const uint32_t* __restrict__ qw,
    const __half2* __restrict__ wmeta,
    __half* __restrict__ out_f16,
    int32_t N, int32_t K
) {
    const int32_t k8 = K >> 3;
    const int32_t n_groups = K / GS;
    constexpr int GS_DIV8_SHIFT = (GS == 32) ? 2 : ((GS == 64) ? 3 : 4);
    const int64_t total = (int64_t)N * (int64_t)k8;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
         idx < total; idx += stride) {
        const int32_t row = (int32_t)(idx / k8);
        const int32_t w = (int32_t)(idx - (int64_t)row * k8);
        const uint32_t word = __ldg(qw + idx);
        const __half2 m2 = __ldg(wmeta + (size_t)row * (size_t)n_groups + (size_t)(w >> GS_DIV8_SHIFT));
        __half2 w01, w23, w45, w67;
        q_int4_unpack8_to_h2x4(word, __low2half2(m2), __high2half2(m2), w01, w23, w45, w67);
        const uint4 out4 = make_uint4(
            *reinterpret_cast<const uint32_t*>(&w01),
            *reinterpret_cast<const uint32_t*>(&w23),
            *reinterpret_cast<const uint32_t*>(&w45),
            *reinterpret_cast<const uint32_t*>(&w67));
        *reinterpret_cast<uint4*>(out_f16 + idx * 8) = out4;
    }
}

// ---- Tier-2 Unified Quant Codecs: FP8 E4M3FN & NVFP4 E2M1 (Report #109) ----

// FP8 E4M3FN -> FP32 (bit-exact across all 256 byte codes; 0x7F/0xFF NaN -> 0.0f)
__device__ __forceinline__ float q_fp8_e4m3_to_f32(uint8_t v) {
    if ((v & 0x7Fu) == 0x7Fu) return 0.0f;
    uint32_t w = (uint32_t)v << 8;
    uint32_t s = w & 0x8000u;
    uint32_t u = ptx_lop3_b32<0xF8>(s, w >> 1, 0x3F80u);
    uint16_t h16 = (uint16_t)u;
    return __half2float(*reinterpret_cast<const __half*>(&h16)) * 256.0f;
}

// FP8 E4M3FN x4 (uint32_t) -> 2x biased __half2 (exact value * 2^-8; branchless SWAR 0x7F/0xFF -> 0)
__device__ __forceinline__ void q_fp8x4_e4m3_to_biased_h2x2(
    uint32_t w4, __half2& u01_h2, __half2& u23_h2
) {
    const uint32_t m7 = w4 & 0x7F7F7F7Fu;
    const uint32_t nan_b = (m7 + 0x01010101u) & 0x80808080u;
    const uint32_t zmask = nan_b | (nan_b - (nan_b >> 7));
    w4 &= ~zmask;
    const uint32_t p01 = ptx_prmt_b32(w4, 0u, 0x1404u);
    const uint32_t p23 = ptx_prmt_b32(w4, 0u, 0x3424u);
    const uint32_t s01 = p01 & 0x80008000u;
    const uint32_t s23 = p23 & 0x80008000u;
    const uint32_t u01 = ptx_lop3_b32<0xF8>(s01, p01 >> 1, 0x3F803F80u);
    const uint32_t u23 = ptx_lop3_b32<0xF8>(s23, p23 >> 1, 0x3F803F80u);
    u01_h2 = *reinterpret_cast<const __half2*>(&u01);
    u23_h2 = *reinterpret_cast<const __half2*>(&u23);
}

// Alignment-safe 32-bit little-endian loader for byte-offset external ABI pointers (P2-7)
__device__ __forceinline__ uint32_t q_load_u32_safe(const uint8_t* p) {
    if ((((uintptr_t)p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    return (uint32_t)__ldg(p)
        | ((uint32_t)__ldg(p + 1) << 8)
        | ((uint32_t)__ldg(p + 2) << 16)
        | ((uint32_t)__ldg(p + 3) << 24);
}

// FP8 4-mode scale loader:
//   0 = PerTensorF32 (scale_scalar)
//   1 = PerRowF32    (float[N])
//   2 = Block128x128F32  (float[ceil(N/blk_n), ceil(K/blk_k)])
//   3 = Block128x128E8m0 (uint8[ceil(N/blk_n), ceil(K/blk_k)])
__device__ __forceinline__ float q_fp8_load_scale(
    const void* __restrict__ scale_ptr, float scale_scalar, int32_t scale_mode,
    int32_t row, int32_t kb, int32_t blk_n, int32_t n_kblk
) {
    if (scale_mode == 0 || !scale_ptr) return scale_scalar;
    if (scale_mode == 1) return __ldg(static_cast<const float*>(scale_ptr) + row);
    const int32_t nb = (blk_n > 0) ? (row / blk_n) : 0;
    const size_t idx = (size_t)nb * (size_t)n_kblk + (size_t)kb;
    if (scale_mode == 2) return __ldg(static_cast<const float*>(scale_ptr) + idx);
    const uint8_t e = __ldg(static_cast<const uint8_t*>(scale_ptr) + idx);
    if (e == 255u) return 0.0f;
    return (e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)e << 23);
}

// NVFP4 2^-4 (x16) zero-loss FP16 scale shift: E4M3FN s8 -> s8 * 2^-4 in [2^-13, 28.0]
// Multiplying by E2M1 in {0, 0.5..6.0} stays in FP16 normal [2^-14, 168.0] with rel_err == 0.0!
__device__ __forceinline__ __half2 q_fp8_e4m3_to_shift4_h2(uint8_t s8) {
    if ((s8 & 0x7Fu) == 0x7Fu) return __float2half2_rn(0.0f);
    const uint32_t w = (uint32_t)s8 << 8;
    const uint32_t s = w & 0x8000u;
    const uint32_t u = ptx_lop3_b32<0xF8>(s, w >> 1, 0x3F80u) & 0xFFFFu;
    const uint32_t h2u = (u << 16) | u;
    const uint32_t c16_u = 0x4C004C00u; // 16.0h
    return __hmul2(*reinterpret_cast<const __half2*>(&h2u), *reinterpret_cast<const __half2*>(&c16_u));
}

// FP32 -> FP4 E2M1 exact RNE with NaN -> 0 guard (7/7 midpoints exact)
__device__ __forceinline__ uint8_t q_f32_to_fp4_e2m1_rne(float x) {
    if (!(x == x)) return 0u;
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return (uint8_t)(sign | mag);
}

// FP32 -> FP8 E4M3FN exact RNE (252/252 midpoints exact, +/-448 saturate, NaN -> 0x7F)
__device__ __forceinline__ uint8_t q_f32_to_fp8_e4m3_rne(float x) {
    if (!(x == x)) return 0x7Fu;
    const uint32_t bits = __float_as_uint(x);
    const uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    const float a = fabsf(x);
    if (a >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (a < 0.0009765625f) return sign;
    if (a < 0.015625f) {
        int q = __float2int_rn(a * 512.0f);
        if (q >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)q);
    }
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    uint32_t q = mant >> 20;
    const uint32_t rem = mant & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (q & 1u) != 0u)) {
        q += 1u;
        if (q == 8u) { q = 0u; exp += 1; }
    }
    const int e4 = exp + 7;
    if (e4 > 15 || (e4 == 15 && q >= 7u)) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)e4 << 3) | q);
}
