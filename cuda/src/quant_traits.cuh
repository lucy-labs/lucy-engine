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

// Mxfp4E8m0 Per-Row Overflow-Free Scale Shift (BIAS=11 -> max |w| = 6*2^11 = 12288 < 65504)
__device__ __forceinline__ __half2 q_mxfp4_shifted_scale_h2(uint8_t e_blk, uint8_t e_row_max) {
    const int diff = (int)e_blk - (int)e_row_max + 11;
    if (diff < -14) return __float2half2_rn(0.0f);
    const int clamped = (diff > 15) ? 15 : diff;
    const uint16_t hbits = (uint16_t)((clamped + 15) << 10);
    const uint32_t h2bits = ((uint32_t)hbits << 16) | (uint32_t)hbits;
    return *reinterpret_cast<const __half2*>(&h2bits);
}

__device__ __forceinline__ float q_mxfp4_row_epilogue_scale(uint8_t e_row_max) {
    return ldexpf(1.0f, (int)e_row_max - 138); // 2^(e_row_max - 127 - 11)
}
