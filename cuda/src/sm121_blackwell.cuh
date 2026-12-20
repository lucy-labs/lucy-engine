/* Native Blackwell (sm_100a / sm_120a / sm_121a) CUDA/PTX acceleration kernels.
 * Zero-pollution 256-bit (LDG.256) and 128-bit streaming weight loads with
 * L1::no_allocate + L2::evict_first cache hints to preserve L2 residency for
 * activations, KV cache, and recurrent states, plus hardware FP4 E2M1 unpack.
 */
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <stdint.h>
#include <stdlib.h>

static inline bool lucy_is_sm100_plus() {
#if defined(LUCY_TARGET_SM60)
    return false;
#elif defined(LUCY_TARGET_SM121) || defined(LUCY_TARGET_SM120) || defined(LUCY_TARGET_SM100)
    return true;
#else
    static std::atomic<int> s_cc_major_p1[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int enc = s_cc_major_p1[dev].load(std::memory_order_relaxed);
    if (enc == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 0) {
            enc = maj + 1;
        } else {
            enc = 1;
        }
        s_cc_major_p1[dev].store(enc, std::memory_order_relaxed);
    }
    return (enc - 1) >= 10;
#endif
}

static inline bool lucy_sm121_m8_use_gemv() {
    static std::atomic<int> s_mode_p1;
    int enc = s_mode_p1.load(std::memory_order_relaxed);
    if (enc == 0) {
        const char* env = getenv("LUCY_SM121_M8_GEMV");
        enc = (env && env[0] == '1') ? 2 : 1;
        s_mode_p1.store(enc, std::memory_order_relaxed);
    }
    return enc == 2;
}

/* ---- Blackwell PTX streaming loads (L1 bypass + L2 evict_first) ---- */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__device__ __forceinline__ uint64_t lucy_sm121_evict_first_policy() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint16_t lucy_ld_w_u16(const uint16_t* p) {
    uint64_t pol = lucy_sm121_evict_first_policy();
    uint16_t v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.b16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t lucy_ld_w_u32(const uint32_t* p) {
    uint64_t pol = lucy_sm121_evict_first_policy();
    uint32_t v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 lucy_ld_w_u4_pol(const uint4* p, uint64_t pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 lucy_ld_w_u4(const uint4* p) {
    return lucy_ld_w_u4_pol(p, lucy_sm121_evict_first_policy());
}

/* 256-bit (32-byte) global streaming load: 1 instruction = 1,024 B/warp.
 * Caller must guarantee 32-byte alignment of `p`. */
__device__ __forceinline__ void lucy_ld_w_u8(const void* p, uint4& lo, uint4& hi) {
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(p));
}

#else
__device__ __forceinline__ uint16_t lucy_ld_w_u16(const uint16_t* p) { return __ldg(p); }
__device__ __forceinline__ uint32_t lucy_ld_w_u32(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint4 lucy_ld_w_u4_pol(const uint4* p, uint64_t) { return __ldg(p); }
__device__ __forceinline__ uint4 lucy_ld_w_u4(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ uint64_t lucy_sm121_evict_first_policy() { return 0ull; }
__device__ __forceinline__ void lucy_ld_w_u8(const void* p, uint4& lo, uint4& hi) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    lo = __ldg(&q[0]);
    hi = __ldg(&q[1]);
}
#endif

/* Blackwell native FP4 (E2M1x2) -> FP16x2 hardware conversion (sm_100a/120a/121a/f),
 * with bit-exact FP16 LUT fallback for portable compute_121 PTX and older SM targets. */
__device__ __forceinline__ __half2 lucy_sm121_e2m1x2_to_h2(uint32_t packed_byte) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)
    uint16_t b = (uint16_t)(packed_byte & 0xFFu);
    uint32_t h2_u32;
    asm("{ .reg .b8 _lo, _hi; mov.b16 {_lo, _hi}, %1; cvt.rn.f16x2.e2m1x2 %0, _lo; }"
        : "=r"(h2_u32) : "h"(b));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    static constexpr uint16_t kE2M1F16[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    uint32_t h2_u32 = (uint32_t)kE2M1F16[packed_byte & 0xFu] | ((uint32_t)kE2M1F16[(packed_byte >> 4) & 0xFu] << 16);
    return *reinterpret_cast<const __half2*>(&h2_u32);
#endif
}

/* Self-contained fast INT8x4 -> FP16x2 pair unpack (bit-exact for -128..127). */
__device__ __forceinline__ void lucy_sm121_i8x4_to_h2x2(uint32_t u4, __half2& h01, __half2& h23) {
    uint32_t x = u4 ^ 0x80808080u;
    const __half2 bias = __float2half2_rn(-1152.0f);
    uint32_t lo = __byte_perm(x, 0x0064u, 0x4140u);
    uint32_t hi = __byte_perm(x, 0x0064u, 0x4342u);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&lo), bias);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&hi), bias);
}

__device__ __forceinline__ float lucy_sm121_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float lucy_sm121_dot16(uint4 wi, uint4 xv0, uint4 xv1, float acc) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    lucy_sm121_i8x4_to_h2x2(wi.x, h0, h1);
    lucy_sm121_i8x4_to_h2x2(wi.y, h2, h3);
    lucy_sm121_i8x4_to_h2x2(wi.z, h4, h5);
    lucy_sm121_i8x4_to_h2x2(wi.w, h6, h7);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    float2 fw, fx;
    fw = __half22float2(h0); fx = __half22float2(xh0[0]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h1); fx = __half22float2(xh0[1]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h2); fx = __half22float2(xh0[2]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h3); fx = __half22float2(xh0[3]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h4); fx = __half22float2(xh1[0]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h5); fx = __half22float2(xh1[1]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h6); fx = __half22float2(xh1[2]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    fw = __half22float2(h7); fx = __half22float2(xh1[3]); acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    return acc;
}

/* Unpack 16 INT8 weights (uint4) into 8 float2 pairs (16 FP32 regs) for reuse across TM tokens. */
__device__ __forceinline__ void lucy_sm121_unpack16_f2(uint4 w, float2 fw[8]) {
    __half2 h0, h1;
    lucy_sm121_i8x4_to_h2x2(w.x, h0, h1); fw[0] = __half22float2(h0); fw[1] = __half22float2(h1);
    lucy_sm121_i8x4_to_h2x2(w.y, h0, h1); fw[2] = __half22float2(h0); fw[3] = __half22float2(h1);
    lucy_sm121_i8x4_to_h2x2(w.z, h0, h1); fw[4] = __half22float2(h0); fw[5] = __half22float2(h1);
    lucy_sm121_i8x4_to_h2x2(w.w, h0, h1); fw[6] = __half22float2(h0); fw[7] = __half22float2(h1);
}

__device__ __forceinline__ float lucy_sm121_fma16_f2(
    const float2 fw[8], uint4 xv0, uint4 xv1, float acc
) {
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __half22float2(xh0[j]);
        acc = fmaf(fx.x, fw[j].x, fmaf(fx.y, fw[j].y, acc));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __half22float2(xh1[j]);
        acc = fmaf(fx.x, fw[4 + j].x, fmaf(fx.y, fw[4 + j].y, acc));
    }
    return acc;
}

__device__ __forceinline__ float lucy_sm121_dot32(
    uint4 wlo, uint4 whi, uint4 xv0, uint4 xv1, uint4 xv2, uint4 xv3, float acc
) {
    acc = lucy_sm121_dot16(wlo, xv0, xv1, acc);
    acc = lucy_sm121_dot16(whi, xv2, xv3, acc);
    return acc;
}

/* ==========================================================================
 * 1. Blackwell M=1 4-Rows-Per-Warp 256-bit Streaming W8A16 GEMV
 *    Requires (K & 1023) == 0 and 32-byte aligned w_i8.
 *    Amortizes x loads 4x, issues 2-way pipelined LDG.256 with L1/L2 bypass.
 * ========================================================================== */
template <bool F32_OUT = false>
__global__ void __launch_bounds__(128, 4)
sm121_w8a16_gemv_256b_m1_r4_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_void,
    int32_t N, int32_t K
) {
    const int32_t n0 = (blockIdx.x * 4 + threadIdx.y) * 4;
    const int32_t lane = threadIdx.x;
    if (n0 >= N) return;
    const bool v1 = (n0 + 1) < N;
    const bool v2 = (n0 + 2) < N;
    const bool v3 = (n0 + 3) < N;
    const int8_t* r0 = w_i8 + (size_t)(n0 + 0) * K;
    const int8_t* r1 = v1 ? (r0 + (size_t)K) : r0;
    const int8_t* r2 = v2 ? (r0 + (size_t)2 * K) : r0;
    const int8_t* r3 = v3 ? (r0 + (size_t)3 * K) : r0;
    const int32_t k32 = K >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t i = lane; i < k32; i += 32) {
        const size_t byte_off = (size_t)i << 5;
        uint4 w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h;
        lucy_ld_w_u8(r0 + byte_off, w0l, w0h);
        if (v1) lucy_ld_w_u8(r1 + byte_off, w1l, w1h);
        const uint4* xp = reinterpret_cast<const uint4*>(x) + (i << 2);
        uint4 xv0 = __ldg(&xp[0]);
        uint4 xv1 = __ldg(&xp[1]);
        uint4 xv2 = __ldg(&xp[2]);
        uint4 xv3 = __ldg(&xp[3]);
        if (v2) lucy_ld_w_u8(r2 + byte_off, w2l, w2h);
        a0 = lucy_sm121_dot32(w0l, w0h, xv0, xv1, xv2, xv3, a0);
        if (v3) lucy_ld_w_u8(r3 + byte_off, w3l, w3h);
        if (v1) a1 = lucy_sm121_dot32(w1l, w1h, xv0, xv1, xv2, xv3, a1);
        if (v2) a2 = lucy_sm121_dot32(w2l, w2h, xv0, xv1, xv2, xv3, a2);
        if (v3) a3 = lucy_sm121_dot32(w3l, w3h, xv0, xv1, xv2, xv3, a3);
    }
    float s0 = lucy_sm121_warp_reduce_sum(a0) * __half2float(__ldg(&w_sc[n0 + 0]));
    float s1 = v1 ? (lucy_sm121_warp_reduce_sum(a1) * __half2float(__ldg(&w_sc[n0 + 1]))) : 0.0f;
    float s2 = v2 ? (lucy_sm121_warp_reduce_sum(a2) * __half2float(__ldg(&w_sc[n0 + 2]))) : 0.0f;
    float s3 = v3 ? (lucy_sm121_warp_reduce_sum(a3) * __half2float(__ldg(&w_sc[n0 + 3]))) : 0.0f;
    if (lane == 0) {
        if constexpr (F32_OUT) {
            float* yf = reinterpret_cast<float*>(y_void);
            yf[n0 + 0] = s0;
            if (v1) yf[n0 + 1] = s1;
            if (v2) yf[n0 + 2] = s2;
            if (v3) yf[n0 + 3] = s3;
        } else {
            __half* yh = reinterpret_cast<__half*>(y_void);
            yh[n0 + 0] = __float2half(s0);
            if (v1) yh[n0 + 1] = __float2half(s1);
            if (v2) yh[n0 + 2] = __float2half(s2);
            if (v3) yh[n0 + 3] = __float2half(s3);
        }
    }
}

/* ==========================================================================
 * 2. Blackwell M=1..8 Software-Pipelined 256-bit Streaming W8A16 GEMV
 *    Requires (K & 1023) == 0 and 32-byte aligned w_i8.
 * ========================================================================== */
template <int TM, bool F32_OUT = false>
__global__ void __launch_bounds__(128, 4)
sm121_w8a16_gemv_256b_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_void,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * 4 + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int8_t* wrow = w_i8 + (size_t)n * K;
    const int32_t k32 = K >> 5;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    uint4 cur_lo, cur_hi;
    lucy_ld_w_u8(wrow + ((size_t)lane << 5), cur_lo, cur_hi);
    for (int32_t i = lane; i < k32; i += 32) {
        uint4 nxt_lo, nxt_hi;
        const int32_t ni = i + 32;
        if (ni < k32) {
            lucy_ld_w_u8(wrow + ((size_t)ni << 5), nxt_lo, nxt_hi);
        }
        float2 fw[8];
        lucy_sm121_unpack16_f2(cur_lo, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        lucy_sm121_unpack16_f2(cur_hi, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        cur_lo = nxt_lo; cur_hi = nxt_hi;
    }
    const float sc = __half2float(__ldg(&w_sc[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = lucy_sm121_warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (F32_OUT) reinterpret_cast<float*>(y_void)[(size_t)m * N + n] = v;
            else reinterpret_cast<__half*>(y_void)[(size_t)m * N + n] = __float2half(v);
        }
    }
}

/* ==========================================================================
 * 3. Blackwell Fused Dual / Triple / Shared-Down / Shared-GateUp 256-bit
 * ========================================================================== */
__global__ void __launch_bounds__(128, 4)
sm121_v15_w8a16_dual_gemv_256b_m1_r4_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    int32_t K
) {
    const int32_t b0 = (N0 + 15) >> 4;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n0, N;
    if (blockIdx.x < b0) {
        n0 = (blockIdx.x * 4 + wid) * 4; N = N0; wp = w0; scp = sc0; yp = y0;
    } else {
        n0 = ((blockIdx.x - b0) * 4 + wid) * 4; N = N1; wp = w1; scp = sc1; yp = y1;
    }
    if (n0 >= N) return;
    const bool v1 = (n0 + 1) < N, v2 = (n0 + 2) < N, v3 = (n0 + 3) < N;
    const int8_t* r0 = wp + (size_t)(n0 + 0) * K;
    const int8_t* r1 = v1 ? (r0 + (size_t)K) : r0;
    const int8_t* r2 = v2 ? (r0 + (size_t)2 * K) : r0;
    const int8_t* r3 = v3 ? (r0 + (size_t)3 * K) : r0;
    const int32_t k32 = K >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t i = lane; i < k32; i += 32) {
        const size_t bo = (size_t)i << 5;
        uint4 w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h;
        lucy_ld_w_u8(r0 + bo, w0l, w0h);
        if (v1) lucy_ld_w_u8(r1 + bo, w1l, w1h);
        const uint4* xp = reinterpret_cast<const uint4*>(x) + (i << 2);
        uint4 xv0 = __ldg(&xp[0]), xv1 = __ldg(&xp[1]), xv2 = __ldg(&xp[2]), xv3 = __ldg(&xp[3]);
        if (v2) lucy_ld_w_u8(r2 + bo, w2l, w2h);
        a0 = lucy_sm121_dot32(w0l, w0h, xv0, xv1, xv2, xv3, a0);
        if (v3) lucy_ld_w_u8(r3 + bo, w3l, w3h);
        if (v1) a1 = lucy_sm121_dot32(w1l, w1h, xv0, xv1, xv2, xv3, a1);
        if (v2) a2 = lucy_sm121_dot32(w2l, w2h, xv0, xv1, xv2, xv3, a2);
        if (v3) a3 = lucy_sm121_dot32(w3l, w3h, xv0, xv1, xv2, xv3, a3);
    }
    float s0 = lucy_sm121_warp_reduce_sum(a0) * __half2float(__ldg(&scp[n0 + 0]));
    float s1 = v1 ? (lucy_sm121_warp_reduce_sum(a1) * __half2float(__ldg(&scp[n0 + 1]))) : 0.0f;
    float s2 = v2 ? (lucy_sm121_warp_reduce_sum(a2) * __half2float(__ldg(&scp[n0 + 2]))) : 0.0f;
    float s3 = v3 ? (lucy_sm121_warp_reduce_sum(a3) * __half2float(__ldg(&scp[n0 + 3]))) : 0.0f;
    if (lane == 0) {
        yp[n0 + 0] = __float2half(s0);
        if (v1) yp[n0 + 1] = __float2half(s1);
        if (v2) yp[n0 + 2] = __float2half(s2);
        if (v3) yp[n0 + 3] = __float2half(s3);
    }
}

template <int TM>
__global__ void __launch_bounds__(128, 4)
sm121_v15_w8a16_dual_gemv_256b_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    int32_t K
) {
    const int32_t b0 = (N0 + 3) >> 2;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n, N;
    if (blockIdx.x < b0) {
        n = blockIdx.x * 4 + wid; N = N0; wp = w0; scp = sc0; yp = y0;
    } else {
        n = (blockIdx.x - b0) * 4 + wid; N = N1; wp = w1; scp = sc1; yp = y1;
    }
    if (n >= N) return;
    const int8_t* wrow = wp + (size_t)n * K;
    const int32_t k32 = K >> 5;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    uint4 cur_lo, cur_hi;
    lucy_ld_w_u8(wrow + ((size_t)lane << 5), cur_lo, cur_hi);
    for (int32_t i = lane; i < k32; i += 32) {
        uint4 nxt_lo, nxt_hi;
        const int32_t ni = i + 32;
        if (ni < k32) lucy_ld_w_u8(wrow + ((size_t)ni << 5), nxt_lo, nxt_hi);
        float2 fw[8];
        lucy_sm121_unpack16_f2(cur_lo, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        lucy_sm121_unpack16_f2(cur_hi, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        cur_lo = nxt_lo; cur_hi = nxt_hi;
    }
    const float sc = __half2float(__ldg(&scp[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = lucy_sm121_warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) yp[(size_t)m * N + n] = __float2half(v);
    }
}

__global__ void __launch_bounds__(128, 4)
sm121_v15_w8a16_triple_gemv_256b_m1_r4_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    const int8_t* __restrict__ w2, const __half* __restrict__ sc2, __half* __restrict__ y2, int32_t N2,
    int32_t K
) {
    const int32_t b0 = (N0 + 15) >> 4;
    const int32_t b1 = (N1 + 15) >> 4;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n0, N;
    if (blockIdx.x < b0) {
        n0 = (blockIdx.x * 4 + wid) * 4; N = N0; wp = w0; scp = sc0; yp = y0;
    } else if (blockIdx.x < b0 + b1) {
        n0 = ((blockIdx.x - b0) * 4 + wid) * 4; N = N1; wp = w1; scp = sc1; yp = y1;
    } else {
        n0 = ((blockIdx.x - b0 - b1) * 4 + wid) * 4; N = N2; wp = w2; scp = sc2; yp = y2;
    }
    if (n0 >= N) return;
    const bool v1 = (n0 + 1) < N, v2 = (n0 + 2) < N, v3 = (n0 + 3) < N;
    const int8_t* r0 = wp + (size_t)(n0 + 0) * K;
    const int8_t* r1 = v1 ? (r0 + (size_t)K) : r0;
    const int8_t* r2 = v2 ? (r0 + (size_t)2 * K) : r0;
    const int8_t* r3 = v3 ? (r0 + (size_t)3 * K) : r0;
    const int32_t k32 = K >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t i = lane; i < k32; i += 32) {
        const size_t bo = (size_t)i << 5;
        uint4 w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h;
        lucy_ld_w_u8(r0 + bo, w0l, w0h);
        if (v1) lucy_ld_w_u8(r1 + bo, w1l, w1h);
        const uint4* xp = reinterpret_cast<const uint4*>(x) + (i << 2);
        uint4 xv0 = __ldg(&xp[0]), xv1 = __ldg(&xp[1]), xv2 = __ldg(&xp[2]), xv3 = __ldg(&xp[3]);
        if (v2) lucy_ld_w_u8(r2 + bo, w2l, w2h);
        a0 = lucy_sm121_dot32(w0l, w0h, xv0, xv1, xv2, xv3, a0);
        if (v3) lucy_ld_w_u8(r3 + bo, w3l, w3h);
        if (v1) a1 = lucy_sm121_dot32(w1l, w1h, xv0, xv1, xv2, xv3, a1);
        if (v2) a2 = lucy_sm121_dot32(w2l, w2h, xv0, xv1, xv2, xv3, a2);
        if (v3) a3 = lucy_sm121_dot32(w3l, w3h, xv0, xv1, xv2, xv3, a3);
    }
    float s0 = lucy_sm121_warp_reduce_sum(a0) * __half2float(__ldg(&scp[n0 + 0]));
    float s1 = v1 ? (lucy_sm121_warp_reduce_sum(a1) * __half2float(__ldg(&scp[n0 + 1]))) : 0.0f;
    float s2 = v2 ? (lucy_sm121_warp_reduce_sum(a2) * __half2float(__ldg(&scp[n0 + 2]))) : 0.0f;
    float s3 = v3 ? (lucy_sm121_warp_reduce_sum(a3) * __half2float(__ldg(&scp[n0 + 3]))) : 0.0f;
    if (lane == 0) {
        yp[n0 + 0] = __float2half(s0);
        if (v1) yp[n0 + 1] = __float2half(s1);
        if (v2) yp[n0 + 2] = __float2half(s2);
        if (v3) yp[n0 + 3] = __float2half(s3);
    }
}

template <int TM>
__global__ void __launch_bounds__(128, 4)
sm121_v15_w8a16_triple_gemv_256b_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w0, const __half* __restrict__ sc0, __half* __restrict__ y0, int32_t N0,
    const int8_t* __restrict__ w1, const __half* __restrict__ sc1, __half* __restrict__ y1, int32_t N1,
    const int8_t* __restrict__ w2, const __half* __restrict__ sc2, __half* __restrict__ y2, int32_t N2,
    int32_t K
) {
    const int32_t b0 = (N0 + 3) >> 2;
    const int32_t b1 = (N1 + 3) >> 2;
    const int32_t lane = threadIdx.x, wid = threadIdx.y;
    const int8_t* wp; const __half* scp; __half* yp; int32_t n, N;
    if (blockIdx.x < b0) {
        n = blockIdx.x * 4 + wid; N = N0; wp = w0; scp = sc0; yp = y0;
    } else if (blockIdx.x < b0 + b1) {
        n = (blockIdx.x - b0) * 4 + wid; N = N1; wp = w1; scp = sc1; yp = y1;
    } else {
        n = (blockIdx.x - b0 - b1) * 4 + wid; N = N2; wp = w2; scp = sc2; yp = y2;
    }
    if (n >= N) return;
    const int8_t* wrow = wp + (size_t)n * K;
    const int32_t k32 = K >> 5;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    uint4 cur_lo, cur_hi;
    lucy_ld_w_u8(wrow + ((size_t)lane << 5), cur_lo, cur_hi);
    for (int32_t i = lane; i < k32; i += 32) {
        uint4 nxt_lo, nxt_hi;
        const int32_t ni = i + 32;
        if (ni < k32) lucy_ld_w_u8(wrow + ((size_t)ni << 5), nxt_lo, nxt_hi);
        float2 fw[8];
        lucy_sm121_unpack16_f2(cur_lo, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        lucy_sm121_unpack16_f2(cur_hi, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            acc[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), acc[m]);
        }
        cur_lo = nxt_lo; cur_hi = nxt_hi;
    }
    const float sc = __half2float(__ldg(&scp[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = lucy_sm121_warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) yp[(size_t)m * N + n] = __float2half(v);
    }
}

/* Shared-expert down + sigmoid gate + residual add, M=1, 4 rows/warp, LDG.128 streaming */
__global__ void __launch_bounds__(128, 8)
sm121_v15_w8a16_sh_down_gate_add_128b_m1_r4_kernel(
    const __half* __restrict__ sh_g,
    const int8_t* __restrict__ w_i8, const __half* __restrict__ w_sc,
    const __half* __restrict__ sh_gs,
    __half* __restrict__ moe_io,
    int32_t N, int32_t K
) {
    const int32_t n0 = (blockIdx.x * 4 + threadIdx.y) * 4;
    const int32_t lane = threadIdx.x;
    if (n0 >= N) return;
    const bool v1 = (n0 + 1) < N, v2 = (n0 + 2) < N, v3 = (n0 + 3) < N;
    const int32_t k16 = K >> 4;
    const uint4* r0 = reinterpret_cast<const uint4*>(w_i8 + (size_t)(n0 + 0) * K);
    const uint4* r1 = v1 ? reinterpret_cast<const uint4*>(w_i8 + (size_t)(n0 + 1) * K) : r0;
    const uint4* r2 = v2 ? reinterpret_cast<const uint4*>(w_i8 + (size_t)(n0 + 2) * K) : r0;
    const uint4* r3 = v3 ? reinterpret_cast<const uint4*>(w_i8 + (size_t)(n0 + 3) * K) : r0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint64_t _l2p = lucy_sm121_evict_first_policy();
    for (int32_t i = lane; i < k16; i += 32) {
        uint4 w0 = lucy_ld_w_u4_pol(&r0[i], _l2p);
        uint4 w1 = v1 ? lucy_ld_w_u4_pol(&r1[i], _l2p) : make_uint4(0,0,0,0);
        const uint4* xp = reinterpret_cast<const uint4*>(sh_g) + (i << 1);
        uint4 xv0 = __ldg(&xp[0]), xv1 = __ldg(&xp[1]);
        uint4 w2 = v2 ? lucy_ld_w_u4_pol(&r2[i], _l2p) : make_uint4(0,0,0,0);
        a0 = lucy_sm121_dot16(w0, xv0, xv1, a0);
        uint4 w3 = v3 ? lucy_ld_w_u4_pol(&r3[i], _l2p) : make_uint4(0,0,0,0);
        if (v1) a1 = lucy_sm121_dot16(w1, xv0, xv1, a1);
        if (v2) a2 = lucy_sm121_dot16(w2, xv0, xv1, a2);
        if (v3) a3 = lucy_sm121_dot16(w3, xv0, xv1, a3);
    }
    float s0 = lucy_sm121_warp_reduce_sum(a0) * __half2float(__ldg(&w_sc[n0 + 0]));
    float s1 = v1 ? (lucy_sm121_warp_reduce_sum(a1) * __half2float(__ldg(&w_sc[n0 + 1]))) : 0.0f;
    float s2 = v2 ? (lucy_sm121_warp_reduce_sum(a2) * __half2float(__ldg(&w_sc[n0 + 2]))) : 0.0f;
    float s3 = v3 ? (lucy_sm121_warp_reduce_sum(a3) * __half2float(__ldg(&w_sc[n0 + 3]))) : 0.0f;
    if (lane == 0) {
        float gs = __half2float(__ldg(&sh_gs[0]));
        float sig = 1.0f / (1.0f + __expf(-gs));
        moe_io[n0 + 0] = __float2half(__half2float(moe_io[n0 + 0]) + s0 * sig);
        if (v1) moe_io[n0 + 1] = __float2half(__half2float(moe_io[n0 + 1]) + s1 * sig);
        if (v2) moe_io[n0 + 2] = __float2half(__half2float(moe_io[n0 + 2]) + s2 * sig);
        if (v3) moe_io[n0 + 3] = __float2half(__half2float(moe_io[n0 + 3]) + s3 * sig);
    }
}

/* Shared-expert fused gate+up+SwiGLU with 256-bit LDG.256 streaming loads */
template <int TM>
__global__ void __launch_bounds__(128, 4)
sm121_w8a16_shared_gu_swiglu_256b_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    __half* __restrict__ out,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * 4 + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int8_t* wg_row = wg_i8 + (size_t)n * K;
    const int8_t* wu_row = wu_i8 + (size_t)n * K;
    const int32_t k32 = K >> 5;
    float ga[TM], ua[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (int32_t i = lane; i < k32; i += 32) {
        const size_t bo = (size_t)i << 5;
        uint4 gl, gh, ul, uh;
        lucy_ld_w_u8(wg_row + bo, gl, gh);
        lucy_ld_w_u8(wu_row + bo, ul, uh);
        float2 fw[8];
        lucy_sm121_unpack16_f2(gl, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            ga[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ga[m]);
        }
        lucy_sm121_unpack16_f2(gh, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            ga[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ga[m]);
        }
        lucy_sm121_unpack16_f2(ul, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            ua[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ua[m]);
        }
        lucy_sm121_unpack16_f2(uh, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            ua[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ua[m]);
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n]));
    const float su = __half2float(__ldg(&wu_sc[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = lucy_sm121_warp_reduce_sum(ga[m]) * sg;
        float u = lucy_sm121_warp_reduce_sum(ua[m]) * su;
        if (lane == 0) out[(size_t)m * N + n] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}

template <int TM>
__global__ void __launch_bounds__(128, 4)
sm121_w8a16_shared_gu_swiglu_gs_256b_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    const __half* __restrict__ gs_w,
    __half* __restrict__ out,
    __half* __restrict__ gs_out,
    int32_t N, int32_t K
) {
    const int32_t main_blocks = (N + 3) >> 2;
    const int32_t lane = threadIdx.x;
    const int32_t wid = threadIdx.y;
    if (blockIdx.x == main_blocks) {
        const int32_t tid = wid * 32 + lane;
        const int32_t k8 = K >> 3;
        const uint4* gw = reinterpret_cast<const uint4*>(gs_w);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        const uint64_t _l2p2 = lucy_sm121_evict_first_policy();
        for (int32_t i = tid; i < k8; i += 128) {
            uint4 wv = lucy_ld_w_u4_pol(&gw[i], _l2p2);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 fw[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) fw[j] = __half22float2(wh[j]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx = __half22float2(xh[j]);
                    acc[m] = fmaf(fx.x, fw[j].x, fmaf(fx.y, fw[j].y, acc[m]));
                }
            }
        }
        __shared__ float sb[4][TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float v = lucy_sm121_warp_reduce_sum(acc[m]);
            if (lane == 0) sb[wid][m] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < TM) {
            gs_out[lane] = __float2half(sb[0][lane] + sb[1][lane] + sb[2][lane] + sb[3][lane]);
        }
        return;
    }
    const int32_t n = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const int8_t* wg_row = wg_i8 + (size_t)n * K;
    const int8_t* wu_row = wu_i8 + (size_t)n * K;
    const int32_t k32 = K >> 5;
    float ga[TM], ua[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (int32_t i = lane; i < k32; i += 32) {
        const size_t bo = (size_t)i << 5;
        uint4 gl, gh, ul, uh;
        lucy_ld_w_u8(wg_row + bo, gl, gh);
        lucy_ld_w_u8(wu_row + bo, ul, uh);
        float2 fw[8];
        lucy_sm121_unpack16_f2(gl, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            ga[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ga[m]);
        }
        lucy_sm121_unpack16_f2(gh, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            ga[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ga[m]);
        }
        lucy_sm121_unpack16_f2(ul, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2);
            ua[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ua[m]);
        }
        lucy_sm121_unpack16_f2(uh, fw);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 2) + 2;
            ua[m] = lucy_sm121_fma16_f2(fw, __ldg(&xp[0]), __ldg(&xp[1]), ua[m]);
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n]));
    const float su = __half2float(__ldg(&wu_sc[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = lucy_sm121_warp_reduce_sum(ga[m]) * sg;
        float u = lucy_sm121_warp_reduce_sum(ua[m]) * su;
        if (lane == 0) out[(size_t)m * N + n] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}
