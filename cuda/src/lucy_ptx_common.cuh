#pragma once

#include <stdint.h>

/* Shared PTX inline assembly helpers for sm_60 .. sm_121 kernels.
 *   - ptx_bfe_u32 / ptx_lop3_b32 / ptx_prmt_b32: native since sm_50
 *   - lucy_l2_evict_first_policy / lucy_ld_stream_*: L2 cache-hint on sm_80+ (CUDA 11.4+),
 *     ld.global.cs streaming load on sm_60..sm_75.
 */

__device__ __forceinline__ uint32_t ptx_bfe_u32(uint32_t x, uint32_t bit_pos, uint32_t width) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(bit_pos), "r"(width));
    return out;
}

template <int IMM>
__device__ __forceinline__ uint32_t ptx_lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return out;
}

__device__ __forceinline__ uint32_t ptx_prmt_b32(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}

__device__ __forceinline__ uint64_t lucy_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4))
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t lucy_ld_stream_u32(const uint32_t* p, uint64_t pol = 0ull) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4))
    if (pol != 0ull) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    (void)pol;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    (void)pol;
    v = __ldg(p);
#endif
    return v;
}

__device__ __forceinline__ uint2 lucy_ld_stream_v2_u32(const uint2* p, uint64_t pol = 0ull) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4))
    if (pol != 0ull) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    (void)pol;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#else
    (void)pol;
    v = __ldg(p);
#endif
    return v;
}

__device__ __forceinline__ uint4 lucy_ld_stream_v4_u32(const uint4* p, uint64_t pol = 0ull) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4))
    if (pol != 0ull) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    (void)pol;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    (void)pol;
    v = __ldg(p);
#endif
    return v;
}
