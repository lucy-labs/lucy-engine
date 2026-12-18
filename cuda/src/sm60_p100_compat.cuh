#include <cuda.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <cstring>
#include <mutex>
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)
__device__ __forceinline__ int32_t lucy_sm60_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t a0 = (a << 24) >> 24;
    int32_t a1 = (a << 16) >> 24;
    int32_t a2 = (a << 8)  >> 24;
    int32_t a3 = a >> 24;
    int32_t b0 = (b << 24) >> 24;
    int32_t b1 = (b << 16) >> 24;
    int32_t b2 = (b << 8)  >> 24;
    int32_t b3 = b >> 24;
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}
#define __dp4a(a, b, c) lucy_sm60_dp4a((a), (b), (c))
#endif

// Native Pascal GP100 (sm_60) 21.2 TFLOPS HFMA2 4-bit block-32 dot product
// Uses IEEE-754 FP16 0x6400 bit-trick: (0x6400 | n) == (half)(1024 + n), zero I2F instructions!
__device__ __forceinline__ float sm60_hfma2_w4_blk32(uint4 w128, const __half2* __restrict__ xh2) {
    const __half2 bias = __float2half2_rn(-1032.0f);
    __half2 acc = __float2half2_rn(0.0f);
    const uint32_t ws[4] = {w128.x, w128.y, w128.z, w128.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = ws[i];
        uint32_t lo01 = 0x64006400u | (w & 0x0000000Fu) | ((w & 0x00000F00u) << 8);
        uint32_t lo23 = 0x64006400u | ((w >> 16) & 0x0000000Fu) | ((w >> 8) & 0x000F0000u);
        uint32_t hi01 = 0x64006400u | ((w >> 4) & 0x0000000Fu) | ((w & 0x0000F000u) << 4);
        uint32_t hi23 = 0x64006400u | ((w >> 20) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u);
        __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&lo01), bias);
        __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&lo23), bias);
        __half2 h45 = __hadd2(*reinterpret_cast<const __half2*>(&hi01), bias);
        __half2 h67 = __hadd2(*reinterpret_cast<const __half2*>(&hi23), bias);
        acc = __hfma2(h01, xh2[i * 4 + 0], acc);
        acc = __hfma2(h23, xh2[i * 4 + 1], acc);
        acc = __hfma2(h45, xh2[i * 4 + 2], acc);
        acc = __hfma2(h67, xh2[i * 4 + 3], acc);
    }
    float2 f2 = __half22float2(acc);
    return f2.x + f2.y;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ __half atomicAdd(__half* address, __half val) {
    unsigned int* base = reinterpret_cast<unsigned int*>(reinterpret_cast<size_t>(address) & ~static_cast<size_t>(3));
    bool is_hi = (reinterpret_cast<size_t>(address) & 2) != 0;
    unsigned int old_u = *base, assumed;
    __half old_h;
    do {
        assumed = old_u;
        unsigned short h_bits = is_hi ? (unsigned short)(assumed >> 16) : (unsigned short)(assumed & 0xFFFFu);
        old_h = __ushort_as_half(h_bits);
        __half sum_h = __float2half(__half2float(old_h) + __half2float(val));
        unsigned short sum_bits = __half_as_ushort(sum_h);
        unsigned int new_u = is_hi ? ((assumed & 0x0000FFFFu) | ((unsigned int)sum_bits << 16))
                                   : ((assumed & 0xFFFF0000u) | (unsigned int)sum_bits);
        old_u = atomicCAS(base, assumed, new_u);
    } while (assumed != old_u);
    return old_h;
}
#endif

__device__ __forceinline__ void sm60_st_wt_u32(volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ uint32_t sm60_ld_cv_u32(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#elif defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint4 sm60_ld_cv_u4(const uint4* p) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__global__ void sm60_ddio_allreduce_fused_small_kernel(
    const __half* const* __restrict__ peer_srcs,
    __half* __restrict__ local_dst,
    uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* const* __restrict__ peer_done_flags,
    uint32_t seq, int32_t num_u4, int32_t bank, int32_t rank, int32_t world_size
) {
    const int tid = threadIdx.x;
    if (tid == 0) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        sm60_st_wt_u32(local_flags + bank, seq);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pf); } while (v < seq);
        }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
    }
    __syncthreads();
    const uint4* s0 = reinterpret_cast<const uint4*>(peer_srcs[0]);
    const uint4* s1 = (world_size >= 2) ? reinterpret_cast<const uint4*>(peer_srcs[1]) : nullptr;
    uint4* dst = reinterpret_cast<uint4*>(local_dst);
    for (int idx = tid; idx < num_u4; idx += blockDim.x) {
        uint4 acc_u = sm60_ld_cv_u4(s0 + idx);
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        if (world_size == 2) {
            uint4 pv = sm60_ld_cv_u4(s1 + idx);
            const __half2* ph = reinterpret_cast<const __half2*>(&pv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
        } else {
            for (int p = 1; p < world_size; ++p) {
                uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
                const __half2* ph = reinterpret_cast<const __half2*>(&pv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
            }
        }
        dst[idx] = acc_u;
    }
    __syncthreads();
    if (tid == 0) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        sm60_st_wt_u32(local_flags + 2 + bank, seq);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pdf = peer_done_flags[p] + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pdf); } while (v < seq);
        }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
    }
}

__global__ void sm60_ddio_barrier_wtcv_kernel(
    uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t seq, int32_t bank, int32_t rank, int32_t world_size
) {
    if (threadIdx.x == 0) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        sm60_st_wt_u32(local_flags + bank, seq);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pf); } while (v < seq);
        }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
    }
}

__global__ void sm60_ddio_graph_arrive_wtcv_kernel(
    uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    const uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
    (void)d_ar_seq;
    if (threadIdx.x == 0) {
        const int ob = bank ^ 1;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        sm60_st_wt_u32(local_flags + 16 + bank, 1u);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + 16 + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pf); } while (v != 1u);
        }
        sm60_st_wt_u32(local_flags + 16 + ob, 0u);
        sm60_st_wt_u32(local_flags + 20 + ob, 0u);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
    }
}

__global__ void sm60_ddio_graph_done_wtcv_kernel(
    uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
    (void)d_ar_seq;
    if (threadIdx.x == 0) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        sm60_st_wt_u32(local_flags + 20 + bank, 1u);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + 20 + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pf); } while (v != 1u);
        }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        __threadfence_system();
#endif
    }
}

__global__ void sm60_ddio_reduce_hibw_u4_kernel(
    const __half* const* __restrict__ peer_srcs,
    __half* __restrict__ local_dst,
    int32_t num_u4, int32_t world_size
) {
    const int32_t stride = gridDim.x * blockDim.x;
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint4* dst = reinterpret_cast<uint4*>(local_dst);
    if (world_size == 2) {
        const uint4* s0 = reinterpret_cast<const uint4*>(peer_srcs[0]);
        const uint4* s1 = reinterpret_cast<const uint4*>(peer_srcs[1]);
        int32_t stride4 = stride * 4;
        for (; idx + stride * 3 < num_u4; idx += stride4) {
            uint4 a0 = sm60_ld_cv_u4(s0 + idx);
            uint4 a1 = sm60_ld_cv_u4(s0 + idx + stride);
            uint4 a2 = sm60_ld_cv_u4(s0 + idx + stride * 2);
            uint4 a3 = sm60_ld_cv_u4(s0 + idx + stride * 3);
            uint4 b0 = sm60_ld_cv_u4(s1 + idx);
            uint4 b1 = sm60_ld_cv_u4(s1 + idx + stride);
            uint4 b2 = sm60_ld_cv_u4(s1 + idx + stride * 2);
            uint4 b3 = sm60_ld_cv_u4(s1 + idx + stride * 3);
            __half2* ha0 = reinterpret_cast<__half2*>(&a0); const __half2* hb0 = reinterpret_cast<const __half2*>(&b0);
            __half2* ha1 = reinterpret_cast<__half2*>(&a1); const __half2* hb1 = reinterpret_cast<const __half2*>(&b1);
            __half2* ha2 = reinterpret_cast<__half2*>(&a2); const __half2* hb2 = reinterpret_cast<const __half2*>(&b2);
            __half2* ha3 = reinterpret_cast<__half2*>(&a3); const __half2* hb3 = reinterpret_cast<const __half2*>(&b3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ha0[i] = __hadd2(ha0[i], hb0[i]);
                ha1[i] = __hadd2(ha1[i], hb1[i]);
                ha2[i] = __hadd2(ha2[i], hb2[i]);
                ha3[i] = __hadd2(ha3[i], hb3[i]);
            }
            dst[idx] = a0;
            dst[idx + stride] = a1;
            dst[idx + stride * 2] = a2;
            dst[idx + stride * 3] = a3;
        }
        for (; idx < num_u4; idx += stride) {
            uint4 a0 = sm60_ld_cv_u4(s0 + idx);
            uint4 b0 = sm60_ld_cv_u4(s1 + idx);
            __half2* ha0 = reinterpret_cast<__half2*>(&a0); const __half2* hb0 = reinterpret_cast<const __half2*>(&b0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ha0[i] = __hadd2(ha0[i], hb0[i]);
            dst[idx] = a0;
        }
    } else {
        for (; idx < num_u4; idx += stride) {
            uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx);
            __half2* acc = reinterpret_cast<__half2*>(&acc_u);
            for (int p = 1; p < world_size; ++p) {
                uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
                const __half2* ph = reinterpret_cast<const __half2*>(&pv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
            }
            dst[idx] = acc_u;
        }
    }
}

__global__ void sm60_ddio_stage_u4_kernel(
    const __half* __restrict__ src_vram,
    __half* __restrict__ dst_zc,
    int32_t num_u4
) {
    const uint4* src = reinterpret_cast<const uint4*>(src_vram);
    uint4* dst = reinterpret_cast<uint4*>(dst_zc);
    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_u4; idx += stride) {
        dst[idx] = __ldg(&src[idx]);
    }
}

__global__ void sm60_ddio_reduce_localvram_u4_kernel(
    const __half* __restrict__ local_vram,
    const __half* const* __restrict__ peer_srcs,
    __half* __restrict__ local_dst,
    int32_t num_u4, int32_t rank, int32_t world_size
) {
    const int32_t stride = gridDim.x * blockDim.x;
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4* lsrc = reinterpret_cast<const uint4*>(local_vram);
    uint4* dst = reinterpret_cast<uint4*>(local_dst);
    if (world_size == 2) {
        const uint4* psrc = reinterpret_cast<const uint4*>(peer_srcs[rank ^ 1]);
        int32_t stride4 = stride * 4;
        for (; idx + stride * 3 < num_u4; idx += stride4) {
            uint4 a0 = __ldg(lsrc + idx);
            uint4 a1 = __ldg(lsrc + idx + stride);
            uint4 a2 = __ldg(lsrc + idx + stride * 2);
            uint4 a3 = __ldg(lsrc + idx + stride * 3);
            uint4 b0 = sm60_ld_cv_u4(psrc + idx);
            uint4 b1 = sm60_ld_cv_u4(psrc + idx + stride);
            uint4 b2 = sm60_ld_cv_u4(psrc + idx + stride * 2);
            uint4 b3 = sm60_ld_cv_u4(psrc + idx + stride * 3);
            __half2* ha0 = reinterpret_cast<__half2*>(&a0); const __half2* hb0 = reinterpret_cast<const __half2*>(&b0);
            __half2* ha1 = reinterpret_cast<__half2*>(&a1); const __half2* hb1 = reinterpret_cast<const __half2*>(&b1);
            __half2* ha2 = reinterpret_cast<__half2*>(&a2); const __half2* hb2 = reinterpret_cast<const __half2*>(&b2);
            __half2* ha3 = reinterpret_cast<__half2*>(&a3); const __half2* hb3 = reinterpret_cast<const __half2*>(&b3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ha0[i] = __hadd2(ha0[i], hb0[i]);
                ha1[i] = __hadd2(ha1[i], hb1[i]);
                ha2[i] = __hadd2(ha2[i], hb2[i]);
                ha3[i] = __hadd2(ha3[i], hb3[i]);
            }
            dst[idx] = a0;
            dst[idx + stride] = a1;
            dst[idx + stride * 2] = a2;
            dst[idx + stride * 3] = a3;
        }
        for (; idx < num_u4; idx += stride) {
            uint4 a0 = __ldg(lsrc + idx);
            uint4 b0 = sm60_ld_cv_u4(psrc + idx);
            __half2* ha0 = reinterpret_cast<__half2*>(&a0); const __half2* hb0 = reinterpret_cast<const __half2*>(&b0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ha0[i] = __hadd2(ha0[i], hb0[i]);
            dst[idx] = a0;
        }
    } else {
        for (; idx < num_u4; idx += stride) {
            uint4 acc_u = __ldg(lsrc + idx);
            __half2* acc = reinterpret_cast<__half2*>(&acc_u);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
                const __half2* ph = reinterpret_cast<const __half2*>(&pv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
            }
            dst[idx] = acc_u;
        }
    }
}




static inline int lucy_dbg_chk_err(const char* fn) {
    static int en = -1;
    if (en < 0) en = getenv("LUCY_DBG_CUDA") ? 1 : 0;
    cudaError_t e = cudaGetLastError();
    if (en && e != cudaSuccess) {
        static int c = 0;
        if (c++ < 12) fprintf(stderr, "[LUCY KERNEL ERR] %s -> err=%d (%s)\n", fn, (int)e, cudaGetErrorString(e));
    }
    return (e == cudaSuccess) ? 0 : -1;
}

static std::mutex g_lucy_peer_ptr_mu;
#if defined(LUCY_TARGET_SM60) || defined(LUCY_PCIE_DDIO)
static int g_lucy_ddio_mode = 1;
#else
static int g_lucy_ddio_mode = 0;
#endif

static inline bool lucy_can_use_stream_memops() {
    static int s_cached[16] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
    static int s_force_off = -1;
    if (s_force_off < 0) {
        const char* env = getenv("LUCY_DDIO_NO_MEMOPS");
        s_force_off = (env && env[0] == '1') ? 1 : 0;
    }
    if (s_force_off) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (s_cached[dev] >= 0) return s_cached[dev] != 0;
    std::lock_guard<std::mutex> lk(g_lucy_peer_ptr_mu);
    if (s_cached[dev] >= 0) return s_cached[dev] != 0;
    cuInit(0);
    bool ok = false;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 11070)
    // CUDA 11.7+ binds cuStreamWriteValue32/WaitValue32 to _v2, which work on all
    // supported GPUs (including sm_60) without legacy NVreg_EnableStreamMemOPs=1.
    // Probe the actual stream memop directly on a 64B mapped pinned buffer.
    ok = true;
#else
    int attr = 0;
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, dev) == CUDA_SUCCESS) {
        if (cuDeviceGetAttribute(&attr, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS, cu_dev) == CUDA_SUCCESS && attr != 0) {
            ok = true;
        }
    }
#endif
    if (ok) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&mode);
        void* h = nullptr;
        void* d = nullptr;
        cudaStream_t probe_st = nullptr;
        if (cudaHostAlloc(&h, 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess
            && cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess
            && cudaStreamCreateWithFlags(&probe_st, cudaStreamNonBlocking) == cudaSuccess) {
            *(volatile uint32_t*)h = 0u;
            CUresult r1 = cuStreamWriteValue32((CUstream)probe_st, (CUdeviceptr)d, 0x5A5Au, CU_STREAM_WRITE_VALUE_DEFAULT);
            CUresult r2 = (r1 == CUDA_SUCCESS)
                ? cuStreamWaitValue32((CUstream)probe_st, (CUdeviceptr)d, 0x5A5Au, CU_STREAM_WAIT_VALUE_GEQ)
                : r1;
            if (r2 == CUDA_SUCCESS) {
                cudaStreamSynchronize(probe_st);
                ok = (*(volatile uint32_t*)h == 0x5A5Au);
            } else {
                ok = false;
            }
        } else {
            ok = false;
        }
        if (probe_st) cudaStreamDestroy(probe_st);
        if (h) cudaFreeHost(h);
        cudaThreadExchangeStreamCaptureMode(&mode);
    }
    s_cached[dev] = ok ? 1 : 0;
    return ok;
}

static inline void sm60_lookup_peer_ptrs(uint32_t* const* d_arr, int world_size, CUdeviceptr out[4]) {
    struct Entry { const void* key; CUdeviceptr vals[4]; };
    static Entry s_cache[64];
    static int s_count = 0;
    std::lock_guard<std::mutex> lk(g_lucy_peer_ptr_mu);
    for (int i = 0; i < s_count; ++i) {
        if (s_cache[i].key == (const void*)d_arr) {
            for (int p = 0; p < world_size && p < 4; ++p) out[p] = s_cache[i].vals[p];
            return;
        }
    }
    uint32_t* h_tmp[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    cudaMemcpy(h_tmp, d_arr, (size_t)world_size * sizeof(uint32_t*), cudaMemcpyDeviceToHost);
    cudaThreadExchangeStreamCaptureMode(&mode);
    for (int p = 0; p < world_size && p < 4; ++p) out[p] = (CUdeviceptr)h_tmp[p];
    if (s_count < 64) {
        s_cache[s_count].key = (const void*)d_arr;
        for (int p = 0; p < 4; ++p) s_cache[s_count].vals[p] = (p < world_size) ? out[p] : 0;
        ++s_count;
    }
}

static inline void sm60_lookup_peer_void_ptrs(void* const* d_arr, int world_size, void* out[4]) {
    struct Entry { const void* key; void* vals[4]; };
    static Entry s_cache[64];
    static int s_count = 0;
    std::lock_guard<std::mutex> lk(g_lucy_peer_ptr_mu);
    for (int i = 0; i < s_count; ++i) {
        if (s_cache[i].key == (const void*)d_arr) {
            for (int p = 0; p < world_size && p < 4; ++p) out[p] = s_cache[i].vals[p];
            return;
        }
    }
    void* h_tmp[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    cudaMemcpy(h_tmp, d_arr, (size_t)world_size * sizeof(void*), cudaMemcpyDeviceToHost);
    cudaThreadExchangeStreamCaptureMode(&mode);
    for (int p = 0; p < world_size && p < 4; ++p) out[p] = h_tmp[p];
    if (s_count < 64) {
        s_cache[s_count].key = (const void*)d_arr;
        for (int p = 0; p < 4; ++p) s_cache[s_count].vals[p] = (p < world_size) ? out[p] : nullptr;
        ++s_count;
    }
}

static inline void sm60_hw_sysmem_flush(cudaStream_t st) {
    if (!lucy_can_use_stream_memops()) return;
    static CUdeviceptr s_dummy[8] = {0};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    if (!s_dummy[dev]) {
        std::lock_guard<std::mutex> lk(g_lucy_peer_ptr_mu);
        if (!s_dummy[dev]) {
            void* h = nullptr;
            if (cudaHostAlloc(&h, 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                void* d = nullptr;
                if (cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) s_dummy[dev] = (CUdeviceptr)d;
            }
        }
    }
    if (s_dummy[dev]) {
        cuStreamWriteValue32((CUstream)st, s_dummy[dev], 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
    }
}

__global__ void lucy_add_f16_inplace_kernel(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    int32_t num_elems
) {
    int32_t idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t n2 = num_elems >> 1;
    if (idx2 < n2) {
        __half2* d2 = reinterpret_cast<__half2*>(dst);
        const __half2* s2 = reinterpret_cast<const __half2*>(src);
        float2 df = __half22float2(d2[idx2]);
        float2 sf = __half22float2(s2[idx2]);
        d2[idx2] = __floats2half2_rn(df.x + sf.x, df.y + sf.y);
    } else if ((num_elems & 1) && idx2 == n2) {
        int32_t last = num_elems - 1;
        dst[last] = __float2half(__half2float(dst[last]) + __half2float(src[last]));
    }
}

#ifdef LUCY_TARGET_SM60
static __device__ __forceinline__ void sm60_i8x4_to_h2x2_div16(
    uint32_t u4, __half2& h01, __half2& h23
) {
    uint32_t x = u4 ^ 0x80808080u;
    const __half2 bias = __float2half2_rn(-40.0f);
    uint32_t u01 = 0x50005000u | ((x & 0x000000FFu) << 1) | ((x & 0x0000FF00u) << 9);
    uint32_t u23 = 0x50005000u | ((x >> 15) & 0x000001FEu) | ((x >> 7) & 0x01FE0000u);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&u01), bias);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&u23), bias);
}

static __device__ __forceinline__ float sm60_hfma2_dot16(
    const __half2 wh[8], const uint4* __restrict__ xptr
) {
    uint4 xv0 = __ldg(&xptr[0]);
    uint4 xv1 = __ldg(&xptr[1]);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    __half2 hacc = __hmul2(wh[0], xh0[0]);
    hacc = __hfma2(wh[1], xh0[1], hacc);
    hacc = __hfma2(wh[2], xh0[2], hacc);
    hacc = __hfma2(wh[3], xh0[3], hacc);
    hacc = __hfma2(wh[4], xh1[0], hacc);
    hacc = __hfma2(wh[5], xh1[1], hacc);
    hacc = __hfma2(wh[6], xh1[2], hacc);
    hacc = __hfma2(wh[7], xh1[3], hacc);
    float2 hf = __half22float2(hacc);
    return hf.x + hf.y;
}
#endif

extern "C" {
void v100_sm70_set_ddio_mode(int enabled) {
    g_lucy_ddio_mode = enabled ? 1 : 0;
}
int v100_sm70_get_ddio_mode() {
    return g_lucy_ddio_mode;
}
int v100_sm70_can_use_stream_memops() {
    return lucy_can_use_stream_memops() ? 1 : 0;
}
int v100_sm70_device_info(int dev, int* cc_major, int* cc_minor, uint64_t* total_bytes, uint64_t* free_bytes) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return -1;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return -1;
    if (cc_major) *cc_major = major;
    if (cc_minor) *cc_minor = minor;
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    size_t f = 0, t = 0;
    cudaError_t err = cudaMemGetInfo(&f, &t);
    if (prev_dev >= 0 && prev_dev != dev) cudaSetDevice(prev_dev);
    if (err != cudaSuccess) return -1;
    if (total_bytes) *total_bytes = (uint64_t)t;
    if (free_bytes) *free_bytes = (uint64_t)f;
    return 0;
}
void* v100_sm70_alloc_pinned_host(size_t bytes) {
    if (bytes == 0) bytes = 64;
    void* h_ptr = nullptr;
    if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocPortable) != cudaSuccess) return nullptr;
    return h_ptr;
}
int v100_sm70_free_pinned_host(void* h_ptr) {
    if (!h_ptr) return 0;
    return (cudaFreeHost(h_ptr) == cudaSuccess) ? 0 : -1;
}
int v100_sm70_add_f16_inplace(void* dst_f16, const void* src_f16, int32_t num_elems, void* st) {
    if (num_elems <= 0) return 0;
    int32_t n2 = (num_elems + 1) >> 1;
    int blocks = (n2 + 255) / 256;
    lucy_add_f16_inplace_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)dst_f16, (const __half*)src_f16, num_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
int v100_sm70_can_access_peer(int dev_a, int dev_b) {
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, dev_a, dev_b) != cudaSuccess) return 0;
    return can;
}
void* v100_sm70_alloc_zero_copy(size_t bytes) {
    if (bytes == 0) bytes = 4096;
    size_t aligned = (bytes + 4095) & ~static_cast<size_t>(4095);
    int dev = 0, numa_node = -1;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        char bdf[32] = {0};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) == cudaSuccess) {
            for (int i = 0; bdf[i]; ++i) if (bdf[i] >= 'A' && bdf[i] <= 'F') bdf[i] = bdf[i] - 'A' + 'a';
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);
            if (FILE* fp = std::fopen(path, "r")) {
                int n = -1;
                if (std::fscanf(fp, "%d", &n) == 1 && n >= 0 && n < 64) numa_node = n;
                std::fclose(fp);
            }
        }
    }
#ifndef _WIN32
    if (numa_node >= 0) {
        void* h_ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (h_ptr != MAP_FAILED) {
            unsigned long nodemask = 1UL << numa_node;
            syscall(SYS_mbind, h_ptr, aligned, 2, &nodemask, 64, 3);
            std::memset(h_ptr, 0, aligned);
            if (cudaHostRegister(h_ptr, aligned, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                void* d_ptr = nullptr;
                if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess) return d_ptr;
                cudaHostUnregister(h_ptr);
            }
            munmap(h_ptr, aligned);
        }
    }
#endif
    void* h_ptr = nullptr;
    if (cudaHostAlloc(&h_ptr, aligned, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return nullptr;
    std::memset(h_ptr, 0, aligned);
    void* d_ptr = nullptr;
    if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess) return d_ptr;
    cudaFreeHost(h_ptr);
    return nullptr;
}
}
