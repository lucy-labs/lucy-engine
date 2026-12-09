#include <cuda.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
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
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ uint32_t sm60_ld_cv_u32(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__)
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
        __threadfence_system();
        sm60_st_wt_u32(local_flags + bank, seq); __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + bank;
            while (sm60_ld_cv_u32(pf) < seq) {}
        }
        __threadfence_system();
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
        __threadfence_system();
        sm60_st_wt_u32(local_flags + 2 + bank, seq); __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pdf = peer_done_flags[p] + bank;
            while (sm60_ld_cv_u32(pdf) < seq) {}
        }
        __threadfence_system();
    }
}

__global__ void sm60_ddio_barrier_wtcv_kernel(
    uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t seq, int32_t bank, int32_t rank, int32_t world_size
) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        sm60_st_wt_u32(local_flags + bank, seq); __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            const uint32_t* pf = peer_flags[p] + bank;
            while (sm60_ld_cv_u32(pf) < seq) {}
        }
        __threadfence_system();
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

static inline void sm60_lookup_peer_ptrs(uint32_t* const* d_arr, int world_size, CUdeviceptr out[4]) {
    struct Entry { const void* key; CUdeviceptr vals[4]; };
    static Entry s_cache[32];
    static int s_count = 0;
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
    if (s_count < 32) {
        s_cache[s_count].key = (const void*)d_arr;
        for (int p = 0; p < 4; ++p) s_cache[s_count].vals[p] = (p < world_size) ? out[p] : 0;
        ++s_count;
    }
}

static inline void sm60_hw_sysmem_flush(cudaStream_t st) {
    static CUdeviceptr s_dummy[8] = {0};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    if (!s_dummy[dev]) {
        void* h = nullptr;
        if (cudaHostAlloc(&h, 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) s_dummy[dev] = (CUdeviceptr)d;
        }
    }
    if (s_dummy[dev]) {
        cuStreamWriteValue32((CUstream)st, s_dummy[dev], 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
    }
}
extern "C" {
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
    void* h_ptr = nullptr;
    if (cudaHostAlloc(&h_ptr, aligned, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return nullptr;
    void* d_ptr = nullptr;
    if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess) return d_ptr;
    cudaFreeHost(h_ptr);
    return nullptr;
}
}
