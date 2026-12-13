#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __constant__ __half2 c_lvq_cb256[256];

struct lvq_grp_t {
    int32_t eid;
    int32_t count;
    int32_t tok[4];
    int32_t slot[4];
    float   w[4];
};

__device__ __forceinline__ void lvq_fwht64_warp(float& a, float& b) {
    float t0 = a + b, t1 = a - b;
    a = t0; b = t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float oa = __shfl_xor_sync(0xffffffff, a, mask);
        float ob = __shfl_xor_sync(0xffffffff, b, mask);
        int neg = (threadIdx.x & mask) ? 1 : 0;
        a = neg ? (oa - a) : (a + oa);
        b = neg ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__global__ void lucy_vq_fwht64_f16_kernel(
    const __half* __restrict__ x_in,
    __half* __restrict__ x_out,
    int rows, int K
) {
    int chunks_per_row = K >> 6;
    int cid = blockIdx.x * blockDim.y + threadIdx.y;
    int total = rows * chunks_per_row;
    if (cid >= total) return;
    int r = cid / chunks_per_row;
    int ch = cid - r * chunks_per_row;
    int lane = threadIdx.x;
    int base = r * K + (ch << 6) + (lane << 1);
    __half2 h = *reinterpret_cast<const __half2*>(x_in + base);
    float a = __half2float(__low2half(h));
    float b = __half2float(__high2half(h));
    lvq_fwht64_warp(a, b);
    *reinterpret_cast<__half2*>(x_out + base) = __floats2half2_rn(a, b);
}

__device__ __forceinline__ void lvq_lq5_dequant4(
    const uint8_t* __restrict__ blk, int lane, __half2& w0, __half2& w1, float& sc
) {
    uint16_t lo4 = reinterpret_cast<const uint16_t*>(blk)[lane];
    uint8_t hib = blk[64 + (lane >> 1)];
    uint32_t hi4 = (lane & 1) ? ((uint32_t)hib >> 4) : ((uint32_t)hib & 0xFu);
    uint32_t q0 = (lo4 & 0xFu) | ((hi4 & 1u) << 4);
    uint32_t q1 = ((lo4 >> 4) & 0xFu) | (((hi4 >> 1) & 1u) << 4);
    uint32_t q2 = ((lo4 >> 8) & 0xFu) | (((hi4 >> 2) & 1u) << 4);
    uint32_t q3 = ((lo4 >> 12) & 0xFu) | (((hi4 >> 3) & 1u) << 4);
    uint32_t u01 = 0x64006400u | q0 | (q1 << 16);
    uint32_t u23 = 0x64006400u | q2 | (q3 << 16);
    const __half2 neg1040 = __floats2half2_rn(-1040.0f, -1040.0f);
    w0 = __hadd2(*reinterpret_cast<const __half2*>(&u01), neg1040);
    w1 = __hadd2(*reinterpret_cast<const __half2*>(&u23), neg1040);
    sc = __half2float(*reinterpret_cast<const __half*>(blk + 80));
}

__device__ __forceinline__ void lvq_l2d4_dequant4(
    const uint8_t* __restrict__ blk, int lane, const __half2* __restrict__ s_lut,
    __half2& w0, __half2& w1, float& sc
) {
    uint16_t bp = reinterpret_cast<const uint16_t*>(blk)[lane];
    w0 = s_lut[bp & 0xFFu];
    w1 = s_lut[bp >> 8];
    sc = __half2float(*reinterpret_cast<const __half*>(blk + 64));
}

__device__ __forceinline__ float lvq_dot_h2(__half2 w0, __half2 w1, __half2 x0, __half2 x1, float sc) {
    __half2 p = __hfma2(w0, x0, __hmul2(w1, x1));
    return (__half2float(__low2half(p)) + __half2float(__high2half(p))) * sc;
}

// M == 1 fast path
template <int PROFILE>
__global__ void lucy_vq_moe_gate_up_m1_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ g_w,
    const uint8_t* __restrict__ u_w,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int e_start, int e_local, int H, int INTER
) {
    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.y * 32) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    int slot = blockIdx.y;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= INTER) return;
    int eid = topk_ids[slot] - e_start;
    if (eid < 0 || eid >= e_local) return;
    int lane = threadIdx.x;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = H >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)INTER * row_stride;
    const uint8_t* gw = g_w + (size_t)eid * exp_stride + (size_t)row * row_stride;
    const uint8_t* uw = u_w + (size_t)eid * exp_stride + (size_t)row * row_stride;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        const __half2* xb = reinterpret_cast<const __half2*>(x_rot + (b << 7) + (lane << 2));
        __half2 x0 = xb[0], x1 = xb[1], w0, w1; float sc;
        if (PROFILE == 1) {
            lvq_lq5_dequant4(gw + b * BPG, lane, w0, w1, sc); acc_g += lvq_dot_h2(w0, w1, x0, x1, sc);
            lvq_lq5_dequant4(uw + b * BPG, lane, w0, w1, sc); acc_u += lvq_dot_h2(w0, w1, x0, x1, sc);
        } else {
            lvq_l2d4_dequant4(gw + b * BPG, lane, s_lut, w0, w1, sc); acc_g += lvq_dot_h2(w0, w1, x0, x1, sc);
            lvq_l2d4_dequant4(uw + b * BPG, lane, s_lut, w0, w1, sc); acc_u += lvq_dot_h2(w0, w1, x0, x1, sc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    if (lane == 0) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        mid_f16[(size_t)slot * INTER + row] = __float2half(silu * acc_u);
    }
}

template <int PROFILE>
__global__ void lucy_vq_moe_down_m1_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ d_w,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_ws,
    __half* __restrict__ y_f16,
    int top_k, int e_start, int e_local, int H, int INTER
) {
    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.y * 32) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= H) return;
    int lane = threadIdx.x;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = INTER >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)H * row_stride;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int eid = topk_ids[k] - e_start;
        if (eid < 0 || eid >= e_local) continue;
        const uint8_t* dw = d_w + (size_t)eid * exp_stride + (size_t)row * row_stride;
        const __half* ms = mid_rot + (size_t)k * INTER;
        float acc = 0.0f;
        for (int b = 0; b < n_blks; ++b) {
            const __half2* xb = reinterpret_cast<const __half2*>(ms + (b << 7) + (lane << 2));
            __half2 w0, w1; float sc;
            if (PROFILE == 1) lvq_lq5_dequant4(dw + b * BPG, lane, w0, w1, sc);
            else lvq_l2d4_dequant4(dw + b * BPG, lane, s_lut, w0, w1, sc);
            acc += lvq_dot_h2(w0, w1, xb[0], xb[1], sc);
        }
        total += acc * topk_ws[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffff, total, off);
    if (lane == 0) y_f16[row] = __float2half(total);
}

__global__ void lucy_vq_build_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_ws,
    lvq_grp_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int M, int top_k, int e_start, int e_local
) {
    __shared__ int s_head[256];
    int tid = threadIdx.x;
    if (tid < 256) s_head[tid] = -1;
    __syncthreads();
    if (tid == 0) {
        int total_slots = M * top_k;
        int ng = 0;
        for (int s = 0; s < total_slots; ++s) {
            int eid = topk_ids[s] - e_start;
            if (eid < 0 || eid >= e_local) continue;
            int gi = s_head[eid];
            if (gi >= 0 && groups[gi].count < 4) {
                int c = groups[gi].count++;
                groups[gi].tok[c] = s / top_k;
                groups[gi].slot[c] = s;
                groups[gi].w[c] = topk_ws[s];
            } else {
                gi = ng++;
                groups[gi].eid = eid;
                groups[gi].count = 1;
                groups[gi].tok[0] = s / top_k;
                groups[gi].slot[0] = s;
                groups[gi].w[0] = topk_ws[s];
                s_head[eid] = gi;
            }
        }
        *d_num_groups = ng;
    }
}

// M >= 2 Grouped Gate+Up+SiLU (8 warps/block for high SM70 occupancy)
template <int PROFILE>
__global__ void lucy_vq_moe_gate_up_grouped_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ g_w,
    const uint8_t* __restrict__ u_w,
    const lvq_grp_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    int H, int INTER
) {
    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.y * 32) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= INTER) return;
    int lane = threadIdx.x;
    int ng = *d_num_groups;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = H >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)INTER * row_stride;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        lvq_grp_t grp = groups[g];
        const uint8_t* gw = g_w + (size_t)grp.eid * exp_stride + (size_t)row * row_stride;
        const uint8_t* uw = u_w + (size_t)grp.eid * exp_stride + (size_t)row * row_stride;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < n_blks; ++b) {
            __half2 gw0, gw1, uw0, uw1; float gsc, usc;
            if (PROFILE == 1) {
                lvq_lq5_dequant4(gw + b * BPG, lane, gw0, gw1, gsc);
                lvq_lq5_dequant4(uw + b * BPG, lane, uw0, uw1, usc);
            } else {
                lvq_l2d4_dequant4(gw + b * BPG, lane, s_lut, gw0, gw1, gsc);
                lvq_l2d4_dequant4(uw + b * BPG, lane, s_lut, uw0, uw1, usc);
            }
            int xoff = (b << 7) + (lane << 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    const __half2* xb = reinterpret_cast<const __half2*>(x_rot + (size_t)grp.tok[c] * H + xoff);
                    __half2 x0 = xb[0], x1 = xb[1];
                    ag[c] += lvq_dot_h2(gw0, gw1, x0, x1, gsc);
                    au[c] += lvq_dot_h2(uw0, uw1, x0, x1, usc);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < grp.count) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ag[c] += __shfl_down_sync(0xffffffff, ag[c], off);
                    au[c] += __shfl_down_sync(0xffffffff, au[c], off);
                }
                if (lane == 0) {
                    float silu = ag[c] / (1.0f + expf(-ag[c]));
                    mid_f16[(size_t)grp.slot[c] * INTER + row] = __float2half(silu * au[c]);
                }
            }
        }
    }
}

// M <= 8 Direct-F16 Down kernel: ZERO atomics, ZERO cudaMemsetAsync, ZERO f32->f16!
template <int PROFILE, int FIXED_M>
__global__ void lucy_vq_moe_down_direct_f16_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ d_w,
    const lvq_grp_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16,
    int H, int INTER
) {
    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.y * 32) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= H) return;
    int lane = threadIdx.x;
    int ng = *d_num_groups;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = INTER >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)H * row_stride;

    float tot[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) tot[m] = 0.0f;

    for (int g = 0; g < ng; ++g) {
        lvq_grp_t grp = groups[g];
        const uint8_t* dw = d_w + (size_t)grp.eid * exp_stride + (size_t)row * row_stride;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < n_blks; ++b) {
            __half2 w0, w1; float sc;
            if (PROFILE == 1) lvq_lq5_dequant4(dw + b * BPG, lane, w0, w1, sc);
            else lvq_l2d4_dequant4(dw + b * BPG, lane, s_lut, w0, w1, sc);
            int moff = (b << 7) + (lane << 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    const __half2* xb = reinterpret_cast<const __half2*>(mid_rot + (size_t)grp.slot[c] * INTER + moff);
                    acc[c] += lvq_dot_h2(w0, w1, xb[0], xb[1], sc);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < grp.count) {
                tot[grp.tok[c]] += acc[c] * grp.w[c];
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot[m] += __shfl_down_sync(0xffffffff, tot[m], off);
        if (lane == 0) y_f16[(size_t)m * H + row] = __float2half(tot[m]);
    }
}

template <int PROFILE>
__global__ void lucy_vq_moe_down_grouped_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ d_w,
    const lvq_grp_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32,
    int H, int INTER
) {
    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.y * 32) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= H) return;
    int lane = threadIdx.x;
    int ng = *d_num_groups;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = INTER >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)H * row_stride;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        lvq_grp_t grp = groups[g];
        const uint8_t* dw = d_w + (size_t)grp.eid * exp_stride + (size_t)row * row_stride;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < n_blks; ++b) {
            __half2 w0, w1; float sc;
            if (PROFILE == 1) lvq_lq5_dequant4(dw + b * BPG, lane, w0, w1, sc);
            else lvq_l2d4_dequant4(dw + b * BPG, lane, s_lut, w0, w1, sc);
            int moff = (b << 7) + (lane << 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    const __half2* xb = reinterpret_cast<const __half2*>(mid_rot + (size_t)grp.slot[c] * INTER + moff);
                    acc[c] += lvq_dot_h2(w0, w1, xb[0], xb[1], sc);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < grp.count) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc[c] += __shfl_down_sync(0xffffffff, acc[c], off);
                if (lane == 0) atomicAdd(&y_f32[(size_t)grp.tok[c] * H + row], acc[c] * grp.w[c]);
            }
        }
    }
}

__global__ void lucy_vq_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

struct lucy_vq_ws {
    __half* x_rot;
    __half* mid_f16;
    __half* mid_rot;
    float* y_f32;
    lvq_grp_t* groups;
    int32_t* d_num_groups;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static lucy_vq_ws s_lvq_ws[8] = {};

static bool lucy_vq_ensure_ws(lucy_vq_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_rot && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    if (ws.x_rot) cudaFree(ws.x_rot);
    if (ws.mid_f16) cudaFree(ws.mid_f16);
    if (ws.mid_rot) cudaFree(ws.mid_rot);
    if (ws.y_f32) cudaFree(ws.y_f32);
    if (ws.groups) cudaFree(ws.groups);
    if (ws.d_num_groups) cudaFree(ws.d_num_groups);
    int32_t cm = M > 64 ? M : 64;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_rot, (size_t)cm * ch * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_f16, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_rot, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.y_f32, (size_t)cm * ch * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.groups, (size_t)cs * sizeof(lvq_grp_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_num_groups, sizeof(int32_t)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
}

template <int PROFILE>
static void lvq_dispatch_down_direct(const __half* mid_rot, const uint8_t* d_w, const lvq_grp_t* grp, const int32_t* ng, __half* y, int M, int H, int inter, cudaStream_t cst) {
    dim3 b(32, 8), g((H + 7) / 8, 1);
    switch (M) {
        case 2: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 2><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 3: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 3><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 4: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 4><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 5: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 5><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 6: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 6><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 7: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 7><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
        case 8: lucy_vq_moe_down_direct_f16_kernel<PROFILE, 8><<<g, b, 0, cst>>>(mid_rot, d_w, grp, ng, y, H, inter); break;
    }
}

extern "C" {
int v100_sm70_lucy_vq_set_cb256(const void* cb_half2_1024b) {
    cudaError_t e = cudaMemcpyToSymbol(c_lvq_cb256, cb_half2_1024b, 256 * sizeof(__half2));
    return (e == cudaSuccess) ? 0 : -1;
}

int v100_sm70_lucy_vq_moe_ep4_f16(
    const void* x_f16, const uint8_t* gate_lvq, const uint8_t* up_lvq, const uint8_t* down_lvq,
    const int32_t* topk_ids, const float* topk_weights, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, int32_t profile, void* st
) {
    if (M <= 0 || M > 512 || (profile != 1 && profile != 2)) return -1;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return -1;
    lucy_vq_ws& ws = s_lvq_ws[dev];
    if (!lucy_vq_ensure_ws(ws, M, top_k, H, inter)) return -1;

    dim3 blk4(32, 4), blk8(32, 8);
    int chunks_x = M * (H >> 6);
    lucy_vq_fwht64_f16_kernel<<<(chunks_x + 7) / 8, blk8, 0, cst>>>((const __half*)x_f16, ws.x_rot, M, H);
    int chunks_m = (M * top_k) * (inter >> 6);

    if (M == 1) {
        dim3 g_gu((inter + 3) / 4, top_k);
        dim3 g_dn((H + 3) / 4, 1);
        if (profile == 1) {
            lucy_vq_moe_gate_up_m1_kernel<1><<<g_gu, blk4, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, topk_ids, ws.mid_f16, e_start, e_local, H, inter);
            lucy_vq_fwht64_f16_kernel<<<(chunks_m + 7) / 8, blk8, 0, cst>>>(ws.mid_f16, ws.mid_rot, top_k, inter);
            lucy_vq_moe_down_m1_kernel<1><<<g_dn, blk4, 0, cst>>>(ws.mid_rot, down_lvq, topk_ids, topk_weights, (__half*)y_f16, top_k, e_start, e_local, H, inter);
        } else {
            lucy_vq_moe_gate_up_m1_kernel<2><<<g_gu, blk4, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, topk_ids, ws.mid_f16, e_start, e_local, H, inter);
            lucy_vq_fwht64_f16_kernel<<<(chunks_m + 7) / 8, blk8, 0, cst>>>(ws.mid_f16, ws.mid_rot, top_k, inter);
            lucy_vq_moe_down_m1_kernel<2><<<g_dn, blk4, 0, cst>>>(ws.mid_rot, down_lvq, topk_ids, topk_weights, (__half*)y_f16, top_k, e_start, e_local, H, inter);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }

    lucy_vq_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local);
    int gy = M * top_k; if (gy > 48) gy = 48;
    dim3 g_gu((inter + 7) / 8, gy);
    if (profile == 1) lucy_vq_moe_gate_up_grouped_kernel<1><<<g_gu, blk8, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    else lucy_vq_moe_gate_up_grouped_kernel<2><<<g_gu, blk8, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    lucy_vq_fwht64_f16_kernel<<<(chunks_m + 7) / 8, blk8, 0, cst>>>(ws.mid_f16, ws.mid_rot, M * top_k, inter);

    if (false && M <= 8) {
        if (profile == 1) lvq_dispatch_down_direct<1>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, (__half*)y_f16, M, H, inter, cst);
        else lvq_dispatch_down_direct<2>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, (__half*)y_f16, M, H, inter, cst);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }

    dim3 g_dn((H + 7) / 8, gy);
    cudaMemsetAsync(ws.y_f32, 0, (size_t)M * H * sizeof(float), cst);
    if (profile == 1) lucy_vq_moe_down_grouped_kernel<1><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, ws.y_f32, H, inter);
    else lucy_vq_moe_down_grouped_kernel<2><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, ws.y_f32, H, inter);
    int n_tot = M * H;
    lucy_vq_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(ws.y_f32, (__half*)y_f16, n_tot);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}
