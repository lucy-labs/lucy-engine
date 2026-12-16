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

static float s_lvq_oea_thresh = 0.0f;

__global__ void lucy_vq_build_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_ws,
    lvq_grp_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int M, int top_k, int e_start, int e_local, float oea_thresh
) {
    __shared__ int s_head[256];
    __shared__ int s_ecnt[256];
    int tid = threadIdx.x;
    if (tid < 256) { s_head[tid] = -1; if (oea_thresh > 0.0f) s_ecnt[tid] = 0; }
    __syncthreads();
    if (tid == 0) {
        int total_slots = M * top_k;
        bool do_oea = (oea_thresh > 0.0f && M >= 4 && M <= 16 && top_k <= 16);
        float tok_renorm[16];
        uint16_t tok_drop[16];
        if (do_oea) {
            for (int s = 0; s < total_slots; ++s) {
                int ge = topk_ids[s];
                if (ge >= 0 && ge < 256) s_ecnt[ge]++;
            }
            for (int m = 0; m < M; ++m) {
                uint16_t dm = 0;
                int dropped = 0;
                float kept_sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int s = m * top_k + k;
                    int ge = topk_ids[s];
                    float w = topk_ws[s];
                    if (ge >= 0 && ge < 256 && s_ecnt[ge] == 1 && w < oea_thresh && dropped < 2) {
                        dm |= (uint16_t)(1u << k);
                        dropped++;
                    } else {
                        kept_sum += w;
                    }
                }
                tok_drop[m] = dm;
                tok_renorm[m] = (kept_sum > 1e-6f) ? (1.0f / kept_sum) : 1.0f;
            }
        }
        int ng = 0;
        for (int s = 0; s < total_slots; ++s) {
            int m = s / top_k;
            int k = s - m * top_k;
            if (do_oea && ((tok_drop[m] >> k) & 1u)) continue;
            int eid = topk_ids[s] - e_start;
            if (eid < 0 || eid >= e_local) continue;
            float w = do_oea ? (topk_ws[s] * tok_renorm[m]) : topk_ws[s];
            int gi = s_head[eid];
            if (gi >= 0 && groups[gi].count < 4) {
                int c = groups[gi].count++;
                groups[gi].tok[c] = m;
                groups[gi].slot[c] = s;
                groups[gi].w[c] = w;
            } else {
                gi = ng++;
                groups[gi].eid = eid;
                groups[gi].count = 1;
                groups[gi].tok[0] = m;
                groups[gi].slot[0] = s;
                groups[gi].w[0] = w;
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
#ifdef LUCY_TARGET_SM60
    int32_t cm = M > 512 ? M : 512;
#else
    int32_t cm = M > 128 ? M : 128;
#endif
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


template <int PROFILE>
__device__ __forceinline__ void lvq_load4_prescaled(
    const uint8_t* __restrict__ blk, int lane,
    const __half2* __restrict__ s_lut,
    __half2& w0, __half2& w1
) {
    float sc;
    if (PROFILE == 1) {
        lvq_lq5_dequant4(blk, lane, w0, w1, sc);
    } else {
        lvq_l2d4_dequant4(blk, lane, s_lut, w0, w1, sc);
    }
    __half2 sc2 = __float2half2_rn(sc);
    w0 = __hmul2(w0, sc2);
    w1 = __hmul2(w1, sc2);
}

template <int PROFILE>
__global__ void lvq_gate_up_2row_kernel(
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
    int r0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (r0 >= INTER) return;
    int lane = threadIdx.x;
    int ng = *d_num_groups;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = H >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)INTER * row_stride;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        lvq_grp_t grp = groups[g];
        int cnt = grp.count;
        const uint8_t* gwa = g_w + (size_t)grp.eid * exp_stride + (size_t)r0 * row_stride;
        const uint8_t* gwb = gwa + row_stride;
        const uint8_t* uwa = u_w + (size_t)grp.eid * exp_stride + (size_t)r0 * row_stride;
        const uint8_t* uwb = uwa + row_stride;
        float aga[4] = {0,0,0,0}, agb[4] = {0,0,0,0};
        float aua[4] = {0,0,0,0}, aub[4] = {0,0,0,0};
        const __half* xp0 = x_rot + (size_t)grp.tok[0] * H + (lane << 2);
        const __half* xp1 = (cnt > 1) ? (x_rot + (size_t)grp.tok[1] * H + (lane << 2)) : xp0;
        const __half* xp2 = (cnt > 2) ? (x_rot + (size_t)grp.tok[2] * H + (lane << 2)) : xp0;
        const __half* xp3 = (cnt > 3) ? (x_rot + (size_t)grp.tok[3] * H + (lane << 2)) : xp0;
        for (int b = 0; b < n_blks; ++b) {
            __half2 g0a, g1a, g0b, g1b, u0a, u1a, u0b, u1b;
            lvq_load4_prescaled<PROFILE>(gwa + b * BPG, lane, s_lut, g0a, g1a);
            lvq_load4_prescaled<PROFILE>(gwb + b * BPG, lane, s_lut, g0b, g1b);
            lvq_load4_prescaled<PROFILE>(uwa + b * BPG, lane, s_lut, u0a, u1a);
            lvq_load4_prescaled<PROFILE>(uwb + b * BPG, lane, s_lut, u0b, u1b);
            int boff = b << 7;
            auto acc_tok = [&](const __half* xp, int c) {
                const __half2* xb = reinterpret_cast<const __half2*>(xp + boff);
                __half2 x0 = xb[0], x1 = xb[1];
                float2 fga = __half22float2(__hfma2(g0a, x0, __hmul2(g1a, x1)));
                float2 fgb = __half22float2(__hfma2(g0b, x0, __hmul2(g1b, x1)));
                float2 fua = __half22float2(__hfma2(u0a, x0, __hmul2(u1a, x1)));
                float2 fub = __half22float2(__hfma2(u0b, x0, __hmul2(u1b, x1)));
                aga[c] += fga.x + fga.y; agb[c] += fgb.x + fgb.y;
                aua[c] += fua.x + fua.y; aub[c] += fub.x + fub.y;
            };
            acc_tok(xp0, 0);
            if (cnt > 1) acc_tok(xp1, 1);
            if (cnt > 2) acc_tok(xp2, 2);
            if (cnt > 3) acc_tok(xp3, 3);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    aga[c] += __shfl_down_sync(0xffffffff, aga[c], off);
                    agb[c] += __shfl_down_sync(0xffffffff, agb[c], off);
                    aua[c] += __shfl_down_sync(0xffffffff, aua[c], off);
                    aub[c] += __shfl_down_sync(0xffffffff, aub[c], off);
                }
                if (lane == 0) {
                    float sa = aga[c] / (1.0f + expf(-aga[c]));
                    float sb = agb[c] / (1.0f + expf(-agb[c]));
                    mid_f16[(size_t)grp.slot[c] * INTER + r0] = __float2half(sa * aua[c]);
                    mid_f16[(size_t)grp.slot[c] * INTER + r0 + 1] = __float2half(sb * aub[c]);
                }
            }
        }
    }
}

template <int PROFILE>
__global__ void lvq_down_4row_kernel(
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
    int r0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4;
    if (r0 >= H) return;
    int lane = threadIdx.x;
    int ng = *d_num_groups;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = INTER >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)H * row_stride;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        lvq_grp_t grp = groups[g];
        int cnt = grp.count;
        const uint8_t* w0 = d_w + (size_t)grp.eid * exp_stride + (size_t)r0 * row_stride;
        float a0[4]={0,0,0,0}, a1[4]={0,0,0,0}, a2[4]={0,0,0,0}, a3[4]={0,0,0,0};
        const __half* mp0 = mid_rot + (size_t)grp.slot[0] * INTER + (lane << 2);
        const __half* mp1 = (cnt > 1) ? (mid_rot + (size_t)grp.slot[1] * INTER + (lane << 2)) : mp0;
        const __half* mp2 = (cnt > 2) ? (mid_rot + (size_t)grp.slot[2] * INTER + (lane << 2)) : mp0;
        const __half* mp3 = (cnt > 3) ? (mid_rot + (size_t)grp.slot[3] * INTER + (lane << 2)) : mp0;
        for (int b = 0; b < n_blks; ++b) {
            __half2 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
            lvq_load4_prescaled<PROFILE>(w0 + b * BPG, lane, s_lut, r0a, r0b);
            lvq_load4_prescaled<PROFILE>(w0 + row_stride + b * BPG, lane, s_lut, r1a, r1b);
            lvq_load4_prescaled<PROFILE>(w0 + 2 * row_stride + b * BPG, lane, s_lut, r2a, r2b);
            lvq_load4_prescaled<PROFILE>(w0 + 3 * row_stride + b * BPG, lane, s_lut, r3a, r3b);
            int boff = b << 7;
            auto acc_tok = [&](const __half* mp, int c) {
                const __half2* mb = reinterpret_cast<const __half2*>(mp + boff);
                __half2 m0 = mb[0], m1 = mb[1];
                float2 f0 = __half22float2(__hfma2(r0a, m0, __hmul2(r0b, m1)));
                float2 f1 = __half22float2(__hfma2(r1a, m0, __hmul2(r1b, m1)));
                float2 f2 = __half22float2(__hfma2(r2a, m0, __hmul2(r2b, m1)));
                float2 f3 = __half22float2(__hfma2(r3a, m0, __hmul2(r3b, m1)));
                a0[c] += f0.x + f0.y; a1[c] += f1.x + f1.y;
                a2[c] += f2.x + f2.y; a3[c] += f3.x + f3.y;
            };
            acc_tok(mp0, 0);
            if (cnt > 1) acc_tok(mp1, 1);
            if (cnt > 2) acc_tok(mp2, 2);
            if (cnt > 3) acc_tok(mp3, 3);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    a0[c] += __shfl_down_sync(0xffffffff, a0[c], off);
                    a1[c] += __shfl_down_sync(0xffffffff, a1[c], off);
                    a2[c] += __shfl_down_sync(0xffffffff, a2[c], off);
                    a3[c] += __shfl_down_sync(0xffffffff, a3[c], off);
                }
                if (lane == 0) {
                    float w = grp.w[c];
                    float* dst = &y_f32[(size_t)grp.tok[c] * H + r0];
                    atomicAdd(dst + 0, a0[c] * w);
                    atomicAdd(dst + 1, a1[c] * w);
                    atomicAdd(dst + 2, a2[c] * w);
                    atomicAdd(dst + 3, a3[c] * w);
                }
            }
        }
    }
}


#ifndef LUCY_NO_WMMA
template <int PROFILE>
__global__ void __launch_bounds__(256, 2)
lvq_moe_wmma_gate_up_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ g_w,
    const uint8_t* __restrict__ u_w,
    const int32_t* __restrict__ g_tok,
    const int32_t* __restrict__ g_slot,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    __half* __restrict__ mid_f16,
    int32_t H, int32_t INTER
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    if (n0 >= INTER) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    const int nb = H >> 7;
    const size_t row_stride = (size_t)nb * BPG;
    const size_t exp_stride = (size_t)INTER * row_stride;
    const int ng = *d_num_grps;

    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        for (int i = tid; i < 256; i += 256) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    __shared__ union {
        struct {
            __half A[64][136];
            __half B[32][136];
        } ab;
        struct {
            float G[8][16][16];
            float U[8][16][16];
        } gu;
    } sm;
    __shared__ int32_t sh_tok[64];
    __shared__ int32_t sh_slot[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) {
            sh_tok[tid] = g_tok[grp.start + tid];
            sh_slot[tid] = g_slot[grp.start + tid];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fg, fu;
        wmma::fill_fragment(fg, 0.0f);
        wmma::fill_fragment(fu, 0.0f);
        const uint8_t* g_exp = g_w + (size_t)grp.le * exp_stride;
        const uint8_t* u_exp = u_w + (size_t)grp.le * exp_stride;
        const int m_pad = (cnt + 15) & ~15;

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4;
                int c = (idx & 15) << 3;
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (m < cnt) xv = __ldg(reinterpret_cast<const uint4*>(x_rot + (size_t)sh_tok[m] * H + k0 + c));
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            // Decode 32 rows of gate (4 rows/warp)
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r_loc = wid * 4 + ri;
                int n = n0 + r_loc;
                __half2 w0, w1;
                if (n < INTER) {
                    lvq_load4_prescaled<PROFILE>(g_exp + (size_t)n * row_stride + (size_t)b * BPG, lane, s_lut, w0, w1);
                } else {
                    w0 = __floats2half2_rn(0.0f, 0.0f); w1 = w0;
                }
                __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[r_loc][lane << 2]);
                bd[0] = w0; bd[1] = w1;
            }
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fg, fa, fb, fg);
                }
            }
            __syncthreads();
            // Decode 32 rows of up (4 rows/warp)
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r_loc = wid * 4 + ri;
                int n = n0 + r_loc;
                __half2 w0, w1;
                if (n < INTER) {
                    lvq_load4_prescaled<PROFILE>(u_exp + (size_t)n * row_stride + (size_t)b * BPG, lane, s_lut, w0, w1);
                } else {
                    w0 = __floats2half2_rn(0.0f, 0.0f); w1 = w0;
                }
                __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[r_loc][lane << 2]);
                bd[0] = w0; bd[1] = w1;
            }
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fu, fa, fb, fu);
                }
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm.gu.G[wid][0][0], fg, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.gu.U[wid][0][0], fu, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        if (m < cnt) {
            const int slot = sh_slot[m];
            const int nb_out = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int n = nb_out + j;
                if (n < INTER) {
                    float gv = sm.gu.G[wid][r_loc][c_off + j];
                    float uv = sm.gu.U[wid][r_loc][c_off + j];
                    float sv = gv / (1.0f + __expf(-gv));
                    mid_f16[(size_t)slot * INTER + n] = __float2half(sv * uv);
                }
            }
        }
        __syncthreads();
    }
}

template <int PROFILE>
__global__ void __launch_bounds__(256, 2)
lvq_moe_wmma_down_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ d_w,
    const int32_t* __restrict__ g_tok,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    float* __restrict__ y_f32,
    int32_t H, int32_t INTER
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    if (n0 >= H) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    const int nb = INTER >> 7;
    const size_t row_stride = (size_t)nb * BPG;
    const size_t exp_stride = (size_t)H * row_stride;
    const int ng = *d_num_grps;

    __shared__ __half2 s_lut[PROFILE == 2 ? 256 : 1];
    if (PROFILE == 2) {
        for (int i = tid; i < 256; i += 256) s_lut[i] = c_lvq_cb256[i];
        __syncthreads();
    }
    __shared__ union {
        struct {
            __half A[64][136];
            __half B[32][136];
        } ab;
        float C[8][16][16];
    } sm;
    __shared__ int32_t sh_tok[64];
    __shared__ int32_t sh_slot[64];
    __shared__ float sh_w[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) {
            sh_tok[tid] = g_tok[grp.start + tid];
            sh_slot[tid] = g_slot[grp.start + tid];
            sh_w[tid] = g_w[grp.start + tid];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        const uint8_t* d_exp = d_w + (size_t)grp.le * exp_stride;
        const int m_pad = (cnt + 15) & ~15;

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4;
                int c = (idx & 15) << 3;
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (m < cnt) xv = __ldg(reinterpret_cast<const uint4*>(mid_rot + (size_t)sh_slot[m] * INTER + k0 + c));
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r_loc = wid * 4 + ri;
                int n = n0 + r_loc;
                __half2 w0, w1;
                if (n < H) {
                    lvq_load4_prescaled<PROFILE>(d_exp + (size_t)n * row_stride + (size_t)b * BPG, lane, s_lut, w0, w1);
                } else {
                    w0 = __floats2half2_rn(0.0f, 0.0f); w1 = w0;
                }
                __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[r_loc][lane << 2]);
                bd[0] = w0; bd[1] = w1;
            }
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fc, fa, fb, fc);
                }
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        if (m < cnt) {
            const int tok = sh_tok[m];
            const float w = sh_w[m];
            const int nb_out = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int n = nb_out + j;
                if (n < H) {
                    atomicAdd(&y_f32[(size_t)tok * H + n], sm.C[wid][r_loc][c_off + j] * w);
                }
            }
        }
        __syncthreads();
    }
}
#endif

extern "C" {
int v100_sm70_lucy_vq_set_cb256(const void* cb_half2_1024b) {
    cudaError_t e = cudaMemcpyToSymbol(c_lvq_cb256, cb_half2_1024b, 256 * sizeof(__half2));
    return (e == cudaSuccess) ? 0 : -1;
}
void v100_sm70_lucy_vq_set_oea_thresh(float thresh) {
    s_lvq_oea_thresh = (thresh > 0.0f && thresh < 0.5f) ? thresh : 0.0f;
}
}

static int lucy_vq_moe_ep4_impl(
    const void* x_f16, const uint8_t* gate_lvq, const uint8_t* up_lvq, const uint8_t* down_lvq,
    const int32_t* topk_ids, const float* topk_weights, void* y_f16, float* y_f32_ext, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, int32_t profile, void* st
) {
    if (M <= 0 || M > 2048 || (profile != 1 && profile != 2)) return -1;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return -1;
#ifndef LUCY_NO_WMMA
    if (M >= 64 && (H & 127) == 0 && (inter & 127) == 0 && e_local <= 256) {
        sm70_fitq_wmma_ws& wws = s_fitq_wmma_ws[dev];
        if (!sm70_ensure_fitq_wmma_ws(wws, M, top_k, H, inter)) return -1;
        dim3 blk8(32, 8);
        int chunks_x = M * (H >> 6);
        lucy_vq_fwht64_f16_kernel<<<(chunks_x + 7) / 8, blk8, 0, cst>>>((const __half*)x_f16, wws.x_rot_f16, M, H);
        sm70_moe_build_groups64_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, M, top_k, e_start, e_local);
        int32_t gy = e_local + ((M * top_k) >> 6);
        if (gy > 256) gy = 256;
        static bool s_lvq_carve[8] = {};
        if (!s_lvq_carve[dev]) {
            cudaFuncSetAttribute(lvq_moe_wmma_gate_up_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(lvq_moe_wmma_gate_up_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(lvq_moe_wmma_down_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(lvq_moe_wmma_down_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_lvq_carve[dev] = true;
        }
        if (profile == 1) {
            lvq_moe_wmma_gate_up_kernel<1><<<dim3((inter + 31) >> 5, gy), blk8, 0, cst>>>(wws.x_rot_f16, gate_lvq, up_lvq, wws.g_tok, wws.g_slot, wws.grps, wws.d_num_grps, wws.mid_f16, H, inter);
        } else {
            lvq_moe_wmma_gate_up_kernel<2><<<dim3((inter + 31) >> 5, gy), blk8, 0, cst>>>(wws.x_rot_f16, gate_lvq, up_lvq, wws.g_tok, wws.g_slot, wws.grps, wws.d_num_grps, wws.mid_f16, H, inter);
        }
        int chunks_m = (M * top_k) * (inter >> 6);
        lucy_vq_fwht64_f16_kernel<<<(chunks_m + 7) / 8, blk8, 0, cst>>>(wws.mid_f16, wws.mid_f16, M * top_k, inter);
        float* out_f32 = y_f32_ext ? y_f32_ext : wws.y_f32;
        if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
        if (profile == 1) {
            lvq_moe_wmma_down_kernel<1><<<dim3((H + 31) >> 5, gy), blk8, 0, cst>>>(wws.mid_f16, down_lvq, wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, out_f32, H, inter);
        } else {
            lvq_moe_wmma_down_kernel<2><<<dim3((H + 31) >> 5, gy), blk8, 0, cst>>>(wws.mid_f16, down_lvq, wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, out_f32, H, inter);
        }
        if (!y_f32_ext) {
            int n_tot = M * H;
            lucy_vq_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
#endif
    if (M > 512) {
        for (int32_t off = 0; off < M; off += 512) {
            int32_t sub = (M - off) > 512 ? 512 : (M - off);
            int rs = lucy_vq_moe_ep4_impl(
                (const uint8_t*)x_f16 + (size_t)off * H * 2, gate_lvq, up_lvq, down_lvq,
                topk_ids + (size_t)off * top_k, topk_weights + (size_t)off * top_k,
                y_f16 ? ((uint8_t*)y_f16 + (size_t)off * H * 2) : nullptr,
                y_f32_ext ? (y_f32_ext + (size_t)off * H) : nullptr, zero_y,
                sub, top_k, e_start, e_local, H, inter, profile, st);
            if (rs != 0) return rs;
        }
        return 0;
    }
    lucy_vq_ws& ws = s_lvq_ws[dev];
    if (!lucy_vq_ensure_ws(ws, M, top_k, H, inter)) return -1;

    dim3 blk4(32, 4), blk8(32, 8);
    int chunks_x = M * (H >> 6);
    lucy_vq_fwht64_f16_kernel<<<(chunks_x + 7) / 8, blk8, 0, cst>>>((const __half*)x_f16, ws.x_rot, M, H);
    int chunks_m = (M * top_k) * (inter >> 6);

    if (!y_f32_ext && M == 1) {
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

    lucy_vq_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local, s_lvq_oea_thresh);
    int gy = M * top_k; if (gy > 32) gy = 32;
    if (profile == 1) {
        dim3 g_gu((inter + 7) / 8, gy);
        lucy_vq_moe_gate_up_grouped_kernel<1><<<g_gu, blk8, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    } else if ((inter & 1) == 0) {
        dim3 g_gu((inter + 15) / 16, gy);
        lvq_gate_up_2row_kernel<2><<<g_gu, blk8, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    } else {
        dim3 g_gu((inter + 7) / 8, gy);
        lucy_vq_moe_gate_up_grouped_kernel<2><<<g_gu, blk8, 0, cst>>>(ws.x_rot, gate_lvq, up_lvq, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    }
    lucy_vq_fwht64_f16_kernel<<<(chunks_m + 7) / 8, blk8, 0, cst>>>(ws.mid_f16, ws.mid_rot, M * top_k, inter);

    float* out_f32 = y_f32_ext ? y_f32_ext : ws.y_f32;
    if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
    if ((H & 3) == 0) {
        dim3 g_dn((H + 31) / 32, gy);
        if (profile == 1) lvq_down_4row_kernel<1><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, out_f32, H, inter);
        else lvq_down_4row_kernel<2><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, out_f32, H, inter);
    } else {
        dim3 g_dn((H + 7) / 8, gy);
        if (profile == 1) lucy_vq_moe_down_grouped_kernel<1><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, out_f32, H, inter);
        else lucy_vq_moe_down_grouped_kernel<2><<<g_dn, blk8, 0, cst>>>(ws.mid_rot, down_lvq, ws.groups, ws.d_num_groups, out_f32, H, inter);
    }
    if (!y_f32_ext) {
        int n_tot = M * H;
        lucy_vq_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" {
int v100_sm70_lucy_vq_moe_ep4_f16(
    const void* x_f16, const uint8_t* gate_lvq, const uint8_t* up_lvq, const uint8_t* down_lvq,
    const int32_t* topk_ids, const float* topk_weights, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, int32_t profile, void* st
) {
    return lucy_vq_moe_ep4_impl(
        x_f16, gate_lvq, up_lvq, down_lvq, topk_ids, topk_weights,
        y_f16, nullptr, 1, M, top_k, e_start, e_local, H, inter, profile, st);
}

int v100_sm70_lucy_vq_moe_ep4_f32acc(
    const void* x_f16, const uint8_t* gate_lvq, const uint8_t* up_lvq, const uint8_t* down_lvq,
    const int32_t* topk_ids, const float* topk_weights, float* y_f32, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, int32_t profile, void* st
) {
    return lucy_vq_moe_ep4_impl(
        x_f16, gate_lvq, up_lvq, down_lvq, topk_ids, topk_weights,
        nullptr, y_f32, zero_y, M, top_k, e_start, e_local, H, inter, profile, st);
}
}
