#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __constant__ __half2 c_lvq_cb256[256];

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

// Profile 1: LQ5 (82B / 128 weights) branchless 0x6400 FP16x2 dequant dot
__device__ __forceinline__ float lvq_lq5_dot4(
    const uint8_t* __restrict__ blk, int lane, __half2 x0, __half2 x1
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
    __half2 w0 = __hadd2(*reinterpret_cast<const __half2*>(&u01), neg1040);
    __half2 w1 = __hadd2(*reinterpret_cast<const __half2*>(&u23), neg1040);
    __half2 p = __hfma2(w0, x0, __hmul2(w1, x1));
    float sc = __half2float(*reinterpret_cast<const __half*>(blk + 80));
    return (__half2float(__low2half(p)) + __half2float(__high2half(p))) * sc;
}

// Profile 2: L2D4 (66B / 128 weights) 2D Pair-256 half2-LUT dot (ZERO bit shifts)
__device__ __forceinline__ float lvq_l2d4_dot4(
    const uint8_t* __restrict__ blk, int lane, __half2 x0, __half2 x1,
    const __half2* __restrict__ s_lut
) {
    uint16_t bp = reinterpret_cast<const uint16_t*>(blk)[lane];
    __half2 w0 = s_lut[bp & 0xFFu];
    __half2 w1 = s_lut[bp >> 8];
    __half2 p = __hfma2(w0, x0, __hmul2(w1, x1));
    float sc = __half2float(*reinterpret_cast<const __half*>(blk + 64));
    return (__half2float(__low2half(p)) + __half2float(__high2half(p))) * sc;
}

template <int PROFILE>
__global__ void lucy_vq_moe_gate_up_swiglu_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ g_w,
    const uint8_t* __restrict__ u_w,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int top_k, int e_start, int e_local, int H, int INTER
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
    int tok = slot / top_k;
    int lane = threadIdx.x;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = H >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)INTER * row_stride;
    const uint8_t* gw = g_w + (size_t)eid * exp_stride + (size_t)row * row_stride;
    const uint8_t* uw = u_w + (size_t)eid * exp_stride + (size_t)row * row_stride;
    const __half* xt = x_rot + (size_t)tok * H;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        const __half2* xb = reinterpret_cast<const __half2*>(xt + (b << 7) + (lane << 2));
        __half2 x0 = xb[0], x1 = xb[1];
        if (PROFILE == 1) {
            acc_g += lvq_lq5_dot4(gw + b * BPG, lane, x0, x1);
            acc_u += lvq_lq5_dot4(uw + b * BPG, lane, x0, x1);
        } else {
            acc_g += lvq_l2d4_dot4(gw + b * BPG, lane, x0, x1, s_lut);
            acc_u += lvq_l2d4_dot4(uw + b * BPG, lane, x0, x1, s_lut);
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
__global__ void lucy_vq_moe_down_kernel(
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
    int tok = blockIdx.y;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= H) return;
    int lane = threadIdx.x;
    constexpr int BPG = (PROFILE == 1) ? 82 : 66;
    int n_blks = INTER >> 7;
    size_t row_stride = (size_t)n_blks * BPG;
    size_t exp_stride = (size_t)H * row_stride;

    float total = 0.0f;
    int slot_base = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        int slot = slot_base + k;
        int eid = topk_ids[slot] - e_start;
        if (eid < 0 || eid >= e_local) continue;
        const uint8_t* dw = d_w + (size_t)eid * exp_stride + (size_t)row * row_stride;
        const __half* ms = mid_rot + (size_t)slot * INTER;
        float acc = 0.0f;
        for (int b = 0; b < n_blks; ++b) {
            const __half2* xb = reinterpret_cast<const __half2*>(ms + (b << 7) + (lane << 2));
            if (PROFILE == 1) acc += lvq_lq5_dot4(dw + b * BPG, lane, xb[0], xb[1]);
            else acc += lvq_l2d4_dot4(dw + b * BPG, lane, xb[0], xb[1], s_lut);
        }
        total += acc * topk_ws[slot];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffff, total, off);
    if (lane == 0) y_f16[(size_t)tok * H + row] = __float2half(total);
}

struct lucy_vq_ws {
    __half* x_rot;
    __half* mid_f16;
    __half* mid_rot;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static lucy_vq_ws s_lvq_ws[8] = {};

static bool lucy_vq_ensure_ws(lucy_vq_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_rot && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    if (ws.x_rot) cudaFree(ws.x_rot);
    if (ws.mid_f16) cudaFree(ws.mid_f16);
    if (ws.mid_rot) cudaFree(ws.mid_rot);
    int32_t cm = M > 64 ? M : 64;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_rot, (size_t)cm * ch * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_f16, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_rot, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
}

extern "C" {
int v100_sm70_lucy_vq_set_cb256(const void* cb_half2_1024b) {
    cudaError_t e = cudaMemcpyToSymbol(c_lvq_cb256, cb_half2_1024b, 256 * sizeof(__half2));
    return (e == cudaSuccess) ? 0 : -1;
}

int v100_sm70_lucy_vq_moe_ep4_f16(
    const void* x_f16,
    const uint8_t* gate_lvq,
    const uint8_t* up_lvq,
    const uint8_t* down_lvq,
    const int32_t* topk_ids,
    const float* topk_weights,
    void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, int32_t profile, void* st
) {
    if (M <= 0 || M > 512 || (profile != 1 && profile != 2)) return -1;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return -1;
    lucy_vq_ws& ws = s_lvq_ws[dev];
    if (!lucy_vq_ensure_ws(ws, M, top_k, H, inter)) return -1;

    dim3 blk(32, 4);
    int chunks_x = M * (H >> 6);
    lucy_vq_fwht64_f16_kernel<<<(chunks_x + 3) / 4, blk, 0, cst>>>((const __half*)x_f16, ws.x_rot, M, H);

    dim3 g_gu((inter + 3) / 4, M * top_k);
    dim3 g_dn((H + 3) / 4, M);
    int chunks_m = (M * top_k) * (inter >> 6);

    if (profile == 1) {
        lucy_vq_moe_gate_up_swiglu_kernel<1><<<g_gu, blk, 0, cst>>>(
            ws.x_rot, gate_lvq, up_lvq, topk_ids, ws.mid_f16, top_k, e_start, e_local, H, inter);
        lucy_vq_fwht64_f16_kernel<<<(chunks_m + 3) / 4, blk, 0, cst>>>(ws.mid_f16, ws.mid_rot, M * top_k, inter);
        lucy_vq_moe_down_kernel<1><<<g_dn, blk, 0, cst>>>(
            ws.mid_rot, down_lvq, topk_ids, topk_weights, (__half*)y_f16, top_k, e_start, e_local, H, inter);
    } else {
        lucy_vq_moe_gate_up_swiglu_kernel<2><<<g_gu, blk, 0, cst>>>(
            ws.x_rot, gate_lvq, up_lvq, topk_ids, ws.mid_f16, top_k, e_start, e_local, H, inter);
        lucy_vq_fwht64_f16_kernel<<<(chunks_m + 3) / 4, blk, 0, cst>>>(ws.mid_f16, ws.mid_rot, M * top_k, inter);
        lucy_vq_moe_down_kernel<2><<<g_dn, blk, 0, cst>>>(
            ws.mid_rot, down_lvq, topk_ids, topk_weights, (__half*)y_f16, top_k, e_start, e_local, H, inter);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}
