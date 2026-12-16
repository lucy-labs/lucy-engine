/* Symmetric INT4-g128 (W4A8) K-packed MoE kernels with direct __dp4a and GPU AWQ-g32 repacker for SM70. */
#pragma once

/* Repack AWQ-g32 [E_local, K, N/8] -> Symmetric INT4-g128 K-packed [E_local, N, K/8] + sc [E_local, N, K/128].
 * Each uint32 packs 8 weights along K: low nibbles = k0..k3, high nibbles = k4..k7, biased by +8 (range 1..15). */
__global__ void __launch_bounds__(256) sm70_repack_awq_g32_to_w4a8_g128_kernel(
    const uint32_t* __restrict__ awq_qw,
    const uint32_t* __restrict__ awq_qz,
    const __half*   __restrict__ awq_sc,
    uint32_t*       __restrict__ out_qw,
    __half*         __restrict__ out_sc,
    int32_t e_local, int32_t K, int32_t N
) {
    const int32_t g128 = blockIdx.x;
    const int32_t n    = blockIdx.y * blockDim.x + threadIdx.x;
    const int32_t le   = blockIdx.z;
    if (le >= e_local || n >= N) return;

    const int32_t n_packs  = N >> 3;
    const int32_t n_g32    = K >> 5;
    const int32_t n_g128   = K >> 7;
    const int32_t n_pack   = n >> 3;
    const int32_t sh       = awq_gemm_shift(n & 7);

    const uint32_t* qw_e = awq_qw + (size_t)le * K * n_packs;
    const uint32_t* qz_e = awq_qz + (size_t)le * n_g32 * n_packs;
    const __half*   sc_e = awq_sc + (size_t)le * n_g32 * N;

    float vals[128];
    float amax = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int32_t g32 = (g128 << 2) + sub;
        const float sc = __half2float(__ldg(&sc_e[(size_t)g32 * N + n]));
        const float zp = (float)((__ldg(&qz_e[(size_t)g32 * n_packs + n_pack]) >> sh) & 0xFu);
        const int32_t k0 = g32 << 5;
        for (int i = 0; i < 32; ++i) {
            const uint32_t w = __ldg(&qw_e[(size_t)(k0 + i) * n_packs + n_pack]);
            const float fv = ((float)((w >> sh) & 0xFu) - zp) * sc;
            vals[(sub << 5) + i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
    }
    const float w_sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float inv_sc = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;

    const size_t out_row = ((size_t)le * N + n);
    out_sc[out_row * n_g128 + g128] = __float2half(w_sc);
    uint32_t* dst = out_qw + out_row * (K >> 3) + (g128 << 4);
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int base = p << 3;
        uint32_t packed = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qlo = __float2int_rn(vals[base + j] * inv_sc);
            qlo = qlo > 7 ? 7 : (qlo < -7 ? -7 : qlo);
            int qhi = __float2int_rn(vals[base + 4 + j] * inv_sc);
            qhi = qhi > 7 ? 7 : (qhi < -7 ? -7 : qhi);
            uint32_t byte_v = (uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4);
            packed |= (byte_v << (j << 3));
        }
        dst[p] = packed;
    }
}

__device__ __forceinline__ int32_t sm70_dp4a_w4_blk32(uint4 w128, const int32_t* x8) {
    int32_t acc = 0;
    acc = __dp4a((int32_t)(w128.x & 0x0F0F0F0Fu), x8[0], acc);
    acc = __dp4a((int32_t)((w128.x >> 4) & 0x0F0F0F0Fu), x8[1], acc);
    acc = __dp4a((int32_t)(w128.y & 0x0F0F0F0Fu), x8[2], acc);
    acc = __dp4a((int32_t)((w128.y >> 4) & 0x0F0F0F0Fu), x8[3], acc);
    acc = __dp4a((int32_t)(w128.z & 0x0F0F0F0Fu), x8[4], acc);
    acc = __dp4a((int32_t)((w128.z >> 4) & 0x0F0F0F0Fu), x8[5], acc);
    acc = __dp4a((int32_t)(w128.w & 0x0F0F0F0Fu), x8[6], acc);
    acc = __dp4a((int32_t)((w128.w >> 4) & 0x0F0F0F0Fu), x8[7], acc);
    return acc;
}

/* Gate+Up+SwiGLU W4A8-g128 Grouped __dp4a: block=(32,4) => 4 rows per block, 32 lanes split K/32! */
__global__ void __launch_bounds__(128, 6) sm70_w4a8_g128_moe_gate_up_swiglu_kernel(
    const sm70_q8_1_blk* __restrict__ x_q8,
    const uint32_t* __restrict__ gate_qw,
    const __half*   __restrict__ gate_sc,
    const uint32_t* __restrict__ up_qw,
    const __half*   __restrict__ up_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    int32_t K, int32_t N
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t lane = threadIdx.x;
    const int32_t wid  = threadIdx.y;
    const int32_t n    = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const int32_t n_b32  = K >> 5;
    const int32_t n_g128 = K >> 7;
    const size_t qw_row_u4 = (size_t)n_b32;
    const size_t qw_e_u4   = (size_t)N * qw_row_u4;
    const size_t sc_e_st   = (size_t)N * n_g128;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le  = grp.le;
        const int32_t cnt = grp.count;
        const uint4* gqw = reinterpret_cast<const uint4*>(gate_qw) + (size_t)le * qw_e_u4 + (size_t)n * qw_row_u4;
        const uint4* uqw = reinterpret_cast<const uint4*>(up_qw)   + (size_t)le * qw_e_u4 + (size_t)n * qw_row_u4;
        const __half* gsc = gate_sc + (size_t)le * sc_e_st + (size_t)n * n_g128;
        const __half* usc = up_sc   + (size_t)le * sc_e_st + (size_t)n * n_g128;

        float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b = lane; b < n_b32; b += 32) {
            const int32_t g128 = b >> 2;
            const uint4 gw = __ldg(&gqw[b]);
            const uint4 uw = __ldg(&uqw[b]);
            const float sg = __half2float(__ldg(&gsc[g128]));
            const float su = __half2float(__ldg(&usc[g128]));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    const sm70_q8_1_blk* xb = x_q8 + (size_t)grp.tok[c] * n_b32 + b;
                    const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs);
                    const __half2 ds = __ldg(&xb->ds);
                    const float dx = __low2float(ds);
                    const float xs8 = 8.0f * __high2float(ds);
                    const int32_t dg = sm70_dp4a_w4_blk32(gw, xp);
                    const int32_t du = sm70_dp4a_w4_blk32(uw, xp);
                    ga[c] = fmaf((float)dg * dx - xs8, sg, ga[c]);
                    ua[c] = fmaf((float)du * dx - xs8, su, ua[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                float gv = warp_reduce_sum(ga[c]);
                float uv = warp_reduce_sum(ua[c]);
                if (lane == 0) {
                    float sg = gv / (1.0f + __expf(-gv));
                    mid_f16[(size_t)grp.slot[c] * N + n] = __float2half(sg * uv);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) sm70_w4a8_g128_moe_down_kernel(
    const sm70_q8_1_blk* __restrict__ mid_q8,
    const uint32_t* __restrict__ down_qw,
    const __half*   __restrict__ down_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32,
    int32_t K, int32_t N
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t lane = threadIdx.x;
    const int32_t wid  = threadIdx.y;
    const int32_t n    = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const int32_t n_b32  = K >> 5;
    const int32_t n_g128 = K >> 7;
    const size_t qw_row_u4 = (size_t)n_b32;
    const size_t qw_e_u4   = (size_t)N * qw_row_u4;
    const size_t sc_e_st   = (size_t)N * n_g128;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le  = grp.le;
        const int32_t cnt = grp.count;
        const uint4* dqw = reinterpret_cast<const uint4*>(down_qw) + (size_t)le * qw_e_u4 + (size_t)n * qw_row_u4;
        const __half* dsc = down_sc + (size_t)le * sc_e_st + (size_t)n * n_g128;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b = lane; b < n_b32; b += 32) {
            const int32_t g128 = b >> 2;
            const uint4 dw = __ldg(&dqw[b]);
            const float sd = __half2float(__ldg(&dsc[g128]));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    const sm70_q8_1_blk* xb = mid_q8 + (size_t)grp.slot[c] * n_b32 + b;
                    const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs);
                    const __half2 ds = __ldg(&xb->ds);
                    const float dx = __low2float(ds);
                    const float xs8 = 8.0f * __high2float(ds);
                    const int32_t dd = sm70_dp4a_w4_blk32(dw, xp);
                    acc[c] = fmaf((float)dd * dx - xs8, sd, acc[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                float v = warp_reduce_sum(acc[c]) * grp.w[c];
                if (lane == 0) {
                    atomicAdd(&y_f32[(size_t)grp.tok[c] * N + n], v);
                }
            }
        }
    }
}

struct sm70_w4a8_ws {
    sm70_q8_1_blk* x_q8;
    sm70_q8_1_blk* mid_q8;
    __half* mid_f16;
    float* y_f32;
    sm70_moe_grp_unit* groups;
    int32_t* d_num_groups;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static sm70_w4a8_ws s_w4a8_ws[8] = {};
static bool sm70_ensure_w4a8_ws(sm70_w4a8_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_q8 && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    /* Keep previous allocations alive so captured CUDA graphs stay valid. */
    int32_t cm = M > 512 ? M : 512;
    if (cm < ws.cap_m * 2) cm = ws.cap_m * 2;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_q8, (size_t)cm * (ch >> 5) * sizeof(sm70_q8_1_blk)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_q8, (size_t)cs * (ci >> 5) * sizeof(sm70_q8_1_blk)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_f16, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.y_f32, (size_t)cm * ch * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.groups, (size_t)cs * sizeof(sm70_moe_grp_unit)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_num_groups, sizeof(int32_t)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
}

#include "qwen4_moe_w4a8_v15_fast.cuh"
#ifdef LUCY_TARGET_SM60
#include "sm60_p100_moe.cuh"
#endif

extern "C" {
v100_status_t v100_sm70_repack_awq_g32_to_w4a8_g128(
    const uint32_t* awq_qw, const uint32_t* awq_qz, const void* awq_sc,
    uint32_t* out_qw, void* out_sc,
    int32_t e_local, int32_t K, int32_t N, void* st
) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8) sm70_ensure_w4a8_ws(s_w4a8_ws[dev], 512, 10, 2560, 640);
    dim3 grid(K >> 7, (N + 255) / 256, e_local);
    sm70_repack_awq_g32_to_w4a8_g128_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        awq_qw, awq_qz, (const __half*)awq_sc, out_qw, (__half*)out_sc, e_local, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

static v100_status_t w4a8_g128_moe_ep4_impl(
    const void* x_f16,
    const uint32_t* gate_qw, const void* gate_sc,
    const uint32_t* up_qw,   const void* up_sc,
    const uint32_t* down_qw, const void* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    void* y_f16, float* y_f32_ext, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    if (M <= 0 || M > 512) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return V100_ERR_CUDA;
    sm70_w4a8_ws& ws = s_w4a8_ws[dev];
    if (!sm70_ensure_w4a8_ws(ws, M, top_k, H, inter)) return V100_ERR_CUDA;

#ifdef LUCY_TARGET_SM60
    static int no_fast = getenv("LUCY_SM60_NO_FAST_MOE") ? 1 : 0;
    static int s_is_sm60[16] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
    int is_sm60 = 0;
    if (dev >= 0 && dev < 16) {
        if (s_is_sm60[dev] < 0) {
            int maj = 0, min = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            s_is_sm60[dev] = (maj == 6 && min == 0) ? 1 : 0;
        }
        is_sm60 = s_is_sm60[dev];
    }
    if (is_sm60 && !y_f32_ext && !no_fast && M <= 8 && (H & 127) == 0 && (inter & 127) == 0) {
        return launch_sm60_hfma2_moe_fast(
            (const __half*)x_f16,
            gate_qw, (const __half*)gate_sc,
            up_qw,   (const __half*)up_sc,
            down_qw, (const __half*)down_sc,
            topk_ids, topk_weights,
            ws.mid_f16, (__half*)y_f16,
            M, top_k, e_start, e_local, H, inter, cst);
    }
#endif
    dim3 qg1(((H >> 5) + 7) / 8, M);
    sm70_quantize_q8_1_rows_kernel<<<qg1, 256, 0, cst>>>((const __half*)x_f16, ws.x_q8, M, H);
    sm70_moe_ep4_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local);
    if (!y_f32_ext && M <= 8 && (inter & 31) == 0) {
        int32_t max_g = M * top_k;
        int32_t gy = max_g < 24 ? max_g : 24;
        dim3 b_gu(32, 8);
        dim3 g_gu(inter >> 5, gy);
        sm70_w4a8_g128_moe_gate_up_to_q8_kernel<<<g_gu, b_gu, 0, cst>>>(
            ws.x_q8, gate_qw, (const __half*)gate_sc, up_qw, (const __half*)up_sc,
            ws.groups, ws.d_num_groups, ws.mid_q8, H, inter);
        dim3 b_dn(32, 4);
        dim3 g_dn((H + 7) / 8, 1);
        switch (M) {
            case 1: sm70_w4a8_g128_moe_down_direct_f16_kernel<1><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 2: sm70_w4a8_g128_moe_down_direct_f16_kernel<2><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 3: sm70_w4a8_g128_moe_down_direct_f16_kernel<3><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 4: sm70_w4a8_g128_moe_down_direct_f16_kernel<4><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 5: sm70_w4a8_g128_moe_down_direct_f16_kernel<5><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 6: sm70_w4a8_g128_moe_down_direct_f16_kernel<6><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 7: sm70_w4a8_g128_moe_down_direct_f16_kernel<7><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 8: sm70_w4a8_g128_moe_down_direct_f16_kernel<8><<<g_dn, b_dn, 0, cst>>>(ws.mid_q8, down_qw, (const __half*)down_sc, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    int32_t max_g = M * top_k;
    int32_t gy = max_g < 64 ? max_g : 64;
    dim3 b(32, 4);
    dim3 g_gu((inter + 3) / 4, gy);
    sm70_w4a8_g128_moe_gate_up_swiglu_kernel<<<g_gu, b, 0, cst>>>(
        ws.x_q8, gate_qw, (const __half*)gate_sc, up_qw, (const __half*)up_sc,
        ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    dim3 qg2(((inter >> 5) + 7) / 8, M * top_k);
    sm70_quantize_q8_1_rows_kernel<<<qg2, 256, 0, cst>>>(ws.mid_f16, ws.mid_q8, M * top_k, inter);
    float* out_f32 = y_f32_ext ? y_f32_ext : ws.y_f32;
    if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
    dim3 g_dn((H + 3) / 4, gy);
    sm70_w4a8_g128_moe_down_kernel<<<g_dn, b, 0, cst>>>(
        ws.mid_q8, down_qw, (const __half*)down_sc,
        ws.groups, ws.d_num_groups, out_f32, inter, H);
    if (!y_f32_ext) {
        int32_t n_tot = M * H;
        sm70_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

extern "C" {
v100_status_t v100_sm70_w4a8_g128_moe_ep4_f16(
    const void* x_f16,
    const uint32_t* gate_qw, const void* gate_sc,
    const uint32_t* up_qw,   const void* up_sc,
    const uint32_t* down_qw, const void* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    return w4a8_g128_moe_ep4_impl(
        x_f16, gate_qw, gate_sc, up_qw, up_sc, down_qw, down_sc,
        topk_ids, topk_weights, y_f16, nullptr, 1,
        M, top_k, e_start, e_local, H, inter, st);
}

v100_status_t v100_sm70_w4a8_g128_moe_ep4_f32acc(
    const void* x_f16,
    const uint32_t* gate_qw, const void* gate_sc,
    const uint32_t* up_qw,   const void* up_sc,
    const uint32_t* down_qw, const void* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    float* y_f32, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    return w4a8_g128_moe_ep4_impl(
        x_f16, gate_qw, gate_sc, up_qw, up_sc, down_qw, down_sc,
        topk_ids, topk_weights, nullptr, y_f32, zero_y,
        M, top_k, e_start, e_local, H, inter, st);
}
}
