#pragma once
// Native Pascal GP100 (sm_60) 21.2 TFLOPS HFMA2 W4A16-g128 MoE FAST path

__global__ void __launch_bounds__(256, 4) sm60_w4a16_g128_moe_gate_up_swiglu_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ gate_qw, const __half* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_qw,   const __half* __restrict__ up_sc,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t inter
) {
    const int32_t slot = blockIdx.y;
    if (slot >= M * top_k) return;
    const int32_t le = topk_ids[slot] - e_start;
    if (le < 0 || le >= e_local) return;
    const int32_t tok = slot / top_k;

    const int32_t lane16 = threadIdx.x & 15;
    const int32_t hw = threadIdx.x >> 4;
    const int32_t n = blockIdx.x * 16 + hw;
    if (n >= inter) return;

    const int32_t n_g128 = H >> 7;
    const int32_t k_u4 = H >> 5;
    const size_t row_idx = (size_t)le * inter + n;
    const uint4* gw = reinterpret_cast<const uint4*>(gate_qw) + row_idx * k_u4;
    const uint4* uw = reinterpret_cast<const uint4*>(up_qw) + row_idx * k_u4;
    const __half* gsc = gate_sc + row_idx * n_g128;
    const __half* usc = up_sc + row_idx * n_g128;
    const __half2* xh2_row = reinterpret_cast<const __half2*>(x_f16 + (size_t)tok * H);

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t u = lane16; u < k_u4; u += 16) {
        const int32_t g = u >> 2;
        const __half2* xb = xh2_row + (u << 4);
        float gs = __half2float(__ldg(&gsc[g]));
        float us = __half2float(__ldg(&usc[g]));
        g_acc += sm60_hfma2_w4_blk32(__ldg(&gw[u]), xb) * gs;
        u_acc += sm60_hfma2_w4_blk32(__ldg(&uw[u]), xb) * us;
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off, 16);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off, 16);
    }
    if (lane16 == 0) {
        float silu = g_acc / (1.0f + __expf(-g_acc));
        mid_f16[(size_t)slot * inter + n] = __float2half(silu * u_acc);
    }
}

template <int TM>
__global__ void __launch_bounds__(256, 4) sm60_w4a16_g128_moe_down_direct_f16_kernel(
    const __half* __restrict__ mid_f16,
    const uint32_t* __restrict__ down_qw, const __half* __restrict__ down_sc,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t inter
) {
    const int32_t lane16 = threadIdx.x & 15;
    const int32_t hw = threadIdx.x >> 4;
    const int32_t n = blockIdx.x * 16 + hw;
    if (n >= H) return;

    const int32_t n_g128 = inter >> 7;
    const int32_t k_u4 = inter >> 5;

    float out_tok[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) out_tok[t] = 0.0f;

    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= M) break;
        for (int k = 0; k < top_k; ++k) {
            const int32_t slot = t * top_k + k;
            const int32_t le = topk_ids[slot] - e_start;
            if (le < 0 || le >= e_local) continue;
            const float w_tok = topk_weights[slot];
            const size_t row_idx = (size_t)le * H + n;
            const uint4* dw = reinterpret_cast<const uint4*>(down_qw) + row_idx * k_u4;
            const __half* dsc = down_sc + row_idx * n_g128;
            const __half2* mh2 = reinterpret_cast<const __half2*>(mid_f16 + (size_t)slot * inter);
            float acc = 0.0f;
            for (int32_t u = lane16; u < k_u4; u += 16) {
                const int32_t g = u >> 2;
                acc += sm60_hfma2_w4_blk32(__ldg(&dw[u]), mh2 + (u << 4)) * __half2float(__ldg(&dsc[g]));
            }
            out_tok[t] += acc * w_tok;
        }
    }
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t >= M) break;
        float v = out_tok[t];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off, 16);
        }
        if (lane16 == 0) {
            y_f16[(size_t)t * H + n] = __float2half(v);
        }
    }
}

static inline v100_status_t launch_sm60_hfma2_moe_fast(
    const __half* x_f16,
    const uint32_t* gate_qw, const __half* gate_sc,
    const uint32_t* up_qw,   const __half* up_sc,
    const uint32_t* down_qw, const __half* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    __half* mid_f16, __half* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t inter,
    cudaStream_t cst
) {
    dim3 g1((inter + 15) >> 4, M * top_k);
    sm60_w4a16_g128_moe_gate_up_swiglu_kernel<<<g1, 256, 0, cst>>>(
        x_f16, gate_qw, gate_sc, up_qw, up_sc, topk_ids, mid_f16,
        M, top_k, e_start, e_local, H, inter);
    dim3 g2((H + 15) >> 4, 1);
    switch (M) {
        case 1: sm60_w4a16_g128_moe_down_direct_f16_kernel<1><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 2: sm60_w4a16_g128_moe_down_direct_f16_kernel<2><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 3: sm60_w4a16_g128_moe_down_direct_f16_kernel<3><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 4: sm60_w4a16_g128_moe_down_direct_f16_kernel<4><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 5: sm60_w4a16_g128_moe_down_direct_f16_kernel<5><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 6: sm60_w4a16_g128_moe_down_direct_f16_kernel<6><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 7: sm60_w4a16_g128_moe_down_direct_f16_kernel<7><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
        case 8: sm60_w4a16_g128_moe_down_direct_f16_kernel<8><<<g2, 256, 0, cst>>>(mid_f16, down_qw, down_sc, topk_ids, topk_weights, y_f16, M, top_k, e_start, e_local, H, inter); break;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
