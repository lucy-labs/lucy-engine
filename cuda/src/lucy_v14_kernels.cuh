#pragma once

__global__ void sm70_qwen4_router_topk_kernel(
    const __half* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M, int32_t num_experts, int32_t top_k
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x & 31;
    const __half* row = router_logits + (size_t)m * num_experts;
    float vals[16];
    int n_iters = (num_experts + 31) >> 5;
    float lv = -1e30f;
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int idx = it * 32 + lane;
        if (it < n_iters && idx < num_experts) {
            float v = __half2float(row[idx]);
            vals[it] = v;
            if (v > lv) lv = v;
        } else {
            vals[it] = -1e30f;
        }
    }
    for (int o = 16; o > 0; o >>= 1) lv = fmaxf(lv, __shfl_xor_sync(0xffffffffu, lv, o));
    float max_v = lv;
    float ls = 0.0f;
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int idx = it * 32 + lane;
        if (it < n_iters && idx < num_experts) {
            float e = expf(vals[it] - max_v);
            vals[it] = e;
            ls += e;
        } else {
            vals[it] = -1.0f;
        }
    }
    ls = __shfl_sync(0xffffffffu, warp_reduce_sum(ls), 0);
    float inv_sum = 1.0f / fmaxf(ls, 1e-12f);
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        if (vals[it] >= 0.0f) vals[it] *= inv_sum;
    }
    float tkw[16];
    int32_t tki[16];
    float tsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f; int32_t bi = 0; int best_it = -1;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (it < n_iters && vals[it] > bv) {
                bv = vals[it]; bi = it * 32 + lane; best_it = it;
            }
        }
        float gbv = bv; int32_t gbi = bi;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, gbv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, gbi, o);
            if (ov > gbv || (ov == gbv && oi < gbi)) { gbv = ov; gbi = oi; }
        }
        if (lane == 0) { tkw[k] = gbv; tki[k] = gbi; tsum += gbv; }
        if (bi == gbi && best_it >= 0) vals[best_it] = -1.0f;
    }
    if (lane == 0) {
        float inv_t = 1.0f / fmaxf(tsum, 1e-12f);
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k] = tki[k];
            topk_weights[(size_t)m * top_k + k] = tkw[k] * inv_t;
        }
    }
}

template <int TM>
__global__ void sm70_w8a16_hc_up_mix_2048_multim_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out
) {
    __shared__ float s_lr[TM][256];
    const int tid = threadIdx.x + threadIdx.y * 32;
    for (int idx = tid; idx < TM * 256; idx += 128) {
        s_lr[idx / 256][idx % 256] = __half2float(hc_lr[idx]);
    }
    __syncthreads();
    const int d = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (d >= 2048) return;
    float mixed[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) mixed[m] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = (size_t)s * 2048 + d;
        const int2* w8 = reinterpret_cast<const int2*>(up_w_i8 + row * 256);
        const float sc = __half2float(__ldg(&up_w_sc[row]));
        int2 wi = __ldg(&w8[lane]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = (float)wb[j];
        const int base = lane << 3;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(s_lr[m][base + j], wf[j], acc);
            float a = warp_reduce_sum(acc) * sc;
            if (lane == 0) {
                float g = 1.0f / (1.0f + __expf(-a));
                mixed[m] = fmaf(g, __half2float(hnorm[((size_t)m * 4 + s) * 2048 + d]), mixed[m]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) mixed_out[(size_t)m * 2048 + d] = __float2half(mixed[m] * 0.25f);
    }
}

__global__ void __launch_bounds__(256) sm70_dequant_ct_awq_g32_to_f16_kernel(
    const uint32_t* __restrict__ wp,
    const uint32_t* __restrict__ wz,
    const __half*   __restrict__ ws,
    __half*         __restrict__ out_f16,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.y;
    const int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t k8 = K >> 3;
    if (n >= N || p >= k8) return;
    const int32_t g32 = p >> 2;
    const int32_t n_g32 = K >> 5;
    const float sc = __half2float(__ldg(&ws[(size_t)n * n_g32 + g32]));
    const uint32_t zp_pack = __ldg(&wz[(size_t)(n >> 3) * n_g32 + g32]);
    const float zp = (float)((zp_pack >> ((n & 7) << 2)) & 0xFu);
    const uint32_t w_pack = __ldg(&wp[(size_t)n * k8 + p]);
    __half* dst = out_f16 + (size_t)n * K + ((size_t)p << 3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float q = (float)((w_pack >> (j << 2)) & 0xFu);
        dst[j] = __float2half((q - zp) * sc);
    }
}

__global__ void __launch_bounds__(256) sm70_repack_ct_awq_g32_to_w4a8_g128_kernel(
    const uint32_t* __restrict__ wp,
    const uint32_t* __restrict__ wz,
    const __half*   __restrict__ ws,
    uint32_t*       __restrict__ out_qw,
    __half*         __restrict__ out_sc,
    int32_t e_local, int32_t K, int32_t N
) {
    const int32_t g128 = blockIdx.x;
    const int32_t n    = blockIdx.y * blockDim.x + threadIdx.x;
    const int32_t le   = blockIdx.z;
    if (le >= e_local || n >= N) return;

    const int32_t k8     = K >> 3;
    const int32_t n_g32  = K >> 5;
    const int32_t n_g128 = K >> 7;
    const int32_t n_z    = N >> 3;
    const int32_t n_sh   = (n & 7) << 2;

    const uint32_t* wp_e = wp + (size_t)le * N * k8;
    const uint32_t* wz_e = wz + (size_t)le * n_z * n_g32;
    const __half*   ws_e = ws + (size_t)le * N * n_g32;

    float amax = 0.0f;
    for (int sub = 0; sub < 4; ++sub) {
        const int32_t g32 = (g128 << 2) + sub;
        const float sc = __half2float(__ldg(&ws_e[(size_t)n * n_g32 + g32]));
        const float zp = (float)((__ldg(&wz_e[(size_t)(n >> 3) * n_g32 + g32]) >> n_sh) & 0xFu);
        const uint32_t* src = wp_e + (size_t)n * k8 + ((size_t)g32 << 2);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t w_pack = __ldg(&src[p]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = ((float)((w_pack >> (j << 2)) & 0xFu) - zp) * sc;
                amax = fmaxf(amax, fabsf(fv));
            }
        }
    }
    const float w_sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float inv_sc = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
    const size_t out_row = (size_t)le * N + n;
    out_sc[out_row * n_g128 + g128] = __float2half(w_sc);
    uint32_t* dst = out_qw + out_row * k8 + ((size_t)g128 << 4);

    for (int sub = 0; sub < 4; ++sub) {
        const int32_t g32 = (g128 << 2) + sub;
        const float sc = __half2float(__ldg(&ws_e[(size_t)n * n_g32 + g32]));
        const float zp = (float)((__ldg(&wz_e[(size_t)(n >> 3) * n_g32 + g32]) >> n_sh) & 0xFu);
        const uint32_t* src = wp_e + (size_t)n * k8 + ((size_t)g32 << 2);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t w_pack = __ldg(&src[p]);
            uint32_t packed = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vlo = ((float)((w_pack >> (j << 2)) & 0xFu) - zp) * sc;
                float vhi = ((float)((w_pack >> ((j + 4) << 2)) & 0xFu) - zp) * sc;
                int qlo = __float2int_rn(vlo * inv_sc);
                qlo = qlo > 7 ? 7 : (qlo < -7 ? -7 : qlo);
                int qhi = __float2int_rn(vhi * inv_sc);
                qhi = qhi > 7 ? 7 : (qhi < -7 ? -7 : qhi);
                uint32_t byte_v = (uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4);
                packed |= (byte_v << (j << 3));
            }
            dst[(sub << 2) + p] = packed;
        }
    }
}

__global__ void sm70_hc_mean_strided_kernel(
    const __half* __restrict__ hc_in,
    __half* __restrict__ mean_out,
    int32_t M, int32_t H, int32_t out_stride, int32_t out_offset
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (m >= M || d >= H) return;
    const __half* row = hc_in + (size_t)m * 4 * H + d;
    float s = __half2float(row[0]) + __half2float(row[H]) + __half2float(row[2 * H]) + __half2float(row[3 * H]);
    mean_out[(size_t)m * out_stride + out_offset + d] = __float2half(s * 0.25f);
}

__global__ void sm70_dflash2_dyn_conv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dyn,
    const __half* __restrict__ base,
    __half* __restrict__ out,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || d >= H) return;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const __half* drow = dyn + (size_t)b * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + __half2float(drow[g]);
    float v0 = __half2float(x[(size_t)b * H + d]);
    float acc = k0 * v0;
    if (b > 0) {
        float k1 = __half2float(base[H + d]) + __half2float(drow[groups + g]);
        float v1 = __half2float(x[(size_t)(b - 1) * H + d]);
        acc = fmaf(k1, v1, acc);
    }
    out[(size_t)b * H + d] = __float2half(acc);
}

__global__ void sm70_dflash2_qk_norm_rope_kernel(
    __half* __restrict__ qk,
    const __half* __restrict__ norm_w,
    int32_t B, int32_t NH, int32_t HD, int32_t pos_start, float theta, float eps
) {
    int32_t h = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (b >= B || h >= NH || tid >= HD) return;
    __half* row = qk + ((size_t)b * NH + h) * HD;
    float v = __half2float(row[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = v * v;
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)HD + eps);
    }
    __syncthreads();
    float nv = v * s_red[0] * __half2float(norm_w[tid]);
    s_buf[tid] = nv;
    __syncthreads();
    int32_t half_d = HD >> 1;
    int32_t pair = (tid < half_d) ? tid : (tid - half_d);
    float freq = (float)(pos_start + b) / powf(theta, (float)(2 * pair) / (float)HD);
    float c, s;
    __sincosf(freq, &s, &c);
    float out_v = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    row[tid] = __float2half(out_v);
}

__global__ void sm70_dflash2_attn_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const __half* __restrict__ kn,
    const __half* __restrict__ vn,
    __half* __restrict__ out,
    int32_t B, int32_t C, int32_t lo, int32_t pos_start, int32_t win,
    int32_t NH, int32_t NKV, int32_t HD
) {
    int32_t h = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (b >= B || h >= NH || tid >= HD) return;
    int32_t kvh = h / (NH / NKV);
    float qv = __half2float(q[((size_t)b * NH + h) * HD + tid]) * rsqrtf((float)HD);
    int32_t q_pos = pos_start + b;
    int32_t total_k = C + B;
    __shared__ float s_red[4];
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc = 0.0f;
    for (int32_t ki = 0; ki < total_k; ++ki) {
        int32_t k_pos = (ki < C) ? (lo + ki) : (pos_start + (ki - C));
        int32_t diff = q_pos - k_pos;
        if (diff < 0) diff = -diff;
        if (diff >= win) continue;
        const __half* kptr = (ki < C)
            ? (kc + ((size_t)(lo + ki) * NKV + kvh) * HD)
            : (kn + ((size_t)(ki - C) * NKV + kvh) * HD);
        const __half* vptr = (ki < C)
            ? (vc + ((size_t)(lo + ki) * NKV + kvh) * HD)
            : (vn + ((size_t)(ki - C) * NKV + kvh) * HD);
        float prod = qv * __half2float(kptr[tid]);
        prod = warp_reduce_sum(prod);
        if ((tid & 31) == 0) s_red[tid >> 5] = prod;
        __syncthreads();
        float score = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();
        float new_m = fmaxf(m_val, score);
        float alpha = __expf(m_val - new_m);
        float p = __expf(score - new_m);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * __half2float(vptr[tid]);
        m_val = new_m;
    }
    out[((size_t)b * NH + h) * HD + tid] = __float2half((l_val > 0.0f) ? (acc / l_val) : 0.0f);
}

__global__ void sm70_dflash2_topk16_kernel(
    const __half* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    int32_t B, int32_t V_shard, int32_t vocab_offset
) {
    int32_t b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    const __half* row = logits + (size_t)b * V_shard;
    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ int32_t s_picked[16];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int32_t bi = -1;
        for (int32_t i = tid; i < V_shard; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            float v = __half2float(row[i]);
            if (v > bv) { bv = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[wid] = bv; s_bi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fbv = s_bv[0]; int32_t fbi = s_bi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) { fbv = s_bv[w]; fbi = s_bi[w]; }
            }
            s_picked[k] = fbi;
            top_vals[(size_t)b * 16 + k] = fbv;
            top_ids[(size_t)b * 16 + k] = vocab_offset + fbi;
        }
        __syncthreads();
    }
}

__global__ void sm70_add_inplace_f16_kernel(__half* __restrict__ dst, const __half* __restrict__ src, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__half2float(dst[i]) + __half2float(src[i]));
}

__global__ void sm70_gather_embed_f16_kernel(
    const __half* __restrict__ table, const int32_t* __restrict__ ids, __half* __restrict__ out, int32_t B, int32_t H
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || d >= H) return;
    int32_t tok = ids[b];
    out[(size_t)b * H + d] = table[(size_t)tok * H + d];
}

extern "C" {
v100_status_t v100_sm70_qwen4_router_topk_f16(
    const void* router_logits, int32_t* topk_ids, float* topk_weights, int32_t M, int32_t num_experts, int32_t top_k, void* st
) {
    if (top_k <= 0 || top_k > 16 || num_experts > 512) return V100_ERR_CUDA;
    sm70_qwen4_router_topk_kernel<<<M, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)router_logits, topk_ids, topk_weights, M, num_experts, top_k);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_hc_up_mix_2048_multim_f16(
    const void* hnorm, const void* hc_lr, const void* up_i8, const void* up_sc, void* mixed_out, int32_t M, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4);
    dim3 g(2048 / 4, 1);
    switch (M) {
        case 1: sm70_w8a16_hc_up_mix_2048_multim_kernel<1><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 2: sm70_w8a16_hc_up_mix_2048_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 3: sm70_w8a16_hc_up_mix_2048_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 4: sm70_w8a16_hc_up_mix_2048_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 5: sm70_w8a16_hc_up_mix_2048_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 6: sm70_w8a16_hc_up_mix_2048_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 7: sm70_w8a16_hc_up_mix_2048_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 8: sm70_w8a16_hc_up_mix_2048_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_dequant_ct_awq_g32_to_f16(
    const uint32_t* wp, const uint32_t* wz, const void* ws, void* out_f16, int32_t N, int32_t K, void* st
) {
    dim3 g(((K >> 3) + 255) / 256, N);
    sm70_dequant_ct_awq_g32_to_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        wp, wz, (const __half*)ws, (__half*)out_f16, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_repack_ct_awq_g32_to_w4a8_g128(
    const uint32_t* wp, const uint32_t* wz, const void* ws,
    uint32_t* out_qw, void* out_sc, int32_t e_local, int32_t K, int32_t N, void* st
) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8) sm70_ensure_w4a8_ws(s_w4a8_ws[dev], 512, 10, 2560, 512);
    dim3 grid(K >> 7, (N + 255) / 256, e_local);
    sm70_repack_ct_awq_g32_to_w4a8_g128_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        wp, wz, (const __half*)ws, out_qw, (__half*)out_sc, e_local, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_hc_mean_strided_f16(
    const void* hc_in, void* mean_out, int32_t M, int32_t H, int32_t out_stride, int32_t out_offset, void* st
) {
    dim3 g((H + 255) / 256, M);
    sm70_hc_mean_strided_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hc_in, (__half*)mean_out, M, H, out_stride, out_offset);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_dflash2_dyn_conv_f16(
    const void* x, const void* dyn, const void* base, void* out,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    dim3 g((H + 255) / 256, B);
    sm70_dflash2_dyn_conv_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)dyn, (const __half*)base, (__half*)out, B, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


__global__ void sm70_dflash2_qk_norm_rope_dpos_kernel(
    __half* __restrict__ qk,
    const __half* __restrict__ norm_w,
    int32_t B, int32_t NH, int32_t HD, const int32_t* __restrict__ d_meta, float theta, float eps
) {
    int32_t pos_start = d_meta[0];
    int32_t h = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (b >= B || h >= NH || tid >= HD) return;
    __half* row = qk + ((size_t)b * NH + h) * HD;
    float v = __half2float(row[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = v * v;
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)HD + eps);
    }
    __syncthreads();
    float nv = v * s_red[0] * __half2float(norm_w[tid]);
    s_buf[tid] = nv;
    __syncthreads();
    int32_t half_d = HD >> 1;
    int32_t pair = (tid < half_d) ? tid : (tid - half_d);
    float freq = (float)(pos_start + b) / powf(theta, (float)(2 * pair) / (float)HD);
    float c, s;
    __sincosf(freq, &s, &c);
    float out_v = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    row[tid] = __float2half(out_v);
}

__global__ void sm70_dflash2_attn_dpos_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const __half* __restrict__ kn,
    const __half* __restrict__ vn,
    __half* __restrict__ out,
    int32_t B, const int32_t* __restrict__ d_meta, int32_t win,
    int32_t NH, int32_t NKV, int32_t HD
) {
    int32_t pos_start = d_meta[0];
    int32_t C = d_meta[1];
    int32_t lo = d_meta[2];
    int32_t h = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (b >= B || h >= NH || tid >= HD) return;
    int32_t kvh = h * NKV / NH;
    float qv = __half2float(q[((size_t)b * NH + h) * HD + tid]);
    float scale = rsqrtf((float)HD);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    __shared__ float s_red[4];
    int32_t q_pos = pos_start + b;
    int32_t total = C + B;
    for (int32_t t = 0; t < total; ++t) {
        const __half* kp;
        const __half* vp;
        if (t < C) {
            int32_t k_pos = lo + t;
            if (q_pos - k_pos >= win) continue;
            kp = kc + ((size_t)k_pos * NKV + kvh) * HD;
            vp = vc + ((size_t)k_pos * NKV + kvh) * HD;
        } else {
            int32_t nb = t - C;
            kp = kn + ((size_t)nb * NKV + kvh) * HD;
            vp = vn + ((size_t)nb * NKV + kvh) * HD;
        }
        float dot = qv * __half2float(kp[tid]);
        dot = warp_reduce_sum(dot);
        if ((tid & 31) == 0) s_red[tid >> 5] = dot;
        __syncthreads();
        float s = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * scale;
        __syncthreads();
        float new_m = fmaxf(m_max, s);
        float alpha = __expf(m_max - new_m);
        float p = __expf(s - new_m);
        o_acc = o_acc * alpha + p * __half2float(vp[tid]);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }
    out[((size_t)b * NH + h) * HD + tid] = __float2half(o_acc / fmaxf(l_sum, 1e-12f));
}

v100_status_t v100_sm70_dflash2_qk_norm_rope_f16(
    void* qk, const void* norm_w, int32_t B, int32_t NH, int32_t HD, int32_t pos_start, float theta, float eps, void* st
) {
    dim3 g(NH, B);
    sm70_dflash2_qk_norm_rope_kernel<<<g, HD, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)qk, (const __half*)norm_w, B, NH, HD, pos_start, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_dflash2_attn_f16(
    const void* q, const void* kc, const void* vc, const void* kn, const void* vn, void* out,
    int32_t B, int32_t C, int32_t lo, int32_t pos_start, int32_t win, int32_t NH, int32_t NKV, int32_t HD, void* st
) {
    dim3 g(NH, B);
    sm70_dflash2_attn_kernel<<<g, HD, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)kc, (const __half*)vc, (const __half*)kn, (const __half*)vn, (__half*)out,
        B, C, lo, pos_start, win, NH, NKV, HD);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_dflash2_qk_norm_rope_dpos_f16(
    void* qk, const void* norm_w, int32_t B, int32_t NH, int32_t HD, const int32_t* d_meta, float theta, float eps, void* st
) {
    dim3 g(NH, B);
    sm70_dflash2_qk_norm_rope_dpos_kernel<<<g, HD, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)qk, (const __half*)norm_w, B, NH, HD, d_meta, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_dflash2_attn_dpos_f16(
    const void* q, const void* kc, const void* vc, const void* kn, const void* vn, void* out,
    int32_t B, const int32_t* d_meta, int32_t win, int32_t NH, int32_t NKV, int32_t HD, void* st
) {
    dim3 g(NH, B);
    sm70_dflash2_attn_dpos_kernel<<<g, HD, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)kc, (const __half*)vc, (const __half*)kn, (const __half*)vn, (__half*)out,
        B, d_meta, win, NH, NKV, HD);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_dflash2_topk16_f16(
    const void* logits, float* top_vals, int32_t* top_ids, int32_t B, int32_t V_shard, int32_t vocab_offset, void* st
) {
    sm70_dflash2_topk16_kernel<<<B, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits, top_vals, top_ids, B, V_shard, vocab_offset);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_add_inplace_f16(void* dst, const void* src, int32_t n, void* st) {
    sm70_add_inplace_f16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)dst, (const __half*)src, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gather_embed_f16(
    const void* table, const int32_t* ids, void* out, int32_t B, int32_t H, void* st
) {
    dim3 g((H + 255) / 256, B);
    sm70_gather_embed_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)table, ids, (__half*)out, B, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_dflash2_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t B, int32_t H, float eps
) {
    int32_t b = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (b >= B) return;
    const float* xrow = x + (size_t)b * H;
    __half* yrow = y + (size_t)b * H;
    float ss = 0.0f;
    for (int32_t i = tid; i < H; i += 256) { float v = xrow[i]; ss = fmaf(v, v, ss); }
    __shared__ float sb[8];
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sb[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (int k = 0; k < 8; ++k) t += sb[k];
        sb[0] = rsqrtf(t / (float)H + eps);
    }
    __syncthreads();
    float inv = sb[0];
    for (int32_t i = tid; i < H; i += 256) {
        float v = xrow[i] * inv * __half2float(w[i]);
        v = fminf(fmaxf(v, -65000.0f), 65000.0f);
        yrow[i] = __float2half(v);
    }
}

__global__ void sm70_dflash2_add_f16_to_f32_kernel(float* __restrict__ dst, const __half* __restrict__ src, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __half2float(src[i]);
        if (isfinite(v)) dst[i] += v;
    }
}

__global__ void sm70_dflash2_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" {
v100_status_t v100_sm70_dflash2_rmsnorm_f32_to_f16(
    const float* x, const void* w, void* y, int32_t B, int32_t H, float eps, void* st
) {
    sm70_dflash2_rmsnorm_f32_to_f16_kernel<<<B, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x, (const __half*)w, (__half*)y, B, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_dflash2_add_f16_to_f32(float* dst, const void* src, int32_t n, void* st) {
    sm70_dflash2_add_f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        dst, (const __half*)src, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_dflash2_f16_to_f32(const void* src, float* dst, int32_t n, void* st) {
    sm70_dflash2_f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)src, dst, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_p2p128_hc_inject_2048_smallm_graph_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* const* __restrict__ peer_done_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t M, int32_t bank, int32_t rank, int32_t world_size
) {
    __shared__ uint32_t s_seq;
    __shared__ float s_iw[32];
    int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t seq = *d_ar_seq;
        s_seq = seq;
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + bank)), "r"(seq) : "memory");
#else
        __threadfence_system(); { uint32_t _fl = sm60_ld_cv_u32((const uint32_t*)peer_srcs[rank]); if (_fl == 0xDEADBEEFu) s_seq = _fl; } sm60_st_wt_u32(local_flags + bank, seq); __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pf) : "memory"); } while (v < seq);
#else
        do { v = sm60_ld_cv_u32(pf); } while (v < seq); __threadfence_system();
#endif
        }
    }
    if (tid < M * 4) {
        float rw = __half2float(inject_raw[tid]) * 0.25f;
        s_iw[tid] = 2.0f / (1.0f + expf(-rw));
    }
    __syncthreads();
    for (int m = 0; m < M; ++m) {
        int32_t idx = m * 256 + tid;
        #ifdef LUCY_TARGET_SM60
        uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx);
#else
        uint4 acc_u = reinterpret_cast<const uint4*>(peer_srcs[0])[idx];
#endif
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        for (int p = 1; p < world_size; ++p) {
            #ifdef LUCY_TARGET_SM60
            uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
#else
            uint4 pv = reinterpret_cast<const uint4*>(peer_srcs[p])[idx];
#endif
            const __half2* ph = reinterpret_cast<const __half2*>(&pv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float iw = s_iw[m * 4 + s];
            uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2048) + tid;
            uint4 hv = *h_ptr;
            __half2* hh = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 bf = __half22float2(acc[i]);
                float2 hf = __half22float2(hh[i]);
                hh[i] = __floats2half2_rn(fmaf(bf.x, iw, hf.x), fmaf(bf.y, iw, hf.y));
            }
            *h_ptr = hv;
        }
    }
    __syncthreads();
    if (tid == 0) {
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + 2 + bank)), "r"(s_seq) : "memory");
#else
        __threadfence_system(); sm60_st_wt_u32(local_flags + 2 + bank, s_seq); __threadfence_system();
#endif
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pdf = peer_done_flags[p] + bank;
            uint32_t v;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pdf) : "memory"); } while (v < s_seq);
#else
        do { v = sm60_ld_cv_u32(pdf); } while (v < s_seq); __threadfence_system();
#endif
        }
        *d_ar_seq = s_seq + 1;
    }
}

#if defined(LUCY_TARGET_SM60) || defined(LUCY_PCIE_DDIO)
__global__ void sm60_hc_inject_2048_smallm_pure_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t world_size
) {
    __shared__ float s_iw[128];
    const int tid = threadIdx.x;
    if (tid < M * 4) {
        float rw = __half2float(inject_raw[tid]) * 0.25f;
        s_iw[tid] = 2.0f / (1.0f + expf(-rw));
    }
    __syncthreads();
    for (int m = 0; m < M; ++m) {
        int32_t idx = m * 256 + tid;
        uint4 acc_u = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx);
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        for (int p = 1; p < world_size; ++p) {
            uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
            const __half2* ph = reinterpret_cast<const __half2*>(&pv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float iw = s_iw[m * 4 + s];
            uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2048) + tid;
            uint4 hv = *h_ptr;
            __half2* hh = reinterpret_cast<__half2*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 bf = __half22float2(acc[i]);
                float2 hf = __half22float2(hh[i]);
                hh[i] = __floats2half2_rn(fmaf(bf.x, iw, hf.x), fmaf(bf.y, iw, hf.y));
            }
            *h_ptr = hv;
        }
    }
}
#endif

extern "C" {
v100_status_t v100_sm70_p2p128_hc_inject_2048_smallm_graph(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t M, int32_t bank, int32_t rank, int32_t world_size, void* st
) {
    const __half* const* srcs = reinterpret_cast<const __half* const*>(bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
#if defined(LUCY_TARGET_SM60) || defined(LUCY_PCIE_DDIO)
    (void)peer_done_flags; (void)d_ar_seq;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    CUdeviceptr pf[4] = {0};
    sm60_lookup_peer_ptrs(peer_flags, world_size, pf);
    int ob = bank ^ 1;
    cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
    for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(16 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
    }
    cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
    cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
    sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
        (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
    cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
    for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(20 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
    }
#else
    sm70_p2p128_hc_inject_2048_smallm_graph_kernel<<<1, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)hyper_io, (const __half*)inject_raw, srcs, local_flags, peer_flags, peer_done_flags, d_ar_seq, M, bank, rank, world_size);
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
#include "w4a8_dense_v15.cuh"
#include "v15_fusion.cuh"

__global__ void sm70_dflash2_dyn_conv_f32_to_f16_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ dyn,
    const __half* __restrict__ base,
    __half* __restrict__ out,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || d >= H) return;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const float* drow = dyn + (size_t)b * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + drow[g];
    float v0 = __half2float(x[(size_t)b * H + d]);
    float acc = k0 * v0;
    if (b > 0) {
        float k1 = __half2float(base[H + d]) + drow[groups + g];
        float v1 = __half2float(x[(size_t)(b - 1) * H + d]);
        acc = fmaf(k1, v1, acc);
    }
    out[(size_t)b * H + d] = __float2half(acc);
}

__global__ void sm70_dflash2_dyn_conv_f32_add_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const __half* __restrict__ base,
    float* __restrict__ residual_io,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || d >= H) return;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const float* drow = dyn + (size_t)b * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + drow[g];
    float acc = k0 * x[(size_t)b * H + d];
    if (b > 0) {
        float k1 = __half2float(base[H + d]) + drow[groups + g];
        acc = fmaf(k1, x[(size_t)(b - 1) * H + d], acc);
    }
    if (isfinite(acc)) residual_io[(size_t)b * H + d] += acc;
}

__global__ void sm70_dflash2_swiglu_f16_kernel(
    const __half* __restrict__ gate, const __half* __restrict__ up, __half* __restrict__ out, int32_t n
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        float s = g / (1.0f + __expf(-g));
        out[i] = __float2half(s * u);
    }
}

__global__ void sm70_dflash2_topk16_stage1_kernel(
    const __half* __restrict__ logits, int32_t V, const int32_t* __restrict__ vocab_map,
    float* __restrict__ part_v, int32_t* __restrict__ part_i, int32_t n_parts
) {
    int32_t part = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t tid = threadIdx.x;
    int32_t lane = tid & 31, wid = tid >> 5;
    int32_t chunk = (V + n_parts - 1) / n_parts;
    int32_t start = part * chunk;
    int32_t end = start + chunk; if (end > V) end = V;
    const __half* row = logits + (size_t)b * V;
    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ int32_t s_picked[16];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int32_t bi = -1;
        for (int32_t i = start + tid; i < end; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) { if (s_picked[p] == i) { skip = true; break; } }
            if (skip) continue;
            float v = __half2float(row[i]);
            if (v > bv) { bv = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[wid] = bv; s_bi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fbv = s_bv[0]; int32_t fbi = s_bi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) { fbv = s_bv[w]; fbi = s_bi[w]; }
            }
            s_picked[k] = fbi;
            size_t out_idx = ((size_t)b * n_parts + part) * 16 + k;
            part_v[out_idx] = fbv;
            part_i[out_idx] = (fbi >= 0) ? (vocab_map ? vocab_map[fbi] : fbi) : -1;
        }
        __syncthreads();
    }
}

__global__ void sm70_dflash2_topk16_stage2_kernel(
    const float* __restrict__ part_v, const int32_t* __restrict__ part_i,
    float* __restrict__ top_v, int32_t* __restrict__ top_i, int32_t n_parts
) {
    int32_t b = blockIdx.x;
    int32_t tid = threadIdx.x;
    int32_t total = n_parts * 16;
    const float* pv = part_v + (size_t)b * total;
    const int32_t* pi = part_i + (size_t)b * total;
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    if (tid < total) { s_v[tid] = pv[tid]; s_i[tid] = pi[tid]; }
    else { s_v[tid] = -1e30f; s_i[tid] = -1; }
    __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            float bv = -1e30f; int32_t bidx = 0;
            for (int j = 0; j < total; ++j) {
                if (s_v[j] > bv) { bv = s_v[j]; bidx = j; }
            }
            top_v[(size_t)b * 16 + k] = bv;
            top_i[(size_t)b * 16 + k] = s_i[bidx];
            s_v[bidx] = -1e30f;
        }
    }
}

extern "C" {
v100_status_t v100_sm70_dflash2_dyn_conv_f32_to_f16(
    const void* x, const float* dyn, const void* base, void* out,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    dim3 g((H + 255) / 256, B);
    sm70_dflash2_dyn_conv_f32_to_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, dyn, (const __half*)base, (__half*)out, B, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_dflash2_dyn_conv_f32_add_f32(
    const float* x, const float* dyn, const void* base, float* residual_io,
    int32_t B, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    dim3 g((H + 255) / 256, B);
    sm70_dflash2_dyn_conv_f32_add_f32_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x, dyn, (const __half*)base, residual_io, B, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_dflash2_swiglu_f16(
    const void* gate, const void* up, void* out, int32_t n, void* st
) {
    sm70_dflash2_swiglu_f16_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gate, (const __half*)up, (__half*)out, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_dflash2_topk16_mapped_f16(
    const void* logits, int32_t V, const int32_t* vocab_map,
    float* part_v, int32_t* part_i, float* top_v, int32_t* top_i, int32_t B, void* st
) {
    const int32_t n_parts = 16;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    sm70_dflash2_topk16_stage1_kernel<<<dim3(n_parts, B), 256, 0, cst>>>(
        (const __half*)logits, V, vocab_map, part_v, part_i, n_parts);
    sm70_dflash2_topk16_stage2_kernel<<<B, 256, 0, cst>>>(part_v, part_i, top_v, top_i, n_parts);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

