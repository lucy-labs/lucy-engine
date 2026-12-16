#pragma once
#include <stdint.h>

#define V100_KV_PAGE_SIZE 64
#define V100_KV_PAGE_SHIFT 6
#define V100_KV_PAGE_MASK 63

static __device__ __forceinline__ float q8_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    return v;
}

static __device__ __forceinline__ float q8_block_reduce_max_256(float v, float* sh_red, int d) {
    int lane = d & 31, wid = d >> 5;
    v = q8_warp_reduce_max(v);
    if (lane == 0) sh_red[wid] = v;
    __syncthreads();
    if (d == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, sh_red[i]);
        sh_red[0] = m;
    }
    __syncthreads();
    return sh_red[0];
}

static __device__ __forceinline__ int8_t q8_quantize_val(float x, float inv_scale) {
    int q = __float2int_rn(x * inv_scale);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__global__ void sm70_qwen35_gqa_prep_kv_prefill_paged_q8_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    int8_t* __restrict__ k_pool_i8,
    int8_t* __restrict__ v_pool_i8,
    __half* __restrict__ k_scale_f16,
    __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    int32_t slot, int32_t max_pages_per_slot,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    int32_t blk = blockIdx.x;
    int32_t t = blockIdx.y;
    int32_t d = threadIdx.x;
    if (t >= S || d >= head_dim) return;
    int32_t pos = pos_offset + t;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;

    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + ((size_t)t * num_q_heads + h) * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[((size_t)t * num_q_heads + h) * head_dim + d] = qp[head_dim + d];
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float qn = qv * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        sh_x[d] = qn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            qn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        q_out[((size_t)t * num_q_heads + h) * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kvh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float kn = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        sh_x[d] = kn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        int32_t phys_page = __ldg(page_table + (size_t)slot * max_pages_per_slot + (pos >> V100_KV_PAGE_SHIFT));
        size_t tok_slot = (size_t)phys_page * V100_KV_PAGE_SIZE + (pos & V100_KV_PAGE_MASK);
        size_t sc_off = tok_slot * num_kv_heads + kvh;
        size_t vec_off = sc_off * head_dim + d;

        float k_absmax = q8_block_reduce_max_256(fabsf(kn), sh_red, d);
        __half ks_h = __float2half((k_absmax > 1e-8f) ? (k_absmax / 127.0f) : 1.0f);
        float ks_f = __half2float(ks_h);
        float k_inv = (k_absmax > 1e-8f && ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
        k_pool_i8[vec_off] = q8_quantize_val(kn, k_inv);
        if (d == 0) k_scale_f16[sc_off] = ks_h;

        float vv = __half2float(v_proj_out[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
        float v_absmax = q8_block_reduce_max_256(fabsf(vv), sh_red, d);
        __half vs_h = __float2half((v_absmax > 1e-8f) ? (v_absmax / 127.0f) : 1.0f);
        float vs_f = __half2float(vs_h);
        float v_inv = (v_absmax > 1e-8f && vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;
        v_pool_i8[vec_off] = q8_quantize_val(vv, v_inv);
        if (d == 0) v_scale_f16[sc_off] = vs_h;
    }
}

__global__ void sm70_qwen35_gqa_prefill_causal_gated_paged_q8_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const int8_t* __restrict__ k_pool_i8,
    const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16,
    const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    int32_t slot, int32_t max_pages_per_slot,
    __half* __restrict__ attn_out,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale
) {
    constexpr int BQ = 8;
    constexpr int BKV = 16;
    const int32_t qh = blockIdx.x;
    const int32_t q_base = blockIdx.y * BQ;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || q_base >= S) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t q_idx = q_base + wid;
    const int32_t q_valid = (q_idx < S);
    const int32_t q_abs_pos = pos_offset + q_idx;
    const int32_t max_kv = pos_offset + min(S, q_base + BQ);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q_reg[i] = 0.0f; acc[i] = 0.0f; }
    if (q_valid) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)q_idx * num_q_heads + qh) * 256 + lane * 8));
        const __half2* hq = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(hq[i]);
            q_reg[i*2+0] = f.x * scale;
            q_reg[i*2+1] = f.y * scale;
        }
    }

    __shared__ int8_t sh_K[BKV][256];
    __shared__ int8_t sh_V[BKV][256];
    __shared__ float sh_KS[BKV];
    __shared__ float sh_VS[BKV];
    float m_i = -1e30f, l_i = 0.0f;

    for (int32_t kv_base = 0; kv_base < max_kv; kv_base += BKV) {
        int32_t kr = tid >> 4;
        int32_t kc16 = (tid & 15) << 4;
        int32_t abs_t = kv_base + kr;
        uint4 kv = make_uint4(0, 0, 0, 0);
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (abs_t < max_kv) {
            int32_t phys_page = __ldg(pt_row + (abs_t >> V100_KV_PAGE_SHIFT));
            size_t tok_slot = (size_t)phys_page * V100_KV_PAGE_SIZE + (abs_t & V100_KV_PAGE_MASK);
            size_t sc_off = tok_slot * num_kv_heads + kvh;
            size_t vec_off = sc_off * 256 + kc16;
            kv = __ldg(reinterpret_cast<const uint4*>(k_pool_i8 + vec_off));
            vv = __ldg(reinterpret_cast<const uint4*>(v_pool_i8 + vec_off));
            if ((tid & 15) == 0) {
                sh_KS[kr] = __half2float(__ldg(k_scale_f16 + sc_off));
                sh_VS[kr] = __half2float(__ldg(v_scale_f16 + sc_off));
            }
        } else if ((tid & 15) == 0) {
            sh_KS[kr] = 0.0f;
            sh_VS[kr] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&sh_K[kr][kc16]) = kv;
        *reinterpret_cast<uint4*>(&sh_V[kr][kc16]) = vv;
        __syncthreads();

        if (q_valid) {
            int32_t limit = min(BKV, q_abs_pos + 1 - kv_base);
            for (int32_t j = 0; j < limit; ++j) {
                const int2 k2 = *reinterpret_cast<const int2*>(&sh_K[j][lane * 8]);
                const int8_t* kb = reinterpret_cast<const int8_t*>(&k2);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(q_reg[i], (float)kb[i], dot);
                }
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                dot *= sh_KS[j];
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                float ps = p * sh_VS[j];
                const int2 v2 = *reinterpret_cast<const int2*>(&sh_V[j][lane * 8]);
                const int8_t* vb = reinterpret_cast<const int8_t*>(&v2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(acc[i], alpha, ps * (float)vb[i]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
        const size_t out_off = ((size_t)q_idx * num_q_heads + qh) * 256 + lane * 8;
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_in + out_off));
        const __half2* hg = reinterpret_cast<const __half2*>(&gv);
        __half2 hout[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __half22float2(hg[i]);
            float s0 = 1.0f / (1.0f + expf(-fg.x));
            float s1 = 1.0f / (1.0f + expf(-fg.y));
            hout[i] = __floats2half2_rn(acc[i*2+0] * inv_l * s0, acc[i*2+1] * inv_l * s1);
        }
        *reinterpret_cast<uint4*>(attn_out + out_off) = *reinterpret_cast<const uint4*>(hout);
    }
}

__global__ void sm70_qwen35_gqa_prep_kv_slots_paged_q8_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    int8_t* __restrict__ k_pool_i8,
    int8_t* __restrict__ v_pool_i8,
    __half* __restrict__ k_scale_f16,
    __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ pos_arr,
    int32_t B, int32_t max_pages_per_slot,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    int32_t blk = blockIdx.x;
    int32_t b = blockIdx.y;
    int32_t d = threadIdx.x;
    if (b >= B || d >= head_dim) return;
    int32_t slot = slots[b];
    int32_t pos = pos_arr[b];
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;

    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + ((size_t)b * num_q_heads + h) * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[((size_t)b * num_q_heads + h) * head_dim + d] = qp[head_dim + d];
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float qn = qv * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        sh_x[d] = qn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            qn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        q_out[((size_t)b * num_q_heads + h) * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kvh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[((size_t)b * num_kv_heads + kvh) * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float kn = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        sh_x[d] = kn;
        __syncthreads();
        if (d < rotary_dim) {
            int half_r = rotary_dim >> 1;
            int idx_f = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float c = cosf(ang), s = sinf(ang);
            kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
        }
        int32_t phys_page = __ldg(page_table + (size_t)slot * max_pages_per_slot + (pos >> V100_KV_PAGE_SHIFT));
        size_t tok_slot = (size_t)phys_page * V100_KV_PAGE_SIZE + (pos & V100_KV_PAGE_MASK);
        size_t sc_off = tok_slot * num_kv_heads + kvh;
        size_t vec_off = sc_off * head_dim + d;

        float k_absmax = q8_block_reduce_max_256(fabsf(kn), sh_red, d);
        __half ks_h = __float2half((k_absmax > 1e-8f) ? (k_absmax / 127.0f) : 1.0f);
        float ks_f = __half2float(ks_h);
        float k_inv = (k_absmax > 1e-8f && ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
        k_pool_i8[vec_off] = q8_quantize_val(kn, k_inv);
        if (d == 0) k_scale_f16[sc_off] = ks_h;

        float vv = __half2float(v_proj_out[((size_t)b * num_kv_heads + kvh) * head_dim + d]);
        float v_absmax = q8_block_reduce_max_256(fabsf(vv), sh_red, d);
        __half vs_h = __float2half((v_absmax > 1e-8f) ? (v_absmax / 127.0f) : 1.0f);
        float vs_f = __half2float(vs_h);
        float v_inv = (v_absmax > 1e-8f && vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;
        v_pool_i8[vec_off] = q8_quantize_val(vv, v_inv);
        if (d == 0) v_scale_f16[sc_off] = vs_h;
    }
}

__global__ void sm70_qwen35_gqa_decode_gated_slots_paged_q8_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const int8_t* __restrict__ k_pool_i8,
    const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16,
    const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ pos_arr,
    __half* __restrict__ attn_out,
    int32_t B, int32_t max_pages_per_slot,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || b >= B) return;
    const int32_t slot = slots[b];
    const int32_t seq_len = pos_arr[b] + 1;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    float q_reg[8], acc[8];
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)b * num_q_heads + qh) * 256 + lane * 8));
    const __half2* hq = reinterpret_cast<const __half2*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hq[i]);
        q_reg[i*2+0] = f.x * scale;
        q_reg[i*2+1] = f.y * scale;
        acc[i*2+0] = 0.0f;
        acc[i*2+1] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    for (int32_t t = wid; t < seq_len; t += 8) {
        int32_t phys_page = __ldg(pt_row + (t >> V100_KV_PAGE_SHIFT));
        size_t tok_slot = (size_t)phys_page * V100_KV_PAGE_SIZE + (t & V100_KV_PAGE_MASK);
        size_t sc_off = tok_slot * num_kv_heads + kvh;
        size_t vec_off = sc_off * 256 + lane * 8;

        const int2 k2 = __ldg(reinterpret_cast<const int2*>(k_pool_i8 + vec_off));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&k2);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], (float)kb[i], dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        dot *= __half2float(__ldg(k_scale_f16 + sc_off));

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        float ps = p * __half2float(__ldg(v_scale_f16 + sc_off));

        const int2 v2 = __ldg(reinterpret_cast<const int2*>(v_pool_i8 + vec_off));
        const int8_t* vb = reinterpret_cast<const int8_t*>(&v2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, ps * (float)vb[i]);
        }
        m_i = m_new;
    }

    __shared__ float sh_m[8], sh_l[8], sh_o[8][256];
    if (lane == 0) { sh_m[wid] = m_i; sh_l[wid] = l_i; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_o[wid][lane * 8 + i] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sh_m[w]);
        float gl = 0.0f;
        float go[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ew = (sh_l[w] > 0.0f) ? expf(sh_m[w] - gm) : 0.0f;
            gl += sh_l[w] * ew;
            #pragma unroll
            for (int i = 0; i < 8; ++i) go[i] = fmaf(sh_o[w][lane * 8 + i], ew, go[i]);
        }
        float inv_l = 1.0f / fmaxf(gl, 1e-20f);
        const size_t out_off = ((size_t)b * num_q_heads + qh) * 256 + lane * 8;
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_in + out_off));
        const __half2* hg = reinterpret_cast<const __half2*>(&gv);
        __half2 hout[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __half22float2(hg[i]);
            float s0 = 1.0f / (1.0f + expf(-fg.x));
            float s1 = 1.0f / (1.0f + expf(-fg.y));
            hout[i] = __floats2half2_rn(go[i*2+0] * inv_l * s0, go[i*2+1] * inv_l * s1);
        }
        *reinterpret_cast<uint4*>(attn_out + out_off) = *reinterpret_cast<const uint4*>(hout);
    }
}

static __device__ __forceinline__ int2 kv_ldg_cs_int2(const int2* ptr) {
    int2 out;
    asm volatile("ld.global.cs.nc.v2.s32 {%0, %1}, [%2];" : "=r"(out.x), "=r"(out.y) : "l"(ptr));
    return out;
}

__global__ void __launch_bounds__(256)
sm70_qwen35_gqa_decode_splitk_stage1_paged_q8_kernel(
    const __half* __restrict__ q_in,
    const int8_t* __restrict__ k_pool_i8,
    const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16,
    const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int32_t B, int32_t max_pages_per_slot,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t num_splits, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t sp = blockIdx.z;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || b >= B || sp >= num_splits) return;

    const int32_t slot = slots[b];
    const int32_t seq_len = pos_arr[b] + 1;
    const int32_t meta_idx = (b * num_q_heads + qh) * num_splits + sp;
    const int32_t chunk = (seq_len + num_splits - 1) / num_splits;
    const int32_t t_start = sp * chunk;
    const int32_t t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

    if (t_start >= t_end) {
        if (tid == 0) {
            part_m[meta_idx] = -1e30f;
            part_l[meta_idx] = 0.0f;
        }
        return;
    }

    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    float q_reg[8], acc[8];
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)b * num_q_heads + qh) * 256 + lane * 8));
    const __half2* hq = reinterpret_cast<const __half2*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hq[i]);
        q_reg[i * 2 + 0] = f.x * scale;
        q_reg[i * 2 + 1] = f.y * scale;
        acc[i * 2 + 0] = 0.0f;
        acc[i * 2 + 1] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    for (int32_t t = t_start + wid; t < t_end; t += 8) {
        int32_t phys_page = __ldg(pt_row + (t >> V100_KV_PAGE_SHIFT));
        size_t tok_slot = (size_t)phys_page * V100_KV_PAGE_SIZE + (t & V100_KV_PAGE_MASK);
        size_t sc_off = tok_slot * num_kv_heads + kvh;
        size_t vec_off = sc_off * 256 + lane * 8;

        const int2 k2 = kv_ldg_cs_int2(reinterpret_cast<const int2*>(k_pool_i8 + vec_off));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&k2);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], (float)kb[i], dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        dot *= __half2float(__ldg(k_scale_f16 + sc_off));

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        float ps = p * __half2float(__ldg(v_scale_f16 + sc_off));

        const int2 v2 = kv_ldg_cs_int2(reinterpret_cast<const int2*>(v_pool_i8 + vec_off));
        const int8_t* vb = reinterpret_cast<const int8_t*>(&v2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, ps * (float)vb[i]);
        }
        m_i = m_new;
    }

    __shared__ float sh_m[8], sh_l[8], sh_o[8][256];
    if (lane == 0) { sh_m[wid] = m_i; sh_l[wid] = l_i; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_o[wid][lane * 8 + i] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sh_m[w]);
        float gl = 0.0f;
        float go[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ew = (sh_l[w] > 0.0f) ? expf(sh_m[w] - gm) : 0.0f;
            gl += sh_l[w] * ew;
            #pragma unroll
            for (int i = 0; i < 8; ++i) go[i] = fmaf(sh_o[w][lane * 8 + i], ew, go[i]);
        }
        if (lane == 0) {
            part_m[meta_idx] = gm;
            part_l[meta_idx] = gl;
        }
        float* po = part_o + (size_t)meta_idx * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = go[i];
    }
}

__global__ void __launch_bounds__(256)
sm70_qwen35_gqa_decode_splitk_reduce_gated_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const __half* __restrict__ gate_in,
    __half* __restrict__ attn_out,
    int32_t B, int32_t num_q_heads, int32_t num_splits
) {
    const int32_t qh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (qh >= num_q_heads || b >= B || d >= 256) return;

    const int32_t base_meta = (b * num_q_heads + qh) * num_splits;
    float gm = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ml = part_l[base_meta + sp];
        if (ml > 0.0f) gm = fmaxf(gm, part_m[base_meta + sp]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ml = part_l[base_meta + sp];
        if (ml > 0.0f) {
            float ew = expf(part_m[base_meta + sp] - gm);
            gl += ml * ew;
            acc = fmaf(part_o[(size_t)(base_meta + sp) * 256 + d], ew, acc);
        }
    }
    float inv_l = 1.0f / fmaxf(gl, 1e-20f);
    const size_t out_off = ((size_t)b * num_q_heads + qh) * 256 + d;
    float fg = __half2float(__ldg(gate_in + out_off));
    float sg = 1.0f / (1.0f + expf(-fg));
    attn_out[out_off] = __float2half(acc * inv_l * sg);
}

extern "C" {
v100_status_t v100_sm70_qwen35_gqa_prep_kv_prefill_paged_q8(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* k_pool_i8, void* v_pool_i8, void* k_scale_f16, void* v_scale_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    int32_t S, int32_t pos_offset,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    if (S <= 0) return V100_OK;
    dim3 g(nqh + nkvh, S);
    sm70_qwen35_gqa_prep_kv_prefill_paged_q8_kernel<<<g, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (int8_t*)k_pool_i8, (int8_t*)v_pool_i8,
        (__half*)k_scale_f16, (__half*)v_scale_f16,
        page_table, slot, max_pages_per_slot, S, pos_offset, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


#ifndef LUCY_NO_WMMA
#include <mma.h>
static __device__ __forceinline__ void q8_i8x4_to_h2x2(uint32_t u, __half2& h0, __half2& h1) {
    uint32_t x = u ^ 0x80808080u;
    uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140u);
    uint32_t hi = __byte_perm(x, 0x64646464u, 0x4342u);
    const __half2 bias = __floats2half2_rn(-1152.0f, -1152.0f);
    h0 = __hadd2(*reinterpret_cast<const __half2*>(&lo), bias);
    h1 = __hadd2(*reinterpret_cast<const __half2*>(&hi), bias);
}

__global__ void __launch_bounds__(256, 1)
sm70_qwen35_gqa_prefill_causal_gated_paged_q8_wmma_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const int8_t* __restrict__ k_pool_i8,
    const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16,
    const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table,
    int32_t slot, int32_t max_pages_per_slot,
    __half* __restrict__ attn_out,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, float scale
) {
    using namespace nvcuda;
    constexpr int BQ = 64;
    constexpr int BKV = 64;
    const int32_t qh = blockIdx.x;
    const int32_t q_base = blockIdx.y * BQ;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || q_base >= S) return;
    const int32_t wm = wid >> 1;
    const int32_t wn = wid & 1;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t max_kv = pos_offset + min(S, q_base + BQ);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    extern __shared__ unsigned char smem_raw[];
    __half (*sh_Q)[264]  = reinterpret_cast<__half(*)[264]>(smem_raw);                         // 33792 B
    __half (*sh_KV)[264] = reinterpret_cast<__half(*)[264]>(smem_raw + 33792);                 // 16896 B (32x264)
    float  (*sh_S)[64]   = reinterpret_cast<float(*)[64]>(smem_raw + 50688);                   // 16384 B (64x64)
    float  (*sh_T)[16][16] = reinterpret_cast<float(*)[16][16]>(smem_raw + 50688);             // 8192 B (union w/ sh_S)
    __half (*sh_P)[72]   = reinterpret_cast<__half(*)[72]>(smem_raw + 67072);                  // 9216 B (64x72)
    // Total dynamic smem = 76288 B (< 96 KB V100)
    __shared__ float sh_m[BQ], sh_l[BQ], sh_alpha[BQ], sh_ks[BKV], sh_vs[BKV], sh_vmax;
    __shared__ int64_t sh_tok_slot[BKV];

    if (tid < BQ) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = tid + it * 256;
        int qr = idx >> 5;
        int qc = (idx & 31) << 3;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (q_base + qr < S) {
            qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qr) * num_q_heads + qh) * 256 + qc));
        }
        *reinterpret_cast<uint4*>(&sh_Q[qr][qc]) = qv;
    }
    __syncthreads();

    float o_reg[8][8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_reg[dt][j] = 0.0f;
    }
    const int r_loc = lane >> 1;
    const int c0 = (lane & 1) << 3;

    for (int32_t kv_base = 0; kv_base < max_kv; kv_base += BKV) {
        if (tid < BKV) {
            int32_t abs_t = kv_base + tid;
            if (abs_t < max_kv) {
                int32_t phys_page = __ldg(pt_row + (abs_t >> V100_KV_PAGE_SHIFT));
                int64_t tslot = (int64_t)phys_page * V100_KV_PAGE_SIZE + (abs_t & V100_KV_PAGE_MASK);
                sh_tok_slot[tid] = tslot;
                size_t sc_off = (size_t)tslot * num_kv_heads + kvh;
                sh_ks[tid] = __half2float(__ldg(k_scale_f16 + sc_off));
                sh_vs[tid] = __half2float(__ldg(v_scale_f16 + sc_off));
            } else {
                sh_tok_slot[tid] = -1;
                sh_ks[tid] = 0.0f;
                sh_vs[tid] = 0.0f;
            }
        }
        __syncthreads();

        // S = Q * K^T in two 32-col halves (h=0: KV[0..31], h=1: KV[32..63])
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && kv_base + 32 >= max_kv) break;
            // Load 32x256 int8 K -> __half via fast bit-trick (256 threads x 2 uint4s = 512 x 16B = 8192B)
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256;
                int kr = idx >> 4;
                int kc = (idx & 15) << 4;
                int64_t tslot = sh_tok_slot[h * 32 + kr];
                __half2 oh[8];
                if (tslot >= 0) {
                    size_t vec_off = ((size_t)tslot * num_kv_heads + kvh) * 256 + kc;
                    uint4 k4 = __ldg(reinterpret_cast<const uint4*>(k_pool_i8 + vec_off));
                    q8_i8x4_to_h2x2(k4.x, oh[0], oh[1]);
                    q8_i8x4_to_h2x2(k4.y, oh[2], oh[3]);
                    q8_i8x4_to_h2x2(k4.z, oh[4], oh[5]);
                    q8_i8x4_to_h2x2(k4.w, oh[6], oh[7]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) oh[j] = __floats2half2_rn(0.0f, 0.0f);
                }
                __half2* dst = reinterpret_cast<__half2*>(&sh_KV[kr][kc]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = oh[j];
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 256; d += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sh_Q[wm * 16][d], 264);
                wmma::load_matrix_sync(fb, &sh_KV[wn * 16][d], 264);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(&sh_S[wm * 16][h * 32 + wn * 16], fc, BKV, wmma::mem_row_major);
            __syncthreads();
        }

        // Compute tile max of v_scale for normalized P*v_scale
        if (wid == 0) {
            float vm = fmaxf(sh_vs[lane], sh_vs[lane + 32]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, off));
            if (lane == 0) sh_vmax = vm;
        }
        __syncthreads();
        const float vmax = (sh_vmax > 1e-20f) ? sh_vmax : 1.0f;
        const float inv_vmax = (sh_vmax > 1e-20f) ? (1.0f / sh_vmax) : 0.0f;
        const float ks0 = scale * sh_ks[lane];
        const float ks1 = scale * sh_ks[lane + 32];
        const float vsn0 = sh_vs[lane] * inv_vmax;
        const float vsn1 = sh_vs[lane + 32] * inv_vmax;
        const bool full_valid = (kv_base + BKV <= pos_offset + q_base) && (q_base + BQ <= S);

        // Online softmax: 8 warps x 8 rows each, 32 lanes x 2 cols = 64 KV cols
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int r = wid * 8 + ri;
            float s0, s1;
            if (full_valid) {
                s0 = sh_S[r][lane] * ks0;
                s1 = sh_S[r][lane + 32] * ks1;
            } else {
                int q_idx = q_base + r;
                int q_abs = pos_offset + q_idx;
                int kv0 = kv_base + lane;
                int kv1 = kv0 + 32;
                s0 = (q_idx < S && kv0 <= q_abs && kv0 < max_kv) ? (sh_S[r][lane] * ks0) : -1e30f;
                s1 = (q_idx < S && kv1 <= q_abs && kv1 < max_kv) ? (sh_S[r][lane + 32] * ks1) : -1e30f;
            }
            float m_tile = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
            float m_old = sh_m[r];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f, l_tile = 0.0f;
            if (m_new > -1e20f) {
                alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                p0 = (s0 > -1e20f) ? expf(s0 - m_new) : 0.0f;
                p1 = (s1 > -1e20f) ? expf(s1 - m_new) : 0.0f;
                l_tile = p0 + p1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
            }
            sh_P[r][lane]      = __float2half(p0 * vsn0);
            sh_P[r][lane + 32] = __float2half(p1 * vsn1);
            if (lane == 0) {
                sh_alpha[r] = alpha;
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + l_tile;
            }
        }
        __syncthreads();

        const float my_alpha = sh_alpha[wm * 16 + r_loc];
        // O = O * alpha + P * V in two 32-row halves of V
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && kv_base + 32 >= max_kv) break;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256;
                int kr = idx >> 4;
                int kc = (idx & 15) << 4;
                int64_t tslot = sh_tok_slot[h * 32 + kr];
                __half2 oh[8];
                if (tslot >= 0) {
                    size_t vec_off = ((size_t)tslot * num_kv_heads + kvh) * 256 + kc;
                    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_pool_i8 + vec_off));
                    q8_i8x4_to_h2x2(v4.x, oh[0], oh[1]);
                    q8_i8x4_to_h2x2(v4.y, oh[2], oh[3]);
                    q8_i8x4_to_h2x2(v4.z, oh[4], oh[5]);
                    q8_i8x4_to_h2x2(v4.w, oh[6], oh[7]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) oh[j] = __floats2half2_rn(0.0f, 0.0f);
                }
                __half2* dst = reinterpret_cast<__half2*>(&sh_KV[kr][kc]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = oh[j];
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_p0, fa_p1;
            wmma::load_matrix_sync(fa_p0, &sh_P[wm * 16][h * 32 + 0], 72);
            wmma::load_matrix_sync(fa_p1, &sh_P[wm * 16][h * 32 + 16], 72);
            const float a_fac = (h == 0) ? my_alpha : 1.0f;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fpv;
                wmma::fill_fragment(fpv, 0.0f);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_v0, fb_v1;
                wmma::load_matrix_sync(fb_v0, &sh_KV[0][wn * 128 + dt * 16], 264);
                wmma::mma_sync(fpv, fa_p0, fb_v0, fpv);
                wmma::load_matrix_sync(fb_v1, &sh_KV[16][wn * 128 + dt * 16], 264);
                wmma::mma_sync(fpv, fa_p1, fb_v1, fpv);
                wmma::store_matrix_sync(&sh_T[wid][0][0], fpv, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_reg[dt][j] = fmaf(o_reg[dt][j], a_fac, sh_T[wid][r_loc][c0 + j] * vmax);
                }
                __syncwarp();
            }
            __syncthreads();
        }
    }

    const int q_idx = q_base + wm * 16 + r_loc;
    if (q_idx < S) {
        const float inv_l = 1.0f / fmaxf(sh_l[wm * 16 + r_loc], 1e-20f);
        const size_t row_off = ((size_t)q_idx * num_q_heads + qh) * 256;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const size_t out_off = row_off + wn * 128 + dt * 16 + c0;
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_in + out_off));
            const __half2* hg = reinterpret_cast<const __half2*>(&gv);
            __half2 hout[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __half22float2(hg[i]);
                float s0 = 1.0f / (1.0f + expf(-fg.x));
                float s1 = 1.0f / (1.0f + expf(-fg.y));
                hout[i] = __floats2half2_rn(o_reg[dt][i * 2 + 0] * inv_l * s0, o_reg[dt][i * 2 + 1] * inv_l * s1);
            }
            *reinterpret_cast<uint4*>(attn_out + out_off) = *reinterpret_cast<const uint4*>(hout);
        }
    }
}
static bool s_gqa_wmma_attr_set[8] = {};
static int s_gqa_v4b_ok[8] = {};
static bool s_gqa_sk_attr_set[8] = {};

struct sm70_gqa_pf_sk_ws {
    float* part_o;
    float* part_ml;
    size_t cap_rows;
};
static sm70_gqa_pf_sk_ws s_gqa_pf_sk_ws[8] = {};
static bool sm70_ensure_gqa_pf_sk_ws(int dev, int32_t nsplits, int32_t S, int32_t nqh) {
    size_t need = (size_t)nsplits * S * nqh;
    sm70_gqa_pf_sk_ws& ws = s_gqa_pf_sk_ws[dev];
    if (ws.part_o && ws.cap_rows >= need) return true;
    size_t cap = need < 32768 ? 32768 : need;
    if (cap < ws.cap_rows * 2) cap = ws.cap_rows * 2;
    float *po = nullptr, *pml = nullptr;
    if (cudaMalloc(&po, cap * 256 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&pml, cap * 2 * sizeof(float)) != cudaSuccess) { cudaFree(po); return false; }
    if (ws.part_o) { cudaFree(ws.part_o); cudaFree(ws.part_ml); }
    ws.part_o = po; ws.part_ml = pml; ws.cap_rows = cap;
    return true;
}

static __device__ __forceinline__ void q8_pf_i8x4_to_h2x2(uint32_t raw, __half2& h0, __half2& h1) {
    uint32_t x = raw ^ 0x80808080u;
    uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140u);
    uint32_t hi = __byte_perm(x, 0x64646464u, 0x4342u);
    const __half2 bias = __floats2half2_rn(-1152.0f, -1152.0f);
    h0 = __hadd2(*reinterpret_cast<const __half2*>(&lo), bias);
    h1 = __hadd2(*reinterpret_cast<const __half2*>(&hi), bias);
}

static __device__ __forceinline__ float q8_pf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(512, 1)
sm70_qwen35_gqa_prefill_v4b_w16_p72_kernel(
    const __half* __restrict__ q_in, const __half* __restrict__ gate_in,
    const int8_t* __restrict__ k_pool_i8, const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16, const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table, int32_t slot, int32_t max_pages_per_slot,
    __half* __restrict__ attn_out, int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, float scale
) {
    using namespace nvcuda;
    constexpr int BQ = 64, BKV = 64;
    const int32_t qh = blockIdx.x, q_base = blockIdx.y * BQ;
    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (qh >= num_q_heads || q_base >= S) return;
    const int32_t wm = wid >> 2, wn = wid & 3;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t max_kv = pos_offset + min(S, q_base + BQ);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    extern __shared__ unsigned char smem_raw[];
    __half (*sh_Q)[264]  = reinterpret_cast<__half(*)[264]>(smem_raw);
    __half (*sh_KV)[264] = reinterpret_cast<__half(*)[264]>(smem_raw + 33792);
    float  (*sh_S)[64]   = reinterpret_cast<float(*)[64]>(smem_raw + 67584);
    __half (*sh_P)[72]   = reinterpret_cast<__half(*)[72]>(smem_raw + 83968);
    float  (*sh_T)[16][16] = reinterpret_cast<float(*)[16][16]>(smem_raw + 67584);
    __shared__ float sh_m[BQ], sh_l[BQ], sh_alpha[BQ], sh_ks[BKV], sh_vs[BKV], sh_vmax;
    __shared__ int64_t sh_tok_slot[BKV];

    if (tid < 256) sh_T[0][tid >> 4][tid & 15] = (float)(tid >> 4);
    if (tid < BQ) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 512, qr = idx >> 5, qc = (idx & 31) << 3;
        uint4 qv = (q_base + qr < S) ? __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qr) * num_q_heads + qh) * 256 + qc)) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&sh_Q[qr][qc]) = qv;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fri;
    wmma::load_matrix_sync(fri, &sh_T[0][0][0], 16, wmma::mem_row_major);
    const int r0 = wm * 16 + (int)fri.x[0], r1 = wm * 16 + (int)fri.x[2];
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) wmma::fill_fragment(fo[dt], 0.0f);
    float prev_scale = 1.0f;

    for (int32_t kv_base = 0; kv_base < max_kv; kv_base += BKV) {
        if (tid < BKV) {
            int32_t abs_t = kv_base + tid;
            if (abs_t < max_kv) {
                int32_t phys_page = __ldg(pt_row + (abs_t >> V100_KV_PAGE_SHIFT));
                int64_t tslot = (int64_t)phys_page * V100_KV_PAGE_SIZE + (abs_t & V100_KV_PAGE_MASK);
                sh_tok_slot[tid] = tslot;
                size_t sc_off = (size_t)tslot * num_kv_heads + kvh;
                sh_ks[tid] = __half2float(__ldg(k_scale_f16 + sc_off));
                sh_vs[tid] = __half2float(__ldg(v_scale_f16 + sc_off));
            } else { sh_tok_slot[tid] = -1; sh_ks[tid] = 0.0f; sh_vs[tid] = 0.0f; }
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 512, kr = idx >> 4, kc = (idx & 15) << 4;
            int64_t tslot = sh_tok_slot[kr];
            uint4 o0 = make_uint4(0,0,0,0), o1 = make_uint4(0,0,0,0);
            if (tslot >= 0) {
                uint4 k4 = __ldg(reinterpret_cast<const uint4*>(k_pool_i8 + ((size_t)tslot * num_kv_heads + kvh) * 256 + kc));
                __half2* h0 = reinterpret_cast<__half2*>(&o0); __half2* h1 = reinterpret_cast<__half2*>(&o1);
                q8_pf_i8x4_to_h2x2(k4.x, h0[0], h0[1]); q8_pf_i8x4_to_h2x2(k4.y, h0[2], h0[3]);
                q8_pf_i8x4_to_h2x2(k4.z, h1[0], h1[1]); q8_pf_i8x4_to_h2x2(k4.w, h1[2], h1[3]);
            }
            *reinterpret_cast<uint4*>(&sh_KV[kr][kc]) = o0;
            *reinterpret_cast<uint4*>(&sh_KV[kr][kc + 8]) = o1;
        }
        if (wid == 0) {
            float vm = fmaxf(sh_vs[lane], sh_vs[lane + 32]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, off));
            if (lane == 0) sh_vmax = vm;
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        #pragma unroll
        for (int d = 0; d < 256; d += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sh_Q[wm * 16][d], 264);
            wmma::load_matrix_sync(fb, &sh_KV[wn * 16][d], 264);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        wmma::store_matrix_sync(&sh_S[wm * 16][wn * 16], fc, BKV, wmma::mem_row_major);
        __syncthreads();
        const float cur_scale = fmaxf(sh_vmax, 1e-6f);
        const float inv_vmax = (sh_vmax > 1e-20f) ? (1.0f / cur_scale) : 0.0f;
        const float ks0 = scale * sh_ks[lane], ks1 = scale * sh_ks[lane + 32];
        const float vsn0 = sh_vs[lane] * inv_vmax, vsn1 = sh_vs[lane + 32] * inv_vmax;
        const bool full_valid = (kv_base + BKV <= pos_offset + q_base) && (q_base + BQ <= S);
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r = wid * 4 + ri;
            float s0, s1;
            if (full_valid) { s0 = sh_S[r][lane] * ks0; s1 = sh_S[r][lane + 32] * ks1; }
            else {
                int q_idx = q_base + r, q_abs = pos_offset + q_idx, kv0 = kv_base + lane, kv1 = kv0 + 32;
                s0 = (q_idx < S && kv0 <= q_abs && kv0 < max_kv) ? (sh_S[r][lane] * ks0) : -1e30f;
                s1 = (q_idx < S && kv1 <= q_abs && kv1 < max_kv) ? (sh_S[r][lane + 32] * ks1) : -1e30f;
            }
            float m_tile = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
            float m_old = sh_m[r], m_new = fmaxf(m_old, m_tile);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f, l_tile = 0.0f;
            if (m_new > -1e20f) {
                alpha = (m_old > -1e20f) ? __expf(m_old - m_new) : 0.0f;
                p0 = (s0 > -1e20f) ? __expf(s0 - m_new) : 0.0f;
                p1 = (s1 > -1e20f) ? __expf(s1 - m_new) : 0.0f;
                l_tile = q8_pf_warp_sum(p0 + p1);
            }
            sh_P[r][lane] = __float2half(p0 * vsn0);
            sh_P[r][lane + 32] = __float2half(p1 * vsn1);
            if (lane == 0) { sh_alpha[r] = alpha; sh_m[r] = m_new; sh_l[r] = sh_l[r] * alpha + l_tile; }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 512, kr = idx >> 4, kc = (idx & 15) << 4;
            int64_t tslot = sh_tok_slot[kr];
            uint4 o0 = make_uint4(0,0,0,0), o1 = make_uint4(0,0,0,0);
            if (tslot >= 0) {
                uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_pool_i8 + ((size_t)tslot * num_kv_heads + kvh) * 256 + kc));
                __half2* h0 = reinterpret_cast<__half2*>(&o0); __half2* h1 = reinterpret_cast<__half2*>(&o1);
                q8_pf_i8x4_to_h2x2(v4.x, h0[0], h0[1]); q8_pf_i8x4_to_h2x2(v4.y, h0[2], h0[3]);
                q8_pf_i8x4_to_h2x2(v4.z, h1[0], h1[1]); q8_pf_i8x4_to_h2x2(v4.w, h1[2], h1[3]);
            }
            *reinterpret_cast<uint4*>(&sh_KV[kr][kc]) = o0;
            *reinterpret_cast<uint4*>(&sh_KV[kr][kc + 8]) = o1;
        }
        __syncthreads();
        const float ratio = prev_scale / cur_scale;
        const float f0 = sh_alpha[r0] * ratio, f1 = sh_alpha[r1] * ratio;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            fo[dt].x[0] *= f0; fo[dt].x[1] *= f0; fo[dt].x[4] *= f0; fo[dt].x[5] *= f0;
            fo[dt].x[2] *= f1; fo[dt].x[3] *= f1; fo[dt].x[6] *= f1; fo[dt].x[7] *= f1;
        }
        prev_scale = cur_scale;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_p;
            wmma::load_matrix_sync(fa_p, &sh_P[wm * 16][ks], 72);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_v;
                wmma::load_matrix_sync(fb_v, &sh_KV[ks][wn * 64 + dt * 16], 264);
                wmma::mma_sync(fo[dt], fa_p, fb_v, fo[dt]);
            }
        }
        __syncthreads();
    }
    const int r_loc = lane >> 1, c0 = (lane & 1) << 3, q_idx = q_base + wm * 16 + r_loc;
    const float inv_l = (q_idx < S) ? (prev_scale / fmaxf(sh_l[wm * 16 + r_loc], 1e-20f)) : 0.0f;
    const size_t row_off = ((size_t)q_idx * num_q_heads + qh) * 256;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::store_matrix_sync(&sh_T[wid][0][0], fo[dt], 16, wmma::mem_row_major);
        __syncwarp();
        if (q_idx < S) {
            const size_t out_off = row_off + wn * 64 + dt * 16 + c0;
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_in + out_off));
            const __half2* hg = reinterpret_cast<const __half2*>(&gv);
            __half2 hout[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __half22float2(hg[i]);
                hout[i] = __floats2half2_rn(
                    sh_T[wid][r_loc][c0 + i*2 + 0] * inv_l / (1.0f + __expf(-fg.x)),
                    sh_T[wid][r_loc][c0 + i*2 + 1] * inv_l / (1.0f + __expf(-fg.y)));
            }
            *reinterpret_cast<uint4*>(attn_out + out_off) = *reinterpret_cast<const uint4*>(hout);
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256, 1)
sm70_qwen35_gqa_prefill_splitk_wmma_kernel(
    const __half* __restrict__ q_in,
    const int8_t* __restrict__ k_pool_i8, const int8_t* __restrict__ v_pool_i8,
    const __half* __restrict__ k_scale_f16, const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ page_table, int32_t slot, int32_t max_pages_per_slot,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, float scale, int32_t num_splits
) {
    using namespace nvcuda;
    constexpr int BQ = 64, BKV = 64;
    const int32_t qh = blockIdx.x, q_base = blockIdx.y * BQ, sp = blockIdx.z;
    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (qh >= num_q_heads || q_base >= S) return;
    const int32_t wm = wid >> 1, wn = wid & 1;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t max_kv = pos_offset + min(S, q_base + BQ);
    const int32_t n_tiles = (max_kv + BKV - 1) / BKV;
    const int32_t t_per = (n_tiles + num_splits - 1) / num_splits;
    const int32_t kv_start = min(max_kv, sp * t_per * BKV);
    const int32_t kv_end = min(max_kv, (sp + 1) * t_per * BKV);
    const int32_t* pt_row = page_table + (size_t)slot * max_pages_per_slot;

    extern __shared__ unsigned char smem_raw[];
    __half (*sh_Q)[264]  = reinterpret_cast<__half(*)[264]>(smem_raw);
    __half (*sh_KV)[264] = reinterpret_cast<__half(*)[264]>(smem_raw + 33792);
    float  (*sh_S)[64]   = reinterpret_cast<float(*)[64]>(smem_raw + 50688);
    __half (*sh_P)[128]  = reinterpret_cast<__half(*)[128]>(smem_raw + 50688);
    float  (*sh_T)[16][16] = reinterpret_cast<float(*)[16][16]>(smem_raw + 50688);
    __shared__ float sh_m[BQ], sh_l[BQ], sh_alpha[BQ], sh_ks[BKV], sh_vs[BKV], sh_vmax;
    __shared__ int64_t sh_tok_slot[BKV];

    if (tid < 256) sh_T[0][tid >> 4][tid & 15] = (float)(tid >> 4);
    if (tid < BQ) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = tid + it * 256, qr = idx >> 5, qc = (idx & 31) << 3;
        uint4 qv = (q_base + qr < S) ? __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qr) * num_q_heads + qh) * 256 + qc)) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&sh_Q[qr][qc]) = qv;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fri;
    wmma::load_matrix_sync(fri, &sh_T[0][0][0], 16, wmma::mem_row_major);
    const int r0 = wm * 16 + (int)fri.x[0], r1 = wm * 16 + (int)fri.x[2];
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(fo[dt], 0.0f);
    float prev_scale = 1.0f;

    for (int32_t kv_base = kv_start; kv_base < kv_end; kv_base += BKV) {
        if (tid < BKV) {
            int32_t abs_t = kv_base + tid;
            if (abs_t < kv_end) {
                int32_t phys_page = __ldg(pt_row + (abs_t >> V100_KV_PAGE_SHIFT));
                int64_t tslot = (int64_t)phys_page * V100_KV_PAGE_SIZE + (abs_t & V100_KV_PAGE_MASK);
                sh_tok_slot[tid] = tslot;
                size_t sc_off = (size_t)tslot * num_kv_heads + kvh;
                sh_ks[tid] = __half2float(__ldg(k_scale_f16 + sc_off));
                sh_vs[tid] = __half2float(__ldg(v_scale_f16 + sc_off));
            } else { sh_tok_slot[tid] = -1; sh_ks[tid] = 0.0f; sh_vs[tid] = 0.0f; }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && kv_base + 32 >= kv_end) break;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256, kr = idx >> 4, kc = (idx & 15) << 4;
                int64_t tslot = sh_tok_slot[h * 32 + kr];
                uint4 o0 = make_uint4(0,0,0,0), o1 = make_uint4(0,0,0,0);
                if (tslot >= 0) {
                    uint4 k4 = __ldg(reinterpret_cast<const uint4*>(k_pool_i8 + ((size_t)tslot * num_kv_heads + kvh) * 256 + kc));
                    __half2* h0 = reinterpret_cast<__half2*>(&o0); __half2* h1 = reinterpret_cast<__half2*>(&o1);
                    q8_pf_i8x4_to_h2x2(k4.x, h0[0], h0[1]); q8_pf_i8x4_to_h2x2(k4.y, h0[2], h0[3]);
                    q8_pf_i8x4_to_h2x2(k4.z, h1[0], h1[1]); q8_pf_i8x4_to_h2x2(k4.w, h1[2], h1[3]);
                }
                *reinterpret_cast<uint4*>(&sh_KV[kr][kc]) = o0;
                *reinterpret_cast<uint4*>(&sh_KV[kr][kc + 8]) = o1;
            }
            __syncthreads();
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 256; d += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sh_Q[wm * 16][d], 264);
                wmma::load_matrix_sync(fb, &sh_KV[wn * 16][d], 264);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(&sh_S[wm * 16][h * 32 + wn * 16], fc, BKV, wmma::mem_row_major);
            __syncthreads();
        }
        if (wid == 0) {
            float vm = fmaxf(sh_vs[lane], sh_vs[lane + 32]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, off));
            if (lane == 0) sh_vmax = vm;
        }
        __syncthreads();
        const float cur_scale = fmaxf(sh_vmax, 1e-6f);
        const float inv_vmax = (sh_vmax > 1e-20f) ? (1.0f / cur_scale) : 0.0f;
        const float ks0 = scale * sh_ks[lane], ks1 = scale * sh_ks[lane + 32];
        const float vsn0 = sh_vs[lane] * inv_vmax, vsn1 = sh_vs[lane + 32] * inv_vmax;
        const bool full_valid = (kv_base + BKV <= pos_offset + q_base) && (kv_base + BKV <= kv_end) && (q_base + BQ <= S);
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int r = wid * 8 + ri;
            float s0, s1;
            if (full_valid) { s0 = sh_S[r][lane] * ks0; s1 = sh_S[r][lane + 32] * ks1; }
            else {
                int q_idx = q_base + r, q_abs = pos_offset + q_idx, kv0 = kv_base + lane, kv1 = kv0 + 32;
                s0 = (q_idx < S && kv0 <= q_abs && kv0 < kv_end) ? (sh_S[r][lane] * ks0) : -1e30f;
                s1 = (q_idx < S && kv1 <= q_abs && kv1 < kv_end) ? (sh_S[r][lane + 32] * ks1) : -1e30f;
            }
            float m_tile = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
            float m_old = sh_m[r], m_new = fmaxf(m_old, m_tile);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f, l_tile = 0.0f;
            if (m_new > -1e20f) {
                alpha = (m_old > -1e20f) ? __expf(m_old - m_new) : 0.0f;
                p0 = (s0 > -1e20f) ? __expf(s0 - m_new) : 0.0f;
                p1 = (s1 > -1e20f) ? __expf(s1 - m_new) : 0.0f;
                l_tile = q8_pf_warp_sum(p0 + p1);
            }
            __syncwarp();
            sh_P[r][lane] = __float2half(p0 * vsn0);
            sh_P[r][lane + 32] = __float2half(p1 * vsn1);
            if (lane == 0) { sh_alpha[r] = alpha; sh_m[r] = m_new; sh_l[r] = sh_l[r] * alpha + l_tile; }
        }
        __syncthreads();
        const float ratio = prev_scale / cur_scale;
        const float f0 = sh_alpha[r0] * ratio, f1 = sh_alpha[r1] * ratio;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            fo[dt].x[0] *= f0; fo[dt].x[1] *= f0; fo[dt].x[4] *= f0; fo[dt].x[5] *= f0;
            fo[dt].x[2] *= f1; fo[dt].x[3] *= f1; fo[dt].x[6] *= f1; fo[dt].x[7] *= f1;
        }
        prev_scale = cur_scale;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && kv_base + 32 >= kv_end) break;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 256, kr = idx >> 4, kc = (idx & 15) << 4;
                int64_t tslot = sh_tok_slot[h * 32 + kr];
                uint4 o0 = make_uint4(0,0,0,0), o1 = make_uint4(0,0,0,0);
                if (tslot >= 0) {
                    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_pool_i8 + ((size_t)tslot * num_kv_heads + kvh) * 256 + kc));
                    __half2* h0 = reinterpret_cast<__half2*>(&o0); __half2* h1 = reinterpret_cast<__half2*>(&o1);
                    q8_pf_i8x4_to_h2x2(v4.x, h0[0], h0[1]); q8_pf_i8x4_to_h2x2(v4.y, h0[2], h0[3]);
                    q8_pf_i8x4_to_h2x2(v4.z, h1[0], h1[1]); q8_pf_i8x4_to_h2x2(v4.w, h1[2], h1[3]);
                }
                *reinterpret_cast<uint4*>(&sh_KV[kr][kc]) = o0;
                *reinterpret_cast<uint4*>(&sh_KV[kr][kc + 8]) = o1;
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_p0, fa_p1;
            wmma::load_matrix_sync(fa_p0, &sh_P[wm * 16][h * 32 + 0], 128);
            wmma::load_matrix_sync(fa_p1, &sh_P[wm * 16][h * 32 + 16], 128);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_v0, fb_v1;
                wmma::load_matrix_sync(fb_v0, &sh_KV[0][wn * 128 + dt * 16], 264);
                wmma::mma_sync(fo[dt], fa_p0, fb_v0, fo[dt]);
                wmma::load_matrix_sync(fb_v1, &sh_KV[16][wn * 128 + dt * 16], 264);
                wmma::mma_sync(fo[dt], fa_p1, fb_v1, fo[dt]);
            }
            __syncthreads();
        }
    }
    const int r_loc = lane >> 1, c0 = (lane & 1) << 3, q_idx = q_base + wm * 16 + r_loc;
    const size_t sp_row = (((size_t)sp * S + q_idx) * num_q_heads + qh);
    if (q_idx < S && wn == 0 && (lane & 1) == 0) {
        part_ml[sp_row * 2 + 0] = sh_m[wm * 16 + r_loc];
        part_ml[sp_row * 2 + 1] = sh_l[wm * 16 + r_loc];
    }
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(&sh_T[wid][0][0], fo[dt], 16, wmma::mem_row_major);
        __syncwarp();
        if (q_idx < S) {
            float* dst = part_o + sp_row * 256 + wn * 128 + dt * 16 + c0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = sh_T[wid][r_loc][c0 + j] * prev_scale;
        }
        __syncwarp();
    }
}

__global__ void sm70_qwen35_gqa_prefill_splitk_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const __half* __restrict__ gate_in, __half* __restrict__ attn_out,
    int32_t S, int32_t num_q_heads, int32_t num_splits
) {
    int32_t row = blockIdx.x, d = threadIdx.x;
    if (row >= S * num_q_heads || d >= 256) return;
    const int32_t stride = S * num_q_heads;
    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) m_max = fmaxf(m_max, part_ml[((size_t)sp * stride + row) * 2 + 0]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float m = part_ml[((size_t)sp * stride + row) * 2 + 0];
        float l = part_ml[((size_t)sp * stride + row) * 2 + 1];
        if (m > -1e20f && l > 0.0f) {
            float w = __expf(m - m_max);
            l_sum += l * w;
            acc = fmaf(part_o[((size_t)sp * stride + row) * 256 + d], w, acc);
        }
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    float gv = __half2float(gate_in[(size_t)row * 256 + d]);
    attn_out[(size_t)row * 256 + d] = __float2half(acc * inv_l / (1.0f + __expf(-gv)));
}
#endif

__global__ void sm70_paged_kv_gather_q8_kernel(
    const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    const uint8_t* __restrict__ ks_pool, const uint8_t* __restrict__ vs_pool,
    const int32_t* __restrict__ page_table, int32_t slot, int32_t max_pages_per_slot,
    uint8_t* __restrict__ k_out, uint8_t* __restrict__ v_out,
    uint8_t* __restrict__ ks_out, uint8_t* __restrict__ vs_out,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok
) {
    int32_t pi = blockIdx.x;
    int32_t tok_start = pi * V100_KV_PAGE_SIZE;
    if (tok_start >= prefix_len) return;
    int32_t tok_cnt = min(V100_KV_PAGE_SIZE, prefix_len - tok_start);
    int32_t phys = __ldg(&page_table[(size_t)slot * max_pages_per_slot + pi]);
    size_t src_kv_off = (size_t)phys * V100_KV_PAGE_SIZE * kv_bytes_per_tok;
    size_t dst_kv_off = (size_t)tok_start * kv_bytes_per_tok;
    int32_t n_u4 = (tok_cnt * kv_bytes_per_tok) >> 4;
    const uint4* sk = reinterpret_cast<const uint4*>(k_pool + src_kv_off);
    const uint4* sv = reinterpret_cast<const uint4*>(v_pool + src_kv_off);
    uint4* dk = reinterpret_cast<uint4*>(k_out + dst_kv_off);
    uint4* dv = reinterpret_cast<uint4*>(v_out + dst_kv_off);
    for (int32_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        dk[i] = __ldg(sk + i);
        dv[i] = __ldg(sv + i);
    }
    size_t src_sc_off = (size_t)phys * V100_KV_PAGE_SIZE * sc_bytes_per_tok;
    size_t dst_sc_off = (size_t)tok_start * sc_bytes_per_tok;
    int32_t n_u16 = (tok_cnt * sc_bytes_per_tok) >> 1;
    const uint16_t* sks = reinterpret_cast<const uint16_t*>(ks_pool + src_sc_off);
    const uint16_t* svs = reinterpret_cast<const uint16_t*>(vs_pool + src_sc_off);
    uint16_t* dks = reinterpret_cast<uint16_t*>(ks_out + dst_sc_off);
    uint16_t* dvs = reinterpret_cast<uint16_t*>(vs_out + dst_sc_off);
    for (int32_t i = threadIdx.x; i < n_u16; i += blockDim.x) {
        dks[i] = __ldg(sks + i);
        dvs[i] = __ldg(svs + i);
    }
}

__global__ void sm70_paged_kv_scatter_q8_kernel(
    const uint8_t* __restrict__ k_in, const uint8_t* __restrict__ v_in,
    const uint8_t* __restrict__ ks_in, const uint8_t* __restrict__ vs_in,
    const int32_t* __restrict__ page_table, int32_t slot, int32_t max_pages_per_slot,
    uint8_t* __restrict__ k_pool, uint8_t* __restrict__ v_pool,
    uint8_t* __restrict__ ks_pool, uint8_t* __restrict__ vs_pool,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok
) {
    int32_t pi = blockIdx.x;
    int32_t tok_start = pi * V100_KV_PAGE_SIZE;
    if (tok_start >= prefix_len) return;
    int32_t tok_cnt = min(V100_KV_PAGE_SIZE, prefix_len - tok_start);
    int32_t phys = __ldg(&page_table[(size_t)slot * max_pages_per_slot + pi]);
    size_t dst_kv_off = (size_t)phys * V100_KV_PAGE_SIZE * kv_bytes_per_tok;
    size_t src_kv_off = (size_t)tok_start * kv_bytes_per_tok;
    int32_t n_u4 = (tok_cnt * kv_bytes_per_tok) >> 4;
    const uint4* sk = reinterpret_cast<const uint4*>(k_in + src_kv_off);
    const uint4* sv = reinterpret_cast<const uint4*>(v_in + src_kv_off);
    uint4* dk = reinterpret_cast<uint4*>(k_pool + dst_kv_off);
    uint4* dv = reinterpret_cast<uint4*>(v_pool + dst_kv_off);
    for (int32_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        dk[i] = __ldg(sk + i);
        dv[i] = __ldg(sv + i);
    }
    size_t dst_sc_off = (size_t)phys * V100_KV_PAGE_SIZE * sc_bytes_per_tok;
    size_t src_sc_off = (size_t)tok_start * sc_bytes_per_tok;
    int32_t n_u16 = (tok_cnt * sc_bytes_per_tok) >> 1;
    const uint16_t* sks = reinterpret_cast<const uint16_t*>(ks_in + src_sc_off);
    const uint16_t* svs = reinterpret_cast<const uint16_t*>(vs_in + src_sc_off);
    uint16_t* dks = reinterpret_cast<uint16_t*>(ks_pool + dst_sc_off);
    uint16_t* dvs = reinterpret_cast<uint16_t*>(vs_pool + dst_sc_off);
    for (int32_t i = threadIdx.x; i < n_u16; i += blockDim.x) {
        dks[i] = __ldg(sks + i);
        dvs[i] = __ldg(svs + i);
    }
}

v100_status_t v100_sm70_qwen35_gqa_prefill_causal_gated_paged_q8(
    const void* q, const void* g,
    const void* k_pool_i8, const void* v_pool_i8,
    const void* k_scale_f16, const void* v_scale_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    void* out, int32_t S, int32_t pos_offset,
    int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    if (S <= 0) return V100_OK;
#ifndef LUCY_NO_WMMA
    if (hd == 256) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        int dev = 0; cudaGetDevice(&dev); if (dev < 0 || dev >= 8) dev = 0;
        const int32_t q_blocks = (S + 63) / 64;
        const int32_t max_kv_all = pos_offset + S;
        if (nqh * q_blocks < 40 && max_kv_all >= 512 && S <= 256) {
            int32_t nsplits = 80 / (nqh * q_blocks);
            if (nsplits > 16) nsplits = 16;
            int32_t max_sp = (max_kv_all + 255) / 256;
            if (nsplits > max_sp) nsplits = max_sp;
            if (nsplits >= 2 && sm70_ensure_gqa_pf_sk_ws(dev, nsplits, S, nqh)) {
                static int s_gqa_sk_ok[8] = {};
                if (s_gqa_sk_ok[dev] == 0) {
                    int max_optin = 0;
                    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
                    if (max_optin >= 67072 &&
                        cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_splitk_wmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 67072) == cudaSuccess) {
                        cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_splitk_wmma_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        s_gqa_sk_ok[dev] = 1;
                    } else {
                        cudaGetLastError();
                        s_gqa_sk_ok[dev] = -1;
                    }
                }
                if (s_gqa_sk_ok[dev] == 1) {
                    sm70_gqa_pf_sk_ws& ws = s_gqa_pf_sk_ws[dev];
                    sm70_qwen35_gqa_prefill_splitk_wmma_kernel<<<dim3(nqh, q_blocks, nsplits), 256, 67072, cst>>>(
                        (const __half*)q, (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
                        (const __half*)k_scale_f16, (const __half*)v_scale_f16,
                        page_table, slot, max_pages_per_slot, ws.part_o, ws.part_ml,
                        S, pos_offset, nqh, nkvh, scale, nsplits);
                    sm70_qwen35_gqa_prefill_splitk_reduce_kernel<<<S * nqh, 256, 0, cst>>>(
                        ws.part_o, ws.part_ml, (const __half*)g, (__half*)out, S, nqh, nsplits);
                    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
                }
            }
        }
        if (S >= 64) {
            if (s_gqa_v4b_ok[dev] == 0) {
                int max_optin = 0;
                cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
                if (max_optin >= 93184 &&
                    cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_v4b_w16_p72_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 93184) == cudaSuccess) {
                    cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_v4b_w16_p72_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_gqa_v4b_ok[dev] = 1;
                } else {
                    cudaGetLastError();
                    s_gqa_v4b_ok[dev] = -1;
                }
            }
            if (s_gqa_v4b_ok[dev] == 1) {
                sm70_qwen35_gqa_prefill_v4b_w16_p72_kernel<<<dim3(nqh, q_blocks), 512, 93184, cst>>>(
                    (const __half*)q, (const __half*)g,
                    (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
                    (const __half*)k_scale_f16, (const __half*)v_scale_f16,
                    page_table, slot, max_pages_per_slot, (__half*)out,
                    S, pos_offset, nqh, nkvh, scale);
                return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
            }
        }
        if (S >= 32) {
            static int s_gqa_wmma_ok[8] = {};
            if (s_gqa_wmma_ok[dev] == 0) {
                int max_optin = 0;
                cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
                if (max_optin >= 76800 &&
                    cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_causal_gated_paged_q8_wmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 76800) == cudaSuccess) {
                    cudaFuncSetAttribute(sm70_qwen35_gqa_prefill_causal_gated_paged_q8_wmma_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_gqa_wmma_ok[dev] = 1;
                } else {
                    cudaGetLastError();
                    s_gqa_wmma_ok[dev] = -1;
                }
            }
            if (s_gqa_wmma_ok[dev] == 1) {
                sm70_qwen35_gqa_prefill_causal_gated_paged_q8_wmma_kernel<<<dim3(nqh, q_blocks), 256, 76288, cst>>>(
                    (const __half*)q, (const __half*)g,
                    (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
                    (const __half*)k_scale_f16, (const __half*)v_scale_f16,
                    page_table, slot, max_pages_per_slot, (__half*)out,
                    S, pos_offset, nqh, nkvh, scale);
                return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
            }
        }
    }
#endif
    dim3 grid(nqh, (S + 7) / 8);
    sm70_qwen35_gqa_prefill_causal_gated_paged_q8_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)g,
        (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
        (const __half*)k_scale_f16, (const __half*)v_scale_f16,
        page_table, slot, max_pages_per_slot,
        (__half*)out, S, pos_offset, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* k_pool_i8, void* v_pool_i8, void* k_scale_f16, void* v_scale_f16,
    const int32_t* page_table, const int32_t* slots, const int32_t* pos_arr,
    int32_t B, int32_t max_pages_per_slot,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    if (B <= 0) return V100_OK;
    dim3 g(nqh + nkvh, B);
    sm70_qwen35_gqa_prep_kv_slots_paged_q8_kernel<<<g, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (int8_t*)k_pool_i8, (int8_t*)v_pool_i8,
        (__half*)k_scale_f16, (__half*)v_scale_f16,
        page_table, slots, pos_arr, B, max_pages_per_slot, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
    const void* q, const void* g,
    const void* k_pool_i8, const void* v_pool_i8,
    const void* k_scale_f16, const void* v_scale_f16,
    const int32_t* page_table, const int32_t* slots, const int32_t* pos_arr,
    void* out, int32_t B, int32_t max_pages_per_slot,
    int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    if (B <= 0) return V100_OK;
    dim3 grid(nqh, B);
    sm70_qwen35_gqa_decode_gated_slots_paged_q8_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)g,
        (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
        (const __half*)k_scale_f16, (const __half*)v_scale_f16,
        page_table, slots, pos_arr,
        (__half*)out, B, max_pages_per_slot, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
    const void* q, const void* g,
    const void* k_pool_i8, const void* v_pool_i8,
    const void* k_scale_f16, const void* v_scale_f16,
    const int32_t* page_table, const int32_t* slots, const int32_t* pos_arr,
    void* part_o, void* part_m, void* part_l,
    void* out, int32_t B, int32_t max_pages_per_slot,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t hd,
    int32_t num_splits, float scale, void* st
) {
    if (B <= 0) return V100_OK;
    if (num_splits <= 1 || hd != 256) {
        return v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
            q, g, k_pool_i8, v_pool_i8, k_scale_f16, v_scale_f16,
            page_table, slots, pos_arr, out, B, max_pages_per_slot,
            num_q_heads, num_kv_heads, hd, scale, st);
    }
    dim3 g1(num_q_heads, B, num_splits);
    sm70_qwen35_gqa_decode_splitk_stage1_paged_q8_kernel<<<g1, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q,
        (const int8_t*)k_pool_i8, (const int8_t*)v_pool_i8,
        (const __half*)k_scale_f16, (const __half*)v_scale_f16,
        page_table, slots, pos_arr,
        (float*)part_o, (float*)part_m, (float*)part_l,
        B, max_pages_per_slot, num_q_heads, num_kv_heads, num_splits, scale);
    dim3 g2(num_q_heads, B);
    sm70_qwen35_gqa_decode_splitk_reduce_gated_kernel<<<g2, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const float*)part_o, (const float*)part_m, (const float*)part_l,
        (const __half*)g, (__half*)out, B, num_q_heads, num_splits);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_paged_kv_gather_q8(
    const void* k_pool_i8, const void* v_pool_i8,
    const void* k_scale_f16, const void* v_scale_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    void* k_out_i8, void* v_out_i8, void* ks_out_f16, void* vs_out_f16,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok,
    void* st
) {
    if (prefix_len <= 0) return V100_OK;
    int32_t n_pages = (prefix_len + V100_KV_PAGE_SIZE - 1) / V100_KV_PAGE_SIZE;
    sm70_paged_kv_gather_q8_kernel<<<n_pages, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const uint8_t*)k_pool_i8, (const uint8_t*)v_pool_i8,
        (const uint8_t*)k_scale_f16, (const uint8_t*)v_scale_f16,
        page_table, slot, max_pages_per_slot,
        (uint8_t*)k_out_i8, (uint8_t*)v_out_i8,
        (uint8_t*)ks_out_f16, (uint8_t*)vs_out_f16,
        prefix_len, kv_bytes_per_tok, sc_bytes_per_tok);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_paged_kv_scatter_q8(
    const void* k_in_i8, const void* v_in_i8,
    const void* ks_in_f16, const void* vs_in_f16,
    const int32_t* page_table, int32_t slot, int32_t max_pages_per_slot,
    void* k_pool_i8, void* v_pool_i8, void* k_scale_f16, void* v_scale_f16,
    int32_t prefix_len, int32_t kv_bytes_per_tok, int32_t sc_bytes_per_tok,
    void* st
) {
    if (prefix_len <= 0) return V100_OK;
    int32_t n_pages = (prefix_len + V100_KV_PAGE_SIZE - 1) / V100_KV_PAGE_SIZE;
    sm70_paged_kv_scatter_q8_kernel<<<n_pages, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const uint8_t*)k_in_i8, (const uint8_t*)v_in_i8,
        (const uint8_t*)ks_in_f16, (const uint8_t*)vs_in_f16,
        page_table, slot, max_pages_per_slot,
        (uint8_t*)k_pool_i8, (uint8_t*)v_pool_i8,
        (uint8_t*)k_scale_f16, (uint8_t*)v_scale_f16,
        prefix_len, kv_bytes_per_tok, sc_bytes_per_tok);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
