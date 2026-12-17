#pragma once
/* ==========================================================================
 * Qwen4-Exp QSA Sparse Indexer + Constant-Time O(1) Sparse FlashPrefill GQA
 * ========================================================================== */
__global__ void sm70_qsa_prep_q_kernel(
    const __half* __restrict__ qk_in,
    const __half* __restrict__ q_norm_w,
    __half* __restrict__ q_out,
    int32_t S, int32_t pos_off, float theta, float eps
) {
    const int32_t h = blockIdx.x;
    const int32_t t = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (h >= 4 || t >= S) return;
    float v = __half2float(qk_in[(size_t)t * 640 + h * 128 + d]);
    float sq = warp_reduce_sum(v * v);
    __shared__ float sh_sq[4], sh_v[128];
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sh_sq[wid] = sq;
    __syncthreads();
    if (d == 0) sh_sq[0] = rsqrtf((sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    sh_v[d] = v * sh_sq[0] * (1.0f + __half2float(q_norm_w[d]));
    __syncthreads();
    float out = sh_v[d];
    if (d < 64) {
        int32_t i = (d < 32) ? d : (d - 32);
        float ang = (float)(pos_off + t) * powf(theta, -2.0f * (float)i * (1.0f / 64.0f));
        float c, s;
        __sincosf(ang, &s, &c);
        out = (d < 32) ? (sh_v[d] * c - sh_v[d + 32] * s) : (sh_v[d] * c + sh_v[i] * s);
    }
    q_out[((size_t)t * 4 + h) * 128 + d] = __float2half(out);
}

__global__ void sm70_qsa_prep_block_k_kernel(
    const __half* __restrict__ qk_in,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ block_k_cache,
    int32_t num_new_blocks, int32_t pos_off, float theta, float eps
) {
    const int32_t b = blockIdx.x;
    const int32_t d = threadIdx.x;
    if (b >= num_new_blocks) return;
    const int32_t t0 = b * 4;
    float v = 0.25f * (
        __half2float(qk_in[(size_t)(t0 + 0) * 640 + 512 + d]) +
        __half2float(qk_in[(size_t)(t0 + 1) * 640 + 512 + d]) +
        __half2float(qk_in[(size_t)(t0 + 2) * 640 + 512 + d]) +
        __half2float(qk_in[(size_t)(t0 + 3) * 640 + 512 + d]));
    float sq = warp_reduce_sum(v * v);
    __shared__ float sh_sq[4], sh_v[128];
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sh_sq[wid] = sq;
    __syncthreads();
    if (d == 0) sh_sq[0] = rsqrtf((sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    sh_v[d] = v * sh_sq[0] * (1.0f + __half2float(k_norm_w[d]));
    __syncthreads();
    float out = sh_v[d];
    if (d < 64) {
        int32_t i = (d < 32) ? d : (d - 32);
        float ang = (float)(pos_off + t0) * powf(theta, -2.0f * (float)i * (1.0f / 64.0f));
        float c, s;
        __sincosf(ang, &s, &c);
        out = (d < 32) ? (sh_v[d] * c - sh_v[d + 32] * s) : (sh_v[d] * c + sh_v[i] * s);
    }
    block_k_cache[((size_t)(pos_off / 4 + b)) * 128 + d] = __float2half(out);
}

__global__ void sm70_qsa_topk512_radix_kernel(
    const __half* __restrict__ scores_4h,
    int32_t* __restrict__ top_blocks,
    int32_t sub_c, int32_t stride_blocks, int32_t q_abs_start
) {
    const int32_t qt = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (qt >= sub_c) return;
    const int32_t abs_pos = q_abs_start + qt;
    const int32_t n_vis = (abs_pos + 1) >> 2;
    int32_t* out_row = top_blocks + (size_t)qt * 512;
    if (n_vis <= 512) {
        out_row[tid] = (tid < n_vis) ? tid : -1;
        out_row[tid + 256] = ((tid + 256) < n_vis) ? (tid + 256) : -1;
        return;
    }
    const __half* r0 = scores_4h + ((size_t)qt * 4 + 0) * stride_blocks;
    const __half* r1 = scores_4h + ((size_t)qt * 4 + 1) * stride_blocks;
    const __half* r2 = scores_4h + ((size_t)qt * 4 + 2) * stride_blocks;
    const __half* r3 = scores_4h + ((size_t)qt * 4 + 3) * stride_blocks;
    auto score_u32 = [&](int32_t b) -> uint32_t {
        float s = fmaxf(0.0f, __half2float(__ldg(r0 + b)))
                + fmaxf(0.0f, __half2float(__ldg(r1 + b)))
                + fmaxf(0.0f, __half2float(__ldg(r2 + b)))
                + fmaxf(0.0f, __half2float(__ldg(r3 + b)));
        return __float_as_uint(s);
    };
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix, sh_rem, sh_out_cnt;
    if (tid == 0) { sh_prefix = 0u; sh_rem = 512u; sh_out_cnt = 0u; }
    __syncthreads();
    uint32_t prefix = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 24 - pass * 8;
        sh_hist[tid] = 0u;
        __syncthreads();
        for (int32_t b = tid; b < n_vis; b += 256) {
            uint32_t u = score_u32(b);
            if (pass == 0 || (u >> (shift + 8)) == prefix) {
                atomicAdd(&sh_hist[(u >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = sh_rem;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = sh_hist[bin];
                if (c >= rem) { chosen = (uint32_t)bin; break; }
                rem -= c;
            }
            sh_rem = rem;
            sh_prefix = (prefix << 8) | chosen;
        }
        __syncthreads();
        prefix = sh_prefix;
    }
    const uint32_t thresh24 = prefix;
    for (int32_t b = tid; b < n_vis; b += 256) {
        uint32_t u = score_u32(b);
        if ((u >> 8) > thresh24) {
            uint32_t slot = atomicAdd(&sh_out_cnt, 1u);
            if (slot < 512u) out_row[slot] = b;
        }
    }
    __syncthreads();
    if (sh_out_cnt < 512u) {
        for (int32_t b = tid; b < n_vis; b += 256) {
            uint32_t u = score_u32(b);
            if ((u >> 8) == thresh24) {
                uint32_t slot = atomicAdd(&sh_out_cnt, 1u);
                if (slot < 512u) out_row[slot] = b;
            }
        }
    }
}

__global__ void sm70_qsa_gqa_prefill_sparse_gated_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ top_blocks,
    __half* __restrict__ attn_out,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t qi = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || qi >= S) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t abs_pos = pos_offset + qi;
    const int32_t n_vis_blocks = (abs_pos + 1) >> 2;
    const int32_t n_sel = (n_vis_blocks < 512) ? n_vis_blocks : 512;
    const int32_t tail_start = n_vis_blocks << 2;
    const int32_t tail_len = (abs_pos + 1) - tail_start;

    float q_reg[8], acc_w[8];
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)qi * num_q_heads + qh) * 256 + lane * 8));
    const __half2* hq = reinterpret_cast<const __half2*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hq[i]);
        q_reg[i * 2 + 0] = f.x * scale;
        q_reg[i * 2 + 1] = f.y * scale;
        acc_w[i * 2 + 0] = 0.0f;
        acc_w[i * 2 + 1] = 0.0f;
    }
    float m_w = -1e30f, l_w = 0.0f;
    const int32_t* blk_row = top_blocks + (size_t)qi * 512;
    auto attend_token = [&](int32_t kv_pos) {
        size_t off = ((size_t)kv_pos * num_kv_heads + kvh) * 256 + lane * 8;
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
        uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
        const __half2* hk = reinterpret_cast<const __half2*>(&kv);
        const __half2* hv = reinterpret_cast<const __half2*>(&vv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __half22float2(hk[i]);
            dot += q_reg[i * 2 + 0] * kf.x + q_reg[i * 2 + 1] * kf.y;
        }
        float sc = warp_reduce_sum(dot);
        float m_new = fmaxf(m_w, sc);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __half22float2(hv[i]);
            acc_w[i * 2 + 0] = acc_w[i * 2 + 0] * alpha + p * vf.x;
            acc_w[i * 2 + 1] = acc_w[i * 2 + 1] * alpha + p * vf.y;
        }
        m_w = m_new;
    };

    for (int32_t bi = wid; bi < n_sel; bi += 8) {
        int32_t blk = __ldg(blk_row + bi);
        if (blk >= 0) {
            int32_t t0 = blk << 2;
            attend_token(t0 + 0);
            attend_token(t0 + 1);
            attend_token(t0 + 2);
            attend_token(t0 + 3);
        }
    }
    if (wid == 0) {
        for (int32_t dt = 0; dt < tail_len; ++dt) {
            attend_token(tail_start + dt);
        }
    }

    __shared__ float sh_m[8], sh_l[8], sh_acc[8][256];
    if (lane == 0) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_acc[wid][lane * 8 + i] = acc_w[i];
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
    float l_all = 0.0f, acc_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) {
            float a = expf(sh_m[w] - m_all);
            l_all += sh_l[w] * a;
            acc_all += sh_acc[w][tid] * a;
        }
    }
    float gv = __half2float(gate_in[((size_t)qi * num_q_heads + qh) * 256 + tid]);
    attn_out[((size_t)qi * num_q_heads + qh) * 256 + tid] = __float2half((acc_all / fmaxf(l_all, 1e-20f)) / (1.0f + expf(-gv)));
}

extern "C" {
v100_status_t v100_sm70_qsa_prep_qk_prefill_f16(
    const void* qk_in, const void* q_norm_w, const void* k_norm_w,
    void* q_out, void* block_k_cache,
    int32_t S, int32_t pos_off, float theta, float eps, void* st
) {
    cudaStream_t s = static_cast<cudaStream_t>(st);
    sm70_qsa_prep_q_kernel<<<dim3(4, S), 128, 0, s>>>(
        (const __half*)qk_in, (const __half*)q_norm_w, (__half*)q_out, S, pos_off, theta, eps);
    int32_t nb = S >> 2;
    if (nb > 0) {
        sm70_qsa_prep_block_k_kernel<<<nb, 128, 0, s>>>(
            (const __half*)qk_in, (const __half*)k_norm_w, (__half*)block_k_cache, nb, pos_off, theta, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qsa_topk512_radix_f16(
    const void* scores_4h, int32_t* top_blocks,
    int32_t sub_c, int32_t stride_blocks, int32_t q_abs_start, void* st
) {
    sm70_qsa_topk512_radix_kernel<<<sub_c, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)scores_4h, top_blocks, sub_c, stride_blocks, q_abs_start);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qsa_gqa_prefill_sparse_gated_f16(
    const void* q_in, const void* gate_in, const void* k_cache, const void* v_cache,
    const int32_t* top_blocks, void* attn_out,
    int32_t S, int32_t pos_offset, int32_t num_q_heads, int32_t num_kv_heads, float scale, void* st
) {
    sm70_qsa_gqa_prefill_sparse_gated_kernel<<<dim3(num_q_heads, S), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_in, (const __half*)gate_in, (const __half*)k_cache, (const __half*)v_cache,
        top_blocks, (__half*)attn_out, S, pos_offset, num_q_heads, num_kv_heads, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* ==========================================================================
 * 2. Coalesced SMEM-Tiled AWQ-g32 Dequant (Fused Gate+Up) + Split-SwiGLU
 *    + Vectorized 128-bit Gather
 * ========================================================================== */
__global__ void sm70_awq_g32_dequant_fast_nk_kernel(
    const uint32_t* __restrict__ qweight0,
    const uint32_t* __restrict__ qzeros0,
    const __half* __restrict__ scales0,
    const uint32_t* __restrict__ qweight1,
    const uint32_t* __restrict__ qzeros1,
    const __half* __restrict__ scales1,
    __half* __restrict__ w_nk_out,
    int32_t K, int32_t N
) {
    const int32_t which = blockIdx.z; /* 0 = gate/single, 1 = up */
    const uint32_t* qw_ptr = (which == 0) ? qweight0 : qweight1;
    const uint32_t* qz_ptr = (which == 0) ? qzeros0  : qzeros1;
    const __half*   sc_ptr = (which == 0) ? scales0  : scales1;
    __half* out_base = w_nk_out + (size_t)which * N * K;

    const int32_t n_tile = blockIdx.x; /* 0..N/32 - 1 */
    const int32_t g      = blockIdx.y; /* 0..K/32 - 1 (exact AWQ group!) */
    const int32_t tid    = threadIdx.x; /* 0..127 */
    const int32_t tx     = tid & 3;     /* 0..3 -> 4 packs = 32 cols */
    const int32_t ty     = tid >> 2;    /* 0..31 -> 32 k rows in group g */
    const int32_t n_packs = N >> 3;
    const int32_t n_pack = n_tile * 4 + tx;
    const int32_t k_idx  = g * 32 + ty;

    __shared__ uint32_t sh_qz[4];
    __shared__ float sh_sc[32];
    __shared__ __half sh_tile[32][33];

    if (ty == 0) sh_qz[tx] = __ldg(&qz_ptr[(size_t)g * n_packs + n_pack]);
    if (tid < 32) sh_sc[tid] = __half2float(__ldg(&sc_ptr[(size_t)g * N + n_tile * 32 + tid]));
    __syncthreads();

    uint32_t qw = __ldg(&qw_ptr[(size_t)k_idx * n_packs + n_pack]);
    uint32_t qz = sh_qz[tx];
    int32_t n_loc = tx << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t sh = awq_gemm_shift(j);
        float q = (float)((qw >> sh) & 0xFu);
        float z = (float)((qz >> sh) & 0xFu);
        sh_tile[n_loc + j][ty] = __float2half((q - z) * sh_sc[n_loc + j]);
    }
    __syncthreads();

    /* Coalesced 128-bit uint4 stores: 32 rows x 4 segments of 8 halfs */
    const int32_t row = tid >> 2;  /* 0..31 */
    const int32_t seg = tid & 3;   /* 0..3 -> k_local = seg*8 */
    __half tmp[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) tmp[i] = sh_tile[row][seg * 8 + i];
    *reinterpret_cast<uint4*>(out_base + (size_t)(n_tile * 32 + row) * K + (g * 32 + seg * 8)) =
        *reinterpret_cast<const uint4*>(tmp);
}

__global__ void sm70_swiglu_split_f16_kernel(
    const __half* __restrict__ gu_in, /* [M, 2*N] */
    __half* __restrict__ out,         /* [M, N] */
    int32_t M, int32_t N
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t r = blockIdx.y;
    if (i >= N || r >= M) return;
    float g = __half2float(gu_in[(size_t)r * (2 * N) + i]);
    float u = __half2float(gu_in[(size_t)r * (2 * N) + N + i]);
    out[(size_t)r * N + i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void sm70_gather_rows_vec_f16_kernel(
    const __half* __restrict__ x_in, const int32_t* __restrict__ idx,
    __half* __restrict__ x_out, int32_t M_e, int32_t H
) {
    int32_t vec_i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y;
    int32_t H8 = H >> 3;
    if (vec_i >= H8 || row >= M_e) return;
    int32_t src_row = idx[row];
    reinterpret_cast<uint4*>(x_out + (size_t)row * H)[vec_i] =
        __ldg(reinterpret_cast<const uint4*>(x_in + (size_t)src_row * H) + vec_i);
}

/* ==========================================================================
 * 3. Dynamic INT8 KV Cache (1M tokens = 6.05 GiB/GPU!) + QSA Sparse & Dense
 * ========================================================================== */
__global__ void sm70_qwen4_gqa_prep_kv_int8_prefill_kernel(
    const __half* __restrict__ q_proj_out,  /* [S, nqh * 512] */
    const __half* __restrict__ k_proj_out,  /* [S, nkvh * 256] */
    const __half* __restrict__ v_proj_out,  /* [S, nkvh * 256] */
    const __half* __restrict__ q_norm_w,    /* [256] GemmaRMSNorm */
    const __half* __restrict__ k_norm_w,    /* [256] GemmaRMSNorm */
    __half* __restrict__ q_out,             /* [S, nqh * 256] */
    __half* __restrict__ gate_out,          /* [S, nqh * 256] */
    int8_t* __restrict__ k_cache_i8,        /* [max_seq, nkvh * 256] */
    int8_t* __restrict__ v_cache_i8,        /* [max_seq, nkvh * 256] */
    __half* __restrict__ k_scale_f16,       /* [max_seq, nkvh] */
    __half* __restrict__ v_scale_f16,       /* [max_seq, nkvh] */
    int32_t S, int32_t pos_off, int32_t nqh, int32_t nkvh,
    int32_t rope_dim, float theta, float eps
) {
    const int32_t h = blockIdx.x;   /* 0..nqh+nkvh-1 */
    const int32_t t = blockIdx.y;   /* 0..S-1 */
    const int32_t d = threadIdx.x;  /* 0..255 */
    if (t >= S) return;
    const int32_t pos = pos_off + t;
    const int32_t half_r = rope_dim >> 1;
    __shared__ float sh_red[8], sh_buf[256];
    int lane = d & 31, wid = d >> 5;

    if (h < nqh) {
        const __half* base = q_proj_out + ((size_t)t * nqh + h) * 512;
        float v = __half2float(base[d]);
        gate_out[((size_t)t * nqh + h) * 256 + d] = base[256 + d];
        float sq = warp_reduce_sum(v * v);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < 8; ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        sh_buf[d] = v * sh_red[0] * (1.0f + __half2float(q_norm_w[d]));
        __syncthreads();
        float out = sh_buf[d];
        if (d < rope_dim) {
            int32_t i = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos * powf(theta, -2.0f * (float)i / (float)rope_dim);
            float c, s;
            __sincosf(ang, &s, &c);
            out = (d < half_r) ? (sh_buf[d] * c - sh_buf[d + half_r] * s) : (sh_buf[d] * c + sh_buf[i] * s);
        }
        q_out[((size_t)t * nqh + h) * 256 + d] = __float2half(out);
    } else {
        int32_t kvh = h - nqh;
        if (kvh >= nkvh) return;
        size_t kv_idx = (size_t)pos * nkvh + kvh;
        /* K: GemmaRMSNorm + RoPE + Dynamic INT8 */
        float kv = __half2float(k_proj_out[((size_t)t * nkvh + kvh) * 256 + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < 8; ++i) s += sh_red[i];
            sh_red[0] = rsqrtf(s * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        sh_buf[d] = kv * sh_red[0] * (1.0f + __half2float(k_norm_w[d]));
        __syncthreads();
        float kout = sh_buf[d];
        if (d < rope_dim) {
            int32_t i = (d < half_r) ? d : (d - half_r);
            float ang = (float)pos * powf(theta, -2.0f * (float)i / (float)rope_dim);
            float c, s;
            __sincosf(ang, &s, &c);
            kout = (d < half_r) ? (sh_buf[d] * c - sh_buf[d + half_r] * s) : (sh_buf[d] * c + sh_buf[i] * s);
        }
        float amax = fabsf(kout);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sh_red[wid] = amax;
        __syncthreads();
        if (d == 0) {
            float m = 0.0f; for (int i = 0; i < 8; ++i) m = fmaxf(m, sh_red[i]);
            float sc = fmaxf(m * (1.0f / 127.0f), 1e-8f);
            sh_red[0] = sc;
            k_scale_f16[kv_idx] = __float2half(sc);
        }
        __syncthreads();
        int32_t kq = __float2int_rn(kout / sh_red[0]);
        kq = max(-127, min(127, kq));
        k_cache_i8[kv_idx * 256 + d] = (int8_t)kq;

        /* V: Dynamic INT8 */
        float vv = __half2float(v_proj_out[((size_t)t * nkvh + kvh) * 256 + d]);
        float vamax = fabsf(vv);
        for (int off = 16; off > 0; off >>= 1) vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, off));
        if (lane == 0) sh_red[wid] = vamax;
        __syncthreads();
        if (d == 0) {
            float m = 0.0f; for (int i = 0; i < 8; ++i) m = fmaxf(m, sh_red[i]);
            float sc = fmaxf(m * (1.0f / 127.0f), 1e-8f);
            sh_red[0] = sc;
            v_scale_f16[kv_idx] = __float2half(sc);
        }
        __syncthreads();
        int32_t vq = __float2int_rn(vv / sh_red[0]);
        vq = max(-127, min(127, vq));
        v_cache_i8[kv_idx * 256 + d] = (int8_t)vq;
    }
}

__global__ void sm70_qsa_gqa_prefill_sparse_int8_gated_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __half* __restrict__ k_scale_f16,
    const __half* __restrict__ v_scale_f16,
    const int32_t* __restrict__ top_blocks,
    __half* __restrict__ attn_out,
    int32_t S, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t qi = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qh >= num_q_heads || qi >= S) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const int32_t abs_pos = pos_offset + qi;
    const int32_t n_vis_blocks = (abs_pos + 1) >> 2;
    const int32_t n_sel = (n_vis_blocks < 512) ? n_vis_blocks : 512;
    const int32_t tail_start = n_vis_blocks << 2;
    const int32_t tail_len = (abs_pos + 1) - tail_start;

    float q_reg[8], acc_w[8];
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)qi * num_q_heads + qh) * 256 + lane * 8));
    const __half2* hq = reinterpret_cast<const __half2*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hq[i]);
        q_reg[i * 2 + 0] = f.x * scale;
        q_reg[i * 2 + 1] = f.y * scale;
        acc_w[i * 2 + 0] = 0.0f;
        acc_w[i * 2 + 1] = 0.0f;
    }
    float m_w = -1e30f, l_w = 0.0f;
    const int32_t* blk_row = top_blocks ? (top_blocks + (size_t)qi * 512) : nullptr;
    auto attend_token = [&](int32_t kv_pos) {
        size_t kv_idx = (size_t)kv_pos * num_kv_heads + kvh;
        size_t off = kv_idx * 256 + lane * 8;
        int2 ki = __ldg(reinterpret_cast<const int2*>(k_cache_i8 + off));
        int2 vi = __ldg(reinterpret_cast<const int2*>(v_cache_i8 + off));
        float ks = __half2float(__ldg(k_scale_f16 + kv_idx));
        float vs = __half2float(__ldg(v_scale_f16 + kv_idx));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ki);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vi);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += q_reg[i] * (float)kb[i];
        float sc = warp_reduce_sum(dot) * ks;
        float m_new = fmaxf(m_w, sc);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(sc - m_new);
        float p_vs = p * vs;
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_w[i] = acc_w[i] * alpha + p_vs * (float)vb[i];
        m_w = m_new;
    };

    if (blk_row != nullptr) {
        for (int32_t bi = wid; bi < n_sel; bi += 8) {
            int32_t blk = __ldg(blk_row + bi);
            if (blk >= 0) {
                int32_t t0 = blk << 2;
                attend_token(t0 + 0);
                attend_token(t0 + 1);
                attend_token(t0 + 2);
                attend_token(t0 + 3);
            }
        }
        if (wid == 0) {
            for (int32_t dt = 0; dt < tail_len; ++dt) attend_token(tail_start + dt);
        }
    } else {
        /* Dense causal over 0..abs_pos (used for first <=2048 tokens or dense decode) */
        for (int32_t kv_pos = wid; kv_pos <= abs_pos; kv_pos += 8) {
            attend_token(kv_pos);
        }
    }

    __shared__ float sh_m[8], sh_l[8], sh_acc[8][256];
    if (lane == 0) { sh_m[wid] = m_w; sh_l[wid] = l_w; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_acc[wid][lane * 8 + i] = acc_w[i];
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
    float l_all = 0.0f, acc_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) {
            float a = expf(sh_m[w] - m_all);
            l_all += sh_l[w] * a;
            acc_all += sh_acc[w][tid] * a;
        }
    }
    float gv = __half2float(gate_in[((size_t)qi * num_q_heads + qh) * 256 + tid]);
    attn_out[((size_t)qi * num_q_heads + qh) * 256 + tid] = __float2half((acc_all / fmaxf(l_all, 1e-20f)) / (1.0f + expf(-gv)));
}

extern "C" {
v100_status_t v100_sm70_awq_g32_dequant_fast_nk_f16(
    const uint32_t* qw, const uint32_t* qz, const void* sc, void* out, int32_t K, int32_t N, void* st
) {
    dim3 g(N / 32, K / 32, 1);
    sm70_awq_g32_dequant_fast_nk_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        qw, qz, (const __half*)sc, nullptr, nullptr, nullptr, (__half*)out, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_awq_g32_dequant_gate_up_fast_nk_f16(
    const uint32_t* gqw, const uint32_t* gqz, const void* gsc,
    const uint32_t* uqw, const uint32_t* uqz, const void* usc,
    void* out, int32_t K, int32_t N, void* st
) {
    dim3 g(N / 32, K / 32, 2);
    sm70_awq_g32_dequant_fast_nk_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        gqw, gqz, (const __half*)gsc, uqw, uqz, (const __half*)usc, (__half*)out, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_swiglu_split_f16(const void* gu_in, void* out, int32_t M, int32_t N, void* st) {
    dim3 g((N + 255) / 256, M);
    sm70_swiglu_split_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gu_in, (__half*)out, M, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gather_rows_vec_f16(const void* x_in, const int32_t* idx, void* x_out, int32_t M_e, int32_t H, void* st) {
    dim3 g(((H >> 3) + 255) / 256, M_e);
    sm70_gather_rows_vec_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_in, idx, (__half*)x_out, M_e, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_gqa_prep_kv_int8_prefill_f16(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc_i8, void* vc_i8, void* ks_f16, void* vs_f16,
    int32_t S, int32_t pos_off, int32_t nqh, int32_t nkvh, int32_t rdim, float theta, float eps, void* st
) {
    dim3 g(nqh + nkvh, S);
    sm70_qwen4_gqa_prep_kv_int8_prefill_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (int8_t*)kc_i8, (int8_t*)vc_i8, (__half*)ks_f16, (__half*)vs_f16,
        S, pos_off, nqh, nkvh, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qsa_gqa_prefill_sparse_int8_gated_f16(
    const void* q_in, const void* gate_in, const void* kc_i8, const void* vc_i8,
    const void* ks_f16, const void* vs_f16, const int32_t* top_blocks, void* attn_out,
    int32_t S, int32_t pos_offset, int32_t num_q_heads, int32_t num_kv_heads, float scale, void* st
) {
    sm70_qsa_gqa_prefill_sparse_int8_gated_kernel<<<dim3(num_q_heads, S), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_in, (const __half*)gate_in, (const int8_t*)kc_i8, (const int8_t*)vc_i8,
        (const __half*)ks_f16, (const __half*)vs_f16, top_blocks, (__half*)attn_out,
        S, pos_offset, num_q_heads, num_kv_heads, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* ==========================================================================
 * 4. 6-Head Fused QSA Sparse INT8 GQA (6x less HBM KV traffic!)
 *    + 128-bit Vectorized HC + Fused P2P128 AllReduce + HC-Inject
 * ========================================================================== */
/* Zero-spill 2-Head Fused Block-4 Online-Softmax Sparse INT8 GQA (3 blocks x 2 heads = 6 heads!) */
__global__ void sm70_qsa_gqa_prefill_sparse_int8_6h_gated_kernel(
    const __half* __restrict__ q_in,        /* [S, 6, 256] */
    const __half* __restrict__ gate_in,     /* [S, 6, 256] */
    const int8_t* __restrict__ k_cache_i8,  /* [max_seq, 256] */
    const int8_t* __restrict__ v_cache_i8,  /* [max_seq, 256] */
    const __half* __restrict__ k_scale_f16, /* [max_seq] */
    const __half* __restrict__ v_scale_f16, /* [max_seq] */
    const int32_t* __restrict__ top_blocks, /* [S, 512] or nullptr */
    __half* __restrict__ attn_out,          /* [S, 6, 256] */
    int32_t S, int32_t pos_offset, float scale
) {
    const int32_t h_pair = blockIdx.x; /* 0..2 -> heads 2*h_pair, 2*h_pair+1 */
    const int32_t qi = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    if (qi >= S || h_pair >= 3) return;
    const int32_t qh0 = h_pair * 2;
    const int32_t abs_pos = pos_offset + qi;
    const int32_t n_vis_blocks = (abs_pos + 1) >> 2;
    const int32_t n_sel = (n_vis_blocks < 512) ? n_vis_blocks : 512;
    const int32_t tail_start = n_vis_blocks << 2;
    const int32_t tail_len = (abs_pos + 1) - tail_start;

    float q0[8], q1[8], a0[8], a1[8];
    {
        uint4 qv0 = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)qi * 6 + qh0) * 256 + lane * 8));
        uint4 qv1 = __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)qi * 6 + qh0 + 1) * 256 + lane * 8));
        const __half2* h0 = reinterpret_cast<const __half2*>(&qv0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&qv1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __half22float2(h0[i]);
            float2 f1 = __half22float2(h1[i]);
            q0[i * 2 + 0] = f0.x * scale; q0[i * 2 + 1] = f0.y * scale;
            q1[i * 2 + 0] = f1.x * scale; q1[i * 2 + 1] = f1.y * scale;
            a0[i * 2 + 0] = 0.0f; a0[i * 2 + 1] = 0.0f;
            a1[i * 2 + 0] = 0.0f; a1[i * 2 + 1] = 0.0f;
        }
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    auto attend_single = [&](int32_t kv_pos) {
        size_t off = (size_t)kv_pos * 256 + lane * 8;
        int2 ki = __ldg(reinterpret_cast<const int2*>(k_cache_i8 + off));
        int2 vi = __ldg(reinterpret_cast<const int2*>(v_cache_i8 + off));
        float ks = __half2float(__ldg(k_scale_f16 + kv_pos));
        float vs = __half2float(__ldg(v_scale_f16 + kv_pos));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ki);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vi);
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float kf = (float)kb[i];
            d0 = fmaf(q0[i], kf, d0); d1 = fmaf(q1[i], kf, d1);
        }
        float s0 = warp_reduce_sum(d0) * ks;
        float s1 = warp_reduce_sum(d1) * ks;
        float mn0 = fmaxf(m0, s0); float al0 = (l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f; float p0 = __expf(s0 - mn0);
        float mn1 = fmaxf(m1, s1); float al1 = (l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f; float p1 = __expf(s1 - mn1);
        l0 = l0 * al0 + p0; m0 = mn0;
        l1 = l1 * al1 + p1; m1 = mn1;
        float pv0 = p0 * vs, pv1 = p1 * vs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float vf = (float)vb[i];
            a0[i] = fmaf(a0[i], al0, pv0 * vf);
            a1[i] = fmaf(a1[i], al1, pv1 * vf);
        }
    };

    const int32_t* blk_row = top_blocks ? (top_blocks + (size_t)qi * 512) : nullptr;
    if (blk_row != nullptr) {
        for (int32_t bi = wid; bi < n_sel; bi += 8) {
            int32_t blk = __ldg(blk_row + bi);
            if (blk >= 0) {
                int32_t t0 = blk << 2;
                float sc0[4], sc1[4], vs_b[4];
                int2 vi_b[4];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    int32_t kp = t0 + dt;
                    size_t off = (size_t)kp * 256 + lane * 8;
                    int2 ki = __ldg(reinterpret_cast<const int2*>(k_cache_i8 + off));
                    vi_b[dt] = __ldg(reinterpret_cast<const int2*>(v_cache_i8 + off));
                    float ks = __half2float(__ldg(k_scale_f16 + kp));
                    vs_b[dt] = __half2float(__ldg(v_scale_f16 + kp));
                    const int8_t* kb = reinterpret_cast<const int8_t*>(&ki);
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float kf = (float)kb[i];
                        d0 = fmaf(q0[i], kf, d0); d1 = fmaf(q1[i], kf, d1);
                    }
                    sc0[dt] = warp_reduce_sum(d0) * ks;
                    sc1[dt] = warp_reduce_sum(d1) * ks;
                }
                /* Block-4 online softmax: 1 rescale per 4 tokens (4x fewer rescales + __expf!) */
                float mb0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
                float mn0 = fmaxf(m0, mb0);
                float al0 = (l0 > 0.0f) ? __expf(m0 - mn0) : 0.0f;
                float p00 = __expf(sc0[0] - mn0), p01 = __expf(sc0[1] - mn0), p02 = __expf(sc0[2] - mn0), p03 = __expf(sc0[3] - mn0);
                l0 = l0 * al0 + (p00 + p01 + p02 + p03); m0 = mn0;
                float mb1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
                float mn1 = fmaxf(m1, mb1);
                float al1 = (l1 > 0.0f) ? __expf(m1 - mn1) : 0.0f;
                float p10 = __expf(sc1[0] - mn1), p11 = __expf(sc1[1] - mn1), p12 = __expf(sc1[2] - mn1), p13 = __expf(sc1[3] - mn1);
                l1 = l1 * al1 + (p10 + p11 + p12 + p13); m1 = mn1;
                float w0[4] = {p00 * vs_b[0], p01 * vs_b[1], p02 * vs_b[2], p03 * vs_b[3]};
                float w1[4] = {p10 * vs_b[0], p11 * vs_b[1], p12 * vs_b[2], p13 * vs_b[3]};
                const int8_t* vb0 = reinterpret_cast<const int8_t*>(&vi_b[0]);
                const int8_t* vb1 = reinterpret_cast<const int8_t*>(&vi_b[1]);
                const int8_t* vb2 = reinterpret_cast<const int8_t*>(&vi_b[2]);
                const int8_t* vb3 = reinterpret_cast<const int8_t*>(&vi_b[3]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v0 = (float)vb0[i], v1 = (float)vb1[i], v2 = (float)vb2[i], v3 = (float)vb3[i];
                    a0[i] = fmaf(a0[i], al0, fmaf(w0[0], v0, fmaf(w0[1], v1, fmaf(w0[2], v2, w0[3] * v3))));
                    a1[i] = fmaf(a1[i], al1, fmaf(w1[0], v0, fmaf(w1[1], v1, fmaf(w1[2], v2, w1[3] * v3))));
                }
            }
        }
        if (wid == 0) {
            for (int32_t dt = 0; dt < tail_len; ++dt) attend_single(tail_start + dt);
        }
    } else {
        for (int32_t kv_pos = wid; kv_pos <= abs_pos; kv_pos += 8) attend_single(kv_pos);
    }

    __shared__ float sh_m[8], sh_l[8], sh_acc[8][256];
    /* Merge head 0 */
    if (lane == 0) { sh_m[wid] = m0; sh_l[wid] = l0; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_acc[wid][lane * 8 + i] = a0[i];
    __syncthreads();
    {
        float ma = -1e30f; for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) ma = fmaxf(ma, sh_m[w]);
        float la = 0.0f, aa = 0.0f;
        for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) { float a = __expf(sh_m[w] - ma); la += sh_l[w] * a; aa += sh_acc[w][tid] * a; }
        float gv = __half2float(gate_in[((size_t)qi * 6 + qh0) * 256 + tid]);
        attn_out[((size_t)qi * 6 + qh0) * 256 + tid] = __float2half((aa / fmaxf(la, 1e-20f)) / (1.0f + __expf(-gv)));
    }
    __syncthreads();
    /* Merge head 1 */
    if (lane == 0) { sh_m[wid] = m1; sh_l[wid] = l1; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_acc[wid][lane * 8 + i] = a1[i];
    __syncthreads();
    {
        float ma = -1e30f; for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) ma = fmaxf(ma, sh_m[w]);
        float la = 0.0f, aa = 0.0f;
        for (int w = 0; w < 8; ++w) if (sh_l[w] > 0.0f) { float a = __expf(sh_m[w] - ma); la += sh_l[w] * a; aa += sh_acc[w][tid] * a; }
        float gv = __half2float(gate_in[((size_t)qi * 6 + qh0 + 1) * 256 + tid]);
        attn_out[((size_t)qi * 6 + qh0 + 1) * 256 + tid] = __float2half((aa / fmaxf(la, 1e-20f)) / (1.0f + __expf(-gv)));
    }
}

#ifndef LUCY_I8X4_TO_H2X2_DEFINED
#define LUCY_I8X4_TO_H2X2_DEFINED
static __device__ __forceinline__ void lucy_i8x4_to_h2x2(uint32_t u4, __half2& h01, __half2& h23) {
    uint32_t x = u4 ^ 0x80808080u;
    uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140);
    uint32_t hi = __byte_perm(x, 0x64646464u, 0x4342);
    const __half2 bias = __float2half2_rn(-1152.0f);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&lo), bias);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&hi), bias);
}
#endif

__global__ void sm70_qwen4_hc_group_rmsnorm_reg128_kernel(
    const __half* __restrict__ hyper_in,
    const __half* __restrict__ hc_norm_w,
    __half* __restrict__ hyper_normed,
    int32_t M, int32_t hc_count, float eps
) {
    const int32_t s = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (s >= hc_count || m >= M) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(hyper_in + ((size_t)m * hc_count + s) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_w + (size_t)s * 2048);
    uint4* y4 = reinterpret_cast<uint4*>(hyper_normed + ((size_t)m * hc_count + s) * 2048);
    uint4 xv0 = __ldg(&x4[tid]);
    uint4 xv1 = __ldg(&x4[tid + 128]);
    const __half2* h0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&xv1);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(h0[j]), b = __half22float2(h1[j]);
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
    }
    __shared__ float sb[4];
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sb[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((sb[0] + sb[1] + sb[2] + sb[3]) * (1.0f / 2048.0f) + eps);
    uint4 wv0 = __ldg(&w4[tid]), wv1 = __ldg(&w4[tid + 128]);
    const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
    const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
    uint4 ov0, ov1;
    __half2* oh0 = reinterpret_cast<__half2*>(&ov0);
    __half2* oh1 = reinterpret_cast<__half2*>(&ov1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(h0[j]), wa = __half22float2(wh0[j]);
        float2 b = __half22float2(h1[j]), wb = __half22float2(wh1[j]);
        oh0[j] = __floats2half2_rn(a.x * inv * (1.0f + wa.x), a.y * inv * (1.0f + wa.y));
        oh1[j] = __floats2half2_rn(b.x * inv * (1.0f + wb.x), b.y * inv * (1.0f + wb.y));
    }
    y4[tid] = ov0;
    y4[tid + 128] = ov1;
}

__global__ void sm70_qwen4_hc_group_rmsnorm_vec_kernel(
    const __half* __restrict__ hyper_in,
    const __half* __restrict__ hc_norm_w,
    __half* __restrict__ hyper_normed,
    int32_t M, int32_t hc_count, int32_t H, float eps
) {
    const int32_t s = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (s >= hc_count || m >= M) return;
    const int32_t H8 = H >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(hyper_in + ((size_t)m * hc_count + s) * H);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_w + (size_t)s * H);
    uint4* y4 = reinterpret_cast<uint4*>(hyper_normed + ((size_t)m * hc_count + s) * H);
    float ss = 0.0f;
    for (int32_t i = tid; i < H8; i += 256) {
        uint4 xv = __ldg(&x4[i]);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xh[j]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }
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
    for (int32_t i = tid; i < H8; i += 256) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldg(&w4[i]);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            oh[j] = __floats2half2_rn(xf.x * inv * (1.0f + wf.x), xf.y * inv * (1.0f + wf.y));
        }
        y4[i] = ov;
    }
}

__global__ void sm70_qwen4_hc_mix_vec_kernel(
    const __half* __restrict__ hyper_normed,
    const __half* __restrict__ mix_logits,
    __half* __restrict__ mixed_out,
    int32_t M, int32_t H
) {
    const int32_t v_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t H8 = H >> 3;
    if (v_idx >= H8 || m >= M) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = ((size_t)m * 4 + s) * H8 + v_idx;
        uint4 hv = __ldg(reinterpret_cast<const uint4*>(hyper_normed) + off);
        uint4 mv = __ldg(reinterpret_cast<const uint4*>(mix_logits) + off);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        const __half2* mh = reinterpret_cast<const __half2*>(&mv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __half22float2(hh[j]);
            float2 mf = __half22float2(mh[j]);
            acc[j * 2 + 0] = fmaf(1.0f / (1.0f + __expf(-mf.x)), hf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(1.0f / (1.0f + __expf(-mf.y)), hf.y, acc[j * 2 + 1]);
        }
    }
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        oh[j] = __floats2half2_rn(acc[j * 2 + 0] * 0.25f, acc[j * 2 + 1] * 0.25f);
    }
    reinterpret_cast<uint4*>(mixed_out)[(size_t)m * H8 + v_idx] = ov;
}

__global__ void sm70_p2p_reduce_hc_inject_uint4_kernel(
    const __half* const* __restrict__ srcs,
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    int32_t M, int32_t H, int32_t world_size
) {
    const int32_t v_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t H8 = H >> 3;
    if (v_idx >= H8 || m >= M) return;
    const size_t flat_u4 = (size_t)m * H8 + v_idx;
    float bo[8] = {0,0,0,0,0,0,0,0};
    for (int r = 0; r < world_size; ++r) {
        uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(srcs[r]) + flat_u4);
        const __half2* ph = reinterpret_cast<const __half2*>(&pv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(ph[j]);
            bo[j * 2 + 0] += f.x;
            bo[j * 2 + 1] += f.y;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float rw = __half2float(__ldg(&inject_raw[(size_t)m * 4 + s])) * 0.25f;
        float iw = 2.0f / (1.0f + __expf(-rw));
        size_t hoff = ((size_t)m * 4 + s) * H8 + v_idx;
        uint4 hv = reinterpret_cast<const uint4*>(hyper_io)[hoff];
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(hh[j]);
            oh[j] = __floats2half2_rn(fmaf(bo[j * 2 + 0], iw, f.x), fmaf(bo[j * 2 + 1], iw, f.y));
        }
        reinterpret_cast<uint4*>(hyper_io)[hoff] = ov;
    }
}

extern "C" {
v100_status_t v100_sm70_qsa_gqa_prefill_sparse_int8_6h_gated_f16(
    const void* q_in, const void* gate_in, const void* kc_i8, const void* vc_i8,
    const void* ks_f16, const void* vs_f16, const int32_t* top_blocks, void* attn_out,
    int32_t S, int32_t pos_offset, float scale, void* st
) {
    sm70_qsa_gqa_prefill_sparse_int8_6h_gated_kernel<<<dim3(3, S), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_in, (const __half*)gate_in, (const int8_t*)kc_i8, (const int8_t*)vc_i8,
        (const __half*)ks_f16, (const __half*)vs_f16, top_blocks, (__half*)attn_out,
        S, pos_offset, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(
    const void* hyper_in, const void* hc_norm_w, void* hyper_normed, int32_t M, int32_t hc_count, int32_t H, float eps, void* st
) {
    dim3 g(hc_count, M);
    if (H == 2048) {
        sm70_qwen4_hc_group_rmsnorm_reg128_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_in, (const __half*)hc_norm_w, (__half*)hyper_normed, M, hc_count, eps);
    } else {
        sm70_qwen4_hc_group_rmsnorm_vec_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_in, (const __half*)hc_norm_w, (__half*)hyper_normed, M, hc_count, H, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_hc_mix_vec_f16(
    const void* hn, const void* ml, void* mo, int32_t M, int32_t H, void* st
) {
    dim3 g(((H >> 3) + 255) / 256, M);
    sm70_qwen4_hc_mix_vec_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hn, (const __half*)ml, (__half*)mo, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_nvlink_allreduce_hc_inject_vec_f16(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t step_seq, int32_t M, int32_t H, int32_t rank, int32_t world_size, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int bank = step_seq & 1;
    const __half* const* srcs = reinterpret_cast<const __half* const*>(bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    dim3 g(((H >> 3) + 255) / 256, M);
    if (world_size <= 1) {
        sm70_p2p_reduce_hc_inject_uint4_kernel<<<g, 256, 0, cst>>>(
            srcs, (__half*)hyper_io, (const __half*)inject_raw, M, H, 1);
    } else if (g_lucy_ddio_mode) {
        const bool use_memops = lucy_can_use_stream_memops();
        CUdeviceptr pf[4] = {0}, pdf[4] = {0};
        if (use_memops) {
            sm60_lookup_peer_ptrs(peer_flags, world_size, pf);
            sm60_lookup_peer_ptrs(peer_done_flags, world_size, pdf);
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + bank), step_seq, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)bank * sizeof(uint32_t), step_seq, CU_STREAM_WAIT_VALUE_GEQ);
            }
        } else {
            sm60_ddio_barrier_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, step_seq, bank, rank, world_size);
        }
        sm70_p2p_reduce_hc_inject_uint4_kernel<<<g, 256, 0, cst>>>(
            srcs, (__half*)hyper_io, (const __half*)inject_raw, M, H, world_size);
        if (use_memops) {
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 2 + bank), step_seq, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pdf[p] + (size_t)bank * sizeof(uint32_t), step_seq, CU_STREAM_WAIT_VALUE_GEQ);
            }
        } else {
            sm60_ddio_barrier_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags + 2, peer_done_flags, step_seq, bank, rank, world_size);
        }
    } else {
        sm70_p2p_barrier_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, step_seq, rank, world_size);
        sm70_p2p_reduce_hc_inject_uint4_kernel<<<g, 256, 0, cst>>>(
            srcs, (__half*)hyper_io, (const __half*)inject_raw, M, H, world_size);
        sm70_p2p_barrier_kernel<<<1, 32, 0, cst>>>(local_flags + 2, peer_done_flags, step_seq, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* ==========================================================================
 * 5. 2D-Parallel Conv1d+SiLU Prefill (100% SM Saturation) + Fast GDN a/b Act
 * ========================================================================== */
__global__ void sm70_gdn_conv1d_silu_prefill_2d_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_state_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    int32_t S, int32_t C
) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t t0 = blockIdx.y * 32;
    if (c >= C || t0 >= S) return;
    const __half* w = conv_w + (size_t)c * 4;
    const float w0 = __half2float(__ldg(&w[0]));
    const float w1 = __half2float(__ldg(&w[1]));
    const float w2 = __half2float(__ldg(&w[2]));
    const float w3 = __half2float(__ldg(&w[3]));
    const __half* st = conv_state_in + (size_t)c * 3;
    auto get_x = [&](int32_t idx) -> float {
        if (idx < 0) return __half2float(__ldg(&st[idx + 3]));
        return __half2float(__ldg(&qkv_in[(size_t)idx * C + c]));
    };
    float s0 = get_x(t0 - 3);
    float s1 = get_x(t0 - 2);
    float s2 = get_x(t0 - 1);
    int32_t t_end = min(S, t0 + 32);
    for (int32_t t = t0; t < t_end; ++t) {
        float s3 = __half2float(__ldg(&qkv_in[(size_t)t * C + c]));
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
        qkv_out[(size_t)t * C + c] = __float2half(acc / (1.0f + __expf(-acc)));
        s0 = s1; s1 = s2; s2 = s3;
    }
}

__global__ void sm70_gdn_conv1d_save_state_kernel(
    const __half* __restrict__ qkv_in,
    __half* __restrict__ conv_state,
    int32_t S, int32_t C
) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __half* st = conv_state + (size_t)c * 3;
    if (S >= 3) {
        st[0] = qkv_in[(size_t)(S - 3) * C + c];
        st[1] = qkv_in[(size_t)(S - 2) * C + c];
        st[2] = qkv_in[(size_t)(S - 1) * C + c];
    }
}

__global__ void sm70_gdn_ab_act_kernel(
    const __half* __restrict__ a_in,
    const __half* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ dec_out,
    float* __restrict__ beta_out,
    int32_t S, int32_t nvh
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * nvh) return;
    const int32_t h = idx % nvh;
    float a = __half2float(a_in[idx]);
    float bv = __half2float(b_in[idx]);
    float xsp = a + dt_bias[h];
    float sp = (xsp > 20.0f) ? xsp : log1pf(__expf(xsp));
    dec_out[idx] = __expf(-__expf(A_log[h]) * sp);
    beta_out[idx] = 1.0f / (1.0f + __expf(-bv));
}

extern "C" {
v100_status_t v100_sm70_gdn_conv1d_silu_prefill_2d_f16(
    const void* qkv_in, void* conv_state, const void* conv_w, void* qkv_out, int32_t S, int32_t C, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 g((C + 255) / 256, (S + 31) / 32);
    sm70_gdn_conv1d_silu_prefill_2d_kernel<<<g, 256, 0, cst>>>(
        (const __half*)qkv_in, (const __half*)conv_state, (const __half*)conv_w, (__half*)qkv_out, S, C);
    sm70_gdn_conv1d_save_state_kernel<<<(C + 255) / 256, 256, 0, cst>>>(
        (const __half*)qkv_in, (__half*)conv_state, S, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_ab_act_f16(
    const void* a_in, const void* b_in, const float* A_log, const float* dt_bias,
    float* dec_out, float* beta_out, int32_t S, int32_t nvh, void* st
) {
    int32_t n = S * nvh;
    sm70_gdn_ab_act_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)a_in, (const __half*)b_in, A_log, dt_bias, dec_out, beta_out, S, nvh);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* ==========================================================================
 * 6. Zero-Quant Small-M (M=1..8) Decode/Verify Fused Kernels:
 *    - Fused hc_up + sigmoid + hc_mix (W-reuse across M=1..8, zero d_hc_ml!)
 *    - Fused Shared Expert gate+up+SwiGLU (W-reuse across M=1..8)
 * ========================================================================== */
template <int TM>
__global__ void sm70_qwen4_hc_up_mix_multim_kernel(
    const __half* __restrict__ hnorm,     /* [M, 4, 2560] */
    const __half* __restrict__ hc_lr,     /* [M, 320] */
    const __half* __restrict__ up_w,      /* [10240, 320] */
    __half* __restrict__ mixed_out        /* [M, 2560] */
) {
    __shared__ float s_lr[TM][320];
    const int tid = threadIdx.x + threadIdx.y * 32; /* 0..127 */
    for (int idx = tid; idx < TM * 320; idx += 128) {
        s_lr[idx / 320][idx % 320] = __half2float(hc_lr[idx]);
    }
    __syncthreads();
    const int d = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (d >= 2560) return;
    float mixed[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) mixed[m] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4* w4 = reinterpret_cast<const uint4*>(up_w + ((size_t)s * 2560 + d) * 320);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        for (int i = lane; i < 40; i += 32) {
            uint4 wv = __ldg(&w4[i]);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(wh[j]);
                wf[j * 2 + 0] = f.x; wf[j * 2 + 1] = f.y;
            }
            int base = i << 3;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(s_lr[m][base + j], wf[j], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float a = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                float g = 1.0f / (1.0f + __expf(-a));
                mixed[m] = fmaf(g, __half2float(hnorm[((size_t)m * 4 + s) * 2560 + d]), mixed[m]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) mixed_out[(size_t)m * 2560 + d] = __float2half(mixed[m] * 0.25f);
    }
}

template <int TM>
__global__ void sm70_qwen4_shared_gate_up_swiglu_multim_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    __half* __restrict__ out,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k8 = K >> 3;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + (size_t)n * K);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + (size_t)n * K);
    float ga[TM], ua[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (int32_t i = lane; i < k8; i += 32) {
        uint4 gv = __ldg(&wg4[i]);
        uint4 uv = __ldg(&wu4[i]);
        const __half2* gh = reinterpret_cast<const __half2*>(&gv);
        const __half2* uh = reinterpret_cast<const __half2*>(&uv);
        float gf[8], uf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __half22float2(gh[j]);
            float2 fu = __half22float2(uh[j]);
            gf[j * 2 + 0] = fg.x; gf[j * 2 + 1] = fg.y;
            uf[j * 2 + 0] = fu.x; uf[j * 2 + 1] = fu.y;
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __half22float2(xh[j]);
                ga[m] = fmaf(fx.x, gf[j * 2 + 0], fmaf(fx.y, gf[j * 2 + 1], ga[m]));
                ua[m] = fmaf(fx.x, uf[j * 2 + 0], fmaf(fx.y, uf[j * 2 + 1], ua[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = warp_reduce_sum(ga[m]);
        float u = warp_reduce_sum(ua[m]);
        if (lane == 0) out[(size_t)m * N + n] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}

extern "C" {
v100_status_t v100_sm70_qwen4_hc_up_mix_multim_f16(
    const void* hnorm, const void* hc_lr, const void* up_w, void* mixed_out, int32_t M, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4);
    dim3 g(2560 / 4, 1);
    switch (M) {
        case 1: sm70_qwen4_hc_up_mix_multim_kernel<1><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 2: sm70_qwen4_hc_up_mix_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 3: sm70_qwen4_hc_up_mix_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 4: sm70_qwen4_hc_up_mix_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 5: sm70_qwen4_hc_up_mix_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 6: sm70_qwen4_hc_up_mix_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 7: sm70_qwen4_hc_up_mix_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        case 8: sm70_qwen4_hc_up_mix_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const __half*)up_w, (__half*)mixed_out); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_shared_gate_up_swiglu_multim_f16(
    const void* x, const void* wg, const void* wu, void* out, int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, 1);
    switch (M) {
        case 1: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 2: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 3: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 4: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 5: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 6: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 7: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        case 8: sm70_qwen4_shared_gate_up_swiglu_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const __half*)wg, (const __half*)wu, (__half*)out, N, K); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* ==========================================================================
 * 7. Lossless-Grade In-Memory W8A16 (Per-Row INT8) Dense + HC + Shared Kernels
 *    (Zero disk modification, 2x less HBM2 bandwidth for M=1..8 decode/verify!)
 * ========================================================================== */
template <int TM, bool F32_OUT = false>
__global__ void sm70_w8a16_gemv_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    void* __restrict__ y_void,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_i8 + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k16; i += 32) {
        uint4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xptr);
        }
    }
    const float sc = __half2float(__ldg(&w_sc[n])) * 16.0f;
#else
    for (int32_t i = lane; i < k16; i += 32) {
        uint4 wi = lucy_ld_w_u4(&w16[i]);
        uint32_t ws[4] = {wi.x, wi.y, wi.z, wi.w};
        float2 fw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1;
            lucy_i8x4_to_h2x2(ws[j], h0, h1);
            fw[j * 2 + 0] = __half22float2(h0);
            fw[j * 2 + 1] = __half22float2(h1);
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xptr[0]);
            uint4 xv1 = __ldg(&xptr[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh0[j]);
                acc[m] = fmaf(xf.x, fw[j].x, fmaf(xf.y, fw[j].y, acc[m]));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh1[j]);
                acc[m] = fmaf(xf.x, fw[4 + j].x, fmaf(xf.y, fw[4 + j].y, acc[m]));
            }
        }
    }
    const float sc = __half2float(__ldg(&w_sc[n]));
#endif
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (F32_OUT) reinterpret_cast<float*>(y_void)[(size_t)m * N + n] = v;
            else reinterpret_cast<__half*>(y_void)[(size_t)m * N + n] = __float2half(v);
        }
    }
}

template <int TM>
__global__ void sm70_w8a16_skinny_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    __half* __restrict__ y,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x;
    if (n >= N) return;
    const int32_t tid = threadIdx.x;
    const int32_t k8 = K >> 3;
    const int2* w8 = reinterpret_cast<const int2*>(w_i8 + (size_t)n * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    for (int32_t i = tid; i < k8; i += 256) {
        int2 wi = __ldg(&w8[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = (float)wb[j];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                acc[m] = fmaf(xf.x, wf[j * 2 + 0], fmaf(xf.y, wf[j * 2 + 1], acc[m]));
            }
        }
    }
    __shared__ float sb[8];
    const int lane = tid & 31, wid = tid >> 5;
    const float sc = __half2float(__ldg(&w_sc[n]));
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) sb[wid] = v;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f; for (int w = 0; w < 8; ++w) t += sb[w];
            y[(size_t)m * N + n] = __float2half(t * sc);
        }
        __syncthreads();
    }
}

#ifdef LUCY_TARGET_SM60
__global__ void __launch_bounds__(256, 4)
sm60_w8a16_skinny_2d_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x;
    const int32_t m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int32_t m_lim = min(8, M - m0);
    const int32_t tid = threadIdx.x;
    const int32_t k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_i8 + (size_t)n * K);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int32_t i = tid; i < k16; i += 256) {
        uint4 wi = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_lim) {
                const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)(m0 + m) * K) + (i << 1);
                acc[m] += sm60_hfma2_dot16(wh, xptr);
            }
        }
    }
    __shared__ float sb[8][8];
    const int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) sb[wid][m] = v;
    }
    __syncthreads();
    if (wid == 0 && lane < m_lim) {
        float t = sb[0][lane] + sb[1][lane] + sb[2][lane] + sb[3][lane]
                + sb[4][lane] + sb[5][lane] + sb[6][lane] + sb[7][lane];
        float sc = __half2float(__ldg(&w_sc[n])) * 16.0f;
        y[(size_t)(m0 + lane) * N + n] = __float2half(t * sc);
    }
}

template <int BM>
__global__ void __launch_bounds__(128, 8)
sm60_w8a16_sx_bn32_rn2_kernel(
    const __half* __restrict__ X, const int8_t* __restrict__ W,
    const __half* __restrict__ S, __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ uint4 sX[BM][16];
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 8 + tk;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * 32 + tn;
    const int n1 = n0 + 16;
    const int m_lim = min(BM, M - m0);
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const int load_total = BM * 16;
    const bool v0 = (n0 < N), v1 = (n1 < N);
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 4, lk = idx & 15;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int k_u4 = (k0 >> 4) + tk;
        uint4 wi0 = v0 ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)n0 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        uint4 wi1 = v1 ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)n1 * K) + k_u4) : make_uint4(0, 0, 0, 0);
        __half2 wh0[8], wh1[8];
        sm60_i8x4_to_h2x2_div16(wi0.x, wh0[0], wh0[1]); sm60_i8x4_to_h2x2_div16(wi0.y, wh0[2], wh0[3]);
        sm60_i8x4_to_h2x2_div16(wi0.z, wh0[4], wh0[5]); sm60_i8x4_to_h2x2_div16(wi0.w, wh0[6], wh0[7]);
        sm60_i8x4_to_h2x2_div16(wi1.x, wh1[0], wh1[1]); sm60_i8x4_to_h2x2_div16(wi1.y, wh1[2], wh1[3]);
        sm60_i8x4_to_h2x2_div16(wi1.z, wh1[4], wh1[5]); sm60_i8x4_to_h2x2_div16(wi1.w, wh1[6], wh1[7]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0 = __hmul2(wh0[0], xh0[0]), h1 = __hmul2(wh1[0], xh0[0]);
            h0 = __hfma2(wh0[1], xh0[1], h0); h1 = __hfma2(wh1[1], xh0[1], h1);
            h0 = __hfma2(wh0[2], xh0[2], h0); h1 = __hfma2(wh1[2], xh0[2], h1);
            h0 = __hfma2(wh0[3], xh0[3], h0); h1 = __hfma2(wh1[3], xh0[3], h1);
            h0 = __hfma2(wh0[4], xh1[0], h0); h1 = __hfma2(wh1[4], xh1[0], h1);
            h0 = __hfma2(wh0[5], xh1[1], h0); h1 = __hfma2(wh1[5], xh1[1], h1);
            h0 = __hfma2(wh0[6], xh1[2], h0); h1 = __hfma2(wh1[6], xh1[2], h1);
            h0 = __hfma2(wh0[7], xh1[3], h0); h1 = __hfma2(wh1[7], xh1[3], h1);
            float2 f0 = __half22float2(h0); float2 f1 = __half22float2(h1);
            acc0[m] += f0.x + f0.y; acc1[m] += f1.x + f1.y;
        }
        __syncthreads();
    }
    if (v0) {
        float sc = __half2float(__ldg(&S[n0])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc0[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) Y[(size_t)(m0 + m) * N + n0] = __float2half(v * sc);
        }
    }
    if (v1) {
        float sc = __half2float(__ldg(&S[n1])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = acc1[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) Y[(size_t)(m0 + m) * N + n1] = __float2half(v * sc);
        }
    }
}

__global__ void __launch_bounds__(32, 16)
sm60_w8a16_outer_16x32_w1_kernel(
    const __half* __restrict__ X, const int8_t* __restrict__ W,
    const __half* __restrict__ S, __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ __half sX[32][18];
    __shared__ __half sW[32][36];
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 32;
    float cf[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) cf[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            int lm = tid >> 1, lk = (tid & 1) << 4;
            if (m0 + lm < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0 + lk);
                uint4 xv0 = __ldg(xp + 0), xv1 = __ldg(xp + 1);
                const __half* h0 = reinterpret_cast<const __half*>(&xv0);
                const __half* h1 = reinterpret_cast<const __half*>(&xv1);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) { sX[lk + kk][lm] = h0[kk]; sX[lk + 8 + kk][lm] = h1[kk]; }
            } else {
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) sX[lk + kk][lm] = __float2half(0.0f);
            }
        }
        {
            int ln = tid;
            if (n0 + ln < N) {
                const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)(n0 + ln) * K + k0);
                uint4 w0 = __ldg(wp + 0), w1 = __ldg(wp + 1);
                __half2 wh[8];
                sm60_i8x4_to_h2x2_div16(w0.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(w0.y, wh[2], wh[3]);
                sm60_i8x4_to_h2x2_div16(w0.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(w0.w, wh[6], wh[7]);
                const __half* h0 = reinterpret_cast<const __half*>(wh);
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) sW[kk][ln] = h0[kk];
                sm60_i8x4_to_h2x2_div16(w1.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(w1.y, wh[2], wh[3]);
                sm60_i8x4_to_h2x2_div16(w1.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(w1.w, wh[6], wh[7]);
                const __half* h1 = reinterpret_cast<const __half*>(wh);
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) sW[16 + kk][ln] = h1[kk];
            } else {
                #pragma unroll
                for (int kk = 0; kk < 32; ++kk) sW[kk][ln] = __float2half(0.0f);
            }
        }
        __syncwarp();
        __half2 ch[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { ch[i][0] = __float2half2_rn(0.0f); ch[i][1] = __float2half2_rn(0.0f); }
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const __half2* wp = reinterpret_cast<const __half2*>(&sW[kk][tx * 4]);
            __half2 w0 = wp[0], w1 = wp[1];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 xv = __half2half2(sX[kk][ty * 4 + i]);
                ch[i][0] = __hfma2(xv, w0, ch[i][0]);
                ch[i][1] = __hfma2(xv, w1, ch[i][1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __half22float2(ch[i][0]); float2 f1 = __half22float2(ch[i][1]);
            cf[i][0] += f0.x; cf[i][1] += f0.y; cf[i][2] += f1.x; cf[i][3] += f1.y;
        }
        __syncwarp();
    }
    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; sc[j] = (n < N) ? (__half2float(__ldg(&S[n])) * 16.0f) : 0.0f; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m0 + ty * 4 + i;
        if (m < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; if (n < N) Y[(size_t)m * N + n] = __float2half(cf[i][j] * sc[j]); }
        }
    }
}

__global__ void __launch_bounds__(64, 12)
sm60_w8a16_outer_32x32_t64_kernel(
    const __half* __restrict__ X, const int8_t* __restrict__ W,
    const __half* __restrict__ S, __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ __half sX[32][34];
    __shared__ __half sW[32][36];
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
    float cf[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) cf[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            int lm = tid >> 1, lk = (tid & 1) << 4;
            if (m0 + lm < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0 + lk);
                uint4 xv0 = __ldg(xp + 0), xv1 = __ldg(xp + 1);
                const __half* h0 = reinterpret_cast<const __half*>(&xv0);
                const __half* h1 = reinterpret_cast<const __half*>(&xv1);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) { sX[lk + kk][lm] = h0[kk]; sX[lk + 8 + kk][lm] = h1[kk]; }
            } else {
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) sX[lk + kk][lm] = __float2half(0.0f);
            }
        }
        {
            int ln = tid >> 1, lk = (tid & 1) << 4;
            uint4 wi = (n0 + ln < N) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + ln) * K + k0 + lk)) : make_uint4(0, 0, 0, 0);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
            const __half* wh1 = reinterpret_cast<const __half*>(wh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) sW[lk + kk][ln] = wh1[kk];
        }
        __syncthreads();
        __half2 ch[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { ch[i][0] = __float2half2_rn(0.0f); ch[i][1] = __float2half2_rn(0.0f); }
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const __half2* wp = reinterpret_cast<const __half2*>(&sW[kk][tx * 4]);
            __half2 w0 = wp[0], w1 = wp[1];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 xv = __half2half2(sX[kk][ty * 4 + i]);
                ch[i][0] = __hfma2(xv, w0, ch[i][0]);
                ch[i][1] = __hfma2(xv, w1, ch[i][1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __half22float2(ch[i][0]); float2 f1 = __half22float2(ch[i][1]);
            cf[i][0] += f0.x; cf[i][1] += f0.y; cf[i][2] += f1.x; cf[i][3] += f1.y;
        }
        __syncthreads();
    }
    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; sc[j] = (n < N) ? (__half2float(__ldg(&S[n])) * 16.0f) : 0.0f; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m0 + ty * 4 + i;
        if (m < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; if (n < N) Y[(size_t)m * N + n] = __float2half(cf[i][j] * sc[j]); }
        }
    }
}

__global__ void __launch_bounds__(128, 8)
sm60_w8a16_outer_32x64_kernel(
    const __half* __restrict__ X, const int8_t* __restrict__ W,
    const __half* __restrict__ S, __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ __half sX[32][34];
    __shared__ __half sW[32][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * 32, n0 = blockIdx.x * 64;
    float cf[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) cf[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            int lm = tid >> 2, lk = (tid & 3) << 3;
            uint4 xv = (m0 + lm < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0 + lk)) : make_uint4(0, 0, 0, 0);
            const __half* xh = reinterpret_cast<const __half*>(&xv);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sX[lk + kk][lm] = xh[kk];
        }
        {
            int ln = tid >> 1, lk = (tid & 1) << 4;
            uint4 wi = (n0 + ln < N) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + ln) * K + k0 + lk)) : make_uint4(0, 0, 0, 0);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
            const __half* wh1 = reinterpret_cast<const __half*>(wh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) sW[lk + kk][ln] = wh1[kk];
        }
        __syncthreads();
        __half2 ch[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { ch[i][0] = __float2half2_rn(0.0f); ch[i][1] = __float2half2_rn(0.0f); }
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const __half2* wp = reinterpret_cast<const __half2*>(&sW[kk][tx * 4]);
            __half2 w0 = wp[0], w1 = wp[1];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 xv = __half2half2(sX[kk][ty * 4 + i]);
                ch[i][0] = __hfma2(xv, w0, ch[i][0]);
                ch[i][1] = __hfma2(xv, w1, ch[i][1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __half22float2(ch[i][0]); float2 f1 = __half22float2(ch[i][1]);
            cf[i][0] += f0.x; cf[i][1] += f0.y; cf[i][2] += f1.x; cf[i][3] += f1.y;
        }
        __syncthreads();
    }
    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; sc[j] = (n < N) ? (__half2float(__ldg(&S[n])) * 16.0f) : 0.0f; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m0 + ty * 4 + i;
        if (m < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; if (n < N) Y[(size_t)m * N + n] = __float2half(cf[i][j] * sc[j]); }
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm60_w8a16_outer_64x64_kernel(
    const __half* __restrict__ X, const int8_t* __restrict__ W,
    const __half* __restrict__ S, __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ __half sX[32][68];
    __shared__ __half sW[32][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float cf[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) cf[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            int lm = tid >> 1, lk = (tid & 1) << 4;
            if (m0 + lm < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0 + lk);
                uint4 xv0 = __ldg(xp + 0), xv1 = __ldg(xp + 1);
                const __half* h0 = reinterpret_cast<const __half*>(&xv0);
                const __half* h1 = reinterpret_cast<const __half*>(&xv1);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) { sX[lk + kk][lm] = h0[kk]; sX[lk + 8 + kk][lm] = h1[kk]; }
            } else {
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) sX[lk + kk][lm] = __float2half(0.0f);
            }
        }
        {
            int ln = tid >> 1, lk = (tid & 1) << 4;
            uint4 wi = (n0 + ln < N) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + ln) * K + k0 + lk)) : make_uint4(0, 0, 0, 0);
            __half2 wh[8];
            sm60_i8x4_to_h2x2_div16(wi.x, wh[0], wh[1]); sm60_i8x4_to_h2x2_div16(wi.y, wh[2], wh[3]);
            sm60_i8x4_to_h2x2_div16(wi.z, wh[4], wh[5]); sm60_i8x4_to_h2x2_div16(wi.w, wh[6], wh[7]);
            const __half* wh1 = reinterpret_cast<const __half*>(wh);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) sW[lk + kk][ln] = wh1[kk];
        }
        __syncthreads();
        __half2 ch[8][2];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { ch[i][0] = __float2half2_rn(0.0f); ch[i][1] = __float2half2_rn(0.0f); }
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const __half2* wp = reinterpret_cast<const __half2*>(&sW[kk][tx * 4]);
            __half2 w0 = wp[0], w1 = wp[1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 xv = __half2half2(sX[kk][ty * 8 + i]);
                ch[i][0] = __hfma2(xv, w0, ch[i][0]);
                ch[i][1] = __hfma2(xv, w1, ch[i][1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f0 = __half22float2(ch[i][0]); float2 f1 = __half22float2(ch[i][1]);
            cf[i][0] += f0.x; cf[i][1] += f0.y; cf[i][2] += f1.x; cf[i][3] += f1.y;
        }
        __syncthreads();
    }
    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; sc[j] = (n < N) ? (__half2float(__ldg(&S[n])) * 16.0f) : 0.0f; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int m = m0 + ty * 8 + i;
        if (m < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int n = n0 + tx * 4 + j; if (n < N) Y[(size_t)m * N + n] = __float2half(cf[i][j] * sc[j]); }
        }
    }
}

template <int BM, bool WITH_GS>
__global__ void __launch_bounds__(128, 6)
sm60_w8a16_shared_gu_swiglu_sx_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    const __half* __restrict__ gs_w,
    __half* __restrict__ out, __half* __restrict__ gs_out,
    int32_t M, int32_t N, int32_t K
) {
    __shared__ uint4 sX[BM][32];
    __shared__ uint4 sW_gs[32];
    const int tk = threadIdx.x, tn = threadIdx.y;
    const int tid = tn * 16 + tk;
    const int m0 = blockIdx.y * BM;
    const int m_lim = min(BM, M - m0);
    const int main_blocks = (N + 7) >> 3;
    const int load_total = BM * 32;
    if (WITH_GS && blockIdx.x == main_blocks) {
        float gacc = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 256) {
            for (int idx = tid; idx < load_total; idx += 128) {
                int lm = idx >> 5, lk = idx & 31;
                sX[lm][lk] = (lm < m_lim)
                    ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < 32) {
                sW_gs[tid] = __ldg(reinterpret_cast<const uint4*>(gs_w + k0) + tid);
            }
            __syncthreads();
            if (tn < m_lim) {
                uint4 xv0 = sX[tn][tk * 2 + 0], xv1 = sX[tn][tk * 2 + 1];
                uint4 wv0 = sW_gs[tk * 2 + 0],  wv1 = sW_gs[tk * 2 + 1];
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
                const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
                __half2 h = __hmul2(xh0[0], wh0[0]);
                h = __hfma2(xh0[1], wh0[1], h); h = __hfma2(xh0[2], wh0[2], h); h = __hfma2(xh0[3], wh0[3], h);
                h = __hfma2(xh1[0], wh1[0], h); h = __hfma2(xh1[1], wh1[1], h); h = __hfma2(xh1[2], wh1[2], h); h = __hfma2(xh1[3], wh1[3], h);
                float2 f = __half22float2(h);
                gacc += f.x + f.y;
            }
            __syncthreads();
        }
        gacc += __shfl_xor_sync(0xFFFFFFFFu, gacc, 1);
        gacc += __shfl_xor_sync(0xFFFFFFFFu, gacc, 2);
        gacc += __shfl_xor_sync(0xFFFFFFFFu, gacc, 4);
        gacc += __shfl_xor_sync(0xFFFFFFFFu, gacc, 8);
        if (tk == 0 && tn < m_lim) gs_out[m0 + tn] = __float2half(gacc);
        return;
    }
    const int n = blockIdx.x * 8 + tn;
    const bool valid = (n < N);
    float ga[BM], ua[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int idx = tid; idx < load_total; idx += 128) {
            int lm = idx >> 5, lk = idx & 31;
            sX[lm][lk] = (lm < m_lim)
                ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + lm) * K + k0) + lk)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (valid) {
            const int k_u4 = (k0 >> 4) + tk;
            uint4 gi = __ldg(reinterpret_cast<const uint4*>(wg_i8 + (size_t)n * K) + k_u4);
            uint4 ui = __ldg(reinterpret_cast<const uint4*>(wu_i8 + (size_t)n * K) + k_u4);
            __half2 gh[8], uh[8];
            sm60_i8x4_to_h2x2_div16(gi.x, gh[0], gh[1]); sm60_i8x4_to_h2x2_div16(gi.y, gh[2], gh[3]);
            sm60_i8x4_to_h2x2_div16(gi.z, gh[4], gh[5]); sm60_i8x4_to_h2x2_div16(gi.w, gh[6], gh[7]);
            sm60_i8x4_to_h2x2_div16(ui.x, uh[0], uh[1]); sm60_i8x4_to_h2x2_div16(ui.y, uh[2], uh[3]);
            sm60_i8x4_to_h2x2_div16(ui.z, uh[4], uh[5]); sm60_i8x4_to_h2x2_div16(ui.w, uh[6], uh[7]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xv0 = sX[m][tk * 2 + 0], xv1 = sX[m][tk * 2 + 1];
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 hg = __hmul2(gh[0], xh0[0]), hu = __hmul2(uh[0], xh0[0]);
                hg = __hfma2(gh[1], xh0[1], hg); hu = __hfma2(uh[1], xh0[1], hu);
                hg = __hfma2(gh[2], xh0[2], hg); hu = __hfma2(uh[2], xh0[2], hu);
                hg = __hfma2(gh[3], xh0[3], hg); hu = __hfma2(uh[3], xh0[3], hu);
                hg = __hfma2(gh[4], xh1[0], hg); hu = __hfma2(uh[4], xh1[0], hu);
                hg = __hfma2(gh[5], xh1[1], hg); hu = __hfma2(uh[5], xh1[1], hu);
                hg = __hfma2(gh[6], xh1[2], hg); hu = __hfma2(uh[6], xh1[2], hu);
                hg = __hfma2(gh[7], xh1[3], hg); hu = __hfma2(uh[7], xh1[3], hu);
                float2 fg = __half22float2(hg); float2 fu = __half22float2(hu);
                ga[m] += fg.x + fg.y; ua[m] += fu.x + fu.y;
            }
        }
        __syncthreads();
    }
    if (valid) {
        const float sg = __half2float(__ldg(&wg_sc[n])) * 16.0f;
        const float su = __half2float(__ldg(&wu_sc[n])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float g = ga[m], u = ua[m];
            g += __shfl_xor_sync(0xFFFFFFFFu, g, 1); g += __shfl_xor_sync(0xFFFFFFFFu, g, 2);
            g += __shfl_xor_sync(0xFFFFFFFFu, g, 4); g += __shfl_xor_sync(0xFFFFFFFFu, g, 8);
            u += __shfl_xor_sync(0xFFFFFFFFu, u, 1); u += __shfl_xor_sync(0xFFFFFFFFu, u, 2);
            u += __shfl_xor_sync(0xFFFFFFFFu, u, 4); u += __shfl_xor_sync(0xFFFFFFFFu, u, 8);
            if (tk == 0 && m < m_lim) {
                float gv = g * sg;
                out[(size_t)(m0 + m) * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * (u * su));
            }
        }
    }
}
#endif

template <int TM>
__global__ void sm70_w8a16_hc_up_mix_multim_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out
) {
    __shared__ float s_lr[TM][320];
    const int tid = threadIdx.x + threadIdx.y * 32;
    for (int idx = tid; idx < TM * 320; idx += 128) {
        s_lr[idx / 320][idx % 320] = __half2float(hc_lr[idx]);
    }
    __syncthreads();
    const int d = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (d >= 2560) return;
    float mixed[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) mixed[m] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = (size_t)s * 2560 + d;
        const int2* w8 = reinterpret_cast<const int2*>(up_w_i8 + row * 320);
        const float sc = __half2float(__ldg(&up_w_sc[row]));
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        for (int i = lane; i < 40; i += 32) {
            int2 wi = __ldg(&w8[i]);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = (float)wb[j];
            int base = i << 3;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(s_lr[m][base + j], wf[j], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float a = warp_reduce_sum(acc[m]) * sc;
            if (lane == 0) {
                float g = 1.0f / (1.0f + __expf(-a));
                mixed[m] = fmaf(g, __half2float(hnorm[((size_t)m * 4 + s) * 2560 + d]), mixed[m]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) mixed_out[(size_t)m * 2560 + d] = __float2half(mixed[m] * 0.25f);
    }
}

template <int TM>
__global__ void sm70_w8a16_shared_gate_up_swiglu_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    __half* __restrict__ out,
    int32_t N, int32_t K
) {
    const int32_t n = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t lane = threadIdx.x;
    if (n >= N) return;
    const int32_t k8 = K >> 3;
    const uint2* wg8 = reinterpret_cast<const uint2*>(wg_i8 + (size_t)n * K);
    const uint2* wu8 = reinterpret_cast<const uint2*>(wu_i8 + (size_t)n * K);
    float ga[TM], ua[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
#ifdef LUCY_TARGET_SM60
    for (int32_t i = lane; i < k8; i += 32) {
        uint2 gi = __ldg(&wg8[i]); uint2 ui = __ldg(&wu8[i]);
        __half2 gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3;
        sm60_i8x4_to_h2x2_div16(gi.x, gh0, gh1); sm60_i8x4_to_h2x2_div16(gi.y, gh2, gh3);
        sm60_i8x4_to_h2x2_div16(ui.x, uh0, uh1); sm60_i8x4_to_h2x2_div16(ui.y, uh2, uh3);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 hg = __hmul2(gh0, xh[0]);
            __half2 hu = __hmul2(uh0, xh[0]);
            hg = __hfma2(gh1, xh[1], hg); hu = __hfma2(uh1, xh[1], hu);
            hg = __hfma2(gh2, xh[2], hg); hu = __hfma2(uh2, xh[2], hu);
            hg = __hfma2(gh3, xh[3], hg); hu = __hfma2(uh3, xh[3], hu);
            float2 fg2 = __half22float2(hg); float2 fu2 = __half22float2(hu);
            ga[m] += fg2.x + fg2.y; ua[m] += fu2.x + fu2.y;
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n])) * 16.0f;
    const float su = __half2float(__ldg(&wu_sc[n])) * 16.0f;
#else
    for (int32_t i = lane; i < k8; i += 32) {
        uint2 gi = __ldg(&wg8[i]); uint2 ui = __ldg(&wu8[i]);
        const int8_t* gb = reinterpret_cast<const int8_t*>(&gi);
        const int8_t* ub = reinterpret_cast<const int8_t*>(&ui);
        float gf[8], uf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { gf[j] = (float)gb[j]; uf[j] = (float)ub[j]; }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __half22float2(xh[j]);
                ga[m] = fmaf(fx.x, gf[j * 2 + 0], fmaf(fx.y, gf[j * 2 + 1], ga[m]));
                ua[m] = fmaf(fx.x, uf[j * 2 + 0], fmaf(fx.y, uf[j * 2 + 1], ua[m]));
            }
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n]));
    const float su = __half2float(__ldg(&wu_sc[n]));
#endif
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = warp_reduce_sum(ga[m]) * sg;
        float u = warp_reduce_sum(ua[m]) * su;
        if (lane == 0) out[(size_t)m * N + n] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}

template <int TM>
__global__ void sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    const __half* __restrict__ gs_w,
    __half* __restrict__ out,
    __half* __restrict__ gs_out,
    int32_t N, int32_t K
) {
    const int32_t main_blocks = (N + 3) >> 2;
    const int32_t lane = threadIdx.x;
    const int32_t wid = threadIdx.y;
    if (blockIdx.x == main_blocks) {
        const int32_t tid = wid * 32 + lane;
        const int32_t k8 = K >> 3;
        const uint4* gw = reinterpret_cast<const uint4*>(gs_w);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
        for (int32_t i = tid; i < k8; i += 128) {
            uint4 wv = __ldg(&gw[i]);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 fw[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) fw[j] = __half22float2(wh[j]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx = __half22float2(xh[j]);
                    acc[m] = fmaf(fx.x, fw[j].x, fmaf(fx.y, fw[j].y, acc[m]));
                }
            }
        }
        __shared__ float sb[4][TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) sb[wid][m] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < TM) {
            gs_out[lane] = __float2half(sb[0][lane] + sb[1][lane] + sb[2][lane] + sb[3][lane]);
        }
        return;
    }
    const int32_t n = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const int32_t k8 = K >> 3;
    const uint2* wg8 = reinterpret_cast<const uint2*>(wg_i8 + (size_t)n * K);
    const uint2* wu8 = reinterpret_cast<const uint2*>(wu_i8 + (size_t)n * K);
    float ga[TM], ua[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (int32_t i = lane; i < k8; i += 32) {
        uint2 gi = __ldg(&wg8[i]); uint2 ui = __ldg(&wu8[i]);
        __half2 gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3;
#ifdef LUCY_TARGET_SM60
        sm60_i8x4_to_h2x2_div16(gi.x, gh0, gh1); sm60_i8x4_to_h2x2_div16(gi.y, gh2, gh3);
        sm60_i8x4_to_h2x2_div16(ui.x, uh0, uh1); sm60_i8x4_to_h2x2_div16(ui.y, uh2, uh3);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            __half2 hg = __hmul2(gh0, xh[0]);
            __half2 hu = __hmul2(uh0, xh[0]);
            hg = __hfma2(gh1, xh[1], hg); hu = __hfma2(uh1, xh[1], hu);
            hg = __hfma2(gh2, xh[2], hg); hu = __hfma2(uh2, xh[2], hu);
            hg = __hfma2(gh3, xh[3], hg); hu = __hfma2(uh3, xh[3], hu);
            float2 fg2 = __half22float2(hg); float2 fu2 = __half22float2(hu);
            ga[m] += fg2.x + fg2.y; ua[m] += fu2.x + fu2.y;
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n])) * 16.0f;
    const float su = __half2float(__ldg(&wu_sc[n])) * 16.0f;
#else
        lucy_i8x4_to_h2x2(gi.x, gh0, gh1); lucy_i8x4_to_h2x2(gi.y, gh2, gh3);
        lucy_i8x4_to_h2x2(ui.x, uh0, uh1); lucy_i8x4_to_h2x2(ui.y, uh2, uh3);
        float2 fg[4] = {__half22float2(gh0), __half22float2(gh1), __half22float2(gh2), __half22float2(gh3)};
        float2 fu[4] = {__half22float2(uh0), __half22float2(uh1), __half22float2(uh2), __half22float2(uh3)};
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + i);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __half22float2(xh[j]);
                ga[m] = fmaf(fx.x, fg[j].x, fmaf(fx.y, fg[j].y, ga[m]));
                ua[m] = fmaf(fx.x, fu[j].x, fmaf(fx.y, fu[j].y, ua[m]));
            }
        }
    }
    const float sg = __half2float(__ldg(&wg_sc[n]));
    const float su = __half2float(__ldg(&wu_sc[n]));
#endif
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = warp_reduce_sum(ga[m]) * sg;
        float u = warp_reduce_sum(ua[m]) * su;
        if (lane == 0) out[(size_t)m * N + n] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}

__global__ void sm70_w8_dequant_f16_kernel(
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ w_sc,
    __half* __restrict__ w_f16,
    int32_t N, int32_t K
) {
    const int32_t k8 = K >> 3;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * k8;
    if (idx >= total) return;
    const int32_t n = (int32_t)(idx / k8);
    const int32_t i = (int32_t)(idx % k8);
    const float sc = __half2float(__ldg(&w_sc[n]));
    const int2 wi = __ldg(reinterpret_cast<const int2*>(w_i8 + (size_t)n * K) + i);
    const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
    uint4 outv;
    __half2* oh = reinterpret_cast<__half2*>(&outv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        oh[j] = __floats2half2_rn((float)wb[j * 2 + 0] * sc, (float)wb[j * 2 + 1] * sc);
    }
    reinterpret_cast<uint4*>(w_f16 + (size_t)n * K)[i] = outv;
}

static void* s_w8_deq_buf[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
static size_t s_w8_deq_cap[8] = {0,0,0,0,0,0,0,0};

static __half* get_w8_deq_scratch(size_t bytes) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (s_w8_deq_cap[dev] < bytes) {
        if (bytes < s_w8_deq_cap[dev] * 2) bytes = s_w8_deq_cap[dev] * 2;
        /* Keep previous allocation alive so captured CUDA graphs stay valid. */
        s_w8_deq_buf[dev] = nullptr;
        s_w8_deq_cap[dev] = 0;
        if (cudaMalloc(&s_w8_deq_buf[dev], bytes) != cudaSuccess) return nullptr;
        s_w8_deq_cap[dev] = bytes;
    }
    return static_cast<__half*>(s_w8_deq_buf[dev]);
}


#ifndef LUCY_NO_WMMA
static float* s_w8_wmma_sk_buf[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
static float* get_w8_wmma_sk_buf(cudaStream_t cst) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (!s_w8_wmma_sk_buf[dev]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cst, &cs);
        if (cs != cudaStreamCaptureStatusNone) return nullptr;
        if (cudaMalloc(&s_w8_wmma_sk_buf[dev], (size_t)8 * 64 * 1024 * sizeof(float)) != cudaSuccess) return nullptr;
    }
    return s_w8_wmma_sk_buf[dev];
}

// BM=16, BN=32, BK=64, 4 warps (2 N-warps x 2 K-warps) for M in 9..16
template <bool SPLIT_K>
__global__ void __launch_bounds__(128, 6)
sm70_w8a16_wmma_m16_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    void* __restrict__ Y,
    int32_t M, int32_t N, int32_t K, int32_t sk
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    const int sk_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wn = wid & 1;
    const int wk = wid >> 1;
    const int k_tiles = K >> 6;
    const int kt0 = SPLIT_K ? ((k_tiles * sk_id) / sk) : 0;
    const int kt1 = SPLIT_K ? ((k_tiles * (sk_id + 1)) / sk) : k_tiles;

    __shared__ union {
        struct {
            __half A[16][72];
            __half B[32][72];
        } ab;
        float C[2][2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int a_m = tid >> 3;
    const int a_c = (tid & 7) << 3;
    const int b_r = tid >> 2;
    const int b_c = (tid & 3) << 4;
    const bool a_valid = a_m < M;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = W + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = X + (size_t)a_m * K + a_c;

    if (kt0 < kt1) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        for (int kt = kt0; kt < kt1; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            __half2 h[8];
            if (b_valid) {
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]);
                lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]);
                lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
            __syncthreads();
            if (kt + 1 < kt1) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[0][wk * 32 + ks], 72);
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][wk * 32 + ks], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    if (wk == 0) {
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        if (r_loc < M) {
            const int nb = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = nb + j;
                if (n < N) {
                    float v = sm.C[0][wn][r_loc][c_off + j] + sm.C[1][wn][r_loc][c_off + j];
                    if (SPLIT_K) {
                        reinterpret_cast<float*>(Y)[((size_t)sk_id * M + r_loc) * N + n] = v;
                    } else {
                        reinterpret_cast<__half*>(Y)[(size_t)r_loc * N + n] = __float2half(v * __half2float(__ldg(&S[n])));
                    }
                }
            }
        }
    }
}

// BM_W=2 (BM=32, 4 warps) or BM_W=4 (BM=64, 8 warps), BN=32, BK=32
template <int BM_W, bool SPLIT_K>
__global__ void __launch_bounds__(BM_W * 64, 3)
sm70_w8a16_wmma_mn32_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    void* __restrict__ Y,
    int32_t M, int32_t N, int32_t K, int32_t sk
) {
    using namespace nvcuda;
    constexpr int BM = BM_W * 16;
    const int n0 = blockIdx.x * 32;
    const int sk_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int k_tiles = K >> 5;
    const int kt0 = SPLIT_K ? ((k_tiles * sk_id) / sk) : 0;
    const int kt1 = SPLIT_K ? ((k_tiles * (sk_id + 1)) / sk) : k_tiles;

    __shared__ union {
        struct {
            __half A[BM][40];
            __half B[32][40];
        } ab;
        float C[BM_W * 2][16][16];
    } sm;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int a_m = tid >> 2;
    const int a_c = (tid & 3) << 3;
    const int b_r = tid >> 1;
    const int b_c = (tid & 1) << 4;

    for (int kt = kt0; kt < kt1; ++kt) {
        const int k0 = kt << 5;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (a_m < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)a_m * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;

        if (tid < 64) {
            __half2 h[8];
            if (n0 + b_r < N) {
                uint4 wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(W + (size_t)(n0 + b_r) * K + k0 + b_c));
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]);
                lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]);
                lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
        }
        __syncthreads();

        if (wm * 16 < M) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa0, &sm.ab.A[wm * 16][0], 40);
            wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 16][0], 40);
            wmma::mma_sync(fc, fa0, fb0, fc);
            wmma::load_matrix_sync(fa1, &sm.ab.A[wm * 16][16], 40);
            wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 16][16], 40);
            wmma::mma_sync(fc, fa1, fb1, fc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 3;
    const int m = wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 16 + c_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = nb + j;
            if (n < N) {
                float v = sm.C[wid][r_loc][c_off + j];
                if (SPLIT_K) {
                    reinterpret_cast<float*>(Y)[((size_t)sk_id * M + m) * N + n] = v;
                } else {
                    reinterpret_cast<__half*>(Y)[(size_t)m * N + n] = __float2half(v * __half2float(__ldg(&S[n])));
                }
            }
        }
    }
}

__global__ void sm70_w8a16_wmma_sk_reduce_kernel(
    const float* __restrict__ part,
    const __half* __restrict__ S,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t sk
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t tot = M * N;
    if (idx >= tot) return;
    const int32_t n = idx % N;
    float acc = 0.0f;
    for (int s = 0; s < sk; ++s) acc += part[(size_t)s * tot + idx];
    Y[idx] = __float2half(acc * __half2float(__ldg(&S[n])));
}
__global__ void __launch_bounds__(256, 3)
sm70_w8a16_wmma_64x64_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    __shared__ union {
        struct { __half A[64][40]; __half B[64][40]; } ab;
        float C[8][16][32];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 3;
    const int b_r = tid >> 1;
    const int b_c = (tid & 1) << 4;
    const int k_tiles = K >> 5;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 5;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (m0 + a_r < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + a_r) * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_r][a_c]) = xv;
        if (tid < 128) {
            __half2 h[8];
            if (n0 + b_r < N) {
                uint4 wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(W + (size_t)(n0 + b_r) * K + k0 + b_c));
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]);
                lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]);
                lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
        }
        __syncthreads();
        if (m0 + wm * 16 < M) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb00, fb01, fb10, fb11;
            wmma::load_matrix_sync(fa0, &sm.ab.A[wm * 16][0], 40);
            wmma::load_matrix_sync(fb00, &sm.ab.B[wn * 32 + 0][0], 40);
            wmma::load_matrix_sync(fb01, &sm.ab.B[wn * 32 + 16][0], 40);
            wmma::mma_sync(fc0, fa0, fb00, fc0);
            wmma::mma_sync(fc1, fa0, fb01, fc1);
            wmma::load_matrix_sync(fa1, &sm.ab.A[wm * 16][16], 40);
            wmma::load_matrix_sync(fb10, &sm.ab.B[wn * 32 + 0][16], 40);
            wmma::load_matrix_sync(fb11, &sm.ab.B[wn * 32 + 16][16], 40);
            wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::mma_sync(fc1, fa1, fb11, fc1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0],  fc0, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.C[wid][0][16], fc1, 32, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 4;
    const int m = m0 + wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 32 + c_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int n = nb + j;
            if (n < N) Y[(size_t)m * N + n] = __float2half(sm.C[wid][r_loc][c_off + j] * __half2float(__ldg(&S[n])));
        }
    }
}
__global__ void __launch_bounds__(256, 3)
sm70_w8a16_wmma_32x64_bk64_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int m0 = blockIdx.y * 32;
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 2;
    const int wn = wid & 3;
    __shared__ union {
        struct { __half A[32][72]; __half B[64][72]; } ab;
        float C[8][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_r = tid >> 3;
    const int a_c = (tid & 7) << 3;
    const int b_r = tid >> 2;
    const int b_c = (tid & 3) << 4;
    const bool bv = (n0 + b_r) < N;
    const int8_t* wr = W + (size_t)(n0 + b_r) * K + b_c;
    const int k_tiles = K >> 6;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 6;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (m0 + a_r < M) xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + a_r) * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_r][a_c]) = xv;
        __half2 h[8];
        if (bv) {
            uint4 wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(wr + k0));
            lucy_i8x4_to_h2x2(wv.x, h[0], h[1]);
            lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
            lucy_i8x4_to_h2x2(wv.z, h[4], h[5]);
            lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
        }
        __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) bd[j] = h[j];
        __syncthreads();
        if (m0 + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 72);
                wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 3;
    const int m = m0 + wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 16 + c_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int n = nb + j;
            if (n < N) Y[(size_t)m * N + n] = __float2half(sm.C[wid][r_loc][c_off + j] * __half2float(__ldg(&S[n])));
        }
    }
}

__global__ void __launch_bounds__(256, 2)
sm70_w8a16_wmma_64x64_bk64_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    __half* __restrict__ Y,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    __shared__ union {
        struct { __half A[64][72]; __half B[64][72]; } ab;
        float C[8][16][32];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    const int a_r0 = tid >> 3;
    const int a_c = (tid & 7) << 3;
    const int b_r = tid >> 2;
    const int b_c = (tid & 3) << 4;
    const bool bv = (n0 + b_r) < N;
    const int8_t* wr = W + (size_t)(n0 + b_r) * K + b_c;
    const int k_tiles = K >> 6;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 6;
        uint4 xv0 = make_uint4(0, 0, 0, 0);
        uint4 xv1 = make_uint4(0, 0, 0, 0);
        if (m0 + a_r0 < M) xv0 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + a_r0) * K + k0 + a_c));
        if (m0 + a_r0 + 32 < M) xv1 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + a_r0 + 32) * K + k0 + a_c));
        *reinterpret_cast<uint4*>(&sm.ab.A[a_r0][a_c]) = xv0;
        *reinterpret_cast<uint4*>(&sm.ab.A[a_r0 + 32][a_c]) = xv1;
        __half2 h[8];
        if (bv) {
            uint4 wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(wr + k0));
            lucy_i8x4_to_h2x2(wv.x, h[0], h[1]);
            lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
            lucy_i8x4_to_h2x2(wv.z, h[4], h[5]);
            lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
        }
        __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) bd[j] = h[j];
        __syncthreads();
        if (m0 + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
                wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 72);
                wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 32 + 0][ks], 72);
                wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 32 + 16][ks], 72);
                wmma::mma_sync(fc0, fa, fb0, fc0);
                wmma::mma_sync(fc1, fa, fb1, fc1);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0],  fc0, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.C[wid][0][16], fc1, 32, wmma::mem_row_major);
    __syncwarp();
    const int r_loc = lane >> 1;
    const int c_off = (lane & 1) << 4;
    const int m = m0 + wm * 16 + r_loc;
    if (m < M) {
        const int nb = n0 + wn * 32 + c_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int n = nb + j;
            if (n < N) Y[(size_t)m * N + n] = __float2half(sm.C[wid][r_loc][c_off + j] * __half2float(__ldg(&S[n])));
        }
    }
}


__global__ void __launch_bounds__(128, 6)
sm70_w8a16_shared_gu_swiglu_wmma16_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_sc,
    const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_sc,
    __half* __restrict__ out, int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 16;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int wn = wid & 1, wk = wid >> 1;
    const int k_tiles = K >> 6;
    __shared__ union {
        struct { __half A[16][72]; __half Bg[16][72]; __half Bu[16][72]; } ab;
        float C[2][2][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const bool a_valid = (m0 + a_m) < M;
    const bool is_u = (tid >= 64);
    const int lt = tid & 63;
    const int b_r = lt >> 2, b_c = (lt & 3) << 4;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = (is_u ? wu_i8 : wg_i8) + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = X + (size_t)(m0 + a_m) * K + a_c;
    if (k_tiles > 0) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row)) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row)) : make_uint4(0, 0, 0, 0);
        for (int kt = 0; kt < k_tiles; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            __half2 h[8];
            if (b_valid) {
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(is_u ? &sm.ab.Bu[b_r][b_c] : &sm.ab.Bg[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
            __syncthreads();
            if (kt + 1 < k_tiles) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[0][wk * 32 + ks], 72);
                wmma::load_matrix_sync(fb, (wn == 0) ? &sm.ab.Bg[0][wk * 32 + ks] : &sm.ab.Bu[0][wk * 32 + ks], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int ml = idx >> 4; int c = idx & 15; int m = m0 + ml; int n = n0 + c;
        if (m < M && n < N) {
            float gv = (sm.C[0][0][ml][c] + sm.C[1][0][ml][c]) * __half2float(__ldg(&wg_sc[n]));
            float uv = (sm.C[0][1][ml][c] + sm.C[1][1][ml][c]) * __half2float(__ldg(&wu_sc[n]));
            out[(size_t)m * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm70_w8a16_shared_gu_gs_wmma16_sk4_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ wg_i8, const int8_t* __restrict__ wu_i8,
    const __half* __restrict__ gs_w,
    float* __restrict__ partial_gu, __half* __restrict__ gs_out,
    int32_t M, int32_t N, int32_t K
) {
    using namespace nvcuda;
    const int main_tiles = (N + 15) >> 4;
    const int sk = blockIdx.y;
    const int m0 = blockIdx.z * 16;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (blockIdx.x == main_tiles) {
        if (sk != 0) return;
        const int k8 = K >> 3;
        const uint4* gw = reinterpret_cast<const uint4*>(gs_w);
        const int sub_m = min(16, M - m0);
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
        for (int i = tid; i < k8; i += 128) {
            uint4 wv = __ldg(&gw[i]);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 fw[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) fw[j] = __half22float2(wh[j]);
            for (int m = 0; m < sub_m; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(m0 + m) * K) + i);
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx = __half22float2(xh[j]);
                    acc[m] = fmaf(fx.x, fw[j].x, fmaf(fx.y, fw[j].y, acc[m]));
                }
            }
        }
        __shared__ float sb[4][16];
        for (int m = 0; m < sub_m; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) sb[wid][m] = v;
        }
        __syncthreads();
        if (wid == 0 && lane < sub_m) gs_out[m0 + lane] = __float2half(sb[0][lane] + sb[1][lane] + sb[2][lane] + sb[3][lane]);
        return;
    }
    const int n0 = blockIdx.x * 16;
    const int wn = wid & 1, wk = wid >> 1;
    const int k_tiles = K >> 6;
    const int kt0 = (k_tiles * sk) >> 2;
    const int kt1 = (k_tiles * (sk + 1)) >> 2;
    __shared__ union {
        struct { __half A[16][72]; __half Bg[16][72]; __half Bu[16][72]; } ab;
        float C[2][2][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const bool a_valid = (m0 + a_m) < M;
    const bool is_u = (tid >= 64);
    const int lt = tid & 63;
    const int b_r = lt >> 2, b_c = (lt & 3) << 4;
    const bool b_valid = (n0 + b_r) < N;
    const int8_t* w_row = (is_u ? wu_i8 : wg_i8) + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = X + (size_t)(m0 + a_m) * K + a_c;
    if (kt0 < kt1) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        for (int kt = kt0; kt < kt1; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            __half2 h[8];
            if (b_valid) {
                lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
            }
            __half2* bd = reinterpret_cast<__half2*>(is_u ? &sm.ab.Bu[b_r][b_c] : &sm.ab.Bg[b_r][b_c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) bd[j] = h[j];
            __syncthreads();
            if (kt + 1 < kt1) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_row + nk0));
            }
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.ab.A[0][wk * 32 + ks], 72);
                wmma::load_matrix_sync(fb, (wn == 0) ? &sm.ab.Bg[0][wk * 32 + ks] : &sm.ab.Bu[0][wk * 32 + ks], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wk][wn][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int ml = idx >> 4; int c = idx & 15; int m = m0 + ml; int n = n0 + c;
        if (m < M && n < N) {
            partial_gu[((size_t)sk * M + m) * (2 * N) + n] = sm.C[0][0][ml][c] + sm.C[1][0][ml][c];
            partial_gu[((size_t)sk * M + m) * (2 * N) + N + n] = sm.C[0][1][ml][c] + sm.C[1][1][ml][c];
        }
    }
}

__global__ void sm70_w8a16_shared_gu_swiglu_reduce_sk4_kernel(
    const float* __restrict__ partial_gu,
    const __half* __restrict__ wg_sc, const __half* __restrict__ wu_sc,
    __half* __restrict__ out, int32_t M, int32_t N
) {
    int m = blockIdx.x; int n = blockIdx.y * 256 + threadIdx.x;
    if (m >= M || n >= N) return;
    float gs = 0.0f, us = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        gs += partial_gu[((size_t)s * M + m) * (2 * N) + n];
        us += partial_gu[((size_t)s * M + m) * (2 * N) + N + n];
    }
    float gv = gs * __half2float(__ldg(&wg_sc[n]));
    float uv = us * __half2float(__ldg(&wu_sc[n]));
    out[(size_t)m * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
}

static float* s_sh_gu_sk_buf[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
static float* get_sh_gu_sk_buf(cudaStream_t cst) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (!s_sh_gu_sk_buf[dev]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cst, &cs);
        if (cs != cudaStreamCaptureStatusNone) return nullptr;
        if (cudaMalloc(&s_sh_gu_sk_buf[dev], 4 * 64 * 1024 * sizeof(float)) != cudaSuccess) return nullptr;
    }
    return s_sh_gu_sk_buf[dev];
}

#endif

extern "C" {
v100_status_t v100_sm70_w8a16_linear_f16(
    const void* x_f16, const void* w_i8, const void* w_sc, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (lucy_is_sm100_plus() && M == 1 && N >= 16 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w_i8) & 31u) == 0)) {
        dim3 b(32, 4);
        dim3 g((N + 15) >> 4, 1);
        sm121_w8a16_gemv_256b_m1_r4_kernel<false><<<g, b, 0, cst>>>(
            (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (lucy_is_sm100_plus() && M >= 2 && M <= 8 && N > 8 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(w_i8) & 31u) == 0) && (M < 8 || N < 2048 || lucy_sm121_m8_use_gemv())) {
        dim3 b(32, 4);
        dim3 g((N + 3) >> 2, 1);
        switch (M) {
            case 2: sm121_w8a16_gemv_256b_multim_kernel<2, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 3: sm121_w8a16_gemv_256b_multim_kernel<3, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 4: sm121_w8a16_gemv_256b_multim_kernel<4, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 5: sm121_w8a16_gemv_256b_multim_kernel<5, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 6: sm121_w8a16_gemv_256b_multim_kernel<6, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 7: sm121_w8a16_gemv_256b_multim_kernel<7, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 8: sm121_w8a16_gemv_256b_multim_kernel<8, false><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M == 8 && N >= 2048 && (K & 63) == 0) {
        sm70_w8a16_wmma_m16_kernel<false><<<dim3((N + 31) >> 5, 1), 128, 0, cst>>>(
            (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K, 1);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
#ifdef LUCY_TARGET_SM60
    if (N <= 8 && M >= 2 && (K & 15) == 0) {
        dim3 gs(N, (M + 7) >> 3);
        sm60_w8a16_skinny_2d_kernel<<<gs, 256, 0, cst>>>(
            (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M >= 4 && N > 8 && (K & 127) == 0) {
        if (M == 4) {
            sm60_w8a16_sx_bn32_rn2_kernel<4><<<dim3((N + 31) >> 5, 1), dim3(8, 16), 0, cst>>>(
                (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
        } else if (M <= 16) {
            if (N >= 16384 && M >= 12) {
                sm60_w8a16_outer_16x32_w1_kernel<<<dim3((N + 31) >> 5, 1), 32, 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            } else {
                sm60_w8a16_sx_bn32_rn2_kernel<8><<<dim3((N + 31) >> 5, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            }
        } else if (M <= 48) {
            if (N >= 16384 || (K <= 512 && N >= 1024)) {
                sm60_w8a16_outer_32x64_kernel<<<dim3((N + 63) >> 6, (M + 31) >> 5), 128, 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            } else if (N >= 4096) {
                sm60_w8a16_sx_bn32_rn2_kernel<16><<<dim3((N + 31) >> 5, (M + 15) >> 4), dim3(8, 16), 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            } else {
                sm60_w8a16_sx_bn32_rn2_kernel<8><<<dim3((N + 31) >> 5, (M + 7) >> 3), dim3(8, 16), 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            }
        } else {
            if (N >= 16384 || M >= 96) {
                sm60_w8a16_outer_64x64_kernel<<<dim3((N + 63) >> 6, (M + 63) >> 6), 128, 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            } else if (N >= 3072) {
                sm60_w8a16_outer_32x32_t64_kernel<<<dim3((N + 31) >> 5, (M + 31) >> 5), 64, 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            } else {
                sm60_w8a16_sx_bn32_rn2_kernel<16><<<dim3((N + 31) >> 5, (M + 15) >> 4), dim3(8, 16), 0, cst>>>(
                    (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    if (M > 8) {
        if (M <= 512 && N <= 8 && (K & 7) == 0) {
            int32_t off = 0;
            while (off < M) {
                int32_t sub = (M - off) > 8 ? 8 : (M - off);
                const __half* xp = (const __half*)x_f16 + (size_t)off * K;
                __half* yp = (__half*)y_f16 + (size_t)off * N;
                switch (sub) {
                    case 1: sm70_w8a16_skinny_multim_kernel<1><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 2: sm70_w8a16_skinny_multim_kernel<2><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 3: sm70_w8a16_skinny_multim_kernel<3><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 4: sm70_w8a16_skinny_multim_kernel<4><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 5: sm70_w8a16_skinny_multim_kernel<5><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 6: sm70_w8a16_skinny_multim_kernel<6><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 7: sm70_w8a16_skinny_multim_kernel<7><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                    case 8: sm70_w8a16_skinny_multim_kernel<8><<<N, 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                }
                off += sub;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
#ifndef LUCY_NO_WMMA
        if (M > 16 && M <= 64 && N > 1024 && (M <= 32 || N <= 4096) && (K & 63) == 0) {
            sm70_w8a16_wmma_32x64_bk64_kernel<<<dim3((N + 63) >> 6, (M + 31) >> 5), 256, 0, cst>>>(
                (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        if (M > 32 && M <= 512 && N > 1024 && (K & 63) == 0) {
            sm70_w8a16_wmma_64x64_bk64_kernel<<<dim3((N + 63) >> 6, (M + 63) >> 6), 256, 0, cst>>>(
                (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        if (M > 64 && M <= 512 && N > 1024 && (K & 31) == 0) {
            sm70_w8a16_wmma_64x64_kernel<<<dim3((N + 63) >> 6, (M + 63) >> 6), 256, 0, cst>>>(
                (const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, M, N, K);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        if (M <= 512 && (K & 63) == 0) {
            int32_t sk = 1;
            if (N <= 1024 && K >= 1024) {
                sk = (N <= 256 && K >= 2048) ? 8 : 4;
            }
            float* sk_buf = (sk > 1) ? get_w8_wmma_sk_buf(cst) : nullptr;
            if (!sk_buf) sk = 1;
            int32_t gn = (N + 31) >> 5;
            int32_t off = 0;
            while (off < M) {
                int32_t sub = (M - off) > 64 ? 64 : (M - off);
                const __half* xp = (const __half*)x_f16 + (size_t)off * K;
                __half* yp = (__half*)y_f16 + (size_t)off * N;
                if (sub <= 16) {
                    if (sk > 1) {
                        sm70_w8a16_wmma_m16_kernel<true><<<dim3(gn, sk), 128, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, sk_buf, sub, N, K, sk);
                        sm70_w8a16_wmma_sk_reduce_kernel<<<(sub * N + 255) / 256, 256, 0, cst>>>(sk_buf, (const __half*)w_sc, yp, sub, N, sk);
                    } else {
                        sm70_w8a16_wmma_m16_kernel<false><<<dim3(gn, 1), 128, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, sub, N, K, 1);
                    }
                } else if (sub <= 32) {
                    if (sk > 1) {
                        sm70_w8a16_wmma_mn32_kernel<2, true><<<dim3(gn, sk), 128, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, sk_buf, sub, N, K, sk);
                        sm70_w8a16_wmma_sk_reduce_kernel<<<(sub * N + 255) / 256, 256, 0, cst>>>(sk_buf, (const __half*)w_sc, yp, sub, N, sk);
                    } else {
                        sm70_w8a16_wmma_mn32_kernel<2, false><<<dim3(gn, 1), 128, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, sub, N, K, 1);
                    }
                } else {
                    if (sk > 1) {
                        sm70_w8a16_wmma_mn32_kernel<4, true><<<dim3(gn, sk), 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, sk_buf, sub, N, K, sk);
                        sm70_w8a16_wmma_sk_reduce_kernel<<<(sub * N + 255) / 256, 256, 0, cst>>>(sk_buf, (const __half*)w_sc, yp, sub, N, sk);
                    } else {
                        sm70_w8a16_wmma_mn32_kernel<4, false><<<dim3(gn, 1), 256, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, sub, N, K, 1);
                    }
                }
                off += sub;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
#endif
        if ((K & 7) != 0) return V100_ERR_CUDA;
#ifdef LUCY_TARGET_SM60
        if (M <= 16 && (K & 15) == 0) {
            dim3 b_sm60(32, 4);
            dim3 g_sm60((N + 3) / 4, 1);
            switch (M) {
                case 9: sm70_w8a16_gemv_multim_kernel<9><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 10: sm70_w8a16_gemv_multim_kernel<10><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 11: sm70_w8a16_gemv_multim_kernel<11><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 12: sm70_w8a16_gemv_multim_kernel<12><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 13: sm70_w8a16_gemv_multim_kernel<13><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 14: sm70_w8a16_gemv_multim_kernel<14><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 15: sm70_w8a16_gemv_multim_kernel<15><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
                case 16: sm70_w8a16_gemv_multim_kernel<16><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
#endif
        size_t need = (size_t)N * (size_t)K * sizeof(__half);
        __half* w_tmp = (need <= (size_t)64 * 1024 * 1024) ? get_w8_deq_scratch(need) : nullptr;
        if (w_tmp) {
            int64_t total = (int64_t)N * (int64_t)(K >> 3);
            int threads = 256;
            int blocks = (int)((total + threads - 1) / threads);
            sm70_w8_dequant_f16_kernel<<<blocks, threads, 0, cst>>>((const int8_t*)w_i8, (const __half*)w_sc, w_tmp, N, K);
            return v100_sm70_f16_linear_f16(x_f16, w_tmp, y_f16, M, N, K, st);
        }
        dim3 b_fb(32, 4);
        dim3 g_fb((N + 3) / 4, 1);
#ifdef LUCY_TARGET_SM60
        for (int32_t off = 0; off < M; off += 16) {
            int32_t sub = (M - off) > 16 ? 16 : (M - off);
            const __half* xp = (const __half*)x_f16 + (size_t)off * K;
            __half* yp = (__half*)y_f16 + (size_t)off * N;
            switch (sub) {
                case 1: sm70_w8a16_gemv_multim_kernel<1><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 2: sm70_w8a16_gemv_multim_kernel<2><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 3: sm70_w8a16_gemv_multim_kernel<3><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 4: sm70_w8a16_gemv_multim_kernel<4><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 5: sm70_w8a16_gemv_multim_kernel<5><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 6: sm70_w8a16_gemv_multim_kernel<6><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 7: sm70_w8a16_gemv_multim_kernel<7><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 8: sm70_w8a16_gemv_multim_kernel<8><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 9: sm70_w8a16_gemv_multim_kernel<9><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 10: sm70_w8a16_gemv_multim_kernel<10><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 11: sm70_w8a16_gemv_multim_kernel<11><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 12: sm70_w8a16_gemv_multim_kernel<12><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 13: sm70_w8a16_gemv_multim_kernel<13><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 14: sm70_w8a16_gemv_multim_kernel<14><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 15: sm70_w8a16_gemv_multim_kernel<15><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 16: sm70_w8a16_gemv_multim_kernel<16><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
            }
        }
#else
        for (int32_t off = 0; off < M; off += 8) {
            int32_t sub = (M - off) > 8 ? 8 : (M - off);
            const __half* xp = (const __half*)x_f16 + (size_t)off * K;
            __half* yp = (__half*)y_f16 + (size_t)off * N;
            switch (sub) {
                case 1: sm70_w8a16_gemv_multim_kernel<1><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 2: sm70_w8a16_gemv_multim_kernel<2><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 3: sm70_w8a16_gemv_multim_kernel<3><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 4: sm70_w8a16_gemv_multim_kernel<4><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 5: sm70_w8a16_gemv_multim_kernel<5><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 6: sm70_w8a16_gemv_multim_kernel<6><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 7: sm70_w8a16_gemv_multim_kernel<7><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
                case 8: sm70_w8a16_gemv_multim_kernel<8><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, yp, N, K); break;
            }
        }
#endif
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (N <= 8) {
        switch (M) {
            case 1: sm70_w8a16_skinny_multim_kernel<1><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 2: sm70_w8a16_skinny_multim_kernel<2><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 3: sm70_w8a16_skinny_multim_kernel<3><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 4: sm70_w8a16_skinny_multim_kernel<4><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 5: sm70_w8a16_skinny_multim_kernel<5><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 6: sm70_w8a16_skinny_multim_kernel<6><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 7: sm70_w8a16_skinny_multim_kernel<7><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            case 8: sm70_w8a16_skinny_multim_kernel<8><<<N, 256, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
            default: return V100_ERR_CUDA;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, 1);
    switch (M) {
        case 1: sm70_w8a16_gemv_multim_kernel<1><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 2: sm70_w8a16_gemv_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 3: sm70_w8a16_gemv_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 4: sm70_w8a16_gemv_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 5: sm70_w8a16_gemv_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 6: sm70_w8a16_gemv_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 7: sm70_w8a16_gemv_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        case 8: sm70_w8a16_gemv_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (__half*)y_f16, N, K); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_w8a16_hc_up_mix_multim_f16(
    const void* hnorm, const void* hc_lr, const void* up_i8, const void* up_sc, void* mixed_out, int32_t M, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 b(32, 4);
    dim3 g(2560 / 4, 1);
    switch (M) {
        case 1: sm70_w8a16_hc_up_mix_multim_kernel<1><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 2: sm70_w8a16_hc_up_mix_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 3: sm70_w8a16_hc_up_mix_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 4: sm70_w8a16_hc_up_mix_multim_kernel<4><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 5: sm70_w8a16_hc_up_mix_multim_kernel<5><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 6: sm70_w8a16_hc_up_mix_multim_kernel<6><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 7: sm70_w8a16_hc_up_mix_multim_kernel<7><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 8: sm70_w8a16_hc_up_mix_multim_kernel<8><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(
    const void* x, const void* wg_i8, const void* wg_sc, const void* wu_i8, const void* wu_sc, void* out, int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
#ifndef LUCY_NO_WMMA
    if (M >= 9 && M <= 64 && (K & 63) == 0) {
        dim3 gw((N + 15) >> 4, (M + 15) >> 4);
        sm70_w8a16_shared_gu_swiglu_wmma16_kernel<<<gw, 128, 0, cst>>>(
            (const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc,
            (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, M, N, K);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, 1);
    if (lucy_is_sm100_plus() && M >= 1 && M <= 8 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(wg_i8) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(wu_i8) & 31u) == 0)) {
        switch (M) {
            case 1: sm121_w8a16_shared_gu_swiglu_256b_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 2: sm121_w8a16_shared_gu_swiglu_256b_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 3: sm121_w8a16_shared_gu_swiglu_256b_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 4: sm121_w8a16_shared_gu_swiglu_256b_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 5: sm121_w8a16_shared_gu_swiglu_256b_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 6: sm121_w8a16_shared_gu_swiglu_256b_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 7: sm121_w8a16_shared_gu_swiglu_256b_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
            case 8: sm121_w8a16_shared_gu_swiglu_256b_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (__half*)out, N, K); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M <= 0) return V100_ERR_CUDA;
#ifdef LUCY_TARGET_SM60
    if (M >= 4 && (K & 255) == 0) {
        if (M == 4) {
            sm60_w8a16_shared_gu_swiglu_sx_kernel<4, false><<<dim3((N + 7) >> 3, 1), dim3(16, 8), 0, cst>>>(
                (const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc,
                nullptr, (__half*)out, nullptr, M, N, K);
        } else {
            sm60_w8a16_shared_gu_swiglu_sx_kernel<8, false><<<dim3((N + 7) >> 3, (M + 7) >> 3), dim3(16, 8), 0, cst>>>(
                (const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc,
                nullptr, (__half*)out, nullptr, M, N, K);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    for (int32_t off = 0; off < M; off += 16) {
        int32_t sub = (M - off) > 16 ? 16 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        __half* op = (__half*)out + (size_t)off * N;
        switch (sub) {
            case 1: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 2: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 3: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 4: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 5: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 6: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 7: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 8: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 9: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<9><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 10: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<10><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 11: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<11><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 12: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<12><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 13: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<13><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 14: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<14><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 15: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<15><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 16: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<16><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
        }
    }
#else
    for (int32_t off = 0; off < M; off += 8) {
        int32_t sub = (M - off) > 8 ? 8 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        __half* op = (__half*)out + (size_t)off * N;
        switch (sub) {
            case 1: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 2: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 3: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 4: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 5: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 6: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 7: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
            case 8: sm70_w8a16_shared_gate_up_swiglu_multim_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, op, N, K); break;
        }
    }
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(
    const void* x, const void* wg_i8, const void* wg_sc, const void* wu_i8, const void* wu_sc,
    const void* gs_w, void* out, void* gs_out, int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (lucy_is_sm100_plus() && M >= 1 && M <= 8 && (K & 1023) == 0 && ((reinterpret_cast<uintptr_t>(wg_i8) & 31u) == 0) && ((reinterpret_cast<uintptr_t>(wu_i8) & 31u) == 0) && (M < 8 || lucy_sm121_m8_use_gemv())) {
        dim3 b(32, 4);
        dim3 g(((N + 3) >> 2) + 1, 1);
        switch (M) {
            case 1: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<1><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 2: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<2><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 3: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<3><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 4: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<4><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 5: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<5><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 6: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<6><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 7: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<7><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
            case 8: sm121_w8a16_shared_gu_swiglu_gs_256b_kernel<8><<<g, b, 0, cst>>>((const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, (__half*)out, (__half*)gs_out, N, K); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M >= 8 && M <= 64 && N <= 512 && (K & 63) == 0 && K >= 1024) {
        float* part = get_sh_gu_sk_buf(cst);
        if (part) {
            dim3 gw(((N + 15) >> 4) + 1, 4, (M + 15) >> 4);
            sm70_w8a16_shared_gu_gs_wmma16_sk4_kernel<<<gw, 128, 0, cst>>>(
                (const __half*)x, (const int8_t*)wg_i8, (const int8_t*)wu_i8,
                (const __half*)gs_w, part, (__half*)gs_out, M, N, K);
            dim3 gr(M, (N + 255) >> 8);
            sm70_w8a16_shared_gu_swiglu_reduce_sk4_kernel<<<gr, 256, 0, cst>>>(
                part, (const __half*)wg_sc, (const __half*)wu_sc, (__half*)out, M, N);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
    }
#endif
    dim3 b(32, 4);
    dim3 g(((N + 3) >> 2) + 1, 1);
    if (M <= 0) return V100_ERR_CUDA;
#ifdef LUCY_TARGET_SM60
    if (M >= 4 && (K & 255) == 0) {
        if (M == 4) {
            sm60_w8a16_shared_gu_swiglu_sx_kernel<4, true><<<dim3(((N + 7) >> 3) + 1, 1), dim3(16, 8), 0, cst>>>(
                (const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc,
                (const __half*)gs_w, (__half*)out, (__half*)gs_out, M, N, K);
        } else {
            sm60_w8a16_shared_gu_swiglu_sx_kernel<8, true><<<dim3(((N + 7) >> 3) + 1, (M + 7) >> 3), dim3(16, 8), 0, cst>>>(
                (const __half*)x, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc,
                (const __half*)gs_w, (__half*)out, (__half*)gs_out, M, N, K);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    for (int32_t off = 0; off < M; off += 16) {
        int32_t sub = (M - off) > 16 ? 16 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        __half* op = (__half*)out + (size_t)off * N;
        __half* gsp = (__half*)gs_out + (size_t)off;
        switch (sub) {
            case 1: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 2: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 3: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 4: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 5: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 6: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 7: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 8: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 9: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<9><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 10: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<10><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 11: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<11><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 12: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<12><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 13: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<13><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 14: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<14><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 15: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<15><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 16: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<16><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
        }
    }
#else
    for (int32_t off = 0; off < M; off += 8) {
        int32_t sub = (M - off) > 8 ? 8 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        __half* op = (__half*)out + (size_t)off * N;
        __half* gsp = (__half*)gs_out + (size_t)off;
        switch (sub) {
            case 1: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 2: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 3: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 4: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 5: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 6: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 7: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
            case 8: sm70_w8a16_shared_gate_up_swiglu_gs_multim_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)wg_i8, (const __half*)wg_sc, (const int8_t*)wu_i8, (const __half*)wu_sc, (const __half*)gs_w, op, gsp, N, K); break;
        }
    }
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_w8a16_linear_f32_out(
    const void* x_f16, const void* w_i8, const void* w_sc, float* y_f32,
    int32_t M, int32_t N, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (M > 8) {
        if ((K & 7) != 0) return V100_ERR_CUDA;
#ifdef LUCY_TARGET_SM60
        if (M <= 16 && (K & 15) == 0) {
            dim3 b_sm60(32, 4);
            dim3 g_sm60((N + 3) / 4, 1);
            switch (M) {
                case 9: sm70_w8a16_gemv_multim_kernel<9, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 10: sm70_w8a16_gemv_multim_kernel<10, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 11: sm70_w8a16_gemv_multim_kernel<11, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 12: sm70_w8a16_gemv_multim_kernel<12, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 13: sm70_w8a16_gemv_multim_kernel<13, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 14: sm70_w8a16_gemv_multim_kernel<14, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 15: sm70_w8a16_gemv_multim_kernel<15, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
                case 16: sm70_w8a16_gemv_multim_kernel<16, true><<<g_sm60, b_sm60, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
#endif
        size_t need = (size_t)N * (size_t)K * sizeof(__half);
        __half* w_tmp = (need <= (size_t)64 * 1024 * 1024) ? get_w8_deq_scratch(need) : nullptr;
        if (w_tmp) {
            int64_t total = (int64_t)N * (int64_t)(K >> 3);
            int blocks = (int)((total + 255) / 256);
            sm70_w8_dequant_f16_kernel<<<blocks, 256, 0, cst>>>((const int8_t*)w_i8, (const __half*)w_sc, w_tmp, N, K);
            return v100_sm70_f16_linear_f32_out(x_f16, w_tmp, y_f32, M, N, K, st);
        }
        dim3 b_fb(32, 4);
        dim3 g_fb((N + 3) / 4, 1);
#ifdef LUCY_TARGET_SM60
        for (int32_t off = 0; off < M; off += 16) {
            int32_t sub = (M - off) > 16 ? 16 : (M - off);
            const __half* xp = (const __half*)x_f16 + (size_t)off * K;
            float* yp = y_f32 + (size_t)off * N;
            switch (sub) {
                case 1: sm70_w8a16_gemv_multim_kernel<1, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 2: sm70_w8a16_gemv_multim_kernel<2, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 3: sm70_w8a16_gemv_multim_kernel<3, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 4: sm70_w8a16_gemv_multim_kernel<4, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 5: sm70_w8a16_gemv_multim_kernel<5, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 6: sm70_w8a16_gemv_multim_kernel<6, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 7: sm70_w8a16_gemv_multim_kernel<7, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 8: sm70_w8a16_gemv_multim_kernel<8, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 9: sm70_w8a16_gemv_multim_kernel<9, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 10: sm70_w8a16_gemv_multim_kernel<10, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 11: sm70_w8a16_gemv_multim_kernel<11, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 12: sm70_w8a16_gemv_multim_kernel<12, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 13: sm70_w8a16_gemv_multim_kernel<13, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 14: sm70_w8a16_gemv_multim_kernel<14, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 15: sm70_w8a16_gemv_multim_kernel<15, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 16: sm70_w8a16_gemv_multim_kernel<16, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
            }
        }
#else
        for (int32_t off = 0; off < M; off += 8) {
            int32_t sub = (M - off) > 8 ? 8 : (M - off);
            const __half* xp = (const __half*)x_f16 + (size_t)off * K;
            float* yp = y_f32 + (size_t)off * N;
            switch (sub) {
                case 1: sm70_w8a16_gemv_multim_kernel<1, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 2: sm70_w8a16_gemv_multim_kernel<2, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 3: sm70_w8a16_gemv_multim_kernel<3, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 4: sm70_w8a16_gemv_multim_kernel<4, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 5: sm70_w8a16_gemv_multim_kernel<5, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 6: sm70_w8a16_gemv_multim_kernel<6, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 7: sm70_w8a16_gemv_multim_kernel<7, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
                case 8: sm70_w8a16_gemv_multim_kernel<8, true><<<g_fb, b_fb, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, (void*)yp, N, K); break;
            }
        }
#endif
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, 1);
    switch (M) {
        case 1: sm70_w8a16_gemv_multim_kernel<1, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 2: sm70_w8a16_gemv_multim_kernel<2, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 3: sm70_w8a16_gemv_multim_kernel<3, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 4: sm70_w8a16_gemv_multim_kernel<4, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 5: sm70_w8a16_gemv_multim_kernel<5, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 6: sm70_w8a16_gemv_multim_kernel<6, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 7: sm70_w8a16_gemv_multim_kernel<7, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        case 8: sm70_w8a16_gemv_multim_kernel<8, true><<<g, b, 0, cst>>>((const __half*)x_f16, (const int8_t*)w_i8, (const __half*)w_sc, (void*)y_f32, N, K); break;
        default: return V100_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

/* === Continuous-Batching Slot-Indexed Decode Kernels === */
__global__ void sm70_qwen4_ple_dilated_conv_decode_slots_kernel(
    const __half* __restrict__ gated_val,
    const __half* __restrict__ gated_normed,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ hyper_io,
    const int32_t* __restrict__ slot_ids,
    int32_t B, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (c >= C || b >= B) return;
    int32_t slot = slot_ids[b];
    __half* st = conv_state + (size_t)slot * 9 * C;
    float x_now = __half2float(gated_normed[(size_t)b * C + c]);
    float x_m9  = __half2float(st[(size_t)0 * C + c]);
    float x_m6  = __half2float(st[(size_t)3 * C + c]);
    float x_m3  = __half2float(st[(size_t)6 * C + c]);
    const __half* cw = conv_w + (size_t)c * 4;
    float acc = x_m9  * __half2float(cw[0])
              + x_m6  * __half2float(cw[1])
              + x_m3  * __half2float(cw[2])
              + x_now * __half2float(cw[3]);
    float silu = acc / (1.0f + expf(-acc));
    for (int k = 0; k < 8; ++k) st[(size_t)k * C + c] = st[(size_t)(k + 1) * C + c];
    st[(size_t)8 * C + c] = __float2half(x_now);
    size_t idx = (size_t)b * C + c;
    hyper_io[idx] = __float2half(__half2float(hyper_io[idx]) + __half2float(gated_val[idx]) + silu);
}

__global__ void sm70_gdn_conv1d_silu_slots_kernel(
    const __half* __restrict__ qkv_in,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    const int32_t* __restrict__ slot_ids,
    int32_t B, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (c >= C || b >= B) return;
    int32_t slot = slot_ids[b];
    __half* st = conv_state + ((size_t)slot * C + c) * 3;
    const __half* w = conv_w + (size_t)c * 4;
    float s0 = __half2float(st[0]);
    float s1 = __half2float(st[1]);
    float s2 = __half2float(st[2]);
    float s3 = __half2float(qkv_in[(size_t)b * C + c]);
    st[0] = __float2half(s1);
    st[1] = __float2half(s2);
    st[2] = __float2half(s3);
    float acc = s0 * __half2float(w[0]) + s1 * __half2float(w[1]) + s2 * __half2float(w[2]) + s3 * __half2float(w[3]);
    qkv_out[(size_t)b * C + c] = __float2half(acc / (1.0f + expf(-acc)));
}

__global__ void sm70_gdn_delta_rule_gated_norm_sigmoid_slots_kernel(
    const __half* __restrict__ qkv_out,
    const __half* __restrict__ z_buf,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    const __half* __restrict__ norm_w,
    float* __restrict__ state_f32,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ slot_ids,
    int32_t B, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (vh >= num_v_heads || b >= B) return;
    const int32_t slot = slot_ids[b];
    const int32_t rep = num_v_heads / num_k_heads;
    const int32_t kh = vh / rep;
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const __half* qkv_b = qkv_out + (size_t)b * conv_dim;
    const __half* z_b = z_buf + (size_t)b * (num_v_heads * 128);
    __half* out_b = out_f16 + (size_t)b * (num_v_heads * 128);

    float q_raw = __half2float(qkv_b[kh * 128 + tid]);
    float k_raw = __half2float(qkv_b[key_dim + kh * 128 + tid]);
    float v_t   = __half2float(qkv_b[key_dim * 2 + vh * 128 + tid]);

    __shared__ float sh_q[128], sh_k[128], sh_red[4];
    int lane = tid & 31, wid = tid >> 5;
    float qsq = warp_reduce_sum(q_raw * q_raw);
    if (lane == 0) sh_red[wid] = qsq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f) * 0.08838834764831845f;
    __syncthreads();
    sh_q[tid] = q_raw * sh_red[0];

    float ksq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) sh_red[wid] = ksq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f);
    __syncthreads();
    sh_k[tid] = k_raw * sh_red[0];
    __syncthreads();

    float dec = decay_exp_buf[(size_t)b * num_v_heads + vh];
    float beta = beta_buf[(size_t)b * num_v_heads + vh];
    float* S = state_f32 + ((size_t)slot * num_v_heads + vh) * (128 * 128);

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int32_t dk = 0; dk < 128; ++dk) {
        kv_mem = fmaf(S[dk * 128 + tid] * dec, sh_k[dk], kv_mem);
    }
    float delta_v = (v_t - kv_mem) * beta;
    float out_v = 0.0f;
    #pragma unroll 4
    for (int32_t dk = 0; dk < 128; ++dk) {
        float s_new = fmaf(S[dk * 128 + tid], dec, sh_k[dk] * delta_v);
        S[dk * 128 + tid] = s_new;
        out_v = fmaf(s_new, sh_q[dk], out_v);
    }
    float osq = warp_reduce_sum(out_v * out_v);
    if (lane == 0) sh_red[wid] = osq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / 128.0f + 1e-6f);
    __syncthreads();
    float z_v = __half2float(z_b[vh * 128 + tid]);
    float gate_z = 1.0f / (1.0f + expf(-z_v));
    out_b[vh * 128 + tid] = __float2half((out_v * sh_red[0] * __half2float(norm_w[tid])) * gate_z);
}

__global__ void sm70_qwen35_gqa_prep_kv_slots_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    int32_t B, int32_t max_seq,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    const int32_t blk = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (b >= B) return;
    const int32_t slot = slot_ids[b];
    const int32_t pos = pos_arr[b];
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
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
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
        int32_t kh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[((size_t)b * num_kv_heads + kh) * head_dim + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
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
        if (pos < max_seq) {
            size_t kv_off = (((size_t)slot * max_seq + pos) * num_kv_heads + kh) * head_dim + d;
            k_cache[kv_off] = __float2half(kn);
            v_cache[kv_off] = v_proj_out[((size_t)b * num_kv_heads + kh) * head_dim + d];
        }
    }
}

__global__ void sm70_qwen35_gqa_decode_gated_slots_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ attn_out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    int32_t B, int32_t max_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (qh >= num_q_heads || b >= B) return;
    const int32_t slot = slot_ids[b];
    int32_t seq_len = pos_arr[b] + 1;
    if (seq_len > max_seq) seq_len = max_seq;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const float qv = __half2float(q_in[((size_t)b * num_q_heads + qh) * head_dim + d]);
    __shared__ float sh_red[8], sh_sc;
    int lane = d & 31, wid = d >> 5;

    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
    for (int32_t t = 0; t < seq_len; ++t) {
        size_t off = (((size_t)slot * max_seq + t) * num_kv_heads + kvh) * head_dim + d;
        float prod = warp_reduce_sum(qv * __half2float(k_cache[off]));
        if (lane == 0) sh_red[wid] = prod;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_sc = s * scale;
        }
        __syncthreads();
        float score = sh_sc;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __half2float(v_cache[off]);
        m_i = m_new;
    }
    float gv = __half2float(gate_in[((size_t)b * num_q_heads + qh) * head_dim + d]);
    attn_out[((size_t)b * num_q_heads + qh) * head_dim + d] = __float2half((acc / fmaxf(l_i, 1e-20f)) / (1.0f + expf(-gv)));
}

__global__ void sm70_gdn_delta_rule_decode_slots_coal32x8_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    const int32_t* __restrict__ slot_ids,
    int32_t B, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t dv = blockIdx.y * 32 + threadIdx.x;
    const int32_t b = blockIdx.z;
    const int32_t ty = threadIdx.y;
    const int32_t tid = ty * 32 + threadIdx.x;
    if (vh >= num_v_heads || b >= B) return;
    const int32_t slot = slot_ids[b];
    const int32_t kh = vh / (num_v_heads / num_k_heads);
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const __half* qkv_b = qkv_out + (size_t)b * conv_dim;
    float* gS = state_f32 + ((size_t)slot * num_v_heads + vh) * 16384 + (size_t)(ty * 16) * 128 + dv;
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = gS[j * 128];
    __shared__ float sh_q[128], sh_k[128], sh_norm[8], sh_red[8][32];
    if (tid < 128) {
        float qv = __half2float(qkv_b[kh * 128 + tid]);
        sh_q[tid] = qv;
        float qs = warp_reduce_sum(qv * qv);
        if ((tid & 31) == 0) sh_norm[tid >> 5] = qs;
    } else {
        int d = tid - 128;
        float kv = __half2float(qkv_b[key_dim + kh * 128 + d]);
        sh_k[d] = kv;
        float ks = warp_reduce_sum(kv * kv);
        if ((d & 31) == 0) sh_norm[4 + (d >> 5)] = ks;
    }
    __syncthreads();
    float q_sc = rsqrtf(sh_norm[0] + sh_norm[1] + sh_norm[2] + sh_norm[3] + 1e-6f) * 0.08838834764831845f;
    float k_sc = rsqrtf(sh_norm[4] + sh_norm[5] + sh_norm[6] + sh_norm[7] + 1e-6f);
    float dec = decay_exp_buf[(size_t)b * num_v_heads + vh];
    float beta = beta_buf[(size_t)b * num_v_heads + vh];
    float dk_k_sc = dec * k_sc;
    int dk0 = ty * 16;
    float p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) p = fmaf(s_reg[j], sh_k[dk0 + j], p);
    sh_red[ty][threadIdx.x] = p * dk_k_sc;
    __syncthreads();
    float km = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
             + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
    float vt = __half2float(qkv_b[key_dim * 2 + vh * 128 + dv]);
    float delta_k = (vt - km) * beta * k_sc;
    float o = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float sn = fmaf(s_reg[j], dec, sh_k[dk0 + j] * delta_k);
        gS[j * 128] = sn;
        o = fmaf(sn, sh_q[dk0 + j], o);
    }
    sh_red[ty][threadIdx.x] = o * q_sc;
    __syncthreads();
    if (ty == 0) {
        float ov = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
                 + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
        out_raw_f16[((size_t)b * num_v_heads + vh) * 128 + dv] = __float2half(ov);
    }
}

__global__ void sm70_gdn_decode_gated_rmsnorm_sig_kernel(
    __half* __restrict__ out_f16, const __half* __restrict__ z_buf, const __half* __restrict__ norm_w,
    int32_t B, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (vh >= num_v_heads || b >= B) return;
    const size_t off = ((size_t)b * num_v_heads + vh) * 128 + tid;
    float v = __half2float(out_f16[off]);
    __shared__ float sh_red[4];
    int lane = tid & 31, wid = tid >> 5;
    float sq = warp_reduce_sum(v * v);
    if (lane == 0) sh_red[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) * (1.0f / 128.0f) + 1e-6f);
    float zv = __half2float(z_buf[off]);
    float gate_z = 1.0f / (1.0f + __expf(-zv));
    out_f16[off] = __float2half((v * inv * __half2float(norm_w[tid])) * gate_z);
}

extern "C" {
v100_status_t v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(
    const void* gated_val, const void* gated_normed, void* conv_state, const void* conv_w,
    void* hyper_io, const int32_t* slot_ids, int32_t B, int32_t C, void* st
) {
    dim3 g((C + 255) / 256, B);
    sm70_qwen4_ple_dilated_conv_decode_slots_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gated_val, (const __half*)gated_normed, (__half*)conv_state,
        (const __half*)conv_w, (__half*)hyper_io, slot_ids, B, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_conv1d_silu_slots_f16(
    const void* qkv_in, void* conv_state, const void* conv_w, void* qkv_out,
    const int32_t* slot_ids, int32_t B, int32_t C, void* st
) {
    dim3 grid((C + 255) / 256, B);
    sm70_gdn_conv1d_silu_slots_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_in, (__half*)conv_state, (const __half*)conv_w, (__half*)qkv_out, slot_ids, B, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(
    const void* qkv_out, const void* z_buf, const float* decay_exp_buf, const float* beta_buf,
    const void* norm_w, float* state_f32, void* out_f16, const int32_t* slot_ids,
    int32_t B, int32_t num_k_heads, int32_t num_v_heads, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 g1(num_v_heads, 4, B);
    dim3 b1(32, 8);
    sm70_gdn_delta_rule_decode_slots_coal32x8_kernel<<<g1, b1, 0, cst>>>(
        (const __half*)qkv_out, decay_exp_buf, beta_buf,
        state_f32, (__half*)out_f16, slot_ids, B, num_k_heads, num_v_heads);
    dim3 g2(num_v_heads, B);
    sm70_gdn_decode_gated_rmsnorm_sig_kernel<<<g2, 128, 0, cst>>>(
        (__half*)out_f16, (const __half*)z_buf, (const __half*)norm_w, B, num_v_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_prep_kv_slots_f16(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc, void* vc,
    const int32_t* slot_ids, const int32_t* pos_arr, int32_t B, int32_t max_seq,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    dim3 grid(nqh + nkvh, B);
    sm70_qwen35_gqa_prep_kv_slots_kernel<<<grid, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (__half*)kc, (__half*)vc, slot_ids, pos_arr, B, max_seq, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_decode_gated_slots_f16(
    const void* q, const void* g, const void* kc, const void* vc, void* out,
    const int32_t* slot_ids, const int32_t* pos_arr, int32_t B, int32_t max_seq,
    int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    dim3 grid(nqh, B);
    sm70_qwen35_gqa_decode_gated_slots_kernel<<<grid, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)g, (const __half*)kc, (const __half*)vc, (__half*)out,
        slot_ids, pos_arr, B, max_seq, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
