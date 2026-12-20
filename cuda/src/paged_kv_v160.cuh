#pragma once
// Lucy Engine v1.6.0 Multiscale Runtime CUDA Kernels (Reports #110 + #111 + #113)
// 10 C ABIs: Paged KV (Write/Copy/GQA Split-K/ML5 DSA Pack/ML5 Sparse MQA/Mixed GQA),
// Mixed Ragged GDP (Conv3-SiLU & Rank-3), Async L2 Pinned Block Swap & Hybrid Checkpoint Copy.
// Strict `slot_id < 0` no-op guards throughout for Bucket CUDA Graph padding safety.
// Flat header under cuda/src/ for check_abi_parity.py compatibility (AGENTS.md).
#include "v100_sm70_abi.h"
#include "lucy_ptx_common.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>
#include <math.h>

namespace {

__device__ __forceinline__ float v160_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float v160_softplus_20(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ uint8_t v160_f32_to_e8m0_ceil(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0u) return 1u;
    if (mant != 0u && exp < 254u) exp += 1u;
    return (uint8_t)(exp > 254u ? 254u : exp);
}

__device__ __forceinline__ float v160_e8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ uint8_t v160_f32_to_e2m1_rne(float x) {
    if (!(x == x)) return 0u;
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return (uint8_t)(sign | mag);
}

// ---- 1. Universal Paged KV Write Batch (`slot_id < 0` strict no-op) ----
// k_f16, v_f16: [B, n_kv_heads, head_dim]
// k_pool_f16, v_pool_f16: [num_blocks * block_size, n_kv_heads, head_dim]
// block_tables: [max_slots, max_blocks_per_slot]
__global__ void sm70_paged_kv_write_batch_kernel(
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    __half* __restrict__ k_pool,
    __half* __restrict__ v_pool,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_kv_heads, int32_t head_dim
) {
    const int32_t row_elems = n_kv_heads * head_dim;
    const int64_t total = (int64_t)batch_size * (int64_t)row_elems;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; idx < total; idx += stride) {
        const int32_t b = (int32_t)(idx / row_elems);
        const int32_t e = (int32_t)(idx - (int64_t)b * row_elems);
        const int32_t slot = slot_ids[b];
        if (slot < 0) continue;
        const int32_t pos = positions[b];
        if (pos < 0) continue;
        const int32_t log_blk = pos / block_size;
        if (log_blk >= max_blocks_per_slot) continue;
        const int32_t phys = block_tables[(size_t)slot * (size_t)max_blocks_per_slot + (size_t)log_blk];
        if (phys < 0) continue;
        const int32_t off = pos - log_blk * block_size;
        const size_t dst = ((size_t)phys * (size_t)block_size + (size_t)off) * (size_t)row_elems + (size_t)e;
        k_pool[dst] = k_f16[idx];
        v_pool[dst] = v_f16[idx];
    }
}

// ---- 2. CoW Single Physical Block Fast D2D Copy ----
__global__ void sm70_paged_kv_copy_block_kernel(
    __half* __restrict__ k_pool,
    __half* __restrict__ v_pool,
    int32_t src_blk, int32_t dst_blk, int64_t blk_elems
) {
    const size_t src_base = (size_t)src_blk * (size_t)blk_elems;
    const size_t dst_base = (size_t)dst_blk * (size_t)blk_elems;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    if (((blk_elems & 7) == 0) && ((((uintptr_t)k_pool | (uintptr_t)v_pool) & 15u) == 0u)) {
        const int64_t n4 = blk_elems >> 3;
        const uint4* ks = reinterpret_cast<const uint4*>(k_pool + src_base);
        uint4* kd = reinterpret_cast<uint4*>(k_pool + dst_base);
        const uint4* vs = reinterpret_cast<const uint4*>(v_pool + src_base);
        uint4* vd = reinterpret_cast<uint4*>(v_pool + dst_base);
        for (int64_t i = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; i < n4; i += stride) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; i < blk_elems; i += stride) {
            k_pool[dst_base + (size_t)i] = k_pool[src_base + (size_t)i];
            v_pool[dst_base + (size_t)i] = v_pool[src_base + (size_t)i];
        }
    }
}

// ---- 3. Universal Paged GQA Split-K FlashDecoding (`slot_id < 0` strict no-op) ----
// q_f16: [B, n_q_heads, head_dim], out_f16: [B, n_q_heads, head_dim]
// split_ws_f32 layout (when n_splits > 1): [B, n_q_heads, n_splits, head_dim + 2] -> [acc[0..hd-1], m, l]
__global__ void sm70_paged_gqa_decode_splitk_p1_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ split_ws,
    __half* __restrict__ out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale
) {
    const int32_t sp = (int32_t)blockIdx.x;
    const int32_t qh = (int32_t)blockIdx.y;
    const int32_t b = (int32_t)blockIdx.z;
    if (sp >= n_splits || qh >= n_q_heads || b >= batch_size) return;
    const int32_t slot = slot_ids[b];
    if (slot < 0) return;
    const int32_t seq_len = seq_lens[b];
    if (seq_len <= 0) {
        if (n_splits == 1) {
            __half* orow = out_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
            for (int d = (int)threadIdx.x; d < head_dim; d += 32) orow[d] = __float2half(0.0f);
        } else if (threadIdx.x == 0) {
            const size_t woff = (((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)n_splits + (size_t)sp) * (size_t)(head_dim + 2);
            split_ws[woff + (size_t)head_dim] = -FLT_MAX;
            split_ws[woff + (size_t)head_dim + 1] = 0.0f;
        }
        return;
    }

    const int32_t gqa = n_q_heads / n_kv_heads;
    const int32_t kvh = qh / gqa;
    const int lane = (int)threadIdx.x;
    const int32_t row_kv_elems = n_kv_heads * head_dim;
    const __half* q_ptr = q_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
    const int32_t* bt = block_tables + (size_t)slot * (size_t)max_blocks_per_slot;

    const int32_t chunk = (seq_len + n_splits - 1) / n_splits;
    const int32_t t0 = sp * chunk;
    const int32_t t1 = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    // Up to head_dim <= 256 (8 floats per lane across 32 lanes)
    float qreg[8];
    float acc[8];
    const int n_reg = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = r * 32 + lane;
        qreg[r] = (d < head_dim) ? (__half2float(__ldg(q_ptr + d)) * sm_scale) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    for (int32_t t = t0; t < t1; ++t) {
        const int32_t lb = t / block_size;
        if (lb >= max_blocks_per_slot) break;
        const int32_t phys = bt[lb];
        if (phys < 0) continue;
        const int32_t off = t - lb * block_size;
        const size_t kv_off = ((size_t)phys * (size_t)block_size + (size_t)off) * (size_t)row_kv_elems + (size_t)kvh * (size_t)head_dim;
        const __half* kp = k_pool + kv_off;
        const __half* vp = v_pool + kv_off;
        float dot = 0.0f;
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) dot = fmaf(qreg[r], __half2float(__ldg(kp + d)), dot);
        }
        float score = v160_warp_reduce_sum(dot);
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (l_cur > 0.0f) ? expf(m_cur - new_m) : 0.0f;
        float p = expf(score - new_m);
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) acc[r] = fmaf(acc[r], alpha, p * __half2float(__ldg(vp + d)));
        }
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }

    if (n_splits == 1) {
        __half* orow = out_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
        float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) orow[d] = __float2half(acc[r] * inv);
        }
    } else {
        const size_t woff = (((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)n_splits + (size_t)sp) * (size_t)(head_dim + 2);
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) split_ws[woff + (size_t)d] = acc[r];
        }
        if (lane == 0) {
            split_ws[woff + (size_t)head_dim] = m_cur;
            split_ws[woff + (size_t)head_dim + 1] = l_cur;
        }
    }
}

__global__ void sm70_paged_gqa_decode_splitk_p2_kernel(
    const float* __restrict__ split_ws,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions_opt,
    int32_t skip_le_kv,
    __half* __restrict__ out_f16,
    int32_t batch_size, int32_t n_q_heads, int32_t head_dim, int32_t n_splits
) {
    const int32_t qh = (int32_t)blockIdx.x;
    const int32_t b = (int32_t)blockIdx.y;
    const int32_t d = (int32_t)threadIdx.x;
    if (qh >= n_q_heads || b >= batch_size || d >= head_dim) return;
    if (slot_ids[b] < 0) return;
    if (positions_opt != nullptr) {
        const int32_t pos = positions_opt[b];
        if (pos < 0 || (skip_le_kv > 0 && (pos + 1) <= skip_le_kv)) return;
    }
    const size_t base = ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)n_splits * (size_t)(head_dim + 2);
    float m_max = -FLT_MAX;
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const size_t woff = base + (size_t)sp * (size_t)(head_dim + 2);
        if (split_ws[woff + (size_t)head_dim + 1] > 0.0f) {
            float ms = split_ws[woff + (size_t)head_dim];
            if (ms > m_max) m_max = ms;
        }
    }
    float L = 0.0f, A = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            const size_t woff = base + (size_t)sp * (size_t)(head_dim + 2);
            float ls = split_ws[woff + (size_t)head_dim + 1];
            if (ls > 0.0f) {
                float sc = expf(split_ws[woff + (size_t)head_dim] - m_max);
                L = fmaf(ls, sc, L);
                A = fmaf(split_ws[woff + (size_t)d], sc, A);
            }
        }
    }
    out_f16[((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim + (size_t)d] = __float2half((L > 0.0f) ? (A / L) : 0.0f);
}

// ---- 4. Mistral 5 DSA Paged IndexK FP4+E8M0 Batch Pack (`slot_id < 0` strict no-op) ----
__global__ void sm70_ml5_paged_dsa_indexer_pack_batch_kernel(
    const __half* __restrict__ idx_k_f16,
    uint8_t* __restrict__ ik_fp4_pool,
    uint8_t* __restrict__ ik_sc_pool,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size, int32_t idx_dim
) {
    const int32_t n_blk = idx_dim >> 5;
    const int64_t total = (int64_t)batch_size * (int64_t)n_blk;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t bid = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x; bid < total; bid += stride) {
        const int32_t b = (int32_t)(bid / n_blk);
        const int32_t blk = (int32_t)(bid - (int64_t)b * n_blk);
        const int32_t slot = slot_ids[b];
        if (slot < 0) continue;
        const int32_t pos = positions[b];
        if (pos < 0) continue;
        const int32_t lb = pos / block_size;
        if (lb >= max_blocks_per_slot) continue;
        const int32_t phys = block_tables[(size_t)slot * (size_t)max_blocks_per_slot + (size_t)lb];
        if (phys < 0) continue;
        const int32_t off = pos - lb * block_size;
        const size_t tok_idx = (size_t)phys * (size_t)block_size + (size_t)off;

        const __half* src = idx_k_f16 + (size_t)b * (size_t)idx_dim + (size_t)(blk << 5);
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = __half2float(src[i]);
            vals[i] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float amax_c = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        uint8_t sc_u8 = v160_f32_to_e8m0_ceil(amax_c / 6.0f);
        float sc = v160_e8m0_to_f32(sc_u8);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        ik_sc_pool[tok_idx * (size_t)n_blk + (size_t)blk] = sc_u8;
        uint8_t* dst = ik_fp4_pool + tok_idx * (size_t)(idx_dim >> 1) + (size_t)(blk << 4);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t lo = v160_f32_to_e2m1_rne(vals[2 * i] * inv);
            uint8_t hi = v160_f32_to_e2m1_rne(vals[2 * i + 1] * inv);
            dst[i] = (uint8_t)((lo & 0xFu) | ((hi & 0xFu) << 4));
        }
    }
}

// ---- 5. Mistral 5 DSA Paged Sparse NoPE MQA Split-K (`slot_id < 0` strict no-op) ----
// q_f16: [B, n_q_heads, head_dim], k_pool/v_pool: [num_blocks * block_size, head_dim] (MQA n_kv=1)
// sel_idx_i32: [B, topk] (logical token positions; <0 or >pos skipped)
__global__ void sm70_ml5_paged_mqa_nope_sparse_p1_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_idx_i32,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ split_ws,
    __half* __restrict__ out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t topk, int32_t n_q_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale, int32_t skip_le_kv
) {
    const int32_t sp = (int32_t)blockIdx.x;
    const int32_t qh = (int32_t)blockIdx.y;
    const int32_t b = (int32_t)blockIdx.z;
    if (sp >= n_splits || qh >= n_q_heads || b >= batch_size) return;
    const int32_t slot = slot_ids[b];
    if (slot < 0) return;
    const int32_t pos = positions[b];
    if (pos < 0) return;
    const int32_t kv_end = pos + 1;
    if (skip_le_kv > 0 && kv_end <= skip_le_kv) return;

    const int lane = (int)threadIdx.x;
    const int n_reg = (head_dim + 31) >> 5;
    const __half* q_ptr = q_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
    const int32_t* bt = block_tables + (size_t)slot * (size_t)max_blocks_per_slot;
    const int32_t* sel_row = (sel_idx_i32 != nullptr) ? (sel_idx_i32 + (size_t)b * (size_t)topk) : nullptr;

    float qreg[8];
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = r * 32 + lane;
        qreg[r] = (d < head_dim) ? (__half2float(__ldg(q_ptr + d)) * sm_scale) : 0.0f;
        acc[r] = 0.0f;
    }
    const int32_t n_items = (kv_end < topk) ? kv_end : topk;
    const int32_t chunk = (n_items + n_splits - 1) / n_splits;
    const int32_t s0 = sp * chunk;
    const int32_t s1 = (s0 + chunk < n_items) ? (s0 + chunk) : n_items;

    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    for (int32_t si = s0; si < s1; ++si) {
        const int32_t t = (sel_idx_i32 != nullptr) ? __ldg(sel_row + si) : si;
        if (t < 0 || t >= kv_end) continue;
        const int32_t lb = t / block_size;
        if (lb >= max_blocks_per_slot) continue;
        const int32_t phys = bt[lb];
        if (phys < 0) continue;
        const int32_t off = t - lb * block_size;
        const size_t kv_off = ((size_t)phys * (size_t)block_size + (size_t)off) * (size_t)head_dim;
        const __half* kp = k_pool + kv_off;
        const __half* vp = v_pool + kv_off;
        float dot = 0.0f;
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) dot = fmaf(qreg[r], __half2float(__ldg(kp + d)), dot);
        }
        float score = v160_warp_reduce_sum(dot);
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (l_cur > 0.0f) ? expf(m_cur - new_m) : 0.0f;
        float p = expf(score - new_m);
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) acc[r] = fmaf(acc[r], alpha, p * __half2float(__ldg(vp + d)));
        }
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    if (n_splits == 1) {
        __half* orow = out_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
        float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) orow[d] = __float2half(acc[r] * inv);
        }
    } else {
        const size_t woff = (((size_t)b * (size_t)n_q_heads + (size_t)qh) * (size_t)n_splits + (size_t)sp) * (size_t)(head_dim + 2);
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) split_ws[woff + (size_t)d] = acc[r];
        }
        if (lane == 0) {
            split_ws[woff + (size_t)head_dim] = m_cur;
            split_ws[woff + (size_t)head_dim + 1] = l_cur;
        }
    }
}

// ---- 6. Mixed Prefill + Decode Single-Pass Causal Paged GQA (`token_slot_ids < 0` strict no-op) ----
__global__ void sm70_mixed_prefill_decode_gqa_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ token_slot_ids,
    const int32_t* __restrict__ token_positions,
    __half* __restrict__ out_f16,
    int32_t total_tokens, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, float sm_scale
) {
    const int32_t qh = (int32_t)blockIdx.x;
    const int32_t tok = (int32_t)blockIdx.y;
    if (qh >= n_q_heads || tok >= total_tokens) return;
    const int32_t slot = token_slot_ids[tok];
    if (slot < 0) return;
    const int32_t pos = token_positions[tok];
    if (pos < 0) return;

    const int32_t gqa = n_q_heads / n_kv_heads;
    const int32_t kvh = qh / gqa;
    const int lane = (int)threadIdx.x;
    const int n_reg = (head_dim + 31) >> 5;
    const int32_t row_kv_elems = n_kv_heads * head_dim;
    const __half* q_ptr = q_f16 + ((size_t)tok * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
    const int32_t* bt = block_tables + (size_t)slot * (size_t)max_blocks_per_slot;

    float qreg[8];
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = r * 32 + lane;
        qreg[r] = (d < head_dim) ? (__half2float(__ldg(q_ptr + d)) * sm_scale) : 0.0f;
        acc[r] = 0.0f;
    }
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    const int32_t kv_end = pos + 1;
    for (int32_t t = 0; t < kv_end; ++t) {
        const int32_t lb = t / block_size;
        if (lb >= max_blocks_per_slot) break;
        const int32_t phys = bt[lb];
        if (phys < 0) continue;
        const int32_t off = t - lb * block_size;
        const size_t kv_off = ((size_t)phys * (size_t)block_size + (size_t)off) * (size_t)row_kv_elems + (size_t)kvh * (size_t)head_dim;
        const __half* kp = k_pool + kv_off;
        const __half* vp = v_pool + kv_off;
        float dot = 0.0f;
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) dot = fmaf(qreg[r], __half2float(__ldg(kp + d)), dot);
        }
        float score = v160_warp_reduce_sum(dot);
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (l_cur > 0.0f) ? expf(m_cur - new_m) : 0.0f;
        float p = expf(score - new_m);
        for (int r = 0; r < n_reg; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) acc[r] = fmaf(acc[r], alpha, p * __half2float(__ldg(vp + d)));
        }
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    __half* orow = out_f16 + ((size_t)tok * (size_t)n_q_heads + (size_t)qh) * (size_t)head_dim;
    float inv = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (int r = 0; r < n_reg; ++r) {
        int d = r * 32 + lane;
        if (d < head_dim) orow[d] = __float2half(acc[r] * inv);
    }
}

// ---- 7. Mixed Ragged Conv3-SiLU (`seg_slot_ids[seg] < 0` strict no-op) ----
// x_f16, y_f16: [M_total, dim], w_conv_f16: [dim, 4] (causal depthwise conv k=4: st[0], st[1], st[2], x)
// conv_st_pool_f16: [max_slots, dim, 3]
__global__ void sm70_ml5_gdp_conv3_silu_mixed_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ w_conv_f16,
    __half* __restrict__ conv_st_pool_f16,
    __half* __restrict__ y_f16,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seg_slot_ids,
    int32_t n_segs, int32_t dim
) {
    const int32_t c = (int32_t)blockIdx.x * (int32_t)blockDim.x + (int32_t)threadIdx.x;
    const int32_t seg = (int32_t)blockIdx.y;
    if (c >= dim || seg >= n_segs) return;
    const int32_t slot = seg_slot_ids[seg];
    if (slot < 0) return;
    const int32_t t0 = cu_seqlens[seg];
    const int32_t t1 = cu_seqlens[seg + 1];
    if (t1 <= t0) return;

    const float w0 = __half2float(w_conv_f16[(size_t)c * 4u + 0u]);
    const float w1 = __half2float(w_conv_f16[(size_t)c * 4u + 1u]);
    const float w2 = __half2float(w_conv_f16[(size_t)c * 4u + 2u]);
    const float w3 = __half2float(w_conv_f16[(size_t)c * 4u + 3u]);
    __half* st = conv_st_pool_f16 + ((size_t)slot * (size_t)dim + (size_t)c) * 3u;
    float s0 = __half2float(st[0]);
    float s1 = __half2float(st[1]);
    float s2 = __half2float(st[2]);

    for (int32_t t = t0; t < t1; ++t) {
        const float xt = __half2float(x_f16[(size_t)t * (size_t)dim + (size_t)c]);
        const float z = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
        const float yv = z / (1.0f + expf(-z));
        y_f16[(size_t)t * (size_t)dim + (size_t)c] = __float2half(yv);
        s0 = s1; s1 = s2; s2 = xt;
    }
    st[0] = __float2half(s0);
    st[1] = __float2half(s1);
    st[2] = __float2half(s2);
}

// ---- 8. Mixed Ragged GDP Rank-3 Recurrence (`seg_slot_ids[seg] < 0` strict no-op) ----
// Matches Mistral 5 GDP Rank-3 bit-for-bit across ragged prefill + decode segments in 1 grid launch!
// Grid: dim3(n_heads * 8, n_segs), block: 32 (1 warp handles 8 V-rows x 128 K-cols = 4 cols/lane)
__global__ void __launch_bounds__(32, 8)
sm70_ml5_gdp_rank3_mixed_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ b_f16,
    const __half* __restrict__ d_f16,
    const float* __restrict__ a_log_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ gdp_state_pool_f32,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seg_slot_ids,
    int32_t n_segs, int32_t n_heads, float q_scale, float eps
) {
    const int32_t seg = (int32_t)blockIdx.y;
    if (seg >= n_segs) return;
    const int32_t slot = seg_slot_ids[seg];
    if (slot < 0) return;
    const int32_t t0 = cu_seqlens[seg];
    const int32_t t1 = cu_seqlens[seg + 1];
    if (t1 <= t0) return;

    const int32_t bid = (int32_t)blockIdx.x;
    const int32_t h = bid >> 3;
    const int32_t g = bid & 7;
    if (h >= n_heads) return;
    const int lane = (int)threadIdx.x;
    const int v_base = g * 8;
    const int k_base = lane * 4;

    float* gS = gdp_state_pool_f32 + ((size_t)slot * (size_t)n_heads + (size_t)h) * (64u * 128u);
    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = *reinterpret_cast<const float4*>(gS + (size_t)(v_base + r) * 128u + (size_t)k_base);
    }
    const float a_neg_exp = -expf(a_log_f32[h]);
    const float dt_b = dt_bias_f32[h];

    for (int32_t t = t0; t < t1; ++t) {
        const float dec_in = __half2float(d_f16[(size_t)t * (size_t)n_heads + (size_t)h]) + dt_b;
        const float g_exp = expf(a_neg_exp * v160_softplus_20(dec_in));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r].x *= g_exp; s_reg[r].y *= g_exp;
            s_reg[r].z *= g_exp; s_reg[r].w *= g_exp;
        }
        const __half* k_th = k_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3u * 128u);
        const __half* v_th = v_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3u * 64u);
        const __half* b_th = b_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 3u;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const __half* ku = k_th + (size_t)u * 128u + (size_t)k_base;
            float k0 = __half2float(ku[0]), k1 = __half2float(ku[1]);
            float k2 = __half2float(ku[2]), k3 = __half2float(ku[3]);
            float ss = v160_warp_reduce_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
            float inv = rsqrtf(ss + eps);
            float kv0 = k0 * inv, kv1 = k1 * inv, kv2 = k2 * inv, kv3 = k3 * inv;
            float beta_u = 1.0f / (1.0f + expf(-__half2float(b_th[u])));
            const __half* vu = v_th + (size_t)u * 64u + (size_t)v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = v160_warp_reduce_sum(fmaf(s_reg[r].x, kv0, fmaf(s_reg[r].y, kv1, fmaf(s_reg[r].z, kv2, s_reg[r].w * kv3))));
                float delta = beta_u * (__half2float(vu[r]) - dot);
                s_reg[r].x = fmaf(delta, kv0, s_reg[r].x);
                s_reg[r].y = fmaf(delta, kv1, s_reg[r].y);
                s_reg[r].z = fmaf(delta, kv2, s_reg[r].z);
                s_reg[r].w = fmaf(delta, kv3, s_reg[r].w);
            }
        }
        const __half* qt = q_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 128u + (size_t)k_base;
        float q0 = __half2float(qt[0]), q1 = __half2float(qt[1]);
        float q2 = __half2float(qt[2]), q3 = __half2float(qt[3]);
        float qss = v160_warp_reduce_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
        float qinv = rsqrtf(qss + eps) * q_scale;
        float qv0 = q0 * qinv, qv1 = q1 * qinv, qv2 = q2 * qinv, qv3 = q3 * qinv;
        __half* o_out = out_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 64u + (size_t)v_base;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = v160_warp_reduce_sum(fmaf(s_reg[r].x, qv0, fmaf(s_reg[r].y, qv1, fmaf(s_reg[r].z, qv2, s_reg[r].w * qv3))));
            if (lane == 0) o_out[r] = __float2half(dot);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        *reinterpret_cast<float4*>(gS + (size_t)(v_base + r) * 128u + (size_t)k_base) = s_reg[r];
    }
}

} // anonymous namespace

extern "C" {

v100_status_t v100_sm70_paged_kv_write_batch_f16(
    const void* k_f16, const void* v_f16, void* k_pool_f16, void* v_pool_f16,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_kv_heads, int32_t head_dim, void* st
) {
    if (batch_size <= 0) return V100_OK;
    if (!k_f16 || !v_f16 || !k_pool_f16 || !v_pool_f16 || !block_tables || !slot_ids || !positions
        || max_blocks_per_slot <= 0 || block_size <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    int64_t tot = (int64_t)batch_size * (int64_t)n_kv_heads * (int64_t)head_dim;
    int64_t blks = 1 + (tot - 1) / 256;
    int grid = (int)(blks < 4096 ? blks : 4096);
    sm70_paged_kv_write_batch_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)k_f16, (const __half*)v_f16, (__half*)k_pool_f16, (__half*)v_pool_f16,
        block_tables, slot_ids, positions, batch_size, max_blocks_per_slot, block_size, n_kv_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_paged_kv_copy_block_f16(
    void* k_pool_f16, void* v_pool_f16, int32_t src_blk, int32_t dst_blk,
    int32_t block_size, int32_t n_kv_heads, int32_t head_dim, void* st
) {
    if (!k_pool_f16 || !v_pool_f16 || src_blk < 0 || dst_blk < 0
        || block_size <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    if (src_blk == dst_blk) return V100_OK;
    int64_t blk_elems = (int64_t)block_size * (int64_t)n_kv_heads * (int64_t)head_dim;
    int64_t items = ((blk_elems & 7) == 0) ? (blk_elems >> 3) : blk_elems;
    int64_t blks = 1 + (items - 1) / 256;
    int grid = (int)(blks < 2048 ? blks : 2048);
    sm70_paged_kv_copy_block_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)k_pool_f16, (__half*)v_pool_f16, src_blk, dst_blk, blk_elems);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_paged_gqa_decode_splitk_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* seq_lens,
    void* split_ws_f32, void* out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale, void* st
) {
    if (batch_size <= 0) return V100_OK;
    if (!q_f16 || !k_pool_f16 || !v_pool_f16 || !block_tables || !slot_ids || !seq_lens || !out_f16
        || batch_size > 65535 || max_blocks_per_slot <= 0 || block_size <= 0
        || n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0
        || head_dim <= 0 || head_dim > 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    if (n_splits > 1024) return V100_ERR_INVALID_ARG;
    int32_t eff_splits = (n_splits > 1 && split_ws_f32 != nullptr) ? n_splits : 1;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    sm70_paged_gqa_decode_splitk_p1_kernel<<<dim3((unsigned int)eff_splits, (unsigned int)n_q_heads, (unsigned int)batch_size), 32, 0, cst>>>(
        (const __half*)q_f16, (const __half*)k_pool_f16, (const __half*)v_pool_f16,
        block_tables, slot_ids, seq_lens, (float*)split_ws_f32, (__half*)out_f16,
        batch_size, max_blocks_per_slot, block_size, n_q_heads, n_kv_heads, head_dim, eff_splits, sm_scale);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    if (eff_splits > 1) {
        sm70_paged_gqa_decode_splitk_p2_kernel<<<dim3((unsigned int)n_q_heads, (unsigned int)batch_size), (unsigned int)head_dim, 0, cst>>>(
            (const float*)split_ws_f32, slot_ids, nullptr, 0, (__half*)out_f16, batch_size, n_q_heads, head_dim, eff_splits);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    }
    return V100_OK;
}

v100_status_t v100_sm70_ml5_paged_dsa_indexer_pack_batch_f16(
    const void* idx_k_f16, uint8_t* ik_fp4_pool, uint8_t* ik_sc_pool,
    const int32_t* block_tables, const int32_t* slot_ids, const int32_t* positions,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t idx_dim, void* st
) {
    if (batch_size <= 0) return V100_OK;
    if (!idx_k_f16 || !ik_fp4_pool || !ik_sc_pool || !block_tables || !slot_ids || !positions
        || max_blocks_per_slot <= 0 || block_size <= 0 || idx_dim <= 0 || (idx_dim & 31) != 0) {
        return V100_ERR_INVALID_ARG;
    }
    int64_t tot = (int64_t)batch_size * (int64_t)(idx_dim >> 5);
    int64_t blks = 1 + (tot - 1) / 256;
    int grid = (int)(blks < 4096 ? blks : 4096);
    sm70_ml5_paged_dsa_indexer_pack_batch_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)idx_k_f16, ik_fp4_pool, ik_sc_pool, block_tables, slot_ids, positions,
        batch_size, max_blocks_per_slot, block_size, idx_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_paged_mqa_nope_sparse_batch_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* sel_idx_i32,
    const int32_t* slot_ids, const int32_t* positions,
    void* split_ws_f32, void* out_f16,
    int32_t batch_size, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t topk, int32_t n_q_heads, int32_t head_dim, int32_t n_splits,
    float sm_scale, int32_t skip_le_kv, void* st
) {
    if (batch_size <= 0) return V100_OK;
    if (!q_f16 || !k_pool_f16 || !v_pool_f16 || !block_tables || !slot_ids || !positions || !out_f16
        || batch_size > 65535 || max_blocks_per_slot <= 0 || block_size <= 0 || topk <= 0
        || n_q_heads <= 0 || head_dim <= 0 || head_dim > 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    if (n_splits > 1024) return V100_ERR_INVALID_ARG;
    int32_t eff_splits = (n_splits > 1 && split_ws_f32 != nullptr) ? n_splits : 1;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    sm70_ml5_paged_mqa_nope_sparse_p1_kernel<<<dim3((unsigned int)eff_splits, (unsigned int)n_q_heads, (unsigned int)batch_size), 32, 0, cst>>>(
        (const __half*)q_f16, (const __half*)k_pool_f16, (const __half*)v_pool_f16,
        block_tables, sel_idx_i32, slot_ids, positions, (float*)split_ws_f32, (__half*)out_f16,
        batch_size, max_blocks_per_slot, block_size, topk, n_q_heads, head_dim, eff_splits, sm_scale, skip_le_kv);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    if (eff_splits > 1) {
        sm70_paged_gqa_decode_splitk_p2_kernel<<<dim3((unsigned int)n_q_heads, (unsigned int)batch_size), (unsigned int)head_dim, 0, cst>>>(
            (const float*)split_ws_f32, slot_ids, positions, skip_le_kv, (__half*)out_f16, batch_size, n_q_heads, head_dim, eff_splits);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    }
    return V100_OK;
}

v100_status_t v100_sm70_mixed_prefill_decode_gqa_f16(
    const void* q_f16, const void* k_pool_f16, const void* v_pool_f16,
    const int32_t* block_tables, const int32_t* token_slot_ids, const int32_t* token_positions,
    void* out_f16, int32_t total_tokens, int32_t max_blocks_per_slot, int32_t block_size,
    int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim, float sm_scale, void* st
) {
    if (total_tokens <= 0) return V100_OK;
    if (!q_f16 || !k_pool_f16 || !v_pool_f16 || !block_tables || !token_slot_ids || !token_positions || !out_f16
        || total_tokens > 65535 || max_blocks_per_slot <= 0 || block_size <= 0
        || n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0
        || head_dim <= 0 || head_dim > 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_mixed_prefill_decode_gqa_kernel<<<dim3((unsigned int)n_q_heads, (unsigned int)total_tokens), 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_f16, (const __half*)k_pool_f16, (const __half*)v_pool_f16,
        block_tables, token_slot_ids, token_positions, (__half*)out_f16,
        total_tokens, max_blocks_per_slot, block_size, n_q_heads, n_kv_heads, head_dim, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_conv3_silu_mixed_f16(
    const void* x_f16, const void* w_conv_f16, void* conv_st_pool_f16, void* y_f16,
    const int32_t* cu_seqlens, const int32_t* seg_slot_ids,
    int32_t n_segs, int32_t dim, void* st
) {
    if (n_segs <= 0) return V100_OK;
    if (!x_f16 || !w_conv_f16 || !conv_st_pool_f16 || !y_f16 || !cu_seqlens || !seg_slot_ids
        || n_segs > 65535 || dim <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    int gx = (dim + 255) / 256;
    sm70_ml5_gdp_conv3_silu_mixed_kernel<<<dim3((unsigned int)gx, (unsigned int)n_segs), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_conv_f16, (__half*)conv_st_pool_f16, (__half*)y_f16,
        cu_seqlens, seg_slot_ids, n_segs, dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_rank3_mixed_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* b_f16, const void* d_f16, const void* a_log_f32, const void* dt_bias_f32,
    void* gdp_state_pool_f32, void* out_f16,
    const int32_t* cu_seqlens, const int32_t* seg_slot_ids,
    int32_t n_segs, int32_t n_heads, float q_scale, float eps, void* st
) {
    if (n_segs <= 0) return V100_OK;
    if (!q_f16 || !k_f16 || !v_f16 || !b_f16 || !d_f16 || !a_log_f32 || !dt_bias_f32
        || !gdp_state_pool_f32 || !out_f16 || !cu_seqlens || !seg_slot_ids
        || n_segs > 65535 || n_heads <= 0 || !isfinite(q_scale) || !isfinite(eps)) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_gdp_rank3_mixed_kernel<<<dim3((unsigned int)(n_heads * 8), (unsigned int)n_segs), 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
        (const __half*)b_f16, (const __half*)d_f16, (const float*)a_log_f32, (const float*)dt_bias_f32,
        (float*)gdp_state_pool_f32, (__half*)out_f16, cu_seqlens, seg_slot_ids, n_segs, n_heads, q_scale, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

// direction: 0 = GPU -> Host Pinned (D2H), 1 = Host Pinned -> GPU (H2D)
// Host pointer arrays gpu_blk_ids[n_blocks] and host_blk_ids[n_blocks] coalesce contiguous runs!
v100_status_t v100_sm70_paged_kv_swap_blocks_async_f16(
    void* gpu_pool_f16, void* host_pinned_f16,
    const int32_t* gpu_blk_ids, const int32_t* host_blk_ids,
    int32_t n_blocks, size_t block_bytes, int32_t direction, void* st
) {
    if (n_blocks <= 0 || block_bytes == 0) return V100_OK;
    if (!gpu_pool_f16 || !host_pinned_f16 || !gpu_blk_ids || !host_blk_ids || (direction != 0 && direction != 1)) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    uint8_t* gbase = static_cast<uint8_t*>(gpu_pool_f16);
    uint8_t* hbase = static_cast<uint8_t*>(host_pinned_f16);
    cudaMemcpyKind kind = (direction == 0) ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    int32_t i = 0;
    while (i < n_blocks) {
        int32_t gb0 = gpu_blk_ids[i];
        int32_t hb0 = host_blk_ids[i];
        if (gb0 < 0 || hb0 < 0) return V100_ERR_INVALID_ARG;
        int32_t run = 1;
        while (i + run < n_blocks
            && gpu_blk_ids[i + run] == gb0 + run
            && host_blk_ids[i + run] == hb0 + run) {
            ++run;
        }
        const size_t max_idx = SIZE_MAX / block_bytes;
        if ((size_t)gb0 > max_idx || (size_t)hb0 > max_idx || (size_t)run > max_idx
            || (size_t)gb0 + (size_t)run > max_idx || (size_t)hb0 + (size_t)run > max_idx) {
            return V100_ERR_INVALID_ARG;
        }
        size_t g_off = (size_t)gb0 * block_bytes;
        size_t h_off = (size_t)hb0 * block_bytes;
        size_t nbytes = (size_t)run * block_bytes;
        cudaError_t err = (direction == 0)
            ? cudaMemcpyAsync(hbase + h_off, gbase + g_off, nbytes, kind, cst)
            : cudaMemcpyAsync(gbase + g_off, hbase + h_off, nbytes, kind, cst);
        if (err != cudaSuccess) return V100_ERR_CUDA;
        i += run;
    }
    return V100_OK;
}

// kind: 0 = D2D (L1 GPU checkpoint), 1 = D2H (GPU -> L2 Pinned), 2 = H2D (L2 Pinned -> GPU)
v100_status_t v100_sm70_hybrid_state_ckpt_copy_async_f16(
    void* dst_ptr, const void* src_ptr, size_t state_bytes, int32_t kind, void* st
) {
    if (state_bytes == 0) return V100_OK;
    if (!dst_ptr || !src_ptr) return V100_ERR_INVALID_ARG;
    cudaMemcpyKind ck;
    if (kind == 0) ck = cudaMemcpyDeviceToDevice;
    else if (kind == 1) ck = cudaMemcpyDeviceToHost;
    else if (kind == 2) ck = cudaMemcpyHostToDevice;
    else return V100_ERR_INVALID_ARG;
    cudaError_t err = cudaMemcpyAsync(dst_ptr, src_ptr, state_bytes, ck, static_cast<cudaStream_t>(st));
    return (err == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

} // extern "C"
