#pragma once
#ifndef LUCY_V100_SM70_MONOLITHIC
#include "core_common.cuh"
#endif
#include <float.h>
#include <limits.h>
#include <stdint.h>

/* ==========================================================================
   NemoChonk-Nano-95B-A7B-Preview (Mistral 5) SM70/SM60/SM89/SM120 Kernels
   Formula-matched to Mistral5 official implementation (FP16 activations / FP32 accumulators) (model.py/moe.py/gdp.py/
   wide_residual.py/mlp.py):
     1. WideResidual (3-stream FP32 state, repeat(1,3) init, Read+RMSNorm, Write)
     2. ClampedReLU2 (16.0 * tanh(x / 16.0), max(0, .)^2)
     3. Sigmoid + Router Bias deterministic Top-K (64-bit tie-break, unbiased norm * 3.16)
     4. MXFP4 E2M1 + UE8M0 512E LatentMoE (d_lat=768, d_inter=4096, fused ClampedReLU2)
     5. Causal depthwise conv1d (k=4) + SiLU with state shift
     6. GDP Rank-3 Householder (dk=128, dv=64, H=3, u=0 decay only, u=2 q-read only)
     7. GDP RMSNormGated (norm_before_gate=False, group_size=64)
     8. Causal NoPE MQA (n_kv_heads=1, hd=256, FP32 online softmax)
     9. FP32 Logit Argmax & Top-16 (unemb_logits_in_fp32=true)
   ========================================================================== */

static __device__ __forceinline__ float ml5_e8m0_to_f32(uint8_t e) {
    uint32_t u = (e == 255u) ? 0u : ((e == 0u) ? 0x00400000u : ((uint32_t)e << 23));
    return __uint_as_float(u);
}

static __device__ __forceinline__ void ml5_fp4x4_e2m1_to_h2x2_ptx(
    uint32_t pk16, __half2& h01, __half2& h23
) {
    uint32_t pk_sh4 = pk16 << 4;
    uint32_t t01, t23, u01, u23;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(t01) : "r"(pk16), "r"(pk_sh4));
    asm("prmt.b32 %0, %1, %2, 0x1050;" : "=r"(t23) : "r"(pk16), "r"(pk_sh4));
    uint32_t s01 = t01 & 0x80008000u;
    uint32_t s23 = t23 & 0x80008000u;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u01) : "r"(s01), "r"(t01 >> 3), "r"(0x0E000E00u));
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u23) : "r"(s23), "r"(t23 >> 3), "r"(0x0E000E00u));
    const uint32_t c16384_u = 0x74007400u;
    const __half2 c16384 = *reinterpret_cast<const __half2*>(&c16384_u);
    h01 = __hmul2(*reinterpret_cast<const __half2*>(&u01), c16384);
    h23 = __hmul2(*reinterpret_cast<const __half2*>(&u23), c16384);
}

static __device__ __forceinline__ float ml5_clamped_relu2_f32(float x, float scale) {
    float c = scale * tanhf(x / scale);
    float r = isnan(c) ? c : ((c > 0.0f) ? c : 0.0f);
    return r * r;
}

static __device__ __forceinline__ float ml5_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ml5_softplus_20(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

/* --------------------------------------------------------------------------
   1. WideResidual (num_residuals = 3, FP32 state [M, 3, H])
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_wide_init_f16_to_f32_kernel(
    const __half* __restrict__ emb_f16,
    float* __restrict__ x_state_f32,
    int32_t M, int32_t H
) {
    int64_t tot = (int64_t)M * (int64_t)H;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int64_t m = idx / (int64_t)H;
        int64_t h = idx - m * (int64_t)H;
        float v = __half2float(emb_f16[idx]);
        float* base = x_state_f32 + (size_t)m * 3 * (size_t)H;
        base[h] = v;
        base[(size_t)H + h] = v;
        base[(size_t)2 * H + h] = v;
    }
}

__global__ void sm70_ml5_wide_read_rmsnorm_f16_kernel(
    const float* __restrict__ x_state_f32,
    const float* __restrict__ read_logit_f32,
    const __half* __restrict__ norm_w_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t H, float eps
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float a0 = 1.0f / (1.0f + expf(-read_logit_f32[0]));
    float a1 = 1.0f / (1.0f + expf(-read_logit_f32[1]));
    float a2 = 1.0f / (1.0f + expf(-read_logit_f32[2]));
    const float* s0 = x_state_f32 + (size_t)m * 3 * (size_t)H;
    const float* s1 = s0 + (size_t)H;
    const float* s2 = s1 + (size_t)H;
    __half* dst = out_f16 + (size_t)m * (size_t)H;
    if (!norm_w_f16) {
        for (int64_t h = tid; h < (int64_t)H; h += 256) {
            float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
            dst[h] = __float2half(v);
        }
        return;
    }
    __shared__ float sh_ss[8];
    if (H == 3072) {
        float vr[12];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
            vr[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sh_ss[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sh_ss[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / 3072.0f) + eps);
        }
        __syncthreads();
        float inv = sh_ss[0];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            dst[h] = __float2half(vr[j] * inv * __half2float(norm_w_f16[h]));
        }
        return;
    }
    float ss = 0.0f;
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sh_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_ss[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sh_ss[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = sh_ss[0];
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
        dst[h] = __float2half(v * inv * __half2float(norm_w_f16[h]));
    }
}

__global__ void sm70_ml5_wide_read2_rmsnorm_f16_kernel(
    const float* __restrict__ x_state_f32,
    const float* __restrict__ rl0, const __half* __restrict__ nw0, __half* __restrict__ out0,
    const float* __restrict__ rl1, const __half* __restrict__ nw1, __half* __restrict__ out1,
    int32_t M, int32_t H, float eps
) {
    int32_t which = blockIdx.x;
    int32_t m = blockIdx.y;
    if (which > 1 || m >= M) return;
    const float* rl = (which == 0) ? rl0 : rl1;
    const __half* nw = (which == 0) ? nw0 : nw1;
    __half* dst = ((which == 0) ? out0 : out1) + (size_t)m * (size_t)H;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float a0 = 1.0f / (1.0f + expf(-rl[0]));
    float a1 = 1.0f / (1.0f + expf(-rl[1]));
    float a2 = 1.0f / (1.0f + expf(-rl[2]));
    const float* s0 = x_state_f32 + (size_t)m * 3 * (size_t)H;
    const float* s1 = s0 + (size_t)H;
    const float* s2 = s1 + (size_t)H;
    __shared__ float sh_ss[8];
    if (H == 3072) {
        float vr[12];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
            vr[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sh_ss[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sh_ss[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / 3072.0f) + eps);
        }
        __syncthreads();
        float inv = sh_ss[0];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            dst[h] = __float2half(vr[j] * inv * __half2float(nw[h]));
        }
        return;
    }
    float ss = 0.0f;
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sh_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_ss[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sh_ss[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = sh_ss[0];
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
        dst[h] = __float2half(v * inv * __half2float(nw[h]));
    }
}

__global__ void sm70_ml5_wide_write_read_rmsnorm_f16_kernel(
    float* __restrict__ x_state_f32,
    const __half* __restrict__ upd_f16,
    const float* __restrict__ write_logit_f32,
    const float* __restrict__ ret_logit_f32,
    float max_forget,
    const float* __restrict__ read_logit_f32,
    const __half* __restrict__ norm_w_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t H, float eps
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float w0 = 2.0f / (1.0f + expf(-write_logit_f32[0]));
    float w1 = 2.0f / (1.0f + expf(-write_logit_f32[1]));
    float w2 = 2.0f / (1.0f + expf(-write_logit_f32[2]));
    float r0 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[0]));
    float r1 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[1]));
    float r2 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[2]));
    float a0 = 1.0f / (1.0f + expf(-read_logit_f32[0]));
    float a1 = 1.0f / (1.0f + expf(-read_logit_f32[1]));
    float a2 = 1.0f / (1.0f + expf(-read_logit_f32[2]));
    float* s0 = x_state_f32 + (size_t)m * 3 * (size_t)H;
    float* s1 = s0 + (size_t)H;
    float* s2 = s1 + (size_t)H;
    const __half* upd = upd_f16 + (size_t)m * (size_t)H;
    __half* dst = out_f16 + (size_t)m * (size_t)H;
    __shared__ float sh_ss[8];
    if (H == 3072) {
        float vr[12];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            float u = __half2float(upd[h]);
            float n0 = fmaf(u, w0, s0[h] * r0);
            float n1 = fmaf(u, w1, s1[h] * r1);
            float n2 = fmaf(u, w2, s2[h] * r2);
            s0[h] = n0; s1[h] = n1; s2[h] = n2;
            float v = fmaf(a0, n0, fmaf(a1, n1, a2 * n2));
            vr[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sh_ss[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sh_ss[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sh_ss[0] = rsqrtf(v * (1.0f / 3072.0f) + eps);
        }
        __syncthreads();
        float inv = sh_ss[0];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int h = tid + j * 256;
            dst[h] = __float2half(vr[j] * inv * __half2float(norm_w_f16[h]));
        }
        return;
    }
    float ss = 0.0f;
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float u = __half2float(upd[h]);
        float n0 = fmaf(u, w0, s0[h] * r0);
        float n1 = fmaf(u, w1, s1[h] * r1);
        float n2 = fmaf(u, w2, s2[h] * r2);
        s0[h] = n0; s1[h] = n1; s2[h] = n2;
        float v = fmaf(a0, n0, fmaf(a1, n1, a2 * n2));
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sh_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_ss[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sh_ss[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = sh_ss[0];
    for (int64_t h = tid; h < (int64_t)H; h += 256) {
        float v = fmaf(a0, s0[h], fmaf(a1, s1[h], a2 * s2[h]));
        dst[h] = __float2half(v * inv * __half2float(norm_w_f16[h]));
    }
}

__global__ void sm70_ml5_wide_add2_write_f16_kernel(
    float* __restrict__ x_state_f32,
    const __half* __restrict__ upd_a_f16,
    const __half* __restrict__ upd_b_f16,
    const float* __restrict__ write_logit_f32,
    const float* __restrict__ ret_logit_f32,
    float max_forget,
    int32_t M, int32_t H
) {
    int64_t tot = (int64_t)M * (int64_t)H;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    float w0 = 2.0f / (1.0f + expf(-write_logit_f32[0]));
    float w1 = 2.0f / (1.0f + expf(-write_logit_f32[1]));
    float w2 = 2.0f / (1.0f + expf(-write_logit_f32[2]));
    float r0 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[0]));
    float r1 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[1]));
    float r2 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[2]));
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int64_t m = idx / (int64_t)H;
        int64_t h = idx - m * (int64_t)H;
        float u = __half2float(__float2half(__half2float(upd_a_f16[idx]) + __half2float(upd_b_f16[idx])));
        float* base = x_state_f32 + (size_t)m * 3 * (size_t)H;
        base[h] = fmaf(u, w0, base[h] * r0);
        base[(size_t)H + h] = fmaf(u, w1, base[(size_t)H + h] * r1);
        base[(size_t)2 * H + h] = fmaf(u, w2, base[(size_t)2 * H + h] * r2);
    }
}

__global__ void sm70_ml5_wide_write_f16_kernel(
    float* __restrict__ x_state_f32,
    const __half* __restrict__ upd_f16,
    const float* __restrict__ write_logit_f32,
    const float* __restrict__ ret_logit_f32,
    float max_forget,
    int32_t M, int32_t H
) {
    int64_t tot = (int64_t)M * (int64_t)H;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    float w0 = 2.0f / (1.0f + expf(-write_logit_f32[0]));
    float w1 = 2.0f / (1.0f + expf(-write_logit_f32[1]));
    float w2 = 2.0f / (1.0f + expf(-write_logit_f32[2]));
    float r0 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[0]));
    float r1 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[1]));
    float r2 = 1.0f - max_forget / (1.0f + expf(ret_logit_f32[2]));
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int64_t m = idx / (int64_t)H;
        int64_t h = idx - m * (int64_t)H;
        float u = __half2float(upd_f16[idx]);
        float* base = x_state_f32 + (size_t)m * 3 * (size_t)H;
        base[h] = fmaf(u, w0, base[h] * r0);
        base[(size_t)H + h] = fmaf(u, w1, base[(size_t)H + h] * r1);
        base[(size_t)2 * H + h] = fmaf(u, w2, base[(size_t)2 * H + h] * r2);
    }
}

/* --------------------------------------------------------------------------
   2. ClampedReLU2 (scale = 16.0)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_clamped_relu2_f16_kernel(
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t n, float clamp_scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out_f16[i] = __float2half(ml5_clamped_relu2_f32(__half2float(x_f16[i]), clamp_scale));
    }
}

/* --------------------------------------------------------------------------
   3. Sigmoid + Bias Deterministic Top-K Router (E <= 1024, top_k <= 32)
   -------------------------------------------------------------------------- */
static __device__ __forceinline__ uint64_t ml5_score_tie_key(float score, int32_t e, int32_t E) {
    /* Exclude NaN candidates via 0 sentinel; valid finite/-inf keys are always > 0 */
    if (isnan(score)) return 0ull;
    uint32_t bits = __float_as_uint(score);
    uint32_t ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
    return ((uint64_t)ord << 32) | (uint64_t)(uint32_t)(E - 1 - e);
}

__global__ void sm70_ml5_sigmoid_bias_topk_f32_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M, int32_t E, int32_t top_k, float routed_scale
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ uint64_t sh_keys[1024];
    __shared__ float sh_probs[1024];
    __shared__ uint64_t sh_wmax[8];
    __shared__ int32_t sh_sel_ids[32];
    __shared__ float sh_sel_p[32];

    const float* lrow = logits_f32 + (size_t)m * (size_t)E;
    for (int e = tid; e < E; e += 256) {
        float lv = lrow[e];
        float bv = bias_f32 ? bias_f32[e] : 0.0f;
        if (isnan(lv) || isnan(bv)) {
            sh_probs[e] = 0.0f;
            sh_keys[e] = 0ull;
        } else {
            float p = 1.0f / (1.0f + expf(-lv));
            float sc = p + bv;
            sh_probs[e] = p;
            sh_keys[e] = ml5_score_tie_key(sc, e, E);
        }
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = 0ull;
        for (int e = tid; e < E; e += 256) {
            uint64_t kv = sh_keys[e];
            if (kv > best) best = kv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t lo = (uint32_t)(best & 0xFFFFFFFFull);
            uint32_t hi = (uint32_t)(best >> 32);
            uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, off);
            uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, off);
            uint64_t cand = ((uint64_t)ohi << 32) | (uint64_t)olo;
            if (cand > best) best = cand;
        }
        if (lane == 0) sh_wmax[wid] = best;
        __syncthreads();
        if (tid == 0) {
            uint64_t gbest = 0ull;
            for (int w = 0; w < 8; ++w) {
                if (sh_wmax[w] > gbest) gbest = sh_wmax[w];
            }
            if (gbest == 0ull) {
                sh_sel_ids[k] = -1;
                sh_sel_p[k] = 0.0f;
            } else {
                int32_t win_e = E - 1 - (int32_t)(gbest & 0xFFFFFFFFull);
                if (win_e < 0) win_e = 0;
                if (win_e >= E) win_e = E - 1;
                sh_sel_ids[k] = win_e;
                sh_sel_p[k] = sh_probs[win_e];
                sh_keys[win_e] = 0ull;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_p += sh_sel_p[k];
        float denom = sum_p + 1e-20f;
        int32_t* id_out = topk_ids + (size_t)m * (size_t)top_k;
        float* wt_out = topk_weights + (size_t)m * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = sh_sel_ids[k];
            wt_out[k] = (sh_sel_ids[k] >= 0 && sum_p > 0.0f) ? ((sh_sel_p[k] / denom) * routed_scale) : 0.0f;
        }
    }
}

/* --------------------------------------------------------------------------
   4. MXFP4 E2M1 + UE8M0 LatentMoE (w1 + fused ClampedReLU2 -> w2 weighted sum)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_mxfp4_w1_crelu2_kernel(
    const __half* __restrict__ h_lat_f16,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ sc1_u8,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ mid_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter, float clamp_scale
) {
    int32_t slot = blockIdx.y;
    if (slot >= M * top_k) return;
    int32_t eid = topk_ids[slot];
    int32_t le = eid - e_start;
    if (le < 0 || le >= e_local) return;
    int32_t m = slot / top_k;
    const __half* x_row = h_lat_f16 + (size_t)m * (size_t)d_lat;
    __shared__ float sh_x[768];
    const bool use_sh = (d_lat <= 768);
    if (use_sh) {
        int tid = threadIdx.y * 32 + threadIdx.x;
        for (int i = tid; i < d_lat; i += 256) {
            sh_x[i] = __half2float(x_row[i]);
        }
        __syncthreads();
    }
    int32_t row = blockIdx.x * 8 + threadIdx.y;
    if (row >= d_inter) return;
    int lane = threadIdx.x;
    int32_t n_blk = d_lat >> 5;
    int32_t row_bytes = d_lat >> 1;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        w1_u8 + ((size_t)le * (size_t)d_inter + (size_t)row) * (size_t)row_bytes
    );
    const uint8_t* s_row = sc1_u8 + ((size_t)le * (size_t)d_inter + (size_t)row) * (size_t)n_blk;

    float acc = 0.0f;
    for (int g = lane; g < n_blk; g += 32) {
        uint4 q4 = __ldg(w_u4 + g);
        float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
        uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
        float blk_dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __half2 h0, h1, h2, h3;
            ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
            ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            if (use_sh) {
                const float* xs = sh_x + (g << 5) + (b << 3);
                blk_dot = fmaf(f0.x, xs[0], fmaf(f0.y, xs[1], fmaf(f1.x, xs[2], fmaf(f1.y, xs[3],
                          fmaf(f2.x, xs[4], fmaf(f2.y, xs[5], fmaf(f3.x, xs[6], fmaf(f3.y, xs[7], blk_dot))))))));
            } else {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + (g << 5) + (b << 3)));
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                blk_dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                          fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, blk_dot))))))));
            }
        }
        acc = fmaf(blk_dot, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        mid_f16[(size_t)slot * (size_t)d_inter + (size_t)row] =
            __float2half(ml5_clamped_relu2_f32(acc, clamp_scale));
    }
}

__global__ void sm70_ml5_mxfp4_w2_reduce_kernel(
    const __half* __restrict__ mid_f16,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ sc2_u8,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter
) {
    int32_t m = blockIdx.y;
    int32_t row = blockIdx.x * 8 + threadIdx.y;
    if (m >= M || row >= d_lat) return;
    int lane = threadIdx.x;
    int32_t n_blk = d_inter >> 5;
    int32_t row_bytes = d_inter >> 1;

    float tot = 0.0f;
    for (int ks = 0; ks < top_k; ++ks) {
        int32_t slot = m * top_k + ks;
        int32_t le = topk_ids[slot] - e_start;
        if (le < 0 || le >= e_local) continue;
        float wt = topk_weights[slot];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            w2_u8 + ((size_t)le * (size_t)d_lat + (size_t)row) * (size_t)row_bytes
        );
        const uint8_t* s_row = sc2_u8 + ((size_t)le * (size_t)d_lat + (size_t)row) * (size_t)n_blk;
        const __half* x_row = mid_f16 + (size_t)slot * (size_t)d_inter;
        float acc = 0.0f;
        for (int g = lane; g < n_blk; g += 32) {
            uint4 q4 = __ldg(w_u4 + g);
            float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
            uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
            float blk_dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                __half2 h0, h1, h2, h3;
                ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
                ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + (g << 5) + (b << 3)));
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                blk_dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                          fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, blk_dot))))))));
            }
            acc = fmaf(blk_dot, sc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) tot = fmaf(acc, wt, tot);
    }
    if (lane == 0) {
        y_f16[(size_t)m * (size_t)d_lat + (size_t)row] = __float2half(tot);
    }
}

/* Phase 2B Fast Grouped MXFP4 LatentMoE (M<=4, d_lat=768, d_inter=4096): 0 idle lanes in w1, shared mid in w2, 1x weight load per unique expert */
struct sm70_ml5_moe_grp_t {
    int32_t le;
    int32_t count;
    int32_t tok[4];
    int32_t slot[4];
};

struct sm70_ml5_moe_grp8_t {
    int32_t le;
    int32_t count;
    int32_t tok[8];
    int32_t slot[8];
};

static constexpr size_t ML5_MOE_WS_PF8_GROUPS_OFF = 0u;
static constexpr size_t ML5_MOE_WS_PF8_NUM_OFF    = 92160u; // 1280 * 72
static constexpr size_t ML5_MOE_WS_PF8_YGRP_OFF   = 92416u; // 256B aligned
static constexpr size_t ML5_MOE_WS_PF8_MIN_BYTES  = 92416u + (size_t)1280u * 768u * sizeof(float);

/* Deterministic 128-thread parallel group builder for M=5..128 packing up to 8 tokens per expert */
__global__ void sm70_ml5_moe_build_groups_pf8_kernel(
    const int32_t* __restrict__ topk_ids,
    sm70_ml5_moe_grp8_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t sh_tids[1280];
    __shared__ int32_t sh_off[128];
    const int32_t tid = threadIdx.x;
    int32_t total = M * top_k;
    if (total > 1280) total = 1280;
    for (int32_t s = tid; s < total; s += 128) {
        sh_tids[s] = topk_ids[s];
    }
    __syncthreads();
    const int64_t target_e = (int64_t)e_start + (int64_t)tid;
    int32_t my_cnt = 0;
    if (tid < e_local) {
        for (int32_t s = 0; s < total; ++s) {
            if ((int64_t)sh_tids[s] == target_e) my_cnt += 1;
        }
        sh_off[tid] = (my_cnt + 7) >> 3;
    } else if (tid < 128) {
        sh_off[tid] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t acc = 0;
        const int32_t lim = (e_local < 128) ? e_local : 128;
        for (int32_t e = 0; e < lim; ++e) {
            int32_t g = sh_off[e];
            sh_off[e] = acc;
            acc += g;
        }
        if (acc > 1280) acc = 1280;
        *d_num_groups = acc;
    }
    __syncthreads();
    if (tid < e_local && my_cnt > 0) {
        int32_t g_out = sh_off[tid];
        sm70_ml5_moe_grp8_t cur;
        cur.le = tid;
        cur.count = 0;
        for (int32_t s = 0; s < total; ++s) {
            if ((int64_t)sh_tids[s] == target_e) {
                cur.tok[cur.count] = s / top_k;
                cur.slot[cur.count] = s;
                cur.count += 1;
                if (cur.count == 8) {
                    if (g_out < 1280) groups[g_out] = cur;
                    g_out += 1;
                    cur.count = 0;
                }
            }
        }
        if (cur.count > 0 && g_out < 1280) {
            groups[g_out] = cur;
        }
    }
}

static constexpr size_t ML5_MOE_WS_HYB_HOT_GROUPS_OFF  = 0u;      // 256 * 136 = 34816 B
static constexpr size_t ML5_MOE_WS_HYB_COLD_GROUPS_OFF = 34816u;  // 1280 * 72 = 92160 B (256B aligned)
static constexpr size_t ML5_MOE_WS_HYB_NUMS_OFF        = 126976u; // [0]=n_hot, [1]=n_cold
static constexpr size_t ML5_MOE_WS_HYB_YGRP_OFF        = 127232u; // 256B aligned
static constexpr size_t ML5_MOE_WS_HYB_MIN_BYTES       = 127232u + (size_t)1280u * 768u * sizeof(float); // 3.87 MiB <= 4.50 MiB
static constexpr int32_t ML5_MOE_HYB_HOT_THRESH        = 6;       // >=6 tokens/expert -> WMMA16; 1..5 -> HBM-bound c8

/* Deterministic 128-thread hybrid group builder: routes hot experts (>=6 tokens, packed up to 16/grp)
 * to Volta WMMA16 Tensor Cores and cold experts (1..5 tokens) to HBM-bandwidth-bound c8 scalar kernel. */
__global__ void sm70_ml5_moe_build_groups_hybrid_kernel(
    const int32_t* __restrict__ topk_ids,
    lucy_q_moe_grp16_t* __restrict__ hot_groups,
    sm70_ml5_moe_grp8_t* __restrict__ cold_groups,
    int32_t* __restrict__ d_nums,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t sh_tids[1280];
    __shared__ int32_t sh_hot_off[128];
    __shared__ int32_t sh_cold_off[128];
    const int32_t tid = threadIdx.x;
    int32_t total = M * top_k;
    if (total > 1280) total = 1280;
    for (int32_t s = tid; s < total; s += 128) {
        sh_tids[s] = topk_ids[s];
    }
    __syncthreads();
    const int64_t target_e = (int64_t)e_start + (int64_t)tid;
    int32_t my_cnt = 0;
    if (tid < e_local) {
        for (int32_t s = 0; s < total; ++s) {
            if ((int64_t)sh_tids[s] == target_e) my_cnt += 1;
        }
        if (my_cnt >= ML5_MOE_HYB_HOT_THRESH) {
            sh_hot_off[tid] = (my_cnt + 15) >> 4;
            sh_cold_off[tid] = 0;
        } else {
            sh_hot_off[tid] = 0;
            sh_cold_off[tid] = (my_cnt > 0) ? 1 : 0;
        }
    } else if (tid < 128) {
        sh_hot_off[tid] = 0;
        sh_cold_off[tid] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t h_acc = 0, c_acc = 0;
        const int32_t lim = (e_local < 128) ? e_local : 128;
        for (int32_t e = 0; e < lim; ++e) {
            int32_t hg = sh_hot_off[e];
            int32_t cg = sh_cold_off[e];
            sh_hot_off[e] = h_acc;
            sh_cold_off[e] = c_acc;
            h_acc += hg;
            c_acc += cg;
        }
        if (h_acc > 256) h_acc = 256;
        if (c_acc > 1280) c_acc = 1280;
        d_nums[0] = h_acc;
        d_nums[1] = c_acc;
    }
    __syncthreads();
    if (tid < e_local && my_cnt > 0) {
        if (my_cnt >= ML5_MOE_HYB_HOT_THRESH) {
            int32_t g_out = sh_hot_off[tid];
            lucy_q_moe_grp16_t cur;
            cur.le = tid;
            cur.count = 0;
            for (int32_t s = 0; s < total; ++s) {
                if ((int64_t)sh_tids[s] == target_e) {
                    cur.tok[cur.count] = s / top_k;
                    cur.slot[cur.count] = s;
                    cur.count += 1;
                    if (cur.count == 16) {
                        if (g_out < 256) hot_groups[g_out] = cur;
                        g_out += 1;
                        cur.count = 0;
                    }
                }
            }
            if (cur.count > 0 && g_out < 256) {
                hot_groups[g_out] = cur;
            }
        } else {
            int32_t g_out = sh_cold_off[tid];
            sm70_ml5_moe_grp8_t cur;
            cur.le = tid;
            cur.count = 0;
            for (int32_t s = 0; s < total; ++s) {
                if ((int64_t)sh_tids[s] == target_e) {
                    cur.tok[cur.count] = s / top_k;
                    cur.slot[cur.count] = s;
                    cur.count += 1;
                }
            }
            if (cur.count > 0 && g_out < 1280) {
                cold_groups[g_out] = cur;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 3)
sm70_ml5_mxfp4_w1_grp768_c8_kernel(
    const __half* __restrict__ h_lat_f16,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ sc1_u8,
    const sm70_ml5_moe_grp8_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    float clamp_scale
) {
    __shared__ sm70_ml5_moe_grp8_t sh_grp;
    __shared__ uint4 sh_x[8][96]; // 12 KB smem -> 3-4 blocks/SM on V100 & P100
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int sub = lane >> 3;
    const int slane = lane & 7;
    const int32_t row = blockIdx.x * 32 + wid * 4 + sub;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int cnt = (sh_grp.count <= 8) ? sh_grp.count : 8;
        for (int c = 0; c < cnt; ++c) {
            if (tid < 96) {
                const uint4* xr = reinterpret_cast<const uint4*>(h_lat_f16 + (size_t)sh_grp.tok[c] * 768);
                sh_x[c][tid] = __ldg(xr + tid);
            }
        }
        __syncthreads();
        if (row < 4096) {
            const size_t ridx = (size_t)sh_grp.le * 4096 + (size_t)row;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w1_u8 + ridx * 384);
            const uint8_t* s_row = sc1_u8 + ridx * 24;
            float acc[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                int g = slane + step * 8;
                uint4 q4 = __ldg(w_u4 + g);
                float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
                uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
                float bdot[8];
                #pragma unroll
                for (int c = 0; c < 8; ++c) bdot[c] = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    __half2 h0, h1, h2, h3;
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2);
                    float2 f3 = __half22float2(h3);
                    const int u4_idx = (g << 2) + b;
                    for (int c = 0; c < cnt; ++c) {
                        uint4 xv = sh_x[c][u4_idx];
                        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                        float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                        float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                        float s = bdot[c];
                        s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
                        s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
                        s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
                        s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
                        bdot[c] = s;
                    }
                }
                for (int c = 0; c < cnt; ++c) {
                    acc[c] = fmaf(bdot[c], sc, acc[c]);
                }
            }
            for (int c = 0; c < cnt; ++c) {
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 4);
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 2);
                acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 1);
                if (slane == 0) {
                    mid_f16[(size_t)sh_grp.slot[c] * 4096 + (size_t)row] =
                        __float2half(ml5_clamped_relu2_f32(acc[c], clamp_scale));
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
sm70_ml5_mxfp4_w2_grp768_c8_kernel(
    const __half* __restrict__ mid_f16,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ sc2_u8,
    const sm70_ml5_moe_grp8_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_grp
) {
    __shared__ sm70_ml5_moe_grp8_t sh_grp;
    // 4 chunks of 1024 half = 128 uint4 -> 16 KB smem (2-3 blocks/SM on V100 & P100)
    __shared__ uint4 sh_mid[8][128];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t row = blockIdx.x * 8 + wid;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int cnt = (sh_grp.count <= 8) ? sh_grp.count : 8;
        float acc[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

        const size_t ridx = (size_t)sh_grp.le * 768 + (size_t)((row < 768) ? row : 0);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_u8 + ridx * 2048);
        const uint8_t* s_row = sc2_u8 + ridx * 128;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int u4_off = chunk * 128;
            for (int c = 0; c < cnt; ++c) {
                if (tid < 128) {
                    const uint4* mr = reinterpret_cast<const uint4*>(mid_f16 + (size_t)sh_grp.slot[c] * 4096);
                    sh_mid[c][tid] = __ldg(mr + u4_off + tid);
                }
            }
            __syncthreads();
            if (row < 768) {
                int g = chunk * 32 + lane;
                uint4 q4 = __ldg(w_u4 + g);
                float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
                uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
                float bdot[8];
                #pragma unroll
                for (int c = 0; c < 8; ++c) bdot[c] = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    __half2 h0, h1, h2, h3;
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2);
                    float2 f3 = __half22float2(h3);
                    const int loc_u4 = (lane << 2) + b;
                    for (int c = 0; c < cnt; ++c) {
                        uint4 xv = sh_mid[c][loc_u4];
                        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                        float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                        float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                        float s = bdot[c];
                        s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
                        s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
                        s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
                        s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
                        bdot[c] = s;
                    }
                }
                for (int c = 0; c < cnt; ++c) {
                    acc[c] = fmaf(bdot[c], sc, acc[c]);
                }
            }
            __syncthreads();
        }
        if (row < 768) {
            for (int c = 0; c < cnt; ++c) {
                float s = warp_reduce_sum(acc[c]);
                if (lane == 0) {
                    y_grp[(size_t)sh_grp.slot[c] * 768 + (size_t)row] = s;
                }
            }
        }
        __syncthreads();
    }
}

static constexpr size_t ML5_MOE_WS_GROUPS_OFF    = 0u;
static constexpr size_t ML5_MOE_WS_NUM_OFF       = 2816u;
static constexpr size_t ML5_MOE_WS_YGRP_OFF      = 3072u;
static constexpr size_t ML5_MOE_WS_MIN_BYTES     = 3072u + (size_t)64u * 768u * sizeof(float);
static constexpr size_t ML5_MOE_WS_PF_GROUPS_OFF = 0u;
static constexpr size_t ML5_MOE_WS_PF_NUM_OFF    = 51200u;
static constexpr size_t ML5_MOE_WS_PF_YGRP_OFF   = 51456u;
static constexpr size_t ML5_MOE_WS_PF_MIN_BYTES  = 51456u + (size_t)1280u * 768u * sizeof(float);

/* Deterministic 128-thread parallel group builder for prefill M=5..128 (m_topk<=1280, e_local<=128) */
__global__ void sm70_ml5_moe_build_groups_pf_kernel(
    const int32_t* __restrict__ topk_ids,
    sm70_ml5_moe_grp_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t sh_tids[1280];
    __shared__ int32_t sh_off[128];
    const int32_t tid = threadIdx.x;
    int32_t total = M * top_k;
    if (total > 1280) total = 1280;
    for (int32_t s = tid; s < total; s += 128) {
        sh_tids[s] = topk_ids[s];
    }
    __syncthreads();
    const int64_t target_e = (int64_t)e_start + (int64_t)tid;
    int32_t my_cnt = 0;
    if (tid < e_local) {
        for (int32_t s = 0; s < total; ++s) {
            if ((int64_t)sh_tids[s] == target_e) my_cnt += 1;
        }
        sh_off[tid] = (my_cnt + 3) >> 2;
    } else if (tid < 128) {
        sh_off[tid] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t acc = 0;
        const int32_t lim = (e_local < 128) ? e_local : 128;
        for (int32_t e = 0; e < lim; ++e) {
            int32_t g = sh_off[e];
            sh_off[e] = acc;
            acc += g;
        }
        if (acc > 1280) acc = 1280;
        *d_num_groups = acc;
    }
    __syncthreads();
    if (tid < e_local && my_cnt > 0) {
        int32_t g_out = sh_off[tid];
        sm70_ml5_moe_grp_t cur;
        cur.le = tid;
        cur.count = 0;
        for (int32_t s = 0; s < total; ++s) {
            if ((int64_t)sh_tids[s] == target_e) {
                cur.tok[cur.count] = s / top_k;
                cur.slot[cur.count] = s;
                cur.count += 1;
                if (cur.count == 4) {
                    if (g_out < 1280) groups[g_out] = cur;
                    g_out += 1;
                    cur.count = 0;
                }
            }
        }
        if (cur.count > 0 && g_out < 1280) {
            groups[g_out] = cur;
        }
    }
}

__global__ void sm70_ml5_moe_build_groups_m4_kernel(
    const int32_t* __restrict__ topk_ids,
    sm70_ml5_moe_grp_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t max_c
) {
    __shared__ sm70_ml5_moe_grp_t sh_loc[64];
    __shared__ int32_t sh_ng;
    int tid = threadIdx.x;
    if (tid == 0) {
        int32_t total = M * top_k;
        if (total > 64) total = 64;
        int32_t mc = (max_c < 1) ? 1 : ((max_c > 4) ? 4 : max_c);
        int32_t ng = 0;
        for (int32_t s = 0; s < total; ++s) {
            int32_t le = topk_ids[s] - e_start;
            if (le < 0 || le >= e_local) continue;
            int32_t m = s / top_k;
            int32_t found = -1;
            for (int32_t g = 0; g < ng; ++g) {
                if (sh_loc[g].le == le && sh_loc[g].count < mc) {
                    found = g;
                    break;
                }
            }
            if (found >= 0) {
                int32_t c = sh_loc[found].count;
                sh_loc[found].tok[c] = m;
                sh_loc[found].slot[c] = s;
                sh_loc[found].count = c + 1;
            } else if (ng < 64) {
                sh_loc[ng].le = le;
                sh_loc[ng].count = 1;
                sh_loc[ng].tok[0] = m;
                sh_loc[ng].slot[0] = s;
                ng += 1;
            }
        }
        sh_ng = ng;
        *d_num_groups = ng;
    }
    __syncthreads();
    int32_t ng = sh_ng;
    if (tid < ng) {
        groups[tid] = sh_loc[tid];
    }
}

static __device__ __forceinline__ float ml5_h2_sum(__half2 v) {
    float2 f = __half22float2(v);
    return f.x + f.y;
}

template <int MAX_C>
__global__ void __launch_bounds__(256, 3)
sm70_ml5_mxfp4_w1_grp768_kernel(
    const __half* __restrict__ h_lat_f16,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ sc1_u8,
    const sm70_ml5_moe_grp_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    float clamp_scale
) {
    __shared__ sm70_ml5_moe_grp_t sh_grp;
    __shared__ uint4 sh_x[MAX_C][96]; // 96 * 8 half = 768 half (1.5 KB * MAX_C)
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int sub = lane >> 3;
    const int slane = lane & 7;
    const int32_t row = blockIdx.x * 32 + wid * 4 + sub;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int cnt = (sh_grp.count <= MAX_C) ? sh_grp.count : MAX_C;
        for (int c = 0; c < cnt; ++c) {
            if (tid < 96) {
                const uint4* xr = reinterpret_cast<const uint4*>(h_lat_f16 + (size_t)sh_grp.tok[c] * 768);
                sh_x[c][tid] = __ldg(xr + tid);
            }
        }
        __syncthreads();
        if (row < 4096) {
            const size_t ridx = (size_t)sh_grp.le * 4096 + (size_t)row;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w1_u8 + ridx * 384);
            const uint8_t* s_row = sc1_u8 + ridx * 24;
            float acc[MAX_C];
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;

            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                int g = slane + step * 8;
                uint4 q4 = __ldg(w_u4 + g);
                float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
                uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
                float bdot[MAX_C];
                #pragma unroll
                for (int c = 0; c < MAX_C; ++c) bdot[c] = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    __half2 h0, h1, h2, h3;
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
                    ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2);
                    float2 f3 = __half22float2(h3);
                    const int u4_idx = (g << 2) + b;
                    #pragma unroll
                    for (int c = 0; c < MAX_C; ++c) {
                        if (c < cnt) {
                            uint4 xv = sh_x[c][u4_idx];
                            float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                            float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                            float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                            float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                            float s = bdot[c];
                            s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
                            s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
                            s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
                            s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
                            bdot[c] = s;
                        }
                    }
                }
                #pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    if (c < cnt) acc[c] = fmaf(bdot[c], sc, acc[c]);
                }
            }
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 4);
                    acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 2);
                    acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], 1);
                    if (slane == 0) {
                        mid_f16[(size_t)sh_grp.slot[c] * 4096 + (size_t)row] =
                            __float2half(ml5_clamped_relu2_f32(acc[c], clamp_scale));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int MAX_C>
__global__ void __launch_bounds__(256, (MAX_C == 1 ? 3 : 2))
sm70_ml5_mxfp4_w2_grp768_kernel(
    const __half* __restrict__ mid_f16,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ sc2_u8,
    const sm70_ml5_moe_grp_t* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_grp
) {
    __shared__ sm70_ml5_moe_grp_t sh_grp;
    // 2 chunks of 2048 half = 256 uint4 -> 4 KB * MAX_C (M=1: 4KB, M=4: 16KB -> high SM occupancy!)
    __shared__ uint4 sh_mid[MAX_C][256];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t row = blockIdx.x * 8 + wid;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        const int cnt = (sh_grp.count <= MAX_C) ? sh_grp.count : MAX_C;
        float acc[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;

        const size_t ridx = (size_t)sh_grp.le * 768 + (size_t)((row < 768) ? row : 0);
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_u8 + ridx * 2048);
        const uint8_t* s_row = sc2_u8 + ridx * 128;

        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int u4_off = chunk * 256;
            for (int c = 0; c < cnt; ++c) {
                const uint4* mr = reinterpret_cast<const uint4*>(mid_f16 + (size_t)sh_grp.slot[c] * 4096);
                sh_mid[c][tid] = __ldg(mr + u4_off + tid);
            }
            __syncthreads();
            if (row < 768) {
                const int g_base = chunk * 64;
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    int g = g_base + lane + step * 32;
                    uint4 q4 = __ldg(w_u4 + g);
                    float sc = ml5_e8m0_to_f32(__ldg(s_row + g));
                    uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
                    float bdot[MAX_C];
                    #pragma unroll
                    for (int c = 0; c < MAX_C; ++c) bdot[c] = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        __half2 h0, h1, h2, h3;
                        ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] & 0xFFFFu, h0, h1);
                        ml5_fp4x4_e2m1_to_h2x2_ptx(qw[b] >> 16,     h2, h3);
                        float2 f0 = __half22float2(h0);
                        float2 f1 = __half22float2(h1);
                        float2 f2 = __half22float2(h2);
                        float2 f3 = __half22float2(h3);
                        const int loc_u4 = ((lane + step * 32) << 2) + b;
                        #pragma unroll
                        for (int c = 0; c < MAX_C; ++c) {
                            if (c < cnt) {
                                uint4 xv = sh_mid[c][loc_u4];
                                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                                float s = bdot[c];
                                s = fmaf(f0.x, x0.x, s); s = fmaf(f0.y, x0.y, s);
                                s = fmaf(f1.x, x1.x, s); s = fmaf(f1.y, x1.y, s);
                                s = fmaf(f2.x, x2.x, s); s = fmaf(f2.y, x2.y, s);
                                s = fmaf(f3.x, x3.x, s); s = fmaf(f3.y, x3.y, s);
                                bdot[c] = s;
                            }
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < MAX_C; ++c) {
                        if (c < cnt) acc[c] = fmaf(bdot[c], sc, acc[c]);
                    }
                }
            }
            __syncthreads();
        }
        if (row < 768) {
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < cnt) {
                    float s = warp_reduce_sum(acc[c]);
                    if (lane == 0) {
                        y_grp[(size_t)sh_grp.slot[c] * 768 + (size_t)row] = s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void sm70_ml5_moe_reduce_slots768_kernel(
    const float* __restrict__ y_grp,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    for (int32_t d = threadIdx.x; d < 768; d += 256) {
        float tot = 0.0f;
        for (int32_t ks = 0; ks < top_k; ++ks) {
            int32_t slot = m * top_k + ks;
            int32_t le = topk_ids[slot] - e_start;
            if (le >= 0 && le < e_local) {
                tot = fmaf(y_grp[(size_t)slot * 768 + (size_t)d], topk_weights[slot], tot);
            }
        }
        y_f16[(size_t)m * 768 + (size_t)d] = __float2half(tot);
    }
}

__global__ void sm70_ml5_embed_lookup_f16_kernel(
    const int32_t* __restrict__ d_tok_ids,
    const __half* __restrict__ emb_table_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t H, int32_t vocab_size
) {
    int32_t m = blockIdx.y;
    if (m >= M) return;
    int32_t tid = d_tok_ids[m];
    int32_t h8 = H >> 3;
    int32_t i8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 >= h8) return;
    uint4* dst = reinterpret_cast<uint4*>(out_f16 + (size_t)m * (size_t)H);
    if (tid >= 0 && tid < vocab_size) {
        const uint4* src = reinterpret_cast<const uint4*>(emb_table_f16 + (size_t)tid * (size_t)H);
        dst[i8] = __ldg(src + i8);
    } else {
        dst[i8] = make_uint4(0u, 0u, 0u, 0u);
    }
}

/* --------------------------------------------------------------------------
   5. Causal Depthwise Conv1d (K=4) + SiLU with In-Place State Update [C, 3]
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_causal_conv1d_silu_k4_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ w_f16,
    __half* __restrict__ conv_state_f16,
    __half* __restrict__ y_f16,
    int32_t M, int32_t C
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; c < (int64_t)C; c += stride) {
        float w0 = __half2float(w_f16[(size_t)c * 4 + 0]);
        float w1 = __half2float(w_f16[(size_t)c * 4 + 1]);
        float w2 = __half2float(w_f16[(size_t)c * 4 + 2]);
        float w3 = __half2float(w_f16[(size_t)c * 4 + 3]);
        float s0 = __half2float(conv_state_f16[(size_t)c * 3 + 0]);
        float s1 = __half2float(conv_state_f16[(size_t)c * 3 + 1]);
        float s2 = __half2float(conv_state_f16[(size_t)c * 3 + 2]);
        for (int32_t t = 0; t < M; ++t) {
            float xt = __half2float(x_f16[(size_t)t * (size_t)C + (size_t)c]);
            float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
            y_f16[(size_t)t * (size_t)C + (size_t)c] = __float2half(ml5_silu_f32(acc));
            s0 = s1; s1 = s2; s2 = xt;
        }
        conv_state_f16[(size_t)c * 3 + 0] = __float2half(s0);
        conv_state_f16[(size_t)c * 3 + 1] = __float2half(s1);
        conv_state_f16[(size_t)c * 3 + 2] = __float2half(s2);
    }
}

/* --------------------------------------------------------------------------
   6. GDP Rank-3 Householder (dk=128, dv=64, H=3) 1-Pass Register-Resident
      State layout: state_f32 [n_heads, 64, 128] (FP32)
      Inputs: q [M, n_heads, 128], k [M, n_heads, 3, 128], v [M, n_heads, 3, 64],
              beta_logits [M, n_heads, 3], decay [M, n_heads]
      Output: o [M, n_heads, 64]
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_gdp_rank3_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ beta_logits_f16,
    const __half* __restrict__ decay_f16,
    const __half* __restrict__ a_log_f16,
    const __half* __restrict__ dt_bias_f16,
    float* __restrict__ state_f32,
    __half* __restrict__ o_f16,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps
) {
    int32_t h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x; // 0..255 (8 warps x 32 lanes)
    int wid = tid >> 5;    // 0..7 -> owns 8 V-rows: wid*8 .. wid*8+7
    int lane = tid & 31;   // 0..31 -> owns 4 K-cols: lane*4 .. lane*4+3
    int v_base = wid * 8;
    int k_base = lane * 4;

    float* gS = state_f32 + (size_t)h * (64 * 128);
    float s_reg[8][4];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float* sr = gS + (size_t)(v_base + r) * 128 + k_base;
        s_reg[r][0] = sr[0]; s_reg[r][1] = sr[1]; s_reg[r][2] = sr[2]; s_reg[r][3] = sr[3];
    }
    float a_neg_exp = -expf(__half2float(a_log_f16[h]));
    float dt_b = __half2float(dt_bias_f16[h]);
    __shared__ float sh_vec[128];

    for (int32_t t = 0; t < M; ++t) {
        // u = 0 decay only (u=1,2 have g=0)
        float dec_in = __half2float(decay_f16[(size_t)t * (size_t)n_heads + (size_t)h]) + dt_b;
        float g_val = a_neg_exp * ml5_softplus_20(dec_in);
        float g_exp = expf(g_val);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r][0] *= g_exp; s_reg[r][1] *= g_exp;
            s_reg[r][2] *= g_exp; s_reg[r][3] *= g_exp;
        }

        const __half* k_th = k_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 128);
        const __half* v_th = v_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 64);
        const __half* b_th = beta_logits_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 3;

        for (int u = 0; u < 3; ++u) {
            if (wid == 0) {
                const __half* ku = k_th + u * 128 + k_base;
                float k0 = __half2float(ku[0]);
                float k1 = __half2float(ku[1]);
                float k2 = __half2float(ku[2]);
                float k3 = __half2float(ku[3]);
                float ss = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
                ss = warp_reduce_sum(ss);
                float inv = rsqrtf(ss + l2_eps);
                sh_vec[k_base + 0] = k0 * inv;
                sh_vec[k_base + 1] = k1 * inv;
                sh_vec[k_base + 2] = k2 * inv;
                sh_vec[k_base + 3] = k3 * inv;
            }
            __syncthreads();
            float kv0 = sh_vec[k_base + 0];
            float kv1 = sh_vec[k_base + 1];
            float kv2 = sh_vec[k_base + 2];
            float kv3 = sh_vec[k_base + 3];
            float beta_u = 1.0f / (1.0f + expf(-__half2float(b_th[u])));
            const __half* vu = v_th + u * 64 + v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = fmaf(s_reg[r][0], kv0, fmaf(s_reg[r][1], kv1,
                            fmaf(s_reg[r][2], kv2, s_reg[r][3] * kv3)));
                dot = warp_reduce_sum(dot);
                float delta = beta_u * (__half2float(vu[r]) - dot);
                s_reg[r][0] = fmaf(delta, kv0, s_reg[r][0]);
                s_reg[r][1] = fmaf(delta, kv1, s_reg[r][1]);
                s_reg[r][2] = fmaf(delta, kv2, s_reg[r][2]);
                s_reg[r][3] = fmaf(delta, kv3, s_reg[r][3]);
            }
            __syncthreads();
        }

        // u = 2 read only: o = S @ (L2Norm(q) * q_scale)
        if (wid == 0) {
            const __half* qt = q_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 128 + k_base;
            float q0 = __half2float(qt[0]);
            float q1 = __half2float(qt[1]);
            float q2 = __half2float(qt[2]);
            float q3 = __half2float(qt[3]);
            float ss = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
            ss = warp_reduce_sum(ss);
            float inv = rsqrtf(ss + l2_eps) * q_scale;
            sh_vec[k_base + 0] = q0 * inv;
            sh_vec[k_base + 1] = q1 * inv;
            sh_vec[k_base + 2] = q2 * inv;
            sh_vec[k_base + 3] = q3 * inv;
        }
        __syncthreads();
        float qv0 = sh_vec[k_base + 0];
        float qv1 = sh_vec[k_base + 1];
        float qv2 = sh_vec[k_base + 2];
        float qv3 = sh_vec[k_base + 3];
        __half* o_out = o_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 64 + v_base;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = fmaf(s_reg[r][0], qv0, fmaf(s_reg[r][1], qv1,
                        fmaf(s_reg[r][2], qv2, s_reg[r][3] * qv3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) o_out[r] = __float2half(dot);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* sr = gS + (size_t)(v_base + r) * 128 + k_base;
        sr[0] = s_reg[r][0]; sr[1] = s_reg[r][1]; sr[2] = s_reg[r][2]; sr[3] = s_reg[r][3];
    }
}

/* --------------------------------------------------------------------------
   7. GDP RMSNormGated (norm_before_gate=False, group_size=64)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_gdp_rmsnorm_gated64_kernel(
    const __half* __restrict__ o_f16,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ w_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t n_heads, float eps
) {
    int32_t h = blockIdx.x;
    int32_t m = blockIdx.y;
    if (h >= n_heads || m >= M) return;
    int lane = threadIdx.x; // 0..31 -> 2 elems per lane = 64
    size_t base = ((size_t)m * (size_t)n_heads + (size_t)h) * 64;
    int d0 = lane * 2;
    int d1 = d0 + 1;
    float y0 = __half2float(o_f16[base + d0]) * ml5_silu_f32(__half2float(gate_f16[base + d0]));
    float y1 = __half2float(o_f16[base + d1]) * ml5_silu_f32(__half2float(gate_f16[base + d1]));
    float ss = warp_reduce_sum(fmaf(y0, y0, y1 * y1));
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    size_t wbase = (size_t)h * 64;
    out_f16[base + d0] = __float2half(y0 * inv * __half2float(w_f16[wbase + d0]));
    out_f16[base + d1] = __float2half(y1 * inv * __half2float(w_f16[wbase + d1]));
}

/* --------------------------------------------------------------------------
   8. Causal NoPE MQA (n_kv_heads=1, hd=256, FP32 online softmax)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_mqa_kv_append_kernel(
    const __half* __restrict__ k_new_f16,
    const __half* __restrict__ v_new_f16,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t hd
) {
    int64_t tot = (int64_t)M * (int64_t)hd;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int64_t m = idx / (int64_t)hd;
        int64_t d = idx - m * (int64_t)hd;
        int64_t pos = (int64_t)pos_start + m;
        if (pos < 0 || pos >= (int64_t)max_seq) continue;
        size_t dst = (size_t)pos * (size_t)hd + (size_t)d;
        k_cache_f16[dst] = k_new_f16[idx];
        v_cache_f16[dst] = v_new_f16[idx];
    }
}

__global__ void sm70_ml5_mqa_nope_256_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t n_q_heads, float sm_scale
) {
    int32_t qh = blockIdx.x;
    int32_t m = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    int32_t kv_end = pos_start + m + 1;
    if (kv_end > max_seq) kv_end = max_seq;
    if (kv_end <= 0) return;
    int d = threadIdx.x; // 0..255
    int lane = d & 31;
    int wid = d >> 5;
    float qd = __half2float(q_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d]) * sm_scale;
    float acc = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    __shared__ float sh_dot[8];

    for (int32_t t = 0; t < kv_end; ++t) {
        float kd = __half2float(k_cache_f16[(size_t)t * 256 + d]);
        float ws = warp_reduce_sum(qd * kd);
        if (lane == 0) sh_dot[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sh_dot[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) sh_dot[0] = s;
        }
        __syncthreads();
        float score = sh_dot[0];
        __syncthreads();
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        float vd = __half2float(v_cache_f16[(size_t)t * 256 + d]);
        acc = fmaf(acc, alpha, p * vd);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    out_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d] = __float2half(acc * inv_l);
}

__global__ void sm70_ml5_mqa_kv_append_dynpos_kernel(
    const __half* __restrict__ k_new_f16,
    const __half* __restrict__ v_new_f16,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    int32_t M, const int32_t* __restrict__ d_pos, int32_t max_seq, int32_t hd
) {
    int32_t pos_start = *d_pos;
    if (pos_start < 0 || pos_start > max_seq - M) return;
    int64_t tot = (int64_t)M * (int64_t)hd;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int64_t m = idx / (int64_t)hd;
        int64_t d = idx - m * (int64_t)hd;
        int64_t pos = (int64_t)pos_start + m;
        size_t dst = (size_t)pos * (size_t)hd + (size_t)d;
        k_cache_f16[dst] = k_new_f16[idx];
        v_cache_f16[dst] = v_new_f16[idx];
    }
}

__global__ void sm70_ml5_mqa_nope_256_dynpos_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    __half* __restrict__ out_f16,
    int32_t M, const int32_t* __restrict__ d_pos, int32_t max_seq, int32_t n_q_heads, float sm_scale
) {
    int32_t pos_start = *d_pos;
    if (pos_start < 0 || pos_start > max_seq - M) return;
    int32_t qh = blockIdx.x;
    int32_t m = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    int32_t kv_end = pos_start + m + 1;
    if (kv_end > max_seq) kv_end = max_seq;
    if (kv_end <= 0) return;
    int d = threadIdx.x;
    int lane = d & 31;
    int wid = d >> 5;
    float qd = __half2float(q_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d]) * sm_scale;
    float acc = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    __shared__ float sh_dot[8];

    for (int32_t t = 0; t < kv_end; ++t) {
        float kd = __half2float(k_cache_f16[(size_t)t * 256 + d]);
        float ws = warp_reduce_sum(qd * kd);
        if (lane == 0) sh_dot[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sh_dot[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) sh_dot[0] = s;
        }
        __syncthreads();
        float score = sh_dot[0];
        __syncthreads();
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        float vd = __half2float(v_cache_f16[(size_t)t * 256 + d]);
        acc = fmaf(acc, alpha, p * vd);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    out_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d] = __float2half(acc * inv_l);
}

__global__ void __launch_bounds__(32, 8)
sm70_ml5_mqa_nope_256_warp_u4_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    __half* __restrict__ out_f16,
    int32_t M, int32_t pos_start, const int32_t* __restrict__ d_pos,
    int32_t max_seq, int32_t n_q_heads, float sm_scale
) {
    int32_t ps = d_pos ? (*d_pos) : pos_start;
    if (ps < 0 || ps > max_seq - M) return;
    int32_t qh = blockIdx.x;
    int32_t m = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    int32_t kv_end = ps + m + 1;
    if (kv_end > max_seq) kv_end = max_seq;
    if (kv_end <= 0) return;
    int lane = threadIdx.x;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_f16 + ((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256);
    uint4 qv = __ldg(q_u4 + lane);
    float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qv.x));
    float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qv.y));
    float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&qv.z));
    float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&qv.w));
    q0.x *= sm_scale; q0.y *= sm_scale; q1.x *= sm_scale; q1.y *= sm_scale;
    q2.x *= sm_scale; q2.y *= sm_scale; q3.x *= sm_scale; q3.y *= sm_scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    const uint4* k_base = reinterpret_cast<const uint4*>(k_cache_f16) + lane;
    const uint4* v_base = reinterpret_cast<const uint4*>(v_cache_f16) + lane;

    for (int32_t t = 0; t < kv_end; ++t) {
        uint4 kv = __ldg(k_base + (size_t)t * 32);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, fmaf(q1.y, k1.y,
                    fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q3.x, k3.x, q3.y * k3.y)))))));
        float score = warp_reduce_sum(dot);
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        uint4 vv = __ldg(v_base + (size_t)t * 32);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
        a0 = fmaf(a0, alpha, p * v0.x); a1 = fmaf(a1, alpha, p * v0.y);
        a2 = fmaf(a2, alpha, p * v1.x); a3 = fmaf(a3, alpha, p * v1.y);
        a4 = fmaf(a4, alpha, p * v2.x); a5 = fmaf(a5, alpha, p * v2.y);
        a6 = fmaf(a6, alpha, p * v3.x); a7 = fmaf(a7, alpha, p * v3.y);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __half2 o0 = __floats2half2_rn(a0 * inv_l, a1 * inv_l);
    __half2 o1 = __floats2half2_rn(a2 * inv_l, a3 * inv_l);
    __half2 o2 = __floats2half2_rn(a4 * inv_l, a5 * inv_l);
    __half2 o3 = __floats2half2_rn(a6 * inv_l, a7 * inv_l);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_f16 + ((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256);
    out_u4[lane] = ov;
}

/* --------------------------------------------------------------------------
   8b. Phase 1B Standard LayerNorm (mean-centered + optional bias, in-place safe)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_layernorm_f16_kernel(
    const __half* x_f16,
    const __half* __restrict__ w_f16,
    const __half* __restrict__ b_f16,
    __half* out_f16,
    int32_t M, int32_t D, float eps
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const __half* row_x = x_f16 + (size_t)m * (size_t)D;
    __half* row_o = out_f16 + (size_t)m * (size_t)D;
    __shared__ float sh_red[8];

    float sum = 0.0f;
    for (int64_t i = tid; i < (int64_t)D; i += 256) {
        sum += __half2float(row_x[i]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) sh_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sh_red[0] = s / (float)D;
    }
    __syncthreads();
    float mean = sh_red[0];
    __syncthreads();

    float vs = 0.0f;
    for (int64_t i = tid; i < (int64_t)D; i += 256) {
        float diff = __half2float(row_x[i]) - mean;
        vs = fmaf(diff, diff, vs);
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0) sh_red[wid] = vs;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sh_red[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    float inv_std = sh_red[0];

    for (int64_t i = tid; i < (int64_t)D; i += 256) {
        float norm = (__half2float(row_x[i]) - mean) * inv_std;
        float bias = b_f16 ? __half2float(b_f16[i]) : 0.0f;
        row_o[i] = __float2half(fmaf(norm, __half2float(w_f16[i]), bias));
    }
}

/* --------------------------------------------------------------------------
   8c. Phase 1B Sparse NoPE MQA (head_dim = 256, indirect Top-K selection)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_mqa_nope_sparse_256_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ sel_idx,
    __half* __restrict__ out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, float sm_scale
) {
    int32_t qh = blockIdx.x;
    int32_t m = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    int32_t kv_end = pos_start + m + 1;
    if (kv_end > max_seq) kv_end = max_seq;
    if (kv_end <= 0) return;
    int d = threadIdx.x; // 0..255
    int lane = d & 31;
    int wid = d >> 5;
    float qd = __half2float(q_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d]) * sm_scale;
    const int32_t* row_sel = sel_idx + (size_t)m * (size_t)max_sel;
    float acc = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    __shared__ float sh_dot[8];

    for (int32_t s = 0; s < max_sel; ++s) {
        int32_t t = row_sel[s];
        if (t < 0 || t >= kv_end) continue;
        float kd = __half2float(k_cache_f16[(size_t)t * 256 + d]);
        float ws = warp_reduce_sum(qd * kd);
        if (lane == 0) sh_dot[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float sum = (lane < 8) ? sh_dot[lane] : 0.0f;
            sum = warp_reduce_sum(sum);
            if (lane == 0) sh_dot[0] = sum;
        }
        __syncthreads();
        float score = sh_dot[0];
        __syncthreads();
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        float vd = __half2float(v_cache_f16[(size_t)t * 256 + d]);
        acc = fmaf(acc, alpha, p * vd);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    out_f16[((size_t)m * (size_t)n_q_heads + (size_t)qh) * 256 + d] = __float2half(acc * inv_l);
}

/* --------------------------------------------------------------------------
   9. FP32 Logit Argmax & Top-K (K <= 64, unemb_logits_in_fp32 = true)
      Sentinel: id == INT_MAX means empty candidate; -inf is accepted as valid;
      NaN inputs are skipped so valid values always win.
   -------------------------------------------------------------------------- */
static __device__ __forceinline__ bool ml5_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia == INT_MAX) return false;
    if (ib == INT_MAX) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void sm70_ml5_argmax_f32_kernel(
    const float* __restrict__ logits_f32,
    int32_t vocab_local,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float bv = -INFINITY;
    int32_t bi = INT_MAX;
    for (int64_t i = tid; i < (int64_t)vocab_local; i += 256) {
        float v = logits_f32[i];
        if (!isnan(v) && ml5_cand_better(v, (int32_t)i, bv, bi)) {
            bv = v;
            bi = (int32_t)i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ml5_cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) { sh_v[wid] = bv; sh_i[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = INT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (ml5_cand_better(sh_v[w], sh_i[w], gv, gi)) {
                gv = sh_v[w]; gi = sh_i[w];
            }
        }
        if (gi == INT_MAX) { gi = 0; gv = -INFINITY; }
        *out_id = gi;
        *out_val = gv;
    }
}

static __device__ __forceinline__ uint32_t ml5_f32_to_ordered_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(512, 2)
sm70_ml5_topk_k_f32_kernel(
    const float* __restrict__ logits_f32,
    int32_t vocab_local,
    int32_t k_out,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ uint32_t sh_hist[2048];
    __shared__ float sh_cand_v[1088];
    __shared__ int32_t sh_cand_i[1088];
    __shared__ float sh_wv[16];
    __shared__ int32_t sh_wi[16];
    __shared__ int32_t sh_wp[16];
    __shared__ int32_t sh_picked[64];
    __shared__ float sh_picked_v[64];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_prefix_mask;
    __shared__ uint32_t sh_n_cand;
    __shared__ uint32_t sh_k_rem;
    __shared__ uint32_t sh_exact_done;
    __shared__ uint32_t sh_exact_key;
    __shared__ uint32_t sh_thresh_bin;
    __shared__ uint32_t sh_strict_cnt;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_prefix_mask = 0u;
        sh_n_cand = 0u;
        sh_k_rem = (uint32_t)k_out;
        sh_exact_done = 0u;
        sh_exact_key = 0u;
        sh_thresh_bin = 0u;
        sh_strict_cnt = 0u;
    }

    for (int stage = 0; stage < 3; ++stage) {
        __syncthreads();
        if (sh_exact_done != 0u) break;
        const int shift = (stage == 0) ? 21 : ((stage == 1) ? 10 : 0);
        const int nbins = (stage == 2) ? 1024 : 2048;
        const uint32_t bmask = (uint32_t)(nbins - 1);
        for (int b = tid; b < nbins; b += 512) {
            sh_hist[b] = 0u;
        }
        __syncthreads();

        const uint32_t pfx = sh_prefix;
        const uint32_t pmask = sh_prefix_mask;
        for (int64_t i = tid; i < (int64_t)vocab_local; i += 512) {
            float v = logits_f32[i];
            if (isnan(v)) continue;
            uint32_t key = ml5_f32_to_ordered_u32(v);
            if ((key & pmask) != pfx) continue;
            atomicAdd(&sh_hist[(key >> shift) & bmask], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int found_bin = -1;
            for (int b = nbins - 1; b >= 0; --b) {
                uint32_t c = sh_hist[b];
                if (acc + c >= sh_k_rem) {
                    found_bin = b;
                    break;
                }
                acc += c;
            }
            if (found_bin < 0) {
                sh_thresh_bin = 0u;
                sh_strict_cnt = acc;
                sh_exact_done = 3u;
            } else {
                uint32_t eq_cnt = sh_hist[found_bin];
                sh_thresh_bin = (uint32_t)found_bin;
                sh_strict_cnt = acc;
                if (sh_n_cand + acc + eq_cnt <= 1088u) {
                    sh_exact_done = 1u;
                } else {
                    sh_k_rem -= acc;
                    if (stage == 2) {
                        sh_exact_key = sh_prefix | (uint32_t)found_bin;
                        sh_exact_done = 2u;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t done_mode = sh_exact_done;
        if (done_mode == 3u || done_mode == 1u || sh_strict_cnt > 0u) {
            const uint32_t tb = sh_thresh_bin;
            for (int64_t i = tid; i < (int64_t)vocab_local; i += 512) {
                float v = logits_f32[i];
                if (isnan(v)) continue;
                uint32_t key = ml5_f32_to_ordered_u32(v);
                if ((key & pmask) != pfx) continue;
                uint32_t bin = (key >> shift) & bmask;
                bool take = (done_mode == 3u) || (bin > tb) || (done_mode == 1u && bin == tb);
                if (take) {
                    uint32_t pos = atomicAdd(&sh_n_cand, 1u);
                    if (pos < 1088u) {
                        sh_cand_v[pos] = v;
                        sh_cand_i[pos] = (int32_t)i;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0 && done_mode == 0u) {
            sh_prefix |= (sh_thresh_bin << shift);
            sh_prefix_mask |= (bmask << shift);
        }
    }

    __syncthreads();
    if (sh_exact_done == 2u) {
        const uint32_t ex_key = sh_exact_key;
        for (int64_t base = 0; base < (int64_t)vocab_local; base += 512) {
            int64_t idx = base + tid;
            uint32_t matched = 0u;
            if (idx < (int64_t)vocab_local) {
                float v = logits_f32[idx];
                if (!isnan(v) && ml5_f32_to_ordered_u32(v) == ex_key) {
                    matched = 1u;
                }
            }
            sh_hist[tid] = matched;
            __syncthreads();
            if (tid == 0) {
                for (int t = 0; t < 512 && sh_k_rem > 0u; ++t) {
                    if (sh_hist[t]) {
                        int64_t gi = base + t;
                        uint32_t pos = sh_n_cand;
                        if (pos < 1088u) {
                            sh_cand_v[pos] = logits_f32[gi];
                            sh_cand_i[pos] = (int32_t)gi;
                            sh_n_cand = pos + 1u;
                        }
                        sh_k_rem -= 1u;
                    }
                }
            }
            __syncthreads();
            if (sh_k_rem == 0u) break;
        }
    }

    uint32_t n_cand = sh_n_cand;
    if (n_cand > 1088u) n_cand = 1088u;
    for (int k = 0; k < k_out; ++k) {
        float bv = -INFINITY;
        int32_t bi = INT_MAX;
        int32_t bp = -1;
        for (uint32_t p = (uint32_t)tid; p < n_cand; p += 512u) {
            int32_t ci = sh_cand_i[p];
            if (ci != INT_MAX) {
                float cv = sh_cand_v[p];
                if (ml5_cand_better(cv, ci, bv, bi)) {
                    bv = cv;
                    bi = ci;
                    bp = (int32_t)p;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int32_t op = __shfl_xor_sync(0xffffffffu, bp, off);
            if (ml5_cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sh_wv[wid] = bv; sh_wi[wid] = bi; sh_wp[wid] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = INT_MAX;
            int32_t gp = -1;
            for (int w = 0; w < 16; ++w) {
                if (ml5_cand_better(sh_wv[w], sh_wi[w], gv, gi)) {
                    gv = sh_wv[w]; gi = sh_wi[w]; gp = sh_wp[w];
                }
            }
            if (gi != INT_MAX && gp >= 0) {
                sh_cand_i[gp] = INT_MAX;
            } else {
                int32_t fb = 0;
                for (int32_t cand = 0; cand < vocab_local; ++cand) {
                    bool used = false;
                    for (int p = 0; p < k; ++p) {
                        if (sh_picked[p] == cand) { used = true; break; }
                    }
                    if (!used) { fb = cand; break; }
                }
                gi = fb;
                gv = -INFINITY;
            }
            sh_picked[k] = gi;
            sh_picked_v[k] = gv;
        }
        __syncthreads();
    }
    if (tid < k_out) {
        out_ids[tid] = sh_picked[tid];
        out_vals[tid] = sh_picked_v[tid];
    }
}

static inline int ml5_grid_1d_cap(int64_t n, int64_t block_sz) {
    if (n <= 0) return 0;
    int64_t ctas = 1 + (n - 1) / block_sz;
    if (ctas > 65535) ctas = 65535;
    return (int)ctas;
}

/* ==========================================================================
   C ABI Launchers (exported from libv100_sm70.so)
   ========================================================================== */
/* --------------------------------------------------------------------------
   10. Phase 2: Fused GDP Projection Split ([M, 772*n_heads] -> 6 contiguous buffers)
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_gdp_split_proj_f16_kernel(
    const __half* __restrict__ proj_f16,
    __half* __restrict__ q_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    __half* __restrict__ beta_f16,
    __half* __restrict__ decay_f16,
    __half* __restrict__ gate_f16,
    int32_t M, int32_t n_heads
) {
    int64_t q_d = (int64_t)n_heads * 128;
    int64_t k_d = (int64_t)n_heads * 384;
    int64_t v_d = (int64_t)n_heads * 192;
    int64_t b_d = (int64_t)n_heads * 3;
    int64_t d_d = (int64_t)n_heads;
    int64_t g_d = (int64_t)n_heads * 64;
    int64_t total_cols = q_d + k_d + v_d + b_d + d_d + g_d; // 772 * n_heads
    int64_t total = (int64_t)M * total_cols;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int64_t m = idx / total_cols;
        int64_t c = idx - m * total_cols;
        __half val = proj_f16[idx];
        if (c < q_d) {
            q_f16[m * q_d + c] = val;
        } else if ((c -= q_d) < k_d) {
            k_f16[m * k_d + c] = val;
        } else if ((c -= k_d) < v_d) {
            v_f16[m * v_d + c] = val;
        } else if ((c -= v_d) < b_d) {
            beta_f16[m * b_d + c] = val;
        } else if ((c -= b_d) < d_d) {
            decay_f16[m * d_d + c] = val;
        } else {
            c -= d_d;
            gate_f16[m * g_d + c] = val;
        }
    }
}

/* --------------------------------------------------------------------------
   11. Phase 2: 1-Kernel 4-Rank NVLink P2P Direct FP16 AllReduce
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_p2p_allreduce4_f16_kernel(
    const __half* p0, const __half* p1, const __half* p2, const __half* p3,
    __half* out_f16, int64_t n_elems, int32_t use_h2
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    if (use_h2) {
        int64_t n2 = n_elems >> 1;
        const __half2* a0 = reinterpret_cast<const __half2*>(p0);
        const __half2* a1 = reinterpret_cast<const __half2*>(p1);
        const __half2* a2 = reinterpret_cast<const __half2*>(p2);
        const __half2* a3 = reinterpret_cast<const __half2*>(p3);
        __half2* dst = reinterpret_cast<__half2*>(out_f16);
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += stride) {
            float2 f0 = __half22float2(a0[i]);
            float2 f1 = __half22float2(a1[i]);
            float2 f2 = __half22float2(a2[i]);
            float2 f3 = __half22float2(a3[i]);
            dst[i] = __floats2half2_rn(f0.x + f1.x + f2.x + f3.x, f0.y + f1.y + f2.y + f3.y);
        }
        if ((n_elems & 1LL) != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
            int64_t last = n_elems - 1;
            float s = __half2float(p0[last]) + __half2float(p1[last])
                    + __half2float(p2[last]) + __half2float(p3[last]);
            out_f16[last] = __float2half(s);
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += stride) {
            float s = __half2float(p0[i]) + __half2float(p1[i])
                    + __half2float(p2[i]) + __half2float(p3[i]);
            out_f16[i] = __float2half(s);
        }
    }
}

/* --------------------------------------------------------------------------
   12. Phase 2: Megatron MTP Fused RMSNorm + Concat [norm_e(e), norm_h(h)] -> [M, 2*H]
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_mtp_concat_rmsnorm_f16_kernel(
    const __half* __restrict__ e_f16,
    const __half* __restrict__ h_f16,
    const __half* __restrict__ norm_e_w_f16,
    const __half* __restrict__ norm_h_w_f16,
    __half* __restrict__ out_2h_f16,
    int32_t M, int32_t H, float eps
) {
    int32_t half_id = blockIdx.x; // 0: e_n -> [0..H), 1: h_n -> [H..2H)
    int32_t m = blockIdx.y;
    if (half_id > 1 || m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const __half* src = ((half_id == 0) ? e_f16 : h_f16) + (size_t)m * (size_t)H;
    const __half* nw = (half_id == 0) ? norm_e_w_f16 : norm_h_w_f16;
    __half* dst = out_2h_f16 + ((size_t)m * 2u + (size_t)half_id) * (size_t)H;
    __shared__ float sh_red[8];

    float ss = 0.0f;
    for (int64_t i = tid; i < (int64_t)H; i += 256) {
        float v = __half2float(src[i]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sh_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sh_red[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = sh_red[0];
    for (int64_t i = tid; i < (int64_t)H; i += 256) {
        dst[i] = __float2half(__half2float(src[i]) * inv * __half2float(nw[i]));
    }
}

/* --------------------------------------------------------------------------
   13. Phase 2: Causal Conv1d(K=4)+SiLU with Per-Step History [M, C, 3]
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_causal_conv1d_silu_k4_hist_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ w_f16,
    __half* __restrict__ conv_state_f16,
    __half* __restrict__ y_f16,
    __half* __restrict__ conv_hist_f16,
    int32_t M, int32_t C
) {
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; c < (int64_t)C; c += stride) {
        float w0 = __half2float(w_f16[(size_t)c * 4 + 0]);
        float w1 = __half2float(w_f16[(size_t)c * 4 + 1]);
        float w2 = __half2float(w_f16[(size_t)c * 4 + 2]);
        float w3 = __half2float(w_f16[(size_t)c * 4 + 3]);
        float s0 = __half2float(conv_state_f16[(size_t)c * 3 + 0]);
        float s1 = __half2float(conv_state_f16[(size_t)c * 3 + 1]);
        float s2 = __half2float(conv_state_f16[(size_t)c * 3 + 2]);
        for (int32_t t = 0; t < M; ++t) {
            float xt = __half2float(x_f16[(size_t)t * (size_t)C + (size_t)c]);
            float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
            y_f16[(size_t)t * (size_t)C + (size_t)c] = __float2half(ml5_silu_f32(acc));
            s0 = s1; s1 = s2; s2 = xt;
            size_t hbase = ((size_t)t * (size_t)C + (size_t)c) * 3;
            conv_hist_f16[hbase + 0] = __float2half(s0);
            conv_hist_f16[hbase + 1] = __float2half(s1);
            conv_hist_f16[hbase + 2] = __float2half(s2);
        }
        conv_state_f16[(size_t)c * 3 + 0] = __float2half(s0);
        conv_state_f16[(size_t)c * 3 + 1] = __float2half(s1);
        conv_state_f16[(size_t)c * 3 + 2] = __float2half(s2);
    }
}

/* --------------------------------------------------------------------------
   14. Phase 2: GDP Rank-3 Householder with Per-Step History [M, n_heads, 64, 128]
   -------------------------------------------------------------------------- */
__global__ void sm70_ml5_gdp_rank3_hist_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ beta_logits_f16,
    const __half* __restrict__ decay_f16,
    const __half* __restrict__ a_log_f16,
    const __half* __restrict__ dt_bias_f16,
    float* __restrict__ state_f32,
    __half* __restrict__ o_f16,
    float* __restrict__ state_hist_f32,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps
) {
    int32_t h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int v_base = wid * 8;
    int k_base = lane * 4;

    float* gS = state_f32 + (size_t)h * (64 * 128);
    float s_reg[8][4];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float* sr = gS + (size_t)(v_base + r) * 128 + k_base;
        s_reg[r][0] = sr[0]; s_reg[r][1] = sr[1]; s_reg[r][2] = sr[2]; s_reg[r][3] = sr[3];
    }
    float a_neg_exp = -expf(__half2float(a_log_f16[h]));
    float dt_b = __half2float(dt_bias_f16[h]);
    __shared__ float sh_vec[128];

    for (int32_t t = 0; t < M; ++t) {
        float dec_in = __half2float(decay_f16[(size_t)t * (size_t)n_heads + (size_t)h]) + dt_b;
        float g_val = a_neg_exp * ml5_softplus_20(dec_in);
        float g_exp = expf(g_val);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r][0] *= g_exp; s_reg[r][1] *= g_exp;
            s_reg[r][2] *= g_exp; s_reg[r][3] *= g_exp;
        }

        const __half* k_th = k_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 128);
        const __half* v_th = v_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 64);
        const __half* b_th = beta_logits_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 3;

        for (int u = 0; u < 3; ++u) {
            if (wid == 0) {
                const __half* ku = k_th + u * 128 + k_base;
                float k0 = __half2float(ku[0]);
                float k1 = __half2float(ku[1]);
                float k2 = __half2float(ku[2]);
                float k3 = __half2float(ku[3]);
                float ss = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
                ss = warp_reduce_sum(ss);
                float inv = rsqrtf(ss + l2_eps);
                sh_vec[k_base + 0] = k0 * inv;
                sh_vec[k_base + 1] = k1 * inv;
                sh_vec[k_base + 2] = k2 * inv;
                sh_vec[k_base + 3] = k3 * inv;
            }
            __syncthreads();
            float kv0 = sh_vec[k_base + 0];
            float kv1 = sh_vec[k_base + 1];
            float kv2 = sh_vec[k_base + 2];
            float kv3 = sh_vec[k_base + 3];
            float beta_u = 1.0f / (1.0f + expf(-__half2float(b_th[u])));
            const __half* vu = v_th + u * 64 + v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = fmaf(s_reg[r][0], kv0, fmaf(s_reg[r][1], kv1,
                            fmaf(s_reg[r][2], kv2, s_reg[r][3] * kv3)));
                dot = warp_reduce_sum(dot);
                float delta = beta_u * (__half2float(vu[r]) - dot);
                s_reg[r][0] = fmaf(delta, kv0, s_reg[r][0]);
                s_reg[r][1] = fmaf(delta, kv1, s_reg[r][1]);
                s_reg[r][2] = fmaf(delta, kv2, s_reg[r][2]);
                s_reg[r][3] = fmaf(delta, kv3, s_reg[r][3]);
            }
            __syncthreads();
        }

        if (wid == 0) {
            const __half* qt = q_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 128 + k_base;
            float q0 = __half2float(qt[0]);
            float q1 = __half2float(qt[1]);
            float q2 = __half2float(qt[2]);
            float q3 = __half2float(qt[3]);
            float ss = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
            ss = warp_reduce_sum(ss);
            float inv = rsqrtf(ss + l2_eps) * q_scale;
            sh_vec[k_base + 0] = q0 * inv;
            sh_vec[k_base + 1] = q1 * inv;
            sh_vec[k_base + 2] = q2 * inv;
            sh_vec[k_base + 3] = q3 * inv;
        }
        __syncthreads();
        float qv0 = sh_vec[k_base + 0];
        float qv1 = sh_vec[k_base + 1];
        float qv2 = sh_vec[k_base + 2];
        float qv3 = sh_vec[k_base + 3];
        __half* o_out = o_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 64 + v_base;
        float* hS = state_hist_f32 + ((size_t)t * (size_t)n_heads + (size_t)h) * (64 * 128);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = fmaf(s_reg[r][0], qv0, fmaf(s_reg[r][1], qv1,
                        fmaf(s_reg[r][2], qv2, s_reg[r][3] * qv3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) o_out[r] = __float2half(dot);
            float* hr = hS + (size_t)(v_base + r) * 128 + k_base;
            hr[0] = s_reg[r][0]; hr[1] = s_reg[r][1]; hr[2] = s_reg[r][2]; hr[3] = s_reg[r][3];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* sr = gS + (size_t)(v_base + r) * 128 + k_base;
        sr[0] = s_reg[r][0]; sr[1] = s_reg[r][1]; sr[2] = s_reg[r][2]; sr[3] = s_reg[r][3];
    }
}

/* ==========================================================================
   15. Phase 3: High-Occupancy Fused Kernels + GPU-side LL8B Argmax4
   ========================================================================== */

template <bool SAVE_HIST>
__global__ void __launch_bounds__(32, 8)
sm70_ml5_gdp_rank3_fast48_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ beta_logits_f16,
    const __half* __restrict__ decay_f16,
    const __half* __restrict__ a_log_f16,
    const __half* __restrict__ dt_bias_f16,
    float* __restrict__ state_f32,
    __half* __restrict__ o_f16,
    float* __restrict__ state_hist_f32,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps
) {
    int32_t bid = blockIdx.x;
    int32_t h = bid >> 3;
    int32_t g = bid & 7;
    if (h >= n_heads) return;
    int lane = threadIdx.x; // 0..31 -> 4 K-cols
    int v_base = g * 8;     // 8 V-rows per warp-block
    int k_base = lane * 4;

    float* gS = state_f32 + (size_t)h * (64 * 128);
    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4* sr = reinterpret_cast<const float4*>(gS + (size_t)(v_base + r) * 128 + k_base);
        s_reg[r] = *sr;
    }
    float a_neg_exp = -expf(__half2float(a_log_f16[h]));
    float dt_b = __half2float(dt_bias_f16[h]);

    for (int32_t t = 0; t < M; ++t) {
        float dec_in = __half2float(decay_f16[(size_t)t * (size_t)n_heads + (size_t)h]) + dt_b;
        float g_exp = expf(a_neg_exp * ml5_softplus_20(dec_in));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r].x *= g_exp; s_reg[r].y *= g_exp;
            s_reg[r].z *= g_exp; s_reg[r].w *= g_exp;
        }
        const __half* k_th = k_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 128);
        const __half* v_th = v_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * (3 * 64);
        const __half* b_th = beta_logits_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 3;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const __half* ku = k_th + u * 128 + k_base;
            float k0 = __half2float(ku[0]);
            float k1 = __half2float(ku[1]);
            float k2 = __half2float(ku[2]);
            float k3 = __half2float(ku[3]);
            float ss = warp_reduce_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
            float inv = rsqrtf(ss + l2_eps);
            float kv0 = k0 * inv, kv1 = k1 * inv, kv2 = k2 * inv, kv3 = k3 * inv;
            float beta_u = 1.0f / (1.0f + expf(-__half2float(b_th[u])));
            const __half* vu = v_th + u * 64 + v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = fmaf(s_reg[r].x, kv0, fmaf(s_reg[r].y, kv1,
                            fmaf(s_reg[r].z, kv2, s_reg[r].w * kv3)));
                dot = warp_reduce_sum(dot);
                float delta = beta_u * (__half2float(vu[r]) - dot);
                s_reg[r].x = fmaf(delta, kv0, s_reg[r].x);
                s_reg[r].y = fmaf(delta, kv1, s_reg[r].y);
                s_reg[r].z = fmaf(delta, kv2, s_reg[r].z);
                s_reg[r].w = fmaf(delta, kv3, s_reg[r].w);
            }
        }
        const __half* qt = q_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 128 + k_base;
        float q0 = __half2float(qt[0]);
        float q1 = __half2float(qt[1]);
        float q2 = __half2float(qt[2]);
        float q3 = __half2float(qt[3]);
        float qss = warp_reduce_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
        float qinv = rsqrtf(qss + l2_eps) * q_scale;
        float qv0 = q0 * qinv, qv1 = q1 * qinv, qv2 = q2 * qinv, qv3 = q3 * qinv;
        __half* o_out = o_f16 + ((size_t)t * (size_t)n_heads + (size_t)h) * 64 + v_base;
        float* hS = SAVE_HIST ? (state_hist_f32 + ((size_t)t * (size_t)n_heads + (size_t)h) * (64 * 128)) : nullptr;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = fmaf(s_reg[r].x, qv0, fmaf(s_reg[r].y, qv1,
                        fmaf(s_reg[r].z, qv2, s_reg[r].w * qv3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) o_out[r] = __float2half(dot);
            if (SAVE_HIST) {
                float4* hr = reinterpret_cast<float4*>(hS + (size_t)(v_base + r) * 128 + k_base);
                *hr = s_reg[r];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float4* sr = reinterpret_cast<float4*>(gS + (size_t)(v_base + r) * 128 + k_base);
        *sr = s_reg[r];
    }
}

template <bool SAVE_HIST>
__global__ void sm70_ml5_gdp_conv3_silu_k4_kernel(
    const __half* __restrict__ proj_f16,
    const __half* __restrict__ qw, __half* __restrict__ qst, __half* __restrict__ qout, __half* __restrict__ qhist,
    const __half* __restrict__ kw, __half* __restrict__ kst, __half* __restrict__ kout, __half* __restrict__ khist,
    const __half* __restrict__ vw, __half* __restrict__ vst, __half* __restrict__ vout, __half* __restrict__ vhist,
    __half* __restrict__ beta_out, __half* __restrict__ decay_out, __half* __restrict__ gate_out,
    int32_t M, int32_t n_heads
) {
    int64_t q_d = (int64_t)n_heads * 128;
    int64_t k_d = (int64_t)n_heads * 384;
    int64_t v_d = (int64_t)n_heads * 192;
    int64_t b_d = (int64_t)n_heads * 3;
    int64_t d_d = (int64_t)n_heads;
    int64_t g_d = (int64_t)n_heads * 64;
    int64_t total_cols = q_d + k_d + v_d + b_d + d_d + g_d; // 772 * n_heads
    int64_t qkv_d = q_d + k_d + v_d;
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= total_cols) return;
    if (col < qkv_d) {
        const __half* w;
        __half* st;
        __half* out;
        __half* hist;
        int64_t c, C;
        if (col < q_d) {
            w = qw; st = qst; out = qout; hist = qhist; c = col; C = q_d;
        } else if (col < q_d + k_d) {
            w = kw; st = kst; out = kout; hist = khist; c = col - q_d; C = k_d;
        } else {
            w = vw; st = vst; out = vout; hist = vhist; c = col - (q_d + k_d); C = v_d;
        }
        float w0 = __half2float(w[(size_t)c * 4 + 0]);
        float w1 = __half2float(w[(size_t)c * 4 + 1]);
        float w2 = __half2float(w[(size_t)c * 4 + 2]);
        float w3 = __half2float(w[(size_t)c * 4 + 3]);
        float s0 = __half2float(st[(size_t)c * 3 + 0]);
        float s1 = __half2float(st[(size_t)c * 3 + 1]);
        float s2 = __half2float(st[(size_t)c * 3 + 2]);
        for (int32_t t = 0; t < M; ++t) {
            float xt = __half2float(proj_f16[(size_t)t * (size_t)total_cols + (size_t)col]);
            float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
            out[(size_t)t * (size_t)C + (size_t)c] = __float2half(ml5_silu_f32(acc));
            s0 = s1; s1 = s2; s2 = xt;
            if (SAVE_HIST) {
                size_t hbase = ((size_t)t * (size_t)C + (size_t)c) * 3;
                hist[hbase + 0] = __float2half(s0);
                hist[hbase + 1] = __float2half(s1);
                hist[hbase + 2] = __float2half(s2);
            }
        }
        st[(size_t)c * 3 + 0] = __float2half(s0);
        st[(size_t)c * 3 + 1] = __float2half(s1);
        st[(size_t)c * 3 + 2] = __float2half(s2);
    } else if (beta_out) {
        int64_t rem = col - qkv_d;
        if (rem < b_d) {
            for (int32_t t = 0; t < M; ++t) {
                beta_out[(size_t)t * (size_t)b_d + (size_t)rem] = proj_f16[(size_t)t * (size_t)total_cols + (size_t)col];
            }
        } else if (rem < b_d + d_d) {
            int64_t c = rem - b_d;
            for (int32_t t = 0; t < M; ++t) {
                decay_out[(size_t)t * (size_t)d_d + (size_t)c] = proj_f16[(size_t)t * (size_t)total_cols + (size_t)col];
            }
        } else {
            int64_t c = rem - (b_d + d_d);
            for (int32_t t = 0; t < M; ++t) {
                gate_out[(size_t)t * (size_t)g_d + (size_t)c] = proj_f16[(size_t)t * (size_t)total_cols + (size_t)col];
            }
        }
    }
}

__global__ void sm70_ml5_moe_gate_down_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gd,
    float* __restrict__ y_gate_f32,
    __half* __restrict__ y_down_f16,
    int32_t M, int32_t N_gate, int32_t N_down, int32_t K
) {
    int32_t N_tot = N_gate + N_down;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * 4;
    if (row >= N_tot || m0 >= M) return;
    int mt = (M - m0 < 4) ? (M - m0) : 4;
    int lane = threadIdx.x;
    const __half* wr = w_gd + (size_t)row * (size_t)K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0 && (((uintptr_t)x & 15u) == 0u) && (((uintptr_t)w_gd & 15u) == 0u)) {
        int K8 = K >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        const uint4* xv0 = reinterpret_cast<const uint4*>(x + (size_t)m0 * (size_t)K);
        const uint4* xv1 = (mt > 1) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 1) * (size_t)K) : xv0;
        const uint4* xv2 = (mt > 2) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 2) * (size_t)K) : xv0;
        const uint4* xv3 = (mt > 3) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 3) * (size_t)K) : xv0;
        for (int k8 = lane; k8 < K8; k8 += 32) {
            uint4 ww = __ldg(wv + k8);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&ww.x));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&ww.y));
            float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&ww.z));
            float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&ww.w));
            auto dot8 = [&](const uint4* xv, int ti) {
                uint4 xx = __ldg(xv + k8);
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xx.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xx.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xx.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xx.w));
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                          fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]))))))));
            };
            dot8(xv0, 0);
            if (mt > 1) dot8(xv1, 1);
            if (mt > 2) dot8(xv2, 2);
            if (mt > 3) dot8(xv3, 3);
        }
    } else {
        for (int t = 0; t < mt; ++t) {
            const __half* xr = x + (size_t)(m0 + t) * (size_t)K;
            float a = 0.0f;
            for (int k = lane; k < K; k += 32) a = fmaf(__half2float(xr[k]), __half2float(wr[k]), a);
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < mt) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], o);
            if (lane == 0) {
                if (row < N_gate) {
                    y_gate_f32[(size_t)(m0 + t) * (size_t)N_gate + (size_t)row] = acc[t];
                } else {
                    y_down_f16[(size_t)(m0 + t) * (size_t)N_down + (size_t)(row - N_gate)] = __float2half(acc[t]);
                }
            }
        }
    }
}

__global__ void sm70_ml5_f16_gemv_crelu2_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K, float clamp_scale
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * 4;
    if (row >= N || m0 >= M) return;
    int mt = (M - m0 < 4) ? (M - m0) : 4;
    int lane = threadIdx.x;
    const __half* wr = w + (size_t)row * (size_t)K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0 && (((uintptr_t)x & 15u) == 0u) && (((uintptr_t)w & 15u) == 0u)) {
        int K8 = K >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        const uint4* xv0 = reinterpret_cast<const uint4*>(x + (size_t)m0 * (size_t)K);
        const uint4* xv1 = (mt > 1) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 1) * (size_t)K) : xv0;
        const uint4* xv2 = (mt > 2) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 2) * (size_t)K) : xv0;
        const uint4* xv3 = (mt > 3) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 3) * (size_t)K) : xv0;
        for (int k8 = lane; k8 < K8; k8 += 32) {
            uint4 ww = __ldg(wv + k8);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&ww.x));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&ww.y));
            float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&ww.z));
            float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&ww.w));
            auto dot8 = [&](const uint4* xv, int ti) {
                uint4 xx = __ldg(xv + k8);
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xx.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xx.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xx.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xx.w));
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                          fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]))))))));
            };
            dot8(xv0, 0);
            if (mt > 1) dot8(xv1, 1);
            if (mt > 2) dot8(xv2, 2);
            if (mt > 3) dot8(xv3, 3);
        }
    } else {
        for (int t = 0; t < mt; ++t) {
            const __half* xr = x + (size_t)(m0 + t) * (size_t)K;
            float a = 0.0f;
            for (int k = lane; k < K; k += 32) a = fmaf(__half2float(xr[k]), __half2float(wr[k]), a);
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < mt) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], o);
            if (lane == 0) {
                float v_h = __half2float(__float2half(acc[t]));
                y_f16[(size_t)(m0 + t) * (size_t)N + (size_t)row] = __float2half(ml5_clamped_relu2_f32(v_h, clamp_scale));
            }
        }
    }
}

__global__ void sm70_ml5_dsa_split_qkv_kernel(
    const __half* __restrict__ qkv_f16,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    __half* __restrict__ idx_k_out,
    int32_t M, int32_t q_d, int32_t k_d, int32_t v_d, int32_t idx_d
) {
    int64_t tot_c = (int64_t)q_d + k_d + v_d + idx_d;
    int64_t tot = (int64_t)M * tot_c;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += stride) {
        int64_t m = i / tot_c;
        int64_t c = i - m * tot_c;
        __half val = qkv_f16[i];
        if (c < q_d) {
            q_out[m * q_d + c] = val;
        } else if ((c -= q_d) < k_d) {
            k_out[m * k_d + c] = val;
        } else if ((c -= k_d) < v_d) {
            v_out[m * v_d + c] = val;
        } else if (idx_k_out) {
            idx_k_out[m * idx_d + (c - v_d)] = val;
        }
    }
}

__global__ void sm70_ml5_mqa_kv_append_strided_kernel(
    const __half* __restrict__ kv_proj_f16,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    __half* __restrict__ idx_k_out,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t head_dim, int32_t idx_dim
) {
    const int64_t hd = (int64_t)head_dim;
    const int64_t hd2 = hd * 2LL;
    const int64_t id = (int64_t)idx_dim;
    int64_t tot_c = hd2 + id;
    int64_t tot = (int64_t)M * tot_c;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += stride) {
        int64_t m = i / tot_c;
        int64_t c = i - m * tot_c;
        int64_t p = (int64_t)pos_start + m;
        if (p < 0 || p >= max_seq) continue;
        __half val = kv_proj_f16[i];
        if (c < hd) {
            k_cache_f16[p * hd + c] = val;
        } else if (c < hd2) {
            v_cache_f16[p * hd + (c - hd)] = val;
        } else if (idx_k_out) {
            idx_k_out[m * id + (c - hd2)] = val;
        }
    }
}

__global__ void sm70_ml5_gdp_restore_batch_kernel(
    const uint64_t* __restrict__ ptrs_dev,
    int32_t n_layers,
    int32_t step_idx
) {
    int32_t lid = blockIdx.y;
    if (lid >= n_layers) return;
    const uint64_t* lp = ptrs_dev + (size_t)lid * 8u;
    // Fixed per-layer byte sizes (all multiples of 16 bytes -> uint4 copy)
    constexpr size_t QB = 768u * 3u * 2u;          // 4608 B = 288 u4
    constexpr size_t KB = 2304u * 3u * 2u;         // 13824 B = 864 u4
    constexpr size_t VB = 1152u * 3u * 2u;         // 6912 B = 432 u4
    constexpr size_t SB = 6u * 64u * 128u * 4u;    // 196608 B = 12288 u4
    constexpr size_t Q4 = QB >> 4;
    constexpr size_t K4 = KB >> 4;
    constexpr size_t V4 = VB >> 4;
    constexpr size_t S4 = SB >> 4;
    constexpr size_t TOT4 = Q4 + K4 + V4 + S4;     // 13872 u4

    uint4* q_dst = reinterpret_cast<uint4*>(lp[0]);
    const uint4* q_src = reinterpret_cast<const uint4*>(lp[1] + (size_t)step_idx * QB);
    uint4* k_dst = reinterpret_cast<uint4*>(lp[2]);
    const uint4* k_src = reinterpret_cast<const uint4*>(lp[3] + (size_t)step_idx * KB);
    uint4* v_dst = reinterpret_cast<uint4*>(lp[4]);
    const uint4* v_src = reinterpret_cast<const uint4*>(lp[5] + (size_t)step_idx * VB);
    uint4* s_dst = reinterpret_cast<uint4*>(lp[6]);
    const uint4* s_src = reinterpret_cast<const uint4*>(lp[7] + (size_t)step_idx * SB);

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < TOT4; i += stride) {
        if (i < S4) {
            s_dst[i] = s_src[i];
        } else if (i < S4 + K4) {
            size_t j = i - S4;
            k_dst[j] = k_src[j];
        } else if (i < S4 + K4 + V4) {
            size_t j = i - (S4 + K4);
            v_dst[j] = v_src[j];
        } else {
            size_t j = i - (S4 + K4 + V4);
            q_dst[j] = q_src[j];
        }
    }
}

static __device__ __forceinline__ void ml5_ptx_st_volatile_ll8b(uint64_t* addr, uint32_t payload, uint32_t flag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" :: "l"(addr), "r"(payload), "r"(flag) : "memory");
}

static __device__ __forceinline__ void ml5_ptx_ld_volatile_ll8b(const uint64_t* addr, uint32_t& payload, uint32_t& flag) {
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(payload), "=r"(flag) : "l"(addr) : "memory");
}

__global__ void sm70_ml5_ll8b_argmax4_kernel(
    const int32_t* __restrict__ local_ids,
    const float* __restrict__ local_vals,
    int32_t* __restrict__ out_global_ids,
    uint64_t* __restrict__ local_inbox,
    uint64_t* const* __restrict__ peer_inboxes,
    uint32_t* __restrict__ timeout_cnt,
    const uint32_t* __restrict__ d_base_seq,
    uint32_t seq_offset,
    int32_t n_rows,
    int32_t vocab_start,
    int32_t eos_id,
    int32_t max_h2_stride,
    int32_t rank,
    int32_t world_size
) {
    int i = threadIdx.x;
    if (i >= n_rows) return;
    const uint32_t step_seq = (*d_base_seq) + seq_offset;
    const size_t bank = (size_t)(step_seq & 7u) * (size_t)world_size * (size_t)max_h2_stride;
    const uint32_t MAX_SPINS = 20000000u;
    int32_t lid = local_ids[i];
    float my_val = (lid >= 0) ? local_vals[i] : __int_as_float(0x7fc00000);
    int32_t my_gid = (lid >= 0) ? (lid + vocab_start) : eos_id;
    uint32_t val_bits = __float_as_uint(my_val);
    uint32_t gid_bits = (uint32_t)my_gid;

    for (int32_t p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        uint64_t* dst = peer_inboxes[p] + bank + (size_t)rank * (size_t)max_h2_stride + (size_t)(2 * i);
        ml5_ptx_st_volatile_ll8b(dst + 0, val_bits, step_seq);
        ml5_ptx_st_volatile_ll8b(dst + 1, gid_bits, step_seq);
    }

    int32_t best_id = eos_id;
    float best_val = -FLT_MAX;
    bool has = false;
    uint32_t local_to = 0;
    for (int32_t r = 0; r < world_size; ++r) {
        float rv;
        int32_t rgid;
        if (r == rank) {
            rv = my_val;
            rgid = my_gid;
        } else {
            const uint64_t* src = local_inbox + bank + (size_t)r * (size_t)max_h2_stride + (size_t)(2 * i);
            uint32_t pv = 0, fv = 0, pg = 0, fg = 0, spins = 0;
            do { ml5_ptx_ld_volatile_ll8b(src + 0, pv, fv); } while (fv != step_seq && ++spins < MAX_SPINS);
            if (fv != step_seq) local_to += 1;
            spins = 0;
            do { ml5_ptx_ld_volatile_ll8b(src + 1, pg, fg); } while (fg != step_seq && ++spins < MAX_SPINS);
            if (fg != step_seq) local_to += 1;
            rv = (fv == step_seq && fg == step_seq) ? __uint_as_float(pv) : __int_as_float(0x7fc00000);
            rgid = (int32_t)pg;
        }
        if (!isnan(rv) && (!has || rv > best_val || (rv == best_val && rgid < best_id))) {
            best_val = rv;
            best_id = rgid;
            has = true;
        }
    }
    out_global_ids[i] = best_id;
    if (local_to > 0 && timeout_cnt) atomicAdd(timeout_cnt, local_to);
}

extern "C" {

v100_status_t v100_sm70_ml5_wide_init_f16_to_f32(
    const void* emb_f16, float* x_state_f32, int32_t M, int32_t H, void* st
) {
    if (M <= 0) return V100_OK;
    if (!emb_f16 || !x_state_f32 || H <= 0) return V100_ERR_INVALID_ARG;
    int64_t tot = (int64_t)M * (int64_t)H;
    int grid = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_wide_init_f16_to_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)emb_f16, x_state_f32, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_wide_read_rmsnorm_f16(
    const float* x_state_f32, const float* read_logit_f32, const void* norm_w_f16,
    void* out_f16, int32_t M, int32_t H, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_state_f32 || !read_logit_f32 || !out_f16 || H <= 0 || (norm_w_f16 && (!isfinite(eps) || eps <= 0.0f))) return V100_ERR_INVALID_ARG;
    sm70_ml5_wide_read_rmsnorm_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_state_f32, read_logit_f32, (const __half*)norm_w_f16, (__half*)out_f16, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_wide_write_f16(
    float* x_state_f32, const void* upd_f16, const float* write_logit_f32,
    const float* ret_logit_f32, float max_forget, int32_t M, int32_t H, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_state_f32 || !upd_f16 || !write_logit_f32 || !ret_logit_f32 || H <= 0) return V100_ERR_INVALID_ARG;
    int64_t tot = (int64_t)M * (int64_t)H;
    int grid = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_wide_write_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_state_f32, (const __half*)upd_f16, write_logit_f32, ret_logit_f32, max_forget, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_clamped_relu2_f16(
    const void* x_f16, void* out_f16, int64_t n, float clamp_scale, void* st
) {
    if (n <= 0) return V100_OK;
    if (!x_f16 || !out_f16 || !(clamp_scale > 0.0f)) return V100_ERR_INVALID_ARG;
    int grid = ml5_grid_1d_cap(n, 256);
    sm70_ml5_clamped_relu2_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (__half*)out_f16, n, clamp_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_sigmoid_bias_topk_f32(
    const float* logits_f32, const float* bias_f32,
    int32_t* topk_ids, float* topk_weights,
    int32_t M, int32_t E, int32_t top_k, float routed_scale, void* st
) {
    if (M <= 0) return V100_OK;
    if (!logits_f32 || !topk_ids || !topk_weights || E <= 0 || E > 1024 || top_k <= 0 || top_k > 32 || top_k > E) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_sigmoid_bias_topk_f32_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, bias_f32, topk_ids, topk_weights, M, E, top_k, routed_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
    const void* h_lat_f16,
    const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const int32_t* topk_ids, const float* topk_weights,
    void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter, float clamp_scale,
    void* moe_ws, size_t moe_ws_bytes, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (M <= 0) {
        return V100_OK;
    }
    if (!y_f16 || top_k <= 0 || e_local < 0 || d_lat <= 0 || (d_lat & 31) != 0
        || d_inter <= 0 || (d_inter & 31) != 0 || !(clamp_scale > 0.0f)) {
        return V100_ERR_INVALID_ARG;
    }
    int64_t m_topk = (int64_t)M * (int64_t)top_k;
    if (M > 65535 || m_topk > 65535) {
        return V100_ERR_INVALID_ARG;
    }
    if (e_local == 0) {
        size_t y_bytes = (size_t)M * (size_t)d_lat * sizeof(__half);
        return (cudaMemsetAsync(y_f16, 0, y_bytes, cst) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (!h_lat_f16 || !w1_u8 || !sc1_u8 || !w2_u8 || !sc2_u8 || !topk_ids || !topk_weights || !mid_f16) {
        return V100_ERR_INVALID_ARG;
    }
    /* Enforce 16-byte alignment for uint4 vectorized loads */
    if (((((uintptr_t)h_lat_f16) | ((uintptr_t)w1_u8) | ((uintptr_t)w2_u8) | ((uintptr_t)mid_f16)) & 15u) != 0u) {
        return V100_ERR_INVALID_ARG;
    }
    if (moe_ws && moe_ws_bytes >= ML5_MOE_WS_MIN_BYTES && ((((uintptr_t)moe_ws) & 15u) == 0u)
        && M <= 4 && d_lat == 768 && d_inter == 4096 && m_topk <= 64) {
        uint8_t* ws_base = static_cast<uint8_t*>(moe_ws);
        sm70_ml5_moe_grp_t* ws_groups = reinterpret_cast<sm70_ml5_moe_grp_t*>(ws_base + ML5_MOE_WS_GROUPS_OFF);
        int32_t* ws_num_groups = reinterpret_cast<int32_t*>(ws_base + ML5_MOE_WS_NUM_OFF);
        float* ws_y_grp = reinterpret_cast<float*>(ws_base + ML5_MOE_WS_YGRP_OFF);
        const int32_t max_c = (M == 1) ? 1 : 4;
        sm70_ml5_moe_build_groups_m4_kernel<<<1, 64, 0, cst>>>(
            topk_ids, ws_groups, ws_num_groups, M, top_k, e_start, e_local, max_c);
        dim3 b(32, 8);
        if (M == 1) {
            int32_t gy = (top_k < 10) ? top_k : 10;
            sm70_ml5_mxfp4_w1_grp768_kernel<1><<<dim3(128, gy), b, 0, cst>>>(
                (const __half*)h_lat_f16, w1_u8, sc1_u8, ws_groups, ws_num_groups, (__half*)mid_f16, clamp_scale);
            sm70_ml5_mxfp4_w2_grp768_kernel<1><<<dim3(96, gy), b, 0, cst>>>(
                (const __half*)mid_f16, w2_u8, sc2_u8, ws_groups, ws_num_groups, ws_y_grp);
        } else {
            int32_t gy = (m_topk < 24) ? (int32_t)m_topk : 24;
            sm70_ml5_mxfp4_w1_grp768_kernel<4><<<dim3(128, gy), b, 0, cst>>>(
                (const __half*)h_lat_f16, w1_u8, sc1_u8, ws_groups, ws_num_groups, (__half*)mid_f16, clamp_scale);
            sm70_ml5_mxfp4_w2_grp768_kernel<4><<<dim3(96, gy), b, 0, cst>>>(
                (const __half*)mid_f16, w2_u8, sc2_u8, ws_groups, ws_num_groups, ws_y_grp);
        }
        sm70_ml5_moe_reduce_slots768_kernel<<<M, 256, 0, cst>>>(
            ws_y_grp, topk_ids, topk_weights, (__half*)y_f16, M, top_k, e_start, e_local);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#ifndef LUCY_NO_WMMA
    } else if (moe_ws && moe_ws_bytes >= ML5_MOE_WS_HYB_MIN_BYTES && ((((uintptr_t)moe_ws) & 15u) == 0u)
        && M >= 32 && M <= 128 && d_lat == 768 && d_inter == 4096 && m_topk <= 1280 && e_local <= 128) {
        uint8_t* ws_base = static_cast<uint8_t*>(moe_ws);
        lucy_q_moe_grp16_t* ws_hot = reinterpret_cast<lucy_q_moe_grp16_t*>(ws_base + ML5_MOE_WS_HYB_HOT_GROUPS_OFF);
        sm70_ml5_moe_grp8_t* ws_cold = reinterpret_cast<sm70_ml5_moe_grp8_t*>(ws_base + ML5_MOE_WS_HYB_COLD_GROUPS_OFF);
        int32_t* ws_nums = reinterpret_cast<int32_t*>(ws_base + ML5_MOE_WS_HYB_NUMS_OFF);
        float* ws_y_grp = reinterpret_cast<float*>(ws_base + ML5_MOE_WS_HYB_YGRP_OFF);
        sm70_ml5_moe_build_groups_hybrid_kernel<<<1, 128, 0, cst>>>(
            topk_ids, ws_hot, ws_cold, ws_nums, M, top_k, e_start, e_local);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        // 1. Hot experts (>=6 tokens/expert) -> Volta WMMA16 Tensor Cores (max 256 groups)
        int32_t hot_max = (int32_t)((m_topk + 5) / 6);
        if (hot_max > 256) hot_max = 256;
        v100_status_t st_wmma = v100_sm70_q_moe_mxfp4_wmma_f16(
            h_lat_f16, w1_u8, sc1_u8, w2_u8, sc2_u8,
            ws_hot, ws_nums + 0, mid_f16, ws_y_grp,
            d_inter, d_lat, clamp_scale, hot_max, st);
        if (st_wmma != V100_OK) return st_wmma;
        // 2. Cold experts (1..5 tokens/expert) -> HBM-bound c8 scalar kernel
        dim3 b(32, 8);
        int32_t gy = (m_topk < 96) ? (int32_t)m_topk : 96;
        sm70_ml5_mxfp4_w1_grp768_c8_kernel<<<dim3(128, gy), b, 0, cst>>>(
            (const __half*)h_lat_f16, w1_u8, sc1_u8, ws_cold, ws_nums + 1, (__half*)mid_f16, clamp_scale);
        sm70_ml5_mxfp4_w2_grp768_c8_kernel<<<dim3(96, gy), b, 0, cst>>>(
            (const __half*)mid_f16, w2_u8, sc2_u8, ws_cold, ws_nums + 1, ws_y_grp);
        sm70_ml5_moe_reduce_slots768_kernel<<<M, 256, 0, cst>>>(
            ws_y_grp, topk_ids, topk_weights, (__half*)y_f16, M, top_k, e_start, e_local);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
#endif
    } else if (moe_ws && moe_ws_bytes >= ML5_MOE_WS_PF8_MIN_BYTES && ((((uintptr_t)moe_ws) & 15u) == 0u)
        && M > 24 && M <= 128 && d_lat == 768 && d_inter == 4096 && m_topk <= 1280 && e_local <= 128) {
        uint8_t* ws_base = static_cast<uint8_t*>(moe_ws);
        sm70_ml5_moe_grp8_t* ws_groups = reinterpret_cast<sm70_ml5_moe_grp8_t*>(ws_base + ML5_MOE_WS_PF8_GROUPS_OFF);
        int32_t* ws_num_groups = reinterpret_cast<int32_t*>(ws_base + ML5_MOE_WS_PF8_NUM_OFF);
        float* ws_y_grp = reinterpret_cast<float*>(ws_base + ML5_MOE_WS_PF8_YGRP_OFF);
        sm70_ml5_moe_build_groups_pf8_kernel<<<1, 128, 0, cst>>>(
            topk_ids, ws_groups, ws_num_groups, M, top_k, e_start, e_local);
        dim3 b(32, 8);
        int32_t gy = (m_topk < 96) ? (int32_t)m_topk : 96;
        sm70_ml5_mxfp4_w1_grp768_c8_kernel<<<dim3(128, gy), b, 0, cst>>>(
            (const __half*)h_lat_f16, w1_u8, sc1_u8, ws_groups, ws_num_groups, (__half*)mid_f16, clamp_scale);
        sm70_ml5_mxfp4_w2_grp768_c8_kernel<<<dim3(96, gy), b, 0, cst>>>(
            (const __half*)mid_f16, w2_u8, sc2_u8, ws_groups, ws_num_groups, ws_y_grp);
        sm70_ml5_moe_reduce_slots768_kernel<<<M, 256, 0, cst>>>(
            ws_y_grp, topk_ids, topk_weights, (__half*)y_f16, M, top_k, e_start, e_local);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    } else if (moe_ws && moe_ws_bytes >= ML5_MOE_WS_PF_MIN_BYTES && ((((uintptr_t)moe_ws) & 15u) == 0u)
        && M > 4 && M <= 128 && d_lat == 768 && d_inter == 4096 && m_topk <= 1280 && e_local <= 128) {
        uint8_t* ws_base = static_cast<uint8_t*>(moe_ws);
        sm70_ml5_moe_grp_t* ws_groups = reinterpret_cast<sm70_ml5_moe_grp_t*>(ws_base + ML5_MOE_WS_PF_GROUPS_OFF);
        int32_t* ws_num_groups = reinterpret_cast<int32_t*>(ws_base + ML5_MOE_WS_PF_NUM_OFF);
        float* ws_y_grp = reinterpret_cast<float*>(ws_base + ML5_MOE_WS_PF_YGRP_OFF);
        sm70_ml5_moe_build_groups_pf_kernel<<<1, 128, 0, cst>>>(
            topk_ids, ws_groups, ws_num_groups, M, top_k, e_start, e_local);
        dim3 b(32, 8);
        int32_t gy = (m_topk < 64) ? (int32_t)m_topk : 64;
        sm70_ml5_mxfp4_w1_grp768_kernel<4><<<dim3(128, gy), b, 0, cst>>>(
            (const __half*)h_lat_f16, w1_u8, sc1_u8, ws_groups, ws_num_groups, (__half*)mid_f16, clamp_scale);
        sm70_ml5_mxfp4_w2_grp768_kernel<4><<<dim3(96, gy), b, 0, cst>>>(
            (const __half*)mid_f16, w2_u8, sc2_u8, ws_groups, ws_num_groups, ws_y_grp);
        sm70_ml5_moe_reduce_slots768_kernel<<<M, 256, 0, cst>>>(
            ws_y_grp, topk_ids, topk_weights, (__half*)y_f16, M, top_k, e_start, e_local);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    dim3 b(32, 8);
    int64_t g1x = 1 + ((int64_t)d_inter - 1) / 8;
    int64_t g2x = 1 + ((int64_t)d_lat - 1) / 8;
    if (g1x > 2147483647LL || g2x > 2147483647LL) return V100_ERR_INVALID_ARG;
    dim3 g1((unsigned int)g1x, (unsigned int)m_topk);
    sm70_ml5_mxfp4_w1_crelu2_kernel<<<g1, b, 0, cst>>>(
        (const __half*)h_lat_f16, w1_u8, sc1_u8, topk_ids, (__half*)mid_f16,
        M, top_k, e_start, e_local, d_lat, d_inter, clamp_scale);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    dim3 g2((unsigned int)g2x, (unsigned int)M);
    sm70_ml5_mxfp4_w2_reduce_kernel<<<g2, b, 0, cst>>>(
        (const __half*)mid_f16, w2_u8, sc2_u8, topk_ids, topk_weights, (__half*)y_f16,
        M, top_k, e_start, e_local, d_lat, d_inter);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mxfp4_latent_moe_f16(
    const void* h_lat_f16,
    const uint8_t* w1_u8, const uint8_t* sc1_u8,
    const uint8_t* w2_u8, const uint8_t* sc2_u8,
    const int32_t* topk_ids, const float* topk_weights,
    void* mid_f16, void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t d_lat, int32_t d_inter, float clamp_scale, void* st
) {
    return v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
        h_lat_f16, w1_u8, sc1_u8, w2_u8, sc2_u8,
        topk_ids, topk_weights, mid_f16, y_f16,
        M, top_k, e_start, e_local, d_lat, d_inter, clamp_scale,
        nullptr, 0u, st
    );
}

v100_status_t v100_sm70_ml5_causal_conv1d_silu_f16(
    const void* x_f16, const void* w_f16, void* conv_state_f16, void* y_f16,
    int32_t M, int32_t C, int32_t k_conv, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_f16 || !conv_state_f16 || !y_f16 || C <= 0 || k_conv != 4) return V100_ERR_INVALID_ARG;
    int grid = ml5_grid_1d_cap((int64_t)C, 256);
    sm70_ml5_causal_conv1d_silu_k4_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_f16, (__half*)conv_state_f16, (__half*)y_f16, M, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_rank3_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_f32, void* o_f16,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!q_f16 || !k_f16 || !v_f16 || !beta_logits_f16 || !decay_f16 || !a_log_f16
        || !dt_bias_f16 || !state_f32 || !o_f16 || n_heads <= 0 || !isfinite(q_scale) || !(l2_eps > 0.0f) || !isfinite(l2_eps)) {
        return V100_ERR_INVALID_ARG;
    }
    if (n_heads <= 8191 && (((uintptr_t)state_f32) & 15u) == 0u) {
        sm70_ml5_gdp_rank3_fast48_kernel<false><<<(unsigned int)(n_heads * 8), 32, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
            (const __half*)beta_logits_f16, (const __half*)decay_f16,
            (const __half*)a_log_f16, (const __half*)dt_bias_f16,
            state_f32, (__half*)o_f16, nullptr, M, n_heads, q_scale, l2_eps);
    } else {
        sm70_ml5_gdp_rank3_kernel<<<n_heads, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
            (const __half*)beta_logits_f16, (const __half*)decay_f16,
            (const __half*)a_log_f16, (const __half*)dt_bias_f16,
            state_f32, (__half*)o_f16, M, n_heads, q_scale, l2_eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_rmsnorm_gated64_f16(
    const void* o_f16, const void* gate_f16, const void* w_f16, void* out_f16,
    int32_t M, int32_t n_heads, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!o_f16 || !gate_f16 || !w_f16 || !out_f16 || n_heads <= 0 || M > 65535) return V100_ERR_INVALID_ARG;
    dim3 g(n_heads, M);
    sm70_ml5_gdp_rmsnorm_gated64_kernel<<<g, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)o_f16, (const __half*)gate_f16, (const __half*)w_f16, (__half*)out_f16,
        M, n_heads, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, void* st
) {
    if (M <= 0) return V100_OK;
    if (!q_f16 || !k_new_f16 || !v_new_f16 || !k_cache_f16 || !v_cache_f16 || !out_f16
        || pos_start < 0 || max_seq <= 0 || M > 65535 || pos_start > max_seq - M
        || n_q_heads <= 0 || head_dim != 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int64_t tot = (int64_t)M * (int64_t)head_dim;
    int g_app = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_mqa_kv_append_kernel<<<g_app, 256, 0, cst>>>(
        (const __half*)k_new_f16, (const __half*)v_new_f16,
        (__half*)k_cache_f16, (__half*)v_cache_f16, M, pos_start, max_seq, head_dim);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    dim3 g_attn(n_q_heads, M);
    const bool u4_ok = (((((uintptr_t)q_f16) | ((uintptr_t)k_cache_f16) | ((uintptr_t)v_cache_f16) | ((uintptr_t)out_f16)) & 15u) == 0u);
    if (u4_ok) {
        sm70_ml5_mqa_nope_256_warp_u4_kernel<<<g_attn, 32, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
            (__half*)out_f16, M, pos_start, nullptr, max_seq, n_q_heads, sm_scale);
    } else {
        sm70_ml5_mqa_nope_256_kernel<<<g_attn, 256, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
            (__half*)out_f16, M, pos_start, max_seq, n_q_heads, sm_scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_dynpos_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, void* out_f16,
    int32_t M, const int32_t* d_pos, int32_t max_seq, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, void* st
) {
    if (M <= 0) return V100_OK;
    if (!q_f16 || !k_new_f16 || !v_new_f16 || !k_cache_f16 || !v_cache_f16 || !out_f16
        || !d_pos || max_seq <= 0 || M > 65535 || M > max_seq
        || n_q_heads <= 0 || head_dim != 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int64_t tot = (int64_t)M * (int64_t)head_dim;
    int g_app = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_mqa_kv_append_dynpos_kernel<<<g_app, 256, 0, cst>>>(
        (const __half*)k_new_f16, (const __half*)v_new_f16,
        (__half*)k_cache_f16, (__half*)v_cache_f16, M, d_pos, max_seq, head_dim);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    dim3 g_attn(n_q_heads, M);
    const bool u4_ok = (((((uintptr_t)q_f16) | ((uintptr_t)k_cache_f16) | ((uintptr_t)v_cache_f16) | ((uintptr_t)out_f16)) & 15u) == 0u);
    if (u4_ok) {
        sm70_ml5_mqa_nope_256_warp_u4_kernel<<<g_attn, 32, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
            (__half*)out_f16, M, 0, d_pos, max_seq, n_q_heads, sm_scale);
    } else {
        sm70_ml5_mqa_nope_256_dynpos_kernel<<<g_attn, 256, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
            (__half*)out_f16, M, d_pos, max_seq, n_q_heads, sm_scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_embed_lookup_f16(
    const int32_t* d_tok_ids, const void* emb_table_f16, void* out_f16,
    int32_t M, int32_t H, int32_t vocab_size, void* st
) {
    if (M <= 0) return V100_OK;
    if (!d_tok_ids || !emb_table_f16 || !out_f16 || M > 65535 || H <= 0 || (H & 7) != 0 || vocab_size <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    if (((((uintptr_t)emb_table_f16) | ((uintptr_t)out_f16)) & 15u) != 0u) {
        return V100_ERR_INVALID_ARG;
    }
    int32_t h8 = H >> 3;
    dim3 g((unsigned int)((h8 + 255) / 256), (unsigned int)M);
    sm70_ml5_embed_lookup_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        d_tok_ids, (const __half*)emb_table_f16, (__half*)out_f16, M, H, vocab_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_argmax_f32(
    const float* logits_f32, int32_t vocab_local, int32_t* out_id, float* out_val, void* st
) {
    if (!logits_f32 || !out_id || !out_val || vocab_local <= 0) return V100_ERR_INVALID_ARG;
    sm70_ml5_argmax_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, vocab_local, out_id, out_val);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_topk16_f32(
    const float* logits_f32, int32_t vocab_local, int32_t* out_ids, float* out_vals, void* st
) {
    if (!logits_f32 || !out_ids || !out_vals || vocab_local < 16) return V100_ERR_INVALID_ARG;
    sm70_ml5_topk_k_f32_kernel<<<1, 512, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, vocab_local, 16, out_ids, out_vals);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_topk64_f32(
    const float* logits_f32, int32_t vocab_local, int32_t k_out,
    int32_t* out_ids, float* out_vals, void* st
) {
    if (!logits_f32 || !out_ids || !out_vals || k_out <= 0 || k_out > 64 || vocab_local < k_out) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_topk_k_f32_kernel<<<1, 512, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, vocab_local, k_out, out_ids, out_vals);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_layernorm_f16(
    const void* x_f16, const void* w_f16, const void* b_f16, void* out_f16,
    int32_t M, int32_t D, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_f16 || !out_f16 || D <= 0 || eps < 0.0f || isnan(eps) || isinf(eps)) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_layernorm_f16_kernel<<<(unsigned int)M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_f16, (const __half*)b_f16, (__half*)out_f16,
        M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_sparse_ws_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, const int32_t* sel_idx, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale,
    float* split_ws, size_t split_ws_bytes, void* st);

v100_status_t v100_sm70_ml5_mqa_nope_sparse_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, const int32_t* sel_idx, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale, void* st
) {
    return v100_sm70_ml5_mqa_nope_sparse_ws_f16(
        q_f16, k_new_f16, v_new_f16, k_cache_f16, v_cache_f16, sel_idx, out_f16,
        M, pos_start, max_seq, max_sel, n_q_heads, head_dim, sm_scale, nullptr, 0, st);
}

v100_status_t v100_sm70_ml5_gdp_split_proj_f16(
    const void* proj_f16,
    void* q_f16, void* k_f16, void* v_f16,
    void* beta_f16, void* decay_f16, void* gate_f16,
    int32_t M, int32_t n_heads, void* st
) {
    if (M <= 0) return V100_OK;
    if (!proj_f16 || !q_f16 || !k_f16 || !v_f16 || !beta_f16 || !decay_f16 || !gate_f16 || n_heads <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    if ((int64_t)M > (INT64_MAX / 772LL) / (int64_t)n_heads) {
        return V100_ERR_INVALID_ARG;
    }
    int64_t total = (int64_t)M * (int64_t)n_heads * 772LL;
    int grid = ml5_grid_1d_cap(total, 256);
    sm70_ml5_gdp_split_proj_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)proj_f16, (__half*)q_f16, (__half*)k_f16, (__half*)v_f16,
        (__half*)beta_f16, (__half*)decay_f16, (__half*)gate_f16, M, n_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_p2p_allreduce4_f16(
    const void* p0, const void* p1, const void* p2, const void* p3,
    void* out_f16, int64_t n_elems, void* st
) {
    if (n_elems <= 0) return V100_OK;
    if (!p0 || !p1 || !p2 || !p3 || !out_f16) return V100_ERR_INVALID_ARG;
    int32_t use_h2 = (((((uintptr_t)p0) | ((uintptr_t)p1) | ((uintptr_t)p2) | ((uintptr_t)p3) | ((uintptr_t)out_f16)) & 3u) == 0u) ? 1 : 0;
    int64_t work = use_h2 ? ((n_elems >> 1) + (n_elems & 1LL)) : n_elems;
    int grid = ml5_grid_1d_cap(work, 256);
    sm70_ml5_p2p_allreduce4_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)p0, (const __half*)p1, (const __half*)p2, (const __half*)p3,
        (__half*)out_f16, n_elems, use_h2);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_memcpy_d2d(
    void* dst_dev, const void* src_dev, size_t bytes, void* st
) {
    if (bytes == 0) return V100_OK;
    if (!dst_dev || !src_dev) return V100_ERR_INVALID_ARG;
    cudaError_t err = cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(st));
    return (err == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mtp_concat_rmsnorm_f16(
    const void* e_f16, const void* h_f16,
    const void* norm_e_w_f16, const void* norm_h_w_f16,
    void* out_2h_f16, int32_t M, int32_t H, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!e_f16 || !h_f16 || !norm_e_w_f16 || !norm_h_w_f16 || !out_2h_f16
        || H <= 0 || M > 65535 || !(eps > 0.0f) || !isfinite(eps)) {
        return V100_ERR_INVALID_ARG;
    }
    dim3 g(2u, (unsigned int)M);
    sm70_ml5_mtp_concat_rmsnorm_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)e_f16, (const __half*)h_f16,
        (const __half*)norm_e_w_f16, (const __half*)norm_h_w_f16,
        (__half*)out_2h_f16, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_causal_conv1d_silu_hist_f16(
    const void* x_f16, const void* w_f16, void* conv_state_f16, void* y_f16,
    void* conv_hist_f16, int32_t M, int32_t C, int32_t k_conv, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_f16 || !conv_state_f16 || !y_f16 || !conv_hist_f16 || C <= 0 || k_conv != 4
        || (int64_t)M > (INT64_MAX / 3LL) / (int64_t)C) {
        return V100_ERR_INVALID_ARG;
    }
    int grid = ml5_grid_1d_cap((int64_t)C, 256);
    sm70_ml5_causal_conv1d_silu_k4_hist_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_f16, (__half*)conv_state_f16,
        (__half*)y_f16, (__half*)conv_hist_f16, M, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_rank3_hist_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_f32, void* o_f16, float* state_hist_f32,
    int32_t M, int32_t n_heads, float q_scale, float l2_eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!q_f16 || !k_f16 || !v_f16 || !beta_logits_f16 || !decay_f16 || !a_log_f16
        || !dt_bias_f16 || !state_f32 || !o_f16 || !state_hist_f32
        || n_heads <= 0 || !isfinite(q_scale) || !(l2_eps > 0.0f) || !isfinite(l2_eps)
        || (int64_t)M > (INT64_MAX / (64LL * 128LL)) / (int64_t)n_heads) {
        return V100_ERR_INVALID_ARG;
    }
    if (n_heads <= 8191 && ((((uintptr_t)state_f32) | ((uintptr_t)state_hist_f32)) & 15u) == 0u) {
        sm70_ml5_gdp_rank3_fast48_kernel<true><<<(unsigned int)(n_heads * 8), 32, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
            (const __half*)beta_logits_f16, (const __half*)decay_f16,
            (const __half*)a_log_f16, (const __half*)dt_bias_f16,
            state_f32, (__half*)o_f16, state_hist_f32, M, n_heads, q_scale, l2_eps);
    } else {
        sm70_ml5_gdp_rank3_hist_kernel<<<(unsigned int)n_heads, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
            (const __half*)beta_logits_f16, (const __half*)decay_f16,
            (const __half*)a_log_f16, (const __half*)dt_bias_f16,
            state_f32, (__half*)o_f16, state_hist_f32, M, n_heads, q_scale, l2_eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_ml5_wide_read2_rmsnorm_f16(
    const float* x_state_f32,
    const float* rl0, const void* nw0, void* out0,
    const float* rl1, const void* nw1, void* out1,
    int32_t M, int32_t H, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_state_f32 || !rl0 || !nw0 || !out0 || !rl1 || !nw1 || !out1
        || H <= 0 || M > 65535 || !isfinite(eps) || eps <= 0.0f) return V100_ERR_INVALID_ARG;
    dim3 g(2, (unsigned int)M);
    sm70_ml5_wide_read2_rmsnorm_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_state_f32, rl0, (const __half*)nw0, (__half*)out0,
        rl1, (const __half*)nw1, (__half*)out1, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_wide_write_read_rmsnorm_f16(
    float* x_state_f32, const void* upd_f16,
    const float* write_logit_f32, const float* ret_logit_f32, float max_forget,
    const float* read_logit_f32, const void* norm_w_f16, void* out_f16,
    int32_t M, int32_t H, float eps, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_state_f32 || !upd_f16 || !write_logit_f32 || !ret_logit_f32
        || !read_logit_f32 || !norm_w_f16 || !out_f16
        || H <= 0 || !isfinite(eps) || eps <= 0.0f) return V100_ERR_INVALID_ARG;
    sm70_ml5_wide_write_read_rmsnorm_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_state_f32, (const __half*)upd_f16, write_logit_f32, ret_logit_f32, max_forget,
        read_logit_f32, (const __half*)norm_w_f16, (__half*)out_f16, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_wide_add2_write_f16(
    float* x_state_f32, const void* upd_a_f16, const void* upd_b_f16,
    const float* write_logit_f32, const float* ret_logit_f32,
    float max_forget, int32_t M, int32_t H, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_state_f32 || !upd_a_f16 || !upd_b_f16 || !write_logit_f32 || !ret_logit_f32 || H <= 0)
        return V100_ERR_INVALID_ARG;
    int64_t tot = (int64_t)M * (int64_t)H;
    int grid = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_wide_add2_write_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_state_f32, (const __half*)upd_a_f16, (const __half*)upd_b_f16,
        write_logit_f32, ret_logit_f32, max_forget, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_conv3_silu_f16(
    const void* proj_f16,
    const void* qw, void* qst, void* qout,
    const void* kw, void* kst, void* kout,
    const void* vw, void* vst, void* vout,
    void* beta_out, void* decay_out, void* gate_out,
    int32_t M, int32_t n_heads, void* st
) {
    if (M <= 0) return V100_OK;
    if (!proj_f16 || !qw || !qst || !qout || !kw || !kst || !kout || !vw || !vst || !vout || n_heads <= 0)
        return V100_ERR_INVALID_ARG;
    if (beta_out && (!decay_out || !gate_out)) return V100_ERR_INVALID_ARG;
    int64_t total_cols = (int64_t)n_heads * 772;
    int grid = (int)((total_cols + 255) / 256);
    sm70_ml5_gdp_conv3_silu_k4_kernel<false><<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)proj_f16,
        (const __half*)qw, (__half*)qst, (__half*)qout, nullptr,
        (const __half*)kw, (__half*)kst, (__half*)kout, nullptr,
        (const __half*)vw, (__half*)vst, (__half*)vout, nullptr,
        (__half*)beta_out, (__half*)decay_out, (__half*)gate_out, M, n_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_conv3_silu_hist_f16(
    const void* proj_f16,
    const void* qw, void* qst, void* qout, void* qhist,
    const void* kw, void* kst, void* kout, void* khist,
    const void* vw, void* vst, void* vout, void* vhist,
    void* beta_out, void* decay_out, void* gate_out,
    int32_t M, int32_t n_heads, void* st
) {
    if (M <= 0) return V100_OK;
    if (!proj_f16 || !qw || !qst || !qout || !qhist || !kw || !kst || !kout || !khist
        || !vw || !vst || !vout || !vhist || n_heads <= 0) return V100_ERR_INVALID_ARG;
    if (beta_out && (!decay_out || !gate_out)) return V100_ERR_INVALID_ARG;
    int64_t total_cols = (int64_t)n_heads * 772;
    int grid = (int)((total_cols + 255) / 256);
    sm70_ml5_gdp_conv3_silu_k4_kernel<true><<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)proj_f16,
        (const __half*)qw, (__half*)qst, (__half*)qout, (__half*)qhist,
        (const __half*)kw, (__half*)kst, (__half*)kout, (__half*)khist,
        (const __half*)vw, (__half*)vst, (__half*)vout, (__half*)vhist,
        (__half*)beta_out, (__half*)decay_out, (__half*)gate_out, M, n_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_moe_gate_down_gemv_f16(
    const void* x_f16, const void* w_gd_f16, float* y_gate_f32, void* y_down_f16,
    int32_t M, int32_t N_gate, int32_t N_down, int32_t K, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_gd_f16 || !y_gate_f32 || !y_down_f16 || N_gate <= 0 || N_down <= 0 || K <= 0)
        return V100_ERR_INVALID_ARG;
    int32_t N_tot = N_gate + N_down;
    dim3 b(32, 4);
    dim3 g((N_tot + 3) / 4, (M + 3) / 4);
    sm70_ml5_moe_gate_down_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_gd_f16, y_gate_f32, (__half*)y_down_f16,
        M, N_gate, N_down, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_f16_gemv_crelu2_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, float clamp_scale, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x_f16 || !w_f16 || !y_f16 || N <= 0 || K <= 0 || !(clamp_scale > 0.0f))
        return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, (M + 3) / 4);
    sm70_ml5_f16_gemv_crelu2_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, (const __half*)w_f16, (__half*)y_f16, M, N, K, clamp_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_dsa_split_qkv_f16(
    const void* qkv_f16, void* q_out, void* k_out, void* v_out, void* idx_k_out,
    int32_t M, int32_t q_d, int32_t k_d, int32_t v_d, int32_t idx_d, void* st
) {
    if (M <= 0) return V100_OK;
    if (!qkv_f16 || !q_out || !k_out || !v_out || q_d <= 0 || k_d <= 0 || v_d <= 0 || idx_d < 0)
        return V100_ERR_INVALID_ARG;
    int64_t tot = (int64_t)M * ((int64_t)q_d + k_d + v_d + idx_d);
    int grid = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_dsa_split_qkv_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_f16, (__half*)q_out, (__half*)k_out, (__half*)v_out, (__half*)idx_k_out,
        M, q_d, k_d, v_d, idx_d);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_kv_append_strided_f16(
    const void* kv_proj_f16, void* k_cache_f16, void* v_cache_f16, void* idx_k_out,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t head_dim, int32_t idx_dim, void* st
) {
    if (M <= 0) return V100_OK;
    if (!kv_proj_f16 || !k_cache_f16 || !v_cache_f16 || pos_start < 0 || max_seq <= 0
        || pos_start > max_seq - M || head_dim <= 0 || head_dim > (INT_MAX / 2) || idx_dim < 0) return V100_ERR_INVALID_ARG;
    int64_t tot = (int64_t)M * ((int64_t)2 * head_dim + idx_dim);
    int grid = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_mqa_kv_append_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)kv_proj_f16, (__half*)k_cache_f16, (__half*)v_cache_f16, (__half*)idx_k_out,
        M, pos_start, max_seq, head_dim, idx_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_restore_batch_f32(
    const uint64_t* ptrs_dev, int32_t n_layers, int32_t step_idx, void* st
) {
    if (n_layers <= 0) return V100_OK;
    if (!ptrs_dev || step_idx < 0 || n_layers > 65535) return V100_ERR_INVALID_ARG;
    dim3 g(16, (unsigned int)n_layers);
    sm70_ml5_gdp_restore_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        ptrs_dev, n_layers, step_idx);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_ll8b_argmax4_f32(
    const int32_t* local_ids, const float* local_vals, int32_t* out_global_ids,
    uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b, uint32_t* timeout_cnt,
    const uint32_t* d_base_seq, uint32_t seq_offset,
    int32_t n_rows, int32_t vocab_start, int32_t eos_id,
    int32_t max_h2_stride, int32_t rank, int32_t world_size, void* st
) {
    if (!local_ids || !local_vals || !out_global_ids || !local_inbox_ll8b || !peer_inboxes_ll8b
        || !d_base_seq || n_rows <= 0 || n_rows > 4 || max_h2_stride < 2 * n_rows
        || world_size <= 0 || world_size > 8 || rank < 0 || rank >= world_size) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_ll8b_argmax4_kernel<<<1, 32, 0, static_cast<cudaStream_t>(st)>>>(
        local_ids, local_vals, out_global_ids, local_inbox_ll8b, peer_inboxes_ll8b,
        timeout_cnt, d_base_seq, seq_offset, n_rows, vocab_start, eos_id,
        max_h2_stride, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
} // extern "C"

/* ==========================================================================
   16. Wave 2 Continuous Batching Multi-Slot Kernels (GDP + DSA MQA + FP4 Pack)
   ========================================================================== */
static __device__ __forceinline__ uint8_t ml5_fp4_e2m1_quant(float x) {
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

static __device__ __forceinline__ uint8_t ml5_f32_to_e8m0_ceil(float v) {
    if (v <= 0.0f) return 0u;
    int e;
    float m = frexpf(v, &e);
    int ce = (m > 0.5f) ? e : (e - 1);
    int biased = ce + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

__global__ void sm70_ml5_gdp_conv3_silu_batch_kernel(
    const __half* __restrict__ proj_f16,
    const __half* __restrict__ qw, __half* __restrict__ qst_pool, __half* __restrict__ qout,
    const __half* __restrict__ kw, __half* __restrict__ kst_pool, __half* __restrict__ kout,
    const __half* __restrict__ vw, __half* __restrict__ vst_pool, __half* __restrict__ vout,
    __half* __restrict__ beta_out, __half* __restrict__ decay_out, __half* __restrict__ gate_out,
    const int32_t* __restrict__ d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots
) {
    int32_t b = (int32_t)blockIdx.y;
    if (b >= B) return;
    int32_t slot = d_slot_ids[b];
    if (slot < 0 || slot >= max_slots) return;
    int64_t q_d = (int64_t)n_heads * 128;
    int64_t k_d = (int64_t)n_heads * 384;
    int64_t v_d = (int64_t)n_heads * 192;
    int64_t b_d = (int64_t)n_heads * 3;
    int64_t d_d = (int64_t)n_heads;
    int64_t g_d = (int64_t)n_heads * 64;
    int64_t total_cols = q_d + k_d + v_d + b_d + d_d + g_d;
    int64_t qkv_d = q_d + k_d + v_d;
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= total_cols) return;
    __half val = proj_f16[(size_t)b * (size_t)total_cols + (size_t)col];
    if (col < qkv_d) {
        const __half* w;
        __half* st;
        __half* out;
        int64_t c, C;
        if (col < q_d) {
            w = qw; st = qst_pool + (size_t)slot * (size_t)q_d * 3; out = qout; c = col; C = q_d;
        } else if (col < q_d + k_d) {
            w = kw; st = kst_pool + (size_t)slot * (size_t)k_d * 3; out = kout; c = col - q_d; C = k_d;
        } else {
            w = vw; st = vst_pool + (size_t)slot * (size_t)v_d * 3; out = vout; c = col - (q_d + k_d); C = v_d;
        }
        float w0 = __half2float(w[(size_t)c * 4 + 0]);
        float w1 = __half2float(w[(size_t)c * 4 + 1]);
        float w2 = __half2float(w[(size_t)c * 4 + 2]);
        float w3 = __half2float(w[(size_t)c * 4 + 3]);
        float s0 = __half2float(st[(size_t)c * 3 + 0]);
        float s1 = __half2float(st[(size_t)c * 3 + 1]);
        float s2 = __half2float(st[(size_t)c * 3 + 2]);
        float xt = __half2float(val);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
        out[(size_t)b * (size_t)C + (size_t)c] = __float2half(ml5_silu_f32(acc));
        st[(size_t)c * 3 + 0] = __float2half(s1);
        st[(size_t)c * 3 + 1] = __float2half(s2);
        st[(size_t)c * 3 + 2] = __float2half(xt);
    } else if (beta_out) {
        int64_t rem = col - qkv_d;
        if (rem < b_d) {
            beta_out[(size_t)b * (size_t)b_d + (size_t)rem] = val;
        } else if (rem < b_d + d_d) {
            decay_out[(size_t)b * (size_t)d_d + (size_t)(rem - b_d)] = val;
        } else {
            gate_out[(size_t)b * (size_t)g_d + (size_t)(rem - (b_d + d_d))] = val;
        }
    }
}

__global__ void __launch_bounds__(32, 8)
sm70_ml5_gdp_rank3_batch_fast48_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ beta_logits_f16,
    const __half* __restrict__ decay_f16,
    const __half* __restrict__ a_log_f16,
    const __half* __restrict__ dt_bias_f16,
    float* __restrict__ state_pool_f32,
    __half* __restrict__ o_f16,
    const int32_t* __restrict__ d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots, float q_scale, float l2_eps
) {
    int32_t b = (int32_t)blockIdx.y;
    if (b >= B) return;
    int32_t slot = d_slot_ids[b];
    if (slot < 0 || slot >= max_slots) return;
    int32_t bid = (int32_t)blockIdx.x;
    int32_t h = bid >> 3;
    int32_t g = bid & 7;
    if (h >= n_heads) return;
    int lane = threadIdx.x;
    int v_base = g * 8;
    int k_base = lane * 4;

    float* gS = state_pool_f32 + ((size_t)slot * (size_t)n_heads + (size_t)h) * (64 * 128);
    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4* sr = reinterpret_cast<const float4*>(gS + (size_t)(v_base + r) * 128 + k_base);
        s_reg[r] = *sr;
    }
    float a_neg_exp = -expf(__half2float(a_log_f16[h]));
    float dt_b = __half2float(dt_bias_f16[h]);
    float dec_in = __half2float(decay_f16[(size_t)b * (size_t)n_heads + (size_t)h]) + dt_b;
    float g_exp = expf(a_neg_exp * ml5_softplus_20(dec_in));
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r].x *= g_exp; s_reg[r].y *= g_exp;
        s_reg[r].z *= g_exp; s_reg[r].w *= g_exp;
    }
    const __half* k_th = k_f16 + ((size_t)b * (size_t)n_heads + (size_t)h) * (3 * 128);
    const __half* v_th = v_f16 + ((size_t)b * (size_t)n_heads + (size_t)h) * (3 * 64);
    const __half* b_th = beta_logits_f16 + ((size_t)b * (size_t)n_heads + (size_t)h) * 3;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const __half* ku = k_th + u * 128 + k_base;
        float k0 = __half2float(ku[0]);
        float k1 = __half2float(ku[1]);
        float k2 = __half2float(ku[2]);
        float k3 = __half2float(ku[3]);
        float ss = warp_reduce_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
        float inv = rsqrtf(ss + l2_eps);
        float kv0 = k0 * inv, kv1 = k1 * inv, kv2 = k2 * inv, kv3 = k3 * inv;
        float beta_u = 1.0f / (1.0f + expf(-__half2float(b_th[u])));
        const __half* vu = v_th + u * 64 + v_base;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dot = fmaf(s_reg[r].x, kv0, fmaf(s_reg[r].y, kv1,
                        fmaf(s_reg[r].z, kv2, s_reg[r].w * kv3)));
            dot = warp_reduce_sum(dot);
            float delta = beta_u * (__half2float(vu[r]) - dot);
            s_reg[r].x = fmaf(delta, kv0, s_reg[r].x);
            s_reg[r].y = fmaf(delta, kv1, s_reg[r].y);
            s_reg[r].z = fmaf(delta, kv2, s_reg[r].z);
            s_reg[r].w = fmaf(delta, kv3, s_reg[r].w);
        }
    }
    const __half* qt = q_f16 + ((size_t)b * (size_t)n_heads + (size_t)h) * 128 + k_base;
    float q0 = __half2float(qt[0]);
    float q1 = __half2float(qt[1]);
    float q2 = __half2float(qt[2]);
    float q3 = __half2float(qt[3]);
    float qss = warp_reduce_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
    float qinv = rsqrtf(qss + l2_eps) * q_scale;
    float qv0 = q0 * qinv, qv1 = q1 * qinv, qv2 = q2 * qinv, qv3 = q3 * qinv;
    __half* o_out = o_f16 + ((size_t)b * (size_t)n_heads + (size_t)h) * 64 + v_base;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float dot = fmaf(s_reg[r].x, qv0, fmaf(s_reg[r].y, qv1,
                    fmaf(s_reg[r].z, qv2, s_reg[r].w * qv3)));
        dot = warp_reduce_sum(dot);
        if (lane == 0) o_out[r] = __float2half(dot);
        float4* sr = reinterpret_cast<float4*>(gS + (size_t)(v_base + r) * 128 + k_base);
        *sr = s_reg[r];
    }
}

__global__ void sm70_ml5_fp4_pack_e8m0_batch_kernel(
    const __half* __restrict__ x_f16,
    uint8_t* __restrict__ out_fp4_pool,
    uint8_t* __restrict__ out_scale_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t D, int32_t max_seq, int32_t max_slots
) {
    int n_blk = D >> 5;
    int64_t total = (int64_t)B * (int64_t)n_blk;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t bid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; bid < total; bid += stride) {
    int blk = (int)(bid % n_blk);
    int b = (int)(bid / n_blk);
    int32_t slot = d_slot_ids[b];
    int32_t pos = d_positions[b];
    if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) continue;
    const __half* src = x_f16 + (size_t)b * (size_t)D + (size_t)(blk << 5);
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
    uint8_t sc_u8 = ml5_f32_to_e8m0_ceil(amax_c / 6.0f);
    float sc = ml5_e8m0_to_f32(sc_u8);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    size_t tok_idx = (size_t)slot * (size_t)max_seq + (size_t)pos;
    out_scale_pool[tok_idx * (size_t)n_blk + (size_t)blk] = sc_u8;
    uint8_t* dst = out_fp4_pool + tok_idx * (size_t)(D >> 1) + (size_t)(blk << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t q0 = ml5_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i] * inv, 6.0f), -6.0f));
        uint8_t q1 = ml5_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i + 1] * inv, 6.0f), -6.0f));
        dst[i] = (uint8_t)(q0 | (q1 << 4));
    }
    }
}

__global__ void sm70_ml5_mqa_kv_append_batch_kernel(
    const __half* __restrict__ k_new_f16,
    const __half* __restrict__ v_new_f16,
    __half* __restrict__ k_cache_pool_f16,
    __half* __restrict__ v_cache_pool_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t hd
) {
    int64_t tot = (int64_t)B * (int64_t)hd;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int32_t b = (int32_t)(idx / (int64_t)hd);
        int32_t d = (int32_t)(idx - (int64_t)b * (int64_t)hd);
        int32_t slot = d_slot_ids[b];
        int32_t pos = d_positions[b];
        if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) continue;
        size_t dst = ((size_t)slot * (size_t)max_seq + (size_t)pos) * (size_t)hd + (size_t)d;
        k_cache_pool_f16[dst] = k_new_f16[idx];
        v_cache_pool_f16[dst] = v_new_f16[idx];
    }
}

__global__ void __launch_bounds__(32, 8)
sm70_ml5_mqa_nope_256_batch_warp_u4_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_pool_f16,
    const __half* __restrict__ v_cache_pool_f16,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t n_q_heads, float sm_scale, int32_t skip_gt_kv
) {
    int32_t qh = (int32_t)blockIdx.x;
    int32_t b = (int32_t)blockIdx.y;
    if (qh >= n_q_heads || b >= B) return;
    int32_t slot = d_slot_ids[b];
    int32_t pos = d_positions[b];
    if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) return;
    int32_t kv_end = pos + 1;
    if (skip_gt_kv > 0 && kv_end > skip_gt_kv) return;
    int lane = threadIdx.x;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * 256);
    uint4 qv = __ldg(q_u4 + lane);
    float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qv.x));
    float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qv.y));
    float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&qv.z));
    float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&qv.w));
    q0.x *= sm_scale; q0.y *= sm_scale; q1.x *= sm_scale; q1.y *= sm_scale;
    q2.x *= sm_scale; q2.y *= sm_scale; q3.x *= sm_scale; q3.y *= sm_scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    size_t slot_tok_off = (size_t)slot * (size_t)max_seq;
    const uint4* k_base = reinterpret_cast<const uint4*>(k_cache_pool_f16 + slot_tok_off * 256) + lane;
    const uint4* v_base = reinterpret_cast<const uint4*>(v_cache_pool_f16 + slot_tok_off * 256) + lane;

    for (int32_t t = 0; t < kv_end; ++t) {
        uint4 kv = __ldg(k_base + (size_t)t * 32);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, fmaf(q1.y, k1.y,
                    fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q3.x, k3.x, q3.y * k3.y)))))));
        float score = warp_reduce_sum(dot);
        if (!isfinite(score)) continue;
        float new_m = fmaxf(m_cur, score);
        float alpha = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        uint4 vv = __ldg(v_base + (size_t)t * 32);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
        a0 = fmaf(a0, alpha, p * v0.x); a1 = fmaf(a1, alpha, p * v0.y);
        a2 = fmaf(a2, alpha, p * v1.x); a3 = fmaf(a3, alpha, p * v1.y);
        a4 = fmaf(a4, alpha, p * v2.x); a5 = fmaf(a5, alpha, p * v2.y);
        a6 = fmaf(a6, alpha, p * v3.x); a7 = fmaf(a7, alpha, p * v3.y);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __half2 o0 = __floats2half2_rn(a0 * inv_l, a1 * inv_l);
    __half2 o1 = __floats2half2_rn(a2 * inv_l, a3 * inv_l);
    __half2 o2 = __floats2half2_rn(a4 * inv_l, a5 * inv_l);
    __half2 o3 = __floats2half2_rn(a6 * inv_l, a7 * inv_l);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_f16 + ((size_t)b * (size_t)n_q_heads + (size_t)qh) * 256);
    out_u4[lane] = ov;
}

extern "C" {
v100_status_t v100_sm70_ml5_gdp_conv3_silu_batch_f16(
    const void* proj_f16,
    const void* qw, void* qst_pool, void* qout,
    const void* kw, void* kst_pool, void* kout,
    const void* vw, void* vst_pool, void* vout,
    void* beta_out, void* decay_out, void* gate_out,
    const int32_t* d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots, void* st
) {
    if (B <= 0) return V100_OK;
    if (!proj_f16 || !qw || !qst_pool || !qout || !kw || !kst_pool || !kout || !vw || !vst_pool || !vout
        || !d_slot_ids || n_heads <= 0 || max_slots <= 0 || B > 65535) return V100_ERR_INVALID_ARG;
    if (beta_out && (!decay_out || !gate_out)) return V100_ERR_INVALID_ARG;
    int64_t total_cols = (int64_t)n_heads * 772;
    int gx = (int)((total_cols + 255) / 256);
    sm70_ml5_gdp_conv3_silu_batch_kernel<<<dim3(gx, (unsigned int)B), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)proj_f16,
        (const __half*)qw, (__half*)qst_pool, (__half*)qout,
        (const __half*)kw, (__half*)kst_pool, (__half*)kout,
        (const __half*)vw, (__half*)vst_pool, (__half*)vout,
        (__half*)beta_out, (__half*)decay_out, (__half*)gate_out,
        d_slot_ids, B, n_heads, max_slots);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_gdp_rank3_batch_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const void* beta_logits_f16, const void* decay_f16,
    const void* a_log_f16, const void* dt_bias_f16,
    float* state_pool_f32, void* o_f16,
    const int32_t* d_slot_ids,
    int32_t B, int32_t n_heads, int32_t max_slots, float q_scale, float l2_eps, void* st
) {
    if (B <= 0) return V100_OK;
    if (!q_f16 || !k_f16 || !v_f16 || !beta_logits_f16 || !decay_f16 || !a_log_f16 || !dt_bias_f16
        || !state_pool_f32 || !o_f16 || !d_slot_ids || n_heads <= 0 || max_slots <= 0 || B > 65535) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_gdp_rank3_batch_fast48_kernel<<<dim3((unsigned int)(n_heads * 8), (unsigned int)B), 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
        (const __half*)beta_logits_f16, (const __half*)decay_f16,
        (const __half*)a_log_f16, (const __half*)dt_bias_f16,
        state_pool_f32, (__half*)o_f16, d_slot_ids, B, n_heads, max_slots, q_scale, l2_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_fp4_pack_e8m0_batch_f16(
    const void* x_f16, uint8_t* out_fp4_pool, uint8_t* out_scale_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t D, int32_t max_seq, int32_t max_slots, void* st
) {
    if (B <= 0) return V100_OK;
    if (!x_f16 || !out_fp4_pool || !out_scale_pool || !d_slot_ids || !d_positions
        || D <= 0 || (D & 31) != 0 || max_seq <= 0 || max_slots <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    int64_t total = (int64_t)B * (int64_t)(D >> 5);
    int grid = ml5_grid_1d_cap(total, 256);
    sm70_ml5_fp4_pack_e8m0_batch_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, out_fp4_pool, out_scale_pool, d_slot_ids, d_positions, B, D, max_seq, max_slots);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_batch_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_pool_f16, void* v_cache_pool_f16, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t n_q_heads, int32_t head_dim,
    float sm_scale, int32_t skip_gt_kv, void* st
) {
    if (B <= 0) return V100_OK;
    if (!q_f16 || !k_new_f16 || !v_new_f16 || !k_cache_pool_f16 || !v_cache_pool_f16 || !out_f16
        || !d_slot_ids || !d_positions || max_seq <= 0 || max_slots <= 0 || n_q_heads <= 0
        || head_dim != 256 || B > 65535) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int grid_ap = ml5_grid_1d_cap((int64_t)B * (int64_t)head_dim, 256);
    sm70_ml5_mqa_kv_append_batch_kernel<<<grid_ap, 256, 0, cst>>>(
        (const __half*)k_new_f16, (const __half*)v_new_f16,
        (__half*)k_cache_pool_f16, (__half*)v_cache_pool_f16,
        d_slot_ids, d_positions, B, max_seq, max_slots, head_dim);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    sm70_ml5_mqa_nope_256_batch_warp_u4_kernel<<<dim3((unsigned int)n_q_heads, (unsigned int)B), 32, 0, cst>>>(
        (const __half*)q_f16, (const __half*)k_cache_pool_f16, (const __half*)v_cache_pool_f16,
        (__half*)out_f16, d_slot_ids, d_positions, B, max_seq, max_slots, n_q_heads, sm_scale, skip_gt_kv);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
} // extern "C"
/* ==========================================================================
   12. Phase 3B GPU-Resident DSA Sparse MQA Pipeline (Zero-Sync >2048 Path)
       - Batched MXFP4 Indexer Score (register-resident 4-head Q)
       - Exact 3-Stage 11/11/10-bit Radix + Ballot-Prefix Causal Top-K
         (bit-identical to CPU select_dsa_topk_causal: total_cmp, NaN skip,
          smaller-index tie-break, ascending sorted output, -1 padding)
       - Shared-4-Q-Head + Split-K uint4 Sparse NoPE MQA (0 inner barriers)
   ========================================================================== */
static __device__ __forceinline__ float ml5_fp4_e2m1_dequant_nib(uint8_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

static __device__ __forceinline__ uint32_t ml5_f32_to_total_u32(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(256, 2)
sm70_ml5_dsa_indexer_score_batch_kernel(
    const __half* __restrict__ iq_f16,
    const float* __restrict__ iw_f32,
    const uint8_t* __restrict__ ik_fp4_pool,
    const uint8_t* __restrict__ ik_sc_pool,
    float* __restrict__ scores_out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t H_idx, int32_t D_idx,
    int32_t max_seq, int32_t max_slots,
    int32_t k_stride, int32_t skip_le_kv
) {
    int32_t b = (int32_t)blockIdx.y;
    if (b >= B) return;
    int32_t slot = d_slot_ids[b];
    int32_t pos = d_positions[b];
    if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) return;
    int32_t kv_end = pos + 1;
    if (kv_end > k_stride) kv_end = k_stride;
    if (skip_le_kv > 0 && kv_end <= skip_le_kv) return;

    int64_t k_base = (int64_t)blockIdx.x * 32LL + (int64_t)threadIdx.y;
    if (k_base >= (int64_t)kv_end) return;
    int lane = (int)threadIdx.x;
    int n_blk = D_idx >> 5;
    int half_d = D_idx >> 1;

    size_t slot_off = (size_t)slot * (size_t)max_seq;
    const uint8_t* kfp_slot = ik_fp4_pool + slot_off * (size_t)half_d;
    const uint8_t* ksc_slot = ik_sc_pool + slot_off * (size_t)n_blk;
    const __half* q_m = iq_f16 + (size_t)b * (size_t)H_idx * (size_t)D_idx;
    const float* w_m = iw_f32 + (size_t)b * (size_t)H_idx;

    if (H_idx == 4 && D_idx == 128 && (((uintptr_t)kfp_slot & 1u) == 0u) && (((uintptr_t)q_m & 7u) == 0u)) {
        int d_off = lane << 2;
        float q0x[4], q0y[4], q1x[4], q1y[4];
        float wh[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            uint2 q4 = __ldg(reinterpret_cast<const uint2*>(q_m + (size_t)h * 128 + d_off));
            float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&q4.x));
            float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&q4.y));
            q0x[h] = q01.x; q0y[h] = q01.y;
            q1x[h] = q23.x; q1y[h] = q23.y;
            wh[h] = __ldg(w_m + h);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int64_t k = k_base + (int64_t)u * 8LL;
            if (k >= (int64_t)kv_end) break;
            const uint8_t* kfp = kfp_slot + (size_t)k * 64;
            const uint8_t* ksc = ksc_slot + (size_t)k * 4;
            uint32_t pk16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kfp) + lane);
            __half2 kh01, kh23;
            ml5_fp4x4_e2m1_to_h2x2_ptx(pk16, kh01, kh23);
            float sc = ml5_e8m0_to_f32(__ldg(ksc + (lane >> 3)));
            float2 kf01 = __half22float2(kh01);
            float2 kf23 = __half22float2(kh23);
            float kv0 = kf01.x * sc, kv1 = kf01.y * sc;
            float kv2 = kf23.x * sc, kv3 = kf23.y * sc;
            float tot = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = fmaf(q0x[h], kv0, fmaf(q0y[h], kv1, fmaf(q1x[h], kv2, q1y[h] * kv3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                if (lane == 0 && dot > 0.0f) {
                    tot = fmaf(dot, wh[h], tot);
                }
            }
            if (lane == 0) {
                scores_out[(size_t)b * (size_t)k_stride + (size_t)k] = tot;
            }
        }
        return;
    }

    int elems_per_lane = D_idx >> 5;
    for (int u = 0; u < 4; ++u) {
        int64_t k = k_base + (int64_t)u * 8LL;
        if (k >= (int64_t)kv_end) break;
        const uint8_t* kfp = kfp_slot + (size_t)k * (size_t)half_d;
        const uint8_t* ksc = ksc_slot + (size_t)k * (size_t)n_blk;
        float kv[4];
        for (int e = 0; e < elems_per_lane; ++e) {
            int d = e * 32 + lane;
            uint8_t pk = kfp[d >> 1];
            uint8_t nib = (d & 1) ? (pk >> 4) : (pk & 0xFu);
            kv[e] = ml5_fp4_e2m1_dequant_nib(nib) * ml5_e8m0_to_f32(ksc[d >> 5]);
        }
        float tot = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const __half* qh = q_m + (size_t)h * (size_t)D_idx;
            float dot = 0.0f;
            for (int e = 0; e < elems_per_lane; ++e) {
                int d = e * 32 + lane;
                dot = fmaf(__half2float(qh[d]), kv[e], dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            if (lane == 0 && dot > 0.0f) {
                tot = fmaf(dot, w_m[h], tot);
            }
        }
        if (lane == 0) {
            scores_out[(size_t)b * (size_t)k_stride + (size_t)k] = tot;
        }
    }
}

__global__ void __launch_bounds__(512, 2)
sm70_ml5_dsa_topk_causal_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_sel,
    const int32_t* __restrict__ d_positions,
    int32_t n_rows,
    int32_t k_stride,
    int32_t pos_start,
    int32_t max_seq,
    int32_t topk,
    int32_t skip_le_topk
) {
    const int32_t row = (int32_t)blockIdx.x;
    if (row >= n_rows) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    int32_t* row_out = out_sel + (size_t)row * (size_t)topk;
    int32_t kv_end = 0;
    if (d_positions != nullptr) {
        int32_t pos = d_positions[row];
        if (pos < 0 || pos >= max_seq) {
            if (skip_le_topk == 0) {
                for (int64_t s = (int64_t)tid; s < (int64_t)topk; s += 512LL) row_out[s] = -1;
            }
            return;
        }
        kv_end = pos + 1;
        if (kv_end > k_stride) kv_end = k_stride;
    } else {
        int64_t kv64 = (int64_t)pos_start + (int64_t)row + 1LL;
        if (kv64 < 0) kv64 = 0;
        if (kv64 > (int64_t)max_seq) kv64 = (int64_t)max_seq;
        if (kv64 > (int64_t)k_stride) kv64 = (int64_t)k_stride;
        kv_end = (int32_t)kv64;
    }

    if (kv_end <= topk) {
        if (skip_le_topk != 0) return;
        for (int64_t s = (int64_t)tid; s < (int64_t)topk; s += 512LL) {
            row_out[s] = (s < (int64_t)kv_end) ? (int32_t)s : -1;
        }
        return;
    }

    const float* row_scores = scores + (size_t)row * (size_t)k_stride;
    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_wcnt[16];
    __shared__ uint32_t sh_weq[16];
    __shared__ uint32_t sh_wtk[16];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_pmask;
    __shared__ uint32_t sh_k_rem;
    __shared__ uint32_t sh_collect_all;
    __shared__ uint32_t sh_eq_so_far;
    __shared__ uint32_t sh_out_so_far;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_pmask = 0u;
        sh_k_rem = (uint32_t)topk;
        sh_collect_all = 0u;
        sh_eq_so_far = 0u;
        sh_out_so_far = 0u;
    }
    __syncthreads();

    // 3-stage 11/11/10-bit radix search for exact 32-bit threshold key & tie quota
    for (int stage = 0; stage < 3; ++stage) {
        if (sh_collect_all != 0u) break;
        const int shift = (stage == 0) ? 21 : ((stage == 1) ? 10 : 0);
        const int nbins = (stage == 2) ? 1024 : 2048;
        const uint32_t bmask = (uint32_t)(nbins - 1);
        for (int b = tid; b < nbins; b += 512) {
            sh_hist[b] = 0u;
        }
        __syncthreads();

        const uint32_t pfx = sh_prefix;
        const uint32_t pmask = sh_pmask;
        for (int64_t base = 0; base < (int64_t)kv_end; base += 512LL) {
            const int64_t t = base + (int64_t)tid;
            bool valid = false;
            uint32_t bin = 0u;
            if (t < (int64_t)kv_end) {
                float v = __ldg(row_scores + t);
                if (!isnan(v)) {
                    uint32_t key = ml5_f32_to_total_u32(v);
                    if ((key & pmask) == pfx) {
                        valid = true;
                        bin = (key >> shift) & bmask;
                    }
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            uint32_t active_m = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                uint32_t peer_m = __match_any_sync(active_m, bin);
                if ((__ffs((int)peer_m) - 1) == lane) {
                    atomicAdd(&sh_hist[bin], (uint32_t)__popc(peer_m));
                }
            }
#else
            // SM60 (P100): warp-aggregate the dominant +0.0f bin (key=0x80000000 -> bin 1024/0/0)
            const uint32_t hot_bin = (stage == 0) ? 1024u : 0u;
            uint32_t hot_m = __ballot_sync(0xffffffffu, valid && bin == hot_bin);
            if (hot_m != 0u && (__ffs((int)hot_m) - 1) == lane) {
                atomicAdd(&sh_hist[hot_bin], (uint32_t)__popc(hot_m));
            }
            if (valid && bin != hot_bin) {
                atomicAdd(&sh_hist[bin], 1u);
            }
#endif
        }
        __syncthreads();

        const int chunk = nbins >> 4;
        uint32_t wsum = 0u;
        for (int i = lane; i < chunk; i += 32) {
            wsum += sh_hist[wid * chunk + i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_down_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) sh_wcnt[wid] = wsum;
        __syncthreads();

        if (tid == 0) {
            uint32_t total = 0u;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total += sh_wcnt[w];
            if (stage == 0 && total <= (uint32_t)topk) {
                sh_collect_all = 1u;
            } else {
                uint32_t k_rem = sh_k_rem;
                uint32_t acc = 0u;
                int target_w = -1;
                for (int w = 15; w >= 0; --w) {
                    uint32_t c = sh_wcnt[w];
                    if (acc + c >= k_rem) {
                        target_w = w;
                        break;
                    }
                    acc += c;
                }
                if (target_w < 0) {
                    sh_collect_all = 1u;
                } else {
                    int found_bin = -1;
                    int hi = (target_w + 1) * chunk - 1;
                    int lo = target_w * chunk;
                    for (int b = hi; b >= lo; --b) {
                        uint32_t c = sh_hist[b];
                        if (acc + c >= k_rem) {
                            found_bin = b;
                            break;
                        }
                        acc += c;
                    }
                    sh_k_rem = k_rem - acc;
                    sh_prefix |= ((uint32_t)found_bin << shift);
                    sh_pmask |= (bmask << shift);
                }
            }
        }
        __syncthreads();
    }

    // Single ordered ballot-prefix pass: ascending key indices + exact smaller-index tie-break
    const uint32_t thresh_key = sh_prefix;
    const uint32_t eq_needed = sh_k_rem;
    const uint32_t collect_all = sh_collect_all;
    const uint32_t lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    for (int64_t base = 0; base < (int64_t)kv_end; base += 512LL) {
        const uint32_t cur_out = sh_out_so_far;
        const uint32_t cur_eq = sh_eq_so_far;
        if (!collect_all && cur_out >= (uint32_t)topk) break;

        const int64_t t = base + (int64_t)tid;
        bool is_gt = false;
        bool is_eq = false;
        if (t < (int64_t)kv_end) {
            float v = __ldg(row_scores + t);
            if (!isnan(v)) {
                if (collect_all != 0u) {
                    is_gt = true;
                } else {
                    uint32_t key = ml5_f32_to_total_u32(v);
                    is_gt = (key > thresh_key);
                    is_eq = (key == thresh_key);
                }
            }
        }

        const bool need_eq = (collect_all == 0u && cur_eq < eq_needed);
        bool take = is_gt;
        if (need_eq) {
            if (__syncthreads_or(is_eq ? 1 : 0) != 0) {
                uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
                uint32_t lane_eq = (uint32_t)__popc(eq_mask & lt_mask);
                if (lane == 0) sh_weq[wid] = (uint32_t)__popc(eq_mask);
                __syncthreads();

                if (wid == 0) {
                    uint32_t val = (lane < 16) ? sh_weq[lane] : 0u;
                    uint32_t incl = val;
                    #pragma unroll
                    for (int off = 1; off < 16; off <<= 1) {
                        uint32_t prev = __shfl_up_sync(0xffffffffu, incl, off);
                        if (lane >= off) incl += prev;
                    }
                    if (lane < 16) sh_weq[lane] = incl - val;
                    if (lane == 15) sh_eq_so_far = cur_eq + incl;
                }
                __syncthreads();

                uint32_t eq_rank = cur_eq + sh_weq[wid] + lane_eq;
                take = is_gt || (is_eq && eq_rank < eq_needed);
            }
        }

        if (__syncthreads_or(take ? 1 : 0) != 0) {
            uint32_t tk_mask = __ballot_sync(0xffffffffu, take);
            uint32_t lane_tk = (uint32_t)__popc(tk_mask & lt_mask);
            if (lane == 0) sh_wtk[wid] = (uint32_t)__popc(tk_mask);
            __syncthreads();

            if (wid == 0) {
                uint32_t val = (lane < 16) ? sh_wtk[lane] : 0u;
                uint32_t incl = val;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    uint32_t prev = __shfl_up_sync(0xffffffffu, incl, off);
                    if (lane >= off) incl += prev;
                }
                if (lane < 16) sh_wtk[lane] = incl - val;
                if (lane == 15) sh_out_so_far = cur_out + incl;
            }
            __syncthreads();

            uint32_t out_pos = cur_out + sh_wtk[wid] + lane_tk;
            if (take && out_pos < (uint32_t)topk) {
                row_out[out_pos] = (int32_t)t;
            }
        }
    }

    __syncthreads();
    uint32_t final_cnt = sh_out_so_far;
    for (int64_t s = (int64_t)final_cnt + (int64_t)tid; s < (int64_t)topk; s += 512LL) {
        row_out[s] = -1;
    }
}

__global__ void __launch_bounds__(128, 4)
sm70_ml5_mqa_nope_sparse_4h_splitk_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_pool_f16,
    const __half* __restrict__ v_cache_pool_f16,
    const int32_t* __restrict__ sel_idx,
    __half* __restrict__ out_f16,
    float* __restrict__ split_ws,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t pos_start, int32_t max_seq, int32_t max_slots,
    int32_t max_sel, float sm_scale, int32_t skip_le_kv, int32_t split_k
) {
    int32_t sk = (int32_t)blockIdx.x;
    int32_t b = (int32_t)blockIdx.y;
    if (sk >= split_k || b >= B) return;

    int32_t slot = 0;
    int32_t kv_end = 0;
    if (d_slot_ids != nullptr) {
        slot = d_slot_ids[b];
        int32_t pos = d_positions[b];
        if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) return;
        kv_end = pos + 1;
        if (skip_le_kv > 0 && kv_end <= skip_le_kv) return;
    } else {
        int64_t kv64 = (int64_t)pos_start + (int64_t)b + 1LL;
        if (kv64 > (int64_t)max_seq) kv64 = (int64_t)max_seq;
        if (kv64 <= 0) return;
        kv_end = (int32_t)kv64;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* q_row = reinterpret_cast<const uint4*>(q_f16 + (size_t)b * 4u * 256u);
    float qf[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        uint4 qh = __ldg(q_row + (size_t)h * 32u + lane);
        float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qh.x));
        float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qh.y));
        float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&qh.z));
        float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&qh.w));
        qf[h][0] = q0.x;
        qf[h][1] = q0.y;
        qf[h][2] = q1.x;
        qf[h][3] = q1.y;
        qf[h][4] = q2.x;
        qf[h][5] = q2.y;
        qf[h][6] = q3.x;
        qf[h][7] = q3.y;
    }

    float a[4][8];
    float m_cur[4];
    float l_cur[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        m_cur[h] = -FLT_MAX;
        l_cur[h] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[h][j] = 0.0f;
    }

    const int64_t s_begin = ((int64_t)max_sel * (int64_t)sk) / (int64_t)split_k;
    const int64_t s_end   = ((int64_t)max_sel * (int64_t)(sk + 1)) / (int64_t)split_k;
    const int32_t* row_sel = sel_idx + (size_t)b * (size_t)max_sel;
    const size_t slot_tok_off = (size_t)slot * (size_t)max_seq;
    const uint4* k_base = reinterpret_cast<const uint4*>(k_cache_pool_f16 + slot_tok_off * 256u) + lane;
    const uint4* v_base = reinterpret_cast<const uint4*>(v_cache_pool_f16 + slot_tok_off * 256u) + lane;

    for (int64_t s = s_begin + (int64_t)wid; s < s_end; s += 4LL) {
        int32_t t = __ldg(row_sel + s);
        if (t < 0 || t >= kv_end) continue;
        uint4 kv = __ldg(k_base + (size_t)t * 32u);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
        float sc_h[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(qf[h][0], k0.x, fmaf(qf[h][1], k0.y, fmaf(qf[h][2], k1.x, fmaf(qf[h][3], k1.y,
                        fmaf(qf[h][4], k2.x, fmaf(qf[h][5], k2.y, fmaf(qf[h][6], k3.x, qf[h][7] * k3.y)))))));
            sc_h[h] = warp_reduce_sum(dot) * sm_scale;
        }
        uint4 vv = __ldg(v_base + (size_t)t * 32u);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float score = sc_h[h];
            if (!isfinite(score)) continue;
            float new_m = (l_cur[h] == 0.0f) ? score : fmaxf(m_cur[h], score);
            float alpha = (l_cur[h] == 0.0f) ? 0.0f : __expf(m_cur[h] - new_m);
            float p = __expf(score - new_m);
            a[h][0] = fmaf(a[h][0], alpha, p * v0.x);
            a[h][1] = fmaf(a[h][1], alpha, p * v0.y);
            a[h][2] = fmaf(a[h][2], alpha, p * v1.x);
            a[h][3] = fmaf(a[h][3], alpha, p * v1.y);
            a[h][4] = fmaf(a[h][4], alpha, p * v2.x);
            a[h][5] = fmaf(a[h][5], alpha, p * v2.y);
            a[h][6] = fmaf(a[h][6], alpha, p * v3.x);
            a[h][7] = fmaf(a[h][7], alpha, p * v3.y);
            l_cur[h] = fmaf(l_cur[h], alpha, p);
            m_cur[h] = new_m;
        }
    }

    __shared__ float sh_o[4][256];
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    float* ws_o = split_ws;
    float* ws_ml = (split_k > 1 && split_ws) ? (split_ws + (size_t)B * 4u * (size_t)split_k * 256u) : nullptr;

    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh_o[wid][j * 32 + lane] = a[h][j];
        }
        if (lane == 0) {
            sh_m[wid] = m_cur[h];
            sh_l[wid] = l_cur[h];
        }
        __syncthreads();

        if (wid == 0) {
            float mg = -FLT_MAX;
            bool has_m = false;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sh_l[w] > 0.0f && (!has_m || sh_m[w] > mg)) {
                    mg = sh_m[w];
                    has_m = true;
                }
            }
            float lg = 0.0f;
            float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
            float oa4 = 0.0f, oa5 = 0.0f, oa6 = 0.0f, oa7 = 0.0f;
            if (has_m) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float lw = sh_l[w];
                    if (lw > 0.0f) {
                        float sc = expf(sh_m[w] - mg);
                        lg = fmaf(lw, sc, lg);
                        oa0 = fmaf(sh_o[w][0 * 32 + lane], sc, oa0);
                        oa1 = fmaf(sh_o[w][1 * 32 + lane], sc, oa1);
                        oa2 = fmaf(sh_o[w][2 * 32 + lane], sc, oa2);
                        oa3 = fmaf(sh_o[w][3 * 32 + lane], sc, oa3);
                        oa4 = fmaf(sh_o[w][4 * 32 + lane], sc, oa4);
                        oa5 = fmaf(sh_o[w][5 * 32 + lane], sc, oa5);
                        oa6 = fmaf(sh_o[w][6 * 32 + lane], sc, oa6);
                        oa7 = fmaf(sh_o[w][7 * 32 + lane], sc, oa7);
                    }
                }
            }
            if (split_k == 1) {
                float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                __half2 o0 = __floats2half2_rn(oa0 * inv_l, oa1 * inv_l);
                __half2 o1 = __floats2half2_rn(oa2 * inv_l, oa3 * inv_l);
                __half2 o2 = __floats2half2_rn(oa4 * inv_l, oa5 * inv_l);
                __half2 o3 = __floats2half2_rn(oa6 * inv_l, oa7 * inv_l);
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                uint4* out_u4 = reinterpret_cast<uint4*>(out_f16 + ((size_t)b * 4u + (size_t)h) * 256u);
                out_u4[lane] = ov;
            } else {
                size_t slot_sk = ((size_t)b * 4u + (size_t)h) * (size_t)split_k + (size_t)sk;
                float* dst_o = ws_o + slot_sk * 256u + (size_t)lane * 8u;
                reinterpret_cast<float4*>(dst_o)[0] = make_float4(oa0, oa1, oa2, oa3);
                reinterpret_cast<float4*>(dst_o)[1] = make_float4(oa4, oa5, oa6, oa7);
                if (lane == 0) {
                    ws_ml[slot_sk * 2u + 0u] = mg;
                    ws_ml[slot_sk * 2u + 1u] = lg;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void sm70_ml5_mqa_nope_sparse_splitk_reduce_kernel(
    const float* __restrict__ split_ws,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t pos_start, int32_t max_seq, int32_t max_slots,
    int32_t skip_le_kv, int32_t split_k
) {
    int32_t qh = (int32_t)blockIdx.x;
    int32_t b = (int32_t)blockIdx.y;
    int32_t d = (int32_t)threadIdx.x;
    if (qh >= 4 || b >= B || d >= 256) return;

    if (d_slot_ids != nullptr) {
        int32_t slot = d_slot_ids[b];
        int32_t pos = d_positions[b];
        if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) return;
        int32_t kv_end = pos + 1;
        if (skip_le_kv > 0 && kv_end <= skip_le_kv) return;
    } else {
        int64_t kv64 = (int64_t)pos_start + (int64_t)b + 1LL;
        if (kv64 <= 0) return;
    }

    const float* ws_o = split_ws + ((size_t)b * 4u + (size_t)qh) * (size_t)split_k * 256u;
    const float* ws_ml = split_ws + (size_t)B * 4u * (size_t)split_k * 256u
                       + ((size_t)b * 4u + (size_t)qh) * (size_t)split_k * 2u;

    float mg = -FLT_MAX;
    bool has_m = false;
    for (int32_t sk = 0; sk < split_k; ++sk) {
        float ls = ws_ml[(size_t)sk * 2u + 1u];
        if (ls > 0.0f) {
            float ms = ws_ml[(size_t)sk * 2u + 0u];
            if (!has_m || ms > mg) {
                mg = ms;
                has_m = true;
            }
        }
    }
    float lg = 0.0f;
    float acc = 0.0f;
    if (has_m) {
        for (int32_t sk = 0; sk < split_k; ++sk) {
            float ls = ws_ml[(size_t)sk * 2u + 1u];
            if (ls > 0.0f) {
                float sc = expf(ws_ml[(size_t)sk * 2u + 0u] - mg);
                lg = fmaf(ls, sc, lg);
                acc = fmaf(ws_o[(size_t)sk * 256u + (size_t)d], sc, acc);
            }
        }
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    out_f16[((size_t)b * 4u + (size_t)qh) * 256u + (size_t)d] = __float2half(acc * inv_l);
}

__global__ void sm70_ml5_mqa_nope_sparse_batch_fallback_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_pool_f16,
    const __half* __restrict__ v_cache_pool_f16,
    const int32_t* __restrict__ sel_idx,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t max_sel,
    int32_t n_q_heads, float sm_scale, int32_t skip_le_kv
) {
    int32_t qh = (int32_t)blockIdx.x;
    int32_t b = (int32_t)blockIdx.y;
    if (qh >= n_q_heads || b >= B) return;
    int32_t slot = d_slot_ids[b];
    int32_t pos = d_positions[b];
    if (slot < 0 || slot >= max_slots || pos < 0 || pos >= max_seq) return;
    int32_t kv_end = pos + 1;
    if (skip_le_kv > 0 && kv_end <= skip_le_kv) return;
    int d = (int)threadIdx.x;
    int lane = d & 31;
    int wid = d >> 5;
    float qd = __half2float(q_f16[((size_t)b * (size_t)n_q_heads + (size_t)qh) * 256u + d]) * sm_scale;
    const int32_t* row_sel = sel_idx + (size_t)b * (size_t)max_sel;
    const __half* kc = k_cache_pool_f16 + (size_t)slot * (size_t)max_seq * 256u;
    const __half* vc = v_cache_pool_f16 + (size_t)slot * (size_t)max_seq * 256u;
    float acc = 0.0f;
    float m_cur = -FLT_MAX;
    float l_cur = 0.0f;
    __shared__ float sh_dot[8];
    for (int32_t s = 0; s < max_sel; ++s) {
        int32_t t = row_sel[s];
        if (t < 0 || t >= kv_end) continue;
        float kd = __half2float(kc[(size_t)t * 256u + d]);
        float ws = warp_reduce_sum(qd * kd);
        if (lane == 0) sh_dot[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float sum = (lane < 8) ? sh_dot[lane] : 0.0f;
            sum = warp_reduce_sum(sum);
            if (lane == 0) sh_dot[0] = sum;
        }
        __syncthreads();
        float score = sh_dot[0];
        __syncthreads();
        if (!isfinite(score)) continue;
        float new_m = (l_cur == 0.0f) ? score : fmaxf(m_cur, score);
        float alpha = (l_cur == 0.0f) ? 0.0f : expf(m_cur - new_m);
        float p = expf(score - new_m);
        float vd = __half2float(vc[(size_t)t * 256u + d]);
        acc = fmaf(acc, alpha, p * vd);
        l_cur = fmaf(l_cur, alpha, p);
        m_cur = new_m;
    }
    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    out_f16[((size_t)b * (size_t)n_q_heads + (size_t)qh) * 256u + d] = __float2half(acc * inv_l);
}

static inline int32_t ml5_choose_sparse_split_k(
    int32_t B, int32_t max_sel, int32_t n_q_heads, float* split_ws, size_t split_ws_bytes
) {
    if (!split_ws || split_ws_bytes == 0 || (((uintptr_t)split_ws) & 15u) != 0u) return 1;
    if (B <= 0 || max_sel < 128 || n_q_heads != 4) return 1;
    int32_t target = (160 + B - 1) / B;
    int32_t max_by_sel = max_sel / 64;
    size_t bytes_per_sk = (size_t)B * 4u * 258u * sizeof(float);
    size_t max_by_ws = (bytes_per_sk > 0) ? (split_ws_bytes / bytes_per_sk) : 1u;
    int32_t sk = target;
    if (sk > max_by_sel) sk = max_by_sel;
    if ((size_t)sk > max_by_ws) sk = (int32_t)max_by_ws;
    if (sk > 32) sk = 32;
    if (sk < 1) sk = 1;
    return sk;
}

// v1.5.6 Card 3B.3: BM=8 query-tiled DSA Indexer Score for prefill (H_idx=4, D_idx=128).
// Unpacks each FP4+E8M0 key once per 8 query rows -> 8x ik_fp4/ik_sc bandwidth reduction,
// 0-bank-conflict 8.125 KiB SMEM for Q/W, bit-exact 0 ULP parity with ds41_csa2_indexer_score.
__global__ void __launch_bounds__(256, 4)
sm70_ml5_dsa_indexer_score_prefill_tile_kernel(
    const __half* __restrict__ iq,
    const float* __restrict__ iw,
    const uint8_t* __restrict__ ik_fp4,
    const uint8_t* __restrict__ ik_sc,
    float* __restrict__ scores,
    int32_t M, int32_t k_start, int32_t k_count
) {
    const int lane = (int)threadIdx.x;
    const int wid = (int)threadIdx.y;
    const int32_t m_base = (int32_t)blockIdx.y * 8;
    if (m_base >= M) return;
    const int bm_cnt = (M - m_base < 8) ? (int)(M - m_base) : 8;

    __shared__ uint32_t sh_q0[8][4][32];
    __shared__ uint32_t sh_q1[8][4][32];
    __shared__ float sh_w[8][4];

    if (wid < bm_cnt) {
        const __half* q_row = iq + (size_t)(m_base + wid) * 4u * 128u;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            uint2 q4 = __ldg(reinterpret_cast<const uint2*>(q_row + (size_t)h * 128u + (size_t)(lane << 2)));
            sh_q0[wid][h][lane] = q4.x;
            sh_q1[wid][h][lane] = q4.y;
        }
        if (lane < 4) {
            sh_w[wid][lane] = __ldg(iw + (size_t)(m_base + wid) * 4u + (size_t)lane);
        }
    }
    __syncthreads();

    const int64_t k_rel_base = (int64_t)blockIdx.x * 32LL + (int64_t)wid * 4LL;
    for (int ki = 0; ki < 4; ++ki) {
        const int64_t k_rel = k_rel_base + (int64_t)ki;
        if (k_rel >= (int64_t)k_count) break;
        const int64_t k = (int64_t)k_start + k_rel;
        const uint8_t* kfp = ik_fp4 + (size_t)k * 64u;
        const uint8_t* ksc = ik_sc + (size_t)k * 4u;

        uint32_t pk16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kfp) + lane);
        __half2 kh01, kh23;
        ds41_fp4x4_e2m1_to_h2x2_ptx(pk16, kh01, kh23);
        float sc = ds41_e8m0_to_f32(__ldg(ksc + (lane >> 3)));
        float2 kf01 = __half22float2(kh01);
        float2 kf23 = __half22float2(kh23);
        float kv0 = kf01.x * sc, kv1 = kf01.y * sc;
        float kv2 = kf23.x * sc, kv3 = kf23.y * sc;

        for (int bm = 0; bm < bm_cnt; ++bm) {
            float tot = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint32_t u0 = sh_q0[bm][h][lane];
                uint32_t u1 = sh_q1[bm][h][lane];
                float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
                float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
                float dot = fmaf(q01.x, kv0, fmaf(q01.y, kv1, fmaf(q23.x, kv2, q23.y * kv3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                if (lane == 0 && dot > 0.0f) {
                    tot = fmaf(dot, sh_w[bm][h], tot);
                }
            }
            if (lane == 0) {
                scores[(size_t)(m_base + bm) * (size_t)k_count + (size_t)k_rel] = tot;
            }
        }
    }
}

extern "C" {
v100_status_t v100_sm70_ml5_dsa_indexer_score_batch_f16(
    const void* iq_f16, const float* iw_f32,
    const uint8_t* ik_fp4_pool, const uint8_t* ik_sc_pool,
    float* scores_out,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t H_idx, int32_t D_idx,
    int32_t max_seq, int32_t max_slots,
    int32_t k_stride, int32_t skip_le_kv, void* st
) {
    if (B <= 0) return V100_OK;
    if (!iq_f16 || !iw_f32 || !ik_fp4_pool || !ik_sc_pool || !scores_out || !d_slot_ids || !d_positions
        || B > 65535 || H_idx <= 0 || D_idx <= 0 || D_idx > 128 || (D_idx & 31) != 0
        || max_seq <= 0 || max_slots <= 0 || k_stride <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    dim3 block(32, 8);
    dim3 grid(1u + (uint32_t)(k_stride - 1) / 32u, (unsigned int)B);
    sm70_ml5_dsa_indexer_score_batch_kernel<<<grid, block, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)iq_f16, iw_f32, ik_fp4_pool, ik_sc_pool, scores_out,
        d_slot_ids, d_positions, B, H_idx, D_idx, max_seq, max_slots, k_stride, skip_le_kv);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_dsa_topk_causal_f32(
    const float* scores, int32_t* out_sel,
    int32_t M, int32_t k_stride, int32_t pos_start,
    int32_t max_seq, int32_t topk, void* st
) {
    if (M <= 0) return V100_OK;
    if (!scores || !out_sel || M > 65535 || k_stride <= 0 || pos_start < 0 || max_seq <= 0 || topk <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_dsa_topk_causal_kernel<<<(unsigned int)M, 512, 0, static_cast<cudaStream_t>(st)>>>(
        scores, out_sel, nullptr, M, k_stride, pos_start, max_seq, topk, 0);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_dsa_topk_causal_batch_f32(
    const float* scores, int32_t* out_sel,
    const int32_t* d_positions,
    int32_t B, int32_t k_stride, int32_t max_seq,
    int32_t topk, int32_t skip_le_topk, void* st
) {
    if (B <= 0) return V100_OK;
    if (!scores || !out_sel || !d_positions || B > 65535 || k_stride <= 0 || max_seq <= 0 || topk <= 0) {
        return V100_ERR_INVALID_ARG;
    }
    sm70_ml5_dsa_topk_causal_kernel<<<(unsigned int)B, 512, 0, static_cast<cudaStream_t>(st)>>>(
        scores, out_sel, d_positions, B, k_stride, 0, max_seq, topk, skip_le_topk);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_sparse_ws_f16(
    const void* q_f16, const void* k_new_f16, const void* v_new_f16,
    void* k_cache_f16, void* v_cache_f16, const int32_t* sel_idx, void* out_f16,
    int32_t M, int32_t pos_start, int32_t max_seq, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale,
    float* split_ws, size_t split_ws_bytes, void* st
) {
    if (M <= 0) return V100_OK;
    if (!q_f16 || !k_new_f16 || !v_new_f16 || !k_cache_f16 || !v_cache_f16 || !sel_idx || !out_f16
        || pos_start < 0 || max_seq <= 0 || M > 65535 || pos_start > max_seq - M
        || max_sel <= 0 || n_q_heads <= 0 || head_dim != 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int64_t tot = (int64_t)M * (int64_t)head_dim;
    int g_app = ml5_grid_1d_cap(tot, 256);
    sm70_ml5_mqa_kv_append_kernel<<<g_app, 256, 0, cst>>>(
        (const __half*)k_new_f16, (const __half*)v_new_f16,
        (__half*)k_cache_f16, (__half*)v_cache_f16, M, pos_start, max_seq, head_dim);
    if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
    const bool u4_ok = (n_q_heads == 4)
        && (((((uintptr_t)q_f16) | ((uintptr_t)k_cache_f16) | ((uintptr_t)v_cache_f16) | ((uintptr_t)out_f16)) & 15u) == 0u);
    if (u4_ok) {
        int32_t split_k = ml5_choose_sparse_split_k(M, max_sel, n_q_heads, split_ws, split_ws_bytes);
        sm70_ml5_mqa_nope_sparse_4h_splitk_kernel<<<dim3((unsigned int)split_k, (unsigned int)M), 128, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
            sel_idx, (__half*)out_f16, (split_k > 1) ? split_ws : nullptr,
            nullptr, nullptr, M, pos_start, max_seq, 1, max_sel, sm_scale, 0, split_k);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        if (split_k > 1) {
            sm70_ml5_mqa_nope_sparse_splitk_reduce_kernel<<<dim3(4u, (unsigned int)M), 256, 0, cst>>>(
                split_ws, (__half*)out_f16, nullptr, nullptr, M, pos_start, max_seq, 1, 0, split_k);
            if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        }
        return V100_OK;
    }
    dim3 g_attn((unsigned int)n_q_heads, (unsigned int)M);
    sm70_ml5_mqa_nope_sparse_256_kernel<<<g_attn, 256, 0, cst>>>(
        (const __half*)q_f16, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
        sel_idx, (__half*)out_f16, M, pos_start, max_seq, max_sel, n_q_heads, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_mqa_nope_sparse_batch_f16(
    const void* q_f16, const void* k_cache_pool_f16, const void* v_cache_pool_f16,
    const int32_t* sel_idx, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t B, int32_t max_seq, int32_t max_slots, int32_t max_sel,
    int32_t n_q_heads, int32_t head_dim, float sm_scale, int32_t skip_le_kv,
    float* split_ws, size_t split_ws_bytes, void* st
) {
    if (B <= 0) return V100_OK;
    if (!q_f16 || !k_cache_pool_f16 || !v_cache_pool_f16 || !sel_idx || !out_f16
        || !d_slot_ids || !d_positions || B > 65535 || max_seq <= 0 || max_slots <= 0
        || max_sel <= 0 || n_q_heads <= 0 || head_dim != 256 || !isfinite(sm_scale)) {
        return V100_ERR_INVALID_ARG;
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const bool u4_ok = (n_q_heads == 4)
        && (((((uintptr_t)q_f16) | ((uintptr_t)k_cache_pool_f16) | ((uintptr_t)v_cache_pool_f16) | ((uintptr_t)out_f16)) & 15u) == 0u);
    if (u4_ok) {
        int32_t split_k = ml5_choose_sparse_split_k(B, max_sel, n_q_heads, split_ws, split_ws_bytes);
        sm70_ml5_mqa_nope_sparse_4h_splitk_kernel<<<dim3((unsigned int)split_k, (unsigned int)B), 128, 0, cst>>>(
            (const __half*)q_f16, (const __half*)k_cache_pool_f16, (const __half*)v_cache_pool_f16,
            sel_idx, (__half*)out_f16, (split_k > 1) ? split_ws : nullptr,
            d_slot_ids, d_positions, B, 0, max_seq, max_slots, max_sel, sm_scale, skip_le_kv, split_k);
        if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        if (split_k > 1) {
            sm70_ml5_mqa_nope_sparse_splitk_reduce_kernel<<<dim3(4u, (unsigned int)B), 256, 0, cst>>>(
                split_ws, (__half*)out_f16, d_slot_ids, d_positions, B, 0, max_seq, max_slots, skip_le_kv, split_k);
            if (cudaGetLastError() != cudaSuccess) return V100_ERR_CUDA;
        }
        return V100_OK;
    }
    dim3 g_attn((unsigned int)n_q_heads, (unsigned int)B);
    sm70_ml5_mqa_nope_sparse_batch_fallback_kernel<<<g_attn, 256, 0, cst>>>(
        (const __half*)q_f16, (const __half*)k_cache_pool_f16, (const __half*)v_cache_pool_f16,
        sel_idx, (__half*)out_f16, d_slot_ids, d_positions,
        B, max_seq, max_slots, max_sel, n_q_heads, sm_scale, skip_le_kv);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ml5_dsa_indexer_score_prefill_tile_f16(
    const void* iq_f16, const float* iw_f32,
    const uint8_t* ik_fp4, const uint8_t* ik_sc,
    float* scores_out,
    int32_t M, int32_t H_idx, int32_t D_idx, int32_t k_start, int32_t k_count, void* st
) {
    if (M <= 0 || k_count <= 0) return V100_OK;
    if (!iq_f16 || !iw_f32 || !ik_fp4 || !ik_sc || !scores_out
        || H_idx <= 0 || D_idx <= 0 || D_idx > 128 || (D_idx & 31) != 0 || k_start < 0) {
        return V100_ERR_INVALID_ARG;
    }
    const bool fast_ok = (M >= 2) && (H_idx == 4) && (D_idx == 128)
        && (M <= 65535 * 8)
        && ((((uintptr_t)iq_f16) & 7u) == 0u)
        && ((((uintptr_t)ik_fp4) & 1u) == 0u);
    if (!fast_ok) {
        for (int32_t m0 = 0; m0 < M; m0 += 65535) {
            int32_t sub_m = (M - m0 < 65535) ? (M - m0) : 65535;
            const __half* iq_sub = static_cast<const __half*>(iq_f16) + (size_t)m0 * (size_t)H_idx * (size_t)D_idx;
            const float* iw_sub = iw_f32 + (size_t)m0 * (size_t)H_idx;
            float* sc_sub = scores_out + (size_t)m0 * (size_t)k_count;
            v100_status_t st_rc = v100_sm70_ds41_csa2_indexer_score_f16(
                iq_sub, iw_sub, ik_fp4, ik_sc, sc_sub, sub_m, H_idx, D_idx, k_start, k_count, st);
            if (st_rc != V100_OK) return st_rc;
        }
        return V100_OK;
    }
    dim3 b(32, 8);
    dim3 g(1u + (uint32_t)(k_count - 1) / 32u, 1u + (uint32_t)(M - 1) / 8u);
    sm70_ml5_dsa_indexer_score_prefill_tile_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)iq_f16, iw_f32, ik_fp4, ik_sc, scores_out, M, k_start, k_count);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
} // extern "C"
