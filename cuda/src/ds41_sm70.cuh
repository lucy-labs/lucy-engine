#include <mutex>
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

/* ==========================================================================
   23. LUCY DEEPSEEK-V4.1-FLASH-1214 (DS41, 748B-A16B, 40L CED) SM70 KERNELS
   Exact mathematical parity with DeepSeek-V4.1 reference (ref.py):
     - [GAP-01] Warp-parallel 384-Expert Top-K Router (sqrtsoftplus + bias + 1.5x)
     - [GAP-03] CSA2 Sparse Indexer Score + Tied-KV Sparse Attn (attn_sink + Inv-RoPE)
     - [GAP-04] FP4 KV Cache Pack/Dequant (E2M1 + 16ch E4M3FN / 32ch UE8M0)
     - [GAP-05] Single-Pass mHC (RMS-proj -> pre/2*post/Sinkhorn20 -> comb^T combine)
     - [GAP-08] Engram Host-RAM Gather F8_E4M3+UE8M0 Dequant & Signed-Sqrt Gate Add
     - [GAP-10] FP8 E4M3 + UE8M0 32x32/128x128 Block-Scale GEMV & Dequant-F16
     - Clamped SwiGLU (gate <= lim, |up| <= lim) & legacy Q3_G32 compatibility
   ========================================================================== */

// V100 sm_70 PTX FP4 E2M1 -> FP32 (zero local-memory LUT, bit-exact for all 16 codes)
__device__ __forceinline__ float ds41_fp4_e2m1_dequant(uint8_t code) {
    uint32_t c = (uint32_t)code;
    uint32_t s, m, u;
    asm("bfe.u32 %0, %1, 3, 1;" : "=r"(s) : "r"(c));
    asm("bfe.u32 %0, %1, 0, 3;" : "=r"(m) : "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u) : "r"(s << 15), "r"(m << 9), "r"(0x0E00u));
    uint16_t h16 = (uint16_t)u;
    return __half2float(*reinterpret_cast<const __half*>(&h16)) * 16384.0f;
}

// V100 sm_70 PTX: decode 2x FP4 E2M1 (1 packed byte = [hi|lo]) -> __half2 (exact, 0 LUT)
__device__ __forceinline__ __half2 ds41_fp4_byte_to_h2_ptx(uint32_t pk_byte) {
    uint32_t pk_sh4 = pk_byte << 4;
    uint32_t t, s_bits, u;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(t) : "r"(pk_byte), "r"(pk_sh4));
    s_bits = t & 0x80008000u;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u) : "r"(s_bits), "r"(t >> 3), "r"(0x0E000E00u));
    const uint32_t c16384_u = 0x74007400u; // __half2(16384.0h, 16384.0h) = 2^14
    return __hmul2(*reinterpret_cast<const __half2*>(&u), *reinterpret_cast<const __half2*>(&c16384_u));
}

// V100 sm_70 PTX: decode 4x FP4 E2M1 (uint16_t) -> 2x __half2 using prmt.b32 + lop3.b32 + hmul2
__device__ __forceinline__ void ds41_fp4x4_e2m1_to_h2x2_ptx(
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

__device__ __forceinline__ uint8_t ds41_fp4_e2m1_quant(float x) {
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

// V100 sm_70 PTX FP8 E4M3 -> FP32 (zero ldexpf, bit-exact for all 256 byte codes incl. 0x7F/0xFF->0)
__device__ __forceinline__ float ds41_fp8_e4m3_to_f32(uint8_t v) {
    if ((v & 0x7Fu) == 0x7Fu) return 0.0f;
    uint32_t w = (uint32_t)v << 8;
    uint32_t s = w & 0x8000u;
    uint32_t u;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u) : "r"(s), "r"(w >> 1), "r"(0x3F80u));
    uint16_t h16 = (uint16_t)u;
    return __half2float(*reinterpret_cast<const __half*>(&h16)) * 256.0f;
}

// V100 sm_70 PTX: unpack 4x FP8 E4M3 (uint32_t) -> 2x biased __half2 (exact value * 2^-8)
__device__ __forceinline__ void ds41_fp8x4_e4m3_to_biased_h2x2_ptx(
    uint32_t w4, __half2& u01_h2, __half2& u23_h2
) {
    uint32_t p01, p23, u01, u23;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(p01) : "r"(w4));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(p23) : "r"(w4));
    uint32_t s01 = p01 & 0x80008000u;
    uint32_t s23 = p23 & 0x80008000u;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u01) : "r"(s01), "r"(p01 >> 1), "r"(0x3F803F80u));
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(u23) : "r"(s23), "r"(p23 >> 1), "r"(0x3F803F80u));
    u01_h2 = *reinterpret_cast<const __half2*>(&u01);
    u23_h2 = *reinterpret_cast<const __half2*>(&u23);
}

__device__ __forceinline__ uint8_t ds41_f32_to_fp8_e4m3(float x) {
    if (!(x == x)) return 0x7Fu;
    uint8_t sign = (x < 0.0f) ? 0x80u : 0u;
    float a = fabsf(x);
    if (a >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (a < ldexpf(1.0f, -9) * 0.5f) return sign;
    if (a < ldexpf(1.0f, -6)) {
        int mn = (int)rintf(a * 512.0f);
        if (mn >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (mn & 7));
    }
    int e;
    float m = frexpf(a, &e);
    int exp_unbiased = e - 1;
    float frac = (m * 2.0f - 1.0f) * 8.0f;
    int mn = (int)rintf(frac);
    if (mn >= 8) {
        mn = 0;
        exp_unbiased += 1;
    }
    int ex = exp_unbiased + 7;
    if (ex <= 0) return sign;
    if (ex >= 15) {
        if (ex > 15 || mn >= 7) return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((ex & 0xF) << 3) | (mn & 0x7));
}

// Branchless IEEE FP32 bit-shift UE8M0 decode (zero ldexpf, bit-exact for all 0..255)
__device__ __forceinline__ float ds41_e8m0_to_f32(uint8_t e) {
    uint32_t u = (e == 255u) ? 0u : ((e == 0u) ? 0x00400000u : ((uint32_t)e << 23));
    return __uint_as_float(u);
}

__device__ __forceinline__ uint8_t ds41_f32_to_e8m0_ceil(float v) {
    if (v <= 0.0f) return 0u;
    int e;
    float m = frexpf(v, &e);
    int ce = (m > 0.5f) ? e : (e - 1);
    int biased = ce + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

/* --------------------------------------------------------------------------
   [GAP-05] Single-Pass mHC (ref.py:147-169)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_mhc_compute_coeff_kernel(
    const __half* __restrict__ hyper_in,
    const float* __restrict__ fn_24,
    const float* __restrict__ scale_3,
    const float* __restrict__ base_24,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int32_t M, int32_t H, int32_t sinkhorn_iters, float rms_eps, float hc_eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int D4 = 4 * H;
    const __half* row = hyper_in + (size_t)m * D4;

    __shared__ float s_wred[8];
    __shared__ float s_rstd;
    __shared__ float s_mix[24];

    float sum_sq = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float v = __half2float(row[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) s_wred[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wred[w];
        s_rstd = rsqrtf(tot / (float)D4 + rms_eps);
    }
    __syncthreads();
    float rstd = s_rstd;

    for (int j = wid; j < 24; j += 8) {
        const float* fj = fn_24 + (size_t)j * D4;
        float acc = 0.0f;
        for (int i = lane; i < D4; i += 32) {
            acc = fmaf(__half2float(row[i]), fj[i], acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) s_mix[j] = acc * rstd;
    }
    __syncthreads();

    if (tid < 32) {
        // W16-3: 16-lane warp-shuffle 4x4 Sinkhorn-Knopp (0B local P[4][4], full warp mask)
        float sc0 = scale_3[0], sc1 = scale_3[1], sc2 = scale_3[2];
        if (tid < 4) {
            float v0 = s_mix[tid] * sc0 + base_24[tid];
            pre_out[(size_t)m * 4 + tid] = (1.0f / (1.0f + __expf(-v0))) + hc_eps;
        } else if (tid < 8) {
            int s = tid - 4;
            float v1 = s_mix[4 + s] * sc1 + base_24[4 + s];
            post_out[(size_t)m * 4 + s] = 2.0f / (1.0f + __expf(-v1));
        }
        float val = (tid < 16) ? (s_mix[8 + tid] * sc2 + base_24[8 + tid]) : 0.0f;
        float mx = val;
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        float p = __expf(val - mx);
        float rs = p;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        p = p * (1.0f / rs) + hc_eps;
        float cs = p;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        p *= (1.0f / (cs + hc_eps));
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = p;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            p *= (1.0f / (rsum + hc_eps));
            float csum = p;
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
            p *= (1.0f / (csum + hc_eps));
        }
        if (tid < 16) {
            comb_out[(size_t)m * 16 + tid] = p;
        }
    }
}

__global__ void sm70_ds41_mhc_pre_mix_kernel(
    const __half* __restrict__ hyper_in,
    const float* __restrict__ pre_w,
    __half* __restrict__ branch_in,
    int32_t M, int32_t H
) {
    int m = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= H) return;
    size_t base = (size_t)m * 4 * H + col;
    const float* pw = pre_w + (size_t)m * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        acc = fmaf(pw[s], __half2float(hyper_in[base + (size_t)s * H]), acc);
    }
    branch_in[(size_t)m * H + col] = __float2half(acc);
}

__global__ void sm70_ds41_mhc_post_combine_kernel(
    const __half* __restrict__ res_in,
    const __half* __restrict__ branch_y,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_4x4,
    __half* __restrict__ hyper_out,
    int32_t M, int32_t H
) {
    int m = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= H) return;
    size_t base = (size_t)m * 4 * H + col;
    float x[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) x[r] = __half2float(res_in[base + (size_t)r * H]);
    float y = __half2float(branch_y[(size_t)m * H + col]);
    const float* pw = post_w + (size_t)m * 4;
    const float* C = comb_4x4 + (size_t)m * 16;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = pw[s] * y
                + C[0 * 4 + s] * x[0]
                + C[1 * 4 + s] * x[1]
                + C[2 * 4 + s] * x[2]
                + C[3 * 4 + s] * x[3];
        hyper_out[base + (size_t)s * H] = __float2half(v);
    }
}

__global__ void sm70_ds41_mhc_sinkhorn_mix_kernel(
    const __half* __restrict__ hyper_in,
    const float* __restrict__ h_raw_4x4,
    const float* __restrict__ pre_w_4,
    __half* __restrict__ hyper_mixed,
    __half* __restrict__ branch_in,
    int32_t M, int32_t H, int32_t sinkhorn_iters, float eps
) {
    int32_t m = blockIdx.y;
    int32_t tid = threadIdx.x;
    int32_t col = blockIdx.x * blockDim.x + tid;
    if (m >= M) return;
    __shared__ float P[4][4];
    __shared__ float PW[4];
    if (tid < 32) {
        const float* hr = h_raw_4x4 + (size_t)m * 16;
        float val = (tid < 16) ? hr[tid] : 0.0f;
        float mx = val;
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        float p = __expf(val - mx);
        float rs = p;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        p = p * (1.0f / rs) + eps;
        float cs = p;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        p *= (1.0f / (cs + eps));
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = p;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            p *= (1.0f / (rsum + eps));
            float csum = p;
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
            p *= (1.0f / (csum + eps));
        }
        if (tid < 16) {
            P[tid >> 2][tid & 3] = p;
        }
        if (tid < 4) {
            const float* pw = pre_w_4 + (size_t)m * 4;
            PW[tid] = (1.0f / (1.0f + __expf(-pw[tid]))) + eps;
        }
    }
    __syncthreads();
    if (col >= H) return;
    float x[4];
    size_t base = (size_t)m * 4 * H + col;
    #pragma unroll
    for (int s = 0; s < 4; ++s) x[s] = __half2float(hyper_in[base + (size_t)s * H]);
    float b_acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float y = P[0][s] * x[0] + P[1][s] * x[1] + P[2][s] * x[2] + P[3][s] * x[3];
        hyper_mixed[base + (size_t)s * H] = __float2half(y);
        b_acc = fmaf(PW[s], x[s], b_acc);
    }
    branch_in[(size_t)m * H + col] = __float2half(b_acc);
}

/* --------------------------------------------------------------------------
   [GAP-01] Warp-parallel DeepSeek-V4.1 Top-K Router (sqrtsoftplus + bias)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_router_topk_kernel(
    const __half* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t M, int32_t num_experts, int32_t top_k, float route_scale
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x;
    __shared__ float s_scores[512];
    __shared__ float s_sel[512];
    __shared__ int32_t s_ids[16];
    __shared__ float s_ws[16];

    const __half* row = logits + (size_t)m * num_experts;
    for (int i = lane; i < num_experts; i += 32) {
        float v = __half2float(row[i]);
        float sp = (v > 20.0f) ? v : log1pf(__expf(v));
        float s = sqrtf(fmaxf(sp, 0.0f));
        s_scores[i] = s;
        s_sel[i] = bias ? (s + bias[i]) : s;
    }
    __syncwarp();

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_i = -1;
        for (int i = lane; i < num_experts; i += 32) {
            float sv = s_sel[i];
            if (sv > best_v || (sv == best_v && (best_i < 0 || i < best_i))) {
                best_v = sv;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            int bi = (best_i >= 0) ? best_i : 0;
            s_ids[k] = bi;
            s_ws[k] = s_scores[bi];
            wsum += s_scores[bi];
            s_sel[bi] = -1e30f;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float inv = route_scale / fmaxf(wsum, 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k] = s_ids[k];
            topk_w[(size_t)m * top_k + k] = s_ws[k] * inv;
        }
    }
}

/* --------------------------------------------------------------------------
   Clamped SwiGLU (ref.py:318-320)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_swiglu_clamp_kernel(
    const __half* __restrict__ gate, const __half* __restrict__ up,
    __half* __restrict__ out, int32_t n, float clamp_lim
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    if (clamp_lim > 0.0f) {
        g = fminf(g, clamp_lim);
        u = fmaxf(fminf(u, clamp_lim), -clamp_lim);
    }
    out[i] = __float2half((g / (1.0f + __expf(-g))) * u);
}

/* --------------------------------------------------------------------------
   [GAP-03] Adjacent-pair Tail RoPE (Forward / Inverse, ref.py:102-109)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_rope_tail_kernel(
    __half* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    int32_t M, int32_t n_heads, int32_t head_dim, int32_t rope_dim, int32_t inverse
) {
    int half_r = rope_dim >> 1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * n_heads * half_r;
    if (idx >= total) return;
    int p = (int)(idx % half_r);
    int64_t mh = idx / half_r;
    int h = (int)(mh % n_heads);
    int m = (int)(mh / n_heads);
    int pos = pos_ids[m];
    float c = cos_tab[(size_t)pos * half_r + p];
    float s = sin_tab[(size_t)pos * half_r + p];
    if (inverse) s = -s;
    size_t base = ((size_t)m * n_heads + h) * head_dim + (head_dim - rope_dim) + (size_t)p * 2;
    float x0 = __half2float(x[base]);
    float x1 = __half2float(x[base + 1]);
    x[base]     = __float2half(x0 * c - x1 * s);
    x[base + 1] = __float2half(x0 * s + x1 * c);
}

/* --------------------------------------------------------------------------
   [GAP-04] FP4 KV Cache Quant & Pack (E4M3 per 16ch / UE8M0 per 32ch)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_fp4_kv_pack_e4m3_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale,
    int32_t M, int32_t D
) {
    int n_blk = D >> 4;
    int64_t bid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * n_blk;
    if (bid >= total) return;
    int b = (int)(bid % n_blk);
    int m = (int)(bid / n_blk);
    const __half* src = x + (size_t)m * D + (size_t)(b << 4);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __half2float(src[i]);
        vals[i] = v;
        float a = fabsf(v);
        if (a > amax) amax = a;
    }
    float amax_c = fmaxf(amax, 6.0f * ldexpf(1.0f, -9));
    uint8_t sc_u8 = ds41_f32_to_fp8_e4m3(amax_c / 6.0f);
    float sc = ds41_fp8_e4m3_to_f32(sc_u8);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_scale[(size_t)m * n_blk + b] = sc_u8;
    uint8_t* dst = out_fp4 + (size_t)m * (D >> 1) + (size_t)(b << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t q0 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i] * inv, 6.0f), -6.0f));
        uint8_t q1 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i + 1] * inv, 6.0f), -6.0f));
        dst[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

__global__ void sm70_ds41_fp4_pack_e8m0_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale,
    int32_t M, int32_t D
) {
    int n_blk = D >> 5;
    int64_t bid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * n_blk;
    if (bid >= total) return;
    int b = (int)(bid % n_blk);
    int m = (int)(bid / n_blk);
    const __half* src = x + (size_t)m * D + (size_t)(b << 5);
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
    uint8_t sc_u8 = ds41_f32_to_e8m0_ceil(amax_c / 6.0f);
    float sc = ds41_e8m0_to_f32(sc_u8);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_scale[(size_t)m * n_blk + b] = sc_u8;
    uint8_t* dst = out_fp4 + (size_t)m * (D >> 1) + (size_t)(b << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t q0 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i] * inv, 6.0f), -6.0f));
        uint8_t q1 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i + 1] * inv, 6.0f), -6.0f));
        dst[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

__global__ void sm70_ds41_fp4_pack_e8m0_dynpos_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ out_fp4_base,
    uint8_t* __restrict__ out_scale_base,
    const int32_t* __restrict__ d_pos,
    int32_t M, int32_t D, int32_t max_seq
) {
    int n_blk = D >> 5;
    int64_t bid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * n_blk;
    if (bid >= total) return;
    int b = (int)(bid % n_blk);
    int m = (int)(bid / n_blk);
    int64_t pos = (int64_t)(*d_pos) + (int64_t)m;
    if (pos < 0 || pos >= (int64_t)max_seq) return;
    const __half* src = x + (size_t)m * D + (size_t)(b << 5);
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
    uint8_t sc_u8 = ds41_f32_to_e8m0_ceil(amax_c / 6.0f);
    float sc = ds41_e8m0_to_f32(sc_u8);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_scale_base[(size_t)pos * n_blk + b] = sc_u8;
    uint8_t* dst = out_fp4_base + (size_t)pos * (D >> 1) + (size_t)(b << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t q0 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i] * inv, 6.0f), -6.0f));
        uint8_t q1 = ds41_fp4_e2m1_quant(fmaxf(fminf(vals[2 * i + 1] * inv, 6.0f), -6.0f));
        dst[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

/* --------------------------------------------------------------------------
   [GAP-03] CSA2 Indexer Score (512K chunk-capable)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_csa2_indexer_score_kernel(
    const __half* __restrict__ iq,
    const float* __restrict__ iw,
    const uint8_t* __restrict__ ik_fp4,
    const uint8_t* __restrict__ ik_sc,
    float* __restrict__ scores,
    int32_t M, int32_t H_idx, int32_t D_idx, int32_t k_start, int32_t k_count
) {
    int m = blockIdx.y;
    int k_rel = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M || k_rel >= k_count) return;
    int64_t k = (int64_t)k_start + (int64_t)k_rel;
    int lane = threadIdx.x;
    int n_blk = D_idx >> 5;
    int half_d = D_idx >> 1;

    const uint8_t* kfp = ik_fp4 + (size_t)k * (size_t)half_d;
    const uint8_t* ksc = ik_sc + (size_t)k * (size_t)n_blk;
    const __half* q_m = iq + (size_t)m * H_idx * D_idx;
    const float* w_m = iw + (size_t)m * H_idx;
    float tot = 0.0f;
    if (D_idx == 128 && (((uintptr_t)kfp & 1) == 0) && (((uintptr_t)q_m & 7) == 0)) {
        uint32_t pk16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kfp) + lane);
        __half2 kh01, kh23;
        ds41_fp4x4_e2m1_to_h2x2_ptx(pk16, kh01, kh23);
        float sc = ds41_e8m0_to_f32(__ldg(ksc + (lane >> 3)));
        float2 kf01 = __half22float2(kh01);
        float2 kf23 = __half22float2(kh23);
        float kv0 = kf01.x * sc, kv1 = kf01.y * sc;
        float kv2 = kf23.x * sc, kv3 = kf23.y * sc;
        int d_off = lane << 2;
        for (int h = 0; h < H_idx; ++h) {
            uint2 q4 = __ldg(reinterpret_cast<const uint2*>(q_m + (size_t)h * 128 + d_off));
            float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&q4.x));
            float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&q4.y));
            float dot = fmaf(q01.x, kv0, fmaf(q01.y, kv1, fmaf(q23.x, kv2, q23.y * kv3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0 && dot > 0.0f) {
                tot = fmaf(dot, w_m[h], tot);
            }
        }
    } else {
        float kv[4];
        int elems_per_lane = D_idx >> 5;
        for (int e = 0; e < elems_per_lane; ++e) {
            int d = e * 32 + lane;
            uint8_t pk = kfp[d >> 1];
            uint8_t nib = (d & 1) ? (pk >> 4) : (pk & 0xFu);
            kv[e] = ds41_fp4_e2m1_dequant(nib) * ds41_e8m0_to_f32(ksc[d >> 5]);
        }
        for (int h = 0; h < H_idx; ++h) {
            const __half* qh = q_m + (size_t)h * D_idx;
            float dot = 0.0f;
            for (int e = 0; e < elems_per_lane; ++e) {
                int d = e * 32 + lane;
                dot = fmaf(__half2float(qh[d]), kv[e], dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0 && dot > 0.0f) {
                tot = fmaf(dot, w_m[h], tot);
            }
        }
    }
    if (lane == 0) {
        scores[(size_t)m * k_count + k_rel] = tot;
    }
}

/* --------------------------------------------------------------------------
   [GAP-03 & GAP-04] CSA2 Tied-KV Sparse Attention (FP4 Compressed + Window)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_csa2_sparse_attn_fp4kv_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_sc,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ attn_sink,
    const float* __restrict__ inv_cos,
    const float* __restrict__ inv_sin,
    const int32_t* __restrict__ pos_ids,
    __half* __restrict__ out,
    int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t win_start, int32_t win_len,
    int32_t rope_dim, float sm_scale
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= n_heads || m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = tid << 1;
    int d1 = d0 + 1;
    const __half* qrow = q + ((size_t)m * n_heads + h) * D;
    float q0 = 0.0f, q1 = 0.0f;
    if (d1 < D && (((uintptr_t)qrow & 3) == 0)) {
        float2 qf = __half22float2(reinterpret_cast<const __half2*>(qrow)[tid]);
        q0 = qf.x; q1 = qf.y;
    } else {
        if (d0 < D) q0 = __half2float(qrow[d0]);
        if (d1 < D) q1 = __half2float(qrow[d1]);
    }

    float sink_v = attn_sink ? attn_sink[h] : -1e30f;
    float m_val = fmaxf(sink_v, -1e30f);
    float l_val = attn_sink ? __expf(sink_v - m_val) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    __shared__ float s_wred[8];
    __shared__ float s_dot;
    __shared__ float s_tail[128];

    auto step_kv = [&](float v0, float v1) {
        float p = q0 * v0 + q1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffff, p, off);
        if (lane == 0) s_wred[wid] = p;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += s_wred[w];
            s_dot = s * sm_scale;
        }
        __syncthreads();
        float sc_logit = s_dot;
        float m_new = fmaxf(m_val, sc_logit);
        float alpha = __expf(m_val - m_new);
        float beta  = __expf(sc_logit - m_new);
        acc0 = fmaf(acc0, alpha, beta * v0);
        acc1 = fmaf(acc1, alpha, beta * v1);
        l_val = fmaf(l_val, alpha, beta);
        m_val = m_new;
    };

    if (comp_fp4 && comp_sc && sel_idx && max_sel > 0) {
        const int32_t* srow = sel_idx + (size_t)m * max_sel;
        int half_d = D >> 1;
        int n_sc = D >> 4;
        for (int j = 0; j < max_sel; ++j) {
            int cid = srow[j];
            if (cid < 0) continue;
            const uint8_t* cfp = comp_fp4 + (size_t)cid * half_d;
            const uint8_t* csc = comp_sc + (size_t)cid * n_sc;
            float v0 = 0.0f, v1 = 0.0f;
            if (d1 < D) {
                __half2 vh = ds41_fp4_byte_to_h2_ptx((uint32_t)__ldg(cfp + tid));
                float sc = ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
                float2 vf = __half22float2(vh);
                v0 = vf.x * sc;
                v1 = vf.y * sc;
            } else if (d0 < D) {
                uint8_t pk = __ldg(cfp + tid);
                v0 = ds41_fp4_e2m1_dequant(pk & 0xFu) * ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
            }
            step_kv(v0, v1);
        }
    }

    if (win_kv && win_len > 0) {
        for (int j = 0; j < win_len; ++j) {
            const __half* kvrow = win_kv + (size_t)(win_start + j) * D;
            float v0 = (d0 < D) ? __half2float(kvrow[d0]) : 0.0f;
            float v1 = (d1 < D) ? __half2float(kvrow[d1]) : 0.0f;
            step_kv(v0, v1);
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float o0 = acc0 * inv_l;
    float o1 = acc1 * inv_l;

    if (inv_cos && inv_sin && pos_ids && rope_dim > 0 && rope_dim <= 128 && rope_dim <= D) {
        int tail0 = D - rope_dim;
        if (d0 >= tail0 && d0 < D) s_tail[d0 - tail0] = o0;
        if (d1 >= tail0 && d1 < D) s_tail[d1 - tail0] = o1;
        __syncthreads();
        int half_r = rope_dim >> 1;
        int pos = pos_ids[m];
        if (tid < half_r) {
            float c = inv_cos[(size_t)pos * half_r + tid];
            float s = inv_sin[(size_t)pos * half_r + tid];
            float x0 = s_tail[tid * 2];
            float x1 = s_tail[tid * 2 + 1];
            s_tail[tid * 2]     = x0 * c + x1 * s;
            s_tail[tid * 2 + 1] = -x0 * s + x1 * c;
        }
        __syncthreads();
        if (d0 >= tail0 && d0 < D) o0 = s_tail[d0 - tail0];
        if (d1 >= tail0 && d1 < D) o1 = s_tail[d1 - tail0];
    }

    __half* orow = out + ((size_t)m * n_heads + h) * D;
    if (d0 < D) orow[d0] = __float2half(o0);
    if (d1 < D) orow[d1] = __float2half(o1);
}

/* --------------------------------------------------------------------------
   [GAP-10] FP8 E4M3 + UE8M0 Block-Scale (32x32 or 128x128) Dequant & GEMV
   -------------------------------------------------------------------------- */
// V100 sm_70 PTX 4-way vectorized FP8 E4M3 + UE8M0 Dequant (prmt.b32 + lop3.b32, 0 ldexpf)
__global__ void sm70_ds41_fp8_e8m0_dequant_f16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ out_f16,
    int32_t N, int32_t K, int32_t blk_n, int32_t blk_k
) {
    if ((K & 3) == 0 && (blk_k & 3) == 0 && (((uintptr_t)w_fp8 & 3) == 0) && (((uintptr_t)out_f16 & 7) == 0)) {
        int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t total4 = ((int64_t)N * K) >> 2;
        if (idx4 >= total4) return;
        int k4 = K >> 2;
        int n = (int)(idx4 / k4);
        int k = (int)((idx4 - (int64_t)n * k4) << 2);
        int sk = (K + blk_k - 1) / blk_k;
        float sc256 = ds41_e8m0_to_f32(__ldg(sc_u8 + (size_t)(n / blk_n) * sk + (k / blk_k))) * 256.0f;
        uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(w_fp8) + idx4);
        __half2 u01, u23;
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(w4, u01, u23);
        float2 f01 = __half22float2(u01);
        float2 f23 = __half22float2(u23);
        __half2 o01 = __floats2half2_rn(f01.x * sc256, f01.y * sc256);
        __half2 o23 = __floats2half2_rn(f23.x * sc256, f23.y * sc256);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&o01);
        packed.y = *reinterpret_cast<const uint32_t*>(&o23);
        reinterpret_cast<uint2*>(out_f16)[idx4] = packed;
        return;
    }
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int k = (int)(idx % K);
    int n = (int)(idx / K);
    int sk = (K + blk_k - 1) / blk_k;
    float sc = ds41_e8m0_to_f32(sc_u8[(size_t)(n / blk_n) * sk + (k / blk_k)]);
    out_f16[idx] = __float2half(ds41_fp8_e4m3_to_f32(w_fp8[idx]) * sc);
}

// V100 sm_70 PTX 4-way vectorized + M_TILE=4 batched FP8 E4M3+UE8M0 GEMV (prmt.b32 + lop3.b32)
__global__ void sm70_ds41_fp8_e8m0_gemv_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K, int32_t blk_n, int32_t blk_k
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * 4;
    if (row >= N || m0 >= M) return;
    int mt = (M - m0 < 4) ? (M - m0) : 4;
    int lane = threadIdx.x;
    int sk = (K + blk_k - 1) / blk_k;
    const uint8_t* wrow = w_fp8 + (size_t)row * K;
    const uint8_t* srow = sc_u8 + (size_t)(row / blk_n) * sk;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 3) == 0 && (blk_k & 3) == 0 && (((uintptr_t)w_fp8 & 3) == 0) && (((uintptr_t)x & 7) == 0)) {
        const __half* xp0 = x + (size_t)m0 * K;
        const __half* xp1 = (mt > 1) ? (xp0 + K) : xp0;
        const __half* xp2 = (mt > 2) ? (xp0 + 2 * K) : xp0;
        const __half* xp3 = (mt > 3) ? (xp0 + 3 * K) : xp0;
        for (int k = lane << 2; k < K; k += 128) {
            uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
            __half2 u01, u23;
            ds41_fp8x4_e4m3_to_biased_h2x2_ptx(w4, u01, u23);
            float sc256 = ds41_e8m0_to_f32(__ldg(srow + (k / blk_k))) * 256.0f;
            float2 wf01 = __half22float2(u01);
            float2 wf23 = __half22float2(u23);
            float w0 = wf01.x * sc256, w1 = wf01.y * sc256;
            float w2 = wf23.x * sc256, w3 = wf23.y * sc256;
            auto dot4 = [&](const __half* xp, int ti) {
                uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp + k));
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                acc[ti] = fmaf(w0, x01.x, fmaf(w1, x01.y, fmaf(w2, x23.x, fmaf(w3, x23.y, acc[ti]))));
            };
            dot4(xp0, 0);
            if (mt > 1) dot4(xp1, 1);
            if (mt > 2) dot4(xp2, 2);
            if (mt > 3) dot4(xp3, 3);
        }
    } else {
        for (int t = 0; t < mt; ++t) {
            const __half* xrow = x + (size_t)(m0 + t) * K;
            float a = 0.0f;
            for (int k = lane; k < K; k += 32) {
                float sc = ds41_e8m0_to_f32(srow[k / blk_k]);
                float w = ds41_fp8_e4m3_to_f32(wrow[k]) * sc;
                a = fmaf(w, __half2float(xrow[k]), a);
            }
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < mt) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], off);
            if (lane == 0) y[(size_t)(m0 + t) * N + row] = __float2half(acc[t]);
        }
    }
}

/* --------------------------------------------------------------------------
   [GAP-08] Engram Gather Dequant (F8_E4M3 + 32ch UE8M0) & Signed-Sqrt Gate Add
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_engram_dequant_f8e8m0_kernel(
    const uint8_t* __restrict__ emb_f8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ out_f16,
    int32_t M, int32_t cols, int32_t head_dim
) {
    if ((head_dim & 31) == 0 && (((uintptr_t)emb_f8 & 3) == 0) && (((uintptr_t)out_f16 & 7) == 0)) {
        int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t total4 = ((int64_t)M * cols * head_dim) >> 2;
        if (idx4 >= total4) return;
        int hd4 = head_dim >> 2;
        int64_t row = idx4 / hd4;
        int d = (int)((idx4 - row * hd4) << 2);
        int n_sc = head_dim >> 5;
        float sc256 = ds41_e8m0_to_f32(__ldg(sc_u8 + row * n_sc + (d >> 5))) * 256.0f;
        uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(emb_f8) + idx4);
        __half2 u01, u23;
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(w4, u01, u23);
        float2 f01 = __half22float2(u01);
        float2 f23 = __half22float2(u23);
        __half2 o01 = __floats2half2_rn(f01.x * sc256, f01.y * sc256);
        __half2 o23 = __floats2half2_rn(f23.x * sc256, f23.y * sc256);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&o01);
        packed.y = *reinterpret_cast<const uint32_t*>(&o23);
        reinterpret_cast<uint2*>(out_f16)[idx4] = packed;
        return;
    }
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * cols * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    int64_t row = idx / head_dim;
    int n_sc = head_dim >> 5;
    float sc = ds41_e8m0_to_f32(sc_u8[row * n_sc + (d >> 5)]);
    out_f16[idx] = __float2half(ds41_fp8_e4m3_to_f32(emb_f8[idx]) * sc);
}

__global__ void sm70_ds41_engram_gate_add_kernel(
    const __half* __restrict__ h_in,
    const __half* __restrict__ key_in,
    const __half* __restrict__ val_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __half* __restrict__ h_out,
    int32_t M, int32_t H, float rms_eps
) {
    int s = blockIdx.x;
    int m = blockIdx.y;
    if (s >= 4 || m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t off = ((size_t)m * 4 + s) * H;
    const __half* hr = h_in + off;
    const __half* kr = key_in + off;
    const __half* vr = val_in + (size_t)m * H;
    const float* qw = q_norm_w ? (q_norm_w + (size_t)s * H) : nullptr;
    const float* kw = k_norm_w ? (k_norm_w + (size_t)s * H) : nullptr;

    __shared__ float s_h2[8], s_k2[8], s_dot[8];
    __shared__ float s_gate;

    float lh2 = 0.0f, lk2 = 0.0f, ldot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float hv = __half2float(hr[d]);
        float kv = __half2float(kr[d]);
        float w = (qw ? qw[d] : 1.0f) * (kw ? kw[d] : 1.0f);
        lh2  = fmaf(hv, hv, lh2);
        lk2  = fmaf(kv, kv, lk2);
        ldot = fmaf(hv * w, kv, ldot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lh2  += __shfl_down_sync(0xffffffff, lh2, o);
        lk2  += __shfl_down_sync(0xffffffff, lk2, o);
        ldot += __shfl_down_sync(0xffffffff, ldot, o);
    }
    if (lane == 0) { s_h2[wid] = lh2; s_k2[wid] = lk2; s_dot[wid] = ldot; }
    __syncthreads();
    if (tid == 0) {
        float th2 = 0.0f, tk2 = 0.0f, tdot = 0.0f;
        for (int w = 0; w < 8; ++w) { th2 += s_h2[w]; tk2 += s_k2[w]; tdot += s_dot[w]; }
        float inv_h = 1.0f / (float)H;
        float rstd = rsqrtf(th2 * inv_h + rms_eps) * rsqrtf(tk2 * inv_h + rms_eps);
        float dot = tdot * rstd * rsqrtf((float)H);
        float ssqrt = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        s_gate = 1.0f / (1.0f + __expf(-ssqrt));
    }
    __syncthreads();
    float gate = s_gate;
    __half* dst = h_out + off;
    for (int d = tid; d < H; d += 256) {
        float outv = fmaf(gate, __half2float(vr[d]), __half2float(hr[d]));
        dst[d] = __float2half(outv);
    }
}

/* Legacy Q3_G32 GEMV kept for backward ABI compatibility */
__global__ void sm70_ds41_q3_g32_gemv_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ q3_words,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    __half* __restrict__ y,
    int32_t N, int32_t K
) {
    int32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int32_t lane = threadIdx.x;
    int32_t words_per_row = (K + 9) / 10;
    int32_t groups_per_row = K >> 5;
    const uint32_t* wrow = q3_words + (size_t)row * words_per_row;
    const __half* srow = scales + (size_t)row * groups_per_row;
    const __half* zrow = zeros + (size_t)row * groups_per_row;
    float acc = 0.0f;
    for (int32_t w = lane; w < words_per_row; w += 32) {
        uint32_t pack = wrow[w];
        int32_t k_base = w * 10;
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            int32_t k = k_base + i;
            if (k < K) {
                int32_t g = k >> 5;
                float sc = __half2float(srow[g]);
                float zr = __half2float(zrow[g]);
                float q = (float)((pack >> (i * 3)) & 7u);
                acc = fmaf((q - zr) * sc, __half2float(x[k]), acc);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = __float2half(acc);
}

/* --------------------------------------------------------------------------
   Full-Model DS41 Inference Helpers (RMSNorm, FP16 GEMV, Grouped FP8 wo_a,
   Ratio-2 Compressor Gate, Causal Ring-Buffer CSA2 Attn, Add, Replicate-HC)
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_rmsnorm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int32_t M, int32_t D, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const __half* xr = x + (size_t)m * D;
    __half* yr = out + (size_t)m * D;
    __shared__ float s_wred[8];
    __shared__ float s_rstd;
    bool vec8 = ((D & 7) == 0) && (((uintptr_t)xr & 15) == 0) && (((uintptr_t)yr & 15) == 0)
             && (!w || (((uintptr_t)w & 15) == 0));
    float sq = 0.0f;
    if (vec8) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        int D8 = D >> 3;
        for (int i = tid; i < D8; i += 256) {
            uint4 v = __ldg(xv + i);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                 fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))))))));
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float v = __half2float(xr[d]);
            sq = fmaf(v, v, sq);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffff, sq, o);
    if (lane == 0) s_wred[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_wred[i];
        s_rstd = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    if (vec8) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* wv = w ? reinterpret_cast<const uint4*>(w) : nullptr;
        uint4* yv = reinterpret_cast<uint4*>(yr);
        int D8 = D >> 3;
        for (int i = tid; i < D8; i += 256) {
            uint4 v = __ldg(xv + i);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            f0.x *= rstd; f0.y *= rstd; f1.x *= rstd; f1.y *= rstd;
            f2.x *= rstd; f2.y *= rstd; f3.x *= rstd; f3.y *= rstd;
            if (wv) {
                uint4 ww = __ldg(wv + i);
                float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&ww.x));
                float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&ww.y));
                float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&ww.z));
                float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&ww.w));
                f0.x *= w0.x; f0.y *= w0.y; f1.x *= w1.x; f1.y *= w1.y;
                f2.x *= w2.x; f2.y *= w2.y; f3.x *= w3.x; f3.y *= w3.y;
            }
            __half2 h0 = __floats2half2_rn(f0.x, f0.y);
            __half2 h1 = __floats2half2_rn(f1.x, f1.y);
            __half2 h2 = __floats2half2_rn(f2.x, f2.y);
            __half2 h3 = __floats2half2_rn(f3.x, f3.y);
            uint4 o4;
            o4.x = *reinterpret_cast<const uint32_t*>(&h0);
            o4.y = *reinterpret_cast<const uint32_t*>(&h1);
            o4.z = *reinterpret_cast<const uint32_t*>(&h2);
            o4.w = *reinterpret_cast<const uint32_t*>(&h3);
            yv[i] = o4;
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float v = __half2float(xr[d]) * rstd;
            if (w) v *= __half2float(w[d]);
            yr[d] = __float2half(v);
        }
    }
}

// V100 sm_70 128-bit uint4 (8x FP16) + M_TILE=4 vectorized FP16 GEMV
__global__ void sm70_ds41_f16_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y_f16,
    float* __restrict__ y_f32,
    int32_t M, int32_t N, int32_t K, float out_scale
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * 4;
    if (row >= N || m0 >= M) return;
    int mt = (M - m0 < 4) ? (M - m0) : 4;
    int lane = threadIdx.x;
    const __half* wr = w + (size_t)row * K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)w & 15) == 0)) {
        int K8 = K >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        const uint4* xv0 = reinterpret_cast<const uint4*>(x + (size_t)m0 * K);
        const uint4* xv1 = (mt > 1) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 1) * K) : xv0;
        const uint4* xv2 = (mt > 2) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 2) * K) : xv0;
        const uint4* xv3 = (mt > 3) ? reinterpret_cast<const uint4*>(x + (size_t)(m0 + 3) * K) : xv0;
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
            const __half* xr = x + (size_t)(m0 + t) * K;
            float a = 0.0f;
            for (int k = lane; k < K; k += 32) {
                a = fmaf(__half2float(xr[k]), __half2float(wr[k]), a);
            }
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < mt) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], o);
            if (lane == 0) {
                float v = acc[t] * out_scale;
                if (y_f16) y_f16[(size_t)(m0 + t) * N + row] = __float2half(v);
                if (y_f32) y_f32[(size_t)(m0 + t) * N + row] = v;
            }
        }
    }
}

__global__ void sm70_ds41_grouped_fp8_e8m0_gemv_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t M, int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n, int32_t blk_k
) {
    int total_n = groups * n_per_g;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * 4;
    if (row >= total_n || m0 >= M) return;
    int mt = (M - m0 < 4) ? (M - m0) : 4;
    int g = row / n_per_g;
    int lane = threadIdx.x;
    int sk = (k_per_g + blk_k - 1) / blk_k;
    const uint8_t* wrow = w_fp8 + (size_t)row * k_per_g;
    const uint8_t* srow = sc_u8 + (size_t)(row / blk_n) * sk;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((k_per_g & 3) == 0 && (blk_k & 3) == 0 && (((uintptr_t)w_fp8 & 3) == 0) && (((uintptr_t)x & 7) == 0)) {
        size_t m_stride = (size_t)groups * k_per_g;
        const __half* xp0 = x + ((size_t)m0 * groups + g) * k_per_g;
        const __half* xp1 = (mt > 1) ? (xp0 + m_stride) : xp0;
        const __half* xp2 = (mt > 2) ? (xp0 + 2 * m_stride) : xp0;
        const __half* xp3 = (mt > 3) ? (xp0 + 3 * m_stride) : xp0;
        for (int k = lane << 2; k < k_per_g; k += 128) {
            uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
            __half2 u01, u23;
            ds41_fp8x4_e4m3_to_biased_h2x2_ptx(w4, u01, u23);
            float sc256 = ds41_e8m0_to_f32(__ldg(srow + (k / blk_k))) * 256.0f;
            float2 wf01 = __half22float2(u01);
            float2 wf23 = __half22float2(u23);
            float w0 = wf01.x * sc256, w1 = wf01.y * sc256;
            float w2 = wf23.x * sc256, w3 = wf23.y * sc256;
            auto dot4 = [&](const __half* xp, int ti) {
                uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp + k));
                float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                acc[ti] = fmaf(w0, x01.x, fmaf(w1, x01.y, fmaf(w2, x23.x, fmaf(w3, x23.y, acc[ti]))));
            };
            dot4(xp0, 0);
            if (mt > 1) dot4(xp1, 1);
            if (mt > 2) dot4(xp2, 2);
            if (mt > 3) dot4(xp3, 3);
        }
    } else {
        for (int t = 0; t < mt; ++t) {
            const __half* xrow = x + ((size_t)(m0 + t) * groups + g) * k_per_g;
            float a = 0.0f;
            for (int k = lane; k < k_per_g; k += 32) {
                float sc = ds41_e8m0_to_f32(srow[k / blk_k]);
                float w = ds41_fp8_e4m3_to_f32(wrow[k]) * sc;
                a = fmaf(w, __half2float(xrow[k]), a);
            }
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < mt) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], o);
            if (lane == 0) y[(size_t)(m0 + t) * total_n + row] = __float2half(acc[t]);
        }
    }
}

__global__ void sm70_ds41_compress_pair_gate_kernel(
    const __half* __restrict__ kvc,
    const __half* __restrict__ sc,
    __half* __restrict__ out,
    int32_t M_pairs, int32_t D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M_pairs * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int p = (int)(idx / D);
    size_t i0 = (size_t)(2 * p) * D + d;
    size_t i1 = (size_t)(2 * p + 1) * D + d;
    float s0 = __half2float(sc[i0]);
    float s1 = __half2float(sc[i1]);
    float p0 = 1.0f / (1.0f + __expf(s1 - s0));
    float p1 = 1.0f - p0;
    float v = p0 * __half2float(kvc[i0]) + p1 * __half2float(kvc[i1]);
    out[idx] = __float2half(v);
}

__global__ void sm70_ds41_add_f16_kernel(
    const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ out, int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void sm70_ds41_replicate_hc_f16_kernel(
    const __half* __restrict__ x, __half* __restrict__ hyper_out, int32_t M, int32_t hc, int32_t H
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * hc * H;
    if (idx >= total) return;
    int d = (int)(idx % H);
    int m = (int)(idx / ((int64_t)hc * H));
    hyper_out[idx] = x[(size_t)m * H + d];
}

__global__ void sm70_ds41_csa2_sparse_attn_causal_fp4kv_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv_ring,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_sc,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ attn_sink,
    const float* __restrict__ inv_cos,
    const float* __restrict__ inv_sin,
    const int32_t* __restrict__ pos_ids,
    __half* __restrict__ out,
    int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap,
    int32_t rope_dim, float sm_scale
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= n_heads || m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = tid << 1;
    int d1 = d0 + 1;
    const __half* qrow = q + ((size_t)m * n_heads + h) * D;
    float q0 = 0.0f, q1 = 0.0f;
    if (d1 < D && (((uintptr_t)qrow & 3) == 0)) {
        float2 qf = __half22float2(reinterpret_cast<const __half2*>(qrow)[tid]);
        q0 = qf.x; q1 = qf.y;
    } else {
        if (d0 < D) q0 = __half2float(qrow[d0]);
        if (d1 < D) q1 = __half2float(qrow[d1]);
    }

    float sink_v = attn_sink ? attn_sink[h] : -1e30f;
    float m_val = fmaxf(sink_v, -1e30f);
    float l_val = attn_sink ? __expf(sink_v - m_val) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    __shared__ float s_wred[8];
    __shared__ float s_dot;
    __shared__ float s_tail[128];

    auto step_kv = [&](float v0, float v1) {
        float p = q0 * v0 + q1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffff, p, off);
        if (lane == 0) s_wred[wid] = p;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += s_wred[w];
            s_dot = s * sm_scale;
        }
        __syncthreads();
        float sc_logit = s_dot;
        float m_new = fmaxf(m_val, sc_logit);
        float alpha = __expf(m_val - m_new);
        float beta  = __expf(sc_logit - m_new);
        acc0 = fmaf(acc0, alpha, beta * v0);
        acc1 = fmaf(acc1, alpha, beta * v1);
        l_val = fmaf(l_val, alpha, beta);
        m_val = m_new;
    };

    if (comp_fp4 && comp_sc && sel_idx && max_sel > 0) {
        const int32_t* srow = sel_idx + (size_t)m * max_sel;
        int half_d = D >> 1;
        int n_sc = D >> 4;
        for (int j = 0; j < max_sel; ++j) {
            int cid = srow[j];
            if (cid < 0) continue;
            const uint8_t* cfp = comp_fp4 + (size_t)cid * half_d;
            const uint8_t* csc = comp_sc + (size_t)cid * n_sc;
            float v0 = 0.0f, v1 = 0.0f;
            if (d1 < D) {
                __half2 vh = ds41_fp4_byte_to_h2_ptx((uint32_t)__ldg(cfp + tid));
                float sc = ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
                float2 vf = __half22float2(vh);
                v0 = vf.x * sc;
                v1 = vf.y * sc;
            } else if (d0 < D) {
                uint8_t pk = __ldg(cfp + tid);
                v0 = ds41_fp4_e2m1_dequant(pk & 0xFu) * ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
            }
            step_kv(v0, v1);
        }
    }

    int pos = pos_ids[m];
    if (win_kv_ring && sliding_window > 0 && win_ring_cap > 0) {
        int w_begin = pos - sliding_window + 1;
        if (w_begin < 0) w_begin = 0;
        for (int p = w_begin; p <= pos; ++p) {
            int slot = p % win_ring_cap;
            const __half* kvrow = win_kv_ring + (size_t)slot * D;
            float v0 = (d0 < D) ? __half2float(kvrow[d0]) : 0.0f;
            float v1 = (d1 < D) ? __half2float(kvrow[d1]) : 0.0f;
            step_kv(v0, v1);
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float o0 = acc0 * inv_l;
    float o1 = acc1 * inv_l;

    if (inv_cos && inv_sin && rope_dim > 0 && rope_dim <= 128 && rope_dim <= D) {
        int tail0 = D - rope_dim;
        if (d0 >= tail0 && d0 < D) s_tail[d0 - tail0] = o0;
        if (d1 >= tail0 && d1 < D) s_tail[d1 - tail0] = o1;
        __syncthreads();
        int half_r = rope_dim >> 1;
        if (tid < half_r) {
            float c = inv_cos[(size_t)pos * half_r + tid];
            float s = inv_sin[(size_t)pos * half_r + tid];
            float x0 = s_tail[tid * 2];
            float x1 = s_tail[tid * 2 + 1];
            s_tail[tid * 2]     = x0 * c + x1 * s;
            s_tail[tid * 2 + 1] = -x0 * s + x1 * c;
        }
        __syncthreads();
        if (d0 >= tail0 && d0 < D) o0 = s_tail[d0 - tail0];
        if (d1 >= tail0 && d1 < D) o1 = s_tail[d1 - tail0];
    }

    __half* orow = out + ((size_t)m * n_heads + h) * D;
    if (d0 < D) orow[d0] = __float2half(o0);
    if (d1 < D) orow[d1] = __float2half(o1);
}

extern "C" {

v100_status_t v100_sm70_ds41_mhc_compute_coeff_f16(
    const void* hyper_in, const float* fn_24, const float* scale_3, const float* base_24,
    float* pre_out, float* post_out, float* comb_out,
    int32_t M, int32_t H, int32_t sinkhorn_iters, float rms_eps, float hc_eps, void* st
) {
    if (M <= 0 || H <= 0 || sinkhorn_iters <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_mhc_compute_coeff_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hyper_in, fn_24, scale_3, base_24, pre_out, post_out, comb_out,
        M, H, sinkhorn_iters, rms_eps, hc_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_pre_mix_f16(
    const void* hyper_in, const float* pre_w, void* branch_in,
    int32_t M, int32_t H, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    dim3 g((H + 255) / 256, M);
    sm70_ds41_mhc_pre_mix_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hyper_in, pre_w, (__half*)branch_in, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_post_combine_f16(
    const void* res_in, const void* branch_y, const float* post_w, const float* comb_4x4,
    void* hyper_out, int32_t M, int32_t H, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    dim3 g((H + 255) / 256, M);
    sm70_ds41_mhc_post_combine_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)res_in, (const __half*)branch_y, post_w, comb_4x4, (__half*)hyper_out, M, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_sinkhorn_mix_f16(
    const void* hyper_in, const float* h_raw_4x4, const float* pre_w_4,
    void* hyper_mixed, void* branch_in, int32_t M, int32_t H, int32_t iters, float eps, void* st
) {
    if (M <= 0 || H <= 0 || iters <= 0) return V100_ERR_INVALID_ARG;
    dim3 g((H + 255) / 256, M);
    sm70_ds41_mhc_sinkhorn_mix_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)hyper_in, h_raw_4x4, pre_w_4, (__half*)hyper_mixed, (__half*)branch_in, M, H, iters, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_router_topk_f16(
    const void* logits, const float* bias, int32_t* topk_ids, float* topk_w,
    int32_t M, int32_t num_experts, int32_t top_k, float route_scale, void* st
) {
    if (M <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16 || top_k > num_experts)
        return V100_ERR_INVALID_ARG;
    sm70_ds41_router_topk_kernel<<<M, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits, bias, topk_ids, topk_w, M, num_experts, top_k, route_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_router_top6_f16(
    const void* logits, const float* bias, int32_t* topk_ids, float* topk_w,
    int32_t M, int32_t num_experts, float route_scale, void* st
) {
    return v100_sm70_ds41_router_topk_f16(logits, bias, topk_ids, topk_w, M, num_experts, 6, route_scale, st);
}

v100_status_t v100_sm70_ds41_swiglu_clamp_f16(
    const void* gate, const void* up, void* out, int32_t n, float clamp_lim, void* st
) {
    if (n <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_swiglu_clamp_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gate, (const __half*)up, (__half*)out, n, clamp_lim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_rope_tail_f16(
    void* x, const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    int32_t M, int32_t n_heads, int32_t head_dim, int32_t rope_dim, int32_t inverse, void* st
) {
    if (M <= 0 || n_heads <= 0 || head_dim <= 0 || rope_dim <= 0 || (rope_dim & 1) != 0 || rope_dim > head_dim)
        return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * n_heads * (rope_dim >> 1);
    sm70_ds41_rope_tail_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)x, cos_tab, sin_tab, pos_ids, M, n_heads, head_dim, rope_dim, inverse);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_kv_pack_e4m3_f16(
    const void* x, uint8_t* out_fp4, uint8_t* out_scale, int32_t M, int32_t D, void* st
) {
    if (M <= 0 || D <= 0 || (D & 15) != 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * (D >> 4);
    sm70_ds41_fp4_kv_pack_e4m3_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, out_fp4, out_scale, M, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_pack_e8m0_f16(
    const void* x, uint8_t* out_fp4, uint8_t* out_scale, int32_t M, int32_t D, void* st
) {
    if (M <= 0 || D <= 0 || (D & 31) != 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * (D >> 5);
    sm70_ds41_fp4_pack_e8m0_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, out_fp4, out_scale, M, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_pack_e8m0_dynpos_f16(
    const void* x, uint8_t* out_fp4_base, uint8_t* out_scale_base,
    const int32_t* d_pos, int32_t M, int32_t D, int32_t max_seq, void* st
) {
    if (M <= 0) return V100_OK;
    if (!x || !out_fp4_base || !out_scale_base || !d_pos || D <= 0 || (D & 31) != 0 || max_seq <= 0)
        return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * (D >> 5);
    sm70_ds41_fp4_pack_e8m0_dynpos_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, out_fp4_base, out_scale_base, d_pos, M, D, max_seq);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_csa2_indexer_score_f16(
    const void* iq, const float* iw, const uint8_t* ik_fp4, const uint8_t* ik_sc,
    float* scores, int32_t M, int32_t H_idx, int32_t D_idx, int32_t k_start, int32_t k_count, void* st
) {
    if (!iq || !iw || !ik_fp4 || !ik_sc || !scores
        || M <= 0 || M > 65535 || H_idx <= 0 || D_idx <= 0 || D_idx > 128 || (D_idx & 31) != 0 || k_start < 0 || k_count <= 0)
        return V100_ERR_INVALID_ARG;
    dim3 b(32, 8);
    dim3 g(1u + (uint32_t)(k_count - 1) / 8u, (uint32_t)M);
    sm70_ds41_csa2_indexer_score_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)iq, iw, ik_fp4, ik_sc, scores, M, H_idx, D_idx, k_start, k_count);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_csa2_sparse_attn_fp4kv_f16(
    const void* q, const void* win_kv, const uint8_t* comp_fp4, const uint8_t* comp_sc,
    const int32_t* sel_idx, const float* attn_sink,
    const float* inv_cos, const float* inv_sin, const int32_t* pos_ids,
    void* out, int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t win_start, int32_t win_len, int32_t rope_dim, float sm_scale, void* st
) {
    if (M <= 0 || n_heads <= 0 || D <= 0 || D > 512 || (D & 15) != 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_heads, M);
    sm70_ds41_csa2_sparse_attn_fp4kv_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)win_kv, comp_fp4, comp_sc, sel_idx, attn_sink,
        inv_cos, inv_sin, pos_ids, (__half*)out, M, n_heads, D, max_sel, win_start, win_len, rope_dim, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp8_e8m0_dequant_f16(
    const uint8_t* w_fp8, const uint8_t* sc_u8, void* out_f16,
    int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, void* st
) {
    if (N <= 0 || K <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    bool vec4 = ((K & 3) == 0 && (blk_k & 3) == 0 && (((uintptr_t)w_fp8 & 3) == 0) && (((uintptr_t)out_f16 & 7) == 0));
    int64_t total = vec4 ? (((int64_t)N * K) >> 2) : ((int64_t)N * K);
    sm70_ds41_fp8_e8m0_dequant_f16_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        w_fp8, sc_u8, (__half*)out_f16, N, K, blk_n, blk_k);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp8_e8m0_gemv_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y,
    int32_t M, int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, (M + 3) / 4);
    sm70_ds41_fp8_e8m0_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, w_fp8, sc_u8, (__half*)y, M, N, K, blk_n, blk_k);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_engram_dequant_f8e8m0_f16(
    const uint8_t* emb_f8, const uint8_t* sc_u8, void* out_f16,
    int32_t M, int32_t cols, int32_t head_dim, void* st
) {
    if (M <= 0 || cols <= 0 || head_dim <= 0 || (head_dim & 31) != 0) return V100_ERR_INVALID_ARG;
    bool vec4 = (((uintptr_t)emb_f8 & 3) == 0) && (((uintptr_t)out_f16 & 7) == 0);
    int64_t total = vec4 ? (((int64_t)M * cols * head_dim) >> 2) : ((int64_t)M * cols * head_dim);
    sm70_ds41_engram_dequant_f8e8m0_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        emb_f8, sc_u8, (__half*)out_f16, M, cols, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_engram_gate_add_f16(
    const void* h_in, const void* key_in, const void* val_in,
    const float* q_norm_w, const float* k_norm_w, void* h_out,
    int32_t M, int32_t H, float rms_eps, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    dim3 g(4, M);
    sm70_ds41_engram_gate_add_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)h_in, (const __half*)key_in, (const __half*)val_in,
        q_norm_w, k_norm_w, (__half*)h_out, M, H, rms_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_q3_g32_gemv_f16(
    const void* x, const uint32_t* q3_words, const void* scales, const void* zeros,
    void* y, int32_t N, int32_t K, void* st
) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((N + 3) / 4);
    sm70_ds41_q3_g32_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, q3_words, (const __half*)scales, (const __half*)zeros, (__half*)y, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_ds41_rmsnorm_f16(
    const void* x, const void* w_f16, void* out, int32_t M, int32_t D, float eps, void* st
) {
    if (M <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_rmsnorm_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w_f16, (__half*)out, M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_f16_gemv_f16(
    const void* x, const void* w_f16, void* y_f16, int32_t M, int32_t N, int32_t K, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0) return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, (M + 3) / 4);
    sm70_ds41_f16_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w_f16, (__half*)y_f16, nullptr, M, N, K, 1.0f);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_f16_gemv_f32out(
    const void* x, const void* w_f16, float* y_f32, int32_t M, int32_t N, int32_t K, float out_scale, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0) return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((N + 3) / 4, (M + 3) / 4);
    sm70_ds41_f16_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w_f16, nullptr, y_f32, M, N, K, out_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_grouped_fp8_e8m0_gemv_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y,
    int32_t M, int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n, int32_t blk_k, void* st
) {
    if (M <= 0 || groups <= 0 || n_per_g <= 0 || k_per_g <= 0 || blk_n <= 0 || blk_k <= 0)
        return V100_ERR_INVALID_ARG;
    int total_n = groups * n_per_g;
    dim3 b(32, 4);
    dim3 g((total_n + 3) / 4, (M + 3) / 4);
    sm70_ds41_grouped_fp8_e8m0_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, w_fp8, sc_u8, (__half*)y, M, groups, n_per_g, k_per_g, blk_n, blk_k);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_compress_pair_gate_f16(
    const void* kvc, const void* sc, void* out, int32_t M_pairs, int32_t D, void* st
) {
    if (M_pairs <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M_pairs * D;
    sm70_ds41_compress_pair_gate_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)kvc, (const __half*)sc, (__half*)out, M_pairs, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_add_f16(
    const void* a, const void* b, void* out, int64_t n, void* st
) {
    if (n <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_add_f16_kernel<<<(int)((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)a, (const __half*)b, (__half*)out, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_replicate_hc_f16(
    const void* x, void* hyper_out, int32_t M, int32_t hc, int32_t H, void* st
) {
    if (M <= 0 || hc <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * hc * H;
    sm70_ds41_replicate_hc_f16_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (__half*)hyper_out, M, hc, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_csa2_sparse_attn_causal_fp4kv_f16(
    const void* q, const void* win_kv_ring, const uint8_t* comp_fp4, const uint8_t* comp_sc,
    const int32_t* sel_idx, const float* attn_sink,
    const float* inv_cos, const float* inv_sin, const int32_t* pos_ids,
    void* out, int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap,
    int32_t rope_dim, float sm_scale, void* st
) {
    if (M <= 0 || n_heads <= 0 || D <= 0 || D > 512 || (D & 15) != 0)
        return V100_ERR_INVALID_ARG;
    dim3 g(n_heads, M);
    sm70_ds41_csa2_sparse_attn_causal_fp4kv_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)win_kv_ring, comp_fp4, comp_sc, sel_idx, attn_sink,
        inv_cos, inv_sin, pos_ids, (__half*)out, M, n_heads, D, max_sel, sliding_window, win_ring_cap, rope_dim, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_memcpy_peer_async(
    void* dst_ptr, int32_t dst_dev, const void* src_ptr, int32_t src_dev, size_t bytes, void* st
) {
    if (!dst_ptr || !src_ptr || bytes == 0) return V100_ERR_INVALID_ARG;
    cudaError_t e = cudaMemcpyPeerAsync(dst_ptr, dst_dev, src_ptr, src_dev, bytes, static_cast<cudaStream_t>(st));
    return (e == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

/* --------------------------------------------------------------------------
   [PTX-LL8B] V100 sm_70 NVLink Volatile LL8B Allreduce (4x Unrolled v2.u32)
   - Explicit PTX st.volatile.global.v2.u32 / ld.volatile.global.v2.u32
   - 128-bit local uint4 (4x __half2 = 8 FP16) per thread, 4 packets in flight
   - Zero __threadfence_system() stall, zero 64-bit shift/mask
   - Double-banked (bank = step_seq & 1), grid-stride <= 16 blocks
   -------------------------------------------------------------------------- */
__device__ __forceinline__ void ds41_ptx_st_volatile_ll8b(uint64_t* addr, uint32_t payload, uint32_t flag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" :: "l"(addr), "r"(payload), "r"(flag) : "memory");
}

__device__ __forceinline__ void ds41_ptx_ld_volatile_ll8b(const uint64_t* addr, uint32_t& payload, uint32_t& flag) {
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(payload), "=r"(flag) : "l"(addr) : "memory");
}

__global__ void sm70_ds41_nvlink_ll8b_ptx_kernel(
    __half2* __restrict__ local_buf,
    uint64_t* __restrict__ local_inbox,
    uint64_t* const* __restrict__ peer_inboxes,
    uint32_t step_seq,
    int32_t num_h2,
    int32_t rank,
    int32_t world_size
) {
    const size_t bank = (size_t)(step_seq & 1u) * (size_t)world_size * (size_t)num_h2;
    const int32_t num_u4 = num_h2 >> 2;
    const int32_t tid0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = gridDim.x * blockDim.x;

    uint4* local_u4 = reinterpret_cast<uint4*>(local_buf);
    for (int32_t i4 = tid0; i4 < num_u4; i4 += stride) {
        const int32_t base_h2 = i4 << 2;
        const uint4 my4 = local_u4[i4];

        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint64_t* dst = peer_inboxes[p] + bank + (size_t)rank * num_h2 + base_h2;
            ds41_ptx_st_volatile_ll8b(dst + 0, my4.x, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 1, my4.y, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 2, my4.z, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 3, my4.w, step_seq);
        }

        float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&my4.x));
        float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&my4.y));
        float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&my4.z));
        float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&my4.w));

        for (int32_t r = 0; r < world_size; ++r) {
            if (r == rank) continue;
            const uint64_t* src = local_inbox + bank + (size_t)r * num_h2 + base_h2;
            uint32_t p0, f0, p1, f1, p2, f2, p3, f3;
            uint32_t spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 0, p0, f0); } while (f0 != step_seq && ++spins < 2000000u);
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 1, p1, f1); } while (f1 != step_seq && ++spins < 2000000u);
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 2, p2, f2); } while (f2 != step_seq && ++spins < 2000000u);
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 3, p3, f3); } while (f3 != step_seq && ++spins < 2000000u);

            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
            float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
            float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
            float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&p3));
            a0.x += b0.x; a0.y += b0.y;
            a1.x += b1.x; a1.y += b1.y;
            a2.x += b2.x; a2.y += b2.y;
            a3.x += b3.x; a3.y += b3.y;
        }

        __half2 h0 = __floats2half2_rn(a0.x, a0.y);
        __half2 h1 = __floats2half2_rn(a1.x, a1.y);
        __half2 h2 = __floats2half2_rn(a2.x, a2.y);
        __half2 h3 = __floats2half2_rn(a3.x, a3.y);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h0);
        out4.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4.z = *reinterpret_cast<const uint32_t*>(&h2);
        out4.w = *reinterpret_cast<const uint32_t*>(&h3);
        local_u4[i4] = out4;
    }
    const int32_t tail_start = num_u4 << 2;
    for (int32_t idx = tail_start + tid0; idx < num_h2; idx += stride) {
        const __half2 my_val = local_buf[idx];
        const uint32_t payload = *reinterpret_cast<const uint32_t*>(&my_val);
        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            ds41_ptx_st_volatile_ll8b(peer_inboxes[p] + bank + (size_t)rank * num_h2 + idx, payload, step_seq);
        }
        float2 acc = __half22float2(my_val);
        for (int32_t r = 0; r < world_size; ++r) {
            if (r == rank) continue;
            const uint64_t* src = local_inbox + bank + (size_t)r * num_h2 + idx;
            uint32_t pv, fv, spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src, pv, fv); } while (fv != step_seq && ++spins < 2000000u);
            float2 bv = __half22float2(*reinterpret_cast<const __half2*>(&pv));
            acc.x += bv.x; acc.y += bv.y;
        }
        local_buf[idx] = __floats2half2_rn(acc.x, acc.y);
    }
}

extern "C" v100_status_t v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_f16(
    void* local_buf_f16, uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b,
    uint32_t step_seq, int32_t num_elems, int32_t rank, int32_t world_size, void* st
) {
    if (!local_buf_f16 || !local_inbox_ll8b || !peer_inboxes_ll8b || num_elems <= 0 || (num_elems & 1) != 0 || world_size < 1)
        return V100_ERR_INVALID_ARG;
    const int32_t num_h2 = num_elems >> 1;
    const int32_t num_u4 = (num_h2 + 3) >> 2;
    const int32_t threads = 256;
    int32_t blocks = (num_u4 + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    sm70_ds41_nvlink_ll8b_ptx_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(st)>>>(
        (__half2*)local_buf_f16, local_inbox_ll8b, peer_inboxes_ll8b, step_seq, num_h2, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

/* --------------------------------------------------------------------------
   [PTX-LL8B v2] 8-bank Fixed-Stride NVLink Volatile LL8B Allreduce + Timeout Counter
   -------------------------------------------------------------------------- */
__global__ void sm70_ds41_nvlink_ll8b_ptx_v2_kernel(
    __half2* __restrict__ local_buf,
    uint64_t* __restrict__ local_inbox,
    uint64_t* const* __restrict__ peer_inboxes,
    uint32_t* __restrict__ timeout_cnt,
    uint32_t step_seq,
    int32_t num_h2,
    int32_t max_h2_stride,
    int32_t rank,
    int32_t world_size
) {
    const size_t bank = (size_t)(step_seq & 7u) * (size_t)world_size * (size_t)max_h2_stride;
    const int32_t num_u4 = num_h2 >> 2;
    const int32_t tid0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = gridDim.x * blockDim.x;
    const uint32_t MAX_SPINS = 20000000u;
    uint32_t local_to = 0;

    uint4* local_u4 = reinterpret_cast<uint4*>(local_buf);
    for (int32_t i4 = tid0; i4 < num_u4; i4 += stride) {
        const int32_t base_h2 = i4 << 2;
        const uint4 my4 = local_u4[i4];

        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint64_t* dst = peer_inboxes[p] + bank + (size_t)rank * (size_t)max_h2_stride + base_h2;
            ds41_ptx_st_volatile_ll8b(dst + 0, my4.x, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 1, my4.y, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 2, my4.z, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 3, my4.w, step_seq);
        }

        float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&my4.x));
        float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&my4.y));
        float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&my4.z));
        float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&my4.w));

        for (int32_t r = 0; r < world_size; ++r) {
            if (r == rank) continue;
            const uint64_t* src = local_inbox + bank + (size_t)r * (size_t)max_h2_stride + base_h2;
            uint32_t p0, f0, p1, f1, p2, f2, p3, f3;
            uint32_t spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 0, p0, f0); } while (f0 != step_seq && ++spins < MAX_SPINS);
            if (f0 != step_seq) local_to += 1;
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 1, p1, f1); } while (f1 != step_seq && ++spins < MAX_SPINS);
            if (f1 != step_seq) local_to += 1;
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 2, p2, f2); } while (f2 != step_seq && ++spins < MAX_SPINS);
            if (f2 != step_seq) local_to += 1;
            spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src + 3, p3, f3); } while (f3 != step_seq && ++spins < MAX_SPINS);
            if (f3 != step_seq) local_to += 1;

            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
            float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
            float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
            float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&p3));
            a0.x += b0.x; a0.y += b0.y;
            a1.x += b1.x; a1.y += b1.y;
            a2.x += b2.x; a2.y += b2.y;
            a3.x += b3.x; a3.y += b3.y;
        }

        __half2 h0 = __floats2half2_rn(fmaxf(fminf(a0.x, 65504.0f), -65504.0f), fmaxf(fminf(a0.y, 65504.0f), -65504.0f));
        __half2 h1 = __floats2half2_rn(fmaxf(fminf(a1.x, 65504.0f), -65504.0f), fmaxf(fminf(a1.y, 65504.0f), -65504.0f));
        __half2 h2 = __floats2half2_rn(fmaxf(fminf(a2.x, 65504.0f), -65504.0f), fmaxf(fminf(a2.y, 65504.0f), -65504.0f));
        __half2 h3 = __floats2half2_rn(fmaxf(fminf(a3.x, 65504.0f), -65504.0f), fmaxf(fminf(a3.y, 65504.0f), -65504.0f));
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h0);
        out4.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4.z = *reinterpret_cast<const uint32_t*>(&h2);
        out4.w = *reinterpret_cast<const uint32_t*>(&h3);
        local_u4[i4] = out4;
    }
    const int32_t tail_start = num_u4 << 2;
    for (int32_t idx = tail_start + tid0; idx < num_h2; idx += stride) {
        const __half2 my_val = local_buf[idx];
        const uint32_t payload = *reinterpret_cast<const uint32_t*>(&my_val);
        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            ds41_ptx_st_volatile_ll8b(peer_inboxes[p] + bank + (size_t)rank * (size_t)max_h2_stride + idx, payload, step_seq);
        }
        float2 acc = __half22float2(my_val);
        for (int32_t r = 0; r < world_size; ++r) {
            if (r == rank) continue;
            const uint64_t* src = local_inbox + bank + (size_t)r * (size_t)max_h2_stride + idx;
            uint32_t pv, fv, spins = 0;
            do { ds41_ptx_ld_volatile_ll8b(src, pv, fv); } while (fv != step_seq && ++spins < MAX_SPINS);
            if (fv != step_seq) local_to += 1;
            float2 bv = __half22float2(*reinterpret_cast<const __half2*>(&pv));
            acc.x += bv.x; acc.y += bv.y;
        }
        local_buf[idx] = __floats2half2_rn(acc.x, acc.y);
    }
    if (local_to > 0 && timeout_cnt) {
        atomicAdd(timeout_cnt, local_to);
    }
}

extern "C" v100_status_t v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_v2_f16(
    void* local_buf_f16, uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b,
    uint32_t* timeout_cnt, uint32_t step_seq, int32_t num_elems, int32_t max_h2_stride,
    int32_t rank, int32_t world_size, void* st
) {
    if (!local_buf_f16 || !local_inbox_ll8b || !peer_inboxes_ll8b || num_elems <= 0 || (num_elems & 1) != 0 || max_h2_stride <= 0 || world_size < 1)
        return V100_ERR_INVALID_ARG;
    const int32_t num_h2 = num_elems >> 1;
    if (num_h2 > max_h2_stride) return V100_ERR_INVALID_ARG;
    const int32_t num_u4 = (num_h2 + 3) >> 2;
    const int32_t threads = 256;
    int32_t blocks = (num_u4 + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    sm70_ds41_nvlink_ll8b_ptx_v2_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(st)>>>(
        (__half2*)local_buf_f16, local_inbox_ll8b, peer_inboxes_ll8b, timeout_cnt,
        step_seq, num_h2, max_h2_stride, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

/* ==========================================================================
   Stage 3: FP32 mHC Residual Stream + Fused PreMix-RMSNorm + Fused PostCombine
   Fixes DeepSeek-V4.1-Flash BF16 massive activations (up to ~240,000 at L36)
   that overflow FP16 (max 65504) at L22~L23 on V100 sm_70.
   ========================================================================== */

__global__ void sm70_ds41_replicate_hc_f16_to_f32_kernel(
    const __half* __restrict__ x, float* __restrict__ hyper_out, int32_t M, int32_t hc, int32_t H
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * hc * H;
    if (idx >= total) return;
    int d = (int)(idx % H);
    int m = (int)(idx / ((int64_t)hc * H));
    hyper_out[idx] = __half2float(x[(size_t)m * H + d]);
}

__global__ void sm70_ds41_engram_gate_add_f32_kernel(
    const float* __restrict__ h_in,
    const __half* __restrict__ key_in,
    const __half* __restrict__ val_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ h_out,
    int32_t M, int32_t H, float rms_eps
) {
    int s = blockIdx.x;
    int m = blockIdx.y;
    if (s >= 4 || m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t off = ((size_t)m * 4 + s) * H;
    const float* hr = h_in + off;
    const __half* kr = key_in + off;
    const __half* vr = val_in + (size_t)m * H;
    const float* qw = q_norm_w ? (q_norm_w + (size_t)s * H) : nullptr;
    const float* kw = k_norm_w ? (k_norm_w + (size_t)s * H) : nullptr;

    __shared__ float s_h2[8], s_k2[8], s_dot[8];
    __shared__ float s_gate;

    float lh2 = 0.0f, lk2 = 0.0f, ldot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float hv = hr[d];
        float kv = __half2float(kr[d]);
        float w = (qw ? qw[d] : 1.0f) * (kw ? kw[d] : 1.0f);
        lh2  = fmaf(hv, hv, lh2);
        lk2  = fmaf(kv, kv, lk2);
        ldot = fmaf(hv * w, kv, ldot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lh2  += __shfl_down_sync(0xffffffff, lh2, o);
        lk2  += __shfl_down_sync(0xffffffff, lk2, o);
        ldot += __shfl_down_sync(0xffffffff, ldot, o);
    }
    if (lane == 0) { s_h2[wid] = lh2; s_k2[wid] = lk2; s_dot[wid] = ldot; }
    __syncthreads();
    if (tid == 0) {
        float th2 = 0.0f, tk2 = 0.0f, tdot = 0.0f;
        for (int w = 0; w < 8; ++w) { th2 += s_h2[w]; tk2 += s_k2[w]; tdot += s_dot[w]; }
        float inv_h = 1.0f / (float)H;
        float rstd = rsqrtf(th2 * inv_h + rms_eps) * rsqrtf(tk2 * inv_h + rms_eps);
        float dot = tdot * rstd * rsqrtf((float)H);
        float ssqrt = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        s_gate = 1.0f / (1.0f + __expf(-ssqrt));
    }
    __syncthreads();
    float gate = s_gate;
    float* dst = h_out + off;
    for (int d = tid; d < H; d += 256) {
        dst[d] = fmaf(gate, __half2float(vr[d]), hr[d]);
    }
}

__global__ void sm70_ds41_mhc_compute_coeff_f32_kernel(
    const float* __restrict__ hyper_in,
    const float* __restrict__ fn_24,
    const float* __restrict__ scale_3,
    const float* __restrict__ base_24,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int32_t M, int32_t H, int32_t sinkhorn_iters, float rms_eps, float hc_eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int D4 = 4 * H;
    const float* row = hyper_in + (size_t)m * D4;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    int n4 = H;

    __shared__ float s_wred[8];
    __shared__ float s_rstd;
    __shared__ float s_mix[24];

    float sum_sq = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(row4 + i);
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) s_wred[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wred[w];
        s_rstd = rsqrtf(tot / (float)D4 + rms_eps);
    }
    __syncthreads();
    float rstd = s_rstd;

    for (int j = wid; j < 24; j += 8) {
        const float4* fj4 = reinterpret_cast<const float4*>(fn_24 + (size_t)j * D4);
        float acc = 0.0f;
        for (int i = lane; i < n4; i += 32) {
            float4 v = __ldg(row4 + i);
            float4 f = __ldg(fj4 + i);
            acc = fmaf(v.x, f.x, acc);
            acc = fmaf(v.y, f.y, acc);
            acc = fmaf(v.z, f.z, acc);
            acc = fmaf(v.w, f.w, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) s_mix[j] = acc * rstd;
    }
    __syncthreads();

    if (tid < 32) {
        // W16-3: 16-lane warp-shuffle 4x4 Sinkhorn-Knopp (0B local P[4][4], full warp mask)
        float sc0 = scale_3[0], sc1 = scale_3[1], sc2 = scale_3[2];
        if (tid < 4) {
            float v0 = s_mix[tid] * sc0 + base_24[tid];
            pre_out[(size_t)m * 4 + tid] = (1.0f / (1.0f + __expf(-v0))) + hc_eps;
        } else if (tid < 8) {
            int s = tid - 4;
            float v1 = s_mix[4 + s] * sc1 + base_24[4 + s];
            post_out[(size_t)m * 4 + s] = 2.0f / (1.0f + __expf(-v1));
        }
        float val = (tid < 16) ? (s_mix[8 + tid] * sc2 + base_24[8 + tid]) : 0.0f;
        float mx = val;
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        float p = __expf(val - mx);
        float rs = p;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        p = p * (1.0f / rs) + hc_eps;
        float cs = p;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        p *= (1.0f / (cs + hc_eps));
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = p;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            p *= (1.0f / (rsum + hc_eps));
            float csum = p;
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
            p *= (1.0f / (csum + hc_eps));
        }
        if (tid < 16) {
            comb_out[(size_t)m * 16 + tid] = p;
        }
    }
}

__global__ void sm70_ds41_mhc_pre_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ hyper_in,
    const float* __restrict__ pre_w,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_norm,
    int32_t M, int32_t H, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* pw = pre_w + (size_t)m * 4;
    float pw0 = pw[0], pw1 = pw[1], pw2 = pw[2], pw3 = pw[3];
    const float* h0 = hyper_in + ((size_t)m * 4 + 0) * H;
    const float* h1 = hyper_in + ((size_t)m * 4 + 1) * H;
    const float* h2 = hyper_in + ((size_t)m * 4 + 2) * H;
    const float* h3 = hyper_in + ((size_t)m * 4 + 3) * H;
    __half* dst = out_norm + (size_t)m * H;

    __shared__ float s_wred[8];
    __shared__ float s_rstd;
    __shared__ __align__(16) float s_x[5120];

    float sum_sq = 0.0f;
    if ((H & 3) == 0 && H <= 5120) {
        int n4 = H >> 2;
        const float4* a0 = reinterpret_cast<const float4*>(h0);
        const float4* a1 = reinterpret_cast<const float4*>(h1);
        const float4* a2 = reinterpret_cast<const float4*>(h2);
        const float4* a3 = reinterpret_cast<const float4*>(h3);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < n4; i += 256) {
            float4 v0 = __ldg(a0 + i);
            float4 v1 = __ldg(a1 + i);
            float4 v2 = __ldg(a2 + i);
            float4 v3 = __ldg(a3 + i);
            float4 x;
            x.x = fmaf(pw0, v0.x, fmaf(pw1, v1.x, fmaf(pw2, v2.x, pw3 * v3.x)));
            x.y = fmaf(pw0, v0.y, fmaf(pw1, v1.y, fmaf(pw2, v2.y, pw3 * v3.y)));
            x.z = fmaf(pw0, v0.z, fmaf(pw1, v1.z, fmaf(pw2, v2.z, pw3 * v3.z)));
            x.w = fmaf(pw0, v0.w, fmaf(pw1, v1.w, fmaf(pw2, v2.w, pw3 * v3.w)));
            sx4[i] = x;
            sum_sq = fmaf(x.x, x.x, sum_sq);
            sum_sq = fmaf(x.y, x.y, sum_sq);
            sum_sq = fmaf(x.z, x.z, sum_sq);
            sum_sq = fmaf(x.w, x.w, sum_sq);
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            float x = fmaf(pw0, h0[d], fmaf(pw1, h1[d], fmaf(pw2, h2[d], pw3 * h3[d])));
            if (d < 5120) s_x[d] = x;
            sum_sq = fmaf(x, x, sum_sq);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) s_wred[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wred[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;

    if ((H & 3) == 0 && H <= 5120) {
        int n4 = H >> 2;
        const float4* sx4 = reinterpret_cast<const float4*>(s_x);
        const __half2* nw2 = reinterpret_cast<const __half2*>(norm_w);
        __half2* dst2 = reinterpret_cast<__half2*>(dst);
        for (int i = tid; i < n4; i += 256) {
            float4 x = sx4[i];
            float2 w01 = __half22float2(__ldg(nw2 + i * 2));
            float2 w23 = __half22float2(__ldg(nw2 + i * 2 + 1));
            dst2[i * 2]     = __floats2half2_rn(x.x * rstd * w01.x, x.y * rstd * w01.y);
            dst2[i * 2 + 1] = __floats2half2_rn(x.z * rstd * w23.x, x.w * rstd * w23.y);
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            float x = (d < 5120) ? s_x[d] : fmaf(pw0, h0[d], fmaf(pw1, h1[d], fmaf(pw2, h2[d], pw3 * h3[d])));
            dst[d] = __float2half(x * rstd * __half2float(norm_w[d]));
        }
    }
}

__global__ void sm70_ds41_mhc_post_combine_f32_vec4_kernel(
    const float* __restrict__ res_in,
    const __half* __restrict__ branch_y,
    const __half* __restrict__ branch_y2,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_4x4,
    float* __restrict__ hyper_out,
    int32_t M, int32_t H
) {
    int m = blockIdx.y;
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = H >> 2;
    if (m >= M || col4 >= n4) return;

    const float4* r0 = reinterpret_cast<const float4*>(res_in + ((size_t)m * 4 + 0) * H);
    const float4* r1 = reinterpret_cast<const float4*>(res_in + ((size_t)m * 4 + 1) * H);
    const float4* r2 = reinterpret_cast<const float4*>(res_in + ((size_t)m * 4 + 2) * H);
    const float4* r3 = reinterpret_cast<const float4*>(res_in + ((size_t)m * 4 + 3) * H);
    float4 x0 = r0[col4], x1 = r1[col4], x2 = r2[col4], x3 = r3[col4];

    const __half2* by = reinterpret_cast<const __half2*>(branch_y + (size_t)m * H);
    float2 y01 = __half22float2(by[col4 * 2]);
    float2 y23 = __half22float2(by[col4 * 2 + 1]);
    if (branch_y2 != nullptr) {
        const __half2* by2 = reinterpret_cast<const __half2*>(branch_y2 + (size_t)m * H);
        float2 z01 = __half22float2(by2[col4 * 2]);
        float2 z23 = __half22float2(by2[col4 * 2 + 1]);
        y01.x += z01.x; y01.y += z01.y;
        y23.x += z23.x; y23.y += z23.y;
    }
    const float* pw = post_w + (size_t)m * 4;
    const float* C  = comb_4x4 + (size_t)m * 16;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float p = pw[s];
        float c0 = C[0 * 4 + s], c1 = C[1 * 4 + s], c2 = C[2 * 4 + s], c3 = C[3 * 4 + s];
        float4 o;
        o.x = fmaf(p, y01.x, fmaf(c0, x0.x, fmaf(c1, x1.x, fmaf(c2, x2.x, c3 * x3.x))));
        o.y = fmaf(p, y01.y, fmaf(c0, x0.y, fmaf(c1, x1.y, fmaf(c2, x2.y, c3 * x3.y))));
        o.z = fmaf(p, y23.x, fmaf(c0, x0.z, fmaf(c1, x1.z, fmaf(c2, x2.z, c3 * x3.z))));
        o.w = fmaf(p, y23.y, fmaf(c0, x0.w, fmaf(c1, x1.w, fmaf(c2, x2.w, c3 * x3.w))));
        float4* dst = reinterpret_cast<float4*>(hyper_out + ((size_t)m * 4 + s) * H);
        dst[col4] = o;
    }
}

__global__ void sm70_ds41_mhc_post_combine_f32_scalar_kernel(
    const float* __restrict__ res_in,
    const __half* __restrict__ branch_y,
    const __half* __restrict__ branch_y2,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_4x4,
    float* __restrict__ hyper_out,
    int32_t M, int32_t H
) {
    int m = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= H) return;
    size_t base = (size_t)m * 4 * H + col;
    float x0 = res_in[base + 0 * (size_t)H];
    float x1 = res_in[base + 1 * (size_t)H];
    float x2 = res_in[base + 2 * (size_t)H];
    float x3 = res_in[base + 3 * (size_t)H];
    float y = __half2float(branch_y[(size_t)m * H + col]);
    if (branch_y2 != nullptr) y += __half2float(branch_y2[(size_t)m * H + col]);
    const float* pw = post_w + (size_t)m * 4;
    const float* C  = comb_4x4 + (size_t)m * 16;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hyper_out[base + (size_t)s * H] = pw[s] * y
            + C[0 * 4 + s] * x0 + C[1 * 4 + s] * x1 + C[2 * 4 + s] * x2 + C[3 * 4 + s] * x3;
    }
}

extern "C" {

v100_status_t v100_sm70_ds41_replicate_hc_f16_to_f32(
    const void* x_f16, float* hyper_out_f32, int32_t M, int32_t hc, int32_t H, void* st
) {
    if (M <= 0 || hc <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * hc * H;
    sm70_ds41_replicate_hc_f16_to_f32_kernel<<<(int)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, hyper_out_f32, M, hc, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_engram_gate_add_f32(
    const float* h_in_f32, const void* key_in_f16, const void* val_in_f16,
    const float* q_norm_w, const float* k_norm_w, float* h_out_f32,
    int32_t M, int32_t H, float rms_eps, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    dim3 g(4, M);
    sm70_ds41_engram_gate_add_f32_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        h_in_f32, (const __half*)key_in_f16, (const __half*)val_in_f16,
        q_norm_w, k_norm_w, h_out_f32, M, H, rms_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_compute_coeff_f32(
    const float* hyper_in_f32, const float* fn_24, const float* scale_3, const float* base_24,
    float* pre_out, float* post_out, float* comb_out,
    int32_t M, int32_t H, int32_t sinkhorn_iters, float rms_eps, float hc_eps, void* st
) {
    if (M <= 0 || H <= 0 || sinkhorn_iters <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_mhc_compute_coeff_f32_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        hyper_in_f32, fn_24, scale_3, base_24, pre_out, post_out, comb_out,
        M, H, sinkhorn_iters, rms_eps, hc_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_pre_rmsnorm_f32_to_f16(
    const float* hyper_in_f32, const float* pre_w, const void* norm_w_f16,
    void* out_norm_f16, int32_t M, int32_t H, float eps, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_mhc_pre_rmsnorm_f32_to_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        hyper_in_f32, pre_w, (const __half*)norm_w_f16, (__half*)out_norm_f16, M, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_mhc_post_combine_f32(
    const float* res_in_f32, const void* branch_y_f16, const void* branch_y2_f16,
    const float* post_w, const float* comb_4x4, float* hyper_out_f32,
    int32_t M, int32_t H, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    if ((H & 3) == 0) {
        int n4 = H >> 2;
        dim3 g((n4 + 255) / 256, M);
        sm70_ds41_mhc_post_combine_f32_vec4_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            res_in_f32, (const __half*)branch_y_f16, (const __half*)branch_y2_f16,
            post_w, comb_4x4, hyper_out_f32, M, H);
    } else {
        dim3 g((H + 255) / 256, M);
        sm70_ds41_mhc_post_combine_f32_scalar_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            res_in_f32, (const __half*)branch_y_f16, (const __half*)branch_y2_f16,
            post_w, comb_4x4, hyper_out_f32, M, H);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

/* ==========================================================================
   [STAGE 4] V100 sm_70 Decode Fast-Path Kernels (128-bit uint4 16xFP8 GEMV,
   Fused Shared Gate+Up+SwiGLU, 4-Token Batched CSA2 Attn, GPU Top-5)
   ========================================================================== */
__device__ __forceinline__ float ds41_fp8x16_dot_f16x16_ptx(
    uint4 w16, uint4 x_lo, uint4 x_hi
) {
    __half2 u01, u23;
    float d = 0.0f;
    #define DS41_S4_DOT4(W32, X0, X1) do { \
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx((W32), u01, u23); \
        float2 wf01 = __half22float2(u01); \
        float2 wf23 = __half22float2(u23); \
        uint32_t _a = (X0), _b = (X1); \
        float2 xf01 = __half22float2(*reinterpret_cast<const __half2*>(&_a)); \
        float2 xf23 = __half22float2(*reinterpret_cast<const __half2*>(&_b)); \
        d = fmaf(wf01.x, xf01.x, fmaf(wf01.y, xf01.y, fmaf(wf23.x, xf23.x, fmaf(wf23.y, xf23.y, d)))); \
    } while (0)
    DS41_S4_DOT4(w16.x, x_lo.x, x_lo.y);
    DS41_S4_DOT4(w16.y, x_lo.z, x_lo.w);
    DS41_S4_DOT4(w16.z, x_hi.x, x_hi.y);
    DS41_S4_DOT4(w16.w, x_hi.z, x_hi.w);
    #undef DS41_S4_DOT4
    return d;
}

template <bool ADD_INPLACE>
__global__ void sm70_ds41_fp8_e8m0_gemv_m1_u4_1row_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t N, int32_t K, int32_t blk_n_shift, int32_t blk_k_shift
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x;
    int K16 = K >> 4;
    int sk = K >> blk_k_shift;
    const uint4* wv = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
    const uint8_t* srow = sc_u8 + (size_t)(row >> blk_n_shift) * sk;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 w16 = __ldg(wv + k16);
        uint4 x_lo = __ldg(xv + (k16 << 1));
        uint4 x_hi = __ldg(xv + (k16 << 1) + 1);
        float sc256 = ds41_e8m0_to_f32(__ldg(srow + ((k16 << 4) >> blk_k_shift))) * 256.0f;
        acc = fmaf(ds41_fp8x16_dot_f16x16_ptx(w16, x_lo, x_hi), sc256, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        if (ADD_INPLACE) y[row] = __float2half(__half2float(y[row]) + acc);
        else y[row] = __float2half(acc);
    }
}

template <bool ADD_INPLACE>
__global__ void sm70_ds41_fp8_e8m0_gemv_m1_u4_2row_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t N, int32_t K, int32_t blk_n_shift, int32_t blk_k_shift
) {
    int row0 = (blockIdx.x * blockDim.y + threadIdx.y) << 1;
    if (row0 >= N) return;
    int lane = threadIdx.x;
    int K16 = K >> 4;
    int sk = K >> blk_k_shift;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row0 * K);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)(row0 + 1) * K);
    const uint8_t* srow = sc_u8 + (size_t)(row0 >> blk_n_shift) * sk;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 w0 = __ldg(wv0 + k16);
        uint4 w1 = __ldg(wv1 + k16);
        uint4 x_lo = __ldg(xv + (k16 << 1));
        uint4 x_hi = __ldg(xv + (k16 << 1) + 1);
        float sc256 = ds41_e8m0_to_f32(__ldg(srow + ((k16 << 4) >> blk_k_shift))) * 256.0f;
        acc0 = fmaf(ds41_fp8x16_dot_f16x16_ptx(w0, x_lo, x_hi), sc256, acc0);
        acc1 = fmaf(ds41_fp8x16_dot_f16x16_ptx(w1, x_lo, x_hi), sc256, acc1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    if (lane == 0) {
        if (ADD_INPLACE) {
            y[row0]     = __float2half(__half2float(y[row0]) + acc0);
            y[row0 + 1] = __float2half(__half2float(y[row0 + 1]) + acc1);
        } else {
            y[row0]     = __float2half(acc0);
            y[row0 + 1] = __float2half(acc1);
        }
    }
}

__global__ void sm70_ds41_grouped_fp8_e8m0_gemv_m1_u4_2row_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n_shift, int32_t blk_k_shift
) {
    int total_n = groups * n_per_g;
    int row0 = (blockIdx.x * blockDim.y + threadIdx.y) << 1;
    if (row0 >= total_n) return;
    int g = row0 / n_per_g;
    int lane = threadIdx.x;
    int K16 = k_per_g >> 4;
    int sk = k_per_g >> blk_k_shift;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row0 * k_per_g);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)(row0 + 1) * k_per_g);
    const uint8_t* srow = sc_u8 + (size_t)(row0 >> blk_n_shift) * sk;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)g * k_per_g);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 w0 = __ldg(wv0 + k16);
        uint4 w1 = __ldg(wv1 + k16);
        uint4 x_lo = __ldg(xv + (k16 << 1));
        uint4 x_hi = __ldg(xv + (k16 << 1) + 1);
        float sc256 = ds41_e8m0_to_f32(__ldg(srow + ((k16 << 4) >> blk_k_shift))) * 256.0f;
        acc0 = fmaf(ds41_fp8x16_dot_f16x16_ptx(w0, x_lo, x_hi), sc256, acc0);
        acc1 = fmaf(ds41_fp8x16_dot_f16x16_ptx(w1, x_lo, x_hi), sc256, acc1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    if (lane == 0) {
        y[row0]     = __float2half(acc0);
        y[row0 + 1] = __float2half(acc1);
    }
}

__global__ void sm70_ds41_shared_gate_up_swiglu_m1_u4_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w1_fp8, const uint8_t* __restrict__ sc1_u8,
    const uint8_t* __restrict__ w3_fp8, const uint8_t* __restrict__ sc3_u8,
    __half* __restrict__ out_f16,
    int32_t N, int32_t K, int32_t blk_n_shift, int32_t blk_k_shift, float clamp_lim
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x;
    int K16 = K >> 4;
    int sk = K >> blk_k_shift;
    const uint4* w1v = reinterpret_cast<const uint4*>(w1_fp8 + (size_t)row * K);
    const uint4* w3v = reinterpret_cast<const uint4*>(w3_fp8 + (size_t)row * K);
    const uint8_t* s1row = sc1_u8 + (size_t)(row >> blk_n_shift) * sk;
    const uint8_t* s3row = sc3_u8 + (size_t)(row >> blk_n_shift) * sk;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float ag = 0.0f, au = 0.0f;
    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 x_lo = __ldg(xv + (k16 << 1));
        uint4 x_hi = __ldg(xv + (k16 << 1) + 1);
        uint4 wg = __ldg(w1v + k16);
        uint4 wu = __ldg(w3v + k16);
        int sb = (k16 << 4) >> blk_k_shift;
        float sc1 = ds41_e8m0_to_f32(__ldg(s1row + sb)) * 256.0f;
        float sc3 = ds41_e8m0_to_f32(__ldg(s3row + sb)) * 256.0f;
        ag = fmaf(ds41_fp8x16_dot_f16x16_ptx(wg, x_lo, x_hi), sc1, ag);
        au = fmaf(ds41_fp8x16_dot_f16x16_ptx(wu, x_lo, x_hi), sc3, au);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag += __shfl_down_sync(0xffffffff, ag, off);
        au += __shfl_down_sync(0xffffffff, au, off);
    }
    if (lane == 0) {
        if (clamp_lim > 0.0f) {
            ag = fminf(ag, clamp_lim);
            au = fmaxf(fminf(au, clamp_lim), -clamp_lim);
        }
        out_f16[row] = __float2half((ag / (1.0f + __expf(-ag))) * au);
    }
}

__global__ void sm70_ds41_csa2_sparse_attn_causal_fp4kv_v2_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv_ring,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_sc,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ attn_sink,
    const float* __restrict__ inv_cos,
    const float* __restrict__ inv_sin,
    const int32_t* __restrict__ pos_ids,
    __half* __restrict__ out,
    int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap,
    int32_t rope_dim, float sm_scale
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= n_heads || m >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = tid << 1;
    int d1 = d0 + 1;
    const __half* qrow = q + ((size_t)m * n_heads + h) * D;
    float q0 = 0.0f, q1 = 0.0f;
    if (d1 < D && (((uintptr_t)qrow & 3) == 0)) {
        float2 qf = __half22float2(reinterpret_cast<const __half2*>(qrow)[tid]);
        q0 = qf.x; q1 = qf.y;
    } else {
        if (d0 < D) q0 = __half2float(qrow[d0]);
        if (d1 < D) q1 = __half2float(qrow[d1]);
    }
    float sink_v = attn_sink ? attn_sink[h] : -1e30f;
    float m_val = fmaxf(sink_v, -1e30f);
    float l_val = attn_sink ? __expf(sink_v - m_val) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    __shared__ float s_wred4[8][4];
    __shared__ float s_dot4[4];
    __shared__ float s_tail[128];

    auto step_kv = [&](float v0, float v1) {
        float p = q0 * v0 + q1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffff, p, off);
        if (lane == 0) s_wred4[wid][0] = p;
        __syncthreads();
        if (tid == 0) {
            float s = s_wred4[0][0] + s_wred4[1][0] + s_wred4[2][0] + s_wred4[3][0]
                    + s_wred4[4][0] + s_wred4[5][0] + s_wred4[6][0] + s_wred4[7][0];
            s_dot4[0] = s * sm_scale;
        }
        __syncthreads();
        float sc_logit = s_dot4[0];
        float m_new = fmaxf(m_val, sc_logit);
        float alpha = __expf(m_val - m_new);
        float beta  = __expf(sc_logit - m_new);
        acc0 = fmaf(acc0, alpha, beta * v0);
        acc1 = fmaf(acc1, alpha, beta * v1);
        l_val = fmaf(l_val, alpha, beta);
        m_val = m_new;
    };

    auto step_kv4 = [&](
        float v0_0, float v1_0, float v0_1, float v1_1,
        float v0_2, float v1_2, float v0_3, float v1_3
    ) {
        float p0 = q0 * v0_0 + q1 * v1_0;
        float p1 = q0 * v0_1 + q1 * v1_1;
        float p2 = q0 * v0_2 + q1 * v1_2;
        float p3 = q0 * v0_3 + q1 * v1_3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_down_sync(0xffffffff, p0, off);
            p1 += __shfl_down_sync(0xffffffff, p1, off);
            p2 += __shfl_down_sync(0xffffffff, p2, off);
            p3 += __shfl_down_sync(0xffffffff, p3, off);
        }
        if (lane == 0) {
            s_wred4[wid][0] = p0; s_wred4[wid][1] = p1;
            s_wred4[wid][2] = p2; s_wred4[wid][3] = p3;
        }
        __syncthreads();
        if (tid < 4) {
            float s = s_wred4[0][tid] + s_wred4[1][tid] + s_wred4[2][tid] + s_wred4[3][tid]
                    + s_wred4[4][tid] + s_wred4[5][tid] + s_wred4[6][tid] + s_wred4[7][tid];
            s_dot4[tid] = s * sm_scale;
        }
        __syncthreads();
        float l0 = s_dot4[0], l1 = s_dot4[1], l2 = s_dot4[2], l3 = s_dot4[3];
        float m_new = fmaxf(m_val, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        float alpha = __expf(m_val - m_new);
        float b0 = __expf(l0 - m_new), b1 = __expf(l1 - m_new), b2 = __expf(l2 - m_new), b3 = __expf(l3 - m_new);
        acc0 = fmaf(acc0, alpha, fmaf(b0, v0_0, fmaf(b1, v0_1, fmaf(b2, v0_2, b3 * v0_3))));
        acc1 = fmaf(acc1, alpha, fmaf(b0, v1_0, fmaf(b1, v1_1, fmaf(b2, v1_2, b3 * v1_3))));
        l_val = fmaf(l_val, alpha, (b0 + b1) + (b2 + b3));
        m_val = m_new;
    };

    auto load_fp4 = [&](int cid, int half_d, int n_sc, float& v0, float& v1) {
        const uint8_t* cfp = comp_fp4 + (size_t)cid * half_d;
        const uint8_t* csc = comp_sc + (size_t)cid * n_sc;
        if (d1 < D) {
            __half2 vh = ds41_fp4_byte_to_h2_ptx((uint32_t)__ldg(cfp + tid));
            float sc = ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
            float2 vf = __half22float2(vh);
            v0 = vf.x * sc; v1 = vf.y * sc;
        } else if (d0 < D) {
            uint8_t pk = __ldg(cfp + tid);
            v0 = ds41_fp4_e2m1_dequant(pk & 0xFu) * ds41_fp8_e4m3_to_f32(__ldg(csc + (tid >> 3)));
            v1 = 0.0f;
        } else { v0 = 0.0f; v1 = 0.0f; }
    };

    if (comp_fp4 && comp_sc && sel_idx && max_sel > 0) {
        const int32_t* srow = sel_idx + (size_t)m * max_sel;
        int half_d = D >> 1;
        int n_sc = D >> 4;
        int cids[4]; int cnt = 0;
        for (int j = 0; j < max_sel; ++j) {
            int cid = srow[j];
            if (cid < 0) continue;
            cids[cnt++] = cid;
            if (cnt == 4) {
                float a0, b0, a1, b1, a2, b2, a3, b3;
                load_fp4(cids[0], half_d, n_sc, a0, b0);
                load_fp4(cids[1], half_d, n_sc, a1, b1);
                load_fp4(cids[2], half_d, n_sc, a2, b2);
                load_fp4(cids[3], half_d, n_sc, a3, b3);
                step_kv4(a0, b0, a1, b1, a2, b2, a3, b3);
                cnt = 0;
            }
        }
        for (int k = 0; k < cnt; ++k) {
            float v0, v1;
            load_fp4(cids[k], half_d, n_sc, v0, v1);
            step_kv(v0, v1);
        }
    }

    int pos = pos_ids[m];
    if (win_kv_ring && sliding_window > 0 && win_ring_cap > 0) {
        int w_begin = pos - sliding_window + 1;
        if (w_begin < 0) w_begin = 0;
        bool h2_ok = (d1 < D) && (((uintptr_t)win_kv_ring & 3) == 0) && ((D & 1) == 0);
        auto load_win = [&](int p, float& v0, float& v1) {
            int slot = p % win_ring_cap;
            const __half* kvrow = win_kv_ring + (size_t)slot * D;
            if (h2_ok) {
                float2 vf = __half22float2(__ldg(reinterpret_cast<const __half2*>(kvrow) + tid));
                v0 = vf.x; v1 = vf.y;
            } else {
                v0 = (d0 < D) ? __half2float(kvrow[d0]) : 0.0f;
                v1 = (d1 < D) ? __half2float(kvrow[d1]) : 0.0f;
            }
        };
        int p = w_begin;
        for (; p + 3 <= pos; p += 4) {
            float a0, b0, a1, b1, a2, b2, a3, b3;
            load_win(p + 0, a0, b0);
            load_win(p + 1, a1, b1);
            load_win(p + 2, a2, b2);
            load_win(p + 3, a3, b3);
            step_kv4(a0, b0, a1, b1, a2, b2, a3, b3);
        }
        for (; p <= pos; ++p) {
            float v0, v1;
            load_win(p, v0, v1);
            step_kv(v0, v1);
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float o0 = acc0 * inv_l;
    float o1 = acc1 * inv_l;
    if (inv_cos && inv_sin && rope_dim > 0 && rope_dim <= 128 && rope_dim <= D) {
        int tail0 = D - rope_dim;
        if (d0 >= tail0 && d0 < D) s_tail[d0 - tail0] = o0;
        if (d1 >= tail0 && d1 < D) s_tail[d1 - tail0] = o1;
        __syncthreads();
        int half_r = rope_dim >> 1;
        if (tid < half_r) {
            float c = inv_cos[(size_t)pos * half_r + tid];
            float s = inv_sin[(size_t)pos * half_r + tid];
            float x0 = s_tail[tid * 2];
            float x1 = s_tail[tid * 2 + 1];
            s_tail[tid * 2]     = x0 * c + x1 * s;
            s_tail[tid * 2 + 1] = -x0 * s + x1 * c;
        }
        __syncthreads();
        if (d0 >= tail0 && d0 < D) o0 = s_tail[d0 - tail0];
        if (d1 >= tail0 && d1 < D) o1 = s_tail[d1 - tail0];
    }
    __half* orow = out + ((size_t)m * n_heads + h) * D;
    if (d1 < D && (((uintptr_t)orow & 3) == 0)) {
        reinterpret_cast<__half2*>(orow)[tid] = __floats2half2_rn(o0, o1);
    } else {
        if (d0 < D) orow[d0] = __float2half(o0);
        if (d1 < D) orow[d1] = __float2half(o1);
    }
}

__device__ __forceinline__ void ds41_top5_insert(float tv[5], int32_t ti[5], float val, int32_t idx) {
    if (!(val > tv[4])) return;
    int pos = 4;
    #pragma unroll
    for (int k = 3; k >= 0; --k) {
        if (val > tv[k]) {
            tv[k + 1] = tv[k];
            ti[k + 1] = ti[k];
            pos = k;
        }
    }
    tv[pos] = val;
    ti[pos] = idx;
}

__global__ void sm70_ds41_top5_f32_kernel(
    const float* __restrict__ logits, int32_t N, int32_t id_offset,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals, uint32_t* __restrict__ out_bad
) {
    int tid = threadIdx.x;
    float tv[5] = {-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f};
    int32_t ti[5] = {-1, -1, -1, -1, -1};
    uint32_t bad = 0;
    for (int i = tid; i < N; i += 256) {
        float v = __ldg(logits + i);
        if (!isfinite(v)) { bad += 1; continue; }
        ds41_top5_insert(tv, ti, v, id_offset + i);
    }
    __shared__ float sv[256 * 5];
    __shared__ int32_t si[256 * 5];
    __shared__ uint32_t sbad[256];
    #pragma unroll
    for (int k = 0; k < 5; ++k) { sv[tid * 5 + k] = tv[k]; si[tid * 5 + k] = ti[k]; }
    sbad[tid] = bad;
    __syncthreads();
    if (tid < 32) {
        uint32_t bsum = sbad[tid];
        for (int g = 1; g < 8; ++g) {
            int o = (tid + g * 32) * 5;
            bsum += sbad[tid + g * 32];
            #pragma unroll
            for (int k = 0; k < 5; ++k) ds41_top5_insert(tv, ti, sv[o + k], si[o + k]);
        }
        #pragma unroll
        for (int k = 0; k < 5; ++k) { sv[tid * 5 + k] = tv[k]; si[tid * 5 + k] = ti[k]; }
        sbad[tid] = bsum;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t btot = sbad[0];
        for (int r = 1; r < 32; ++r) {
            btot += sbad[r];
            #pragma unroll
            for (int k = 0; k < 5; ++k) ds41_top5_insert(tv, ti, sv[r * 5 + k], si[r * 5 + k]);
        }
        #pragma unroll
        for (int k = 0; k < 5; ++k) { out_ids[k] = ti[k]; out_vals[k] = tv[k]; }
        out_bad[0] = btot;
    }
}

extern "C" {

v100_status_t v100_sm70_ds41_fp8_e8m0_gemv_fast_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y,
    int32_t M, int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, int32_t add_inplace, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    bool p2_k = (blk_k >= 16) && ((blk_k & (blk_k - 1)) == 0);
    bool p2_n = (blk_n >= 1) && ((blk_n & (blk_n - 1)) == 0);
    if (M == 1 && p2_k && p2_n && ((K & 15) == 0) && (((uintptr_t)w_fp8 & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
        int bns = __builtin_ctz((unsigned int)blk_n);
        int bks = __builtin_ctz((unsigned int)blk_k);
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        if (N >= 1024 && (N & 1) == 0 && blk_n >= 2) {
            dim3 b(32, 4);
            dim3 g(((N >> 1) + 3) / 4);
            if (add_inplace) sm70_ds41_fp8_e8m0_gemv_m1_u4_2row_kernel<true><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks);
            else             sm70_ds41_fp8_e8m0_gemv_m1_u4_2row_kernel<false><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks);
        } else {
            int wy = (N <= 1024) ? 2 : 4;
            dim3 b(32, wy);
            dim3 g((N + wy - 1) / wy);
            if (add_inplace) sm70_ds41_fp8_e8m0_gemv_m1_u4_1row_kernel<true><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks);
            else             sm70_ds41_fp8_e8m0_gemv_m1_u4_1row_kernel<false><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (add_inplace) return V100_ERR_INVALID_ARG;
    return v100_sm70_ds41_fp8_e8m0_gemv_f16(x, w_fp8, sc_u8, y, M, N, K, blk_n, blk_k, st);
}

v100_status_t v100_sm70_ds41_grouped_fp8_e8m0_gemv_fast_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y,
    int32_t M, int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n, int32_t blk_k, void* st
) {
    if (M <= 0 || groups <= 0 || n_per_g <= 0 || k_per_g <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    bool p2_k = (blk_k >= 16) && ((blk_k & (blk_k - 1)) == 0);
    bool p2_n = (blk_n >= 2) && ((blk_n & (blk_n - 1)) == 0);
    if (M == 1 && p2_k && p2_n && ((n_per_g & 1) == 0) && ((k_per_g & 15) == 0) && (((uintptr_t)w_fp8 & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
        int bns = __builtin_ctz((unsigned int)blk_n);
        int bks = __builtin_ctz((unsigned int)blk_k);
        int total_n = groups * n_per_g;
        dim3 b(32, 4);
        dim3 g(((total_n >> 1) + 3) / 4);
        sm70_ds41_grouped_fp8_e8m0_gemv_m1_u4_2row_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)x, w_fp8, sc_u8, (__half*)y, groups, n_per_g, k_per_g, bns, bks);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    return v100_sm70_ds41_grouped_fp8_e8m0_gemv_f16(x, w_fp8, sc_u8, y, M, groups, n_per_g, k_per_g, blk_n, blk_k, st);
}

v100_status_t v100_sm70_ds41_shared_gate_up_swiglu_f16(
    const void* x, const uint8_t* w1_fp8, const uint8_t* sc1_u8,
    const uint8_t* w3_fp8, const uint8_t* sc3_u8, void* out_f16,
    int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, float clamp_lim, void* st
) {
    if (N <= 0 || K <= 0 || (K & 15) != 0 || blk_k < 16 || (blk_k & (blk_k - 1)) != 0 || blk_n <= 0 || (blk_n & (blk_n - 1)) != 0)
        return V100_ERR_INVALID_ARG;
    int bns = __builtin_ctz((unsigned int)blk_n);
    int bks = __builtin_ctz((unsigned int)blk_k);
    int wy = (N <= 1024) ? 2 : 4;
    dim3 b(32, wy);
    dim3 g((N + wy - 1) / wy);
    sm70_ds41_shared_gate_up_swiglu_m1_u4_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, w1_fp8, sc1_u8, w3_fp8, sc3_u8, (__half*)out_f16, N, K, bns, bks, clamp_lim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_csa2_sparse_attn_causal_fp4kv_v2_f16(
    const void* q, const void* win_kv_ring, const uint8_t* comp_fp4, const uint8_t* comp_sc,
    const int32_t* sel_idx, const float* attn_sink,
    const float* inv_cos, const float* inv_sin, const int32_t* pos_ids,
    void* out, int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap, int32_t rope_dim, float sm_scale, void* st
) {
    if (M <= 0 || n_heads <= 0 || D <= 0 || D > 512 || (D & 15) != 0) return V100_ERR_INVALID_ARG;
    dim3 g(n_heads, M);
    sm70_ds41_csa2_sparse_attn_causal_fp4kv_v2_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)win_kv_ring, comp_fp4, comp_sc, sel_idx, attn_sink,
        inv_cos, inv_sin, pos_ids, (__half*)out, M, n_heads, D, max_sel, sliding_window, win_ring_cap, rope_dim, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_top5_f32(
    const float* logits, int32_t N, int32_t id_offset,
    int32_t* out_ids, float* out_vals, uint32_t* out_bad, void* st
) {
    if (N <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_top5_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits, N, id_offset, out_ids, out_vals, out_bad);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}


static __device__ __forceinline__ float2 ds41_ptx_fp4x2_to_f2(uint8_t pk, float sc) {
    float2 vf = __half22float2(ds41_fp4_byte_to_h2_ptx((uint32_t)pk));
    return make_float2(vf.x * sc, vf.y * sc);
}
/* ==========================================================================
   Stage 5: Tensor Core FP8/FP16 Prefill + Multi-M (2..8) FP8 + CSA2 Split-K
            + Dynamic-Pos/Seq CUDA Graph Helpers + Cross-GPU cudaEvent
   ========================================================================== */
#include <cublas_v2.h>

static cublasHandle_t s_ds41_cublas[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static std::mutex s_ds41_cublas_mtx;

static inline cublasHandle_t ds41_get_cublas(int dev, cudaStream_t cst) {
    if (dev < 0 || dev >= 8) return nullptr;
    if (!s_ds41_cublas[dev]) {
        std::lock_guard<std::mutex> lk(s_ds41_cublas_mtx);
        if (!s_ds41_cublas[dev]) {
            cublasHandle_t nh = nullptr;
            if (cublasCreate(&nh) != CUBLAS_STATUS_SUCCESS) return nullptr;
            cublasSetMathMode(nh, CUBLAS_TENSOR_OP_MATH);
            s_ds41_cublas[dev] = nh;
        }
    }
    cublasSetStream(s_ds41_cublas[dev], cst);
    return s_ds41_cublas[dev];
}

/* 1) Multi-M (M=2..8) uint4 16xFP8 GEMV: loads weight ONCE, dots M tokens in registers */
template <int M_CONST, bool ADD_INPLACE>
__global__ void sm70_ds41_fp8_e8m0_gemv_multim_u4_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t N, int32_t K, int32_t blk_n_shift, int32_t blk_k_shift
) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int k_blks = K >> blk_k_shift;
    const uint8_t* sc_row = sc_u8 + (size_t)(row >> blk_n_shift) * k_blks;
    const uint4* w4_row = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
    const int k_u4 = K >> 4;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int k4 = lane; k4 < k_u4; k4 += 32) {
        const int k = k4 << 4;
        const uint4 wq = __ldg(w4_row + k4);
        const float sc256 = ds41_e8m0_to_f32(__ldg(sc_row + (k >> blk_k_shift))) * 256.0f;
        __half2 u0, u1, u2, u3, u4, u5, u6, u7;
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.x, u0, u1);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.y, u2, u3);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.z, u4, u5);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.w, u6, u7);
        const float2 w0 = __half22float2(u0), w1 = __half22float2(u1);
        const float2 w2 = __half22float2(u2), w3 = __half22float2(u3);
        const float2 w4 = __half22float2(u4), w5 = __half22float2(u5);
        const float2 w6 = __half22float2(u6), w7 = __half22float2(u7);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x + (size_t)m * K + k);
            const uint4 xq0 = __ldg(xm + 0);
            const uint4 xq1 = __ldg(xm + 1);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xq0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xq1);
            float2 x0 = __half22float2(xh0[0]), x1 = __half22float2(xh0[1]);
            float2 x2 = __half22float2(xh0[2]), x3 = __half22float2(xh0[3]);
            float2 x4 = __half22float2(xh1[0]), x5 = __half22float2(xh1[1]);
            float2 x6 = __half22float2(xh1[2]), x7 = __half22float2(xh1[3]);
            float d = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                      fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y,
                      fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w5.x, x5.x, fmaf(w5.y, x5.y,
                      fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, fmaf(w7.x, x7.x, w7.y * x7.y)))))))))))))));
            acc[m] = fmaf(d, sc256, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
        if (lane == 0) {
            float v = acc[m];
            if (ADD_INPLACE) v += __half2float(y[(size_t)m * N + row]);
            y[(size_t)m * N + row] = __float2half(v);
        }
    }
}

template <int M_CONST>
__global__ void sm70_ds41_grouped_fp8_e8m0_gemv_multim_u4_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_u8,
    __half* __restrict__ y,
    int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n_shift, int32_t blk_k_shift
) {
    const int lane = threadIdx.x;
    const int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_n = groups * n_per_g;
    if (g_row >= total_n) return;
    const int g = g_row / n_per_g;
    const int nr = g_row - g * n_per_g;
    const int k_blks = k_per_g >> blk_k_shift;
    const uint8_t* sc_row = sc_u8 + (size_t)(g_row >> blk_n_shift) * k_blks;
    const uint4* w4_row = reinterpret_cast<const uint4*>(w_fp8 + (size_t)g_row * k_per_g);
    const int k_u4 = k_per_g >> 4;
    const int x_stride = groups * k_per_g;
    const int y_stride = groups * n_per_g;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int k4 = lane; k4 < k_u4; k4 += 32) {
        const int k = k4 << 4;
        const uint4 wq = __ldg(w4_row + k4);
        const float sc256 = ds41_e8m0_to_f32(__ldg(sc_row + (k >> blk_k_shift))) * 256.0f;
        __half2 u0, u1, u2, u3, u4, u5, u6, u7;
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.x, u0, u1);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.y, u2, u3);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.z, u4, u5);
        ds41_fp8x4_e4m3_to_biased_h2x2_ptx(wq.w, u6, u7);
        const float2 w0 = __half22float2(u0), w1 = __half22float2(u1);
        const float2 w2 = __half22float2(u2), w3 = __half22float2(u3);
        const float2 w4 = __half22float2(u4), w5 = __half22float2(u5);
        const float2 w6 = __half22float2(u6), w7 = __half22float2(u7);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x + (size_t)m * x_stride + (size_t)g * k_per_g + k);
            const uint4 xq0 = __ldg(xm + 0);
            const uint4 xq1 = __ldg(xm + 1);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xq0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xq1);
            float2 x0 = __half22float2(xh0[0]), x1 = __half22float2(xh0[1]);
            float2 x2 = __half22float2(xh0[2]), x3 = __half22float2(xh0[3]);
            float2 x4 = __half22float2(xh1[0]), x5 = __half22float2(xh1[1]);
            float2 x6 = __half22float2(xh1[2]), x7 = __half22float2(xh1[3]);
            float d = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                      fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y,
                      fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w5.x, x5.x, fmaf(w5.y, x5.y,
                      fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, fmaf(w7.x, x7.x, w7.y * x7.y)))))))))))))));
            acc[m] = fmaf(d, sc256, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
        if (lane == 0) {
            y[(size_t)m * y_stride + (size_t)g * n_per_g + nr] = __float2half(acc[m]);
        }
    }
}

/* 2) CSA2 Split-K 4-way sparse attention for M=1 long context (64 SM occupancy on TP4 nh=16) */
template <int SPLIT_K>
__global__ void sm70_ds41_csa2_splitk_part_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv_ring,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_sc,
    const int32_t* __restrict__ sel_idx,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ part_buf,
    int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap, float sm_scale
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int pos = pos_ids ? pos_ids[0] : 0;
    const __half* qrow = q + (size_t)h * D;
    float q0 = (d0 < D) ? __half2float(qrow[d0]) : 0.0f;
    float q1 = (d1 < D) ? __half2float(qrow[d1]) : 0.0f;

    __shared__ float s_dot[4][8];
    __shared__ float s_sc[4];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float m_val = -3.402823466e+38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    auto step_kv = [&](float v0, float v1) {
        float p = q0 * v0 + q1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffff, p, off);
        if (lane == 0) s_dot[0][warp] = p;
        __syncthreads();
        if (tid == 0) {
            float tot = s_dot[0][0]+s_dot[0][1]+s_dot[0][2]+s_dot[0][3]+s_dot[0][4]+s_dot[0][5]+s_dot[0][6]+s_dot[0][7];
            s_sc[0] = tot * sm_scale;
        }
        __syncthreads();
        float sc = s_sc[0];
        if (l_val == 0.0f) {
            m_val = sc; l_val = 1.0f; acc0 = v0; acc1 = v1;
        } else {
            float new_m = fmaxf(m_val, sc);
            float a = __expf(m_val - new_m);
            float b = __expf(sc - new_m);
            l_val = l_val * a + b;
            acc0 = acc0 * a + v0 * b;
            acc1 = acc1 * a + v1 * b;
            m_val = new_m;
        }
    };

    auto step_kv4 = [&](float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3) {
        float p0 = q0 * a0 + q1 * b0;
        float p1 = q0 * a1 + q1 * b1;
        float p2 = q0 * a2 + q1 * b2;
        float p3 = q0 * a3 + q1 * b3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_down_sync(0xffffffff, p0, off);
            p1 += __shfl_down_sync(0xffffffff, p1, off);
            p2 += __shfl_down_sync(0xffffffff, p2, off);
            p3 += __shfl_down_sync(0xffffffff, p3, off);
        }
        if (lane == 0) { s_dot[0][warp]=p0; s_dot[1][warp]=p1; s_dot[2][warp]=p2; s_dot[3][warp]=p3; }
        __syncthreads();
        if (tid < 4) {
            float tot = s_dot[tid][0]+s_dot[tid][1]+s_dot[tid][2]+s_dot[tid][3]
                      + s_dot[tid][4]+s_dot[tid][5]+s_dot[tid][6]+s_dot[tid][7];
            s_sc[tid] = tot * sm_scale;
        }
        __syncthreads();
        float sc0 = s_sc[0], sc1 = s_sc[1], sc2 = s_sc[2], sc3 = s_sc[3];
        float bm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        float new_m = (l_val == 0.0f) ? bm : fmaxf(m_val, bm);
        float oa = (l_val == 0.0f) ? 0.0f : __expf(m_val - new_m);
        float e0 = __expf(sc0 - new_m), e1 = __expf(sc1 - new_m), e2 = __expf(sc2 - new_m), e3 = __expf(sc3 - new_m);
        l_val = l_val * oa + (e0 + e1 + e2 + e3);
        acc0 = acc0 * oa + a0 * e0 + a1 * e1 + a2 * e2 + a3 * e3;
        acc1 = acc1 * oa + b0 * e0 + b1 * e1 + b2 * e2 + b3 * e3;
        m_val = new_m;
    };

    if (comp_fp4 && comp_sc && ((sel_idx && max_sel > 0) || max_sel < 0)) {
        const int eff_sel = (max_sel < 0) ? ((pos + 1) / (-max_sel)) : max_sel;
        const int s_chunk = (eff_sel + SPLIT_K - 1) / SPLIT_K;
        const int s_beg = sp * s_chunk;
        const int s_end = (s_beg + s_chunk < eff_sel) ? (s_beg + s_chunk) : eff_sel;
        const int fp4_row = D >> 1;
        const int sc_row = D >> 4;
        const int sc_off = d0 >> 4;
        auto load_comp = [&](int cid, float& v0, float& v1) {
            if (d0 < D) {
                uint8_t pk = __ldg(comp_fp4 + (size_t)cid * fp4_row + tid);
                float cs = ds41_fp8_e4m3_to_f32(__ldg(comp_sc + (size_t)cid * sc_row + sc_off));
                float2 vf = ds41_ptx_fp4x2_to_f2(pk, cs);
                v0 = vf.x; v1 = (d1 < D) ? vf.y : 0.0f;
            } else { v0 = 0.0f; v1 = 0.0f; }
        };
        int s = s_beg;
        while (s < s_end) {
            int c0 = (max_sel < 0) ? s : __ldg(sel_idx + s);
            if (c0 < 0) { ++s; continue; }
            if (s + 3 < s_end) {
                int c1 = (max_sel < 0) ? (s + 1) : __ldg(sel_idx + s + 1);
                int c2 = (max_sel < 0) ? (s + 2) : __ldg(sel_idx + s + 2);
                int c3 = (max_sel < 0) ? (s + 3) : __ldg(sel_idx + s + 3);
                if (c1 >= 0 && c2 >= 0 && c3 >= 0) {
                    float a0,b0,a1,b1,a2,b2,a3,b3;
                    load_comp(c0,a0,b0); load_comp(c1,a1,b1); load_comp(c2,a2,b2); load_comp(c3,a3,b3);
                    step_kv4(a0,b0,a1,b1,a2,b2,a3,b3);
                    s += 4; continue;
                }
            }
            float v0, v1; load_comp(c0, v0, v1); step_kv(v0, v1); ++s;
        }
    }
    if (win_kv_ring && sliding_window > 0 && win_ring_cap > 0) {
        int w_begin = pos - sliding_window + 1;
        if (w_begin < 0) w_begin = 0;
        int w_len = pos - w_begin + 1;
        int w_chunk = (w_len + SPLIT_K - 1) / SPLIT_K;
        int wb = w_begin + sp * w_chunk;
        int we = wb + w_chunk;
        if (we > pos + 1) we = pos + 1;
        bool h2_ok = (d1 < D) && (((uintptr_t)win_kv_ring & 3) == 0) && ((D & 1) == 0);
        auto load_win = [&](int p, float& v0, float& v1) {
            int slot = p % win_ring_cap;
            const __half* kvrow = win_kv_ring + (size_t)slot * D;
            if (h2_ok) {
                float2 vf = __half22float2(__ldg(reinterpret_cast<const __half2*>(kvrow) + tid));
                v0 = vf.x; v1 = vf.y;
            } else {
                v0 = (d0 < D) ? __half2float(kvrow[d0]) : 0.0f;
                v1 = (d1 < D) ? __half2float(kvrow[d1]) : 0.0f;
            }
        };
        int p = wb;
        for (; p + 3 < we; p += 4) {
            float a0,b0,a1,b1,a2,b2,a3,b3;
            load_win(p+0,a0,b0); load_win(p+1,a1,b1); load_win(p+2,a2,b2); load_win(p+3,a3,b3);
            step_kv4(a0,b0,a1,b1,a2,b2,a3,b3);
        }
        for (; p < we; ++p) { float v0, v1; load_win(p, v0, v1); step_kv(v0, v1); }
    }

    float* dst = part_buf + ((size_t)h * SPLIT_K + sp) * (D + 2);
    if (d0 < D) dst[d0] = acc0;
    if (d1 < D) dst[d1] = acc1;
    if (tid == 0) { dst[D] = m_val; dst[D + 1] = l_val; }
}

template <int SPLIT_K>
__global__ void sm70_ds41_csa2_splitk_reduce_kernel(
    const float* __restrict__ part_buf,
    const float* __restrict__ attn_sink,
    const float* __restrict__ inv_cos,
    const float* __restrict__ inv_sin,
    const int32_t* __restrict__ pos_ids,
    __half* __restrict__ out,
    int32_t n_heads, int32_t D, int32_t rope_dim
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int pos = pos_ids ? pos_ids[0] : 0;
    __shared__ float s_tail[128];

    float ms[SPLIT_K], ls[SPLIT_K];
    float m_max = attn_sink ? attn_sink[h] : -3.402823466e+38f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float* src = part_buf + ((size_t)h * SPLIT_K + sp) * (D + 2);
        ms[sp] = src[D];
        ls[sp] = src[D + 1];
        if (ls[sp] > 0.0f && ms[sp] > m_max) m_max = ms[sp];
    }
    float l_tot = attn_sink ? __expf(attn_sink[h] - m_max) : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        if (ls[sp] > 0.0f) {
            float w = __expf(ms[sp] - m_max);
            l_tot += ls[sp] * w;
            const float* src = part_buf + ((size_t)h * SPLIT_K + sp) * (D + 2);
            if (d0 < D) o0 += src[d0] * w;
            if (d1 < D) o1 += src[d1] * w;
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l; o1 *= inv_l;

    if (inv_cos && inv_sin && rope_dim > 0 && rope_dim <= 128 && rope_dim <= D) {
        int tail0 = D - rope_dim;
        if (d0 >= tail0 && d0 < D) s_tail[d0 - tail0] = o0;
        if (d1 >= tail0 && d1 < D) s_tail[d1 - tail0] = o1;
        __syncthreads();
        int half_r = rope_dim >> 1;
        if (tid < half_r) {
            float c = inv_cos[(size_t)pos * half_r + tid];
            float s = inv_sin[(size_t)pos * half_r + tid];
            float x0 = s_tail[tid * 2];
            float x1 = s_tail[tid * 2 + 1];
            s_tail[tid * 2]     = x0 * c + x1 * s;
            s_tail[tid * 2 + 1] = -x0 * s + x1 * c;
        }
        __syncthreads();
        if (d0 >= tail0 && d0 < D) o0 = s_tail[d0 - tail0];
        if (d1 >= tail0 && d1 < D) o1 = s_tail[d1 - tail0];
    }
    __half* orow = out + (size_t)h * D;
    if (d1 < D && (((uintptr_t)orow & 3) == 0)) {
        reinterpret_cast<__half2*>(orow)[tid] = __floats2half2_rn(o0, o1);
    } else {
        if (d0 < D) orow[d0] = __float2half(o0);
        if (d1 < D) orow[d1] = __float2half(o1);
    }
}

/* 3) CUDA Graph dynamic-pos / dynamic-seq helpers */
__device__ __forceinline__ float ds41_clamp_f16_preserve_nan(float v) {
    return isnan(v) ? v : fmaxf(fminf(v, 65504.0f), -65504.0f);
}

__global__ void sm70_ds41_nvlink_ll8b_ptx_v2_dynseq_kernel(
    __half2* __restrict__ local_buf,
    uint64_t* __restrict__ local_inbox,
    uint64_t* const* __restrict__ peer_inboxes,
    uint32_t* __restrict__ timeout_cnt,
    const uint32_t* __restrict__ d_base_seq,
    uint32_t seq_offset,
    int32_t num_h2, int32_t max_h2_stride, int32_t rank, int32_t world_size
) {
    const uint32_t step_seq = (*d_base_seq) + seq_offset;
    const size_t bank = (size_t)(step_seq & 7u) * (size_t)world_size * (size_t)max_h2_stride;
    const int32_t num_u4 = num_h2 >> 2;
    const int32_t tid0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = gridDim.x * blockDim.x;
    const uint32_t MAX_SPINS = 20000000u;
    uint32_t local_to = 0;

    uint4* local_u4 = reinterpret_cast<uint4*>(local_buf);
    for (int32_t i4 = tid0; i4 < num_u4; i4 += stride) {
        const int32_t base_h2 = i4 << 2;
        const uint4 my4 = local_u4[i4];
        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint64_t* dst = peer_inboxes[p] + bank + (size_t)rank * (size_t)max_h2_stride + base_h2;
            ds41_ptx_st_volatile_ll8b(dst + 0, my4.x, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 1, my4.y, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 2, my4.z, step_seq);
            ds41_ptx_st_volatile_ll8b(dst + 3, my4.w, step_seq);
        }
        float2 a0 = make_float2(0.0f, 0.0f);
        float2 a1 = make_float2(0.0f, 0.0f);
        float2 a2 = make_float2(0.0f, 0.0f);
        float2 a3 = make_float2(0.0f, 0.0f);
        for (int32_t r = 0; r < world_size; ++r) {
            float2 b0, b1, b2, b3;
            if (r == rank) {
                b0 = __half22float2(*reinterpret_cast<const __half2*>(&my4.x));
                b1 = __half22float2(*reinterpret_cast<const __half2*>(&my4.y));
                b2 = __half22float2(*reinterpret_cast<const __half2*>(&my4.z));
                b3 = __half22float2(*reinterpret_cast<const __half2*>(&my4.w));
            } else {
                const uint64_t* src = local_inbox + bank + (size_t)r * (size_t)max_h2_stride + base_h2;
                uint32_t p0, f0, p1, f1, p2, f2, p3, f3, spins = 0;
                do { ds41_ptx_ld_volatile_ll8b(src + 0, p0, f0); } while (f0 != step_seq && ++spins < MAX_SPINS);
                if (f0 != step_seq) local_to += 1;
                spins = 0;
                do { ds41_ptx_ld_volatile_ll8b(src + 1, p1, f1); } while (f1 != step_seq && ++spins < MAX_SPINS);
                if (f1 != step_seq) local_to += 1;
                spins = 0;
                do { ds41_ptx_ld_volatile_ll8b(src + 2, p2, f2); } while (f2 != step_seq && ++spins < MAX_SPINS);
                if (f2 != step_seq) local_to += 1;
                spins = 0;
                do { ds41_ptx_ld_volatile_ll8b(src + 3, p3, f3); } while (f3 != step_seq && ++spins < MAX_SPINS);
                if (f3 != step_seq) local_to += 1;
                b0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
                b1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
                b2 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
                b3 = __half22float2(*reinterpret_cast<const __half2*>(&p3));
            }
            a0.x += b0.x; a0.y += b0.y; a1.x += b1.x; a1.y += b1.y;
            a2.x += b2.x; a2.y += b2.y; a3.x += b3.x; a3.y += b3.y;
        }
        __half2 h0 = __floats2half2_rn(ds41_clamp_f16_preserve_nan(a0.x), ds41_clamp_f16_preserve_nan(a0.y));
        __half2 h1 = __floats2half2_rn(ds41_clamp_f16_preserve_nan(a1.x), ds41_clamp_f16_preserve_nan(a1.y));
        __half2 h2 = __floats2half2_rn(ds41_clamp_f16_preserve_nan(a2.x), ds41_clamp_f16_preserve_nan(a2.y));
        __half2 h3 = __floats2half2_rn(ds41_clamp_f16_preserve_nan(a3.x), ds41_clamp_f16_preserve_nan(a3.y));
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h0);
        out4.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4.z = *reinterpret_cast<const uint32_t*>(&h2);
        out4.w = *reinterpret_cast<const uint32_t*>(&h3);
        local_u4[i4] = out4;
    }
    if (local_to > 0 && timeout_cnt) atomicAdd(timeout_cnt, local_to);
}

__global__ void sm70_ds41_kv_ring_write_m1_dynpos_kernel(
    const __half2* __restrict__ kv_src,
    __half2* __restrict__ win_kv_ring,
    const int32_t* __restrict__ d_pos,
    int32_t D_h2, int32_t win_ring_cap
) {
    const int tid = threadIdx.x;
    if (tid >= D_h2) return;
    const int slot = (*d_pos) % win_ring_cap;
    win_kv_ring[(size_t)slot * D_h2 + tid] = kv_src[tid];
}

__global__ void sm70_ds41_comp_r2_stage_m1_dynpos_kernel(
    const __half2* __restrict__ x_norm,
    __half2* __restrict__ pending_x,
    __half2* __restrict__ comp_x,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_cpos_out,
    int32_t H_h2
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = *d_pos;
    if (idx == 0) *d_cpos_out = (pos & 1) ? (pos - 1) : pos;
    if (idx >= H_h2) return;
    if ((pos & 1) == 0) {
        pending_x[idx] = x_norm[idx];
    } else {
        comp_x[idx] = pending_x[idx];
        comp_x[H_h2 + idx] = x_norm[idx];
    }
}

__global__ void sm70_ds41_fp4_kv_pack_e4m3_m1_dynpos_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ out_fp4_base,
    uint8_t* __restrict__ out_sc_base,
    const int32_t* __restrict__ d_pos,
    int32_t pos_shift, int32_t only_odd, int32_t D
) {
    const int pos = *d_pos;
    if (only_odd && ((pos & 1) == 0)) return;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = D >> 4;
    if (g >= ng) return;
    const size_t c_idx = (size_t)(pos >> pos_shift);
    uint8_t* dst_fp4 = out_fp4_base + c_idx * (D >> 1) + (g << 3);
    uint8_t* dst_sc  = out_sc_base + c_idx * ng + g;
    const __half* src = x + (g << 4);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { vals[i] = __half2float(src[i]); amax = fmaxf(amax, fabsf(vals[i])); }
    uint8_t sb = ds41_f32_to_fp8_e4m3(amax / 6.0f);
    float sc = ds41_fp8_e4m3_to_f32(sb);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    *dst_sc = sb;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = ds41_fp4_e2m1_quant(vals[i * 2] * inv);
        uint8_t hi = ds41_fp4_e2m1_quant(vals[i * 2 + 1] * inv);
        dst_fp4[i] = (uint8_t)((hi << 4) | lo);
    }
}

__global__ void sm70_ds41_fp4_pack_e8m0_m1_dynpos_kernel(
    const __half* __restrict__ x,
    uint8_t* __restrict__ out_fp4_base,
    uint8_t* __restrict__ out_sc_base,
    const int32_t* __restrict__ d_pos,
    int32_t pos_shift, int32_t only_odd, int32_t D
) {
    const int pos = *d_pos;
    if (only_odd && ((pos & 1) == 0)) return;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = D >> 5;
    if (g >= ng) return;
    const size_t c_idx = (size_t)(pos >> pos_shift);
    uint8_t* dst_fp4 = out_fp4_base + c_idx * (D >> 1) + (g << 4);
    uint8_t* dst_sc  = out_sc_base + c_idx * ng + g;
    const __half* src = x + (g << 5);
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) { vals[i] = __half2float(src[i]); amax = fmaxf(amax, fabsf(vals[i])); }
    uint8_t sb = ds41_f32_to_e8m0_ceil(amax / 6.0f);
    float sc = ds41_e8m0_to_f32(sb);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    *dst_sc = sb;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t lo = ds41_fp4_e2m1_quant(vals[i * 2] * inv);
        uint8_t hi = ds41_fp4_e2m1_quant(vals[i * 2 + 1] * inv);
        dst_fp4[i] = (uint8_t)((hi << 4) | lo);
    }
}

extern "C" {

v100_status_t v100_sm70_ds41_fp8_e8m0_gemm_tc_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y, void* scratch_f16,
    int32_t M, int32_t N, int32_t K, int32_t blk_n, int32_t blk_k, int32_t add_inplace, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    if (M == 1) {
        return v100_sm70_ds41_fp8_e8m0_gemv_fast_f16(x, w_fp8, sc_u8, y, M, N, K, blk_n, blk_k, add_inplace, st);
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    bool p2_k = (blk_k >= 16) && ((blk_k & (blk_k - 1)) == 0);
    bool p2_n = (blk_n >= 1) && ((blk_n & (blk_n - 1)) == 0);
    if (M >= 2 && M <= 8 && p2_k && p2_n && ((K & 15) == 0) && (((uintptr_t)w_fp8 & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
        int bns = __builtin_ctz((unsigned int)blk_n);
        int bks = __builtin_ctz((unsigned int)blk_k);
        dim3 b(32, 4);
        dim3 g((N + 3) / 4);
        #define DS41_MM_CASE(MC) case MC: \
            if (add_inplace) sm70_ds41_fp8_e8m0_gemv_multim_u4_kernel<MC, true><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks); \
            else             sm70_ds41_fp8_e8m0_gemv_multim_u4_kernel<MC, false><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, N, K, bns, bks); \
            break;
        switch (M) {
            DS41_MM_CASE(2) DS41_MM_CASE(3) DS41_MM_CASE(4) DS41_MM_CASE(5)
            DS41_MM_CASE(6) DS41_MM_CASE(7) DS41_MM_CASE(8)
        }
        #undef DS41_MM_CASE
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M >= 9 && scratch_f16 != nullptr) {
        v100_status_t rc = v100_sm70_ds41_fp8_e8m0_dequant_f16(w_fp8, sc_u8, scratch_f16, N, K, blk_n, blk_k, st);
        if (rc != V100_OK) return rc;
        int dev = 0; cudaGetDevice(&dev);
        cublasHandle_t h = ds41_get_cublas(dev, cst);
        if (!h) return V100_ERR_CUDA;
        const float alpha = 1.0f;
        const float beta = add_inplace ? 1.0f : 0.0f;
        cublasStatus_t cs = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            scratch_f16, CUDA_R_16F, K,
            x, CUDA_R_16F, K,
            &beta,
            y, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
    }
    if (add_inplace) return V100_ERR_INVALID_ARG;
    return v100_sm70_ds41_fp8_e8m0_gemv_f16(x, w_fp8, sc_u8, y, M, N, K, blk_n, blk_k, st);
}

v100_status_t v100_sm70_ds41_grouped_fp8_e8m0_gemm_tc_f16(
    const void* x, const uint8_t* w_fp8, const uint8_t* sc_u8, void* y, void* scratch_f16,
    int32_t M, int32_t groups, int32_t n_per_g, int32_t k_per_g, int32_t blk_n, int32_t blk_k, void* st
) {
    if (M <= 0 || groups <= 0 || n_per_g <= 0 || k_per_g <= 0 || blk_n <= 0 || blk_k <= 0) return V100_ERR_INVALID_ARG;
    if (M == 1) {
        return v100_sm70_ds41_grouped_fp8_e8m0_gemv_fast_f16(x, w_fp8, sc_u8, y, M, groups, n_per_g, k_per_g, blk_n, blk_k, st);
    }
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    bool p2_k = (blk_k >= 16) && ((blk_k & (blk_k - 1)) == 0);
    bool p2_n = (blk_n >= 1) && ((blk_n & (blk_n - 1)) == 0);
    if (M >= 2 && M <= 8 && p2_k && p2_n && ((k_per_g & 15) == 0) && (((uintptr_t)w_fp8 & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
        int bns = __builtin_ctz((unsigned int)blk_n);
        int bks = __builtin_ctz((unsigned int)blk_k);
        int total_n = groups * n_per_g;
        dim3 b(32, 4);
        dim3 g((total_n + 3) / 4);
        #define DS41_GMM_CASE(MC) case MC: \
            sm70_ds41_grouped_fp8_e8m0_gemv_multim_u4_kernel<MC><<<g, b, 0, cst>>>((const __half*)x, w_fp8, sc_u8, (__half*)y, groups, n_per_g, k_per_g, bns, bks); break;
        switch (M) {
            DS41_GMM_CASE(2) DS41_GMM_CASE(3) DS41_GMM_CASE(4) DS41_GMM_CASE(5)
            DS41_GMM_CASE(6) DS41_GMM_CASE(7) DS41_GMM_CASE(8)
        }
        #undef DS41_GMM_CASE
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M >= 9 && scratch_f16 != nullptr && (n_per_g % blk_n) == 0 && (k_per_g % blk_k) == 0) {
        int dev = 0; cudaGetDevice(&dev);
        cublasHandle_t h = ds41_get_cublas(dev, cst);
        if (!h) return V100_ERR_CUDA;
        const float alpha = 1.0f, beta = 0.0f;
        const size_t w_g_bytes = (size_t)n_per_g * (size_t)k_per_g;
        const size_t sc_g_bytes = (size_t)(n_per_g / blk_n) * (size_t)(k_per_g / blk_k);
        for (int g = 0; g < groups; ++g) {
            v100_status_t rc = v100_sm70_ds41_fp8_e8m0_dequant_f16(
                w_fp8 + (size_t)g * w_g_bytes, sc_u8 + (size_t)g * sc_g_bytes, scratch_f16, n_per_g, k_per_g, blk_n, blk_k, st);
            if (rc != V100_OK) return rc;
            cublasStatus_t cs = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                n_per_g, M, k_per_g,
                &alpha,
                scratch_f16, CUDA_R_16F, k_per_g,
                (const __half*)x + (size_t)g * k_per_g, CUDA_R_16F, groups * k_per_g,
                &beta,
                (__half*)y + (size_t)g * n_per_g, CUDA_R_16F, groups * n_per_g,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (cs != CUBLAS_STATUS_SUCCESS) return V100_ERR_CUDA;
        }
        return V100_OK;
    }
    return v100_sm70_ds41_grouped_fp8_e8m0_gemv_f16(x, w_fp8, sc_u8, y, M, groups, n_per_g, k_per_g, blk_n, blk_k, st);
}

v100_status_t v100_sm70_ds41_f16_gemm_tc_f16(
    const void* x, const void* w, void* y, int32_t M, int32_t N, int32_t K, void* st
) {
    if (M <= 1) return v100_sm70_ds41_f16_gemv_f16(x, w, y, M, N, K, st);
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    cublasHandle_t h = ds41_get_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        w, CUDA_R_16F, K, x, CUDA_R_16F, K, &beta, y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_f16_gemm_tc_f32out(
    const void* x, const void* w, float* y, int32_t M, int32_t N, int32_t K, void* st
) {
    if (M <= 1) return v100_sm70_ds41_f16_gemv_f32out(x, w, y, M, N, K, 1.0f, st);
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    cublasHandle_t h = ds41_get_cublas(dev, cst);
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        w, CUDA_R_16F, K, x, CUDA_R_16F, K, &beta, y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_csa2_sparse_attn_splitk_f16(
    const void* q, const void* win_kv_ring, const uint8_t* comp_fp4, const uint8_t* comp_sc,
    const int32_t* sel_idx, const float* attn_sink,
    const float* inv_cos, const float* inv_sin, const int32_t* pos_ids,
    void* out, float* splitk_scratch,
    int32_t M, int32_t n_heads, int32_t D,
    int32_t max_sel, int32_t sliding_window, int32_t win_ring_cap, int32_t rope_dim, float sm_scale, void* st
) {
    if (M == 1 && splitk_scratch != nullptr && (max_sel >= 128 || max_sel < 0) && n_heads <= 32 && D <= 512 && (D & 15) == 0) {
        cudaStream_t cst = static_cast<cudaStream_t>(st);
        sm70_ds41_csa2_splitk_part_kernel<4><<<dim3(n_heads, 4), 256, 0, cst>>>(
            (const __half*)q, (const __half*)win_kv_ring, comp_fp4, comp_sc, sel_idx, pos_ids,
            splitk_scratch, n_heads, D, max_sel, sliding_window, win_ring_cap, sm_scale);
        sm70_ds41_csa2_splitk_reduce_kernel<4><<<n_heads, 256, 0, cst>>>(
            splitk_scratch, attn_sink, inv_cos, inv_sin, pos_ids, (__half*)out, n_heads, D, rope_dim);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    return v100_sm70_ds41_csa2_sparse_attn_causal_fp4kv_v2_f16(
        q, win_kv_ring, comp_fp4, comp_sc, sel_idx, attn_sink, inv_cos, inv_sin, pos_ids,
        out, M, n_heads, D, max_sel, sliding_window, win_ring_cap, rope_dim, sm_scale, st);
}

v100_status_t v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_v2_dynseq_f16(
    void* local_buf_f16, uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b,
    uint32_t* timeout_cnt, const uint32_t* d_base_seq, uint32_t seq_offset,
    int32_t num_elems, int32_t max_h2_stride, int32_t rank, int32_t world_size, void* st
) {
    if (!local_buf_f16 || !local_inbox_ll8b || !peer_inboxes_ll8b || !d_base_seq || num_elems <= 0 || (num_elems & 7) != 0)
        return V100_ERR_INVALID_ARG;
    const int32_t num_h2 = num_elems >> 1;
    if (num_h2 > max_h2_stride) return V100_ERR_INVALID_ARG;
    const int32_t num_u4 = num_h2 >> 2;
    const int32_t threads = 256;
    int32_t blocks = (num_u4 + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    sm70_ds41_nvlink_ll8b_ptx_v2_dynseq_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(st)>>>(
        (__half2*)local_buf_f16, local_inbox_ll8b, peer_inboxes_ll8b, timeout_cnt,
        d_base_seq, seq_offset, num_h2, max_h2_stride, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_kv_ring_write_m1_dynpos_f16(
    const void* kv_src, void* win_kv_ring, const int32_t* d_pos, int32_t D, int32_t win_ring_cap, void* st
) {
    if (D <= 0 || (D & 1) != 0 || win_ring_cap <= 0) return V100_ERR_INVALID_ARG;
    int32_t D_h2 = D >> 1;
    sm70_ds41_kv_ring_write_m1_dynpos_kernel<<<1, D_h2, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half2*)kv_src, (__half2*)win_kv_ring, d_pos, D_h2, win_ring_cap);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_comp_r2_stage_m1_dynpos_f16(
    const void* x_norm, void* pending_x, void* comp_x, const int32_t* d_pos, int32_t* d_cpos_out, int32_t H, void* st
) {
    if (H <= 0 || (H & 1) != 0) return V100_ERR_INVALID_ARG;
    int32_t H_h2 = H >> 1;
    sm70_ds41_comp_r2_stage_m1_dynpos_kernel<<<(H_h2 + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half2*)x_norm, (__half2*)pending_x, (__half2*)comp_x, d_pos, d_cpos_out, H_h2);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_kv_pack_e4m3_m1_dynpos_f16(
    const void* x, uint8_t* out_fp4_base, uint8_t* out_sc_base,
    const int32_t* d_pos, int32_t pos_shift, int32_t only_odd, int32_t D, void* st
) {
    if (D <= 0 || (D & 15) != 0) return V100_ERR_INVALID_ARG;
    int32_t ng = D >> 4;
    sm70_ds41_fp4_kv_pack_e4m3_m1_dynpos_kernel<<<(ng + 63) / 64, 64, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, out_fp4_base, out_sc_base, d_pos, pos_shift, only_odd, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_pack_e8m0_m1_dynpos_f16(
    const void* x, uint8_t* out_fp4_base, uint8_t* out_sc_base,
    const int32_t* d_pos, int32_t pos_shift, int32_t only_odd, int32_t D, void* st
) {
    if (D <= 0 || (D & 31) != 0) return V100_ERR_INVALID_ARG;
    int32_t ng = D >> 5;
    sm70_ds41_fp4_pack_e8m0_m1_dynpos_kernel<<<(ng + 63) / 64, 64, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, out_fp4_base, out_sc_base, d_pos, pos_shift, only_odd, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}



}

/* ==========================================================================
   Stage 6: DeepSeek-V4.1-Flash D-Spark MTP (3L, block_size=5) sm_70 Kernels
   ========================================================================== */

// 1) Collect h.mean(dim=2) [M, 4, H] FP32 -> dst_f32 [M, num_slots * H] at slot_idx
__global__ void sm70_ds41_hc_mean_f32_kernel(
    const float* __restrict__ hyper_f32,
    float* __restrict__ dst_f32,
    int32_t M, int32_t H, int32_t slot_idx, int32_t num_slots
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)M * (size_t)H;
    if (idx >= tot) return;
    const size_t m = idx / (size_t)H;
    const size_t d = idx - m * (size_t)H;
    const float* base = hyper_f32 + m * 4u * (size_t)H + d;
    float v = 0.25f * (base[0] + base[H] + base[2 * H] + base[3 * H]);
    dst_f32[m * ((size_t)num_slots * (size_t)H) + (size_t)slot_idx * (size_t)H + d] = v;
}

// 2) RMSNorm-invariant per-row overflow-safe FP32 -> FP16 scaling (scale = max(1, amax/1024))
__global__ void sm70_ds41_row_scale_f32_to_f16_kernel(
    const float* __restrict__ src_f32,
    __half* __restrict__ dst_f16,
    int32_t M, int32_t K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* srow = src_f32 + (size_t)m * K;
    __half* drow = dst_f16 + (size_t)m * K;
    float amax = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(srow[k]);
        if (v > amax) amax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, amax, off);
        if (o > amax) amax = o;
    }
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
        for (int w = 0; w < 8; ++w) if (s_max[w] > gm) gm = s_max[w];
        s_max[0] = (gm > 1024.0f) ? (1024.0f / gm) : 1.0f;
    }
    __syncthreads();
    const float inv_s = s_max[0];
    for (int k = tid; k < K; k += blockDim.x) {
        float v = srow[k] * inv_s;
        drow[k] = __float2half(fmaxf(fminf(v, 65504.0f), -65504.0f));
    }
}

// 3) Seed DSparkAttention window_kv_cache [win, D] from main_kv [seqlen, D] at (start_pos + i) % win
__global__ void sm70_ds41_dspark_seed_win_kv_kernel(
    const __half2* __restrict__ main_kv,
    __half2* __restrict__ win_kv_cache,
    int32_t start_pos, int32_t i0, int32_t n_rows, int32_t D_h2, int32_t win_size
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= n_rows || tid >= D_h2) return;
    const int i = i0 + r;
    const int slot = (start_pos + i) % win_size;
    win_kv_cache[(size_t)slot * D_h2 + tid] = main_kv[(size_t)i * D_h2 + tid];
}

// 4) DSparkAttention bidirectional SDPA: attends to win_kv_cache[0..n_win_valid) + cur_kv[0..B) + attn_sink + Inv-Tail-RoPE
__global__ void sm70_ds41_dspark_attn_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ win_kv_cache,
    const __half* __restrict__ cur_kv,
    const float* __restrict__ attn_sink,
    const float* __restrict__ inv_cos,
    const float* __restrict__ inv_sin,
    __half* __restrict__ out,
    int32_t B, int32_t n_heads, int32_t D,
    int32_t n_win_valid, int32_t pos_base, int32_t rope_dim, float sm_scale
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (h >= n_heads || b >= B) return;
    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const int pos = pos_base + b;
    const __half* qrow = q + ((size_t)b * n_heads + h) * D;
    float q0 = (d0 < D) ? __half2float(qrow[d0]) : 0.0f;
    float q1 = (d1 < D) ? __half2float(qrow[d1]) : 0.0f;

    __shared__ float s_dot[8];
    __shared__ float s_sc;
    __shared__ float s_tail[128];

    float m_val = attn_sink ? attn_sink[h] : -3.402823466e+38f;
    float l_val = attn_sink ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    auto step_kv = [&](const __half* kvrow) {
        float v0 = 0.0f, v1 = 0.0f;
        if (d1 < D) {
            float2 vf = __half22float2(__ldg(reinterpret_cast<const __half2*>(kvrow) + tid));
            v0 = vf.x; v1 = vf.y;
        } else if (d0 < D) {
            v0 = __half2float(__ldg(kvrow + d0));
        }
        float p = q0 * v0 + q1 * v1;
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        if (lane == 0) s_dot[warp] = p;
        __syncthreads();
        if (tid == 0) {
            s_sc = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7]) * sm_scale;
        }
        __syncthreads();
        float sc = s_sc;
        float new_m = (l_val == 0.0f) ? sc : fmaxf(m_val, sc);
        float oa = (l_val == 0.0f) ? 0.0f : __expf(m_val - new_m);
        float e = __expf(sc - new_m);
        l_val = l_val * oa + e;
        acc0 = acc0 * oa + v0 * e;
        acc1 = acc1 * oa + v1 * e;
        m_val = new_m;
    };

    for (int w = 0; w < n_win_valid; ++w) step_kv(win_kv_cache + (size_t)w * D);
    for (int j = 0; j < B; ++j) step_kv(cur_kv + (size_t)j * D);

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float o0 = acc0 * inv_l, o1 = acc1 * inv_l;

    if (inv_cos && inv_sin && rope_dim > 0 && rope_dim <= 128 && rope_dim <= D) {
        int tail0 = D - rope_dim;
        if (d0 >= tail0 && d0 < D) s_tail[d0 - tail0] = o0;
        if (d1 >= tail0 && d1 < D) s_tail[d1 - tail0] = o1;
        __syncthreads();
        int half_r = rope_dim >> 1;
        if (tid < half_r) {
            float c = inv_cos[(size_t)pos * half_r + tid];
            float s = inv_sin[(size_t)pos * half_r + tid];
            float x0 = s_tail[tid * 2];
            float x1 = s_tail[tid * 2 + 1];
            s_tail[tid * 2]     = x0 * c + x1 * s;
            s_tail[tid * 2 + 1] = -x0 * s + x1 * c;
        }
        __syncthreads();
        if (d0 >= tail0 && d0 < D) o0 = s_tail[d0 - tail0];
        if (d1 >= tail0 && d1 < D) o1 = s_tail[d1 - tail0];
    }
    __half* orow = out + ((size_t)b * n_heads + h) * D;
    if (d1 < D) {
        reinterpret_cast<__half2*>(orow)[tid] = __floats2half2_rn(o0, o1);
    } else if (d0 < D) {
        orow[d0] = __float2half(o0);
    }
}

// 5) Native FP4 E2M1 (I8 packed, 2/byte) + F8_E8M0 (group=32) MoE EP4 for D-Spark (M <= 8, n_local <= 32)
// Plan layout per local expert e (stride = 25 int32): [0]=cnt, [1..8]=m_idx, [9..16]=slot_idx, [17..24]=float_bits(weight)
__global__ void sm70_ds41_fp4_moe_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ plan,
    int32_t M, int32_t top_k, int32_t e_start, int32_t n_local
) {
    const int e = threadIdx.x;
    if (e >= n_local) return;
    const int target = e_start + e;
    int32_t* p = plan + e * 25;
    int cnt = 0;
    const int total = M * top_k;
    for (int s = 0; s < total; ++s) {
        if (topk_ids[s] == target && cnt < 8) {
            p[1 + cnt] = s / top_k;
            p[9 + cnt] = s;
            p[17 + cnt] = __float_as_int(topk_w[s]);
            ++cnt;
        }
    }
    p[0] = cnt;
}

__global__ void sm70_ds41_fp4_moe_gate_up_swiglu_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w1_fp4,
    const uint8_t* __restrict__ w1_sc,
    const uint8_t* __restrict__ w3_fp4,
    const uint8_t* __restrict__ w3_sc,
    const int32_t* __restrict__ plan,
    __half* __restrict__ mid,
    int32_t H, int32_t inter, float swiglu_limit
) {
    const int e = blockIdx.y;
    const int32_t* p = plan + e * 25;
    const int cnt = p[0];
    if (cnt == 0) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= inter) return;
    const int lane = threadIdx.x;

    int m_idx[8];
    for (int t = 0; t < cnt; ++t) m_idx[t] = p[1 + t];
    float acc_g[8], acc_u[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    const int n_grp = H >> 5; // group_size = 32 -> 16 bytes = 1 uint4!
    const size_t exp_w_off = ((size_t)e * inter + row) * (size_t)(H >> 1);
    const size_t exp_s_off = ((size_t)e * inter + row) * (size_t)n_grp;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_fp4 + exp_w_off);
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3_fp4 + exp_w_off);
    const uint8_t* s1_row = w1_sc + exp_s_off;
    const uint8_t* s3_row = w3_sc + exp_s_off;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4 q1 = __ldg(w1_u4 + g);
        const uint4 q3 = __ldg(w3_u4 + g);
        const float sc1 = ds41_e8m0_to_f32(__ldg(s1_row + g));
        const float sc3 = ds41_e8m0_to_f32(__ldg(s3_row + g));
        const uint32_t q1w[4] = { q1.x, q1.y, q1.z, q1.w };
        const uint32_t q3w[4] = { q3.x, q3.y, q3.z, q3.w };
        float dg[8], du[8];
        for (int t = 0; t < cnt; ++t) { dg[t] = 0.0f; du[t] = 0.0f; }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __half2 g0, g1, g2, g3, u0, u1, u2, u3;
            ds41_fp4x4_e2m1_to_h2x2_ptx(q1w[b] & 0xFFFFu, g0, g1);
            ds41_fp4x4_e2m1_to_h2x2_ptx(q1w[b] >> 16,     g2, g3);
            ds41_fp4x4_e2m1_to_h2x2_ptx(q3w[b] & 0xFFFFu, u0, u1);
            ds41_fp4x4_e2m1_to_h2x2_ptx(q3w[b] >> 16,     u2, u3);
            float2 fg0 = __half22float2(g0), fg1 = __half22float2(g1), fg2 = __half22float2(g2), fg3 = __half22float2(g3);
            float2 fu0 = __half22float2(u0), fu1 = __half22float2(u1), fu2 = __half22float2(u2), fu3 = __half22float2(u3);
            const int k_off = (g << 5) + (b << 3);
            for (int t = 0; t < cnt; ++t) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m_idx[t] * H + k_off));
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                dg[t] += fg0.x*x0.x + fg0.y*x0.y + fg1.x*x1.x + fg1.y*x1.y + fg2.x*x2.x + fg2.y*x2.y + fg3.x*x3.x + fg3.y*x3.y;
                du[t] += fu0.x*x0.x + fu0.y*x0.y + fu1.x*x1.x + fu1.y*x1.y + fu2.x*x2.x + fu2.y*x2.y + fu3.x*x3.x + fu3.y*x3.y;
            }
        }
        for (int t = 0; t < cnt; ++t) {
            acc_g[t] += dg[t] * sc1;
            acc_u[t] += du[t] * sc3;
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float vg = acc_g[t], vu = acc_u[t];
        for (int off = 16; off > 0; off >>= 1) {
            vg += __shfl_down_sync(0xffffffffu, vg, off);
            vu += __shfl_down_sync(0xffffffffu, vu, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                if (vg > swiglu_limit) vg = swiglu_limit;
                vu = fmaxf(fminf(vu, swiglu_limit), -swiglu_limit);
            }
            float sw = (vg / (1.0f + __expf(-vg))) * vu;
            float w = __int_as_float(p[17 + t]);
            int slot = p[9 + t];
            mid[(size_t)slot * inter + row] = __float2half(fmaxf(fminf(sw * w, 65504.0f), -65504.0f));
        }
    }
}

__global__ void sm70_ds41_fp4_moe_down_accum_kernel(
    const __half* __restrict__ mid,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_sc,
    const int32_t* __restrict__ plan,
    float* __restrict__ y_f32,
    int32_t H, int32_t inter
) {
    const int e = blockIdx.y;
    const int32_t* p = plan + e * 25;
    const int cnt = p[0];
    if (cnt == 0) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= H) return;
    const int lane = threadIdx.x;

    int slot_idx[8];
    for (int t = 0; t < cnt; ++t) slot_idx[t] = p[9 + t];
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    const int n_grp = inter >> 5;
    const size_t exp_w_off = ((size_t)e * H + row) * (size_t)(inter >> 1);
    const size_t exp_s_off = ((size_t)e * H + row) * (size_t)n_grp;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_fp4 + exp_w_off);
    const uint8_t* s2_row = w2_sc + exp_s_off;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4 q2 = __ldg(w2_u4 + g);
        const float sc2 = ds41_e8m0_to_f32(__ldg(s2_row + g));
        const uint32_t q2w[4] = { q2.x, q2.y, q2.z, q2.w };
        float dd[8];
        for (int t = 0; t < cnt; ++t) dd[t] = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __half2 h0, h1, h2, h3;
            ds41_fp4x4_e2m1_to_h2x2_ptx(q2w[b] & 0xFFFFu, h0, h1);
            ds41_fp4x4_e2m1_to_h2x2_ptx(q2w[b] >> 16,     h2, h3);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
            const int k_off = (g << 5) + (b << 3);
            for (int t = 0; t < cnt; ++t) {
                const uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid + (size_t)slot_idx[t] * inter + k_off));
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&mv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&mv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&mv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&mv.w));
                dd[t] += f0.x*x0.x + f0.y*x0.y + f1.x*x1.x + f1.y*x1.y + f2.x*x2.x + f2.y*x2.y + f3.x*x3.x + f3.y*x3.y;
            }
        }
        for (int t = 0; t < cnt; ++t) acc[t] += dd[t] * sc2;
    }
    for (int t = 0; t < cnt; ++t) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            int m = p[1 + t];
            atomicAdd(y_f32 + (size_t)m * H + row, v);
        }
    }
}

__global__ void sm70_ds41_f32_to_f16_clamp_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(fmaxf(fminf(src[i], 65504.0f), -65504.0f));
}

// 6) In-place FP16 GEMV add into FP32 output (for Markov head [vocab_local, 256] @ [256])
__global__ void sm70_ds41_f16_gemv_add_f32out_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y_f32,
    int32_t N, int32_t K
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int k_u4 = K >> 3; // 8 halfs per uint4
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc = 0.0f;
    for (int i = lane; i < k_u4; i += 32) {
        uint4 xv = __ldg(x4 + i);
        uint4 wv = __ldg(w4 + i);
        float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
        acc += a0.x*b0.x + a0.y*b0.y + a1.x*b1.x + a1.y*b1.y + a2.x*b2.x + a2.y*b2.y + a3.x*b3.x + a3.y*b3.y;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y_f32[row] += acc;
}

// 7) Softmax stats for exact TP4 lossless T>0 probability extraction: out[3]={local_max, local_sum_exp, target_logit}
__global__ void sm70_ds41_softmax_stats_f32_kernel(
    const float* __restrict__ logits,
    int32_t vocab_local, int32_t vocab_start, int32_t target_id, float inv_temp,
    float* __restrict__ out3
) {
    const int tid = threadIdx.x;
    float lmax = -3.402823466e+38f;
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        float v = logits[i];
        if (isfinite(v)) {
            float s = v * inv_temp;
            if (s > lmax) lmax = s;
        }
    }
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gm = -3.402823466e+38f;
        for (int w = 0; w < 8; ++w) if (s_buf[w] > gm) gm = s_buf[w];
        s_buf[0] = gm;
    }
    __syncthreads();
    const float gm = s_buf[0];
    float lsum = 0.0f;
    for (int i = tid; i < vocab_local; i += blockDim.x) {
        float v = logits[i];
        if (isfinite(v)) lsum += __expf(v * inv_temp - gm);
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float gs = 0.0f;
        for (int w = 0; w < 8; ++w) gs += s_buf[w];
        out3[0] = gm;
        out3[1] = gs;
        int local_t = target_id - vocab_start;
        out3[2] = (local_t >= 0 && local_t < vocab_local) ? (logits[local_t] * inv_temp) : -3.402823466e+38f;
    }
}

extern "C" {

v100_status_t v100_sm70_ds41_hc_mean_f32(
    const float* hyper_f32, float* dst_f32, int32_t M, int32_t H, int32_t slot_idx, int32_t num_slots, void* st
) {
    if (M <= 0 || H <= 0 || slot_idx < 0 || slot_idx >= num_slots) return V100_ERR_INVALID_ARG;
    size_t tot = (size_t)M * (size_t)H;
    sm70_ds41_hc_mean_f32_kernel<<<(unsigned int)((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(st)>>>(
        hyper_f32, dst_f32, M, H, slot_idx, num_slots);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_row_scale_f32_to_f16(
    const float* src_f32, void* dst_f16, int32_t M, int32_t K, void* st
) {
    if (M <= 0 || K <= 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_row_scale_f32_to_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(src_f32, (__half*)dst_f16, M, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_dspark_seed_win_kv_f16(
    const void* main_kv_f16, void* win_kv_cache, int32_t start_pos, int32_t seqlen, int32_t D, int32_t win_size, void* st
) {
    if (seqlen <= 0 || D <= 0 || (D & 1) != 0 || win_size <= 0) return V100_ERR_INVALID_ARG;
    int32_t i0 = (seqlen > win_size) ? (seqlen - win_size) : 0;
    int32_t n_rows = seqlen - i0;
    int32_t D_h2 = D >> 1;
    sm70_ds41_dspark_seed_win_kv_kernel<<<n_rows, D_h2, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half2*)main_kv_f16, (__half2*)win_kv_cache, start_pos, i0, n_rows, D_h2, win_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_dspark_attn_f16(
    const void* q, const void* win_kv_cache, const void* cur_kv,
    const float* attn_sink, const float* inv_cos, const float* inv_sin,
    void* out, int32_t B, int32_t n_heads, int32_t D,
    int32_t n_win_valid, int32_t pos_base, int32_t rope_dim, float sm_scale, void* st
) {
    if (B <= 0 || n_heads <= 0 || D <= 0 || D > 512) return V100_ERR_INVALID_ARG;
    sm70_ds41_dspark_attn_f16_kernel<<<dim3(n_heads, B), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)win_kv_cache, (const __half*)cur_kv,
        attn_sink, inv_cos, inv_sin, (__half*)out, B, n_heads, D, n_win_valid, pos_base, rope_dim, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_fp4_e8m0_moe_ep4_f16(
    const void* x_f16,
    const uint8_t* w1_fp4, const uint8_t* w1_sc,
    const uint8_t* w3_fp4, const uint8_t* w3_sc,
    const uint8_t* w2_fp4, const uint8_t* w2_sc,
    const int32_t* topk_ids, const float* topk_w,
    void* y_f16, void* mid_f16, float* y_f32, int32_t* plan_buf,
    int32_t M, int32_t top_k, int32_t e_start, int32_t n_local,
    int32_t H, int32_t inter, float swiglu_limit, void* st
) {
    if (M <= 0 || M > 8 || top_k <= 0 || n_local <= 0 || n_local > 128 || (H & 31) != 0 || (inter & 31) != 0)
        return V100_ERR_INVALID_ARG;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    if (cudaMemsetAsync(y_f32, 0, (size_t)M * (size_t)H * sizeof(float), cst) != cudaSuccess) return V100_ERR_CUDA;
    sm70_ds41_fp4_moe_plan_kernel<<<1, ((n_local + 31) / 32) * 32, 0, cst>>>(
        topk_ids, topk_w, plan_buf, M, top_k, e_start, n_local);
    sm70_ds41_fp4_moe_gate_up_swiglu_kernel<<<dim3((inter + 3) / 4, n_local), dim3(32, 4), 0, cst>>>(
        (const __half*)x_f16, w1_fp4, w1_sc, w3_fp4, w3_sc, plan_buf, (__half*)mid_f16, H, inter, swiglu_limit);
    sm70_ds41_fp4_moe_down_accum_kernel<<<dim3((H + 3) / 4, n_local), dim3(32, 4), 0, cst>>>(
        (const __half*)mid_f16, w2_fp4, w2_sc, plan_buf, y_f32, H, inter);
    int64_t tot = (int64_t)M * (int64_t)H;
    sm70_ds41_f32_to_f16_clamp_kernel<<<(unsigned int)((tot + 255) / 256), 256, 0, cst>>>(y_f32, (__half*)y_f16, tot);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_f16_gemv_add_f32out(
    const void* x, const void* w, float* y_f32, int32_t N, int32_t K, void* st
) {
    if (N <= 0 || K <= 0 || (K & 7) != 0) return V100_ERR_INVALID_ARG;
    sm70_ds41_f16_gemv_add_f32out_kernel<<<(N + 3) / 4, dim3(32, 4), 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w, y_f32, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_top5_batch_f32(
    const float* logits, int32_t M, int32_t vocab_local, int32_t vocab_start,
    int32_t* out_ids, float* out_vals, uint32_t* out_bad, void* st
) {
    if (M <= 0 || vocab_local <= 0) return V100_ERR_INVALID_ARG;
    for (int32_t m = 0; m < M; ++m) {
        v100_status_t rc = v100_sm70_ds41_top5_f32(
            logits + (size_t)m * (size_t)vocab_local, vocab_local, vocab_start,
            out_ids + m * 5, out_vals + m * 5, out_bad + m, st);
        if (rc != V100_OK) return rc;
    }
    return V100_OK;
}

v100_status_t v100_sm70_ds41_softmax_stats_f32(
    const float* logits, int32_t vocab_local, int32_t vocab_start, int32_t target_id, float inv_temp,
    float* out3, void* st
) {
    if (vocab_local <= 0 || !logits || !out3) return V100_ERR_INVALID_ARG;
    sm70_ds41_softmax_stats_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits, vocab_local, vocab_start, target_id, inv_temp, out3);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}
// ============================================================================
// Stage 7: 32-Layer ViT + 3x3 Aligner + bias_vl + Masked Engram + Top64 Batch
// ============================================================================

__global__ void sm70_ds41_add_bias_f16_kernel(
    __half* __restrict__ x,
    const __half* __restrict__ bias,
    int32_t M, int32_t N
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * N;
    if (idx >= total) return;
    int32_t col = (int32_t)(idx % N);
    x[idx] = __float2half(__half2float(x[idx]) + __half2float(bias[col]));
}

__global__ void sm70_ds41_add_residual_f16_kernel(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2half(__half2float(dst[idx]) + __half2float(src[idx]));
}

__global__ void sm70_ds41_silu_mul_split_f16_kernel(
    const __half* __restrict__ w1_out,
    __half* __restrict__ out,
    int32_t M, int32_t inter
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * inter;
    if (idx >= total) return;
    int32_t m = (int32_t)(idx / inter);
    int32_t j = (int32_t)(idx % inter);
    const __half* row = w1_out + (size_t)m * (size_t)(2 * inter);
    float g = __half2float(row[j]);
    float u = __half2float(row[inter + j]);
    float sig = 1.0f / (1.0f + __expf(-g));
    out[idx] = __float2half((g * sig) * u);
}

__global__ void sm70_ds41_gelu_f16_kernel(
    __half* __restrict__ x,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __half2float(x[idx]);
    float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2half(y);
}

// Split wqkv [N, 3 * H * D] into head-major q/k/v [H, N, D] and apply half-split 2D RoPE to Q and K
__global__ void sm70_ds41_vit_qkv_2drope_f16_kernel(
    const __half* __restrict__ qkv,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    const float* __restrict__ cos_2d,
    const float* __restrict__ sin_2d,
    int32_t N, int32_t n_heads, int32_t hd
) {
    const int32_t half_hd = hd >> 1;
    const int32_t dim = n_heads * hd;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * n_heads * half_hd;
    if (idx >= total) return;
    int32_t d = (int32_t)(idx % half_hd);
    int64_t tmp = idx / half_hd;
    int32_t h = (int32_t)(tmp % n_heads);
    int32_t t = (int32_t)(tmp / n_heads);

    const float c = cos_2d[(size_t)t * half_hd + d];
    const float s = sin_2d[(size_t)t * half_hd + d];

    const __half* row = qkv + (size_t)t * (size_t)(3 * dim);
    const int32_t h_off = h * hd;
    const size_t dst_base = ((size_t)h * N + t) * hd;

    float q1 = __half2float(row[h_off + d]);
    float q2 = __half2float(row[h_off + d + half_hd]);
    q_out[dst_base + d]           = __float2half(q1 * c - q2 * s);
    q_out[dst_base + d + half_hd] = __float2half(q2 * c + q1 * s);

    float k1 = __half2float(row[dim + h_off + d]);
    float k2 = __half2float(row[dim + h_off + d + half_hd]);
    k_out[dst_base + d]           = __float2half(k1 * c - k2 * s);
    k_out[dst_base + d + half_hd] = __float2half(k2 * c + k1 * s);

    v_out[dst_base + d]           = row[2 * dim + h_off + d];
    v_out[dst_base + d + half_hd] = row[2 * dim + h_off + d + half_hd];
}

// Tiled bidirectional Flash-style SDPA for ViT (hd == 64, O(N) memory, FP32 accumulation)
// Input: q, k, v [n_heads, N, 64]; Output: out [N, n_heads * 64]
__global__ void sm70_ds41_vit_sdpa_hd64_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ out,
    int32_t N, int32_t n_heads, float scale
) {
    const int32_t h = blockIdx.y;
    if (h >= n_heads) return;
    const int32_t lane = threadIdx.x;   // 0..31
    const int32_t wy   = threadIdx.y;   // 0..3
    const int32_t tid  = wy * 32 + lane; // 0..127
    const int32_t q_base = blockIdx.x * 16 + wy * 4;

    const size_t h_off = (size_t)h * (size_t)N * 64;
    const __half* qh = q + h_off;
    const __half* kh = k + h_off;
    const __half* vh = v + h_off;

    float q0[4], q1[4], o0[4], o1[4], m_max[4], l_sum[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int32_t qr = q_base + r;
        if (qr < N) {
            const __half* qrow = qh + (size_t)qr * 64;
            q0[r] = __half2float(qrow[lane]);
            q1[r] = __half2float(qrow[lane + 32]);
        } else {
            q0[r] = 0.0f;
            q1[r] = 0.0f;
        }
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
    }

    __shared__ __half s_K[32][64];
    __shared__ __half s_V[32][64];

    for (int32_t kb = 0; kb < N; kb += 32) {
        // Cooperative load of 32 x 64 = 2048 halfs (16 halfs per thread across 128 threads)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int elem2 = tid + p * 128; // 0..1023 half2s
            int r_k = elem2 >> 5;      // 0..31
            int c_k = (elem2 & 31) << 1; // 0..62 even
            int32_t gk = kb + r_k;
            if (gk < N) {
                const __half2* kp = reinterpret_cast<const __half2*>(kh + (size_t)gk * 64 + c_k);
                const __half2* vp = reinterpret_cast<const __half2*>(vh + (size_t)gk * 64 + c_k);
                *reinterpret_cast<__half2*>(&s_K[r_k][c_k]) = *kp;
                *reinterpret_cast<__half2*>(&s_V[r_k][c_k]) = *vp;
            } else {
                *reinterpret_cast<__half2*>(&s_K[r_k][c_k]) = __float2half2_rn(0.0f);
                *reinterpret_cast<__half2*>(&s_V[r_k][c_k]) = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        int32_t k_lim = (kb + 32 <= N) ? 32 : (N - kb);
        for (int32_t bk = 0; bk < k_lim; ++bk) {
            float k0 = __half2float(s_K[bk][lane]);
            float k1 = __half2float(s_K[bk][lane + 32]);
            float v0 = __half2float(s_V[bk][lane]);
            float v1 = __half2float(s_V[bk][lane + 32]);

            float d0 = q0[0] * k0 + q1[0] * k1;
            float d1 = q0[1] * k0 + q1[1] * k1;
            float d2 = q0[2] * k0 + q1[2] * k1;
            float d3 = q0[3] * k0 + q1[3] * k1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                d3 += __shfl_xor_sync(0xffffffffu, d3, off);
            }
            float sc[4] = { d0 * scale, d1 * scale, d2 * scale, d3 * scale };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s_val = sc[r];
                float mn = fmaxf(m_max[r], s_val);
                float a = __expf(m_max[r] - mn);
                float p = __expf(s_val - mn);
                l_sum[r] = l_sum[r] * a + p;
                o0[r] = o0[r] * a + p * v0;
                o1[r] = o1[r] * a + p * v1;
                m_max[r] = mn;
            }
        }
        __syncthreads();
    }

    const int32_t dim = n_heads * 64;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int32_t qr = q_base + r;
        if (qr < N) {
            float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            __half* orow = out + (size_t)qr * dim + h * 64;
            orow[lane]      = __float2half(o0[r] * inv);
            orow[lane + 32] = __float2half(o1[r] * inv);
        }
    }
}

// 3x3 zero-padded channel-first unfold matching vision.py Aligner
// x: [n_h * n_w, dim] -> out: [n_llm_h * n_llm_w, dim * 9]
__global__ void sm70_ds41_vit_unfold3x3_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int32_t n_h, int32_t n_w, int32_t n_llm_h, int32_t n_llm_w, int32_t dim
) {
    const int32_t out_cols = dim * 9;
    const int64_t total = (int64_t)n_llm_h * n_llm_w * out_cols;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t col = (int32_t)(idx % out_cols);
    int32_t row = (int32_t)(idx / out_cols);
    int32_t bx = row % n_llm_w;
    int32_t by = row / n_llm_w;
    int32_t c = col / 9;
    int32_t k = col % 9;
    int32_t dy = k / 3;
    int32_t dx = k % 3;
    int32_t ih = by * 3 + dy;
    int32_t iw = bx * 3 + dx;
    if (ih < n_h && iw < n_w) {
        out[idx] = x[((size_t)ih * n_w + iw) * dim + c];
    } else {
        out[idx] = __float2half(0.0f);
    }
}

// Router top-k with per-token image_mask selecting bias_vl vs bias
__global__ void sm70_ds41_router_topk_vl_kernel(
    const __half* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const uint8_t* __restrict__ image_mask,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t M, int32_t num_experts, int32_t top_k, float route_scale
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x;
    __shared__ float s_scores[512];
    __shared__ float s_sel[512];
    __shared__ int32_t s_ids[16];
    __shared__ float s_ws[16];

    const float* use_bias = (image_mask && image_mask[m] != 0 && bias_vl) ? bias_vl : bias;
    const __half* row = logits + (size_t)m * num_experts;
    for (int i = lane; i < num_experts; i += 32) {
        float v = __half2float(row[i]);
        float sp = (v > 20.0f) ? v : log1pf(__expf(v));
        float s = sqrtf(fmaxf(sp, 0.0f));
        s_scores[i] = s;
        s_sel[i] = use_bias ? (s + use_bias[i]) : s;
    }
    __syncwarp();

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_i = -1;
        for (int i = lane; i < num_experts; i += 32) {
            float sv = s_sel[i];
            if (sv > best_v || (sv == best_v && (best_i < 0 || i < best_i))) {
                best_v = sv;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_ids[k] = best_i;
            float w = (best_i >= 0) ? s_scores[best_i] : 0.0f;
            s_ws[k] = w;
            wsum += w;
            if (best_i >= 0) s_sel[best_i] = -1e38f;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float inv = (wsum > 1e-20f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t)m * top_k + k] = s_ids[k];
            topk_w[(size_t)m * top_k + k] = s_ws[k] * inv;
        }
    }
}

// Masked Engram gate-add (FP32 hyper stream): skips Engram residual when image_mask[m] != 0
__global__ void sm70_ds41_engram_gate_add_masked_f32_kernel(
    const float* __restrict__ h_in,
    const __half* __restrict__ key_in,
    const __half* __restrict__ val_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const uint8_t* __restrict__ image_mask,
    float* __restrict__ h_out,
    int32_t M, int32_t H, float rms_eps
) {
    int s = blockIdx.x;
    int m = blockIdx.y;
    if (s >= 4 || m >= M) return;
    int tid = threadIdx.x;
    size_t off = ((size_t)m * 4 + s) * H;
    const float* hr = h_in + off;
    float* dst = h_out + off;
    if (image_mask && image_mask[m] != 0) {
        if (dst != hr) {
            for (int d = tid; d < H; d += 256) dst[d] = hr[d];
        }
        return;
    }
    int wid = tid >> 5;
    int lane = tid & 31;
    const __half* kr = key_in + off;
    const __half* vr = val_in + (size_t)m * H;
    const float* qw = q_norm_w ? (q_norm_w + (size_t)s * H) : nullptr;
    const float* kw = k_norm_w ? (k_norm_w + (size_t)s * H) : nullptr;

    __shared__ float s_h2[8], s_k2[8], s_dot[8];
    __shared__ float s_gate;

    float lh2 = 0.0f, lk2 = 0.0f, ldot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float hv = hr[d];
        float kv = __half2float(kr[d]);
        float w = (qw ? qw[d] : 1.0f) * (kw ? kw[d] : 1.0f);
        lh2  = fmaf(hv, hv, lh2);
        lk2  = fmaf(kv, kv, lk2);
        ldot = fmaf(hv * w, kv, ldot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lh2  += __shfl_xor_sync(0xffffffffu, lh2, o);
        lk2  += __shfl_xor_sync(0xffffffffu, lk2, o);
        ldot += __shfl_xor_sync(0xffffffffu, ldot, o);
    }
    if (lane == 0) { s_h2[wid] = lh2; s_k2[wid] = lk2; s_dot[wid] = ldot; }
    __syncthreads();
    if (tid == 0) {
        float th2 = 0.0f, tk2 = 0.0f, tdot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { th2 += s_h2[w]; tk2 += s_k2[w]; tdot += s_dot[w]; }
        float rh = rsqrtf(th2 / (float)H + rms_eps);
        float rk = rsqrtf(tk2 / (float)H + rms_eps);
        float scalar = (tdot * rh * rk) * rsqrtf((float)H);
        float ssqrt = copysignf(sqrtf(fabsf(scalar) + 1e-6f), scalar);
        s_gate = 1.0f / (1.0f + __expf(-ssqrt));
    }
    __syncthreads();
    float gate = s_gate;
    for (int d = tid; d < H; d += 256) {
        dst[d] = fmaf(gate, __half2float(vr[d]), hr[d]);
    }
}

// Fast batch Top-64 per row (M rows x vocab_local): each of 256 threads keeps local top-4 -> 1024 pool -> top-64
__global__ void sm70_ds41_top64_batch_f32_kernel(
    const float* __restrict__ logits,
    int32_t M, int32_t vocab_local, int32_t vocab_start,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_bad
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* row = logits + (size_t)m * (size_t)vocab_local;

    float lv[4] = { -1e38f, -1e38f, -1e38f, -1e38f };
    int32_t li[4] = { -1, -1, -1, -1 };
    uint32_t lbad = 0;

    for (int32_t i = tid; i < vocab_local; i += 256) {
        float v = row[i];
        if (!isfinite(v)) { lbad++; continue; }
        if (v > lv[3] || (v == lv[3] && (li[3] < 0 || i < li[3]))) {
            lv[3] = v; li[3] = i;
            if (lv[3] > lv[2] || (lv[3] == lv[2] && li[3] < li[2])) { float tv = lv[2]; int32_t ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti; }
            if (lv[2] > lv[1] || (lv[2] == lv[1] && li[2] < li[1])) { float tv = lv[1]; int32_t ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti; }
            if (lv[1] > lv[0] || (lv[1] == lv[0] && li[1] < li[0])) { float tv = lv[0]; int32_t ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti; }
        }
    }

    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    __shared__ uint32_t s_bad[8];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_ws[8];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_v[tid * 4 + j] = lv[j];
        s_i[tid * 4 + j] = li[j];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lbad += __shfl_xor_sync(0xffffffffu, lbad, o);
    if (lane == 0) s_bad[wid] = lbad;
    __syncthreads();

    if (tid == 0) {
        uint32_t tb = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tb += s_bad[w];
        if (out_bad) out_bad[m] = tb;
    }

    int32_t* oids = out_ids + (size_t)m * 64;
    float* ovals = out_vals + (size_t)m * 64;

    for (int k = 0; k < 64; ++k) {
        float bv = -1e38f;
        int32_t bi = -1;
        int32_t bs = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int slot = tid * 4 + j;
            float v = s_v[slot];
            int32_t ii = s_i[slot];
            if (ii >= 0 && (v > bv || (v == bv && (bi < 0 || ii < bi)))) {
                bv = v; bi = ii; bs = slot;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            int32_t os = __shfl_xor_sync(0xffffffffu, bs, o);
            if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; s_ws[wid] = bs; }
        __syncthreads();
        if (tid == 0) {
            float gb = -1e38f; int32_t gi = -1; int32_t gs = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float ov = s_wv[w]; int32_t oi = s_wi[w]; int32_t os = s_ws[w];
                if (oi >= 0 && (ov > gb || (ov == gb && (gi < 0 || oi < gi)))) {
                    gb = ov; gi = oi; gs = os;
                }
            }
            oids[k] = (gi >= 0) ? (vocab_start + gi) : -1;
            ovals[k] = gb;
            if (gs >= 0) { s_v[gs] = -1e38f; s_i[gs] = -1; }
        }
        __syncthreads();
    }
}

extern "C" {

v100_status_t v100_sm70_ds41_gemm_f16_tc(
    const void* x, const void* w, void* y,
    int32_t M, int32_t N, int32_t K, int32_t add_inplace, void* st
) {
    if (M <= 0 || N <= 0 || K <= 0 || !x || !w || !y) return V100_ERR_INVALID_ARG;
    int dev = 0;
    cudaGetDevice(&dev);
    cublasHandle_t h = ds41_get_cublas(dev, static_cast<cudaStream_t>(st));
    if (!h) return V100_ERR_CUDA;
    const float alpha = 1.0f;
    const float beta = add_inplace ? 1.0f : 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16F, K,
        x, CUDA_R_16F, K,
        &beta,
        y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_add_bias_f16(
    void* x, const void* bias, int32_t M, int32_t N, void* st
) {
    if (M <= 0 || N <= 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * N;
    int64_t blocks = (total + 255) / 256;
    sm70_ds41_add_bias_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)x, (const __half*)bias, M, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_add_residual_f16(
    void* dst, const void* src, int64_t n, void* st
) {
    if (n <= 0) return V100_ERR_INVALID_ARG;
    int64_t blocks = (n + 255) / 256;
    sm70_ds41_add_residual_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)dst, (const __half*)src, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_silu_mul_split_f16(
    const void* w1_out, void* out, int32_t M, int32_t inter, void* st
) {
    if (M <= 0 || inter <= 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)M * inter;
    int64_t blocks = (total + 255) / 256;
    sm70_ds41_silu_mul_split_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)w1_out, (__half*)out, M, inter);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_gelu_f16(
    void* x, int64_t n, void* st
) {
    if (n <= 0) return V100_ERR_INVALID_ARG;
    int64_t blocks = (n + 255) / 256;
    sm70_ds41_gelu_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)x, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_vit_qkv_2drope_f16(
    const void* qkv, void* q_out, void* k_out, void* v_out,
    const float* cos_2d, const float* sin_2d,
    int32_t N, int32_t n_heads, int32_t hd, void* st
) {
    if (N <= 0 || n_heads <= 0 || hd <= 0 || (hd & 1) != 0) return V100_ERR_INVALID_ARG;
    int64_t total = (int64_t)N * n_heads * (hd >> 1);
    int64_t blocks = (total + 255) / 256;
    sm70_ds41_vit_qkv_2drope_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv, (__half*)q_out, (__half*)k_out, (__half*)v_out,
        cos_2d, sin_2d, N, n_heads, hd);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_vit_sdpa_f16(
    const void* q, const void* k, const void* v, void* out,
    int32_t N, int32_t n_heads, int32_t hd, void* st
) {
    if (N <= 0 || n_heads <= 0 || hd != 64) return V100_ERR_INVALID_ARG;
    dim3 b(32, 4);
    dim3 g((unsigned int)((N + 15) / 16), (unsigned int)n_heads);
    float scale = 1.0f / sqrtf((float)hd);
    sm70_ds41_vit_sdpa_hd64_f16_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)k, (const __half*)v, (__half*)out, N, n_heads, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_vit_unfold3x3_f16(
    const void* x, void* out, int32_t n_h, int32_t n_w, int32_t dim, void* st
) {
    if (n_h <= 0 || n_w <= 0 || dim <= 0) return V100_ERR_INVALID_ARG;
    int32_t n_llm_h = (n_h + 2) / 3;
    int32_t n_llm_w = (n_w + 2) / 3;
    int64_t total = (int64_t)n_llm_h * n_llm_w * dim * 9;
    int64_t blocks = (total + 255) / 256;
    sm70_ds41_vit_unfold3x3_f16_kernel<<<(unsigned int)blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (__half*)out, n_h, n_w, n_llm_h, n_llm_w, dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_router_topk_vl_f16(
    const void* logits, const float* bias, const float* bias_vl, const uint8_t* image_mask,
    int32_t* topk_ids, float* topk_w,
    int32_t M, int32_t num_experts, int32_t top_k, float route_scale, void* st
) {
    if (M <= 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16 || top_k > num_experts)
        return V100_ERR_INVALID_ARG;
    sm70_ds41_router_topk_vl_kernel<<<(unsigned int)M, 32, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits, bias, bias_vl, image_mask, topk_ids, topk_w, M, num_experts, top_k, route_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_engram_gate_add_masked_f32(
    const float* h_in_f32, const void* key_in_f16, const void* val_in_f16,
    const float* q_norm_w, const float* k_norm_w, const uint8_t* image_mask,
    float* h_out_f32, int32_t M, int32_t H, float rms_eps, void* st
) {
    if (M <= 0 || H <= 0) return V100_ERR_INVALID_ARG;
    dim3 g(4, (unsigned int)M);
    sm70_ds41_engram_gate_add_masked_f32_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        h_in_f32, (const __half*)key_in_f16, (const __half*)val_in_f16,
        q_norm_w, k_norm_w, image_mask, h_out_f32, M, H, rms_eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_ds41_top64_batch_f32(
    const float* logits, int32_t M, int32_t vocab_local, int32_t vocab_start,
    int32_t* out_ids, float* out_vals, uint32_t* out_bad, void* st
) {
    if (M <= 0 || vocab_local <= 0 || !logits || !out_ids || !out_vals) return V100_ERR_INVALID_ARG;
    sm70_ds41_top64_batch_f32_kernel<<<(unsigned int)M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits, M, vocab_local, vocab_start, out_ids, out_vals, out_bad);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

} // extern "C"
