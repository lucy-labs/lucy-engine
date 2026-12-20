#include "v100_sm70_abi.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(LUCY_TARGET_SM60) || defined(LUCY_TARGET_SM61)
#ifndef LUCY_NO_WMMA
#define LUCY_NO_WMMA 1
#endif
#endif
#ifndef LUCY_NO_WMMA
#include <mma.h>
#endif
#include "sm60_p100_compat.cuh"
#include "sm121_blackwell.cuh"
#include <cublas_v2.h>
#include <math.h>

#ifndef LUCY_NO_WMMA
using namespace nvcuda;
#endif

namespace {

__device__ __constant__ float c_fp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float decode_fp4_e2m1(uint32_t nib) {
    return c_fp4_e2m1_lut[nib & 0xFu];
}

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const int32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    float val = (exp == 0) ? ldexpf((float)mant, -9) : ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
    return sign ? -val : val;
}

__global__ void sm70_nvfp4_e2m1_gemv_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row_n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t batch_m = blockIdx.y;
    if (row_n >= N || batch_m >= M) return;

    const int32_t k_vec4 = K >> 5;
    const __half2* x2 = reinterpret_cast<const __half2*>(x + (size_t)batch_m * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_packed + (size_t)row_n * (K >> 3));
    const __half2* s2 = reinterpret_cast<const __half2*>(scales + (size_t)row_n * (K >> 4));

    float acc = 0.0f;
    for (int32_t v = lane; v < k_vec4; v += 32) {
        uint4 pack4 = __ldg(w4 + v);
        float2 sc2 = __half22float2(__ldg(s2 + v));
        uint32_t words[4] = {pack4.x, pack4.y, pack4.z, pack4.w};
        int32_t x_base = v << 4;
        #pragma unroll
        for (int w_i = 0; w_i < 4; ++w_i) {
            uint32_t packed = words[w_i];
            float sc = (w_i < 2) ? sc2.x : sc2.y;
            #pragma unroll
            for (int h_i = 0; h_i < 4; ++h_i) {
                float2 xf = __half22float2(__ldg(x2 + x_base + w_i * 4 + h_i));
                uint32_t n0 = (packed >> (h_i * 8)) & 0xFu;
                uint32_t n1 = (packed >> (h_i * 8 + 4)) & 0xFu;
                acc += (xf.x * decode_fp4_e2m1(n0) + xf.y * decode_fp4_e2m1(n1)) * sc;
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)batch_m * N + row_n] = __float2half(acc);
}

__global__ void sm70_awq_int4_gemv_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    const uint32_t* __restrict__ zeros_packed,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K, int32_t group_shift
) {
    const int32_t row_n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t batch_m = blockIdx.y;
    if (row_n >= N || batch_m >= M) return;

    const int32_t k_vec4 = K >> 5;
    const int32_t num_groups = K >> group_shift;
    const int32_t vec_to_group = group_shift - 5;
    const __half2* x2 = reinterpret_cast<const __half2*>(x + (size_t)batch_m * K);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_packed + (size_t)row_n * (K >> 3));
    const __half* s_row = scales + (size_t)row_n * num_groups;
    const uint32_t* z_row = zeros_packed ? (zeros_packed + (size_t)row_n * ((num_groups + 7) >> 3)) : nullptr;

    float acc = 0.0f;
    for (int32_t v = lane; v < k_vec4; v += 32) {
        uint4 pack4 = __ldg(w4 + v);
        int32_t g = v >> vec_to_group;
        float sc = __half2float(__ldg(s_row + g));
        float zp = z_row ? (float)((__ldg(z_row + (g >> 3)) >> ((g & 7) * 4)) & 0xFu) : 8.0f;
        uint32_t words[4] = {pack4.x, pack4.y, pack4.z, pack4.w};
        int32_t x_base = v << 4;
        float local_sum = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 4; ++w_i) {
            uint32_t packed = words[w_i];
            #pragma unroll
            for (int h_i = 0; h_i < 4; ++h_i) {
                float2 xf = __half22float2(__ldg(x2 + x_base + w_i * 4 + h_i));
                float q0 = (float)((packed >> (h_i * 8)) & 0xFu) - zp;
                float q1 = (float)((packed >> (h_i * 8 + 4)) & 0xFu) - zp;
                local_sum += xf.x * q0 + xf.y * q1;
            }
        }
        acc += local_sum * sc;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)batch_m * N + row_n] = __float2half(acc);
}

__global__ void sm70_fp16_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row_n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t batch_m = blockIdx.y;
    if (row_n >= N || batch_m >= M) return;

    const __half2* x2 = reinterpret_cast<const __half2*>(x + (size_t)batch_m * K);
    const __half2* w2 = reinterpret_cast<const __half2*>(w + (size_t)row_n * K);
    const int32_t k2 = K >> 1;

    float acc = 0.0f;
    for (int32_t i = lane; i < k2; i += 32) {
        float2 xf = __half22float2(__ldg(x2 + i));
        float2 wf = __half22float2(__ldg(w2 + i));
        acc += xf.x * wf.x + xf.y * wf.y;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)batch_m * N + row_n] = __float2half(acc);
}

#ifndef LUCY_NO_WMMA
__global__ void sm70_wmma_quant_gemm_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ w_packed,
    const __half* __restrict__ scales,
    __half* __restrict__ y,
    int32_t M, int32_t N, int32_t K, int32_t quant_mode
) {
    constexpr int WM = 16, WN = 16, WK = 16;
    constexpr int PAD = 8;
    constexpr int LD_SMEM = WK + PAD;

    const int warp_id = threadIdx.x >> 5;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int block_m = blockIdx.y * 32;
    const int block_n = blockIdx.x * 32;
    const int tid = threadIdx.x;

    __shared__ __half smem_a[2][32][LD_SMEM];
    __shared__ __half smem_b[2][32][LD_SMEM];
    __shared__ float smem_c[32][32];

    wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    const uint32_t* w_u32 = static_cast<const uint32_t*>(w_packed);
    const __half* w_f16 = static_cast<const __half*>(w_packed);

    auto load_tile = [&](int buf_idx, int k0) {
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gm = block_m + r, gk = k0 + c;
            smem_a[buf_idx][r][c] = (gm < M && gk < K) ? __ldg(x + (size_t)gm * K + gk) : __float2half(0.0f);
        }
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gn = block_n + r, gk = k0 + c;
            __half val = __float2half(0.0f);
            if (gn < N && gk < K) {
                if (quant_mode == V100_QUANT_FP16) {
                    val = __ldg(w_f16 + (size_t)gn * K + gk);
                } else {
                    uint32_t pack = __ldg(w_u32 + (size_t)gn * (K >> 3) + (gk >> 3));
                    uint32_t nib = (pack >> ((gk & 7) * 4)) & 0xFu;
                    if (quant_mode == V100_QUANT_NVFP4) {
                        float sc = __half2float(__ldg(scales + (size_t)gn * (K >> 4) + (gk >> 4)));
                        val = __float2half(decode_fp4_e2m1(nib) * sc);
                    } else {
                        int gshift = (quant_mode == V100_QUANT_AWQ_INT4_G128) ? 7 : 5;
                        float sc = __half2float(__ldg(scales + (size_t)gn * (K >> gshift) + (gk >> gshift)));
                        val = __float2half(((float)((int32_t)nib - 8)) * sc);
                    }
                }
            }
            smem_b[buf_idx][r][c] = val;
        }
    };

    int num_tiles = (K + WK - 1) / WK;
    load_tile(0, 0);
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int cur = t & 1;
        int nxt = cur ^ 1;
        wmma::load_matrix_sync(frag_a, &smem_a[cur][warp_m * 16][0], LD_SMEM);
        wmma::load_matrix_sync(frag_b, &smem_b[cur][warp_n * 16][0], LD_SMEM);
        if (t + 1 < num_tiles) {
            load_tile(nxt, (t + 1) * WK);
        }
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem_c[warp_m * 16][warp_n * 16], frag_c, 32, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        int gm = block_m + r, gn = block_n + c;
        if (gm < M && gn < N) y[(size_t)gm * N + gn] = __float2half(smem_c[r][c]);
    }
}
#endif


__global__ void sm70_moe_grouped_linear_kernel(
    const __half* __restrict__ x,
    const void* __restrict__ w_experts,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    __half* __restrict__ y,
    int32_t num_tokens, int32_t top_k, int32_t N, int32_t K, int32_t quant_mode
) {
    const int32_t row_n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t tok = blockIdx.y;
    if (row_n >= N || tok >= num_tokens) return;

    const __half2* x2 = reinterpret_cast<const __half2*>(x + (size_t)tok * K);
    const int32_t k_vec4 = K >> 5;
    const uint32_t* w_u32 = static_cast<const uint32_t*>(w_experts);
    const __half* w_f16 = static_cast<const __half*>(w_experts);
    const size_t expert_w_stride_u32 = (size_t)N * (K >> 3);
    const size_t expert_w_stride_f16 = (size_t)N * K;
    const int32_t gshift = (quant_mode == V100_QUANT_NVFP4) ? 4 : ((quant_mode == V100_QUANT_AWQ_INT4_G128) ? 7 : 5);
    const size_t expert_s_stride = (size_t)N * (K >> gshift);

    float total_acc = 0.0f;
    for (int32_t e = 0; e < top_k; ++e) {
        const int32_t eid = expert_ids[tok * top_k + e];
        const float ew = expert_weights[tok * top_k + e];
        if (eid < 0 || ew == 0.0f) continue;

        float acc = 0.0f;
        if (quant_mode == V100_QUANT_FP16) {
            const __half2* w2 = reinterpret_cast<const __half2*>(w_f16 + (size_t)eid * expert_w_stride_f16 + (size_t)row_n * K);
            for (int32_t i = lane; i < (K >> 1); i += 32) {
                float2 xf = __half22float2(__ldg(x2 + i));
                float2 wf = __half22float2(__ldg(w2 + i));
                acc += xf.x * wf.x + xf.y * wf.y;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_u32 + (size_t)eid * expert_w_stride_u32 + (size_t)row_n * (K >> 3));
            const __half* s_row = scales + (size_t)eid * expert_s_stride + (size_t)row_n * (K >> gshift);
            const int32_t vec_to_group = (gshift >= 5) ? (gshift - 5) : 0;
            for (int32_t v = lane; v < k_vec4; v += 32) {
                uint4 pack4 = __ldg(w4 + v);
                uint32_t words[4] = {pack4.x, pack4.y, pack4.z, pack4.w};
                int32_t x_base = v << 4;
                #pragma unroll
                for (int w_i = 0; w_i < 4; ++w_i) {
                    uint32_t packed = words[w_i];
                    int32_t g = (quant_mode == V100_QUANT_NVFP4) ? (v * 2 + (w_i >> 1)) : (v >> vec_to_group);
                    float sc = __half2float(__ldg(s_row + g));
                    #pragma unroll
                    for (int h_i = 0; h_i < 4; ++h_i) {
                        float2 xf = __half22float2(__ldg(x2 + x_base + w_i * 4 + h_i));
                        uint32_t n0 = (packed >> (h_i * 8)) & 0xFu;
                        uint32_t n1 = (packed >> (h_i * 8 + 4)) & 0xFu;
                        float w0 = (quant_mode == V100_QUANT_NVFP4) ? decode_fp4_e2m1(n0) : (float)((int32_t)n0 - 8);
                        float w1 = (quant_mode == V100_QUANT_NVFP4) ? decode_fp4_e2m1(n1) : (float)((int32_t)n1 - 8);
                        acc += (xf.x * w0 + xf.y * w1) * sc;
                    }
                }
            }
        }
        total_acc += ew * warp_reduce_sum(acc);
    }
    if (lane == 0) y[(size_t)tok * N + row_n] = __float2half(total_acc);
}

__global__ void sm70_fused_rmsnorm_rope_kernel(
    const __half* __restrict__ x, const __half* __restrict__ weight,
    const int32_t* __restrict__ positions, __half* __restrict__ out,
    int32_t hidden_size, int32_t head_dim, float eps, float rope_theta
) {
    const int32_t tok = blockIdx.x, tid = threadIdx.x, stride = blockDim.x;
    const __half* x_row = x + (size_t)tok * hidden_size;
    __half* o_row = out + (size_t)tok * hidden_size;
    float ss = 0.0f;
    for (int32_t i = tid; i < hidden_size; i += stride) {
        float v = __half2float(__ldg(x_row + i));
        ss += v * v;
    }
    __shared__ float smem[32];
    float wsum = warp_reduce_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) smem[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    const float pos = (float)positions[tok];
    const int32_t half_hd = head_dim >> 1, num_pairs = hidden_size >> 1;
    for (int32_t p = tid; p < num_pairs; p += stride) {
        int32_t d_in_head = p % half_hd;
        int32_t i0 = (p / half_hd) * head_dim + d_in_head;
        int32_t i1 = i0 + half_hd;
        float v0 = __half2float(__ldg(x_row + i0)) * inv_rms * __half2float(__ldg(weight + i0));
        float v1 = __half2float(__ldg(x_row + i1)) * inv_rms * __half2float(__ldg(weight + i1));
        float freq = powf(rope_theta, -2.0f * (float)d_in_head / (float)head_dim);
        float c, s;
        __sincosf(pos * freq, &s, &c);
        o_row[i0] = __float2half(v0 * c - v1 * s);
        o_row[i1] = __float2half(v0 * s + v1 * c);
    }
}

__global__ void sm70_fused_residual_rmsnorm_kernel(
    __half* __restrict__ residual, const __half* __restrict__ delta,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t hidden_size, float eps
) {
    const int32_t tok = blockIdx.x, tid = threadIdx.x, stride = blockDim.x;
    __half* r_row = residual + (size_t)tok * hidden_size;
    const __half* d_row = delta + (size_t)tok * hidden_size;
    __half* o_row = out + (size_t)tok * hidden_size;
    float ss = 0.0f;
    for (int32_t i = tid; i < hidden_size; i += stride) {
        float v = __half2float(r_row[i]) + __half2float(__ldg(d_row + i));
        r_row[i] = __float2half(v);
        ss += v * v;
    }
    __shared__ float smem[32];
    float wsum = warp_reduce_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) smem[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int32_t i = tid; i < hidden_size; i += stride) {
        o_row[i] = __float2half(__half2float(r_row[i]) * inv_rms * __half2float(__ldg(weight + i)));
    }
}

__global__ void sm70_flash_decode_gqa_splitk_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out,
    int32_t max_seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t is_fp8_kv, float kv_scale
) {
    constexpr int NUM_WARPS = 4;
    const int32_t b = blockIdx.y, h = blockIdx.x;
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t kv_h = h / (num_heads / num_kv_heads);
    const int32_t seq_len = seq_lens[b];
    const float sm_scale = rsqrtf((float)head_dim);

    const __half* q_ptr = q + ((size_t)b * num_heads + h) * head_dim;
    __half* o_ptr = out + ((size_t)b * num_heads + h) * head_dim;

    float q_reg[8], o_reg[8];
    const int32_t elems_per_lane = (head_dim + 31) >> 5;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? __half2float(__ldg(q_ptr + d)) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_i = -1e30f, l_i = 0.0f;
    const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache);
    const __half* k_f16 = static_cast<const __half*>(k_cache);
    const __half* v_f16 = static_cast<const __half*>(v_cache);
    const size_t b_stride = (size_t)max_seq_len * num_kv_heads * head_dim;
    const size_t t_stride = (size_t)num_kv_heads * head_dim;

    for (int32_t t = warp_id; t < seq_len; t += NUM_WARPS) {
        size_t base = (size_t)b * b_stride + (size_t)t * t_stride + (size_t)kv_h * head_dim;
        float qk = 0.0f;
        for (int i = 0; i < elems_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                float kv = is_fp8_kv ? (decode_fp8_e4m3(__ldg(k_u8 + base + d)) * kv_scale) : __half2float(__ldg(k_f16 + base + d));
                qk += q_reg[i] * kv;
            }
        }
        float score = __shfl_sync(0xffffffffu, warp_reduce_sum(qk) * sm_scale, 0);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int i = 0; i < elems_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                float vv = is_fp8_kv ? (decode_fp8_e4m3(__ldg(v_u8 + base + d)) * kv_scale) : __half2float(__ldg(v_f16 + base + d));
                o_reg[i] = o_reg[i] * alpha + p * vv;
            }
        }
    }

    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_o[NUM_WARPS][256];
    if (lane == 0) { sm_m[warp_id] = m_i; sm_l[warp_id] = l_i; }
    for (int i = 0; i < elems_per_lane; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) sm_o[warp_id][d] = o_reg[i];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_max) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_max) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_max) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_max) : 0.0f;
        float l_tot = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int i = 0; i < elems_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                float val = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
                o_ptr[d] = __float2half(val * inv_l);
            }
        }
    }
}

__global__ void sm70_gdn_linear_attn_step_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    float* __restrict__ state, __half* __restrict__ out,
    int32_t num_heads, int32_t head_dim
) {
    const int32_t b = blockIdx.y, h = blockIdx.x, r = threadIdx.x;
    const size_t bh = (size_t)b * num_heads + h;
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    if (r < head_dim) {
        s_q[r] = __half2float(__ldg(q + bh * head_dim + r));
        s_k[r] = __half2float(__ldg(k + bh * head_dim + r));
    }
    __syncthreads();
    if (r >= head_dim) return;

    float* s_row = state + (bh * head_dim + r) * head_dim;
    const float g = decay[bh];
    const float bt = beta[bh];
    const float vr = __half2float(__ldg(v + bh * head_dim + r));

    float sk = 0.0f, sq = 0.0f, kq = 0.0f;
    for (int32_t c = 0; c < head_dim; ++c) {
        float sc = s_row[c] * g;
        float kc = s_k[c];
        float qc = s_q[c];
        sk += sc * kc;
        sq += sc * qc;
        kq += kc * qc;
    }
    const float delta = bt * (vr - sk);

    out[bh * head_dim + r] = __float2half(sq + delta * kq);

    for (int32_t c = 0; c < head_dim; ++c) {
        s_row[c] = s_row[c] * g + delta * s_k[c];
    }
}

__global__ void sm70_nvlink_allreduce_kernel(
    __half2* __restrict__ local_buf, __half2* const* __restrict__ peer_bufs,
    uint32_t* const* __restrict__ peer_flags, uint32_t step_seq,
    int32_t num_half2, int32_t rank, int32_t world_size
) {
    if (peer_flags && blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        *peer_flags[rank] = step_seq;
        for (int32_t r = 0; r < world_size; ++r) {
            volatile uint32_t* f = peer_flags[r];
            while (*f < step_seq) {}
        }
    }
    if (peer_flags && blockIdx.x == 0) __syncthreads();
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_half2) return;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int32_t r = 0; r < world_size; ++r) {
        float2 v = __half22float2(peer_bufs[r][idx]);
        acc.x += v.x; acc.y += v.y;
    }
    local_buf[idx] = __float22half2_rn(acc);
}

__global__ void sm70_relaxed_verify_topk_kernel(
    const int32_t* __restrict__ draft_tokens, const int32_t* __restrict__ target_topk_ids,
    const float* __restrict__ target_topk_logits, int32_t* __restrict__ accepted_tokens,
    int32_t* __restrict__ accepted_counts, int32_t batch_size, int32_t k_spec, v100_relax_cfg_t cfg
) {
    int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    const int32_t stride_pos = cfg.top_k;
    const int32_t stride_b_pos = (k_spec + 1) * stride_pos;
    const int32_t* d_row = draft_tokens + (size_t)b * k_spec;
    const int32_t* id_base = target_topk_ids + (size_t)b * stride_b_pos;
    const float* lg_base = target_topk_logits + (size_t)b * stride_b_pos;
    int32_t* out_row = accepted_tokens + (size_t)b * (k_spec + 1);
    int32_t count = 0; bool all_ok = true;
    for (int32_t s = 0; s < k_spec; ++s) {
        const int32_t draft_id = d_row[s];
        const int32_t* ids = id_base + s * stride_pos;
        const float* lgs = lg_base + s * stride_pos;
        const int32_t top1_id = ids[0]; const float top1_lg = lgs[0];
        bool accept = (draft_id == top1_id);
        if (!accept && !cfg.strict_greedy) {
            for (int32_t k = 1; k < cfg.top_k; ++k) {
                if (ids[k] == draft_id) {
                    float diff = top1_lg - lgs[k];
                    if (diff <= cfg.max_logit_margin && expf(-diff) >= cfg.min_prob_ratio) accept = true;
                    break;
                }
            }
        }
        if (accept) { out_row[count++] = draft_id; }
        else { out_row[count++] = top1_id; all_ok = false; break; }
    }
    if (all_ok) out_row[count++] = id_base[k_spec * stride_pos];
    accepted_counts[b] = count;
}

__global__ void sm70_dequant_fp16_block_kernel(
    const uint32_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    const uint32_t* __restrict__ zeros_packed,
    __half2* __restrict__ out_f16x2,
    int32_t N, int32_t K, int32_t quant_mode
) {
    const int32_t k_vec4 = K >> 5;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = N * k_vec4;
    if (idx >= total) return;

    const int32_t row_n = idx / k_vec4;
    const int32_t v = idx % k_vec4;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_packed + (size_t)row_n * (K >> 3));
    uint4 pack4 = __ldg(w4 + v);
    uint32_t words[4] = {pack4.x, pack4.y, pack4.z, pack4.w};

    const int32_t gshift = (quant_mode == V100_QUANT_NVFP4) ? 4 : ((quant_mode == V100_QUANT_AWQ_INT4_G128) ? 7 : 5);
    const __half* s_row = scales + (size_t)row_n * (K >> gshift);
    const uint32_t* z_row = zeros_packed ? (zeros_packed + (size_t)row_n * (((K >> gshift) + 7) >> 3)) : nullptr;
    __half2* o_base = out_f16x2 + ((size_t)row_n * (K >> 1) + ((size_t)v << 4));

    #pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
        uint32_t packed = words[w_i];
        int32_t g = (quant_mode == V100_QUANT_NVFP4) ? (v * 2 + (w_i >> 1)) : (v >> (gshift - 5));
        float sc = __half2float(__ldg(s_row + g));
        float zp = z_row ? (float)((__ldg(z_row + (g >> 3)) >> ((g & 7) * 4)) & 0xFu) : 8.0f;
        #pragma unroll
        for (int h_i = 0; h_i < 4; ++h_i) {
            uint32_t n0 = (packed >> (h_i * 8)) & 0xFu;
            uint32_t n1 = (packed >> (h_i * 8 + 4)) & 0xFu;
            float f0 = (quant_mode == V100_QUANT_NVFP4) ? (decode_fp4_e2m1(n0) * sc) : (((float)n0 - zp) * sc);
            float f1 = (quant_mode == V100_QUANT_NVFP4) ? (decode_fp4_e2m1(n1) * sc) : (((float)n1 - zp) * sc);
            o_base[w_i * 4 + h_i] = __floats2half2_rn(f0, f1);
        }
    }
}

__global__ void sm70_flash_prefill_causal_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ out,
    int32_t seq_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim
) {
    constexpr int BLOCK_Q = 4;
    const int32_t num_q_blocks = (seq_len + BLOCK_Q - 1) / BLOCK_Q;

    const int32_t q_blk = num_q_blocks - 1 - blockIdx.x;
    const int32_t bh = blockIdx.y;
    const int32_t b = bh / num_heads;
    const int32_t h = bh % num_heads;
    const int32_t kv_h = h / (num_heads / num_kv_heads);

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t q_pos = q_blk * BLOCK_Q + warp_id;
    if (q_pos >= seq_len) return;

    const float sm_scale = rsqrtf((float)head_dim);
    const size_t q_off = (((size_t)b * seq_len + q_pos) * num_heads + h) * head_dim;
    const __half* q_ptr = q + q_off;
    __half* o_ptr = out + q_off;

    float q_reg[8], o_reg[8];
    const int32_t elems_per_lane = (head_dim + 31) >> 5;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? __half2float(__ldg(q_ptr + d)) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_i = -1e30f, l_i = 0.0f;
    const size_t kv_b_stride = (size_t)seq_len * num_kv_heads * head_dim;
    const size_t kv_t_stride = (size_t)num_kv_heads * head_dim;

    for (int32_t t = 0; t <= q_pos; ++t) {
        size_t base = (size_t)b * kv_b_stride + (size_t)t * kv_t_stride + (size_t)kv_h * head_dim;
        float qk = 0.0f;
        for (int i = 0; i < elems_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) qk += q_reg[i] * __half2float(__ldg(k + base + d));
        }
        float score = __shfl_sync(0xffffffffu, warp_reduce_sum(qk) * sm_scale, 0);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int i = 0; i < elems_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) o_reg[i] = o_reg[i] * alpha + p * __half2float(__ldg(v + base + d));
        }
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int i = 0; i < elems_per_lane; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) o_ptr[d] = __float2half(o_reg[i] * inv_l);
    }
}

__global__ void sm70_gdn_chunk_prefill_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    float* __restrict__ state, __half* __restrict__ out,
    int32_t seq_len, int32_t num_heads, int32_t head_dim
) {
    const int32_t b = blockIdx.y, h = blockIdx.x, r = threadIdx.x;
    const size_t bh = (size_t)b * num_heads + h;
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    float* s_row = state + (bh * head_dim + r) * head_dim;

    for (int32_t t = 0; t < seq_len; ++t) {
        const size_t off = (((size_t)b * seq_len + t) * num_heads + h) * head_dim;
        if (r < head_dim) {
            s_q[r] = __half2float(__ldg(q + off + r));
            s_k[r] = __half2float(__ldg(k + off + r));
        }
        __syncthreads();
        if (r < head_dim) {
            const float g = decay[(size_t)b * seq_len * num_heads + (size_t)t * num_heads + h];
            const float bt = beta[(size_t)b * seq_len * num_heads + (size_t)t * num_heads + h];
            const float vr = __half2float(__ldg(v + off + r));
            float sk = 0.0f, sq = 0.0f, kq = 0.0f;
            for (int32_t c = 0; c < head_dim; ++c) {
                float sc = s_row[c] * g;
                float kc = s_k[c];
                float qc = s_q[c];
                sk += sc * kc; sq += sc * qc; kq += kc * qc;
            }
            const float delta = bt * (vr - sk);
            out[off + r] = __float2half(sq + delta * kq);
            for (int32_t c = 0; c < head_dim; ++c) {
                s_row[c] = s_row[c] * g + delta * s_k[c];
            }
        }
        __syncthreads();
    }
}

struct GraphHolder { cudaGraph_t graph; cudaGraphExec_t exec; };

}

extern "C" {

v100_status_t v100_sm70_quant_linear_f16(
    const void* x_f16, const void* w_packed, const void* scales_f16,
    const void* zeros_packed, void* y_f16, int32_t M, int32_t N, int32_t K,
    v100_quant_t quant_type, const v100_gemm_lut_entry_t* lut_override, void* cuda_stream
) {
    (void)lut_override;
    if (!x_f16 || !w_packed || !y_f16 || M <= 0 || N <= 0 || K <= 0) return V100_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
#ifndef LUCY_NO_WMMA
    if (M > 8 && (K & 15) == 0 && quant_type != V100_QUANT_FP8_E4M3) {
        if (quant_type != V100_QUANT_FP16 && !scales_f16) return V100_ERR_INVALID_ARG;
        dim3 block(128); dim3 grid((N + 31) / 32, (M + 31) / 32);
        sm70_wmma_quant_gemm_kernel<<<grid, block, 0, stream>>>(
            (const __half*)x_f16, w_packed, (const __half*)scales_f16, (__half*)y_f16, M, N, K, (int32_t)quant_type);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    constexpr int32_t warps_per_block = 4;
    dim3 block(warps_per_block * 32); dim3 grid((N + warps_per_block - 1) / warps_per_block, M);
    if (quant_type == V100_QUANT_FP16) {
        sm70_fp16_gemv_kernel<<<grid, block, 0, stream>>>((const __half*)x_f16, (const __half*)w_packed, (__half*)y_f16, M, N, K);
    } else if (quant_type == V100_QUANT_NVFP4) {
        if (!scales_f16 || (K & 31) != 0) return V100_ERR_INVALID_ARG;
        sm70_nvfp4_e2m1_gemv_kernel<<<grid, block, 0, stream>>>((const __half*)x_f16, (const uint32_t*)w_packed, (const __half*)scales_f16, (__half*)y_f16, M, N, K);
    } else if (quant_type == V100_QUANT_AWQ_INT4_G32 || quant_type == V100_QUANT_AWQ_INT4_G128) {
        int32_t gshift = (quant_type == V100_QUANT_AWQ_INT4_G128) ? 7 : 5;
        if (!scales_f16 || (K & ((1 << gshift) - 1)) != 0) return V100_ERR_INVALID_ARG;
        sm70_awq_int4_gemv_kernel<<<grid, block, 0, stream>>>((const __half*)x_f16, (const uint32_t*)w_packed, (const __half*)scales_f16, (const uint32_t*)zeros_packed, (__half*)y_f16, M, N, K, gshift);
    } else { return V100_ERR_UNSUPPORTED; }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_moe_grouped_linear_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* expert_ids, const float* expert_weights, void* y_f16,
    int32_t num_tokens, int32_t top_k, int32_t N, int32_t K, v100_quant_t quant_type, void* cuda_stream
) {
    if (!x_f16 || !w_experts_packed || !expert_ids || !expert_weights || !y_f16 || num_tokens <= 0 || top_k <= 0) return V100_ERR_INVALID_ARG;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 block(128); dim3 grid((N + 3) / 4, num_tokens);
    sm70_moe_grouped_linear_kernel<<<grid, block, 0, stream>>>(
        (const __half*)x_f16, w_experts_packed, (const __half*)scales_f16, expert_ids, expert_weights, (__half*)y_f16, num_tokens, top_k, N, K, (int32_t)quant_type);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_fused_rmsnorm_rope_f16(
    const void* x_f16, const void* norm_weight_f16, const int32_t* positions,
    void* out_f16, int32_t num_tokens, int32_t hidden_size, int32_t head_dim, float eps, float rope_theta, void* cuda_stream
) {
    if (!x_f16 || !norm_weight_f16 || !positions || !out_f16 || num_tokens <= 0) return V100_ERR_INVALID_ARG;
    sm70_fused_rmsnorm_rope_kernel<<<dim3(num_tokens), dim3(256), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x_f16, (const __half*)norm_weight_f16, positions, (__half*)out_f16, hidden_size, head_dim, eps, rope_theta);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_fused_residual_rmsnorm_f16(
    void* residual_f16, const void* delta_f16, const void* norm_weight_f16,
    void* out_f16, int32_t num_tokens, int32_t hidden_size, float eps, void* cuda_stream
) {
    if (!residual_f16 || !delta_f16 || !norm_weight_f16 || !out_f16 || num_tokens <= 0) return V100_ERR_INVALID_ARG;
    sm70_fused_residual_rmsnorm_kernel<<<dim3(num_tokens), dim3(256), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (__half*)residual_f16, (const __half*)delta_f16, (const __half*)norm_weight_f16, (__half*)out_f16, hidden_size, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_attention_step_f16(
    const void* q_f16, const void* k_cache, const void* v_cache, const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t max_seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t is_fp8_kv, float kv_scale, void* cuda_stream
) {
    if (!q_f16 || !k_cache || !v_cache || !seq_lens || !out_f16 || head_dim > 256 || num_kv_heads <= 0) return V100_ERR_INVALID_ARG;
    sm70_flash_decode_gqa_splitk_kernel<<<dim3(num_heads, batch_size), dim3(128), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, k_cache, v_cache, seq_lens, (__half*)out_f16, max_seq_len, num_heads, num_kv_heads, head_dim, is_fp8_kv, kv_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_linear_attn_step_f16(
    const void* q_f16, const void* k_f16, const void* v_f16, const float* decay_f32, const float* beta_f32,
    float* state_f32, void* out_f16, int32_t batch_size, int32_t num_heads, int32_t head_dim, void* cuda_stream
) {
    if (!q_f16 || !k_f16 || !v_f16 || !decay_f32 || !beta_f32 || !state_f32 || !out_f16 || head_dim > 256) return V100_ERR_INVALID_ARG;
    sm70_gdn_linear_attn_step_kernel<<<dim3(num_heads, batch_size), dim3(head_dim), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16, decay_f32, beta_f32, state_f32, (__half*)out_f16, num_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_nvlink_allreduce_f16(
    void* local_buf_f16, void** peer_bufs_f16, uint32_t** peer_flags, uint32_t step_seq,
    int32_t num_elems, int32_t rank, int32_t world_size, void* cuda_stream
) {
    if (!local_buf_f16 || !peer_bufs_f16 || num_elems <= 0 || (num_elems & 1) != 0) return V100_ERR_INVALID_ARG;
    int32_t num_h2 = num_elems >> 1;
    sm70_nvlink_allreduce_kernel<<<dim3((num_h2 + 255) / 256), dim3(256), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (__half2*)local_buf_f16, (__half2* const*)peer_bufs_f16, peer_flags, step_seq, num_h2, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_relaxed_verify_topk(
    const int32_t* draft_tokens, const int32_t* target_topk_ids, const float* target_topk_logits,
    int32_t* accepted_tokens, int32_t* accepted_counts, int32_t batch_size, int32_t k_spec,
    v100_relax_cfg_t cfg, void* cuda_stream
) {
    if (!draft_tokens || !target_topk_ids || !target_topk_logits || !accepted_tokens || !accepted_counts) return V100_ERR_INVALID_ARG;
    sm70_relaxed_verify_topk_kernel<<<dim3((batch_size + 127) / 128), dim3(128), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        draft_tokens, target_topk_ids, target_topk_logits, accepted_tokens, accepted_counts, batch_size, k_spec, cfg);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_graph_begin_capture(void* cuda_stream) {
    return (cudaStreamBeginCapture(static_cast<cudaStream_t>(cuda_stream), cudaStreamCaptureModeThreadLocal) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_graph_end_capture(void* cuda_stream, v100_graph_handle_t* out_graph) {
    if (!out_graph) return V100_ERR_INVALID_ARG;
    GraphHolder* h = new GraphHolder{nullptr, nullptr};
    if (cudaStreamEndCapture(static_cast<cudaStream_t>(cuda_stream), &h->graph) != cudaSuccess ||
        cudaGraphInstantiate(&h->exec, h->graph, nullptr, nullptr, 0) != cudaSuccess) {
        delete h; return V100_ERR_CUDA;
    }
    *out_graph = static_cast<v100_graph_handle_t>(h);
    return V100_OK;
}

v100_status_t v100_sm70_graph_launch(v100_graph_handle_t graph, void* cuda_stream) {
    if (!graph) return V100_ERR_INVALID_ARG;
    auto* h = static_cast<GraphHolder*>(graph);
    return (cudaGraphLaunch(h->exec, static_cast<cudaStream_t>(cuda_stream)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_graph_destroy(v100_graph_handle_t graph) {
    if (!graph) return V100_OK;
    auto* h = static_cast<GraphHolder*>(graph);
    if (h->exec) cudaGraphExecDestroy(h->exec);
    if (h->graph) cudaGraphDestroy(h->graph);
    delete h;
    return V100_OK;
}

v100_status_t v100_sm70_dequant_fp16_block(
    const void* w_packed, const void* scales_f16, const void* zeros_packed,
    void* w_f16_out, int32_t N, int32_t K, v100_quant_t quant_type, void* cuda_stream
) {
    if (!w_packed || !scales_f16 || !w_f16_out || N <= 0 || (K & 31) != 0) return V100_ERR_INVALID_ARG;
    int32_t total = N * (K >> 5);
    sm70_dequant_fp16_block_kernel<<<dim3((total + 255) / 256), dim3(256), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const uint32_t*)w_packed, (const __half*)scales_f16, (const uint32_t*)zeros_packed,
        (__half2*)w_f16_out, N, K, (int32_t)quant_type);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_flash_prefill_causal_f16(
    const void* q_f16, const void* k_f16, const void* v_f16, void* out_f16,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, void* cuda_stream
) {
    if (!q_f16 || !k_f16 || !v_f16 || !out_f16 || seq_len <= 0 || head_dim > 256 || num_kv_heads <= 0)
        return V100_ERR_INVALID_ARG;
    int32_t num_q_blocks = (seq_len + 3) / 4;
    sm70_flash_prefill_causal_kernel<<<dim3(num_q_blocks, batch_size * num_heads), dim3(128), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16, (__half*)out_f16,
        seq_len, num_heads, num_kv_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_chunk_prefill_f16(
    const void* q_f16, const void* k_f16, const void* v_f16,
    const float* decay_f32, const float* beta_f32, float* state_f32, void* out_f16,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t head_dim, void* cuda_stream
) {
    if (!q_f16 || !k_f16 || !v_f16 || !decay_f32 || !beta_f32 || !state_f32 || !out_f16 || head_dim > 256)
        return V100_ERR_INVALID_ARG;
    sm70_gdn_chunk_prefill_kernel<<<dim3(num_heads, batch_size), dim3(head_dim), 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, (const __half*)k_f16, (const __half*)v_f16,
        decay_f32, beta_f32, state_f32, (__half*)out_f16, seq_len, num_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_prefill_linear_f16(
    const void* x_f16, const void* w_packed, const void* scales_f16, const void* zeros_packed,
    void* w_f16_scratch, void* y_f16, int32_t M, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
) {
    if (!x_f16 || !w_packed || !y_f16 || M <= 0 || N <= 0 || K <= 0) return V100_ERR_INVALID_ARG;
    const void* w_mat = w_packed;
    if (quant_type != V100_QUANT_FP16) {
        if (!w_f16_scratch || !scales_f16) return V100_ERR_INVALID_ARG;
        v100_status_t st = v100_sm70_dequant_fp16_block(
            w_packed, scales_f16, zeros_packed, w_f16_scratch, N, K, quant_type, cuda_stream);
        if (st != V100_OK) return st;
        w_mat = w_f16_scratch;
    }
    static thread_local cublasHandle_t s_handle = nullptr;
    if (!s_handle) {
        if (cublasCreate(&s_handle) != CUBLAS_STATUS_SUCCESS) return V100_ERR_CUDA;
        cublasSetMathMode(s_handle, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(s_handle, static_cast<cudaStream_t>(cuda_stream));

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        s_handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        w_mat, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y_f16, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return (cs == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_set_device(int32_t device_id) {
    return (cudaSetDevice(device_id) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_malloc(void** dev_ptr, size_t bytes) {
    if (!dev_ptr) return V100_ERR_INVALID_ARG;
    return (cudaMalloc(dev_ptr, bytes) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_free(void* dev_ptr) {
    if (!dev_ptr) return V100_OK;
    return (cudaFree(dev_ptr) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, void* cuda_stream) {
    return (cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cuda_stream)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, void* cuda_stream) {
    return (cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(cuda_stream)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_stream_create(void** out_stream) {
    if (!out_stream) return V100_ERR_INVALID_ARG;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return V100_ERR_CUDA;
    *out_stream = static_cast<void*>(s);
    return V100_OK;
}
v100_status_t v100_sm70_stream_sync(void* cuda_stream) {
    cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream)); if (err != cudaSuccess) { static int c=0; if (c++ < 8) fprintf(stderr, "[LUCY CUDA SYNC ERR] err=%d (%s)\n", (int)err, cudaGetErrorString(err)); } return (err == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_stream_destroy(void* cuda_stream) {
    if (!cuda_stream) return V100_OK;
    return (cudaStreamDestroy(static_cast<cudaStream_t>(cuda_stream)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

__global__ void sm70_moe_sorted_prefill_gemm_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_experts_packed,
    const __half* __restrict__ scales_f16,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_offsets,
    const float* __restrict__ sorted_weights,
    __half* __restrict__ y_f16,
    int32_t N, int32_t K, int32_t is_nvfp4
) {
    const int32_t expert_id = blockIdx.z;
    const int32_t start = expert_offsets[expert_id];
    const int32_t end = expert_offsets[expert_id + 1];
    const int32_t tile_tok_base = start + blockIdx.y * 4;
    if (tile_tok_base >= end) return;

    const int32_t out_col = blockIdx.x * blockDim.y + threadIdx.y;
    if (out_col >= N) return;

    const int32_t lane = threadIdx.x;
    const int32_t k_packs = K >> 3;
    const size_t expert_w_stride = (size_t)N * (size_t)k_packs;
    const uint32_t* w_row = w_experts_packed + (size_t)expert_id * expert_w_stride + (size_t)out_col * k_packs;
    const int32_t group_sz = is_nvfp4 ? 16 : 32;
    const int32_t n_groups = (K + group_sz - 1) / group_sz;
    const __half* s_row = scales_f16 + ((size_t)expert_id * N + out_col) * n_groups;

    const int32_t t_cnt = min(4, end - tile_tok_base);
    int32_t tids[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        tids[t] = (t < t_cnt) ? sorted_token_ids[tile_tok_base + t] : -1;
    }

    for (int p = lane; p < k_packs; p += 32) {
        const uint32_t packed = w_row[p];
        const int32_t k_base = p << 3;
        const float sc = __half2float(s_row[k_base / group_sz]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t nib = (packed >> (i * 4)) & 0xFu;
            const float wv = (is_nvfp4 ? decode_fp4_e2m1(nib) : (static_cast<float>(nib) - 8.0f)) * sc;
            const int32_t k_idx = k_base + i;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (tids[t] >= 0) {
                    acc[t] += __half2float(x_f16[(size_t)tids[t] * K + k_idx]) * wv;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (tids[t] >= 0) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float gw = sorted_weights[tile_tok_base + t];
                atomicAdd(reinterpret_cast<__half*>(&y_f16[(size_t)tids[t] * N + out_col]), __float2half(sum * gw));
            }
        }
    }
}

__global__ void sm70_moe_decode_coop2_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_experts_packed,
    const __half* __restrict__ scales_f16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    __half* __restrict__ y_f16,
    int32_t top_k, int32_t N, int32_t K, int32_t is_nvfp4
) {
    const int32_t tok_k = blockIdx.y;
    const int32_t tok = tok_k / top_k;
    const int32_t eid = expert_ids[tok_k];
    const float gw = expert_weights[tok_k];

    const int32_t out_col = blockIdx.x * blockDim.y + threadIdx.y;
    if (out_col >= N) return;

    const int32_t lane = threadIdx.x;
    const int32_t k_packs = K >> 3;
    const size_t expert_w_stride = (size_t)N * (size_t)k_packs;
    const uint32_t* w_row = w_experts_packed + (size_t)eid * expert_w_stride + (size_t)out_col * k_packs;
    const int32_t group_sz = is_nvfp4 ? 16 : 32;
    const int32_t n_groups = (K + group_sz - 1) / group_sz;
    const __half* s_row = scales_f16 + ((size_t)eid * N + out_col) * n_groups;
    const __half* x_row = x_f16 + (size_t)tok * K;

    float acc = 0.0f;
    for (int p = lane; p < k_packs; p += 32) {
        const uint32_t packed = w_row[p];
        const int32_t k_base = p << 3;
        const float sc = __half2float(s_row[k_base / group_sz]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t nib = (packed >> (i * 4)) & 0xFu;
            const float wv = (is_nvfp4 ? decode_fp4_e2m1(nib) : (static_cast<float>(nib) - 8.0f)) * sc;
            acc += __half2float(x_row[k_base + i]) * wv;
        }
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        atomicAdd(&y_f16[(size_t)tok * N + out_col], __float2half(sum * gw));
    }
}

__global__ void sm70_flash_decode_gqa_verify3d_kernel(
    const __half* __restrict__ q_f16,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out_f16,
    int32_t q_len, int32_t max_seq_len, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t is_fp8_kv, float kv_scale
) {
    const int32_t h = blockIdx.x;
    const int32_t q_idx = blockIdx.y;
    const int32_t b = blockIdx.z;
    const int32_t seq_len = seq_lens[b];
    const int32_t kv_h = (h * num_kv_heads) / num_heads;
    const int32_t warp_id = threadIdx.y;
    const int32_t lane = threadIdx.x;
    const int32_t valid_len = min(seq_len, max_seq_len);
    const int32_t causal_limit = min(valid_len, seq_len - (q_len - 1 - q_idx));
    if (causal_limit <= 0) return;

    extern __shared__ float smem[];
    float* s_m = smem;
    float* s_l = smem + 4;
    float* s_o = smem + 8;

    const __half* q_ptr = q_f16 + (((size_t)b * q_len + q_idx) * num_heads + h) * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    float m_val = -1e30f;
    float l_val = 0.0f;
    const int32_t dims_per_lane = (head_dim + 31) / 32;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int32_t pos = warp_id; pos < causal_limit; pos += 4) {
        const size_t kv_off = (((size_t)b * max_seq_len + pos) * num_kv_heads + kv_h) * head_dim;
        float dot = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            float qv = __half2float(q_ptr[d]);
            float kv = is_fp8_kv
                ? (decode_fp8_e4m3(reinterpret_cast<const uint8_t*>(k_cache)[kv_off + d]) * kv_scale)
                : __half2float(reinterpret_cast<const __half*>(k_cache)[kv_off + d]);
            dot += qv * kv;
        }
        float score = warp_reduce_sum(dot) * scale;
        score = __shfl_sync(0xffffffff, score, 0);
        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float p_val = expf(score - m_new);
        l_val = l_val * alpha + p_val;
        m_val = m_new;
        for (int32_t j = 0; j < dims_per_lane && j < 8; ++j) {
            int32_t d = lane + j * 32;
            if (d < head_dim) {
                float vv = is_fp8_kv
                    ? (decode_fp8_e4m3(reinterpret_cast<const uint8_t*>(v_cache)[kv_off + d]) * kv_scale)
                    : __half2float(reinterpret_cast<const __half*>(v_cache)[kv_off + d]);
                o_reg[j] = o_reg[j] * alpha + p_val * vv;
            }
        }
    }
    if (lane == 0) { s_m[warp_id] = m_val; s_l[warp_id] = l_val; }
    for (int32_t j = 0; j < dims_per_lane && j < 8; ++j) {
        int32_t d = lane + j * 32;
        if (d < head_dim) s_o[warp_id * head_dim + d] = o_reg[j];
    }
    __syncthreads();

    if (warp_id == 0) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float gl = 0.0f;
        float w_fac[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_fac[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - gm) : 0.0f;
            gl += s_l[w] * w_fac[w];
        }
        __half* out_ptr = out_f16 + (((size_t)b * q_len + q_idx) * num_heads + h) * head_dim;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) acc += s_o[w * head_dim + d] * w_fac[w];
            out_ptr[d] = __float2half(acc * inv_l);
        }
    }
}

extern "C" {

v100_status_t v100_sm70_device_sm_count(int32_t device_id, int32_t* out_sm_count) {
    if (!out_sm_count || device_id < 0) return V100_ERR_INVALID_ARG;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return V100_ERR_CUDA;
    *out_sm_count = prop.multiProcessorCount;
    return V100_OK;
}

v100_status_t v100_sm70_moe_sorted_prefill_gemm_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* sorted_token_ids, const int32_t* expert_offsets,
    const float* sorted_weights, void* y_f16,
    int32_t num_experts, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
) {
    if (!x_f16 || !w_experts_packed || !scales_f16 || !sorted_token_ids || !expert_offsets || !sorted_weights || !y_f16)
        return V100_ERR_INVALID_ARG;
    if (num_experts <= 0 || N <= 0 || K <= 0 || (K & 7) != 0) return V100_ERR_INVALID_ARG;
    const int32_t is_nvfp4 = (quant_type == V100_QUANT_NVFP4) ? 1 : 0;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, 8, num_experts);
    sm70_moe_sorted_prefill_gemm_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x_f16, (const uint32_t*)w_experts_packed, (const __half*)scales_f16,
        sorted_token_ids, expert_offsets, sorted_weights, (__half*)y_f16, N, K, is_nvfp4);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_moe_decode_coop2_f16(
    const void* x_f16, const void* w_experts_packed, const void* scales_f16,
    const int32_t* expert_ids, const float* expert_weights, void* y_f16,
    int32_t num_tokens, int32_t top_k, int32_t N, int32_t K,
    v100_quant_t quant_type, void* cuda_stream
) {
    if (!x_f16 || !w_experts_packed || !scales_f16 || !expert_ids || !expert_weights || !y_f16)
        return V100_ERR_INVALID_ARG;
    if (num_tokens <= 0 || top_k <= 0 || N <= 0 || K <= 0 || (K & 7) != 0) return V100_ERR_INVALID_ARG;
    const int32_t is_nvfp4 = (quant_type == V100_QUANT_NVFP4) ? 1 : 0;

    dim3 block(32, 2);
    dim3 grid((N + 1) / 2, num_tokens * top_k);
    sm70_moe_decode_coop2_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x_f16, (const uint32_t*)w_experts_packed, (const __half*)scales_f16,
        expert_ids, expert_weights, (__half*)y_f16, top_k, N, K, is_nvfp4);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_attention_verify_3d_f16(
    const void* q_f16, const void* k_cache, const void* v_cache,
    const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t q_len, int32_t max_seq_len,
    int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t is_fp8_kv, float kv_scale, void* cuda_stream
) {
    if (!q_f16 || !k_cache || !v_cache || !seq_lens || !out_f16) return V100_ERR_INVALID_ARG;
    if (q_len <= 0 || q_len > 8 || head_dim <= 0 || head_dim > 256) return V100_ERR_INVALID_ARG;
    dim3 block(32, 4);
    dim3 grid(num_heads, q_len, batch_size);
    size_t smem_bytes = (size_t)(8 + 4 * head_dim) * sizeof(float);
    sm70_flash_decode_gqa_verify3d_kernel<<<grid, block, smem_bytes, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, k_cache, v_cache, seq_lens, (__half*)out_f16,
        q_len, max_seq_len, num_heads, num_kv_heads, head_dim, is_fp8_kv, kv_scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_event_create(void** out_event) {
    if (!out_event) return V100_ERR_INVALID_ARG;
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return V100_ERR_CUDA;
    *out_event = static_cast<void*>(ev);
    return V100_OK;
}
v100_status_t v100_sm70_event_record(void* event, void* cuda_stream) {
    return (cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(cuda_stream)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_stream_wait_event(void* cuda_stream, void* event) {
    return (cudaStreamWaitEvent(static_cast<cudaStream_t>(cuda_stream), static_cast<cudaEvent_t>(event), 0) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_event_destroy(void* event) {
    if (!event) return V100_OK;
    return (cudaEventDestroy(static_cast<cudaEvent_t>(event)) == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
int32_t v100_sm70_event_query(void* event) {
    if (!event) return 0;
    cudaError_t e = cudaEventQuery(static_cast<cudaEvent_t>(event));
    if (e == cudaSuccess) return 0;
    if (e == cudaErrorNotReady) return 1;
    return -1;
}

}

__global__ void sm70_nvlink_allreduce_ll8b_kernel(
    __half2* __restrict__ local_buf,
    volatile uint64_t* __restrict__ local_inbox,
    uint64_t* const* __restrict__ peer_inboxes,
    uint32_t step_seq,
    int32_t num_h2,
    int32_t rank,
    int32_t world_size
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_h2) return;

    const __half2 my_val = local_buf[idx];
    const uint32_t payload = *reinterpret_cast<const uint32_t*>(&my_val);
    const uint64_t pkt = (static_cast<uint64_t>(step_seq) << 32) | static_cast<uint64_t>(payload);

    const size_t bank = (size_t)(step_seq & 1u) * (size_t)world_size * (size_t)num_h2;
    for (int32_t p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        volatile uint64_t* dst = peer_inboxes[p];
        dst[bank + (size_t)rank * num_h2 + idx] = pkt;
    }
    __threadfence_system();

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int32_t r = 0; r < world_size; ++r) {
        __half2 v;
        if (r == rank) {
            v = my_val;
        } else {
            uint64_t got = 0;
            uint32_t spins = 0;
            const size_t slot = bank + (size_t)r * num_h2 + idx;
            while (true) {
                got = local_inbox[slot];
                if (static_cast<uint32_t>(got >> 32) == step_seq) break;
                if (++spins > 1000000u) break;
            }
            uint32_t lo = static_cast<uint32_t>(got & 0xffffffffu);
            v = *reinterpret_cast<const __half2*>(&lo);
        }
        float2 f2 = __half22float2(v);
        sum0 += f2.x;
        sum1 += f2.y;
    }
    local_buf[idx] = __floats2half2_rn(sum0, sum1);
}

__global__ void sm70_flash_decode_gqa_int8kv_kernel(
    const __half* __restrict__ q_f16,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out_f16,
    int32_t q_len, int32_t max_seq_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim
) {
    const int32_t h = blockIdx.x;
    const int32_t q_idx = blockIdx.y;
    const int32_t b = blockIdx.z;
    const int32_t seq_len = seq_lens[b];
    const int32_t kv_h = (h * num_kv_heads) / num_heads;
    const int32_t warp_id = threadIdx.y;
    const int32_t lane = threadIdx.x;
    const int32_t causal_limit = min(min(seq_len, max_seq_len), seq_len - (q_len - 1 - q_idx));
    if (causal_limit <= 0) return;

    extern __shared__ float smem[];
    float* s_m = smem;
    float* s_l = smem + 4;
    float* s_o = smem + 8;

    const __half* q_ptr = q_f16 + (((size_t)b * q_len + q_idx) * num_heads + h) * head_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    float m_val = -1e30f;
    float l_val = 0.0f;
    const int32_t dims_per_lane = (head_dim + 31) / 32;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int32_t pos = warp_id; pos < causal_limit; pos += 4) {
        const size_t sc_off = ((size_t)b * max_seq_len + pos) * num_kv_heads + kv_h;
        const float ks = k_scales[sc_off];
        const float vs = v_scales[sc_off];
        const size_t kv_off = sc_off * head_dim;

        float dot = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            dot += __half2float(q_ptr[d]) * (static_cast<float>(k_cache_i8[kv_off + d]) * ks);
        }
        float score = warp_reduce_sum(dot) * inv_sqrt_d;
        score = __shfl_sync(0xffffffff, score, 0);
        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float p_val = expf(score - m_new);
        l_val = l_val * alpha + p_val;
        m_val = m_new;
        for (int32_t j = 0; j < dims_per_lane && j < 8; ++j) {
            int32_t d = lane + j * 32;
            if (d < head_dim) {
                float vv = static_cast<float>(v_cache_i8[kv_off + d]) * vs;
                o_reg[j] = o_reg[j] * alpha + p_val * vv;
            }
        }
    }
    if (lane == 0) { s_m[warp_id] = m_val; s_l[warp_id] = l_val; }
    for (int32_t j = 0; j < dims_per_lane && j < 8; ++j) {
        int32_t d = lane + j * 32;
        if (d < head_dim) s_o[warp_id * head_dim + d] = o_reg[j];
    }
    __syncthreads();

    if (warp_id == 0) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float gl = 0.0f;
        float w_fac[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_fac[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - gm) : 0.0f;
            gl += s_l[w] * w_fac[w];
        }
        __half* out_ptr = out_f16 + (((size_t)b * q_len + q_idx) * num_heads + h) * head_dim;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) acc += s_o[w * head_dim + d] * w_fac[w];
            out_ptr[d] = __float2half(acc * inv_l);
        }
    }
}

extern "C" {

v100_status_t v100_sm70_nvlink_allreduce_ll8b_f16(
    void* local_buf_f16, uint64_t* local_inbox_ll8b, uint64_t** peer_inboxes_ll8b,
    uint32_t step_seq, int32_t num_elems, int32_t rank, int32_t world_size, void* cuda_stream
) {
    if (!local_buf_f16 || !local_inbox_ll8b || !peer_inboxes_ll8b || num_elems <= 0 || (num_elems & 1) != 0)
        return V100_ERR_INVALID_ARG;
    if (world_size <= 0 || rank < 0 || rank >= world_size) return V100_ERR_INVALID_ARG;
    const int32_t num_h2 = num_elems >> 1;
    const int32_t threads = 256;
    const int32_t blocks = (num_h2 + threads - 1) / threads;
    sm70_nvlink_allreduce_ll8b_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (__half2*)local_buf_f16, local_inbox_ll8b, peer_inboxes_ll8b, step_seq, num_h2, rank, world_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_attention_int8kv_3d_f16(
    const void* q_f16, const int8_t* k_cache_i8, const int8_t* v_cache_i8,
    const float* k_scales, const float* v_scales, const int32_t* seq_lens, void* out_f16,
    int32_t batch_size, int32_t q_len, int32_t max_seq_len,
    int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, void* cuda_stream
) {
    if (!q_f16 || !k_cache_i8 || !v_cache_i8 || !k_scales || !v_scales || !seq_lens || !out_f16)
        return V100_ERR_INVALID_ARG;
    if (q_len <= 0 || q_len > 8 || head_dim <= 0 || head_dim > 256) return V100_ERR_INVALID_ARG;
    dim3 block(32, 4);
    dim3 grid(num_heads, q_len, batch_size);
    size_t smem_bytes = (size_t)(8 + 4 * head_dim) * sizeof(float);
    sm70_flash_decode_gqa_int8kv_kernel<<<grid, block, smem_bytes, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_f16, k_cache_i8, v_cache_i8, k_scales, v_scales, seq_lens, (__half*)out_f16,
        q_len, max_seq_len, num_heads, num_kv_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

__device__ __forceinline__ float reg_fp4_e2m1(uint32_t nib) {
    uint32_t s = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t bits = (mag <= 1u) ? (mag ? 0x3F000000u : 0u)
                                : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(s | bits);
}

__device__ __forceinline__ float reg_fp8_e4m3(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    uint32_t norm = sign | ((exp + 120u) << 23) | (mant << 20);
    float sub = __uint_as_float(sign | 0x3B000000u) * static_cast<float>(mant);
    return (exp == 0u) ? sub : __uint_as_float(norm);
}

__global__ void sm70_fp8_e4m3_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    float w_scale,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const int32_t lane = threadIdx.x;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
    const uint4* x8 = reinterpret_cast<const uint4*>(x_f16 + (size_t)m * K);
    const int32_t k16 = K >> 4;
    float acc = 0.0f;
    for (int32_t i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint4 xv0 = __ldg(&x8[i * 2 + 0]);
        uint4 xv1 = __ldg(&x8[i * 2 + 1]);
        const __half2* hx0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&xv1);
        uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t p = ws[g];
            float2 a0 = __half22float2(hx0[g * 2 + 0]);
            float2 a1 = __half22float2(hx0[g * 2 + 1]);
            acc = fmaf(a0.x, reg_fp8_e4m3(p & 0xFFu), acc);
            acc = fmaf(a0.y, reg_fp8_e4m3((p >> 8) & 0xFFu), acc);
            acc = fmaf(a1.x, reg_fp8_e4m3((p >> 16) & 0xFFu), acc);
            acc = fmaf(a1.y, reg_fp8_e4m3((p >> 24) & 0xFFu), acc);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t p = ws[g + 2];
            float2 a0 = __half22float2(hx1[g * 2 + 0]);
            float2 a1 = __half22float2(hx1[g * 2 + 1]);
            acc = fmaf(a0.x, reg_fp8_e4m3(p & 0xFFu), acc);
            acc = fmaf(a0.y, reg_fp8_e4m3((p >> 8) & 0xFFu), acc);
            acc = fmaf(a1.x, reg_fp8_e4m3((p >> 16) & 0xFFu), acc);
            acc = fmaf(a1.y, reg_fp8_e4m3((p >> 24) & 0xFFu), acc);
        }
    }
    float sum = warp_reduce_sum(acc) * w_scale;
    if (lane == 0) y_f16[(size_t)m * N + row] = __float2half(sum);
}

__global__ void sm70_nvfp4_f8scale_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_u32,
    const uint8_t* __restrict__ w_scale_f8,
    float w_scale_2,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const int32_t lane = threadIdx.x;
    const int32_t k32 = K >> 5;
    const int32_t n_groups = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_u32 + (size_t)row * (K >> 3));
    const uint16_t* s2_ptr = reinterpret_cast<const uint16_t*>(w_scale_f8 + (size_t)row * n_groups);
    const uint4* x8 = reinterpret_cast<const uint4*>(x_f16 + (size_t)m * K);

    float acc = 0.0f;
    for (int32_t i = lane; i < k32; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint16_t sc_pair = __ldg(&s2_ptr[i]);
        float sc0 = reg_fp8_e4m3(sc_pair & 0xFFu);
        float sc1 = reg_fp8_e4m3((sc_pair >> 8) & 0xFFu);

        uint32_t gs[4] = {wv.x, wv.y, wv.z, wv.w};
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 xv = __ldg(&x8[i * 4 + u]);
            const __half2* hx = reinterpret_cast<const __half2*>(&xv);
            uint32_t p = gs[u];
            float local = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = __half22float2(hx[j]);
                local = fmaf(a.x, reg_fp4_e2m1((p >> (j * 8)) & 0xFu), local);
                local = fmaf(a.y, reg_fp4_e2m1((p >> (j * 8 + 4)) & 0xFu), local);
            }
            if (u < 2) d0 += local; else d1 += local;
        }
        acc = fmaf(d0, sc0, acc);
        acc = fmaf(d1, sc1, acc);
    }
    float sum = warp_reduce_sum(acc) * w_scale_2;
    if (lane == 0) y_f16[(size_t)m * N + row] = __float2half(sum);
}

__global__ void sm70_swiglu_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    int32_t n
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = __half2float(gate[idx]);
    float u = __half2float(up[idx]);
    float s = g / (1.0f + expf(-g));
    out[idx] = __float2half(s * u);
}

extern "C" {

v100_status_t v100_sm70_fp8_linear_f16(
    const void* x_f16, const uint8_t* w_fp8, float w_scale, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* cuda_stream
) {
    if (!x_f16 || !w_fp8 || !y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 3) != 0) return V100_ERR_INVALID_ARG;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    sm70_fp8_e4m3_gemv_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x_f16, w_fp8, w_scale, (__half*)y_f16, M, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_nvfp4_f8scale_gemv_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* w_scale_f8, float w_scale_2,
    void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
) {
    if (!x_f16 || !w_u8 || !w_scale_f8 || !y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) return V100_ERR_INVALID_ARG;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    sm70_nvfp4_f8scale_gemv_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x_f16, (const uint32_t*)w_u8, w_scale_f8, w_scale_2, (__half*)y_f16, M, N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_swiglu_f16(
    const void* gate_f16, const void* up_f16, void* out_f16, int32_t num_elems, void* cuda_stream
) {
    if (!gate_f16 || !up_f16 || !out_f16 || num_elems <= 0) return V100_ERR_INVALID_ARG;
    int threads = 256;
    int blocks = (num_elems + threads - 1) / threads;
    sm70_swiglu_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)gate_f16, (const __half*)up_f16, (__half*)out_f16, num_elems);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

__global__ void sm70_dequant_fp8_to_f16_kernel(
    const uint8_t* __restrict__ w_fp8,
    float w_scale,
    __half2* __restrict__ w_f16_out,
    int32_t total_pairs
) {

    int32_t total_u4 = total_pairs >> 3;
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_fp8) + idx);
    uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    __half2 h0[4], h1[4];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t p = ws[g];
        h0[g*2+0] = __floats2half2_rn(reg_fp8_e4m3(p & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 8) & 0xFFu) * w_scale);
        h0[g*2+1] = __floats2half2_rn(reg_fp8_e4m3((p >> 16) & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 24) & 0xFFu) * w_scale);
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t p = ws[g+2];
        h1[g*2+0] = __floats2half2_rn(reg_fp8_e4m3(p & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 8) & 0xFFu) * w_scale);
        h1[g*2+1] = __floats2half2_rn(reg_fp8_e4m3((p >> 16) & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 24) & 0xFFu) * w_scale);
    }
    uint4* dst = reinterpret_cast<uint4*>(w_f16_out) + (size_t)idx * 2;
    dst[0] = *reinterpret_cast<const uint4*>(h0);
    dst[1] = *reinterpret_cast<const uint4*>(h1);
}

__global__ void sm70_dequant_nvfp4_f8scale_to_f16_kernel(
    const uint32_t* __restrict__ w_u32,
    const uint8_t* __restrict__ w_scale_f8,
    float w_scale_2,
    __half2* __restrict__ w_f16_out,
    int32_t N, int32_t K
) {

    const int32_t row = blockIdx.y;
    const int32_t k_u4 = K >> 5;
    const int32_t u4_col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || u4_col >= k_u4) return;
    const size_t lin = (size_t)row * k_u4 + u4_col;
    const uint4 wv = lucy_ld_w_u4(reinterpret_cast<const uint4*>(w_u32) + lin);
    const uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(w_scale_f8) + lin);
    const float sc0 = reg_fp8_e4m3(sp & 0xFFu) * w_scale_2;
    const float sc1 = reg_fp8_e4m3((sp >> 8) & 0xFFu) * w_scale_2;
    const uint32_t gs[4] = {wv.x, wv.y, wv.z, wv.w};
    uint4* dst = reinterpret_cast<uint4*>(w_f16_out) + lin * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float sc = (u < 2) ? sc0 : sc1;
        uint32_t p = gs[u];
        __half2 h[4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        __half2 hsc = __float2half2_rn(sc);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j] = __hmul2(lucy_sm121_e2m1x2_to_h2(p >> (j * 8)), hsc);
        }
#else
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j] = __floats2half2_rn(
                reg_fp4_e2m1((p >> (j * 8)) & 0xFu) * sc,
                reg_fp4_e2m1((p >> (j * 8 + 4)) & 0xFu) * sc);
        }
#endif
        dst[u] = *reinterpret_cast<const uint4*>(h);
    }
}

static cublasStatus_t run_cublas_f16_tc(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, void* cuda_stream
) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    static thread_local cublasHandle_t s_h[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
    if (!s_h[dev]) {
        cublasStatus_t st = cublasCreate(&s_h[dev]);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        cublasSetMathMode(s_h[dev], CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(s_h[dev], static_cast<cudaStream_t>(cuda_stream));
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(
        s_h[dev], CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        w_f16, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y_f16, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

__global__ void sm70_fp8_e4m3_gemm8_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    float w_scale,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t m_base = blockIdx.y * 8;
    if (row >= N || m_base >= M) return;
    const int32_t m_cnt = min(8, M - m_base);
    const int32_t lane = threadIdx.x;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
    const int32_t k16 = K >> 4;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int32_t i = lane; i < k16; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t p = ws[g];
            float w0 = reg_fp8_e4m3(p & 0xFFu);
            float w1 = reg_fp8_e4m3((p >> 8) & 0xFFu);
            float w2 = reg_fp8_e4m3((p >> 16) & 0xFFu);
            float w3 = reg_fp8_e4m3((p >> 24) & 0xFFu);
            const int32_t k_off = (i << 4) + (g << 2);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < m_cnt) {
                    uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_f16 + (size_t)(m_base + t) * K + k_off));
                    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
                    float2 a0 = __half22float2(hx[0]);
                    float2 a1 = __half22float2(hx[1]);
                    acc[t] = fmaf(a0.x, w0, acc[t]);
                    acc[t] = fmaf(a0.y, w1, acc[t]);
                    acc[t] = fmaf(a1.x, w2, acc[t]);
                    acc[t] = fmaf(a1.y, w3, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        float s = warp_reduce_sum(acc[t]) * w_scale;
        if (lane == 0 && t < m_cnt) {
            y_f16[(size_t)(m_base + t) * N + row] = __float2half(s);
        }
    }
}

__global__ void sm70_nvfp4_f8scale_gemm8_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_u32,
    const uint8_t* __restrict__ w_scale_f8,
    float w_scale_2,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    const int32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const int32_t m_base = blockIdx.y * 8;
    if (row >= N || m_base >= M) return;
    const int32_t m_cnt = min(8, M - m_base);
    const int32_t lane = threadIdx.x;
    const int32_t k32 = K >> 5;
    const int32_t n_groups = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_u32 + (size_t)row * (K >> 3));
    const uint16_t* s2_ptr = reinterpret_cast<const uint16_t*>(w_scale_f8 + (size_t)row * n_groups);

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int32_t i = lane; i < k32; i += 32) {
        uint4 wv = lucy_ld_w_u4(&w16[i]);
        uint16_t sc_pair = __ldg(&s2_ptr[i]);
        float sc0 = reg_fp8_e4m3(sc_pair & 0xFFu);
        float sc1 = reg_fp8_e4m3((sc_pair >> 8) & 0xFFu);
        uint32_t gs[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float sc = (u < 2) ? sc0 : sc1;
            uint32_t p = gs[u];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
            float2 f01 = __half22float2(lucy_sm121_e2m1x2_to_h2(p));
            float2 f23 = __half22float2(lucy_sm121_e2m1x2_to_h2(p >> 8));
            float2 f45 = __half22float2(lucy_sm121_e2m1x2_to_h2(p >> 16));
            float2 f67 = __half22float2(lucy_sm121_e2m1x2_to_h2(p >> 24));
            float w0 = f01.x * sc, w1 = f01.y * sc, w2 = f23.x * sc, w3 = f23.y * sc;
            float w4 = f45.x * sc, w5 = f45.y * sc, w6 = f67.x * sc, w7 = f67.y * sc;
#else
            float w0 = reg_fp4_e2m1(p & 0xFu) * sc;
            float w1 = reg_fp4_e2m1((p >> 4) & 0xFu) * sc;
            float w2 = reg_fp4_e2m1((p >> 8) & 0xFu) * sc;
            float w3 = reg_fp4_e2m1((p >> 12) & 0xFu) * sc;
            float w4 = reg_fp4_e2m1((p >> 16) & 0xFu) * sc;
            float w5 = reg_fp4_e2m1((p >> 20) & 0xFu) * sc;
            float w6 = reg_fp4_e2m1((p >> 24) & 0xFu) * sc;
            float w7 = reg_fp4_e2m1((p >> 28) & 0xFu) * sc;
#endif
            const int32_t k_off = (i << 5) + (u << 3);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < m_cnt) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m_base + t) * K + k_off));
                    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
                    float2 a0 = __half22float2(hx[0]);
                    float2 a1 = __half22float2(hx[1]);
                    float2 a2 = __half22float2(hx[2]);
                    float2 a3 = __half22float2(hx[3]);
                    acc[t] = fmaf(a0.x, w0, acc[t]);
                    acc[t] = fmaf(a0.y, w1, acc[t]);
                    acc[t] = fmaf(a1.x, w2, acc[t]);
                    acc[t] = fmaf(a1.y, w3, acc[t]);
                    acc[t] = fmaf(a2.x, w4, acc[t]);
                    acc[t] = fmaf(a2.y, w5, acc[t]);
                    acc[t] = fmaf(a3.x, w6, acc[t]);
                    acc[t] = fmaf(a3.y, w7, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        float s = warp_reduce_sum(acc[t]) * w_scale_2;
        if (lane == 0 && t < m_cnt) {
            y_f16[(size_t)(m_base + t) * N + row] = __float2half(s);
        }
    }
}

#ifndef LUCY_NO_WMMA
template <int BM>
__global__ void sm70_fp8_e4m3_wmma_tc_kernel(
    const __half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    float w_scale,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int LD = BK + 8;
    constexpr int WARPS = (BM / 16) * 2;
    constexpr int NUM_THREADS = WARPS * 32;

    __shared__ union {
        struct {
            __half A[BM][LD];
            __half B[BN][LD];
        } ab;
        float C[BM][BN];
    } smem;

    const int32_t n_base = blockIdx.x * BN;
    const int32_t m_base = blockIdx.y * BM;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t wm = warp_id >> 1;
    const int32_t wn = warp_id & 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int32_t k_base = 0; k_base < K; k_base += BK) {
        for (int32_t idx = tid; idx < BM * 8; idx += NUM_THREADS) {
            int32_t r = idx >> 3;
            int32_t c8 = (idx & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m_base + r < M) {
                v = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m_base + r) * K + k_base + c8));
            }
            *reinterpret_cast<uint4*>(&smem.ab.A[r][c8]) = v;
        }
        for (int32_t idx = tid; idx < BN * 4; idx += NUM_THREADS) {
            int32_t r = idx >> 2;
            int32_t c16 = (idx & 3) << 4;
            uint4* dst = reinterpret_cast<uint4*>(&smem.ab.B[r][c16]);
            if (n_base + r < N) {
                uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + (size_t)(n_base + r) * K + k_base + c16));
                uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
                __half2 h0[4], h1[4];
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t p = ws[g];
                    h0[g*2+0] = __floats2half2_rn(reg_fp8_e4m3(p & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 8) & 0xFFu) * w_scale);
                    h0[g*2+1] = __floats2half2_rn(reg_fp8_e4m3((p >> 16) & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 24) & 0xFFu) * w_scale);
                }
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t p = ws[g+2];
                    h1[g*2+0] = __floats2half2_rn(reg_fp8_e4m3(p & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 8) & 0xFFu) * w_scale);
                    h1[g*2+1] = __floats2half2_rn(reg_fp8_e4m3((p >> 16) & 0xFFu) * w_scale, reg_fp8_e4m3((p >> 24) & 0xFFu) * w_scale);
                }
                dst[0] = *reinterpret_cast<const uint4*>(h0);
                dst[1] = *reinterpret_cast<const uint4*>(h1);
            } else {
                dst[0] = make_uint4(0,0,0,0);
                dst[1] = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], LD);
            wmma::load_matrix_sync(fb, &smem.ab.B[wn * 16][ks], LD);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 16], fc, BN, wmma::mem_row_major);
    __syncthreads();

    for (int32_t idx = tid; idx < BM * BN; idx += NUM_THREADS) {
        int32_t r = idx >> 5;
        int32_t c = idx & 31;
        if (m_base + r < M && n_base + c < N) {
            y_f16[(size_t)(m_base + r) * N + (n_base + c)] = __float2half(smem.C[r][c]);
        }
    }
}
#endif


#ifndef LUCY_NO_WMMA
template <int BM>
__global__ void sm70_nvfp4_f8scale_wmma_tc_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_u32,
    const uint8_t* __restrict__ w_scale_f8,
    float w_scale_2,
    __half* __restrict__ y_f16,
    int32_t M, int32_t N, int32_t K
) {
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int LD = BK + 8;
    constexpr int WARPS = (BM / 16) * 2;
    constexpr int NUM_THREADS = WARPS * 32;

    __shared__ union {
        struct {
            __half A[BM][LD];
            __half B[BN][LD];
        } ab;
        float C[BM][BN];
    } smem;

    const int32_t n_base = blockIdx.x * BN;
    const int32_t m_base = blockIdx.y * BM;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t wm = warp_id >> 1;
    const int32_t wn = warp_id & 1;
    const int32_t k_u4 = K >> 5;
    const int32_t n_s2 = K >> 5;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int32_t k_base = 0; k_base < K; k_base += BK) {
        for (int32_t idx = tid; idx < BM * 8; idx += NUM_THREADS) {
            int32_t r = idx >> 3;
            int32_t c8 = (idx & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m_base + r < M) {
                v = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)(m_base + r) * K + k_base + c8));
            }
            *reinterpret_cast<uint4*>(&smem.ab.A[r][c8]) = v;
        }
        for (int32_t idx = tid; idx < BN * 2; idx += NUM_THREADS) {
            int32_t r = idx >> 1;
            int32_t half_row = idx & 1;
            int32_t c32 = half_row << 5;
            uint4* dst = reinterpret_cast<uint4*>(&smem.ab.B[r][c32]);
            if (n_base + r < N) {
                const uint4* w_ptr = reinterpret_cast<const uint4*>(w_u32) + (size_t)(n_base + r) * k_u4;
                const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(w_scale_f8) + (size_t)(n_base + r) * n_s2;
                int32_t u4_idx = (k_base >> 5) + half_row;
                uint4 wv = lucy_ld_w_u4(&w_ptr[u4_idx]);
                uint16_t sp = __ldg(&s_ptr[u4_idx]);
                float sc0 = reg_fp8_e4m3(sp & 0xFFu) * w_scale_2;
                float sc1 = reg_fp8_e4m3((sp >> 8) & 0xFFu) * w_scale_2;
                uint32_t gs[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float sc = (u < 2) ? sc0 : sc1;
                    uint32_t p = gs[u];
                    __half2 h[4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                    __half2 hsc = __float2half2_rn(sc);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[j] = __hmul2(lucy_sm121_e2m1x2_to_h2(p >> (j * 8)), hsc);
                    }
#else
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[j] = __floats2half2_rn(
                            reg_fp4_e2m1((p >> (j * 8)) & 0xFu) * sc,
                            reg_fp4_e2m1((p >> (j * 8 + 4)) & 0xFu) * sc);
                    }
#endif
                    dst[u] = *reinterpret_cast<const uint4*>(h);
                }
            } else {
                dst[0] = make_uint4(0,0,0,0);
                dst[1] = make_uint4(0,0,0,0);
                dst[2] = make_uint4(0,0,0,0);
                dst[3] = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks], LD);
            wmma::load_matrix_sync(fb, &smem.ab.B[wn * 16][ks], LD);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 16], fc, BN, wmma::mem_row_major);
    __syncthreads();

    for (int32_t idx = tid; idx < BM * BN; idx += NUM_THREADS) {
        int32_t r = idx >> 5;
        int32_t c = idx & 31;
        if (m_base + r < M && n_base + c < N) {
            y_f16[(size_t)(m_base + r) * N + (n_base + c)] = __float2half(smem.C[r][c]);
        }
    }
}
#endif


extern "C" {
v100_status_t v100_sm70_fp8_batch_linear_f16(
    const void* x_f16, const uint8_t* w_fp8, float w_scale, void* w_f16_scratch,
    void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
) {
    if (!x_f16 || !w_fp8 || !y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return V100_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (M == 1) {
        return v100_sm70_fp8_linear_f16(x_f16, w_fp8, w_scale, y_f16, M, N, K, cuda_stream);
    }
    if (M >= 128 && w_f16_scratch) {
        int32_t total_pairs = (N * K) >> 1; int32_t total_u4 = total_pairs >> 3;
        sm70_dequant_fp8_to_f16_kernel<<<(total_u4 + 255) / 256, 256, 0, st>>>(w_fp8, w_scale, (__half2*)w_f16_scratch, total_pairs);
        return (run_cublas_f16_tc(x_f16, w_f16_scratch, y_f16, M, N, K, cuda_stream) == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M <= 16) {
        dim3 grid((N + 31) / 32, (M + 15) / 16);
        sm70_fp8_e4m3_wmma_tc_kernel<16><<<grid, 64, 0, st>>>(
            (const __half*)x_f16, w_fp8, w_scale, (__half*)y_f16, M, N, K);
    } else if (M <= 32) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        sm70_fp8_e4m3_wmma_tc_kernel<32><<<grid, 128, 0, st>>>(
            (const __half*)x_f16, w_fp8, w_scale, (__half*)y_f16, M, N, K);
    } else {
        dim3 grid((N + 31) / 32, (M + 63) / 64);
        sm70_fp8_e4m3_wmma_tc_kernel<64><<<grid, 256, 0, st>>>(
            (const __half*)x_f16, w_fp8, w_scale, (__half*)y_f16, M, N, K);
    }
#else
    return v100_sm70_q_linear_fp8_f16(x_f16, w_fp8, nullptr, w_scale, 0, 0, 0, y_f16, nullptr, 0, M, N, K, cuda_stream);
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_nvfp4_f8scale_batch_linear_f16(
    const void* x_f16, const uint8_t* w_u8, const uint8_t* w_scale_f8, float w_scale_2,
    void* w_f16_scratch, void* y_f16, int32_t M, int32_t N, int32_t K, void* cuda_stream
) {
    if (!x_f16 || !w_u8 || !w_scale_f8 || !y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return V100_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (M == 1) {
        return v100_sm70_nvfp4_f8scale_gemv_f16(x_f16, w_u8, w_scale_f8, w_scale_2, y_f16, M, N, K, cuda_stream);
    }
    if (M >= 128 && w_f16_scratch) {
        int32_t k_u4 = K >> 5; dim3 dq_grid((k_u4 + 127) / 128, N);
        sm70_dequant_nvfp4_f8scale_to_f16_kernel<<<dq_grid, 128, 0, st>>>((const uint32_t*)w_u8, w_scale_f8, w_scale_2, (__half2*)w_f16_scratch, N, K);
        return (run_cublas_f16_tc(x_f16, w_f16_scratch, y_f16, M, N, K, cuda_stream) == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    if (M <= 16) {
        dim3 grid((N + 31) / 32, (M + 15) / 16);
        sm70_nvfp4_f8scale_wmma_tc_kernel<16><<<grid, 64, 0, st>>>(
            (const __half*)x_f16, (const uint32_t*)w_u8, w_scale_f8, w_scale_2, (__half*)y_f16, M, N, K);
    } else if (M <= 32) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        sm70_nvfp4_f8scale_wmma_tc_kernel<32><<<grid, 128, 0, st>>>(
            (const __half*)x_f16, (const uint32_t*)w_u8, w_scale_f8, w_scale_2, (__half*)y_f16, M, N, K);
    } else {
        dim3 grid((N + 31) / 32, (M + 63) / 64);
        sm70_nvfp4_f8scale_wmma_tc_kernel<64><<<grid, 256, 0, st>>>(
            (const __half*)x_f16, (const uint32_t*)w_u8, w_scale_f8, w_scale_2, (__half*)y_f16, M, N, K);
    }
#else
    return v100_sm70_q_linear_nvfp4_f16(x_f16, w_u8, w_scale_f8, w_scale_2, nullptr, y_f16, nullptr, 0, M, N, K, cuda_stream);
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

__global__ void sm70_fused_residual_rmsnorm_plus1_kernel(
    __half* __restrict__ hidden,
    const __half* __restrict__ delta,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int32_t H,
    float eps
) {
    const int32_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    __half* h_row = hidden + (size_t)row * H;
    __half* o_row = out + (size_t)row * H;
    const __half* d_row = delta ? (delta + (size_t)row * H) : nullptr;

    float ss = 0.0f;
    for (int32_t i = tid; i < H; i += blockDim.x) {
        float v = __half2float(h_row[i]);
        if (d_row) {
            v += __half2float(d_row[i]);
            h_row[i] = __float2half(v);
        }
        ss += v * v;
    }
    __shared__ float s_buf[32];
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_buf[wid] = ss;
    __syncthreads();
    float total = (tid < (blockDim.x >> 5)) ? s_buf[lane] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_buf[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_buf[0];
    for (int32_t i = tid; i < H; i += blockDim.x) {
        float v = __half2float(h_row[i]);
        float w = 1.0f + __half2float(weight[i]);
        o_row[i] = __float2half(v * inv_rms * w);
    }
}

__global__ void sm70_gdn_conv1d_silu_step_kernel(
    const __half* __restrict__ qkv_in,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __half* st = conv_state + (size_t)c * 3;
    const __half* w = conv_w + (size_t)c * 4;
    float s0 = __half2float(st[0]);
    float s1 = __half2float(st[1]);
    float s2 = __half2float(st[2]);
    float s3 = __half2float(qkv_in[c]);
    st[0] = __float2half(s1);
    st[1] = __float2half(s2);
    st[2] = __float2half(s3);
    float acc = s0 * __half2float(w[0]) + s1 * __half2float(w[1]) + s2 * __half2float(w[2]) + s3 * __half2float(w[3]);
    float y = acc / (1.0f + expf(-acc));
    qkv_out[c] = __float2half(y);
}

__global__ void sm70_gdn_ab_step_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_a,
    const __half* __restrict__ w_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_exp_out,
    float* __restrict__ beta_out,
    int32_t num_v_heads,
    int32_t H
) {
    int32_t h = blockIdx.x;
    if (h >= num_v_heads) return;
    int32_t tid = threadIdx.x;
    const __half* wa = w_a + (size_t)h * H;
    const __half* wb = w_b + (size_t)h * H;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int32_t i = tid; i < H; i += blockDim.x) {
        float xv = __half2float(x[i]);
        acc_a = fmaf(xv, __half2float(wa[i]), acc_a);
        acc_b = fmaf(xv, __half2float(wb[i]), acc_b);
    }
    __shared__ float sa[4], sb[4];
    int lane = tid & 31, wid = tid >> 5;
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);
    if (lane == 0) { sa[wid] = acc_a; sb[wid] = acc_b; }
    __syncthreads();
    if (tid == 0) {
        float a = sa[0] + sa[1] + sa[2] + sa[3];
        float b = sb[0] + sb[1] + sb[2] + sb[3];
        float beta = 1.0f / (1.0f + expf(-b));
        float xsp = a + dt_bias[h];
        float sp = (xsp > 20.0f) ? xsp : log1pf(expf(xsp));
        float g = -expf(A_log[h]) * sp;
        decay_exp_out[h] = expf(g);
        beta_out[h] = beta;
    }
}

__global__ void sm70_gdn_delta_rule_gated_norm_step_kernel(
    const __half* __restrict__ qkv_out,
    const __half* __restrict__ z_buf,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    const __half* __restrict__ norm_w,
    float* __restrict__ state_f32,
    __half* __restrict__ out_f16,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (vh >= num_v_heads) return;
    const int32_t rep = num_v_heads / num_k_heads;
    const int32_t kh = vh / rep;
    const int32_t key_dim = num_k_heads * 128;

    float q_raw = __half2float(qkv_out[kh * 128 + tid]);
    float k_raw = __half2float(qkv_out[key_dim + kh * 128 + tid]);
    float v_t   = __half2float(qkv_out[key_dim * 2 + vh * 128 + tid]);

    __shared__ float sh_q[128], sh_k[128], sh_red[4];
    int lane = tid & 31, wid = tid >> 5;

    float qsq = warp_reduce_sum(q_raw * q_raw);
    if (lane == 0) sh_red[wid] = qsq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f) * 0.08838834764831845f;
    __syncthreads();
    sh_q[tid] = q_raw * sh_red[0];
    __syncthreads();

    float ksq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) sh_red[wid] = ksq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f);
    __syncthreads();
    sh_k[tid] = k_raw * sh_red[0];
    __syncthreads();

    float dec = decay_exp_buf[vh];
    float beta = beta_buf[vh];
    float* S = state_f32 + (size_t)vh * 128 * 128;

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int32_t dk = 0; dk < 128; ++dk) {
        float s = S[dk * 128 + tid] * dec;
        kv_mem = fmaf(s, sh_k[dk], kv_mem);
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
    float z_v = __half2float(z_buf[vh * 128 + tid]);
    float silu_z = z_v / (1.0f + expf(-z_v));
    float y = (out_v * sh_red[0] * __half2float(norm_w[tid])) * silu_z;
    out_f16[vh * 128 + tid] = __float2half(y);
}

__global__ void sm70_qwen35_gqa_prep_kv_step_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t pos,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    float eps
) {
    const int32_t blk = blockIdx.x;
    const int32_t d = threadIdx.x;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;

    if (blk < num_q_heads) {
        int32_t h = blk;
        const __half* qp = q_proj_out + (size_t)h * (head_dim * 2);
        float qv = __half2float(qp[d]);
        gate_out[(size_t)h * head_dim + d] = qp[head_dim + d];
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
            float freq = 1.0f / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float ang = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x_rot = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
            qn = x_rot;
        }
        q_out[(size_t)h * head_dim + d] = __float2half(qn);
    } else if (blk < num_q_heads + num_kv_heads) {
        int32_t kh = blk - num_q_heads;
        float kv = __half2float(k_proj_out[(size_t)kh * head_dim + d]);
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
            float freq = 1.0f / powf(rope_theta, (float)(2 * idx_f) / (float)rotary_dim);
            float ang = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x_rot = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s) : (sh_x[d] * c + sh_x[d - half_r] * s);
            kn = x_rot;
        }
        size_t kv_off = ((size_t)pos * num_kv_heads + kh) * head_dim + d;
        k_cache[kv_off] = __float2half(kn);
        v_cache[kv_off] = v_proj_out[(size_t)kh * head_dim + d];
    }
}

__global__ void sm70_qwen35_gqa_decode_gated_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ attn_out,
    int32_t seq_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t d = threadIdx.x;
    if (qh >= num_q_heads) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const float qv = __half2float(q_in[(size_t)qh * head_dim + d]);
    __shared__ float sh_red[8], sh_sc;
    int lane = d & 31, wid = d >> 5;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int32_t t = 0; t < seq_len; ++t) {
        size_t off = ((size_t)t * num_kv_heads + kvh) * head_dim + d;
        float kv = __half2float(k_cache[off]);
        float prod = warp_reduce_sum(qv * kv);
        if (lane == 0) sh_red[wid] = prod;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f; for (int i = 0; i < (head_dim >> 5); ++i) s += sh_red[i];
            sh_sc = s * scale;
        }
        __syncthreads();
        float score = sh_sc;
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __half2float(v_cache[off]);
        m_i = m_new;
    }
    float gv = __half2float(gate_in[(size_t)qh * head_dim + d]);
    float sig_g = 1.0f / (1.0f + expf(-gv));
    attn_out[(size_t)qh * head_dim + d] = __float2half((acc / fmaxf(l_i, 1e-20f)) * sig_g);
}

extern "C" {
v100_status_t v100_sm70_fused_residual_rmsnorm_plus1_f16(
    void* hidden, const void* delta, const void* weight, void* out,
    int32_t num_tokens, int32_t hidden_size, float eps, void* cuda_stream
) {
    if (!hidden || !weight || !out || num_tokens <= 0 || hidden_size <= 0) return V100_ERR_INVALID_ARG;
    sm70_fused_residual_rmsnorm_plus1_kernel<<<num_tokens, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (__half*)hidden, (const __half*)delta, (const __half*)weight, (__half*)out, hidden_size, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_conv1d_silu_step_f16(
    const void* qkv_in, void* conv_state, const void* conv_w, void* qkv_out, int32_t channels, void* cuda_stream
) {
    int blocks = (channels + 255) / 256;
    sm70_gdn_conv1d_silu_step_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)qkv_in, (__half*)conv_state, (const __half*)conv_w, (__half*)qkv_out, channels);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_ab_step_f16(
    const void* x, const void* w_a, const void* w_b, const float* A_log, const float* dt_bias,
    float* decay_exp_out, float* beta_out, int32_t num_v_heads, int32_t hidden_size, void* cuda_stream
) {
    sm70_gdn_ab_step_kernel<<<num_v_heads, 128, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)x, (const __half*)w_a, (const __half*)w_b, A_log, dt_bias, decay_exp_out, beta_out, num_v_heads, hidden_size);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_delta_rule_gated_norm_step_f16(
    const void* qkv_out, const void* z_buf, const float* decay_exp_buf, const float* beta_buf,
    const void* norm_w, float* state_f32, void* out_f16, int32_t num_k_heads, int32_t num_v_heads, void* cuda_stream
) {
    sm70_gdn_delta_rule_gated_norm_step_kernel<<<num_v_heads, 128, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)qkv_out, (const __half*)z_buf, decay_exp_buf, beta_buf, (const __half*)norm_w, state_f32, (__half*)out_f16, num_k_heads, num_v_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_prep_kv_step_f16(
    const void* q_proj_out, const void* k_proj_out, const void* v_proj_out,
    const void* q_norm_w, const void* k_norm_w, void* q_out, void* gate_out,
    void* k_cache, void* v_cache, int32_t pos, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps, void* cuda_stream
) {
    sm70_qwen35_gqa_prep_kv_step_kernel<<<num_q_heads + num_kv_heads, head_dim, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_proj_out, (const __half*)k_proj_out, (const __half*)v_proj_out,
        (const __half*)q_norm_w, (const __half*)k_norm_w, (__half*)q_out, (__half*)gate_out,
        (__half*)k_cache, (__half*)v_cache, pos, num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_decode_gated_f16(
    const void* q_in, const void* gate_in, const void* k_cache, const void* v_cache,
    void* attn_out, int32_t seq_len, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale, void* cuda_stream
) {
    sm70_qwen35_gqa_decode_gated_kernel<<<num_q_heads, head_dim, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)q_in, (const __half*)gate_in, (const __half*)k_cache, (const __half*)v_cache,
        (__half*)attn_out, seq_len, num_q_heads, num_kv_heads, head_dim, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}

__global__ void sm70_argmax_f16_kernel(
    const __half* __restrict__ logits, int32_t n, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int32_t i = tid; i < n; i += 256) {
        float v = __half2float(logits[i]);
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[tid] = bv; s_id[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_id[tid] = s_id[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) { *out_id = s_id[0]; *out_val = s_val[0]; }
}

extern "C" {
v100_status_t v100_sm70_enable_peer_access(int32_t dev_a, int32_t dev_b) {
    if (dev_a == dev_b) return V100_OK;
    cudaSetDevice(dev_a);
    int can = 0;
    cudaDeviceCanAccessPeer(&can, dev_a, dev_b);
    if (!can) return V100_ERR_CUDA;
    cudaError_t e = cudaDeviceEnablePeerAccess(dev_b, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return V100_OK; }
    return (e == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_argmax_f16(
    const void* logits_f16, int32_t n, int32_t* out_id, float* out_val, void* cuda_stream
) {
    sm70_argmax_f16_kernel<<<1, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        (const __half*)logits_f16, n, out_id, out_val);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_gdn_conv1d_silu_batch_kernel(
    const __half* __restrict__ qkv_in,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    int32_t B, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (c >= C || b >= B) return;
    __half* st = conv_state + ((size_t)b * C + c) * 3;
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

__global__ void sm70_gdn_ab_batch_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_a,
    const __half* __restrict__ w_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_exp_out,
    float* __restrict__ beta_out,
    int32_t B, int32_t num_v_heads, int32_t H
) {
    int32_t h = blockIdx.x;
    int32_t b = blockIdx.y;
    if (h >= num_v_heads || b >= B) return;
    int32_t tid = threadIdx.x;
    const __half* xb = x + (size_t)b * H;
    const __half* wa = w_a + (size_t)h * H;
    const __half* wb = w_b + (size_t)h * H;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int32_t i = tid; i < H; i += blockDim.x) {
        float xv = __half2float(xb[i]);
        acc_a = fmaf(xv, __half2float(wa[i]), acc_a);
        acc_b = fmaf(xv, __half2float(wb[i]), acc_b);
    }
    __shared__ float sa[4], sb[4];
    int lane = tid & 31, wid = tid >> 5;
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);
    if (lane == 0) { sa[wid] = acc_a; sb[wid] = acc_b; }
    __syncthreads();
    if (tid == 0) {
        float a = sa[0] + sa[1] + sa[2] + sa[3];
        float bv = sb[0] + sb[1] + sb[2] + sb[3];
        float xsp = a + dt_bias[h];
        float sp = (xsp > 20.0f) ? xsp : log1pf(expf(xsp));
        decay_exp_out[(size_t)b * num_v_heads + h] = expf(-expf(A_log[h]) * sp);
        beta_out[(size_t)b * num_v_heads + h] = 1.0f / (1.0f + expf(-bv));
    }
}

template<bool SIGMOID_GATE = false>
__global__ void sm70_gdn_delta_rule_gated_norm_batch_kernel(
    const __half* __restrict__ qkv_out,
    const __half* __restrict__ z_buf,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    const __half* __restrict__ norm_w,
    float* __restrict__ state_f32,
    __half* __restrict__ out_f16,
    int32_t B, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (vh >= num_v_heads || b >= B) return;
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
    __syncthreads();

    float ksq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) sh_red[wid] = ksq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f);
    __syncthreads();
    sh_k[tid] = k_raw * sh_red[0];
    __syncthreads();

    float dec = decay_exp_buf[(size_t)b * num_v_heads + vh];
    float beta = beta_buf[(size_t)b * num_v_heads + vh];
    float* S = state_f32 + ((size_t)b * num_v_heads + vh) * (128 * 128);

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
    float gate_z = SIGMOID_GATE ? (1.0f / (1.0f + expf(-z_v))) : (z_v / (1.0f + expf(-z_v)));
    out_b[vh * 128 + tid] = __float2half((out_v * sh_red[0] * __half2float(norm_w[tid])) * gate_z);
}

__global__ void sm70_qwen35_gqa_prep_kv_batch_kernel(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t B, int32_t max_seq, int32_t pos,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, float eps
) {
    const int32_t blk = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (b >= B) return;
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
        size_t kv_off = (((size_t)b * max_seq + pos) * num_kv_heads + kh) * head_dim + d;
        k_cache[kv_off] = __float2half(kn);
        v_cache[kv_off] = v_proj_out[((size_t)b * num_kv_heads + kh) * head_dim + d];
    }
}

__global__ void sm70_qwen35_gqa_decode_gated_batch_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ attn_out,
    int32_t B, int32_t max_seq, int32_t seq_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float scale
) {
    const int32_t qh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (qh >= num_q_heads || b >= B) return;
    const int32_t kvh = qh / (num_q_heads / num_kv_heads);
    const float qv = __half2float(q_in[((size_t)b * num_q_heads + qh) * head_dim + d]);
    __shared__ float sh_red[8], sh_sc;
    int lane = d & 31, wid = d >> 5;

    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
    for (int32_t t = 0; t < seq_len; ++t) {
        size_t off = (((size_t)b * max_seq + t) * num_kv_heads + kvh) * head_dim + d;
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
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __half2float(v_cache[off]);
        m_i = m_new;
    }
    float gv = __half2float(gate_in[((size_t)b * num_q_heads + qh) * head_dim + d]);
    attn_out[((size_t)b * num_q_heads + qh) * head_dim + d] = __float2half((acc / fmaxf(l_i, 1e-20f)) / (1.0f + expf(-gv)));
}

__global__ void sm70_argmax_batch_f16_kernel(
    const __half* __restrict__ logits, int32_t B, int32_t n,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int32_t b = blockIdx.x;
    if (b >= B) return;
    const __half* row = logits + (size_t)b * n;
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    int tid = threadIdx.x;
    float bv = -1e30f; int32_t bi = 0;
    for (int32_t i = tid; i < n; i += 256) {
        float v = __half2float(row[i]);
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[tid] = bv; s_id[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride]; s_id[tid] = s_id[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) { out_ids[b] = s_id[0]; out_vals[b] = s_val[0]; }
}

extern "C" {
v100_status_t v100_sm70_gdn_conv1d_silu_batch_f16(
    const void* qkv_in, void* conv_state, const void* conv_w, void* qkv_out, int32_t B, int32_t C, void* st
) {
    dim3 grid((C + 255) / 256, B);
    sm70_gdn_conv1d_silu_batch_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_in, (__half*)conv_state, (const __half*)conv_w, (__half*)qkv_out, B, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_ab_batch_f16(
    const void* x, const void* w_a, const void* w_b, const float* A_log, const float* dt_bias,
    float* dec, float* beta, int32_t B, int32_t num_v_heads, int32_t H, void* st
) {
    dim3 grid(num_v_heads, B);
    sm70_gdn_ab_batch_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w_a, (const __half*)w_b, A_log, dt_bias, dec, beta, B, num_v_heads, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_delta_rule_gated_norm_batch_f16(
    const void* qkv_out, const void* z_buf, const float* dec, const float* beta,
    const void* norm_w, float* state_f32, void* out_f16, int32_t B, int32_t num_k_heads, int32_t num_v_heads, void* st
) {
    dim3 grid(num_v_heads, B);
    sm70_gdn_delta_rule_gated_norm_batch_kernel<false><<<grid, 128, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_out, (const __half*)z_buf, dec, beta, (const __half*)norm_w, state_f32, (__half*)out_f16, B, num_k_heads, num_v_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(
    const void* qkv_out, const void* z_buf, const float* dec, const float* beta,
    const void* norm_w, float* state_f32, void* out_f16, int32_t B, int32_t num_k_heads, int32_t num_v_heads, void* st
) {
    dim3 grid(num_v_heads, B);
    sm70_gdn_delta_rule_gated_norm_batch_kernel<true><<<grid, 128, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_out, (const __half*)z_buf, dec, beta, (const __half*)norm_w, state_f32, (__half*)out_f16, B, num_k_heads, num_v_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_prep_kv_batch_f16(
    const void* qp, const void* kp, const void* vp, const void* qn, const void* kn,
    void* qo, void* go, void* kc, void* vc, int32_t B, int32_t max_seq, int32_t pos,
    int32_t nqh, int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    dim3 grid(nqh + nkvh, B);
    sm70_qwen35_gqa_prep_kv_batch_kernel<<<grid, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qp, (const __half*)kp, (const __half*)vp, (const __half*)qn, (const __half*)kn,
        (__half*)qo, (__half*)go, (__half*)kc, (__half*)vc, B, max_seq, pos, nqh, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_decode_gated_batch_f16(
    const void* q, const void* g, const void* kc, const void* vc, void* out,
    int32_t B, int32_t max_seq, int32_t seq_len, int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    dim3 grid(nqh, B);
    sm70_qwen35_gqa_decode_gated_batch_kernel<<<grid, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)g, (const __half*)kc, (const __half*)vc, (__half*)out,
        B, max_seq, seq_len, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_argmax_batch_f16(
    const void* logits, int32_t B, int32_t n, int32_t* out_ids, float* out_vals, void* st
) {
    sm70_argmax_batch_f16_kernel<<<B, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits, B, n, out_ids, out_vals);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_gdn_conv1d_silu_prefill_kernel(
    const __half* __restrict__ qkv_in,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    int32_t S, int32_t C
) {
    int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const __half* w = conv_w + (size_t)c * 4;
    float w0 = __half2float(w[0]), w1 = __half2float(w[1]), w2 = __half2float(w[2]), w3 = __half2float(w[3]);
    __half* st = conv_state + (size_t)c * 3;
    float s0 = __half2float(st[0]), s1 = __half2float(st[1]), s2 = __half2float(st[2]);
    for (int32_t t = 0; t < S; ++t) {
        float s3 = __half2float(qkv_in[(size_t)t * C + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv_out[(size_t)t * C + c] = __float2half(acc / (1.0f + expf(-acc)));
        s0 = s1; s1 = s2; s2 = s3;
    }
    st[0] = __float2half(s0); st[1] = __float2half(s1); st[2] = __float2half(s2);
}

__global__ void sm70_gdn_delta_rule_prefill_coal32x8_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    int32_t S, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t dv = blockIdx.y * 32 + threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t tid = ty * 32 + threadIdx.x;
    if (vh >= num_v_heads) return;
    const int32_t kh = vh / (num_v_heads / num_k_heads);
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const int32_t v_dim = num_v_heads * 128;
    float* gS = state_f32 + (size_t)vh * 16384 + (size_t)(ty * 16) * 128 + dv;
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = gS[j * 128];
    __shared__ float sh_q[128], sh_k[128], sh_norm[8], sh_red[8][32];
    for (int32_t t = 0; t < S; ++t) {
        const __half* qkv_t = qkv_out + (size_t)t * conv_dim;
        if (tid < 128) {
            float qv = __half2float(qkv_t[kh * 128 + tid]);
            sh_q[tid] = qv;
            float qs = warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) sh_norm[tid >> 5] = qs;
        } else {
            int d = tid - 128;
            float kv = __half2float(qkv_t[key_dim + kh * 128 + d]);
            sh_k[d] = kv;
            float ks = warp_reduce_sum(kv * kv);
            if ((d & 31) == 0) sh_norm[4 + (d >> 5)] = ks;
        }
        __syncthreads();
        float q_sc = rsqrtf(sh_norm[0] + sh_norm[1] + sh_norm[2] + sh_norm[3] + 1e-6f) * 0.08838834764831845f;
        float k_sc = rsqrtf(sh_norm[4] + sh_norm[5] + sh_norm[6] + sh_norm[7] + 1e-6f);
        float dec = decay_exp_buf[(size_t)t * num_v_heads + vh];
        float beta = beta_buf[(size_t)t * num_v_heads + vh];
        float dk_k_sc = dec * k_sc;
        int dk0 = ty * 16;
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) p = fmaf(s_reg[j], sh_k[dk0 + j], p);
        sh_red[ty][threadIdx.x] = p * dk_k_sc;
        __syncthreads();
        float km = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
                 + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
        float vt = __half2float(qkv_t[key_dim * 2 + vh * 128 + dv]);
        float delta_k = (vt - km) * beta * k_sc;
        float o = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float sn = fmaf(s_reg[j], dec, sh_k[dk0 + j] * delta_k);
            s_reg[j] = sn;
            o = fmaf(sn, sh_q[dk0 + j], o);
        }
        sh_red[ty][threadIdx.x] = o * q_sc;
        __syncthreads();
        if (ty == 0) {
            float ov = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
                     + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
            out_raw_f16[(size_t)t * v_dim + vh * 128 + dv] = __float2half(ov);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) gS[j * 128] = s_reg[j];
}

__global__ void sm70_gdn_delta_rule_prefill_reg8x_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    int32_t S, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t vblk = blockIdx.y;
    const int32_t dk = threadIdx.x;
    if (vh >= num_v_heads) return;
    const int32_t dv_base = vblk * 16;
    const int32_t rep = num_v_heads / num_k_heads;
    const int32_t kh = vh / rep;
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const int32_t v_dim = num_v_heads * 128;
    const int lane = dk & 31, wid = dk >> 5;

    float* gS = state_f32 + (size_t)vh * 128 * 128 + (size_t)dk * 128 + dv_base;
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = gS[j];

    __shared__ float sh_red[4][16];
    __shared__ float sh_delta[16];
    __shared__ float sh_norm[4];

    for (int32_t t = 0; t < S; ++t) {
        const __half* qkv_t = qkv_out + (size_t)t * conv_dim;
        float q_raw = __half2float(qkv_t[kh * 128 + dk]);
        float k_raw = __half2float(qkv_t[key_dim + kh * 128 + dk]);

        float qsq = warp_reduce_sum(q_raw * q_raw);
        if (lane == 0) sh_norm[wid] = qsq;
        __syncthreads();
        if (dk == 0) sh_norm[0] = rsqrtf(sh_norm[0] + sh_norm[1] + sh_norm[2] + sh_norm[3] + 1e-6f) * 0.08838834764831845f;
        __syncthreads();
        float q_dk = q_raw * sh_norm[0];
        __syncthreads();

        float ksq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) sh_norm[wid] = ksq;
        __syncthreads();
        if (dk == 0) sh_norm[0] = rsqrtf(sh_norm[0] + sh_norm[1] + sh_norm[2] + sh_norm[3] + 1e-6f);
        __syncthreads();
        float k_dk = k_raw * sh_norm[0];

        float dec = decay_exp_buf[(size_t)t * num_v_heads + vh];
        float beta = beta_buf[(size_t)t * num_v_heads + vh];
        float dk_k = dec * k_dk;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = warp_reduce_sum(s_reg[j] * dk_k);
            if (lane == 0) sh_red[wid][j] = p;
        }
        __syncthreads();
        if (dk < 16) {
            float kv_mem = sh_red[0][dk] + sh_red[1][dk] + sh_red[2][dk] + sh_red[3][dk];
            float vt = __half2float(qkv_t[key_dim * 2 + vh * 128 + dv_base + dk]);
            sh_delta[dk] = (vt - kv_mem) * beta;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = fmaf(s_reg[j], dec, k_dk * sh_delta[j]);
            float o = warp_reduce_sum(s_reg[j] * q_dk);
            if (lane == 0) sh_red[wid][j] = o;
        }
        __syncthreads();
        if (dk < 16) {
            float out_v = sh_red[0][dk] + sh_red[1][dk] + sh_red[2][dk] + sh_red[3][dk];
            out_raw_f16[(size_t)t * v_dim + vh * 128 + dv_base + dk] = __float2half(out_v);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) gS[j] = s_reg[j];
}

template<bool SIGMOID_GATE = false>
__global__ void sm70_gdn_gated_rmsnorm_prefill_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ z_buf,
    const __half* __restrict__ norm_w,
    int32_t S, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t t = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (vh >= num_v_heads || t >= S) return;
    const size_t off = ((size_t)t * num_v_heads + vh) * 128 + tid;
    float v = __half2float(out_f16[off]);
    __shared__ float sh_red[4];
    int lane = tid & 31, wid = tid >> 5;
    float sq = warp_reduce_sum(v * v);
    if (lane == 0) sh_red[wid] = sq;
    __syncthreads();
    if (tid == 0) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / 128.0f + 1e-6f);
    __syncthreads();
    float zv = __half2float(z_buf[off]);
    float gate_z = SIGMOID_GATE ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
    out_f16[off] = __float2half((v * sh_red[0] * __half2float(norm_w[tid])) * gate_z);
}

__global__ void sm70_qwen35_gqa_prefill_causal_gated_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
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

    __shared__ __half sh_K[BKV][256];
    __shared__ __half sh_V[BKV][256];
    float m_i = -1e30f, l_i = 0.0f;

    for (int32_t kv_base = 0; kv_base < max_kv; kv_base += BKV) {

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int32_t idx = tid + pass * 256;
            int32_t kr = idx >> 5;
            int32_t kc8 = (idx & 31) << 3;
            uint4 kv = make_uint4(0,0,0,0), vv = make_uint4(0,0,0,0);
            if (kv_base + kr < max_kv) {
                size_t off = ((size_t)(kv_base + kr) * num_kv_heads + kvh) * 256 + kc8;
                kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
            }
            *reinterpret_cast<uint4*>(&sh_K[kr][kc8]) = kv;
            *reinterpret_cast<uint4*>(&sh_V[kr][kc8]) = vv;
        }
        __syncthreads();

        if (q_valid) {
            int32_t limit = min(BKV, q_abs_pos + 1 - kv_base);
            for (int32_t j = 0; j < limit; ++j) {
                const uint4 kv = *reinterpret_cast<const uint4*>(&sh_K[j][lane * 8]);
                const __half2* hk = reinterpret_cast<const __half2*>(&kv);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fk = __half22float2(hk[i]);
                    dot = fmaf(q_reg[i*2+0], fk.x, dot);
                    dot = fmaf(q_reg[i*2+1], fk.y, dot);
                }

                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                const uint4 vv = *reinterpret_cast<const uint4*>(&sh_V[j][lane * 8]);
                const __half2* hv = reinterpret_cast<const __half2*>(&vv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fv = __half22float2(hv[i]);
                    acc[i*2+0] = fmaf(acc[i*2+0], alpha, p * fv.x);
                    acc[i*2+1] = fmaf(acc[i*2+1], alpha, p * fv.y);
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

extern "C" {
v100_status_t v100_sm70_gdn_conv1d_silu_prefill_f16(
    const void* qkv_in, void* conv_state, const void* conv_w, void* qkv_out, int32_t S, int32_t C, void* st
) {
    sm70_gdn_conv1d_silu_prefill_kernel<<<(C + 255) / 256, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_in, (__half*)conv_state, (const __half*)conv_w, (__half*)qkv_out, S, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

#ifndef LUCY_NO_WMMA
__global__ void sm70_gdn_wy_stage2_fused_wmma_kernel(
    const __half* __restrict__ W_all,
    const __half* __restrict__ U_all,
    const __half* __restrict__ Q_dec_all,
    const __half* __restrict__ K_dec_all,
    const __half* __restrict__ M_intra_all,
    const float* __restrict__ chunk_dec_all,
    float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    int32_t NC, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t vblk = blockIdx.y;
    const int32_t dv_base = vblk * 16;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    if (vh >= num_v_heads) return;
    const int32_t v_dim = num_v_heads * 128;

    __shared__ __half sh_S[128][16];
    __shared__ float  sh_S32[128][16];
    __shared__ __half sh_X[32][128];
    __shared__ __half sh_V[32][16];
    __shared__ __half sh_M[32][32];
    __shared__ float  sh_O[32][16];

    float* gS = state_f32 + (size_t)vh * 128 * 128 + dv_base;
    for (int idx = tid; idx < 128 * 16; idx += 64) {
        int r = idx >> 4, c = idx & 15;
        float v = gS[r * 128 + c];
        sh_S32[r][c] = v;
        sh_S[r][c] = __float2half(v);
    }
    __syncthreads();

    for (int32_t c = 0; c < NC; ++c) {
        const size_t off_128 = ((size_t)c * num_v_heads + vh) * 32 * 128;
        const size_t off_32  = ((size_t)c * num_v_heads + vh) * 32 * 32;
        const __half* Wc = W_all + off_128;
        const __half* Uc = U_all + off_128;
        const __half* Qc = Q_dec_all + off_128;
        const __half* Kc = K_dec_all + off_128;
        const __half* Mc = M_intra_all + off_32;
        const float dec = chunk_dec_all[(size_t)c * num_v_heads + vh];

        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Wc + r * 128 + c8));
        }
        for (int idx = tid; idx < 32 * 2; idx += 64) {
            int r = idx >> 1, c8 = (idx & 1) << 3;
            *reinterpret_cast<uint4*>(&sh_V[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Uc + r * 128 + dv_base + c8));
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_X[wid * 16][k], 128);
            wmma::load_matrix_sync(fb, &sh_S[k][0], 16);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        wmma::store_matrix_sync(&sh_O[wid * 16][0], fc, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int r = idx >> 4, col = idx & 15;
            sh_V[r][col] = __float2half(__half2float(sh_V[r][col]) - sh_O[r][col]);
        }

        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Qc + r * 128 + c8));
        }
        for (int idx = tid; idx < 32 * 4; idx += 64) {
            int r = idx >> 2, c8 = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&sh_M[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Mc + r * 32 + c8));
        }
        __syncthreads();

        wmma::fill_fragment(fc, 0.0f);
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_X[wid * 16][k], 128);
            wmma::load_matrix_sync(fb, &sh_S[k][0], 16);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_M[wid * 16][k], 32);
            wmma::load_matrix_sync(fb, &sh_V[k][0], 16);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        wmma::store_matrix_sync(&sh_O[wid * 16][0], fc, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int r = idx >> 4, col = idx & 15;
            out_raw_f16[(size_t)(c * 32 + r) * v_dim + vh * 128 + dv_base + col] = __float2half(sh_O[r][col]);
        }

        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Kc + r * 128 + c8));
        }
        __syncthreads();
        #pragma unroll
        for (int rb_step = 0; rb_step < 4; ++rb_step) {
            int rb = rb_step * 2 + wid;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sh_X[ks][rb * 16], 128);
                wmma::load_matrix_sync(fb, &sh_V[ks][0], 16);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(&sh_O[wid * 16][0], fc, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 32 * 16; idx += 64) {
                int local_w = idx >> 8;
                int r_in = (idx >> 4) & 15;
                int col = idx & 15;
                int r_global = (rb_step * 2 + local_w) * 16 + r_in;
                float v = fmaf(sh_S32[r_global][col], dec, sh_O[local_w * 16 + r_in][col]);
                sh_S32[r_global][col] = v;
                sh_S[r_global][col] = __float2half(v);
            }
            __syncthreads();
        }
    }
    for (int idx = tid; idx < 128 * 16; idx += 64) {
        int r = idx >> 4, c = idx & 15;
        gS[r * 128 + c] = sh_S32[r][c];
    }
}
#endif


static v100_status_t run_gdn_chunkwise_wy_tc(const __half*, const __half*, const float*, const float*, const __half*, float*, __half*, int32_t, int32_t, int32_t, bool, cudaStream_t);
v100_status_t v100_sm70_gdn_delta_rule_prefill_smem64k_f16(
    const void* qkv_out, const void* z_buf, const float* dec, const float* beta,
    const void* norm_w, float* state_f32, void* out_f16, int32_t S, int32_t nkh, int32_t nvh, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    #ifndef LUCY_NO_WMMA
    if (S >= 128) {
        int32_t s_wy = S & ~31;
        v100_status_t st_wy = run_gdn_chunkwise_wy_tc((const __half*)qkv_out, (const __half*)z_buf, dec, beta, (const __half*)norm_w, state_f32, (__half*)out_f16, s_wy, nkh, nvh, false, cst);
        if (st_wy != V100_OK) return st_wy;
        int32_t s_rem = S - s_wy;
        if (s_rem > 0) {
            size_t conv_dim = (size_t)(nkh * 2 + nvh) * 128;
            size_t v_dim = (size_t)nvh * 128;
            dim3 g1(nvh, 4); dim3 b1(32, 8);
            sm70_gdn_delta_rule_prefill_coal32x8_kernel<<<g1, b1, 0, cst>>>(
                (const __half*)qkv_out + (size_t)s_wy * conv_dim, dec + (size_t)s_wy * nvh, beta + (size_t)s_wy * nvh,
                state_f32, (__half*)out_f16 + (size_t)s_wy * v_dim, s_rem, nkh, nvh);
            dim3 g2(nvh, s_rem);
            sm70_gdn_gated_rmsnorm_prefill_kernel<false><<<g2, 128, 0, cst>>>(
                (__half*)out_f16 + (size_t)s_wy * v_dim, (const __half*)z_buf + (size_t)s_wy * v_dim, (const __half*)norm_w, s_rem, nvh);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        return V100_OK;
    }
#endif
    dim3 g1(nvh, 4);
    dim3 b1(32, 8);
    sm70_gdn_delta_rule_prefill_coal32x8_kernel<<<g1, b1, 0, cst>>>(
        (const __half*)qkv_out, dec, beta, state_f32, (__half*)out_f16, S, nkh, nvh);
    dim3 g2(nvh, S);
    sm70_gdn_gated_rmsnorm_prefill_kernel<false><<<g2, 128, 0, cst>>>(
        (__half*)out_f16, (const __half*)z_buf, (const __half*)norm_w, S, nvh);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(
    const void* qkv_out, const void* z_buf, const float* dec, const float* beta,
    const void* norm_w, float* state_f32, void* out_f16, int32_t S, int32_t nkh, int32_t nvh, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    #ifndef LUCY_NO_WMMA
    if (S >= 128) {
        int32_t s_wy = S & ~31;
        v100_status_t st_wy = run_gdn_chunkwise_wy_tc((const __half*)qkv_out, (const __half*)z_buf, dec, beta, (const __half*)norm_w, state_f32, (__half*)out_f16, s_wy, nkh, nvh, true, cst);
        if (st_wy != V100_OK) return st_wy;
        int32_t s_rem = S - s_wy;
        if (s_rem > 0) {
            size_t conv_dim = (size_t)(nkh * 2 + nvh) * 128;
            size_t v_dim = (size_t)nvh * 128;
            dim3 g1(nvh, 4); dim3 b1(32, 8);
            sm70_gdn_delta_rule_prefill_coal32x8_kernel<<<g1, b1, 0, cst>>>(
                (const __half*)qkv_out + (size_t)s_wy * conv_dim, dec + (size_t)s_wy * nvh, beta + (size_t)s_wy * nvh,
                state_f32, (__half*)out_f16 + (size_t)s_wy * v_dim, s_rem, nkh, nvh);
            dim3 g2(nvh, s_rem);
            sm70_gdn_gated_rmsnorm_prefill_kernel<true><<<g2, 128, 0, cst>>>(
                (__half*)out_f16 + (size_t)s_wy * v_dim, (const __half*)z_buf + (size_t)s_wy * v_dim, (const __half*)norm_w, s_rem, nvh);
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        return V100_OK;
    }
#endif
    dim3 g1(nvh, 4);
    dim3 b1(32, 8);
    sm70_gdn_delta_rule_prefill_coal32x8_kernel<<<g1, b1, 0, cst>>>(
        (const __half*)qkv_out, dec, beta, state_f32, (__half*)out_f16, S, nkh, nvh);
    dim3 g2(nvh, S);
    sm70_gdn_gated_rmsnorm_prefill_kernel<true><<<g2, 128, 0, cst>>>(
        (__half*)out_f16, (const __half*)z_buf, (const __half*)norm_w, S, nvh);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
    const void* q, const void* g, const void* kc, const void* vc, void* out,
    int32_t S, int32_t pos_offset, int32_t nqh, int32_t nkvh, int32_t hd, float scale, void* st
) {
    dim3 grid(nqh, (S + 7) / 8);
    sm70_qwen35_gqa_prefill_causal_gated_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)g, (const __half*)kc, (const __half*)vc, (__half*)out,
        S, pos_offset, nqh, nkvh, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_p2p_barrier_kernel(
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t seq, int32_t rank, int32_t world_size
) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        int bank = seq & 1;
        local_flags[bank] = seq;
        __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            volatile uint32_t* pf = peer_flags[p] + bank;
            while (*pf < seq) {  }
        }
        __threadfence_system();
    }
}

__global__ void sm70_p2p_reduce_uint4_kernel(
    const __half* const* __restrict__ peer_srcs,
    __half* __restrict__ local_dst,
    int32_t num_u4, int32_t world_size
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_u4) return;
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
    reinterpret_cast<uint4*>(local_dst)[idx] = acc_u;
}

__global__ void sm70_p2p_reduce_uint4_x4_tp2_kernel(
    const __half* const* __restrict__ peer_srcs,
    __half* __restrict__ local_dst,
    int32_t num_u4
) {
    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(peer_srcs[0]);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(peer_srcs[1]);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(local_dst);
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = gridDim.x * blockDim.x;
    int32_t idx = tid;
    for (; idx + 3 * stride < num_u4; idx += 4 * stride) {
        uint4 a0 = s0[idx], a1 = s0[idx + stride], a2 = s0[idx + 2 * stride], a3 = s0[idx + 3 * stride];
        uint4 b0 = s1[idx], b1 = s1[idx + stride], b2 = s1[idx + 2 * stride], b3 = s1[idx + 3 * stride];
        __half2* pa0 = reinterpret_cast<__half2*>(&a0); const __half2* pb0 = reinterpret_cast<const __half2*>(&b0);
        __half2* pa1 = reinterpret_cast<__half2*>(&a1); const __half2* pb1 = reinterpret_cast<const __half2*>(&b1);
        __half2* pa2 = reinterpret_cast<__half2*>(&a2); const __half2* pb2 = reinterpret_cast<const __half2*>(&b2);
        __half2* pa3 = reinterpret_cast<__half2*>(&a3); const __half2* pb3 = reinterpret_cast<const __half2*>(&b3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pa0[i] = __hadd2(pa0[i], pb0[i]);
            pa1[i] = __hadd2(pa1[i], pb1[i]);
            pa2[i] = __hadd2(pa2[i], pb2[i]);
            pa3[i] = __hadd2(pa3[i], pb3[i]);
        }
        dst[idx] = a0;
        dst[idx + stride] = a1;
        dst[idx + 2 * stride] = a2;
        dst[idx + 3 * stride] = a3;
    }
    for (; idx < num_u4; idx += stride) {
        uint4 a0 = s0[idx], b0 = s1[idx];
        __half2* pa0 = reinterpret_cast<__half2*>(&a0); const __half2* pb0 = reinterpret_cast<const __half2*>(&b0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) pa0[i] = __hadd2(pa0[i], pb0[i]);
        dst[idx] = a0;
    }
}

extern "C" {
v100_status_t v100_sm70_nvlink_allreduce_p2p128_f16(
    const void* local_src_f16, void* local_dst_f16,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t step_seq, int32_t num_elems, int32_t rank, int32_t world_size, void* cuda_stream
) {
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    int bank = step_seq & 1;

    if (world_size <= 1) {
        if (local_src_f16 && local_dst_f16 && local_dst_f16 != local_src_f16 && num_elems > 0) {
            cudaMemcpyAsync(local_dst_f16, local_src_f16, (size_t)num_elems * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    int32_t num_u4 = num_elems >> 3;
    void* const* srcs_raw = (bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    const __half* const* srcs = reinterpret_cast<const __half* const*>(srcs_raw);
    if (g_lucy_ddio_mode) {
        void* ps_host[4] = {nullptr, nullptr, nullptr, nullptr};
        sm60_lookup_peer_void_ptrs(srcs_raw, world_size, ps_host);
        const bool staged = (local_src_f16 != nullptr && ps_host[rank] != nullptr && local_src_f16 != ps_host[rank]);
        if (staged && num_u4 > 0) {
            int st_blocks = (num_u4 + 255) >> 8;
            if (st_blocks > 32) st_blocks = 32;
            sm60_ddio_stage_u4_kernel<<<st_blocks, 256, 0, st>>>(
                (const __half*)local_src_f16, (__half*)ps_host[rank], num_u4);
        }
        const bool use_memops = lucy_can_use_stream_memops();
        CUdeviceptr pf[4] = {0}, pdf[4] = {0};
        if (use_memops) {
            sm60_lookup_peer_ptrs(peer_flags, world_size, pf);
            sm60_lookup_peer_ptrs(peer_done_flags, world_size, pdf);
            cuStreamWriteValue32((CUstream)st, (CUdeviceptr)(local_flags + bank), step_seq, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)st, pf[p] + (size_t)bank * sizeof(uint32_t), step_seq, CU_STREAM_WAIT_VALUE_GEQ);
            }
        } else {
            sm60_ddio_barrier_wtcv_kernel<<<1, 32, 0, st>>>(local_flags, peer_flags, step_seq, bank, rank, world_size);
        }
        int blocks = (num_u4 <= 4096) ? 1 : ((num_u4 + 1023) / 1024);
        if (blocks > 32) blocks = 32;
        if (num_u4 > 4096 && blocks < 8) blocks = 8;
        if (staged) {
            sm60_ddio_reduce_localvram_u4_kernel<<<blocks, 256, 0, st>>>(
                (const __half*)local_src_f16, srcs, (__half*)local_dst_f16, num_u4, rank, world_size);
        } else {
            sm60_ddio_reduce_hibw_u4_kernel<<<blocks, 256, 0, st>>>(srcs, (__half*)local_dst_f16, num_u4, world_size);
        }
        if (use_memops) {
            cuStreamWriteValue32((CUstream)st, (CUdeviceptr)(local_flags + 2 + bank), step_seq, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)st, pdf[p] + (size_t)bank * sizeof(uint32_t), step_seq, CU_STREAM_WAIT_VALUE_GEQ);
            }
        } else {
            sm60_ddio_barrier_wtcv_kernel<<<1, 32, 0, st>>>(local_flags + 2, peer_done_flags, step_seq, bank, rank, world_size);
        }
    } else {
        sm70_p2p_barrier_kernel<<<1, 32, 0, st>>>(local_flags, peer_flags, step_seq, rank, world_size);
        int threads = 256;
        if (world_size == 2 && num_u4 >= 32768) {
            int blocks = (num_u4 + 1023) / 1024;
            if (blocks > 320) blocks = 320;
            sm70_p2p_reduce_uint4_x4_tp2_kernel<<<blocks, threads, 0, st>>>(srcs, (__half*)local_dst_f16, num_u4);
        } else {
            int blocks = (num_u4 + threads - 1) / threads;
            sm70_p2p_reduce_uint4_kernel<<<blocks, threads, 0, st>>>(srcs, (__half*)local_dst_f16, num_u4, world_size);
        }
        sm70_p2p_barrier_kernel<<<1, 32, 0, st>>>(local_flags + 2, peer_done_flags, step_seq, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void sm70_gdn_wy_prep_chunk32_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    __half* __restrict__ W_out,
    __half* __restrict__ U_out,
    __half* __restrict__ Q_dec_out,
    __half* __restrict__ K_dec_out,
    __half* __restrict__ M_intra_out,
    float* __restrict__ chunk_dec_out,
    int32_t S, int32_t num_k_heads, int32_t num_v_heads
) {
    constexpr int BT = 32;
    const int32_t vh = blockIdx.x;
    const int32_t c_idx = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (vh >= num_v_heads) return;
    const int32_t rep = num_v_heads / num_k_heads;
    const int32_t kh = vh / rep;
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const int32_t t_base = c_idx * BT;
    const int lane = d & 31, wid = d >> 5;

    __shared__ __half sh_q[BT][128];
    __shared__ __half sh_k[BT][128];
    __shared__ __half sh_v[BT][128];
    __shared__ float sh_g[BT];
    __shared__ float sh_beta[BT];
    __shared__ float sh_A[BT][BT];
    __shared__ float sh_T[BT][BT];
    __shared__ float sh_red[4];

    float g_acc = 0.0f;
    for (int i = 0; i < BT; ++i) {
        int32_t t = t_base + i;
        const __half* qkv_t = qkv_out + (size_t)t * conv_dim;
        float q_r = __half2float(qkv_t[kh * 128 + d]);
        float k_r = __half2float(qkv_t[key_dim + kh * 128 + d]);
        float v_r = __half2float(qkv_t[key_dim * 2 + vh * 128 + d]);

        float qsq = warp_reduce_sum(q_r * q_r);
        if (lane == 0) sh_red[wid] = qsq;
        __syncthreads();
        if (d == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f) * 0.08838834764831845f;
        __syncthreads();
        sh_q[i][d] = __float2half(q_r * sh_red[0]);

        float ksq = warp_reduce_sum(k_r * k_r);
        if (lane == 0) sh_red[wid] = ksq;
        __syncthreads();
        if (d == 0) sh_red[0] = rsqrtf(sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3] + 1e-6f);
        __syncthreads();
        sh_k[i][d] = __float2half(k_r * sh_red[0]);
        sh_v[i][d] = __float2half(v_r);

        if (d == 0) {
            float de = fmaxf(decay_exp_buf[(size_t)t * num_v_heads + vh], 1e-12f);
            g_acc += logf(de);
            sh_g[i] = g_acc;
            sh_beta[i] = beta_buf[(size_t)t * num_v_heads + vh];
        }
    }
    __syncthreads();

    const float g_last = sh_g[BT - 1];
    const size_t blk_128 = ((size_t)c_idx * num_v_heads + vh) * BT * 128;
    const size_t blk_32  = ((size_t)c_idx * num_v_heads + vh) * BT * BT;
    if (d == 0) chunk_dec_out[(size_t)c_idx * num_v_heads + vh] = expf(g_last);

    for (int i = 0; i < BT; ++i) {
        Q_dec_out[blk_128 + i * 128 + d] = __float2half(__half2float(sh_q[i][d]) * expf(sh_g[i]));
        K_dec_out[blk_128 + i * 128 + d] = __float2half(__half2float(sh_k[i][d]) * expf(g_last - sh_g[i]));
    }

    for (int i_base = 0; i_base < BT; i_base += 4) {
        int i = i_base + wid;
        int j = lane;
        float a_ij = 0.0f, m_ij = 0.0f;
        if (j <= i) {
            float qk = 0.0f, kk = 0.0f;
            float gd = expf(sh_g[i] - sh_g[j]);
            #pragma unroll 4
            for (int kd = 0; kd < 128; ++kd) {
                float kj = __half2float(sh_k[j][kd]);
                qk = fmaf(__half2float(sh_q[i][kd]), kj, qk);
                if (j < i) kk = fmaf(__half2float(sh_k[i][kd]), kj, kk);
            }
            m_ij = qk * gd;
            if (j < i) a_ij = sh_beta[i] * gd * kk;
        }
        sh_A[i][j] = a_ij;
        sh_T[i][j] = (j == i) ? 1.0f : 0.0f;
        M_intra_out[blk_32 + i * BT + j] = __float2half(m_ij);
    }
    __syncthreads();

    for (int i = 1; i < BT; ++i) {
        if (d < i) {
            int j = d;
            float s = -sh_A[i][j];
            for (int m = j + 1; m < i; ++m) {
                s = fmaf(-sh_A[i][m], sh_T[m][j], s);
            }
            sh_T[i][j] = s;
        }
        __syncthreads();
    }

    for (int i = 0; i < BT; ++i) {
        float w_val = 0.0f, u_val = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float tij = sh_T[i][j] * sh_beta[j];
            w_val = fmaf(tij * expf(sh_g[j]), __half2float(sh_k[j][d]), w_val);
            u_val = fmaf(tij, __half2float(sh_v[j][d]), u_val);
        }
        W_out[blk_128 + i * 128 + d] = __float2half(w_val);
        U_out[blk_128 + i * 128 + d] = __float2half(u_val);
    }
}

__global__ void sm70_gdn_cast_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int32_t n) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

template<bool SIGMOID_GATE = false>
__global__ void sm70_gdn_state_update_and_norm_chunk32_kernel(
    float* __restrict__ S_f32,
    __half* __restrict__ S_f16,
    const __half* __restrict__ delta_S,
    const float* __restrict__ chunk_dec,
    const __half* __restrict__ out_chunk,
    const __half* __restrict__ z_buf,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_f16,
    int32_t c_idx, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (vh >= num_v_heads) return;
    const float dec = chunk_dec[vh];
    float* gS = S_f32 + (size_t)vh * 128 * 128;
    __half* hS = S_f16 + (size_t)vh * 128 * 128;
    const __half* dS = delta_S + (size_t)vh * 128 * 128;
    for (int32_t r = 0; r < 128; ++r) {
        float v = fmaf(gS[r * 128 + tid], dec, __half2float(dS[r * 128 + tid]));
        gS[r * 128 + tid] = v;
        hS[r * 128 + tid] = __float2half(v);
    }

    __shared__ float sh_red[4];
    int lane = tid & 31, wid = tid >> 5;
    const float nw = __half2float(norm_w[tid]);
    const __half* oc = out_chunk + (size_t)vh * 32 * 128;
    for (int i = 0; i < 32; ++i) {
        float ov = __half2float(oc[i * 128 + tid]);
        float sq = warp_reduce_sum(ov * ov);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        if (tid == 0) sh_red[0] = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / 128.0f + 1e-6f);
        __syncthreads();
        size_t out_off = ((size_t)(c_idx * 32 + i) * num_v_heads + vh) * 128 + tid;
        float zv = __half2float(z_buf[out_off]);
        float gate_z = SIGMOID_GATE ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        out_f16[out_off] = __float2half((ov * sh_red[0] * nw) * gate_z);
    }
}

struct WyGdnWs {
    __half *W, *U, *Q_dec, *K_dec, *M_intra, *S_f16, *Out_chunk, *Delta_S;
    float *chunk_dec;
    int32_t cap_S, cap_nvh;
};
static WyGdnWs g_wy_ws[8] = {};

static bool ensure_wy_ws(int dev, int32_t S, int32_t nvh) {
    WyGdnWs& ws = g_wy_ws[dev];
    if (ws.W && ws.cap_S >= S && ws.cap_nvh >= nvh) return true;
    if (ws.W) {
        cudaFree(ws.W); cudaFree(ws.U); cudaFree(ws.Q_dec); cudaFree(ws.K_dec);
        cudaFree(ws.M_intra); cudaFree(ws.S_f16); cudaFree(ws.Out_chunk); cudaFree(ws.Delta_S); cudaFree(ws.chunk_dec);
    }
    int32_t NC = S / 32;
    size_t sz_128 = (size_t)NC * nvh * 32 * 128 * sizeof(__half);
    size_t sz_32  = (size_t)NC * nvh * 32 * 32 * sizeof(__half);
    size_t sz_st  = (size_t)nvh * 128 * 128 * sizeof(__half);
    size_t sz_oc  = (size_t)nvh * 32 * 128 * sizeof(__half);
    if (cudaMalloc(&ws.W, sz_128) != cudaSuccess) return false;
    cudaMalloc(&ws.U, sz_128); cudaMalloc(&ws.Q_dec, sz_128); cudaMalloc(&ws.K_dec, sz_128);
    cudaMalloc(&ws.M_intra, sz_32); cudaMalloc(&ws.S_f16, sz_st);
    cudaMalloc(&ws.Out_chunk, sz_oc); cudaMalloc(&ws.Delta_S, sz_st);
    cudaMalloc(&ws.chunk_dec, (size_t)NC * nvh * sizeof(float));
    ws.cap_S = S; ws.cap_nvh = nvh;
    return true;
}

#ifndef LUCY_NO_WMMA
__global__ void __launch_bounds__(128, 2)
sm70_gdn_wy_prep_chunk32_wmma_v2_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    __half* __restrict__ W_out,
    __half* __restrict__ U_out,
    __half* __restrict__ Q_dec_out,
    __half* __restrict__ K_dec_out,
    __half* __restrict__ M_intra_out,
    float* __restrict__ chunk_dec_out,
    int32_t S, int32_t num_k_heads, int32_t num_v_heads
) {
    using namespace nvcuda;
    constexpr int BT = 32;
    const int32_t vh = blockIdx.x, c_idx = blockIdx.y;
    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (vh >= num_v_heads) return;
    const int32_t rep = num_v_heads / num_k_heads;
    const int32_t kh = vh / rep;
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const int32_t t_base = c_idx * BT;

    __shared__ __half sh_q[BT][136];
    __shared__ __half sh_k[BT][136];
    __shared__ __half sh_v[BT][136];
    __shared__ float  sh_g[BT], sh_beta[BT], sh_expg[BT], sh_exp_glg[BT];
    __shared__ union {
        struct { float A[BT][BT]; float M[BT][BT]; } am;
        struct { __half Tw[BT][40]; __half Tu[BT][40]; float O[4][16][16]; } wu;
    } sm;

    if (wid == 0) {
        float de = fmaxf(__ldg(&decay_exp_buf[(size_t)(t_base + lane) * num_v_heads + vh]), 1e-12f);
        float lg = logf(de);
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float v = __shfl_up_sync(0xffffffffu, lg, off);
            if (lane >= off) lg += v;
        }
        float g_last = __shfl_sync(0xffffffffu, lg, 31);
        sh_g[lane] = lg;
        sh_expg[lane] = __expf(lg);
        sh_exp_glg[lane] = __expf(g_last - lg);
        sh_beta[lane] = __ldg(&beta_buf[(size_t)(t_base + lane) * num_v_heads + vh]);
        if (lane == 31) chunk_dec_out[(size_t)c_idx * num_v_heads + vh] = __expf(g_last);
    }
    const size_t blk_128 = ((size_t)c_idx * num_v_heads + vh) * BT * 128;
    const size_t blk_32  = ((size_t)c_idx * num_v_heads + vh) * BT * BT;

    for (int ti = wid; ti < BT; ti += 4) {
        const __half* qkv_t = qkv_out + (size_t)(t_base + ti) * conv_dim;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qkv_t + kh * 128 + lane * 4));
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(qkv_t + key_dim + kh * 128 + lane * 4));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(qkv_t + key_dim * 2 + vh * 128 + lane * 4));
        const __half2* hq = reinterpret_cast<const __half2*>(&qv);
        const __half2* hk = reinterpret_cast<const __half2*>(&kv);
        float2 q0 = __half22float2(hq[0]), q1 = __half22float2(hq[1]);
        float2 k0 = __half22float2(hk[0]), k1 = __half22float2(hk[1]);
        float qsq = warp_reduce_sum(q0.x*q0.x + q0.y*q0.y + q1.x*q1.x + q1.y*q1.y);
        float ksq = warp_reduce_sum(k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y);
        float qs = rsqrtf(qsq + 1e-6f) * 0.08838834764831845f;
        float ks = rsqrtf(ksq + 1e-6f);
        uint2 oq, ok;
        __half2* oqh = reinterpret_cast<__half2*>(&oq);
        __half2* okh = reinterpret_cast<__half2*>(&ok);
        oqh[0] = __floats2half2_rn(q0.x * qs, q0.y * qs); oqh[1] = __floats2half2_rn(q1.x * qs, q1.y * qs);
        okh[0] = __floats2half2_rn(k0.x * ks, k0.y * ks); okh[1] = __floats2half2_rn(k1.x * ks, k1.y * ks);
        *reinterpret_cast<uint2*>(&sh_q[ti][lane * 4]) = oq;
        *reinterpret_cast<uint2*>(&sh_k[ti][lane * 4]) = ok;
        *reinterpret_cast<uint2*>(&sh_v[ti][lane * 4]) = vv;
    }
    __syncthreads();

    for (int ti = wid; ti < BT; ti += 4) {
        float eg = sh_expg[ti], egl = sh_exp_glg[ti];
        uint2 qv = *reinterpret_cast<const uint2*>(&sh_q[ti][lane * 4]);
        uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[ti][lane * 4]);
        __half2* hq = reinterpret_cast<__half2*>(&qv);
        __half2* hk = reinterpret_cast<__half2*>(&kv);
        float2 q0 = __half22float2(hq[0]), q1 = __half22float2(hq[1]);
        float2 k0 = __half22float2(hk[0]), k1 = __half22float2(hk[1]);
        hq[0] = __floats2half2_rn(q0.x * eg, q0.y * eg);   hq[1] = __floats2half2_rn(q1.x * eg, q1.y * eg);
        hk[0] = __floats2half2_rn(k0.x * egl, k0.y * egl); hk[1] = __floats2half2_rn(k1.x * egl, k1.y * egl);
        *reinterpret_cast<uint2*>(Q_dec_out + blk_128 + ti * 128 + lane * 4) = qv;
        *reinterpret_cast<uint2*>(K_dec_out + blk_128 + ti * 128 + lane * 4) = kv;
    }

    const int wm = wid >> 1, wn = wid & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fqk, fkk;
    wmma::fill_fragment(fqk, 0.0f); wmma::fill_fragment(fkk, 0.0f);
    #pragma unroll
    for (int kd = 0; kd < 128; kd += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> faq, fak;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbk;
        wmma::load_matrix_sync(faq, &sh_q[wm * 16][kd], 136);
        wmma::load_matrix_sync(fak, &sh_k[wm * 16][kd], 136);
        wmma::load_matrix_sync(fbk, &sh_k[wn * 16][kd], 136);
        wmma::mma_sync(fqk, faq, fbk, fqk);
        wmma::mma_sync(fkk, fak, fbk, fkk);
    }
    wmma::store_matrix_sync(&sm.am.M[wm * 16][wn * 16], fqk, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.am.A[wm * 16][wn * 16], fkk, 32, wmma::mem_row_major);
    __syncthreads();

    for (int i = wid; i < BT; i += 4) {
        int j = lane;
        float gd = (j <= i) ? __expf(sh_g[i] - sh_g[j]) : 0.0f;
        float m_ij = (j <= i) ? (sm.am.M[i][j] * gd) : 0.0f;
        float a_ij = (j < i)  ? (sh_beta[i] * gd * sm.am.A[i][j]) : 0.0f;
        M_intra_out[blk_32 + i * BT + j] = __float2half(m_ij);
        sm.am.A[i][j] = a_ij;
    }
    __syncthreads();

    if (wid == 0) {
        for (int i = 0; i < BT; ++i) {
            float t_ij = (lane == i) ? 1.0f : 0.0f;
            if (lane < i) {
                float s = -sm.am.A[i][lane];
                for (int m = lane + 1; m < i; ++m) s = fmaf(-sm.am.A[i][m], sm.am.M[m][lane], s);
                t_ij = s;
            }
            sm.am.M[i][lane] = t_ij;
            __syncwarp();
        }
    }
    __syncthreads();

    float t_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) t_reg[ri] = sm.am.M[wid * 8 + ri][lane];
    __syncthreads();
    const float bj = sh_beta[lane];
    const float bjg = bj * sh_expg[lane];
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        int r = wid * 8 + ri;
        sm.wu.Tw[r][lane] = __float2half(t_reg[ri] * bjg);
        sm.wu.Tu[r][lane] = __float2half(t_reg[ri] * bj);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ftw0, ftw1, ftu0, ftu1;
    wmma::load_matrix_sync(ftw0, &sm.wu.Tw[wm * 16][0], 40);
    wmma::load_matrix_sync(ftw1, &sm.wu.Tw[wm * 16][16], 40);
    wmma::load_matrix_sync(ftu0, &sm.wu.Tu[wm * 16][0], 40);
    wmma::load_matrix_sync(ftu1, &sm.wu.Tu[wm * 16][16], 40);
    const int r_loc = lane >> 1, c0 = (lane & 1) << 3;
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        int d_off = (wn * 4 + db) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fw, fu;
        wmma::fill_fragment(fw, 0.0f); wmma::fill_fragment(fu, 0.0f);
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fbk0, fbk1, fbv0, fbv1;
        wmma::load_matrix_sync(fbk0, &sh_k[0][d_off], 136); wmma::load_matrix_sync(fbk1, &sh_k[16][d_off], 136);
        wmma::mma_sync(fw, ftw0, fbk0, fw); wmma::mma_sync(fw, ftw1, fbk1, fw);
        wmma::load_matrix_sync(fbv0, &sh_v[0][d_off], 136); wmma::load_matrix_sync(fbv1, &sh_v[16][d_off], 136);
        wmma::mma_sync(fu, ftu0, fbv0, fu); wmma::mma_sync(fu, ftu1, fbv1, fu);

        wmma::store_matrix_sync(&sm.wu.O[wid][0][0], fw, 16, wmma::mem_row_major);
        __syncwarp();
        uint4 ow; __half2* how = reinterpret_cast<__half2*>(&ow);
        #pragma unroll
        for (int j = 0; j < 4; ++j) how[j] = __floats2half2_rn(sm.wu.O[wid][r_loc][c0+j*2], sm.wu.O[wid][r_loc][c0+j*2+1]);
        *reinterpret_cast<uint4*>(W_out + blk_128 + (wm * 16 + r_loc) * 128 + d_off + c0) = ow;
        __syncwarp();

        wmma::store_matrix_sync(&sm.wu.O[wid][0][0], fu, 16, wmma::mem_row_major);
        __syncwarp();
        uint4 ou; __half2* hou = reinterpret_cast<__half2*>(&ou);
        #pragma unroll
        for (int j = 0; j < 4; ++j) hou[j] = __floats2half2_rn(sm.wu.O[wid][r_loc][c0+j*2], sm.wu.O[wid][r_loc][c0+j*2+1]);
        *reinterpret_cast<uint4*>(U_out + blk_128 + (wm * 16 + r_loc) * 128 + d_off + c0) = ou;
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128, 2)
sm70_gdn_wy_stage2_dv32_wmma_v2_kernel(
    const __half* __restrict__ W_all,
    const __half* __restrict__ U_all,
    const __half* __restrict__ Q_dec_all,
    const __half* __restrict__ K_dec_all,
    const __half* __restrict__ M_intra_all,
    const float* __restrict__ chunk_dec_all,
    float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    int32_t NC, int32_t num_v_heads
) {
    using namespace nvcuda;
    const int32_t vh = blockIdx.x, vblk = blockIdx.y, dv_base = vblk * 32;
    const int32_t tid = threadIdx.x, wid = tid >> 5, wm = wid >> 1, wn = wid & 1;
    if (vh >= num_v_heads) return;
    const int32_t v_dim = num_v_heads * 128;

    __shared__ float  sh_S32[128][32];
    __shared__ __half sh_S[128][32];
    __shared__ __half sh_X[32][128];
    __shared__ __half sh_V[32][32];
    __shared__ __half sh_M[32][32];
    __shared__ float  sh_O[4][16][16];

    float* gS = state_f32 + (size_t)vh * 128 * 128 + dv_base;
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        float v = gS[r * 128 + c];
        sh_S32[r][c] = v;
        sh_S[r][c] = __float2half(v);
    }
    __syncthreads();

    for (int32_t c = 0; c < NC; ++c) {
        const size_t off_128 = ((size_t)c * num_v_heads + vh) * 32 * 128;
        const size_t off_32  = ((size_t)c * num_v_heads + vh) * 32 * 32;
        const __half* Wc = W_all + off_128;
        const __half* Uc = U_all + off_128;
        const __half* Qc = Q_dec_all + off_128;
        const __half* Kc = K_dec_all + off_128;
        const __half* Mc = M_intra_all + off_32;
        const float dec = chunk_dec_all[(size_t)c * num_v_heads + vh];

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Wc + r * 128 + c8));
        }
        for (int idx = tid; idx < 32 * 4; idx += 128) {
            int r = idx >> 2, c8 = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&sh_V[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Uc + r * 128 + dv_base + c8));
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_X[wm * 16][k], 128);
            wmma::load_matrix_sync(fb, &sh_S[k][wn * 16], 32);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        wmma::store_matrix_sync(&sh_O[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r = idx >> 5, col = idx & 31;
            int w_id = ((r >> 4) << 1) | (col >> 4);
            sh_V[r][col] = __float2half(__half2float(sh_V[r][col]) - sh_O[w_id][r & 15][col & 15]);
        }
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Qc + r * 128 + c8));
        }
        for (int idx = tid; idx < 32 * 4; idx += 128) {
            int r = idx >> 2, c8 = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&sh_M[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Mc + r * 32 + c8));
        }
        __syncthreads();

        wmma::fill_fragment(fc, 0.0f);
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_X[wm * 16][k], 128);
            wmma::load_matrix_sync(fb, &sh_S[k][wn * 16], 32);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sh_M[wm * 16][k], 32);
            wmma::load_matrix_sync(fb, &sh_V[k][wn * 16], 32);
            wmma::mma_sync(fc, fa, fb, fc);
        }
        wmma::store_matrix_sync(&sh_O[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r = idx >> 5, col = idx & 31;
            int w_id = ((r >> 4) << 1) | (col >> 4);
            out_raw_f16[(size_t)(c * 32 + r) * v_dim + vh * 128 + dv_base + col] = __float2half(sh_O[w_id][r & 15][col & 15]);
        }
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4, c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&sh_X[r][c8]) = __ldg(reinterpret_cast<const uint4*>(Kc + r * 128 + c8));
        }
        __syncthreads();

        #pragma unroll
        for (int rb_step = 0; rb_step < 4; ++rb_step) {
            int rb = rb_step * 2 + wm;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sh_X[ks][rb * 16], 128);
                wmma::load_matrix_sync(fb, &sh_V[ks][wn * 16], 32);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(&sh_O[wid][0][0], fc, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                int r_loc = idx >> 5, col = idx & 31;
                int w_id = ((r_loc >> 4) << 1) | (col >> 4);
                int r_global = rb_step * 32 + r_loc;
                float v = fmaf(sh_S32[r_global][col], dec, sh_O[w_id][r_loc & 15][col & 15]);
                sh_S32[r_global][col] = v;
                sh_S[r_global][col] = __float2half(v);
            }
            __syncthreads();
        }
    }
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        gS[r * 128 + c] = sh_S32[r][c];
    }
}

template<bool SIGMOID_GATE>
__global__ void sm70_gdn_gated_rmsnorm_vec_v2_kernel(
    __half* __restrict__ out_f16, const __half* __restrict__ z_buf, const __half* __restrict__ norm_w,
    int32_t S, int32_t nvh
) {
    const int32_t vh = blockIdx.x;
    const int32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t t = blockIdx.y * 4 + wid;
    if (vh >= nvh || t >= S) return;
    const size_t off = ((size_t)t * nvh + vh) * 128 + lane * 4;
    uint2 ov = *reinterpret_cast<const uint2*>(out_f16 + off);
    uint2 zv = __ldg(reinterpret_cast<const uint2*>(z_buf + off));
    uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
    const __half2* ho = reinterpret_cast<const __half2*>(&ov);
    const __half2* hz = reinterpret_cast<const __half2*>(&zv);
    const __half2* hw = reinterpret_cast<const __half2*>(&wv);
    float2 o0 = __half22float2(ho[0]), o1 = __half22float2(ho[1]);
    float sq = warp_reduce_sum(o0.x*o0.x + o0.y*o0.y + o1.x*o1.x + o1.y*o1.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
    float2 z0 = __half22float2(hz[0]), z1 = __half22float2(hz[1]);
    float2 w0 = __half22float2(hw[0]), w1 = __half22float2(hw[1]);
    float g0x = SIGMOID_GATE ? (1.0f / (1.0f + __expf(-z0.x))) : (z0.x / (1.0f + __expf(-z0.x)));
    float g0y = SIGMOID_GATE ? (1.0f / (1.0f + __expf(-z0.y))) : (z0.y / (1.0f + __expf(-z0.y)));
    float g1x = SIGMOID_GATE ? (1.0f / (1.0f + __expf(-z1.x))) : (z1.x / (1.0f + __expf(-z1.x)));
    float g1y = SIGMOID_GATE ? (1.0f / (1.0f + __expf(-z1.y))) : (z1.y / (1.0f + __expf(-z1.y)));
    uint2 res; __half2* hr = reinterpret_cast<__half2*>(&res);
    hr[0] = __floats2half2_rn(o0.x * inv * w0.x * g0x, o0.y * inv * w0.y * g0y);
    hr[1] = __floats2half2_rn(o1.x * inv * w1.x * g1x, o1.y * inv * w1.y * g1y);
    *reinterpret_cast<uint2*>(out_f16 + off) = res;
}
static bool s_gdn_wy_v2_carve[8] = {};
#endif

static v100_status_t run_gdn_chunkwise_wy_tc(
    const __half* qkv_out, const __half* z_buf, const float* dec, const float* beta,
    const __half* norm_w, float* state_f32, __half* out_f16,
    int32_t S, int32_t nkh, int32_t nvh, bool sigmoid_gate, cudaStream_t cst
) {
    int dev = 0; cudaGetDevice(&dev); if (dev < 0 || dev >= 8) dev = 0;
    if (!ensure_wy_ws(dev, S, nvh)) return V100_ERR_CUDA;
    WyGdnWs& ws = g_wy_ws[dev];
    const int32_t NC = S / 32;

#ifndef LUCY_NO_WMMA
    if (!s_gdn_wy_v2_carve[dev]) {
        cudaFuncSetAttribute(sm70_gdn_wy_prep_chunk32_wmma_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(sm70_gdn_wy_stage2_dv32_wmma_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_gdn_wy_v2_carve[dev] = true;
    }
    sm70_gdn_wy_prep_chunk32_wmma_v2_kernel<<<dim3(nvh, NC), 128, 0, cst>>>(
        qkv_out, dec, beta, ws.W, ws.U, ws.Q_dec, ws.K_dec, ws.M_intra, ws.chunk_dec, S, nkh, nvh);
    sm70_gdn_wy_stage2_dv32_wmma_v2_kernel<<<dim3(nvh, 4), 128, 0, cst>>>(
        ws.W, ws.U, ws.Q_dec, ws.K_dec, ws.M_intra, ws.chunk_dec, state_f32, out_f16, NC, nvh);
    dim3 g_rn(nvh, (S + 3) / 4);
    if (sigmoid_gate) { sm70_gdn_gated_rmsnorm_vec_v2_kernel<true><<<g_rn, 128, 0, cst>>>(out_f16, z_buf, norm_w, S, nvh); } else { sm70_gdn_gated_rmsnorm_vec_v2_kernel<false><<<g_rn, 128, 0, cst>>>(out_f16, z_buf, norm_w, S, nvh); }
#else
    dim3 g_prep(nvh, NC);
    sm70_gdn_wy_prep_chunk32_kernel<<<g_prep, 128, 0, cst>>>(
        qkv_out, dec, beta, ws.W, ws.U, ws.Q_dec, ws.K_dec, ws.M_intra, ws.chunk_dec, S, nkh, nvh);
    dim3 g_rn(nvh, S);
    if (sigmoid_gate) { sm70_gdn_gated_rmsnorm_prefill_kernel<true><<<g_rn, 128, 0, cst>>>(out_f16, z_buf, norm_w, S, nvh); } else { sm70_gdn_gated_rmsnorm_prefill_kernel<false><<<g_rn, 128, 0, cst>>>(out_f16, z_buf, norm_w, S, nvh); }
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

__device__ __forceinline__ int32_t awq_gemm_shift(int32_t j) {

    static constexpr int32_t sh[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    return sh[j];
}

__global__ void sm70_qwen4_hc_group_rmsnorm_kernel(
    const __half* __restrict__ hyper_in,
    const __half* __restrict__ hc_norm_w,
    __half* __restrict__ hyper_normed,
    int32_t M, int32_t hc_count, int32_t H, float eps
) {
    int32_t s = blockIdx.x;
    int32_t m = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (s >= hc_count || m >= M) return;
    size_t off = ((size_t)m * hc_count + s) * H;
    const __half* x = hyper_in + off;
    const __half* w = hc_norm_w + (size_t)s * H;
    __half* y = hyper_normed + off;
    float ss = 0.0f;
    for (int32_t i = tid; i < H; i += blockDim.x) { float v = __half2float(x[i]); ss += v * v; }
    __shared__ float sb[8];
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sb[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (int k = 0; k < (blockDim.x >> 5); ++k) t += sb[k];
        sb[0] = rsqrtf(t / (float)H + eps);
    }
    __syncthreads();
    float inv = sb[0];
    for (int32_t i = tid; i < H; i += blockDim.x) {
        y[i] = __float2half(__half2float(x[i]) * inv * (1.0f + __half2float(w[i])));
    }
}

__global__ void sm70_qwen4_hc_mix_vec_u4_kernel(
    const __half* __restrict__ hyper_normed,
    const __half* __restrict__ mix_logits,
    __half* __restrict__ mixed_out,
    int32_t M, int32_t hc_count, int32_t H
) {
    const int32_t i8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    const int32_t m = blockIdx.y;
    if (i8 >= H || m >= M) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int32_t s = 0; s < hc_count; ++s) {
        const size_t off = ((size_t)m * hc_count + s) * H + i8;
        uint4 lv = __ldg(reinterpret_cast<const uint4*>(mix_logits + off));
        uint4 hv = __ldg(reinterpret_cast<const uint4*>(hyper_normed + off));
        const __half2* lh = reinterpret_cast<const __half2*>(&lv);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fl = __half22float2(lh[j]), fh = __half22float2(hh[j]);
            acc[j*2+0] += fh.x / (1.0f + __expf(-fl.x));
            acc[j*2+1] += fh.y / (1.0f + __expf(-fl.y));
        }
    }
    const float inv_hc = 1.0f / (float)hc_count;
    uint4 ov; __half2* oh = reinterpret_cast<__half2*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) oh[j] = __floats2half2_rn(acc[j*2+0] * inv_hc, acc[j*2+1] * inv_hc);
    *reinterpret_cast<uint4*>(mixed_out + (size_t)m * H + i8) = ov;
}

__global__ void sm70_qwen4_hc_inject_vec_u4_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inject_raw,
    int32_t M, int32_t hc_count, int32_t H
) {
    const int32_t i8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    const int32_t m = blockIdx.y;
    if (i8 >= H || m >= M) return;
    const float inv_hc = 1.0f / (float)hc_count;
    float iw[8];
    for (int32_t s = 0; s < hc_count; ++s) {
        float rw = __half2float(__ldg(&inject_raw[(size_t)m * hc_count + s])) * inv_hc;
        iw[s] = 2.0f / (1.0f + __expf(-rw));
    }
    uint4 bv = __ldg(reinterpret_cast<const uint4*>(block_out + (size_t)m * H + i8));
    const __half2* bh = reinterpret_cast<const __half2*>(&bv);
    float bo[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(bh[j]);
        bo[j*2+0] = f.x; bo[j*2+1] = f.y;
    }
    for (int32_t s = 0; s < hc_count; ++s) {
        const size_t off = ((size_t)m * hc_count + s) * H + i8;
        uint4 hv = *reinterpret_cast<const uint4*>(hyper_io + off);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        const float w = iw[s];
        uint4 ov; __half2* oh = reinterpret_cast<__half2*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __half22float2(hh[j]);
            oh[j] = __floats2half2_rn(fmaf(bo[j*2+0], w, fh.x), fmaf(bo[j*2+1], w, fh.y));
        }
        *reinterpret_cast<uint4*>(hyper_io + off) = ov;
    }
}

__global__ void sm70_qwen4_hc_mix_kernel(
    const __half* __restrict__ hyper_normed,
    const __half* __restrict__ mix_logits,
    __half* __restrict__ mixed_out,
    int32_t M, int32_t hc_count, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (i >= H || m >= M) return;
    float acc = 0.0f;
    for (int32_t s = 0; s < hc_count; ++s) {
        size_t off = ((size_t)m * hc_count + s) * H + i;
        float ml = __half2float(mix_logits[off]);
        float sw = 1.0f / (1.0f + expf(-ml));
        acc += sw * __half2float(hyper_normed[off]);
    }
    mixed_out[(size_t)m * H + i] = __float2half(acc / (float)hc_count);
}

__global__ void sm70_qwen4_hc_inject_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inject_raw,
    int32_t M, int32_t hc_count, int32_t H
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t m = blockIdx.y;
    if (i >= H || m >= M) return;
    float bo = __half2float(block_out[(size_t)m * H + i]);
    for (int32_t s = 0; s < hc_count; ++s) {
        float rw = __half2float(inject_raw[(size_t)m * hc_count + s]) / (float)hc_count;
        float iw = 2.0f / (1.0f + expf(-rw));
        size_t off = ((size_t)m * hc_count + s) * H + i;
        hyper_io[off] = __float2half(__half2float(hyper_io[off]) + bo * iw);
    }
}

__global__ void sm70_qwen4_router_top10_kernel(
    const __half* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M, int32_t num_experts
) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const __half* row = router_logits + (size_t)m * num_experts;
    __shared__ float s_val[512];
    __shared__ float s_red[8];
    int lane = tid & 31, wid = tid >> 5;

    float lv = -1e30f;
    for (int i = tid; i < num_experts; i += 256) {
        float v = __half2float(row[i]);
        s_val[i] = v;
        if (v > lv) lv = v;
    }
    for (int o = 16; o > 0; o >>= 1) lv = fmaxf(lv, __shfl_xor_sync(0xffffffffu, lv, o));
    if (lane == 0) s_red[wid] = lv;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        s_red[0] = mx;
    }
    __syncthreads();
    float max_v = s_red[0];

    float ls = 0.0f;
    for (int i = tid; i < num_experts; i += 256) {
        float e = expf(s_val[i] - max_v);
        s_val[i] = e;
        ls += e;
    }
    ls = warp_reduce_sum(ls);
    if (lane == 0) s_red[wid] = ls;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 1.0f / fmaxf(tot, 1e-12f);
    }
    __syncthreads();
    float inv_sum = s_red[0];
    for (int i = tid; i < num_experts; i += 256) s_val[i] *= inv_sum;
    __syncthreads();

    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ float s_tkw[10];
    __shared__ int32_t s_tki[10];
    for (int k = 0; k < 10; ++k) {
        float bv = -1.0f; int32_t bi = 0;
        for (int i = tid; i < num_experts; i += 256) {
            float v = s_val[i];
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
            s_tkw[k] = fbv; s_tki[k] = fbi; s_val[fbi] = -1.0f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float tsum = 0.0f;
        for (int k = 0; k < 10; ++k) tsum += s_tkw[k];
        float inv_t = 1.0f / fmaxf(tsum, 1e-12f);
        for (int k = 0; k < 10; ++k) {
            topk_ids[(size_t)m * 10 + k] = s_tki[k];
            topk_weights[(size_t)m * 10 + k] = s_tkw[k] * inv_t;
        }
    }
}

__global__ void sm70_awq_g32_expert_gemv_kernel(
    const __half* __restrict__ x_f16,
    const uint32_t* __restrict__ qweight,
    const uint32_t* __restrict__ qzeros,
    const __half* __restrict__ scales,
    __half* __restrict__ y_f16,
    int32_t K, int32_t N
) {
    int32_t n_pack = blockIdx.x * blockDim.y + threadIdx.y;
    int32_t lane = threadIdx.x;
    int32_t n_packs = N >> 3;
    if (n_pack >= n_packs) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    int32_t n_groups = K >> 5;
    for (int32_t g = lane; g < n_groups; g += 32) {
        uint32_t qz = __ldg(&qzeros[(size_t)g * n_packs + n_pack]);
        const __half* sc_ptr = scales + (size_t)g * N + (n_pack << 3);
        float sc[8], zp[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sc[j] = __half2float(__ldg(&sc_ptr[j]));
            zp[j] = (float)((qz >> awq_gemm_shift(j)) & 0xFu);
        }
        for (int32_t kk = 0; kk < 32; ++kk) {
            int32_t k_idx = (g << 5) + kk;
            float xv = __half2float(__ldg(&x_f16[k_idx]));
            uint32_t qw = __ldg(&qweight[(size_t)k_idx * n_packs + n_pack]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float q = (float)((qw >> awq_gemm_shift(j)) & 0xFu);
                acc[j] = fmaf(xv, (q - zp[j]) * sc[j], acc[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float s = warp_reduce_sum(acc[j]);
        if (lane == 0) y_f16[(n_pack << 3) + j] = __float2half(s);
    }
}

__global__ void sm70_qwen4_hc_group_rmsnorm_h2048_reg128_kernel(
    const __half* __restrict__ hyper_in, const __half* __restrict__ hc_norm_w, __half* __restrict__ hyper_normed,
    int32_t M, int32_t hc_count, float eps
) {
    const int32_t s = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    if (s >= hc_count || m >= M) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(hyper_in + ((size_t)m * hc_count + s) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_w + (size_t)s * 2048);
    uint4* y4 = reinterpret_cast<uint4*>(hyper_normed + ((size_t)m * hc_count + s) * 2048);
    uint4 xv0 = __ldg(&x4[tid]), xv1 = __ldg(&x4[tid + 128]);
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
    y4[tid] = ov0; y4[tid + 128] = ov1;
}

extern "C" {
v100_status_t v100_sm70_qwen4_hc_group_rmsnorm_f16(
    const void* hyper_in, const void* hc_norm_w, void* hyper_normed, int32_t M, int32_t hc_count, int32_t H, float eps, void* st
) {
    dim3 g(hc_count, M);
    if (H == 2048) {
        sm70_qwen4_hc_group_rmsnorm_h2048_reg128_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_in, (const __half*)hc_norm_w, (__half*)hyper_normed, M, hc_count, eps);
    } else {
        sm70_qwen4_hc_group_rmsnorm_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_in, (const __half*)hc_norm_w, (__half*)hyper_normed, M, hc_count, H, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_hc_mix_f16(
    const void* hyper_normed, const void* mix_logits, void* mixed_out, int32_t M, int32_t hc_count, int32_t H, void* st
) {
    if ((H & 7) == 0 && hc_count <= 8) {
        dim3 g(((H >> 3) + 255) / 256, M);
        sm70_qwen4_hc_mix_vec_u4_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_normed, (const __half*)mix_logits, (__half*)mixed_out, M, hc_count, H);
    } else {
        dim3 g((H + 255) / 256, M);
        sm70_qwen4_hc_mix_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)hyper_normed, (const __half*)mix_logits, (__half*)mixed_out, M, hc_count, H);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_hc_inject_f16(
    void* hyper_io, const void* block_out, const void* inject_raw, int32_t M, int32_t hc_count, int32_t H, void* st
) {
    if ((H & 7) == 0 && hc_count <= 8) {
        dim3 g(((H >> 3) + 255) / 256, M);
        sm70_qwen4_hc_inject_vec_u4_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (__half*)hyper_io, (const __half*)block_out, (const __half*)inject_raw, M, hc_count, H);
    } else {
        dim3 g((H + 255) / 256, M);
        sm70_qwen4_hc_inject_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
            (__half*)hyper_io, (const __half*)block_out, (const __half*)inject_raw, M, hc_count, H);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_qwen4_router_top10_f16(
    const void* router_logits, int32_t* topk_ids, float* topk_weights, int32_t M, int32_t num_experts, void* st
) {
    sm70_qwen4_router_top10_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)router_logits, topk_ids, topk_weights, M, num_experts);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_awq_g32_expert_gemv_f16(
    const void* x_f16, const uint32_t* qweight, const uint32_t* qzeros, const void* scales, void* y_f16, int32_t K, int32_t N, void* st
) {
    dim3 b(32, 4);
    dim3 g(((N >> 3) + 3) / 4);
    sm70_awq_g32_expert_gemv_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x_f16, qweight, qzeros, (const __half*)scales, (__half*)y_f16, K, N);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
#include "qwen4_exp_runtime.cuh"
#include "qwen4_moe_grouped_dp4a.cuh"
#include "qwen4_moe_w4a8_g128.cuh"
#define LUCY_V100_SM70_MONOLITHIC 1
#include "lucy_ptx_common.cuh"
#include "ds41_sm70.cuh"

#include "paged_kv_q8.cuh"
#include "lucy_v14_kernels.cuh"
#include "qwen4_moe_fitq_t5.cuh"
#include "qwen4_moe_lucy_vq.cuh"
#include "bmtp_kernels.cuh"
#include "nemochonk_sm70.cuh"
#include "muse_glimmer_sm70.cuh"
#include "vision_v155_sm70.cuh"
#include "quant_traits.cuh"
#include "quant_gemm_sm70.cuh"
#include "quant_gemm_sm60.cuh"
#include "quant_gemm_sm89.cuh"
#include "quant_gemm_sm121.cuh"
#include "quant_dispatch.cuh"
#include "paged_kv_v160.cuh"
