#pragma once
// v1.5.5 Shared Vision (Muse-Glimmer 50L Q4A/Q8S + Mistral 5 30L Pixtral BF16/FP16)
// & Lossless T>0 Top-64 Coverage Softmax Sum CUDA Kernels (SM70 V100 / SM60 P100)
#include "v100_sm70_abi.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>
#include <mutex>

static cublasHandle_t g_lucy_v155_cublas[16] = {};
static std::mutex g_lucy_v155_cublas_mu[16];

static v100_status_t lucy_v155_cublas_gemm_locked(
    const void* a_f16, const void* b_f16, void* c_out, cudaDataType_t c_type,
    int32_t M, int32_t N, int32_t K, int32_t accumulate, cudaStream_t st
) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return V100_ERR_CUDA;
    std::lock_guard<std::mutex> lk(g_lucy_v155_cublas_mu[dev]);
    if (!g_lucy_v155_cublas[dev]) {
        if (cublasCreate(&g_lucy_v155_cublas[dev]) != CUBLAS_STATUS_SUCCESS) {
            g_lucy_v155_cublas[dev] = nullptr;
            return V100_ERR_CUDA;
        }
#if !defined(LUCY_TARGET_SM60)
        cublasSetMathMode(g_lucy_v155_cublas[dev], CUBLAS_TENSOR_OP_MATH);
#endif
    }
    cublasHandle_t h = g_lucy_v155_cublas[dev];
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return V100_ERR_CUDA;
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
#if defined(LUCY_TARGET_SM60)
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
#else
    const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    cublasStatus_t cst = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        b_f16, CUDA_R_16F, K,
        a_f16, CUDA_R_16F, K,
        &beta,
        c_out, c_type, N,
        CUBLAS_COMPUTE_32F, algo
    );
    return (cst == CUBLAS_STATUS_SUCCESS) ? V100_OK : V100_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// 1. Lossless T>0 Top-64 coverage: per-row exp-sum in FP64 (1 block / row)
// ---------------------------------------------------------------------------
__global__ void sm70_mg_row_softmax_sum_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ row_max,
    int32_t row_max_stride,
    float* __restrict__ out_sum_exp,
    int32_t M, int32_t N, float inv_temp
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const float rmax = row_max[(size_t)m * (size_t)row_max_stride];
    if (!isfinite(rmax)) {
        if (tid == 0) out_sum_exp[m] = 0.0f;
        return;
    }
    const float* row = logits + (size_t)m * (size_t)N;
    double acc = 0.0;
    for (int32_t i = tid; i < N; i += blockDim.x) {
        float v = row[i];
        if (isfinite(v)) {
            double x = ((double)v - (double)rmax) * (double)inv_temp;
            if (x > -700.0) {
                acc += exp(x);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ double sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) out_sum_exp[m] = (float)tot;
    }
}

// ---------------------------------------------------------------------------
// 2. Vision weight dequantization (Muse-Glimmer int4_affine gs=32 & int8_sym gs=32)
// ---------------------------------------------------------------------------
__global__ void sm70_vis_deq_q4a_f16_kernel(
    const uint8_t* __restrict__ packed,
    const __half* __restrict__ scale,
    const __half* __restrict__ vmin,
    __half2* __restrict__ out_h2,
    int32_t N, int32_t K
) {
    const int32_t half_k = K >> 1;
    const int32_t n_grp = K >> 5;
    const size_t total = (size_t)N * (size_t)half_k;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int32_t row = (int32_t)(idx / (size_t)half_k);
        int32_t c2 = (int32_t)(idx - (size_t)row * (size_t)half_k);
        int32_t g = c2 >> 4; // (2*c2) / 32
        uint8_t p = packed[idx];
        float sc = __half2float(scale[(size_t)row * (size_t)n_grp + g]);
        float mn = __half2float(vmin[(size_t)row * (size_t)n_grp + g]);
        float w0 = (float)(p & 0x0Fu) * sc + mn;
        float w1 = (float)(p >> 4) * sc + mn;
        out_h2[idx] = __floats2half2_rn(w0, w1);
    }
}

__global__ void sm70_vis_deq_q8s_f16_kernel(
    const int8_t* __restrict__ weight,
    const __half* __restrict__ scale,
    __half* __restrict__ out,
    int32_t N, int32_t K
) {
    const int32_t n_grp = K >> 5;
    const size_t total = (size_t)N * (size_t)K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int32_t row = (int32_t)(idx / (size_t)K);
        int32_t col = (int32_t)(idx - (size_t)row * (size_t)K);
        float sc = __half2float(scale[(size_t)row * (size_t)n_grp + (col >> 5)]);
        out[idx] = __float2half((float)weight[idx] * sc);
    }
}

// ---------------------------------------------------------------------------
// 3. Vision Norms & Elementwise Ops
// ---------------------------------------------------------------------------
__global__ void sm70_vis_layernorm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ b,
    __half* __restrict__ y,
    int32_t M, int32_t D, float eps
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const __half* xr = x + (size_t)m * (size_t)D;
    __half* yr = y + (size_t)m * (size_t)D;

    float sum = 0.0f;
    for (int32_t i = tid; i < D; i += blockDim.x) sum += __half2float(xr[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = v / (float)D;
    }
    __syncthreads();
    const float mean = sm[0];
    __syncthreads();

    float vsq = 0.0f;
    for (int32_t i = tid; i < D; i += blockDim.x) {
        float d = __half2float(xr[i]) - mean;
        vsq += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vsq += __shfl_down_sync(0xFFFFFFFFu, vsq, off);
    if (lane == 0) sm[wid] = vsq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int32_t i = tid; i < D; i += blockDim.x) {
        float v = (__half2float(xr[i]) - mean) * inv;
        if (w) v *= __half2float(w[i]);
        if (b) v += __half2float(b[i]);
        yr[i] = __float2half(v);
    }
}

__global__ void sm70_vis_rmsnorm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t M, int32_t D, float eps
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const __half* xr = x + (size_t)m * (size_t)D;
    __half* yr = y + (size_t)m * (size_t)D;

    float ssq = 0.0f;
    for (int32_t i = tid; i < D; i += blockDim.x) {
        float v = __half2float(xr[i]);
        ssq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ssq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int32_t i = tid; i < D; i += blockDim.x) {
        float v = __half2float(xr[i]) * inv;
        if (w) v *= __half2float(w[i]);
        yr[i] = __float2half(v);
    }
}

__global__ void sm70_vis_add_bias_f16_kernel(
    __half* __restrict__ x, const __half* __restrict__ bias, int32_t M, int32_t D
) {
    size_t total = (size_t)M * (size_t)D;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int32_t col = (int32_t)(idx % (size_t)D);
        x[idx] = __float2half(__half2float(x[idx]) + __half2float(bias[col]));
    }
}

__global__ void sm70_vis_add_f16_kernel(__half* __restrict__ dst, const __half* __restrict__ src, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        dst[idx] = __float2half(__half2float(dst[idx]) + __half2float(src[idx]));
    }
}

__global__ void sm70_vis_gelu_f16_kernel(__half* __restrict__ x, int64_t n, int32_t tanh_approx) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float v = __half2float(x[idx]);
        float y;
        if (tanh_approx) {
            float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
            y = 0.5f * v * (1.0f + tanhf(inner));
        } else {
            y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
        x[idx] = __float2half(y);
    }
}

__global__ void sm70_vis_swiglu_f16_kernel(
    const __half* gate, const __half* __restrict__ up, __half* out, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float g = __half2float(gate[idx]);
        float u = __half2float(up[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[idx] = __float2half(g * sig * u);
    }
}

// ---------------------------------------------------------------------------
// 4. 2D RoPE (mode=0: half-split Muse-Glimmer; mode=1: interleaved Pixtral)
// ---------------------------------------------------------------------------
__global__ void sm70_vis_rope2d_f16_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const float* __restrict__ cos_f32, const float* __restrict__ sin_f32,
    int32_t S, int32_t n_heads, int32_t hd, int32_t mode
) {
    const int32_t s = blockIdx.x;
    const int32_t h = blockIdx.y;
    const int32_t i = threadIdx.x;
    const int32_t half_d = hd >> 1;
    if (s >= S || h >= n_heads || i >= half_d) return;
    const size_t base = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)hd;
    if (mode == 0) {
        const float c0 = cos_f32[(size_t)s * (size_t)hd + i];
        const float s0 = sin_f32[(size_t)s * (size_t)hd + i];
        const float c1 = cos_f32[(size_t)s * (size_t)hd + i + half_d];
        const float s1 = sin_f32[(size_t)s * (size_t)hd + i + half_d];
        float q0 = __half2float(q[base + i]);
        float q1 = __half2float(q[base + i + half_d]);
        q[base + i]          = __float2half(q0 * c0 - q1 * s0);
        q[base + i + half_d] = __float2half(q1 * c1 + q0 * s1);
        float k0 = __half2float(k[base + i]);
        float k1 = __half2float(k[base + i + half_d]);
        k[base + i]          = __float2half(k0 * c0 - k1 * s0);
        k[base + i + half_d] = __float2half(k1 * c1 + k0 * s1);
    } else {
        const float c = cos_f32[(size_t)s * (size_t)half_d + i];
        const float sn = sin_f32[(size_t)s * (size_t)half_d + i];
        const int32_t j = i << 1;
        float q0 = __half2float(q[base + j]);
        float q1 = __half2float(q[base + j + 1]);
        q[base + j]     = __float2half(q0 * c - q1 * sn);
        q[base + j + 1] = __float2half(q0 * sn + q1 * c);
        float k0 = __half2float(k[base + j]);
        float k1 = __half2float(k[base + j + 1]);
        k[base + j]     = __float2half(k0 * c - k1 * sn);
        k[base + j + 1] = __float2half(k0 * sn + k1 * c);
    }
}

// ---------------------------------------------------------------------------
// 5. Bidirectional Varlen Attention (supports hd <= 128, e.g. 96 & 128)
// ---------------------------------------------------------------------------
__global__ void sm70_vis_varlen_attn_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    int32_t n_segs, int32_t S, int32_t n_heads, int32_t hd, float scale
) {
    const int32_t qi = blockIdx.x;
    const int32_t h  = blockIdx.y;
    if (qi >= S || h >= n_heads) return;

    // Locate segment [seg_s, seg_e) containing qi
    int32_t lo = 0, hi = n_segs - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= qi) lo = mid + 1;
        else hi = mid;
    }
    const int32_t seg_s = cu_seqlens[lo];
    const int32_t seg_e = cu_seqlens[lo + 1];

    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const size_t q_off = ((size_t)qi * (size_t)n_heads + (size_t)h) * (size_t)hd;

    float qv[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int32_t d = lane + e * 32;
        qv[e] = (d < hd) ? (__half2float(q[q_off + d]) * scale) : 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    for (int32_t ki = seg_s + wid; ki < seg_e; ki += 4) {
        const size_t kv_off = ((size_t)ki * (size_t)n_heads + (size_t)h) * (size_t)hd;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int32_t d = lane + e * 32;
            if (d < hd) dot += qv[e] * __half2float(__ldg(&k[kv_off + d]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float new_m = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - new_m) : 0.0f;
        float p = __expf(dot - new_m);
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int32_t d = lane + e * 32;
            if (d < hd) {
                acc[e] = acc[e] * alpha + p * __half2float(__ldg(&v[kv_off + d]));
            }
        }
        m_w = new_m;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int32_t d = lane + e * 32;
        if (d < hd) sm_acc[wid][d] = acc[e];
    }
    __syncthreads();

    if (tid < hd) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float L = 0.0f;
        float A = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                L += sm_l[w] * sc;
                A += sm_acc[w][tid] * sc;
            }
        }
        out[q_off + tid] = __float2half((L > 0.0f) ? (A / L) : 0.0f);
    }
}

// ---------------------------------------------------------------------------
// 6. Gather / 2x2 Spatial Patch Merge / Scatter
// ---------------------------------------------------------------------------
__global__ void sm70_vis_gather_rows_f16_kernel(
    const __half* __restrict__ src, const int32_t* __restrict__ indices,
    __half* __restrict__ dst, int32_t n_rows, int32_t D
) {
    const int32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const int32_t src_r = indices[r];
    const __half* sr = src + (size_t)src_r * (size_t)D;
    __half* dr = dst + (size_t)r * (size_t)D;
    for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
        dr[d] = sr[d];
    }
}

__global__ void sm70_vis_scatter_rows_f16_kernel(
    __half* __restrict__ dst, const __half* __restrict__ src,
    const int32_t* __restrict__ dst_rows, int32_t n_rows, int32_t D
) {
    const int32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const int32_t dst_r = dst_rows[r];
    if (dst_r < 0) return;
    const __half* sr = src + (size_t)r * (size_t)D;
    __half* dr = dst + (size_t)dst_r * (size_t)D;
    for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
        dr[d] = sr[d];
    }
}

__global__ void sm70_vis_patch_merge_2x2_f16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int32_t gh, int32_t gw, int32_t D
) {
    const int32_t mb_h = gh >> 1;
    const int32_t mb_w = gw >> 1;
    const int32_t b = blockIdx.x;
    if (b >= mb_h * mb_w) return;
    const int32_t bh = b / mb_w;
    const int32_t bw = b - bh * mb_w;
    const __half* r00 = src + ((size_t)(bh * 2 + 0) * (size_t)gw + (size_t)(bw * 2 + 0)) * (size_t)D;
    const __half* r01 = src + ((size_t)(bh * 2 + 0) * (size_t)gw + (size_t)(bw * 2 + 1)) * (size_t)D;
    const __half* r10 = src + ((size_t)(bh * 2 + 1) * (size_t)gw + (size_t)(bw * 2 + 0)) * (size_t)D;
    const __half* r11 = src + ((size_t)(bh * 2 + 1) * (size_t)gw + (size_t)(bw * 2 + 1)) * (size_t)D;
    __half* out = dst + (size_t)b * (size_t)(D * 4);
    for (int32_t c = threadIdx.x; c < D; c += blockDim.x) {
        out[c * 4 + 0] = r00[c];
        out[c * 4 + 1] = r01[c];
        out[c * 4 + 2] = r10[c];
        out[c * 4 + 3] = r11[c];
    }
}

// ---------------------------------------------------------------------------
// 3b. FP32 Residual Stream Norms & Helpers (prevents BF16 ViT >65504 FP16 overflow)
// ---------------------------------------------------------------------------
__global__ void sm70_vis_layernorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ b,
    __half* __restrict__ y,
    int32_t M, int32_t D, float eps
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const float* xr = x + (size_t)m * (size_t)D;
    __half* yr = y + (size_t)m * (size_t)D;

    double sum = 0.0;
    for (int32_t i = tid; i < D; i += blockDim.x) sum += (double)xr[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ double sm[8];
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = v / (double)D;
    }
    __syncthreads();
    const double mean = sm[0];
    __syncthreads();

    double vsq = 0.0;
    for (int32_t i = tid; i < D; i += blockDim.x) {
        double d = (double)xr[i] - mean;
        vsq += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vsq += __shfl_down_sync(0xFFFFFFFFu, vsq, off);
    if (lane == 0) sm[wid] = vsq;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = rsqrt(v / (double)D + (double)eps);
    }
    __syncthreads();
    const float mean_f = (float)mean;
    const float inv = (float)sm[0];
    for (int32_t i = tid; i < D; i += blockDim.x) {
        float v = (xr[i] - mean_f) * inv;
        if (w) v *= __half2float(w[i]);
        if (b) v += __half2float(b[i]);
        yr[i] = __float2half(v);
    }
}

__global__ void sm70_vis_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t M, int32_t D, float eps
) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = threadIdx.x;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const float* xr = x + (size_t)m * (size_t)D;
    __half* yr = y + (size_t)m * (size_t)D;

    double ssq = 0.0;
    for (int32_t i = tid; i < D; i += blockDim.x) {
        double v = (double)xr[i];
        ssq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
    __shared__ double sm[8];
    if (lane == 0) sm[wid] = ssq;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm[0] = rsqrt(v / (double)D + (double)eps);
    }
    __syncthreads();
    const float inv = (float)sm[0];
    for (int32_t i = tid; i < D; i += blockDim.x) {
        float v = xr[i] * inv;
        if (w) v *= __half2float(w[i]);
        yr[i] = __float2half(v);
    }
}

__global__ void sm70_vis_add_bias_f32_kernel(
    float* __restrict__ x, const __half* __restrict__ bias, int32_t M, int32_t D
) {
    size_t total = (size_t)M * (size_t)D;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int32_t col = (int32_t)(idx % (size_t)D);
        x[idx] += __half2float(bias[col]);
    }
}

__global__ void sm70_vis_add_f16_to_f32_kernel(float* __restrict__ dst, const __half* __restrict__ src, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) dst[idx] += __half2float(src[idx]);
}

__global__ void sm70_v155_vis_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) dst[idx] = __half2float(src[idx]);
}

__global__ void sm70_vis_gather_rows_f32_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ indices,
    float* __restrict__ dst, int32_t n_rows, int32_t D
) {
    const int32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const int32_t src_r = indices[r];
    const float* sr = src + (size_t)src_r * (size_t)D;
    float* dr = dst + (size_t)r * (size_t)D;
    for (int32_t d = threadIdx.x; d < D; d += blockDim.x) dr[d] = sr[d];
}


__global__ void sm70_vis_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (; idx < n; idx += stride) dst[idx] += src[idx];
}

extern "C" {

v100_status_t v100_sm70_vis_gemm_f16_to_f32(
    const void* a_f16, const void* b_f16, float* c_f32,
    int32_t M, int32_t N, int32_t K, int32_t accumulate, void* st
) {
    if (!a_f16 || !b_f16 || !c_f32 || M <= 0 || N <= 0 || K <= 0)
        return V100_ERR_INVALID_ARG;
    return lucy_v155_cublas_gemm_locked(
        a_f16, b_f16, c_f32, CUDA_R_32F, M, N, K, accumulate, static_cast<cudaStream_t>(st)
    );
}

v100_status_t v100_sm70_vis_layernorm_f32_to_f16(
    const float* x_f32, const void* w_f16, const void* b_f16,
    void* y_f16, int32_t M, int32_t D, float eps, void* st
) {
    if (!x_f32 || !y_f16 || M <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_vis_layernorm_f32_to_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_f32, static_cast<const __half*>(w_f16), static_cast<const __half*>(b_f16),
        static_cast<__half*>(y_f16), M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_rmsnorm_f32_to_f16(
    const float* x_f32, const void* w_f16, void* y_f16,
    int32_t M, int32_t D, float eps, void* st
) {
    if (!x_f32 || !y_f16 || M <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_vis_rmsnorm_f32_to_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_f32, static_cast<const __half*>(w_f16), static_cast<__half*>(y_f16), M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_add_bias_f32(
    float* x_f32, const void* bias_f16, int32_t M, int32_t D, void* st
) {
    if (!x_f32 || !bias_f16 || M <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    size_t total = (size_t)M * (size_t)D;
    int blocks = (int)(((total + 255) / 256) < 4096 ? ((total + 255) / 256) : 4096);
    sm70_vis_add_bias_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        x_f32, static_cast<const __half*>(bias_f16), M, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_add_f16_to_f32(float* dst_f32, const void* src_f16, int64_t n, void* st) {
    if (!dst_f32 || !src_f16 || n <= 0) return V100_ERR_INVALID_ARG;
    int blocks = (int)(((n + 255) / 256) < 4096 ? ((n + 255) / 256) : 4096);
    sm70_vis_add_f16_to_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        dst_f32, static_cast<const __half*>(src_f16), n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_f16_to_f32(const void* src_f16, float* dst_f32, int64_t n, void* st) {
    if (!src_f16 || !dst_f32 || n <= 0) return V100_ERR_INVALID_ARG;
    int blocks = (int)(((n + 255) / 256) < 4096 ? ((n + 255) / 256) : 4096);
    sm70_v155_vis_f16_to_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(src_f16), dst_f32, n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_gather_rows_f32(
    const float* src_f32, const int32_t* indices, float* dst_f32,
    int32_t n_rows, int32_t D, void* st
) {
    if (!src_f32 || !indices || !dst_f32 || n_rows <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_vis_gather_rows_f32_kernel<<<n_rows, 256, 0, static_cast<cudaStream_t>(st)>>>(
        src_f32, indices, dst_f32, n_rows, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_mg_row_softmax_sum_f32(
    const float* logits_f32, const float* row_max_f32, int32_t row_max_stride,
    float* out_sum_exp_f32, int32_t M, int32_t N, float inv_temp, void* st
) {
    if (!logits_f32 || !row_max_f32 || !out_sum_exp_f32 || M <= 0 || N <= 0 || row_max_stride <= 0 || !(inv_temp > 0.0f) || !isfinite(inv_temp))
        return V100_ERR_INVALID_ARG;
    sm70_mg_row_softmax_sum_f32_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        logits_f32, row_max_f32, row_max_stride, out_sum_exp_f32, M, N, inv_temp);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_gemm_f16(
    const void* a_f16, const void* b_f16, void* c_f16,
    int32_t M, int32_t N, int32_t K, int32_t accumulate, void* st
) {
    if (!a_f16 || !b_f16 || !c_f16 || M <= 0 || N <= 0 || K <= 0)
        return V100_ERR_INVALID_ARG;
    return lucy_v155_cublas_gemm_locked(
        a_f16, b_f16, c_f16, CUDA_R_16F, M, N, K, accumulate, static_cast<cudaStream_t>(st)
    );
}

v100_status_t v100_sm70_vis_deq_q4a_f16(
    const uint8_t* packed, const void* scale_f16, const void* min_f16,
    void* out_f16, int32_t N, int32_t K, void* st
) {
    if (!packed || !scale_f16 || !min_f16 || !out_f16 || N <= 0 || K <= 0 || (K & 31) != 0)
        return V100_ERR_INVALID_ARG;
    size_t total = (size_t)N * (size_t)(K >> 1);
    int blocks = (int)(((total + 255) / 256) < 4096 ? ((total + 255) / 256) : 4096);
    sm70_vis_deq_q4a_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        packed, static_cast<const __half*>(scale_f16), static_cast<const __half*>(min_f16),
        static_cast<__half2*>(out_f16), N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_deq_q8s_f16(
    const int8_t* weight_i8, const void* scale_f16,
    void* out_f16, int32_t N, int32_t K, void* st
) {
    if (!weight_i8 || !scale_f16 || !out_f16 || N <= 0 || K <= 0 || (K & 31) != 0)
        return V100_ERR_INVALID_ARG;
    size_t total = (size_t)N * (size_t)K;
    int blocks = (int)(((total + 255) / 256) < 4096 ? ((total + 255) / 256) : 4096);
    sm70_vis_deq_q8s_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        weight_i8, static_cast<const __half*>(scale_f16), static_cast<__half*>(out_f16), N, K);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_layernorm_f16(
    const void* x_f16, const void* w_f16, const void* b_f16,
    void* y_f16, int32_t M, int32_t D, float eps, void* st
) {
    if (!x_f16 || !y_f16 || M <= 0 || D <= 0)
        return V100_ERR_INVALID_ARG;
    sm70_vis_layernorm_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(x_f16), static_cast<const __half*>(w_f16),
        static_cast<const __half*>(b_f16), static_cast<__half*>(y_f16), M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_rmsnorm_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t D, float eps, void* st
) {
    if (!x_f16 || !y_f16 || M <= 0 || D <= 0)
        return V100_ERR_INVALID_ARG;
    sm70_vis_rmsnorm_f16_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(x_f16), static_cast<const __half*>(w_f16),
        static_cast<__half*>(y_f16), M, D, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_add_bias_f16(
    void* x_f16, const void* bias_f16, int32_t M, int32_t D, void* st
) {
    if (!x_f16 || !bias_f16 || M <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    size_t total = (size_t)M * (size_t)D;
    int blocks = (int)(((total + 255) / 256) < 4096 ? ((total + 255) / 256) : 4096);
    sm70_vis_add_bias_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(x_f16), static_cast<const __half*>(bias_f16), M, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_add_f16(void* dst_f16, const void* src_f16, int64_t n, void* st) {
    if (!dst_f16 || !src_f16 || n <= 0) return V100_ERR_INVALID_ARG;
    int blocks = (int)(((n + 255) / 256) < 4096 ? ((n + 255) / 256) : 4096);
    sm70_vis_add_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(dst_f16), static_cast<const __half*>(src_f16), n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_gelu_f16(void* x_f16, int64_t n, int32_t tanh_approx, void* st) {
    if (!x_f16 || n <= 0) return V100_ERR_INVALID_ARG;
    int blocks = (int)(((n + 255) / 256) < 4096 ? ((n + 255) / 256) : 4096);
    sm70_vis_gelu_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(x_f16), n, tanh_approx);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_swiglu_f16(
    const void* gate_f16, const void* up_f16, void* out_f16, int64_t n, void* st
) {
    if (!gate_f16 || !up_f16 || !out_f16 || n <= 0) return V100_ERR_INVALID_ARG;
    int64_t nb = 1 + (n - 1) / 256;
    int blocks = (int)(nb < 4096 ? nb : 4096);
    sm70_vis_swiglu_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(gate_f16), static_cast<const __half*>(up_f16),
        static_cast<__half*>(out_f16), n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_rope2d_f16(
    void* q_f16, void* k_f16, const float* cos_f32, const float* sin_f32,
    int32_t S, int32_t n_heads, int32_t hd, int32_t mode, void* st
) {
    if (!q_f16 || !k_f16 || !cos_f32 || !sin_f32 || S <= 0 || n_heads <= 0 || n_heads > 65535 || hd <= 0 || (hd & 1) != 0 || hd > 256)
        return V100_ERR_INVALID_ARG;
    dim3 g(S, n_heads);
    sm70_vis_rope2d_f16_kernel<<<g, hd >> 1, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(q_f16), static_cast<__half*>(k_f16),
        cos_f32, sin_f32, S, n_heads, hd, mode);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_varlen_attn_f16(
    const void* q_f16, const void* k_f16, const void* v_f16, void* out_f16,
    const int32_t* cu_seqlens, int32_t n_segs, int32_t S, int32_t n_heads, int32_t hd,
    float scale, void* st
) {
    if (!q_f16 || !k_f16 || !v_f16 || !out_f16 || !cu_seqlens || n_segs <= 0 || S <= 0 || n_heads <= 0 || n_heads > 65535 || hd <= 0 || hd > 128)
        return V100_ERR_INVALID_ARG;
    dim3 g(S, n_heads);
    sm70_vis_varlen_attn_f16_kernel<<<g, 128, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(q_f16), static_cast<const __half*>(k_f16),
        static_cast<const __half*>(v_f16), static_cast<__half*>(out_f16),
        cu_seqlens, n_segs, S, n_heads, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_gather_rows_f16(
    const void* src_f16, const int32_t* indices, void* dst_f16,
    int32_t n_rows, int32_t D, void* st
) {
    if (!src_f16 || !indices || !dst_f16 || n_rows <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_vis_gather_rows_f16_kernel<<<n_rows, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(src_f16), indices, static_cast<__half*>(dst_f16), n_rows, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_scatter_rows_f16(
    void* dst_f16, const void* src_f16, const int32_t* dst_rows,
    int32_t n_rows, int32_t D, void* st
) {
    if (!dst_f16 || !src_f16 || !dst_rows || n_rows <= 0 || D <= 0) return V100_ERR_INVALID_ARG;
    sm70_vis_scatter_rows_f16_kernel<<<n_rows, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<__half*>(dst_f16), static_cast<const __half*>(src_f16), dst_rows, n_rows, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_vis_patch_merge_2x2_f16(
    const void* src_f16, void* dst_f16, int32_t gh, int32_t gw, int32_t D, void* st
) {
    if (!src_f16 || !dst_f16 || gh <= 0 || gw <= 0 || (gh & 1) != 0 || (gw & 1) != 0 || D <= 0)
        return V100_ERR_INVALID_ARG;
    int32_t n_blocks = (gh >> 1) * (gw >> 1);
    sm70_vis_patch_merge_2x2_f16_kernel<<<n_blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        static_cast<const __half*>(src_f16), static_cast<__half*>(dst_f16), gh, gw, D);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}


v100_status_t v100_sm70_vis_add_f32(
    float* dst_f32, const float* src_f32, int64_t n, void* st
) {
    if (n < 0) return V100_ERR_INVALID_ARG;
    if (n == 0) return V100_OK;
    const int64_t max_elems = (int64_t)(0x7FFFFFFFFFFFFFFFULL / sizeof(float));
    if (n > max_elems) return V100_ERR_INVALID_ARG;
    if (!dst_f32 || !src_f32) return V100_ERR_INVALID_ARG;
    if ((((uintptr_t)dst_f32 | (uintptr_t)src_f32) & 3u) != 0u) return V100_ERR_INVALID_ARG;
    int64_t blks = 1 + (n - 1) / 256;
    int grid = (int)(blks < 4096 ? blks : 4096);
    sm70_vis_add_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(st)>>>(dst_f32, src_f32, (uint64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
} // extern "C"
