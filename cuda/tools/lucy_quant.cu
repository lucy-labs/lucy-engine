#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "cb256_data.h"

__device__ __constant__ float c_fp8_lut[256];
__device__ __constant__ float c_cb256_x[256];
__device__ __constant__ float c_cb256_y[256];
__device__ __constant__ float c_cb256_n[256];

static bool g_inited[8] = {false};

static void ensure_init(int dev) {
    cudaSetDevice(dev);
    if (g_inited[dev]) return;
    float h_fp8[256];
    for (int v = 0; v < 256; ++v) {
        float sg = (v & 0x80) ? -1.0f : 1.0f;
        int ex = (v >> 3) & 0xF;
        int mn = v & 0x7;
        if (ex == 15 && mn == 7) h_fp8[v] = 0.0f;
        else if (ex == 0) h_fp8[v] = sg * (mn / 8.0f) * powf(2.0f, -6.0f);
        else h_fp8[v] = sg * (1.0f + mn / 8.0f) * powf(2.0f, (float)(ex - 7));
    }
    float cx[256], cy[256], cn[256];
    for (int i = 0; i < 256; ++i) {
        cx[i] = LUCY_CB256_F32[i][0];
        cy[i] = LUCY_CB256_F32[i][1];
        cn[i] = cx[i] * cx[i] + cy[i] * cy[i];
    }
    cudaMemcpyToSymbol(c_fp8_lut, h_fp8, sizeof(h_fp8));
    cudaMemcpyToSymbol(c_cb256_x, cx, sizeof(cx));
    cudaMemcpyToSymbol(c_cb256_y, cy, sizeof(cy));
    cudaMemcpyToSymbol(c_cb256_n, cn, sizeof(cn));
    g_inited[dev] = true;
}

__device__ __forceinline__ void fwht64_warp(float& a, float& b) {
    float t0 = a + b, t1 = a - b;
    a = t0; b = t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float oa = __shfl_xor_sync(0xffffffff, a, mask);
        float ob = __shfl_xor_sync(0xffffffff, b, mask);
        int neg = (threadIdx.x & mask) ? 1 : 0;
        a = neg ? (oa - a) : (a + oa);
        b = neg ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__global__ void fp8_dequant_r64_kernel(
    const uint8_t* __restrict__ fp8_w,
    const float* __restrict__ sc_inv,
    float* __restrict__ out_r64,
    int E, int N, int K
) {
    int chunks_per_row = K >> 6;
    int64_t cid = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    int64_t total_chunks = (int64_t)E * N * chunks_per_row;
    if (cid >= total_chunks) return;
    int ch = (int)(cid % chunks_per_row);
    int64_t row_global = cid / chunks_per_row;
    int r = (int)(row_global % N);
    int e = (int)(row_global / N);
    int sn = N >> 7, sk = K >> 7;
    float sc = sc_inv[((int64_t)e * sn + (r >> 7)) * sk + (ch >> 1)];
    int lane = threadIdx.x;
    int64_t base = row_global * K + (ch << 6) + (lane << 1);
    float a = c_fp8_lut[fp8_w[base]] * sc;
    float b = c_fp8_lut[fp8_w[base + 1]] * sc;
    fwht64_warp(a, b);
    out_r64[base] = a;
    out_r64[base + 1] = b;
}

__global__ void quant_lq5_kernel(
    const float* __restrict__ w_r64,
    uint8_t* __restrict__ out_lvq,
    double* __restrict__ stats,
    int64_t num_groups
) {
    int64_t gid = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (gid >= num_groups) return;
    int lane = threadIdx.x;
    const float* g = w_r64 + (gid << 7) + (lane << 2);
    float w0 = g[0], w1 = g[1], w2 = g[2], w3 = g[3];
    float amax = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));

    const float alphas[9] = {0.72f, 0.78f, 0.84f, 0.88f, 0.92f, 0.95f, 0.98f, 1.00f, 1.03f};
    float best_err = 1e30f;
    __half best_h = __float2half(1e-7f);
    for (int ai = 0; ai < 9; ++ai) {
        __half sh = __float2half(fmaxf(amax * alphas[ai] / 15.0f, 1e-7f));
        float sc = __half2float(sh);
        float inv = 1.0f / sc;
        int q0 = min(max((int)rintf(w0 * inv) + 16, 0), 31);
        int q1 = min(max((int)rintf(w1 * inv) + 16, 0), 31);
        int q2 = min(max((int)rintf(w2 * inv) + 16, 0), 31);
        int q3 = min(max((int)rintf(w3 * inv) + 16, 0), 31);
        float e0 = w0 - (q0 - 16) * sc;
        float e1 = w1 - (q1 - 16) * sc;
        float e2 = w2 - (q2 - 16) * sc;
        float e3 = w3 - (q3 - 16) * sc;
        float err = e0*e0 + e1*e1 + e2*e2 + e3*e3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            err += __shfl_xor_sync(0xffffffff, err, off);
        if (err < best_err) { best_err = err; best_h = sh; }
    }
    float sc = __half2float(best_h);
    float inv = 1.0f / sc;
    int q0 = min(max((int)rintf(w0 * inv) + 16, 0), 31);
    int q1 = min(max((int)rintf(w1 * inv) + 16, 0), 31);
    int q2 = min(max((int)rintf(w2 * inv) + 16, 0), 31);
    int q3 = min(max((int)rintf(w3 * inv) + 16, 0), 31);

    uint8_t* dst = out_lvq + gid * 82;
    uint16_t lo4 = (uint16_t)((q0 & 0xF) | ((q1 & 0xF) << 4) | ((q2 & 0xF) << 8) | ((q3 & 0xF) << 12));
    reinterpret_cast<uint16_t*>(dst)[lane] = lo4;
    uint32_t hi_nib = ((q0 >> 4) & 1) | (((q1 >> 4) & 1) << 1) | (((q2 >> 4) & 1) << 2) | (((q3 >> 4) & 1) << 3);
    uint32_t peer_nib = __shfl_xor_sync(0xffffffff, hi_nib, 1);
    if ((lane & 1) == 0) {
        dst[64 + (lane >> 1)] = (uint8_t)(hi_nib | (peer_nib << 4));
    }
    if (lane == 0) {
        *reinterpret_cast<__half*>(dst + 80) = best_h;
    }
    if (stats) {
        float s2 = w0*w0 + w1*w1 + w2*w2 + w3*w3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xffffffff, s2, off);
        if (lane == 0) {
            atomicAdd(&stats[0], (double)s2);
            atomicAdd(&stats[1], (double)best_err);
        }
    }
}

__global__ void quant_l2d4_kernel(
    const float* __restrict__ w_r64,
    uint8_t* __restrict__ out_lvq,
    double* __restrict__ stats,
    int64_t num_groups
) {
    __shared__ float sx[256], sy[256], sn[256];
    int tid = threadIdx.y * 32 + threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.y * 32) {
        sx[i] = c_cb256_x[i]; sy[i] = c_cb256_y[i]; sn[i] = c_cb256_n[i];
    }
    __syncthreads();

    int64_t gid = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (gid >= num_groups) return;
    int lane = threadIdx.x;
    const float* g = w_r64 + (gid << 7) + (lane << 2);
    float w0 = g[0], w1 = g[1], w2 = g[2], w3 = g[3];
    float s2 = w0*w0 + w1*w1 + w2*w2 + w3*w3;
    float sum2 = s2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum2 += __shfl_xor_sync(0xffffffff, sum2, off);
    float rms = sqrtf(sum2 / 128.0f);

    const float alphas[7] = {0.82f, 0.88f, 0.94f, 1.00f, 1.06f, 1.12f, 1.18f};
    float best_err = 1e30f;
    __half best_h = __float2half(1e-7f);
    uint8_t best_i0 = 0, best_i1 = 0;

    for (int ai = 0; ai < 7; ++ai) {
        __half sh = __float2half(fmaxf(rms * alphas[ai], 1e-7f));
        float sc = __half2float(sh);
        float inv = 1.0f / sc;
        float z0 = w0 * inv, z1 = w1 * inv;
        float z2 = w2 * inv, z3 = w3 * inv;
        float bd0 = 1e30f, bd1 = 1e30f;
        int bi0 = 0, bi1 = 0;
        #pragma unroll 4
        for (int k = 0; k < 256; ++k) {
            float cx = sx[k], cy = sy[k], cn = sn[k];
            float d0 = cn - 2.0f * (z0 * cx + z1 * cy);
            float d1 = cn - 2.0f * (z2 * cx + z3 * cy);
            if (d0 < bd0) { bd0 = d0; bi0 = k; }
            if (d1 < bd1) { bd1 = d1; bi1 = k; }
        }
        float e0 = w0 - sx[bi0] * sc, e1 = w1 - sy[bi0] * sc;
        float e2 = w2 - sx[bi1] * sc, e3 = w3 - sy[bi1] * sc;
        float err = e0*e0 + e1*e1 + e2*e2 + e3*e3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            err += __shfl_xor_sync(0xffffffff, err, off);
        if (err < best_err) {
            best_err = err; best_h = sh;
            best_i0 = (uint8_t)bi0; best_i1 = (uint8_t)bi1;
        }
    }
    uint8_t* dst = out_lvq + gid * 66;
    reinterpret_cast<uint16_t*>(dst)[lane] = (uint16_t)best_i0 | ((uint16_t)best_i1 << 8);
    if (lane == 0) {
        *reinterpret_cast<__half*>(dst + 64) = best_h;
    }
    if (stats && lane == 0) {
        atomicAdd(&stats[0], (double)sum2);
        atomicAdd(&stats[1], (double)best_err);
    }
}

extern "C" {
int lucy_quant_get_cb256_bytes(uint8_t* out_1024b) {
    memcpy(out_1024b, LUCY_CB256_F16_BITS, 1024);
    return 0;
}

int lucy_quant_fp8_tensor_gpu(
    int dev, int profile,
    const uint8_t* h_fp8, const float* h_sc_inv,
    uint8_t* h_out_lvq,
    int E, int N, int K,
    double* out_sig2, double* out_err2
) {
    ensure_init(dev);
    int64_t n_elem = (int64_t)E * N * K;
    int64_t n_sc = (int64_t)E * (N >> 7) * (K >> 7);
    int64_t n_grp = n_elem >> 7;
    int bpg = (profile == 1) ? 82 : 66;
    int64_t out_bytes = n_grp * bpg;

    static uint8_t* d_fp8 = nullptr; static int64_t cap_fp8 = 0;
    static float* d_sc = nullptr;    static int64_t cap_sc = 0;
    static float* d_r64 = nullptr;   static int64_t cap_r64 = 0;
    static uint8_t* d_out = nullptr; static int64_t cap_out = 0;
    static double* d_stats = nullptr;

    if (n_elem > cap_fp8) { if (d_fp8) cudaFree(d_fp8); cudaMalloc(&d_fp8, n_elem); cap_fp8 = n_elem; }
    if (n_sc > cap_sc) { if (d_sc) cudaFree(d_sc); cudaMalloc(&d_sc, n_sc * sizeof(float)); cap_sc = n_sc; }
    if (n_elem > cap_r64) { if (d_r64) cudaFree(d_r64); cudaMalloc(&d_r64, n_elem * sizeof(float)); cap_r64 = n_elem; }
    if (out_bytes > cap_out) { if (d_out) cudaFree(d_out); cudaMalloc(&d_out, out_bytes); cap_out = out_bytes; }
    if (!d_stats) cudaMalloc(&d_stats, 2 * sizeof(double));

    cudaMemcpy(d_fp8, h_fp8, n_elem, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc_inv, n_sc * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_stats, 0, 2 * sizeof(double));

    dim3 blk(32, 4);
    int64_t total_chunks = (int64_t)E * N * (K >> 6);
    fp8_dequant_r64_kernel<<<(int)((total_chunks + 3) / 4), blk>>>(d_fp8, d_sc, d_r64, E, N, K);

    int grid_q = (int)((n_grp + 3) / 4);
    if (profile == 1) quant_lq5_kernel<<<grid_q, blk>>>(d_r64, d_out, d_stats, n_grp);
    else quant_l2d4_kernel<<<grid_q, blk>>>(d_r64, d_out, d_stats, n_grp);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "CUDA ERR: %s\n", cudaGetErrorString(err)); return -1; }
    cudaMemcpy(h_out_lvq, d_out, out_bytes, cudaMemcpyDeviceToHost);
    double h_st[2] = {0.0, 0.0};
    cudaMemcpy(h_st, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    if (out_sig2) *out_sig2 = h_st[0];
    if (out_err2) *out_err2 = h_st[1];
    return 0;
}
}
