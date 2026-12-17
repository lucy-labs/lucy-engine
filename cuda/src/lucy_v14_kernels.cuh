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

__global__ void sm70_w8a16_hc_up_mix_2048_m1_fast_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out
) {
    __shared__ __half2 s_lr[128];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < 128) s_lr[tid] = reinterpret_cast<const __half2*>(hc_lr)[tid];
    __syncthreads();
    const int half_w = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int d = blockIdx.x * 8 + threadIdx.y * 2 + half_w;
    if (d >= 2048) return;
    uint4 xv0 = reinterpret_cast<const uint4*>(s_lr)[lane16 * 2];
    uint4 xv1 = reinterpret_cast<const uint4*>(s_lr)[lane16 * 2 + 1];
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    float2 fx[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { fx[j] = __half22float2(xh0[j]); fx[4 + j] = __half22float2(xh1[j]); }
    float mixed = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = (size_t)s * 2048 + d;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(up_w_i8 + row * 256) + lane16);
        uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 w0, w1; lucy_i8x4_to_h2x2(ws[j], w0, w1);
            float2 f0 = __half22float2(w0), f1 = __half22float2(w1);
            acc = fmaf(f0.x, fx[j * 2].x, fmaf(f0.y, fx[j * 2].y, acc));
            acc = fmaf(f1.x, fx[j * 2 + 1].x, fmaf(f1.y, fx[j * 2 + 1].y, acc));
        }
        acc += __shfl_down_sync(0xffffffffu, acc, 8, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 4, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 2, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 1, 16);
        if (lane16 == 0) {
            float a = acc * __half2float(__ldg(&up_w_sc[row]));
            float g = 1.0f / (1.0f + __expf(-a));
            mixed = fmaf(g, __half2float(hnorm[(size_t)s * 2048 + d]), mixed);
        }
    }
    if (lane16 == 0) mixed_out[d] = __float2half(mixed * 0.25f);
}

#ifndef LUCY_NO_WMMA
template <int TM>
__global__ void sm70_w8a16_hc_up_mix_2048_hmma_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out
) {
    using namespace nvcuda;
    __shared__ __half s_lr[16][264];
    __shared__ union {
        __half w[4][16][24];
        float c[4][16][16];
    } sm;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int d0 = blockIdx.x * 16;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int m = idx >> 5;
        int k8 = idx & 31;
        uint4 z = {0, 0, 0, 0};
        if (m < TM) z = __ldg(reinterpret_cast<const uint4*>(hc_lr + (size_t)m * 256) + k8);
        *reinterpret_cast<uint4*>(&s_lr[m][k8 * 8]) = z;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int s = wid;
    const size_t base_row = (size_t)s * 2048 + d0;
    const int r_loc = lane >> 1;
    const int c_half = (lane & 1) * 8;
    const int8_t* w_row = up_w_i8 + (base_row + r_loc) * 256 + c_half;
    for (int k0 = 0; k0 < 256; k0 += 16) {
        uint2 wi = __ldg(reinterpret_cast<const uint2*>(w_row + k0));
        __half2 h0, h1, h2, h3;
        lucy_i8x4_to_h2x2(wi.x, h0, h1);
        lucy_i8x4_to_h2x2(wi.y, h2, h3);
        __half2* dst = reinterpret_cast<__half2*>(&sm.w[s][r_loc][c_half]);
        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &s_lr[0][k0], 264);
        wmma::load_matrix_sync(fb, &sm.w[s][0][0], 24);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncwarp();
    }
    __syncthreads();
    wmma::store_matrix_sync(&sm.c[s][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < TM * 16; idx += 128) {
        int m = idx >> 4;
        int dl = idx & 15;
        int d = d0 + dl;
        float mixed = 0.0f;
        #pragma unroll
        for (int ss = 0; ss < 4; ++ss) {
            float sc = __half2float(__ldg(&up_w_sc[(size_t)ss * 2048 + d]));
            float a = sm.c[ss][m][dl] * sc;
            float g = 1.0f / (1.0f + __expf(-a));
            mixed = fmaf(g, __half2float(hnorm[((size_t)m * 4 + ss) * 2048 + d]), mixed);
        }
        mixed_out[(size_t)m * 2048 + d] = __float2half(mixed * 0.25f);
    }
}

__global__ void sm70_w8a16_hc_up_mix_2048_hmma_batch_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out,
    int32_t M
) {
    using namespace nvcuda;
    __shared__ __half s_lr[16][264];
    __shared__ union {
        __half w[4][16][24];
        float c[4][16][16];
    } sm;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int d0 = blockIdx.x * 16;
    const int m_base = blockIdx.y * 16;
    const int m_cnt = min(16, M - m_base);
    if (m_cnt <= 0) return;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int m = idx >> 5;
        int k8 = idx & 31;
        uint4 z = {0, 0, 0, 0};
        if (m < m_cnt) z = __ldg(reinterpret_cast<const uint4*>(hc_lr + (size_t)(m_base + m) * 256) + k8);
        *reinterpret_cast<uint4*>(&s_lr[m][k8 * 8]) = z;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int s = wid;
    const size_t base_row = (size_t)s * 2048 + d0;
    const int r_loc = lane >> 1;
    const int c_half = (lane & 1) * 8;
    const int8_t* w_row = up_w_i8 + (base_row + r_loc) * 256 + c_half;
    for (int k0 = 0; k0 < 256; k0 += 16) {
        uint2 wi = __ldg(reinterpret_cast<const uint2*>(w_row + k0));
        __half2 h0, h1, h2, h3;
        lucy_i8x4_to_h2x2(wi.x, h0, h1);
        lucy_i8x4_to_h2x2(wi.y, h2, h3);
        __half2* dst = reinterpret_cast<__half2*>(&sm.w[s][r_loc][c_half]);
        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &s_lr[0][k0], 264);
        wmma::load_matrix_sync(fb, &sm.w[s][0][0], 24);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncwarp();
    }
    __syncthreads();
    wmma::store_matrix_sync(&sm.c[s][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < m_cnt * 16; idx += 128) {
        int m = idx >> 4;
        int dl = idx & 15;
        int d = d0 + dl;
        float mixed = 0.0f;
        #pragma unroll
        for (int ss = 0; ss < 4; ++ss) {
            float sc = __half2float(__ldg(&up_w_sc[(size_t)ss * 2048 + d]));
            float a = sm.c[ss][m][dl] * sc;
            float g = 1.0f / (1.0f + __expf(-a));
            mixed = fmaf(g, __half2float(hnorm[((size_t)(m_base + m) * 4 + ss) * 2048 + d]), mixed);
        }
        mixed_out[(size_t)(m_base + m) * 2048 + d] = __float2half(mixed * 0.25f);
    }
}
#endif

template <int TM>
__global__ void sm70_w8a16_router_sk4_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    float* __restrict__ partial,
    int32_t K
) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int sk = blockIdx.y;
    if (row >= 256) return;
    const int lane = threadIdx.x;
    const int k16_tot = K >> 4;
    const int k_per = (k16_tot + 3) >> 2;
    const int k0 = sk * k_per;
    const int k1 = min(k16_tot, k0 + k_per);
    const uint4* w16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
#ifdef LUCY_TARGET_SM60
    for (int i = k0 + lane; i < k1; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        __half2 wh[8];
        sm60_i8x4_to_h2x2_div16(wv.x, wh[0], wh[1]);
        sm60_i8x4_to_h2x2_div16(wv.y, wh[2], wh[3]);
        sm60_i8x4_to_h2x2_div16(wv.z, wh[4], wh[5]);
        sm60_i8x4_to_h2x2_div16(wv.w, wh[6], wh[7]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)m * K) + (i << 1);
            acc[m] += sm60_hfma2_dot16(wh, xp);
        }
    }
    const float sc = __half2float(__ldg(&S[row])) * 16.0f;
#else
    for (int i = k0 + lane; i < k1; i += 32) {
        uint4 wv = __ldg(&w16[i]);
        uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        float2 fw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0, h1; lucy_i8x4_to_h2x2(ws[j], h0, h1);
            fw[j * 2 + 0] = __half22float2(h0);
            fw[j * 2 + 1] = __half22float2(h1);
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)m * K) + (i << 1);
            uint4 xv0 = __ldg(&xp[0]), xv1 = __ldg(&xp[1]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __half22float2(xh0[j]);
                acc[m] = fmaf(fx.x, fw[j].x, fmaf(fx.y, fw[j].y, acc[m]));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __half22float2(xh1[j]);
                acc[m] = fmaf(fx.x, fw[4 + j].x, fmaf(fx.y, fw[4 + j].y, acc[m]));
            }
        }
    }
    const float sc = __half2float(__ldg(&S[row]));
#endif
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) partial[(sk * TM + m) * 256 + row] = v;
    }
}

__global__ void sm70_router_reduce_topk256_sk4_kernel(
    const float* __restrict__ partial,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t M
) {
    const int m = blockIdx.x;
    const int e = threadIdx.x;
    if (m >= M) return;
    float v = partial[(0 * M + m) * 256 + e] + partial[(1 * M + m) * 256 + e]
            + partial[(2 * M + m) * 256 + e] + partial[(3 * M + m) * 256 + e];
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];
    const int lane = e & 31, wid = e >> 5;
    float mx = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float b = (lane < 8) ? s_red[lane] : -1e30f;
        for (int o = 4; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, o));
        if (lane == 0) s_red[0] = b;
    }
    __syncthreads();
    float p = expf(v - s_red[0]);
    float ps = warp_reduce_sum(p);
    if (lane == 0) s_red[wid] = ps;
    __syncthreads();
    if (wid == 0) {
        float b = (lane < 8) ? s_red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) b += __shfl_xor_sync(0xffffffffu, b, o);
        if (lane == 0) s_red[0] = 1.0f / fmaxf(b, 1e-12f);
    }
    __syncthreads();
    float my_p = p * s_red[0];
    float tkw[8]; int32_t tki[8]; float tsum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float bv = my_p; int32_t bi = e;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float wb = (lane < 8) ? s_red[lane] : -1.0f;
            int32_t wi = (lane < 8) ? s_idx[lane] : 999;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wb, o);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wb || (ov == wb && oi < wi)) { wb = ov; wi = oi; }
            }
            if (lane == 0) { s_red[0] = wb; s_idx[0] = wi; tkw[k] = wb; tki[k] = wi; tsum += wb; }
        }
        __syncthreads();
        if (e == s_idx[0]) my_p = -1.0f;
    }
    if (e == 0) {
        float inv = 1.0f / fmaxf(tsum, 1e-12f);
        for (int k = 0; k < 8; ++k) {
            topk_ids[(size_t)m * 8 + k] = tki[k];
            topk_w[(size_t)m * 8 + k] = tkw[k] * inv;
        }
    }
}


#ifndef LUCY_NO_WMMA
__global__ void __launch_bounds__(128, 6)
sm70_w8a16_router_wmma16_sk4_kernel(
    const __half* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    float* __restrict__ partial,
    int32_t M, int32_t K
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 16;
    const int sk = blockIdx.y;
    const int m0 = blockIdx.z * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int k_tiles = K >> 6;
    const int kt0 = (k_tiles * sk) >> 2;
    const int kt1 = (k_tiles * (sk + 1)) >> 2;
    __shared__ union {
        struct { __half A[16][72]; __half B[16][72]; } ab;
        float C[4][16][16];
    } sm;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const int a_m = tid >> 3, a_c = (tid & 7) << 3;
    const int b_r = tid >> 2, b_c = (tid & 3) << 4;
    const bool a_valid = (m0 + a_m) < M;
    const bool b_valid = (tid < 64) && ((n0 + b_r) < 256);
    const int8_t* w_row = W + (size_t)(n0 + b_r) * K + b_c;
    const __half* x_row = X + (size_t)(m0 + a_m) * K + a_c;
    if (kt0 < kt1) {
        uint4 xv = a_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        uint4 wv = b_valid ? __ldg(reinterpret_cast<const uint4*>(w_row + (kt0 << 6))) : make_uint4(0, 0, 0, 0);
        for (int kt = kt0; kt < kt1; ++kt) {
            *reinterpret_cast<uint4*>(&sm.ab.A[a_m][a_c]) = xv;
            if (tid < 64) {
                __half2 h[8];
                if (b_valid) {
                    lucy_i8x4_to_h2x2(wv.x, h[0], h[1]); lucy_i8x4_to_h2x2(wv.y, h[2], h[3]);
                    lucy_i8x4_to_h2x2(wv.z, h[4], h[5]); lucy_i8x4_to_h2x2(wv.w, h[6], h[7]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(0.0f, 0.0f);
                }
                __half2* bd = reinterpret_cast<__half2*>(&sm.ab.B[b_r][b_c]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) bd[j] = h[j];
            }
            __syncthreads();
            if (kt + 1 < kt1) {
                const int nk0 = (kt + 1) << 6;
                if (a_valid) xv = __ldg(reinterpret_cast<const uint4*>(x_row + nk0));
                if (b_valid) wv = __ldg(reinterpret_cast<const uint4*>(w_row + nk0));
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sm.ab.A[0][wid * 16], 72);
            wmma::load_matrix_sync(fb, &sm.ab.B[0][wid * 16], 72);
            wmma::mma_sync(fc, fa, fb, fc);
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int ml = idx >> 4; int c = idx & 15; int m = m0 + ml; int n = n0 + c;
        if (m < M && n < 256) {
            float v = (sm.C[0][ml][c] + sm.C[1][ml][c] + sm.C[2][ml][c] + sm.C[3][ml][c]) * __half2float(__ldg(&S[n]));
            partial[((size_t)sk * M + m) * 256 + n] = v;
        }
    }
}
#endif

static float* s_rtr_sk_buf[8] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
static float* get_rtr_sk_scratch(cudaStream_t cst) {
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (!s_rtr_sk_buf[dev]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cst, &cs);
        if (cs != cudaStreamCaptureStatusNone) return nullptr;
        if (cudaMalloc(&s_rtr_sk_buf[dev], 4 * 64 * 256 * sizeof(float)) != cudaSuccess) return nullptr;
    }
    return s_rtr_sk_buf[dev];
}

__global__ void sm70_df_tap_copy_kernel(
    const __half* __restrict__ src, __half* __restrict__ d_tap, int32_t M, int32_t tidx, int32_t H
) {
    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (m >= M) return;
    const int32_t h8 = H >> 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)m * H);
    uint4* dp = reinterpret_cast<uint4*>(d_tap + ((size_t)m * 5 + tidx) * H);
    for (int32_t i = tid; i < h8; i += 256) dp[i] = sp[i];
}

__global__ void sm70_qwen4_mtp_add_embed_batch_kernel(
    const __half* __restrict__ h4, const __half* __restrict__ e1, __half* __restrict__ out4, int32_t M, int32_t H
) {
    const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t m = blockIdx.y;
    if (m >= M || d >= H) return;
    float ev = __half2float(e1[(size_t)m * H + d]);
    const __half* hm = h4 + (size_t)m * 4 * H;
    __half* om = out4 + (size_t)m * 4 * H;
    #pragma unroll
    for (int s = 0; s < 4; ++s) om[(size_t)s * H + d] = __float2half(__half2float(hm[(size_t)s * H + d]) + ev);
}

template <int TM>
__global__ void sm70_w8a16_hc_up_mix_2048_multim_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out
) {
#ifdef LUCY_TARGET_SM60
    __shared__ __half2 s_lr[TM][128];
    const int tid = threadIdx.x + threadIdx.y * 32;
    const __half2* lr2 = reinterpret_cast<const __half2*>(hc_lr);
    for (int idx = tid; idx < TM * 128; idx += 128) {
        s_lr[idx >> 7][idx & 127] = __ldg(&lr2[idx]);
    }
    __syncthreads();
    const int d = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (d >= 2048) return;
    float mixed[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) mixed[m] = 0.0f;
    const int base2 = lane << 2;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = (size_t)s * 2048 + d;
        const uint2* w8 = reinterpret_cast<const uint2*>(up_w_i8 + row * 256);
        const float sc = __half2float(__ldg(&up_w_sc[row])) * 16.0f;
        uint2 wi = __ldg(&w8[lane]);
        __half2 wh0, wh1, wh2, wh3;
        sm60_i8x4_to_h2x2_div16(wi.x, wh0, wh1);
        sm60_i8x4_to_h2x2_div16(wi.y, wh2, wh3);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            __half2 h = __hmul2(wh0, s_lr[m][base2 + 0]);
            h = __hfma2(wh1, s_lr[m][base2 + 1], h);
            h = __hfma2(wh2, s_lr[m][base2 + 2], h);
            h = __hfma2(wh3, s_lr[m][base2 + 3], h);
            float2 hf = __half22float2(h);
            float a = warp_reduce_sum(hf.x + hf.y) * sc;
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
#else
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
#endif
}

#ifdef LUCY_TARGET_SM60
template <int BM>
__global__ void __launch_bounds__(256, 4)
sm60_w8a16_hc_up_mix_2048_tiled_kernel(
    const __half* __restrict__ hnorm,
    const __half* __restrict__ hc_lr,
    const int8_t* __restrict__ up_w_i8,
    const __half* __restrict__ up_w_sc,
    __half* __restrict__ mixed_out,
    int32_t M
) {
    __shared__ uint4 s_lr[BM][32];
    __shared__ float s_mix[BM][32];
    const int tk = threadIdx.x, td = threadIdx.y, tid = td * 8 + tk;
    const int m0 = blockIdx.y * BM, d0 = blockIdx.x * 32, d = d0 + td;
    const int m_lim = min(BM, M - m0);
    for (int idx = tid; idx < BM * 32; idx += 256) {
        int lm = idx >> 5, lk = idx & 31;
        s_lr[lm][lk] = (lm < m_lim)
            ? __ldg(reinterpret_cast<const uint4*>(hc_lr + (size_t)(m0 + lm) * 256) + lk)
            : make_uint4(0, 0, 0, 0);
        s_mix[lm][lk] = 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = (size_t)s * 2048 + d;
        const uint4* w16 = reinterpret_cast<const uint4*>(up_w_i8 + row * 256);
        uint4 wi0 = __ldg(&w16[tk]), wi1 = __ldg(&w16[8 + tk]);
        __half2 wa[8], wb[8];
        sm60_i8x4_to_h2x2_div16(wi0.x, wa[0], wa[1]); sm60_i8x4_to_h2x2_div16(wi0.y, wa[2], wa[3]);
        sm60_i8x4_to_h2x2_div16(wi0.z, wa[4], wa[5]); sm60_i8x4_to_h2x2_div16(wi0.w, wa[6], wa[7]);
        sm60_i8x4_to_h2x2_div16(wi1.x, wb[0], wb[1]); sm60_i8x4_to_h2x2_div16(wi1.y, wb[2], wb[3]);
        sm60_i8x4_to_h2x2_div16(wi1.z, wb[4], wb[5]); sm60_i8x4_to_h2x2_div16(wi1.w, wb[6], wb[7]);
        const float sc = __half2float(__ldg(&up_w_sc[row])) * 16.0f;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 x0 = s_lr[m][tk * 2 + 0], x1 = s_lr[m][tk * 2 + 1];
            uint4 x2 = s_lr[m][16 + tk * 2 + 0], x3 = s_lr[m][16 + tk * 2 + 1];
            const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
            const __half2* h2 = reinterpret_cast<const __half2*>(&x2);
            const __half2* h3 = reinterpret_cast<const __half2*>(&x3);
            __half2 acc = __hmul2(wa[0], h0[0]);
            acc = __hfma2(wa[1], h0[1], acc); acc = __hfma2(wa[2], h0[2], acc); acc = __hfma2(wa[3], h0[3], acc);
            acc = __hfma2(wa[4], h1[0], acc); acc = __hfma2(wa[5], h1[1], acc); acc = __hfma2(wa[6], h1[2], acc); acc = __hfma2(wa[7], h1[3], acc);
            acc = __hfma2(wb[0], h2[0], acc); acc = __hfma2(wb[1], h2[1], acc); acc = __hfma2(wb[2], h2[2], acc); acc = __hfma2(wb[3], h2[3], acc);
            acc = __hfma2(wb[4], h3[0], acc); acc = __hfma2(wb[5], h3[1], acc); acc = __hfma2(wb[6], h3[2], acc); acc = __hfma2(wb[7], h3[3], acc);
            float2 f = __half22float2(acc);
            float v = f.x + f.y;
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            if (tk == 0 && m < m_lim) {
                float g = 1.0f / (1.0f + __expf(-(v * sc)));
                s_mix[m][td] = fmaf(g, __half2float(__ldg(&hnorm[((size_t)(m0 + m) * 4 + s) * 2048 + d])), s_mix[m][td]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < BM * 32; idx += 256) {
        int lm = idx >> 5, ld = idx & 31;
        if (lm < m_lim) mixed_out[(size_t)(m0 + lm) * 2048 + (d0 + ld)] = __float2half(s_mix[lm][ld] * 0.25f);
    }
}
#endif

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
    if (M == 1) {
        sm70_w8a16_hc_up_mix_2048_m1_fast_kernel<<<256, b, 0, cst>>>(
            (const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#ifndef LUCY_NO_WMMA
    dim3 g(128, 1);
    switch (M) {
        case 2: sm70_w8a16_hc_up_mix_2048_hmma_kernel<2><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 3: sm70_w8a16_hc_up_mix_2048_hmma_kernel<3><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 4: sm70_w8a16_hc_up_mix_2048_hmma_kernel<4><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 5: sm70_w8a16_hc_up_mix_2048_hmma_kernel<5><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 6: sm70_w8a16_hc_up_mix_2048_hmma_kernel<6><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 7: sm70_w8a16_hc_up_mix_2048_hmma_kernel<7><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        case 8: sm70_w8a16_hc_up_mix_2048_hmma_kernel<8><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out); break;
        default:
            if (M >= 9 && M <= 64) {
                dim3 gb(128, (M + 15) >> 4);
                sm70_w8a16_hc_up_mix_2048_hmma_batch_kernel<<<gb, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out, M);
            } else return V100_ERR_CUDA;
            break;
    }
#else
    if (M <= 0) return V100_ERR_CUDA;
    dim3 g(2048 / 4, 1);
#ifdef LUCY_TARGET_SM60
    if (M == 4) {
        sm60_w8a16_hc_up_mix_2048_tiled_kernel<4><<<dim3(64, 1), dim3(8, 32), 0, cst>>>(
            (const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out, M);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M >= 5) {
        sm60_w8a16_hc_up_mix_2048_tiled_kernel<8><<<dim3(64, (M + 7) >> 3), dim3(8, 32), 0, cst>>>(
            (const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out, M);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M == 2) {
        sm70_w8a16_hc_up_mix_2048_multim_kernel<2><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out);
    } else if (M == 3) {
        sm70_w8a16_hc_up_mix_2048_multim_kernel<3><<<g, b, 0, cst>>>((const __half*)hnorm, (const __half*)hc_lr, (const int8_t*)up_i8, (const __half*)up_sc, (__half*)mixed_out);
    }
#else
    for (int32_t off = 0; off < M; off += 8) {
        int32_t sub = (M - off) > 8 ? 8 : (M - off);
        const __half* hn_p = (const __half*)hnorm + (size_t)off * 8192;
        const __half* lr_p = (const __half*)hc_lr + (size_t)off * 256;
        __half* mo_p = (__half*)mixed_out + (size_t)off * 2048;
        switch (sub) {
            case 1: sm70_w8a16_hc_up_mix_2048_m1_fast_kernel<<<256, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 2: sm70_w8a16_hc_up_mix_2048_multim_kernel<2><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 3: sm70_w8a16_hc_up_mix_2048_multim_kernel<3><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 4: sm70_w8a16_hc_up_mix_2048_multim_kernel<4><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 5: sm70_w8a16_hc_up_mix_2048_multim_kernel<5><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 6: sm70_w8a16_hc_up_mix_2048_multim_kernel<6><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 7: sm70_w8a16_hc_up_mix_2048_multim_kernel<7><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
            case 8: sm70_w8a16_hc_up_mix_2048_multim_kernel<8><<<g, b, 0, cst>>>(hn_p, lr_p, (const int8_t*)up_i8, (const __half*)up_sc, mo_p); break;
        }
    }
#endif
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_w8a16_router_topk256_f16(
    const void* x, const void* w_i8, const void* w_sc,
    int32_t* topk_ids, float* topk_w, int32_t M, int32_t K, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    float* part = get_rtr_sk_scratch(cst);
#ifndef LUCY_NO_WMMA
    if (part && M >= 9 && M <= 64 && (K & 63) == 0 && K >= 256) {
        dim3 g(16, 4, (M + 15) >> 4);
        sm70_w8a16_router_wmma16_sk4_kernel<<<g, 128, 0, cst>>>((const __half*)x, (const int8_t*)w_i8, (const __half*)w_sc, part, M, K);
        sm70_router_reduce_topk256_sk4_kernel<<<M, 256, 0, cst>>>(part, topk_ids, topk_w, M);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    if (!part || M <= 0 || (K & 15) != 0) return V100_ERR_CUDA;
    dim3 b(32, 4), g(64, 4);
#ifdef LUCY_TARGET_SM60
    for (int32_t off = 0; off < M; off += 16) {
        int32_t sub = (M - off) > 16 ? 16 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        switch (sub) {
            case 1: sm70_w8a16_router_sk4_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 2: sm70_w8a16_router_sk4_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 3: sm70_w8a16_router_sk4_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 4: sm70_w8a16_router_sk4_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 5: sm70_w8a16_router_sk4_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 6: sm70_w8a16_router_sk4_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 7: sm70_w8a16_router_sk4_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 8: sm70_w8a16_router_sk4_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 9: sm70_w8a16_router_sk4_kernel<9><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 10: sm70_w8a16_router_sk4_kernel<10><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 11: sm70_w8a16_router_sk4_kernel<11><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 12: sm70_w8a16_router_sk4_kernel<12><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 13: sm70_w8a16_router_sk4_kernel<13><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 14: sm70_w8a16_router_sk4_kernel<14><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 15: sm70_w8a16_router_sk4_kernel<15><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 16: sm70_w8a16_router_sk4_kernel<16><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
        }
        sm70_router_reduce_topk256_sk4_kernel<<<sub, 256, 0, cst>>>(part, topk_ids + (size_t)off * 8, topk_w + (size_t)off * 8, sub);
    }
#else
    for (int32_t off = 0; off < M; off += 8) {
        int32_t sub = (M - off) > 8 ? 8 : (M - off);
        const __half* xp = (const __half*)x + (size_t)off * K;
        switch (sub) {
            case 1: sm70_w8a16_router_sk4_kernel<1><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 2: sm70_w8a16_router_sk4_kernel<2><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 3: sm70_w8a16_router_sk4_kernel<3><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 4: sm70_w8a16_router_sk4_kernel<4><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 5: sm70_w8a16_router_sk4_kernel<5><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 6: sm70_w8a16_router_sk4_kernel<6><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 7: sm70_w8a16_router_sk4_kernel<7><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
            case 8: sm70_w8a16_router_sk4_kernel<8><<<g, b, 0, cst>>>(xp, (const int8_t*)w_i8, (const __half*)w_sc, part, K); break;
        }
        sm70_router_reduce_topk256_sk4_kernel<<<sub, 256, 0, cst>>>(part, topk_ids + (size_t)off * 8, topk_w + (size_t)off * 8, sub);
    }
#endif
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_df_tap_copy_f16(const void* src, void* d_tap, int32_t M, int32_t tidx, int32_t H, void* st) {
    if (M <= 0 || (H & 7) != 0) return V100_ERR_CUDA;
    sm70_df_tap_copy_kernel<<<M, 256, 0, static_cast<cudaStream_t>(st)>>>((const __half*)src, (__half*)d_tap, M, tidx, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_mtp_add_embed_batch_f16(const void* h4, const void* e1, void* out4, int32_t M, int32_t H, void* st) {
    if (M <= 0) return V100_OK;
    dim3 g((H + 255) / 256, M);
    sm70_qwen4_mtp_add_embed_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>((const __half*)h4, (const __half*)e1, (__half*)out4, M, H);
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

__global__ void sm70_dflash2_attn_dpos_hd128_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const __half* __restrict__ kn,
    const __half* __restrict__ vn,
    __half* __restrict__ out,
    int32_t B, const int32_t* __restrict__ d_meta, int32_t win,
    int32_t NH, int32_t NKV
) {
    const int32_t pos_start = d_meta[0];
    const int32_t C = d_meta[1];
    const int32_t lo = d_meta[2];
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t lane = threadIdx.x;
    const int32_t wid = threadIdx.y;
    if (b >= B || h >= NH) return;
    const int32_t kvh = h * NKV / NH;
    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)b * NH + h) * 128) + lane);
    const __half2* qh = reinterpret_cast<const __half2*>(&q2);
    const float2 qf0 = __half22float2(qh[0]);
    const float2 qf1 = __half22float2(qh[1]);
    const float scale = 0.08838834764831845f;
    float m_max = -1e30f, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int32_t q_pos = pos_start + b;
    const int32_t total = C + B;
    int32_t t0 = 0;
    if (C > 0 && q_pos - lo >= win) t0 = min(C, (q_pos - win + 1) - lo);
    for (int32_t t = t0 + wid; t < total; t += 8) {
        const __half* kp; const __half* vp;
        if (t < C) {
            int32_t k_pos = lo + t;
            kp = kc + ((size_t)k_pos * NKV + kvh) * 128;
            vp = vc + ((size_t)k_pos * NKV + kvh) * 128;
        } else {
            int32_t nb = t - C;
            kp = kn + ((size_t)nb * NKV + kvh) * 128;
            vp = vn + ((size_t)nb * NKV + kvh) * 128;
        }
        uint2 k2 = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
        uint2 v2 = __ldg(reinterpret_cast<const uint2*>(vp) + lane);
        const __half2* kh = reinterpret_cast<const __half2*>(&k2);
        const __half2* vh = reinterpret_cast<const __half2*>(&v2);
        float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
        float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
        float s = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * scale;
        float new_m = fmaxf(m_max, s);
        float alpha = __expf(m_max - new_m);
        float p = __expf(s - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);
        o0 = fmaf(o0, alpha, p * vf0.x);
        o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x);
        o3 = fmaf(o3, alpha, p * vf1.y);
        m_max = new_m;
    }
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    s_o[wid][lane * 4 + 0] = o0;
    s_o[wid][lane * 4 + 1] = o1;
    s_o[wid][lane * 4 + 2] = o2;
    s_o[wid][lane * 4 + 3] = o3;
    __syncthreads();
    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = __expf(s_m[w] - gm);
                gl = fmaf(s_l[w], sc, gl);
                f0 = fmaf(s_o[w][lane * 4 + 0], sc, f0);
                f1 = fmaf(s_o[w][lane * 4 + 1], sc, f1);
                f2 = fmaf(s_o[w][lane * 4 + 2], sc, f2);
                f3 = fmaf(s_o[w][lane * 4 + 3], sc, f3);
            }
        }
        float inv_l = 1.0f / fmaxf(gl, 1e-12f);
        uint2 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
        oh[0] = __floats2half2_rn(f0 * inv_l, f1 * inv_l);
        oh[1] = __floats2half2_rn(f2 * inv_l, f3 * inv_l);
        reinterpret_cast<uint2*>(out + ((size_t)b * NH + h) * 128)[lane] = ov;
    }
}

v100_status_t v100_sm70_dflash2_attn_dpos_f16(
    const void* q, const void* kc, const void* vc, const void* kn, const void* vn, void* out,
    int32_t B, const int32_t* d_meta, int32_t win, int32_t NH, int32_t NKV, int32_t HD, void* st
) {
    dim3 g(NH, B);
    if (HD == 128) {
        dim3 blk(32, 8);
        sm70_dflash2_attn_dpos_hd128_kernel<<<g, blk, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q, (const __half*)kc, (const __half*)vc, (const __half*)kn, (const __half*)vn, (__half*)out,
            B, d_meta, win, NH, NKV);
    } else {
        sm70_dflash2_attn_dpos_kernel<<<g, HD, 0, static_cast<cudaStream_t>(st)>>>(
            (const __half*)q, (const __half*)kc, (const __half*)vc, (const __half*)kn, (const __half*)vn, (__half*)out,
            B, d_meta, win, NH, NKV, HD);
    }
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
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
    __shared__ uint32_t s_seq;
#endif
    __shared__ float s_iw[512];
    const int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t seq = *d_ar_seq;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
        s_seq = seq;
#endif
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        *d_ar_seq = seq + 1;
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
    for (int i = tid; i < M * 4; i += blockDim.x) {
        float rw = __half2float(inject_raw[i]) * 0.25f;
        s_iw[i] = 2.0f / (1.0f + __expf(-rw));
    }
    __syncthreads();
    const int m_step = blockDim.x >> 8;
    const int m_off = tid >> 8;
    const int col = tid & 255;
    for (int m = m_off; m < M; m += m_step) {
        int32_t idx = m * 256 + col;
        uint4 acc_u;
        asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(acc_u.x), "=r"(acc_u.y), "=r"(acc_u.z), "=r"(acc_u.w) : "l"(reinterpret_cast<const uint4*>(peer_srcs[0]) + idx));
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        for (int p = 1; p < world_size; ++p) {
            uint4 pv;
            asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w) : "l"(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx));
            const __half2* ph = reinterpret_cast<const __half2*>(&pv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float iw = s_iw[m * 4 + s];
            uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2048) + col;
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
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 700)
    __syncthreads();
    if (tid == 0) {
        __threadfence_system(); sm60_st_wt_u32(local_flags + 2 + bank, s_seq); __threadfence_system();
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pdf = peer_done_flags[p] + bank;
            uint32_t v;
            do { v = sm60_ld_cv_u32(pdf); } while (v < s_seq); __threadfence_system();
        }
        *d_ar_seq = s_seq + 1;
    }
#else
    (void)peer_done_flags;
#endif
}

__global__ void sm70_p2p128_sync_only_graph_kernel(
    volatile uint32_t* __restrict__ local_flags,
    uint32_t* const* __restrict__ peer_flags,
    uint32_t* __restrict__ d_ar_seq,
    int32_t bank, int32_t rank, int32_t world_size
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (threadIdx.x == 0) {
        uint32_t seq = *d_ar_seq;
        *d_ar_seq = seq + 1;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t*)(local_flags + bank)), "r"(seq) : "memory");
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
            uint32_t* pf = peer_flags[p] + bank;
            uint32_t v;
            do { asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(pf) : "memory"); } while (v < seq);
        }
    }
#endif
}

__global__ void sm70_p2p128_hc_inject_2048_multiblk_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t world_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int col = threadIdx.x;
    float iw[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float rw = __half2float(__ldg(&inject_raw[m * 4 + s])) * 0.25f;
        iw[s] = 2.0f / (1.0f + __expf(-rw));
    }
    const int32_t idx = m * 256 + col;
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
        float w = iw[s];
        uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2048) + col;
        uint4 hv = *h_ptr;
        __half2* hh = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __half22float2(acc[i]);
            float2 hf = __half22float2(hh[i]);
            hh[i] = __floats2half2_rn(fmaf(bf.x, w, hf.x), fmaf(bf.y, w, hf.y));
        }
        *h_ptr = hv;
    }
}

__global__ void sm60_hc_inject_2048_smallm_pure_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t world_size
) {
    __shared__ float s_iw[512];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * 4; i += blockDim.x) {
        float rw = __half2float(inject_raw[i]) * 0.25f;
        s_iw[i] = 2.0f / (1.0f + expf(-rw));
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

__global__ void sm60_hc_inject_2048_smallm_localvram_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* __restrict__ local_vram,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t rank, int32_t world_size
) {
    __shared__ float s_iw[64];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * 4; i += blockDim.x) {
        float rw = __half2float(inject_raw[i]) * 0.25f;
        s_iw[i] = 2.0f / (1.0f + __expf(-rw));
    }
    __syncthreads();
    const uint4* lsrc = reinterpret_cast<const uint4*>(local_vram);
    for (int m = 0; m < M; ++m) {
        int32_t idx = m * 256 + tid;
        uint4 acc_u = __ldg(lsrc + idx);
        __half2* acc = reinterpret_cast<__half2*>(&acc_u);
        for (int p = 0; p < world_size; ++p) {
            if (p == rank) continue;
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

__global__ void sm60_hc_inject_2048_multiblk_localvram_kernel(
    __half* __restrict__ hyper_io,
    const __half* __restrict__ inject_raw,
    const __half* __restrict__ local_vram,
    const __half* const* __restrict__ peer_srcs,
    int32_t M, int32_t rank, int32_t world_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int col = threadIdx.x;
    float iw[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float rw = __half2float(__ldg(&inject_raw[m * 4 + s])) * 0.25f;
        iw[s] = 2.0f / (1.0f + __expf(-rw));
    }
    const int32_t idx = m * 256 + col;
    uint4 acc_u = __ldg(reinterpret_cast<const uint4*>(local_vram) + idx);
    __half2* acc = reinterpret_cast<__half2*>(&acc_u);
    for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        uint4 pv = sm60_ld_cv_u4(reinterpret_cast<const uint4*>(peer_srcs[p]) + idx);
        const __half2* ph = reinterpret_cast<const __half2*>(&pv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __hadd2(acc[i], ph[i]);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = iw[s];
        uint4* h_ptr = reinterpret_cast<uint4*>(hyper_io + ((size_t)m * 4 + s) * 2048) + col;
        uint4 hv = *h_ptr;
        __half2* hh = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __half22float2(acc[i]);
            float2 hf = __half22float2(hh[i]);
            hh[i] = __floats2half2_rn(fmaf(bf.x, w, hf.x), fmaf(bf.y, w, hf.y));
        }
        *h_ptr = hv;
    }
}

extern "C" {
v100_status_t v100_sm70_p2p128_hc_inject_2048_smallm_graph(
    void* hyper_io, const void* inject_raw,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t M, int32_t bank, int32_t rank, int32_t world_size, void* st
) {
    if (M <= 0) return V100_OK;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    const __half* const* srcs = reinterpret_cast<const __half* const*>(bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    if (world_size <= 1) {
        sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, 1);
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (g_lucy_ddio_mode) {
        if (lucy_can_use_stream_memops()) {
            (void)peer_done_flags; (void)d_ar_seq;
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
            if (M <= 3) {
                sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            } else {
                sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            }
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(20 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
        } else {
            sm60_ddio_graph_arrive_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
            if (M <= 3) {
                sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            } else {
                sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            }
            sm60_ddio_graph_done_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
        }
    } else {
        if (M >= 16) {
            sm70_p2p128_sync_only_graph_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
            sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>((__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
        } else {
            int nthreads = (M >= 4) ? 1024 : (M >= 2 ? 512 : 256);
            sm70_p2p128_hc_inject_2048_smallm_graph_kernel<<<1, nthreads, 0, cst>>>(
                (__half*)hyper_io, (const __half*)inject_raw, srcs, local_flags, peer_flags, peer_done_flags, d_ar_seq, M, bank, rank, world_size);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_p2p128_hc_inject_2048_vram_graph(
    void* hyper_io, const void* inject_raw,
    const void* local_vram,
    void* const* peer_srcs_bank0, void* const* peer_srcs_bank1,
    uint32_t* local_flags, uint32_t* const* peer_flags, uint32_t* const* peer_done_flags,
    uint32_t* d_ar_seq, int32_t M, int32_t bank, int32_t cyclic_slot,
    int32_t rank, int32_t world_size, void* st
) {
    if (M <= 0) return V100_OK;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    void* const* srcs_raw = (bank == 0 ? peer_srcs_bank0 : peer_srcs_bank1);
    const __half* const* srcs = reinterpret_cast<const __half* const*>(srcs_raw);
    if (world_size <= 1) {
        if (local_vram != nullptr) {
            sm60_hc_inject_2048_multiblk_localvram_kernel<<<M, 256, 0, cst>>>(
                (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, 0, 1);
        } else {
            sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                (__half*)hyper_io, (const __half*)inject_raw, srcs, M, 1);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (!g_lucy_ddio_mode) {
        return v100_sm70_p2p128_hc_inject_2048_smallm_graph(
            hyper_io, inject_raw, peer_srcs_bank0, peer_srcs_bank1,
            local_flags, peer_flags, peer_done_flags, d_ar_seq, M, bank, rank, world_size, st);
    }
    void* ps_host[4] = {nullptr, nullptr, nullptr, nullptr};
    sm60_lookup_peer_void_ptrs(srcs_raw, world_size, ps_host);
    const bool staged = (local_vram != nullptr && ps_host[rank] != nullptr && local_vram != ps_host[rank]);
    if (staged) {
        int st_blocks = (M > 32) ? 32 : M;
        sm60_ddio_stage_u4_kernel<<<st_blocks, 256, 0, cst>>>(
            (const __half*)local_vram, (__half*)ps_host[rank], M * 256);
    }
    if (lucy_can_use_stream_memops()) {
        (void)peer_done_flags; (void)d_ar_seq;
        CUdeviceptr pf[4] = {0};
        sm60_lookup_peer_ptrs(peer_flags, world_size, pf);
        if (cyclic_slot >= 0 && cyclic_slot < 4) {
            int clr = (cyclic_slot + 2) & 3;
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 24 + clr), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 24 + cyclic_slot), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(24 + cyclic_slot) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
            if (staged) {
                if (M <= 3) {
                    sm60_hc_inject_2048_smallm_localvram_kernel<<<1, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
                } else {
                    sm60_hc_inject_2048_multiblk_localvram_kernel<<<M, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
                }
            } else {
                if (M <= 3) {
                    sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
                } else {
                    sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
                }
            }
        } else {
            int ob = bank ^ 1;
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(16 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 16 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + ob), 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
            if (staged) {
                if (M <= 3) {
                    sm60_hc_inject_2048_smallm_localvram_kernel<<<1, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
                } else {
                    sm60_hc_inject_2048_multiblk_localvram_kernel<<<M, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
                }
            } else {
                if (M <= 3) {
                    sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
                } else {
                    sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                        (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
                }
            }
            cuStreamWriteValue32((CUstream)cst, (CUdeviceptr)(local_flags + 20 + bank), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
            for (int p = 0; p < world_size; ++p) {
                if (p == rank) continue;
                cuStreamWaitValue32((CUstream)cst, pf[p] + (size_t)(20 + bank) * sizeof(uint32_t), 1u, CU_STREAM_WAIT_VALUE_EQ);
            }
        }
    } else {
        sm60_ddio_graph_arrive_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
        if (staged) {
            if (M <= 3) {
                sm60_hc_inject_2048_smallm_localvram_kernel<<<1, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
            } else {
                sm60_hc_inject_2048_multiblk_localvram_kernel<<<M, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, (const __half*)local_vram, srcs, M, rank, world_size);
            }
        } else {
            if (M <= 3) {
                sm60_hc_inject_2048_smallm_pure_kernel<<<1, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            } else {
                sm70_p2p128_hc_inject_2048_multiblk_kernel<<<M, 256, 0, cst>>>(
                    (__half*)hyper_io, (const __half*)inject_raw, srcs, M, world_size);
            }
        }
        sm60_ddio_graph_done_wtcv_kernel<<<1, 32, 0, cst>>>(local_flags, peer_flags, d_ar_seq, bank, rank, world_size);
    }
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
#include "bdf_kernels.cuh"
