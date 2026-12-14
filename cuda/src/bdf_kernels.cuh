#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

__global__ void sm70_bdf_rmsnorm_f16_to_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int32_t B, int32_t H, float eps
) {
    int32_t b = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (b >= B) return;
    const __half* xr = x + (size_t)b * H;
    __half* yr = y + (size_t)b * H;
    float sq = 0.0f;
    for (int32_t d = tid; d < H; d += 256) {
        float v = __half2float(xr[d]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    for (int32_t d = tid; d < H; d += 256) {
        yr[d] = __float2half(__half2float(xr[d]) * inv * __half2float(w[d]));
    }
}

__global__ void sm70_bdf_t1_prep_f16_kernel(
    const float* __restrict__ h_f32,
    const __half* __restrict__ mtp_hid,
    const __half* __restrict__ norm1,
    const __half* __restrict__ norm2,
    __half* __restrict__ cat_out,
    int32_t C_loc, int32_t B_blk, int32_t H, float eps
) {
    int32_t which = blockIdx.x;
    int32_t bi = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (bi >= C_loc) return;
    float sq = 0.0f;
    if (which == 0) {
        const float* xr = h_f32 + ((size_t)bi * B_blk + 1) * H;
        for (int32_t d = tid; d < H; d += 256) {
            float v = xr[d];
            sq += v * v;
        }
    } else {
        const __half* xr = mtp_hid + (size_t)bi * H;
        for (int32_t d = tid; d < H; d += 256) {
            float v = __half2float(xr[d]);
            sq += v * v;
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    if (which == 0) {
        const float* xr = h_f32 + ((size_t)bi * B_blk + 1) * H;
        __half* yr = cat_out + (size_t)bi * 2 * H;
        for (int32_t d = tid; d < H; d += 256) {
            yr[d] = __float2half(xr[d] * inv * __half2float(norm1[d]));
        }
    } else {
        const __half* xr = mtp_hid + (size_t)bi * H;
        __half* yr = cat_out + (size_t)bi * 2 * H + H;
        for (int32_t d = tid; d < H; d += 256) {
            yr[d] = __float2half(__half2float(xr[d]) * inv * __half2float(norm2[d]));
        }
    }
}

__global__ void sm70_bdf_t1_add_f16_to_f32_kernel(
    float* __restrict__ h_f32,
    const __half* __restrict__ delta,
    int32_t C_loc, int32_t B_blk, int32_t H
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t bi = blockIdx.y;
    if (bi >= C_loc || d >= H) return;
    float v = __half2float(delta[(size_t)bi * H + d]);
    if (isfinite(v)) h_f32[((size_t)bi * B_blk + 1) * H + d] += v;
}

__global__ void sm70_bdf_dyn_conv_f16_to_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dyn,
    const __half* __restrict__ base,
    __half* __restrict__ out,
    int32_t C_loc, int32_t B_blk, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y;
    if (row >= C_loc * B_blk || d >= H) return;
    int32_t b_loc = row % B_blk;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const __half* drow = dyn + (size_t)row * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + __half2float(drow[g]);
    float acc = k0 * __half2float(x[(size_t)row * H + d]);
    if (b_loc > 0) {
        float k1 = __half2float(base[H + d]) + __half2float(drow[groups + g]);
        acc = fmaf(k1, __half2float(x[(size_t)(row - 1) * H + d]), acc);
    }
    out[(size_t)row * H + d] = __float2half(acc);
}

__global__ void sm70_bdf_dyn_conv_f16_add_f32_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ dyn,
    const __half* __restrict__ base,
    float* __restrict__ residual_io,
    int32_t C_loc, int32_t B_blk, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off
) {
    int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t row = blockIdx.y;
    if (row >= C_loc * B_blk || d >= H) return;
    int32_t b_loc = row % B_blk;
    int32_t groups = H / gs;
    int32_t g = d / gs;
    const __half* drow = dyn + (size_t)row * dyn_stride + dyn_off;
    float k0 = __half2float(base[d]) + __half2float(drow[g]);
    float acc = k0 * __half2float(x[(size_t)row * H + d]);
    if (b_loc > 0) {
        float k1 = __half2float(base[H + d]) + __half2float(drow[groups + g]);
        acc = fmaf(k1, __half2float(x[(size_t)(row - 1) * H + d]), acc);
    }
    if (isfinite(acc)) residual_io[(size_t)row * H + d] += acc;
}

__global__ void sm70_bdf_qk_norm_rope_batch_kernel(
    __half* __restrict__ qk,
    const __half* __restrict__ norm_w,
    int32_t C_loc, int32_t B_blk, int32_t NH, int32_t HD,
    const int32_t* __restrict__ d_meta, float theta, float eps
) {
    int32_t h = blockIdx.x;
    int32_t row = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (row >= C_loc * B_blk || h >= NH || tid >= HD) return;
    int32_t bi = row / B_blk;
    int32_t b_loc = row - bi * B_blk;
    int32_t pos = d_meta[bi * 4 + 1] + b_loc;
    __half* rptr = qk + ((size_t)row * NH + h) * HD;
    float v = __half2float(rptr[tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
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
    float freq = (float)pos / powf(theta, (float)(2 * pair) / (float)HD);
    float c, s;
    __sincosf(freq, &s, &c);
    float out_v = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    rptr[tid] = __float2half(out_v);
}

__global__ void sm70_bdf_attn_ring_batch_hd128_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ kc_all,
    const __half* __restrict__ vc_all,
    const __half* __restrict__ kn,
    const __half* __restrict__ vn,
    __half* __restrict__ out,
    int32_t C_loc, int32_t B_blk, const int32_t* __restrict__ d_meta,
    int32_t win, int32_t NH, int32_t NKV
) {
    const int32_t h = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t bi = blockIdx.z;
    const int32_t lane = threadIdx.x;
    const int32_t wid = threadIdx.y;
    if (bi >= C_loc || b >= B_blk || h >= NH) return;
    const int32_t slot = d_meta[bi * 4 + 0];
    const int32_t pos_start = d_meta[bi * 4 + 1];
    const int32_t C_ctx = d_meta[bi * 4 + 2];
    const int32_t lo = d_meta[bi * 4 + 3];
    const int32_t win_mask = win - 1;
    const int32_t row = bi * B_blk + b;
    const int32_t kvh = h * NKV / NH;
    const __half* kc = kc_all + (size_t)slot * win * NKV * 128;
    const __half* vc = vc_all + (size_t)slot * win * NKV * 128;
    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)row * NH + h) * 128) + lane);
    const __half2* qh = reinterpret_cast<const __half2*>(&q2);
    const float2 qf0 = __half22float2(qh[0]);
    const float2 qf1 = __half22float2(qh[1]);
    const float scale = 0.08838834764831845f;
    float m_max = -1e30f, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int32_t q_pos = pos_start + b;
    const int32_t total = C_ctx + B_blk;
    int32_t t0 = 0;
    if (C_ctx > 0 && q_pos - lo >= win) t0 = min(C_ctx, (q_pos - win + 1) - lo);
    for (int32_t t = t0 + wid; t < total; t += 8) {
        const __half* kp; const __half* vp;
        if (t < C_ctx) {
            int32_t k_idx = (lo + t) & win_mask;
            kp = kc + ((size_t)k_idx * NKV + kvh) * 128;
            vp = vc + ((size_t)k_idx * NKV + kvh) * 128;
        } else {
            int32_t nb = t - C_ctx;
            int32_t krow = bi * B_blk + nb;
            kp = kn + ((size_t)krow * NKV + kvh) * 128;
            vp = vn + ((size_t)krow * NKV + kvh) * 128;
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
        reinterpret_cast<uint2*>(out + ((size_t)row * NH + h) * 128)[lane] = ov;
    }
}

__global__ void sm70_bdf_gather_pred_rows_off_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int32_t C_loc, int32_t B_blk, int32_t pred_start, int32_t m_pred, int32_t dim8
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t r_out = blockIdx.y;
    if (i >= dim8 || r_out >= C_loc * m_pred) return;
    int32_t bi = r_out / m_pred;
    int32_t j = r_out - bi * m_pred;
    int32_t src_row = bi * B_blk + pred_start + j;
    reinterpret_cast<uint4*>(dst)[(size_t)r_out * dim8 + i] =
        reinterpret_cast<const uint4*>(src)[(size_t)src_row * dim8 + i];
}

__global__ void sm70_bdf_kv_write_ring_batch_f16_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ k_norm,
    __half* __restrict__ kc_all,
    __half* __restrict__ vc_all,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_pos,
    int32_t n_tok, int32_t win, int32_t NKV, int32_t HD, float theta, float eps
) {
    int32_t kh = blockIdx.x;
    int32_t t = blockIdx.y;
    int32_t tid = threadIdx.x;
    if (t >= n_tok || kh >= NKV || tid >= HD) return;
    int32_t slot = d_slots[t];
    int32_t pos = d_pos[t];
    int32_t idx = pos & (win - 1);
    size_t src_off = ((size_t)t * NKV + kh) * HD;
    size_t dst_off = (((size_t)slot * win + idx) * NKV + kh) * HD;
    float v = __half2float(k_in[src_off + tid]);
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / (float)HD + eps);
    }
    __syncthreads();
    float nv = v * s_red[0] * __half2float(k_norm[tid]);
    s_buf[tid] = nv;
    __syncthreads();
    int32_t half_d = HD >> 1;
    int32_t pair = (tid < half_d) ? tid : (tid - half_d);
    float freq = (float)pos / powf(theta, (float)(2 * pair) / (float)HD);
    float c, s;
    __sincosf(freq, &s, &c);
    float out_v = (tid < half_d) ? (nv * c - s_buf[tid + half_d] * s) : (nv * c + s_buf[tid - half_d] * s);
    kc_all[dst_off + tid] = __float2half(out_v);
    vc_all[dst_off + tid] = v_in[src_off + tid];
}

extern "C" {
v100_status_t v100_sm70_bdf_rmsnorm_f16_to_f16(
    const void* x, const void* w, void* y, int32_t B, int32_t H, float eps, void* st
) {
    if (B <= 0) return V100_OK;
    sm70_bdf_rmsnorm_f16_to_f16_kernel<<<B, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)w, (__half*)y, B, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_t1_prep_f16(
    const float* h_f32, const void* mtp_hid, const void* norm1, const void* norm2,
    void* cat_out, int32_t C_loc, int32_t B_blk, int32_t H, float eps, void* st
) {
    if (C_loc <= 0) return V100_OK;
    sm70_bdf_t1_prep_f16_kernel<<<dim3(2, C_loc), 256, 0, static_cast<cudaStream_t>(st)>>>(
        h_f32, (const __half*)mtp_hid, (const __half*)norm1, (const __half*)norm2,
        (__half*)cat_out, C_loc, B_blk, H, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_t1_add_f16_to_f32(
    float* h_f32, const void* delta, int32_t C_loc, int32_t B_blk, int32_t H, void* st
) {
    if (C_loc <= 0) return V100_OK;
    sm70_bdf_t1_add_f16_to_f32_kernel<<<dim3((H + 255) / 256, C_loc), 256, 0, static_cast<cudaStream_t>(st)>>>(
        h_f32, (const __half*)delta, C_loc, B_blk, H);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_dyn_conv_f16_to_f16(
    const void* x, const void* dyn, const void* base, void* out,
    int32_t C_loc, int32_t B_blk, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    if (C_loc <= 0) return V100_OK;
    sm70_bdf_dyn_conv_f16_to_f16_kernel<<<dim3((H + 255) / 256, C_loc * B_blk), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)dyn, (const __half*)base, (__half*)out,
        C_loc, B_blk, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_dyn_conv_f16_add_f32(
    const void* x, const void* dyn, const void* base, float* residual_io,
    int32_t C_loc, int32_t B_blk, int32_t H, int32_t gs, int32_t dyn_stride, int32_t dyn_off, void* st
) {
    if (C_loc <= 0) return V100_OK;
    sm70_bdf_dyn_conv_f16_add_f32_kernel<<<dim3((H + 255) / 256, C_loc * B_blk), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)x, (const __half*)dyn, (const __half*)base, residual_io,
        C_loc, B_blk, H, gs, dyn_stride, dyn_off);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_qk_norm_rope_batch_f16(
    void* qk, const void* norm_w, int32_t C_loc, int32_t B_blk, int32_t NH, int32_t HD,
    const int32_t* d_meta, float theta, float eps, void* st
) {
    if (C_loc <= 0) return V100_OK;
    sm70_bdf_qk_norm_rope_batch_kernel<<<dim3(NH, C_loc * B_blk), HD, 0, static_cast<cudaStream_t>(st)>>>(
        (__half*)qk, (const __half*)norm_w, C_loc, B_blk, NH, HD, d_meta, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_attn_ring_batch_f16(
    const void* q, const void* kc_all, const void* vc_all, const void* kn, const void* vn, void* out,
    int32_t C_loc, int32_t B_blk, const int32_t* d_meta, int32_t win, int32_t NH, int32_t NKV, int32_t HD, void* st
) {
    if (C_loc <= 0) return V100_OK;
    if (HD != 128) return V100_ERR_CUDA;
    sm70_bdf_attn_ring_batch_hd128_kernel<<<dim3(NH, B_blk, C_loc), dim3(32, 8), 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)q, (const __half*)kc_all, (const __half*)vc_all,
        (const __half*)kn, (const __half*)vn, (__half*)out,
        C_loc, B_blk, d_meta, win, NH, NKV);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_gather_pred_rows_off_f16(
    const void* src, void* dst, int32_t C_loc, int32_t B_blk, int32_t pred_start, int32_t m_pred, int32_t H, void* st
) {
    if (C_loc <= 0 || pred_start < 1 || m_pred <= 0 || pred_start + m_pred > B_blk || (H & 7) != 0) return V100_ERR_CUDA;
    int32_t dim8 = H >> 3;
    sm70_bdf_gather_pred_rows_off_f16_kernel<<<dim3((dim8 + 255) / 256, C_loc * m_pred), 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)src, (__half*)dst, C_loc, B_blk, pred_start, m_pred, dim8);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
v100_status_t v100_sm70_bdf_gather_pred_rows_f16(
    const void* src, void* dst, int32_t C_loc, int32_t B_blk, int32_t H, void* st
) {
    return v100_sm70_bdf_gather_pred_rows_off_f16(src, dst, C_loc, B_blk, 2, B_blk - 2, H, st);
}
v100_status_t v100_sm70_bdf_kv_write_ring_batch_f16(
    const void* k_in, const void* v_in, const void* k_norm, void* kc_all, void* vc_all,
    const int32_t* d_slots, const int32_t* d_pos, int32_t n_tok, int32_t win,
    int32_t NKV, int32_t HD, float theta, float eps, void* st
) {
    if (n_tok <= 0) return V100_OK;
    sm70_bdf_kv_write_ring_batch_f16_kernel<<<dim3(NKV, n_tok), HD, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)k_in, (const __half*)v_in, (const __half*)k_norm,
        (__half*)kc_all, (__half*)vc_all, d_slots, d_pos, n_tok, win, NKV, HD, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
