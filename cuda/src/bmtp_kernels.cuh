#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__global__ void sm70_bmtp_gather_rows_f16_kernel(
    const __half* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __half* __restrict__ dst,
    int32_t B, int32_t dim8
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= dim8 || b >= B) return;
    int32_t r = row_ids[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(src) + (size_t)r * dim8;
    uint4* d4 = reinterpret_cast<uint4*>(dst) + (size_t)b * dim8;
    d4[i] = __ldg(&s4[i]);
}

__global__ void sm70_bmtp_scatter_accept_hyper_f16_kernel(
    const __half* __restrict__ verify_hyper,
    const int32_t* __restrict__ slot_ids_c,
    const int32_t* __restrict__ keep_k,
    __half* __restrict__ dst_last_hyper_slots,
    int32_t C, int32_t vm, int32_t dim8
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t c = blockIdx.y;
    if (i >= dim8 || c >= C) return;
    int32_t slot = slot_ids_c[c];
    int32_t na = keep_k[c] - 1;
    if (na < 0) na = 0;
    if (na >= vm) na = vm - 1;
    int32_t src_row = c * vm + na;
    const uint4* s4 = reinterpret_cast<const uint4*>(verify_hyper) + (size_t)src_row * dim8;
    uint4* d4 = reinterpret_cast<uint4*>(dst_last_hyper_slots) + (size_t)slot * dim8;
    d4[i] = __ldg(&s4[i]);
}

__global__ void sm70_qwen35_gqa_prep_kv_only_slots_kernel(
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    int32_t B, int32_t max_seq,
    int32_t num_kv_heads, int32_t head_dim,
    int32_t rotary_dim, float rope_theta, float eps
) {
    const int32_t kh = blockIdx.x;
    const int32_t b = blockIdx.y;
    const int32_t d = threadIdx.x;
    if (kh >= num_kv_heads || b >= B) return;
    const int32_t slot = slot_ids[b];
    const int32_t pos = pos_arr[b];
    if (pos < 0 || pos >= max_seq) return;
    __shared__ float sh_x[256], sh_red[8];
    int lane = d & 31, wid = d >> 5;
    float kv = __half2float(k_proj_out[((size_t)b * num_kv_heads + kh) * head_dim + d]);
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
        kn = (d < half_r) ? (sh_x[d] * c - sh_x[d + half_r] * s)
                          : (sh_x[d] * c + sh_x[d - half_r] * s);
    }
    size_t kv_off = (((size_t)slot * max_seq + pos) * num_kv_heads + kh) * head_dim + d;
    k_cache[kv_off] = __float2half(kn);
    v_cache[kv_off] = v_proj_out[((size_t)b * num_kv_heads + kh) * head_dim + d];
}

__global__ void sm70_qwen4_ple_dilated_conv_verify_batch_kernel(
    const __half* __restrict__ gated_val,
    const __half* __restrict__ gated_normed,
    const __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ hyper_io,
    const int32_t* __restrict__ slot_ids_c,
    int32_t B_slots, int32_t vm, int32_t C
) {
    int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (ch >= C || b >= B_slots) return;
    int32_t slot = slot_ids_c[b];
    const __half* st = conv_state + (size_t)slot * 9 * C;
    float s[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) s[j] = __half2float(st[(size_t)j * C + ch]);
    const __half* cw = conv_w + (size_t)ch * 4;
    float w0 = __half2float(cw[0]);
    float w1 = __half2float(cw[1]);
    float w2 = __half2float(cw[2]);
    float w3 = __half2float(cw[3]);
    for (int32_t k = 0; k < vm; ++k) {
        size_t idx = (size_t)(b * vm + k) * C + ch;
        float x_now = __half2float(gated_normed[idx]);
        float acc = s[0] * w0 + s[3] * w1 + s[6] * w2 + x_now * w3;
        float silu = acc / (1.0f + expf(-acc));
        #pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = s[j + 1];
        s[8] = x_now;
        hyper_io[idx] = __float2half(__half2float(hyper_io[idx]) + __half2float(gated_val[idx]) + silu);
    }
}

__global__ void sm70_qwen4_ple_conv_commit_batch_kernel(
    const __half* __restrict__ gated_normed,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ slot_ids_c,
    const int32_t* __restrict__ keep_k,
    int32_t B_slots, int32_t vm, int32_t C
) {
    int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (ch >= C || b >= B_slots) return;
    int32_t slot = slot_ids_c[b];
    int32_t kk = keep_k[b];
    if (kk <= 0) return;
    if (kk > vm) kk = vm;
    __half* st = conv_state + (size_t)slot * 9 * C;
    __half old_s[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) old_s[j] = st[(size_t)j * C + ch];
    int32_t take_new = (kk > 9) ? 9 : kk;
    int32_t keep_old = 9 - take_new;
    int32_t new_start = kk - take_new;
    for (int j = 0; j < keep_old; ++j) {
        st[(size_t)j * C + ch] = old_s[j + take_new];
    }
    for (int j = 0; j < take_new; ++j) {
        st[(size_t)(keep_old + j) * C + ch] = gated_normed[(size_t)(b * vm + new_start + j) * C + ch];
    }
}

__global__ void sm70_gdn_conv1d_silu_verify_batch_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    __half* __restrict__ qkv_out,
    const int32_t* __restrict__ slot_ids_c,
    int32_t B_slots, int32_t vm, int32_t C
) {
    int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (ch >= C || b >= B_slots) return;
    int32_t slot = slot_ids_c[b];
    const __half* st = conv_state + ((size_t)slot * C + ch) * 3;
    const __half* w = conv_w + (size_t)ch * 4;
    float s0 = __half2float(st[0]);
    float s1 = __half2float(st[1]);
    float s2 = __half2float(st[2]);
    float w0 = __half2float(w[0]);
    float w1 = __half2float(w[1]);
    float w2 = __half2float(w[2]);
    float w3 = __half2float(w[3]);
    for (int32_t k = 0; k < vm; ++k) {
        size_t idx = (size_t)(b * vm + k) * C + ch;
        float s3 = __half2float(qkv_in[idx]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv_out[idx] = __float2half(acc / (1.0f + expf(-acc)));
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
}

__global__ void sm70_gdn_conv_commit_all30_kernel(
    const __half* const* __restrict__ saved_qkv_in_ptrs,
    __half* const* __restrict__ conv_state_ptrs,
    const int32_t* __restrict__ slot_ids_c,
    const int32_t* __restrict__ keep_k,
    int32_t B_slots, int32_t vm, int32_t C, int32_t num_layers
) {
    int32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    int32_t li = blockIdx.z;
    if (ch >= C || b >= B_slots || li >= num_layers) return;
    int32_t slot = slot_ids_c[b];
    int32_t kk = keep_k[b];
    if (kk <= 0) return;
    if (kk > vm) kk = vm;
    const __half* qkv_in = saved_qkv_in_ptrs[li];
    __half* st = conv_state_ptrs[li] + ((size_t)slot * C + ch) * 3;
    if (kk == 1) {
        st[0] = st[1];
        st[1] = st[2];
        st[2] = qkv_in[(size_t)(b * vm + 0) * C + ch];
    } else if (kk == 2) {
        st[0] = st[2];
        st[1] = qkv_in[(size_t)(b * vm + 0) * C + ch];
        st[2] = qkv_in[(size_t)(b * vm + 1) * C + ch];
    } else {
        st[0] = qkv_in[(size_t)(b * vm + kk - 3) * C + ch];
        st[1] = qkv_in[(size_t)(b * vm + kk - 2) * C + ch];
        st[2] = qkv_in[(size_t)(b * vm + kk - 1) * C + ch];
    }
}

__global__ void sm70_gdn_delta_rule_verify_batch_coal32x8_kernel(
    const __half* __restrict__ qkv_out,
    const float* __restrict__ decay_exp_buf,
    const float* __restrict__ beta_buf,
    const float* __restrict__ state_f32,
    __half* __restrict__ out_raw_f16,
    const int32_t* __restrict__ slot_ids_c,
    int32_t B_slots, int32_t vm, int32_t num_k_heads, int32_t num_v_heads
) {
    const int32_t vh = blockIdx.x;
    const int32_t dv = blockIdx.y * 32 + threadIdx.x;
    const int32_t b = blockIdx.z;
    const int32_t ty = threadIdx.y;
    const int32_t tid = ty * 32 + threadIdx.x;
    if (vh >= num_v_heads || b >= B_slots) return;
    const int32_t slot = slot_ids_c[b];
    const int32_t kh = vh / (num_v_heads / num_k_heads);
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const float* gS = state_f32 + ((size_t)slot * num_v_heads + vh) * 16384 + (size_t)(ty * 16) * 128 + dv;
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = gS[j * 128];
    __shared__ float sh_q[128], sh_k[128], sh_norm[8], sh_red[8][32];
    const int dk0 = ty * 16;
    for (int32_t k = 0; k < vm; ++k) {
        const int32_t row = b * vm + k;
        const __half* qkv_b = qkv_out + (size_t)row * conv_dim;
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
        float dec = decay_exp_buf[(size_t)row * num_v_heads + vh];
        float beta = beta_buf[(size_t)row * num_v_heads + vh];
        float dk_k_sc = dec * k_sc;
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
            s_reg[j] = sn;
            o = fmaf(sn, sh_q[dk0 + j], o);
        }
        sh_red[ty][threadIdx.x] = o * q_sc;
        __syncthreads();
        if (ty == 0) {
            float ov = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
                     + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
            out_raw_f16[((size_t)row * num_v_heads + vh) * 128 + dv] = __float2half(ov);
        }
        __syncthreads();
    }
}

__global__ void sm70_gdn_rec_commit_all30_coal32x8_kernel(
    const __half* const* __restrict__ saved_qkv_out_ptrs,
    const float* const* __restrict__ saved_dec_ptrs,
    const float* const* __restrict__ saved_beta_ptrs,
    float* const* __restrict__ state_f32_ptrs,
    const int32_t* __restrict__ slot_ids_c,
    const int32_t* __restrict__ keep_k,
    int32_t B_slots, int32_t vm, int32_t num_k_heads, int32_t num_v_heads, int32_t num_layers
) {
    const int32_t vh = blockIdx.x;
    const int32_t dv = blockIdx.y * 32 + threadIdx.x;
    const int32_t bz = blockIdx.z;
    const int32_t li = bz / B_slots;
    const int32_t b = bz - li * B_slots;
    const int32_t ty = threadIdx.y;
    const int32_t tid = ty * 32 + threadIdx.x;
    if (vh >= num_v_heads || li >= num_layers || b >= B_slots) return;
    const int32_t slot = slot_ids_c[b];
    int32_t kk = keep_k[b];
    if (kk <= 0) return;
    if (kk > vm) kk = vm;
    const int32_t kh = vh / (num_v_heads / num_k_heads);
    const int32_t key_dim = num_k_heads * 128;
    const int32_t conv_dim = key_dim * 2 + num_v_heads * 128;
    const __half* qkv_out = saved_qkv_out_ptrs[li];
    const float* decay_exp_buf = saved_dec_ptrs[li];
    const float* beta_buf = saved_beta_ptrs[li];
    float* gS = state_f32_ptrs[li] + ((size_t)slot * num_v_heads + vh) * 16384 + (size_t)(ty * 16) * 128 + dv;
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = gS[j * 128];
    __shared__ float sh_k[128], sh_norm[4], sh_red[8][32];
    const int dk0 = ty * 16;
    for (int32_t k = 0; k < kk; ++k) {
        const int32_t row = b * vm + k;
        const __half* qkv_b = qkv_out + (size_t)row * conv_dim;
        if (tid < 128) {
            float kv = __half2float(qkv_b[key_dim + kh * 128 + tid]);
            sh_k[tid] = kv;
            float ks = warp_reduce_sum(kv * kv);
            if ((tid & 31) == 0) sh_norm[tid >> 5] = ks;
        }
        __syncthreads();
        float k_sc = rsqrtf(sh_norm[0] + sh_norm[1] + sh_norm[2] + sh_norm[3] + 1e-6f);
        float dec = decay_exp_buf[(size_t)row * num_v_heads + vh];
        float beta = beta_buf[(size_t)row * num_v_heads + vh];
        float dk_k_sc = dec * k_sc;
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) p = fmaf(s_reg[j], sh_k[dk0 + j], p);
        sh_red[ty][threadIdx.x] = p * dk_k_sc;
        __syncthreads();
        float km = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x] + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x]
                 + sh_red[4][threadIdx.x] + sh_red[5][threadIdx.x] + sh_red[6][threadIdx.x] + sh_red[7][threadIdx.x];
        float vt = __half2float(qkv_b[key_dim * 2 + vh * 128 + dv]);
        float delta_k = (vt - km) * beta * k_sc;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = fmaf(s_reg[j], dec, sh_k[dk0 + j] * delta_k);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) gS[j * 128] = s_reg[j];
}

extern "C" {

v100_status_t v100_sm70_bmtp_gather_rows_f16(
    const void* src, const int32_t* row_ids, void* dst, int32_t B, int32_t dim, void* st
) {
    if (B <= 0 || dim <= 0 || (dim & 7) != 0) return V100_ERR_CUDA;
    int32_t dim8 = dim >> 3;
    dim3 g((dim8 + 255) / 256, B);
    sm70_bmtp_gather_rows_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)src, row_ids, (__half*)dst, B, dim8);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_bmtp_scatter_accept_hyper_f16(
    const void* verify_hyper, const int32_t* slot_ids_c, const int32_t* keep_k,
    void* dst_last_hyper_slots, int32_t C, int32_t vm, int32_t dim, void* st
) {
    if (C <= 0 || vm <= 0 || dim <= 0 || (dim & 7) != 0) return V100_ERR_CUDA;
    int32_t dim8 = dim >> 3;
    dim3 g((dim8 + 255) / 256, C);
    sm70_bmtp_scatter_accept_hyper_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)verify_hyper, slot_ids_c, keep_k, (__half*)dst_last_hyper_slots, C, vm, dim8);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen35_gqa_prep_kv_only_slots_f16(
    const void* kp, const void* vp, const void* kn,
    void* kc, void* vc,
    const int32_t* slot_ids, const int32_t* pos_arr, int32_t B, int32_t max_seq,
    int32_t nkvh, int32_t hd, int32_t rdim, float theta, float eps, void* st
) {
    if (B <= 0) return V100_OK;
    dim3 grid(nkvh, B);
    sm70_qwen35_gqa_prep_kv_only_slots_kernel<<<grid, hd, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)kp, (const __half*)vp, (const __half*)kn,
        (__half*)kc, (__half*)vc, slot_ids, pos_arr, B, max_seq, nkvh, hd, rdim, theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(
    const void* gated_val, const void* gated_normed, const void* conv_state, const void* conv_w,
    void* hyper_io, const int32_t* slot_ids_c, int32_t B_slots, int32_t vm, int32_t C, void* st
) {
    dim3 g((C + 255) / 256, B_slots);
    sm70_qwen4_ple_dilated_conv_verify_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gated_val, (const __half*)gated_normed, (const __half*)conv_state,
        (const __half*)conv_w, (__half*)hyper_io, slot_ids_c, B_slots, vm, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_qwen4_ple_conv_commit_batch_f16(
    const void* gated_normed, void* conv_state,
    const int32_t* slot_ids_c, const int32_t* keep_k,
    int32_t B_slots, int32_t vm, int32_t C, void* st
) {
    dim3 g((C + 255) / 256, B_slots);
    sm70_qwen4_ple_conv_commit_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)gated_normed, (__half*)conv_state, slot_ids_c, keep_k, B_slots, vm, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_conv1d_silu_verify_batch_f16(
    const void* qkv_in, const void* conv_state, const void* conv_w, void* qkv_out,
    const int32_t* slot_ids_c, int32_t B_slots, int32_t vm, int32_t C, void* st
) {
    dim3 g((C + 255) / 256, B_slots);
    sm70_gdn_conv1d_silu_verify_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)qkv_in, (const __half*)conv_state, (const __half*)conv_w,
        (__half*)qkv_out, slot_ids_c, B_slots, vm, C);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_conv_commit_all30_f16(
    const void* const* saved_qkv_in_ptrs, void* const* conv_state_ptrs,
    const int32_t* slot_ids_c, const int32_t* keep_k,
    int32_t B_slots, int32_t vm, int32_t C, int32_t num_layers, void* st
) {
    dim3 g((C + 255) / 256, B_slots, num_layers);
    sm70_gdn_conv_commit_all30_kernel<<<g, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half* const*)saved_qkv_in_ptrs, (__half* const*)conv_state_ptrs,
        slot_ids_c, keep_k, B_slots, vm, C, num_layers);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(
    const void* qkv_out, const void* z_buf, const float* decay_exp_buf, const float* beta_buf,
    const void* norm_w, const float* state_f32, void* out_f16,
    const int32_t* slot_ids_c, int32_t B_slots, int32_t vm,
    int32_t num_k_heads, int32_t num_v_heads, void* st
) {
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    dim3 g1(num_v_heads, 4, B_slots);
    dim3 b1(32, 8);
    sm70_gdn_delta_rule_verify_batch_coal32x8_kernel<<<g1, b1, 0, cst>>>(
        (const __half*)qkv_out, decay_exp_buf, beta_buf, state_f32,
        (__half*)out_f16, slot_ids_c, B_slots, vm, num_k_heads, num_v_heads);
    dim3 g2(num_v_heads, B_slots * vm);
    sm70_gdn_decode_gated_rmsnorm_sig_kernel<<<g2, 128, 0, cst>>>(
        (__half*)out_f16, (const __half*)z_buf, (const __half*)norm_w, B_slots * vm, num_v_heads);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

v100_status_t v100_sm70_gdn_rec_commit_all30_f16(
    const void* const* saved_qkv_out_ptrs,
    const float* const* saved_dec_ptrs,
    const float* const* saved_beta_ptrs,
    float* const* state_f32_ptrs,
    const int32_t* slot_ids_c, const int32_t* keep_k,
    int32_t B_slots, int32_t vm, int32_t num_k_heads, int32_t num_v_heads, int32_t num_layers, void* st
) {
    dim3 g(num_v_heads, 4, B_slots * num_layers);
    dim3 b(32, 8);
    sm70_gdn_rec_commit_all30_coal32x8_kernel<<<g, b, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half* const*)saved_qkv_out_ptrs, saved_dec_ptrs, saved_beta_ptrs,
        state_f32_ptrs, slot_ids_c, keep_k, B_slots, vm, num_k_heads, num_v_heads, num_layers);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

}
