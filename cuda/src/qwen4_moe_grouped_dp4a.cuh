/* GPU-native EP4 expert grouping, Q8_1 quantization, __dp4a MoE kernels, and batched Top-16 logit selection for SM70. */

#pragma once

struct alignas(4) sm70_q8_1_blk {
    __half2 ds;
    int8_t qs[32];
};

struct sm70_moe_grp_unit {
    int32_t le;
    int32_t count;
    int32_t tok[4];
    int32_t slot[4];
    float   w[4];
};

__global__ void __launch_bounds__(256) sm70_quantize_q8_1_rows_kernel(
    const __half* __restrict__ x_f16,
    sm70_q8_1_blk* __restrict__ out_q8,
    int32_t M, int32_t K
) {
    const int32_t m = blockIdx.y;
    if (m >= M) return;
    const int32_t n_blks = K >> 5;
    const int32_t wid = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t blk = blockIdx.x * 8 + wid;
    if (blk >= n_blks) return;

    const float xv = __half2float(__ldg(&x_f16[(size_t)m * K + (blk << 5) + lane]));
    float amax = fabsf(xv);
    float sum = xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(xv * inv_d);
    qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
    sm70_q8_1_blk* dst = out_q8 + (size_t)m * n_blks + blk;
    dst->qs[lane] = static_cast<int8_t>(qv);
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(sum));
    }
}

__global__ void __launch_bounds__(256) sm70_moe_ep4_build_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    sm70_moe_grp_unit* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_grp_off[512];
    __shared__ int32_t s_cur[512];
    const int32_t tid = threadIdx.x;
    const int32_t total_slots = M * top_k;

    for (int32_t e = tid; e < e_local; e += 256) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();

    for (int32_t s = tid; s < total_slots; s += 256) {
        int32_t le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc_g = 0;
        for (int32_t e = 0; e < e_local; ++e) {
            s_grp_off[e] = acc_g;
            int32_t c = s_cnt[e];
            acc_g += (c + 3) >> 2;
        }
        *d_num_groups = acc_g;
    }
    __syncthreads();

    for (int32_t e = tid; e < e_local; e += 256) {
        int32_t c = s_cnt[e];
        int32_t ng = (c + 3) >> 2;
        int32_t base = s_grp_off[e];
        for (int32_t k = 0; k < ng; ++k) {
            int32_t rem = c - (k << 2);
            groups[base + k].le = e;
            groups[base + k].count = rem > 4 ? 4 : rem;
        }
    }
    __syncthreads();

    for (int32_t s = tid; s < total_slots; s += 256) {
        int32_t le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) {
            int32_t pos = atomicAdd(&s_cur[le], 1);
            int32_t gidx = s_grp_off[le] + (pos >> 2);
            int32_t lane = pos & 3;
            groups[gidx].tok[lane] = s / top_k;
            groups[gidx].slot[lane] = s;
            groups[gidx].w[lane] = topk_weights[s];
        }
    }
}

__device__ __forceinline__ int32_t sm70_pack4_nibble(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int32_t sh
) {
    uint32_t b0 = (w0 >> sh) & 0xFu;
    uint32_t b1 = (w1 >> sh) & 0xFu;
    uint32_t b2 = (w2 >> sh) & 0xFu;
    uint32_t b3 = (w3 >> sh) & 0xFu;
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__global__ void __launch_bounds__(128, 6) sm70_qwen4_moe_gate_up_swiglu_grouped_dp4a_kernel(
    const sm70_q8_1_blk* __restrict__ x_q8,
    const uint32_t* __restrict__ gate_qw,
    const uint32_t* __restrict__ gate_qz,
    const __half* __restrict__ gate_sc,
    const uint32_t* __restrict__ up_qw,
    const uint32_t* __restrict__ up_qz,
    const __half* __restrict__ up_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    int32_t K, int32_t N
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t pack_off = tx >> 2;
    const int32_t j_base = (tx & 3) << 1;
    const int32_t n_pack = blockIdx.x * 8 + pack_off;
    const int32_t n_packs = N >> 3;
    const int32_t n_groups = K >> 5;

    const size_t qw_stride = (size_t)K * n_packs;
    const size_t qz_stride = (size_t)n_groups * n_packs;
    const size_t sc_stride = (size_t)n_groups * N;

    __shared__ float s_ga[4][32][2];
    __shared__ float s_ua[4][32][2];

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le = grp.le;
        const int32_t cnt = grp.count;

        const uint32_t* gqw = gate_qw + (size_t)le * qw_stride;
        const uint32_t* gqz = gate_qz + (size_t)le * qz_stride;
        const __half*   gsc = gate_sc + (size_t)le * sc_stride;
        const uint32_t* uqw = up_qw   + (size_t)le * qw_stride;
        const uint32_t* uqz = up_qz   + (size_t)le * qz_stride;
        const __half*   usc = up_sc   + (size_t)le * sc_stride;

        float ga[4][2];
        float ua[4][2];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            ga[c][0] = 0.0f; ga[c][1] = 0.0f;
            ua[c][0] = 0.0f; ua[c][1] = 0.0f;
        }

        if (n_pack < n_packs) {
            const int32_t sh0 = awq_gemm_shift(j_base + 0);
            const int32_t sh1 = awq_gemm_shift(j_base + 1);
            for (int32_t g = ty; g < n_groups; g += 4) {
                int32_t gi32[4][2];
                int32_t ui32[4][2];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    gi32[c][0] = 0; gi32[c][1] = 0;
                    ui32[c][0] = 0; ui32[c][1] = 0;
                }
                const int32_t k0 = g << 5;
                const sm70_q8_1_blk* xb[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int32_t tc = (c < cnt) ? grp.tok[c] : grp.tok[0];
                    xb[c] = x_q8 + (size_t)tc * n_groups + g;
                }
                for (int32_t k4 = 0; k4 < 8; ++k4) {
                    const int32_t kk = k0 + (k4 << 2);
                    uint32_t g0 = sm70_ldg_cs_u32(&gqw[(size_t)(kk + 0) * n_packs + n_pack]);
                    uint32_t g1 = sm70_ldg_cs_u32(&gqw[(size_t)(kk + 1) * n_packs + n_pack]);
                    uint32_t g2 = sm70_ldg_cs_u32(&gqw[(size_t)(kk + 2) * n_packs + n_pack]);
                    uint32_t g3 = sm70_ldg_cs_u32(&gqw[(size_t)(kk + 3) * n_packs + n_pack]);
                    uint32_t u0 = sm70_ldg_cs_u32(&uqw[(size_t)(kk + 0) * n_packs + n_pack]);
                    uint32_t u1 = sm70_ldg_cs_u32(&uqw[(size_t)(kk + 1) * n_packs + n_pack]);
                    uint32_t u2 = sm70_ldg_cs_u32(&uqw[(size_t)(kk + 2) * n_packs + n_pack]);
                    uint32_t u3 = sm70_ldg_cs_u32(&uqw[(size_t)(kk + 3) * n_packs + n_pack]);

                    int32_t wgp0 = sm70_pack4_nibble(g0, g1, g2, g3, sh0);
                    int32_t wgp1 = sm70_pack4_nibble(g0, g1, g2, g3, sh1);
                    int32_t wup0 = sm70_pack4_nibble(u0, u1, u2, u3, sh0);
                    int32_t wup1 = sm70_pack4_nibble(u0, u1, u2, u3, sh1);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int32_t xp = (c < cnt) ? __ldg(reinterpret_cast<const int32_t*>(xb[c]->qs) + k4) : 0;
                        gi32[c][0] = __dp4a(wgp0, xp, gi32[c][0]);
                        gi32[c][1] = __dp4a(wgp1, xp, gi32[c][1]);
                        ui32[c][0] = __dp4a(wup0, xp, ui32[c][0]);
                        ui32[c][1] = __dp4a(wup1, xp, ui32[c][1]);
                    }
                }
                uint32_t qzg = sm70_ldg_cs_u32(&gqz[(size_t)g * n_packs + n_pack]);
                uint32_t qzu = sm70_ldg_cs_u32(&uqz[(size_t)g * n_packs + n_pack]);
                __half2 scg2 = *reinterpret_cast<const __half2*>(gsc + (size_t)g * N + (n_pack << 3) + j_base);
                __half2 scu2 = *reinterpret_cast<const __half2*>(usc + (size_t)g * N + (n_pack << 3) + j_base);
                float scg0 = __low2float(scg2), scg1 = __high2float(scg2);
                float scu0 = __low2float(scu2), scu1 = __high2float(scu2);
                float zpg0 = (float)((qzg >> sh0) & 0xFu) * scg0;
                float zpg1 = (float)((qzg >> sh1) & 0xFu) * scg1;
                float zpu0 = (float)((qzu >> sh0) & 0xFu) * scu0;
                float zpu1 = (float)((qzu >> sh1) & 0xFu) * scu1;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    __half2 ds = __ldg(&xb[c]->ds);
                    float dx = __low2float(ds);
                    float xs = __high2float(ds);
                    ga[c][0] = fmaf((float)gi32[c][0] * dx, scg0, ga[c][0] - xs * zpg0);
                    ga[c][1] = fmaf((float)gi32[c][1] * dx, scg1, ga[c][1] - xs * zpg1);
                    ua[c][0] = fmaf((float)ui32[c][0] * dx, scu0, ua[c][0] - xs * zpu0);
                    ua[c][1] = fmaf((float)ui32[c][1] * dx, scu1, ua[c][1] - xs * zpu1);
                }
            }
        }

        for (int c = 0; c < cnt; ++c) {
            s_ga[ty][tx][0] = ga[c][0]; s_ga[ty][tx][1] = ga[c][1];
            s_ua[ty][tx][0] = ua[c][0]; s_ua[ty][tx][1] = ua[c][1];
            __syncthreads();
            if (ty == 0 && n_pack < n_packs) {
                __half* out_row = mid_f16 + (size_t)grp.slot[c] * N + (n_pack << 3) + j_base;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float gv = s_ga[0][tx][j] + s_ga[1][tx][j] + s_ga[2][tx][j] + s_ga[3][tx][j];
                    float uv = s_ua[0][tx][j] + s_ua[1][tx][j] + s_ua[2][tx][j] + s_ua[3][tx][j];
                    float sg = gv / (1.0f + expf(-gv));
                    out_row[j] = __float2half(sg * uv);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128, 6) sm70_qwen4_moe_down_grouped_dp4a_kernel(
    const sm70_q8_1_blk* __restrict__ mid_q8,
    const uint32_t* __restrict__ down_qw,
    const uint32_t* __restrict__ down_qz,
    const __half* __restrict__ down_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32,
    int32_t K_inter, int32_t H
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t pack_off = tx >> 1;
    const int32_t j_base = (tx & 1) << 2;
    const int32_t n_pack = blockIdx.x * 8 + pack_off;
    const int32_t n_packs = H >> 3;
    const int32_t n_groups = K_inter >> 5;

    const size_t qw_stride = (size_t)K_inter * n_packs;
    const size_t qz_stride = (size_t)n_groups * n_packs;
    const size_t sc_stride = (size_t)n_groups * H;

    __shared__ float s_acc[8][16][4];

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le = grp.le;
        const int32_t cnt = grp.count;

        const uint32_t* dqw = down_qw + (size_t)le * qw_stride;
        const uint32_t* dqz = down_qz + (size_t)le * qz_stride;
        const __half*   dsc = down_sc + (size_t)le * sc_stride;

        float acc[4][4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[c][j] = 0.0f;
        }

        if (n_pack < n_packs) {
            for (int32_t g = ty; g < n_groups; g += 8) {
                int32_t ai32[4][4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) ai32[c][j] = 0;
                }
                const int32_t k0 = g << 5;
                const sm70_q8_1_blk* xb[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int32_t sc_slot = (c < cnt) ? grp.slot[c] : grp.slot[0];
                    xb[c] = mid_q8 + (size_t)sc_slot * n_groups + g;
                }
                for (int32_t k4 = 0; k4 < 8; ++k4) {
                    const int32_t kk = k0 + (k4 << 2);
                    uint32_t w0 = sm70_ldg_cs_u32(&dqw[(size_t)(kk + 0) * n_packs + n_pack]);
                    uint32_t w1 = sm70_ldg_cs_u32(&dqw[(size_t)(kk + 1) * n_packs + n_pack]);
                    uint32_t w2 = sm70_ldg_cs_u32(&dqw[(size_t)(kk + 2) * n_packs + n_pack]);
                    uint32_t w3 = sm70_ldg_cs_u32(&dqw[(size_t)(kk + 3) * n_packs + n_pack]);
                    int32_t xp[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        xp[c] = (c < cnt) ? __ldg(reinterpret_cast<const int32_t*>(xb[c]->qs) + k4) : 0;
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int32_t sh = awq_gemm_shift(j_base + j);
                        int32_t wp = sm70_pack4_nibble(w0, w1, w2, w3, sh);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            ai32[c][j] = __dp4a(wp, xp[c], ai32[c][j]);
                        }
                    }
                }
                float dx[4], xsum[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    __half2 ds = __ldg(&xb[c]->ds);
                    dx[c] = __low2float(ds);
                    xsum[c] = __high2float(ds);
                }
                uint32_t qz = sm70_ldg_cs_u32(&dqz[(size_t)g * n_packs + n_pack]);
                uint2 sc2 = *reinterpret_cast<const uint2*>(dsc + (size_t)g * H + (n_pack << 3) + j_base);
                const __half* sch = reinterpret_cast<const __half*>(&sc2);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sc = __half2float(sch[j]);
                    float zp = (float)((qz >> awq_gemm_shift(j_base + j)) & 0xFu) * sc;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[c][j] = fmaf((float)ai32[c][j] * dx[c], sc, acc[c][j] - xsum[c] * zp);
                    }
                }
            }
        }

        for (int c = 0; c < cnt; ++c) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_acc[ty][tx][j] = acc[c][j];
            __syncthreads();
            if (ty == 0 && n_pack < n_packs) {
                const float rw = grp.w[c];
                float* y_row = y_f32 + (size_t)grp.tok[c] * H + (n_pack << 3) + j_base;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) sum += s_acc[r][tx][j];
                    atomicAdd(&y_row[j], rw * sum);
                }
            }
            __syncthreads();
        }
    }
}

struct sm70_moe_dp4a_scratch {
    sm70_q8_1_blk* x_q8;
    size_t x_q8_cap;
    sm70_q8_1_blk* mid_q8;
    size_t mid_q8_cap;
    sm70_moe_grp_unit* groups;
    size_t groups_cap;
    int32_t* d_num_groups;
    __half* mid_f16;
    size_t mid_f16_cap;
    float* y_f32;
    size_t y_f32_cap;
};
static sm70_moe_dp4a_scratch g_moe_dp4a_sc[16] = {};

static bool ensure_moe_dp4a_scratch(int dev, int32_t M, int32_t top_k, int32_t H, int32_t I) {
    if (dev < 0 || dev >= 16) return false;
    sm70_moe_dp4a_scratch& sc = g_moe_dp4a_sc[dev];
    size_t need_xq8 = (size_t)M * (H >> 5);
    size_t need_mq8 = (size_t)M * top_k * (I >> 5);
    size_t need_grp = (size_t)M * top_k + 256;
    size_t need_mid = (size_t)M * top_k * I;
    size_t need_yf32 = (size_t)M * H;
    if (!sc.d_num_groups && cudaMalloc(&sc.d_num_groups, sizeof(int32_t)) != cudaSuccess) return false;
    if (need_xq8 > sc.x_q8_cap) {
        if (need_xq8 < sc.x_q8_cap * 2) need_xq8 = sc.x_q8_cap * 2;
        if (cudaMalloc(&sc.x_q8, need_xq8 * sizeof(sm70_q8_1_blk)) != cudaSuccess) { sc.x_q8 = nullptr; sc.x_q8_cap = 0; return false; }
        sc.x_q8_cap = need_xq8;
    }
    if (need_mq8 > sc.mid_q8_cap) {
        if (need_mq8 < sc.mid_q8_cap * 2) need_mq8 = sc.mid_q8_cap * 2;
        if (cudaMalloc(&sc.mid_q8, need_mq8 * sizeof(sm70_q8_1_blk)) != cudaSuccess) { sc.mid_q8 = nullptr; sc.mid_q8_cap = 0; return false; }
        sc.mid_q8_cap = need_mq8;
    }
    if (need_grp > sc.groups_cap) {
        if (need_grp < sc.groups_cap * 2) need_grp = sc.groups_cap * 2;
        if (cudaMalloc(&sc.groups, need_grp * sizeof(sm70_moe_grp_unit)) != cudaSuccess) { sc.groups = nullptr; sc.groups_cap = 0; return false; }
        sc.groups_cap = need_grp;
    }
    if (need_mid > sc.mid_f16_cap) {
        if (need_mid < sc.mid_f16_cap * 2) need_mid = sc.mid_f16_cap * 2;
        if (cudaMalloc(&sc.mid_f16, need_mid * sizeof(__half)) != cudaSuccess) { sc.mid_f16 = nullptr; sc.mid_f16_cap = 0; return false; }
        sc.mid_f16_cap = need_mid;
    }
    if (need_yf32 > sc.y_f32_cap) {
        if (need_yf32 < sc.y_f32_cap * 2) need_yf32 = sc.y_f32_cap * 2;
        if (cudaMalloc(&sc.y_f32, need_yf32 * sizeof(float)) != cudaSuccess) { sc.y_f32 = nullptr; sc.y_f32_cap = 0; return false; }
        sc.y_f32_cap = need_yf32;
    }
    return true;
}

extern "C" {
v100_status_t v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(
    const void* x_f16,
    const uint32_t* gate_qw, const uint32_t* gate_qz, const void* gate_sc,
    const uint32_t* up_qw,   const uint32_t* up_qz,   const void* up_sc,
    const uint32_t* down_qw, const uint32_t* down_qz, const void* down_sc,
    const int32_t* topk_ids, const float* topk_weights,
    void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H, int32_t I, void* st
) {
    if (M <= 0 || e_local <= 0 || e_local > 256 || (H & 31) != 0 || (I & 31) != 0) return V100_ERR_INVALID_ARG;
    int dev = 0;
    cudaGetDevice(&dev);
    if (!ensure_moe_dp4a_scratch(dev, M, top_k, H, I)) return V100_ERR_CUDA;
    sm70_moe_dp4a_scratch& sc = g_moe_dp4a_sc[dev];
    cudaStream_t cst = static_cast<cudaStream_t>(st);

    dim3 qx_g(((H >> 5) + 7) / 8, M);
    sm70_quantize_q8_1_rows_kernel<<<qx_g, 256, 0, cst>>>((const __half*)x_f16, sc.x_q8, M, H);

    sm70_moe_ep4_build_groups_kernel<<<1, 256, 0, cst>>>(
        topk_ids, topk_weights, sc.groups, sc.d_num_groups, M, top_k, e_start, e_local);

    int32_t grid_y = M * top_k;
    if (grid_y > 2048) grid_y = 2048;
    dim3 b_gu(32, 4);
    dim3 b_moe(16, 8);
    dim3 g_gu(((I >> 3) + 7) / 8, grid_y);
    sm70_qwen4_moe_gate_up_swiglu_grouped_dp4a_kernel<<<g_gu, b_gu, 0, cst>>>(
        sc.x_q8, gate_qw, gate_qz, (const __half*)gate_sc,
        up_qw, up_qz, (const __half*)up_sc,
        sc.groups, sc.d_num_groups, sc.mid_f16, H, I);

    dim3 qm_g(((I >> 5) + 7) / 8, M * top_k);
    sm70_quantize_q8_1_rows_kernel<<<qm_g, 256, 0, cst>>>(sc.mid_f16, sc.mid_q8, M * top_k, I);

    cudaMemsetAsync(sc.y_f32, 0, (size_t)M * H * sizeof(float), cst);
    dim3 g_dn(((H >> 3) + 7) / 8, grid_y);
    sm70_qwen4_moe_down_grouped_dp4a_kernel<<<g_dn, b_moe, 0, cst>>>(
        sc.mid_q8, down_qw, down_qz, (const __half*)down_sc,
        sc.groups, sc.d_num_groups, sc.y_f32, I, H);
    sm70_f32_to_f16_kernel<<<((size_t)M * H + 255) / 256, 256, 0, cst>>>(sc.y_f32, (__half*)y_f16, M * H);

    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}

__global__ void __launch_bounds__(256) sm70_topk16_batch_f16_kernel(
    const __half* __restrict__ logits, int32_t B, int32_t n,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const __half* row = logits + (size_t)b * n;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 0, i1 = 0;
    if ((n & 7) == 0 && (reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
        const int32_t n8 = n >> 3;
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        for (int32_t i8 = tid; i8 < n8; i8 += 256) {
            uint4 u = __ldg(&row8[i8]);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            const int32_t base = i8 << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h2[j]);
                int32_t idx0 = base + (j << 1);
                if (f.x > v0) { v1 = v0; i1 = i0; v0 = f.x; i0 = idx0; }
                else if (f.x > v1) { v1 = f.x; i1 = idx0; }
                int32_t idx1 = idx0 + 1;
                if (f.y > v0) { v1 = v0; i1 = i0; v0 = f.y; i0 = idx1; }
                else if (f.y > v1) { v1 = f.y; i1 = idx1; }
            }
        }
    } else {
        for (int32_t i = tid; i < n; i += 256) {
            float v = __half2float(__ldg(&row[i]));
            if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v1 = v; i1 = i; }
        }
    }
    __shared__ float s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float sh_wv[8];
    __shared__ int32_t sh_wi[8];
    s_val[tid] = v0; s_id[tid] = i0;
    s_val[tid + 256] = v1; s_id[tid + 256] = i1;
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float a = s_val[tid];
        float c = s_val[tid + 256];
        float bv = (c > a) ? c : a;
        int32_t bi = (c > a) ? (tid + 256) : tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_wv[wid] = bv; sh_wi[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? sh_wv[lane] : -1e30f;
            int32_t wi = (lane < 8) ? sh_wi[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out_ids[b * 16 + k] = s_id[wi];
                out_vals[b * 16 + k] = s_val[wi];
                s_val[wi] = -1e30f;
            }
        }
        __syncthreads();
    }
}

extern "C" {
v100_status_t v100_sm70_topk16_batch_f16(
    const void* logits_f16, int32_t B, int32_t n,
    int32_t* out_ids, float* out_vals, void* st
) {
    if (B <= 0 || n <= 0) return V100_ERR_INVALID_ARG;
    sm70_topk16_batch_f16_kernel<<<B, 256, 0, static_cast<cudaStream_t>(st)>>>(
        (const __half*)logits_f16, B, n, out_ids, out_vals);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
