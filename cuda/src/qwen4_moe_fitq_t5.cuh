/* FITQ_T5 (5.125 bpw, 82B/128-elem Hadamard-Trellis) Grouped EP4 MoE kernels for SM70 (incl. M<=8 fused fast path). */
#pragma once

static constexpr int kFitqT5BlockBytes = 82;
static constexpr float kFitqT5Centre = 114.5f;
static constexpr float kFitqInvSqrt128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t fitq_sign128_word(int w) {
    constexpr uint32_t S[4] = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u};
    return S[w & 3];
}
__device__ __forceinline__ uint32_t fitq_k0(int p) {
    constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    return K0[p & 3];
}
__device__ __forceinline__ uint32_t fitq_k1(int p) {
    constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    return K1[p & 3];
}
__device__ __forceinline__ int32_t fitq_dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
#else
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t a = (int32_t)((a_u8 >> (i * 8)) & 0xFFu);
        int32_t b = (int32_t)(int8_t)((b_s8 >> (i * 8)) & 0xFF);
        acc += a * b;
    }
    return acc;
#endif
}
__device__ __forceinline__ uint32_t fitq_ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return lucy_ld_w_u32(p);
#else
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

struct alignas(16) sm70_fitq_act128_blk {
    float scale;
    float sum_a;
    float pad[2];
    int32_t qs[32];
};

__device__ __forceinline__ void fitq_fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
    uint32_t sm = (fitq_sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
    if (sm & 1u) v0 = -v0;
    if (sm & 2u) v1 = -v1;
    if (sm & 4u) v2 = -v2;
    if (sm & 8u) v3 = -v3;
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool hi = (lane & mask) != 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kFitqInvSqrt128; v1 *= kFitqInvSqrt128; v2 *= kFitqInvSqrt128; v3 *= kFitqInvSqrt128;
}

__device__ __forceinline__ void fitq_quant_warp_to_blk(float v0, float v1, float v2, float v3, int lane, sm70_fitq_act128_blk* dst) {
    fitq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    float sc = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                  ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    dst->qs[lane] = (int32_t)pk;
    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
    if (lane == 0) { dst->scale = sc; dst->sum_a = (float)lsum; }
}

__global__ void __launch_bounds__(256)
sm70_fitq_fwht128_q8_rows_kernel(const __half* __restrict__ x, sm70_fitq_act128_blk* __restrict__ dst, int32_t M, int32_t K) {
    int32_t nb = K >> 7;
    int32_t idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= M * nb) return;
    int32_t r = idx / nb, b = idx - r * nb;
    int lane = threadIdx.x & 31;
    const __half2* xh = reinterpret_cast<const __half2*>(x + (size_t)r * K + b * 128 + lane * 4);
    float2 f01 = __half22float2(xh[0]);
    float2 f23 = __half22float2(xh[1]);
    fitq_quant_warp_to_blk(f01.x, f01.y, f23.x, f23.y, lane, dst + idx);
}

__device__ __forceinline__ int fitq_stage_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    int lead = (int)(addr & 3u);
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    int total = lead + nbytes;
    int nw_full = total >> 2;
    int first_full = lead ? 1 : 0;
    if (lead && lane == 0) sm_u32[0] = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    for (int i = first_full + lane; i < nw_full; i += 32) sm_u32[i] = fitq_ld_cs_u32(s4 + i);
    if ((total & 2) != 0 && lane == 0) sm_u32[nw_full] = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    return lead;
}
__device__ __forceinline__ float fitq_t5_smem_d(const uint32_t* sm, int bw, bool odd) {
    uint32_t w0 = sm[bw];
    return __half2float(__ushort_as_half((uint16_t)(odd ? (w0 >> 16) : (w0 & 0xFFFFu))));
}
__device__ __forceinline__ uint32_t fitq_t5_smem_w(const uint32_t* sm, int bw, bool odd, int i) {
    if (odd) return sm[bw + 1 + i];
    return __funnelshift_r(sm[bw + i], sm[bw + i + 1], 16);
}
__device__ __forceinline__ void fitq_decode_4steps_t5(const uint32_t* sm, int bw, bool odd, int sub, uint32_t (&q)[4]) {
    uint32_t w_prev = fitq_t5_smem_w(sm, bw, odd, (sub + 7) & 7);
    uint32_t w_cur  = fitq_t5_smem_w(sm, bw, odd, sub);
    int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0 = fitq_t5_smem_w(sm, bw, odd, wf0 + 0);
    uint32_t f1 = fitq_t5_smem_w(sm, bw, odd, wf0 + 1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
        fv[0] = f0 & 0x07070707u;
        fv[1] = (f0 >> 3) & 0x07070707u;
        fv[2] = f1 & 0x07070707u;
        fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
        uint32_t f2 = fitq_t5_smem_w(sm, bw, odd, wf0 + 2);
        fv[0] = f2 & 0x07070707u;
        fv[1] = (f2 >> 3) & 0x07070707u;
        fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
        fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur
    };
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        uint32_t A = xs[st] * fitq_k0(st);
        uint32_t B = xs[st] * fitq_k1(st);
        uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
        q[st] = (cv << 2) + 7u * fv[st];
    }
}

__device__ __forceinline__ void fitq_t5_dot_row_grp(
    const uint8_t* wrow, const sm70_fitq_act128_blk* x_act, int32_t nb,
    const int32_t* idx_arr, int32_t cnt, int lane, uint32_t* sm_warp, float acc[4]
) {
    const int bi = lane >> 3;
    const int sub = lane & 7;
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    if (cnt == 1) {
        const sm70_fitq_act128_blk* x0 = x_act + (size_t)idx_arr[0] * nb;
        float a0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
            int rem = min(4, nb - b0);
            int lead = fitq_stage_bytes_warp(wrow + (size_t)b0 * kFitqT5BlockBytes, rem * kFitqT5BlockBytes, lane, sm_warp);
            __syncwarp();
            float sc = 0.0f;
            int32_t s = 0;
            if (bi < rem) {
                int boff = lead + bi * kFitqT5BlockBytes;
                int bw = boff >> 2; bool odd = (boff & 2) != 0;
                sc = fitq_t5_smem_d(sm_warp, bw, odd);
                uint32_t q[4];
                fitq_decode_4steps_t5(sm_warp, bw, odd, sub, q);
                int4 xq4 = __ldg(reinterpret_cast<const int4*>(x0[b0 + bi].qs) + sub);
                s = fitq_dp4a_u8s8(q[0], xq4.x, s);
                s = fitq_dp4a_u8s8(q[1], xq4.y, s);
                s = fitq_dp4a_u8s8(q[2], xq4.z, s);
                s = fitq_dp4a_u8s8(q[3], xq4.w, s);
            }
            __syncwarp();
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
                v = __fmaf_rn(-kFitqT5Centre, __ldg(&x0[b0 + bi].sum_a), (float)s) * (sc * __ldg(&x0[b0 + bi].scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            a0 += v;
        }
        acc[0] = a0;
        return;
    }
    if (cnt == 2) {
        const sm70_fitq_act128_blk* x0 = x_act + (size_t)idx_arr[0] * nb;
        const sm70_fitq_act128_blk* x1 = x_act + (size_t)idx_arr[1] * nb;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
            int rem = min(4, nb - b0);
            int lead = fitq_stage_bytes_warp(wrow + (size_t)b0 * kFitqT5BlockBytes, rem * kFitqT5BlockBytes, lane, sm_warp);
            __syncwarp();
            float sc = 0.0f;
            int32_t s0 = 0, s1 = 0;
            if (bi < rem) {
                int boff = lead + bi * kFitqT5BlockBytes;
                int bw = boff >> 2; bool odd = (boff & 2) != 0;
                sc = fitq_t5_smem_d(sm_warp, bw, odd);
                uint32_t q[4];
                fitq_decode_4steps_t5(sm_warp, bw, odd, sub, q);
                int4 xq0 = __ldg(reinterpret_cast<const int4*>(x0[b0 + bi].qs) + sub);
                int4 xq1 = __ldg(reinterpret_cast<const int4*>(x1[b0 + bi].qs) + sub);
                s0 = fitq_dp4a_u8s8(q[0], xq0.x, s0); s0 = fitq_dp4a_u8s8(q[1], xq0.y, s0);
                s0 = fitq_dp4a_u8s8(q[2], xq0.z, s0); s0 = fitq_dp4a_u8s8(q[3], xq0.w, s0);
                s1 = fitq_dp4a_u8s8(q[0], xq1.x, s1); s1 = fitq_dp4a_u8s8(q[1], xq1.y, s1);
                s1 = fitq_dp4a_u8s8(q[2], xq1.z, s1); s1 = fitq_dp4a_u8s8(q[3], xq1.w, s1);
            }
            __syncwarp();
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
            float v0 = 0.0f, v1 = 0.0f;
            if (bi < rem && sub == 0) {
                v0 = __fmaf_rn(-kFitqT5Centre, __ldg(&x0[b0 + bi].sum_a), (float)s0) * (sc * __ldg(&x0[b0 + bi].scale));
                v1 = __fmaf_rn(-kFitqT5Centre, __ldg(&x1[b0 + bi].sum_a), (float)s1) * (sc * __ldg(&x1[b0 + bi].scale));
            }
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
            a0 += v0; a1 += v1;
        }
        acc[0] = a0; acc[1] = a1;
        return;
    }
    for (int b0 = 0; b0 < nb; b0 += 4) {
        int rem = min(4, nb - b0);
        int lead = fitq_stage_bytes_warp(wrow + (size_t)b0 * kFitqT5BlockBytes, rem * kFitqT5BlockBytes, lane, sm_warp);
        __syncwarp();
        float sc = 0.0f;
        int32_t idot[4] = {0, 0, 0, 0};
        if (bi < rem) {
            int boff = lead + bi * kFitqT5BlockBytes;
            int bw = boff >> 2; bool odd = (boff & 2) != 0;
            sc = fitq_t5_smem_d(sm_warp, bw, odd);
            uint32_t q[4];
            fitq_decode_4steps_t5(sm_warp, bw, odd, sub, q);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    const sm70_fitq_act128_blk* ax = x_act + (size_t)idx_arr[c] * nb + (b0 + bi);
                    int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                    int32_t s = 0;
                    s = fitq_dp4a_u8s8(q[0], xq4.x, s);
                    s = fitq_dp4a_u8s8(q[1], xq4.y, s);
                    s = fitq_dp4a_u8s8(q[2], xq4.z, s);
                    s = fitq_dp4a_u8s8(q[3], xq4.w, s);
                    idot[c] = s;
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                int32_t s = idot[c];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                    const sm70_fitq_act128_blk* ax = x_act + (size_t)idx_arr[c] * nb + (b0 + bi);
                    v = __fmaf_rn(-kFitqT5Centre, __ldg(&ax->sum_a), (float)s) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc[c] += v;
            }
        }
    }
}

// ---- M <= 8 Fast Fused Gate+Up+SwiGLU -> Direct FitqAct128 (eliminates mid_f16 + fwht launch!) ----
__global__ void __launch_bounds__(256, 3) sm70_fitq_t5_moe_gate_up_to_fitq_kernel(
    const sm70_fitq_act128_blk* __restrict__ x_fitq,
    const uint8_t* __restrict__ gate_t5,
    const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    sm70_fitq_act128_blk* __restrict__ mid_fitq,
    int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_w[8][kSmWords];
    __shared__ float s_mid[4][128];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int32_t blk128 = blockIdx.x;
    const int32_t n_base = blk128 << 7;
    if (n_base >= N) return;
    const int32_t nb = K >> 7;
    const int32_t out_nb = N >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* g_e = gate_t5 + (size_t)grp.le * exp_bytes;
        const uint8_t* u_e = up_t5   + (size_t)grp.le * exp_bytes;
        for (int pass = 0; pass < 16; ++pass) {
            const int32_t n_off = pass * 8 + wid;
            const int32_t n = n_base + n_off;
            float ga[4], ua[4];
            fitq_t5_dot_row_grp(g_e + (size_t)n * row_bytes, x_fitq, nb, grp.tok, grp.count, lane, sm_w[wid], ga);
            fitq_t5_dot_row_grp(u_e + (size_t)n * row_bytes, x_fitq, nb, grp.tok, grp.count, lane, sm_w[wid], ua);
            if (lane == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < grp.count) {
                        float gv = ga[c];
                        float sg = gv / (1.0f + __expf(-gv));
                        s_mid[c][n_off] = sg * ua[c];
                    }
                }
            }
        }
        __syncthreads();
        if (wid < grp.count) {
            const int i0 = lane * 4;
            fitq_quant_warp_to_blk(
                s_mid[wid][i0 + 0], s_mid[wid][i0 + 1], s_mid[wid][i0 + 2], s_mid[wid][i0 + 3],
                lane, mid_fitq + (size_t)grp.slot[wid] * out_nb + blk128);
        }
        __syncthreads();
    }
}

// ---- M <= 8 Fast Direct FP16 MoE Down (eliminates memset + atomicAdd + f32_to_f16!) ----
template <int TM>
__global__ void __launch_bounds__(256, 3) sm70_fitq_t5_moe_down_direct_f16_kernel(
    const sm70_fitq_act128_blk* __restrict__ mid_fitq,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16,
    int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_w[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int32_t n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;

    float out_acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) out_acc[m] = 0.0f;

    for (int32_t gidx = 0; gidx < num_groups; ++gidx) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* drow = down_t5 + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        float acc[4];
        fitq_t5_dot_row_grp(drow, mid_fitq, nb, grp.slot, grp.count, lane, sm_w[wid], acc);
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    out_acc[grp.tok[c]] += acc[c] * grp.w[c];
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            y_f16[(size_t)m * N + n] = __float2half(out_acc[m]);
        }
    }
}

// ---- General M > 8 kernels (prefill / large batch) ----
__global__ void __launch_bounds__(256, 3) sm70_fitq_t5_moe_gate_up_swiglu_kernel(
    const sm70_fitq_act128_blk* __restrict__ x_fitq,
    const uint8_t* __restrict__ gate_t5,
    const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16,
    int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_w[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int32_t n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* grow = gate_t5 + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        const uint8_t* urow = up_t5   + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        float ga[4], ua[4];
        fitq_t5_dot_row_grp(grow, x_fitq, nb, grp.tok, grp.count, lane, sm_w[wid], ga);
        fitq_t5_dot_row_grp(urow, x_fitq, nb, grp.tok, grp.count, lane, sm_w[wid], ua);
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    float gv = ga[c];
                    float sg = gv / (1.0f + __expf(-gv));
                    mid_f16[(size_t)grp.slot[c] * N + n] = __float2half(sg * ua[c]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 3) sm70_fitq_t5_moe_down_kernel(
    const sm70_fitq_act128_blk* __restrict__ mid_fitq,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32,
    int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_w[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int32_t n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* drow = down_t5 + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        float acc[4];
        fitq_t5_dot_row_grp(drow, mid_fitq, nb, grp.slot, grp.count, lane, sm_w[wid], acc);
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < grp.count) {
                    atomicAdd(&y_f32[(size_t)grp.tok[c] * N + n], acc[c] * grp.w[c]);
                }
            }
        }
    }
}

struct sm70_moe_grp8_t {
    int32_t le;
    int32_t count;
    int32_t tok[8];
    int32_t slot[8];
    float w[8];
};

__global__ void __launch_bounds__(256)
sm70_moe_build_groups8_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    sm70_moe_grp8_t* __restrict__ groups,
    int32_t* __restrict__ d_num_groups,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_goff[512];
    const int tid = threadIdx.x;
    const int total = M * top_k;
    for (int e = tid; e < e_local; e += 256) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int goff = 0;
        for (int e = 0; e < e_local; ++e) {
            s_goff[e] = goff;
            goff += (s_cnt[e] + 7) >> 3;
        }
        *d_num_groups = goff;
    }
    __syncthreads();
    for (int e = tid; e < e_local; e += 256) {
        int c = s_cnt[e];
        int ng = (c + 7) >> 3;
        int g0 = s_goff[e];
        for (int i = 0; i < ng; ++i) {
            int rem = c - (i << 3);
            groups[g0 + i].le = e;
            groups[g0 + i].count = rem > 8 ? 8 : rem;
        }
    }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) {
            int idx = atomicAdd(&s_cur[le], 1);
            int gi = s_goff[le] + (idx >> 3);
            int j = idx & 7;
            groups[gi].tok[j] = s / top_k;
            groups[gi].slot[j] = s;
            groups[gi].w[j] = topk_weights[s];
        }
    }
}

__device__ __forceinline__ int fitq_load_328_regs(
    const uint8_t* __restrict__ src, int nbytes, int lane,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r_lead, uint32_t& r_tail
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    int lead = (int)(addr & 15u);
    uintptr_t a0 = (addr + 15u) & ~uintptr_t(15);
    uintptr_t end = addr + (uintptr_t)nbytes;
    uintptr_t a1 = end & ~uintptr_t(15);
    int n_u4 = (a1 > a0) ? (int)((a1 - a0) >> 4) : 0;
    int n_pre16 = (int)((a0 - addr) >> 1);
    int n_suf16 = (int)((end - a1) >> 1);
    if (lane < n_u4) {
        uint4 v4 = lucy_ld_w_u4(reinterpret_cast<const uint4*>(a0) + lane);
        r0 = v4.x; r1 = v4.y; r2 = v4.z; r_lead = v4.w;
    }
    uint32_t pre_v = 0u, suf_v = 0u;
    if (lane < n_pre16) {
        pre_v = (uint32_t)lucy_ld_w_u16(reinterpret_cast<const uint16_t*>(addr) + lane);
    }
    if (lane < n_suf16) {
        suf_v = (uint32_t)lucy_ld_w_u16(reinterpret_cast<const uint16_t*>(a1) + lane);
    }
    r_tail = pre_v | (suf_v << 16);
    return lead;
#else
    uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    int lead = (int)(addr & 3u);
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    int total = lead + nbytes;
    int nw_full = total >> 2;
    int first_full = lead ? 1 : 0;
    if (lead && lane == 0) r_lead = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    int i0 = first_full + lane;
    if (i0 < nw_full) r0 = fitq_ld_cs_u32(s4 + i0);
    if (i0 + 32 < nw_full) r1 = fitq_ld_cs_u32(s4 + i0 + 32);
    if (i0 + 64 < nw_full) r2 = fitq_ld_cs_u32(s4 + i0 + 64);
    if ((total & 2) != 0 && lane == 0) r_tail = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    return lead;
#endif
}

__device__ __forceinline__ void fitq_store_328_smem(
    int lead, int nbytes, int lane, uint32_t* sm_u32,
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r_lead, uint32_t r_tail
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int first_u4 = (lead != 0) ? 1 : 0;
    int off_a0 = first_u4 << 4;
    int end_off = lead + nbytes;
    int off_a1 = end_off & ~15;
    int n_u4 = (off_a1 > off_a0) ? ((off_a1 - off_a0) >> 4) : 0;
    int n_pre16 = (off_a0 - lead) >> 1;
    int n_suf16 = (end_off - off_a1) >> 1;
    if (lane < n_u4) {
        uint4 v4 = make_uint4(r0, r1, r2, r_lead);
        reinterpret_cast<uint4*>(sm_u32)[first_u4 + lane] = v4;
    }
    uint16_t* sm16 = reinterpret_cast<uint16_t*>(sm_u32);
    if (lane < n_pre16) {
        sm16[(lead >> 1) + lane] = (uint16_t)(r_tail & 0xFFFFu);
    }
    if (lane < n_suf16) {
        sm16[(off_a1 >> 1) + lane] = (uint16_t)(r_tail >> 16);
    }
#else
    int total = lead + nbytes;
    int nw_full = total >> 2;
    int first_full = lead ? 1 : 0;
    if (lead && lane == 0) sm_u32[0] = r_lead;
    int i0 = first_full + lane;
    if (i0 < nw_full) sm_u32[i0] = r0;
    if (i0 + 32 < nw_full) sm_u32[i0 + 32] = r1;
    if (i0 + 64 < nw_full) sm_u32[i0 + 64] = r2;
    if ((total & 2) != 0 && lane == 0) sm_u32[nw_full] = r_tail;
#endif
}

template<int CMAX>
__device__ __forceinline__ void fitq_t5_dot_2rows_pf(
    const uint8_t* __restrict__ row0,
    const uint8_t* __restrict__ row1,
    const sm70_fitq_act128_blk* __restrict__ x_act,
    int32_t nb,
    const int32_t* __restrict__ sh_idx,
    int32_t cnt, int lane, uint32_t* sm0, uint32_t* sm1,
    float a0[CMAX], float a1[CMAX]
) {
    const int bi = lane >> 3;
    const int sub = lane & 7;
    #pragma unroll
    for (int c = 0; c < CMAX; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    int rem = min(4, nb);
    int nbytes = rem * kFitqT5BlockBytes;
    uint32_t g0=0,g1=0,g2=0,gl=0,gt=0, u0=0,u1=0,u2=0,ul=0,ut=0;
    int lead0 = fitq_load_328_regs(row0, nbytes, lane, g0, g1, g2, gl, gt);
    int lead1 = fitq_load_328_regs(row1, nbytes, lane, u0, u1, u2, ul, ut);

    for (int b0 = 0; b0 < nb; b0 += 4) {
        fitq_store_328_smem(lead0, nbytes, lane, sm0, g0, g1, g2, gl, gt);
        fitq_store_328_smem(lead1, nbytes, lane, sm1, u0, u1, u2, ul, ut);
        __syncwarp();
        float sc0 = 0.0f, sc1 = 0.0f;
        uint32_t q0[4] = {0,0,0,0}, q1[4] = {0,0,0,0};
        if (bi < rem) {
            int o0 = lead0 + bi * kFitqT5BlockBytes;
            sc0 = fitq_t5_smem_d(sm0, o0 >> 2, (o0 & 2) != 0);
            fitq_decode_4steps_t5(sm0, o0 >> 2, (o0 & 2) != 0, sub, q0);
            int o1 = lead1 + bi * kFitqT5BlockBytes;
            sc1 = fitq_t5_smem_d(sm1, o1 >> 2, (o1 & 2) != 0);
            fitq_decode_4steps_t5(sm1, o1 >> 2, (o1 & 2) != 0, sub, q1);
        }
        int next_b0 = b0 + 4;
        int next_rem = 0, next_nb = 0, nlead0 = 0, nlead1 = 0;
        if (next_b0 < nb) {
            next_rem = min(4, nb - next_b0);
            next_nb = next_rem * kFitqT5BlockBytes;
            nlead0 = fitq_load_328_regs(row0 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, g0, g1, g2, gl, gt);
            nlead1 = fitq_load_328_regs(row1 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, u0, u1, u2, ul, ut);
        }
        #pragma unroll
        for (int c = 0; c < CMAX; ++c) {
            if (c < cnt) {
                int32_t s0 = 0, s1 = 0;
                const sm70_fitq_act128_blk* ax = x_act + (size_t)sh_idx[c] * nb + (b0 + bi);
                if (bi < rem) {
                    int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                    s0 = fitq_dp4a_u8s8(q0[0], xq4.x, s0); s0 = fitq_dp4a_u8s8(q0[1], xq4.y, s0);
                    s0 = fitq_dp4a_u8s8(q0[2], xq4.z, s0); s0 = fitq_dp4a_u8s8(q0[3], xq4.w, s0);
                    s1 = fitq_dp4a_u8s8(q1[0], xq4.x, s1); s1 = fitq_dp4a_u8s8(q1[1], xq4.y, s1);
                    s1 = fitq_dp4a_u8s8(q1[2], xq4.z, s1); s1 = fitq_dp4a_u8s8(q1[3], xq4.w, s1);
                }
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                if (bi < rem && sub == 0) {
                    float sum_a = __ldg(&ax->sum_a);
                    float xsc = __ldg(&ax->scale);
                    a0[c] += __fmaf_rn(-kFitqT5Centre, sum_a, (float)s0) * (sc0 * xsc);
                    a1[c] += __fmaf_rn(-kFitqT5Centre, sum_a, (float)s1) * (sc1 * xsc);
                }
            }
        }
        rem = next_rem; nbytes = next_nb; lead0 = nlead0; lead1 = nlead1;
    }
    #pragma unroll
    for (int c = 0; c < CMAX; ++c) {
        if (c < cnt) {
            float v0 = (sub == 0) ? a0[c] : 0.0f;
            float v1 = (sub == 0) ? a1[c] : 0.0f;
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
            a0[c] = v0; a1[c] = v1;
        }
    }
}

/* Blackwell M<=3 dual-row prefetched Gate+Up+SwiGLU with 128-bit streaming loads */
__global__ void __launch_bounds__(256, 4)
sm121_fitq_t5_moe_m1_gate_up_kernel(
    const sm70_fitq_act128_blk* __restrict__ x_fitq,
    const uint8_t* __restrict__ gate_t5, const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp_unit* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = 92;
    alignas(16) __shared__ uint32_t sm_g[8][kSmWords];
    alignas(16) __shared__ uint32_t sm_u[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int32_t n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* grow = gate_t5 + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        const uint8_t* urow = up_t5   + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        if (grp.count == 1) {
            float ga[1], ua[1];
            fitq_t5_dot_2rows_pf<1>(grow, urow, x_fitq, nb, grp.tok, 1, lane, sm_g[wid], sm_u[wid], ga, ua);
            if (lane == 0) {
                float gv = ga[0];
                mid_f16[(size_t)grp.slot[0] * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * ua[0]);
            }
        } else {
            float ga[4], ua[4];
            fitq_t5_dot_2rows_pf<4>(grow, urow, x_fitq, nb, grp.tok, grp.count, lane, sm_g[wid], sm_u[wid], ga, ua);
            if (lane == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < grp.count) {
                        float gv = ga[c];
                        mid_f16[(size_t)grp.slot[c] * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * ua[c]);
                    }
                }
            }
        }
    }
}

/* Blackwell M<=3 2-row-per-warp next-expert-prefetched direct FP16 MoE Down (nb==4, zero atomics) */
template <int TM>
__global__ void __launch_bounds__(256, 4)
sm121_fitq_t5_moe_m1_down2_direct_f16_kernel(
    const sm70_fitq_act128_blk* __restrict__ mid_fitq,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp_unit* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = 92;
    alignas(16) __shared__ uint32_t sm0[8][kSmWords];
    alignas(16) __shared__ uint32_t sm1[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int32_t n0 = (blockIdx.x * 8 + wid) * 2;
    if (n0 >= N) return;
    const size_t row_bytes = (size_t)4 * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    const int bi = lane >> 3, sub = lane & 7;
    const int nbytes = 4 * kFitqT5BlockBytes;
    float out0[TM], out1[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }
    if (num_groups > 0) {
        sm70_moe_grp_unit grp = groups[0];
        const uint8_t* r0 = down_t5 + (size_t)grp.le * exp_bytes + (size_t)n0 * row_bytes;
        uint32_t g0=0,g1=0,g2=0,gl=0,gt=0, u0=0,u1=0,u2=0,ul=0,ut=0;
        int lead0 = fitq_load_328_regs(r0, nbytes, lane, g0, g1, g2, gl, gt);
        int lead1 = fitq_load_328_regs(r0 + row_bytes, nbytes, lane, u0, u1, u2, ul, ut);
        for (int32_t gidx = 0; gidx < num_groups; ++gidx) {
            fitq_store_328_smem(lead0, nbytes, lane, sm0[wid], g0, g1, g2, gl, gt);
            fitq_store_328_smem(lead1, nbytes, lane, sm1[wid], u0, u1, u2, ul, ut);
            __syncwarp();
            int o0 = lead0 + bi * kFitqT5BlockBytes;
            float sc0 = fitq_t5_smem_d(sm0[wid], o0 >> 2, (o0 & 2) != 0);
            uint32_t q0[4];
            fitq_decode_4steps_t5(sm0[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
            int o1 = lead1 + bi * kFitqT5BlockBytes;
            float sc1 = fitq_t5_smem_d(sm1[wid], o1 >> 2, (o1 & 2) != 0);
            uint32_t q1[4];
            fitq_decode_4steps_t5(sm1[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
            sm70_moe_grp_unit nxt_grp;
            int nlead0 = 0, nlead1 = 0;
            if (gidx + 1 < num_groups) {
                nxt_grp = groups[gidx + 1];
                const uint8_t* nr0 = down_t5 + (size_t)nxt_grp.le * exp_bytes + (size_t)n0 * row_bytes;
                nlead0 = fitq_load_328_regs(nr0, nbytes, lane, g0, g1, g2, gl, gt);
                nlead1 = fitq_load_328_regs(nr0 + row_bytes, nbytes, lane, u0, u1, u2, ul, ut);
            }
            const int cnt = grp.count;
            #pragma unroll
            for (int c = 0; c < TM; ++c) {
                if (c < cnt) {
                    const sm70_fitq_act128_blk* ax = mid_fitq + (size_t)grp.slot[c] * 4 + bi;
                    int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                    int32_t s0 = 0, s1 = 0;
                    s0 = fitq_dp4a_u8s8(q0[0], xq4.x, s0); s0 = fitq_dp4a_u8s8(q0[1], xq4.y, s0);
                    s0 = fitq_dp4a_u8s8(q0[2], xq4.z, s0); s0 = fitq_dp4a_u8s8(q0[3], xq4.w, s0);
                    s1 = fitq_dp4a_u8s8(q1[0], xq4.x, s1); s1 = fitq_dp4a_u8s8(q1[1], xq4.y, s1);
                    s1 = fitq_dp4a_u8s8(q1[2], xq4.z, s1); s1 = fitq_dp4a_u8s8(q1[3], xq4.w, s1);
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                    float v0 = 0.0f, v1 = 0.0f;
                    if (sub == 0) {
                        float sum_a = __ldg(&ax->sum_a);
                        float xsc = __ldg(&ax->scale);
                        v0 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s0) * (sc0 * xsc);
                        v1 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s1) * (sc1 * xsc);
                    }
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                    if (lane == 0) {
                        float w = grp.w[c]; int tok = grp.tok[c];
                        out0[tok] += v0 * w;
                        out1[tok] += v1 * w;
                    }
                }
            }
            grp = nxt_grp; lead0 = nlead0; lead1 = nlead1;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            y_f16[(size_t)m * N + n0]     = __float2half(out0[m]);
            y_f16[(size_t)m * N + n0 + 1] = __float2half(out1[m]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
sm70_fitq_t5_moe_g8pf_gate_up_kernel(
    const sm70_fitq_act128_blk* __restrict__ x_fitq,
    const uint8_t* __restrict__ gate_t5, const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = 92;
    alignas(16) __shared__ uint32_t sm_g[8][kSmWords];
    alignas(16) __shared__ uint32_t sm_u[8][kSmWords];
    __shared__ float sm_ga[8][8];
    __shared__ float sm_ua[8][8];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t n = blockIdx.x * 8 + wid;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    const int bi = lane >> 3;
    const int sub = lane & 7;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        if (lane < 8) { sm_ga[wid][lane] = 0.0f; sm_ua[wid][lane] = 0.0f; }
        __syncthreads();
        if (n < N) {
            const int cnt = sh_grp.count;
            const uint8_t* row0 = gate_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            const uint8_t* row1 = up_t5   + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            int rem = min(4, nb);
            int nbytes = rem * kFitqT5BlockBytes;
            uint32_t g0 = 0, g1 = 0, g2 = 0, gl = 0, gt = 0, u0 = 0, u1 = 0, u2 = 0, ul = 0, ut = 0;
            int lead0 = fitq_load_328_regs(row0, nbytes, lane, g0, g1, g2, gl, gt);
            int lead1 = fitq_load_328_regs(row1, nbytes, lane, u0, u1, u2, ul, ut);
            for (int b0 = 0; b0 < nb; b0 += 4) {
                fitq_store_328_smem(lead0, nbytes, lane, sm_g[wid], g0, g1, g2, gl, gt);
                fitq_store_328_smem(lead1, nbytes, lane, sm_u[wid], u0, u1, u2, ul, ut);
                __syncwarp();
                float sc0 = 0.0f, sc1 = 0.0f;
                uint32_t q0[4] = {0, 0, 0, 0}, q1[4] = {0, 0, 0, 0};
                if (bi < rem) {
                    int o0 = lead0 + bi * kFitqT5BlockBytes;
                    sc0 = fitq_t5_smem_d(sm_g[wid], o0 >> 2, (o0 & 2) != 0);
                    fitq_decode_4steps_t5(sm_g[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
                    int o1 = lead1 + bi * kFitqT5BlockBytes;
                    sc1 = fitq_t5_smem_d(sm_u[wid], o1 >> 2, (o1 & 2) != 0);
                    fitq_decode_4steps_t5(sm_u[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
                }
                int next_b0 = b0 + 4;
                int next_rem = 0, next_nb = 0, nlead0 = 0, nlead1 = 0;
                if (next_b0 < nb) {
                    next_rem = min(4, nb - next_b0);
                    next_nb = next_rem * kFitqT5BlockBytes;
                    nlead0 = fitq_load_328_regs(row0 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, g0, g1, g2, gl, gt);
                    nlead1 = fitq_load_328_regs(row1 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, u0, u1, u2, ul, ut);
                }
                for (int c = 0; c < cnt; ++c) {
                    int32_t s0 = 0, s1 = 0;
                    const sm70_fitq_act128_blk* ax = x_fitq + (size_t)sh_grp.tok[c] * nb + (b0 + bi);
                    if (bi < rem) {
                        int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                        s0 = fitq_dp4a_u8s8(q0[0], xq4.x, s0); s0 = fitq_dp4a_u8s8(q0[1], xq4.y, s0);
                        s0 = fitq_dp4a_u8s8(q0[2], xq4.z, s0); s0 = fitq_dp4a_u8s8(q0[3], xq4.w, s0);
                        s1 = fitq_dp4a_u8s8(q1[0], xq4.x, s1); s1 = fitq_dp4a_u8s8(q1[1], xq4.y, s1);
                        s1 = fitq_dp4a_u8s8(q1[2], xq4.z, s1); s1 = fitq_dp4a_u8s8(q1[3], xq4.w, s1);
                    }
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                    float v0 = 0.0f, v1 = 0.0f;
                    if (bi < rem && sub == 0) {
                        float sum_a = __ldg(&ax->sum_a);
                        float xsc = __ldg(&ax->scale);
                        v0 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s0) * (sc0 * xsc);
                        v1 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s1) * (sc1 * xsc);
                    }
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                    if (lane == 0) { sm_ga[wid][c] += v0; sm_ua[wid][c] += v1; }
                }
                rem = next_rem; nbytes = next_nb; lead0 = nlead0; lead1 = nlead1;
            }
            __syncwarp();
            if (lane < cnt) {
                float gv = sm_ga[wid][lane];
                mid_f16[(size_t)sh_grp.slot[lane] * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * sm_ua[wid][lane]);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
sm70_fitq_t5_moe_g8pf_down2_nb4_kernel(
    const sm70_fitq_act128_blk* __restrict__ mid_fitq,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32, int32_t K, int32_t N
) {
    constexpr int kSmWords = 92;
    alignas(16) __shared__ uint32_t sm0[8][kSmWords];
    alignas(16) __shared__ uint32_t sm1[8][kSmWords];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t n0 = (blockIdx.x * 8 + wid) * 2;
    const size_t row_bytes = (size_t)4 * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    const int bi = lane >> 3;
    const int sub = lane & 7;
    const int nbytes = 4 * kFitqT5BlockBytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n0 + 1 < N) {
            const int cnt = sh_grp.count;
            const uint8_t* r0 = down_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n0 * row_bytes;
            const uint8_t* r1 = r0 + row_bytes;
            uint32_t g0 = 0, g1 = 0, g2 = 0, gl = 0, gt = 0, u0 = 0, u1 = 0, u2 = 0, ul = 0, ut = 0;
            int lead0 = fitq_load_328_regs(r0, nbytes, lane, g0, g1, g2, gl, gt);
            int lead1 = fitq_load_328_regs(r1, nbytes, lane, u0, u1, u2, ul, ut);
            fitq_store_328_smem(lead0, nbytes, lane, sm0[wid], g0, g1, g2, gl, gt);
            fitq_store_328_smem(lead1, nbytes, lane, sm1[wid], u0, u1, u2, ul, ut);
            __syncwarp();
            int o0 = lead0 + bi * kFitqT5BlockBytes;
            float sc0 = fitq_t5_smem_d(sm0[wid], o0 >> 2, (o0 & 2) != 0);
            uint32_t q0[4]; fitq_decode_4steps_t5(sm0[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
            int o1 = lead1 + bi * kFitqT5BlockBytes;
            float sc1 = fitq_t5_smem_d(sm1[wid], o1 >> 2, (o1 & 2) != 0);
            uint32_t q1[4]; fitq_decode_4steps_t5(sm1[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
            for (int c = 0; c < cnt; ++c) {
                const sm70_fitq_act128_blk* ax = mid_fitq + (size_t)sh_grp.slot[c] * 4 + bi;
                int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                int32_t s0 = 0, s1 = 0;
                s0 = fitq_dp4a_u8s8(q0[0], xq4.x, s0); s0 = fitq_dp4a_u8s8(q0[1], xq4.y, s0);
                s0 = fitq_dp4a_u8s8(q0[2], xq4.z, s0); s0 = fitq_dp4a_u8s8(q0[3], xq4.w, s0);
                s1 = fitq_dp4a_u8s8(q1[0], xq4.x, s1); s1 = fitq_dp4a_u8s8(q1[1], xq4.y, s1);
                s1 = fitq_dp4a_u8s8(q1[2], xq4.z, s1); s1 = fitq_dp4a_u8s8(q1[3], xq4.w, s1);
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                float v0 = 0.0f, v1 = 0.0f;
                if (sub == 0) {
                    float sum_a = __ldg(&ax->sum_a);
                    float xsc = __ldg(&ax->scale);
                    v0 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s0) * (sc0 * xsc);
                    v1 = __fmaf_rn(-kFitqT5Centre, sum_a, (float)s1) * (sc1 * xsc);
                }
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                if (lane == 0) {
                    float w = sh_grp.w[c]; int tok = sh_grp.tok[c];
                    atomicAdd(&y_f32[(size_t)tok * N + n0], v0 * w);
                    atomicAdd(&y_f32[(size_t)tok * N + n0 + 1], v1 * w);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
sm70_fitq_t5_moe_g8pf_down2_kernel(
    const sm70_fitq_act128_blk* __restrict__ mid_fitq,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32, int32_t K, int32_t N
) {
    constexpr int kSmWords = 92;
    alignas(16) __shared__ uint32_t sm0[8][kSmWords];
    alignas(16) __shared__ uint32_t sm1[8][kSmWords];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t n0 = (blockIdx.x * 8 + wid) * 2;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n0 + 1 < N) {
            const int cnt = sh_grp.count;
            const uint8_t* r0 = down_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n0 * row_bytes;
            const uint8_t* r1 = r0 + row_bytes;
            if (cnt <= 4) {
                float a0[4], a1[4];
                fitq_t5_dot_2rows_pf<4>(r0, r1, mid_fitq, nb, sh_grp.slot, cnt, lane, sm0[wid], sm1[wid], a0, a1);
                if (lane == 0) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) if (c < cnt) {
                        float w = sh_grp.w[c]; int tok = sh_grp.tok[c];
                        atomicAdd(&y_f32[(size_t)tok * N + n0], a0[c] * w);
                        atomicAdd(&y_f32[(size_t)tok * N + n0 + 1], a1[c] * w);
                    }
                }
            } else {
                float a0[8], a1[8];
                fitq_t5_dot_2rows_pf<8>(r0, r1, mid_fitq, nb, sh_grp.slot, cnt, lane, sm0[wid], sm1[wid], a0, a1);
                if (lane == 0) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) if (c < cnt) {
                        float w = sh_grp.w[c]; int tok = sh_grp.tok[c];
                        atomicAdd(&y_f32[(size_t)tok * N + n0], a0[c] * w);
                        atomicAdd(&y_f32[(size_t)tok * N + n0 + 1], a1[c] * w);
                    }
                }
            }
        }
        __syncthreads();
    }
}

#ifdef LUCY_TARGET_SM60
static __device__ __forceinline__ void sm60_fitq_u8x4_to_h2x2_div16(
    uint32_t qv, __half2& w01, __half2& w23
) {
    const __half2 bias = __float2half2_rn(-39.15625f);
    uint32_t u01 = 0x50005000u | ((qv & 0x000000FFu) << 1) | ((qv & 0x0000FF00u) << 9);
    uint32_t u23 = 0x50005000u | ((qv >> 15) & 0x000001FEu) | ((qv >> 7) & 0x01FE0000u);
    w01 = __hadd2(*reinterpret_cast<const __half2*>(&u01), bias);
    w23 = __hadd2(*reinterpret_cast<const __half2*>(&u23), bias);
}

__global__ void __launch_bounds__(256)
sm60_fitq_fwht128_f16_rows_kernel(const __half* __restrict__ x, __half* __restrict__ dst, int32_t M, int32_t K) {
    int32_t nb = K >> 7;
    int32_t idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= M * nb) return;
    int32_t r = idx / nb, b = idx - r * nb;
    int lane = threadIdx.x & 31;
    size_t off = (size_t)r * K + b * 128 + lane * 4;
    const __half2* xh = reinterpret_cast<const __half2*>(x + off);
    float2 f01 = __half22float2(xh[0]);
    float2 f23 = __half22float2(xh[1]);
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    fitq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
    __half2* dh = reinterpret_cast<__half2*>(dst + off);
    dh[0] = __floats2half2_rn(v0, v1);
    dh[1] = __floats2half2_rn(v2, v3);
}

static __device__ __forceinline__ float sm60_fitq_hfma2_16(
    const __half2 w[8], const __half* __restrict__ xp_h
) {
    const uint4* xp = reinterpret_cast<const uint4*>(xp_h);
    uint4 xv0 = __ldg(xp + 0);
    uint4 xv1 = __ldg(xp + 1);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    __half2 acc = __hmul2(w[0], xh0[0]);
    acc = __hfma2(w[1], xh0[1], acc);
    acc = __hfma2(w[2], xh0[2], acc);
    acc = __hfma2(w[3], xh0[3], acc);
    acc = __hfma2(w[4], xh1[0], acc);
    acc = __hfma2(w[5], xh1[1], acc);
    acc = __hfma2(w[6], xh1[2], acc);
    acc = __hfma2(w[7], xh1[3], acc);
    float2 f2 = __half22float2(acc);
    return f2.x + f2.y;
}

__device__ __forceinline__ void sm60_fitq_t5_dot_row_grp_hfma2(
    const uint8_t* __restrict__ wrow,
    const __half* __restrict__ x_rot,
    int32_t nb,
    const int32_t* __restrict__ idx_arr,
    int32_t cnt, int lane, uint32_t* sm_warp, float acc[4]
) {
    const int bi = lane >> 3;
    const int sub = lane & 7;
    const int32_t K = nb << 7;
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    int rem = min(4, nb);
    int nbytes = rem * kFitqT5BlockBytes;
    uint32_t r0 = 0, r1 = 0, r2 = 0, rl = 0, rt = 0;
    int lead = fitq_load_328_regs(wrow, nbytes, lane, r0, r1, r2, rl, rt);
    for (int b0 = 0; b0 < nb; b0 += 4) {
        fitq_store_328_smem(lead, nbytes, lane, sm_warp, r0, r1, r2, rl, rt);
        __syncwarp();
        float sc = 0.0f;
        __half2 wh[8];
        if (bi < rem) {
            int boff = lead + bi * kFitqT5BlockBytes;
            int bw = boff >> 2; bool odd = (boff & 2) != 0;
            sc = fitq_t5_smem_d(sm_warp, bw, odd) * 16.0f;
            uint32_t q[4];
            fitq_decode_4steps_t5(sm_warp, bw, odd, sub, q);
            sm60_fitq_u8x4_to_h2x2_div16(q[0], wh[0], wh[1]);
            sm60_fitq_u8x4_to_h2x2_div16(q[1], wh[2], wh[3]);
            sm60_fitq_u8x4_to_h2x2_div16(q[2], wh[4], wh[5]);
            sm60_fitq_u8x4_to_h2x2_div16(q[3], wh[6], wh[7]);
        }
        __syncwarp();
        int next_b0 = b0 + 4;
        int next_rem = 0, next_nb = 0, nlead = 0;
        if (next_b0 < nb) {
            next_rem = min(4, nb - next_b0);
            next_nb = next_rem * kFitqT5BlockBytes;
            nlead = fitq_load_328_regs(wrow + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, r0, r1, r2, rl, rt);
        }
        const int32_t boff_elem = (b0 + bi) * 128 + sub * 16;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                float s = (bi < rem) ? sm60_fitq_hfma2_16(wh, x_rot + (size_t)idx_arr[c] * K + boff_elem) : 0.0f;
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                if (bi < rem && sub == 0) acc[c] += s * sc;
            }
        }
        rem = next_rem; nbytes = next_nb; lead = nlead;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            float v = (sub == 0) ? acc[c] : 0.0f;
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[c] = v;
        }
    }
}

template<int CMAX>
__device__ __forceinline__ void sm60_fitq_t5_dot_2rows_pf_hfma2(
    const uint8_t* __restrict__ row0,
    const uint8_t* __restrict__ row1,
    const __half* __restrict__ x_rot,
    int32_t nb,
    const int32_t* __restrict__ sh_idx,
    int32_t cnt, int lane, uint32_t* sm0, uint32_t* sm1,
    float a0[CMAX], float a1[CMAX]
) {
    const int bi = lane >> 3;
    const int sub = lane & 7;
    const int32_t K = nb << 7;
    #pragma unroll
    for (int c = 0; c < CMAX; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    int rem = min(4, nb);
    int nbytes = rem * kFitqT5BlockBytes;
    uint32_t g0 = 0, g1 = 0, g2 = 0, gl = 0, gt = 0, u0 = 0, u1 = 0, u2 = 0, ul = 0, ut = 0;
    int lead0 = fitq_load_328_regs(row0, nbytes, lane, g0, g1, g2, gl, gt);
    int lead1 = fitq_load_328_regs(row1, nbytes, lane, u0, u1, u2, ul, ut);
    for (int b0 = 0; b0 < nb; b0 += 4) {
        fitq_store_328_smem(lead0, nbytes, lane, sm0, g0, g1, g2, gl, gt);
        fitq_store_328_smem(lead1, nbytes, lane, sm1, u0, u1, u2, ul, ut);
        __syncwarp();
        float sc0 = 0.0f, sc1 = 0.0f;
        __half2 w0[8], w1[8];
        if (bi < rem) {
            int o0 = lead0 + bi * kFitqT5BlockBytes;
            sc0 = fitq_t5_smem_d(sm0, o0 >> 2, (o0 & 2) != 0) * 16.0f;
            uint32_t q0[4];
            fitq_decode_4steps_t5(sm0, o0 >> 2, (o0 & 2) != 0, sub, q0);
            sm60_fitq_u8x4_to_h2x2_div16(q0[0], w0[0], w0[1]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[1], w0[2], w0[3]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[2], w0[4], w0[5]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[3], w0[6], w0[7]);
            int o1 = lead1 + bi * kFitqT5BlockBytes;
            sc1 = fitq_t5_smem_d(sm1, o1 >> 2, (o1 & 2) != 0) * 16.0f;
            uint32_t q1[4];
            fitq_decode_4steps_t5(sm1, o1 >> 2, (o1 & 2) != 0, sub, q1);
            sm60_fitq_u8x4_to_h2x2_div16(q1[0], w1[0], w1[1]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[1], w1[2], w1[3]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[2], w1[4], w1[5]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[3], w1[6], w1[7]);
        }
        __syncwarp();
        int next_b0 = b0 + 4;
        int next_rem = 0, next_nb = 0, nlead0 = 0, nlead1 = 0;
        if (next_b0 < nb) {
            next_rem = min(4, nb - next_b0);
            next_nb = next_rem * kFitqT5BlockBytes;
            nlead0 = fitq_load_328_regs(row0 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, g0, g1, g2, gl, gt);
            nlead1 = fitq_load_328_regs(row1 + (size_t)next_b0 * kFitqT5BlockBytes, next_nb, lane, u0, u1, u2, ul, ut);
        }
        const int32_t boff_elem = (b0 + bi) * 128 + sub * 16;
        #pragma unroll
        for (int c = 0; c < CMAX; ++c) {
            if (c < cnt) {
                float s0 = 0.0f, s1 = 0.0f;
                if (bi < rem) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x_rot + (size_t)sh_idx[c] * K + boff_elem);
                    uint4 xv0 = __ldg(xp + 0);
                    uint4 xv1 = __ldg(xp + 1);
                    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                    __half2 h0 = __hmul2(w0[0], xh0[0]);
                    __half2 h1 = __hmul2(w1[0], xh0[0]);
                    h0 = __hfma2(w0[1], xh0[1], h0); h1 = __hfma2(w1[1], xh0[1], h1);
                    h0 = __hfma2(w0[2], xh0[2], h0); h1 = __hfma2(w1[2], xh0[2], h1);
                    h0 = __hfma2(w0[3], xh0[3], h0); h1 = __hfma2(w1[3], xh0[3], h1);
                    h0 = __hfma2(w0[4], xh1[0], h0); h1 = __hfma2(w1[4], xh1[0], h1);
                    h0 = __hfma2(w0[5], xh1[1], h0); h1 = __hfma2(w1[5], xh1[1], h1);
                    h0 = __hfma2(w0[6], xh1[2], h0); h1 = __hfma2(w1[6], xh1[2], h1);
                    h0 = __hfma2(w0[7], xh1[3], h0); h1 = __hfma2(w1[7], xh1[3], h1);
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    s0 = f0.x + f0.y;
                    s1 = f1.x + f1.y;
                }
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                if (bi < rem && sub == 0) {
                    a0[c] += s0 * sc0;
                    a1[c] += s1 * sc1;
                }
            }
        }
        rem = next_rem; nbytes = next_nb; lead0 = nlead0; lead1 = nlead1;
    }
    #pragma unroll
    for (int c = 0; c < CMAX; ++c) {
        if (c < cnt) {
            float v0 = (sub == 0) ? a0[c] : 0.0f;
            float v1 = (sub == 0) ? a1[c] : 0.0f;
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
            a0[c] = v0; a1[c] = v1;
        }
    }
}

__global__ void __launch_bounds__(256, 3)
sm60_fitq_t5_moe_gate_up_swiglu_hfma2_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ gate_t5, const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp_unit* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_g[8][kSmWords];
    __shared__ uint32_t sm_u[8][kSmWords];
    __shared__ sm70_moe_grp_unit sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int32_t n = blockIdx.x * 8 + wid;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n < N) {
            const uint8_t* grow = gate_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            const uint8_t* urow = up_t5   + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            float ga[4], ua[4];
            sm60_fitq_t5_dot_2rows_pf_hfma2<4>(grow, urow, x_rot, nb, sh_grp.tok, sh_grp.count, lane, sm_g[wid], sm_u[wid], ga, ua);
            if (lane == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) if (c < sh_grp.count) {
                    float gv = ga[c];
                    mid_f16[(size_t)sh_grp.slot[c] * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * ua[c]);
                }
            }
        }
        __syncthreads();
    }
}

template <int TM>
__global__ void __launch_bounds__(256, 3)
sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp_unit* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_w[8][kSmWords];
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int32_t n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    float out_acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) out_acc[m] = 0.0f;
    for (int32_t gidx = 0; gidx < num_groups; ++gidx) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const uint8_t* drow = down_t5 + (size_t)grp.le * exp_bytes + (size_t)n * row_bytes;
        float acc[4];
        sm60_fitq_t5_dot_row_grp_hfma2(drow, mid_rot, nb, grp.slot, grp.count, lane, sm_w[wid], acc);
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) if (c < grp.count) {
                out_acc[grp.tok[c]] += acc[c] * grp.w[c];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) y_f16[(size_t)m * N + n] = __float2half(out_acc[m]);
    }
}

__global__ void __launch_bounds__(256, 4)
sm60_fitq_t5_moe_g8pf_gate_up_hfma2_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ gate_t5, const uint8_t* __restrict__ up_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ mid_f16, int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm_g[8][kSmWords];
    __shared__ uint32_t sm_u[8][kSmWords];
    __shared__ float sm_acc[8][2][8];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int bi = lane >> 3, sub = lane & 7;
    const int32_t n = blockIdx.x * 8 + wid;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n < N) {
            const int cnt = sh_grp.count;
            if (lane < cnt) {
                sm_acc[wid][0][lane] = 0.0f;
                sm_acc[wid][1][lane] = 0.0f;
            }
            __syncwarp();
            const uint8_t* grow = gate_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            const uint8_t* urow = up_t5   + (size_t)sh_grp.le * exp_bytes + (size_t)n * row_bytes;
            for (int b0 = 0; b0 < nb; b0 += 4) {
                const int rem = min(4, nb - b0);
                const int nbytes = rem * kFitqT5BlockBytes;
                uint32_t r0, r1, r2, rl, rt;
                int lead0 = fitq_load_328_regs(grow + (size_t)b0 * kFitqT5BlockBytes, nbytes, lane, r0, r1, r2, rl, rt);
                fitq_store_328_smem(lead0, nbytes, lane, sm_g[wid], r0, r1, r2, rl, rt);
                int lead1 = fitq_load_328_regs(urow + (size_t)b0 * kFitqT5BlockBytes, nbytes, lane, r0, r1, r2, rl, rt);
                fitq_store_328_smem(lead1, nbytes, lane, sm_u[wid], r0, r1, r2, rl, rt);
                __syncwarp();
                float sc0 = 0.0f, sc1 = 0.0f;
                __half2 w0[8], w1[8];
                if (bi < rem) {
                    int o0 = lead0 + bi * kFitqT5BlockBytes;
                    sc0 = fitq_t5_smem_d(sm_g[wid], o0 >> 2, (o0 & 2) != 0) * 16.0f;
                    uint32_t q0[4];
                    fitq_decode_4steps_t5(sm_g[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[0], w0[0], w0[1]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[1], w0[2], w0[3]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[2], w0[4], w0[5]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[3], w0[6], w0[7]);
                    int o1 = lead1 + bi * kFitqT5BlockBytes;
                    sc1 = fitq_t5_smem_d(sm_u[wid], o1 >> 2, (o1 & 2) != 0) * 16.0f;
                    uint32_t q1[4];
                    fitq_decode_4steps_t5(sm_u[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[0], w1[0], w1[1]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[1], w1[2], w1[3]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[2], w1[4], w1[5]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[3], w1[6], w1[7]);
                }
                const int32_t boff_elem = (b0 + bi) * 128 + sub * 16;
                for (int c = 0; c < cnt; ++c) {
                    float s0 = 0.0f, s1 = 0.0f;
                    if (bi < rem) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_rot + (size_t)sh_grp.tok[c] * K + boff_elem);
                        uint4 xv0 = __ldg(xp + 0);
                        uint4 xv1 = __ldg(xp + 1);
                        const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                        const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                        __half2 h0 = __hmul2(w0[0], xh0[0]);
                        __half2 h1 = __hmul2(w1[0], xh0[0]);
                        h0 = __hfma2(w0[1], xh0[1], h0); h1 = __hfma2(w1[1], xh0[1], h1);
                        h0 = __hfma2(w0[2], xh0[2], h0); h1 = __hfma2(w1[2], xh0[2], h1);
                        h0 = __hfma2(w0[3], xh0[3], h0); h1 = __hfma2(w1[3], xh0[3], h1);
                        h0 = __hfma2(w0[4], xh1[0], h0); h1 = __hfma2(w1[4], xh1[0], h1);
                        h0 = __hfma2(w0[5], xh1[1], h0); h1 = __hfma2(w1[5], xh1[1], h1);
                        h0 = __hfma2(w0[6], xh1[2], h0); h1 = __hfma2(w1[6], xh1[2], h1);
                        h0 = __hfma2(w0[7], xh1[3], h0); h1 = __hfma2(w1[7], xh1[3], h1);
                        float2 f0 = __half22float2(h0);
                        float2 f1 = __half22float2(h1);
                        s0 = f0.x + f0.y;
                        s1 = f1.x + f1.y;
                    }
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                    float v0 = (bi < rem && sub == 0) ? (s0 * sc0) : 0.0f;
                    float v1 = (bi < rem && sub == 0) ? (s1 * sc1) : 0.0f;
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                    if (lane == 0) {
                        sm_acc[wid][0][c] += v0;
                        sm_acc[wid][1][c] += v1;
                    }
                }
                __syncwarp();
            }
            __syncwarp();
            if (lane < cnt) {
                float gv = sm_acc[wid][0][lane];
                float uv = sm_acc[wid][1][lane];
                mid_f16[(size_t)sh_grp.slot[lane] * N + n] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
sm60_fitq_t5_moe_g8pf_down2_nb4_hfma2_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    constexpr int nbytes = 4 * kFitqT5BlockBytes;
    __shared__ uint32_t sm0[8][kSmWords];
    __shared__ uint32_t sm1[8][kSmWords];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int bi = lane >> 3, sub = lane & 7;
    const int32_t n0 = (blockIdx.x * 8 + wid) * 2;
    const size_t row_bytes = (size_t)nbytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    const int32_t boff_elem = bi * 128 + sub * 16;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n0 + 1 < N) {
            const int cnt = sh_grp.count;
            const uint8_t* row0 = down_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n0 * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            uint32_t r0, r1, r2, rl, rt;
            int lead0 = fitq_load_328_regs(row0, nbytes, lane, r0, r1, r2, rl, rt);
            fitq_store_328_smem(lead0, nbytes, lane, sm0[wid], r0, r1, r2, rl, rt);
            int lead1 = fitq_load_328_regs(row1, nbytes, lane, r0, r1, r2, rl, rt);
            fitq_store_328_smem(lead1, nbytes, lane, sm1[wid], r0, r1, r2, rl, rt);
            __syncwarp();
            int o0 = lead0 + bi * kFitqT5BlockBytes;
            float sc0 = fitq_t5_smem_d(sm0[wid], o0 >> 2, (o0 & 2) != 0) * 16.0f;
            uint32_t q0[4];
            fitq_decode_4steps_t5(sm0[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
            __half2 w0[8], w1[8];
            sm60_fitq_u8x4_to_h2x2_div16(q0[0], w0[0], w0[1]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[1], w0[2], w0[3]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[2], w0[4], w0[5]);
            sm60_fitq_u8x4_to_h2x2_div16(q0[3], w0[6], w0[7]);
            int o1 = lead1 + bi * kFitqT5BlockBytes;
            float sc1 = fitq_t5_smem_d(sm1[wid], o1 >> 2, (o1 & 2) != 0) * 16.0f;
            uint32_t q1[4];
            fitq_decode_4steps_t5(sm1[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
            sm60_fitq_u8x4_to_h2x2_div16(q1[0], w1[0], w1[1]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[1], w1[2], w1[3]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[2], w1[4], w1[5]);
            sm60_fitq_u8x4_to_h2x2_div16(q1[3], w1[6], w1[7]);
            for (int c = 0; c < cnt; ++c) {
                const uint4* xp = reinterpret_cast<const uint4*>(mid_rot + (size_t)sh_grp.slot[c] * 512 + boff_elem);
                uint4 xv0 = __ldg(xp + 0);
                uint4 xv1 = __ldg(xp + 1);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 h0 = __hmul2(w0[0], xh0[0]);
                __half2 h1 = __hmul2(w1[0], xh0[0]);
                h0 = __hfma2(w0[1], xh0[1], h0); h1 = __hfma2(w1[1], xh0[1], h1);
                h0 = __hfma2(w0[2], xh0[2], h0); h1 = __hfma2(w1[2], xh0[2], h1);
                h0 = __hfma2(w0[3], xh0[3], h0); h1 = __hfma2(w1[3], xh0[3], h1);
                h0 = __hfma2(w0[4], xh1[0], h0); h1 = __hfma2(w1[4], xh1[0], h1);
                h0 = __hfma2(w0[5], xh1[1], h0); h1 = __hfma2(w1[5], xh1[1], h1);
                h0 = __hfma2(w0[6], xh1[2], h0); h1 = __hfma2(w1[6], xh1[2], h1);
                h0 = __hfma2(w0[7], xh1[3], h0); h1 = __hfma2(w1[7], xh1[3], h1);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                float s0 = f0.x + f0.y;
                float s1 = f1.x + f1.y;
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                float v0 = (sub == 0) ? (s0 * sc0) : 0.0f;
                float v1 = (sub == 0) ? (s1 * sc1) : 0.0f;
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                if (lane == 0) {
                    float w = sh_grp.w[c]; int tok = sh_grp.tok[c];
                    atomicAdd(&y_f32[(size_t)tok * N + n0], v0 * w);
                    atomicAdd(&y_f32[(size_t)tok * N + n0 + 1], v1 * w);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
sm60_fitq_t5_moe_g8pf_down2_hfma2_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ down_t5,
    const sm70_moe_grp8_t* __restrict__ groups, const int32_t* __restrict__ d_num_groups,
    float* __restrict__ y_f32, int32_t K, int32_t N
) {
    constexpr int kSmWords = (4 * kFitqT5BlockBytes + 7) / 4;
    __shared__ uint32_t sm0[8][kSmWords];
    __shared__ uint32_t sm1[8][kSmWords];
    __shared__ float sm_acc[8][2][8];
    __shared__ sm70_moe_grp8_t sh_grp;
    const int32_t num_groups = *d_num_groups;
    const int lane = threadIdx.x, wid = threadIdx.y;
    const int tid = wid * 32 + lane;
    const int bi = lane >> 3, sub = lane & 7;
    const int32_t n0 = (blockIdx.x * 8 + wid) * 2;
    const int32_t nb = K >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)N * row_bytes;
    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        if (tid == 0) sh_grp = groups[gidx];
        __syncthreads();
        if (n0 + 1 < N) {
            const int cnt = sh_grp.count;
            const uint8_t* row0 = down_t5 + (size_t)sh_grp.le * exp_bytes + (size_t)n0 * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            if (lane < cnt) {
                sm_acc[wid][0][lane] = 0.0f;
                sm_acc[wid][1][lane] = 0.0f;
            }
            __syncwarp();
            for (int b0 = 0; b0 < nb; b0 += 4) {
                const int rem = min(4, nb - b0);
                const int nbytes = rem * kFitqT5BlockBytes;
                uint32_t r0, r1, r2, rl, rt;
                int lead0 = fitq_load_328_regs(row0 + (size_t)b0 * kFitqT5BlockBytes, nbytes, lane, r0, r1, r2, rl, rt);
                fitq_store_328_smem(lead0, nbytes, lane, sm0[wid], r0, r1, r2, rl, rt);
                int lead1 = fitq_load_328_regs(row1 + (size_t)b0 * kFitqT5BlockBytes, nbytes, lane, r0, r1, r2, rl, rt);
                fitq_store_328_smem(lead1, nbytes, lane, sm1[wid], r0, r1, r2, rl, rt);
                __syncwarp();
                float sc0 = 0.0f, sc1 = 0.0f;
                __half2 w0[8], w1[8];
                if (bi < rem) {
                    int o0 = lead0 + bi * kFitqT5BlockBytes;
                    sc0 = fitq_t5_smem_d(sm0[wid], o0 >> 2, (o0 & 2) != 0) * 16.0f;
                    uint32_t q0[4];
                    fitq_decode_4steps_t5(sm0[wid], o0 >> 2, (o0 & 2) != 0, sub, q0);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[0], w0[0], w0[1]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[1], w0[2], w0[3]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[2], w0[4], w0[5]);
                    sm60_fitq_u8x4_to_h2x2_div16(q0[3], w0[6], w0[7]);
                    int o1 = lead1 + bi * kFitqT5BlockBytes;
                    sc1 = fitq_t5_smem_d(sm1[wid], o1 >> 2, (o1 & 2) != 0) * 16.0f;
                    uint32_t q1[4];
                    fitq_decode_4steps_t5(sm1[wid], o1 >> 2, (o1 & 2) != 0, sub, q1);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[0], w1[0], w1[1]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[1], w1[2], w1[3]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[2], w1[4], w1[5]);
                    sm60_fitq_u8x4_to_h2x2_div16(q1[3], w1[6], w1[7]);
                }
                const int32_t boff_elem = (b0 + bi) * 128 + sub * 16;
                for (int c = 0; c < cnt; ++c) {
                    float s0 = 0.0f, s1 = 0.0f;
                    if (bi < rem) {
                        const uint4* xp = reinterpret_cast<const uint4*>(mid_rot + (size_t)sh_grp.slot[c] * K + boff_elem);
                        uint4 xv0 = __ldg(xp + 0);
                        uint4 xv1 = __ldg(xp + 1);
                        const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
                        const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
                        __half2 h0 = __hmul2(w0[0], xh0[0]);
                        __half2 h1 = __hmul2(w1[0], xh0[0]);
                        h0 = __hfma2(w0[1], xh0[1], h0); h1 = __hfma2(w1[1], xh0[1], h1);
                        h0 = __hfma2(w0[2], xh0[2], h0); h1 = __hfma2(w1[2], xh0[2], h1);
                        h0 = __hfma2(w0[3], xh0[3], h0); h1 = __hfma2(w1[3], xh0[3], h1);
                        h0 = __hfma2(w0[4], xh1[0], h0); h1 = __hfma2(w1[4], xh1[0], h1);
                        h0 = __hfma2(w0[5], xh1[1], h0); h1 = __hfma2(w1[5], xh1[1], h1);
                        h0 = __hfma2(w0[6], xh1[2], h0); h1 = __hfma2(w1[6], xh1[2], h1);
                        h0 = __hfma2(w0[7], xh1[3], h0); h1 = __hfma2(w1[7], xh1[3], h1);
                        float2 f0 = __half22float2(h0);
                        float2 f1 = __half22float2(h1);
                        s0 = f0.x + f0.y;
                        s1 = f1.x + f1.y;
                    }
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
                    float v0 = (bi < rem && sub == 0) ? (s0 * sc0) : 0.0f;
                    float v1 = (bi < rem && sub == 0) ? (s1 * sc1) : 0.0f;
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
                    if (lane == 0) {
                        sm_acc[wid][0][c] += v0;
                        sm_acc[wid][1][c] += v1;
                    }
                }
                __syncwarp();
            }
            __syncwarp();
            if (lane < cnt) {
                float w = sh_grp.w[lane]; int tok = sh_grp.tok[lane];
                atomicAdd(&y_f32[(size_t)tok * N + n0], sm_acc[wid][0][lane] * w);
                atomicAdd(&y_f32[(size_t)tok * N + n0 + 1], sm_acc[wid][1][lane] * w);
            }
        }
        __syncthreads();
    }
}
#endif

struct sm70_fitq_ws {
    sm70_fitq_act128_blk* x_fitq;
    sm70_fitq_act128_blk* mid_fitq;
#ifdef LUCY_TARGET_SM60
    __half* x_rot_f16;
    __half* mid_rot_f16;
#endif
    sm70_moe_grp8_t* groups8;
    int32_t* d_num_groups8;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static sm70_fitq_ws s_fitq_ws[8] = {};
static bool sm70_ensure_fitq_ws(sm70_fitq_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_fitq && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    /* Keep previous allocations alive so captured CUDA graphs stay valid. */
#ifdef LUCY_TARGET_SM60
    int32_t cm = M > 512 ? M : 512;
#else
    int32_t cm = M > 512 ? M : 512;
#endif
    if (cm < ws.cap_m * 2) cm = ws.cap_m * 2;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_fitq, (size_t)cm * (ch >> 7) * sizeof(sm70_fitq_act128_blk)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_fitq, (size_t)cs * (ci >> 7) * sizeof(sm70_fitq_act128_blk)) != cudaSuccess) return false;
#ifdef LUCY_TARGET_SM60
    if (cudaMalloc(&ws.x_rot_f16, (size_t)cm * (size_t)ch * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_rot_f16, (size_t)cs * (size_t)ci * sizeof(__half)) != cudaSuccess) return false;
#endif
    if (cudaMalloc(&ws.groups8, (size_t)(512 + (cs >> 3) + 256) * sizeof(sm70_moe_grp8_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_num_groups8, sizeof(int32_t)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
}


struct sm70_moe_grp64_t {
    int32_t le;
    int32_t start;
    int32_t count;
};

#ifndef LUCY_NO_WMMA
__global__ void __launch_bounds__(256)
sm70_moe_build_hybrid_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    sm70_moe_grp8_t* __restrict__ grp8,
    int32_t* __restrict__ d_ng8,
    int32_t* __restrict__ g_tok,
    int32_t* __restrict__ g_slot,
    float* __restrict__ g_w,
    sm70_moe_grp64_t* __restrict__ grp64,
    int32_t* __restrict__ d_ng64,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t thresh
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_goff[512];
    const int tid = threadIdx.x;
    const int total = M * top_k;
    for (int e = tid; e < e_local; e += 256) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int g8 = 0, g64 = 0, off64 = 0;
        for (int e = 0; e < e_local; ++e) {
            int c = s_cnt[e];
            if (c == 0) { s_goff[e] = 0; s_off[e] = 0; }
            else if (c <= thresh) { s_goff[e] = g8; g8 += (c + 7) >> 3; s_off[e] = -1; }
            else { s_goff[e] = g64; s_off[e] = off64; off64 += c; g64 += (c + 63) >> 6; }
        }
        *d_ng8 = g8;
        *d_ng64 = g64;
    }
    __syncthreads();
    for (int e = tid; e < e_local; e += 256) {
        int c = s_cnt[e];
        if (c > 0 && c <= thresh) {
            int ng = (c + 7) >> 3;
            int g0 = s_goff[e];
            for (int i = 0; i < ng; ++i) {
                int rem = c - (i << 3);
                grp8[g0 + i].le = e;
                grp8[g0 + i].count = rem > 8 ? 8 : rem;
            }
        } else if (c > thresh) {
            int ng = (c + 63) >> 6;
            int g0 = s_goff[e];
            int off = s_off[e];
            for (int i = 0; i < ng; ++i) {
                int rem = c - (i << 6);
                grp64[g0 + i] = {e, off + (i << 6), rem > 64 ? 64 : rem};
            }
        }
    }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) {
            int c = s_cnt[le];
            int idx = atomicAdd(&s_cur[le], 1);
            if (c <= thresh) {
                int gi = s_goff[le] + (idx >> 3);
                int j = idx & 7;
                grp8[gi].tok[j] = s / top_k;
                grp8[gi].slot[j] = s;
                grp8[gi].w[j] = topk_weights[s];
            } else {
                int pos = s_off[le] + idx;
                g_tok[pos] = s / top_k;
                g_slot[pos] = s;
                g_w[pos] = topk_weights[s];
            }
        }
    }
}
#endif


__global__ void __launch_bounds__(256)
sm70_moe_build_groups64_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ g_tok,
    int32_t* __restrict__ g_slot,
    float* __restrict__ g_w,
    sm70_moe_grp64_t* __restrict__ grps,
    int32_t* __restrict__ d_num_grps,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_goff[512];
    const int tid = threadIdx.x;
    const int total = M * top_k;
    for (int e = tid; e < e_local; e += 256) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0, goff = 0;
        for (int e = 0; e < e_local; ++e) {
            int c = s_cnt[e];
            s_off[e] = off;
            s_goff[e] = goff;
            off += c;
            goff += (c + 63) >> 6;
        }
        *d_num_grps = goff;
    }
    __syncthreads();
    for (int s = tid; s < total; s += 256) {
        int le = topk_ids[s] - e_start;
        if (le >= 0 && le < e_local) {
            int pos = s_off[le] + atomicAdd(&s_cur[le], 1);
            g_tok[pos] = s / top_k;
            g_slot[pos] = s;
            g_w[pos] = topk_weights[s];
        }
    }
    for (int e = tid; e < e_local; e += 256) {
        int c = s_cnt[e];
        int off = s_off[e];
        int g0 = s_goff[e];
        int ng = (c + 63) >> 6;
        for (int i = 0; i < ng; ++i) {
            int rem = c - (i << 6);
            grps[g0 + i] = {e, off + (i << 6), rem > 64 ? 64 : rem};
        }
    }
}

#ifndef LUCY_NO_WMMA
__global__ void __launch_bounds__(256)
sm70_fitq_fwht128_f16_q8_rows_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ dst_f16,
    sm70_fitq_act128_blk* __restrict__ dst_q8,
    int32_t M, int32_t K
) {
    int32_t nb = K >> 7;
    int32_t idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= M * nb) return;
    int32_t r = idx / nb, b = idx - r * nb;
    int lane = threadIdx.x & 31;
    size_t off = (size_t)r * K + b * 128 + lane * 4;
    const __half2* xh = reinterpret_cast<const __half2*>(x + off);
    float2 f01 = __half22float2(xh[0]);
    float2 f23 = __half22float2(xh[1]);
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    fitq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
    __half2* dh = reinterpret_cast<__half2*>(dst_f16 + off);
    dh[0] = __floats2half2_rn(v0, v1);
    dh[1] = __floats2half2_rn(v2, v3);
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    float sc = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    uint32_t pk = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                  ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    sm70_fitq_act128_blk* blk = dst_q8 + idx;
    blk->qs[lane] = (int32_t)pk;
    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
    if (lane == 0) { blk->scale = sc; blk->sum_a = (float)lsum; }
}

__global__ void __launch_bounds__(256)
sm70_fitq_fwht128_f16_rows_kernel(const __half* __restrict__ x, __half* __restrict__ dst, int32_t M, int32_t K) {
    int32_t nb = K >> 7;
    int32_t idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= M * nb) return;
    int32_t r = idx / nb, b = idx - r * nb;
    int lane = threadIdx.x & 31;
    size_t off = (size_t)r * K + b * 128 + lane * 4;
    const __half2* xh = reinterpret_cast<const __half2*>(x + off);
    float2 f01 = __half22float2(xh[0]);
    float2 f23 = __half22float2(xh[1]);
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
    fitq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
    __half2* dh = reinterpret_cast<__half2*>(dst + off);
    dh[0] = __floats2half2_rn(v0, v1);
    dh[1] = __floats2half2_rn(v2, v3);
}

__device__ __forceinline__ void fitq_t5_dequant32x128_to_smem(
    const uint8_t* __restrict__ w_exp,
    size_t row_bytes,
    int32_t n0, int32_t N, int32_t b,
    int wid, int lane,
    uint32_t sh_raw[8][4][22],
    __half sh_B[32][136]
) {
    const int r_in_w = lane >> 3;
    const int sub = lane & 7;
    const int r_loc = wid * 4 + r_in_w;
    const int n = n0 + r_loc;
    if (n < N) {
        const uint8_t* src = w_exp + (size_t)n * row_bytes + (size_t)b * kFitqT5BlockBytes;
        uintptr_t addr = reinterpret_cast<uintptr_t>(src);
        int lead = (int)(addr & 3u);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        int total = lead + kFitqT5BlockBytes;
        int nw_full = total >> 2;
        int first_full = lead ? 1 : 0;
        uint32_t* sm = sh_raw[wid][r_in_w];
        if (lead && sub == 0) sm[0] = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
        for (int i = first_full + sub; i < nw_full; i += 8) sm[i] = fitq_ld_cs_u32(s4 + i);
        if ((total & 2) != 0 && sub == 0) sm[nw_full] = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
        __syncwarp();
        bool odd = (lead & 2) != 0;
        float sc = fitq_t5_smem_d(sm, 0, odd);
        uint32_t q[4];
        fitq_decode_4steps_t5(sm, 0, odd, sub, q);
        __half2* dst = reinterpret_cast<__half2*>(&sh_B[r_loc][sub * 16]);
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint32_t qw = q[st];
            float f0 = ((float)(qw & 0xFFu) - kFitqT5Centre) * sc;
            float f1 = ((float)((qw >> 8) & 0xFFu) - kFitqT5Centre) * sc;
            float f2 = ((float)((qw >> 16) & 0xFFu) - kFitqT5Centre) * sc;
            float f3 = ((float)((qw >> 24) & 0xFFu) - kFitqT5Centre) * sc;
            dst[st * 2 + 0] = __floats2half2_rn(f0, f1);
            dst[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
    } else {
        __syncwarp();
        __half2* dst = reinterpret_cast<__half2*>(&sh_B[r_loc][sub * 16]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(0.0f, 0.0f);
    }
}

__global__ void __launch_bounds__(256, 2)
sm70_fitq_t5_moe_wmma_gate_up_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ gate_t5,
    const uint8_t* __restrict__ up_t5,
    const int32_t* __restrict__ g_tok,
    const int32_t* __restrict__ g_slot,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    __half* __restrict__ mid_f16,
    int32_t H, int32_t INTER
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    if (n0 >= INTER) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int nb = H >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)INTER * row_bytes;
    const int ng = *d_num_grps;

    __shared__ union {
        struct {
            __half A[64][136];
            __half B[32][136];
            uint32_t raw[8][4][22];
        } ab;
        struct {
            float G[8][16][16];
            float U[8][16][16];
        } gu;
    } sm;
    __shared__ int32_t sh_tok[64];
    __shared__ int32_t sh_slot[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) {
            sh_tok[tid] = g_tok[grp.start + tid];
            sh_slot[tid] = g_slot[grp.start + tid];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fg, fu;
        wmma::fill_fragment(fg, 0.0f);
        wmma::fill_fragment(fu, 0.0f);
        const uint8_t* g_exp = gate_t5 + (size_t)grp.le * exp_bytes;
        const uint8_t* u_exp = up_t5 + (size_t)grp.le * exp_bytes;
        const int m_pad = (cnt + 15) & ~15;

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4;
                int c = (idx & 15) << 3;
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (m < cnt) xv = __ldg(reinterpret_cast<const uint4*>(x_rot + (size_t)sh_tok[m] * H + k0 + c));
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            fitq_t5_dequant32x128_to_smem(g_exp, row_bytes, n0, INTER, b, wid, lane, sm.ab.raw, sm.ab.B);
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fg, fa, fb, fg);
                }
            }
            __syncthreads();
            fitq_t5_dequant32x128_to_smem(u_exp, row_bytes, n0, INTER, b, wid, lane, sm.ab.raw, sm.ab.B);
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fu, fa, fb, fu);
                }
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm.gu.G[wid][0][0], fg, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.gu.U[wid][0][0], fu, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        if (m < cnt) {
            const int slot = sh_slot[m];
            const int nb_out = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int n = nb_out + j;
                if (n < INTER) {
                    float gv = sm.gu.G[wid][r_loc][c_off + j];
                    float uv = sm.gu.U[wid][r_loc][c_off + j];
                    float sv = gv / (1.0f + __expf(-gv));
                    mid_f16[(size_t)slot * INTER + n] = __float2half(sv * uv);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
sm70_fitq_t5_moe_wmma_down_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ down_t5,
    const int32_t* __restrict__ g_tok,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    float* __restrict__ y_f32,
    int32_t INTER, int32_t H
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 32;
    if (n0 >= H) return;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int nb = INTER >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)H * row_bytes;
    const int ng = *d_num_grps;

    __shared__ union {
        struct {
            __half A[64][136];
            __half B[32][136];
            uint32_t raw[8][4][22];
        } ab;
        float C[8][16][16];
    } sm;
    __shared__ int32_t sh_tok[64];
    __shared__ int32_t sh_slot[64];
    __shared__ float sh_w[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) {
            sh_tok[tid] = g_tok[grp.start + tid];
            sh_slot[tid] = g_slot[grp.start + tid];
            sh_w[tid] = g_w[grp.start + tid];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        const uint8_t* d_exp = down_t5 + (size_t)grp.le * exp_bytes;
        const int m_pad = (cnt + 15) & ~15;

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4;
                int c = (idx & 15) << 3;
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (m < cnt) xv = __ldg(reinterpret_cast<const uint4*>(mid_rot + (size_t)sh_slot[m] * INTER + k0 + c));
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            fitq_t5_dequant32x128_to_smem(d_exp, row_bytes, n0, H, b, wid, lane, sm.ab.raw, sm.ab.B);
            __syncthreads();
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb, &sm.ab.B[wn * 16][ks], 136);
                    wmma::mma_sync(fc, fa, fb, fc);
                }
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm.C[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_loc = lane >> 1;
        const int c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        if (m < cnt) {
            const int tok = sh_tok[m];
            const float w = sh_w[m];
            const int nb_out = n0 + wn * 16 + c_off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int n = nb_out + j;
                if (n < H) {
                    atomicAdd(&y_f32[(size_t)tok * H + n], sm.C[wid][r_loc][c_off + j] * w);
                }
            }
        }
        __syncthreads();
    }
}
struct fitq_raw32_t {
    uint32_t w0, w1, w2, wedge;
    int lead;
    bool valid;
};

__device__ __forceinline__ void fitq_prefetch32(
    const uint8_t* __restrict__ w_exp, size_t row_bytes, int32_t n0, int32_t N, int32_t b,
    int wid, int lane, fitq_raw32_t& r
) {
    const int r_in_w = lane >> 3, sub = lane & 7, r_loc = wid * 4 + r_in_w, n = n0 + r_loc;
    r.valid = (n < N);
    if (r.valid) {
        const uint8_t* src = w_exp + (size_t)n * row_bytes + (size_t)b * kFitqT5BlockBytes;
        uintptr_t addr = reinterpret_cast<uintptr_t>(src);
        int lead = (int)(addr & 3u);
        r.lead = lead;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        int total = lead + kFitqT5BlockBytes;
        int nw_full = total >> 2;
        int first_full = lead ? 1 : 0;
        int i0 = first_full + sub, i1 = i0 + 8, i2 = i0 + 16;
        r.w0 = __ldg(s4 + i0);
        r.w1 = __ldg(s4 + i1);
        r.w2 = (i2 < nw_full) ? __ldg(s4 + i2) : 0u;
        if (sub == 0) {
            if (lead) r.wedge = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
            else if ((total & 2) != 0) r.wedge = (uint32_t)(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
            else r.wedge = 0u;
        }
    }
}

__device__ __forceinline__ void fitq_unpack32_to_smem(
    const fitq_raw32_t& r, int wid, int lane, uint32_t sh_raw[8][4][22], __half (*sh_B)[136], int row_off
) {
    const int r_in_w = lane >> 3, sub = lane & 7, r_loc = wid * 4 + r_in_w;
    if (r.valid) {
        int lead = r.lead;
        int total = lead + kFitqT5BlockBytes;
        int nw_full = total >> 2;
        int first_full = lead ? 1 : 0;
        uint32_t* sm = sh_raw[wid][r_in_w];
        if (lead && sub == 0) sm[0] = r.wedge;
        int i0 = first_full + sub, i1 = i0 + 8, i2 = i0 + 16;
        sm[i0] = r.w0;
        sm[i1] = r.w1;
        if (i2 < nw_full) sm[i2] = r.w2;
        if ((total & 2) != 0 && sub == 0) sm[nw_full] = r.wedge;
        __syncwarp();
        bool odd = (lead & 2) != 0;
        float sc = fitq_t5_smem_d(sm, 0, odd);
        uint32_t q[4];
        fitq_decode_4steps_t5(sm, 0, odd, sub, q);
        const __half2 h_1024 = __floats2half2_rn(-1024.0f, -1024.0f);
        const __half2 h_c    = __floats2half2_rn(-kFitqT5Centre, -kFitqT5Centre);
        const __half2 h_sc   = __floats2half2_rn(sc, sc);
        uint4 o0, o1;
        __half2* p0 = reinterpret_cast<__half2*>(&o0);
        __half2* p1 = reinterpret_cast<__half2*>(&o1);
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint32_t lo = __byte_perm(q[st], 0x64646464u, 0x4140u);
            uint32_t hi = __byte_perm(q[st], 0x64646464u, 0x4342u);
            p0[st*2+0] = __hmul2(__hadd2(__hadd2(*reinterpret_cast<const __half2*>(&lo), h_1024), h_c), h_sc);
            p0[st*2+1] = __hmul2(__hadd2(__hadd2(*reinterpret_cast<const __half2*>(&hi), h_1024), h_c), h_sc);
        }
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint32_t lo = __byte_perm(q[st+2], 0x64646464u, 0x4140u);
            uint32_t hi = __byte_perm(q[st+2], 0x64646464u, 0x4342u);
            p1[st*2+0] = __hmul2(__hadd2(__hadd2(*reinterpret_cast<const __half2*>(&lo), h_1024), h_c), h_sc);
            p1[st*2+1] = __hmul2(__hadd2(__hadd2(*reinterpret_cast<const __half2*>(&hi), h_1024), h_c), h_sc);
        }
        *reinterpret_cast<uint4*>(&sh_B[row_off + r_loc][sub * 16 + 0]) = o0;
        *reinterpret_cast<uint4*>(&sh_B[row_off + r_loc][sub * 16 + 8]) = o1;
    } else {
        __syncwarp();
        *reinterpret_cast<uint4*>(&sh_B[row_off + r_loc][sub * 16 + 0]) = make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&sh_B[row_off + r_loc][sub * 16 + 8]) = make_uint4(0,0,0,0);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(256, 2)
sm70_fitq_t5_moe_wmma64x64_pipe_gate_up_kernel(
    const __half* __restrict__ x_rot,
    const uint8_t* __restrict__ gate_t5,
    const uint8_t* __restrict__ up_t5,
    const int32_t* __restrict__ g_tok,
    const int32_t* __restrict__ g_slot,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    __half* __restrict__ mid_f16,
    int32_t H, int32_t INTER
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 64;
    if (n0 >= INTER) return;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int wm = wid >> 1, wn = wid & 1;
    const int nb = H >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)INTER * row_bytes;
    const int ng = *d_num_grps;

    __shared__ union {
        struct {
            __half A[64][136];
            __half B[64][136];
            uint32_t raw[8][4][22];
        } ab;
        struct {
            float G[8][16][16];
            float U[8][16][16];
        } gu;
    } sm;
    __shared__ int32_t sh_tok[64], sh_slot[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) { sh_tok[tid] = g_tok[grp.start + tid]; sh_slot[tid] = g_slot[grp.start + tid]; }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fg0, fg1, fu0, fu1;
        wmma::fill_fragment(fg0, 0.0f); wmma::fill_fragment(fg1, 0.0f);
        wmma::fill_fragment(fu0, 0.0f); wmma::fill_fragment(fu1, 0.0f);
        const uint8_t* g_exp = gate_t5 + (size_t)grp.le * exp_bytes;
        const uint8_t* u_exp = up_t5   + (size_t)grp.le * exp_bytes;
        const int m_pad = (cnt + 15) & ~15;

        fitq_raw32_t pg0, pg1, pu0, pu1;
        fitq_prefetch32(g_exp, row_bytes, n0 + 0,  INTER, 0, wid, lane, pg0);
        fitq_prefetch32(g_exp, row_bytes, n0 + 32, INTER, 0, wid, lane, pg1);

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4, c = (idx & 15) << 3;
                uint4 xv = (m < cnt) ? __ldg(reinterpret_cast<const uint4*>(x_rot + (size_t)sh_tok[m] * H + k0 + c)) : make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            fitq_unpack32_to_smem(pg0, wid, lane, sm.ab.raw, sm.ab.B, 0);
            fitq_unpack32_to_smem(pg1, wid, lane, sm.ab.raw, sm.ab.B, 32);
            __syncthreads();
            fitq_prefetch32(u_exp, row_bytes, n0 + 0,  INTER, b, wid, lane, pu0);
            fitq_prefetch32(u_exp, row_bytes, n0 + 32, INTER, b, wid, lane, pu1);
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 32 + 0][ks], 136);
                    wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 32 + 16][ks], 136);
                    wmma::mma_sync(fg0, fa, fb0, fg0);
                    wmma::mma_sync(fg1, fa, fb1, fg1);
                }
            }
            __syncthreads();
            fitq_unpack32_to_smem(pu0, wid, lane, sm.ab.raw, sm.ab.B, 0);
            fitq_unpack32_to_smem(pu1, wid, lane, sm.ab.raw, sm.ab.B, 32);
            __syncthreads();
            if (b + 1 < nb) {
                fitq_prefetch32(g_exp, row_bytes, n0 + 0,  INTER, b + 1, wid, lane, pg0);
                fitq_prefetch32(g_exp, row_bytes, n0 + 32, INTER, b + 1, wid, lane, pg1);
            }
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 32 + 0][ks], 136);
                    wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 32 + 16][ks], 136);
                    wmma::mma_sync(fu0, fa, fb0, fu0);
                    wmma::mma_sync(fu1, fa, fb1, fu1);
                }
            }
            __syncthreads();
        }
        const int r_loc = lane >> 1, c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        for (int sub = 0; sub < 2; ++sub) {
            wmma::store_matrix_sync(&sm.gu.G[wid][0][0], sub == 0 ? fg0 : fg1, 16, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm.gu.U[wid][0][0], sub == 0 ? fu0 : fu1, 16, wmma::mem_row_major);
            __syncwarp();
            if (m < cnt) {
                const int slot = sh_slot[m];
                const int nb_out = n0 + wn * 32 + sub * 16 + c_off;
                if (nb_out + 8 <= INTER) {
                    uint4 o4; __half2* ho = reinterpret_cast<__half2*>(&o4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float g0 = sm.gu.G[wid][r_loc][c_off + j*2 + 0], u0 = sm.gu.U[wid][r_loc][c_off + j*2 + 0];
                        float g1 = sm.gu.G[wid][r_loc][c_off + j*2 + 1], u1 = sm.gu.U[wid][r_loc][c_off + j*2 + 1];
                        ho[j] = __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * u0, (g1 / (1.0f + __expf(-g1))) * u1);
                    }
                    *reinterpret_cast<uint4*>(mid_f16 + (size_t)slot * INTER + nb_out) = o4;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
sm70_fitq_t5_moe_wmma64x64_pipe_down_noatomic_kernel(
    const __half* __restrict__ mid_rot,
    const uint8_t* __restrict__ down_t5,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const sm70_moe_grp64_t* __restrict__ grps,
    const int32_t* __restrict__ d_num_grps,
    __half* __restrict__ down_slots_f16,
    int32_t INTER, int32_t H
) {
    using namespace nvcuda;
    const int n0 = blockIdx.x * 64;
    if (n0 >= H) return;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int wm = wid >> 1, wn = wid & 1;
    const int nb = INTER >> 7;
    const size_t row_bytes = (size_t)nb * kFitqT5BlockBytes;
    const size_t exp_bytes = (size_t)H * row_bytes;
    const int ng = *d_num_grps;

    __shared__ union {
        struct {
            __half A[64][136];
            __half B[64][136];
            uint32_t raw[8][4][22];
        } ab;
        float C[8][16][16];
    } sm;
    __shared__ int32_t sh_slot[64];
    __shared__ float sh_w[64];

    for (int gidx = blockIdx.y; gidx < ng; gidx += gridDim.y) {
        const sm70_moe_grp64_t grp = grps[gidx];
        const int cnt = grp.count;
        if (tid < cnt) { sh_slot[tid] = g_slot[grp.start + tid]; sh_w[tid] = g_w[grp.start + tid]; }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
        wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
        const uint8_t* d_exp = down_t5 + (size_t)grp.le * exp_bytes;
        const int m_pad = (cnt + 15) & ~15;

        fitq_raw32_t pd0, pd1;
        fitq_prefetch32(d_exp, row_bytes, n0 + 0,  H, 0, wid, lane, pd0);
        fitq_prefetch32(d_exp, row_bytes, n0 + 32, H, 0, wid, lane, pd1);

        for (int b = 0; b < nb; ++b) {
            const int k0 = b << 7;
            for (int idx = tid; idx < m_pad * 16; idx += 256) {
                int m = idx >> 4, c = (idx & 15) << 3;
                uint4 xv = (m < cnt) ? __ldg(reinterpret_cast<const uint4*>(mid_rot + (size_t)sh_slot[m] * INTER + k0 + c)) : make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sm.ab.A[m][c]) = xv;
            }
            fitq_unpack32_to_smem(pd0, wid, lane, sm.ab.raw, sm.ab.B, 0);
            fitq_unpack32_to_smem(pd1, wid, lane, sm.ab.raw, sm.ab.B, 32);
            __syncthreads();
            if (b + 1 < nb) {
                fitq_prefetch32(d_exp, row_bytes, n0 + 0,  H, b + 1, wid, lane, pd0);
                fitq_prefetch32(d_exp, row_bytes, n0 + 32, H, b + 1, wid, lane, pd1);
            }
            if (wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
                    wmma::load_matrix_sync(fa, &sm.ab.A[wm * 16][ks], 136);
                    wmma::load_matrix_sync(fb0, &sm.ab.B[wn * 32 + 0][ks], 136);
                    wmma::load_matrix_sync(fb1, &sm.ab.B[wn * 32 + 16][ks], 136);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    wmma::mma_sync(fc1, fa, fb1, fc1);
                }
            }
            __syncthreads();
        }
        const int r_loc = lane >> 1, c_off = (lane & 1) << 3;
        const int m = wm * 16 + r_loc;
        for (int sub = 0; sub < 2; ++sub) {
            wmma::store_matrix_sync(&sm.C[wid][0][0], sub == 0 ? fc0 : fc1, 16, wmma::mem_row_major);
            __syncwarp();
            if (m < cnt) {
                const int slot = sh_slot[m];
                const float w = sh_w[m];
                const int nb_out = n0 + wn * 32 + sub * 16 + c_off;
                if (nb_out + 8 <= H) {
                    uint4 o4; __half2* ho = reinterpret_cast<__half2*>(&o4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ho[j] = __floats2half2_rn(sm.C[wid][r_loc][c_off + j*2 + 0] * w, sm.C[wid][r_loc][c_off + j*2 + 1] * w);
                    }
                    *reinterpret_cast<uint4*>(down_slots_f16 + (size_t)slot * H + nb_out) = o4;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

__global__ void sm70_fitq_t5_reduce_topk_f16_kernel(
    const __half* __restrict__ down_slots_f16,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H
) {
    const int m = blockIdx.y;
    const int h8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (m >= M || h8 >= H) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const int base_s = m * top_k;
    for (int k = 0; k < top_k; ++k) {
        int le = __ldg(&topk_ids[base_s + k]) - e_start;
        if (le >= 0 && le < e_local) {
            uint4 v4 = __ldg(reinterpret_cast<const uint4*>(down_slots_f16 + (size_t)(base_s + k) * H + h8));
            const __half2* vh = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(vh[j]);
                acc[j*2+0] += f.x; acc[j*2+1] += f.y;
            }
        }
    }
    uint4 o4; __half2* ho = reinterpret_cast<__half2*>(&o4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) ho[j] = __floats2half2_rn(acc[j*2+0], acc[j*2+1]);
    *reinterpret_cast<uint4*>(y_f16 + (size_t)m * H + h8) = o4;
}

__global__ void sm70_fitq_t5_reduce_topk_f32acc_kernel(
    const __half* __restrict__ down_slots_f16,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ y_f32,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local, int32_t H,
    int32_t zero_y
) {
    const int m = blockIdx.y;
    const int h8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (m >= M || h8 >= H) return;
    float* dst = y_f32 + (size_t)m * H + h8;
    float acc[8];
    if (zero_y) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = dst[i];
    }
    const int base_s = m * top_k;
    for (int k = 0; k < top_k; ++k) {
        int le = __ldg(&topk_ids[base_s + k]) - e_start;
        if (le >= 0 && le < e_local) {
            uint4 v4 = __ldg(reinterpret_cast<const uint4*>(down_slots_f16 + (size_t)(base_s + k) * H + h8));
            const __half2* vh = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(vh[j]);
                acc[j*2+0] += f.x; acc[j*2+1] += f.y;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = acc[i];
}
#endif

struct sm70_fitq_wmma_ws {
    __half* x_rot_f16;
    __half* mid_f16;
    __half* down_slots_f16;
    float* y_f32;
    int32_t* g_tok;
    int32_t* g_slot;
    float* g_w;
    sm70_moe_grp64_t* grps;
    int32_t* d_num_grps;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static sm70_fitq_wmma_ws s_fitq_wmma_ws[8] = {};
static bool sm70_ensure_fitq_wmma_ws(sm70_fitq_wmma_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_rot_f16 && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    /* Keep previous allocations alive so captured CUDA graphs stay valid. */
    int32_t cm = M > 2048 ? M : 2048;
    if (cm < ws.cap_m * 2) cm = ws.cap_m * 2;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_rot_f16, (size_t)cm * ch * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_f16, (size_t)cs * ci * sizeof(__half)) != cudaSuccess) return false;
#ifndef LUCY_NO_WMMA
    if (cudaMalloc(&ws.down_slots_f16, (size_t)cs * ch * sizeof(__half)) != cudaSuccess) return false;
#endif
    if (cudaMalloc(&ws.y_f32, (size_t)cm * ch * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.g_tok, (size_t)cs * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.g_slot, (size_t)cs * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.g_w, (size_t)cs * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.grps, (size_t)(512 + (cs >> 6) + 256) * sizeof(sm70_moe_grp64_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_num_grps, sizeof(int32_t)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
}

static v100_status_t fitq_t5_moe_ep4_impl(
    const void* x_f16,
    const uint8_t* gate_t5,
    const uint8_t* up_t5,
    const uint8_t* down_t5,
    const int32_t* topk_ids, const float* topk_weights,
    void* y_f16, float* y_f32_ext, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    if (M <= 0 || M > 2048) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return V100_ERR_CUDA;
#ifndef LUCY_NO_WMMA
    if (M >= 48 && M <= 256 && (H & 127) == 0 && (inter & 127) == 0 && (H & 1) == 0 && e_local <= 512) {
        sm70_w4a8_ws& ws = s_w4a8_ws[dev];
        sm70_fitq_ws& fws = s_fitq_ws[dev];
        sm70_fitq_wmma_ws& wws = s_fitq_wmma_ws[dev];
        if (!sm70_ensure_w4a8_ws(ws, M, top_k, H, inter)) return V100_ERR_CUDA;
        if (!sm70_ensure_fitq_ws(fws, M, top_k, H, inter)) return V100_ERR_CUDA;
        if (!sm70_ensure_fitq_wmma_ws(wws, M, top_k, H, inter)) return V100_ERR_CUDA;
        int32_t nb_h = H >> 7;
        int32_t nb_i = inter >> 7;
        sm70_fitq_fwht128_f16_q8_rows_kernel<<<(M * nb_h + 7) / 8, 256, 0, cst>>>((const __half*)x_f16, wws.x_rot_f16, fws.x_fitq, M, H);
        sm70_moe_build_hybrid_kernel<<<1, 256, 0, cst>>>(
            topk_ids, topk_weights, fws.groups8, fws.d_num_groups8,
            wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps,
            M, top_k, e_start, e_local, 12);
        int32_t gy8 = (M <= 64) ? 64 : (e_local + ((M * top_k) >> 3));
        if (gy8 > 256) gy8 = 256;
        if (gy8 < 1) gy8 = 1;
        int32_t gy64 = e_local + ((M * top_k) >> 6);
        if (gy64 > 128) gy64 = 128;
        if (gy64 < 1) gy64 = 1;
        static bool s_fitq_hyb_carve[8] = {};
        if (!s_fitq_hyb_carve[dev]) {
            cudaFuncSetAttribute(sm70_fitq_t5_moe_wmma_gate_up_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(sm70_fitq_t5_moe_wmma_down_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_fitq_hyb_carve[dev] = true;
        }
        dim3 b(32, 8);
        sm70_fitq_t5_moe_g8pf_gate_up_kernel<<<dim3((inter + 7) / 8, gy8), b, 0, cst>>>(
            fws.x_fitq, gate_t5, up_t5, fws.groups8, fws.d_num_groups8, ws.mid_f16, H, inter);
        sm70_fitq_t5_moe_wmma_gate_up_kernel<<<dim3((inter + 31) >> 5, gy64), b, 0, cst>>>(
            wws.x_rot_f16, gate_t5, up_t5, wws.g_tok, wws.g_slot, wws.grps, wws.d_num_grps, ws.mid_f16, H, inter);
        sm70_fitq_fwht128_f16_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, wws.mid_f16, fws.mid_fitq, M * top_k, inter);
        float* out_f32 = y_f32_ext ? y_f32_ext : ws.y_f32;
        if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
        if (nb_i == 4) {
            sm70_fitq_t5_moe_g8pf_down2_nb4_kernel<<<dim3((H / 2 + 7) / 8, gy8), b, 0, cst>>>(
                fws.mid_fitq, down_t5, fws.groups8, fws.d_num_groups8, out_f32, inter, H);
        } else {
            sm70_fitq_t5_moe_g8pf_down2_kernel<<<dim3((H / 2 + 7) / 8, gy8), b, 0, cst>>>(
                fws.mid_fitq, down_t5, fws.groups8, fws.d_num_groups8, out_f32, inter, H);
        }
        sm70_fitq_t5_moe_wmma_down_kernel<<<dim3((H + 31) >> 5, gy64), b, 0, cst>>>(
            wws.mid_f16, down_t5, wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, out_f32, inter, H);
        if (!y_f32_ext) {
            int32_t n_tot = M * H;
            sm70_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
    if (M > 256 && (H & 127) == 0 && (inter & 127) == 0 && e_local <= 512) {
        sm70_fitq_wmma_ws& wws = s_fitq_wmma_ws[dev];
        if (!sm70_ensure_fitq_wmma_ws(wws, M, top_k, H, inter)) return V100_ERR_CUDA;
        int32_t nb_h = H >> 7;
        int32_t nb_i = inter >> 7;
        sm70_fitq_fwht128_f16_rows_kernel<<<(M * nb_h + 7) / 8, 256, 0, cst>>>((const __half*)x_f16, wws.x_rot_f16, M, H);
        sm70_moe_build_groups64_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, wws.g_tok, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, M, top_k, e_start, e_local);
        int32_t gy = e_local + ((M * top_k) >> 6);
        if (gy > 256) gy = 256;
        static bool s_fitq_carve[8] = {};
        if (!s_fitq_carve[dev]) {
            cudaFuncSetAttribute(sm70_fitq_t5_moe_wmma64x64_pipe_gate_up_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(sm70_fitq_t5_moe_wmma64x64_pipe_down_noatomic_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_fitq_carve[dev] = true;
        }
        dim3 b(32, 8);
        sm70_fitq_t5_moe_wmma64x64_pipe_gate_up_kernel<<<dim3((inter + 63) >> 6, gy), b, 0, cst>>>(
            wws.x_rot_f16, gate_t5, up_t5, wws.g_tok, wws.g_slot, wws.grps, wws.d_num_grps, wws.mid_f16, H, inter);
        sm70_fitq_fwht128_f16_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(wws.mid_f16, wws.mid_f16, M * top_k, inter);
        sm70_fitq_t5_moe_wmma64x64_pipe_down_noatomic_kernel<<<dim3((H + 63) >> 6, gy), b, 0, cst>>>(
            wws.mid_f16, down_t5, wws.g_slot, wws.g_w, wws.grps, wws.d_num_grps, wws.down_slots_f16, inter, H);
        if (y_f32_ext) {
            sm70_fitq_t5_reduce_topk_f32acc_kernel<<<dim3(((H >> 3) + 255) / 256, M), 256, 0, cst>>>(
                wws.down_slots_f16, topk_ids, y_f32_ext, M, top_k, e_start, e_local, H, zero_y);
        } else {
            sm70_fitq_t5_reduce_topk_f16_kernel<<<dim3(((H >> 3) + 255) / 256, M), 256, 0, cst>>>(
                wws.down_slots_f16, topk_ids, (__half*)y_f16, M, top_k, e_start, e_local, H);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    if (M > 512) {
        for (int32_t off = 0; off < M; off += 512) {
            int32_t sub = (M - off) > 512 ? 512 : (M - off);
            v100_status_t rs = fitq_t5_moe_ep4_impl(
                (const uint8_t*)x_f16 + (size_t)off * H * 2, gate_t5, up_t5, down_t5,
                topk_ids + (size_t)off * top_k, topk_weights + (size_t)off * top_k,
                y_f16 ? ((uint8_t*)y_f16 + (size_t)off * H * 2) : nullptr,
                y_f32_ext ? (y_f32_ext + (size_t)off * H) : nullptr, zero_y,
                sub, top_k, e_start, e_local, H, inter, st);
            if (rs != V100_OK) return rs;
        }
        return V100_OK;
    }
    sm70_w4a8_ws& ws = s_w4a8_ws[dev];
    sm70_fitq_ws& fws = s_fitq_ws[dev];
    if (!sm70_ensure_w4a8_ws(ws, M, top_k, H, inter)) return V100_ERR_CUDA;
    if (!sm70_ensure_fitq_ws(fws, M, top_k, H, inter)) return V100_ERR_CUDA;

    int32_t nb_h = H >> 7;
    int32_t nb_i = inter >> 7;
#ifdef LUCY_TARGET_SM60
    static int sm60_no_hfma2 = -1;
    if (sm60_no_hfma2 < 0) {
        const char* env = getenv("LUCY_SM60_NO_HFMA2");
        sm60_no_hfma2 = (env && env[0] == '1') ? 1 : 0;
    }
    if (!sm60_no_hfma2 && (H & 127) == 0 && (inter & 127) == 0 && (H & 1) == 0 && e_local <= 512) {
        sm60_fitq_fwht128_f16_rows_kernel<<<(M * nb_h + 7) / 8, 256, 0, cst>>>((const __half*)x_f16, fws.x_rot_f16, M, H);
        if (!y_f32_ext && M <= 3) {
            sm70_moe_ep4_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local);
            int32_t max_g = M * top_k;
            int32_t gy = max_g < 64 ? max_g : 64;
            dim3 b(32, 8);
            dim3 g_gu((inter + 7) / 8, gy);
            sm60_fitq_t5_moe_gate_up_swiglu_hfma2_kernel<<<g_gu, b, 0, cst>>>(
                fws.x_rot_f16, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
            sm60_fitq_fwht128_f16_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_rot_f16, M * top_k, inter);
            dim3 g_dn((H + 7) / 8, 1);
            switch (M) {
                case 1: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<1><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 2: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<2><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 3: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<3><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 4: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<4><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 5: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<5><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 6: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<6><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 7: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<7><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 8: sm60_fitq_t5_moe_down_direct_f16_hfma2_kernel<8><<<g_dn, b, 0, cst>>>(fws.mid_rot_f16, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        float* out_f32 = y_f32_ext ? y_f32_ext : ws.y_f32;
        sm70_moe_build_groups8_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, fws.groups8, fws.d_num_groups8, M, top_k, e_start, e_local);
        int32_t gy;
        if (M <= 8) gy = (e_local < 48) ? e_local : 48;
        else if (M <= 16) gy = (e_local < 48) ? e_local : 48;
        else if (M <= 64) gy = (e_local < 64) ? e_local : 64;
        else gy = e_local + ((M * top_k) >> 3);
        if (gy > 256) gy = 256;
        if (gy < 1) gy = 1;
        dim3 b(32, 8);
        sm60_fitq_t5_moe_g8pf_gate_up_hfma2_kernel<<<dim3((inter + 7) / 8, gy), b, 0, cst>>>(
            fws.x_rot_f16, gate_t5, up_t5, fws.groups8, fws.d_num_groups8, ws.mid_f16, H, inter);
        sm60_fitq_fwht128_f16_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_rot_f16, M * top_k, inter);
        if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
        if (inter == 512) {
            sm60_fitq_t5_moe_g8pf_down2_nb4_hfma2_kernel<<<dim3((H / 2 + 7) / 8, gy), b, 0, cst>>>(
                fws.mid_rot_f16, down_t5, fws.groups8, fws.d_num_groups8, out_f32, H);
        } else {
            sm60_fitq_t5_moe_g8pf_down2_hfma2_kernel<<<dim3((H / 2 + 7) / 8, gy), b, 0, cst>>>(
                fws.mid_rot_f16, down_t5, fws.groups8, fws.d_num_groups8, out_f32, inter, H);
        }
        if (!y_f32_ext) {
            int32_t n_tot = M * H;
            sm70_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }
#endif
    sm70_fitq_fwht128_q8_rows_kernel<<<(M * nb_h + 7) / 8, 256, 0, cst>>>((const __half*)x_f16, fws.x_fitq, M, H);
    const bool can_g8pf = ((H & 127) == 0 && (inter & 127) == 0 && (H & 1) == 0 && e_local <= 512);
    const int32_t direct_max_m = can_g8pf ? 3 : 8;
    if ((!y_f32_ext && M <= direct_max_m) || !can_g8pf) {
        sm70_moe_ep4_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local);
    }

    if (!y_f32_ext && M <= direct_max_m && (inter & 127) == 0) {
        int32_t max_g = M * top_k;
        int32_t gy = max_g < 64 ? max_g : 64;
        dim3 b(32, 8);
        dim3 g_gu((inter + 7) / 8, gy);
        if (lucy_is_sm100_plus()) {
            sm121_fitq_t5_moe_m1_gate_up_kernel<<<g_gu, b, 0, cst>>>(
                fws.x_fitq, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
        } else {
            sm70_fitq_t5_moe_gate_up_swiglu_kernel<<<g_gu, b, 0, cst>>>(
                fws.x_fitq, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
        }
        sm70_fitq_fwht128_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_fitq, M * top_k, inter);
        if (lucy_is_sm100_plus() && nb_i == 4 && (H & 1) == 0 && M <= 3) {
            dim3 g_dn2(((H >> 1) + 7) / 8, 1);
            switch (M) {
                case 1: sm121_fitq_t5_moe_m1_down2_direct_f16_kernel<1><<<g_dn2, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 2: sm121_fitq_t5_moe_m1_down2_direct_f16_kernel<2><<<g_dn2, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
                case 3: sm121_fitq_t5_moe_m1_down2_direct_f16_kernel<3><<<g_dn2, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            }
            return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
        }
        dim3 g_dn((H + 7) / 8, 1);
        switch (M) {
            case 1: sm70_fitq_t5_moe_down_direct_f16_kernel<1><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 2: sm70_fitq_t5_moe_down_direct_f16_kernel<2><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 3: sm70_fitq_t5_moe_down_direct_f16_kernel<3><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 4: sm70_fitq_t5_moe_down_direct_f16_kernel<4><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 5: sm70_fitq_t5_moe_down_direct_f16_kernel<5><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 6: sm70_fitq_t5_moe_down_direct_f16_kernel<6><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 7: sm70_fitq_t5_moe_down_direct_f16_kernel<7><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
            case 8: sm70_fitq_t5_moe_down_direct_f16_kernel<8><<<g_dn, b, 0, cst>>>(fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, (__half*)y_f16, inter, H); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
    }

    float* out_f32 = y_f32_ext ? y_f32_ext : ws.y_f32;
    if (can_g8pf) {
        sm70_moe_build_groups8_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, fws.groups8, fws.d_num_groups8, M, top_k, e_start, e_local);
        int32_t gy;
        if (M <= 8) gy = (e_local < 32) ? e_local : 32;
        else if (M <= 16) gy = (e_local < 48) ? e_local : 48;
        else if (M <= 64) gy = (e_local < 64) ? e_local : 64;
        else gy = e_local + ((M * top_k) >> 3);
        if (gy > 256) gy = 256;
        if (gy < 1) gy = 1;
        dim3 b(32, 8);
        sm70_fitq_t5_moe_g8pf_gate_up_kernel<<<dim3((inter + 7) / 8, gy), b, 0, cst>>>(
            fws.x_fitq, gate_t5, up_t5, fws.groups8, fws.d_num_groups8, ws.mid_f16, H, inter);
        sm70_fitq_fwht128_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_fitq, M * top_k, inter);
        if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
        if (nb_i == 4) {
            sm70_fitq_t5_moe_g8pf_down2_nb4_kernel<<<dim3((H / 2 + 7) / 8, gy), b, 0, cst>>>(
                fws.mid_fitq, down_t5, fws.groups8, fws.d_num_groups8, out_f32, inter, H);
        } else {
            sm70_fitq_t5_moe_g8pf_down2_kernel<<<dim3((H / 2 + 7) / 8, gy), b, 0, cst>>>(
                fws.mid_fitq, down_t5, fws.groups8, fws.d_num_groups8, out_f32, inter, H);
        }
    } else {
        int32_t max_g = M * top_k;
        int32_t gy = max_g < 64 ? max_g : 64;
        dim3 b(32, 8);
        dim3 g_gu((inter + 7) / 8, gy);
        sm70_fitq_t5_moe_gate_up_swiglu_kernel<<<g_gu, b, 0, cst>>>(
            fws.x_fitq, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
        sm70_fitq_fwht128_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_fitq, M * top_k, inter);
        if (!y_f32_ext || zero_y) cudaMemsetAsync(out_f32, 0, (size_t)M * H * sizeof(float), cst);
        dim3 g_dn((H + 7) / 8, gy);
        sm70_fitq_t5_moe_down_kernel<<<g_dn, b, 0, cst>>>(
            fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, out_f32, inter, H);
    }
    if (!y_f32_ext) {
        int32_t n_tot = M * H;
        sm70_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(out_f32, (__half*)y_f16, n_tot);
    }
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}

extern "C" {
v100_status_t v100_sm70_fitq_t5_moe_ep4_f16(
    const void* x_f16,
    const uint8_t* gate_t5,
    const uint8_t* up_t5,
    const uint8_t* down_t5,
    const int32_t* topk_ids, const float* topk_weights,
    void* y_f16,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    return fitq_t5_moe_ep4_impl(
        x_f16, gate_t5, up_t5, down_t5, topk_ids, topk_weights,
        y_f16, nullptr, 1, M, top_k, e_start, e_local, H, inter, st);
}

v100_status_t v100_sm70_fitq_t5_moe_ep4_f32acc(
    const void* x_f16,
    const uint8_t* gate_t5,
    const uint8_t* up_t5,
    const uint8_t* down_t5,
    const int32_t* topk_ids, const float* topk_weights,
    float* y_f32, int32_t zero_y,
    int32_t M, int32_t top_k, int32_t e_start, int32_t e_local,
    int32_t H, int32_t inter, void* st
) {
    return fitq_t5_moe_ep4_impl(
        x_f16, gate_t5, up_t5, down_t5, topk_ids, topk_weights,
        nullptr, y_f32, zero_y, M, top_k, e_start, e_local, H, inter, st);
}
}
