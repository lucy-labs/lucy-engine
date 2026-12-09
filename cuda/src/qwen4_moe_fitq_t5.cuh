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
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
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

struct sm70_fitq_ws {
    sm70_fitq_act128_blk* x_fitq;
    sm70_fitq_act128_blk* mid_fitq;
    int32_t cap_m, cap_slots, cap_h, cap_inter;
};
static sm70_fitq_ws s_fitq_ws[8] = {};
static bool sm70_ensure_fitq_ws(sm70_fitq_ws& ws, int32_t M, int32_t top_k, int32_t H, int32_t inter) {
    int32_t slots = M * top_k;
    if (ws.x_fitq && ws.cap_m >= M && ws.cap_slots >= slots && ws.cap_h >= H && ws.cap_inter >= inter) return true;
    if (ws.x_fitq) cudaFree(ws.x_fitq);
    if (ws.mid_fitq) cudaFree(ws.mid_fitq);
    int32_t cm = M > 64 ? M : 64;
    int32_t cs = cm * top_k;
    int32_t ch = H > 2560 ? H : 2560;
    int32_t ci = inter > 640 ? inter : 640;
    if (cudaMalloc(&ws.x_fitq, (size_t)cm * (ch >> 7) * sizeof(sm70_fitq_act128_blk)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.mid_fitq, (size_t)cs * (ci >> 7) * sizeof(sm70_fitq_act128_blk)) != cudaSuccess) return false;
    ws.cap_m = cm; ws.cap_slots = cs; ws.cap_h = ch; ws.cap_inter = ci;
    return true;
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
    if (M <= 0 || M > 512) return V100_ERR_CUDA;
    cudaStream_t cst = static_cast<cudaStream_t>(st);
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return V100_ERR_CUDA;
    sm70_w4a8_ws& ws = s_w4a8_ws[dev];
    sm70_fitq_ws& fws = s_fitq_ws[dev];
    if (!sm70_ensure_w4a8_ws(ws, M, top_k, H, inter)) return V100_ERR_CUDA;
    if (!sm70_ensure_fitq_ws(fws, M, top_k, H, inter)) return V100_ERR_CUDA;

    int32_t nb_h = H >> 7;
    int32_t nb_i = inter >> 7;
    sm70_fitq_fwht128_q8_rows_kernel<<<(M * nb_h + 7) / 8, 256, 0, cst>>>((const __half*)x_f16, fws.x_fitq, M, H);
    sm70_moe_ep4_build_groups_kernel<<<1, 256, 0, cst>>>(topk_ids, topk_weights, ws.groups, ws.d_num_groups, M, top_k, e_start, e_local);

    if (M <= 8 && (inter & 127) == 0) {
        int32_t max_g = M * top_k;
        int32_t gy = max_g < 64 ? max_g : 64;
        dim3 b(32, 8);
        dim3 g_gu((inter + 7) / 8, gy);
        sm70_fitq_t5_moe_gate_up_swiglu_kernel<<<g_gu, b, 0, cst>>>(
            fws.x_fitq, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
        sm70_fitq_fwht128_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_fitq, M * top_k, inter);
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

    int32_t max_g = M * top_k;
    int32_t gy = max_g < 64 ? max_g : 64;
    dim3 b(32, 8);
    dim3 g_gu((inter + 7) / 8, gy);
    sm70_fitq_t5_moe_gate_up_swiglu_kernel<<<g_gu, b, 0, cst>>>(
        fws.x_fitq, gate_t5, up_t5, ws.groups, ws.d_num_groups, ws.mid_f16, H, inter);
    sm70_fitq_fwht128_q8_rows_kernel<<<(M * top_k * nb_i + 7) / 8, 256, 0, cst>>>(ws.mid_f16, fws.mid_fitq, M * top_k, inter);
    cudaMemsetAsync(ws.y_f32, 0, (size_t)M * H * sizeof(float), cst);
    dim3 g_dn((H + 7) / 8, gy);
    sm70_fitq_t5_moe_down_kernel<<<g_dn, b, 0, cst>>>(
        fws.mid_fitq, down_t5, ws.groups, ws.d_num_groups, ws.y_f32, inter, H);
    int32_t n_tot = M * H;
    sm70_f32_to_f16_kernel<<<(n_tot + 255) / 256, 256, 0, cst>>>(ws.y_f32, (__half*)y_f16, n_tot);
    return (cudaGetLastError() == cudaSuccess) ? V100_OK : V100_ERR_CUDA;
}
}
