#pragma once

// Fused Gate+Up+SwiGLU -> direct q8_1 output (eliminates mid_f16 write + quantize_q8_1_rows launch!)
// Block: (32, 8) = 256 threads. Each block computes 32 consecutive outputs [n0..n0+31] (4 passes of 8 warps),
// then quantizes those 32 floats into 1 sm70_q8_1_blk per active token c in the group!
__global__ void __launch_bounds__(256, 4) sm70_w4a8_g128_moe_gate_up_to_q8_kernel(
    const sm70_q8_1_blk* __restrict__ x_q8,
    const uint32_t* __restrict__ gate_qw,
    const __half*   __restrict__ gate_sc,
    const uint32_t* __restrict__ up_qw,
    const __half*   __restrict__ up_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    sm70_q8_1_blk* __restrict__ mid_q8,
    int32_t K, int32_t N
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t lane = threadIdx.x;
    const int32_t wid  = threadIdx.y;
    const int32_t blk32 = blockIdx.x;
    const int32_t n_base = blk32 << 5;
    if (n_base >= N) return;
    const int32_t n_b32  = K >> 5;
    const int32_t n_g128 = K >> 7;
    const int32_t out_b32 = N >> 5;
    const size_t qw_row_u4 = (size_t)n_b32;
    const size_t qw_e_u4   = (size_t)N * qw_row_u4;
    const size_t sc_e_st   = (size_t)N * n_g128;

    __shared__ float s_mid[4][32];

    for (int32_t gidx = blockIdx.y; gidx < num_groups; gidx += gridDim.y) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le  = grp.le;
        const int32_t cnt = grp.count;
        const uint4* gqw_e = reinterpret_cast<const uint4*>(gate_qw) + (size_t)le * qw_e_u4;
        const uint4* uqw_e = reinterpret_cast<const uint4*>(up_qw)   + (size_t)le * qw_e_u4;
        const __half* gsc_e = gate_sc + (size_t)le * sc_e_st;
        const __half* usc_e = up_sc   + (size_t)le * sc_e_st;

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int32_t n_off = pass * 8 + wid;
            const int32_t n = n_base + n_off;
            const uint4* gqw = gqw_e + (size_t)n * qw_row_u4;
            const uint4* uqw = uqw_e + (size_t)n * qw_row_u4;
            const __half* gsc = gsc_e + (size_t)n * n_g128;
            const __half* usc = usc_e + (size_t)n * n_g128;

            float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int32_t b = lane; b < n_b32; b += 32) {
                const int32_t g128 = b >> 2;
                const uint4 gw = __ldg(&gqw[b]);
                const uint4 uw = __ldg(&uqw[b]);
                const float sg = __half2float(__ldg(&gsc[g128]));
                const float su = __half2float(__ldg(&usc[g128]));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const sm70_q8_1_blk* xb = x_q8 + (size_t)grp.tok[c] * n_b32 + b;
                        const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs);
                        const __half2 ds = __ldg(&xb->ds);
                        const float dx = __low2float(ds);
                        const float xs8 = 8.0f * __high2float(ds);
                        const int32_t dg = sm70_dp4a_w4_blk32(gw, xp);
                        const int32_t du = sm70_dp4a_w4_blk32(uw, xp);
                        ga[c] = fmaf((float)dg * dx - xs8, sg, ga[c]);
                        ua[c] = fmaf((float)du * dx - xs8, su, ua[c]);
                    }
                }
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    float gv = warp_reduce_sum(ga[c]);
                    float uv = warp_reduce_sum(ua[c]);
                    if (lane == 0) {
                        float sg = gv / (1.0f + __expf(-gv));
                        s_mid[c][n_off] = sg * uv;
                    }
                }
            }
        }
        __syncthreads();
        // Warps 0..cnt-1 quantize the 32 floats in s_mid[wid][0..31] directly into mid_q8
        if (wid < cnt) {
            float v = s_mid[wid][lane];
            float av = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
            float d = av / 127.0f;
            float inv = (av > 1e-8f) ? (127.0f / av) : 0.0f;
            int q = __float2int_rn(v * inv);
            if (q > 127) q = 127; if (q < -127) q = -127;
            float sum_q = warp_reduce_sum((float)q);
            sm70_q8_1_blk* dst = mid_q8 + (size_t)grp.slot[wid] * out_b32 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst->ds = __floats2half2_rn(d, sum_q * d);
            }
        }
        __syncthreads();
    }
}

// Direct FP16 MoE Down for M <= 8: eliminates cudaMemsetAsync + atomicAdd + f32_to_f16!
// Each 16-lane half-warp handles 1 output row n across ALL local groups (so K=512 uses 100% of lanes, K=640 uses 2 iters).
// Block: (32, 4) = 128 threads = 8 half-warps = 8 output rows per block!
template <int TM>
__global__ void __launch_bounds__(128, 6) sm70_w4a8_g128_moe_down_direct_f16_kernel(
    const sm70_q8_1_blk* __restrict__ mid_q8,
    const uint32_t* __restrict__ down_qw,
    const __half*   __restrict__ down_sc,
    const sm70_moe_grp_unit* __restrict__ groups,
    const int32_t* __restrict__ d_num_groups,
    __half* __restrict__ y_f16,
    int32_t K, int32_t N
) {
    const int32_t num_groups = *d_num_groups;
    const int32_t tid = threadIdx.y * 32 + threadIdx.x;
    const int32_t hw_id = tid >> 4;   // 0..7
    const int32_t hlane = tid & 15;   // 0..15
    const int32_t n = blockIdx.x * 8 + hw_id;
    if (n >= N) return;
    const int32_t n_b32  = K >> 5;
    const int32_t n_g128 = K >> 7;
    const size_t qw_row_u4 = (size_t)n_b32;
    const size_t qw_e_u4   = (size_t)N * qw_row_u4;
    const size_t sc_e_st   = (size_t)N * n_g128;

    float out_acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) out_acc[m] = 0.0f;

    for (int32_t gidx = 0; gidx < num_groups; ++gidx) {
        const sm70_moe_grp_unit grp = groups[gidx];
        const int32_t le  = grp.le;
        const int32_t cnt = grp.count;
        const uint4* dqw = reinterpret_cast<const uint4*>(down_qw) + (size_t)le * qw_e_u4 + (size_t)n * qw_row_u4;
        const __half* dsc = down_sc + (size_t)le * sc_e_st + (size_t)n * n_g128;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t b = hlane; b < n_b32; b += 16) {
            const int32_t g128 = b >> 2;
            const uint4 dw = __ldg(&dqw[b]);
            const float sd = __half2float(__ldg(&dsc[g128]));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    const sm70_q8_1_blk* xb = mid_q8 + (size_t)grp.slot[c] * n_b32 + b;
                    const int32_t* xp = reinterpret_cast<const int32_t*>(xb->qs);
                    const __half2 ds = __ldg(&xb->ds);
                    const float dx = __low2float(ds);
                    const float xs8 = 8.0f * __high2float(ds);
                    const int32_t dd = sm70_dp4a_w4_blk32(dw, xp);
                    acc[c] = fmaf((float)dd * dx - xs8, sd, acc[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                float v = acc[c];
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (hlane == 0) {
                    int32_t tok = grp.tok[c];
                    float wv = v * grp.w[c];
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        if (tok == m) out_acc[m] += wv;
                    }
                }
            }
        }
    }
    if (hlane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            y_f16[(size_t)m * N + n] = __float2half(out_acc[m]);
        }
    }
}
