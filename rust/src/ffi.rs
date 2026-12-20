//! `cuda/include/v100_sm70_abi.h`와 1:1로 대응하는 안전 러스트 FFI 및 오프라인 CPU 레퍼런스 백엔드.

use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V100Status {
    Ok = 0,
    InvalidArg = 1,
    CudaError = 2,
    Unsupported = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V100Quant {
    Fp16 = 0,
    Nvfp4 = 1,
    AwqInt4G32 = 2,
    AwqInt4G128 = 3,
    Fp8E4m3 = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct V100GemmLutEntry {
    pub tile_m: i32,
    pub tile_n: i32,
    pub tile_k: i32,
    pub split_k: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct V100RelaxCfg {
    pub max_logit_margin: f32,
    pub min_prob_ratio: f32,
    pub top_k: i32,
    pub strict_greedy: i32,
}

#[cfg(feature = "cuda")]
pub use crate::cuda_ffi::{
    v100_sm70_attention_step_f16, v100_sm70_dequant_fp16_block,
    v100_sm70_flash_prefill_causal_f16, v100_sm70_fused_rmsnorm_rope_f16,
    v100_sm70_gdn_chunk_prefill_f16, v100_sm70_gdn_linear_attn_step_f16,
    v100_sm70_moe_grouped_linear_f16, v100_sm70_nvlink_allreduce_f16,
    v100_sm70_quant_linear_f16, v100_sm70_relaxed_verify_topk,
};


pub struct CpuReferenceBackend;

impl CpuReferenceBackend {
    #[inline]
    pub fn decode_fp4_e2m1(nib: u32) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[(nib & 7) as usize];
        if (nib & 8) != 0 { -v } else { v }
    }

    #[inline]
    pub fn decode_fp8_e4m3(bits: u8) -> f32 {
        let sign = (bits >> 7) & 1;
        let exp = ((bits >> 3) & 0xF) as i32;
        let mant = (bits & 0x7) as f32;
        let val = if exp == 0 {
            mant * 2.0f32.powi(-9)
        } else {
            (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
        };
        if sign != 0 { -val } else { val }
    }

    pub fn quant_linear_nvfp4(
        x: &[f32], w_packed: &[u32], scales: &[f32], m: usize, n: usize, k: usize,
    ) -> Result<Vec<f32>, V100Status> {
        if k % 16 != 0 || x.len() != m * k || w_packed.len() != n * (k / 8) || scales.len() != n * (k / 16) {
            return Err(V100Status::InvalidArg);
        }
        let k_packs = k / 8;
        let mut y = vec![0.0f32; m * n];
        for bm in 0..m {
            let x_row = &x[bm * k..(bm + 1) * k];
            for rn in 0..n {
                let w_row = &w_packed[rn * k_packs..(rn + 1) * k_packs];
                let s_row = &scales[rn * (k / 16)..(rn + 1) * (k / 16)];
                let mut acc = 0.0f32;
                for p in 0..k_packs {
                    let packed = w_row[p];
                    let scale = s_row[p / 2];
                    for i in 0..8 {
                        let wv = Self::decode_fp4_e2m1((packed >> (i * 4)) & 0xF) * scale;
                        acc += x_row[p * 8 + i] * wv;
                    }
                }
                y[bm * n + rn] = acc;
            }
        }
        Ok(y)
    }

    pub fn quant_linear_int4_g32(
        x: &[f32], w_packed: &[u32], scales: &[f32], m: usize, n: usize, k: usize,
    ) -> Result<Vec<f32>, V100Status> {
        if k % 32 != 0 || x.len() != m * k || w_packed.len() != n * (k / 8) || scales.len() != n * (k / 32) {
            return Err(V100Status::InvalidArg);
        }
        let k_packs = k / 8;
        let mut y = vec![0.0f32; m * n];
        for bm in 0..m {
            let x_row = &x[bm * k..(bm + 1) * k];
            for rn in 0..n {
                let w_row = &w_packed[rn * k_packs..(rn + 1) * k_packs];
                let s_row = &scales[rn * (k / 32)..(rn + 1) * (k / 32)];
                let mut acc = 0.0f32;
                for p in 0..k_packs {
                    let packed = w_row[p];
                    let scale = s_row[p / 4];
                    for i in 0..8 {
                        let q = (((packed >> (i * 4)) & 0xF) as i32) - 8;
                        acc += x_row[p * 8 + i] * (q as f32) * scale;
                    }
                }
                y[bm * n + rn] = acc;
            }
        }
        Ok(y)
    }

    pub fn moe_grouped_linear_int4_g32(
        x: &[f32], w_experts: &[u32], scales: &[f32], expert_ids: &[i32], expert_weights: &[f32],
        num_tokens: usize, top_k: usize, n: usize, k: usize,
    ) -> Result<Vec<f32>, V100Status> {
        if k % 32 != 0 || x.len() != num_tokens * k || expert_ids.len() != num_tokens * top_k || expert_weights.len() != num_tokens * top_k {
            return Err(V100Status::InvalidArg);
        }
        let k_packs = k / 8;
        let ew_stride = n * k_packs;
        let es_stride = n * (k / 32);
        let mut out = vec![0.0f32; num_tokens * n];
        for tok in 0..num_tokens {
            let x_row = &x[tok * k..(tok + 1) * k];
            for e in 0..top_k {
                let eid = expert_ids[tok * top_k + e];
                let ew = expert_weights[tok * top_k + e];
                if eid < 0 || ew == 0.0 { continue; }
                let eid = eid as usize;
                let w_e = &w_experts[eid * ew_stride..(eid + 1) * ew_stride];
                let s_e = &scales[eid * es_stride..(eid + 1) * es_stride];
                let y_e = Self::quant_linear_int4_g32(x_row, w_e, s_e, 1, n, k)?;
                for rn in 0..n {
                    out[tok * n + rn] += ew * y_e[rn];
                }
            }
        }
        Ok(out)
    }

    pub fn fused_rmsnorm_rope(
        x: &[f32], weight: &[f32], positions: &[i32],
        hidden_size: usize, head_dim: usize, eps: f32, rope_theta: f32,
    ) -> Result<Vec<f32>, V100Status> {
        let num_tokens = positions.len();
        if hidden_size == 0 || head_dim == 0 || hidden_size % head_dim != 0 || x.len() != num_tokens * hidden_size || weight.len() != hidden_size {
            return Err(V100Status::InvalidArg);
        }
        let mut out = vec![0.0f32; x.len()];
        let half_hd = head_dim / 2;
        let num_pairs = hidden_size / 2;
        for tok in 0..num_tokens {
            let x_row = &x[tok * hidden_size..(tok + 1) * hidden_size];
            let o_row = &mut out[tok * hidden_size..(tok + 1) * hidden_size];
            let ss: f32 = x_row.iter().map(|v| v * v).sum();
            let inv_rms = 1.0f32 / (ss / (hidden_size as f32) + eps).sqrt();
            let pos = positions[tok] as f32;
            for p in 0..num_pairs {
                let d_in_head = p % half_hd;
                let head_base = (p / half_hd) * head_dim;
                let i0 = head_base + d_in_head;
                let i1 = i0 + half_hd;
                let v0 = x_row[i0] * inv_rms * weight[i0];
                let v1 = x_row[i1] * inv_rms * weight[i1];
                let freq = rope_theta.powf(-2.0f32 * (d_in_head as f32) / (head_dim as f32));
                let (s, c) = (pos * freq).sin_cos();
                o_row[i0] = v0 * c - v1 * s;
                o_row[i1] = v0 * s + v1 * c;
            }
        }
        Ok(out)
    }

    pub fn gdn_linear_attn_step(
        q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, state: &mut [f32], head_dim: usize,
    ) -> Result<Vec<f32>, V100Status> {
        if q.len() != head_dim || k.len() != head_dim || v.len() != head_dim || state.len() != head_dim * head_dim {
            return Err(V100Status::InvalidArg);
        }
        let mut out = vec![0.0f32; head_dim];
        for r in 0..head_dim {
            let s_row = &mut state[r * head_dim..(r + 1) * head_dim];
            let mut sk = 0.0f32;
            for c in 0..head_dim {
                s_row[c] *= decay;
                sk += s_row[c] * k[c];
            }
            let delta = beta * (v[r] - sk);
            let mut o_val = 0.0f32;
            for c in 0..head_dim {
                s_row[c] += delta * k[c];
                o_val += s_row[c] * q[c];
            }
            out[r] = o_val;
        }
        Ok(out)
    }

    pub fn allreduce_sum(shards: &[Vec<f32>]) -> Result<Vec<f32>, V100Status> {
        if shards.is_empty() { return Err(V100Status::InvalidArg); }
        let len = shards[0].len();
        let mut acc = vec![0.0f32; len];
        for s in shards {
            if s.len() != len { return Err(V100Status::InvalidArg); }
            for (a, v) in acc.iter_mut().zip(s.iter()) { *a += *v; }
        }
        Ok(acc)
    }
}

pub fn null_stream() -> *mut c_void {
    std::ptr::null_mut()
}
