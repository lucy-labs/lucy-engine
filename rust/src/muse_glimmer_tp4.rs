//! Muse-Glimmer-1.5-30B-INT4 (QAD fractional_q4 + 3:1 SWA-2048/NoPE Gated GQA/MQA + DFlash-2) 순수 러스트 + CUDA TP1/TP2/TP4 통합 엔진.
//!
//! V100 (sm_70, NVLink P2P + CUDA Graph + WMMA, TP1/TP2/TP4) 및 P100 (sm_60, 네이티브 HFMA2, TP2/TP4) 공용 엔진.

#[cfg(feature = "cuda")]
use crate::nemochonk_tp4::{
    nemochonk_min_p_top64_covers, sample_from_full_logits,
    sample_from_top64_with_min_p, verify_greedy_mtp_draft, CancellableSyncBus, NemoStopMatcher,
};
use crate::muse_glimmer_vision::{MG_IMAGE_END_ID, MG_IMAGE_PATCH_ID, MG_IMAGE_START_ID};
use crate::nemochonk_tp4::NemoPrefixMetrics;
use crate::tokenizer::ChatMessage;
use std::collections::VecDeque;
use std::sync::Arc;

pub const DEFAULT_MUSE_MODEL_NAME: &str = "muse-glimmer-1.5-30b";
pub const DEFAULT_MUSE_DIR: &str = "/raid/models/Muse-Glimmer-1.5-30B-INT4";
pub const DEFAULT_MUSE_MAX_SEQ: usize = 16_384;

pub const MG_LAYERS: usize = 52;
pub const MG_H: usize = 6656;
pub const MG_INTER: usize = 19968;
pub const MG_N_QH: usize = 32;
pub const MG_N_KVH: usize = 2;
pub const MG_HD: usize = 128;
pub const MG_VOCAB: usize = 202_048;
pub const MG_QH_RANK: usize = 8;
pub const MG_KVH_RANK: usize = 1;
pub const MG_INTER_RANK: usize = 4992;
pub const MG_VOCAB_RANK: usize = MG_VOCAB / 4;
pub const MG_SWA_WIN: usize = 2048;
pub const MG_SWA_RING_CAP: usize = 2176; // 2048 + 128: DFlash-2 16-token rollback safe margin
pub const MG_ROPE_THETA: f32 = 500_000.0;
pub const MG_RMS_EPS: f32 = 1e-5;
pub const MG_POST_NORM_EPS: f32 = 1e-8;
pub const MG_QK_SCALE: f32 = 3.87;
pub const MG_OUTPUT_MULT: f32 = 0.196_116_135_138_184_04;
pub const MG_SOFTCAP: f32 = 20.0;

pub const MG_BOS_ID: i32 = 200_000;
pub const MG_EOS_ID: i32 = 200_001;
pub const MG_EOM_ID: i32 = 200_007;
pub const MG_EOT_ID: i32 = 200_008;
pub const MG_PAD_ID: i32 = 200_018;
pub const MG_START_ID: i32 = 200_022;
pub const MG_MSG_ID: i32 = 200_023;
pub const MG_MASK_ID: i32 = 201_818;

pub const DF_LAYERS: usize = 5;
pub const DF_BLOCK_SIZE: usize = 16;
pub const DF_DRAFT_K: usize = DF_BLOCK_SIZE - 1;
pub const DF_N_QH: usize = 32;
pub const DF_N_KVH: usize = 8;
pub const DF_INTER: usize = 19968;
pub const DF_N_QH_RANK: usize = 8;
pub const DF_N_KVH_RANK: usize = 2;
pub const DF_INTER_RANK: usize = 4992;

/// Muse-Glimmer GPU 목록 파싱: TP1 (1장), TP2 (2장), TP4 (4장) 자동 지원.
pub fn parse_gpu_ids_tp124(spec: &str) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let t = part.trim();
        if t.is_empty() {
            return Err(format!("잘못된 GPU 목록(빈 항목): '{}'", spec));
        }
        let id: i32 = t
            .parse()
            .map_err(|_| format!("잘못된 GPU 번호 '{}': '{}'", t, spec))?;
        if id < 0 {
            return Err(format!("GPU 번호는 0 이상이어야 합니다: {}", id));
        }
        if out.contains(&id) {
            return Err(format!("중복 GPU 번호 {}: '{}'", id, spec));
        }
        out.push(id);
    }
    match out.len() {
        1 | 2 | 4 => Ok(out),
        n => Err(format!("Muse-Glimmer는 GPU 1, 2, 4장(TP1/TP2/TP4)만 지원합니다 (입력 {}장: '{}')", n, spec)),
    }
}
pub const DF_TARGET_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
pub const DF_CONV_GS: usize = 16;
pub const DF_CONV_STRIDE: usize = 1664;
pub const DF_CONV_OUT_OFF: usize = 832;
pub const DF_SEL_RANK: usize = 256;
pub const DF_SEL_TOPK: usize = 16;

pub const MAX_PREFILL_CHUNK: usize = 128;
pub const MAX_BATCH: usize = 64;
pub const MAX_HTTP_CONNS: usize = 128;
pub const MAX_QUEUE_DEPTH: usize = 128;

pub fn muse_max_slots_from_env() -> Option<usize> {
    std::env::var("LUCY_MUSE_MAX_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_BATCH))
}

/// IEEE-754 FP16 -> FP32 lookup table (256 KiB, initialized once) for fast CPU parallel PCIe AllReduce.
pub fn f16_to_f32_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut b = vec![0.0f32; 65536].into_boxed_slice();
        for bits in 0u32..65536u32 {
            let sign = (bits >> 15) & 1;
            let exp = (bits >> 10) & 0x1F;
            let frac = bits & 0x3FF;
            let f = if exp == 0 {
                if frac == 0 {
                    f32::from_bits(sign << 31)
                } else {
                    let v = (frac as f32) * (1.0f32 / 16777216.0f32);
                    if sign != 0 { -v } else { v }
                }
            } else if exp == 31 {
                let fbits = (sign << 31) | (0xFF << 23) | (frac << 13);
                f32::from_bits(fbits)
            } else {
                let fbits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
                f32::from_bits(fbits)
            };
            b[bits as usize] = f;
        }
        b.try_into().unwrap()
    })
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        if mant != 0 { return sign | 0x7E00; }
        return sign | 0x7C00;
    }
    let hexp = exp - 112;
    if hexp >= 31 {
        return sign | 0x7BFF;
    }
    if hexp <= 0 {
        if hexp < -10 { return sign; }
        let m = (mant | 0x800000) >> (1 - hexp);
        let rounded = (m + 0x1000 + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }
    let rounded = mant + 0x1000 + ((mant >> 13) & 1);
    if (rounded & 0x800000) != 0 {
        if hexp + 1 >= 31 { return sign | 0x7BFF; }
        return sign | (((hexp + 1) as u16) << 10);
    }
    sign | ((hexp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Sum `srcs[0..tp][start..start+dst_chunk.len()]` into disjoint slice `dst_chunk`.
pub fn sum_f16_slices_into_chunk(srcs: &[&[u16]], dst_chunk: &mut [u16], start: usize) {
    let lut = f16_to_f32_lut();
    let n = srcs.len();
    let len = dst_chunk.len();
    if n == 2 {
        let s0 = &srcs[0][start..start + len];
        let s1 = &srcs[1][start..start + len];
        for j in 0..len {
            let sum = lut[s0[j] as usize] + lut[s1[j] as usize];
            dst_chunk[j] = f32_to_f16_bits(sum);
        }
    } else if n == 4 {
        let s0 = &srcs[0][start..start + len];
        let s1 = &srcs[1][start..start + len];
        let s2 = &srcs[2][start..start + len];
        let s3 = &srcs[3][start..start + len];
        for j in 0..len {
            let sum = (lut[s0[j] as usize] + lut[s1[j] as usize])
                + (lut[s2[j] as usize] + lut[s3[j] as usize]);
            dst_chunk[j] = f32_to_f16_bits(sum);
        }
    } else {
        for j in 0..len {
            let mut acc = 0.0f32;
            for s in srcs {
                acc += lut[s[start + j] as usize];
            }
            dst_chunk[j] = f32_to_f16_bits(acc);
        }
    }
}

/// Sum `srcs[0..tp][start..end]` (IEEE-754 f16 bits) into `dst[start..end]`.
pub fn sum_f16_slices_into(srcs: &[&[u16]], dst: &mut [u16], start: usize, end: usize) {
    if start < end {
        sum_f16_slices_into_chunk(srcs, &mut dst[start..end], start);
    }
}

#[inline]
fn mg_next_f32_01(rng: &mut u64) -> f32 {
    (((crate::serve_http::splitmix64(rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

/// Build normalized filtered target distribution `(token_id, prob)` matching `serve_http::build_candidate_dist`.
pub fn build_filtered_probs(
    cands: &[(i32, f32)],
    sampling: &crate::serve_http::SamplingParams,
    min_p: f32,
) -> Vec<(i32, f32)> {
    let mut v: Vec<(i32, f32)> = cands
        .iter()
        .copied()
        .filter(|&(id, val)| id >= 0 && val.is_finite())
        .collect();
    if v.is_empty() {
        return Vec::new();
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if sampling.is_greedy() {
        return vec![(v[0].0, 1.0f32)];
    }
    if min_p > 0.0 && min_p.is_finite() {
        let temp = sampling.temperature.max(1e-5);
        let min_logit = v[0].1 + temp * min_p.ln();
        let mut kept = 1usize;
        while kept < v.len() && v[kept].1 >= min_logit {
            kept += 1;
        }
        v.truncate(kept);
    }
    crate::serve_http::build_candidate_dist(&v, sampling)
}

fn sample_from_prob_slice(probs: &[(i32, f32)], fallback: i32, rng: &mut u64) -> i32 {
    let mut total = 0.0f64;
    let mut last_pos_id = None;
    for &(id, p) in probs {
        if p > 0.0 && p.is_finite() {
            total += p as f64;
            last_pos_id = Some(id);
        }
    }
    if !(total > 0.0) || !total.is_finite() {
        return probs.first().map(|&(id, _)| id).unwrap_or(fallback);
    }
    let target = (mg_next_f32_01(rng) as f64) * total;
    let mut acc = 0.0f64;
    for &(id, p) in probs {
        if !(p > 0.0 && p.is_finite()) {
            continue;
        }
        acc += p as f64;
        if target < acc {
            return id;
        }
    }
    last_pos_id.unwrap_or(fallback)
}

/// Exact mathematically lossless `top_k == 0, min_p == 0, top_p < 1.0` probability builder
/// using per-rank Top-64 candidates and GPU FP64 `sum_exp` (4 B/row D2H instead of 808 KB/row).
/// Returns `Some(probs)` ONLY when the guaranteed-complete prefix (`val > floor_logit`) covers `top_p`,
/// otherwise returns `None` to trigger exact full-vocab D2H fallback.
pub fn try_exact_top64_probs_from_sum_exp(
    rank_cands: &[Vec<(i32, f32)>],
    rank_sum_exp: &[f32],
    sampling: &crate::serve_http::SamplingParams,
) -> Option<Vec<(i32, f32)>> {
    if sampling.is_greedy() || sampling.top_k != 0 {
        return None;
    }
    let top_p = sampling.top_p.clamp(0.0, 1.0) as f64;
    if top_p >= 1.0 {
        return None;
    }
    let tp = rank_cands.len();
    if tp == 0 || rank_sum_exp.len() != tp {
        return None;
    }
    let temp = (sampling.temperature.max(1e-5)) as f64;
    let mut rank_max = vec![f32::NEG_INFINITY; tp];
    let mut floor_logit = f32::NEG_INFINITY;
    let mut merged: Vec<(i32, f32)> = Vec::with_capacity(tp * 64);
    for r in 0..tp {
        let se = rank_sum_exp[r];
        if !(se > 0.0) || !se.is_finite() {
            return None;
        }
        let mut rmax = f32::NEG_INFINITY;
        let mut rmin = f32::INFINITY;
        let mut fin_cnt = 0usize;
        for &(id, val) in &rank_cands[r] {
            if id >= 0 && val.is_finite() {
                if val > rmax { rmax = val; }
                if val < rmin { rmin = val; }
                fin_cnt += 1;
                merged.push((id, val));
            }
        }
        if fin_cnt == 0 || !rmax.is_finite() {
            return None;
        }
        rank_max[r] = rmax;
        if fin_cnt >= 64 && rmin > floor_logit {
            floor_logit = rmin;
        }
    }
    let m_global = rank_max.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m_global.is_finite() {
        return None;
    }
    let mut z_total = 0.0f64;
    for r in 0..tp {
        let scale = (((rank_max[r] as f64) - (m_global as f64)) / temp).exp();
        z_total += (rank_sum_exp[r] as f64) * scale;
    }
    if !(z_total > 0.0) || !z_total.is_finite() {
        return None;
    }
    merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut kept: Vec<(i32, f64)> = Vec::with_capacity(merged.len().min(64));
    let mut cum = 0.0f64;
    for &(id, val) in &merged {
        if floor_logit.is_finite() && val <= floor_logit {
            return None;
        }
        let p = (((val as f64) - (m_global as f64)) / temp).exp() / z_total;
        kept.push((id, p));
        cum += p;
        if (cum - top_p).abs() <= 1e-4 {
            return None;
        }
        if cum > top_p {
            let sum_k: f64 = kept.iter().map(|&(_, x)| x).sum();
            if !(sum_k > 0.0) || !sum_k.is_finite() {
                return None;
            }
            return Some(kept.into_iter().map(|(tid, x)| (tid, (x / sum_k) as f32)).collect());
        }
    }
    if !floor_logit.is_finite() && !kept.is_empty() {
        let sum_k: f64 = kept.iter().map(|&(_, x)| x).sum();
        if sum_k > 0.0 && sum_k.is_finite() {
            return Some(kept.into_iter().map(|(tid, x)| (tid, (x / sum_k) as f32)).collect());
        }
    }
    None
}

/// Exact mathematically lossless rejection sampling from precomputed target probability slices.
pub fn verify_deterministic_draft_rejection_from_probs(
    drafts: &[i32],
    probs_per_pos: &[Vec<(i32, f32)>],
    fallback_tok: i32,
    rng: &mut u64,
) -> (usize, i32) {
    let k = drafts.len();
    for i in 0..k {
        let probs = &probs_per_pos[i];
        if probs.is_empty() {
            return (i, fallback_tok);
        }
        let total_p: f64 = probs
            .iter()
            .filter(|&&(_, p)| p > 0.0 && p.is_finite())
            .map(|&(_, p)| p as f64)
            .sum();
        let d = drafts[i];
        let p_d_raw = probs
            .iter()
            .find(|&&(id, _)| id == d)
            .map(|&(_, p)| if p > 0.0 && p.is_finite() { p as f64 } else { 0.0 })
            .unwrap_or(0.0);
        let p_d = if total_p > 0.0 { (p_d_raw / total_p).clamp(0.0, 1.0) } else { 0.0 };
        let u = mg_next_f32_01(rng) as f64;
        if u < p_d {
            continue;
        }
        let residual: Vec<(i32, f32)> = probs
            .iter()
            .copied()
            .filter(|&(id, p)| id != d && p > 0.0 && p.is_finite())
            .collect();
        let bonus = if residual.is_empty() {
            probs[0].0
        } else {
            sample_from_prob_slice(&residual, probs[0].0, rng)
        };
        return (i, bonus);
    }
    let bonus = sample_from_prob_slice(&probs_per_pos[k], fallback_tok, rng);
    (k, bonus)
}

/// Exact mathematically lossless rejection sampling for deterministic draft proposals (q(d_i) = 1).
/// Accepts `drafts[i]` with probability `p_i(drafts[i]) / sum(p_i)`; on first rejection samples bonus
/// from residual `p_i(x | x != drafts[i])`; if all drafts accepted, samples bonus from `p_{K}`.
pub fn verify_deterministic_draft_rejection(
    drafts: &[i32],
    cands_per_pos: &[Vec<(i32, f32)>],
    sampling: &crate::serve_http::SamplingParams,
    min_p: f32,
    fallback_tok: i32,
    rng: &mut u64,
) -> (usize, i32) {
    let probs_per_pos: Vec<Vec<(i32, f32)>> = cands_per_pos
        .iter()
        .map(|c| build_filtered_probs(c, sampling, min_p))
        .collect();
    verify_deterministic_draft_rejection_from_probs(drafts, &probs_per_pos, fallback_tok, rng)
}

#[inline]
pub fn mg_is_global_layer(il: usize) -> bool {
    (il % 4) == 3
}

#[inline]
pub fn mg_dflash_tap_slot(il: usize) -> Option<usize> {
    DF_TARGET_LAYERS.iter().position(|&t| t == il)
}

pub fn muse_dflash_enabled_from_env() -> bool {
    std::env::var("LUCY_MUSE_DFLASH")
        .map(|v| {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        })
        .unwrap_or(true)
}

pub fn muse_host_emb_from_env() -> Option<bool> {
    let v = std::env::var("LUCY_MUSE_HOST_EMB").ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Exact CPU equivalent of `sm70_mg_fq4_embed_lookup_kernel` for 16GB single-card Host RAM embedding.
pub fn deq_host_fq4_embed_rows(
    qw: &[u32],
    wmeta: &[u32],
    vocab_size: usize,
    h: usize,
    tok_ids: &[i32],
    eps: f32,
    want_normed: bool,
) -> Vec<u16> {
    let k8 = h / 8;
    let kg = h / 128;
    let mut out = vec![0u16; tok_ids.len() * h];
    for (m, &tid) in tok_ids.iter().enumerate() {
        let tok = if tid >= 0 && (tid as usize) < vocab_size { tid as usize } else { 0 };
        let qrow = &qw[tok * k8..(tok + 1) * k8];
        let mrow = &wmeta[tok * kg..(tok + 1) * kg];
        let dst = &mut out[m * h..(m + 1) * h];
        let mut sq = 0.0f32;
        for p in 0..k8 {
            let meta = mrow[p >> 4];
            let sc = f16_to_f32((meta & 0xFFFF) as u16);
            let bias = f16_to_f32((meta >> 16) as u16);
            let [ob0, ob1, ob2, ob3] = qrow[p].to_le_bytes();
            let qs = [
                ob0 & 0x0f, ob1 & 0x0f, ob2 & 0x0f, ob3 & 0x0f,
                ob0 >> 4, ob1 >> 4, ob2 >> 4, ob3 >> 4,
            ];
            let base = p * 8;
            for j in 0..8 {
                let wh = f32_to_f16((qs[j] as f32) * sc + bias);
                dst[base + j] = wh;
                if want_normed {
                    let wf = f16_to_f32(wh);
                    sq += wf * wf;
                }
            }
        }
        if want_normed {
            let inv = 1.0f32 / (sq / (h as f32) + eps).sqrt();
            for v in dst.iter_mut() {
                *v = f32_to_f16(f16_to_f32(*v) * inv);
            }
        }
    }
    out
}

pub fn muse_graph_enabled_from_env() -> bool {
    std::env::var("LUCY_MUSE_GRAPH")
        .map(|v| {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        })
        .unwrap_or(true)
}

pub fn muse_prefix_cache_bytes_from_env() -> usize {
    let gb = std::env::var("LUCY_MUSE_PREFIX_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(4.0);
    if !gb.is_finite() || gb <= 0.0 {
        0
    } else {
        ((gb.min(64.0)) * 1024.0 * 1024.0 * 1024.0) as usize
    }
}

// ---- FP16 / BF16 / FQ4 순수 러스트 변환 헬퍼 ----

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) & 1) as u32;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s << 31);
        }
        let mut mm = m;
        let mut ee = 127i32 - 14;
        while (mm & 0x400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        mm &= 0x3ff;
        return f32::from_bits((s << 31) | ((ee as u32) << 23) | (mm << 13));
    } else if e == 31 {
        return f32::from_bits((s << 31) | (0xff << 23) | (m << 13));
    }
    f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = (m + 0x1000) >> 13;
        return sign | (round as u16);
    }
    let round = mant + 0x1000;
    if round >= 0x0080_0000 {
        let ne = e + 1;
        if ne >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((ne as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

/// 원본 fractional_q4 (low_nibble_even_col, gs=256) 부분행렬을
/// Lucy Engine sm_60/sm_70 네이티브 HFMA2/WMMA 레이아웃 (byte j: lo4=q[j], hi4=q[4+j], gs=128 half2{scale,bias})으로 무손실 리패킹.
pub fn repack_fq4_slice(
    packed_src: &[u8],
    scale_src: &[u16],
    offset_src: &[u16],
    k_full: usize,
    row_start: usize,
    n_rows: usize,
    col_start: usize,
    k_cols: usize,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    if (col_start & 127) != 0 || (k_cols & 127) != 0 || col_start + k_cols > k_full {
        return Err(format!(
            "repack_fq4_slice invalid col range: col_start={} k_cols={} k_full={}",
            col_start, k_cols, k_full
        ));
    }
    let pk_stride = k_full / 2;
    let gs256_stride = k_full / 256;
    if packed_src.len() < (row_start + n_rows) * pk_stride {
        return Err("repack_fq4_slice packed_src too short".into());
    }
    if scale_src.len() < (row_start + n_rows) * gs256_stride
        || offset_src.len() < (row_start + n_rows) * gs256_stride
    {
        return Err("repack_fq4_slice scale/offset too short".into());
    }
    let k8 = k_cols / 8;
    let kg128 = k_cols / 128;
    let mut qw = vec![0u32; n_rows * k8];
    let mut wmeta = vec![0u32; n_rows * kg128];
    let cbyte0 = col_start / 2;
    for r in 0..n_rows {
        let src_r = row_start + r;
        let prow = &packed_src[src_r * pk_stride + cbyte0..src_r * pk_stride + cbyte0 + k_cols / 2];
        let qdst = &mut qw[r * k8..(r + 1) * k8];
        for p in 0..k8 {
            let b0 = prow[p * 4];
            let b1 = prow[p * 4 + 1];
            let b2 = prow[p * 4 + 2];
            let b3 = prow[p * 4 + 3];
            let q0 = b0 & 0x0f;
            let q1 = b0 >> 4;
            let q2 = b1 & 0x0f;
            let q3 = b1 >> 4;
            let q4 = b2 & 0x0f;
            let q5 = b2 >> 4;
            let q6 = b3 & 0x0f;
            let q7 = b3 >> 4;
            let ob0 = q0 | (q4 << 4);
            let ob1 = q1 | (q5 << 4);
            let ob2 = q2 | (q6 << 4);
            let ob3 = q3 | (q7 << 4);
            qdst[p] = u32::from_le_bytes([ob0, ob1, ob2, ob3]);
        }
        let srow = &scale_src[src_r * gs256_stride..(src_r + 1) * gs256_stride];
        let orow = &offset_src[src_r * gs256_stride..(src_r + 1) * gs256_stride];
        let mdst = &mut wmeta[r * kg128..(r + 1) * kg128];
        for g in 0..kg128 {
            let orig_g = (col_start + g * 128) / 256;
            let sc_u16 = srow[orig_g];
            let off_u16 = orow[orig_g];
            let bias_u16 = f32_to_f16(f16_to_f32(sc_u16) * f16_to_f32(off_u16));
            mdst[g] = (sc_u16 as u32) | ((bias_u16 as u32) << 16);
        }
    }
    Ok((qw, wmeta))
}

// ---- Prefix Cache (39 SWA-2048 링버퍼 + 13 Global KV + 5 DFlash SWA 링버퍼) ----

#[derive(Clone)]
pub struct MusePrefixEntry {
    pub tokens: Vec<i32>,
    /// `(image_start_token_pos, image_hash)` pairs strictly inside `tokens` to prevent cross-image cache collisions.
    pub vis_spans: Vec<(usize, u64)>,
    pub has_dflash: bool,
    /// 각 랭크별 스냅샷: [39 SWA (K+V) | 13 Global (prefix_len K+V) | 5 DFlash (K+V if has_dflash)]
    pub rank_blobs: Vec<Vec<u8>>,
    pub total_bytes: usize,
}

pub struct MusePrefixCache {
    cap_bytes: usize,
    used_bytes: usize,
    entries: VecDeque<Arc<MusePrefixEntry>>,
    hits: u64,
    misses: u64,
    saved_tokens: u64,
    evictions: u64,
}

impl MusePrefixCache {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
            saved_tokens: 0,
            evictions: 0,
        }
    }
    pub fn metrics(&self) -> NemoPrefixMetrics {
        NemoPrefixMetrics {
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            saved_tokens: self.saved_tokens,
            evictions: self.evictions,
            used_bytes: self.used_bytes,
            capacity_bytes: self.cap_bytes,
        }
    }
    pub fn lookup_longest(&mut self, prompt_ids: &[i32], vis_spans: &[(usize, u64)], need_df: bool) -> Option<Arc<MusePrefixEntry>> {
        if self.cap_bytes == 0 || prompt_ids.len() < 16 {
            self.misses += 1;
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;
        for (i, e) in self.entries.iter().enumerate() {
            if need_df && !e.has_dflash {
                continue;
            }
            let elen = e.tokens.len();
            if elen >= prompt_ids.len() || elen < 16 || elen <= best_len {
                continue;
            }
            if prompt_ids[..elen] == e.tokens[..] {
                let vis_ok = vis_spans.iter().copied().filter(|&(p, _)| p < elen).eq(e.vis_spans.iter().copied());
                if vis_ok {
                    best_len = elen;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(idx) = best_idx {
            let e = self.entries.remove(idx).unwrap();
            self.entries.push_back(Arc::clone(&e));
            self.hits += 1;
            self.saved_tokens += best_len as u64;
            Some(e)
        } else {
            self.misses += 1;
            None
        }
    }
    pub fn should_save(&self, tokens: &[i32], vis_spans: &[(usize, u64)], has_df: bool, est_bytes: usize) -> bool {
        if self.cap_bytes == 0 || tokens.len() < 16 || est_bytes == 0 || est_bytes > self.cap_bytes {
            return false;
        }
        let prefix_vis: Vec<(usize, u64)> = vis_spans.iter().copied().filter(|&(p, _)| p < tokens.len()).collect();
        for e in &self.entries {
            if e.tokens == tokens && e.vis_spans == prefix_vis && (e.has_dflash || !has_df) {
                return false;
            }
        }
        true
    }
    pub fn insert(&mut self, tokens: Vec<i32>, vis_spans: Vec<(usize, u64)>, has_df: bool, rank_blobs: Vec<Vec<u8>>) {
        if self.cap_bytes == 0 || tokens.len() < 16 {
            return;
        }
        let total_bytes: usize = rank_blobs.iter().map(|v| v.len()).sum();
        if total_bytes == 0 || total_bytes > self.cap_bytes {
            return;
        }
        let prefix_vis: Vec<(usize, u64)> = vis_spans.into_iter().filter(|&(p, _)| p < tokens.len()).collect();
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens && e.vis_spans == prefix_vis) {
            if let Some(old) = self.entries.remove(pos) {
                self.used_bytes = self.used_bytes.saturating_sub(old.total_bytes);
            }
        }
        while self.used_bytes + total_bytes > self.cap_bytes {
            if let Some(old) = self.entries.pop_front() {
                self.used_bytes = self.used_bytes.saturating_sub(old.total_bytes);
                self.evictions += 1;
            } else {
                break;
            }
        }
        self.used_bytes += total_bytes;
        self.entries.push_back(Arc::new(MusePrefixEntry {
            tokens,
            vis_spans: prefix_vis,
            has_dflash: has_df,
            rank_blobs,
            total_bytes,
        }));
    }
}

// ---- ATEM 채팅 포매터 + 채널 분리 파서 (to=self -> reasoning_content, to=user -> content) ----

fn esc_atem(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub fn format_muse_glimmer_chat(
    messages: &[ChatMessage],
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    json_schema: Option<&str>,
) -> String {
    let eff = match reasoning_effort.unwrap_or(if enable_thinking { "medium" } else { "low" }) {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        _ => if enable_thinking { 32 } else { 8 },
    };
    let mut idx = 0usize;
    let mut sys_inst: Option<String> = None;
    if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            sys_inst = Some(esc_atem(&first.content));
            idx = 1;
        }
    }
    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(inst) = sys_inst {
        if !inst.is_empty() {
            sys_parts.push(inst);
        }
    }
    if let Some(schema) = json_schema {
        if !schema.is_empty() {
            sys_parts.push(format!(
                "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                esc_atem(schema)
            ));
        }
    }
    sys_parts.push(format!("Reasoning strength: {}.", eff));
    sys_parts.push(
        "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".".to_string()
    );

    let mut out = String::with_capacity(1024);
    out.push_str("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");
    for m in &messages[idx..] {
        match m.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&m.role);
                out.push_str("<|message|>");
                out.push_str(&esc_atem(&m.content));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&esc_atem(&m.content));
                out.push_str("<|eot|>");
            }
            "assistant" => {
                out.push_str("<|start|>assistant to=user<|message|>");
                out.push_str(&esc_atem(&m.content));
                out.push_str("<|eot|>");
            }
            _ => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&esc_atem(&m.content));
                out.push_str("<|eot|>");
            }
        }
    }
    if enable_thinking {
        out.push_str("<|start|>assistant");
    } else {
        out.push_str("<|start|>assistant to=user<|message|>");
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MuseSplitChunk {
    Reasoning(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtemChannel {
    Header,
    Reasoning,
    Content,
}

pub struct MuseAtemSplitter {
    ch: AtemChannel,
    header_buf: String,
}

impl MuseAtemSplitter {
    pub fn new(prefilled_user_channel: bool) -> Self {
        Self {
            ch: if prefilled_user_channel { AtemChannel::Content } else { AtemChannel::Header },
            header_buf: String::new(),
        }
    }

    pub fn push_token(&mut self, token_id: i32, piece: &str) -> Vec<MuseSplitChunk> {
        if token_id == MG_EOM_ID || token_id == MG_START_ID {
            self.ch = AtemChannel::Header;
            self.header_buf.clear();
            return Vec::new();
        }
        if token_id == MG_MSG_ID {
            let h = self.header_buf.trim().to_ascii_lowercase();
            if h.contains("to=self") {
                self.ch = AtemChannel::Reasoning;
            } else {
                self.ch = AtemChannel::Content;
            }
            self.header_buf.clear();
            return Vec::new();
        }
        if piece.is_empty() {
            return Vec::new();
        }
        match self.ch {
            AtemChannel::Header => {
                self.header_buf.push_str(piece);
                Vec::new()
            }
            AtemChannel::Reasoning => vec![MuseSplitChunk::Reasoning(piece.to_string())],
            AtemChannel::Content => vec![MuseSplitChunk::Content(piece.to_string())],
        }
    }
}

// ---- OpenAI 호환 요청 파서 ----

/// Encode Muse-Glimmer ATEM prompt with multimodal `\x1EIMG{k}\x1F` sentinels expanded directly into
/// `[MG_IMAGE_START_ID, MG_IMAGE_PATCH_ID * n_k, MG_IMAGE_END_ID]` token IDs.
/// Returns `(prompt_ids, vis_spans)` where `vis_spans` holds `(start_token_pos, img_hashes[k])`.
pub fn encode_muse_glimmer_chat_mm(
    tok: &crate::tokenizer::BpeTokenizer,
    messages: &[ChatMessage],
    image_token_counts: &[usize],
    image_hashes: &[u64],
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    json_schema: Option<&str>,
) -> (Vec<i32>, Vec<(usize, u64)>) {
    let formatted = format_muse_glimmer_chat(messages, enable_thinking, reasoning_effort, json_schema);
    if image_token_counts.is_empty() {
        return (tok.encode(&formatted), Vec::new());
    }
    let mut ids = Vec::with_capacity(formatted.len() / 3 + image_token_counts.iter().sum::<usize>() + 16);
    let mut vis_spans: Vec<(usize, u64)> = Vec::with_capacity(image_token_counts.len());
    let mut rest = formatted.as_str();
    while let Some(s) = rest.find("\x1EIMG") {
        if s > 0 {
            ids.extend(tok.encode(&rest[..s]));
        }
        let after = &rest[s + 4..];
        if let Some(e) = after.find('\x1F') {
            if let Ok(idx) = after[..e].parse::<usize>() {
                if idx < image_token_counts.len() {
                    let start_pos = ids.len();
                    let h = image_hashes.get(idx).copied().unwrap_or(0);
                    vis_spans.push((start_pos, h));
                    ids.push(MG_IMAGE_START_ID);
                    for _ in 0..image_token_counts[idx] {
                        ids.push(MG_IMAGE_PATCH_ID);
                    }
                    ids.push(MG_IMAGE_END_ID);
                }
            }
            rest = &after[e + 1..];
        } else {
            ids.extend(tok.encode(after));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        ids.extend(tok.encode(rest));
    }
    (ids, vis_spans)
}

#[derive(Debug, Clone)]
pub struct MuseChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
    pub stream: bool,
    pub stop: Vec<String>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub json_schema: Option<String>,
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn parse_json_string(b: &[u8], i: &mut usize) -> Result<String, String> {
    skip_ws(b, i);
    if *i >= b.len() || b[*i] != b'"' {
        return Err("expected JSON string".into());
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' && *i < b.len() {
            let esc = b[*i];
            *i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if *i + 4 <= b.len() => {
                    let hex = std::str::from_utf8(&b[*i..*i + 4]).unwrap_or("0000");
                    *i += 4;
                    if let Ok(code) = u16::from_str_radix(hex, 16) {
                        if (0xD800..=0xDBFF).contains(&code)
                            && *i + 6 <= b.len()
                            && b[*i] == b'\\'
                            && b[*i + 1] == b'u'
                        {
                            let hex2 = std::str::from_utf8(&b[*i + 2..*i + 6]).unwrap_or("0000");
                            if let Ok(low) = u16::from_str_radix(hex2, 16) {
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    *i += 6;
                                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                    continue;
                                }
                            }
                        }
                        if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other as char),
            }
        } else {
            let start = *i - 1;
            let mut end = *i;
            while end < b.len() && b[end] != b'"' && b[end] != b'\\' {
                end += 1;
            }
            out.push_str(&String::from_utf8_lossy(&b[start..end]));
            *i = end;
        }
    }
    Err("unterminated JSON string".into())
}

const MAX_JSON_DEPTH: usize = 64;

fn skip_json_val_depth(b: &[u8], i: &mut usize, depth: usize) -> Result<usize, String> {
    if depth > MAX_JSON_DEPTH {
        return Err("JSON nesting depth exceeded".into());
    }
    skip_ws(b, i);
    let start = *i;
    if *i >= b.len() {
        return Err("unexpected EOF".into());
    }
    match b[*i] {
        b'"' => { let _ = parse_json_string(b, i)?; }
        b'{' => {
            *i += 1;
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b'}' {
                *i += 1;
            } else {
                loop {
                    skip_ws(b, i);
                    let _ = parse_json_string(b, i)?;
                    skip_ws(b, i);
                    if *i >= b.len() || b[*i] != b':' { return Err("expected :".into()); }
                    *i += 1;
                    skip_json_val_depth(b, i, depth + 1)?;
                    skip_ws(b, i);
                    if *i >= b.len() { return Err("unterminated JSON object".into()); }
                    if b[*i] == b',' { *i += 1; continue; }
                    if b[*i] == b'}' { *i += 1; break; }
                    return Err("expected , or } in JSON object".into());
                }
            }
        }
        b'[' => {
            *i += 1;
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b']' {
                *i += 1;
            } else {
                loop {
                    skip_ws(b, i);
                    skip_json_val_depth(b, i, depth + 1)?;
                    skip_ws(b, i);
                    if *i >= b.len() { return Err("unterminated JSON array".into()); }
                    if b[*i] == b',' { *i += 1; continue; }
                    if b[*i] == b']' { *i += 1; break; }
                    return Err("expected , or ] in JSON array".into());
                }
            }
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b':' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
            if *i == start {
                return Err("unexpected JSON token".into());
            }
        }
    }
    Ok(start)
}

fn skip_json_val(b: &[u8], i: &mut usize) -> Result<usize, String> {
    skip_json_val_depth(b, i, 0)
}

fn parse_json_token_raw(b: &[u8], i: &mut usize) -> Result<String, String> {
    let s = skip_json_val(b, i)?;
    Ok(String::from_utf8_lossy(&b[s..*i]).trim().to_string())
}

pub fn parse_muse_openai_request(body: &str, default_model: &str) -> Result<MuseChatRequest, String> {
    let b = body.as_bytes();
    let mut i = 0usize;
    skip_ws(b, &mut i);
    if i >= b.len() || b[i] != b'{' {
        return Err("request body must be JSON object".into());
    }
    i += 1;
    let mut req = MuseChatRequest {
        model: default_model.to_string(),
        messages: Vec::new(),
        images: Vec::new(),
        max_tokens: 1024,
        temperature: 0.0,
        top_p: 0.95,
        top_k: 64,
        min_p: 0.0,
        seed: 42,
        stream: false,
        stop: Vec::new(),
        enable_thinking: true,
        reasoning_effort: None,
        json_schema: None,
    };
    loop {
        skip_ws(b, &mut i);
        if i >= b.len() { return Err("unterminated top-level JSON object".into()); }
        if b[i] == b'}' { i += 1; break; }
        let k = parse_json_string(b, &mut i)?;
        skip_ws(b, &mut i);
        if i >= b.len() || b[i] != b':' { return Err("expected :".into()); }
        i += 1;
        skip_ws(b, &mut i);
        match k.as_str() {
            "model" => req.model = parse_json_string(b, &mut i)?,
            "max_tokens" | "max_completion_tokens" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<usize>() {
                    req.max_tokens = v.clamp(1, 32_768);
                }
            }
            "temperature" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<f32>() {
                    if v.is_finite() { req.temperature = v.clamp(0.0, 2.0); }
                }
            }
            "top_p" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<f32>() {
                    if v.is_finite() { req.top_p = v.clamp(0.01, 1.0); }
                }
            }
            "top_k" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<usize>() { req.top_k = v; }
            }
            "min_p" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<f32>() {
                    if v.is_finite() { req.min_p = v.clamp(0.0, 1.0); }
                }
            }
            "seed" => {
                let s = parse_json_token_raw(b, &mut i)?;
                if let Ok(v) = s.parse::<u64>() { req.seed = v; }
            }
            "stream" => {
                let s = parse_json_token_raw(b, &mut i)?;
                req.stream = s == "true";
            }
            "reasoning_effort" => {
                if i < b.len() && b[i] == b'"' {
                    req.reasoning_effort = Some(parse_json_string(b, &mut i)?);
                } else {
                    let _ = skip_json_val(b, &mut i)?;
                }
            }
            "stop" => {
                if i < b.len() && b[i] == b'"' {
                    let s = parse_json_string(b, &mut i)?;
                    if !s.is_empty() { req.stop.push(s); }
                } else if i < b.len() && b[i] == b'[' {
                    i += 1;
                    loop {
                        skip_ws(b, &mut i);
                        if i >= b.len() || b[i] == b']' { if i < b.len() { i += 1; } break; }
                        if b[i] == b'"' {
                            let s = parse_json_string(b, &mut i)?;
                            if !s.is_empty() { req.stop.push(s); }
                        } else {
                            let _ = skip_json_val(b, &mut i)?;
                        }
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b',' { i += 1; }
                    }
                } else {
                    let _ = skip_json_val(b, &mut i)?;
                }
            }
            "chat_template_kwargs" => {
                if i < b.len() && b[i] == b'{' {
                    i += 1;
                    loop {
                        skip_ws(b, &mut i);
                        if i >= b.len() || b[i] == b'}' { if i < b.len() { i += 1; } break; }
                        let ck = parse_json_string(b, &mut i)?;
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b':' { i += 1; }
                        skip_ws(b, &mut i);
                        match ck.as_str() {
                            "enable_thinking" => {
                                let v = parse_json_token_raw(b, &mut i)?;
                                req.enable_thinking = v != "false";
                            }
                            "reasoning_effort" | "reasoning_strength" => {
                                if i < b.len() && b[i] == b'"' {
                                    req.reasoning_effort = Some(parse_json_string(b, &mut i)?);
                                } else {
                                    let _ = skip_json_val(b, &mut i)?;
                                }
                            }
                            _ => { let _ = skip_json_val(b, &mut i)?; }
                        }
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b',' { i += 1; }
                    }
                } else {
                    let _ = skip_json_val(b, &mut i)?;
                }
            }
            "response_format" => {
                let raw = parse_json_token_raw(b, &mut i)?;
                if raw.contains("json_schema") {
                    if let Some(pos) = raw.find("\"schema\"") {
                        let sub = &raw[pos + 8..];
                        if let Some(colon) = sub.find(':') {
                            let sb = sub[colon + 1..].as_bytes();
                            let mut j = 0usize;
                            if let Ok(st) = skip_json_val(sb, &mut j) {
                                req.json_schema = Some(String::from_utf8_lossy(&sb[st..j]).trim().to_string());
                            }
                        }
                    }
                }
            }
            "messages" => {
                if i >= b.len() || b[i] != b'[' { return Err("messages must be array".into()); }
                i += 1;
                loop {
                    skip_ws(b, &mut i);
                    if i >= b.len() || b[i] == b']' { if i < b.len() { i += 1; } break; }
                    if b[i] != b'{' { return Err("message item must be object".into()); }
                    i += 1;
                    let mut role = String::new();
                    let mut raw_parts: Vec<(Option<String>, String)> = Vec::new();
                    let mut plain_content: Option<String> = None;
                    loop {
                        skip_ws(b, &mut i);
                        if i >= b.len() || b[i] == b'}' { if i < b.len() { i += 1; } break; }
                        let mk = parse_json_string(b, &mut i)?;
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b':' { i += 1; }
                        skip_ws(b, &mut i);
                        match mk.as_str() {
                            "role" => role = parse_json_string(b, &mut i)?,
                            "content" => {
                                if i < b.len() && b[i] == b'"' {
                                    plain_content = Some(parse_json_string(b, &mut i)?);
                                } else if i < b.len() && b[i] == b'[' {
                                    i += 1;
                                    loop {
                                        skip_ws(b, &mut i);
                                        if i >= b.len() || b[i] == b']' { if i < b.len() { i += 1; } break; }
                                        if b[i] == b'{' {
                                            i += 1;
                                            let mut ptxt = String::new();
                                            let mut pimg: Option<String> = None;
                                            loop {
                                                skip_ws(b, &mut i);
                                                if i >= b.len() || b[i] == b'}' { if i < b.len() { i += 1; } break; }
                                                let pk = parse_json_string(b, &mut i)?;
                                                skip_ws(b, &mut i);
                                                if i < b.len() && b[i] == b':' { i += 1; }
                                                skip_ws(b, &mut i);
                                                if pk == "text" && i < b.len() && b[i] == b'"' {
                                                    ptxt = parse_json_string(b, &mut i)?;
                                                } else if pk == "image_url" {
                                                    if i < b.len() && b[i] == b'"' {
                                                        pimg = Some(parse_json_string(b, &mut i)?);
                                                    } else if i < b.len() && b[i] == b'{' {
                                                        i += 1;
                                                        loop {
                                                            skip_ws(b, &mut i);
                                                            if i >= b.len() || b[i] == b'}' { if i < b.len() { i += 1; } break; }
                                                            let uk = parse_json_string(b, &mut i)?;
                                                            skip_ws(b, &mut i);
                                                            if i < b.len() && b[i] == b':' { i += 1; }
                                                            skip_ws(b, &mut i);
                                                            if uk == "url" && i < b.len() && b[i] == b'"' {
                                                                pimg = Some(parse_json_string(b, &mut i)?);
                                                            } else {
                                                                let _ = skip_json_val(b, &mut i)?;
                                                            }
                                                            skip_ws(b, &mut i);
                                                            if i < b.len() && b[i] == b',' { i += 1; }
                                                        }
                                                    } else {
                                                        let _ = skip_json_val(b, &mut i)?;
                                                    }
                                                } else {
                                                    let _ = skip_json_val(b, &mut i)?;
                                                }
                                                skip_ws(b, &mut i);
                                                if i < b.len() && b[i] == b',' { i += 1; }
                                            }
                                            raw_parts.push((pimg.filter(|u| !u.is_empty()), ptxt));
                                        } else {
                                            let _ = skip_json_val(b, &mut i)?;
                                        }
                                        skip_ws(b, &mut i);
                                        if i < b.len() && b[i] == b',' { i += 1; }
                                    }
                                } else {
                                    let _ = skip_json_val(b, &mut i)?;
                                }
                            }
                            _ => { let _ = skip_json_val(b, &mut i)?; }
                        }
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b',' { i += 1; }
                    }
                    if !role.is_empty() {
                        let msg_has_img = raw_parts.iter().any(|(im, _)| im.is_some());
                        if msg_has_img && role != "user" {
                            return Err("이미지는 user 역할 메시지에만 첨부할 수 있습니다".into());
                        }
                        let content = if let Some(pc) = plain_content {
                            pc
                        } else {
                            let mut c = String::new();
                            for (pimg, ptxt) in raw_parts {
                                if let Some(u) = pimg {
                                    let img_idx = req.images.len();
                                    req.images.push(u);
                                    c.push_str(&format!("\x1EIMG{}\x1F", img_idx));
                                }
                                if msg_has_img {
                                    c.push_str(&ptxt.replace(['\x1E', '\x1F'], ""));
                                } else {
                                    c.push_str(&ptxt);
                                }
                            }
                            c
                        };
                        req.messages.push(ChatMessage { role, content });
                    }
                    skip_ws(b, &mut i);
                    if i < b.len() && b[i] == b',' { i += 1; }
                }
            }
            _ => { let _ = skip_json_val(b, &mut i)?; }
        }
        skip_ws(b, &mut i);
        if i >= b.len() {
            return Err("unterminated top-level JSON object".into());
        }
        if b[i] == b',' {
            i += 1;
        } else if b[i] == b'}' {
            i += 1;
            break;
        } else {
            return Err("expected , or } in request JSON".into());
        }
    }
    skip_ws(b, &mut i);
    if i != b.len() {
        return Err("trailing data after JSON object".into());
    }
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    Ok(req)
}

#[cfg(feature = "cuda")]
mod cuda_rt {
    use super::*;
    use crate::compat_api;
    use crate::muse_glimmer_vision::{muse_vision_mode_from_env, MuseVisionTower};
    use crate::safetensors::{SafetensorsIndex, TensorMeta};
    use crate::serve_http::SamplingParams;
    use crate::tokenizer::BpeTokenizer;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    extern "C" {
        fn v100_sm70_set_device(device_id: i32) -> i32;
        fn v100_sm70_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_free(dev_ptr: *mut c_void) -> i32;
        fn v100_sm70_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_stream_create(out_st: *mut *mut c_void) -> i32;
        fn v100_sm70_stream_sync(st: *mut c_void) -> i32;
        fn v100_sm70_stream_destroy(st: *mut c_void) -> i32;
        fn v100_sm70_enable_peer_access(src_dev: i32, dst_dev: i32) -> i32;
        fn v100_sm70_ds41_memcpy_peer_async(dst: *mut c_void, dst_dev: i32, src: *const c_void, src_dev: i32, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_ds41_add_f16(a: *const c_void, b: *const c_void, out: *mut c_void, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_ml5_p2p_allreduce4_f16(p0: *const c_void, p1: *const c_void, p2: *const c_void, p3: *const c_void, dst: *mut c_void, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_ml5_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_ml5_argmax_f32(logits: *const f32, n: i32, out_id: *mut i32, out_val: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_ml5_topk16_f32(logits: *const f32, n: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_ml5_topk64_f32(logits: *const f32, n: i32, k_out: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_f32_out(x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_f16_to_f32(src: *const c_void, dst: *mut f32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_rmsnorm_f32_to_f16(src: *const f32, w: *const c_void, dst: *mut c_void, b: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f32_to_f16(x: *const c_void, dyn_p: *const f32, base: *const c_void, out: *mut c_void, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_qk_norm_rope_f16(qk: *mut c_void, nw: *const c_void, b: i32, nh: i32, hd: i32, pos_start: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_v2_dynseq_f16(
            local_buf_f16: *mut c_void, local_inbox_ll8b: *mut u64, peer_inboxes_ll8b: *const *mut u64,
            timeout_cnt: *mut u32, d_base_seq: *const u32, seq_offset: u32,
            num_elems: i32, max_h2_stride: i32, rank: i32, world_size: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_ml5_ll8b_argmax4_f32(
            local_ids: *const i32, local_vals: *const f32, out_global_ids: *mut i32,
            local_inbox_ll8b: *mut u64, peer_inboxes_ll8b: *const *mut u64, timeout_cnt: *mut u32,
            d_base_seq: *const u32, seq_offset: u32, n_rows: i32, vocab_offset: i32, fallback_id: i32,
            max_h2_stride: i32, rank: i32, world_size: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_q4_graph_begin_capture(st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_end_instantiate(st: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn v100_sm70_q4_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_destroy(exec: *mut c_void) -> i32;

        // Muse-Glimmer 전용 SM70/SM60 ABI
        fn v100_sm70_mg_fq4_linear_f16(
            x_f16: *const c_void, qw: *const u32, wmeta_h2: *const c_void,
            y_f16: *mut c_void, ws_f16: *mut c_void, ws_bytes: usize,
            m: i32, n: i32, k: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_fq4_lmhead_f32(
            x_f16: *const c_void, qw: *const u32, wmeta_h2: *const c_void,
            y_f32: *mut f32, m: i32, n: i32, k: i32,
            out_scale: f32, softcap: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_fq4_lmhead_ws_f32(
            x_f16: *const c_void, qw: *const u32, wmeta_h2: *const c_void,
            y_f32: *mut f32, ws_f16: *mut c_void, ws_bytes: usize,
            m: i32, n: i32, k: i32,
            out_scale: f32, softcap: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_fq4_embed_lookup_f16(
            d_tok_ids: *const i32, qw: *const u32, wmeta_h2: *const c_void,
            out_raw_f16: *mut c_void, out_normed_f16: *mut c_void,
            m: i32, vocab_size: i32, h: i32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_rmsnorm_f32_to_f16(
            x_f32: *const f32, w_f16: *const c_void, y_f16: *mut c_void,
            m: i32, h: i32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_post_norm_add_f16_to_f32(
            branch_f16: *const c_void, w_f16: *const c_void, res_f32: *mut f32,
            m: i32, h: i32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_f32_to_f16_tap(
            src_f32: *const f32, dst_tap_f16: *mut c_void,
            m: i32, h: i32, n_taps: i32, tap_idx: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_qk_norm_rope_kv_write_gqa_f16(
            q_f16: *mut c_void, k_f16: *const c_void, v_f16: *const c_void,
            k_cache: *mut c_void, v_cache: *mut c_void,
            d_pos: *const i32, pos_fallback: i32,
            m: i32, n_qh: i32, n_kv: i32, hd: i32, ring_cap: i32,
            use_rope: i32, theta: f32, qk_scale: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_mqa_attn_gated_gqa_f16(
            q_f16: *const c_void, gate_f16: *const c_void,
            k_cache: *const c_void, v_cache: *const c_void, out_f16: *mut c_void,
            d_pos: *const i32, pos_fallback: i32,
            m: i32, n_qh: i32, n_kv: i32, hd: i32, sliding_window: i32, ring_cap: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_dflash_ctx_kv_write_f16(
            k_f16: *const c_void, v_f16: *const c_void, k_norm_w: *const c_void,
            k_ring: *mut c_void, v_ring: *mut c_void,
            pos_start: i32, m: i32, n_kv: i32, hd: i32, ring_cap: i32,
            theta: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_dflash_attn_ring_f16(
            q_f16: *const c_void, k_ring: *const c_void, v_ring: *const c_void,
            kn_f16: *const c_void, vn_f16: *const c_void, out_f16: *mut c_void,
            b: i32, c_len: i32, c_lo: i32, pos_start: i32,
            win: i32, ring_cap: i32, n_qh: i32, n_kv: i32, hd: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_dflash_dyn_conv_f16_add_f32(
            x_f16: *const c_void, dyn_p: *const f32, base: *const c_void,
            res_f32: *mut f32, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_split_qkvg_f16(
            qkvg: *const c_void, q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void, g_out: *mut c_void,
            m: i32, nq: i32, nkv: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_fused_gu_swiglu_f16(
            gu: *const c_void, out: *mut c_void, m: i32, inter: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_p2p_sys_barrier(
            my_bar: *mut u32, peer_bars: *const *mut u32, timeout_cnt: *mut u32,
            d_base_seq: *const u32, seq_off: u32, rank: i32, world_size: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_qk_norm_rope_kv_write_gqa_batch_f16(
            q_f16: *mut c_void, k_f16: *const c_void, v_f16: *const c_void,
            k_cache: *mut c_void, v_cache: *mut c_void,
            d_slot_ids: *const i32, d_pos_arr: *const i32,
            m: i32, n_qh: i32, n_kv: i32, hd: i32, kv_cap: i32, ring_cap: i32,
            use_rope: i32, theta: f32, qk_scale: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_mqa_attn_gated_gqa_batch_f16(
            q_f16: *const c_void, gate_f16: *const c_void,
            k_cache: *const c_void, v_cache: *const c_void, out_f16: *mut c_void,
            d_slot_ids: *const i32, d_pos_arr: *const i32,
            m: i32, n_qh: i32, n_kv: i32, hd: i32, kv_cap: i32, sliding_window: i32, ring_cap: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_argmax_batch_f32(
            logits_f32: *const f32, m: i32, n: i32,
            out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_mg_host_alloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_mg_host_free_pinned(ptr: *mut c_void) -> i32;
        fn v100_sm70_mg_mem_info(dev_id: i32, free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        fn v100_sm70_mg_p2p_nvlink_ok(dev_a: i32, dev_b: i32) -> i32;
        fn v100_sm70_mg_row_softmax_sum_f32(
            logits_f32: *const f32, row_max_f32: *const f32, row_max_stride: i32,
            out_sum_exp_f32: *mut f32, m: i32, n: i32, inv_temp: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_vis_scatter_rows_f16(
            dst_f16: *mut c_void, src_f16: *const c_void, dst_rows: *const i32,
            n_rows: i32, d: i32, st: *mut c_void,
        ) -> i32;
    }

    const LL8B_M1_H2_STRIDE: usize = MG_H / 2; // 3328 -> 852 KB (100% L2-resident on V100!)
    const LL8B_M1_INBOX_BYTES: usize = 8 * 4 * LL8B_M1_H2_STRIDE * 8;
    const TARGET_AR_COUNT_M1: u32 = (MG_LAYERS as u32) * 2 + 1;
    const TARGET_P2P_BAR_COUNT_M16: u32 = (MG_LAYERS as u32) * 4;
    const TARGET_LL8B_ARG_COUNT_M16: u32 = 4;
    const DFLASH_P2P_BAR_COUNT: u32 = (DF_LAYERS as u32) * 4;

    #[inline]
    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("CUDA 오류 ({}): rc={}", ctx, rc))
        }
    }

    struct DevBuf {
        ptr: *mut c_void,
        bytes: usize,
        dev_id: i32,
    }
    unsafe impl Send for DevBuf {}
    unsafe impl Sync for DevBuf {}
    impl DevBuf {
        fn alloc(dev_id: i32, bytes: usize) -> Result<Self, String> {
            let b = bytes.max(16);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "alloc_dev")?;
                ck(v100_sm70_malloc(&mut ptr, b), "malloc")?;
            }
            Ok(Self { ptr, bytes: b, dev_id })
        }
        fn alloc_zero(dev_id: i32, bytes: usize, st: *mut c_void) -> Result<Self, String> {
            let buf = Self::alloc(dev_id, bytes)?;
            let z = vec![0u8; buf.bytes];
            buf.upload_bytes(&z, st)?;
            Ok(buf)
        }
        fn upload_bytes(&self, src: &[u8], st: *mut c_void) -> Result<(), String> {
            if src.len() > self.bytes {
                return Err(format!("upload overflow: {} > {}", src.len(), self.bytes));
            }
            unsafe {
                ck(v100_sm70_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, src.len(), st), "h2d")?;
                ck(v100_sm70_stream_sync(st), "h2d_sync")?;
            }
            Ok(())
        }
        fn upload_u16(&self, src: &[u16], st: *mut c_void) -> Result<(), String> {
            let b = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 2) };
            self.upload_bytes(b, st)
        }
        fn upload_u32(&self, src: &[u32], st: *mut c_void) -> Result<(), String> {
            let b = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
            self.upload_bytes(b, st)
        }
        fn as_u32(&self) -> *const u32 { self.ptr as *const u32 }
        fn as_i32(&self) -> *const i32 { self.ptr as *const i32 }
        fn as_i32_mut(&self) -> *mut i32 { self.ptr as *mut i32 }
        fn as_f32(&self) -> *const f32 { self.ptr as *const f32 }
        fn as_f32_mut(&self) -> *mut f32 { self.ptr as *mut f32 }
    }
    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct CudaStream {
        raw: *mut c_void,
        dev_id: i32,
    }
    unsafe impl Send for CudaStream {}
    impl CudaStream {
        fn create(dev_id: i32) -> Result<Self, String> {
            let mut raw: *mut c_void = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "st_dev")?;
                ck(v100_sm70_stream_create(&mut raw), "st_create")?;
            }
            Ok(Self { raw, dev_id })
        }
    }
    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_stream_sync(self.raw);
                    let _ = v100_sm70_stream_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    struct StreamSyncOnDrop {
        dev_id: i32,
        st: *mut c_void,
        armed: bool,
    }
    impl StreamSyncOnDrop {
        fn new(dev_id: i32, st: *mut c_void) -> Self { Self { dev_id, st, armed: true } }
        fn disarm(&mut self) { self.armed = false; }
    }
    impl Drop for StreamSyncOnDrop {
        fn drop(&mut self) {
            if self.armed && !self.st.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_stream_sync(self.st);
                }
            }
        }
    }

    struct GraphSlot {
        exec: *mut c_void,
        dev_id: i32,
    }
    impl Drop for GraphSlot {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_q4_graph_destroy(self.exec);
                }
                self.exec = std::ptr::null_mut();
            }
        }
    }

    // ---- 멀티샤드 Safetensors 인덱스 로더 ----

    struct ShardedSt {
        shards: Vec<(PathBuf, SafetensorsIndex)>,
        map: HashMap<String, usize>,
    }

    impl ShardedSt {
        fn open_dir(dir: &Path, skip_vision: bool) -> Result<Self, String> {
            let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
                .map_err(|e| format!("read_dir {}: {}", dir.display(), e))?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            paths.sort();
            if paths.is_empty() {
                return Err(format!("safetensors 파일 없음: {}", dir.display()));
            }
            let mut shards = Vec::new();
            let mut map = HashMap::new();
            for p in paths {
                let idx = SafetensorsIndex::from_file_filtered(&p, |k| {
                    if skip_vision && k.contains("vision") { false } else { true }
                })?;
                if idx.tensors.is_empty() {
                    continue;
                }
                let si = shards.len();
                for k in idx.tensors.keys() {
                    map.insert(k.clone(), si);
                }
                shards.push((p, idx));
            }
            Ok(Self { shards, map })
        }

        fn get_meta(&self, name: &str) -> Result<(&Path, &TensorMeta), String> {
            let &si = self.map.get(name).ok_or_else(|| format!("텐서 없음: {}", name))?;
            let (ref p, ref idx) = self.shards[si];
            let m = idx.tensors.get(name).ok_or_else(|| format!("메타 없음: {}", name))?;
            Ok((p.as_path(), m))
        }

        fn read_raw(&self, name: &str) -> Result<(TensorMeta, Vec<u8>), String> {
            let (path, meta) = self.get_meta(name)?;
            let len = meta.data_end - meta.data_start;
            let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
            use std::io::{Seek, SeekFrom};
            f.seek(SeekFrom::Start(meta.data_start as u64)).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf).map_err(|e| format!("read {}: {}", name, e))?;
            Ok((meta.clone(), buf))
        }

        fn read_u16_vec(&self, name: &str) -> Result<(TensorMeta, Vec<u16>), String> {
            let (meta, raw) = self.read_raw(name)?;
            if raw.len() % 2 != 0 {
                return Err(format!("odd byte length for {}: {}", name, raw.len()));
            }
            let mut v = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                v.push(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok((meta, v))
        }

        fn load_bf16_as_f16_dev(&self, dev: i32, name: &str, add_one: bool, st: *mut c_void) -> Result<DevBuf, String> {
            let (meta, u16s) = self.read_u16_vec(name)?;
            let f16s: Vec<u16> = if meta.dtype == "BF16" {
                u16s.iter().map(|&b| {
                    let v = bf16_to_f32(b) + if add_one { 1.0 } else { 0.0 };
                    f32_to_f16(v)
                }).collect()
            } else if meta.dtype == "F16" {
                if add_one {
                    u16s.iter().map(|&b| f32_to_f16(f16_to_f32(b) + 1.0)).collect()
                } else {
                    u16s
                }
            } else if meta.dtype == "F32" {
                let (_, raw) = self.read_raw(name)?;
                raw.chunks_exact(4).map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + if add_one { 1.0 } else { 0.0 };
                    f32_to_f16(v)
                }).collect()
            } else {
                return Err(format!("unsupported dtype {} for {}", meta.dtype, name));
            };
            let buf = DevBuf::alloc(dev, f16s.len() * 2)?;
            buf.upload_u16(&f16s, st)?;
            Ok(buf)
        }

        fn load_fq4_dev(
            &self, dev: i32, prefix: &str,
            row_start: usize, n_rows: usize, col_start: usize, k_cols: usize,
            st: *mut c_void,
        ) -> Result<Fq4Dev, String> {
            let (mp, pk_raw) = self.read_raw(&format!("{}.weight_packed", prefix))?;
            let (_, sc_u16) = self.read_u16_vec(&format!("{}.weight_scale", prefix))?;
            let (_, off_u16) = self.read_u16_vec(&format!("{}.weight_offset", prefix))?;
            if mp.shape.len() != 2 {
                return Err(format!("bad shape {:?} for {}", mp.shape, prefix));
            }
            let k_full = mp.shape[1] * 2;
            let (qw, wmeta) = repack_fq4_slice(&pk_raw, &sc_u16, &off_u16, k_full, row_start, n_rows, col_start, k_cols)?;
            let d_qw = DevBuf::alloc(dev, qw.len() * 4)?;
            d_qw.upload_u32(&qw, st)?;
            let d_wm = DevBuf::alloc(dev, wmeta.len() * 4)?;
            d_wm.upload_u32(&wmeta, st)?;
            Ok(Fq4Dev { qw: d_qw, wmeta: d_wm, n: n_rows as i32, k: k_cols as i32 })
        }

        fn load_fq4_concat_dev(
            &self, dev: i32,
            specs: &[(&str, usize, usize)],
            col_start: usize, k_cols: usize, st: *mut c_void,
        ) -> Result<Fq4Dev, String> {
            let tot_rows: usize = specs.iter().map(|s| s.2).sum();
            let mut all_qw: Vec<u32> = Vec::with_capacity(tot_rows * (k_cols / 8));
            let mut all_wm: Vec<u32> = Vec::with_capacity(tot_rows * (k_cols / 128));
            for &(prefix, row_start, n_rows) in specs {
                let (mp, pk_raw) = self.read_raw(&format!("{}.weight_packed", prefix))?;
                let (_, sc_u16) = self.read_u16_vec(&format!("{}.weight_scale", prefix))?;
                let (_, off_u16) = self.read_u16_vec(&format!("{}.weight_offset", prefix))?;
                let k_full = mp.shape[1] * 2;
                let (qw, wm) = repack_fq4_slice(&pk_raw, &sc_u16, &off_u16, k_full, row_start, n_rows, col_start, k_cols)?;
                all_qw.extend_from_slice(&qw);
                all_wm.extend_from_slice(&wm);
            }
            let d_qw = DevBuf::alloc(dev, all_qw.len() * 4)?;
            d_qw.upload_u32(&all_qw, st)?;
            let d_wm = DevBuf::alloc(dev, all_wm.len() * 4)?;
            d_wm.upload_u32(&all_wm, st)?;
            Ok(Fq4Dev { qw: d_qw, wmeta: d_wm, n: tot_rows as i32, k: k_cols as i32 })
        }
    }

    struct Fq4Dev {
        qw: DevBuf,
        wmeta: DevBuf,
        n: i32,
        k: i32,
    }

    struct HostFq4Embed {
        qw: Vec<u32>,
        wmeta: Vec<u32>,
        n: usize,
        k: usize,
    }

    enum EmbedStore {
        Gpu(Fq4Dev),
        Host(Arc<HostFq4Embed>),
    }

    impl ShardedSt {
        fn load_fq4_host(
            &self, prefix: &str,
            row_start: usize, n_rows: usize, col_start: usize, k_cols: usize,
        ) -> Result<HostFq4Embed, String> {
            let (mp, pk_raw) = self.read_raw(&format!("{}.weight_packed", prefix))?;
            let (_, sc_u16) = self.read_u16_vec(&format!("{}.weight_scale", prefix))?;
            let (_, off_u16) = self.read_u16_vec(&format!("{}.weight_offset", prefix))?;
            if mp.shape.len() != 2 {
                return Err(format!("bad shape {:?} for {}", mp.shape, prefix));
            }
            let k_full = mp.shape[1] * 2;
            let (qw, wmeta) = repack_fq4_slice(&pk_raw, &sc_u16, &off_u16, k_full, row_start, n_rows, col_start, k_cols)?;
            Ok(HostFq4Embed { qw, wmeta, n: n_rows, k: k_cols })
        }
    }

    struct LayerDev {
        is_global: bool,
        in_ln: DevBuf,
        post_att_ln: DevBuf,
        pre_ffn_ln: DevBuf,
        post_ffn_ln: DevBuf,
        qkvg_proj: Fq4Dev,
        o_proj: Fq4Dev,
        mlp_gu: Fq4Dev,
        mlp_down: Fq4Dev,
        k_cache: DevBuf,
        v_cache: DevBuf,
        kv_cap: usize,
    }

    struct DfLayerDev {
        in_ln: DevBuf,
        post_ln: DevBuf,
        q_norm: DevBuf,
        k_norm: DevBuf,
        ac_base: DevBuf, // [2, 2, H] f16: side0 at 0, side1 at 2*H*2
        ac_proj: DevBuf, // [1664, H] f16
        mc_base: DevBuf,
        mc_proj: DevBuf,
        q_proj: Fq4Dev,
        k_proj: Fq4Dev,
        v_proj: Fq4Dev,
        o_proj: Fq4Dev,
        mlp_gu: Fq4Dev,
        mlp_down: Fq4Dev,
        k_ring: DevBuf, // [MG_SWA_RING_CAP, df_kvh_rank, MG_HD] f16
        v_ring: DevBuf,
    }

    struct DfModelDev {
        fc: Fq4Dev,         // [MG_H, 5*MG_H] replicated
        hidden_norm: DevBuf, // [MG_H] f16
        final_norm: DevBuf,  // [MG_H] f16
        layers: Vec<DfLayerDev>,
        // rank 0 only selector weights
        sel_hidden_proj: Option<DevBuf>, // [256, MG_H] f16
        sel_pred_bf16: Option<Vec<u16>>, // [MG_VOCAB, 256] host RAM
        sel_succ_bf16: Option<Vec<u16>>, // [MG_VOCAB, 256] host RAM
    }

    struct RankScratch {
        d_tok_ids: DevBuf,
        d_pos: DevBuf,
        d_slot_ids: DevBuf,
        d_pos_arr: DevBuf,
        d_emb_raw: DevBuf,
        d_emb_norm: DevBuf,
        h_f32: DevBuf,
        x_norm: DevBuf,
        qkvg_buf: DevBuf,
        q_buf: DevBuf,
        k_buf: DevBuf,
        v_buf: DevBuf,
        gate_buf: DevBuf,
        att_out: DevBuf,
        branch_out: DevBuf,
        peer_tmp: DevBuf,
        mlp_gu_buf: DevBuf,
        mlp_mid: DevBuf,
        deq_ws: DevBuf,
        logits_f32: DevBuf,
        d_arg_ids: DevBuf,
        d_arg_vals: DevBuf,
        d_global_ids: DevBuf,
        d_top_ids: DevBuf,
        d_top_vals: DevBuf,
        d_sum_exp: DevBuf,
        d_vis_rows: DevBuf,
        d_vis_emb: DevBuf,
        // DFlash-2 scratch
        d_tap: DevBuf,      // [MAX_PREFILL_CHUNK, 5*MG_H] f16
        df_ctx_f16: DevBuf, // [MAX_PREFILL_CHUNK, MG_H] f16
        df_ctx_f32: DevBuf, // [MAX_PREFILL_CHUNK, MG_H] f32
        df_ctx_hn: DevBuf,  // [MAX_PREFILL_CHUNK, MG_H] f16
        df_ctx_k: DevBuf,   // [MAX_PREFILL_CHUNK, df_kvh_rank*MG_HD] f16
        df_ctx_v: DevBuf,
        df_h_f32: DevBuf,   // [DF_BLOCK_SIZE, MG_H] f32
        df_x: DevBuf,       // [DF_BLOCK_SIZE, MG_H] f16
        df_x2: DevBuf,
        df_dyn_f32: DevBuf, // [DF_BLOCK_SIZE, DF_CONV_STRIDE] f32
        df_q: DevBuf,       // [DF_BLOCK_SIZE, df_qh_rank*MG_HD] f16
        df_kn: DevBuf,      // [DF_BLOCK_SIZE, df_kvh_rank*MG_HD] f16
        df_vn: DevBuf,
        df_ao: DevBuf,
        df_o: DevBuf,
        df_hp_f32: DevBuf,  // [DF_DRAFT_K, DF_SEL_RANK] f32
        // LL8B AllReduce (M=1 CUDA Graph & M=16 Argmax)
        d_ll8b_inbox: DevBuf,
        d_ll8b_peer_ptrs: DevBuf,
        d_ll8b_base_seq: DevBuf,
        d_ll8b_timeouts: DevBuf,
        // Lightweight 16B GPU-side P2P system barrier (M=16 1-pass NVLink AllReduce)
        d_p2p_bar: DevBuf,
        d_p2p_bar_ptrs: DevBuf,
        d_p2p_base_seq: DevBuf,
    }

    impl RankScratch {
        #[allow(clippy::too_many_arguments)]
        fn new(
            dev: i32,
            tp: usize,
            qh_rank: usize,
            kvh_rank: usize,
            inter_rank: usize,
            vocab_rank: usize,
            df_qh_rank: usize,
            df_kvh_rank: usize,
            has_df: bool,
            low_vram: bool,
            st: *mut c_void,
        ) -> Result<Self, String> {
            let max_m = MAX_PREFILL_CHUNK;
            let inbox_bytes = if tp > 1 { LL8B_M1_INBOX_BYTES } else { 64 };
            let d_ll8b_inbox = DevBuf::alloc_zero(dev, inbox_bytes, st)?;
            let deq_ws_bytes = if low_vram {
                (64 * 1024 * 1024usize).min((2 * inter_rank) * MG_H * 2)
            } else {
                (2 * inter_rank) * MG_H * 2
            };
            let peer_tmp_bytes = if tp > 1 { max_m * MG_H * 2 * 3 } else { 64 };
            let logits_rows = if low_vram { 16 } else { MAX_BATCH };
            let df_sz = |b: usize| if has_df { b } else { 64 };
            Ok(Self {
                d_tok_ids: DevBuf::alloc(dev, max_m * 4)?,
                d_pos: DevBuf::alloc_zero(dev, 16, st)?,
                d_slot_ids: DevBuf::alloc_zero(dev, MAX_BATCH * 4, st)?,
                d_pos_arr: DevBuf::alloc_zero(dev, MAX_BATCH * 4, st)?,
                d_emb_raw: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * MG_H * 2))?,
                d_emb_norm: DevBuf::alloc(dev, max_m * MG_H * 2)?,
                h_f32: DevBuf::alloc(dev, max_m * MG_H * 4)?,
                x_norm: DevBuf::alloc(dev, max_m * MG_H * 2)?,
                qkvg_buf: DevBuf::alloc(dev, max_m * (2 * qh_rank + 2 * kvh_rank) * MG_HD * 2)?,
                q_buf: DevBuf::alloc(dev, max_m * qh_rank * MG_HD * 2)?,
                k_buf: DevBuf::alloc(dev, max_m * kvh_rank * MG_HD * 2)?,
                v_buf: DevBuf::alloc(dev, max_m * kvh_rank * MG_HD * 2)?,
                gate_buf: DevBuf::alloc(dev, max_m * qh_rank * MG_HD * 2)?,
                att_out: DevBuf::alloc(dev, max_m * qh_rank * MG_HD * 2)?,
                branch_out: DevBuf::alloc(dev, max_m * MG_H * 2)?,
                peer_tmp: DevBuf::alloc(dev, peer_tmp_bytes)?,
                mlp_gu_buf: DevBuf::alloc(dev, max_m * 2 * inter_rank * 2)?,
                mlp_mid: DevBuf::alloc(dev, max_m * inter_rank * 2)?,
                deq_ws: DevBuf::alloc(dev, deq_ws_bytes)?,
                logits_f32: DevBuf::alloc(dev, logits_rows * vocab_rank * 4)?,
                d_arg_ids: DevBuf::alloc(dev, MAX_BATCH * 4)?,
                d_arg_vals: DevBuf::alloc(dev, MAX_BATCH * 4)?,
                d_global_ids: DevBuf::alloc(dev, MAX_BATCH * 4)?,
                d_top_ids: DevBuf::alloc(dev, MAX_BATCH * 64 * 4)?,
                d_top_vals: DevBuf::alloc(dev, MAX_BATCH * 64 * 4)?,
                d_sum_exp: DevBuf::alloc(dev, MAX_BATCH * 4)?,
                d_vis_rows: DevBuf::alloc(dev, max_m * 4)?,
                d_vis_emb: DevBuf::alloc(dev, max_m * MG_H * 2)?,
                d_tap: DevBuf::alloc(dev, df_sz(max_m * 5 * MG_H * 2))?,
                df_ctx_f16: DevBuf::alloc(dev, df_sz(max_m * MG_H * 2))?,
                df_ctx_f32: DevBuf::alloc(dev, df_sz(max_m * MG_H * 4))?,
                df_ctx_hn: DevBuf::alloc(dev, df_sz(max_m * MG_H * 2))?,
                df_ctx_k: DevBuf::alloc(dev, df_sz(max_m * df_kvh_rank * MG_HD * 2))?,
                df_ctx_v: DevBuf::alloc(dev, df_sz(max_m * df_kvh_rank * MG_HD * 2))?,
                df_h_f32: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * MG_H * 4))?,
                df_x: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * MG_H * 2))?,
                df_x2: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * MG_H * 2))?,
                df_dyn_f32: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * DF_CONV_STRIDE * 4))?,
                df_q: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * df_qh_rank * MG_HD * 2))?,
                df_kn: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * df_kvh_rank * MG_HD * 2))?,
                df_vn: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * df_kvh_rank * MG_HD * 2))?,
                df_ao: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * df_qh_rank * MG_HD * 2))?,
                df_o: DevBuf::alloc(dev, df_sz(DF_BLOCK_SIZE * MG_H * 2))?,
                df_hp_f32: DevBuf::alloc(dev, df_sz(DF_DRAFT_K * DF_SEL_RANK * 4))?,
                d_ll8b_inbox,
                d_ll8b_peer_ptrs: DevBuf::alloc(dev, 4 * 8)?,
                d_ll8b_base_seq: DevBuf::alloc_zero(dev, 16, st)?,
                d_ll8b_timeouts: DevBuf::alloc_zero(dev, 16, st)?,
                d_p2p_bar: DevBuf::alloc_zero(dev, 4 * 4, st)?,
                d_p2p_bar_ptrs: DevBuf::alloc(dev, 4 * 8)?,
                d_p2p_base_seq: DevBuf::alloc_zero(dev, 16, st)?,
            })
        }
    }

    // Drop 순서: 그래프 -> 가중치/스크래치 -> 마지막에 CUDA 스트림
    struct RankModel {
        rank: usize,
        tp: usize,
        dev_id: i32,
        qh_rank: usize,
        kvh_rank: usize,
        inter_rank: usize,
        vocab_rank: usize,
        vocab_start: usize,
        df_qh_rank: usize,
        df_kvh_rank: usize,
        df_inter_rank: usize,
        max_seq: usize,
        max_slots: usize,
        graph_m1: Option<GraphSlot>,
        graph_m16: Option<GraphSlot>,
        embed: EmbedStore,
        layers: Vec<LayerDev>,
        final_norm: DevBuf,
        lm_head: Fq4Dev,
        dflash: Option<DfModelDev>,
        sc: RankScratch,
        ll8b_seq: u32,
        p2p_bar_seq: u32,
        peer_branch_ptrs: [usize; 4],
        peer_dfo_ptrs: [usize; 4],
        stream: CudaStream,
    }

    impl RankModel {
        fn load(
            st_main: &ShardedSt,
            st_df: Option<&ShardedSt>,
            host_emb: Option<Arc<HostFq4Embed>>,
            rank: usize,
            tp: usize,
            dev_id: i32,
            max_seq: usize,
            bus: &SharedPeerBus,
        ) -> Result<Self, String> {
            if !(tp == 1 || tp == 2 || tp == 4) {
                return Err(format!("지원하지 않는 TP 크기: {}", tp));
            }
            let qh_rank = MG_N_QH / tp;
            let kvh_rank = if tp == 1 { MG_N_KVH } else { 1 };
            let inter_rank = MG_INTER / tp;
            let vocab_rank = MG_VOCAB / tp;
            let df_qh_rank = DF_N_QH / tp;
            let df_kvh_rank = DF_N_KVH / tp;
            let df_inter_rank = DF_INTER / tp;

            let stream = CudaStream::create(dev_id)?;
            let st = stream.raw;
            let mut init_free_b: usize = 0;
            let mut init_total_b: usize = 0;
            unsafe {
                ck(v100_sm70_mg_mem_info(dev_id, &mut init_free_b, &mut init_total_b), "mg_init_mem_info")?;
            }
            let low_vram = tp == 1 && init_total_b < 24 * 1024 * 1024 * 1024;
            let embed = match host_emb {
                Some(h) => EmbedStore::Host(h),
                None => EmbedStore::Gpu(st_main.load_fq4_dev(dev_id, "model.language_model.embed_tokens", 0, MG_VOCAB, 0, MG_H, st)?),
            };
            let final_norm = st_main.load_bf16_as_f16_dev(dev_id, "model.language_model.norm.weight", false, st)?;
            let vocab_start = rank * vocab_rank;
            let lm_head = st_main.load_fq4_dev(dev_id, "lm_head", vocab_start, vocab_rank, 0, MG_H, st)?;

            let q_row0 = rank * qh_rank * MG_HD;
            let kv_row0 = if tp == 1 {
                0
            } else if tp == 2 {
                rank * MG_HD
            } else {
                (rank / 2) * MG_HD
            };
            let kv_rows = kvh_rank * MG_HD;
            let o_col0 = q_row0;
            let mlp_row0 = rank * inter_rank;

            let mut layers = Vec::with_capacity(MG_LAYERS);
            for il in 0..MG_LAYERS {
                let p = format!("model.language_model.layers.{}", il);
                let is_global = mg_is_global_layer(il);
                let kv_cap = if is_global { max_seq } else { MG_SWA_RING_CAP };
                layers.push(LayerDev {
                    is_global,
                    in_ln: st_main.load_bf16_as_f16_dev(dev_id, &format!("{}.input_layernorm.weight", p), true, st)?,
                    post_att_ln: st_main.load_bf16_as_f16_dev(dev_id, &format!("{}.post_attention_layernorm.weight", p), true, st)?,
                    pre_ffn_ln: st_main.load_bf16_as_f16_dev(dev_id, &format!("{}.pre_feedforward_layernorm.weight", p), true, st)?,
                    post_ffn_ln: st_main.load_bf16_as_f16_dev(dev_id, &format!("{}.post_feedforward_layernorm.weight", p), true, st)?,
                    qkvg_proj: {
                        let qp = format!("{}.self_attn.q_proj", p);
                        let kp = format!("{}.self_attn.k_proj", p);
                        let vp = format!("{}.self_attn.v_proj", p);
                        let gp = format!("{}.self_attn.gate_proj", p);
                        st_main.load_fq4_concat_dev(
                            dev_id,
                            &[(&qp, q_row0, qh_rank * MG_HD), (&kp, kv_row0, kv_rows), (&vp, kv_row0, kv_rows), (&gp, q_row0, qh_rank * MG_HD)],
                            0, MG_H, st,
                        )?
                    },
                    o_proj: st_main.load_fq4_dev(dev_id, &format!("{}.self_attn.o_proj", p), 0, MG_H, o_col0, qh_rank * MG_HD, st)?,
                    mlp_gu: {
                        let mg = format!("{}.mlp.gate_proj", p);
                        let mu = format!("{}.mlp.up_proj", p);
                        st_main.load_fq4_concat_dev(
                            dev_id,
                            &[(&mg, mlp_row0, inter_rank), (&mu, mlp_row0, inter_rank)],
                            0, MG_H, st,
                        )?
                    },
                    mlp_down: st_main.load_fq4_dev(dev_id, &format!("{}.mlp.down_proj", p), 0, MG_H, mlp_row0, inter_rank, st)?,
                    k_cache: DevBuf { ptr: std::ptr::null_mut(), bytes: 0, dev_id },
                    v_cache: DevBuf { ptr: std::ptr::null_mut(), bytes: 0, dev_id },
                    kv_cap,
                });
            }

            let dflash = if let Some(sdf) = st_df {
                let fc = sdf.load_fq4_dev(dev_id, "fc", 0, MG_H, 0, 5 * MG_H, st)?;
                let hidden_norm = sdf.load_bf16_as_f16_dev(dev_id, "hidden_norm.weight", false, st)?;
                let final_norm_df = sdf.load_bf16_as_f16_dev(dev_id, "norm.weight", false, st)?;
                let df_q_row0 = rank * df_qh_rank * MG_HD;
                let df_kv_row0 = rank * df_kvh_rank * MG_HD;
                let df_mlp_row0 = rank * df_inter_rank;
                let mut df_layers = Vec::with_capacity(DF_LAYERS);
                for dl in 0..DF_LAYERS {
                    let p = format!("layers.{}", dl);
                    let df_kv_bytes = MG_SWA_RING_CAP * df_kvh_rank * MG_HD * 2;
                    df_layers.push(DfLayerDev {
                        in_ln: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.input_layernorm.weight", p), false, st)?,
                        post_ln: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.post_attention_layernorm.weight", p), false, st)?,
                        q_norm: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.self_attn.q_norm.weight", p), false, st)?,
                        k_norm: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.self_attn.k_norm.weight", p), false, st)?,
                        ac_base: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.attention_conv.base_kernel", p), false, st)?,
                        ac_proj: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.attention_conv.kernel_projection.weight", p), false, st)?,
                        mc_base: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.mlp_conv.base_kernel", p), false, st)?,
                        mc_proj: sdf.load_bf16_as_f16_dev(dev_id, &format!("{}.mlp_conv.kernel_projection.weight", p), false, st)?,
                        q_proj: sdf.load_fq4_dev(dev_id, &format!("{}.self_attn.q_proj", p), df_q_row0, df_qh_rank * MG_HD, 0, MG_H, st)?,
                        k_proj: sdf.load_fq4_dev(dev_id, &format!("{}.self_attn.k_proj", p), df_kv_row0, df_kvh_rank * MG_HD, 0, MG_H, st)?,
                        v_proj: sdf.load_fq4_dev(dev_id, &format!("{}.self_attn.v_proj", p), df_kv_row0, df_kvh_rank * MG_HD, 0, MG_H, st)?,
                        o_proj: sdf.load_fq4_dev(dev_id, &format!("{}.self_attn.o_proj", p), 0, MG_H, df_q_row0, df_qh_rank * MG_HD, st)?,
                        mlp_gu: {
                            let mg = format!("{}.mlp.gate_proj", p);
                            let mu = format!("{}.mlp.up_proj", p);
                            sdf.load_fq4_concat_dev(
                                dev_id,
                                &[(&mg, df_mlp_row0, df_inter_rank), (&mu, df_mlp_row0, df_inter_rank)],
                                0, MG_H, st,
                            )?
                        },
                        mlp_down: sdf.load_fq4_dev(dev_id, &format!("{}.mlp.down_proj", p), 0, MG_H, df_mlp_row0, df_inter_rank, st)?,
                        k_ring: DevBuf::alloc(dev_id, df_kv_bytes)?,
                        v_ring: DevBuf::alloc(dev_id, df_kv_bytes)?,
                    });
                }
                let (sel_hidden_proj, sel_pred_bf16, sel_succ_bf16) = if rank == 0 {
                    let hp = sdf.load_bf16_as_f16_dev(dev_id, "candidate_selector.hidden_projection.weight", false, st)?;
                    let (_, pred) = sdf.read_u16_vec("candidate_selector.predecessor_codebook")?;
                    let (_, succ) = sdf.read_u16_vec("candidate_selector.successor_codebook")?;
                    (Some(hp), Some(pred), Some(succ))
                } else {
                    (None, None, None)
                };
                Some(DfModelDev {
                    fc,
                    hidden_norm,
                    final_norm: final_norm_df,
                    layers: df_layers,
                    sel_hidden_proj,
                    sel_pred_bf16,
                    sel_succ_bf16,
                })
            } else {
                None
            };

            let sc = RankScratch::new(dev_id, tp, qh_rank, kvh_rank, inter_rank, vocab_rank, df_qh_rank, df_kvh_rank, dflash.is_some(), low_vram, st)?;

            // Query free VRAM after weights+scratch and agree on max_slots across all TP ranks
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            unsafe {
                ck(v100_sm70_mg_mem_info(dev_id, &mut free_b, &mut total_b), "mg_mem_info")?;
            }
            {
                let mut mem = bus.rank_mem_info.lock().unwrap_or_else(|e| e.into_inner());
                mem[rank] = (free_b, total_b);
            }
            bus.sync.step_barrier()?;
            let (min_free, min_total) = {
                let mem = bus.rank_mem_info.lock().unwrap_or_else(|e| e.into_inner());
                let mut mf = usize::MAX;
                let mut mt = usize::MAX;
                for r in 0..tp {
                    mf = mf.min(mem[r].0);
                    mt = mt.min(mem[r].1);
                }
                (mf, mt)
            };
            let swa_n = layers.iter().filter(|l| !l.is_global).count();
            let glb_n = layers.iter().filter(|l| l.is_global).count();
            let per_slot_kv = (swa_n * MG_SWA_RING_CAP + glb_n * max_seq) * 2 * kvh_rank * MG_HD * 2;
            let slot_cap = if low_vram { 16 } else { MAX_BATCH };
            let reserve = if min_total >= 24 * 1024 * 1024 * 1024 {
                2_800 * 1024 * 1024usize
            } else if low_vram {
                420 * 1024 * 1024usize
            } else {
                1_300 * 1024 * 1024usize
            };
            let max_fit = if per_slot_kv > 0 {
                (min_free.saturating_sub(reserve) / per_slot_kv).clamp(1, slot_cap)
            } else {
                1
            };
            let max_slots = match muse_max_slots_from_env() {
                Some(req) => req.clamp(1, max_fit),
                None => max_fit,
            };
            for lyr in &mut layers {
                let kv_bytes = max_slots * lyr.kv_cap * kvh_rank * MG_HD * 2;
                lyr.k_cache = DevBuf::alloc(dev_id, kv_bytes)?;
                lyr.v_cache = DevBuf::alloc(dev_id, kv_bytes)?;
            }

            Ok(Self {
                rank,
                tp,
                dev_id,
                qh_rank,
                kvh_rank,
                inter_rank,
                vocab_rank,
                vocab_start,
                df_qh_rank,
                df_kvh_rank,
                df_inter_rank,
                max_seq,
                max_slots,
                graph_m1: None,
                graph_m16: None,
                embed,
                layers,
                final_norm,
                lm_head,
                dflash,
                sc,
                ll8b_seq: 1,
                p2p_bar_seq: 1,
                peer_branch_ptrs: [0usize; 4],
                peer_dfo_ptrs: [0usize; 4],
                stream,
            })
        }

        fn prepare_embed_norm(&self, tok_ids: &[i32], st: *mut c_void) -> Result<(), String> {
            match &self.embed {
                EmbedStore::Gpu(_) => unsafe {
                    ck(v100_sm70_memcpy_h2d(self.sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, tok_ids.len() * 4, st), "emb_ids_h2d")
                },
                EmbedStore::Host(he) => {
                    let rows = deq_host_fq4_embed_rows(&he.qw, &he.wmeta, he.n, he.k, tok_ids, MG_RMS_EPS, true);
                    unsafe {
                        ck(v100_sm70_memcpy_h2d(self.sc.d_emb_norm.ptr, rows.as_ptr() as *const c_void, rows.len() * 2, st), "host_emb_norm_h2d")?;
                        ck(v100_sm70_stream_sync(st), "host_emb_norm_sync")
                    }
                }
            }
        }

        fn prepare_embed_raw(&self, tok_ids: &[i32], st: *mut c_void) -> Result<(), String> {
            match &self.embed {
                EmbedStore::Gpu(emb) => unsafe {
                    ck(v100_sm70_memcpy_h2d(self.sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, tok_ids.len() * 4, st), "df_ids")?;
                    ck(v100_sm70_mg_fq4_embed_lookup_f16(
                        self.sc.d_tok_ids.as_i32(), emb.qw.as_u32(), emb.wmeta.ptr,
                        self.sc.d_emb_raw.ptr, std::ptr::null_mut(),
                        tok_ids.len() as i32, MG_VOCAB as i32, MG_H as i32, MG_RMS_EPS, st,
                    ), "df_raw_emb")
                },
                EmbedStore::Host(he) => {
                    let rows = deq_host_fq4_embed_rows(&he.qw, &he.wmeta, he.n, he.k, tok_ids, MG_RMS_EPS, false);
                    unsafe {
                        ck(v100_sm70_memcpy_h2d(self.sc.d_emb_raw.ptr, rows.as_ptr() as *const c_void, rows.len() * 2, st), "host_emb_raw_h2d")?;
                        ck(v100_sm70_stream_sync(st), "host_emb_raw_sync")
                    }
                }
            }
        }

        fn est_prefix_rank_bytes(&self, prefix_len: usize, include_df: bool) -> usize {
            let swa_n = self.layers.iter().filter(|l| !l.is_global).count();
            let glb_n = self.layers.iter().filter(|l| l.is_global).count();
            let swa_b = swa_n * 2 * MG_SWA_RING_CAP * self.kvh_rank * MG_HD * 2;
            let glb_b = glb_n * 2 * prefix_len * self.kvh_rank * MG_HD * 2;
            let df_b = if include_df && self.dflash.is_some() {
                DF_LAYERS * 2 * MG_SWA_RING_CAP * self.df_kvh_rank * MG_HD * 2
            } else {
                0
            };
            swa_b + glb_b + df_b
        }

        fn capture_prefix_blob(&self, slot: usize, prefix_len: usize, include_df: bool) -> Result<Vec<u8>, String> {
            let st = self.stream.raw;
            let total = self.est_prefix_rank_bytes(prefix_len, include_df);
            let mut out = vec![0u8; total];
            let mut off = 0usize;
            let mut guard = StreamSyncOnDrop::new(self.dev_id, st);
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "pf_cap_dev")?;
                for lyr in &self.layers {
                    let slot_off = slot * lyr.kv_cap * self.kvh_rank * MG_HD * 2;
                    let b = if lyr.is_global {
                        prefix_len * self.kvh_rank * MG_HD * 2
                    } else {
                        MG_SWA_RING_CAP * self.kvh_rank * MG_HD * 2
                    };
                    let kptr = (lyr.k_cache.ptr as *const u8).add(slot_off) as *const c_void;
                    let vptr = (lyr.v_cache.ptr as *const u8).add(slot_off) as *const c_void;
                    ck(v100_sm70_memcpy_d2h(out[off..].as_mut_ptr() as *mut c_void, kptr, b, st), "pf_cap_k")?;
                    off += b;
                    ck(v100_sm70_memcpy_d2h(out[off..].as_mut_ptr() as *mut c_void, vptr, b, st), "pf_cap_v")?;
                    off += b;
                }
                if include_df {
                    if let Some(ref df) = self.dflash {
                        let b = MG_SWA_RING_CAP * self.df_kvh_rank * MG_HD * 2;
                        for dl in &df.layers {
                            ck(v100_sm70_memcpy_d2h(out[off..].as_mut_ptr() as *mut c_void, dl.k_ring.ptr, b, st), "pf_cap_dfk")?;
                            off += b;
                            ck(v100_sm70_memcpy_d2h(out[off..].as_mut_ptr() as *mut c_void, dl.v_ring.ptr, b, st), "pf_cap_dfv")?;
                            off += b;
                        }
                    }
                }
                ck(v100_sm70_stream_sync(st), "pf_cap_sync")?;
            }
            guard.disarm();
            Ok(out)
        }

        fn restore_prefix_blob(&self, slot: usize, blob: &[u8], prefix_len: usize, include_df: bool) -> Result<(), String> {
            let st = self.stream.raw;
            let expect = self.est_prefix_rank_bytes(prefix_len, include_df);
            if blob.len() < expect {
                return Err(format!("prefix blob size mismatch: {} < {}", blob.len(), expect));
            }
            let mut off = 0usize;
            let mut guard = StreamSyncOnDrop::new(self.dev_id, st);
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "pf_res_dev")?;
                for lyr in &self.layers {
                    let slot_off = slot * lyr.kv_cap * self.kvh_rank * MG_HD * 2;
                    let b = if lyr.is_global {
                        prefix_len * self.kvh_rank * MG_HD * 2
                    } else {
                        MG_SWA_RING_CAP * self.kvh_rank * MG_HD * 2
                    };
                    let kptr = (lyr.k_cache.ptr as *mut u8).add(slot_off) as *mut c_void;
                    let vptr = (lyr.v_cache.ptr as *mut u8).add(slot_off) as *mut c_void;
                    ck(v100_sm70_memcpy_h2d(kptr, blob[off..].as_ptr() as *const c_void, b, st), "pf_res_k")?;
                    off += b;
                    ck(v100_sm70_memcpy_h2d(vptr, blob[off..].as_ptr() as *const c_void, b, st), "pf_res_v")?;
                    off += b;
                }
                if include_df {
                    if let Some(ref df) = self.dflash {
                        let b = MG_SWA_RING_CAP * self.df_kvh_rank * MG_HD * 2;
                        for dl in &df.layers {
                            ck(v100_sm70_memcpy_h2d(dl.k_ring.ptr, blob[off..].as_ptr() as *const c_void, b, st), "pf_res_dfk")?;
                            off += b;
                            ck(v100_sm70_memcpy_h2d(dl.v_ring.ptr, blob[off..].as_ptr() as *const c_void, b, st), "pf_res_dfv")?;
                            off += b;
                        }
                    }
                }
                ck(v100_sm70_stream_sync(st), "pf_res_sync")?;
            }
            guard.disarm();
            Ok(())
        }
    }

    struct PinnedBuf {
        ptr: *mut c_void,
        _bytes: usize,
    }
    unsafe impl Send for PinnedBuf {}
    unsafe impl Sync for PinnedBuf {}
    impl PinnedBuf {
        fn alloc(bytes: usize) -> Option<Self> {
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { v100_sm70_mg_host_alloc_pinned(&mut p, bytes) };
            if rc == 0 && !p.is_null() {
                Some(Self { ptr: p, _bytes: bytes })
            } else {
                None
            }
        }
    }
    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { let _ = v100_sm70_mg_host_free_pinned(self.ptr); }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct PinnedArHost {
        stages: Vec<PinnedBuf>,
        sum_buf: PinnedBuf,
        cap_bytes: usize,
    }
    impl PinnedArHost {
        fn try_new(tp: usize, cap_bytes: usize) -> Option<Self> {
            if tp <= 1 { return None; }
            let mut stages = Vec::with_capacity(tp);
            for _ in 0..tp {
                stages.push(PinnedBuf::alloc(cap_bytes)?);
            }
            let sum_buf = PinnedBuf::alloc(cap_bytes)?;
            let _ = f16_to_f32_lut();
            Some(Self { stages, sum_buf, cap_bytes })
        }
    }

    #[derive(Clone)]
    struct DecodeItemSpec {
        slot: usize,
        tok_id: i32,
        pos: usize,
        greedy: bool,
        sampling: SamplingParams,
        min_p: f32,
    }

    #[derive(Clone)]
    enum BatchStep {
        Shutdown,
        RestorePrefix {
            slot: usize,
            entry: Arc<MusePrefixEntry>,
            include_df: bool,
        },
        PrefillChunk {
            slot: usize,
            tok_ids: Vec<i32>,
            vis_rows: Vec<i32>,
            vis_embeds: Option<(Arc<Vec<u16>>, usize)>,
            pos_start: usize,
            capture_taps: bool,
            save_prefix_len: Option<usize>,
            save_prefix_df: bool,
            sample_after: Option<(SamplingParams, f32)>,
        },
        SingleDflash {
            cur_tok: i32,
            cur_pos: usize,
            greedy: bool,
            sampling: SamplingParams,
            min_p: f32,
        },
        SingleM1Graph {
            cur_tok: i32,
            cur_pos: usize,
        },
        BatchedDecode {
            items: Vec<DecodeItemSpec>,
        },
    }

    struct SharedPeerBus {
        tp: usize,
        sync: CancellableSyncBus,
        devs: Vec<i32>,
        p2p_all_ok: bool,
        graph_enabled: bool,
        pinned_ar: Option<PinnedArHost>,
        ptrs: Mutex<[[usize; 4]; 2]>,
        rank_mem_info: Mutex<[(usize, usize); 4]>,
        cands: Mutex<Vec<Vec<(i32, f32)>>>,
        df_top16: Mutex<Vec<Vec<Vec<(i32, f32)>>>>, // [rank][row] -> cands
        row_sum_exp: Mutex<Vec<Vec<f32>>>, // [rank][row] -> GPU FP64 exp-sum
        full_shards: Mutex<Vec<Vec<f32>>>,
        batch_full_need: Mutex<Vec<usize>>,
        next_token: Mutex<i32>,
        draft_tokens: Mutex<Vec<i32>>,
        batch_next_tokens: Mutex<Vec<i32>>,
        df_verify_res: Mutex<(usize, i32)>,
        batch_step: Mutex<Option<BatchStep>>,
        ll8b_inboxes: Mutex<[u64; 4]>,
        p2p_bar_ptrs: Mutex<[u64; 4]>,
        p2p_branch_ptrs: Mutex<[usize; 4]>,
        p2p_dfo_ptrs: Mutex<[usize; 4]>,
        graph_ok_mask: Mutex<u32>,
        quiesced: (Mutex<(usize, bool)>, Condvar),
        prefix_cache: Mutex<MusePrefixCache>,
        prefix_save_blobs: Mutex<Vec<Vec<u8>>>,
        total_draft_proposed: AtomicU64,
        total_draft_accepted: AtomicU64,
        total_draft_steps: AtomicU64,
        active_slots: AtomicUsize,
        queued_requests: AtomicUsize,
        total_requests: AtomicU64,
    }

    impl SharedPeerBus {
        fn new(devs: Vec<i32>, p2p_all_ok: bool, graph_enabled: bool) -> Self {
            let tp = devs.len();
            let pinned_ar = if tp > 1 && !p2p_all_ok {
                PinnedArHost::try_new(tp, MAX_PREFILL_CHUNK * MG_H * 2)
            } else {
                None
            };
            Self {
                tp,
                sync: CancellableSyncBus::new(tp),
                devs,
                p2p_all_ok,
                graph_enabled,
                pinned_ar,
                ptrs: Mutex::new([[0usize; 4]; 2]),
                rank_mem_info: Mutex::new([(0, 0); 4]),
                cands: Mutex::new(vec![Vec::new(); tp]),
                df_top16: Mutex::new(vec![Vec::new(); tp]),
                row_sum_exp: Mutex::new(vec![Vec::new(); tp]),
                full_shards: Mutex::new(vec![Vec::new(); tp]),
                batch_full_need: Mutex::new(Vec::new()),
                next_token: Mutex::new(MG_EOS_ID),
                draft_tokens: Mutex::new(Vec::new()),
                batch_next_tokens: Mutex::new(Vec::new()),
                df_verify_res: Mutex::new((0, MG_EOS_ID)),
                batch_step: Mutex::new(None),
                ll8b_inboxes: Mutex::new([0u64; 4]),
                p2p_bar_ptrs: Mutex::new([0u64; 4]),
                p2p_branch_ptrs: Mutex::new([0usize; 4]),
                p2p_dfo_ptrs: Mutex::new([0usize; 4]),
                graph_ok_mask: Mutex::new(0u32),
                quiesced: (Mutex::new((0, false)), Condvar::new()),
                prefix_cache: Mutex::new(MusePrefixCache::new(muse_prefix_cache_bytes_from_env())),
                prefix_save_blobs: Mutex::new(vec![Vec::new(); tp]),
                total_draft_proposed: AtomicU64::new(0),
                total_draft_accepted: AtomicU64::new(0),
                total_draft_steps: AtomicU64::new(0),
                active_slots: AtomicUsize::new(0),
                queued_requests: AtomicUsize::new(0),
                total_requests: AtomicU64::new(0),
            }
        }

        fn abort_quiesce(&self) {
            let (lk, cv) = &self.quiesced;
            let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
            g.1 = true;
            cv.notify_all();
        }

        fn mark_and_wait_quiesced(&self) {
            let (lk, cv) = &self.quiesced;
            let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
            g.0 += 1;
            if g.0 >= self.tp || g.1 {
                cv.notify_all();
            } else {
                while g.0 < self.tp && !g.1 {
                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }
        }

        fn sync_allreduce_f16(
            &self, rank: usize, slot: usize, my_buf: *mut c_void, peer_tmp: *mut c_void, n_elems: usize, st: *mut c_void,
        ) -> Result<(), String> {
            if self.tp == 1 {
                return Ok(());
            }
            let bytes = n_elems * 2;
            if !self.p2p_all_ok {
                if let Some(ref pa) = self.pinned_ar {
                    if bytes <= pa.cap_bytes {
                        let stage_ptr = pa.stages[rank].ptr;
                        let r1 = unsafe {
                            ck(v100_sm70_memcpy_d2h(stage_ptr, my_buf, bytes, st), "ar_pin_d2h")
                                .and_then(|_| ck(v100_sm70_stream_sync(st), "ar_pin_d2h_sync"))
                        };
                        if let Err(e) = r1 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                        self.sync.step_barrier()?;
                        let chunk = (n_elems + self.tp - 1) / self.tp;
                        let c0 = (rank * chunk).min(n_elems);
                        let c1 = ((rank + 1) * chunk).min(n_elems);
                        if c0 < c1 {
                            unsafe {
                                let mut srcs: Vec<&[u16]> = Vec::with_capacity(self.tp);
                                for r in 0..self.tp {
                                    srcs.push(std::slice::from_raw_parts(pa.stages[r].ptr as *const u16, n_elems));
                                }
                                let dst_chunk = std::slice::from_raw_parts_mut((pa.sum_buf.ptr as *mut u16).add(c0), c1 - c0);
                                sum_f16_slices_into_chunk(&srcs, dst_chunk, c0);
                            }
                        }
                        self.sync.step_barrier()?;
                        let r2 = unsafe { ck(v100_sm70_memcpy_h2d(my_buf, pa.sum_buf.ptr, bytes, st), "ar_pin_h2d") };
                        if let Err(e) = r2 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                        return Ok(());
                    }
                }
            }
            if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_pre_sync") } {
                self.sync.fail_engine(format!("rank {} {}", rank, e));
                return Err(e);
            }
            { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot][rank] = my_buf as usize; }
            self.sync.step_barrier()?;
            if self.p2p_all_ok && self.tp == 4 {
                let snap = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot] };
                let r1 = unsafe {
                    ck(v100_sm70_ml5_p2p_allreduce4_f16(
                        snap[0] as *const c_void, snap[1] as *const c_void,
                        snap[2] as *const c_void, snap[3] as *const c_void,
                        peer_tmp, n_elems as i64, st,
                    ), "p2p_ar4")
                };
                if let Err(e) = r1 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "p2p_ar4_sync") } {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                self.sync.step_barrier()?;
                let r2 = unsafe { ck(v100_sm70_ml5_memcpy_d2d(my_buf, peer_tmp, bytes, st), "p2p_ar4_d2d") };
                if let Err(e) = r2 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                return Ok(());
            }
            if self.p2p_all_ok && self.tp == 2 {
                let snap = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot] };
                let peer = 1 - rank;
                let r1 = unsafe {
                    ck(v100_sm70_ds41_add_f16(
                        my_buf, snap[peer] as *const c_void, peer_tmp, n_elems as i64, st,
                    ), "p2p_ar2")
                };
                if let Err(e) = r1 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "p2p_ar2_sync") } {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                self.sync.step_barrier()?;
                let r2 = unsafe { ck(v100_sm70_ml5_memcpy_d2d(my_buf, peer_tmp, bytes, st), "p2p_ar2_d2d") };
                if let Err(e) = r2 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                return Ok(());
            }
            if rank == 0 {
                let snap = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot] };
                for peer in 1..self.tp {
                    let r1 = unsafe { ck(v100_sm70_ds41_memcpy_peer_async(peer_tmp, self.devs[0], snap[peer] as *const c_void, self.devs[peer], bytes, st), "ar_gather") };
                    if let Err(e) = r1 { self.sync.fail_engine(format!("rank 0 {}", e)); return Err(e); }
                    let r2 = unsafe { ck(v100_sm70_ds41_add_f16(my_buf, peer_tmp, my_buf, n_elems as i64, st), "ar_add") };
                    if let Err(e) = r2 { self.sync.fail_engine(format!("rank 0 {}", e)); return Err(e); }
                }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_r0_sync") } {
                    self.sync.fail_engine(format!("rank 0 {}", e)); return Err(e);
                }
            }
            self.sync.step_barrier()?;
            if rank != 0 {
                let r0_ptr = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot][0] } as *const c_void;
                let r1 = unsafe { ck(v100_sm70_ds41_memcpy_peer_async(my_buf, self.devs[rank], r0_ptr, self.devs[0], bytes, st), "ar_bcast") };
                if let Err(e) = r1 { self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e); }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_bcast_sync") } {
                    self.sync.fail_engine(format!("rank {} {}", rank, e)); return Err(e);
                }
            }
            self.sync.step_barrier()?;
            Ok(())
        }
    }

    enum ArMode<'a> {
        HostSync,
        Ll8b { seq_off: &'a mut u32, d_base_seq: *const u32, h2_stride: i32 },
        P2pGpu { seq_off: &'a mut u32, d_base_seq: *const u32, peer_bufs: [usize; 4] },
    }

    fn do_allreduce_f16(
        bus: &SharedPeerBus, sc: &RankScratch, rank: usize, slot: usize,
        buf: *mut c_void, n_elems: usize, st: *mut c_void, ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        if bus.tp == 1 {
            return Ok(());
        }
        match ar {
            ArMode::HostSync => bus.sync_allreduce_f16(rank, slot, buf, sc.peer_tmp.ptr, n_elems, st),
            ArMode::Ll8b { seq_off, d_base_seq, h2_stride } => {
                if (n_elems / 2) > (*h2_stride as usize) || (n_elems & 7) != 0 {
                    return Err(format!("LL8B AllReduce 크기 초과: n_elems={} h2_stride={}", n_elems, *h2_stride));
                }
                let off = **seq_off;
                **seq_off = off.checked_add(1).ok_or_else(|| "LL8B seq_off overflow".to_string())?;
                unsafe {
                    ck(v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_v2_dynseq_f16(
                        buf,
                        sc.d_ll8b_inbox.ptr as *mut u64,
                        sc.d_ll8b_peer_ptrs.ptr as *const *mut u64,
                        sc.d_ll8b_timeouts.ptr as *mut u32,
                        *d_base_seq,
                        off,
                        n_elems as i32,
                        *h2_stride,
                        rank as i32,
                        bus.tp as i32,
                        st,
                    ), "mg_ll8b_ar")
                }
            }
            ArMode::P2pGpu { seq_off, d_base_seq, peer_bufs } => {
                let off1 = **seq_off;
                let off2 = off1.checked_add(1).ok_or_else(|| "P2P bar seq_off overflow".to_string())?;
                **seq_off = off2.checked_add(1).ok_or_else(|| "P2P bar seq_off overflow".to_string())?;
                let bytes = n_elems * 2;
                unsafe {
                    // 1) All peers finish writing their local buf
                    ck(v100_sm70_mg_p2p_sys_barrier(
                        sc.d_p2p_bar.ptr as *mut u32,
                        sc.d_p2p_bar_ptrs.ptr as *const *mut u32,
                        sc.d_ll8b_timeouts.ptr as *mut u32,
                        *d_base_seq, off1, rank as i32, bus.tp as i32, st,
                    ), "p2p_bar1")?;
                    // 2) 1-pass NVLink direct sum into local peer_tmp
                    if bus.tp == 4 {
                        ck(v100_sm70_ml5_p2p_allreduce4_f16(
                            peer_bufs[0] as *const c_void, peer_bufs[1] as *const c_void,
                            peer_bufs[2] as *const c_void, peer_bufs[3] as *const c_void,
                            sc.peer_tmp.ptr, n_elems as i64, st,
                        ), "p2p_gpu_ar4")?;
                    } else if bus.tp == 2 {
                        let peer = 1 - rank;
                        ck(v100_sm70_ds41_add_f16(
                            peer_bufs[rank] as *const c_void, peer_bufs[peer] as *const c_void,
                            sc.peer_tmp.ptr, n_elems as i64, st,
                        ), "p2p_gpu_ar2")?;
                    } else {
                        return Err(format!("P2pGpu unsupported tp={}", bus.tp));
                    }
                    // 3) All peers finish reading our local buf before overwrite
                    ck(v100_sm70_mg_p2p_sys_barrier(
                        sc.d_p2p_bar.ptr as *mut u32,
                        sc.d_p2p_bar_ptrs.ptr as *const *mut u32,
                        sc.d_ll8b_timeouts.ptr as *mut u32,
                        *d_base_seq, off2, rank as i32, bus.tp as i32, st,
                    ), "p2p_bar2")?;
                    // 4) Local HBM2 copy back to buf
                    ck(v100_sm70_ml5_memcpy_d2d(buf, sc.peer_tmp.ptr, bytes, st), "p2p_gpu_d2d")
                }
            }
        }
    }

    #[inline]
    unsafe fn fq4_lin(
        x: *const c_void, w: &Fq4Dev, y: *mut c_void, sc: &RankScratch, m: i32, st: *mut c_void, ctx: &str,
    ) -> Result<(), String> {
        ck(v100_sm70_mg_fq4_linear_f16(
            x, w.qw.as_u32(), w.wmeta.ptr, y, sc.deq_ws.ptr, sc.deq_ws.bytes, m, w.n, w.k, st,
        ), ctx)
    }

    /// 타깃 모델 52층 포워드 (`sc.d_tok_ids[0..m]` 입력, `sc.h_f32` 및 `sc.x_norm`에 최종 normed hidden 저장).
    /// `capture_taps == true`이면 레이어 [1, 13, 25, 37, 49] 출력을 `sc.d_tap[m, 5*MG_H]`에 캡처.
    fn run_target_forward(
        rm: &RankModel,
        bus: &SharedPeerBus,
        m: i32,
        pos_fallback: i32,
        d_pos_opt: Option<*const i32>,
        capture_taps: bool,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        run_target_forward_slot(rm, bus, 0, m, pos_fallback, d_pos_opt, capture_taps, None, ar)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_target_forward_slot(
        rm: &RankModel,
        bus: &SharedPeerBus,
        slot: usize,
        m: i32,
        pos_fallback: i32,
        d_pos_opt: Option<*const i32>,
        capture_taps: bool,
        vis_inject: Option<(&[i32], &[u16])>,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let d_pos = d_pos_opt.unwrap_or(std::ptr::null());
        unsafe {
            if let EmbedStore::Gpu(ref emb) = rm.embed {
                ck(v100_sm70_mg_fq4_embed_lookup_f16(
                    sc.d_tok_ids.as_i32(), emb.qw.as_u32(), emb.wmeta.ptr,
                    std::ptr::null_mut(), sc.d_emb_norm.ptr,
                    m, MG_VOCAB as i32, MG_H as i32, MG_RMS_EPS, st,
                ), "mg_embed")?;
            }
            if let Some((vis_rows, vis_f16)) = vis_inject {
                if !vis_rows.is_empty() {
                    let n_vis = vis_rows.len();
                    if vis_f16.len() < n_vis * MG_H {
                        return Err(format!("vision embed slice too short: {} < {}", vis_f16.len(), n_vis * MG_H));
                    }
                    ck(v100_sm70_memcpy_h2d(sc.d_vis_rows.ptr, vis_rows.as_ptr() as *const c_void, n_vis * 4, st), "vis_rows_h2d")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_vis_emb.ptr, vis_f16.as_ptr() as *const c_void, n_vis * MG_H * 2, st), "vis_emb_h2d")?;
                    ck(v100_sm70_vis_scatter_rows_f16(sc.d_emb_norm.ptr, sc.d_vis_emb.ptr, sc.d_vis_rows.as_i32(), n_vis as i32, MG_H as i32, st), "vis_scatter")?;
                    ck(v100_sm70_stream_sync(st), "vis_scatter_sync")?;
                }
            }
            ck(v100_sm70_dflash2_f16_to_f32(sc.d_emb_norm.ptr, sc.h_f32.as_f32_mut(), m * (MG_H as i32), st), "mg_emb_f32")?;
        }
        let n_ar = (m as usize) * MG_H;
        for (il, lyr) in rm.layers.iter().enumerate() {
            unsafe {
                if capture_taps {
                    if let Some(tslot) = mg_dflash_tap_slot(il) {
                        ck(v100_sm70_mg_f32_to_f16_tap(
                            sc.h_f32.as_f32(), sc.d_tap.ptr, m, MG_H as i32, 5, tslot as i32, st,
                        ), "tap_cap")?;
                    }
                }
                ck(v100_sm70_mg_rmsnorm_f32_to_f16(sc.h_f32.as_f32(), lyr.in_ln.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st), "in_ln")?;
                fq4_lin(sc.x_norm.ptr, &lyr.qkvg_proj, sc.qkvg_buf.ptr, sc, m, st, "qkvg_proj")?;
                let (q_ptr, k_ptr, v_ptr, g_ptr) = if m == 1 {
                    let base = sc.qkvg_buf.ptr as *mut u8;
                    let q_b = rm.qh_rank * MG_HD * 2;
                    let kv_b = rm.kvh_rank * MG_HD * 2;
                    (
                        base as *mut c_void,
                        base.add(q_b) as *const c_void,
                        base.add(q_b + kv_b) as *const c_void,
                        base.add(q_b + 2 * kv_b) as *const c_void,
                    )
                } else {
                    ck(v100_sm70_mg_split_qkvg_f16(
                        sc.qkvg_buf.ptr, sc.q_buf.ptr, sc.k_buf.ptr, sc.v_buf.ptr, sc.gate_buf.ptr,
                        m, (rm.qh_rank * MG_HD) as i32, (rm.kvh_rank * MG_HD) as i32, st,
                    ), "split_qkvg")?;
                    (sc.q_buf.ptr, sc.k_buf.ptr as *const c_void, sc.v_buf.ptr as *const c_void, sc.gate_buf.ptr as *const c_void)
                };
                let ring_cap = if lyr.is_global { 0 } else { MG_SWA_RING_CAP as i32 };
                let use_rope = if lyr.is_global { 0 } else { 1 };
                let swa_win = if lyr.is_global { 0 } else { MG_SWA_WIN as i32 };
                let slot_off = slot * lyr.kv_cap * rm.kvh_rank * MG_HD * 2;
                let k_slot = (lyr.k_cache.ptr as *mut u8).add(slot_off) as *mut c_void;
                let v_slot = (lyr.v_cache.ptr as *mut u8).add(slot_off) as *mut c_void;
                ck(v100_sm70_mg_qk_norm_rope_kv_write_gqa_f16(
                    q_ptr, k_ptr, v_ptr,
                    k_slot, v_slot,
                    d_pos, pos_fallback, m, rm.qh_rank as i32, rm.kvh_rank as i32, MG_HD as i32,
                    ring_cap, use_rope, MG_ROPE_THETA, MG_QK_SCALE, MG_RMS_EPS, st,
                ), "qk_rope_kv")?;
                ck(v100_sm70_mg_mqa_attn_gated_gqa_f16(
                    q_ptr, g_ptr,
                    k_slot as *const c_void, v_slot as *const c_void, sc.att_out.ptr,
                    d_pos, pos_fallback, m, rm.qh_rank as i32, rm.kvh_rank as i32, MG_HD as i32,
                    swa_win, ring_cap, st,
                ), "mqa_gated")?;
                fq4_lin(sc.att_out.ptr, &lyr.o_proj, sc.branch_out.ptr, sc, m, st, "o_proj")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 0, sc.branch_out.ptr, n_ar, st, ar)?;
            unsafe {
                ck(v100_sm70_mg_post_norm_add_f16_to_f32(
                    sc.branch_out.ptr, lyr.post_att_ln.ptr, sc.h_f32.as_f32_mut(), m, MG_H as i32, MG_POST_NORM_EPS, st,
                ), "post_att_ln")?;
                ck(v100_sm70_mg_rmsnorm_f32_to_f16(
                    sc.h_f32.as_f32(), lyr.pre_ffn_ln.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st,
                ), "pre_ffn_ln")?;
                fq4_lin(sc.x_norm.ptr, &lyr.mlp_gu, sc.mlp_gu_buf.ptr, sc, m, st, "mlp_gu")?;
                ck(v100_sm70_mg_fused_gu_swiglu_f16(sc.mlp_gu_buf.ptr, sc.mlp_mid.ptr, m, rm.inter_rank as i32, st), "gu_swiglu")?;
                fq4_lin(sc.mlp_mid.ptr, &lyr.mlp_down, sc.branch_out.ptr, sc, m, st, "mlp_down")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 1, sc.branch_out.ptr, n_ar, st, ar)?;
            unsafe {
                ck(v100_sm70_mg_post_norm_add_f16_to_f32(
                    sc.branch_out.ptr, lyr.post_ffn_ln.ptr, sc.h_f32.as_f32_mut(), m, MG_H as i32, MG_POST_NORM_EPS, st,
                ), "post_ffn_ln")?;
            }
        }
        unsafe {
            ck(v100_sm70_mg_rmsnorm_f32_to_f16(
                sc.h_f32.as_f32(), rm.final_norm.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st,
            ), "final_norm")?;
        }
        Ok(())
    }

    /// DFlash-2 컨텍스트 KV에 `sc.d_tap[0..n_toks]`를 `pos_start .. pos_start + n_toks`로 append.
    fn run_target_forward_batch(
        rm: &RankModel,
        bus: &SharedPeerBus,
        m: i32,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        let sc = &rm.sc;
        let st = rm.stream.raw;
        unsafe {
            if let EmbedStore::Gpu(ref emb) = rm.embed {
                ck(v100_sm70_mg_fq4_embed_lookup_f16(
                    sc.d_tok_ids.as_i32(), emb.qw.as_u32(), emb.wmeta.ptr,
                    std::ptr::null_mut(), sc.d_emb_norm.ptr,
                    m, MG_VOCAB as i32, MG_H as i32, MG_RMS_EPS, st,
                ), "mg_b_embed")?;
            }
            ck(v100_sm70_dflash2_f16_to_f32(sc.d_emb_norm.ptr, sc.h_f32.as_f32_mut(), m * (MG_H as i32), st), "mg_b_emb_f32")?;
        }
        let n_ar = (m as usize) * MG_H;
        for lyr in &rm.layers {
            unsafe {
                ck(v100_sm70_mg_rmsnorm_f32_to_f16(sc.h_f32.as_f32(), lyr.in_ln.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st), "b_in_ln")?;
                fq4_lin(sc.x_norm.ptr, &lyr.qkvg_proj, sc.qkvg_buf.ptr, sc, m, st, "b_qkvg")?;
                let (q_ptr, k_ptr, v_ptr, g_ptr) = if m == 1 {
                    let base = sc.qkvg_buf.ptr as *mut u8;
                    let q_b = rm.qh_rank * MG_HD * 2;
                    let kv_b = rm.kvh_rank * MG_HD * 2;
                    (
                        base as *mut c_void,
                        base.add(q_b) as *const c_void,
                        base.add(q_b + kv_b) as *const c_void,
                        base.add(q_b + 2 * kv_b) as *const c_void,
                    )
                } else {
                    ck(v100_sm70_mg_split_qkvg_f16(
                        sc.qkvg_buf.ptr, sc.q_buf.ptr, sc.k_buf.ptr, sc.v_buf.ptr, sc.gate_buf.ptr,
                        m, (rm.qh_rank * MG_HD) as i32, (rm.kvh_rank * MG_HD) as i32, st,
                    ), "b_split_qkvg")?;
                    (sc.q_buf.ptr, sc.k_buf.ptr as *const c_void, sc.v_buf.ptr as *const c_void, sc.gate_buf.ptr as *const c_void)
                };
                let ring_cap = if lyr.is_global { 0 } else { MG_SWA_RING_CAP as i32 };
                let use_rope = if lyr.is_global { 0 } else { 1 };
                let swa_win = if lyr.is_global { 0 } else { MG_SWA_WIN as i32 };
                ck(v100_sm70_mg_qk_norm_rope_kv_write_gqa_batch_f16(
                    q_ptr, k_ptr, v_ptr,
                    lyr.k_cache.ptr, lyr.v_cache.ptr,
                    sc.d_slot_ids.as_i32(), sc.d_pos_arr.as_i32(),
                    m, rm.qh_rank as i32, rm.kvh_rank as i32, MG_HD as i32,
                    lyr.kv_cap as i32, ring_cap, use_rope, MG_ROPE_THETA, MG_QK_SCALE, MG_RMS_EPS, st,
                ), "b_qk_rope_kv")?;
                ck(v100_sm70_mg_mqa_attn_gated_gqa_batch_f16(
                    q_ptr, g_ptr,
                    lyr.k_cache.ptr, lyr.v_cache.ptr, sc.att_out.ptr,
                    sc.d_slot_ids.as_i32(), sc.d_pos_arr.as_i32(),
                    m, rm.qh_rank as i32, rm.kvh_rank as i32, MG_HD as i32,
                    lyr.kv_cap as i32, swa_win, ring_cap, st,
                ), "b_mqa_gated")?;
                fq4_lin(sc.att_out.ptr, &lyr.o_proj, sc.branch_out.ptr, sc, m, st, "b_o_proj")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 0, sc.branch_out.ptr, n_ar, st, ar)?;
            unsafe {
                ck(v100_sm70_mg_post_norm_add_f16_to_f32(
                    sc.branch_out.ptr, lyr.post_att_ln.ptr, sc.h_f32.as_f32_mut(), m, MG_H as i32, MG_POST_NORM_EPS, st,
                ), "b_post_att_ln")?;
                ck(v100_sm70_mg_rmsnorm_f32_to_f16(
                    sc.h_f32.as_f32(), lyr.pre_ffn_ln.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st,
                ), "b_pre_ffn_ln")?;
                fq4_lin(sc.x_norm.ptr, &lyr.mlp_gu, sc.mlp_gu_buf.ptr, sc, m, st, "b_mlp_gu")?;
                ck(v100_sm70_mg_fused_gu_swiglu_f16(sc.mlp_gu_buf.ptr, sc.mlp_mid.ptr, m, rm.inter_rank as i32, st), "b_gu_swiglu")?;
                fq4_lin(sc.mlp_mid.ptr, &lyr.mlp_down, sc.branch_out.ptr, sc, m, st, "b_mlp_down")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 1, sc.branch_out.ptr, n_ar, st, ar)?;
            unsafe {
                ck(v100_sm70_mg_post_norm_add_f16_to_f32(
                    sc.branch_out.ptr, lyr.post_ffn_ln.ptr, sc.h_f32.as_f32_mut(), m, MG_H as i32, MG_POST_NORM_EPS, st,
                ), "b_post_ffn_ln")?;
            }
        }
        unsafe {
            ck(v100_sm70_mg_rmsnorm_f32_to_f16(
                sc.h_f32.as_f32(), rm.final_norm.ptr, sc.x_norm.ptr, m, MG_H as i32, MG_RMS_EPS, st,
            ), "b_final_norm")?;
        }
        Ok(())
    }

    fn check_p2p_timeouts_and_sync(rm: &RankModel, bus: &SharedPeerBus) -> Result<(), String> {
        let st = rm.stream.raw;
        let mut ll8b_to = 0u32;
        unsafe {
            if bus.tp > 1 && bus.p2p_all_ok {
                ck(v100_sm70_memcpy_d2h(&mut ll8b_to as *mut u32 as *mut c_void, rm.sc.d_ll8b_timeouts.ptr, 4, st), "p2p_to_d2h")?;
            }
            ck(v100_sm70_stream_sync(st), "p2p_to_sync")?;
        }
        if ll8b_to != 0 {
            let msg = format!("rank {} P2P/LL8B barrier timeout (timeouts={})", rm.rank, ll8b_to);
            bus.sync.fail_engine(msg.clone());
            return Err(msg);
        }
        Ok(())
    }

    fn run_dflash_append_ctx(rm: &RankModel, n_toks: usize, pos_start: usize) -> Result<(), String> {
        let df = match rm.dflash.as_ref() {
            Some(d) => d,
            None => return Ok(()),
        };
        if n_toks == 0 { return Ok(()); }
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let mut off = 0usize;
        while off < n_toks {
            let sub = (n_toks - off).min(16);
            let m = sub as i32;
            unsafe {
                let tap_p = (sc.d_tap.ptr as *const u8).add(off * 5 * MG_H * 2) as *const c_void;
                fq4_lin(tap_p, &df.fc, sc.df_ctx_f16.ptr, sc, m, st, "df_fc")?;
                ck(v100_sm70_dflash2_f16_to_f32(sc.df_ctx_f16.ptr, sc.df_ctx_f32.as_f32_mut(), m * (MG_H as i32), st), "df_ctx_f32")?;
                ck(v100_sm70_dflash2_rmsnorm_f32_to_f16(
                    sc.df_ctx_f32.as_f32(), df.hidden_norm.ptr, sc.df_ctx_hn.ptr, m, MG_H as i32, MG_RMS_EPS, st,
                ), "df_ctx_hn")?;
                for lyr in &df.layers {
                    fq4_lin(sc.df_ctx_hn.ptr, &lyr.k_proj, sc.df_ctx_k.ptr, sc, m, st, "df_ctx_k")?;
                    fq4_lin(sc.df_ctx_hn.ptr, &lyr.v_proj, sc.df_ctx_v.ptr, sc, m, st, "df_ctx_v")?;
                    ck(v100_sm70_mg_dflash_ctx_kv_write_f16(
                        sc.df_ctx_k.ptr, sc.df_ctx_v.ptr, lyr.k_norm.ptr,
                        lyr.k_ring.ptr, lyr.v_ring.ptr,
                        (pos_start + off) as i32, m, rm.df_kvh_rank as i32, MG_HD as i32, MG_SWA_RING_CAP as i32,
                        MG_ROPE_THETA, MG_RMS_EPS, st,
                    ), "df_ctx_kv_w")?;
                }
            }
            off += sub;
        }
        Ok(())
    }

    /// DFlash-2 15개 드래프트 토큰 제안 (TP1/TP2/TP4 병렬 5층 + 분산 LM Head Top16 + Rank0 CandidateSelector).
    fn run_dflash_propose(
        rm: &mut RankModel, bus: &SharedPeerBus, cur_tok: i32, cur_pos: usize,
    ) -> Result<Vec<i32>, String> {
        let use_p2p_gpu = bus.tp > 1 && bus.p2p_all_ok;
        let mut df_bar_off: u32 = 0;
        if use_p2p_gpu {
            let base_seq = rm.p2p_bar_seq;
            rm.p2p_bar_seq = rm.p2p_bar_seq.wrapping_add(DFLASH_P2P_BAR_COUNT);
            unsafe {
                ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &base_seq as *const u32 as *const c_void, 4, rm.stream.raw), "df_p2p_seq")?;
            }
        }
        let df = rm.dflash.as_ref().ok_or_else(|| "dflash not loaded".to_string())?;
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let b = DF_BLOCK_SIZE as i32;
        let mut in_ids = [MG_MASK_ID; DF_BLOCK_SIZE];
        in_ids[0] = cur_tok;
        let c_lo = cur_pos.saturating_sub(MG_SWA_WIN - 1);
        let c_len = cur_pos - c_lo;
        rm.prepare_embed_raw(&in_ids, st)?;
        unsafe {
            ck(v100_sm70_dflash2_f16_to_f32(sc.d_emb_raw.ptr, sc.df_h_f32.as_f32_mut(), b * (MG_H as i32), st), "df_h_f32")?;
        }
        let n_ar = DF_BLOCK_SIZE * MG_H;
        let base_side1_off = 2 * MG_H * 2;
        let mut ar_host = if use_p2p_gpu {
            ArMode::P2pGpu { seq_off: &mut df_bar_off, d_base_seq: sc.d_p2p_base_seq.ptr as *const u32, peer_bufs: rm.peer_dfo_ptrs }
        } else {
            ArMode::HostSync
        };
        for lyr in &df.layers {
            unsafe {
                let ac_b0 = lyr.ac_base.ptr as *const c_void;
                ck(v100_sm70_dflash2_rmsnorm_f32_to_f16(sc.df_h_f32.as_f32(), lyr.in_ln.ptr, sc.df_x.ptr, b, MG_H as i32, MG_RMS_EPS, st), "df_inln")?;
                ck(v100_sm70_f16_linear_f32_out(sc.df_x.ptr, lyr.ac_proj.ptr, sc.df_dyn_f32.as_f32_mut(), b, DF_CONV_STRIDE as i32, MG_H as i32, st), "df_acproj")?;
                ck(v100_sm70_dflash2_dyn_conv_f32_to_f16(sc.df_x.ptr, sc.df_dyn_f32.as_f32(), ac_b0, sc.df_x2.ptr, b, MG_H as i32, DF_CONV_GS as i32, DF_CONV_STRIDE as i32, 0, st), "df_ac0")?;
                fq4_lin(sc.df_x2.ptr, &lyr.q_proj, sc.df_q.ptr, sc, b, st, "df_q")?;
                fq4_lin(sc.df_x2.ptr, &lyr.k_proj, sc.df_kn.ptr, sc, b, st, "df_k")?;
                fq4_lin(sc.df_x2.ptr, &lyr.v_proj, sc.df_vn.ptr, sc, b, st, "df_v")?;
                ck(v100_sm70_dflash2_qk_norm_rope_f16(sc.df_q.ptr, lyr.q_norm.ptr, b, rm.df_qh_rank as i32, MG_HD as i32, cur_pos as i32, MG_ROPE_THETA, MG_RMS_EPS, st), "df_qn")?;
                ck(v100_sm70_dflash2_qk_norm_rope_f16(sc.df_kn.ptr, lyr.k_norm.ptr, b, rm.df_kvh_rank as i32, MG_HD as i32, cur_pos as i32, MG_ROPE_THETA, MG_RMS_EPS, st), "df_kn")?;
                ck(v100_sm70_mg_dflash_attn_ring_f16(
                    sc.df_q.ptr, lyr.k_ring.ptr, lyr.v_ring.ptr, sc.df_kn.ptr, sc.df_vn.ptr, sc.df_ao.ptr,
                    b, c_len as i32, c_lo as i32, cur_pos as i32,
                    MG_SWA_WIN as i32, MG_SWA_RING_CAP as i32,
                    rm.df_qh_rank as i32, rm.df_kvh_rank as i32, MG_HD as i32, st,
                ), "df_attn")?;
                fq4_lin(sc.df_ao.ptr, &lyr.o_proj, sc.df_o.ptr, sc, b, st, "df_o")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 0, sc.df_o.ptr, n_ar, st, &mut ar_host)?;
            unsafe {
                let ac_b1 = (lyr.ac_base.ptr as *const u8).add(base_side1_off) as *const c_void;
                let mc_b0 = lyr.mc_base.ptr as *const c_void;
                ck(v100_sm70_mg_dflash_dyn_conv_f16_add_f32(sc.df_o.ptr, sc.df_dyn_f32.as_f32(), ac_b1, sc.df_h_f32.as_f32_mut(), b, MG_H as i32, DF_CONV_GS as i32, DF_CONV_STRIDE as i32, DF_CONV_OUT_OFF as i32, st), "df_ac1")?;
                ck(v100_sm70_dflash2_rmsnorm_f32_to_f16(sc.df_h_f32.as_f32(), lyr.post_ln.ptr, sc.df_x.ptr, b, MG_H as i32, MG_RMS_EPS, st), "df_postln")?;
                ck(v100_sm70_f16_linear_f32_out(sc.df_x.ptr, lyr.mc_proj.ptr, sc.df_dyn_f32.as_f32_mut(), b, DF_CONV_STRIDE as i32, MG_H as i32, st), "df_mcproj")?;
                ck(v100_sm70_dflash2_dyn_conv_f32_to_f16(sc.df_x.ptr, sc.df_dyn_f32.as_f32(), mc_b0, sc.df_x2.ptr, b, MG_H as i32, DF_CONV_GS as i32, DF_CONV_STRIDE as i32, 0, st), "df_mc0")?;
                fq4_lin(sc.df_x2.ptr, &lyr.mlp_gu, sc.mlp_gu_buf.ptr, sc, b, st, "df_mgu")?;
                ck(v100_sm70_mg_fused_gu_swiglu_f16(sc.mlp_gu_buf.ptr, sc.mlp_mid.ptr, b, rm.df_inter_rank as i32, st), "df_swiglu")?;
                fq4_lin(sc.mlp_mid.ptr, &lyr.mlp_down, sc.df_o.ptr, sc, b, st, "df_md")?;
            }
            do_allreduce_f16(bus, sc, rm.rank, 1, sc.df_o.ptr, n_ar, st, &mut ar_host)?;
            unsafe {
                let mc_b1 = (lyr.mc_base.ptr as *const u8).add(base_side1_off) as *const c_void;
                ck(v100_sm70_mg_dflash_dyn_conv_f16_add_f32(sc.df_o.ptr, sc.df_dyn_f32.as_f32(), mc_b1, sc.df_h_f32.as_f32_mut(), b, MG_H as i32, DF_CONV_GS as i32, DF_CONV_STRIDE as i32, DF_CONV_OUT_OFF as i32, st), "df_mc1")?;
            }
        }
        // 최종 norm -> 슬롯 1..15에 대해 타깃 lm_head (multiplier=1.0, no softcap) + top16
        let mut local_ids = vec![0i32; DF_DRAFT_K * DF_SEL_TOPK];
        let mut local_vals = vec![0.0f32; DF_DRAFT_K * DF_SEL_TOPK];
        let mut hp_host = vec![0.0f32; DF_DRAFT_K * DF_SEL_RANK];
        unsafe {
            ck(v100_sm70_dflash2_rmsnorm_f32_to_f16(sc.df_h_f32.as_f32(), df.final_norm.ptr, sc.df_x.ptr, b, MG_H as i32, MG_RMS_EPS, st), "df_fn")?;
            let out1 = (sc.df_x.ptr as *const u8).add(MG_H * 2) as *const c_void;
            ck(v100_sm70_mg_fq4_lmhead_ws_f32(
                out1, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                sc.logits_f32.as_f32_mut(), sc.deq_ws.ptr, sc.deq_ws.bytes,
                DF_DRAFT_K as i32, rm.vocab_rank as i32, MG_H as i32,
                1.0f32, 0.0f32, st,
            ), "df_lmhead")?;
            for s in 0..DF_DRAFT_K {
                let row = sc.logits_f32.as_f32().add(s * rm.vocab_rank);
                ck(v100_sm70_ml5_topk16_f32(
                    row, rm.vocab_rank as i32,
                    sc.d_top_ids.as_i32_mut().add(s * DF_SEL_TOPK),
                    sc.d_top_vals.as_f32_mut().add(s * DF_SEL_TOPK),
                    st,
                ), "df_top16")?;
            }
            if rm.rank == 0 {
                if let Some(ref shp) = df.sel_hidden_proj {
                    ck(v100_sm70_f16_linear_f32_out(
                        out1, shp.ptr, sc.df_hp_f32.as_f32_mut(), DF_DRAFT_K as i32, DF_SEL_RANK as i32, MG_H as i32, st,
                    ), "df_sel_hp")?;
                    ck(v100_sm70_memcpy_d2h(hp_host.as_mut_ptr() as *mut c_void, sc.df_hp_f32.ptr, hp_host.len() * 4, st), "df_hp_d2h")?;
                }
            }
            ck(v100_sm70_memcpy_d2h(local_ids.as_mut_ptr() as *mut c_void, sc.d_top_ids.ptr, local_ids.len() * 4, st), "df_ti_d2h")?;
            ck(v100_sm70_memcpy_d2h(local_vals.as_mut_ptr() as *mut c_void, sc.d_top_vals.ptr, local_vals.len() * 4, st), "df_tv_d2h")?;
            ck(v100_sm70_stream_sync(st), "df_propose_sync")?;
        }
        let mut per_slot = vec![Vec::with_capacity(DF_SEL_TOPK); DF_DRAFT_K];
        let voff = rm.vocab_start as i32;
        for s in 0..DF_DRAFT_K {
            for j in 0..DF_SEL_TOPK {
                per_slot[s].push((voff + local_ids[s * DF_SEL_TOPK + j], local_vals[s * DF_SEL_TOPK + j]));
            }
        }
        { bus.df_top16.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = per_slot; }
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            let all_r = bus.df_top16.lock().unwrap_or_else(|e| e.into_inner());
            let pred_cb = df.sel_pred_bf16.as_ref().unwrap();
            let succ_cb = df.sel_succ_bf16.as_ref().unwrap();
            let mut path = Vec::with_capacity(DF_DRAFT_K);
            let mut pred_id = cur_tok.clamp(0, (MG_VOCAB - 1) as i32) as usize;
            for s in 0..DF_DRAFT_K {
                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(bus.tp * DF_SEL_TOPK);
                for r in 0..bus.tp {
                    cands.extend_from_slice(&all_r[r][s]);
                }
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                cands.truncate(DF_SEL_TOPK);
                let p_row = &pred_cb[pred_id * DF_SEL_RANK..(pred_id + 1) * DF_SEL_RANK];
                let h_row = &hp_host[s * DF_SEL_RANK..(s + 1) * DF_SEL_RANK];
                let mut ph = [0.0f32; DF_SEL_RANK];
                for d in 0..DF_SEL_RANK {
                    ph[d] = bf16_to_f32(p_row[d]) * h_row[d];
                }
                let mut best_sc = f32::NEG_INFINITY;
                let mut best_id = cands[0].0;
                for &(cid, unary) in &cands {
                    if cid < 0 || (cid as usize) >= MG_VOCAB { continue; }
                    let s_row = &succ_cb[(cid as usize) * DF_SEL_RANK..(cid as usize + 1) * DF_SEL_RANK];
                    let mut dot = 0.0f32;
                    for d in 0..DF_SEL_RANK {
                        dot += ph[d] * bf16_to_f32(s_row[d]);
                    }
                    let sc_tot = unary + dot;
                    if sc_tot > best_sc {
                        best_sc = sc_tot;
                        best_id = cid;
                    }
                }
                path.push(best_id);
                pred_id = best_id.clamp(0, (MG_VOCAB - 1) as i32) as usize;
            }
            *bus.draft_tokens.lock().unwrap_or_else(|e| e.into_inner()) = path;
        }
        bus.sync.step_barrier()?;
        let out = bus.draft_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Ok(out)
    }

    fn sample_single_token(
        rm: &RankModel, bus: &SharedPeerBus, x_row_dev: *const c_void,
        sampling: &SamplingParams, min_p: f32, rng: &mut u64,
    ) -> Result<i32, String> {
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let greedy = sampling.temperature <= 1e-5;
        unsafe {
            ck(v100_sm70_mg_fq4_lmhead_f32(
                x_row_dev, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                sc.logits_f32.as_f32_mut(), 1, rm.vocab_rank as i32, MG_H as i32,
                MG_OUTPUT_MULT, MG_SOFTCAP, st,
            ), "lmhead_1")?;
        }
        if greedy {
            let mut id = 0i32;
            let mut val = f32::NEG_INFINITY;
            unsafe {
                ck(v100_sm70_ml5_argmax_f32(sc.logits_f32.as_f32(), rm.vocab_rank as i32, sc.d_arg_ids.as_i32_mut(), sc.d_arg_vals.as_f32_mut(), st), "arg1")?;
                ck(v100_sm70_memcpy_d2h(&mut id as *mut i32 as *mut c_void, sc.d_arg_ids.ptr, 4, st), "arg1_id")?;
                ck(v100_sm70_memcpy_d2h(&mut val as *mut f32 as *mut c_void, sc.d_arg_vals.ptr, 4, st), "arg1_val")?;
                ck(v100_sm70_stream_sync(st), "arg1_sync")?;
            }
            let gid = rm.vocab_start as i32 + id;
            if bus.tp == 1 {
                return Ok(gid);
            }
            { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = vec![(gid, val)]; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let c = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
                let mut best = (MG_EOS_ID, f32::NEG_INFINITY);
                for r in 0..bus.tp {
                    if let Some(&(tid, tv)) = c[r].first() {
                        if tv > best.1 { best = (tid, tv); }
                    }
                }
                *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = best.0;
            }
            bus.sync.step_barrier()?;
            return Ok(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // Sampling (top64 + GPU FP64 sum_exp exact fast path + full fallback if needed)
        let mut tids = [0i32; 64];
        let mut tvals = [0.0f32; 64];
        let want_sum_exp = sampling.top_k == 0 && min_p <= 0.0 && sampling.top_p < 1.0;
        let mut local_sum_exp = 0.0f32;
        unsafe {
            ck(v100_sm70_ml5_topk64_f32(sc.logits_f32.as_f32(), rm.vocab_rank as i32, 64, sc.d_top_ids.as_i32_mut(), sc.d_top_vals.as_f32_mut(), st), "top64")?;
            if want_sum_exp {
                ck(v100_sm70_mg_row_softmax_sum_f32(
                    sc.logits_f32.as_f32(), sc.d_top_vals.as_f32(), 64,
                    sc.d_sum_exp.as_f32_mut(), 1, rm.vocab_rank as i32,
                    1.0f32 / sampling.temperature.max(1e-5), st,
                ), "s1_sum_exp")?;
                ck(v100_sm70_memcpy_d2h(&mut local_sum_exp as *mut f32 as *mut c_void, sc.d_sum_exp.ptr, 4, st), "s1_se_d2h")?;
            }
            ck(v100_sm70_memcpy_d2h(tids.as_mut_ptr() as *mut c_void, sc.d_top_ids.ptr, 64 * 4, st), "t64_i")?;
            ck(v100_sm70_memcpy_d2h(tvals.as_mut_ptr() as *mut c_void, sc.d_top_vals.ptr, 64 * 4, st), "t64_v")?;
            ck(v100_sm70_stream_sync(st), "t64_sync")?;
        }
        let voff = rm.vocab_start as i32;
        let local: Vec<(i32, f32)> = (0..64).map(|k| (voff + tids[k], tvals[k])).collect();
        {
            bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = local;
            if want_sum_exp {
                bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = vec![local_sum_exp];
            }
        }
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            let c = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
            let top64_bounded = sampling.top_k > 0 && sampling.top_k <= 64;
            if top64_bounded && min_p <= 0.0 {
                let mut merged: Vec<(i32, f32)> = Vec::with_capacity(bus.tp * 64);
                for r in 0..bus.tp {
                    for &(id, v) in &c[r] {
                        if id >= 0 && v.is_finite() {
                            merged.push((id, v));
                        }
                    }
                }
                let probs = build_filtered_probs(&merged, sampling, 0.0);
                let tok = sample_from_prob_slice(&probs, MG_EOS_ID, rng);
                *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = tok;
            } else if want_sum_exp {
                let se_all = bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner());
                let rse: Vec<f32> = (0..bus.tp).map(|r| se_all[r].first().copied().unwrap_or(0.0)).collect();
                if let Some(probs) = try_exact_top64_probs_from_sum_exp(&c[..bus.tp], &rse, sampling) {
                    let tok = sample_from_prob_slice(&probs, MG_EOS_ID, rng);
                    *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = tok;
                } else {
                    *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = -1;
                }
            } else if min_p > 0.0 {
                if let Some(min_logit) = nemochonk_min_p_top64_covers(&c, rm.vocab_rank, sampling.temperature, min_p) {
                    let tok = sample_from_top64_with_min_p(&c, sampling, min_logit, rng);
                    *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = tok;
                } else {
                    *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = -1;
                }
            } else {
                *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = -1;
            }
        }
        bus.sync.step_barrier()?;
        let res_tok = *bus.next_token.lock().unwrap_or_else(|e| e.into_inner());
        if res_tok >= 0 {
            return Ok(res_tok);
        }
        let mut shard = vec![0.0f32; rm.vocab_rank];
        unsafe {
            ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, sc.logits_f32.ptr, rm.vocab_rank * 4, st), "full_d2h")?;
            ck(v100_sm70_stream_sync(st), "full_sync")?;
        }
        { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            let fs = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
            let mut full = Vec::with_capacity(MG_VOCAB);
            for r in 0..bus.tp { full.extend_from_slice(&fs[r]); }
            let tok = sample_from_full_logits(&full, sampling, min_p, rng);
            *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = tok;
        }
        bus.sync.step_barrier()?;
        Ok(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn argmax_batch_host_sync(
        rm: &RankModel, bus: &SharedPeerBus, m: usize,
    ) -> Result<Vec<i32>, String> {
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let mut lids = vec![0i32; m];
        let mut lvals = vec![f32::NEG_INFINITY; m];
        unsafe {
            ck(v100_sm70_mg_fq4_lmhead_ws_f32(
                sc.x_norm.ptr, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                sc.logits_f32.as_f32_mut(), sc.deq_ws.ptr, sc.deq_ws.bytes,
                m as i32, rm.vocab_rank as i32, MG_H as i32,
                MG_OUTPUT_MULT, MG_SOFTCAP, st,
            ), "lmhead_b")?;
            ck(v100_sm70_mg_argmax_batch_f32(
                sc.logits_f32.as_f32(), m as i32, rm.vocab_rank as i32,
                sc.d_arg_ids.as_i32_mut(), sc.d_arg_vals.as_f32_mut(), st,
            ), "arg_b")?;
            ck(v100_sm70_memcpy_d2h(lids.as_mut_ptr() as *mut c_void, sc.d_arg_ids.ptr, m * 4, st), "arg_bi")?;
            ck(v100_sm70_memcpy_d2h(lvals.as_mut_ptr() as *mut c_void, sc.d_arg_vals.ptr, m * 4, st), "arg_bv")?;
            ck(v100_sm70_stream_sync(st), "arg_bs")?;
        }
        if bus.tp == 1 {
            return Ok(lids);
        }
        let voff = rm.vocab_start as i32;
        let pairs: Vec<(i32, f32)> = (0..m).map(|i| (voff + lids[i], lvals[i])).collect();
        { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = pairs; }
        bus.sync.step_barrier()?;
        let mut out = vec![MG_EOS_ID; m];
        if rm.rank == 0 {
            let c = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..m {
                let mut best = (MG_EOS_ID, f32::NEG_INFINITY);
                for r in 0..bus.tp {
                    let (tid, tv) = c[r][i];
                    if tv > best.1 { best = (tid, tv); }
                }
                out[i] = best.0;
            }
            *bus.draft_tokens.lock().unwrap_or_else(|e| e.into_inner()) = out;
        }
        bus.sync.step_barrier()?;
        Ok(bus.draft_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// CUDA Graph 캡처 및 런치: 타깃 52층 + LM Head + Argmax
    /// - TP1: M=1 및 M=16 모두 단일 GPU 순수 CUDA Graph
    /// - TP2/TP4: M=1은 L2-상주 LL8B CUDA Graph, M=16은 16B GPU-side P2P 배리어 + 1-pass NVLink CUDA Graph
    /// Batched sampling for M = 1..64 active slots (supports mixed greedy T=0 and T>0 in the same batch).
    fn sample_batch_tokens(
        rm: &RankModel,
        bus: &SharedPeerBus,
        items: &[DecodeItemSpec],
        rngs: &mut [u64],
    ) -> Result<Vec<i32>, String> {
        let m = items.len();
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let all_greedy = items.iter().all(|it| it.greedy);
        unsafe {
            ck(v100_sm70_mg_fq4_lmhead_ws_f32(
                sc.x_norm.ptr, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                sc.logits_f32.as_f32_mut(), sc.deq_ws.ptr, sc.deq_ws.bytes,
                m as i32, rm.vocab_rank as i32, MG_H as i32,
                MG_OUTPUT_MULT, MG_SOFTCAP, st,
            ), "b_lmhead")?;
        }
        if all_greedy {
            let mut lids = vec![0i32; m];
            let mut lvals = vec![f32::NEG_INFINITY; m];
            let mut ll8b_to = 0u32;
            unsafe {
                ck(v100_sm70_mg_argmax_batch_f32(
                    sc.logits_f32.as_f32(), m as i32, rm.vocab_rank as i32,
                    sc.d_arg_ids.as_i32_mut(), sc.d_arg_vals.as_f32_mut(), st,
                ), "b_arg")?;
                ck(v100_sm70_memcpy_d2h(lids.as_mut_ptr() as *mut c_void, sc.d_arg_ids.ptr, m * 4, st), "b_argi")?;
                ck(v100_sm70_memcpy_d2h(lvals.as_mut_ptr() as *mut c_void, sc.d_arg_vals.ptr, m * 4, st), "b_argv")?;
                if bus.tp > 1 && bus.p2p_all_ok {
                    ck(v100_sm70_memcpy_d2h(&mut ll8b_to as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "b_to")?;
                }
                ck(v100_sm70_stream_sync(st), "b_args")?;
            }
            if ll8b_to != 0 {
                let msg = format!("rank {} P2P barrier timeout (timeouts={})", rm.rank, ll8b_to);
                bus.sync.fail_engine(msg.clone());
                return Err(msg);
            }
            if bus.tp == 1 {
                return Ok(lids);
            }
            let voff = rm.vocab_start as i32;
            let pairs: Vec<(i32, f32)> = (0..m).map(|i| (voff + lids[i], lvals[i])).collect();
            { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = pairs; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let c = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
                let mut out = vec![MG_EOS_ID; m];
                for i in 0..m {
                    let mut best = (MG_EOS_ID, f32::NEG_INFINITY);
                    for r in 0..bus.tp {
                        let (tid, tv) = c[r][i];
                        if tv > best.1 { best = (tid, tv); }
                    }
                    out[i] = best.0;
                }
                *bus.batch_next_tokens.lock().unwrap_or_else(|e| e.into_inner()) = out;
            }
            bus.sync.step_barrier()?;
            return Ok(bus.batch_next_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone());
        }

        // Mixed or non-greedy batch: run argmax + topk64 + GPU FP64 sum_exp for top_k=0 rows
        let mut lids = vec![0i32; m];
        let mut lvals = vec![f32::NEG_INFINITY; m];
        let mut tids = vec![0i32; m * 64];
        let mut tvals = vec![0.0f32; m * 64];
        let mut row_se = vec![0.0f32; m];
        let mut any_se = false;
        let mut ll8b_to = 0u32;
        unsafe {
            ck(v100_sm70_mg_argmax_batch_f32(
                sc.logits_f32.as_f32(), m as i32, rm.vocab_rank as i32,
                sc.d_arg_ids.as_i32_mut(), sc.d_arg_vals.as_f32_mut(), st,
            ), "bm_arg")?;
            for (i, it) in items.iter().enumerate() {
                if !it.greedy {
                    ck(v100_sm70_ml5_topk64_f32(
                        sc.logits_f32.as_f32().add(i * rm.vocab_rank), rm.vocab_rank as i32, 64,
                        sc.d_top_ids.as_i32_mut().add(i * 64), sc.d_top_vals.as_f32_mut().add(i * 64), st,
                    ), "bm_t64")?;
                    if it.sampling.top_k == 0 && it.min_p <= 0.0 && it.sampling.top_p < 1.0 {
                        any_se = true;
                        ck(v100_sm70_mg_row_softmax_sum_f32(
                            sc.logits_f32.as_f32().add(i * rm.vocab_rank),
                            sc.d_top_vals.as_f32().add(i * 64), 64,
                            sc.d_sum_exp.as_f32_mut().add(i), 1, rm.vocab_rank as i32,
                            1.0f32 / it.sampling.temperature.max(1e-5), st,
                        ), "bm_se")?;
                    }
                }
            }
            ck(v100_sm70_memcpy_d2h(lids.as_mut_ptr() as *mut c_void, sc.d_arg_ids.ptr, m * 4, st), "bm_ai")?;
            ck(v100_sm70_memcpy_d2h(lvals.as_mut_ptr() as *mut c_void, sc.d_arg_vals.ptr, m * 4, st), "bm_av")?;
            ck(v100_sm70_memcpy_d2h(tids.as_mut_ptr() as *mut c_void, sc.d_top_ids.ptr, m * 64 * 4, st), "bm_ti")?;
            ck(v100_sm70_memcpy_d2h(tvals.as_mut_ptr() as *mut c_void, sc.d_top_vals.ptr, m * 64 * 4, st), "bm_tv")?;
            if any_se {
                ck(v100_sm70_memcpy_d2h(row_se.as_mut_ptr() as *mut c_void, sc.d_sum_exp.ptr, m * 4, st), "bm_sed2h")?;
            }
            if bus.tp > 1 && bus.p2p_all_ok {
                ck(v100_sm70_memcpy_d2h(&mut ll8b_to as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "bm_to")?;
            }
            ck(v100_sm70_stream_sync(st), "bm_sync")?;
        }
        if ll8b_to != 0 {
            let msg = format!("rank {} P2P barrier timeout (timeouts={})", rm.rank, ll8b_to);
            bus.sync.fail_engine(msg.clone());
            return Err(msg);
        }
        let voff = rm.vocab_start as i32;
        let mut per_row: Vec<Vec<(i32, f32)>> = Vec::with_capacity(m);
        for (i, it) in items.iter().enumerate() {
            if it.greedy {
                per_row.push(vec![(voff + lids[i], lvals[i])]);
            } else {
                let base = i * 64;
                per_row.push((0..64).map(|k| (voff + tids[base + k], tvals[base + k])).collect());
            }
        }
        {
            bus.df_top16.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = per_row;
            if any_se {
                bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = row_se;
            }
        }
        bus.sync.step_barrier()?;

        if rm.rank == 0 {
            let all = bus.df_top16.lock().unwrap_or_else(|e| e.into_inner());
            let se_all = bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = vec![MG_EOS_ID; m];
            let mut need_full: Vec<usize> = Vec::new();
            for (i, it) in items.iter().enumerate() {
                if it.greedy {
                    let mut best = (MG_EOS_ID, f32::NEG_INFINITY);
                    for r in 0..bus.tp {
                        if let Some(&(tid, tv)) = all[r][i].first() {
                            if tv > best.1 { best = (tid, tv); }
                        }
                    }
                    out[i] = best.0;
                } else {
                    let row_ranks: Vec<Vec<(i32, f32)>> = (0..bus.tp).map(|r| all[r][i].clone()).collect();
                    let top64_bounded = it.sampling.top_k > 0 && it.sampling.top_k <= 64;
                    if top64_bounded && it.min_p <= 0.0 {
                        let mut merged: Vec<(i32, f32)> = Vec::with_capacity(bus.tp * 64);
                        for r in 0..bus.tp {
                            for &(id, v) in &row_ranks[r] {
                                if id >= 0 && v.is_finite() { merged.push((id, v)); }
                            }
                        }
                        let probs = build_filtered_probs(&merged, &it.sampling, 0.0);
                        out[i] = sample_from_prob_slice(&probs, MG_EOS_ID, &mut rngs[it.slot]);
                    } else if it.sampling.top_k == 0 && it.min_p <= 0.0 && it.sampling.top_p < 1.0 {
                        let rse: Vec<f32> = (0..bus.tp).map(|r| se_all[r].get(i).copied().unwrap_or(0.0)).collect();
                        if let Some(probs) = try_exact_top64_probs_from_sum_exp(&row_ranks, &rse, &it.sampling) {
                            out[i] = sample_from_prob_slice(&probs, MG_EOS_ID, &mut rngs[it.slot]);
                        } else {
                            need_full.push(i);
                        }
                    } else if it.min_p > 0.0 {
                        if let Some(min_l) = nemochonk_min_p_top64_covers(&row_ranks, rm.vocab_rank, it.sampling.temperature, it.min_p) {
                            out[i] = sample_from_top64_with_min_p(&row_ranks, &it.sampling, min_l, &mut rngs[it.slot]);
                        } else {
                            need_full.push(i);
                        }
                    } else {
                        need_full.push(i);
                    }
                }
            }
            *bus.batch_next_tokens.lock().unwrap_or_else(|e| e.into_inner()) = out;
            *bus.batch_full_need.lock().unwrap_or_else(|e| e.into_inner()) = need_full;
        }
        bus.sync.step_barrier()?;
        let need_full = bus.batch_full_need.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for row_i in need_full {
            let mut shard = vec![0.0f32; rm.vocab_rank];
            unsafe {
                let src = sc.logits_f32.as_f32().add(row_i * rm.vocab_rank) as *const c_void;
                ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, src, rm.vocab_rank * 4, st), "bm_fd2h")?;
                ck(v100_sm70_stream_sync(st), "bm_fsync")?;
            }
            { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let fs = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                let mut full = Vec::with_capacity(MG_VOCAB);
                for r in 0..bus.tp { full.extend_from_slice(&fs[r]); }
                let it = &items[row_i];
                let tok = sample_from_full_logits(&full, &it.sampling, it.min_p, &mut rngs[it.slot]);
                bus.batch_next_tokens.lock().unwrap_or_else(|e| e.into_inner())[row_i] = tok;
            }
            bus.sync.step_barrier()?;
        }
        Ok(bus.batch_next_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Lossless T > 0 DFlash-2 verification: runs target M=16 forward (zero host sync on V100 P2P),
    /// extracts top64 candidates per position, and applies exact deterministic-draft rejection sampling.
    fn verify_dflash_block_sampling(
        rm: &mut RankModel,
        bus: &SharedPeerBus,
        v_ids: &[i32],
        drafts: &[i32],
        cur_pos: usize,
        sampling: &SamplingParams,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<(usize, i32), String> {
        let m = v_ids.len();
        let sc = &rm.sc;
        let st = rm.stream.raw;
        let use_p2p = bus.tp > 1 && bus.p2p_all_ok;
        let mut p2p_off = 0u32;
        rm.prepare_embed_norm(v_ids, st)?;
        unsafe {
            if use_p2p {
                let p2p_seq = rm.p2p_bar_seq;
                rm.p2p_bar_seq = rm.p2p_bar_seq.wrapping_add(TARGET_P2P_BAR_COUNT_M16);
                ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &p2p_seq as *const u32 as *const c_void, 4, st), "dfs_seq")?;
            }
        }
        let sc = &rm.sc;
        let mut ar = if use_p2p {
            ArMode::P2pGpu { seq_off: &mut p2p_off, d_base_seq: sc.d_p2p_base_seq.ptr as *const u32, peer_bufs: rm.peer_branch_ptrs }
        } else {
            ArMode::HostSync
        };
        run_target_forward(rm, bus, m as i32, cur_pos as i32, None, true, &mut ar)?;
        let mut tids = vec![0i32; m * 64];
        let mut tvals = vec![0.0f32; m * 64];
        let want_sum_exp = sampling.top_k == 0 && min_p <= 0.0 && sampling.top_p < 1.0;
        let mut row_se = vec![0.0f32; m];
        let mut ll8b_to = 0u32;
        unsafe {
            ck(v100_sm70_mg_fq4_lmhead_ws_f32(
                sc.x_norm.ptr, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                sc.logits_f32.as_f32_mut(), sc.deq_ws.ptr, sc.deq_ws.bytes,
                m as i32, rm.vocab_rank as i32, MG_H as i32,
                MG_OUTPUT_MULT, MG_SOFTCAP, st,
            ), "dfs_lm")?;
            for i in 0..m {
                ck(v100_sm70_ml5_topk64_f32(
                    sc.logits_f32.as_f32().add(i * rm.vocab_rank), rm.vocab_rank as i32, 64,
                    sc.d_top_ids.as_i32_mut().add(i * 64), sc.d_top_vals.as_f32_mut().add(i * 64), st,
                ), "dfs_t64")?;
            }
            if want_sum_exp {
                ck(v100_sm70_mg_row_softmax_sum_f32(
                    sc.logits_f32.as_f32(), sc.d_top_vals.as_f32(), 64,
                    sc.d_sum_exp.as_f32_mut(), m as i32, rm.vocab_rank as i32,
                    1.0f32 / sampling.temperature.max(1e-5), st,
                ), "dfs_se")?;
                ck(v100_sm70_memcpy_d2h(row_se.as_mut_ptr() as *mut c_void, sc.d_sum_exp.ptr, m * 4, st), "dfs_se_d2h")?;
            }
            ck(v100_sm70_memcpy_d2h(tids.as_mut_ptr() as *mut c_void, sc.d_top_ids.ptr, m * 64 * 4, st), "dfs_ti")?;
            ck(v100_sm70_memcpy_d2h(tvals.as_mut_ptr() as *mut c_void, sc.d_top_vals.ptr, m * 64 * 4, st), "dfs_tv")?;
            if use_p2p {
                ck(v100_sm70_memcpy_d2h(&mut ll8b_to as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "dfs_to")?;
            }
            ck(v100_sm70_stream_sync(st), "dfs_sync")?;
        }
        if ll8b_to != 0 {
            let msg = format!("rank {} P2P barrier timeout in DFlash sampling (timeouts={})", rm.rank, ll8b_to);
            bus.sync.fail_engine(msg.clone());
            return Err(msg);
        }
        let voff = rm.vocab_start as i32;
        let mut per_row: Vec<Vec<(i32, f32)>> = Vec::with_capacity(m);
        for i in 0..m {
            let base = i * 64;
            per_row.push((0..64).map(|k| (voff + tids[base + k], tvals[base + k])).collect());
        }
        {
            bus.df_top16.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = per_row;
            if want_sum_exp {
                bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = row_se;
            }
        }
        bus.sync.step_barrier()?;
        let top64_bounded = sampling.top_k > 0 && sampling.top_k <= 64;
        let mut exact_probs: Vec<Option<Vec<(i32, f32)>>> = vec![None; m];
        if rm.rank == 0 {
            let all = bus.df_top16.lock().unwrap_or_else(|e| e.into_inner());
            let se_all = bus.row_sum_exp.lock().unwrap_or_else(|e| e.into_inner());
            let mut nf = Vec::new();
            for i in 0..m {
                let row_ranks: Vec<Vec<(i32, f32)>> = (0..bus.tp).map(|r| all[r][i].clone()).collect();
                if top64_bounded && min_p <= 0.0 {
                    let mut merged: Vec<(i32, f32)> = Vec::with_capacity(bus.tp * 64);
                    for r in 0..bus.tp {
                        merged.extend_from_slice(&row_ranks[r]);
                    }
                    exact_probs[i] = Some(build_filtered_probs(&merged, sampling, 0.0));
                } else if want_sum_exp {
                    let rse: Vec<f32> = (0..bus.tp).map(|r| se_all[r].get(i).copied().unwrap_or(0.0)).collect();
                    if let Some(probs) = try_exact_top64_probs_from_sum_exp(&row_ranks, &rse, sampling) {
                        exact_probs[i] = Some(probs);
                    } else {
                        nf.push(i);
                    }
                } else if min_p > 0.0 {
                    if nemochonk_min_p_top64_covers(&row_ranks, rm.vocab_rank, sampling.temperature, min_p).is_some() {
                        let mut merged: Vec<(i32, f32)> = Vec::with_capacity(bus.tp * 64);
                        for r in 0..bus.tp {
                            merged.extend_from_slice(&row_ranks[r]);
                        }
                        exact_probs[i] = Some(build_filtered_probs(&merged, sampling, min_p));
                    } else {
                        nf.push(i);
                    }
                } else {
                    nf.push(i);
                }
            }
            *bus.batch_full_need.lock().unwrap_or_else(|e| e.into_inner()) = nf;
        }
        bus.sync.step_barrier()?;
        let need_full_rows = bus.batch_full_need.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for row_i in need_full_rows {
            let mut shard = vec![0.0f32; rm.vocab_rank];
            unsafe {
                let row_ptr = sc.logits_f32.as_f32().add(row_i * rm.vocab_rank) as *const c_void;
                ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, row_ptr, rm.vocab_rank * 4, st), "dfs_full_d2h")?;
                ck(v100_sm70_stream_sync(st), "dfs_full_sync")?;
            }
            { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let fs = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                let mut full_cands: Vec<(i32, f32)> = Vec::with_capacity(MG_VOCAB);
                for r in 0..bus.tp {
                    let base = (r * rm.vocab_rank) as i32;
                    for (idx, &val) in fs[r].iter().enumerate() {
                        if val.is_finite() {
                            full_cands.push((base + idx as i32, val));
                        }
                    }
                }
                exact_probs[row_i] = Some(build_filtered_probs(&full_cands, sampling, min_p));
            }
            bus.sync.step_barrier()?;
        }
        if rm.rank == 0 {
            let probs_per_pos: Vec<Vec<(i32, f32)>> = exact_probs.into_iter().map(|p| p.unwrap_or_default()).collect();
            let res = verify_deterministic_draft_rejection_from_probs(drafts, &probs_per_pos, MG_EOS_ID, rng);
            *bus.df_verify_res.lock().unwrap_or_else(|e| e.into_inner()) = res;
        }
        bus.sync.step_barrier()?;
        Ok(*bus.df_verify_res.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn capture_target_graph(
        rm: &mut RankModel, bus: &SharedPeerBus, m: usize, capture_taps: bool,
    ) -> Result<bool, String> {
        if !bus.graph_enabled || (bus.tp > 1 && !bus.p2p_all_ok) {
            return Ok(false);
        }
        let st = rm.stream.raw;
        let zero_ids = vec![0i32; m];
        let pos0 = 0i32;
        let seq0 = rm.ll8b_seq;
        let p2p_seq0 = rm.p2p_bar_seq;
        let prep_ok = (|| -> Result<(), String> {
            rm.prepare_embed_norm(&zero_ids, st)?;
            unsafe {
                ck(v100_sm70_memcpy_h2d(rm.sc.d_pos.ptr, &pos0 as *const i32 as *const c_void, 4, st), "g_pos")?;
                if bus.tp > 1 {
                    ck(v100_sm70_memcpy_h2d(rm.sc.d_ll8b_base_seq.ptr, &seq0 as *const u32 as *const c_void, 4, st), "g_seq")?;
                    ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &p2p_seq0 as *const u32 as *const c_void, 4, st), "g_p2p_seq")?;
                }
                ck(v100_sm70_stream_sync(st), "g_pre_sync")?;
            }
            Ok(())
        })().is_ok();
        if rm.rank == 0 { *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) = 0; }
        bus.sync.step_barrier()?;
        if prep_ok {
            *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) |= 1u32 << rm.rank;
        }
        bus.sync.step_barrier()?;
        let expect_mask_prep = (1u32 << bus.tp) - 1;
        if *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) != expect_mask_prep {
            return Ok(false);
        }
        let mut exec: *mut c_void = std::ptr::null_mut();
        let mut ok_local = true;
        let mut ll8b_off = 0u32;
        let mut p2p_off = 0u32;
        let h2_stride = LL8B_M1_H2_STRIDE as i32;
        let began = unsafe { ck(v100_sm70_q4_graph_begin_capture(st), "g_begin") }.is_ok();
        let cap_res: Result<(), String> = if !began {
            Err("begin_capture failed".into())
        } else {
            let r = (|| {
                let mut ar = if bus.tp == 1 {
                    ArMode::HostSync
                } else if m == 1 {
                    ArMode::Ll8b { seq_off: &mut ll8b_off, d_base_seq: rm.sc.d_ll8b_base_seq.ptr as *const u32, h2_stride }
                } else {
                    ArMode::P2pGpu { seq_off: &mut p2p_off, d_base_seq: rm.sc.d_p2p_base_seq.ptr as *const u32, peer_bufs: rm.peer_branch_ptrs }
                };
                run_target_forward(rm, bus, m as i32, 0, Some(rm.sc.d_pos.as_i32()), capture_taps, &mut ar)?;
                unsafe {
                    ck(v100_sm70_mg_fq4_lmhead_f32(
                        rm.sc.x_norm.ptr, rm.lm_head.qw.as_u32(), rm.lm_head.wmeta.ptr,
                        rm.sc.logits_f32.as_f32_mut(), m as i32, rm.vocab_rank as i32, MG_H as i32,
                        MG_OUTPUT_MULT, MG_SOFTCAP, st,
                    ), "g_lmhead")?;
                    if bus.tp == 1 {
                        for i in 0..m {
                            ck(v100_sm70_ml5_argmax_f32(
                                rm.sc.logits_f32.as_f32().add(i * rm.vocab_rank), rm.vocab_rank as i32,
                                rm.sc.d_global_ids.as_i32_mut().add(i), rm.sc.d_arg_vals.as_f32_mut().add(i), st,
                            ), "g_arg_tp1")?;
                        }
                    } else {
                        for i in 0..m {
                            ck(v100_sm70_ml5_argmax_f32(
                                rm.sc.logits_f32.as_f32().add(i * rm.vocab_rank), rm.vocab_rank as i32,
                                rm.sc.d_arg_ids.as_i32_mut().add(i), rm.sc.d_arg_vals.as_f32_mut().add(i), st,
                            ), "g_arg")?;
                        }
                        let mut row_off = 0usize;
                        while row_off < m {
                            let sub = (m - row_off).min(4);
                            ck(v100_sm70_ml5_ll8b_argmax4_f32(
                                rm.sc.d_arg_ids.as_i32().add(row_off),
                                rm.sc.d_arg_vals.as_f32().add(row_off),
                                rm.sc.d_global_ids.as_i32_mut().add(row_off),
                                rm.sc.d_ll8b_inbox.ptr as *mut u64, rm.sc.d_ll8b_peer_ptrs.ptr as *const *mut u64,
                                rm.sc.d_ll8b_timeouts.ptr as *mut u32, rm.sc.d_ll8b_base_seq.ptr as *const u32,
                                ll8b_off, sub as i32, rm.vocab_start as i32, MG_EOS_ID,
                                h2_stride, rm.rank as i32, bus.tp as i32, st,
                            ), "g_ll8b_arg")?;
                            ll8b_off += 1;
                            row_off += sub;
                        }
                    }
                }
                Ok(())
            })();
            // 에러 여부와 무관하게 반드시 캡처를 종료해 스트림 상태를 정상 복구
            let end_rc = unsafe { v100_sm70_q4_graph_end_instantiate(st, &mut exec) };
            if r.is_err() || end_rc != 0 {
                if !exec.is_null() {
                    unsafe { let _ = v100_sm70_q4_graph_destroy(exec); }
                    exec = std::ptr::null_mut();
                }
                r.and(Err(format!("end_instantiate rc={}", end_rc)))
            } else {
                Ok(())
            }
        };
        let slot_opt = if cap_res.is_ok() && !exec.is_null() {
            Some(GraphSlot { exec, dev_id: rm.dev_id })
        } else {
            ok_local = false;
            if !exec.is_null() {
                unsafe { let _ = v100_sm70_q4_graph_destroy(exec); }
            }
            None
        };
        // 전 랭크 합의 (slot_opt가 Drop 소유권을 이미 가지므로 배리어 에러 시에도 누수 없음)
        if rm.rank == 0 { *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) = 0; }
        bus.sync.step_barrier()?;
        if ok_local {
            *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) |= 1u32 << rm.rank;
        }
        bus.sync.step_barrier()?;
        let expect_mask = (1u32 << bus.tp) - 1;
        let all_ok = *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) == expect_mask;
        if all_ok {
            if m == 1 { rm.graph_m1 = slot_opt; } else { rm.graph_m16 = slot_opt; }
            Ok(true)
        } else {
            drop(slot_opt);
            Ok(false)
        }
    }

    fn launch_target_graph(
        rm: &mut RankModel, bus: &SharedPeerBus, tok_ids: &[i32], pos: usize,
    ) -> Result<Vec<i32>, String> {
        let m = tok_ids.len();
        let exec = if m == 1 {
            rm.graph_m1.as_ref().map(|g| g.exec)
        } else if m == DF_BLOCK_SIZE {
            rm.graph_m16.as_ref().map(|g| g.exec)
        } else {
            None
        };
        let exec = match exec {
            Some(e) if !e.is_null() => e,
            _ => return Err("graph slot unavailable".into()),
        };
        let st = rm.stream.raw;
        let pos_i32 = pos as i32;
        let mut out = vec![MG_EOS_ID; m];
        rm.prepare_embed_norm(tok_ids, st)?;
        unsafe {
            ck(v100_sm70_memcpy_h2d(rm.sc.d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, st), "gl_pos")?;
            if bus.tp > 1 {
                if m == 1 {
                    let base_seq = rm.ll8b_seq;
                    rm.ll8b_seq = rm.ll8b_seq.wrapping_add(TARGET_AR_COUNT_M1);
                    if rm.ll8b_seq == 0 { rm.ll8b_seq = 1; }
                    ck(v100_sm70_memcpy_h2d(rm.sc.d_ll8b_base_seq.ptr, &base_seq as *const u32 as *const c_void, 4, st), "gl_seq")?;
                } else {
                    let p2p_seq = rm.p2p_bar_seq;
                    rm.p2p_bar_seq = rm.p2p_bar_seq.wrapping_add(TARGET_P2P_BAR_COUNT_M16);
                    let ll8b_seq = rm.ll8b_seq;
                    rm.ll8b_seq = rm.ll8b_seq.wrapping_add(TARGET_LL8B_ARG_COUNT_M16);
                    if rm.ll8b_seq == 0 { rm.ll8b_seq = 1; }
                    ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &p2p_seq as *const u32 as *const c_void, 4, st), "gl_p2p_seq")?;
                    ck(v100_sm70_memcpy_h2d(rm.sc.d_ll8b_base_seq.ptr, &ll8b_seq as *const u32 as *const c_void, 4, st), "gl_seq16")?;
                }
            }
            ck(v100_sm70_q4_graph_launch(exec, st), "gl_run")?;
            ck(v100_sm70_memcpy_d2h(out.as_mut_ptr() as *mut c_void, rm.sc.d_global_ids.ptr, m * 4, st), "gl_d2h")?;
            let mut ll8b_to = 0u32;
            if bus.tp > 1 {
                ck(v100_sm70_memcpy_d2h(&mut ll8b_to as *mut u32 as *mut c_void, rm.sc.d_ll8b_timeouts.ptr, 4, st), "gl_ll8b_to")?;
            }
            ck(v100_sm70_stream_sync(st), "gl_sync")?;
            if ll8b_to != 0 {
                let msg = format!("rank {} P2P/LL8B barrier timeout (timeouts={})", rm.rank, ll8b_to);
                bus.sync.fail_engine(msg.clone());
                return Err(msg);
            }
        }
        Ok(out)
    }

    // ---- 워커 스레드 & Job 큐 ----

    #[derive(Debug)]
    pub enum StreamEv {
        Token(i32),
        Done {
            prompt_tokens: usize,
            completion_tokens: usize,
            finish_reason: &'static str,
            draft_accepted: usize,
            draft_proposed: usize,
        },
        Error(String),
    }

    struct GenJob {
        prompt_ids: Vec<i32>,
        vis_embeds: Arc<Vec<u16>>,
        vis_spans: Vec<(usize, u64)>,
        max_new: usize,
        sampling: SamplingParams,
        min_p: f32,
        stop: Vec<String>,
        cancel: Arc<AtomicBool>,
        tx: std::sync::mpsc::Sender<StreamEv>,
    }

    struct WorkerQuiesceGuard {
        bus: Arc<SharedPeerBus>,
        dev_id: i32,
        stream: *mut c_void,
    }
    impl Drop for WorkerQuiesceGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = v100_sm70_set_device(self.dev_id);
                if !self.stream.is_null() { let _ = v100_sm70_stream_sync(self.stream); }
            }
            self.bus.mark_and_wait_quiesced();
        }
    }

    enum SlotPhase {
        CheckPrefix,
        Prefilling { next_pos: usize },
        Decoding { cur_tok: i32, cur_pos: usize },
    }

    struct ActiveSlot {
        job_id: u64,
        job: Arc<GenJob>,
        phase: SlotPhase,
        use_df: bool,
        generated: usize,
        finish_reason: &'static str,
        draft_accepted: usize,
        draft_proposed: usize,
        stop_m: NemoStopMatcher,
        utf8_pend: Vec<u8>,
    }

    struct SchedulerState {
        slots: Vec<Option<ActiveSlot>>,
        rngs: Vec<u64>,
        pending: VecDeque<Arc<GenJob>>,
        next_job_id: u64,
        df_owner_job_id: u64,
        consec_prefill: usize,
    }

    impl SchedulerState {
        fn new(max_slots: usize) -> Self {
            let mut slots = Vec::with_capacity(max_slots);
            for _ in 0..max_slots { slots.push(None); }
            Self {
                slots,
                rngs: vec![0x5555_AAAA_1234_5678u64; max_slots],
                pending: VecDeque::new(),
                next_job_id: 1,
                df_owner_job_id: 0,
                consec_prefill: 0,
            }
        }

        fn active_count(&self) -> usize {
            self.slots.iter().filter(|s| s.is_some()).count()
        }

        fn emit_token_for_slot(
            slot_opt: &mut Option<ActiveSlot>,
            tid: i32,
            new_pos: usize,
            max_seq: usize,
            tok: &BpeTokenizer,
        ) -> bool {
            let sl = match slot_opt.as_mut() {
                Some(s) => s,
                None => return true,
            };
            if tid == MG_EOS_ID || tid == MG_EOT_ID {
                sl.finish_reason = "stop";
                return true;
            }
            sl.generated += 1;
            let mut piece = String::new();
            tok.decode_token_incremental(tid, true, &mut sl.utf8_pend, &mut piece);
            let (_, hit_stop) = sl.stop_m.push(&piece);
            let _ = sl.job.tx.send(StreamEv::Token(tid));
            if hit_stop {
                sl.finish_reason = "stop";
                return true;
            }
            if sl.generated >= sl.job.max_new || new_pos + 1 >= max_seq {
                sl.finish_reason = "length";
                return true;
            }
            false
        }

        fn finish_slot(&mut self, idx: usize) {
            if let Some(sl) = self.slots[idx].take() {
                if self.df_owner_job_id == sl.job_id {
                    self.df_owner_job_id = 0;
                }
                let _ = sl.job.tx.send(StreamEv::Done {
                    prompt_tokens: sl.job.prompt_ids.len(),
                    completion_tokens: sl.generated,
                    finish_reason: sl.finish_reason,
                    draft_accepted: sl.draft_accepted,
                    draft_proposed: sl.draft_proposed,
                });
            }
        }

        fn fail_all(&mut self, err: &str) {
            for idx in 0..self.slots.len() {
                if let Some(sl) = self.slots[idx].take() {
                    let _ = sl.job.tx.send(StreamEv::Error(err.to_string()));
                }
            }
            while let Some(j) = self.pending.pop_front() {
                let _ = j.tx.send(StreamEv::Error(err.to_string()));
            }
            self.df_owner_job_id = 0;
        }
    }

    fn run_continuous_worker(
        rm: &mut RankModel,
        bus: &SharedPeerBus,
        tok: &BpeTokenizer,
        jrx: &Mutex<std::sync::mpsc::Receiver<Arc<GenJob>>>,
    ) {
        let mut sched = if rm.rank == 0 {
            Some(SchedulerState::new(rm.max_slots))
        } else {
            None
        };
        let mut dummy_rngs = vec![0x5555_AAAA_1234_5678u64; rm.max_slots];
        let df_env_on = muse_dflash_enabled_from_env();

        loop {
            // Rank 0 decides the next BatchStep
            if rm.rank == 0 {
                let st = sched.as_mut().unwrap();
                let step = loop {
                    // 1) Poll queue (blocking only when completely idle)
                    if st.active_count() == 0 && st.pending.is_empty() {
                        bus.active_slots.store(0, Ordering::Relaxed);
                        bus.queued_requests.store(0, Ordering::Relaxed);
                        let first = jrx.lock().unwrap_or_else(|e| e.into_inner()).recv().ok();
                        match first {
                            Some(j) => st.pending.push_back(j),
                            None => break BatchStep::Shutdown,
                        }
                    }
                    {
                        let rx_g = jrx.lock().unwrap_or_else(|e| e.into_inner());
                        while let Ok(j) = rx_g.try_recv() {
                            st.pending.push_back(j);
                        }
                    }
                    // 2) Cancel check on active slots
                    for idx in 0..st.slots.len() {
                        let is_c = st.slots[idx].as_ref().map(|s| s.job.cancel.load(Ordering::Acquire)).unwrap_or(false);
                        if is_c {
                            if let Some(ref mut sl) = st.slots[idx] {
                                sl.finish_reason = "cancelled";
                            }
                            st.finish_slot(idx);
                        }
                    }
                    // 3) Admit pending jobs into free slots (preferring slot 0)
                    while !st.pending.is_empty() {
                        let free_idx = st.slots.iter().position(|s| s.is_none());
                        let idx = match free_idx {
                            Some(i) => i,
                            None => break,
                        };
                        let job = st.pending.pop_front().unwrap();
                        if job.cancel.load(Ordering::Acquire) {
                            let _ = job.tx.send(StreamEv::Done {
                                prompt_tokens: job.prompt_ids.len(),
                                completion_tokens: 0,
                                finish_reason: "cancelled",
                                draft_accepted: 0,
                                draft_proposed: 0,
                            });
                            continue;
                        }
                        let plen = job.prompt_ids.len();
                        if plen == 0 || plen >= rm.max_seq {
                            let _ = job.tx.send(StreamEv::Error(format!(
                                "prompt_len={} out of max_seq={}", plen, rm.max_seq
                            )));
                            continue;
                        }
                        let jid = st.next_job_id;
                        st.next_job_id = st.next_job_id.wrapping_add(1).max(1);
                        let mut seed = if job.sampling.seed != 0 { job.sampling.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F } else { 0xA076_1D64_78BD_642F ^ jid.wrapping_mul(0x9E37_79B9_7F4A_7C15) };
                        if seed == 0 { seed = 0x5555_AAAA_1234_5678; }
                        st.rngs[idx] = seed;
                        let use_df = rm.dflash.is_some() && df_env_on;
                        let stop_m = NemoStopMatcher::new(job.stop.clone());
                        st.slots[idx] = Some(ActiveSlot {
                            job_id: jid,
                            job,
                            phase: SlotPhase::CheckPrefix,
                            use_df,
                            generated: 0,
                            finish_reason: "length",
                            draft_accepted: 0,
                            draft_proposed: 0,
                            stop_m,
                            utf8_pend: Vec::new(),
                        });
                        bus.total_requests.fetch_add(1, Ordering::Relaxed);
                    }

                    let active_n = st.active_count();
                    bus.active_slots.store(active_n, Ordering::Relaxed);
                    bus.queued_requests.store(st.pending.len(), Ordering::Relaxed);
                    if active_n == 0 {
                        continue;
                    }
                    if active_n >= 2 {
                        st.df_owner_job_id = 0;
                    }

                    // 4) CheckPrefix transition for any newly admitted slot
                    let mut restore_step: Option<BatchStep> = None;
                    for idx in 0..st.slots.len() {
                        let is_chk = matches!(st.slots[idx].as_ref().map(|s| &s.phase), Some(SlotPhase::CheckPrefix));
                        if is_chk {
                            let (jid, use_df, pids, vspans) = {
                                let sl = st.slots[idx].as_ref().unwrap();
                                (sl.job_id, sl.use_df, sl.job.prompt_ids.clone(), sl.job.vis_spans.clone())
                            };
                            let want_df = idx == 0 && active_n == 1 && st.pending.is_empty() && use_df;
                            let hit = bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).lookup_longest(&pids, &vspans, want_df);
                            if let Some(entry) = hit {
                                let plen = entry.tokens.len();
                                if want_df {
                                    st.df_owner_job_id = jid;
                                }
                                st.slots[idx].as_mut().unwrap().phase = SlotPhase::Prefilling { next_pos: plen };
                                restore_step = Some(BatchStep::RestorePrefix { slot: idx, entry, include_df: want_df });
                                break;
                            } else {
                                if want_df {
                                    st.df_owner_job_id = jid;
                                }
                                st.slots[idx].as_mut().unwrap().phase = SlotPhase::Prefilling { next_pos: 0 };
                            }
                        }
                    }
                    if let Some(rs) = restore_step {
                        break rs;
                    }

                    // 5) Prefill scheduling (interleave decode every 4 chunks so active streams stay responsive,
                    //    while admitting simultaneous batch arrivals quickly)
                    let has_decoding = st.slots.iter().any(|s| matches!(s.as_ref().map(|x| &x.phase), Some(SlotPhase::Decoding { .. })));
                    let pf_idx = st.slots.iter().position(|s| matches!(s.as_ref().map(|x| &x.phase), Some(SlotPhase::Prefilling { .. })));
                    if let Some(idx) = pf_idx {
                        let rem_pf = {
                            let sl = st.slots[idx].as_ref().unwrap();
                            if let SlotPhase::Prefilling { next_pos } = sl.phase {
                                sl.job.prompt_ids.len().saturating_sub(next_pos)
                            } else {
                                0
                            }
                        };
                        if !has_decoding || st.consec_prefill < 8 || rem_pf <= MAX_PREFILL_CHUNK {
                            let sl = st.slots[idx].as_ref().unwrap();
                            let next_pos = match sl.phase { SlotPhase::Prefilling { next_pos } => next_pos, _ => 0 };
                            let prompt_len = sl.job.prompt_ids.len();
                            let save_len = prompt_len.saturating_sub(1);
                            let capture_taps = idx == 0 && active_n == 1 && st.df_owner_job_id == sl.job_id;
                            let can_single_shot = !capture_taps
                                && (prompt_len - next_pos) <= MAX_PREFILL_CHUNK
                                && prompt_len <= MG_SWA_WIN;
                            let mk_vis = |p0: usize, p1: usize| -> (Vec<i32>, Option<(Arc<Vec<u16>>, usize)>) {
                                if sl.job.vis_embeds.is_empty() {
                                    return (Vec::new(), None);
                                }
                                let mut rows = Vec::new();
                                for (li, &tid) in sl.job.prompt_ids[p0..p1].iter().enumerate() {
                                    if tid == MG_IMAGE_PATCH_ID {
                                        rows.push(li as i32);
                                    }
                                }
                                if rows.is_empty() {
                                    (Vec::new(), None)
                                } else {
                                    let off = sl.job.prompt_ids[..p0].iter().filter(|&&t| t == MG_IMAGE_PATCH_ID).count();
                                    (rows, Some((Arc::clone(&sl.job.vis_embeds), off)))
                                }
                            };
                            if can_single_shot {
                                let want_save = if save_len >= 16 {
                                    let est = rm.est_prefix_rank_bytes(save_len, false) * rm.tp;
                                    bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).should_save(&sl.job.prompt_ids[..save_len], &sl.job.vis_spans, false, est)
                                } else {
                                    false
                                };
                                let (vis_rows, vis_embeds) = mk_vis(next_pos, prompt_len);
                                st.consec_prefill += 1;
                                break BatchStep::PrefillChunk {
                                    slot: idx,
                                    tok_ids: sl.job.prompt_ids[next_pos..prompt_len].to_vec(),
                                    vis_rows,
                                    vis_embeds,
                                    pos_start: next_pos,
                                    capture_taps: false,
                                    save_prefix_len: if want_save { Some(save_len) } else { None },
                                    save_prefix_df: false,
                                    sample_after: Some((sl.job.sampling.clone(), sl.job.min_p)),
                                };
                            } else if next_pos < save_len {
                                let chunk = (save_len - next_pos).min(MAX_PREFILL_CHUNK);
                                let end_pos = next_pos + chunk;
                                let want_save = if end_pos == save_len && save_len >= 16 {
                                    let est = rm.est_prefix_rank_bytes(save_len, capture_taps) * rm.tp;
                                    bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).should_save(&sl.job.prompt_ids[..save_len], &sl.job.vis_spans, capture_taps, est)
                                } else {
                                    false
                                };
                                let (vis_rows, vis_embeds) = mk_vis(next_pos, end_pos);
                                st.consec_prefill += 1;
                                break BatchStep::PrefillChunk {
                                    slot: idx,
                                    tok_ids: sl.job.prompt_ids[next_pos..end_pos].to_vec(),
                                    vis_rows,
                                    vis_embeds,
                                    pos_start: next_pos,
                                    capture_taps,
                                    save_prefix_len: if want_save { Some(save_len) } else { None },
                                    save_prefix_df: capture_taps,
                                    sample_after: None,
                                };
                            } else {
                                // Final prompt token [prompt_len - 1]
                                let (vis_rows, vis_embeds) = mk_vis(prompt_len - 1, prompt_len);
                                st.consec_prefill += 1;
                                break BatchStep::PrefillChunk {
                                    slot: idx,
                                    tok_ids: vec![sl.job.prompt_ids[prompt_len - 1]],
                                    vis_rows,
                                    vis_embeds,
                                    pos_start: prompt_len - 1,
                                    capture_taps,
                                    save_prefix_len: None,
                                    save_prefix_df: false,
                                    sample_after: Some((sl.job.sampling.clone(), sl.job.min_p)),
                                };
                            }
                        }
                    }

                    // 6) Decode scheduling
                    st.consec_prefill = 0;
                    // 6a) Single-request fast path in slot 0 (DFlash-2 T=0 & lossless T>0, or M=1 CUDA Graph)
                    if active_n == 1 && st.pending.is_empty() {
                        if let Some(ref sl) = st.slots[0] {
                            if let SlotPhase::Decoding { cur_tok, cur_pos } = sl.phase {
                                let greedy = sl.job.sampling.temperature <= 1e-5;
                                let rem_toks = sl.job.max_new.saturating_sub(sl.generated);
                                let rem_seq = rm.max_seq.saturating_sub(cur_pos + 1);
                                if sl.use_df && st.df_owner_job_id == sl.job_id && rem_toks >= 2 && rem_seq >= DF_BLOCK_SIZE {
                                    break BatchStep::SingleDflash {
                                        cur_tok,
                                        cur_pos,
                                        greedy,
                                        sampling: sl.job.sampling.clone(),
                                        min_p: sl.job.min_p,
                                    };
                                }
                                if greedy && !sl.use_df && rm.graph_m1.is_some() {
                                    break BatchStep::SingleM1Graph { cur_tok, cur_pos };
                                }
                            }
                        }
                    }

                    // 6b) Continuous batched decode across all Decoding slots
                    let mut items = Vec::with_capacity(active_n);
                    for idx in 0..st.slots.len() {
                        if let Some(ref sl) = st.slots[idx] {
                            if let SlotPhase::Decoding { cur_tok, cur_pos } = sl.phase {
                                items.push(DecodeItemSpec {
                                    slot: idx,
                                    tok_id: cur_tok,
                                    pos: cur_pos,
                                    greedy: sl.job.sampling.temperature <= 1e-5,
                                    sampling: sl.job.sampling.clone(),
                                    min_p: sl.job.min_p,
                                });
                            }
                        }
                    }
                    break BatchStep::BatchedDecode { items };
                };
                *bus.batch_step.lock().unwrap_or_else(|e| e.into_inner()) = Some(step);
            }

            if bus.sync.step_barrier().is_err() {
                if let Some(ref mut st) = sched {
                    st.fail_all(&bus.sync.fatal_error().unwrap_or_else(|| "engine shutdown".into()));
                }
                break;
            }
            let step = match bus.batch_step.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                Some(s) => s,
                None => break,
            };
            if matches!(step, BatchStep::Shutdown) {
                break;
            }

            let step_res: Result<(), String> = (|| -> Result<(), String> {
                match step {
                    BatchStep::Shutdown => Ok(()),
                    BatchStep::RestorePrefix { slot, entry, include_df } => {
                        let plen = entry.tokens.len();
                        rm.restore_prefix_blob(slot, &entry.rank_blobs[rm.rank], plen, include_df)?;
                        Ok(())
                    }
                    BatchStep::PrefillChunk { slot, tok_ids, vis_rows, vis_embeds, pos_start, capture_taps, save_prefix_len, save_prefix_df, sample_after } => {
                        let chunk = tok_ids.len();
                        let use_p2p = bus.tp > 1 && bus.p2p_all_ok;
                        let mut p2p_off = 0u32;
                        rm.prepare_embed_norm(&tok_ids, rm.stream.raw)?;
                        unsafe {
                            if use_p2p {
                                let p2p_seq = rm.p2p_bar_seq;
                                rm.p2p_bar_seq = rm.p2p_bar_seq.wrapping_add(TARGET_P2P_BAR_COUNT_M16);
                                ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &p2p_seq as *const u32 as *const c_void, 4, rm.stream.raw), "pf_p2p_seq")?;
                            }
                        }
                        let mut ar = if use_p2p {
                            ArMode::P2pGpu { seq_off: &mut p2p_off, d_base_seq: rm.sc.d_p2p_base_seq.ptr as *const u32, peer_bufs: rm.peer_branch_ptrs }
                        } else {
                            ArMode::HostSync
                        };
                        let vis_ref = if let Some((ref arc_emb, off)) = vis_embeds {
                            if !vis_rows.is_empty() {
                                let s0 = off * MG_H;
                                let s1 = (off + vis_rows.len()) * MG_H;
                                if s1 <= arc_emb.len() {
                                    Some((vis_rows.as_slice(), &arc_emb[s0..s1]))
                                } else {
                                    return Err(format!("vision embed OOB: {} > {}", s1, arc_emb.len()));
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        run_target_forward_slot(rm, bus, slot, chunk as i32, pos_start as i32, None, capture_taps, vis_ref, &mut ar)?;
                        if capture_taps {
                            run_dflash_append_ctx(rm, chunk, pos_start)?;
                        }
                        if use_p2p && sample_after.is_none() {
                            check_p2p_timeouts_and_sync(rm, bus)?;
                        }
                        if let Some(save_len) = save_prefix_len {
                            let blob = rm.capture_prefix_blob(slot, save_len, save_prefix_df)?;
                            { bus.prefix_save_blobs.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = blob; }
                            bus.sync.step_barrier()?;
                            if rm.rank == 0 {
                                let mut guard = bus.prefix_save_blobs.lock().unwrap_or_else(|e| e.into_inner());
                                let blobs = std::mem::replace(&mut *guard, vec![Vec::new(); rm.tp]);
                                drop(guard);
                                let sl_ref = sched.as_ref().unwrap().slots[slot].as_ref().unwrap();
                                let ptoks = sl_ref.job.prompt_ids[..save_len].to_vec();
                                let vspans = sl_ref.job.vis_spans.clone();
                                bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(ptoks, vspans, save_prefix_df, blobs);
                            }
                            bus.sync.step_barrier()?;
                        }
                        if let Some((sp, mp)) = sample_after {
                            let last_x = unsafe {
                                (rm.sc.x_norm.ptr as *const u8).add((chunk - 1) * MG_H * 2) as *const c_void
                            };
                            let rng_ref = if let Some(ref mut st) = sched { &mut st.rngs[slot] } else { &mut dummy_rngs[slot] };
                            let first_tok = sample_single_token(rm, bus, last_x, &sp, mp, rng_ref)?;
                            if use_p2p {
                                check_p2p_timeouts_and_sync(rm, bus)?;
                            }
                            if let Some(ref mut st) = sched {
                                let new_pos = pos_start + chunk;
                                let stopped = SchedulerState::emit_token_for_slot(&mut st.slots[slot], first_tok, new_pos, rm.max_seq, tok);
                                if stopped {
                                    st.finish_slot(slot);
                                } else if let Some(ref mut sl) = st.slots[slot] {
                                    sl.phase = SlotPhase::Decoding { cur_tok: first_tok, cur_pos: new_pos };
                                }
                            }
                        } else if let Some(ref mut st) = sched {
                            if let Some(ref mut sl) = st.slots[slot] {
                                sl.phase = SlotPhase::Prefilling { next_pos: pos_start + chunk };
                            }
                        }
                        Ok(())
                    }
                    BatchStep::SingleDflash { cur_tok, cur_pos, greedy, sampling, min_p } => {
                        let drafts = run_dflash_propose(rm, bus, cur_tok, cur_pos)?;
                        let mut v_ids = Vec::with_capacity(DF_BLOCK_SIZE);
                        v_ids.push(cur_tok);
                        v_ids.extend_from_slice(&drafts);
                        let (n_acc, bonus) = if greedy {
                            let target_arg = if rm.graph_m16.is_some() {
                                launch_target_graph(rm, bus, &v_ids, cur_pos)?
                            } else {
                                rm.prepare_embed_norm(&v_ids, rm.stream.raw)?;
                                let mut ar = ArMode::HostSync;
                                run_target_forward(rm, bus, DF_BLOCK_SIZE as i32, cur_pos as i32, None, true, &mut ar)?;
                                argmax_batch_host_sync(rm, bus, DF_BLOCK_SIZE)?
                            };
                            verify_greedy_mtp_draft(&drafts, &target_arg)
                        } else {
                            let rng_ref = if let Some(ref mut st) = sched { &mut st.rngs[0] } else { &mut dummy_rngs[0] };
                            verify_dflash_block_sampling(rm, bus, &v_ids, &drafts, cur_pos, &sampling, min_p, rng_ref)?
                        };
                        let n_commit = n_acc + 1;
                        run_dflash_append_ctx(rm, n_commit, cur_pos)?;
                        if rm.rank == 0 {
                            bus.total_draft_proposed.fetch_add(DF_DRAFT_K as u64, Ordering::Relaxed);
                            bus.total_draft_accepted.fetch_add(n_acc as u64, Ordering::Relaxed);
                            bus.total_draft_steps.fetch_add(1, Ordering::Relaxed);
                            let st = sched.as_mut().unwrap();
                            if let Some(ref mut sl) = st.slots[0] {
                                sl.draft_proposed += DF_DRAFT_K;
                                sl.draft_accepted += n_acc;
                            }
                            let new_pos = cur_pos + n_commit;
                            let mut stopped = false;
                            for &dt in &drafts[..n_acc] {
                                if SchedulerState::emit_token_for_slot(&mut st.slots[0], dt, new_pos, rm.max_seq, tok) {
                                    stopped = true;
                                    break;
                                }
                            }
                            if !stopped {
                                if SchedulerState::emit_token_for_slot(&mut st.slots[0], bonus, new_pos, rm.max_seq, tok) {
                                    stopped = true;
                                }
                            }
                            if stopped {
                                st.finish_slot(0);
                            } else if let Some(ref mut sl) = st.slots[0] {
                                sl.phase = SlotPhase::Decoding { cur_tok: bonus, cur_pos: new_pos };
                            }
                        }
                        Ok(())
                    }
                    BatchStep::SingleM1Graph { cur_tok, cur_pos } => {
                        let next_tok = launch_target_graph(rm, bus, &[cur_tok], cur_pos)?[0];
                        if let Some(ref mut st) = sched {
                            let new_pos = cur_pos + 1;
                            let stopped = SchedulerState::emit_token_for_slot(&mut st.slots[0], next_tok, new_pos, rm.max_seq, tok);
                            if stopped {
                                st.finish_slot(0);
                            } else if let Some(ref mut sl) = st.slots[0] {
                                sl.phase = SlotPhase::Decoding { cur_tok: next_tok, cur_pos: new_pos };
                            }
                        }
                        Ok(())
                    }
                    BatchStep::BatchedDecode { items } => {
                        let b = items.len();
                        if b == 0 { return Ok(()); }
                        let toks: Vec<i32> = items.iter().map(|it| it.tok_id).collect();
                        let sids: Vec<i32> = items.iter().map(|it| it.slot as i32).collect();
                        let poss: Vec<i32> = items.iter().map(|it| it.pos as i32).collect();
                        let use_p2p = bus.tp > 1 && bus.p2p_all_ok;
                        let use_ll8b_m1 = use_p2p && b == 1;
                        let mut seq_off = 0u32;
                        let mut p2p_off = 0u32;
                        rm.prepare_embed_norm(&toks, rm.stream.raw)?;
                        unsafe {
                            ck(v100_sm70_memcpy_h2d(rm.sc.d_slot_ids.ptr, sids.as_ptr() as *const c_void, b * 4, rm.stream.raw), "bd_sids")?;
                            ck(v100_sm70_memcpy_h2d(rm.sc.d_pos_arr.ptr, poss.as_ptr() as *const c_void, b * 4, rm.stream.raw), "bd_poss")?;
                            if use_ll8b_m1 {
                                let base_seq = rm.ll8b_seq;
                                rm.ll8b_seq = rm.ll8b_seq.wrapping_add((MG_LAYERS as u32) * 2);
                                if rm.ll8b_seq == 0 { rm.ll8b_seq = 1; }
                                ck(v100_sm70_memcpy_h2d(rm.sc.d_ll8b_base_seq.ptr, &base_seq as *const u32 as *const c_void, 4, rm.stream.raw), "bd_ll8b")?;
                            } else if use_p2p {
                                let p2p_seq = rm.p2p_bar_seq;
                                rm.p2p_bar_seq = rm.p2p_bar_seq.wrapping_add(TARGET_P2P_BAR_COUNT_M16);
                                ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &p2p_seq as *const u32 as *const c_void, 4, rm.stream.raw), "bd_p2p")?;
                            }
                        }
                        let mut ar = if use_ll8b_m1 {
                            ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: rm.sc.d_ll8b_base_seq.ptr as *const u32, h2_stride: LL8B_M1_H2_STRIDE as i32 }
                        } else if use_p2p {
                            ArMode::P2pGpu { seq_off: &mut p2p_off, d_base_seq: rm.sc.d_p2p_base_seq.ptr as *const u32, peer_bufs: rm.peer_branch_ptrs }
                        } else {
                            ArMode::HostSync
                        };
                        run_target_forward_batch(rm, bus, b as i32, &mut ar)?;
                        let rngs_slice: &mut [u64] = if let Some(ref mut st) = sched { &mut st.rngs } else { &mut dummy_rngs };
                        let next_toks = sample_batch_tokens(rm, bus, &items, rngs_slice)?;
                        if let Some(ref mut st) = sched {
                            for (i, it) in items.iter().enumerate() {
                                let ntok = next_toks[i];
                                let new_pos = it.pos + 1;
                                let stopped = SchedulerState::emit_token_for_slot(&mut st.slots[it.slot], ntok, new_pos, rm.max_seq, tok);
                                if stopped {
                                    st.finish_slot(it.slot);
                                } else if let Some(ref mut sl) = st.slots[it.slot] {
                                    sl.phase = SlotPhase::Decoding { cur_tok: ntok, cur_pos: new_pos };
                                }
                            }
                        }
                        Ok(())
                    }
                }
            })();

            if let Err(e) = step_res {
                bus.sync.fail_engine(format!("rank {}: {}", rm.rank, e));
                if let Some(ref mut st) = sched {
                    st.fail_all(&e);
                }
                break;
            }
        }
        let _ = unsafe { v100_sm70_stream_sync(rm.stream.raw) };
    }

    pub struct MuseTp4Engine {
        job_tx: Option<std::sync::mpsc::SyncSender<Arc<GenJob>>>,
        bus: Arc<SharedPeerBus>,
        handles: Vec<std::thread::JoinHandle<()>>,
        pub tok: Arc<BpeTokenizer>,
        pub vision: Option<Arc<MuseVisionTower>>,
        pub host_embed: bool,
        pub max_seq: usize,
        pub max_slots: usize,
        pub has_dflash: bool,
        pub graph_m1_ok: bool,
        pub graph_m16_ok: bool,
    }

    impl MuseTp4Engine {
        pub fn is_healthy(&self) -> bool { !self.bus.sync.is_engine_failed() }
        pub fn prefix_metrics(&self) -> NemoPrefixMetrics {
            self.bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).metrics()
        }
        pub fn dflash_stats(&self) -> (u64, u64, u64) {
            (
                self.bus.total_draft_accepted.load(Ordering::Relaxed),
                self.bus.total_draft_proposed.load(Ordering::Relaxed),
                self.bus.total_draft_steps.load(Ordering::Relaxed),
            )
        }
        pub fn batch_stats(&self) -> (usize, usize, u64) {
            (
                self.bus.active_slots.load(Ordering::Relaxed),
                self.bus.queued_requests.load(Ordering::Relaxed),
                self.bus.total_requests.load(Ordering::Relaxed),
            )
        }

        pub fn start(model_dir: &Path, gpu_ids: Vec<i32>, max_seq: usize) -> Result<Self, String> {
            let tp = gpu_ids.len();
            if !(tp == 1 || tp == 2 || tp == 4) {
                return Err(format!("Muse-Glimmer는 GPU 1, 2, 4장(TP1/TP2/TP4)만 지원합니다 (입력 {}장)", tp));
            }
            let t0 = Instant::now();
            let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(model_dir.join("tokenizer.json"))?);
            let st_main = Arc::new(ShardedSt::open_dir(model_dir, true)?);

            let df_dir: Option<PathBuf> = if !muse_dflash_enabled_from_env() {
                None
            } else if let Ok(v) = std::env::var("LUCY_MUSE_DFLASH_DIR") {
                let p = PathBuf::from(v.trim());
                if p.exists() { Some(p) } else { None }
            } else {
                let auto = PathBuf::from(format!("{}-assistant", model_dir.display()));
                if auto.exists() { Some(auto) } else { None }
            };
            let st_df: Option<Arc<ShardedSt>> = match df_dir {
                Some(ref p) => {
                    eprintln!("[Muse-Glimmer-1.5-30B] DFlash-2 드래프터 감지: {}", p.display());
                    Some(Arc::new(ShardedSt::open_dir(p, false)?))
                }
                None => None,
            };
            let has_dflash = st_df.is_some();
            let mut gpu0_free: usize = 0;
            let mut gpu0_total: usize = 0;
            unsafe {
                ck(v100_sm70_mg_mem_info(gpu_ids[0], &mut gpu0_free, &mut gpu0_total), "mg_gpu0_mem_info")?;
            }
            let use_host_emb = match muse_host_emb_from_env() {
                Some(v) => v,
                None => tp == 1 && gpu0_total < 24 * 1024 * 1024 * 1024,
            };
            let host_emb: Option<Arc<HostFq4Embed>> = if use_host_emb {
                eprintln!("[Muse-Glimmer-1.5-30B] Host RAM 임베딩 활성화 (VRAM 672 MiB 절약 · 16GB 단일 카드 호환)");
                Some(Arc::new(st_main.load_fq4_host("model.language_model.embed_tokens", 0, MG_VOCAB, 0, MG_H)?))
            } else {
                None
            };

            // P2P 활성화 시도 (TP1은 단일 GPU라 P2P 불필요)
            let mut p2p_all_ok = true;
            for i in 0..tp {
                for j in 0..tp {
                    if i == j { continue; }
                    let rc = unsafe { v100_sm70_mg_p2p_nvlink_ok(gpu_ids[i], gpu_ids[j]) };
                    if rc != 0 { p2p_all_ok = false; }
                }
            }
            let want_graph = muse_graph_enabled_from_env() && (tp == 1 || p2p_all_ok);
            let gpu_ids_log = gpu_ids.clone();
            let bus = Arc::new(SharedPeerBus::new(gpu_ids, p2p_all_ok, want_graph));
            let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<Arc<GenJob>>(MAX_QUEUE_DEPTH);
            let job_rx = Arc::new(Mutex::new(job_rx));
            let (init_tx, init_rx) = std::sync::mpsc::channel::<(usize, Result<(bool, bool, usize), String>)>();
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let st_m = Arc::clone(&st_main);
                let st_d = st_df.as_ref().map(Arc::clone);
                let he_c = host_emb.as_ref().map(Arc::clone);
                let bus_c = Arc::clone(&bus);
                let tok_c = Arc::clone(&tok);
                let jrx = Arc::clone(&job_rx);
                let itx = init_tx.clone();
                let dev_id = bus.devs[rank];
                let h = std::thread::Builder::new()
                    .name(format!("mg-tp{}-r{}", tp, rank))
                    .spawn(move || {
                        let mut rm = match RankModel::load(&st_m, st_d.as_deref(), he_c, rank, tp, dev_id, max_seq, &bus_c) {
                            Ok(m) => m,
                            Err(e) => {
                                bus_c.abort_quiesce();
                                bus_c.sync.fail_engine(format!("rank {} load: {}", rank, e));
                                let _ = itx.send((rank, Err(e)));
                                return;
                            }
                        };
                        let _qguard = WorkerQuiesceGuard { bus: Arc::clone(&bus_c), dev_id, stream: rm.stream.raw };
                        // TP2/TP4: LL8B 인박스 + GPU-side P2P 배리어/버퍼 포인터 교환
                        if tp > 1 {
                            {
                                bus_c.ll8b_inboxes.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.d_ll8b_inbox.ptr as u64;
                                bus_c.p2p_bar_ptrs.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.d_p2p_bar.ptr as u64;
                                bus_c.p2p_branch_ptrs.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.branch_out.ptr as usize;
                                bus_c.p2p_dfo_ptrs.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.df_o.ptr as usize;
                            }
                            if let Err(e) = bus_c.sync.step_barrier() {
                                let _ = itx.send((rank, Err(e)));
                                return;
                            }
                            let peer_ptrs = *bus_c.ll8b_inboxes.lock().unwrap_or_else(|e| e.into_inner());
                            let peer_bytes = unsafe { std::slice::from_raw_parts(peer_ptrs.as_ptr() as *const u8, tp * 8) };
                            if let Err(e) = rm.sc.d_ll8b_peer_ptrs.upload_bytes(peer_bytes, rm.stream.raw) {
                                bus_c.sync.fail_engine(format!("rank {} ll8b upload: {}", rank, e));
                                let _ = itx.send((rank, Err(e)));
                                return;
                            }
                            let bar_ptrs = *bus_c.p2p_bar_ptrs.lock().unwrap_or_else(|e| e.into_inner());
                            let bar_bytes = unsafe { std::slice::from_raw_parts(bar_ptrs.as_ptr() as *const u8, tp * 8) };
                            if let Err(e) = rm.sc.d_p2p_bar_ptrs.upload_bytes(bar_bytes, rm.stream.raw) {
                                bus_c.sync.fail_engine(format!("rank {} p2p bar upload: {}", rank, e));
                                let _ = itx.send((rank, Err(e)));
                                return;
                            }
                            rm.peer_branch_ptrs = *bus_c.p2p_branch_ptrs.lock().unwrap_or_else(|e| e.into_inner());
                            rm.peer_dfo_ptrs = *bus_c.p2p_dfo_ptrs.lock().unwrap_or_else(|e| e.into_inner());
                        }
                        let g1 = match capture_target_graph(&mut rm, &bus_c, 1, false) {
                            Ok(v) => v,
                            Err(e) => {
                                bus_c.abort_quiesce();
                                bus_c.sync.fail_engine(format!("rank {} graph_m1: {}", rank, e));
                                let _ = itx.send((rank, Err(e)));
                                return;
                            }
                        };
                        let g16 = if rm.dflash.is_some() {
                            match capture_target_graph(&mut rm, &bus_c, DF_BLOCK_SIZE, true) {
                                Ok(v) => v,
                                Err(e) => {
                                    bus_c.abort_quiesce();
                                    bus_c.sync.fail_engine(format!("rank {} graph_m16: {}", rank, e));
                                    let _ = itx.send((rank, Err(e)));
                                    return;
                                }
                            }
                        } else {
                            false
                        };
                        let _ = itx.send((rank, Ok((g1, g16, rm.max_slots))));
                        run_continuous_worker(&mut rm, &bus_c, &tok_c, &jrx);
                    })
;
                match h {
                    Ok(th) => handles.push(th),
                    Err(e) => {
                        drop(job_tx);
                        bus.abort_quiesce();
                        bus.sync.shutdown();
                        for th in handles { let _ = th.join(); }
                        return Err(format!("spawn rank {}: {}", rank, e));
                    }
                }
            }
            drop(init_tx);
            let mut g1_ok = true;
            let mut g16_ok = has_dflash;
            let mut max_slots = 1usize;
            for _ in 0..tp {
                match init_rx.recv() {
                    Ok((_, Ok((g1, g16, ms)))) => {
                        g1_ok &= g1;
                        g16_ok &= g16;
                        max_slots = ms;
                    }
                    Ok((r, Err(e))) => {
                        drop(job_tx);
                        bus.abort_quiesce();
                        bus.sync.shutdown();
                        for h in handles { let _ = h.join(); }
                        return Err(format!("rank {} init failed: {}", r, e));
                    }
                    Err(_) => {
                        drop(job_tx);
                        bus.abort_quiesce();
                        bus.sync.shutdown();
                        for h in handles { let _ = h.join(); }
                        return Err("worker panicked during init".into());
                    }
                }
            }
            let vision = match MuseVisionTower::load(model_dir, gpu_ids_log[0], muse_vision_mode_from_env()) {
                Ok(v) => v.map(Arc::new),
                Err(e) => {
                    eprintln!("[Muse-Glimmer-1.5-30B] 비전 타워 로드 경고(텍스트 전용 폴백): {}", e);
                    None
                }
            };
            let vis_str = match &vision {
                Some(v) => if v.stream_mode { "stream(0MiB)" } else { "vram(1.54GiB)" },
                None => "off",
            };
            eprintln!(
                "[Muse-Glimmer-1.5-30B TP{}] {}xGPU {:?} 적재 완료 ({:.1}s | max_seq={} | max_slots={} | host_emb={} | vision={} | p2p={} | pinned_ar={} | dflash2={} | graph_m1={} | graph_m16={})",
                tp, tp, gpu_ids_log, t0.elapsed().as_secs_f64(), max_seq, max_slots, use_host_emb, vis_str, p2p_all_ok, bus.pinned_ar.is_some(), has_dflash, g1_ok, g16_ok
            );
            Ok(Self {
                job_tx: Some(job_tx), bus, handles, tok, vision, host_embed: use_host_emb,
                max_seq, max_slots, has_dflash, graph_m1_ok: g1_ok, graph_m16_ok: g16_ok,
            })
        }

        pub fn vision_mode_str(&self) -> &'static str {
            match &self.vision {
                Some(v) => if v.stream_mode { "stream" } else { "vram" },
                None => "off",
            }
        }

        pub fn submit(
            &self,
            prompt_ids: Vec<i32>,
            max_new: usize,
            sampling: SamplingParams,
            min_p: f32,
            stop: Vec<String>,
        ) -> Result<(std::sync::mpsc::Receiver<StreamEv>, Arc<AtomicBool>), String> {
            self.submit_mm(prompt_ids, Arc::new(Vec::new()), Vec::new(), max_new, sampling, min_p, stop)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn submit_mm(
            &self,
            prompt_ids: Vec<i32>,
            vis_embeds: Arc<Vec<u16>>,
            vis_spans: Vec<(usize, u64)>,
            max_new: usize,
            sampling: SamplingParams,
            min_p: f32,
            stop: Vec<String>,
        ) -> Result<(std::sync::mpsc::Receiver<StreamEv>, Arc<AtomicBool>), String> {
            if !self.is_healthy() {
                return Err(self.bus.sync.fatal_error().unwrap_or_else(|| "engine unhealthy".into()));
            }
            let (tx, rx) = std::sync::mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let job = Arc::new(GenJob {
                prompt_ids, vis_embeds, vis_spans, max_new, sampling, min_p, stop, cancel: Arc::clone(&cancel), tx,
            });
            self.job_tx
                .as_ref()
                .ok_or_else(|| "engine shutting down".to_string())?
                .try_send(job)
                .map_err(|_| "request queue full".to_string())?;
            Ok((rx, cancel))
        }
    }

    impl Drop for MuseTp4Engine {
        fn drop(&mut self) {
            self.job_tx.take();
            self.bus.sync.shutdown();
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    // ---- HTTP / SSE 서버 ----

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 8);
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    }

    fn write_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
        let resp = format!(
            "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            status, body.len(), body
        );
        stream.write_all(resp.as_bytes())?;
        stream.flush()
    }

    fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;
        stream.flush()
    }

    struct ConnGuard(Arc<AtomicUsize>);
    impl Drop for ConnGuard {
        fn drop(&mut self) { self.0.fetch_sub(1, Ordering::AcqRel); }
    }

    fn handle_http_conn(mut stream: TcpStream, eng: &MuseTp4Engine, req_seq: &AtomicU64, model_name: &str) -> std::io::Result<()> {
        const MAX_HDR_BYTES: usize = 256 * 1024;
        const MAX_HEADERS: usize = 128;
        const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
        stream.set_write_timeout(Some(Duration::from_secs(60))).ok();
        let mut buf = Vec::with_capacity(8192);
        let mut tmp = [0u8; 4096];
        let mut header_end = None;
        let hdr_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let now = Instant::now();
            if now >= hdr_deadline {
                return write_json(&mut stream, "408 Request Timeout", "{\"error\":\"header timeout\"}");
            }
            stream.set_read_timeout(Some(hdr_deadline.saturating_duration_since(now).max(Duration::from_millis(1)))).ok();
            let n = match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(ref e) if e.kind() == std::io::ErrorKind::TimedOut || e.kind() == std::io::ErrorKind::WouldBlock => {
                    return write_json(&mut stream, "408 Request Timeout", "{\"error\":\"header timeout\"}");
                }
                Err(_) => return Ok(()),
            };
            let scan_from = buf.len().saturating_sub(3);
            buf.extend_from_slice(&tmp[..n]);
            if let Some(rel) = buf[scan_from..].windows(4).position(|w| w == b"\r\n\r\n") {
                let pos = scan_from + rel;
                if pos > MAX_HDR_BYTES {
                    return write_json(&mut stream, "431 Request Header Fields Too Large", "{\"error\":\"header too large\"}");
                }
                header_end = Some(pos + 4);
                break;
            }
            if buf.len() > MAX_HDR_BYTES {
                return write_json(&mut stream, "431 Request Header Fields Too Large", "{\"error\":\"header too large\"}");
            }
        }
        let hend = match header_end { Some(p) => p, None => return Ok(()) };
        let hdr = String::from_utf8_lossy(&buf[..hend - 4]).to_string();
        let mut lines = hdr.split("\r\n");
        let first = lines.next().unwrap_or("");
        let mut parts = first.split_whitespace();
        let method = parts.next().unwrap_or("");
        let path = match parts.next() {
            Some(p) if !p.is_empty() => p.split('?').next().unwrap_or(p),
            _ => return write_json(&mut stream, "400 Bad Request", "{\"error\":\"missing path\"}"),
        };
        let mut content_len: Option<usize> = None;
        let mut has_te = false;
        let mut accept_hdr: Option<String> = None;
        let mut hdr_cnt = 0usize;
        for l in lines {
            if l.is_empty() { continue; }
            hdr_cnt += 1;
            if hdr_cnt > MAX_HEADERS {
                return write_json(&mut stream, "431 Request Header Fields Too Large", "{\"error\":\"too many headers\"}");
            }
            let (k, v) = match l.split_once(':') {
                Some(kv) => kv,
                None => return write_json(&mut stream, "400 Bad Request", "{\"error\":\"malformed header\"}"),
            };
            let kt = k.trim();
            if kt.eq_ignore_ascii_case("content-length") {
                match crate::serve_http::parse_strict_content_length_header(content_len, v) {
                    Ok(parsed) => content_len = Some(parsed),
                    Err(msg) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&msg))),
                }
            } else if kt.eq_ignore_ascii_case("transfer-encoding") {
                has_te = true;
            } else if kt.eq_ignore_ascii_case("accept") {
                accept_hdr = Some(v.trim().to_string());
            }
        }
        if let Err((st, msg)) = crate::serve_http::validate_transfer_encoding(has_te, content_len.is_some()) {
            return write_json(&mut stream, st, &format!("{{\"error\":\"{}\"}}", json_escape(&msg)));
        }
        let clen = content_len.unwrap_or(0);
        if clen > MAX_BODY_BYTES {
            return write_json(&mut stream, "413 Payload Too Large", "{\"error\":\"body too large\"}");
        }
        let total_need = hend + clen;
        let body_deadline = Instant::now() + Duration::from_secs(60);
        while buf.len() < total_need {
            let now = Instant::now();
            if now >= body_deadline {
                return write_json(&mut stream, "408 Request Timeout", "{\"error\":\"body timeout\"}");
            }
            stream.set_read_timeout(Some(body_deadline.saturating_duration_since(now).max(Duration::from_millis(1)))).ok();
            let take = (total_need - buf.len()).min(tmp.len());
            let n = match stream.read(&mut tmp[..take]) {
                Ok(0) => return write_json(&mut stream, "408 Request Timeout", "{\"error\":\"incomplete body\"}"),
                Ok(n) => n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Ok(()),
            };
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = String::from_utf8_lossy(&buf[hend..total_need]).to_string();

        if method == "OPTIONS" {
            return compat_api::write_cors_preflight(&mut stream);
        }
        if method == "GET" && (path == "/ui" || (path == "/" && compat_api::wants_html(accept_hdr.as_deref()))) {
            return compat_api::write_html_resp(&mut stream, compat_api::PLAYGROUND_HTML);
        }
        if method == "GET" && (path == "/health" || path == "/") {
            if !eng.is_healthy() {
                return write_json(&mut stream, "503 Service Unavailable", "{\"status\":\"unhealthy\"}");
            }
            let pm = eng.prefix_metrics();
            let (da, dp, ds) = eng.dflash_stats();
            let (active_s, queued_r, total_r) = eng.batch_stats();
            let js = format!(
                "{{\"status\":\"ok\",\"engine\":\"lucy-muse-glimmer-1.5-30b-tp4\",\"model\":\"{}\",\"max_seq\":{},\"max_slots\":{},\"active_slots\":{},\"queued_requests\":{},\"total_requests\":{},\"vision\":{},\"vision_mode\":\"{}\",\"host_embed\":{},\"dflash2\":{},\"graph_m1\":{},\"graph_m16\":{},\"dflash_stats\":{{\"accepted\":{},\"proposed\":{},\"steps\":{}}},\"prefix_cache\":{{\"entries\":{},\"hits\":{},\"misses\":{},\"saved_tokens\":{},\"evictions\":{},\"used_bytes\":{},\"capacity_bytes\":{}}}}}",
                json_escape(model_name), eng.max_seq, eng.max_slots, active_s, queued_r, total_r,
                eng.vision.is_some(), eng.vision_mode_str(), eng.host_embed,
                eng.has_dflash, eng.graph_m1_ok, eng.graph_m16_ok,
                da, dp, ds, pm.entries, pm.hits, pm.misses, pm.saved_tokens, pm.evictions, pm.used_bytes, pm.capacity_bytes
            );
            return write_json(&mut stream, "200 OK", &js);
        }
        if method == "GET" && path == "/v1/models" {
            let js = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"lucy-engine\",\"capabilities\":{{\"vision\":{}}}}}]}}",
                json_escape(model_name), eng.vision.is_some()
            );
            return write_json(&mut stream, "200 OK", &js);
        }
        if method == "GET" && path == "/api/version" {
            return compat_api::write_json_ok(&mut stream, compat_api::ollama_version_json());
        }
        if method == "GET" && path == "/api/tags" {
            return compat_api::write_json_ok(&mut stream, &compat_api::ollama_tags_json(model_name, eng.vision.is_some()));
        }
        if method == "POST" && path == "/api/show" {
            return compat_api::write_json_ok(&mut stream, &compat_api::ollama_show_json(model_name, eng.max_seq, eng.vision.is_some()));
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ApiStyle { OpenAi, Anthropic, OllamaChat, OllamaGenerate }
        let api_style = if method == "POST" && path == "/v1/chat/completions" {
            Some(ApiStyle::OpenAi)
        } else if method == "POST" && path == "/v1/messages" {
            Some(ApiStyle::Anthropic)
        } else if method == "POST" && path == "/api/chat" {
            Some(ApiStyle::OllamaChat)
        } else if method == "POST" && path == "/api/generate" {
            Some(ApiStyle::OllamaGenerate)
        } else {
            None
        };
        if let Some(style) = api_style {
            let eff_body = match style {
                ApiStyle::OpenAi => body,
                ApiStyle::Anthropic => match compat_api::anthropic_to_openai_json(&body, model_name) {
                    Ok((oai, _, _)) => oai,
                    Err(e) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))),
                },
                ApiStyle::OllamaChat => match compat_api::ollama_to_openai_json(&body, model_name, false) {
                    Ok((oai, _, _)) => oai,
                    Err(e) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))),
                },
                ApiStyle::OllamaGenerate => match compat_api::ollama_to_openai_json(&body, model_name, true) {
                    Ok((oai, _, _)) => oai,
                    Err(e) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))),
                },
            };
            let req = match parse_muse_openai_request(&eff_body, model_name) {
                Ok(r) => r,
                Err(e) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))),
            };
            let mut img_tok_counts: Vec<usize> = Vec::with_capacity(req.images.len());
            let mut img_hashes: Vec<u64> = Vec::with_capacity(req.images.len());
            let mut vis_embeds: Vec<u16> = Vec::new();
            if !req.images.is_empty() {
                let vis = match eng.vision.as_ref() {
                    Some(v) => v,
                    None => return write_json(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"Muse-Glimmer 비전 타워가 로드되지 않았습니다 (model-00004-of-00004.safetensors 필요)\"}}"),
                };
                for src in &req.images {
                    match vis.encode_image_source(src) {
                        Ok(enc) => {
                            img_tok_counts.push(enc.num_tokens);
                            img_hashes.push(enc.hash);
                            vis_embeds.extend_from_slice(&enc.embeds_f16);
                        }
                        Err(e) => return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"이미지 인코딩 오류: {}\"}}}}", json_escape(&e))),
                    }
                }
            }
            let (ids, vis_spans) = if req.images.is_empty() {
                let formatted = format_muse_glimmer_chat(
                    &req.messages,
                    req.enable_thinking,
                    req.reasoning_effort.as_deref(),
                    req.json_schema.as_deref(),
                );
                (eng.tok.encode(&formatted), Vec::new())
            } else {
                encode_muse_glimmer_chat_mm(
                    &eng.tok,
                    &req.messages,
                    &img_tok_counts,
                    &img_hashes,
                    req.enable_thinking,
                    req.reasoning_effort.as_deref(),
                    req.json_schema.as_deref(),
                )
            };
            let n_img_toks = ids.iter().filter(|&&t| t == crate::muse_glimmer_vision::MG_IMAGE_PATCH_ID).count();
            if n_img_toks * MG_H != vis_embeds.len() {
                return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"이미지 토큰({})과 임베딩 행({}) 불일치\"}}}}", n_img_toks, vis_embeds.len() / MG_H));
            }
            if ids.is_empty() || ids.len() >= eng.max_seq {
                return write_json(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"prompt len {} >= max_seq {}\"}}}}", ids.len(), eng.max_seq));
            }
            let prompt_len_in = ids.len();
            let sp = SamplingParams {
                temperature: req.temperature,
                top_p: req.top_p,
                top_k: req.top_k,
                seed: req.seed,
            };
            let (rx, cancel) = match eng.submit_mm(ids, Arc::new(vis_embeds), vis_spans, req.max_tokens, sp, req.min_p, req.stop.clone()) {
                Ok(x) => x,
                Err(e) => return write_json(&mut stream, "503 Service Unavailable", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))),
            };
            let seq_id = req_seq.fetch_add(1, Ordering::Relaxed);
            let cid = if style == ApiStyle::Anthropic { format!("msg_mg_{}", seq_id) } else { format!("chatcmpl-mg-{}", seq_id) };
            let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let mut splitter = MuseAtemSplitter::new(!req.enable_thinking);
            let mut stop_m = NemoStopMatcher::new(req.stop.clone());
            let mut utf8_pend: Vec<u8> = Vec::new();

            if req.stream {
                match style {
                    ApiStyle::OpenAi => {
                        write_sse_headers(&mut stream)?;
                        let init_ev = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                            cid, created, json_escape(&req.model)
                        );
                        if stream.write_all(init_ev.as_bytes()).is_err() {
                            cancel.store(true, Ordering::Release);
                            return Ok(());
                        }
                        let _ = stream.flush();
                        while let Ok(ev) = rx.recv() {
                            match ev {
                                StreamEv::Token(tid) => {
                                    let mut piece = String::new();
                                    eng.tok.decode_token_incremental(tid, true, &mut utf8_pend, &mut piece);
                                    for ch in splitter.push_token(tid, &piece) {
                                        let (field, text) = match ch {
                                            MuseSplitChunk::Reasoning(t) => ("reasoning_content", t),
                                            MuseSplitChunk::Content(t) => {
                                                let (emit, _) = stop_m.push(&t);
                                                ("content", emit)
                                            }
                                        };
                                        if text.is_empty() { continue; }
                                        let line = format!(
                                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{}\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            cid, created, json_escape(&req.model), field, json_escape(&text)
                                        );
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                }
                                StreamEv::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                                    let rem = stop_m.flush();
                                    if !rem.is_empty() {
                                        let line = format!(
                                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            cid, created, json_escape(&req.model), json_escape(&rem)
                                        );
                                        let _ = stream.write_all(line.as_bytes());
                                    }
                                    let fin = format!(
                                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                                        cid, created, json_escape(&req.model), finish_reason,
                                        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
                                    );
                                    let _ = stream.write_all(fin.as_bytes());
                                    let _ = stream.flush();
                                    break;
                                }
                                StreamEv::Error(err) => {
                                    let eev = format!("data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n", json_escape(&err));
                                    let _ = stream.write_all(eev.as_bytes());
                                    let _ = stream.flush();
                                    break;
                                }
                            }
                        }
                        return Ok(());
                    }
                    ApiStyle::Anthropic => {
                        let mut aw = compat_api::AnthropicSseWriter::new();
                        if aw.write_headers_and_start(&mut stream, &cid, &req.model, prompt_len_in).is_err() {
                            cancel.store(true, Ordering::Release);
                            return Ok(());
                        }
                        while let Ok(ev) = rx.recv() {
                            match ev {
                                StreamEv::Token(tid) => {
                                    let mut piece = String::new();
                                    eng.tok.decode_token_incremental(tid, true, &mut utf8_pend, &mut piece);
                                    for ch in splitter.push_token(tid, &piece) {
                                        let r = match ch {
                                            MuseSplitChunk::Reasoning(t) => aw.write_thinking(&mut stream, &t),
                                            MuseSplitChunk::Content(t) => {
                                                let (emit, _) = stop_m.push(&t);
                                                aw.write_text(&mut stream, &emit)
                                            }
                                        };
                                        if r.is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                    }
                                }
                                StreamEv::Done { completion_tokens, finish_reason, .. } => {
                                    let rem = stop_m.flush();
                                    if !rem.is_empty() {
                                        let _ = aw.write_text(&mut stream, &rem);
                                    }
                                    let _ = aw.finish(&mut stream, finish_reason, completion_tokens);
                                    return Ok(());
                                }
                                StreamEv::Error(err) => {
                                    let _ = aw.write_error(&mut stream, &err);
                                    return Ok(());
                                }
                            }
                        }
                        let _ = aw.write_error(&mut stream, "worker stream terminated without completion");
                        return Ok(());
                    }
                    ApiStyle::OllamaChat | ApiStyle::OllamaGenerate => {
                        let is_gen = style == ApiStyle::OllamaGenerate;
                        if compat_api::write_ollama_ndjson_headers(&mut stream).is_err() {
                            cancel.store(true, Ordering::Release);
                            return Ok(());
                        }
                        while let Ok(ev) = rx.recv() {
                            match ev {
                                StreamEv::Token(tid) => {
                                    let mut piece = String::new();
                                    eng.tok.decode_token_incremental(tid, true, &mut utf8_pend, &mut piece);
                                    for ch in splitter.push_token(tid, &piece) {
                                        let line = match ch {
                                            MuseSplitChunk::Reasoning(t) => {
                                                if t.is_empty() { continue; }
                                                compat_api::format_ollama_chunk(&req.model, is_gen, "", &t, false, 0, 0)
                                            }
                                            MuseSplitChunk::Content(t) => {
                                                let (emit, _) = stop_m.push(&t);
                                                if emit.is_empty() { continue; }
                                                compat_api::format_ollama_chunk(&req.model, is_gen, &emit, "", false, 0, 0)
                                            }
                                        };
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                }
                                StreamEv::Done { prompt_tokens, completion_tokens, .. } => {
                                    let rem = stop_m.flush();
                                    let fin = compat_api::format_ollama_chunk(&req.model, is_gen, &rem, "", true, prompt_tokens, completion_tokens);
                                    let _ = stream.write_all(fin.as_bytes());
                                    let _ = stream.flush();
                                    return Ok(());
                                }
                                StreamEv::Error(err) => {
                                    let eline = compat_api::format_ollama_error(&err);
                                    let _ = stream.write_all(eline.as_bytes());
                                    let _ = stream.flush();
                                    return Ok(());
                                }
                            }
                        }
                        let eline = compat_api::format_ollama_error("worker stream terminated without completion");
                        let _ = stream.write_all(eline.as_bytes());
                        let _ = stream.flush();
                        return Ok(());
                    }
                }
            }

            // Non-streaming
            let mut full_content = String::new();
            let mut full_reason = String::new();
            let mut ptoks = 0usize;
            let mut ctoks = 0usize;
            let mut freason = "stop";
            let mut saw_done = false;
            while let Ok(ev) = rx.recv() {
                match ev {
                    StreamEv::Token(tid) => {
                        let mut piece = String::new();
                        eng.tok.decode_token_incremental(tid, true, &mut utf8_pend, &mut piece);
                        for ch in splitter.push_token(tid, &piece) {
                            match ch {
                                MuseSplitChunk::Reasoning(t) => full_reason.push_str(&t),
                                MuseSplitChunk::Content(t) => {
                                    let (emit, _) = stop_m.push(&t);
                                    full_content.push_str(&emit);
                                }
                            }
                        }
                    }
                    StreamEv::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                        full_content.push_str(&stop_m.flush());
                        ptoks = prompt_tokens;
                        ctoks = completion_tokens;
                        freason = finish_reason;
                        saw_done = true;
                        break;
                    }
                    StreamEv::Error(err) => {
                        return write_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&err)));
                    }
                }
            }
            if !saw_done {
                return write_json(&mut stream, "500 Internal Server Error", "{\"error\":{\"message\":\"worker stream terminated without completion\"}}");
            }
            return match style {
                ApiStyle::OpenAi => {
                    let rfield = if full_reason.is_empty() {
                        String::new()
                    } else {
                        format!(",\"reasoning_content\":\"{}\"", json_escape(&full_reason))
                    };
                    let js = format!(
                        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        cid, created, json_escape(&req.model), json_escape(&full_content), rfield, freason,
                        ptoks, ctoks, ptoks + ctoks
                    );
                    write_json(&mut stream, "200 OK", &js)
                }
                ApiStyle::Anthropic => {
                    let js = compat_api::format_anthropic_nonstream(&cid, &req.model, &full_reason, &full_content, freason, ptoks, ctoks);
                    write_json(&mut stream, "200 OK", &js)
                }
                ApiStyle::OllamaChat | ApiStyle::OllamaGenerate => {
                    let js = compat_api::format_ollama_chunk(&req.model, style == ApiStyle::OllamaGenerate, &full_content, &full_reason, true, ptoks, ctoks);
                    write_json(&mut stream, "200 OK", js.trim_end())
                }
            };
        }
        write_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}")
    }

    pub fn run_generate(model_dir: &str, gpu_spec: &str, max_new: usize, prompt_txt: &str) -> Result<(), String> {
        let gpus = parse_gpu_ids_tp124(gpu_spec)?;
        let eng = MuseTp4Engine::start(Path::new(model_dir), gpus, 8192)?;
        let msgs = vec![ChatMessage { role: "user".into(), content: prompt_txt.into() }];
        let formatted = format_muse_glimmer_chat(&msgs, false, Some("low"), None);
        let ids = eng.tok.encode(&formatted);
        eprintln!("[Muse-Glimmer GEN] prompt_tokens={} max_new={} dflash2={}", ids.len(), max_new, eng.has_dflash);
        let t0 = Instant::now();
        let (rx, _cancel) = eng.submit(ids, max_new, SamplingParams { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 42 }, 0.0, vec![])?;
        let mut tok_ids = Vec::new();
        let mut ttft_ms = 0.0f64;
        let mut da = 0usize;
        let mut dp = 0usize;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEv::Token(tid) => {
                    if tok_ids.is_empty() { ttft_ms = t0.elapsed().as_secs_f64() * 1000.0; }
                    tok_ids.push(tid);
                }
                StreamEv::Done { draft_accepted, draft_proposed, .. } => {
                    da = draft_accepted;
                    dp = draft_proposed;
                    break;
                }
                StreamEv::Error(e) => return Err(e),
            }
        }
        let tot_s = t0.elapsed().as_secs_f64();
        let text = eng.tok.decode(&tok_ids, true);
        println!("=== OUTPUT ({} tokens, {:.2} tok/s, TTFT={:.1}ms, draft_acc={}/{}) ===", tok_ids.len(), (tok_ids.len() as f64) / tot_s.max(1e-6), ttft_ms, da, dp);
        println!("{}", text);
        println!("TOKEN_IDS={:?}", &tok_ids[..tok_ids.len().min(32)]);
        Ok(())
    }

    pub fn run_serve(model_dir: &str, gpu_spec: &str, bind_addr: &str, max_seq: usize, model_name: &str) -> Result<(), String> {
        let gpus = parse_gpu_ids_tp124(gpu_spec)?;
        let eng = Arc::new(MuseTp4Engine::start(Path::new(model_dir), gpus, max_seq)?);
        let listener = TcpListener::bind(bind_addr).map_err(|e| format!("바인드 실패 ({}): {}", bind_addr, e))?;
        let req_seq = Arc::new(AtomicU64::new(1));
        let active_conns = Arc::new(AtomicUsize::new(0));
        let mname = Arc::new(model_name.to_string());
        eprintln!("[Muse-Glimmer-1.5-30B HTTP] http://{} 대기 중 (model={}, max_seq={}, dflash2={})", bind_addr, model_name, max_seq, eng.has_dflash);
        for conn in listener.incoming() {
            let stream = match conn { Ok(s) => s, Err(_) => continue };
            let _ = stream.set_nodelay(true);
            let prev = active_conns.fetch_add(1, Ordering::AcqRel);
            if prev >= MAX_HTTP_CONNS {
                active_conns.fetch_sub(1, Ordering::AcqRel);
                let mut s = stream;
                let _ = write_json(&mut s, "503 Service Unavailable", "{\"error\":\"too many connections\"}");
                continue;
            }
            let guard = ConnGuard(Arc::clone(&active_conns));
            let eng_c = Arc::clone(&eng);
            let seq_c = Arc::clone(&req_seq);
            let mn_c = Arc::clone(&mname);
            if let Err(e) = std::thread::Builder::new().name("mg-http".into()).spawn(move || {
                let _g = guard;
                let _ = handle_http_conn(stream, &eng_c, &seq_c, &mn_c);
            }) {
                eprintln!("[WARN][Muse HTTP] thread spawn failed: {}", e);
            }
        }
        Ok(())
    }
}

pub fn run_muse_glimmer_generate_cli(model_dir: &str, gpu_spec: &str, max_new: usize, prompt: &str) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    { cuda_rt::run_generate(model_dir, gpu_spec, max_new, prompt) }
    #[cfg(not(feature = "cuda"))]
    { let _ = (model_dir, gpu_spec, max_new, prompt); Err("CUDA 기능(--features cuda) 없이 빌드됨".into()) }
}

pub fn run_muse_glimmer_serve_cli(model_dir: &str, gpu_spec: &str, bind_addr: &str, max_seq: usize, model_name: &str) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    { cuda_rt::run_serve(model_dir, gpu_spec, bind_addr, max_seq, model_name) }
    #[cfg(not(feature = "cuda"))]
    { let _ = (model_dir, gpu_spec, bind_addr, max_seq, model_name); Err("CUDA 기능(--features cuda) 없이 빌드됨".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repack_fq4_roundtrip_exact() {
        let k_full = 256usize;
        let mut q_orig = [0u8; 256];
        for i in 0..256 { q_orig[i] = (i % 16) as u8; }
        let mut packed = vec![0u8; 128];
        for i in 0..128 {
            packed[i] = q_orig[2 * i] | (q_orig[2 * i + 1] << 4);
        }
        let sc = vec![f32_to_f16(0.125)];
        let off = vec![f32_to_f16(-7.5)];
        // Slice second half col_start=128, k_cols=128 (like TP4 mlp.down_proj rank 1!)
        let (qw, wm) = repack_fq4_slice(&packed, &sc, &off, k_full, 0, 1, 128, 128).unwrap();
        assert_eq!(qw.len(), 16);
        assert_eq!(wm.len(), 1);
        let sc_out = f16_to_f32((wm[0] & 0xffff) as u16);
        let bias_out = f16_to_f32((wm[0] >> 16) as u16);
        assert!((sc_out - 0.125).abs() < 1e-6);
        assert!((bias_out - (0.125 * -7.5)).abs() < 1e-4);
        for p in 0..16 {
            let b = qw[p].to_le_bytes();
            for j in 0..4 {
                let lo = b[j] & 0x0f;
                let hi = b[j] >> 4;
                assert_eq!(lo, q_orig[128 + p * 8 + j]);
                assert_eq!(hi, q_orig[128 + p * 8 + 4 + j]);
            }
        }
    }

    #[test]
    fn test_atem_splitter_and_chat_format() {
        let msgs = vec![ChatMessage { role: "user".into(), content: "Hello <|eot|>".into() }];
        let s_nothink = format_muse_glimmer_chat(&msgs, false, Some("low"), None);
        assert!(s_nothink.ends_with("<|start|>assistant to=user<|message|>"));
        assert!(!s_nothink.contains("Hello <|eot|>"));
        let mut sp = MuseAtemSplitter::new(false);
        assert!(sp.push_token(1, " to=self").is_empty());
        assert!(sp.push_token(MG_MSG_ID, "").is_empty());
        assert_eq!(sp.push_token(2, "think"), vec![MuseSplitChunk::Reasoning("think".into())]);
        assert!(sp.push_token(MG_EOM_ID, "").is_empty());
        assert!(sp.push_token(MG_START_ID, "").is_empty());
        assert!(sp.push_token(3, "assistant to=user").is_empty());
        assert!(sp.push_token(MG_MSG_ID, "").is_empty());
        assert_eq!(sp.push_token(4, "answer"), vec![MuseSplitChunk::Content("answer".into())]);
    }

    #[test]
    fn test_parse_muse_request_thinking_and_schema() {
        let body = r#"{"model":"mg","messages":[{"role":"user","content":"hi"}],"max_tokens":256,"temperature":0.0,"stream":true,"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}"#;
        let req = parse_muse_openai_request(body, "def").unwrap();
        assert!(!req.enable_thinking);
        assert_eq!(req.max_tokens, 256);
        assert!(req.stream);
        assert_eq!(req.json_schema.as_deref(), Some("{\"type\":\"object\"}"));
    }

    #[test]
    fn test_parse_muse_json_guards() {
        let deep = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"extra\":{}{}}}",
            "[".repeat(70), "]".repeat(70));
        assert!(parse_muse_openai_request(&deep, "m").is_err());
        assert!(parse_muse_openai_request("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"x\":}", "m").is_err());
        assert!(parse_muse_openai_request("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]} trailing", "m").is_err());
    }

    #[test]
    fn test_parse_gpu_ids_tp124() {
        assert_eq!(parse_gpu_ids_tp124("4").unwrap(), vec![4]);
        assert_eq!(parse_gpu_ids_tp124("4, 5").unwrap(), vec![4, 5]);
        assert_eq!(parse_gpu_ids_tp124("4,5,6,7").unwrap(), vec![4, 5, 6, 7]);
        assert!(parse_gpu_ids_tp124("").is_err());
        assert!(parse_gpu_ids_tp124("0,1,2").is_err());
        assert!(parse_gpu_ids_tp124("4,4").is_err());
        assert!(parse_gpu_ids_tp124("-1").is_err());
    }

    #[test]
    fn test_f16_lut_and_sum_parity() {
        let lut = f16_to_f32_lut();
        for &v in &[0.0f32, -0.0f32, 1.0, -1.0, 0.5, 3.25, -12.5, 100.0, 0.0001] {
            let h = f32_to_f16_bits(v);
            let back = lut[h as usize];
            assert!((back - v).abs() <= v.abs() * 2e-3 + 1e-4, "v={} back={}", v, back);
        }
        let a = [f32_to_f16_bits(1.25), f32_to_f16_bits(-2.5)];
        let b = [f32_to_f16_bits(0.75), f32_to_f16_bits(4.0)];
        let c = [f32_to_f16_bits(2.0), f32_to_f16_bits(1.5)];
        let d = [f32_to_f16_bits(-0.5), f32_to_f16_bits(-1.0)];
        let mut dst = [0u16; 2];
        sum_f16_slices_into(&[&a, &b, &c, &d], &mut dst, 0, 2);
        assert!((lut[dst[0] as usize] - 3.5).abs() < 1e-2);
        assert!((lut[dst[1] as usize] - 2.0).abs() < 1e-2);
    }

    #[test]
    fn test_build_filtered_probs_matches_serve_http_dist() {
        let cands = vec![
            (10, 5.2f32), (20, 4.7), (30, 4.1), (40, 2.8), (50, f32::NAN), (60, f32::INFINITY),
            (70, -1.0), (80, f32::NEG_INFINITY),
        ];
        let sp = crate::serve_http::SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 4, seed: 42 };
        let a = build_filtered_probs(&cands, &sp, 0.0);
        let b = crate::serve_http::build_candidate_dist(&cands, &sp);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.0, y.0);
            assert!((x.1 - y.1).abs() < 1e-6, "prob mismatch: {:?} vs {:?}", x, y);
        }
    }

    #[test]
    fn test_lossless_dflash_rejection_marginal_distribution() {
        let sp = crate::serve_http::SamplingParams { temperature: 0.8, top_p: 1.0, top_k: 0, seed: 1 };
        let cands = vec![(10, 2.0f32), (20, 1.2f32), (30, 0.5f32), (40, -0.1f32)];
        let exact = build_filtered_probs(&cands, &sp, 0.0);
        let cands_per_pos = vec![cands.clone(), cands.clone()];
        let drafts = [20i32];
        let mut counts = [0usize; 4];
        let n = 40_000usize;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..n {
            let (n_acc, bonus) = verify_deterministic_draft_rejection(&drafts, &cands_per_pos, &sp, 0.0, 10, &mut rng);
            let emitted0 = if n_acc >= 1 { drafts[0] } else { bonus };
            match emitted0 {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                40 => counts[3] += 1,
                _ => panic!("unexpected token {}", emitted0),
            }
        }
        for (i, &(tid, p_true)) in exact.iter().enumerate() {
            let emp = counts[i] as f32 / n as f32;
            assert!((emp - p_true).abs() < 0.015, "tid={} emp={} true={}", tid, emp, p_true);
        }
    }

    #[test]
    fn test_host_fq4_embed_matches_gpu_formula() {
        let h = 256usize;
        let vocab = 2usize;
        let mut packed = vec![0u8; vocab * (h / 2)];
        for (idx, b) in packed.iter_mut().enumerate() {
            *b = ((idx * 7 + 3) & 0xFF) as u8;
        }
        let scale = vec![f32_to_f16(0.25), f32_to_f16(0.5)];
        let offset = vec![f32_to_f16(-4.0), f32_to_f16(-2.0)];
        let (qw, wm) = repack_fq4_slice(&packed, &scale, &offset, h, 0, vocab, 0, h).unwrap();
        let raw = deq_host_fq4_embed_rows(&qw, &wm, vocab, h, &[0, 1], MG_RMS_EPS, false);
        let nrm = deq_host_fq4_embed_rows(&qw, &wm, vocab, h, &[0, 1], MG_RMS_EPS, true);
        assert_eq!(raw.len(), 2 * h);
        for r in 0..2 {
            let sc = f16_to_f32(scale[r]);
            let bias = f16_to_f32(f32_to_f16(sc * f16_to_f32(offset[r])));
            let mut sq = 0.0f32;
            for c in 0..h {
                let byte = packed[r * (h / 2) + (c / 2)];
                let q = if (c & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                let expect = f32_to_f16((q as f32) * sc + bias);
                assert_eq!(raw[r * h + c], expect, "raw mismatch r={} c={}", r, c);
                let wf = f16_to_f32(expect);
                sq += wf * wf;
            }
            let inv = 1.0f32 / (sq / (h as f32) + MG_RMS_EPS).sqrt();
            for c in 0..h {
                let exp_n = f32_to_f16(f16_to_f32(raw[r * h + c]) * inv);
                assert_eq!(nrm[r * h + c], exp_n, "norm mismatch r={} c={}", r, c);
            }
        }
    }

    #[test]
    fn test_top64_top_p_boundary_falls_back_losslessly() {
        let cands = vec![vec![(0i32, 0.0f32), (1i32, -1.0986123085021973f32)]];
        let sum_exp = vec![1.3333333730697632f32];
        let sp = crate::serve_http::SamplingParams { temperature: 1.0, top_p: 0.75, top_k: 0, seed: 42 };
        assert!(
            try_exact_top64_probs_from_sum_exp(&cands, &sum_exp, &sp).is_none(),
            "top_p boundary within 1e-4 must fall back to full vocab"
        );
    }

    #[test]
    fn test_exact_top64_sum_exp_matches_full_vocab_lossless() {
        let tp = 4usize;
        let v_rank = 256usize;
        let temp = 0.7f32;
        let sp = crate::serve_http::SamplingParams { temperature: temp, top_p: 0.95, top_k: 0, seed: 7 };
        let mut full = Vec::with_capacity(tp * v_rank);
        let mut rank_cands = Vec::with_capacity(tp);
        let mut rank_se = Vec::with_capacity(tp);
        for r in 0..tp {
            let mut shard = Vec::with_capacity(v_rank);
            for j in 0..v_rank {
                let gid = (r * v_rank + j) as i32;
                let v = if r == 1 && j == 5 { 9.2f32 }
                    else if r == 2 && j == 11 { 8.4f32 }
                    else if r == 0 && j == 3 { 7.6f32 }
                    else if r == 3 && j == 9 { 6.8f32 }
                    else { -4.0 + ((j * 17 + r * 31) % 50) as f32 * 0.08 };
                shard.push((gid, v));
                full.push((gid, v));
            }
            let rmax = shard.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
            let se: f64 = shard.iter().map(|x| (((x.1 - rmax) as f64) / (temp as f64)).exp()).sum();
            rank_se.push(se as f32);
            shard.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            shard.truncate(64);
            rank_cands.push(shard);
        }
        let fast = try_exact_top64_probs_from_sum_exp(&rank_cands, &rank_se, &sp).expect("must cover top_p=0.95");
        let ref_p = build_filtered_probs(&full, &sp, 0.0);
        assert_eq!(fast.len(), ref_p.len());
        for (a, b) in fast.iter().zip(ref_p.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-5, "prob mismatch: {:?} vs {:?}", a, b);
        }
    }

    #[test]
    fn test_muse_multimodal_parse_and_prefix_cache_isolation() {
        let body = r#"{"model":"mg","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}},{"type":"text","text":"describe"}]}]}"#;
        let req = parse_muse_openai_request(body, "def").unwrap();
        assert_eq!(req.images, vec!["data:image/png;base64,AAA".to_string()]);
        assert!(req.messages[0].content.contains("\x1EIMG0\x1Fdescribe"));
        let mut pc = MusePrefixCache::new(1024 * 1024);
        let toks: Vec<i32> = (0..32).collect();
        pc.insert(toks.clone(), vec![(5, 0x1111)], true, vec![vec![1u8; 64]]);
        let mut q = toks.clone();
        q.push(99);
        assert!(pc.lookup_longest(&q, &[(5, 0x1111)], true).is_some());
        assert!(pc.lookup_longest(&q, &[(5, 0x2222)], true).is_none());
    }
}
