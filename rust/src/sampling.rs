//! Unified sampling and mathematically lossless speculative rejection verification.
//!
//! Shared across all model backends (`serve_http`, `muse_glimmer_tp4`, `nemochonk_tp4`,
//! `fn_qwen4_tp4`, `qwen4_35b_tp2`) so temperature / top-k / top-p / min-p filtering and
//! rejection verification stay bit-consistent with zero per-model duplication.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 64,
            seed: 0,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6 || self.top_k == 1
    }
}

#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn next_f32_01(rng_state: &mut u64) -> f32 {
    (((splitmix64(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

pub fn build_candidate_dist(cands: &[(i32, f32)], params: &SamplingParams) -> Vec<(i32, f32)> {
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    let mut list: Vec<(i32, f32)> = cands.iter().copied().filter(|(_, v)| v.is_finite()).collect();
    if list.is_empty() {
        return vec![(cands[0].0, 1.0)];
    }
    list.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    if params.is_greedy() {
        return vec![(list[0].0, 1.0)];
    }
    let k = if params.top_k == 0 {
        list.len()
    } else {
        params.top_k.min(list.len())
    };
    list.truncate(k);

    let temp = params.temperature.max(1e-5);
    let max_l = list[0].1;
    let mut probs: Vec<(i32, f32)> = Vec::with_capacity(list.len());
    let mut sum_p = 0.0f32;
    for (id, l) in list {
        let p = ((l - max_l) / temp).exp();
        probs.push((id, p));
        sum_p += p;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return vec![(probs[0].0, 1.0)];
    }
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    let top_p = params.top_p.clamp(0.0, 1.0);
    let mut kept = probs.len();
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        kept = 0;
        for (_, p) in &probs {
            cum += *p;
            kept += 1;
            if cum >= top_p {
                break;
            }
        }
        kept = kept.max(1);
    }
    probs.truncate(kept);
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total > 0.0 && total.is_finite() {
        for (_, p) in &mut probs {
            *p /= total;
        }
    } else {
        return vec![(probs[0].0, 1.0)];
    }
    probs
}

pub fn sample_from_dist(dist: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    if dist.is_empty() {
        return 0;
    }
    if dist.len() == 1 {
        return dist[0].0;
    }
    let total: f32 = dist.iter().map(|(_, p)| *p).sum();
    let mut target = next_f32_01(rng_state) * total;
    for &(id, p) in dist {
        if target <= p {
            return id;
        }
        target -= p;
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

pub fn sample_from_candidates(
    cands: &[(i32, f32)],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    let dist = build_candidate_dist(cands, params);
    sample_from_dist(&dist, rng_state)
}

#[inline]
fn dist_prob(dist: &[(i32, f32)], id: i32) -> f32 {
    for &(tid, p) in dist {
        if tid == id {
            return p;
        }
    }
    0.0
}

/// Exact mathematically lossless speculative rejection sampling for stochastic drafters.
pub fn verify_speculative_sampling(
    drafts: &[i64],
    draft_dists: &[Vec<(i32, f32)>],
    target_dists: &[Vec<(i32, f32)>],
    rng_state: &mut u64,
) -> (usize, i32) {
    if target_dists.is_empty() {
        return (0, 0);
    }
    let k = drafts
        .len()
        .min(draft_dists.len())
        .min(target_dists.len().saturating_sub(1));
    for j in 0..k {
        let x = drafts[j] as i32;
        let px = dist_prob(&target_dists[j], x);
        let qx = dist_prob(&draft_dists[j], x);
        let accept = if px > 0.0 && qx > 0.0 {
            if px >= qx {
                true
            } else {
                let u = next_f32_01(rng_state);
                u * qx <= px
            }
        } else {
            false
        };
        if !accept {
            let mut res: Vec<(i32, f32)> = Vec::with_capacity(target_dists[j].len());
            let mut sum_r = 0.0f32;
            for &(v, pv) in &target_dists[j] {
                let qv = dist_prob(&draft_dists[j], v);
                let rv = (pv - qv).max(0.0);
                if rv > 0.0 {
                    res.push((v, rv));
                    sum_r += rv;
                }
            }
            let tok = if sum_r > 0.0 && sum_r.is_finite() {
                for (_, rv) in &mut res {
                    *rv /= sum_r;
                }
                sample_from_dist(&res, rng_state)
            } else {
                sample_from_dist(&target_dists[j], rng_state)
            };
            return (j, tok);
        }
    }
    let bonus = sample_from_dist(&target_dists[k], rng_state);
    (k, bonus)
}

pub const MIN_SAMPLING_TEMP: f32 = 1e-5;

/// Single canonical `min_p` logit cutoff shared across normal decoding, Top-64 coverage,
/// and speculative verification so every path yields identical candidate sets.
#[inline]
pub fn min_p_logit_threshold(max_logit: f32, temperature: f32, min_p: f32) -> Option<f32> {
    if !(min_p > 0.0 && min_p.is_finite() && max_logit.is_finite()) {
        return None;
    }
    let t = temperature.max(MIN_SAMPLING_TEMP);
    let th = max_logit + min_p.clamp(1e-9, 1.0).ln() * t;
    th.is_finite().then_some(th)
}

/// Retain candidates satisfying `p_i >= max_p * min_p` (always keeps at least 1 candidate).
pub fn apply_min_p_filter(cands: &[(i32, f32)], temperature: f32, min_p: f32) -> Vec<(i32, f32)> {
    if cands.is_empty() || min_p <= 0.0 {
        return cands.to_vec();
    }
    let max_l = cands
        .iter()
        .filter(|x| !x.1.is_nan())
        .map(|x| x.1)
        .fold(f32::NEG_INFINITY, f32::max);
    let eff_t = if temperature > 1e-6 { temperature } else { 1.0 };
    let min_logit = match min_p_logit_threshold(max_l, eff_t, min_p) {
        Some(th) => th,
        None => return cands.to_vec(),
    };
    let mut kept: Vec<(i32, f32)> = cands
        .iter()
        .copied()
        .filter(|x| !x.1.is_nan() && x.1 >= min_logit)
        .collect();
    if kept.is_empty() {
        kept.push(cands[0]);
    }
    kept
}

/// Build normalized filtered target distribution `(token_id, prob)` applying `min_p` + `top_k` + `top_p`.
pub fn build_filtered_probs(
    cands: &[(i32, f32)],
    sampling: &SamplingParams,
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
    if let Some(min_logit) = min_p_logit_threshold(v[0].1, sampling.temperature, min_p) {
        let mut kept = 1usize;
        while kept < v.len() && v[kept].1 >= min_logit {
            kept += 1;
        }
        v.truncate(kept);
    }
    build_candidate_dist(&v, sampling)
}

pub fn sample_from_prob_slice(probs: &[(i32, f32)], fallback: i32, rng: &mut u64) -> i32 {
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
    let target = (next_f32_01(rng) as f64) * total;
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
/// using per-rank Top-64 candidates and GPU FP64 `sum_exp` (4 B/row D2H instead of full vocab).
/// Returns `Some(probs)` ONLY when the guaranteed-complete prefix (`val > floor_logit`) covers `top_p`,
/// otherwise returns `None` to trigger exact full-vocab D2H fallback.
pub fn try_exact_top64_probs_from_sum_exp(
    rank_cands: &[Vec<(i32, f32)>],
    rank_sum_exp: &[f32],
    sampling: &SamplingParams,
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
                if val > rmax {
                    rmax = val;
                }
                if val < rmin {
                    rmin = val;
                }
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

/// Exact mathematically lossless rejection sampling from precomputed target probability slices
/// for deterministic draft proposals (`q(d_i) = 1`).
pub fn verify_deterministic_draft_rejection_from_probs(
    drafts: &[i32],
    probs_per_pos: &[Vec<(i32, f32)>],
    fallback_tok: i32,
    rng: &mut u64,
) -> (usize, i32) {
    if probs_per_pos.is_empty() {
        return (0, fallback_tok);
    }
    let k = drafts.len().min(probs_per_pos.len().saturating_sub(1));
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
        let p_d = if total_p > 0.0 {
            (p_d_raw / total_p).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = next_f32_01(rng) as f64;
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

/// Exact mathematically lossless rejection sampling for deterministic draft proposals (`q(d_i) = 1`).
pub fn verify_deterministic_draft_rejection(
    drafts: &[i32],
    cands_per_pos: &[Vec<(i32, f32)>],
    sampling: &SamplingParams,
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

/// Exact full-vocab FP32 sampling applying `min_p` + `top_k` + `top_p`.
pub fn sample_from_full_logits_with_fallback(
    full_logits: &[f32],
    sampling: &SamplingParams,
    min_p: f32,
    empty_fallback: i32,
    rng_state: &mut u64,
) -> i32 {
    if full_logits.is_empty() {
        return empty_fallback;
    }
    let mut max_l = f32::NEG_INFINITY;
    let mut best_id = 0i32;
    for (i, &v) in full_logits.iter().enumerate() {
        if !v.is_nan() && (v > max_l || (v == max_l && (i as i32) < best_id)) {
            max_l = v;
            best_id = i as i32;
        }
    }
    if sampling.is_greedy() || !max_l.is_finite() {
        return best_id;
    }
    let min_logit = min_p_logit_threshold(max_l, sampling.temperature, min_p)
        .unwrap_or(f32::NEG_INFINITY);
    let mut cands: Vec<(i32, f32)> = Vec::new();
    for (i, &v) in full_logits.iter().enumerate() {
        if !v.is_nan() && v >= min_logit {
            cands.push((i as i32, v));
        }
    }
    if cands.is_empty() {
        return best_id;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if sampling.top_k > 0 && cands.len() > sampling.top_k {
        cands.truncate(sampling.top_k);
    }
    sample_from_candidates(&cands, sampling, rng_state)
}

/// Exact full-vocab FP32 sampling applying `min_p` + `top_k` + `top_p` (fallback token `0` on empty input).
pub fn sample_from_full_logits(
    full_logits: &[f32],
    sampling: &SamplingParams,
    min_p: f32,
    rng_state: &mut u64,
) -> i32 {
    sample_from_full_logits_with_fallback(full_logits, sampling, min_p, 0, rng_state)
}

/// Deterministically certifies whether per-rank Top-64 shards capture 100% of tokens passing `min_p`.
pub fn min_p_top64_covers(
    shards: &[Vec<(i32, f32)>],
    vocab_local: usize,
    temperature: f32,
    min_p: f32,
) -> Option<f32> {
    if shards.is_empty() || vocab_local == 0 {
        return None;
    }
    if !(min_p > 0.0 && min_p.is_finite() && temperature > 0.0 && temperature.is_finite()) {
        return None;
    }
    let mut max_l = f32::NEG_INFINITY;
    for sh in shards {
        for &(id, v) in sh {
            if id < 0 || v.is_nan() {
                return None;
            }
            if v > max_l {
                max_l = v;
            }
        }
    }
    if !max_l.is_finite() {
        return None;
    }
    let min_logit = min_p_logit_threshold(max_l, temperature, min_p)?;
    let k_expected = vocab_local.min(64);
    for sh in shards {
        if sh.len() != k_expected {
            return None;
        }
        if vocab_local > 64 {
            let shard_min = sh.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            if !(shard_min < min_logit) {
                return None;
            }
        }
    }
    Some(min_logit)
}

/// Bit-exact equivalent to `sample_from_full_logits_with_fallback` once `min_p_top64_covers` succeeds.
pub fn sample_from_top64_with_min_p(
    shards: &[Vec<(i32, f32)>],
    sampling: &SamplingParams,
    min_logit: f32,
    rng_state: &mut u64,
) -> i32 {
    let mut best_id = 0i32;
    let mut max_l = f32::NEG_INFINITY;
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
    for sh in shards {
        for &(id, v) in sh {
            if id < 0 || v.is_nan() {
                continue;
            }
            if v > max_l || (v == max_l && id < best_id) {
                max_l = v;
                best_id = id;
            }
            if v >= min_logit {
                cands.push((id, v));
            }
        }
    }
    if cands.is_empty() {
        return best_id;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if sampling.top_k > 0 && cands.len() > sampling.top_k {
        cands.truncate(sampling.top_k);
    }
    sample_from_candidates(&cands, sampling, rng_state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_min_p_top64_parity_with_full_logits() {
        let mut full = vec![-10.0f32; 512];
        full[7] = 8.0;
        full[135] = 7.4;
        full[260] = 6.9;
        full[400] = 6.5;
        let mut shards = Vec::new();
        for r in 0..4 {
            let base = r * 128;
            let mut sh: Vec<(i32, f32)> = (0..128)
                .map(|i| ((base + i) as i32, full[base + i]))
                .collect();
            sh.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            sh.truncate(64);
            shards.push(sh);
        }
        let sp = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 0,
            seed: 42,
        };
        let min_l = min_p_top64_covers(&shards, 128, sp.temperature, 0.05)
            .expect("sharp distribution must be covered by per-rank top-64");
        let mut r1 = 123456789u64;
        let mut r2 = 123456789u64;
        for _ in 0..200 {
            let t1 = sample_from_full_logits_with_fallback(&full, &sp, 0.05, 0, &mut r1);
            let t2 = sample_from_top64_with_min_p(&shards, &sp, min_l, &mut r2);
            assert_eq!(t1, t2);
        }
    }

    #[test]
    fn test_deterministic_rejection_exact_marginal() {
        let probs = vec![(10, 0.50f32), (20, 0.30), (30, 0.20)];
        let bonus_p = vec![(99, 1.0f32)];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let trials = 120_000usize;
        let mut cnt = std::collections::HashMap::<i32, usize>::new();
        for _ in 0..trials {
            let (acc, tok) = verify_deterministic_draft_rejection_from_probs(
                &[20],
                &[probs.clone(), bonus_p.clone()],
                0,
                &mut rng,
            );
            let emitted = if acc == 1 { 20 } else { tok };
            *cnt.entry(emitted).or_insert(0) += 1;
        }
        for &(id, p) in &probs {
            let emp = (*cnt.get(&id).unwrap_or(&0) as f64) / (trials as f64);
            assert!((emp - p as f64).abs() < 0.006, "id={} emp={} p={}", id, emp, p);
        }
    }

    #[test]
    fn test_empty_prob_slices_never_panic() {
        let mut rng = 7u64;
        assert_eq!(
            verify_deterministic_draft_rejection_from_probs(&[1, 2], &[], 42, &mut rng),
            (0, 42)
        );
        assert_eq!(
            verify_speculative_sampling(&[1, 2], &[], &[], &mut rng),
            (0, 0)
        );
    }

    #[test]
    fn test_ultra_low_temp_min_p_threshold_parity() {
        let sp = SamplingParams {
            temperature: 2e-6,
            top_p: 1.0,
            top_k: 0,
            seed: 42,
        };
        let full = vec![0.0f32, -4e-6, -10.0];
        let cands: Vec<(i32, f32)> = full.iter().enumerate().map(|(i, &v)| (i as i32, v)).collect();
        let probs = build_filtered_probs(&cands, &sp, 0.5);
        assert_eq!(probs.len(), 2, "both tokens survive at unified MIN_SAMPLING_TEMP=1e-5");
        let min_l = min_p_top64_covers(&[cands.clone()], 3, sp.temperature, 0.5).unwrap();
        assert!(-4e-6 >= min_l);
        let mut r1 = 99u64;
        let mut r2 = 99u64;
        for _ in 0..100 {
            let t1 = sample_from_full_logits_with_fallback(&full, &sp, 0.5, 0, &mut r1);
            let t2 = sample_from_top64_with_min_p(&[cands.clone()], &sp, min_l, &mut r2);
            assert_eq!(t1, t2);
        }
    }
}
