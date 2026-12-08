//! 공용 초안 검증기(Strict Greedy vs Relaxed Greedy) 및 N-gram 프롬프트 탐색(`ngram_assist`).

use crate::ffi::V100RelaxCfg;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxConfig {
    pub max_logit_margin: f32,
    pub min_prob_ratio: f32,
    pub top_k: usize,
    pub strict_greedy: bool,
}

impl RelaxConfig {
    /// Strict greedy mode: accept only exact top-1 token matches.
    pub fn strict() -> Self {
        Self {
            max_logit_margin: 0.0,
            min_prob_ratio: 1.0,
            top_k: 4,
            strict_greedy: true,
        }
    }

    /// 완화 수락(`Relax ON c0.35`): 1등과 확률/로짓 차이가 좁으면 수락해 한국어 τ 상승.
    pub fn relaxed_c035() -> Self {
        Self {
            max_logit_margin: 0.45,
            min_prob_ratio: 0.65,
            top_k: 4,
            strict_greedy: false,
        }
    }

    pub fn to_abi(&self) -> V100RelaxCfg {
        V100RelaxCfg {
            max_logit_margin: self.max_logit_margin,
            min_prob_ratio: self.min_prob_ratio,
            top_k: self.top_k as i32,
            strict_greedy: if self.strict_greedy { 1 } else { 0 },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyResult {
    pub emitted_tokens: Vec<i32>,
    pub accepted_draft_count: usize,
}

/// `cuda/src/v100_sm70_kernels.cu`의 `sm70_relaxed_verify_topk_kernel`과 비트 단위로 동일한 검증 로직.
pub fn verify_topk_sequence(
    draft_tokens: &[i32],
    target_topk_ids: &[&[i32]],
    target_topk_logits: &[&[f32]],
    cfg: RelaxConfig,
) -> VerifyResult {
    let k_spec = draft_tokens.len();
    assert_eq!(target_topk_ids.len(), k_spec + 1);
    assert_eq!(target_topk_logits.len(), k_spec + 1);

    let mut emitted = Vec::with_capacity(k_spec + 1);
    let mut accepted_draft = 0usize;
    let mut all_ok = true;

    for s in 0..k_spec {
        let draft_id = draft_tokens[s];
        let ids = target_topk_ids[s];
        let lgs = target_topk_logits[s];
        let top1_id = ids[0];
        let top1_lg = lgs[0];

        let mut accept = draft_id == top1_id;
        if !accept && !cfg.strict_greedy {
            let limit = cfg.top_k.min(ids.len()).min(lgs.len());
            for k in 1..limit {
                if ids[k] == draft_id {
                    let diff = top1_lg - lgs[k];
                    let ratio = (-diff).exp();
                    if diff <= cfg.max_logit_margin && ratio >= cfg.min_prob_ratio {
                        accept = true;
                    }
                    break;
                }
            }
        }

        if accept {
            emitted.push(draft_id);
            accepted_draft += 1;
        } else {
            emitted.push(top1_id);
            all_ok = false;
            break;
        }
    }

    if all_ok {
        emitted.push(target_topk_ids[k_spec][0]);
    }

    VerifyResult {
        emitted_tokens: emitted,
        accepted_draft_count: accepted_draft,
    }
}

/// `DFlash2` `ngram_assist` (prompt_lookup_min..=prompt_lookup_max) 구현:
/// 입력 문맥·문서 원문에서 현재 꼬리와 일치하는 구간을 찾아 공짜 초안 토큰을 제안.
pub fn ngram_prompt_lookup(
    context: &[i32],
    min_n: usize,
    max_n: usize,
    draft_len: usize,
) -> Option<Vec<i32>> {
    if context.len() <= min_n || draft_len == 0 {
        return None;
    }
    let upper = max_n.min(context.len() - 1);
    for n in (min_n..=upper).rev() {
        let needle = &context[context.len() - n..];
        let search_end = context.len() - n;
        for start in (0..search_end).rev() {
            if &context[start..start + n] == needle {
                let avail_start = start + n;
                let avail_end = (avail_start + draft_len).min(context.len());
                if avail_end > avail_start {
                    return Some(context[avail_start..avail_end].to_vec());
                }
            }
        }
    }
    None
}

/// 홈랩 184103873(적응형 MTP3: 119.9 -> 135.2 tok/s) · 190589735(K3 vs K7) 교훈 반영:
/// 최근 수락률 EMA와 현재 동시 배치 크기를 보고 검증 낭비 없이 최적 k_spec(1..=max_k)을 자동 조절.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecController {
    pub min_k: usize,
    pub max_k: usize,
    pub current_k: usize,
    pub ema_accept_rate: f32,
    pub alpha: f32,
    pub total_steps: u64,
}

impl AdaptiveSpecController {
    pub fn new(min_k: usize, max_k: usize, initial_k: usize) -> Self {
        let lo = min_k.max(1);
        let hi = max_k.max(lo).min(8);
        Self {
            min_k: lo,
            max_k: hi,
            current_k: initial_k.clamp(lo, hi),
            ema_accept_rate: 0.65,
            alpha: 0.25,
            total_steps: 0,
        }
    }

    pub fn observe_step(&mut self, proposed_k: usize, accepted_drafts: usize, active_batch: usize) -> usize {
        self.total_steps += 1;
        let rate = if proposed_k == 0 {
            0.0
        } else {
            (accepted_drafts as f32 / proposed_k as f32).clamp(0.0, 1.0)
        };
        self.ema_accept_rate = self.alpha * rate + (1.0 - self.alpha) * self.ema_accept_rate;

        let batch_cap = if active_batch >= 16 {
            3.min(self.max_k)
        } else if active_batch >= 8 {
            5.min(self.max_k)
        } else {
            self.max_k
        };

        if self.ema_accept_rate >= 0.78 && self.current_k < batch_cap {
            self.current_k += 1;
        } else if self.ema_accept_rate <= 0.42 && self.current_k > self.min_k {
            self.current_k -= 1;
        }
        self.current_k = self.current_k.clamp(self.min_k, batch_cap.max(self.min_k));
        self.current_k
    }
}

/// GNmac DYNK · Hibana 비용표 기반 적응형 K 선택기:
/// score(k) = sum_i E_i(k) / cost_ms(batch, k), 3% 히스테리시스, 같은 스텝 전 요청 균일 K(균일 CUDA Graph 재생).
#[derive(Debug, Clone)]
pub struct CostTableAdaptiveK {
    pub current_k: usize,
    pub hysteresis_ratio: f32,
    /// [batch_bucket: 1,2,4,8+][k: 1..=7] 실측 스텝 비용(ms)
    pub cost_ms: [[f32; 8]; 4],
}

impl CostTableAdaptiveK {
    pub fn v100_default() -> Self {
        Self {
            current_k: 3,
            hysteresis_ratio: 0.03,
            cost_ms: [
                [0.0, 12.0, 13.8, 15.4, 16.0, 16.6, 18.2, 20.0], // batch 1
                [0.0, 16.0, 18.5, 21.0, 22.9, 24.8, 27.5, 30.5], // batch 2
                [0.0, 22.0, 25.8, 29.7, 33.4, 37.1, 41.5, 46.0], // batch 4
                [0.0, 34.0, 40.4, 46.8, 51.0, 55.1, 61.0, 68.0], // batch 8+
            ],
        }
    }

    fn bucket_idx(batch_size: usize) -> usize {
        if batch_size <= 1 { 0 } else if batch_size <= 2 { 1 } else if batch_size <= 4 { 2 } else { 3 }
    }

    /// 기대 수락 토큰 수 E(k) = sum_{j=0..=k} q^j
    fn expected_tokens(q: f32, k: usize) -> f32 {
        let mut sum = 1.0f32;
        let mut p = 1.0f32;
        for _ in 0..k {
            p *= q.clamp(0.0, 0.99);
            sum += p;
        }
        sum
    }

    /// 배치 내 각 요청의 추정 수락률 q_list를 받아 전 요청에 동일 적용할 최적 K(1..=7) 반환.
    pub fn select_uniform_k(&mut self, q_list: &[f32]) -> usize {
        if q_list.is_empty() {
            return self.current_k;
        }
        let b_idx = Self::bucket_idx(q_list.len());
        let score_of = |k: usize| -> f32 {
            let e_sum: f32 = q_list.iter().map(|&q| Self::expected_tokens(q, k)).sum();
            e_sum / self.cost_ms[b_idx][k].max(0.1)
        };
        let cur_score = score_of(self.current_k);
        let mut best_k = self.current_k;
        let mut best_score = cur_score;
        for k in 1..=7 {
            let sc = score_of(k);
            if sc > best_score {
                best_score = sc;
                best_k = k;
            }
        }
        if best_k != self.current_k && best_score >= cur_score * (1.0 + self.hysteresis_ratio) {
            self.current_k = best_k;
        }
        self.current_k
    }
}
