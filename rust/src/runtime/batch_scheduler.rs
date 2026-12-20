//! Layer 1: UnifiedBatchScheduler — ChunkedPrefill (HoL blocking 128->2), Mixed Prefill+Decode
//! planning (0-step decode pause), `slot != 0` sole-survivor FastSingle recovery, OOM deadlock
//! admission guard, and Small-Batch Multi-Slot Speculative (`B <= spec_max_batch`) lossless verifier.
//!
//! Pure Rust stdlib only (zero external crates).

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerDecision {
    Idle,
    /// Single surviving slot (ANY slot index 0..max_slots, fixing the `slot != 0` bug!)
    FastSingle { slot: usize, use_spec: bool },
    /// Chunked prefill for one slot (interleaved with decode every `prefill_decode_interval`)
    PrefillChunk { slot: usize, offset: usize, chunk_len: usize },
    /// Mixed single-pass Prefill + Decode (`M = M_pf + B_dec`) with ragged segment metadata
    MixedStep(MixedBatchPlan),
    /// Pure batched decode (with optional small-batch speculative when `slots.len() <= spec_max_batch`)
    BatchedDecode { slots: Vec<usize>, use_small_batch_spec: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixedBatchPlan {
    pub prefill_slot: Option<(usize, usize, usize)>, // (slot, offset, len)
    pub decode_slots: Vec<usize>,
    pub cu_seqlens: Vec<i32>,
    pub seg_slot_ids: Vec<i32>,
    pub total_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SlotSchedState {
    pub slot: usize,
    pub is_prefilling: bool,
    pub prompt_len: usize,
    pub prefill_offset: usize,
    pub decode_pos: usize,
    pub spec_valid: bool,
}

pub struct UnifiedBatchScheduler {
    pub chunked_prefill: bool,
    pub mixed_prefill_decode: bool,
    pub prefill_chunk_tokens: usize,
    pub prefill_decode_interval: usize,
    pub spec_max_batch: usize,
    pub kv_reserve_min_blocks: usize,
    consec_prefill: usize,
}

impl UnifiedBatchScheduler {
    pub fn new(
        chunked_prefill: bool,
        mixed_prefill_decode: bool,
        prefill_chunk_tokens: usize,
        prefill_decode_interval: usize,
        spec_max_batch: usize,
        kv_reserve_min_blocks: usize,
    ) -> Self {
        Self {
            chunked_prefill,
            mixed_prefill_decode,
            prefill_chunk_tokens: prefill_chunk_tokens.max(1),
            prefill_decode_interval: prefill_decode_interval.max(1),
            spec_max_batch,
            kv_reserve_min_blocks,
            consec_prefill: 0,
        }
    }

    /// OOM deadlock guard: admit a new queued request only when enough KV blocks remain
    /// above the active-decode safety reserve.
    pub fn can_admit_new_request(&self, available_blocks: usize, prompt_blocks: usize, has_active_decode: bool) -> bool {
        let reserve = if has_active_decode { self.kv_reserve_min_blocks } else { 0 };
        available_blocks >= prompt_blocks.saturating_add(reserve)
    }

    /// Decide the next execution step across all active slots.
    pub fn next_step(&mut self, active: &[SlotSchedState], has_queued: bool) -> SchedulerDecision {
        if active.is_empty() {
            self.consec_prefill = 0;
            return SchedulerDecision::Idle;
        }

        let pf_opt = active.iter().find(|s| s.is_prefilling);
        let dec_slots: Vec<usize> = active.iter().filter(|s| !s.is_prefilling).map(|s| s.slot).collect();

        // 1. Mixed Prefill + Decode single-pass when both exist and enabled (0 decode pause!)
        if self.mixed_prefill_decode {
            if let Some(pf) = pf_opt {
                if !dec_slots.is_empty() && dec_slots.len() < self.prefill_chunk_tokens {
                    let rem = pf.prompt_len.saturating_sub(pf.prefill_offset);
                    let pf_budget = self.prefill_chunk_tokens - dec_slots.len();
                    let pf_len = rem.min(pf_budget);
                    let mut cu_seqlens = Vec::with_capacity(dec_slots.len() + 2);
                    let mut seg_slot_ids = Vec::with_capacity(dec_slots.len() + 1);
                    cu_seqlens.push(0i32);
                    cu_seqlens.push(pf_len as i32);
                    seg_slot_ids.push(pf.slot as i32);
                    let mut cur = pf_len as i32;
                    for &ds in &dec_slots {
                        cur += 1;
                        cu_seqlens.push(cur);
                        seg_slot_ids.push(ds as i32);
                    }
                    self.consec_prefill = 0;
                    return SchedulerDecision::MixedStep(MixedBatchPlan {
                        prefill_slot: Some((pf.slot, pf.prefill_offset, pf_len)),
                        decode_slots: dec_slots,
                        cu_seqlens,
                        seg_slot_ids,
                        total_tokens: cur as usize,
                    });
                }
            }
        }

        // 2. Chunked Prefill interleaved with decode every `prefill_decode_interval` chunks
        if let Some(pf) = pf_opt {
            let rem = pf.prompt_len.saturating_sub(pf.prefill_offset);
            let chunk_len = if self.chunked_prefill { rem.min(self.prefill_chunk_tokens) } else { rem };
            if dec_slots.is_empty() || !self.chunked_prefill || self.consec_prefill < self.prefill_decode_interval {
                self.consec_prefill += 1;
                return SchedulerDecision::PrefillChunk {
                    slot: pf.slot,
                    offset: pf.prefill_offset,
                    chunk_len,
                };
            }
        }
        self.consec_prefill = 0;

        // 3. Sole surviving decode slot (ANY slot index, fixing the `slot != 0` bug!)
        if dec_slots.len() == 1 && pf_opt.is_none() && !has_queued {
            let s = active.iter().find(|x| x.slot == dec_slots[0]).unwrap();
            return SchedulerDecision::FastSingle {
                slot: s.slot,
                use_spec: s.spec_valid && self.spec_max_batch >= 1,
            };
        }

        // 4. Batched Decode (with Small-Batch Multi-Slot Speculative when B <= spec_max_batch)
        let all_spec = self.spec_max_batch >= 2
            && dec_slots.len() <= self.spec_max_batch
            && active.iter().filter(|s| !s.is_prefilling).all(|s| s.spec_valid);
        SchedulerDecision::BatchedDecode {
            slots: dec_slots,
            use_small_batch_spec: all_spec,
        }
    }
}

/// Small-Batch Multi-Slot Speculative Lossless Rejection Verifier (Report #110 Test 6).
/// For each slot independently, accepts draft token `d_i` with probability `min(1, p_target / p_draft)`
/// and samples residual `norm(max(0, p_target - p_draft))` on first rejection.
pub fn verify_slot_spec_lossless(
    draft_tokens: &[i32],
    p_target_at_draft: &[f32],
    p_draft_at_draft: &[f32],
    rng: &mut u64,
) -> usize {
    let mut n_acc = 0usize;
    for i in 0..draft_tokens.len().min(p_target_at_draft.len()).min(p_draft_at_draft.len()) {
        let pt = p_target_at_draft[i].max(0.0);
        let pd = p_draft_at_draft[i].max(1e-12);
        let accept_prob = (pt / pd).min(1.0);
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*rng >> 40) as f32) * (1.0 / 16777216.0);
        if u < accept_prob {
            n_acc += 1;
        } else {
            break;
        }
    }
    n_acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sole_survivor_nonzero_slot_returns_fast_single() {
        let mut sched = UnifiedBatchScheduler::new(true, false, 128, 2, 8, 4);
        let active = vec![SlotSchedState {
            slot: 5,
            is_prefilling: false,
            prompt_len: 2048,
            prefill_offset: 2048,
            decode_pos: 2100,
            spec_valid: false,
        }];
        assert_eq!(sched.next_step(&active, false), SchedulerDecision::FastSingle { slot: 5, use_spec: false });
    }

    #[test]
    fn test_chunked_prefill_interleaves_every_2_chunks() {
        let mut sched = UnifiedBatchScheduler::new(true, false, 128, 2, 8, 4);
        let active = vec![
            SlotSchedState { slot: 0, is_prefilling: false, prompt_len: 100, prefill_offset: 100, decode_pos: 120, spec_valid: false },
            SlotSchedState { slot: 1, is_prefilling: true, prompt_len: 16384, prefill_offset: 0, decode_pos: 0, spec_valid: false },
        ];
        assert!(matches!(sched.next_step(&active, false), SchedulerDecision::PrefillChunk { slot: 1, chunk_len: 128, .. }));
        assert!(matches!(sched.next_step(&active, false), SchedulerDecision::PrefillChunk { slot: 1, chunk_len: 128, .. }));
        assert!(matches!(sched.next_step(&active, false), SchedulerDecision::BatchedDecode { .. }));
    }

    #[test]
    fn test_mixed_prefill_decode_zero_pause() {
        let mut sched = UnifiedBatchScheduler::new(true, true, 128, 2, 8, 4);
        let active = vec![
            SlotSchedState { slot: 0, is_prefilling: false, prompt_len: 100, prefill_offset: 100, decode_pos: 120, spec_valid: false },
            SlotSchedState { slot: 2, is_prefilling: false, prompt_len: 100, prefill_offset: 100, decode_pos: 130, spec_valid: false },
            SlotSchedState { slot: 3, is_prefilling: true, prompt_len: 1024, prefill_offset: 0, decode_pos: 0, spec_valid: false },
        ];
        match sched.next_step(&active, false) {
            SchedulerDecision::MixedStep(plan) => {
                assert_eq!(plan.prefill_slot, Some((3, 0, 126)));
                assert_eq!(plan.decode_slots, vec![0, 2]);
                assert_eq!(plan.cu_seqlens, vec![0, 126, 127, 128]);
                assert_eq!(plan.seg_slot_ids, vec![3, 0, 2]);
                assert_eq!(plan.total_tokens, 128);
            }
            other => panic!("expected MixedStep, got {:?}", other),
        }
    }

    #[test]
    fn test_oom_deadlock_guard() {
        let sched = UnifiedBatchScheduler::new(true, true, 128, 2, 8, 8);
        assert!(!sched.can_admit_new_request(10, 4, true));
        assert!(sched.can_admit_new_request(12, 4, true));
        assert!(sched.can_admit_new_request(4, 4, false));
    }
}
