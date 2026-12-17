//! Per-layer LRU VRAM expert cache and adaptive offload speculative controller
//! for low-VRAM MoE serving.
//!
//! Pure Rust stdlib only (zero external crates). Designed so every offloaded
//! layer keeps its own `cap <= 256` VRAM expert pool:
//! - Avoids cyclic cross-layer LRU thrashing during layer-by-layer forward scans.
//! - Guarantees `e_local <= 256`, preserving all fast-path CUDA MoE kernels
//!   (FITQ g8pf/WMMA, W4A8 direct_f16/sm60 hfma2, LucyVQ) with zero kernel edits.
//! - Protects warm decode cache entries from prefill sweeps while seeding empty
//!   initial slots with the highest-frequency prompt experts.

pub const MAX_LAYER_EXPERTS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeCacheMode {
    Auto,
    On,
    Off,
}

impl MoeCacheMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "1" | "on" | "true" | "yes" | "lru" => Ok(Self::On),
            "0" | "off" | "false" | "no" | "none" => Ok(Self::Off),
            other => Err(format!(
                "invalid moe_cache mode '{}' (expected: auto, on, off)",
                other
            )),
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("LUCY_MOE_EXPERT_CACHE") {
            Ok(v) => Self::parse(&v).unwrap_or(Self::Auto),
            Err(_) => Self::Auto,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeVramPlan {
    pub gpu_moe_layers: usize,
    pub host_moe_layers: usize,
    pub cache_slots_per_layer: usize,
    pub est_cache_vram_gb: f64,
    pub est_host_ram_gb: f64,
}

/// Computes GPU-pinned MoE layers vs per-layer LRU VRAM expert cache sizing.
///
/// When full MoE fits in `avail_moe_gb`, all layers remain pinned on GPU with
/// zero offload overhead. When VRAM is smaller than the full MoE weight set and
/// `gpu_moe_layers` is `Auto` (and cache is not disabled), the available MoE
/// VRAM budget is distributed across all layers as per-layer LRU expert slots
/// so every layer caches its hottest experts rather than pinning only early layers.
pub fn plan_moe_vram_layout(
    num_layers: usize,
    experts_per_rank: usize,
    moe_layer_bytes: usize,
    tp_size: usize,
    avail_moe_gb: f64,
    explicit_gpu_layers: Option<usize>,
    cache_mode: MoeCacheMode,
    explicit_cache_slots: Option<usize>,
    explicit_cache_gb: Option<f64>,
) -> MoeVramPlan {
    let moe_layer_gb = (moe_layer_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let exp_gb = if experts_per_rank > 0 {
        moe_layer_gb / (experts_per_rank as f64)
    } else {
        0.0
    };
    // Staging buffer (STAGE_MAX_E=64) + scratch overhead when any layer is offloaded
    let stage_overhead_gb = 0.16;
    let max_cache_slots = experts_per_rank.saturating_sub(1);

    let compute_slots = |host_layers: usize, budget_gb: f64| -> usize {
        if host_layers == 0 || exp_gb <= 0.0 || max_cache_slots == 0 {
            return 0;
        }
        if let Some(s) = explicit_cache_slots {
            return s.min(max_cache_slots);
        }
        if let Some(gb) = explicit_cache_gb {
            let raw = (gb.max(0.0) / (host_layers as f64 * exp_gb)).floor() as usize;
            return raw.min(max_cache_slots);
        }
        let usable = (budget_gb - stage_overhead_gb).max(0.0);
        let raw = (usable / (host_layers as f64 * exp_gb)).floor() as usize;
        raw.min(max_cache_slots)
    };

    let (gpu_moe_layers, host_moe_layers, cache_slots_per_layer) = match explicit_gpu_layers {
        Some(n) => {
            let g = n.min(num_layers);
            let h = num_layers.saturating_sub(g);
            let slots = if h == 0 || cache_mode == MoeCacheMode::Off {
                0
            } else {
                let rem = (avail_moe_gb - (g as f64) * moe_layer_gb).max(0.0);
                compute_slots(h, rem)
            };
            (g, h, slots)
        }
        None => {
            let full_moe_gb = (num_layers as f64) * moe_layer_gb;
            if avail_moe_gb >= full_moe_gb
                && explicit_cache_slots.is_none()
                && explicit_cache_gb.is_none()
            {
                (num_layers, 0, 0)
            } else if cache_mode == MoeCacheMode::Off {
                let g = if avail_moe_gb <= 0.0 || moe_layer_gb <= 0.0 {
                    0
                } else {
                    ((avail_moe_gb / moe_layer_gb).floor() as usize).min(num_layers)
                };
                (g, num_layers.saturating_sub(g), 0)
            } else {
                let slots = compute_slots(num_layers, avail_moe_gb);
                (0, num_layers, slots)
            }
        }
    };

    let est_cache_vram_gb = (host_moe_layers as f64) * (cache_slots_per_layer as f64) * exp_gb;
    let est_host_ram_gb = (host_moe_layers as f64) * moe_layer_gb * (tp_size as f64);

    MoeVramPlan {
        gpu_moe_layers,
        host_moe_layers,
        cache_slots_per_layer,
        est_cache_vram_gb,
        est_host_ram_gb,
    }
}

/// Result of planning one offloaded layer's expert execution against its LRU cache.
#[derive(Debug, Clone)]
pub struct StepCachePlan {
    /// `(local_expert_id, cache_slot_id)` pairs that missed and must be H2D-copied
    /// into this layer's VRAM cache slots before running Pass 0.
    pub copies_to_cache: Vec<(usize, usize)>,
    /// Maps `local_expert_id -> cache_slot_id` (`0..cap-1`) for Pass 0, or `-1` if staged.
    pub cache_le_to_slot: [i32; MAX_LAYER_EXPERTS],
    /// Number of unique experts handled in Pass 0 directly from the VRAM cache.
    pub cache_pass_count: usize,
    /// Overflow local expert IDs not placed in cache; must stream via `MoeOffloadStage`.
    /// Empty in the common single-pass decode path.
    pub stage_misses: Vec<usize>,
    /// Active cache slot upper bound (`e_local` for the MoE kernel, always `<= cap <= 256`).
    pub cache_e_local: usize,
    /// Cache hit count (unique experts already resident before this step).
    pub step_hits: usize,
    /// Cache miss count (unique experts not resident before this step).
    pub step_misses: usize,
}

/// Result of planning one layer's GPU-Hot / CPU-Cold hybrid execution.
#[derive(Debug, Clone)]
pub struct HybridCachePlan {
    /// Maps `local_expert_id -> cache_slot_id` (`0..cap-1`) for GPU Hot pass, or `-1` if cold.
    pub hot_le_to_slot: [i32; MAX_LAYER_EXPERTS],
    /// Number of unique experts resident in VRAM (executed on GPU `compute_stream`).
    pub hot_count: usize,
    /// Unique local experts NOT resident in VRAM (executed concurrently on CPU SIMD pool).
    pub cold_experts: Vec<usize>,
    /// Newly reserved `(local_expert_id, cache_slot_id)` pairs for async H2D on `copy_stream`.
    /// Reserved slots are unlinked from any victim and remain invisible until `commit_promotions()`.
    pub async_promotions: Vec<(usize, usize)>,
    /// Active cache slot upper bound (`e_local` for GPU MoE kernel, `<= cap`).
    pub cache_e_local: usize,
    pub step_hits: usize,
    pub step_misses: usize,
}

/// O(1) per-layer doubly-linked LRU expert residency tracker.
#[derive(Debug, Clone)]
pub struct LayerExpertLru {
    cap: usize,
    num_experts: usize,
    slot_of: [i16; MAX_LAYER_EXPERTS],
    expert_of: Vec<i16>,
    prev: Vec<i16>,
    next: Vec<i16>,
    head: i16,
    tail: i16,
    free_next: usize,
    pin_epoch: Vec<u64>,
    cur_epoch: u64,
    recent_miss_hits: [u8; MAX_LAYER_EXPERTS],
    miss_decay_steps: u32,
    pending_promos: Vec<(usize, usize)>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions_started: u64,
    pub promotions_committed: u64,
}

impl LayerExpertLru {
    pub fn new(cap: usize, num_experts: usize) -> Self {
        let n_exp = num_experts.min(MAX_LAYER_EXPERTS);
        let c = cap.min(n_exp);
        Self {
            cap: c,
            num_experts: n_exp,
            slot_of: [-1i16; MAX_LAYER_EXPERTS],
            expert_of: vec![-1i16; c],
            prev: vec![-1i16; c],
            next: vec![-1i16; c],
            head: -1,
            tail: -1,
            free_next: 0,
            pin_epoch: vec![0u64; c],
            cur_epoch: 0,
            recent_miss_hits: [0u8; MAX_LAYER_EXPERTS],
            miss_decay_steps: 0,
            pending_promos: Vec::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            promotions_started: 0,
            promotions_committed: 0,
        }
    }

    #[inline]
    pub fn is_resident(&self, le: usize) -> bool {
        le < self.num_experts && self.slot_of[le] >= 0
    }

    #[inline]
    pub fn has_pending_promotions(&self) -> bool {
        !self.pending_promos.is_empty()
    }

    /// Commits in-flight async `copy_stream` promotions once their CUDA event has completed.
    pub fn commit_promotions(&mut self) -> usize {
        if self.pending_promos.is_empty() {
            return 0;
        }
        let committed = self.pending_promos.len();
        let ep = self.cur_epoch;
        let pending = std::mem::take(&mut self.pending_promos);
        for (le, s) in pending {
            if le < self.num_experts && s < self.cap {
                self.expert_of[s] = le as i16;
                self.slot_of[le] = s as i16;
                self.pin_epoch[s] = ep;
                self.touch_mru(s);
                self.promotions_committed += 1;
            }
        }
        committed
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn resident_count(&self) -> usize {
        self.free_next
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            (self.hits as f64) / (tot as f64)
        }
    }

    fn unlink(&mut self, s: usize) {
        let p = self.prev[s];
        let n = self.next[s];
        if p >= 0 {
            self.next[p as usize] = n;
        } else if self.head == s as i16 {
            self.head = n;
        }
        if n >= 0 {
            self.prev[n as usize] = p;
        } else if self.tail == s as i16 {
            self.tail = p;
        }
        self.prev[s] = -1;
        self.next[s] = -1;
    }

    fn push_front(&mut self, s: usize) {
        let si = s as i16;
        self.prev[s] = -1;
        self.next[s] = self.head;
        if self.head >= 0 {
            self.prev[self.head as usize] = si;
        } else {
            self.tail = si;
        }
        self.head = si;
    }

    fn touch_mru(&mut self, s: usize) {
        if self.head == s as i16 {
            return;
        }
        self.unlink(s);
        self.push_front(s);
    }

    fn find_lru_unpinned(&self, ep: u64) -> Option<usize> {
        let mut cur = self.tail;
        while cur >= 0 {
            let cu = cur as usize;
            if self.pin_epoch[cu] != ep && self.pin_epoch[cu] != u64::MAX {
                return Some(cu);
            }
            cur = self.prev[cu];
        }
        None
    }

    /// Plans execution for one sub-batch of tokens on this layer.
    ///
    /// - `unique_le`: deduplicated local expert IDs (`0..num_experts`) needed in this step.
    /// - `freq`: per-expert token hit count in this sub-batch (used to prioritize hot
    ///   experts when filling empty slots during prefill or spilling on tiny caches).
    /// - `allow_evict`: `true` for decode (`M <= 16`) so cache adapts via LRU;
    ///   `false` for large prefill (`M > 16`) so prefill sweeps never thrash warm decode
    ///   entries (only empty initial slots are seeded with top-frequency prompt experts).
    pub fn plan_step(
        &mut self,
        unique_le: &[usize],
        freq: &[u32; MAX_LAYER_EXPERTS],
        allow_evict: bool,
    ) -> StepCachePlan {
        let mut cache_le_to_slot = [-1i32; MAX_LAYER_EXPERTS];
        if self.cap == 0 || unique_le.is_empty() {
            return StepCachePlan {
                copies_to_cache: Vec::new(),
                cache_le_to_slot,
                cache_pass_count: 0,
                stage_misses: unique_le.to_vec(),
                cache_e_local: 0,
                step_hits: 0,
                step_misses: unique_le.len(),
            };
        }

        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 || self.cur_epoch == u64::MAX {
            for p in &mut self.pin_epoch {
                if *p != u64::MAX {
                    *p = 0;
                }
            }
            self.cur_epoch = 1;
        }
        let ep = self.cur_epoch;

        let mut step_hits = 0usize;
        let mut missed: Vec<usize> = Vec::with_capacity(unique_le.len());

        for &le in unique_le {
            if le >= self.num_experts {
                continue;
            }
            let s_i = self.slot_of[le];
            if s_i >= 0 {
                let s = s_i as usize;
                self.pin_epoch[s] = ep;
                if allow_evict {
                    self.touch_mru(s);
                }
                cache_le_to_slot[le] = s as i32;
                step_hits += 1;
            } else {
                missed.push(le);
            }
        }

        let empty_avail = self.cap.saturating_sub(self.free_next);
        let evict_avail = if allow_evict {
            self.cap.saturating_sub(step_hits).saturating_sub(empty_avail)
        } else {
            0
        };
        let max_admit = (empty_avail + evict_avail).min(missed.len());

        if max_admit > 0 && max_admit < missed.len() {
            missed.sort_unstable_by(|&a, &b| freq[b].cmp(&freq[a]).then_with(|| a.cmp(&b)));
        }

        let mut copies_to_cache: Vec<(usize, usize)> = Vec::with_capacity(max_admit);
        for &le in &missed[..max_admit] {
            let s = if self.free_next < self.cap {
                let slot = self.free_next;
                self.free_next += 1;
                self.push_front(slot);
                slot
            } else if let Some(victim) = self.find_lru_unpinned(ep) {
                let old_e = self.expert_of[victim];
                if old_e >= 0 {
                    self.slot_of[old_e as usize] = -1;
                    self.evictions += 1;
                }
                self.touch_mru(victim);
                victim
            } else {
                break;
            };
            self.expert_of[s] = le as i16;
            self.slot_of[le] = s as i16;
            self.pin_epoch[s] = ep;
            cache_le_to_slot[le] = s as i32;
            copies_to_cache.push((le, s));
        }

        let admitted = copies_to_cache.len();
        let stage_misses = if admitted < missed.len() {
            missed[admitted..].to_vec()
        } else {
            Vec::new()
        };

        let step_misses = missed.len();
        self.hits += step_hits as u64;
        self.misses += step_misses as u64;

        StepCachePlan {
            copies_to_cache,
            cache_le_to_slot,
            cache_pass_count: step_hits + admitted,
            stage_misses,
            cache_e_local: self.free_next,
            step_hits,
            step_misses,
        }
    }

    /// Stage 2 hybrid planner: partitions experts into GPU-resident Hot and CPU-executed Cold,
    /// and schedules 2-hit frequency-filtered async promotions onto `copy_stream`.
    ///
    /// Reserved promotion slots are unlinked from any evicted victim and pinned at `u64::MAX`
    /// so `compute_stream` never aliases them before `commit_promotions()` runs.
    pub fn plan_hybrid(
        &mut self,
        unique_le: &[usize],
        freq: &[u32; MAX_LAYER_EXPERTS],
        promote_hits: u8,
        max_promos: usize,
    ) -> HybridCachePlan {
        let mut hot_le_to_slot = [-1i32; MAX_LAYER_EXPERTS];
        if self.cap == 0 || unique_le.is_empty() {
            let cold: Vec<usize> = unique_le.iter().copied().filter(|&le| le < self.num_experts).collect();
            self.misses += cold.len() as u64;
            return HybridCachePlan {
                hot_le_to_slot,
                hot_count: 0,
                step_misses: cold.len(),
                cold_experts: cold,
                async_promotions: Vec::new(),
                cache_e_local: 0,
                step_hits: 0,
            };
        }

        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 || self.cur_epoch == u64::MAX {
            for p in &mut self.pin_epoch {
                if *p != u64::MAX {
                    *p = 0;
                }
            }
            self.cur_epoch = 1;
        }
        let ep = self.cur_epoch;

        let mut step_hits = 0usize;
        let mut cold_experts: Vec<usize> = Vec::with_capacity(unique_le.len());
        for &le in unique_le {
            if le >= self.num_experts {
                continue;
            }
            let s_i = self.slot_of[le];
            if s_i >= 0 {
                let s = s_i as usize;
                self.pin_epoch[s] = ep;
                self.touch_mru(s);
                hot_le_to_slot[le] = s as i32;
                step_hits += 1;
            } else {
                cold_experts.push(le);
            }
        }

        let step_misses = cold_experts.len();
        self.hits += step_hits as u64;
        self.misses += step_misses as u64;

        for &le in &cold_experts {
            let in_flight = self.pending_promos.iter().any(|&(pe, _)| pe == le);
            if !in_flight {
                self.recent_miss_hits[le] = self.recent_miss_hits[le].saturating_add(1);
            }
        }
        self.miss_decay_steps = self.miss_decay_steps.wrapping_add(1);
        if (self.miss_decay_steps & 63) == 0 {
            for c in &mut self.recent_miss_hits {
                *c >>= 1;
            }
        }

        let mut async_promotions = Vec::new();
        if promote_hits > 0 && max_promos > 0 && self.pending_promos.is_empty() && !cold_experts.is_empty() {
            let empty_avail = self.cap.saturating_sub(self.free_next);
            // Warm up empty slots immediately (>=1 hit, up to 4/step); once full, require >= promote_hits
            let promo_cap = if empty_avail > 0 { max_promos.max(4).min(empty_avail) } else { max_promos };
            let min_req = if empty_avail > 0 { 1u8 } else { promote_hits };
            let mut cands: Vec<usize> = cold_experts
                .iter()
                .copied()
                .filter(|&le| self.recent_miss_hits[le] >= min_req)
                .collect();
            cands.sort_unstable_by(|&a, &b| {
                self.recent_miss_hits[b]
                    .cmp(&self.recent_miss_hits[a])
                    .then_with(|| freq[b].cmp(&freq[a]))
                    .then_with(|| a.cmp(&b))
            });
            for &le in cands.iter().take(promo_cap) {
                let s = if self.free_next < self.cap {
                    let slot = self.free_next;
                    self.free_next += 1;
                    self.push_front(slot);
                    slot
                } else if let Some(victim) = self.find_lru_unpinned(ep) {
                    let old_e = self.expert_of[victim];
                    if old_e >= 0 {
                        self.slot_of[old_e as usize] = -1;
                        self.evictions += 1;
                    }
                    self.expert_of[victim] = -1;
                    victim
                } else {
                    break;
                };
                // Pin at u64::MAX while copy_stream H2D is in flight (never aliased or evicted)
                self.pin_epoch[s] = u64::MAX;
                self.recent_miss_hits[le] = 0;
                self.pending_promos.push((le, s));
                async_promotions.push((le, s));
                self.promotions_started += 1;
            }
        }

        HybridCachePlan {
            hot_le_to_slot,
            hot_count: step_hits,
            cold_experts,
            async_promotions,
            cache_e_local: self.free_next,
            step_hits,
            step_misses,
        }
    }
}

/// Adaptive draft-block controller for DFlash2 during MoE offload (`B=4..8`, `K=3..7`).
///
/// Balances expected accepted tokens against PCIe cold-expert transfer cost using
/// an online geometric survival EMA (`ema_p`) and live LRU cache hit rate.
#[derive(Debug, Clone)]
pub struct OffloadDFlashController {
    pub min_k: usize,
    pub max_k: usize,
    pub cur_k: usize,
    pub ema_p: f32,
    pub ema_hit_rate: f32,
    pub steps: u64,
}

impl OffloadDFlashController {
    pub fn new(min_k: usize, max_k: usize) -> Self {
        let lo = min_k.max(1);
        let hi = max_k.max(lo);
        let init_k = 5usize.clamp(lo, hi);
        Self {
            min_k: lo,
            max_k: hi,
            cur_k: init_k,
            ema_p: 0.72,
            ema_hit_rate: 0.50,
            steps: 0,
        }
    }

    pub fn from_env(df_k_model: usize) -> Self {
        let env_min = std::env::var("LUCY_OFFLOAD_DF_MIN_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let env_max = std::env::var("LUCY_OFFLOAD_DF_MAX_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let hi_lim = df_k_model.max(1);
        let min_k = env_min.unwrap_or(3).clamp(1, hi_lim);
        let max_k = env_max.unwrap_or(7).clamp(min_k, hi_lim);
        Self::new(min_k, max_k)
    }

    pub fn current_k(&self) -> usize {
        self.cur_k
    }

    /// Expected unique experts touched per layer across `m` verified tokens
    /// (`TOP_K=8` out of `256`, scaled by `0.78` for intra-block routing locality).
    fn expected_unique_experts(m: usize) -> f32 {
        let miss_prob = (248.0f32 / 256.0f32).powi(m as i32);
        256.0f32 * (1.0f32 - miss_prob) * 0.78f32
    }

    /// Expected emitted tokens (`1 + accepted`) for draft count `k` given survival `p`.
    fn expected_emitted(k: usize, p: f32) -> f32 {
        let mut emit = 1.0f32;
        let mut pw = p;
        for _ in 0..k {
            emit += pw;
            pw *= p;
        }
        emit
    }

    pub fn observe_step(&mut self, k_used: usize, n_accept: usize, step_hit_rate: Option<f32>) -> usize {
        if k_used == 0 {
            return self.cur_k;
        }
        // Geometric MLE estimate of per-token survival probability `p`
        let p_obs = if n_accept >= k_used {
            ((k_used as f32) + 0.5) / ((k_used as f32) + 1.5)
        } else {
            (n_accept as f32) / ((n_accept as f32) + 1.0)
        };
        let alpha = if self.steps < 4 { 0.40 } else { 0.25 };
        self.ema_p = (self.ema_p * (1.0 - alpha) + p_obs * alpha).clamp(0.15, 0.96);
        if let Some(hr) = step_hit_rate {
            let hr_c = hr.clamp(0.0, 0.995);
            self.ema_hit_rate = self.ema_hit_rate * (1.0 - alpha) + hr_c * alpha;
        }
        self.steps += 1;

        // Fixed per-step cost (dense attention/GDN/shared + sync) expressed in equivalent cold experts
        const DENSE_EQUIV_EXPERTS: f32 = 12.0;
        let mut best_k = self.min_k;
        let mut best_score = -1.0f32;
        for k in self.min_k..=self.max_k {
            let emit = Self::expected_emitted(k, self.ema_p);
            let cold = Self::expected_unique_experts(1 + k) * (1.0 - self.ema_hit_rate);
            let score = emit / (DENSE_EQUIV_EXPERTS + cold);
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        self.cur_k = best_k;
        best_k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lru_hit_miss_and_pinning_invariant() {
        let mut lru = LayerExpertLru::new(4, 16);
        let freq = [1u32; MAX_LAYER_EXPERTS];

        // Step 1: cold insert 4 experts -> single pass, 0 hits, 4 misses
        let p1 = lru.plan_step(&[0, 1, 2, 3], &freq, true);
        assert_eq!(p1.step_hits, 0);
        assert_eq!(p1.step_misses, 4);
        assert!(p1.stage_misses.is_empty());
        assert_eq!(p1.copies_to_cache.len(), 4);
        assert_eq!(p1.cache_e_local, 4);
        for &e in &[0, 1, 2, 3] {
            assert!(p1.cache_le_to_slot[e] >= 0);
        }

        // Step 2: repeat [0, 1] + new [4, 5] -> 2 hits (pinned!), evicts LRU [2, 3]
        let p2 = lru.plan_step(&[0, 1, 4, 5], &freq, true);
        assert_eq!(p2.step_hits, 2);
        assert_eq!(p2.step_misses, 2);
        assert!(p2.stage_misses.is_empty());
        assert_eq!(p2.copies_to_cache.len(), 2);
        assert_eq!(lru.evictions, 2);
        // Verify 0 and 1 kept their exact original VRAM slots without copying
        assert_eq!(p2.cache_le_to_slot[0], p1.cache_le_to_slot[0]);
        assert_eq!(p2.cache_le_to_slot[1], p1.cache_le_to_slot[1]);
        // All 4 active experts occupy distinct slots in 0..4
        let mut used_slots = vec![
            p2.cache_le_to_slot[0],
            p2.cache_le_to_slot[1],
            p2.cache_le_to_slot[4],
            p2.cache_le_to_slot[5],
        ];
        used_slots.sort();
        assert_eq!(used_slots, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_prefill_seeds_empty_slots_by_frequency_without_evicting_warm() {
        let mut lru = LayerExpertLru::new(3, 16);
        let mut freq = [0u32; MAX_LAYER_EXPERTS];
        freq[1] = 2;
        freq[5] = 40;
        freq[7] = 25;
        freq[9] = 10;
        freq[11] = 1;

        // Cold prefill (allow_evict=false): seeds top-3 hottest experts [5, 7, 9] into cache
        let p1 = lru.plan_step(&[1, 5, 7, 9, 11], &freq, false);
        assert_eq!(p1.step_hits, 0);
        assert_eq!(p1.copies_to_cache.len(), 3);
        assert!(p1.cache_le_to_slot[5] >= 0);
        assert!(p1.cache_le_to_slot[7] >= 0);
        assert!(p1.cache_le_to_slot[9] >= 0);
        assert_eq!(p1.cache_le_to_slot[1], -1);
        assert_eq!(p1.cache_le_to_slot[11], -1);
        assert_eq!(p1.stage_misses.len(), 2);
        assert_eq!(p1.cache_pass_count + p1.stage_misses.len(), 5);

        // Second prefill with different frequencies must NOT evict warm [5, 7, 9]
        let mut freq2 = [0u32; MAX_LAYER_EXPERTS];
        freq2[2] = 100;
        freq2[3] = 90;
        freq2[5] = 1;
        let p2 = lru.plan_step(&[2, 3, 5], &freq2, false);
        assert_eq!(p2.step_hits, 1);
        assert!(p2.copies_to_cache.is_empty());
        assert_eq!(lru.evictions, 0);
        assert_eq!(p2.stage_misses, vec![2, 3]);
    }

    #[test]
    fn test_decode_overflow_on_tiny_cache_admits_hottest_and_spills_rest() {
        let mut lru = LayerExpertLru::new(3, 16);
        let freq1 = [1u32; MAX_LAYER_EXPERTS];
        let _ = lru.plan_step(&[0, 1, 2], &freq1, true);

        // Decode step needs 5 experts while cap=3: expert 0 is hit (1 slot), top-2 misses admitted (2 slots), 2 spilled
        let mut freq2 = [1u32; MAX_LAYER_EXPERTS];
        freq2[4] = 8;
        freq2[5] = 6;
        freq2[6] = 2;
        freq2[7] = 1;
        let p2 = lru.plan_step(&[0, 4, 5, 6, 7], &freq2, true);
        assert_eq!(p2.step_hits, 1);
        assert_eq!(p2.copies_to_cache.len(), 2);
        assert!(p2.cache_le_to_slot[0] >= 0);
        assert!(p2.cache_le_to_slot[4] >= 0);
        assert!(p2.cache_le_to_slot[5] >= 0);
        assert_eq!(p2.stage_misses, vec![6, 7]);
        assert_eq!(p2.cache_pass_count + p2.stage_misses.len(), 5);
    }

    #[test]
    fn test_plan_moe_vram_layout_across_gpu_tiers() {
        // FITQ 5.1bpw TP1: 492 MiB/layer (256 experts * 1.92 MiB)
        let fitq_layer_bytes = 256 * (2 * 512 * (2048 / 128) * 82 + 2048 * (512 / 128) * 82);

        // 32 GiB V100: full fit (avail ~22 GiB >= 19.22 GiB)
        let p32 = plan_moe_vram_layout(40, 256, fitq_layer_bytes, 1, 22.0, None, MoeCacheMode::Auto, None, None);
        assert_eq!(p32.gpu_moe_layers, 40);
        assert_eq!(p32.host_moe_layers, 0);
        assert_eq!(p32.cache_slots_per_layer, 0);

        // 16 GiB GPU with pure DFlash2 (avail ~8.6 GiB): ~112/256 experts/layer across all 40 layers
        let p16 = plan_moe_vram_layout(40, 256, fitq_layer_bytes, 1, 8.6, None, MoeCacheMode::Auto, None, None);
        assert_eq!(p16.gpu_moe_layers, 0);
        assert_eq!(p16.host_moe_layers, 40);
        assert!(p16.cache_slots_per_layer >= 108 && p16.cache_slots_per_layer <= 116);

        // 12 GiB GPU with pure DFlash2 (avail ~5.1 GiB): ~65/256 experts/layer
        let p12 = plan_moe_vram_layout(40, 256, fitq_layer_bytes, 1, 5.1, None, MoeCacheMode::Auto, None, None);
        assert_eq!(p12.gpu_moe_layers, 0);
        assert_eq!(p12.host_moe_layers, 40);
        assert!(p12.cache_slots_per_layer >= 62 && p12.cache_slots_per_layer <= 68);

        // Explicit legacy mode (cache Off): whole-layer pinning
        let pleg = plan_moe_vram_layout(40, 256, fitq_layer_bytes, 1, 8.6, None, MoeCacheMode::Off, None, None);
        assert_eq!(pleg.gpu_moe_layers, 17);
        assert_eq!(pleg.host_moe_layers, 23);
        assert_eq!(pleg.cache_slots_per_layer, 0);
    }

    #[test]
    fn test_offload_dflash_controller_adapts_b4_to_b8() {
        let mut ctrl = OffloadDFlashController::new(3, 7);
        assert_eq!(ctrl.current_k(), 5);

        // Low acceptance prose + low cache hit -> shrinks down to K=3 (B=4)
        for _ in 0..8 {
            ctrl.observe_step(ctrl.current_k(), 1, Some(0.20));
        }
        assert_eq!(ctrl.current_k(), 3);

        // High acceptance code/JSON + high LRU hit rate -> expands up to K=7 (B=8)
        for _ in 0..12 {
            let k = ctrl.current_k();
            ctrl.observe_step(k, k, Some(0.88));
        }
        assert_eq!(ctrl.current_k(), 7);
    }

    #[test]
    fn test_hybrid_2hit_promotion_and_reserved_slot_isolation() {
        let mut lru = LayerExpertLru::new(2, 16);
        let freq = [1u32; MAX_LAYER_EXPERTS];

        // Step 1 (empty cache): seeds both empty slots asynchronously -> both still cold on step 1
        let p1 = lru.plan_hybrid(&[0, 1], &freq, 2, 2);
        assert_eq!(p1.hot_count, 0);
        assert_eq!(p1.cold_experts, vec![0, 1]);
        assert_eq!(p1.async_promotions.len(), 2);
        assert!(lru.has_pending_promotions());
        // While copy_stream is in flight, neither 0 nor 1 is visible as resident yet
        assert!(!lru.is_resident(0));
        assert!(!lru.is_resident(1));
        let p1b = lru.plan_hybrid(&[0, 2], &freq, 2, 2);
        assert_eq!(p1b.hot_count, 0);
        assert!(p1b.async_promotions.is_empty());

        // Commit async promotions -> now 0 and 1 hit in VRAM!
        assert_eq!(lru.commit_promotions(), 2);
        assert!(lru.is_resident(0) && lru.is_resident(1));
        let p2 = lru.plan_hybrid(&[0, 1], &freq, 2, 2);
        assert_eq!(p2.hot_count, 2);
        assert!(p2.cold_experts.is_empty());

        // One-off miss [5] must NOT trigger promotion when promote_hits=2 (no thrashing!)
        let p3 = lru.plan_hybrid(&[0, 5], &freq, 2, 1);
        assert_eq!(p3.hot_count, 1);
        assert_eq!(p3.cold_experts, vec![5]);
        assert!(p3.async_promotions.is_empty());
        assert_eq!(lru.evictions, 0);

        // Second miss on [5] reaches 2 hits -> promotes [5] evicting LRU [1], while pinned [0] stays hot
        let p4 = lru.plan_hybrid(&[0, 5], &freq, 2, 1);
        assert_eq!(p4.hot_count, 1);
        assert_eq!(p4.async_promotions.len(), 1);
        assert_eq!(p4.async_promotions[0].0, 5);
        assert!(!lru.is_resident(1)); // victim unlinked immediately
        assert!(lru.is_resident(0));  // active hot expert preserved
        assert!(!lru.is_resident(5)); // promoted expert invisible until commit
        assert_eq!(lru.commit_promotions(), 1);
        assert!(lru.is_resident(5));
    }
}
