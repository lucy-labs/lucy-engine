//! 공통 시스템 프롬프트 프리필 O(1) 재사용을 위한 Prefix KV Cache (외부 크레이트 0개).
//! - 블록 단위(기본 16토큰) 체인 해시로 공통 프리픽스를 O(1) 매칭
//! - LRU 축출로 VRAM KV 블록 풀과 정합성 유지

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct PrefixBlockEntry {
    pub block_hash: u64,
    pub kv_block_id: usize,
    pub last_touch: u64,
    pub ref_count: u32,
}

#[derive(Debug, Default, Clone)]
pub struct PrefixCacheStats {
    pub lookups: u64,
    pub matched_blocks: u64,
    pub missed_blocks: u64,
    pub evictions: u64,
}

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.matched_blocks + self.missed_blocks;
        if total == 0 { 0.0 } else { (self.matched_blocks as f64) / (total as f64) }
    }
}

pub struct PrefixKvCache {
    pub block_size: usize,
    pub capacity: usize,
    tick: u64,
    entries: HashMap<u64, PrefixBlockEntry>,
    pub stats: PrefixCacheStats,
}

impl PrefixKvCache {
    pub fn new(block_size: usize, capacity: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::new(),
            stats: PrefixCacheStats::default(),
        }
    }

    /// FNV-1a 기반 체인 해시: 앞 블록 해시를 이어받아 동일 토큰열만 정확히 매칭.
    pub fn compute_block_hashes(&self, tokens: &[u32]) -> Vec<u64> {
        let n_blocks = tokens.len() / self.block_size;
        let mut hashes = Vec::with_capacity(n_blocks);
        let mut prev: u64 = 0xcbf29ce484222325;
        for b in 0..n_blocks {
            let slice = &tokens[b * self.block_size..(b + 1) * self.block_size];
            let mut h = prev ^ 0x9e3779b97f4a7c15;
            for &t in slice {
                h ^= t as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            hashes.push(h);
            prev = h;
        }
        hashes
    }

    /// 가장 긴 연속 프리픽스 매칭 블록 ID 목록 반환 (매칭된 토큰 수 = 반환 길이 * block_size).
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        self.stats.lookups += 1;
        let hashes = self.compute_block_hashes(tokens);
        let mut matched_ids = Vec::new();
        for h in &hashes {
            if let Some(ent) = self.entries.get_mut(h) {
                self.tick += 1;
                ent.last_touch = self.tick;
                matched_ids.push(ent.kv_block_id);
            } else {
                break;
            }
        }
        let m = matched_ids.len();
        self.stats.matched_blocks += m as u64;
        self.stats.missed_blocks += (hashes.len().saturating_sub(m)) as u64;
        (matched_ids, m * self.block_size)
    }

    /// 새 프리픽스 블록 등록 (용량 초과 시 가장 오래 안 쓴 LRU 블록 축출).
    pub fn insert_prefix(&mut self, tokens: &[u32], kv_block_ids: &[usize]) {
        let hashes = self.compute_block_hashes(tokens);
        for (&h, &bid) in hashes.iter().zip(kv_block_ids.iter()) {
            if !self.entries.contains_key(&h) && self.entries.len() >= self.capacity {
                if let Some((&old_h, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_touch) {
                    self.entries.remove(&old_h);
                    self.stats.evictions += 1;
                }
            }
            self.tick += 1;
            self.entries.insert(h, PrefixBlockEntry {
                block_hash: h,
                kv_block_id: bid,
                last_touch: self.tick,
                ref_count: 1,
            });
        }
    }

    pub fn len(&self) -> usize { self.entries.len() }
}

/// gr8 격자 정렬 체크포인트 + inferd Fan-out 리더 프리필 코디네이터:
/// 1) GDN 상태는 `floor((n - 1) / grid) * grid` (기본 8192) 격자에서만 저장해
///    복원 후 이어 프리필이 콜드 프리필과 FP32 합산 순서까지 비트 동일하도록 보장.
/// 2) 같은 긴 프리픽스가 N개 동시 도착하면 리더 1명만 프리필하고 나머지 N-1명은 대기 후 재사용.
pub fn align_gdn_checkpoint_pos(prompt_len: usize, grid_size: usize) -> usize {
    let g = grid_size.max(1);
    if prompt_len <= g {
        0
    } else {
        ((prompt_len - 1) / g) * g
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FanOutDecision {
    RunAsLeader { prefix_hash: u64, checkpoint_pos: usize },
    WaitForLeader { prefix_hash: u64, leader_req_id: u64 },
    HitReadySnapshot { prefix_hash: u64, checkpoint_pos: usize },
}

#[derive(Debug, Default)]
pub struct FanOutPrefillGate {
    pub grid_size: usize,
    inflight_leaders: HashMap<u64, u64>,
    ready_snapshots: HashMap<u64, usize>,
    pub fanout_dedup_hits: u64,
}

impl FanOutPrefillGate {
    pub fn new(grid_size: usize) -> Self {
        Self {
            grid_size: grid_size.max(1),
            inflight_leaders: HashMap::new(),
            ready_snapshots: HashMap::new(),
            fanout_dedup_hits: 0,
        }
    }

    pub fn acquire(&mut self, prefix_hash: u64, prompt_len: usize, req_id: u64) -> FanOutDecision {
        if let Some(&cp) = self.ready_snapshots.get(&prefix_hash) {
            self.fanout_dedup_hits += 1;
            return FanOutDecision::HitReadySnapshot { prefix_hash, checkpoint_pos: cp };
        }
        if let Some(&leader_id) = self.inflight_leaders.get(&prefix_hash) {
            self.fanout_dedup_hits += 1;
            return FanOutDecision::WaitForLeader { prefix_hash, leader_req_id: leader_id };
        }
        let cp = align_gdn_checkpoint_pos(prompt_len, self.grid_size);
        self.inflight_leaders.insert(prefix_hash, req_id);
        FanOutDecision::RunAsLeader { prefix_hash, checkpoint_pos: cp }
    }

    pub fn complete_leader(&mut self, prefix_hash: u64, checkpoint_pos: usize) {
        self.inflight_leaders.remove(&prefix_hash);
        self.ready_snapshots.insert(prefix_hash, checkpoint_pos);
    }
}
