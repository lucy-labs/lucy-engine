//! V100 두 섬(섬0 GPU0~3 · 섬1 GPU4~7) 자동 병렬 분산기 및 페이징 KV 블록 할당기.

use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct KvBlockPool {
    free_blocks: VecDeque<usize>,
    total_blocks: usize,
}

impl KvBlockPool {
    pub fn new(total_blocks: usize) -> Self {
        Self {
            free_blocks: (0..total_blocks).collect(),
            total_blocks,
        }
    }

    pub fn alloc(&mut self, count: usize) -> Option<Vec<usize>> {
        if self.free_blocks.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_blocks.pop_front().unwrap());
        }
        Some(out)
    }

    pub fn free(&mut self, blocks: &[usize]) {
        for &b in blocks {
            self.free_blocks.push_back(b);
        }
    }

    pub fn available(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn total(&self) -> usize {
        self.total_blocks
    }
}

#[derive(Debug, Clone)]
pub struct IslandState {
    pub island_id: usize,
    pub port: u16,
    pub model_id: String,
    pub max_seqs: usize,
    pub inflight: usize,
    pub total_dispatched: usize,
    pub kv_pool: KvBlockPool,
}

pub struct DualIslandRouter {
    islands: Vec<IslandState>,
    rr_cursor: usize,
}

impl DualIslandRouter {
    pub fn new(islands: Vec<IslandState>) -> Self {
        Self { islands, rr_cursor: 0 }
    }

    /// 모델에 맞는 섬 중 진행 중인 요청(`inflight`)이 가장 적은 섬으로 자동 분산.
    pub fn acquire(&mut self, model_id: &str, kv_blocks_needed: usize) -> Option<(usize, Vec<usize>)> {
        let n = self.islands.len();
        if n == 0 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_inflight = usize::MAX;

        for step in 0..n {
            let idx = (self.rr_cursor + step) % n;
            let isl = &self.islands[idx];
            if isl.model_id == model_id
                && isl.inflight < isl.max_seqs
                && isl.kv_pool.available() >= kv_blocks_needed
                && isl.inflight < best_inflight
            {
                best_inflight = isl.inflight;
                best_idx = Some(idx);
            }
        }

        let chosen = best_idx?;
        let blocks = self.islands[chosen].kv_pool.alloc(kv_blocks_needed)?;
        self.islands[chosen].inflight += 1;
        self.islands[chosen].total_dispatched += 1;
        self.rr_cursor = (chosen + 1) % n;
        Some((chosen, blocks))
    }

    pub fn release(&mut self, island_idx: usize, blocks: &[usize]) {
        if let Some(isl) = self.islands.get_mut(island_idx) {
            isl.inflight = isl.inflight.saturating_sub(1);
            isl.kv_pool.free(blocks);
        }
    }

    pub fn stats(&self) -> Vec<(usize, u16, usize, usize)> {
        self.islands
            .iter()
            .map(|i| (i.island_id, i.port, i.inflight, i.total_dispatched))
            .collect()
    }
}

/// 홈랩 189603486(--prefill-decode-interval 2 + chunked-prefill 4096) 교훈 반영:
/// 장문 프리필(32K~256K) 도중에도 대기 중인 디코드 요청이 멈추지 않도록 청크 단위로 인터리빙.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduledWork {
    PrefillChunk { req_id: u64, start_pos: usize, tokens: usize },
    DecodeBatch { req_ids: Vec<u64> },
    Idle,
}

#[derive(Debug, Clone)]
pub struct PendingPrefill {
    pub req_id: u64,
    pub next_pos: usize,
    pub total_tokens: usize,
}

pub struct InterleavedScheduler {
    pub chunk_tokens: usize,
    pub prefill_decode_interval: usize,
    prefill_queue: VecDeque<PendingPrefill>,
    active_decodes: Vec<u64>,
    prefill_chunks_since_decode: usize,
    pub total_prefill_chunks: u64,
    pub total_decode_steps: u64,
}

impl InterleavedScheduler {
    pub fn new(chunk_tokens: usize, prefill_decode_interval: usize) -> Self {
        Self {
            chunk_tokens: chunk_tokens.max(64),
            prefill_decode_interval: prefill_decode_interval.max(1),
            prefill_queue: VecDeque::new(),
            active_decodes: Vec::new(),
            prefill_chunks_since_decode: 0,
            total_prefill_chunks: 0,
            total_decode_steps: 0,
        }
    }

    pub fn enqueue_prefill(&mut self, req_id: u64, total_tokens: usize) {
        self.prefill_queue.push_back(PendingPrefill { req_id, next_pos: 0, total_tokens });
    }

    pub fn register_decode(&mut self, req_id: u64) {
        if !self.active_decodes.contains(&req_id) {
            self.active_decodes.push(req_id);
        }
    }

    pub fn finish_decode(&mut self, req_id: u64) {
        self.active_decodes.retain(|&id| id != req_id);
    }

    pub fn next_step(&mut self) -> ScheduledWork {
        let has_decode = !self.active_decodes.is_empty();
        let has_prefill = !self.prefill_queue.is_empty();

        if has_decode && (!has_prefill || self.prefill_chunks_since_decode >= self.prefill_decode_interval) {
            self.prefill_chunks_since_decode = 0;
            self.total_decode_steps += 1;
            return ScheduledWork::DecodeBatch { req_ids: self.active_decodes.clone() };
        }

        if let Some(mut pf) = self.prefill_queue.pop_front() {
            let remain = pf.total_tokens.saturating_sub(pf.next_pos);
            let take = remain.min(self.chunk_tokens);
            let req_id = pf.req_id;
            let start = pf.next_pos;
            pf.next_pos += take;
            self.prefill_chunks_since_decode += 1;
            self.total_prefill_chunks += 1;
            if pf.next_pos < pf.total_tokens {
                self.prefill_queue.push_front(pf);
            } else {
                self.register_decode(pf.req_id);
            }
            return ScheduledWork::PrefillChunk { req_id, start_pos: start, tokens: take };
        }

        ScheduledWork::Idle
    }
}
