//! Host RAM Prefix Cache for Lucy Qwen4 Flash-Next (TP4).
//!
//! - 48층 하이브리드 모델(Full Attention GQA 12층 + Linear Attention GDN 36층 + PLE 1층)의
//!   모든 슬롯별 GPU 상태를 토큰 시퀀스 해시 키로 호스트 RAM에 LRU 캐싱한다.
//! - Rank 0이 마스터 인덱스(HostPrefixIndex)와 메트릭(HostPrefixMetrics)을 단독 관리하고,
//!   4개 TP Rank가 각각 로컬 RankSnapshot 맵을 보유해 락 경합 없이 병렬 D2H/H2D를 수행한다.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Qwen3/4 ChatML `<|im_start|>` 특수 토큰 ID.
pub const IM_START_ID: i64 = 248045;

/// 슬롯별 GPU 상태 버퍼 상수 (fn_qwen4_tp4.rs와 1:1 일치).
pub const PLE_CONV_BYTES_PER_RANK: usize = 9 * 10240 * 2; // 184,320 B
pub const GDN_NUM_LAYERS: usize = 36;
pub const GDN_CONV_BYTES_PER_LAYER: usize = 3 * 2560 * 2; // 15,360 B
pub const GDN_REC_BYTES_PER_LAYER: usize = 12 * 128 * 128 * 4; // 786,432 B
pub const GQA_NUM_LAYERS: usize = 12;
pub const KV_PAGE_SIZE: usize = 64;
pub const GQA_KV_BYTES_PER_TOKEN_PER_LAYER: usize = 1 * 256; // 256 B (INT8)
pub const GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER: usize = 1 * 2; // 2 B (FP16 scale)
pub const TP_RANKS: usize = 4;

/// 단일 TP Rank 기준 프리픽스 길이 `prefix_len` 스냅샷의 총 바이트 크기 (Paged INT8 KV + FP16 scale).
pub fn snapshot_bytes_per_rank(prefix_len: usize) -> usize {
    let gdn_conv = GDN_NUM_LAYERS * GDN_CONV_BYTES_PER_LAYER;
    let gdn_rec = GDN_NUM_LAYERS * GDN_REC_BYTES_PER_LAYER;
    let gqa_kv = GQA_NUM_LAYERS * 2 * prefix_len * (GQA_KV_BYTES_PER_TOKEN_PER_LAYER + GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER);
    PLE_CONV_BYTES_PER_RANK + gdn_conv + gdn_rec + gqa_kv
}

/// 4개 TP Rank 전체 합산 스냅샷 바이트 크기.
pub fn snapshot_bytes_total(prefix_len: usize) -> usize {
    snapshot_bytes_per_rank(prefix_len) * TP_RANKS
}

/// 환경변수 기반 Host RAM Prefix Cache 설정.
#[derive(Debug, Clone, Copy)]
pub struct HostPrefixConfig {
    /// 4개 TP Rank 합산 RAM 용량 상한(바이트). 0이면 캐시 비활성화.
    pub capacity_bytes: u64,
    /// 캐싱·매칭을 적용할 최소 프리픽스 길이(토큰 수, 최소 2).
    pub min_prefix_tokens: usize,
    /// 선택적 고정 간격 체크포인트(0이면 비활성, 양수이면 해당 토큰 배수마다 추가 스냅샷).
    pub stride_tokens: usize,
}

/// Reads Linux `/proc/meminfo` and returns `(mem_total_bytes, mem_available_bytes)`.
pub fn detect_host_ram_bytes() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut ms = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0, ull_total_phys: 0, ull_avail_phys: 0,
            ull_total_page_file: 0, ull_avail_page_file: 0,
            ull_total_virtual: 0, ull_avail_virtual: 0, ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 && ms.ull_total_phys > 0 {
            return Some((ms.ull_total_phys, ms.ull_avail_phys));
        }
        return None;
    }
    #[cfg(not(windows))]
    {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb: Option<u64> = None;
    for line in txt.lines() {
        let mut parts = line.split_whitespace();
        let key = parts.next().unwrap_or("");
        let val = parts.next().and_then(|s| s.parse::<u64>().ok());
        match (key, val) {
            ("MemTotal:", Some(v)) => total_kb = Some(v),
            ("MemAvailable:", Some(v)) => avail_kb = Some(v),
            ("MemFree:", Some(v)) => free_kb = Some(v),
            _ => {}
        }
    }
    let t = total_kb? * 1024;
    let a = avail_kb.or(free_kb).unwrap_or(total_kb.unwrap_or(0)) * 1024;
    Some((t, a))
    }
}

/// Computes a safe default KV pool size (GiB) from GPU VRAM when `LUCY_KV_POOL_GB` is unset.
pub fn resolve_kv_pool_gb(total_vram_gb: Option<f64>, model_vram_est_gb: f64, default_cap_gb: f64) -> (f64, bool) {
    if let Ok(v) = std::env::var("LUCY_KV_POOL_GB") {
        if let Ok(parsed) = v.trim().parse::<f64>() {
            return (parsed.max(0.1), false);
        }
    }
    if let Some(vram) = total_vram_gb {
        let headroom = if vram <= 17.0 { 1.4 } else { 2.0 };
        let raw = (vram - model_vram_est_gb - headroom).clamp(0.5, default_cap_gb);
        let rounded = (raw * 10.0).floor() / 10.0;
        (rounded.max(0.5), true)
    } else {
        (default_cap_gb, true)
    }
}

impl HostPrefixConfig {
    pub fn from_env() -> Self {
        let gb: u64 = match std::env::var("LUCY_RAM_PREFIX_GB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            Some(explicit) => explicit,
            None => {
                if let Some((total_b, avail_b)) = detect_host_ram_bytes() {
                    let total_gb = total_b / (1024 * 1024 * 1024);
                    let avail_gb = avail_b / (1024 * 1024 * 1024);
                    let auto_gb = if avail_gb < 16 {
                        0
                    } else {
                        (avail_gb / 4).clamp(4, 128)
                    };
                    eprintln!(
                        "[Lucy HostPrefix] auto LUCY_RAM_PREFIX_GB={} GiB (host total={} GiB, avail={} GiB)",
                        auto_gb, total_gb, avail_gb
                    );
                    auto_gb
                } else {
                    16
                }
            }
        };
        let min_tokens: usize = std::env::var("LUCY_RAM_PREFIX_MIN_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(2);
        let stride_tokens: usize = std::env::var("LUCY_RAM_PREFIX_STRIDE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        Self {
            capacity_bytes: gb.saturating_mul(1024 * 1024 * 1024),
            min_prefix_tokens: min_tokens,
            stride_tokens,
        }
    }

    pub fn capacity_gb(&self) -> u64 {
        self.capacity_bytes / (1024 * 1024 * 1024)
    }
}

/// `/health` 및 운영 모니터링용 원자적 메트릭.
#[derive(Debug)]
pub struct HostPrefixMetrics {
    pub entries: AtomicUsize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub saved_tokens: AtomicU64,
    pub evictions: AtomicU64,
    pub used_bytes: AtomicU64,
    pub disk_saves: AtomicU64,
    pub disk_loads: AtomicU64,
    pub capacity_bytes: u64,
}

impl HostPrefixMetrics {
    pub fn new(capacity_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            entries: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            saved_tokens: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            disk_saves: AtomicU64::new(0),
            disk_loads: AtomicU64::new(0),
            capacity_bytes,
        })
    }
}

/// 128비트 롤링 해시 + 길이 복합 키.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey {
    pub h1: u64,
    pub h2: u64,
    pub len: usize,
}

/// 이중 독립 롤링 해시 생성기.
#[derive(Debug, Clone, Copy)]
pub struct PrefixHasher {
    h1: u64,
    h2: u64,
    len: usize,
}

impl PrefixHasher {
    pub fn new() -> Self {
        Self {
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, tok: i64) {
        let u = tok as u64;
        self.h1 ^= u.wrapping_add(0x517c_c1b7_2722_0a95);
        self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01b3);

        let mut z = u.wrapping_add(self.len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        self.h2 = self.h2.rotate_left(13) ^ z;
        self.len += 1;
    }

    #[inline]
    pub fn key(&self) -> PrefixKey {
        PrefixKey { h1: self.h1, h2: self.h2, len: self.len }
    }

    pub fn hash_slice(tokens: &[i64]) -> PrefixKey {
        let mut h = Self::new();
        for &t in tokens {
            h.push(t);
        }
        h.key()
    }
}

impl Default for PrefixHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// 각 TP Rank가 보유하는 단일 프리픽스 스냅샷 (연속 flat 버퍼).
pub struct RankSnapshot {
    pub prefix_len: usize,
    pub ple_conv_st: Vec<u8>,
    pub gdn_conv_st: Vec<u8>,
    pub gdn_rec_st: Vec<u8>,
    pub gqa_k_cache: Vec<u8>,
    pub gqa_v_cache: Vec<u8>,
    pub gqa_k_scale: Vec<u8>,
    pub gqa_v_scale: Vec<u8>,
}

impl RankSnapshot {
    pub fn allocate(prefix_len: usize) -> Self {
        let kv_all = GQA_NUM_LAYERS * prefix_len * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
        let sc_all = GQA_NUM_LAYERS * prefix_len * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
        Self::allocate_sized(
            prefix_len,
            PLE_CONV_BYTES_PER_RANK,
            GDN_NUM_LAYERS * GDN_CONV_BYTES_PER_LAYER,
            GDN_NUM_LAYERS * GDN_REC_BYTES_PER_LAYER,
            kv_all,
            sc_all,
        )
    }

    pub fn allocate_sized(
        prefix_len: usize,
        ple_bytes: usize,
        gdn_conv_bytes: usize,
        gdn_rec_bytes: usize,
        gqa_kv_bytes: usize,
        gqa_scale_bytes: usize,
    ) -> Self {
        Self {
            prefix_len,
            ple_conv_st: vec![0u8; ple_bytes],
            gdn_conv_st: vec![0u8; gdn_conv_bytes],
            gdn_rec_st: vec![0u8; gdn_rec_bytes],
            gqa_k_cache: vec![0u8; gqa_kv_bytes],
            gqa_v_cache: vec![0u8; gqa_kv_bytes],
            gqa_k_scale: vec![0u8; gqa_scale_bytes],
            gqa_v_scale: vec![0u8; gqa_scale_bytes],
        }
    }

    pub fn byte_len(&self) -> usize {
        self.ple_conv_st.len()
            + self.gdn_conv_st.len()
            + self.gdn_rec_st.len()
            + self.gqa_k_cache.len()
            + self.gqa_v_cache.len()
            + self.gqa_k_scale.len()
            + self.gqa_v_scale.len()
    }

    pub fn disk_path(dir: &std::path::Path, id: u64, rank: usize) -> std::path::PathBuf {
        dir.join(format!("snap_{:016x}_r{}.bin", id, rank))
    }

    pub fn save_to_disk(&self, dir: &std::path::Path, id: u64, rank: usize) -> Result<(), String> {
        use std::io::Write;
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all: {}", e))?;
        let final_path = Self::disk_path(dir, id, rank);
        let tmp_path = dir.join(format!("snap_{:016x}_r{}.bin.tmp", id, rank));
        let mut f = std::fs::File::create(&tmp_path).map_err(|e| format!("create tmp: {}", e))?;
        f.write_all(b"LCSN0001").map_err(|e| e.to_string())?;
        f.write_all(&(self.prefix_len as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        for slice in [
            &self.ple_conv_st, &self.gdn_conv_st, &self.gdn_rec_st,
            &self.gqa_k_cache, &self.gqa_v_cache, &self.gqa_k_scale, &self.gqa_v_scale,
        ] {
            f.write_all(&(slice.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(slice).map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())?;
        drop(f);
        std::fs::rename(&tmp_path, &final_path).map_err(|e| format!("rename snap: {}", e))?;
        Ok(())
    }

    pub fn load_from_disk(dir: &std::path::Path, id: u64, rank: usize) -> Option<Self> {
        use std::io::Read;
        let path = Self::disk_path(dir, id, rank);
        let mut f = std::fs::File::open(&path).ok()?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).ok()?;
        if &magic != b"LCSN0001" {
            return None;
        }
        let mut u64b = [0u8; 8];
        f.read_exact(&mut u64b).ok()?;
        let prefix_len = u64::from_le_bytes(u64b) as usize;
        let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(7);
        for _ in 0..7 {
            f.read_exact(&mut u64b).ok()?;
            let n = u64::from_le_bytes(u64b) as usize;
            if n > 2 * 1024 * 1024 * 1024 {
                return None;
            }
            let mut v = vec![0u8; n];
            f.read_exact(&mut v).ok()?;
            bufs.push(v);
        }
        let mut it = bufs.into_iter();
        Some(Self {
            prefix_len,
            ple_conv_st: it.next()?,
            gdn_conv_st: it.next()?,
            gdn_rec_st: it.next()?,
            gqa_k_cache: it.next()?,
            gqa_v_cache: it.next()?,
            gqa_k_scale: it.next()?,
            gqa_v_scale: it.next()?,
        })
    }

    pub fn remove_from_disk(dir: &std::path::Path, id: u64, rank: usize) {
        let _ = std::fs::remove_file(Self::disk_path(dir, id, rank));
    }
}

pub fn disk_vault_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var("LUCY_PREFIX_DISK_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// 프리픽스 조회 적중 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixHit {
    pub id: u64,
    pub prefix_len: usize,
    pub ple_prev2: [i64; 2],
    pub first_tok: Option<i32>,
    pub is_full_exact: bool,
}

struct IndexEntry {
    key: PrefixKey,
    tokens: Vec<i64>,
    ple_prev2: [i64; 2],
    first_tok: Option<i32>,
    total_bytes: u64,
    last_used_tick: u64,
}

/// Rank 0 마스터 프리픽스 인덱스 + LRU 관리자.
pub struct HostPrefixIndex {
    cfg: HostPrefixConfig,
    metrics: Arc<HostPrefixMetrics>,
    next_id: u64,
    tick: u64,
    used_bytes: u64,
    entries: HashMap<u64, IndexEntry>,
    by_key: HashMap<PrefixKey, Vec<u64>>,
    len_counts: HashMap<usize, usize>,
}

impl HostPrefixIndex {
    pub fn new(cfg: HostPrefixConfig, metrics: Arc<HostPrefixMetrics>) -> Self {
        Self {
            cfg,
            metrics,
            next_id: 1,
            tick: 0,
            used_bytes: 0,
            entries: HashMap::new(),
            by_key: HashMap::new(),
            len_counts: HashMap::new(),
        }
    }

    pub fn config(&self) -> HostPrefixConfig {
        self.cfg
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.capacity_bytes > 0
    }

    fn find_exact_id(&self, key: PrefixKey, tokens: &[i64]) -> Option<u64> {
        let ids = self.by_key.get(&key)?;
        for &id in ids {
            if let Some(e) = self.entries.get(&id) {
                if e.tokens.as_slice() == tokens {
                    return Some(id);
                }
            }
        }
        None
    }

    pub fn contains_exact(&self, tokens: &[i64]) -> bool {
        if !self.len_counts.contains_key(&tokens.len()) {
            return false;
        }
        let key = PrefixHasher::hash_slice(tokens);
        self.find_exact_id(key, tokens).is_some()
    }

    /// 입력 토큰열에 대해 가장 긴 일치 프리픽스를 찾는다.
    /// - 전체 길이와 같은 엔트리는 `first_tok.is_some()`일 때만 0토큰 완전 스킵으로 채택.
    /// - 적중 시 LRU 틱·히트·절감 토큰 메트릭을 갱신하고, 미스 시(길이 >= min_prefix_tokens) 미스를 기록.
    pub fn lookup_longest(&mut self, prompt_ids: &[i64]) -> Option<PrefixHit> {
        if !self.is_enabled() || prompt_ids.len() < self.cfg.min_prefix_tokens {
            return None;
        }
        if self.entries.is_empty() {
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let total_p = prompt_ids.len();
        let mut hasher = PrefixHasher::new();
        let mut best: Option<PrefixHit> = None;

        for (idx, &tok) in prompt_ids.iter().enumerate() {
            hasher.push(tok);
            let len = idx + 1;
            if len < self.cfg.min_prefix_tokens {
                continue;
            }
            if !self.len_counts.contains_key(&len) {
                continue;
            }
            let key = hasher.key();
            if let Some(id) = self.find_exact_id(key, &prompt_ids[..len]) {
                let e = &self.entries[&id];
                if len == total_p && e.first_tok.is_none() {
                    continue;
                }
                best = Some(PrefixHit {
                    id,
                    prefix_len: len,
                    ple_prev2: e.ple_prev2,
                    first_tok: e.first_tok,
                    is_full_exact: len == total_p,
                });
            }
        }

        if let Some(hit) = best {
            self.tick = self.tick.wrapping_add(1);
            if let Some(e) = self.entries.get_mut(&hit.id) {
                e.last_used_tick = self.tick;
            }
            self.metrics.hits.fetch_add(1, Ordering::Relaxed);
            self.metrics
                .saved_tokens
                .fetch_add(hit.prefix_len as u64, Ordering::Relaxed);
            Some(hit)
        } else {
            self.metrics.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// 프리필 중 스냅샷을 저장할 토큰 오프셋 목록(오름차순, 중복 없음)을 계산한다.
    /// - 1) ChatML `<|im_start|>` 경계(첫 시스템 경계 + 마지막 턴 경계)
    /// - 2) `stride_tokens > 0`인 경우 고정 간격 경계
    /// - 3) `chunk_cap` 배수 경계(추가 분할 비용 0)
    /// - 4) 전체 프롬프트 끝 `prompt_ids.len()`
    pub fn plan_save_points(
        &self,
        prompt_ids: &[i64],
        hit_len: usize,
        chunk_cap: usize,
    ) -> Vec<usize> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let total_p = prompt_ids.len();
        if total_p < self.cfg.min_prefix_tokens || hit_len >= total_p {
            return Vec::new();
        }

        let mut candidates: Vec<usize> = Vec::new();

        // 1. ChatML 턴 경계: pos > 0 && prompt_ids[pos] == IM_START_ID
        let mut first_boundary: Option<usize> = None;
        let mut last_boundary: Option<usize> = None;
        for pos in 1..total_p {
            if prompt_ids[pos] == IM_START_ID && pos > hit_len && pos >= self.cfg.min_prefix_tokens {
                if first_boundary.is_none() {
                    first_boundary = Some(pos);
                }
                last_boundary = Some(pos);
            }
        }
        if let Some(b) = first_boundary {
            candidates.push(b);
        }
        if let Some(b) = last_boundary {
            candidates.push(b);
        }

        // 2. 선택적 고정 간격 경계
        if self.cfg.stride_tokens > 0 {
            let mut pos = ((hit_len / self.cfg.stride_tokens) + 1) * self.cfg.stride_tokens;
            while pos < total_p {
                if pos >= self.cfg.min_prefix_tokens {
                    candidates.push(pos);
                }
                pos += self.cfg.stride_tokens;
            }
        }

        let _ = chunk_cap;

        // 3. 전체 프롬프트 끝
        candidates.push(total_p);

        candidates.sort_unstable();
        candidates.dedup();

        // 이미 동일 프리픽스가 캐시에 있고, 최종 위치에 first_tok 보완이 필요 없는 경우 제외
        candidates
            .into_iter()
            .filter(|&pos| {
                let need_bytes = snapshot_bytes_total(pos) as u64;
                if need_bytes > self.cfg.capacity_bytes {
                    return false;
                }
                !self.contains_exact(&prompt_ids[..pos])
            })
            .collect()
    }

    /// 새 스냅샷 슬롯을 예약하고, 용량 초과 시 퇴출할 엔트리 ID 목록을 함께 반환한다.
    /// `pin_id`가 주어지면 해당 엔트리는 절대 퇴출하지 않는다(비동기 H2D 안전 보장).
    pub fn reserve_insert(
        &mut self,
        tokens: Vec<i64>,
        ple_prev2: [i64; 2],
        first_tok: Option<i32>,
        pin_id: Option<u64>,
    ) -> Option<(u64, Vec<u64>)> {
        if !self.is_enabled() || tokens.len() < self.cfg.min_prefix_tokens {
            return None;
        }
        let total_bytes = snapshot_bytes_total(tokens.len()) as u64;
        if total_bytes > self.cfg.capacity_bytes {
            return None;
        }

        let key = PrefixHasher::hash_slice(&tokens);
        if let Some(existing_id) = self.find_exact_id(key, &tokens) {
            self.tick = self.tick.wrapping_add(1);
            if let Some(e) = self.entries.get_mut(&existing_id) {
                e.last_used_tick = self.tick;
                if e.first_tok.is_none() && first_tok.is_some() {
                    e.first_tok = first_tok;
                }
            }
            return None;
        }

        // LRU 퇴출 (pin_id 제외)
        let mut evicted = Vec::new();
        while self.used_bytes.saturating_add(total_bytes) > self.cfg.capacity_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(&id, _)| Some(id) != pin_id)
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(&id, _)| id);
            match victim {
                Some(vid) => {
                    self.remove_entry(vid);
                    evicted.push(vid);
                    self.metrics.evictions.fetch_add(1, Ordering::Relaxed);
                }
                None => {
                    // pin된 엔트리만으로 용량이 가득 찬 경우 저장 포기
                    self.sync_metrics();
                    return None;
                }
            }
        }

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.tick = self.tick.wrapping_add(1);
        let len = tokens.len();

        self.entries.insert(
            id,
            IndexEntry {
                key,
                tokens,
                ple_prev2,
                first_tok,
                total_bytes,
                last_used_tick: self.tick,
            },
        );
        self.by_key.entry(key).or_default().push(id);
        *self.len_counts.entry(len).or_insert(0) += 1;
        self.used_bytes = self.used_bytes.saturating_add(total_bytes);
        self.sync_metrics();

        Some((id, evicted))
    }

    /// `is_last` 청크에서 argmax 확정 직후 `first_tok`을 기록한다.
    pub fn set_first_tok(&mut self, id: u64, first_tok: i32) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.first_tok = Some(first_tok);
        }
    }

    fn remove_entry(&mut self, id: u64) {
        if let Some(e) = self.entries.remove(&id) {
            self.used_bytes = self.used_bytes.saturating_sub(e.total_bytes);
            if let Some(list) = self.by_key.get_mut(&e.key) {
                list.retain(|&x| x != id);
                if list.is_empty() {
                    self.by_key.remove(&e.key);
                }
            }
            let len = e.tokens.len();
            if let Some(cnt) = self.len_counts.get_mut(&len) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.len_counts.remove(&len);
                }
            }
        }
    }

    fn sync_metrics(&self) {
        self.metrics.entries.store(self.entries.len(), Ordering::Relaxed);
        self.metrics.used_bytes.store(self.used_bytes, Ordering::Relaxed);
    }

    pub fn save_disk_index(&self, dir: &std::path::Path) -> Result<(), String> {
        use std::io::Write;
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all: {}", e))?;
        let final_path = dir.join("index.bin");
        let tmp_path = dir.join("index.bin.tmp");
        let mut f = std::fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
        f.write_all(b"LCKV0001").map_err(|e| e.to_string())?;
        f.write_all(&self.next_id.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&self.tick.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&(self.entries.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for (&id, e) in &self.entries {
            f.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.key.h1.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.key.h2.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(e.key.len as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.ple_prev2[0].to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.ple_prev2[1].to_le_bytes()).map_err(|e| e.to_string())?;
            let ft = e.first_tok.unwrap_or(i32::MIN);
            f.write_all(&ft.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.total_bytes.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&e.last_used_tick.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(e.tokens.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for &t in &e.tokens {
                f.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        f.flush().map_err(|e| e.to_string())?;
        drop(f);
        std::fs::rename(&tmp_path, &final_path).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_disk_index(&mut self, dir: &std::path::Path) -> usize {
        use std::io::Read;
        let path = dir.join("index.bin");
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_err() || &magic != b"LCKV0001" {
            return 0;
        }
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        if f.read_exact(&mut b8).is_err() { return 0; }
        let next_id = u64::from_le_bytes(b8);
        if f.read_exact(&mut b8).is_err() { return 0; }
        let tick = u64::from_le_bytes(b8);
        if f.read_exact(&mut b4).is_err() { return 0; }
        let count = u32::from_le_bytes(b4) as usize;
        let mut loaded = 0usize;
        for _ in 0..count {
            if f.read_exact(&mut b8).is_err() { break; }
            let id = u64::from_le_bytes(b8);
            if f.read_exact(&mut b8).is_err() { break; }
            let h1 = u64::from_le_bytes(b8);
            if f.read_exact(&mut b8).is_err() { break; }
            let h2 = u64::from_le_bytes(b8);
            if f.read_exact(&mut b8).is_err() { break; }
            let klen = u64::from_le_bytes(b8) as usize;
            if f.read_exact(&mut b8).is_err() { break; }
            let p0 = i64::from_le_bytes(b8);
            if f.read_exact(&mut b8).is_err() { break; }
            let p1 = i64::from_le_bytes(b8);
            if f.read_exact(&mut b4).is_err() { break; }
            let ft_raw = i32::from_le_bytes(b4);
            let first_tok = if ft_raw == i32::MIN { None } else { Some(ft_raw) };
            if f.read_exact(&mut b8).is_err() { break; }
            let total_bytes = u64::from_le_bytes(b8);
            if f.read_exact(&mut b8).is_err() { break; }
            let last_used_tick = u64::from_le_bytes(b8);
            if f.read_exact(&mut b4).is_err() { break; }
            let tlen = u32::from_le_bytes(b4) as usize;
            if tlen > 1_048_576 { break; }
            let mut tokens = Vec::with_capacity(tlen);
            let mut ok = true;
            for _ in 0..tlen {
                if f.read_exact(&mut b8).is_err() { ok = false; break; }
                tokens.push(i64::from_le_bytes(b8));
            }
            if !ok || !RankSnapshot::disk_path(dir, id, 0).exists() {
                continue;
            }
            if self.cfg.capacity_bytes > 0 && self.used_bytes.saturating_add(total_bytes) > self.cfg.capacity_bytes {
                continue;
            }
            let key = PrefixKey { h1, h2, len: klen };
            self.entries.insert(id, IndexEntry {
                key, tokens, ple_prev2: [p0, p1], first_tok, total_bytes, last_used_tick,
            });
            self.by_key.entry(key).or_default().push(id);
            *self.len_counts.entry(klen).or_insert(0) += 1;
            self.used_bytes = self.used_bytes.saturating_add(total_bytes);
            loaded += 1;
        }
        self.next_id = self.next_id.max(next_id);
        self.tick = self.tick.max(tick);
        self.sync_metrics();
        loaded
    }
}


/// Paged INT8 KV 캐시 메트릭 (`/health` 노출용).
#[derive(Debug)]
pub struct KvPoolMetrics {
    pub pages_total: usize,
    pub pages_used: AtomicUsize,
    pub tokens_capacity: usize,
}

impl KvPoolMetrics {
    pub fn new(pages_total: usize) -> Arc<Self> {
        Arc::new(Self {
            pages_total,
            pages_used: AtomicUsize::new(0),
            tokens_capacity: pages_total * KV_PAGE_SIZE,
        })
    }
}

/// Rank 0 전용 동적 Paged KV 물리 페이지 할당기 (12개 GQA 층 공용).
pub struct KvPagePool {
    max_pages_per_slot: usize,
    total_pages: usize,
    free_list: Vec<i32>,
    slot_pages: Vec<Vec<i32>>,
}

impl KvPagePool {
    pub fn new(max_slots: usize, max_pages_per_slot: usize, total_pages: usize) -> Self {
        let mut free_list = Vec::with_capacity(total_pages);
        for p in (0..total_pages).rev() {
            free_list.push(p as i32);
        }
        Self {
            max_pages_per_slot,
            total_pages,
            free_list,
            slot_pages: (0..max_slots).map(|_| Vec::new()).collect(),
        }
    }

    pub fn total_pages(&self) -> usize { self.total_pages }
    pub fn free_pages(&self) -> usize { self.free_list.len() }
    pub fn used_pages(&self) -> usize { self.total_pages - self.free_list.len() }

    pub fn can_admit(&self, needed_tokens: usize) -> bool {
        let need = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        need <= self.max_pages_per_slot && self.free_list.len() >= need
    }

    /// 슬롯에 `needed_tokens`를 수용할 수 있도록 부족한 페이지만 동적 할당한다.
    /// 새 페이지가 할당되었으면 Ok(true), 이미 충분했으면 Ok(false), 풀 부족이면 Err(()).
    pub fn ensure_pages(&mut self, slot: usize, needed_tokens: usize, flat_pt: &mut [i32]) -> Result<bool, ()> {
        let need = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        if need > self.max_pages_per_slot {
            return Err(());
        }
        let cur = self.slot_pages[slot].len();
        if need <= cur {
            return Ok(false);
        }
        let add = need - cur;
        if self.free_list.len() < add {
            return Err(());
        }
        let base_off = slot * self.max_pages_per_slot;
        for i in 0..add {
            let phys = self.free_list.pop().unwrap();
            self.slot_pages[slot].push(phys);
            flat_pt[base_off + cur + i] = phys;
        }
        Ok(true)
    }

    pub fn free_slot(&mut self, slot: usize, flat_pt: &mut [i32]) -> bool {
        if self.slot_pages[slot].is_empty() {
            return false;
        }
        let base_off = slot * self.max_pages_per_slot;
        let n = self.slot_pages[slot].len();
        for i in 0..n {
            flat_pt[base_off + i] = -1;
        }
        while let Some(phys) = self.slot_pages[slot].pop() {
            self.free_list.push(phys);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_bytes_math_and_alloc() {
        let snap = RankSnapshot::allocate(512);
        assert_eq!(snap.ple_conv_st.len(), 184_320);
        assert_eq!(snap.gdn_conv_st.len(), 36 * 15_360);
        assert_eq!(snap.gdn_rec_st.len(), 36 * 786_432);
        assert_eq!(snap.gqa_k_cache.len(), 12 * 512 * 256); assert_eq!(snap.gqa_k_scale.len(), 12 * 512 * 2);
        assert_eq!(snap.gqa_v_cache.len(), 12 * 512 * 256); assert_eq!(snap.gqa_v_scale.len(), 12 * 512 * 2);
        assert_eq!(snap.byte_len(), snapshot_bytes_per_rank(512));
        assert_eq!(snapshot_bytes_total(512), snap.byte_len() * 4);
    }

    #[test]
    fn longest_prefix_and_full_exact_hit() {
        let cap = 2 * 1024 * 1024 * 1024u64; // 2 GiB
        let cfg = HostPrefixConfig { capacity_bytes: cap, min_prefix_tokens: 8, stride_tokens: 0 };
        let metrics = HostPrefixMetrics::new(cap);
        let mut idx = HostPrefixIndex::new(cfg, Arc::clone(&metrics));

        let sys: Vec<i64> = (100..116).collect(); // 16 tokens
        let mut full = sys.clone();
        full.extend(200..216); // 32 tokens

        // 초기 미스
        assert!(idx.lookup_longest(&full).is_none());
        assert_eq!(metrics.misses.load(Ordering::Relaxed), 1);

        // 시스템 프리픽스 저장 (first_tok 없음)
        let (id_sys, ev1) = idx.reserve_insert(sys.clone(), [114, 115], None, None).unwrap();
        assert!(ev1.is_empty());

        // 부분 히트 검증
        let hit = idx.lookup_longest(&full).unwrap();
        assert_eq!(hit.id, id_sys);
        assert_eq!(hit.prefix_len, 16);
        assert_eq!(hit.ple_prev2, [114, 115]);
        assert!(!hit.is_full_exact);

        // 동일 길이(16)이지만 first_tok == None이면 완전 스킵 불가 -> None
        assert!(idx.lookup_longest(&sys).is_none());

        // 전체 프롬프트 저장 후 first_tok 기록
        let (id_full, _) = idx.reserve_insert(full.clone(), [214, 215], None, None).unwrap();
        idx.set_first_tok(id_full, 777);

        // 동일 전체 프롬프트 재요청 -> 0토큰 완전 히트
        let hit2 = idx.lookup_longest(&full).unwrap();
        assert_eq!(hit2.id, id_full);
        assert_eq!(hit2.prefix_len, 32);
        assert_eq!(hit2.first_tok, Some(777));
        assert!(hit2.is_full_exact);
        assert_eq!(metrics.hits.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.saved_tokens.load(Ordering::Relaxed), 16 + 32);
    }

    #[test]
    fn lru_eviction_and_pin_protection() {
        // 정확히 2개 엔트리(64토큰 기준 약 113.8 MiB * 2 = 227.6 MiB)만 들어가는 용량
        let one = snapshot_bytes_total(64) as u64;
        let cap = one * 2 + 1024;
        let cfg = HostPrefixConfig { capacity_bytes: cap, min_prefix_tokens: 64, stride_tokens: 0 };
        let metrics = HostPrefixMetrics::new(cap);
        let mut idx = HostPrefixIndex::new(cfg, Arc::clone(&metrics));

        let p1: Vec<i64> = (1..=64).collect();
        let p2: Vec<i64> = (101..=164).collect();
        let p3: Vec<i64> = (201..=264).collect();

        let (id1, ev1) = idx.reserve_insert(p1.clone(), [63, 64], Some(10), None).unwrap();
        let (id2, ev2) = idx.reserve_insert(p2.clone(), [163, 164], Some(20), None).unwrap();
        assert!(ev1.is_empty() && ev2.is_empty());
        assert_eq!(metrics.entries.load(Ordering::Relaxed), 2);

        // p1을 한 번 더 조회해 최근 사용으로 승격 -> p2가 LRU 후보
        let h1 = idx.lookup_longest(&p1).unwrap();
        assert_eq!(h1.id, id1);

        // p2를 pin하면 p1이 퇴출되어야 함
        let (id3, ev3) = idx.reserve_insert(p3.clone(), [263, 264], Some(30), Some(id2)).unwrap();
        assert_eq!(ev3, vec![id1]);
        assert_ne!(id3, id2);
        assert_eq!(metrics.entries.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.evictions.load(Ordering::Relaxed), 1);
        assert!(idx.lookup_longest(&p1).is_none());
        assert!(idx.lookup_longest(&p2).is_some());
    }

    #[test]
    fn plan_save_points_chatml_and_stride() {
        let cap = 4 * 1024 * 1024 * 1024u64;
        let cfg = HostPrefixConfig { capacity_bytes: cap, min_prefix_tokens: 64, stride_tokens: 256 };
        let metrics = HostPrefixMetrics::new(cap);
        let idx = HostPrefixIndex::new(cfg, metrics);

        // [0..120]: system, [120]: IM_START_ID, [120..400]: user, [400]: IM_START_ID, [400..600]: assistant+user
        let mut prompt = vec![10i64; 600];
        prompt[0] = IM_START_ID;
        prompt[120] = IM_START_ID;
        prompt[400] = IM_START_ID;

        let pts = idx.plan_save_points(&prompt, 0, 2048);
        assert_eq!(pts, vec![120, 256, 400, 512, 600]);

        // hit_len = 120이면 120 이후만 계획
        let pts2 = idx.plan_save_points(&prompt, 120, 2048);
        assert_eq!(pts2, vec![256, 400, 512, 600]);
    }

    #[test]
    fn disabled_cache_is_noop() {
        let cfg = HostPrefixConfig { capacity_bytes: 0, min_prefix_tokens: 64, stride_tokens: 0 };
        let metrics = HostPrefixMetrics::new(0);
        let mut idx = HostPrefixIndex::new(cfg, metrics);
        let p: Vec<i64> = (1..=128).collect();
        assert!(!idx.is_enabled());
        assert!(idx.lookup_longest(&p).is_none());
        assert!(idx.plan_save_points(&p, 0, 2048).is_empty());
        assert!(idx.reserve_insert(p, [127, 128], Some(1), None).is_none());
    }

    #[test]
    fn kv_page_pool_alloc_free_backpressure() {
        let mut pool = KvPagePool::new(4, 16, 10);
        let mut pt = vec![-1i32; 4 * 16];
        assert!(pool.can_admit(64 * 6));
        assert!(!pool.can_admit(64 * 11));
        assert_eq!(pool.ensure_pages(0, 130, &mut pt), Ok(true));
        assert_eq!(pool.used_pages(), 3);
        assert_eq!(pool.ensure_pages(0, 180, &mut pt), Ok(false));
        assert_eq!(pool.ensure_pages(0, 193, &mut pt), Ok(true));
        assert_eq!(pool.used_pages(), 4);
        assert_eq!(pool.ensure_pages(1, 64 * 7, &mut pt), Err(()));
        assert_eq!(pool.ensure_pages(1, 64 * 6, &mut pt), Ok(true));
        assert_eq!(pool.free_pages(), 0);
        assert!(pool.free_slot(0, &mut pt));
        assert_eq!(pool.free_pages(), 4);
        assert_eq!(pt[0], -1);
    }

    #[test]
    fn disk_vault_roundtrip_across_restart() {
        let tmp = std::env::temp_dir().join(format!("lucy_kv_vault_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cfg = HostPrefixConfig { capacity_bytes: 1024 * 1024 * 1024, min_prefix_tokens: 4, stride_tokens: 0 };
        let m1 = HostPrefixMetrics::new(cfg.capacity_bytes);
        let mut idx1 = HostPrefixIndex::new(cfg, m1);
        let toks: Vec<i64> = (100..116).collect();
        let (id, ev) = idx1.reserve_insert(toks.clone(), [114, 115], Some(777), None).unwrap();
        assert!(ev.is_empty());
        let mut snap = RankSnapshot::allocate(toks.len());
        snap.ple_conv_st[0] = 0x5A;
        snap.gqa_k_cache[0] = 0xA5;
        snap.save_to_disk(&tmp, id, 0).unwrap();
        idx1.save_disk_index(&tmp).unwrap();
        let m2 = HostPrefixMetrics::new(cfg.capacity_bytes);
        let mut idx2 = HostPrefixIndex::new(cfg, m2);
        assert_eq!(idx2.load_disk_index(&tmp), 1);
        let hit = idx2.lookup_longest(&toks).unwrap();
        assert_eq!(hit.id, id);
        assert_eq!(hit.first_tok, Some(777));
        assert!(hit.is_full_exact);
        let loaded = RankSnapshot::load_from_disk(&tmp, hit.id, 0).unwrap();
        assert_eq!(loaded.prefix_len, toks.len());
        assert_eq!(loaded.ple_conv_st[0], 0x5A);
        assert_eq!(loaded.gqa_k_cache[0], 0xA5);
        RankSnapshot::remove_from_disk(&tmp, id, 0);
        assert!(RankSnapshot::load_from_disk(&tmp, id, 0).is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
