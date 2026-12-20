//! Layer 2: Shared Paged KV Block Pool (promoted from `host_prefix_cache::KvPagePool`),
//! CoW GPU Prefix Sharing (`refcnt` + chain hash + LRU recycle), Hybrid Recurrent Checkpoint
//! Vault (`C_step = 256`, `blk_to_ckpts` zero-dangling invariant, GDSF eviction), and
//! NUMA-Local L2 Pinned RAM Vault (`mbind` on Linux with portable fallback).
//!
//! Pure Rust stdlib only (zero external crates).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Fixed logical-to-physical KV page granularity (64 tokens/page, shared across Qwen4, Mistral 5, Muse-Glimmer, DenseGQA).
pub const KV_PAGE_SIZE: usize = 64;

/// Default periodic checkpoint stride for hybrid recurrent + paged KV models (4 pages = 256 tokens).
pub const HYBRID_CKPT_STRIDE: usize = 256;

/// Shared atomic metrics for `/health` and `smart_router` KV-pressure routing.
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

    #[inline]
    pub fn free_pages(&self) -> usize {
        self.pages_total.saturating_sub(self.pages_used.load(Ordering::Relaxed))
    }
}

/// Chain hash for CoW KV page deduplication: `fnv1a64(parent_hash || vis_tag || tokens[..])`.
pub fn chain_page_hash(parent_hash: u64, vis_tag: u64, tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325u64 ^ parent_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for b in vis_tag.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Rank-0 dynamic Paged KV physical page allocator with 100% backward-compatible API
/// (`can_admit`, `ensure_pages`, `free_slot`) plus CoW prefix sharing (`refcnt`,
/// `hash_to_page`, `lru_cached`, `retain_shared_page`, `seal_slot_page`) and atomic OOM rollback.
pub struct KvPagePool {
    max_pages_per_slot: usize,
    total_pages: usize,
    free_list: Vec<i32>,
    slot_pages: Vec<Vec<i32>>,
    // CoW extensions (Report #113)
    refcnt: Vec<u32>,
    page_hash: Vec<Option<u64>>,
    hash_to_page: HashMap<u64, i32>,
    lru_cached: VecDeque<i32>,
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
            refcnt: vec![0u32; total_pages],
            page_hash: vec![None; total_pages],
            hash_to_page: HashMap::new(),
            lru_cached: VecDeque::new(),
        }
    }

    pub fn total_pages(&self) -> usize { self.total_pages }
    pub fn max_pages_per_slot(&self) -> usize { self.max_pages_per_slot }
    pub fn free_pages(&self) -> usize { self.free_list.len() + self.lru_cached.len() }
    pub fn cached_evictable_pages(&self) -> usize { self.lru_cached.len() }
    pub fn used_pages(&self) -> usize { self.total_pages.saturating_sub(self.free_pages()) }
    pub fn refcnt_of(&self, phys: i32) -> u32 {
        self.refcnt.get(phys as usize).copied().unwrap_or(0)
    }

    pub fn can_admit(&self, needed_tokens: usize) -> bool {
        let need = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        need <= self.max_pages_per_slot && self.free_pages() >= need
    }

    /// Internal helper: pop 1 physical page from `free_list` or evict oldest zero-refcnt page from `lru_cached`.
    /// Returns `(phys_page, evicted_page_opt)`.
    fn alloc_one_page(&mut self) -> Option<(i32, Option<i32>)> {
        if let Some(p) = self.free_list.pop() {
            self.refcnt[p as usize] = 1;
            return Some((p, None));
        }
        while let Some(p) = self.lru_cached.pop_front() {
            let pu = p as usize;
            if self.refcnt[pu] == 0 {
                if let Some(h) = self.page_hash[pu].take() {
                    if self.hash_to_page.get(&h).copied() == Some(p) {
                        self.hash_to_page.remove(&h);
                    }
                }
                self.refcnt[pu] = 1;
                return Some((p, Some(p)));
            }
        }
        None
    }

    /// Dynamically allocate missing pages for `slot` to hold `needed_tokens`.
    /// Atomic OOM rollback: if insufficient pages exist, leaves `slot_pages` and `flat_pt` untouched and returns `Err(())`.
    pub fn ensure_pages(&mut self, slot: usize, needed_tokens: usize, flat_pt: &mut [i32]) -> Result<bool, ()> {
        self.ensure_pages_tracking_evictions(slot, needed_tokens, flat_pt, &mut Vec::new())
    }

    /// Same as `ensure_pages` while recording any evicted cached page IDs so `HybridPrefixVault` can cascade-invalidate.
    pub fn ensure_pages_tracking_evictions(
        &mut self,
        slot: usize,
        needed_tokens: usize,
        flat_pt: &mut [i32],
        evicted_out: &mut Vec<i32>,
    ) -> Result<bool, ()> {
        if slot >= self.slot_pages.len() {
            return Err(());
        }
        let need = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        if need > self.max_pages_per_slot {
            return Err(());
        }
        let cur = self.slot_pages[slot].len();
        if need <= cur {
            return Ok(false);
        }
        let add = need - cur;
        if self.free_pages() < add {
            return Err(());
        }
        let base_off = slot * self.max_pages_per_slot;
        if base_off + need > flat_pt.len() {
            return Err(());
        }
        let mut newly_alloc = Vec::with_capacity(add);
        for _ in 0..add {
            match self.alloc_one_page() {
                Some((phys, ev)) => {
                    newly_alloc.push(phys);
                    if let Some(ep) = ev {
                        evicted_out.push(ep);
                    }
                }
                None => {
                    // Atomic rollback (should be unreachable given free_pages() >= add)
                    for p in newly_alloc {
                        self.refcnt[p as usize] = 0;
                        self.free_list.push(p);
                    }
                    return Err(());
                }
            }
        }
        for (i, phys) in newly_alloc.into_iter().enumerate() {
            self.slot_pages[slot].push(phys);
            flat_pt[base_off + cur + i] = phys;
        }
        Ok(true)
    }

    /// Attach an existing sealed CoW page matching `hash` to `slot` as its next logical page (0-copy, refcnt += 1).
    pub fn retain_shared_page(&mut self, slot: usize, hash: u64, flat_pt: &mut [i32]) -> Option<i32> {
        if slot >= self.slot_pages.len() {
            return None;
        }
        let cur = self.slot_pages[slot].len();
        if cur >= self.max_pages_per_slot {
            return None;
        }
        let pt_idx = slot.checked_mul(self.max_pages_per_slot)?.checked_add(cur)?;
        if pt_idx >= flat_pt.len() {
            return None;
        }
        let phys = *self.hash_to_page.get(&hash)?;
        let pu = phys as usize;
        if self.refcnt[pu] == 0 {
            // Resurrect from evictable LRU
            if let Some(pos) = self.lru_cached.iter().position(|&x| x == phys) {
                self.lru_cached.remove(pos);
            }
        }
        self.refcnt[pu] = self.refcnt[pu].saturating_add(1);
        self.slot_pages[slot].push(phys);
        flat_pt[pt_idx] = phys;
        Some(phys)
    }

    /// Seal `slot`'s `logical_idx` page under chain `hash` so future requests can CoW-share it.
    pub fn seal_slot_page(&mut self, slot: usize, logical_idx: usize, hash: u64) -> Option<i32> {
        let phys = *self.slot_pages.get(slot)?.get(logical_idx)?;
        let pu = phys as usize;
        if self.page_hash[pu].is_none() && !self.hash_to_page.contains_key(&hash) {
            self.page_hash[pu] = Some(hash);
            self.hash_to_page.insert(hash, phys);
        }
        Some(phys)
    }

    /// Prepare a CoW fork if `slot`'s `logical_idx` page is shared (`refcnt > 1`).
    /// Returns `Ok(Some((src_phys, dst_phys)))` if caller must copy `src_phys -> dst_phys` via GPU kernel,
    /// or `Ok(None)` if page is already exclusively owned (`refcnt == 1`).
    pub fn prepare_cow_write(
        &mut self,
        slot: usize,
        logical_idx: usize,
        flat_pt: &mut [i32],
        evicted_out: &mut Vec<i32>,
    ) -> Result<Option<(i32, i32)>, ()> {
        let old_phys = *self.slot_pages.get(slot).and_then(|v| v.get(logical_idx)).ok_or(())?;
        let pt_idx = slot.checked_mul(self.max_pages_per_slot).and_then(|b| b.checked_add(logical_idx)).ok_or(())?;
        if pt_idx >= flat_pt.len() {
            return Err(());
        }
        let ou = old_phys as usize;
        if self.refcnt[ou] <= 1 {
            // Exclusive owner: unseal hash and notify dependents because contents will mutate in-place
            if let Some(h) = self.page_hash[ou].take() {
                if self.hash_to_page.get(&h).copied() == Some(old_phys) {
                    self.hash_to_page.remove(&h);
                }
                evicted_out.push(old_phys);
            }
            return Ok(None);
        }
        let (new_phys, ev) = self.alloc_one_page().ok_or(())?;
        if let Some(ep) = ev {
            evicted_out.push(ep);
        }
        self.refcnt[ou] -= 1;
        self.slot_pages[slot][logical_idx] = new_phys;
        flat_pt[pt_idx] = new_phys;
        Ok(Some((old_phys, new_phys)))
    }

    /// Release all pages held by `slot`. Sealed pages whose `refcnt` drops to 0 move to `lru_cached` for O(1) reuse.
    pub fn free_slot(&mut self, slot: usize, flat_pt: &mut [i32]) -> bool {
        if slot >= self.slot_pages.len() || self.slot_pages[slot].is_empty() {
            return false;
        }
        let base_off = slot * self.max_pages_per_slot;
        let n = self.slot_pages[slot].len();
        for i in 0..n {
            if base_off + i < flat_pt.len() {
                flat_pt[base_off + i] = -1;
            }
        }
        while let Some(phys) = self.slot_pages[slot].pop() {
            let pu = phys as usize;
            if self.refcnt[pu] > 0 {
                self.refcnt[pu] -= 1;
            }
            if self.refcnt[pu] == 0 {
                if self.page_hash[pu].is_some() {
                    self.lru_cached.push_back(phys);
                } else {
                    self.free_list.push(phys);
                }
            }
        }
        true
    }

    /// Verify zero page leaks, exact refcounts from `slot_pages`, and disjoint partition of `0..total_pages`.
    pub fn verify_no_leaks(&self) -> bool {
        let mut exp_ref = vec![0u32; self.total_pages];
        for pages in &self.slot_pages {
            for &p in pages {
                if p < 0 || (p as usize) >= self.total_pages {
                    return false;
                }
                exp_ref[p as usize] = exp_ref[p as usize].saturating_add(1);
            }
        }
        if exp_ref != self.refcnt {
            return false;
        }
        let mut seen = vec![0u8; self.total_pages];
        for (p, &rc) in self.refcnt.iter().enumerate() {
            if rc > 0 {
                seen[p] = seen[p].saturating_add(1);
            }
        }
        for &p in &self.lru_cached {
            if p < 0 || (p as usize) >= self.total_pages {
                return false;
            }
            let pu = p as usize;
            if self.refcnt[pu] != 0 || self.page_hash[pu].is_none() {
                return false;
            }
            seen[pu] = seen[pu].saturating_add(1);
        }
        for &p in &self.free_list {
            if p < 0 || (p as usize) >= self.total_pages {
                return false;
            }
            let pu = p as usize;
            if self.refcnt[pu] != 0 || self.page_hash[pu].is_some() {
                return false;
            }
            seen[pu] = seen[pu].saturating_add(1);
        }
        seen.iter().all(|&c| c == 1)
    }
}

// ---- HybridPrefixVault (Report #111): CoW Paged KV + C_step=256 Recurrent Checkpoints + GDSF ----

#[derive(Debug, Clone)]
pub struct HybridCkptEntry {
    pub id: u64,
    pub chain_hash: u64,
    pub token_len: usize,
    pub kv_pages: Vec<i32>,
    pub state_bytes: usize,
    pub freq: u64,
    pub priority: f64,
}

/// Paired KV-page + recurrent-state checkpoint index with reverse `blk_to_ckpts` cascade
/// eviction (`dangling_ckpts == 0`) and GDSF (`prio = L + freq * cost / size`) policy.
pub struct HybridPrefixVault {
    capacity_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    inflation_l: f64,
    entries: HashMap<u64, HybridCkptEntry>,       // id -> entry
    hash_to_id: HashMap<u64, u64>,                // chain_hash -> id
    blk_to_ckpts: HashMap<i32, HashSet<u64>>,
    ghost_freq: HashMap<u64, u64>,     // phys_page -> dependent ckpt ids
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub cascade_evictions: u64,
}

impl HybridPrefixVault {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            next_id: 1,
            inflation_l: 0.0,
            entries: HashMap::new(),
            hash_to_id: HashMap::new(),
            blk_to_ckpts: HashMap::new(),
            ghost_freq: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            cascade_evictions: 0,
        }
    }

    pub fn used_bytes(&self) -> usize { self.used_bytes }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 { 0.0 } else { self.hits as f64 / tot as f64 }
    }

    #[inline]
    fn gdsf_priority(inflation_l: f64, freq: u64, token_len: usize, size_bytes: usize) -> f64 {
        let cost = (token_len.max(1)) as f64;
        let sz = (size_bytes.max(1)) as f64;
        inflation_l + (freq as f64) * (cost / sz)
    }

    /// Insert or refresh a checkpoint bound to `kv_pages`. Evicts lowest GDSF priority entries when full.
    /// Returns `(ckpt_id, evicted_ids)`.
    pub fn insert(
        &mut self,
        chain_hash: u64,
        token_len: usize,
        kv_pages: Vec<i32>,
        state_bytes: usize,
    ) -> Option<(u64, Vec<u64>)> {
        if self.capacity_bytes == 0 || state_bytes == 0 || state_bytes > self.capacity_bytes {
            return None;
        }
        let mut pre_evicted = Vec::new();
        if let Some(&eid) = self.hash_to_id.get(&chain_hash) {
            let same = self.entries.get(&eid)
                .map(|e| e.token_len == token_len && e.kv_pages == kv_pages && e.state_bytes == state_bytes)
                .unwrap_or(false);
            if same {
                if let Some(e) = self.entries.get_mut(&eid) {
                    e.freq = e.freq.saturating_add(1);
                    e.priority = Self::gdsf_priority(self.inflation_l, e.freq, e.token_len, e.state_bytes);
                    return Some((eid, Vec::new()));
                }
            } else if self.remove_entry(eid).is_some() {
                pre_evicted.push(eid);
            }
        }
        let init_freq = self.ghost_freq.get(&chain_hash).copied().unwrap_or(0).saturating_add(1);
        let cand_prio = Self::gdsf_priority(self.inflation_l, init_freq, token_len, state_bytes);
        let mut evicted = pre_evicted;
        if self.used_bytes.saturating_add(state_bytes) > self.capacity_bytes {
            let mut ordered: Vec<(f64, u64, usize)> = self.entries.values()
                .map(|e| (e.priority, e.id, e.state_bytes))
                .collect();
            ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let needed = self.used_bytes.saturating_add(state_bytes) - self.capacity_bytes;
            let mut freed = 0usize;
            let mut max_v_prio = 0.0f64;
            let mut victims = Vec::new();
            for (vp, vid, vsz) in ordered {
                victims.push(vid);
                freed += vsz;
                if vp > max_v_prio { max_v_prio = vp; }
                if freed >= needed { break; }
            }
            if freed < needed || max_v_prio > cand_prio {
                if self.ghost_freq.len() >= 512 {
                    self.ghost_freq.clear();
                }
                self.ghost_freq.insert(chain_hash, init_freq);
                return None;
            }
            for vid in victims {
                if let Some(v) = self.remove_entry(vid) {
                    self.inflation_l = self.inflation_l.max(v.priority);
                    self.evictions += 1;
                    evicted.push(vid);
                }
            }
        }
        self.ghost_freq.remove(&chain_hash);
        let id = self.next_id;
        self.next_id += 1;
        let prio = Self::gdsf_priority(self.inflation_l, init_freq, token_len, state_bytes);
        for &blk in &kv_pages {
            self.blk_to_ckpts.entry(blk).or_default().insert(id);
        }
        self.used_bytes += state_bytes;
        self.hash_to_id.insert(chain_hash, id);
        self.entries.insert(id, HybridCkptEntry {
            id,
            chain_hash,
            token_len,
            kv_pages,
            state_bytes,
            freq: init_freq,
            priority: prio,
        });
        Some((id, evicted))
    }

    /// Lookup longest checkpoint matching `(chain_hash, token_len)` boundary candidates (order-independent).
    pub fn lookup_longest(&mut self, boundary_hashes: &[(u64, usize)]) -> Option<HybridCkptEntry> {
        let mut best_id: Option<u64> = None;
        let mut best_len: usize = 0;
        for &(h, tok_len) in boundary_hashes {
            if let Some(&id) = self.hash_to_id.get(&h) {
                if let Some(e) = self.entries.get(&id) {
                    if e.token_len == tok_len && e.token_len >= best_len {
                        best_len = e.token_len;
                        best_id = Some(id);
                    }
                }
            }
        }
        if let Some(id) = best_id {
            if let Some(e) = self.entries.get_mut(&id) {
                e.freq = e.freq.saturating_add(1);
                e.priority = Self::gdsf_priority(self.inflation_l, e.freq, e.token_len, e.state_bytes);
                self.hits += 1;
                return Some(e.clone());
            }
        }
        self.misses += 1;
        None
    }

    /// Cascade-remove all checkpoints that depend on evicted KV physical page `phys_blk` (`dangling_ckpts == 0`).
    pub fn on_kv_page_evicted(&mut self, phys_blk: i32) -> Vec<u64> {
        let mut removed = Vec::new();
        if let Some(ids) = self.blk_to_ckpts.remove(&phys_blk) {
            for id in ids {
                if self.remove_entry(id).is_some() {
                    self.cascade_evictions += 1;
                    removed.push(id);
                }
            }
        }
        removed
    }

    fn remove_entry(&mut self, id: u64) -> Option<HybridCkptEntry> {
        let e = self.entries.remove(&id)?;
        self.used_bytes = self.used_bytes.saturating_sub(e.state_bytes);
        if self.hash_to_id.get(&e.chain_hash).copied() == Some(id) {
            self.hash_to_id.remove(&e.chain_hash);
        }
        for &blk in &e.kv_pages {
            if let Some(set) = self.blk_to_ckpts.get_mut(&blk) {
                set.remove(&id);
                if set.is_empty() {
                    self.blk_to_ckpts.remove(&blk);
                }
            }
        }
        Some(e)
    }

    /// Verify zero dangling references against live pages.
    pub fn dangling_count(&self, evicted_pages: &HashSet<i32>) -> usize {
        self.entries.values()
            .filter(|e| e.kv_pages.iter().any(|p| evicted_pages.contains(p)))
            .count()
    }
}

// ---- NUMA-Local L2 Pinned RAM Helper (Linux mbind MPOL_BIND with safe portable fallback) ----

/// Best-effort NUMA node binding for a host memory region on Linux (e.g., Node 0 <-> GPU 0-3, Node 1 <-> GPU 4-7).
/// Returns `true` if `mbind` succeeded, `false` on non-Linux or when kernel disallows NUMA policy.
pub fn bind_memory_to_numa_node(_ptr: *mut u8, _len: usize, _numa_node: i32) -> bool {
    #[cfg(target_os = "linux")]
    {
        if _ptr.is_null() || _len == 0 || _numa_node < 0 || _numa_node >= 64 {
            return false;
        }
        // Linux x86_64 SYS_mbind = 237, aarch64 SYS_mbind = 235; MPOL_BIND = 2, MPOL_MF_MOVE = 2
        #[cfg(target_arch = "x86_64")]
        const SYS_MBIND: i64 = 237;
        #[cfg(target_arch = "aarch64")]
        const SYS_MBIND: i64 = 235;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const SYS_MBIND: i64 = -1;

        if SYS_MBIND < 0 {
            return false;
        }
        extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        let nodemask: u64 = 1u64 << (_numa_node as u32);
        let rc = unsafe {
            syscall(
                SYS_MBIND,
                _ptr as usize,
                _len,
                2i32, // MPOL_BIND
                &nodemask as *const u64,
                65usize, // maxnode
                2u32,    // MPOL_MF_MOVE
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_page_pool_cow_and_atomic_oom() {
        let mut pool = KvPagePool::new(4, 8, 6);
        let mut pt = vec![-1i32; 4 * 8];
        // Slot 0 allocates 3 pages (192 tokens)
        assert_eq!(pool.ensure_pages(0, 192, &mut pt), Ok(true));
        assert_eq!(pool.used_pages(), 3);
        // Seal logical pages 0..3 for CoW sharing
        let h0 = chain_page_hash(0, 0, &[1, 2, 3]);
        let h1 = chain_page_hash(h0, 0, &[4, 5, 6]);
        let p0 = pool.seal_slot_page(0, 0, h0).unwrap();
        let p1 = pool.seal_slot_page(0, 1, h1).unwrap();
        // Slot 1 retains shared pages -> 0 extra physical pages consumed!
        assert_eq!(pool.retain_shared_page(1, h0, &mut pt), Some(p0));
        assert_eq!(pool.retain_shared_page(1, h1, &mut pt), Some(p1));
        assert_eq!(pool.used_pages(), 3);
        assert_eq!(pool.refcnt_of(p0), 2);
        // CoW write on shared page forks cleanly
        let mut ev = Vec::new();
        let forked = pool.prepare_cow_write(1, 1, &mut pt, &mut ev).unwrap();
        assert!(forked.is_some());
        let (src, dst) = forked.unwrap();
        assert_eq!(src, p1);
        assert_ne!(dst, p1);
        assert_eq!(pool.refcnt_of(p1), 1);
        assert_eq!(pool.used_pages(), 4);
        // Atomic OOM rollback: requesting 4 more pages when only 2 free must fail without mutating pt
        let pt_before = pt.clone();
        assert_eq!(pool.ensure_pages(2, 256, &mut pt), Err(()));
        assert_eq!(pt, pt_before);
        // Free both slots -> sealed pages move to LRU, zero leaks
        assert!(pool.free_slot(0, &mut pt));
        assert!(pool.free_slot(1, &mut pt));
        assert!(pool.verify_no_leaks());
        assert_eq!(pool.free_pages(), 6);
    }

    #[test]
    fn test_hybrid_vault_gdsf_and_cascade_zero_dangling() {
        // Capacity holds 16 hot 4K prompts (40 bytes each = 640 bytes) + 1 large doc (640 bytes) = 800 bytes
        let mut vault = HybridPrefixVault::new(800);
        // Insert 16 small hot system prompts (size=40, token_len=4096)
        for i in 0..16u64 {
            vault.insert(100 + i, 4096, vec![i as i32], 40).unwrap();
            // Hit each 5 times so GDSF frequency boosts them
            for _ in 0..5 {
                assert!(vault.lookup_longest(&[(100 + i, 4096)]).is_some());
            }
        }
        // Flood with 10 huge 1-shot RAG entries (size=320, token_len=4096 -> 8x lower cost/size & freq=1)
        for j in 0..10u64 {
            vault.insert(1000 + j, 4096, vec![(100 + j) as i32], 320);
        }
        // All 16 hot system prompts survive under GDSF!
        let mut survived = 0;
        for i in 0..16u64 {
            if vault.lookup_longest(&[(100 + i, 4096)]).is_some() {
                survived += 1;
            }
        }
        assert_eq!(survived, 16);
        // A genuinely recurring new prompt earns admission via ghost_freq without scan pollution
        let mut admitted = false;
        for _ in 0..8 {
            if vault.insert(9999, 4096, vec![55], 40).is_some() {
                admitted = true;
                break;
            }
        }
        assert!(admitted, "recurring prompt must eventually earn GDSF admission");
        // Cascade eviction on KV page 0 leaves 0 dangling checkpoints
        let removed = vault.on_kv_page_evicted(0);
        assert!(!removed.is_empty());
        let mut ev_set = HashSet::new();
        ev_set.insert(0);
        assert_eq!(vault.dangling_count(&ev_set), 0);
    }

    #[test]
    fn test_paged_kv_exclusive_cow_invalidation_and_short_pt_atomicity() {
        // P1-2: exclusive CoW write on sealed page must emit invalidation + lookup_longest enforces token_len & max len
        let mut pool = KvPagePool::new(2, 1, 2);
        let mut pt = vec![-1i32; 2];
        assert_eq!(pool.ensure_pages(0, 64, &mut pt), Ok(true));
        let p0 = pool.seal_slot_page(0, 0, 10).unwrap();
        let mut vault = HybridPrefixVault::new(1024);
        vault.insert(10, 64, vec![p0], 64).unwrap();
        vault.insert(20, 128, vec![p0], 64).unwrap();
        // Mismatched token_len must miss; order-independent longest match picks 128
        assert!(vault.lookup_longest(&[(10, 128)]).is_none());
        assert_eq!(vault.lookup_longest(&[(20, 128), (10, 64)]).unwrap().token_len, 128);
        assert_eq!(vault.lookup_longest(&[(10, 64), (20, 128)]).unwrap().token_len, 128);
        // Exclusive CoW write emits old_phys in evicted_out so dependent checkpoints are invalidated
        let mut invalidated = Vec::new();
        assert_eq!(pool.prepare_cow_write(0, 0, &mut pt, &mut invalidated), Ok(None));
        assert_eq!(invalidated, vec![p0]);
        for p in invalidated {
            vault.on_kv_page_evicted(p);
        }
        assert!(vault.lookup_longest(&[(10, 64)]).is_none());
        assert!(vault.lookup_longest(&[(20, 128)]).is_none());
        assert!(pool.verify_no_leaks());

        // P1-3: short page table must fail atomically with zero mutation
        let mut pool2 = KvPagePool::new(2, 1, 2);
        let mut pt2 = vec![-1i32; 2];
        assert_eq!(pool2.ensure_pages(0, 64, &mut pt2), Ok(true));
        let sp = pool2.seal_slot_page(0, 0, 77).unwrap();
        let mut short_pt: Vec<i32> = Vec::new();
        assert_eq!(pool2.retain_shared_page(1, 77, &mut short_pt), None);
        assert_eq!(pool2.refcnt_of(sp), 1);
        assert!(pool2.verify_no_leaks());
        // Retain on full table succeeds, then prepare_cow_write on short table fails with zero mutation
        assert_eq!(pool2.retain_shared_page(1, 77, &mut pt2), Some(sp));
        assert_eq!(pool2.refcnt_of(sp), 2);
        let mut ev = Vec::new();
        assert_eq!(pool2.prepare_cow_write(1, 0, &mut short_pt, &mut ev), Err(()));
        assert_eq!(pool2.refcnt_of(sp), 2);
        assert!(ev.is_empty());
        assert!(pool2.verify_no_leaks());
    }
}
