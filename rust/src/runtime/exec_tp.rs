//! Layer 3: BucketGraphManager (`B_cap in {1, 2, 4, 8, 16, 32, 64}`), `slot_id = -1`
//! padding helper, automatic TP communication selection (`B <= 4 -> LL8B`, `B > 4 -> P2p1Bar`),
//! and alternating Ping-Pong bank sequence invariant tracker (0 bank collisions across arbitrary transitions).
//!
//! Pure Rust stdlib only (zero external crates).

use crate::runtime::switchboard::TpCommSwitch;

pub const GRAPH_BUCKETS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedTpComm {
    SingleGpu,
    Ll8b,
    P2p1Bar,
    HostSync,
}

#[derive(Debug, Clone)]
pub struct BucketGraphManager {
    pub enabled: bool,
    pub tp_size: usize,
    pub p2p_ok: bool,
    pub comm_switch: TpCommSwitch,
    /// Monotonic P2P barrier sequence counter (advances by `ar_cnt` per launch; bank = seq & 1).
    ll8b_seq: u32,
    p2p_seq: u32,
    last_p2p_bank: Option<u32>,
    pub bank_collisions: u64,
}

impl BucketGraphManager {
    pub fn new(enabled: bool, tp_size: usize, p2p_ok: bool, comm_switch: TpCommSwitch) -> Self {
        Self {
            enabled,
            tp_size,
            p2p_ok,
            comm_switch,
            ll8b_seq: 1,
            p2p_seq: 1,
            last_p2p_bank: None,
            bank_collisions: 0,
        }
    }

    /// Pick smallest bucket capacity `B_cap in {1, 2, 4, 8, 16, 32, 64}` covering `b_real`.
    /// Returns `None` if `b_real == 0` or `b_real > 64`.
    pub fn select_bucket(b_real: usize) -> Option<usize> {
        if b_real == 0 {
            return None;
        }
        GRAPH_BUCKETS.iter().copied().find(|&cap| cap >= b_real)
    }

    /// Return bucket index `0..7` for `B_cap`.
    pub fn bucket_index(b_cap: usize) -> Option<usize> {
        GRAPH_BUCKETS.iter().position(|&c| c == b_cap)
    }

    /// Checked batch padding to `b_cap` with `-1` / `0`; rejects length mismatches or capacity overflow.
    pub fn try_pad_batch(
        slot_ids: &[i32],
        positions: &[i32],
        tok_ids: &[i32],
        b_cap: usize,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>), String> {
        if slot_ids.len() != positions.len() || slot_ids.len() != tok_ids.len() {
            return Err(format!(
                "pad_batch length mismatch: slots={} pos={} toks={}",
                slot_ids.len(), positions.len(), tok_ids.len()
            ));
        }
        if slot_ids.len() > b_cap {
            return Err(format!("pad_batch overflow: len={} > b_cap={}", slot_ids.len(), b_cap));
        }
        let n = slot_ids.len();
        let mut s_out = vec![-1i32; b_cap];
        let mut p_out = vec![0i32; b_cap];
        let mut t_out = vec![0i32; b_cap];
        s_out[..n].copy_from_slice(slot_ids);
        p_out[..n].copy_from_slice(positions);
        t_out[..n].copy_from_slice(tok_ids);
        Ok((s_out, p_out, t_out))
    }

    /// Pad active `slot_ids` and `positions` to `b_cap` with `-1` / `0` so CUDA kernels strictly no-op padding rows.
    pub fn pad_batch(slot_ids: &[i32], positions: &[i32], tok_ids: &[i32], b_cap: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        Self::try_pad_batch(slot_ids, positions, tok_ids, b_cap)
            .expect("pad_batch called with mismatched slice lengths or len > b_cap")
    }

    /// Resolve TP communication backend for a given bucket capacity `b_cap`.
    pub fn select_tp_comm(&self, b_cap: usize) -> ResolvedTpComm {
        if self.tp_size <= 1 {
            return ResolvedTpComm::SingleGpu;
        }
        if !self.p2p_ok {
            return ResolvedTpComm::HostSync;
        }
        match self.comm_switch {
            TpCommSwitch::SingleGpu => ResolvedTpComm::SingleGpu,
            TpCommSwitch::HostSync => ResolvedTpComm::HostSync,
            TpCommSwitch::Ll8b => ResolvedTpComm::Ll8b,
            TpCommSwitch::P2p1Bar => ResolvedTpComm::P2p1Bar,
            TpCommSwitch::Auto => {
                if b_cap <= 4 {
                    ResolvedTpComm::Ll8b
                } else {
                    ResolvedTpComm::P2p1Bar
                }
            }
        }
    }

    /// Reserve next LL8B base sequence for `ar_cnt` collectives (wraps safely away from 0).
    pub fn next_ll8b_base_seq(&mut self, ar_cnt: u32) -> u32 {
        let base = self.ll8b_seq;
        let mut nxt = base.wrapping_add(ar_cnt.max(1));
        if nxt == 0 { nxt = 1; }
        self.ll8b_seq = nxt;
        base
    }

    /// Reserve next P2pGpu 1-Barrier base sequence for `ar_cnt` collectives.
    /// Ensures `first_bank = base & 1` strictly alternates from the last collective's bank (`0` collisions).
    pub fn next_p2p_base_seq(&mut self, ar_cnt: u32) -> u32 {
        let cnt = ar_cnt.max(1);
        let mut base = self.p2p_seq;
        if let Some(prev_last_bank) = self.last_p2p_bank {
            if (base & 1) == prev_last_bank {
                // Advance by 1 so the first barrier of this launch flips ping-pong bank cleanly
                base = base.wrapping_add(1);
                if base == 0 { base = 1; }
            }
        }
        let first_bank = base & 1;
        if let Some(prev_last_bank) = self.last_p2p_bank {
            if first_bank == prev_last_bank {
                self.bank_collisions += 1;
            }
        }
        let last_bank = (base.wrapping_add(cnt - 1)) & 1;
        self.last_p2p_bank = Some(last_bank);
        let mut nxt = base.wrapping_add(cnt);
        if nxt == 0 { nxt = 1; }
        self.p2p_seq = nxt;
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bucket_selection_and_padding() {
        assert_eq!(BucketGraphManager::select_bucket(0), None);
        assert_eq!(BucketGraphManager::select_bucket(1), Some(1));
        assert_eq!(BucketGraphManager::select_bucket(3), Some(4));
        assert_eq!(BucketGraphManager::select_bucket(5), Some(8));
        assert_eq!(BucketGraphManager::select_bucket(13), Some(16));
        assert_eq!(BucketGraphManager::select_bucket(33), Some(64));
        assert_eq!(BucketGraphManager::select_bucket(65), None);

        let (s, p, t) = BucketGraphManager::pad_batch(&[2, 5, 9], &[100, 200, 300], &[11, 22, 33], 4);
        assert_eq!(s, vec![2, 5, 9, -1]);
        assert_eq!(p, vec![100, 200, 300, 0]);
        assert_eq!(t, vec![11, 22, 33, 0]);
    }

    #[test]
    fn test_ping_pong_bank_alternation_10000_steps() {
        let mut mgr = BucketGraphManager::new(true, 4, true, TpCommSwitch::Auto);
        assert_eq!(mgr.select_tp_comm(1), ResolvedTpComm::Ll8b);
        assert_eq!(mgr.select_tp_comm(4), ResolvedTpComm::Ll8b);
        assert_eq!(mgr.select_tp_comm(8), ResolvedTpComm::P2p1Bar);
        assert_eq!(mgr.select_tp_comm(64), ResolvedTpComm::P2p1Bar);

        let ar_counts = [73u32, 76u32, 104u32, 81u32];
        let mut prev_last: Option<u32> = None;
        for step in 0..10_000usize {
            let cnt = ar_counts[(step * 7 + 3) % ar_counts.len()];
            let base = mgr.next_p2p_base_seq(cnt);
            let first_bank = base & 1;
            if let Some(pl) = prev_last {
                assert_ne!(first_bank, pl, "bank collision at step {}", step);
            }
            prev_last = Some((base.wrapping_add(cnt - 1)) & 1);
        }
        assert_eq!(mgr.bank_collisions, 0);
    }
}
