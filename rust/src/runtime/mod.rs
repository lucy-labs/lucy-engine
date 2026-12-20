//! Lucy Engine v1.6.0 Shared Multiscale Runtime Layer (Layers 1..3)
//! Reports #110, #111, #113: SwitchBoard, Paged KV + CoW + HybridPrefixVault + L2 NUMA RAM,
//! UnifiedBatchScheduler (Chunked/Mixed/SmallBatchSpec), and BucketGraphManager.

pub mod switchboard;
pub mod paged_kv;
pub mod batch_scheduler;
pub mod exec_tp;
