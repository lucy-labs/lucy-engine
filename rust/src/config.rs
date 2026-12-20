//! Unified serving configuration, hardware auto-planning, TOML config I/O,
//! environment variable validation, and `/health` runtime config snapshot.
//!
//! Pure Rust stdlib only (zero external crates). Strict override precedence:
//!   CLI flags > TOML config file > Environment variables > Auto / Profile preset.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::{OnceLock, RwLock};

// ---------------------------------------------------------------------------
// Global runtime config snapshot exposed via `/health` ("config": {...})
// ---------------------------------------------------------------------------

static ACTIVE_CONFIG_JSON: OnceLock<RwLock<Option<String>>> = OnceLock::new();
static ACTIVE_LAUNCH_META: OnceLock<RwLock<(String, String)>> = OnceLock::new();

fn active_config_lock() -> &'static RwLock<Option<String>> {
    ACTIVE_CONFIG_JSON.get_or_init(|| RwLock::new(None))
}

fn active_meta_lock() -> &'static RwLock<(String, String)> {
    ACTIVE_LAUNCH_META.get_or_init(|| RwLock::new(("legacy".to_string(), "cli".to_string())))
}

pub fn set_launch_meta(profile: &str, source: &str) {
    if let Ok(mut g) = active_meta_lock().write() {
        *g = (profile.to_string(), source.to_string());
    }
}

pub fn get_launch_meta() -> (String, String) {
    active_meta_lock()
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| ("legacy".to_string(), "cli".to_string()))
}

pub fn set_active_runtime_config_json(json: String) {
    if let Ok(mut g) = active_config_lock().write() {
        *g = Some(json);
    }
}

pub fn active_runtime_config_json() -> Option<String> {
    active_config_lock().read().ok().and_then(|g| g.clone())
}

#[derive(Debug, Clone)]
pub struct RuntimeHealthSnapshot<'a> {
    pub model_family: &'a str,
    pub tp_size: usize,
    pub devices: &'a [i32],
    pub cc_major: i32,
    pub cc_minor: i32,
    pub vram_gb: f64,
    pub interconnect: &'a str,
    pub quant: &'a str,
    pub gpu_moe_layers: usize,
    pub host_moe_layers: usize,
    pub expert_cache_slots_per_layer: usize,
    pub kv_pool_gb: f64,
    pub ram_prefix_gb: u64,
    pub drafter: &'a str,
    pub mtp_k: usize,
    pub mtp_weights_loaded: bool,
    pub max_slots: usize,
    pub max_seq: usize,
}

pub fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub fn build_runtime_health_json(s: &RuntimeHealthSnapshot<'_>) -> String {
    let (profile, source) = get_launch_meta();
    let devs_json: String = s
        .devices
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"model_family\":\"{}\",\"profile\":\"{}\",\"source\":\"{}\",\"tp_size\":{},\"devices\":[{}],\"cc\":\"{}.{}\",\"vram_gb\":{:.1},\"interconnect\":\"{}\",\"quant\":\"{}\",\"gpu_moe_layers\":{},\"host_moe_layers\":{},\"expert_cache_slots_per_layer\":{},\"kv_pool_gb\":{:.1},\"ram_prefix_gb\":{},\"drafter\":\"{}\",\"mtp_k\":{},\"mtp_weights_loaded\":{},\"max_slots\":{},\"max_seq\":{}}}",
        json_escape_str(s.model_family),
        json_escape_str(&profile),
        json_escape_str(&source),
        s.tp_size,
        devs_json,
        s.cc_major,
        s.cc_minor,
        s.vram_gb,
        json_escape_str(s.interconnect),
        json_escape_str(s.quant),
        s.gpu_moe_layers,
        s.host_moe_layers,
        s.expert_cache_slots_per_layer,
        s.kv_pool_gb,
        s.ram_prefix_gb,
        json_escape_str(s.drafter),
        s.mtp_k,
        s.mtp_weights_loaded,
        s.max_slots,
        s.max_seq
    )
}

pub fn publish_runtime_health_config(s: &RuntimeHealthSnapshot<'_>) {
    set_active_runtime_config_json(build_runtime_health_json(s));
}

// ---------------------------------------------------------------------------
// Known LUCY_* environment variable registry & Levenshtein typo audit
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct KnownEnvVar {
    pub name: &'static str,
    pub category: &'static str,
    pub desc: &'static str,
}

pub const KNOWN_LUCY_ENV_VARS: &[KnownEnvVar] = &[
    KnownEnvVar { name: "LUCY_CONFIG", category: "core", desc: "Default TOML config file path for `lucy-engine serve`" },
    KnownEnvVar { name: "LUCY_DEV", category: "core", desc: "Single GPU device index for TP1 CLI generation" },
    KnownEnvVar { name: "LUCY_DEVS", category: "core", desc: "Comma-separated GPU indices for multi-GPU CLI generation" },
    KnownEnvVar { name: "LUCY_FORCE_DDIO", category: "interconnect", desc: "Force PCIe DDIO Zero-Copy AllReduce (1=on, 0=auto)" },
    KnownEnvVar { name: "LUCY_DDIO_NO_MEMOPS", category: "interconnect", desc: "Disable cuStreamWriteValue/WaitValue memops in DDIO path" },
    KnownEnvVar { name: "LUCY_GPU_MOE_LAYERS", category: "memory", desc: "GPU-resident MoE layers (auto or 0..40; overflow streams from Pinned Host RAM)" },
    KnownEnvVar { name: "LUCY_MOE_EXPERT_CACHE", category: "memory", desc: "Per-expert LRU VRAM cache mode during MoE offload (auto, on, off)" },
    KnownEnvVar { name: "LUCY_MOE_CACHE_SLOTS", category: "memory", desc: "Per-layer VRAM expert LRU cache slot count override (0..255)" },
    KnownEnvVar { name: "LUCY_MOE_CACHE_GB", category: "memory", desc: "Total VRAM budget in GiB for per-expert LRU cache across offloaded layers" },
    KnownEnvVar { name: "LUCY_MOE_CACHE_TRACE", category: "debug", desc: "Verbose per-step MoE LRU cache hit-rate logging (1=on)" },
    KnownEnvVar { name: "LUCY_CPU_COLD_MOE", category: "memory", desc: "Stage 2 CPU SIMD cold-expert execution during FITQ MoE offload (auto, on/1, off/0)" },
    KnownEnvVar { name: "LUCY_CPU_MOE_THREADS", category: "memory", desc: "CPU spin-pool worker thread count for cold-expert MoE (auto or 1..64)" },
    KnownEnvVar { name: "LUCY_CPU_MOE_MIN_COLD", category: "memory", desc: "Minimum cold experts per layer to dispatch to CPU SIMD path (auto or >=1)" },
    KnownEnvVar { name: "LUCY_CPU_PROMOTE_HITS", category: "memory", desc: "Frequency-filter hit threshold for async copy_stream cache promotion (default 2, 0=off)" },
    KnownEnvVar { name: "LUCY_OFFLOAD_DF_MIN_K", category: "speculation", desc: "Minimum adaptive DFlash2 draft K in MoE offload mode (default 3 -> B=4)" },
    KnownEnvVar { name: "LUCY_OFFLOAD_DF_MAX_K", category: "speculation", desc: "Maximum adaptive DFlash2 draft K in MoE offload mode (default 7 -> B=8)" },
    KnownEnvVar { name: "LUCY_KV_POOL_GB", category: "memory", desc: "Paged-Q8 KV pool size per rank in GiB (auto-sized from VRAM if unset)" },
    KnownEnvVar { name: "LUCY_RAM_PREFIX_GB", category: "memory", desc: "Host RAM Prefix Cache cap in GiB (auto-sized from /proc/meminfo if unset)" },
    KnownEnvVar { name: "LUCY_RAM_PREFIX_MIN_TOKENS", category: "memory", desc: "Minimum prompt tokens to cache in Host RAM Prefix Cache" },
    KnownEnvVar { name: "LUCY_RAM_PREFIX_STRIDE", category: "memory", desc: "Optional fixed-stride prefix checkpoint interval in tokens (0=off)" },
    KnownEnvVar { name: "LUCY_PREFIX_DISK_DIR", category: "memory", desc: "Optional NVMe/disk tier directory for prefix cache overflow" },
    KnownEnvVar { name: "LUCY_VQ_FILE", category: "quant", desc: "Path to .lvq LucyVQ compressed MoE weight file" },
    KnownEnvVar { name: "LUCY_FITQ_GGUF_DIR", category: "quant", desc: "Directory containing FITQ GGUF MoE expert weights" },
    KnownEnvVar { name: "LUCY_FITQ_DENSE", category: "quant", desc: "Enable FITQ dense layer loading (1=on)" },
    KnownEnvVar { name: "LUCY_LM_HEAD_LORA", category: "quant", desc: "Optional LM-head LoRA/override directory" },
    KnownEnvVar { name: "LUCY_MOE_W4A8_G128", category: "kernel", desc: "Enable W4A8 g128 grouped MoE kernel (1=on, 0=off)" },
    KnownEnvVar { name: "LUCY_MOE_DP4A_M1", category: "kernel", desc: "Enable dp4a M=1 MoE kernel path" },
    KnownEnvVar { name: "LUCY_MOE_LEGACY", category: "kernel", desc: "Fallback to legacy AWQ dequant MoE kernel" },
    KnownEnvVar { name: "LUCY_MOE_OEA", category: "kernel", desc: "LucyVQ OEA threshold override" },
    KnownEnvVar { name: "LUCY_GQA_SPLITK", category: "kernel", desc: "Enable GQA Split-K decode attention kernel" },
    KnownEnvVar { name: "LUCY_SM60_NO_FAST_MOE", category: "kernel", desc: "Disable sm_60 HFMA2 fast MoE kernel on Pascal" },
    KnownEnvVar { name: "LUCY_SERVE_NO_GRAPH", category: "kernel", desc: "Disable CUDA Graph capture in serving loop (1=disable)" },
    KnownEnvVar { name: "LUCY_DBG_CUDA", category: "debug", desc: "Enable synchronous CUDA error checking after kernel launches" },
    KnownEnvVar { name: "LUCY_PROF", category: "debug", desc: "Enable per-stage kernel latency profiling logs" },
    KnownEnvVar { name: "LUCY_PROMPT", category: "cli", desc: "Prompt override for CLI generation commands" },
    KnownEnvVar { name: "LUCY_SERVE_MTP_K", category: "speculation", desc: "MTP/speculative draft token count (0..15)" },
    KnownEnvVar { name: "LUCY_SM121_M8_GEMV", category: "gpu", desc: "Force SM121 256-bit GEMV at M=8 instead of WMMA Tensor Core (0=off, 1=on)" },
    KnownEnvVar { name: "LUCY_SM60_NO_HFMA2", category: "gpu", desc: "Disable native SM60 FP16x2 hfma2 FITQ51 MoE kernels (0=on, 1=off)" },
    KnownEnvVar { name: "LUCY_SERVE_MTP_RELAX", category: "speculation", desc: "MTP verification relaxation threshold" },
    KnownEnvVar { name: "LUCY_SERVE_ADAPTIVE_K", category: "speculation", desc: "Enable adaptive speculative K scheduling" },
    KnownEnvVar { name: "LUCY_BATCH_MTP", category: "speculation", desc: "Enable batched MTP speculative decoding" },
    KnownEnvVar { name: "LUCY_BATCH_MTP_K", category: "speculation", desc: "Batched MTP draft token count" },
    KnownEnvVar { name: "LUCY_DFLASH2_DIR", category: "speculation", desc: "DFlash2 drafter checkpoint directory" },
    KnownEnvVar { name: "LUCY_DFLASH2_VOCAB", category: "speculation", desc: "DFlash2 drafter vocab override" },
    KnownEnvVar { name: "LUCY_DMTP_DIR", category: "speculation", desc: "DMTP drafter checkpoint directory" },
    KnownEnvVar { name: "LUCY_BATCH_DFLASH2", category: "speculation", desc: "Enable batched DFlash2 drafting for C>=2 (1=on, 0=off)" },
    KnownEnvVar { name: "LUCY_BDF_K", category: "speculation", desc: "Batched DFlash2 draft block size K" },
    KnownEnvVar { name: "LUCY_BDF_TRACE", category: "speculation", desc: "Verbose trace logging for batched DFlash2" },
    KnownEnvVar { name: "LUCY_DF_BUCKET", category: "speculation", desc: "DFlash2 survival bucket mode" },
    KnownEnvVar { name: "LUCY_DF_CONF_THRESH", category: "speculation", desc: "DFlash2 draft confidence cutoff threshold" },
    KnownEnvVar { name: "LUCY_DF_MAX_BLOCK", category: "speculation", desc: "DFlash2 maximum draft block length" },
    KnownEnvVar { name: "LUCY_DF_MAX_CTX", category: "speculation", desc: "DFlash2 maximum context length" },
    KnownEnvVar { name: "LUCY_DF_SNAP_MAX", category: "speculation", desc: "DFlash2 KV snapshot pool capacity" },
    KnownEnvVar { name: "LUCY_DF_SURV_THRESH", category: "speculation", desc: "DFlash2 survival probability cutoff threshold" },
    KnownEnvVar { name: "LUCY_DF_TRUNC_BLK", category: "speculation", desc: "DFlash2 block truncation length" },
    KnownEnvVar { name: "LUCY_DF_C1_MAX_K", category: "speculation", desc: "DFlash2 C=1 maximum draft token count (default 7 on sm_60 B>=16, else block_size-1)" },
    KnownEnvVar { name: "LUCY_DF_VOCAB", category: "speculation", desc: "DFlash2 active vocab size override" },
    KnownEnvVar { name: "LUCY_HYBRID_DFLASH2", category: "speculation", desc: "Hybrid DFlash2 + MTP toggle" },
    KnownEnvVar { name: "LUCY_HYBRID_KMTP", category: "speculation", desc: "Hybrid MTP draft count" },
    KnownEnvVar { name: "LUCY_HYBRID_PROMOTE_K", category: "speculation", desc: "Hybrid DFlash2 promotion threshold" },
    KnownEnvVar { name: "LUCY_SUFFIX_DRAFT", category: "speculation", desc: "Enable suffix/n-gram prompt lookup drafting" },
    KnownEnvVar { name: "LUCY_SUFFIX_MAX_K", category: "speculation", desc: "Maximum suffix draft tokens" },
    KnownEnvVar { name: "LUCY_DEFAULT_MAX_TOKENS", category: "serving", desc: "Default max_tokens when omitted in OpenAI requests" },
    KnownEnvVar { name: "LUCY_JSON_GUIDED", category: "serving", desc: "Enable token-masked JSON Schema guided decoding for response_format (1=on default, 0=prompt-only)" },
    KnownEnvVar { name: "LUCY_LEGACY_TP4", category: "serving", desc: "Use legacy qwen4_35b_tp4 backend for --serve-q35 (0=default unified TP1/TP2/TP4 engine)" },
    KnownEnvVar { name: "LUCY_EFFORT_MINIMAL_BUDGET", category: "thinking", desc: "Thinking token budget for reasoning_effort=minimal" },
    KnownEnvVar { name: "LUCY_EFFORT_LOW_BUDGET", category: "thinking", desc: "Thinking token budget for reasoning_effort=low" },
    KnownEnvVar { name: "LUCY_EFFORT_MEDIUM_BUDGET", category: "thinking", desc: "Thinking token budget for reasoning_effort=medium" },
    KnownEnvVar { name: "LUCY_EFFORT_HIGH_BUDGET", category: "thinking", desc: "Thinking token budget for reasoning_effort=high" },
    KnownEnvVar { name: "LUCY_EFFORT_XHIGH_BUDGET", category: "thinking", desc: "Thinking token budget for reasoning_effort=xhigh" },
    KnownEnvVar { name: "LUCY_MAX_THINK_SAFETY", category: "thinking", desc: "Hard safety ceiling for thinking tokens" },
    KnownEnvVar { name: "LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS", category: "thinking", desc: "Exclude thinking tokens from max_tokens completion cap" },
    KnownEnvVar { name: "LUCY_THINK_FORCE_END_TEXT", category: "thinking", desc: "Custom closing text injected when thinking budget expires" },
    KnownEnvVar { name: "LUCY_ROUTER_CONNECT_MS", category: "router", desc: "Smart router backend TCP connect timeout in ms" },
    KnownEnvVar { name: "LUCY_ROUTER_FAIL_THRESHOLD", category: "router", desc: "Consecutive failures before router marks backend unhealthy" },
    KnownEnvVar { name: "LUCY_ROUTER_HEALTH_MS", category: "router", desc: "Smart router background health poll interval in ms" },
    KnownEnvVar { name: "LUCY_ROUTER_MIN_AFFINITY_BYTES", category: "router", desc: "Minimum prompt prefix bytes for router prefix-affinity" },
    KnownEnvVar { name: "LUCY_ROUTER_OVERLOAD_DIFF", category: "router", desc: "Slot load delta before router shifts affinity to idle backend" },
    KnownEnvVar { name: "LUCY_ROUTER_READ_SECS", category: "router", desc: "Smart router backend read timeout in seconds (0=unlimited)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_MTP", category: "serving", desc: "Enable NemoChonk-95B built-in 3-depth MTP speculative decoding (greedy & lossless T>0, 1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_MTP_PRE_NORM", category: "serving", desc: "Feed pre-final_norm WideResidual hidden into NemoChonk-95B MTP h_prev (1=on, 0=default post-norm)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_GRAPH", category: "serving", desc: "Enable NemoChonk-95B CUDA Graph + GPU-side LL8B NVLink PTX AllReduce (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_PREFIX_CACHE_GB", category: "cache", desc: "Host RAM capacity in GiB for NemoChonk-95B multi-turn prefix state cache (default 4.0, 0=off)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_HOST_EMB", category: "serving", desc: "Keep NemoChonk TP4 tok_embeddings (1.5 GiB/GPU) in shared host RAM to save VRAM on 16 GiB GPUs (1=force, default=auto fallback)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_MAX_SLOTS", category: "serving", desc: "Maximum concurrent continuous-batching KV/GDP slots for NemoChonk-Nano-95B TP4 (1..=64, default=auto from free VRAM)" },
    KnownEnvVar { name: "LUCY_MUSE_DFLASH", category: "serving", desc: "Enable Muse-Glimmer-1.5-30B DFlash-2 speculative decoding (greedy & lossless T>0, 1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_MUSE_DFLASH_DIR", category: "serving", desc: "Explicit directory path for Muse-Glimmer-1.5-30B-INT4-assistant DFlash-2 drafter" },
    KnownEnvVar { name: "LUCY_MUSE_GRAPH", category: "serving", desc: "Enable Muse-Glimmer-1.5-30B CUDA Graph + GPU-side LL8B NVLink PTX AllReduce (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_MUSE_PREFIX_CACHE_GB", category: "cache", desc: "Host RAM capacity in GiB for Muse-Glimmer-1.5-30B multi-turn prefix state cache (default 4.0, 0=off)" },
    KnownEnvVar { name: "LUCY_MUSE_MAX_SLOTS", category: "serving", desc: "Maximum concurrent continuous-batching KV slots for Muse-Glimmer-1.5-30B (1..=64, default=auto from free VRAM)" },
    KnownEnvVar { name: "LUCY_SM60_FP16_GEMM", category: "perf", desc: "Enable FP16 accumulate cuBLAS GEMM on Pascal sm_60 P100 (default=1 FP16 accumulate, 0/false/off=FP32 accumulate)" },
    KnownEnvVar { name: "LUCY_MUSE_HOST_EMB", category: "serving", desc: "Keep Muse-Glimmer FQ4 tok_embeddings (2.37 GiB) in host RAM for 1x16GB P100/V100 full-VRAM serving (1=force, 0=off, default=auto on 16GB TP1)" },
    KnownEnvVar { name: "LUCY_MUSE_VISION", category: "serving", desc: "Muse-Glimmer 50L vision tower tier: auto|vram|stream|off (default=auto: vram when >=3.5 GiB free, else 0-MiB pinned-RAM stream)" },
    KnownEnvVar { name: "LUCY_MUSE_VISION_MAX_TOKENS", category: "serving", desc: "Maximum visual tokens per image for Muse-Glimmer 50L ViT (64..=4096, default=2048)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_VISION", category: "serving", desc: "Mistral 5 30L Pixtral vision tower tier: auto|vram|stream|off (default=auto: vram when >=4.5 GiB free, else 0-MiB pinned-RAM stream)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_VISION_MAX_SIZE", category: "serving", desc: "Maximum image edge in pixels for Mistral 5 Pixtral vision preprocessor (224..=1540, default=1540)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_W8A16", category: "quant", desc: "Enable Unified Quant Layer W8A16 for Mistral 5 26/27 dense+LM-head projections (1=on, 0=default FP16; RouterGate & MtpLinear stay FP16)" },
    KnownEnvVar { name: "LUCY_QUANT_W8A16_DENSE", category: "quant", desc: "Override Unified Quant Layer W8A16 for dense/attention/shared-expert projections (1=on, 0=off)" },
    KnownEnvVar { name: "LUCY_QUANT_W8A16_LMHEAD", category: "quant", desc: "Override Unified Quant Layer W8A16 for LM head projection (1=on, 0=off)" },
    KnownEnvVar { name: "LUCY_QUANT_FORCE_FP16_ROLES", category: "quant", desc: "Bitmask (dec or 0x hex) of LayerRole bits forced to stay FP16 (default=0x60: RouterGate|MtpLinear)" },
    KnownEnvVar { name: "LUCY_NEMOCHONK_VISION_MODE", category: "serving", desc: "Mistral 5 30L Pixtral vision tower mode alias (auto|vram|stream|off)" },
    KnownEnvVar { name: "LUCY_NEMO_VISION_MODE", category: "serving", desc: "Legacy alias for LUCY_NEMOCHONK_VISION_MODE (auto|vram|stream|off)" },
    KnownEnvVar { name: "LUCY_NEMO_VISION_MAX_SIZE", category: "serving", desc: "Legacy alias for LUCY_NEMOCHONK_VISION_MAX_SIZE (224..=1540)" },
    KnownEnvVar { name: "LUCY_MUSE_VISION_MODE", category: "serving", desc: "Muse-Glimmer 50L vision tower mode alias (auto|vram|stream|off)" },
    KnownEnvVar { name: "LUCY_SM121_NVFP4_W4A4", category: "quant", desc: "Enable SM121 Blackwell native W4A4 block_scale MMA for NVFP4 (1=default on, 0=W4A16)" },
    KnownEnvVar { name: "LUCY_GB10_FADVISE_DONTNEED", category: "memory", desc: "Evict mmap/pread page cache on GB10 UMA via posix_fadvise(DONTNEED) (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_SW_PAGED_KV", category: "switchboard", desc: "v1.6 SwitchBoard: enable dynamic Paged KV pool (1=default on, 0=static fallback)" },
    KnownEnvVar { name: "LUCY_SW_KV_BLOCK_SIZE", category: "switchboard", desc: "v1.6 SwitchBoard: Paged KV block size in tokens (16|32|64|128|256, default=64)" },
    KnownEnvVar { name: "LUCY_SW_COW_PREFIX", category: "switchboard", desc: "v1.6 SwitchBoard: enable CoW GPU prefix sharing (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_SW_PREFIX_CKPT_STRIDE", category: "switchboard", desc: "v1.6 SwitchBoard: periodic prefix checkpoint stride in tokens (default=256)" },
    KnownEnvVar { name: "LUCY_SW_L2_PINNED_GB", category: "switchboard", desc: "v1.6 SwitchBoard: NUMA-local L2 Pinned RAM prefix/swap vault cap in GiB (0=auto/UMA)" },
    KnownEnvVar { name: "LUCY_SW_CHUNKED_PREFILL", category: "switchboard", desc: "v1.6 SwitchBoard: interleave prefill chunks with active decode (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_SW_PREFILL_CHUNK", category: "switchboard", desc: "v1.6 SwitchBoard: prefill chunk token budget (16..=4096, default=128)" },
    KnownEnvVar { name: "LUCY_SW_PF_INTERVAL", category: "switchboard", desc: "v1.6 SwitchBoard: max consecutive prefill chunks before yielding to decode (default=2)" },
    KnownEnvVar { name: "LUCY_SW_MIXED_PREFILL", category: "switchboard", desc: "v1.6 SwitchBoard: single-pass Mixed Prefill+Decode ragged kernels (1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_SW_SPEC_MAX_BATCH", category: "switchboard", desc: "v1.6 SwitchBoard: max batch size for small-batch speculative decoding (0..=16, default=8/4)" },
    KnownEnvVar { name: "LUCY_SW_BUCKET_GRAPH", category: "switchboard", desc: "v1.6 SwitchBoard: bucketed CUDA Graph manager (1,2,4,8,16,32,64; 1=default on, 0=off)" },
    KnownEnvVar { name: "LUCY_SW_TP_COMM", category: "switchboard", desc: "v1.6 SwitchBoard: TP AllReduce backend (auto|ll8b|p2p1bar|hostsync|single)" },
    KnownEnvVar { name: "LUCY_SW_QUANT", category: "switchboard", desc: "v1.6 SwitchBoard: quantization family override (auto|fp16|w8a16|int4|mxfp4|fp8|nvfp4)" },
    KnownEnvVar { name: "LUCY_SW_MOE_WMMA", category: "switchboard", desc: "v1.6 SwitchBoard: Tensor Core Grouped MoE WMMA (SM70+ on, SM60 auto-off)" },
    KnownEnvVar { name: "LUCY_SW_FP8_NATIVE", category: "switchboard", desc: "v1.6 SwitchBoard: native SM89+/SM121 FP8 Tensor Core MMA (auto on SM89+)" },
    KnownEnvVar { name: "LUCY_SW_NVFP4_NATIVE", category: "switchboard", desc: "v1.6 SwitchBoard: native SM121 Blackwell NVFP4 block_scale MMA (auto on SM120+)" },
    KnownEnvVar { name: "LUCY_SW_LDG256", category: "switchboard", desc: "v1.6 SwitchBoard: SM121 256-bit streaming weight loads (auto on SM120+)" },
];

pub fn levenshtein(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

pub fn suggest_closest<'a>(needle: &str, candidates: &[&'a str]) -> Option<(&'a str, usize)> {
    let mut best: Option<(&'a str, usize)> = None;
    for &cand in candidates {
        let d = levenshtein(needle, cand);
        let max_len = needle.len().max(cand.len()).max(1);
        if d <= 5 && d * 2 <= max_len {
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((cand, d));
            }
        }
    }
    best
}

pub fn is_known_lucy_env(name: &str) -> bool {
    KNOWN_LUCY_ENV_VARS.iter().any(|k| k.name == name)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownEnvWarning {
    pub name: String,
    pub suggestion: Option<&'static str>,
    pub distance: usize,
}

pub fn audit_env_pairs<'a, I>(vars: I) -> Vec<UnknownEnvWarning>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let known_names: Vec<&'static str> = KNOWN_LUCY_ENV_VARS.iter().map(|k| k.name).collect();
    let mut out = Vec::new();
    for (k, _v) in vars {
        if !k.starts_with("LUCY_") {
            continue;
        }
        if is_known_lucy_env(k) {
            continue;
        }
        let (suggestion, distance) = match suggest_closest(k, &known_names) {
            Some((s, d)) => (Some(s), d),
            None => (None, usize::MAX),
        };
        out.push(UnknownEnvWarning {
            name: k.to_string(),
            suggestion,
            distance,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn audit_process_env() -> Vec<UnknownEnvWarning> {
    let pairs: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("LUCY_"))
        .collect();
    let refs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    audit_env_pairs(refs)
}

pub fn warn_unknown_env_vars() -> usize {
    let warns = audit_process_env();
    for w in &warns {
        if let Some(sug) = w.suggestion {
            eprintln!(
                "[Lucy Config Warning] Unknown env var '{}' (did you mean '{}'?) — check `lucy-engine --check-env`",
                w.name, sug
            );
        } else {
            eprintln!(
                "[Lucy Config Warning] Unknown env var '{}' — check `lucy-engine --check-env`",
                w.name
            );
        }
    }
    warns.len()
}

pub fn format_check_env_report() -> (String, usize) {
    let active_known: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("LUCY_") && is_known_lucy_env(k))
        .collect();
    let warns = audit_process_env();
    let mut out = String::new();
    out.push_str(&format!(
        "Lucy Env Audit: {} known LUCY_* registered | {} active | {} unknown\n",
        KNOWN_LUCY_ENV_VARS.len(),
        active_known.len(),
        warns.len()
    ));
    if !active_known.is_empty() {
        out.push_str("Active recognized variables:\n");
        let mut sorted = active_known;
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in sorted {
            out.push_str(&format!("  [OK] {}={}\n", k, v));
        }
    }
    if !warns.is_empty() {
        out.push_str("Unknown variables (possible typos):\n");
        for w in &warns {
            if let Some(sug) = w.suggestion {
                out.push_str(&format!("  [WARN] {} -> did you mean {}?\n", w.name, sug));
            } else {
                out.push_str(&format!("  [WARN] {} (unrecognized)\n", w.name));
            }
        }
    }
    (out, warns.len())
}

// ---------------------------------------------------------------------------
// Core configuration types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Auto,
    Speed,
    LowVram,
    Pcie,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(Self::Auto),
            "speed" | "perf" | "throughput" => Ok(Self::Speed),
            "low-vram" | "low_vram" | "lowvram" | "ram-offload" => Ok(Self::LowVram),
            "pcie" | "ddio" => Ok(Self::Pcie),
            other => Err(format!(
                "invalid profile '{}' (expected: auto, speed, low-vram, pcie)",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Speed => "speed",
            Self::LowVram => "low-vram",
            Self::Pcie => "pcie",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Qwen4_35B,
    Qwen38FlashNext125B,
    Mistral5_95B,
    MuseGlimmer30B,
}

impl ModelFamily {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "35b" | "q35" | "qwen4-35b" | "qwen4-35b-a3b" => Ok(Self::Qwen4_35B),
            "125b" | "fn" | "flash-next" | "qwen3.8-125b" | "qwen4-125b" => {
                Ok(Self::Qwen38FlashNext125B)
            }
            "mistral5" | "mistral-5" | "mistral5-95b" | "mistral-5-95b" | "nemochonk"
            | "nemochonk-nano-95b" | "95b" => Ok(Self::Mistral5_95B),
            "muse" | "muse-glimmer" | "muse-glimmer-30b" | "muse-glimmer-1.5-30b" | "30b" => {
                Ok(Self::MuseGlimmer30B)
            }
            other => Err(format!(
                "invalid model_family '{}' (expected: 35b, 125b, mistral5, muse-glimmer)",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Qwen4_35B => "qwen4-35b-a3b",
            Self::Qwen38FlashNext125B => "qwen3.8-flash-next-125b",
            Self::Mistral5_95B => "mistral-5-95b",
            Self::MuseGlimmer30B => "muse-glimmer-1.5-30b",
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            Self::Qwen4_35B => "35b",
            Self::Qwen38FlashNext125B => "125b",
            Self::Mistral5_95B => "mistral5",
            Self::MuseGlimmer30B => "muse-glimmer",
        }
    }

    pub fn default_model_name(&self, tp: usize) -> &'static str {
        match (self, tp) {
            (Self::Qwen4_35B, 1) => "lucy-qwen4-35b-a3b-tp1",
            (Self::Qwen4_35B, _) => "lucy-qwen4-35b-a3b",
            (Self::Qwen38FlashNext125B, _) => "lucy-qwen4-flash-next",
            (Self::Mistral5_95B, _) => "mistral-5-95b",
            (Self::MuseGlimmer30B, _) => "muse-glimmer-1.5-30b",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterconnectMode {
    Auto,
    Nvlink,
    Ddio,
}

impl InterconnectMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "nvlink" | "p2p" => Ok(Self::Nvlink),
            "ddio" | "pcie" | "pcie_ddio" => Ok(Self::Ddio),
            other => Err(format!(
                "invalid interconnect '{}' (expected: auto, nvlink, ddio)",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Nvlink => "nvlink",
            Self::Ddio => "ddio",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSelection {
    Auto,
    Explicit(Vec<i32>),
}

impl GpuSelection {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let mut ids = Vec::new();
        for part in t.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let id = p
                .parse::<i32>()
                .map_err(|_| format!("invalid GPU index '{}' in '{}'", p, s))?;
            if id < 0 {
                return Err(format!("GPU index must be >= 0, got {}", id));
            }
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        if !matches!(ids.len(), 1 | 2 | 4) {
            return Err(format!(
                "GPU count must be 1, 2, or 4 (got {} from '{}')",
                ids.len(),
                s
            ));
        }
        Ok(Self::Explicit(ids))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoOrUsize {
    Auto,
    Fixed(usize),
}

impl AutoOrUsize {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            t.parse::<usize>()
                .map(Self::Fixed)
                .map_err(|_| format!("expected 'auto' or non-negative integer, got '{}'", s))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AutoOrF64 {
    Auto,
    Fixed(f64),
}

impl AutoOrF64 {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            let v = t
                .parse::<f64>()
                .map_err(|_| format!("expected 'auto' or number, got '{}'", s))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("value must be > 0, got '{}'", s));
            }
            Ok(Self::Fixed(v))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoOrU64 {
    Auto,
    Fixed(u64),
}

impl AutoOrU64 {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            t.parse::<u64>()
                .map(Self::Fixed)
                .map_err(|_| format!("expected 'auto' or integer GiB, got '{}'", s))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrafterChoice {
    Auto,
    Off,
    Dir(String),
}

impl DrafterChoice {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") || t == "0" {
            Ok(Self::Off)
        } else {
            Ok(Self::Dir(t.to_string()))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantSelection {
    Auto,
    Awq,
    LucyVq(String),
    FitqGguf(String),
}

impl QuantSelection {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Auto | Self::Awq => "awq",
            Self::LucyVq(_) => "lucy_vq",
            Self::FitqGguf(_) => "fitq_gguf",
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware probe (CPU-only via nvidia-smi + /proc/meminfo, or --simulate-gpu)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub index: i32,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub vram_gb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProbe {
    pub gpus: Vec<GpuInfo>,
    pub has_nvlink: bool,
    pub nvlink_pairs: Vec<(i32, i32)>,
    pub host_ram_total_gb: u64,
    pub host_ram_avail_gb: u64,
    pub simulated: bool,
}

impl HardwareProbe {
    pub fn detect_cpu_only() -> Self {
        let gpus = query_nvidia_smi_gpus().unwrap_or_default();
        let (has_nvlink, nvlink_pairs) = query_nvidia_smi_nvlink().unwrap_or((false, Vec::new()));
        let (host_ram_total_gb, host_ram_avail_gb) =
            match crate::host_prefix_cache::detect_host_ram_bytes() {
                Some((t, a)) => (t / (1024 * 1024 * 1024), a / (1024 * 1024 * 1024)),
                None => (128, 96),
            };
        Self {
            gpus,
            has_nvlink,
            nvlink_pairs,
            host_ram_total_gb,
            host_ram_avail_gb,
            simulated: false,
        }
    }

    /// Parse synthetic hardware spec for offline `--plan` and unit tests.
    /// Format: `<count>x<vram_gb>[:<cc_maj>.<cc_min>[:<nvlink|pcie>[:<ram_gb>]]]`
    /// Example: `1x16:6.0:pcie`, `2x32:7.0:nvlink`, `4x32:7.0:pcie:256`
    pub fn from_sim_spec(spec: &str) -> Result<Self, String> {
        let parts: Vec<&str> = spec.trim().split(':').collect();
        if parts.is_empty() || parts[0].is_empty() {
            return Err("empty --simulate-gpu spec".into());
        }
        let (cnt_s, vram_s) = parts[0].split_once('x').ok_or_else(|| {
            format!(
                "invalid --simulate-gpu '{}' (expected <count>x<vram_gb>[:<cc>[:<nvlink|pcie>[:<ram_gb>]]])",
                spec
            )
        })?;
        let count: usize = cnt_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid GPU count '{}'", cnt_s))?;
        if count == 0 || count > 16 {
            return Err(format!("simulated GPU count must be 1..16, got {}", count));
        }
        let vram_gb: f64 = vram_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid VRAM GiB '{}'", vram_s))?;
        if !vram_gb.is_finite() || vram_gb <= 0.0 {
            return Err(format!("simulated VRAM must be > 0, got '{}'", vram_s));
        }
        let (cc_major, cc_minor) = if let Some(cc) = parts.get(1) {
            let (maj, min) = cc
                .trim()
                .split_once('.')
                .ok_or_else(|| format!("invalid compute cap '{}' (expected e.g. 7.0)", cc))?;
            (
                maj.parse::<i32>().map_err(|_| format!("invalid cc major '{}'", maj))?,
                min.parse::<i32>().map_err(|_| format!("invalid cc minor '{}'", min))?,
            )
        } else {
            (7, 0)
        };
        let has_nvlink = if let Some(link) = parts.get(2) {
            match link.trim().to_ascii_lowercase().as_str() {
                "nvlink" | "p2p" => true,
                "pcie" | "ddio" => false,
                other => {
                    return Err(format!(
                        "invalid interconnect '{}' in --simulate-gpu (expected nvlink or pcie)",
                        other
                    ))
                }
            }
        } else {
            cc_major >= 7 && count > 1
        };
        let host_ram_total_gb: u64 = if let Some(ram) = parts.get(3) {
            ram.trim()
                .parse::<u64>()
                .map_err(|_| format!("invalid host RAM GiB '{}'", ram))?
        } else {
            128
        };
        let host_ram_avail_gb = (host_ram_total_gb * 3 / 4).max(1);
        let gpu_label = match (cc_major, cc_minor) {
            (6, 0) => "Simulated Tesla P100",
            (6, 1) => "Simulated Tesla P40",
            (7, 0) => "Simulated Tesla V100",
            (7, 5) => "Simulated Tesla T4",
            (8, 0) => "Simulated A100",
            (8, 6) => "Simulated RTX 3090 / A10",
            (8, 9) => "Simulated RTX 4090 / L40",
            (9, 0) => "Simulated H100",
            _ => "Simulated CUDA GPU",
        };
        let mut gpus = Vec::with_capacity(count);
        for i in 0..count {
            gpus.push(GpuInfo {
                index: i as i32,
                name: format!("{} {:.0}GB", gpu_label, vram_gb),
                cc_major,
                cc_minor,
                vram_gb,
            });
        }
        let mut nvlink_pairs = Vec::new();
        if has_nvlink && count > 1 {
            for i in 0..count {
                for j in (i + 1)..count {
                    nvlink_pairs.push((i as i32, j as i32));
                }
            }
        }
        Ok(Self {
            gpus,
            has_nvlink,
            nvlink_pairs,
            host_ram_total_gb,
            host_ram_avail_gb,
            simulated: true,
        })
    }

    pub fn gpu_by_index(&self, idx: i32) -> Option<&GpuInfo> {
        self.gpus.iter().find(|g| g.index == idx)
    }

    pub fn pair_has_nvlink(&self, a: i32, b: i32) -> bool {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        self.nvlink_pairs.contains(&(lo, hi))
    }

    pub fn group_fully_nvlink(&self, devs: &[i32]) -> bool {
        if devs.len() <= 1 {
            return false;
        }
        if self.nvlink_pairs.is_empty() {
            return self.has_nvlink;
        }
        for i in 0..devs.len() {
            for j in (i + 1)..devs.len() {
                if !self.pair_has_nvlink(devs[i], devs[j]) {
                    return false;
                }
            }
        }
        true
    }
}

fn query_nvidia_smi_gpus() -> Option<Vec<GpuInfo>> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() < 4 {
            continue;
        }
        let index = cols[0].parse::<i32>().ok()?;
        let name = cols[1].to_string();
        let (maj, min) = cols[2].split_once('.').unwrap_or(("7", "0"));
        let cc_major = maj.parse::<i32>().unwrap_or(7);
        let cc_minor = min.parse::<i32>().unwrap_or(0);
        let mib = cols[3].parse::<f64>().unwrap_or(0.0);
        let mut vram_gb = mib / 1024.0;
        if vram_gb <= 0.1 { // unified_fallback (e.g. NVIDIA GB10 / Grace-Blackwell reports [N/A])
            if let Some((tot_b, _)) = crate::host_prefix_cache::detect_host_ram_bytes() {
                vram_gb = (tot_b as f64) / (1024.0 * 1024.0 * 1024.0);
            }
        }
        gpus.push(GpuInfo {
            index,
            name,
            cc_major,
            cc_minor,
            vram_gb,
        });
    }
    Some(gpus)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(nc) = chars.next() {
                    if nc.is_ascii_alphabetic() {
                        break;
                    }
                }
                continue;
            }
        }
        out.push(c);
    }
    out
}

pub fn parse_nvidia_smi_topo_nvlink(topo_text: &str) -> (bool, Vec<(i32, i32)>) {
    let clean = strip_ansi(topo_text);
    let mut col_gpu_ids: Vec<i32> = Vec::new();
    let mut pairs: Vec<(i32, i32)> = Vec::new();
    let mut any_nv = false;
    for line in clean.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        if col_gpu_ids.is_empty() && tokens.iter().any(|t| t.starts_with("GPU")) {
            for tok in &tokens {
                if let Some(rest) = tok.strip_prefix("GPU") {
                    if let Ok(id) = rest.parse::<i32>() {
                        col_gpu_ids.push(id);
                    }
                }
            }
            continue;
        }
        if let Some(rest) = tokens[0].strip_prefix("GPU") {
            if let Ok(row_id) = rest.parse::<i32>() {
                for (ci, &col_id) in col_gpu_ids.iter().enumerate() {
                    if let Some(cell) = tokens.get(ci + 1) {
                        if cell.starts_with("NV")
                            && cell.len() >= 3
                            && cell.as_bytes()[2].is_ascii_digit()
                        {
                            any_nv = true;
                            if row_id < col_id {
                                pairs.push((row_id, col_id));
                            }
                        }
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    (any_nv, pairs)
}

fn query_nvidia_smi_nvlink() -> Option<(bool, Vec<(i32, i32)>)> {
    let out = Command::new("nvidia-smi").args(["topo", "-m"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    Some(parse_nvidia_smi_topo_nvlink(&stdout))
}

// ---------------------------------------------------------------------------
// Layered configuration (CLI > TOML > Env > Auto)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct ServeLayer {
    pub model_dir: Option<String>,
    pub model_family: Option<ModelFamily>,
    pub model_name: Option<String>,
    pub profile: Option<Profile>,
    pub gpus: Option<GpuSelection>,
    pub tp_size: Option<usize>,
    pub bind: Option<String>,
    pub max_slots: Option<usize>,
    pub max_seq: Option<usize>,
    pub interconnect: Option<InterconnectMode>,
    pub gpu_moe_layers: Option<AutoOrUsize>,
    pub moe_cache: Option<crate::moe_cache::MoeCacheMode>,
    pub moe_cache_slots: Option<AutoOrUsize>,
    pub kv_pool_gb: Option<AutoOrF64>,
    pub ram_prefix_gb: Option<AutoOrU64>,
    pub prefix_disk_dir: Option<String>,
    pub fitq_dir: Option<String>,
    pub lvq_file: Option<String>,
    pub drafter: Option<DrafterChoice>,
    pub mtp_k: Option<AutoOrUsize>,
    pub batch_dflash2: Option<bool>,
    pub no_graph: Option<bool>,
    pub vision_mode: Option<String>,
    pub advanced_env: BTreeMap<String, String>,
}

impl ServeLayer {
    pub fn from_env_pairs<'a, I>(vars: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut layer = Self::default();
        for (k, v) in vars {
            let vt = v.trim();
            if vt.is_empty() {
                continue;
            }
            match k {
                "LUCY_FORCE_DDIO" => {
                    if vt == "1" || vt.eq_ignore_ascii_case("true") {
                        layer.interconnect = Some(InterconnectMode::Ddio);
                    }
                }
                "LUCY_GPU_MOE_LAYERS" => {
                    layer.gpu_moe_layers = Some(AutoOrUsize::parse(vt)?);
                }
                "LUCY_MOE_EXPERT_CACHE" => {
                    layer.moe_cache = Some(crate::moe_cache::MoeCacheMode::parse(vt)?);
                }
                "LUCY_MOE_CACHE_SLOTS" => {
                    layer.moe_cache_slots = Some(AutoOrUsize::parse(vt)?);
                }
                "LUCY_KV_POOL_GB" => {
                    layer.kv_pool_gb = Some(AutoOrF64::parse(vt)?);
                }
                "LUCY_RAM_PREFIX_GB" => {
                    layer.ram_prefix_gb = Some(AutoOrU64::parse(vt)?);
                }
                "LUCY_PREFIX_DISK_DIR" => {
                    layer.prefix_disk_dir = Some(vt.to_string());
                }
                "LUCY_FITQ_GGUF_DIR" => {
                    layer.fitq_dir = Some(vt.to_string());
                }
                "LUCY_VQ_FILE" => {
                    layer.lvq_file = Some(vt.to_string());
                }
                "LUCY_DFLASH2_DIR" | "LUCY_DMTP_DIR" => {
                    layer.drafter = Some(DrafterChoice::Dir(vt.to_string()));
                }
                "LUCY_SERVE_MTP_K" => {
                    layer.mtp_k = Some(AutoOrUsize::parse(vt)?);
                }
                "LUCY_BATCH_DFLASH2" => {
                    layer.batch_dflash2 = Some(vt == "1" || vt.eq_ignore_ascii_case("true"));
                }
                "LUCY_SERVE_NO_GRAPH" => {
                    layer.no_graph = Some(vt == "1" || vt.eq_ignore_ascii_case("true"));
                }
                _ => {}
            }
        }
        Ok(layer)
    }

    pub fn from_process_env() -> Result<Self, String> {
        let pairs: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| k.starts_with("LUCY_"))
            .collect();
        let refs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        Self::from_env_pairs(refs)
    }

    pub fn from_toml_str(src: &str) -> Result<Self, String> {
        let mut layer = Self::default();
        let mut section = "serve".to_string();
        const VALID_SECTIONS: &[&str] = &["serve", "memory", "speculation", "quant", "advanced"];
        const VALID_SERVE_KEYS: &[&str] = &[
            "model", "model_dir", "model_family", "model_name", "profile", "gpus", "tp",
            "tp_size", "bind", "port", "max_slots", "max_seq", "max_context", "interconnect",
            "no_graph", "vision",
        ];
        const VALID_MEMORY_KEYS: &[&str] = &[
            "gpu_moe_layers", "moe_cache", "moe_cache_slots", "kv_pool_gb", "ram_prefix_gb", "prefix_disk_dir",
        ];
        const VALID_SPEC_KEYS: &[&str] = &["drafter", "mtp_k", "batch_dflash2"];
        const VALID_QUANT_KEYS: &[&str] = &["fitq_dir", "lvq_file"];

        for (idx, raw_line) in src.lines().enumerate() {
            let line_no = idx + 1;
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let sec = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if !VALID_SECTIONS.contains(&sec.as_str()) {
                    let hint = suggest_closest(&sec, VALID_SECTIONS)
                        .map(|(s, _)| format!(" (did you mean [{}]?)", s))
                        .unwrap_or_default();
                    return Err(format!(
                        "TOML line {}: unknown section [{}]{}",
                        line_no, sec, hint
                    ));
                }
                section = sec;
                continue;
            }
            let (raw_k, raw_v) = line.split_once('=').ok_or_else(|| {
                format!("TOML line {}: expected `key = value`, got '{}'", line_no, line)
            })?;
            let key = raw_k.trim();
            let val = raw_v.trim();
            if key.is_empty() || val.is_empty() {
                return Err(format!("TOML line {}: empty key or value", line_no));
            }
            if section == "advanced" {
                if !is_known_lucy_env(key) {
                    let known: Vec<&str> = KNOWN_LUCY_ENV_VARS.iter().map(|e| e.name).collect();
                    let hint = suggest_closest(key, &known)
                        .map(|(s, _)| format!(" (did you mean '{}'?)", s))
                        .unwrap_or_default();
                    return Err(format!(
                        "TOML line {}: unknown [advanced] env key '{}' {}",
                        line_no, key, hint
                    ));
                }
                let s = parse_toml_scalar_as_string(val)
                    .map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                layer.advanced_env.insert(key.to_string(), s);
                continue;
            }
            match (section.as_str(), key) {
                ("serve", "model") | ("serve", "model_dir") => {
                    layer.model_dir = Some(parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "model_family") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.model_family = Some(ModelFamily::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "model_name") => {
                    layer.model_name = Some(parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "profile") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.profile = Some(Profile::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "gpus") => {
                    layer.gpus = Some(parse_toml_gpus(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "tp") | ("serve", "tp_size") => {
                    let n = parse_toml_usize(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    if !matches!(n, 1 | 2 | 4) {
                        return Err(format!("TOML line {}: tp_size must be 1, 2, or 4 (got {})", line_no, n));
                    }
                    layer.tp_size = Some(n);
                }
                ("serve", "bind") => {
                    layer.bind = Some(parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "port") => {
                    let p = parse_toml_usize(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    if p == 0 || p > 65535 {
                        return Err(format!("TOML line {}: invalid port {}", line_no, p));
                    }
                    layer.bind = Some(format!("0.0.0.0:{}", p));
                }
                ("serve", "max_slots") => {
                    layer.max_slots = Some(parse_toml_usize(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "max_seq") | ("serve", "max_context") => {
                    layer.max_seq = Some(parse_toml_usize(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "vision") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?.to_ascii_lowercase();
                    if !matches!(s.as_str(), "auto" | "vram" | "stream" | "off") {
                        return Err(format!("TOML line {}: invalid vision '{}' (expected auto, vram, stream, off)", line_no, s));
                    }
                    layer.vision_mode = Some(s);
                }
                ("serve", "interconnect") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.interconnect = Some(InterconnectMode::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("serve", "no_graph") => {
                    layer.no_graph = Some(parse_toml_bool(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "gpu_moe_layers") => {
                    let s = parse_toml_scalar_as_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.gpu_moe_layers = Some(AutoOrUsize::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "moe_cache") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.moe_cache = Some(crate::moe_cache::MoeCacheMode::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "moe_cache_slots") => {
                    let s = parse_toml_scalar_as_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.moe_cache_slots = Some(AutoOrUsize::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "kv_pool_gb") => {
                    let s = parse_toml_scalar_as_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.kv_pool_gb = Some(AutoOrF64::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "ram_prefix_gb") => {
                    let s = parse_toml_scalar_as_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.ram_prefix_gb = Some(AutoOrU64::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("memory", "prefix_disk_dir") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    if !s.is_empty() {
                        layer.prefix_disk_dir = Some(s);
                    }
                }
                ("speculation", "drafter") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.drafter = Some(DrafterChoice::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("speculation", "mtp_k") => {
                    let s = parse_toml_scalar_as_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    layer.mtp_k = Some(AutoOrUsize::parse(&s).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("speculation", "batch_dflash2") => {
                    layer.batch_dflash2 = Some(parse_toml_bool(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?);
                }
                ("quant", "fitq_dir") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    if !s.is_empty() {
                        layer.fitq_dir = Some(s);
                    }
                }
                ("quant", "lvq_file") => {
                    let s = parse_toml_string(val).map_err(|e| format!("TOML line {}: {}", line_no, e))?;
                    if !s.is_empty() {
                        layer.lvq_file = Some(s);
                    }
                }
                (sec, unknown) => {
                    let allowed = match sec {
                        "serve" => VALID_SERVE_KEYS,
                        "memory" => VALID_MEMORY_KEYS,
                        "speculation" => VALID_SPEC_KEYS,
                        "quant" => VALID_QUANT_KEYS,
                        _ => VALID_SERVE_KEYS,
                    };
                    let hint = suggest_closest(unknown, allowed)
                        .map(|(s, _)| format!(" (did you mean '{}'?)", s))
                        .unwrap_or_default();
                    return Err(format!(
                        "TOML line {}: unknown key '{}' in [{}]{}",
                        line_no, unknown, sec, hint
                    ));
                }
            }
        }
        Ok(layer)
    }

    pub fn overlay(high: &Self, low: &Self) -> Self {
        let mut advanced_env = low.advanced_env.clone();
        for (k, v) in &high.advanced_env {
            advanced_env.insert(k.clone(), v.clone());
        }
        Self {
            model_dir: high.model_dir.clone().or_else(|| low.model_dir.clone()),
            model_family: high.model_family.or(low.model_family),
            model_name: high.model_name.clone().or_else(|| low.model_name.clone()),
            profile: high.profile.or(low.profile),
            gpus: high.gpus.clone().or_else(|| low.gpus.clone()),
            tp_size: high.tp_size.or(low.tp_size),
            bind: high.bind.clone().or_else(|| low.bind.clone()),
            max_slots: high.max_slots.or(low.max_slots),
            max_seq: high.max_seq.or(low.max_seq),
            interconnect: high.interconnect.or(low.interconnect),
            gpu_moe_layers: high.gpu_moe_layers.or(low.gpu_moe_layers),
            moe_cache: high.moe_cache.or(low.moe_cache),
            moe_cache_slots: high.moe_cache_slots.or(low.moe_cache_slots),
            kv_pool_gb: high.kv_pool_gb.or(low.kv_pool_gb),
            ram_prefix_gb: high.ram_prefix_gb.or(low.ram_prefix_gb),
            prefix_disk_dir: high.prefix_disk_dir.clone().or_else(|| low.prefix_disk_dir.clone()),
            fitq_dir: high.fitq_dir.clone().or_else(|| low.fitq_dir.clone()),
            lvq_file: high.lvq_file.clone().or_else(|| low.lvq_file.clone()),
            drafter: high.drafter.clone().or_else(|| low.drafter.clone()),
            mtp_k: high.mtp_k.or(low.mtp_k),
            batch_dflash2: high.batch_dflash2.or(low.batch_dflash2),
            no_graph: high.no_graph.or(low.no_graph),
            vision_mode: high.vision_mode.clone().or_else(|| low.vision_mode.clone()),
            advanced_env,
        }
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for (i, ch) in line.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        match ch {
            '\\' if in_dq => esc = true,
            '"' if !in_sq => in_dq = !in_dq,
            '\'' if !in_dq => in_sq = !in_sq,
            '#' if !in_dq && !in_sq => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_toml_string(val: &str) -> Result<String, String> {
    let v = val.trim();
    if v.starts_with('"') && v.ends_with('"') && v.len() >= 2 {
        let inner = &v[1..v.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => return Err("unterminated escape in string".into()),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    } else if v.starts_with('\'') && v.ends_with('\'') && v.len() >= 2 {
        Ok(v[1..v.len() - 1].to_string())
    } else {
        Err(format!("expected quoted string, got '{}'", v))
    }
}

fn parse_toml_scalar_as_string(val: &str) -> Result<String, String> {
    let v = val.trim();
    if (v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\'')) {
        parse_toml_string(v)
    } else {
        Ok(v.to_string())
    }
}

fn parse_toml_usize(val: &str) -> Result<usize, String> {
    let v = val.trim().replace('_', "");
    v.parse::<usize>()
        .map_err(|_| format!("expected unsigned integer, got '{}'", val))
}

fn parse_toml_bool(val: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(format!("expected boolean (true/false), got '{}'", other)),
    }
}

fn parse_toml_gpus(val: &str) -> Result<GpuSelection, String> {
    let v = val.trim();
    if v.starts_with('[') && v.ends_with(']') {
        let inner = v[1..v.len() - 1].trim();
        if inner.is_empty() {
            return Ok(GpuSelection::Auto);
        }
        GpuSelection::parse(inner)
    } else {
        let s = parse_toml_scalar_as_string(v)?;
        GpuSelection::parse(&s)
    }
}

// ---------------------------------------------------------------------------
// Model directory auto-detection (family + local quant / drafter hints)
// ---------------------------------------------------------------------------

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\"", key);
    let mut rest = json;
    while let Some(pos) = rest.find(&needle) {
        rest = &rest[pos + needle.len()..];
        let trimmed = rest.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let num_part = after_colon.trim_start();
            let digits: String = num_part.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(v) = digits.parse::<usize>() {
                return Some(v);
            }
        }
    }
    None
}

pub fn detect_model_family(model_dir: &str) -> ModelFamily {
    let base = Path::new(model_dir);
    // 1. Mistral 5 / NemoChonk-Nano-95B (Mistral native params.json + tekken.json)
    let params_path = base.join("params.json");
    if params_path.is_file() {
        if base.join("tekken.json").is_file() {
            return ModelFamily::Mistral5_95B;
        }
        if let Ok(ptxt) = std::fs::read_to_string(&params_path) {
            let pl = ptxt.to_ascii_lowercase();
            if pl.contains("delta") || pl.contains("nemochonk") || pl.contains("mistral") {
                return ModelFamily::Mistral5_95B;
            }
        }
    }
    // 2. Hugging Face config.json inspection (Muse-Glimmer 52L/6656 vs Qwen 125B/35B)
    let cfg_path = base.join("config.json");
    if let Ok(txt) = std::fs::read_to_string(&cfg_path) {
        let low_cfg = txt.to_ascii_lowercase();
        let layers = extract_json_usize(&txt, "num_hidden_layers").unwrap_or(0);
        let hidden = extract_json_usize(&txt, "hidden_size").unwrap_or(0);
        if low_cfg.contains("muse")
            || low_cfg.contains("glimmer")
            || (layers == 52 && hidden == 6656)
        {
            return ModelFamily::MuseGlimmer30B;
        }
        if low_cfg.contains("nemochonk") || low_cfg.contains("mistral5") {
            return ModelFamily::Mistral5_95B;
        }
        if layers >= 48 || hidden >= 2560 {
            return ModelFamily::Qwen38FlashNext125B;
        }
        if layers > 0 || hidden > 0 {
            return ModelFamily::Qwen4_35B;
        }
    }
    // 3. Directory name heuristic fallback
    let lower = model_dir.to_ascii_lowercase();
    if lower.contains("mistral5")
        || lower.contains("mistral-5")
        || lower.contains("nemochonk")
    {
        ModelFamily::Mistral5_95B
    } else if lower.contains("muse-glimmer")
        || lower.contains("muse_glimmer")
        || lower.contains("glimmer")
    {
        ModelFamily::MuseGlimmer30B
    } else if lower.contains("125b")
        || lower.contains("flash-next")
        || lower.contains("qwen4-moe-awq-g32")
    {
        ModelFamily::Qwen38FlashNext125B
    } else {
        ModelFamily::Qwen4_35B
    }
}

// ---------------------------------------------------------------------------
// CLI parser for `lucy-engine serve ...`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct ServeCliOptions {
    pub layer: ServeLayer,
    pub config_path: Option<String>,
    pub plan_only: bool,
    pub emit_config_path: Option<String>,
    pub simulate_gpu: Option<String>,
}

pub fn parse_serve_cli_args(args: &[String]) -> Result<ServeCliOptions, String> {
    let mut opts = ServeCliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("flag '{}' requires a value", flag))
        };
        match arg {
            "--config" | "-c" => {
                opts.config_path = Some(next_val(&mut i, arg)?);
            }
            "--plan" | "--dry-run" => {
                opts.plan_only = true;
            }
            "--emit-config" => {
                opts.emit_config_path = Some(next_val(&mut i, arg)?);
            }
            "--simulate-gpu" => {
                opts.simulate_gpu = Some(next_val(&mut i, arg)?);
            }
            "--model" | "--model-dir" => {
                opts.layer.model_dir = Some(next_val(&mut i, arg)?);
            }
            "--model-family" | "--family" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.model_family = Some(ModelFamily::parse(&v)?);
            }
            "--model-name" => {
                opts.layer.model_name = Some(next_val(&mut i, arg)?);
            }
            "--profile" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.profile = Some(Profile::parse(&v)?);
            }
            "--gpus" | "--devs" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.gpus = Some(GpuSelection::parse(&v)?);
            }
            "--tp" | "--tp-size" => {
                let v = next_val(&mut i, arg)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --tp '{}'", v))?;
                if !matches!(n, 1 | 2 | 4) {
                    return Err(format!("--tp must be 1, 2, or 4 (got {})", n));
                }
                opts.layer.tp_size = Some(n);
            }
            "--bind" | "--listen" => {
                opts.layer.bind = Some(next_val(&mut i, arg)?);
            }
            "--port" | "-p" => {
                let v = next_val(&mut i, arg)?;
                let port: u16 = v
                    .parse()
                    .map_err(|_| format!("invalid --port '{}' (expected 1..65535)", v))?;
                if port == 0 {
                    return Err("--port must be 1..65535".into());
                }
                opts.layer.bind = Some(format!("0.0.0.0:{}", port));
            }
            "--max-slots" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.max_slots = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --max-slots '{}'", v))?,
                );
            }
            "--max-seq" | "--max-context" | "--ctx" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.max_seq = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid {} '{}'", arg, v))?,
                );
            }
            "--vision" => {
                let v = next_val(&mut i, arg)?.trim().to_ascii_lowercase();
                if !matches!(v.as_str(), "auto" | "vram" | "stream" | "off") {
                    return Err(format!(
                        "invalid --vision '{}' (expected: auto, vram, stream, off)",
                        v
                    ));
                }
                opts.layer.vision_mode = Some(v);
            }
            "--interconnect" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.interconnect = Some(InterconnectMode::parse(&v)?);
            }
            "--gpu-moe-layers" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.gpu_moe_layers = Some(AutoOrUsize::parse(&v)?);
            }
            "--moe-cache" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.moe_cache = Some(crate::moe_cache::MoeCacheMode::parse(&v)?);
            }
            "--moe-cache-slots" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.moe_cache_slots = Some(AutoOrUsize::parse(&v)?);
            }
            "--kv-gb" | "--kv-pool-gb" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.kv_pool_gb = Some(AutoOrF64::parse(&v)?);
            }
            "--prefix-ram-gb" | "--ram-prefix-gb" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.ram_prefix_gb = Some(AutoOrU64::parse(&v)?);
            }
            "--prefix-disk" | "--prefix-disk-dir" => {
                opts.layer.prefix_disk_dir = Some(next_val(&mut i, arg)?);
            }
            "--fitq-dir" => {
                opts.layer.fitq_dir = Some(next_val(&mut i, arg)?);
            }
            "--lvq" | "--lvq-file" => {
                opts.layer.lvq_file = Some(next_val(&mut i, arg)?);
            }
            "--drafter" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.drafter = Some(DrafterChoice::parse(&v)?);
            }
            "--mtp-k" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.mtp_k = Some(AutoOrUsize::parse(&v)?);
            }
            "--batch-dflash2" => {
                let v = next_val(&mut i, arg)?;
                opts.layer.batch_dflash2 = Some(parse_toml_bool(&v)?);
            }
            "--no-graph" => {
                opts.layer.no_graph = Some(true);
            }
            other if other.starts_with('-') => {
                const KNOWN_FLAGS: &[&str] = &[
                    "--config", "--plan", "--dry-run", "--emit-config", "--simulate-gpu",
                    "--model", "--model-family", "--model-name", "--profile", "--gpus",
                    "--tp", "--bind", "--port", "--max-slots", "--max-seq", "--max-context", "--vision", "--interconnect",
                    "--gpu-moe-layers", "--moe-cache", "--moe-cache-slots", "--kv-gb", "--prefix-ram-gb", "--prefix-disk",
                    "--fitq-dir", "--lvq", "--drafter", "--mtp-k", "--batch-dflash2",
                    "--no-graph",
                ];
                let hint = suggest_closest(other, KNOWN_FLAGS)
                    .map(|(s, _)| format!(" (did you mean '{}'?)", s))
                    .unwrap_or_default();
                return Err(format!("unknown `serve` flag '{}' {}", other, hint));
            }
            positional => {
                if opts.layer.model_dir.is_none() {
                    opts.layer.model_dir = Some(positional.to_string());
                } else {
                    return Err(format!(
                        "unexpected positional argument '{}' (model_dir already set to '{}')",
                        positional,
                        opts.layer.model_dir.as_deref().unwrap_or("")
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(opts)
}

// ---------------------------------------------------------------------------
// Planner: resolves exact runtime configuration from merged layers + hardware
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPlan {
    pub model_dir: String,
    pub model_family: ModelFamily,
    pub model_name: String,
    pub profile: Profile,
    pub source_label: String,
    pub devices: Vec<i32>,
    pub tp_size: usize,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub gpu_name: String,
    pub vram_gb: f64,
    pub host_ram_total_gb: u64,
    pub host_ram_avail_gb: u64,
    pub interconnect: &'static str,
    pub force_ddio: bool,
    pub quant: QuantSelection,
    pub total_moe_layers: usize,
    pub gpu_moe_layers: usize,
    pub host_moe_layers: usize,
    pub moe_cache_mode: crate::moe_cache::MoeCacheMode,
    pub expert_cache_slots_per_layer: usize,
    pub est_expert_cache_vram_gb: f64,
    pub moe_layer_mib: f64,
    pub est_model_vram_gb: f64,
    pub est_host_moe_ram_gb: f64,
    pub kv_pool_gb: f64,
    pub ram_prefix_gb: u64,
    pub prefix_disk_dir: Option<String>,
    pub drafter_dir: Option<String>,
    pub drafter_explicit_off: bool,
    pub mtp_k: usize,
    pub mtp_weights_loaded: bool,
    pub batch_dflash2: bool,
    pub no_graph: bool,
    pub bind: String,
    pub max_slots: usize,
    pub explicit_max_slots: bool,
    pub max_seq: usize,
    pub vision_mode: String,
    pub advanced_env: BTreeMap<String, String>,
    pub simulated: bool,
    pub notes: Vec<String>,
}

fn compute_auto_kv_pool_gb(total_vram_gb: f64, model_vram_est_gb: f64, cap_gb: f64) -> f64 {
    let headroom = if total_vram_gb <= 17.0 { 1.4 } else { 2.0 };
    let raw = (total_vram_gb - model_vram_est_gb - headroom).clamp(0.5, cap_gb);
    ((raw * 10.0).floor() / 10.0).max(0.5)
}

fn pick_auto_devices(probe: &HardwareProbe, target_tp: usize) -> Result<Vec<i32>, String> {
    if probe.gpus.len() < target_tp {
        return Err(format!(
            "requested TP{} but only {} GPU(s) detected (use --gpus or --simulate-gpu)",
            target_tp,
            probe.gpus.len()
        ));
    }
    if target_tp == 1 {
        return Ok(vec![probe.gpus[0].index]);
    }
    if target_tp == 2 && !probe.nvlink_pairs.is_empty() {
        let (a, b) = probe.nvlink_pairs[0];
        return Ok(vec![a, b]);
    }
    if target_tp == 4 && probe.gpus.len() >= 4 {
        // Prefer contiguous 4-GPU island [0,1,2,3] or [4,5,6,7] if NVLink-connected
        for start in (0..=probe.gpus.len() - 4).step_by(4) {
            let cand: Vec<i32> = probe.gpus[start..start + 4].iter().map(|g| g.index).collect();
            if probe.group_fully_nvlink(&cand) {
                return Ok(cand);
            }
        }
    }
    Ok(probe.gpus.iter().take(target_tp).map(|g| g.index).collect())
}

pub fn resolve_plan(
    cli: &ServeLayer,
    toml: Option<&ServeLayer>,
    env: &ServeLayer,
    probe: &HardwareProbe,
) -> Result<ResolvedPlan, String> {
    let merged_te = match toml {
        Some(t) => ServeLayer::overlay(t, env),
        None => env.clone(),
    };
    let cfg = ServeLayer::overlay(cli, &merged_te);

    let cli_has_any = cli.model_dir.is_some()
        || cli.model_family.is_some()
        || cli.model_name.is_some()
        || cli.profile.is_some()
        || cli.gpus.is_some()
        || cli.tp_size.is_some()
        || cli.bind.is_some()
        || cli.max_slots.is_some()
        || cli.max_seq.is_some()
        || cli.interconnect.is_some()
        || cli.gpu_moe_layers.is_some()
        || cli.moe_cache.is_some()
        || cli.moe_cache_slots.is_some()
        || cli.kv_pool_gb.is_some()
        || cli.ram_prefix_gb.is_some()
        || cli.prefix_disk_dir.is_some()
        || cli.fitq_dir.is_some()
        || cli.lvq_file.is_some()
        || cli.drafter.is_some()
        || cli.mtp_k.is_some()
        || cli.batch_dflash2.is_some()
        || cli.no_graph.is_some()
        || cli.vision_mode.is_some()
        || !cli.advanced_env.is_empty();
    let source_label = match (toml.is_some(), cli_has_any) {
        (true, true) => "cli+toml",
        (true, false) => "toml",
        (false, true) => "cli",
        (false, false) => "auto",
    }
    .to_string();

    let model_dir = cfg
        .model_dir
        .clone()
        .ok_or_else(|| "missing <model_dir> (pass positional path or set `model` in TOML)".to_string())?;
    let model_family = cfg
        .model_family
        .unwrap_or_else(|| detect_model_family(&model_dir));
    let profile = cfg.profile.unwrap_or(Profile::Auto);

    // Select devices & TP size
    let devices: Vec<i32> = match &cfg.gpus {
        Some(GpuSelection::Explicit(devs)) => {
            if let Some(tp_req) = cfg.tp_size {
                if tp_req != devs.len() {
                    return Err(format!(
                        "--tp {} conflicts with explicit --gpus ({} devices)",
                        tp_req,
                        devs.len()
                    ));
                }
            }
            devs.clone()
        }
        _ => {
            let target_tp = match cfg.tp_size {
                Some(tp) => tp,
                None => match model_family {
                    ModelFamily::Qwen38FlashNext125B | ModelFamily::Mistral5_95B => 4,
                    ModelFamily::Qwen4_35B | ModelFamily::MuseGlimmer30B => {
                        if probe.gpus.len() >= 4 {
                            4
                        } else if probe.gpus.len() >= 2 {
                            2
                        } else {
                            1
                        }
                    }
                },
            };
            pick_auto_devices(probe, target_tp)?
        }
    };
    let tp_size = devices.len();
    if model_family == ModelFamily::Qwen38FlashNext125B && tp_size != 4 && tp_size != 1 {
        return Err(format!(
            "Qwen3.8-Flash-Next 125B requires TP4 (4 GPUs) or TP1 (Pure-GGUF 96-128GB), got TP{} ({:?})",
            tp_size, devices
        ));
    }
    if model_family == ModelFamily::Qwen38FlashNext125B && tp_size == 1 && probe.gpus.iter().map(|g| g.vram_gb).fold(f64::INFINITY, f64::min) < 80.0 {
        return Err(format!(
            "Qwen3.8-Flash-Next 125B requires TP4 (4 GPUs) on <=32GB GPUs, got TP1 ({:?})",
            devices
        ));
    }
    if model_family == ModelFamily::Mistral5_95B && tp_size != 4 {
        return Err(format!(
            "Mistral 5 95B requires TP4 (4 GPUs, e.g. 4x V100 or 4x P100), got TP{} ({:?})",
            tp_size, devices
        ));
    }
    if !matches!(tp_size, 1 | 2 | 4) {
        return Err(format!("unsupported TP size {} (supported: 1, 2, 4)", tp_size));
    }

    // Inspect representative GPU characteristics
    let rep_gpu = probe
        .gpu_by_index(devices[0])
        .or_else(|| probe.gpus.first());
    let (cc_major, cc_minor, gpu_name, vram_gb) = match rep_gpu {
        Some(g) => (g.cc_major, g.cc_minor, g.name.clone(), g.vram_gb),
        None => (7, 0, "Unknown CUDA GPU".to_string(), 32.0),
    };
    // If multiple selected GPUs have heterogeneous VRAM, size conservatively by minimum VRAM
    let min_vram_gb = devices
        .iter()
        .filter_map(|&id| probe.gpu_by_index(id).map(|g| g.vram_gb))
        .fold(vram_gb, f64::min);

    let mut notes = Vec::new();

    // Interconnect decision
    let ic_pref = cfg.interconnect.unwrap_or(match profile {
        Profile::Pcie => InterconnectMode::Ddio,
        _ => InterconnectMode::Auto,
    });
    let (interconnect, force_ddio) = if tp_size == 1 {
        ("single_gpu", false)
    } else {
        match ic_pref {
            InterconnectMode::Ddio => ("pcie_ddio", true),
            InterconnectMode::Nvlink => ("nvlink", false),
            InterconnectMode::Auto => {
                let pascal = cc_major < 7;
                if !pascal && probe.group_fully_nvlink(&devices) {
                    ("nvlink", false)
                } else {
                    ("pcie_ddio", true)
                }
            }
        }
    };
    if tp_size > 1 && interconnect == "pcie_ddio" && cc_major < 7 {
        notes.push("Pascal GPU (cc < 7.0): using PCIe DDIO Zero-Copy AllReduce".into());
    }

    // Quant selection
    let quant = if let Some(ref lf) = cfg.lvq_file {
        QuantSelection::LucyVq(lf.clone())
    } else if let Some(ref fd) = cfg.fitq_dir {
        QuantSelection::FitqGguf(fd.clone())
    } else {
        QuantSelection::Awq
    };

    // Drafter selection
    let (drafter_dir, drafter_explicit_off) = match cfg.drafter.clone().unwrap_or(DrafterChoice::Auto) {
        DrafterChoice::Off => (None, true),
        DrafterChoice::Dir(d) => (Some(d), false),
        DrafterChoice::Auto => (None, false),
    };
    let has_drafter = drafter_dir.is_some();
    let drafter_has_t1 = drafter_dir.as_deref().map(detect_drafter_has_t1).unwrap_or(false);
    let pure_dflash2 = has_drafter && !drafter_has_t1;
    let moe_cache_mode = cfg.moe_cache.unwrap_or(crate::moe_cache::MoeCacheMode::Auto);

    // Exact VRAM / MoE / KV / MTP sizing mirroring runtime code
    let (total_moe_layers, gpu_moe_layers, host_moe_layers, expert_cache_slots_per_layer, est_expert_cache_vram_gb, moe_layer_mib, est_model_vram_gb, est_host_moe_ram_gb, kv_pool_gb, mtp_k, mtp_weights_loaded) =
        match (model_family, tp_size) {
            (ModelFamily::Qwen4_35B, 1 | 2) => {
                const NUM_LAYERS: usize = 40;
                const H: usize = 2048;
                const MOE_INTER: usize = 512;
                const NUM_EXPERTS: usize = 256;
                let experts_per_rank = NUM_EXPERTS / tp_size;
                let moe_layer_bytes: usize = match &quant {
                    QuantSelection::LucyVq(lf) => {
                        let bpg = crate::lucy_vq::LucyVqIndex::open(lf)
                            .map(|x| x.bytes_per_grp)
                            .unwrap_or(82);
                        experts_per_rank * (2 * MOE_INTER * (H / 128) * bpg + H * (MOE_INTER / 128) * bpg)
                    }
                    QuantSelection::FitqGguf(_) => {
                        experts_per_rank * (2 * MOE_INTER * (H / 128) * 82 + H * (MOE_INTER / 128) * 82)
                    }
                    QuantSelection::Auto | QuantSelection::Awq => {
                        experts_per_rank
                            * (2 * (MOE_INTER * (H / 8) * 4 + MOE_INTER * (H / 128) * 2)
                                + (H * (MOE_INTER / 8) * 4 + H * (MOE_INTER / 128) * 2))
                    }
                };
                let moe_layer_gb = (moe_layer_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                let base_non_moe_gb = (if tp_size == 1 { 4.2 } else { 3.0 })
                    + (if has_drafter { 1.0 } else { 0.0 });
                let explicit_mtp = match cfg.mtp_k {
                    Some(AutoOrUsize::Fixed(k)) => Some(k),
                    _ => None,
                };
                let profile_mtp_default = match profile {
                    Profile::LowVram => 0,
                    Profile::Speed => 4,
                    _ => 3,
                };
                let mtp_gb_unit = if tp_size == 1 { 0.7 } else { 0.45 };
                let full_needs_mtp_w = (!pure_dflash2 && explicit_mtp.unwrap_or(profile_mtp_default) > 0)
                    || (has_drafter && drafter_has_t1);
                let full_model_vram_gb = base_non_moe_gb
                    + (if full_needs_mtp_w { mtp_gb_unit } else { 0.0 })
                    + (NUM_LAYERS as f64) * moe_layer_gb;
                let full_fits_vram = min_vram_gb >= full_model_vram_gb + 1.5;
                let kv_cap = match profile {
                    Profile::LowVram => {
                        if min_vram_gb <= 17.0 { 1.0 } else if min_vram_gb <= 25.0 { 2.0 } else { 4.0 }
                    }
                    Profile::Speed => 8.0,
                    _ => 7.5,
                };
                let kv_pool_gb = match cfg.kv_pool_gb {
                    Some(AutoOrF64::Fixed(v)) => v.max(0.1),
                    _ => {
                        if full_fits_vram {
                            compute_auto_kv_pool_gb(min_vram_gb, full_model_vram_gb, kv_cap)
                        } else if min_vram_gb >= 22.0 {
                            2.0_f64.min(kv_cap)
                        } else if min_vram_gb >= 14.0 {
                            1.0_f64.min(kv_cap)
                        } else {
                            0.5
                        }
                    }
                };
                let explicit_gpu_layers = match cfg.gpu_moe_layers {
                    Some(AutoOrUsize::Fixed(n)) => Some(n.min(NUM_LAYERS)),
                    _ => None,
                };
                let explicit_cache_slots = match cfg.moe_cache_slots {
                    Some(AutoOrUsize::Fixed(s)) => Some(s),
                    _ => None,
                };
                let mtp_extra = if (has_drafter && drafter_has_t1)
                    || (!pure_dflash2 && explicit_mtp.unwrap_or(if full_fits_vram { profile_mtp_default } else { 0 }) > 0)
                {
                    mtp_gb_unit
                } else {
                    0.0
                };
                let safety_gb = if min_vram_gb <= 10.0 { 0.8 } else { 1.2 };
                let avail_for_moe = (min_vram_gb - base_non_moe_gb - mtp_extra - kv_pool_gb - safety_gb).max(0.0);
                let moe_plan = crate::moe_cache::plan_moe_vram_layout(
                    NUM_LAYERS,
                    experts_per_rank,
                    moe_layer_bytes,
                    tp_size,
                    avail_for_moe,
                    explicit_gpu_layers,
                    moe_cache_mode,
                    explicit_cache_slots,
                    None,
                );
                let gpu_moe_layers = moe_plan.gpu_moe_layers;
                let host_moe_layers = moe_plan.host_moe_layers;
                let cache_slots = moe_plan.cache_slots_per_layer;
                let mtp_k = explicit_mtp.unwrap_or(if host_moe_layers > 0 && !pure_dflash2 {
                    0
                } else {
                    profile_mtp_default
                });
                let mtp_weights_loaded = (mtp_k > 0 && !pure_dflash2) || (has_drafter && drafter_has_t1);
                let mtp_gb = if mtp_weights_loaded { mtp_gb_unit } else { 0.0 };
                let est_model_vram_gb = base_non_moe_gb
                    + mtp_gb
                    + (gpu_moe_layers as f64) * moe_layer_gb
                    + moe_plan.est_cache_vram_gb;
                let est_host_moe_ram_gb = moe_plan.est_host_ram_gb;
                if host_moe_layers > 0 {
                    if cache_slots > 0 {
                        notes.push(format!(
                            "Per-Expert LRU VRAM cache: {}/{} experts/layer across {} offloaded layers ({:.1} GiB cache VRAM, {:.1} GiB Host RAM backing)",
                            cache_slots, experts_per_rank, host_moe_layers, moe_plan.est_cache_vram_gb, est_host_moe_ram_gb
                        ));
                    } else {
                        notes.push(format!(
                            "Auto Pinned Host-RAM MoE offload: {}/{} layers on GPU, {} layers ({:.1} GiB) in Host RAM",
                            gpu_moe_layers, NUM_LAYERS, host_moe_layers, est_host_moe_ram_gb
                        ));
                    }
                    if pure_dflash2 {
                        notes.push(format!(
                            "Pure DFlash2 offload active: skipped unused MTP weights (-{:.2} GiB VRAM), adaptive draft B=4..8 enabled",
                            mtp_gb_unit
                        ));
                    }
                    if est_host_moe_ram_gb + 4.0 > probe.host_ram_avail_gb as f64 {
                        notes.push(format!(
                            "WARNING: Host RAM avail ({} GiB) may be tight for {:.1} GiB MoE offload",
                            probe.host_ram_avail_gb, est_host_moe_ram_gb
                        ));
                    }
                } else if pure_dflash2 {
                    notes.push(format!(
                        "Pure DFlash2 mode: skipped unused MTP weights (-{:.2} GiB VRAM)",
                        mtp_gb_unit
                    ));
                }
                (
                    NUM_LAYERS,
                    gpu_moe_layers,
                    host_moe_layers,
                    cache_slots,
                    moe_plan.est_cache_vram_gb,
                    moe_layer_gb * 1024.0,
                    est_model_vram_gb,
                    est_host_moe_ram_gb,
                    kv_pool_gb,
                    mtp_k,
                    mtp_weights_loaded,
                )
            }
            (ModelFamily::Qwen4_35B, 4) => {
                let kv_cap = match profile {
                    Profile::LowVram => 4.0,
                    Profile::Speed => 8.0,
                    _ => 7.5,
                };
                let kv_pool_gb = match cfg.kv_pool_gb {
                    Some(AutoOrF64::Fixed(v)) => v.max(0.1),
                    _ => compute_auto_kv_pool_gb(min_vram_gb, 8.5, kv_cap),
                };
                let mtp_k = match cfg.mtp_k {
                    Some(AutoOrUsize::Fixed(k)) => k,
                    _ => match profile {
                        Profile::LowVram => 0,
                        _ => 4,
                    },
                };
                (40, 40, 0, 0, 0.0, 99.0, 8.5, 0.0, kv_pool_gb, mtp_k, mtp_k > 0)
            }
            (ModelFamily::Qwen38FlashNext125B, _) => {
                let kv_cap = match profile {
                    Profile::LowVram => 3.0,
                    Profile::Speed => 8.0,
                    _ => 7.5,
                };
                let kv_pool_gb = match cfg.kv_pool_gb {
                    Some(AutoOrF64::Fixed(v)) => v.max(0.1),
                    _ => compute_auto_kv_pool_gb(min_vram_gb, 23.0, kv_cap),
                };
                let mtp_k = match cfg.mtp_k {
                    Some(AutoOrUsize::Fixed(k)) => k,
                    _ => match profile {
                        Profile::LowVram => 0,
                        _ => 3,
                    },
                };
                if min_vram_gb < 24.5 {
                    notes.push(format!(
                        "WARNING: 125B TP4 needs ~23 GiB/rank weights; detected {:.1} GiB VRAM",
                        min_vram_gb
                    ));
                }
                (48, 48, 0, 0, 0.0, 380.0, 23.0, 0.0, kv_pool_gb, mtp_k, mtp_k > 0)
            }
            (ModelFamily::Mistral5_95B, _) => {
                let low_vram_p100 = min_vram_gb <= 18.0;
                let est_w = if low_vram_p100 { 13.4 } else { 14.9 };
                let mtp_k = match cfg.mtp_k {
                    Some(AutoOrUsize::Fixed(k)) => k,
                    _ => 3,
                };
                if low_vram_p100 {
                    notes.push("16GB GPU detected: auto-enabling LUCY_NEMOCHONK_HOST_EMB=1 (4K->28 slots, 8K->15 slots, 16K->7 slots)".into());
                } else {
                    notes.push("32GB+ GPU detected: 16K up to 64 slots or 128K up to 13 slots with native 30L Pixtral vision".into());
                }
                (28, 28, 0, 0, 0.0, 420.0, est_w, if low_vram_p100 { 1.5 } else { 0.0 }, 0.0, mtp_k, mtp_k > 0)
            }
            (ModelFamily::MuseGlimmer30B, tp) => {
                let single_16g = tp == 1 && min_vram_gb <= 18.0;
                let est_w = match tp {
                    4 => 4.9,
                    2 => 8.4,
                    _ => if single_16g { 13.9 } else { 15.6 },
                };
                let mtp_k = match cfg.mtp_k {
                    Some(AutoOrUsize::Fixed(k)) => k,
                    _ => if drafter_explicit_off { 0 } else { 15 },
                };
                if single_16g {
                    notes.push("1x 16GB GPU detected: auto-enabling HostFq4Embed + Stream 50L Vision (0 MiB extra VRAM, 16K 1 slot)".into());
                } else if cc_major < 7 && tp > 1 {
                    notes.push("Pascal sm_60 multi-GPU: set --drafter off (LUCY_MUSE_DFLASH=0) for highest non-speculative C=1 & batched throughput".into());
                } else {
                    notes.push("Muse-Glimmer-1.5-30B: native 50L ViT (auto Vram/Stream) + DFlash-2 lossless T>0".into());
                }
                (0, 0, 0, 0, 0.0, 0.0, est_w, if single_16g { 1.6 } else { 0.0 }, 0.0, mtp_k, mtp_k > 0)
            }
            _ => unreachable!(),
        };

    // Host RAM prefix cache sizing (leaving room for MoE Host-RAM offload)
    let ram_prefix_gb = match cfg.ram_prefix_gb {
        Some(AutoOrU64::Fixed(gb)) => gb,
        _ => {
            if profile == Profile::LowVram {
                4u64.min(probe.host_ram_avail_gb / 4)
            } else {
                let avail_after_moe = probe
                    .host_ram_avail_gb
                    .saturating_sub(est_host_moe_ram_gb.ceil() as u64);
                if avail_after_moe < 16 {
                    0
                } else {
                    (avail_after_moe / 4).clamp(4, 128)
                }
            }
        }
    };

    let batch_dflash2 = cfg.batch_dflash2.unwrap_or(has_drafter && profile != Profile::LowVram);
    let no_graph = cfg.no_graph.unwrap_or(false);

    let default_bind = match (model_family, tp_size) {
        (ModelFamily::Qwen38FlashNext125B, _) => "0.0.0.0:18089",
        (ModelFamily::Qwen4_35B, 4) => "0.0.0.0:18090",
        (ModelFamily::Mistral5_95B, _) => "0.0.0.0:18095",
        (ModelFamily::MuseGlimmer30B, _) => "0.0.0.0:18097",
        _ => "0.0.0.0:18092",
    };
    let bind = cfg.bind.unwrap_or_else(|| default_bind.to_string());

    let explicit_max_slots = cfg.max_slots.is_some();
    let default_slots = match (model_family, profile, tp_size, host_moe_layers > 0) {
        (ModelFamily::Mistral5_95B, _, _, _) => if min_vram_gb <= 18.0 { 15 } else { 64 },
        (ModelFamily::MuseGlimmer30B, _, 1, _) if min_vram_gb <= 18.0 => 1,
        (ModelFamily::MuseGlimmer30B, _, _, _) => 64,
        (_, Profile::LowVram, _, _) => 4,
        (_, _, _, true) => 4,
        (_, Profile::Pcie, _, _) => 16,
        (_, _, 1, false) => 16,
        (_, _, 2, false) => 32,
        (_, _, 4, false) => 64,
        _ => 16,
    };
    let max_slots = cfg.max_slots.unwrap_or(default_slots);

    let default_seq = match (model_family, profile, tp_size, host_moe_layers > 0) {
        (ModelFamily::Mistral5_95B, _, _, _) => if min_vram_gb <= 18.0 { 8192 } else { 16384 },
        (ModelFamily::MuseGlimmer30B, _, _, _) => 16384,
        (_, Profile::LowVram, _, _) => 16384,
        (_, _, _, true) => 16384,
        (_, _, 1, false) => 65536,
        (_, _, 2, false) => 131072,
        _ => 32768,
    };
    let max_seq = cfg.max_seq.unwrap_or(default_seq);
    let vision_mode = cfg.vision_mode.unwrap_or_else(|| "auto".to_string());

    let model_name = cfg
        .model_name
        .unwrap_or_else(|| model_family.default_model_name(tp_size).to_string());

    Ok(ResolvedPlan {
        model_dir,
        model_family,
        model_name,
        profile,
        source_label,
        devices,
        tp_size,
        cc_major,
        cc_minor,
        gpu_name,
        vram_gb: min_vram_gb,
        host_ram_total_gb: probe.host_ram_total_gb,
        host_ram_avail_gb: probe.host_ram_avail_gb,
        interconnect,
        force_ddio,
        quant,
        total_moe_layers,
        gpu_moe_layers,
        host_moe_layers,
        moe_cache_mode,
        expert_cache_slots_per_layer,
        est_expert_cache_vram_gb,
        moe_layer_mib,
        est_model_vram_gb,
        est_host_moe_ram_gb,
        kv_pool_gb,
        ram_prefix_gb,
        prefix_disk_dir: cfg.prefix_disk_dir,
        drafter_dir,
        drafter_explicit_off,
        mtp_k,
        mtp_weights_loaded,
        batch_dflash2,
        no_graph,
        bind,
        max_slots,
        explicit_max_slots,
        max_seq,
        vision_mode,
        advanced_env: cfg.advanced_env,
        simulated: probe.simulated,
        notes,
    })
}

impl ResolvedPlan {
    /// Applies resolved settings to the process environment before launching worker threads.
    pub fn apply_to_env(&self) {
        set_launch_meta(self.profile.as_str(), &self.source_label);
        for (k, v) in &self.advanced_env {
            std::env::set_var(k, v);
        }
        if self.tp_size > 1 {
            if self.force_ddio {
                std::env::set_var("LUCY_FORCE_DDIO", "1");
            } else {
                std::env::remove_var("LUCY_FORCE_DDIO");
            }
        }
        if self.model_family == ModelFamily::Qwen4_35B && self.tp_size <= 2 {
            std::env::set_var("LUCY_GPU_MOE_LAYERS", self.gpu_moe_layers.to_string());
            std::env::set_var("LUCY_MOE_EXPERT_CACHE", self.moe_cache_mode.as_str());
            if self.expert_cache_slots_per_layer > 0 {
                std::env::set_var("LUCY_MOE_CACHE_SLOTS", self.expert_cache_slots_per_layer.to_string());
            } else {
                std::env::remove_var("LUCY_MOE_CACHE_SLOTS");
            }
        }
        std::env::set_var("LUCY_KV_POOL_GB", format!("{:.1}", self.kv_pool_gb));
        std::env::set_var("LUCY_RAM_PREFIX_GB", self.ram_prefix_gb.to_string());
        if let Some(ref d) = self.prefix_disk_dir {
            std::env::set_var("LUCY_PREFIX_DISK_DIR", d);
        }
        std::env::set_var("LUCY_SERVE_MTP_K", self.mtp_k.to_string());
        match &self.quant {
            QuantSelection::LucyVq(p) => {
                std::env::set_var("LUCY_VQ_FILE", p);
            }
            QuantSelection::FitqGguf(p) => {
                std::env::set_var("LUCY_FITQ_GGUF_DIR", p);
            }
            QuantSelection::Auto | QuantSelection::Awq => {}
        }
        if let Some(ref dd) = self.drafter_dir {
            std::env::set_var("LUCY_DFLASH2_DIR", dd);
            std::env::set_var("LUCY_BATCH_DFLASH2", if self.batch_dflash2 { "1" } else { "0" });
        } else if self.drafter_explicit_off {
            std::env::remove_var("LUCY_DFLASH2_DIR");
            std::env::remove_var("LUCY_DMTP_DIR");
            std::env::set_var("LUCY_BATCH_DFLASH2", "0");
        }
        if self.no_graph {
            std::env::set_var("LUCY_SERVE_NO_GRAPH", "1");
        }
        match self.model_family {
            ModelFamily::Mistral5_95B => {
                if self.vram_gb <= 18.0 && std::env::var_os("LUCY_NEMOCHONK_HOST_EMB").is_none() {
                    std::env::set_var("LUCY_NEMOCHONK_HOST_EMB", "1");
                }
                if std::env::var_os("LUCY_NEMOCHONK_VISION_MODE").is_none() || self.vision_mode != "auto" {
                    std::env::set_var("LUCY_NEMOCHONK_VISION_MODE", &self.vision_mode);
                }
                if std::env::var_os("LUCY_NEMOCHONK_PREFIX_CACHE_GB").is_none() {
                    std::env::set_var("LUCY_NEMOCHONK_PREFIX_CACHE_GB", self.ram_prefix_gb.to_string());
                }
                if self.no_graph {
                    std::env::set_var("LUCY_NEMOCHONK_GRAPH", "0");
                }
                if self.mtp_k == 0 {
                    std::env::set_var("LUCY_NEMOCHONK_MTP", "0");
                }
                if self.explicit_max_slots {
                    std::env::set_var("LUCY_NEMOCHONK_MAX_SLOTS", self.max_slots.to_string());
                }
            }
            ModelFamily::MuseGlimmer30B => {
                if self.tp_size == 1 && self.vram_gb <= 18.0 && std::env::var_os("LUCY_MUSE_HOST_EMB").is_none() {
                    std::env::set_var("LUCY_MUSE_HOST_EMB", "1");
                }
                if std::env::var_os("LUCY_MUSE_VISION_MODE").is_none() || self.vision_mode != "auto" {
                    std::env::set_var("LUCY_MUSE_VISION_MODE", &self.vision_mode);
                }
                if self.no_graph {
                    std::env::set_var("LUCY_MUSE_GRAPH", "0");
                }
                if self.drafter_explicit_off {
                    std::env::set_var("LUCY_MUSE_DFLASH", "0");
                }
                if self.explicit_max_slots {
                    std::env::set_var("LUCY_MUSE_MAX_SLOTS", self.max_slots.to_string());
                }
            }
            _ => {}
        }
        // Publish pre-launch snapshot immediately (overwritten with live device metrics once loaded)
        let snap = RuntimeHealthSnapshot {
            model_family: self.model_family.as_str(),
            tp_size: self.tp_size,
            devices: &self.devices,
            cc_major: self.cc_major,
            cc_minor: self.cc_minor,
            vram_gb: self.vram_gb,
            interconnect: self.interconnect,
            quant: self.quant.tag(),
            gpu_moe_layers: self.gpu_moe_layers,
            host_moe_layers: self.host_moe_layers,
            expert_cache_slots_per_layer: self.expert_cache_slots_per_layer,
            kv_pool_gb: self.kv_pool_gb,
            ram_prefix_gb: self.ram_prefix_gb,
            drafter: if self.drafter_dir.is_some() { "dflash2" } else { "off" },
            mtp_k: self.mtp_k,
            mtp_weights_loaded: self.mtp_weights_loaded,
            max_slots: self.max_slots,
            max_seq: self.max_seq,
        };
        publish_runtime_health_config(&snap);
    }

    pub fn format_summary(&self) -> String {
        let devs_str: String = self
            .devices
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let sim_tag = if self.simulated { " [SIMULATED]" } else { "" };
        let mut s = String::new();
        s.push_str(&format!("=== Lucy Engine Execution Plan{} ===\n", sim_tag));
        s.push_str(&format!(
            "  Model        : {} ({}) | name={}\n",
            self.model_dir,
            self.model_family.as_str(),
            self.model_name
        ));
        s.push_str(&format!(
            "  Profile      : {} (source={})\n",
            self.profile.as_str(),
            self.source_label
        ));
        s.push_str(&format!(
            "  Hardware     : TP{} on GPU [{}] | {} (cc {}.{}, {:.1} GiB/GPU) | Host RAM={} GiB ({} GiB avail)\n",
            self.tp_size,
            devs_str,
            self.gpu_name,
            self.cc_major,
            self.cc_minor,
            self.vram_gb,
            self.host_ram_total_gb,
            self.host_ram_avail_gb
        ));
        s.push_str(&format!(
            "  Interconnect : {}\n",
            self.interconnect
        ));
        s.push_str(&format!(
            "  Quant        : {}\n",
            match &self.quant {
                QuantSelection::Auto | QuantSelection::Awq => "awq".to_string(),
                QuantSelection::LucyVq(p) => format!("lucy_vq ({})", p),
                QuantSelection::FitqGguf(p) => format!("fitq_gguf ({})", p),
            }
        ));
        s.push_str(&format!(
            "  Memory Split : MoE GPU={}/{} HostRAM={} | ExpertLRU={}/L ({:.1} GiB) | {:.0} MiB/L, est VRAM={:.1} GiB + KV={:.1} GiB, HostMoE={:.1} GiB\n",
            self.gpu_moe_layers,
            self.total_moe_layers,
            self.host_moe_layers,
            self.expert_cache_slots_per_layer,
            self.est_expert_cache_vram_gb,
            self.moe_layer_mib,
            self.est_model_vram_gb,
            self.kv_pool_gb,
            self.est_host_moe_ram_gb
        ));
        s.push_str(&format!(
            "  Prefix Cache : RAM={} GiB | Disk={}\n",
            self.ram_prefix_gb,
            self.prefix_disk_dir.as_deref().unwrap_or("off")
        ));
        s.push_str(&format!(
            "  Speculation  : MTP_K={} | Drafter={} | BatchDFlash2={} | CudaGraph={}\n",
            self.mtp_k,
            self.drafter_dir.as_deref().unwrap_or("off"),
            if self.batch_dflash2 { "on" } else { "off" },
            if self.no_graph { "off" } else { "on" }
        ));
        s.push_str(&format!(
            "  Endpoint     : http://{} (Web UI: /ui) | max_slots={} | max_seq={} | vision={}\n",
            self.bind, self.max_slots, self.max_seq, self.vision_mode
        ));
        if !self.advanced_env.is_empty() {
            s.push_str("  Advanced Env :\n");
            for (k, v) in &self.advanced_env {
                s.push_str(&format!("    {} = {}\n", k, v));
            }
        }
        for n in &self.notes {
            s.push_str(&format!("  Note         : {}\n", n));
        }
        s
    }

    pub fn emit_toml(&self) -> String {
        let devs_arr: String = self
            .devices
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let ic_toml = match self.interconnect {
            "nvlink" => "nvlink",
            "pcie_ddio" => "ddio",
            _ => "auto",
        };
        let mut out = String::new();
        out.push_str("# Generated by `lucy-engine serve --emit-config`\n");
        out.push_str("# Launch with: lucy-engine serve --config <this-file.toml>\n\n");
        out.push_str("[serve]\n");
        out.push_str(&format!("model = \"{}\"\n", escape_toml_str(&self.model_dir)));
        out.push_str(&format!("model_family = \"{}\"\n", self.model_family.short_name()));
        out.push_str(&format!("model_name = \"{}\"\n", escape_toml_str(&self.model_name)));
        out.push_str(&format!("profile = \"{}\"\n", self.profile.as_str()));
        out.push_str(&format!("gpus = [{}]\n", devs_arr));
        out.push_str(&format!("bind = \"{}\"\n", escape_toml_str(&self.bind)));
        out.push_str(&format!("max_slots = {}\n", self.max_slots));
        out.push_str(&format!("max_seq = {}\n", self.max_seq));
        out.push_str(&format!("interconnect = \"{}\"\n", ic_toml));
        out.push_str(&format!("no_graph = {}\n", self.no_graph));
        out.push_str(&format!("vision = \"{}\"\n", escape_toml_str(&self.vision_mode)));
        out.push_str("\n[memory]\n");
        out.push_str(&format!("gpu_moe_layers = {}\n", self.gpu_moe_layers));
        out.push_str(&format!("moe_cache = \"{}\"\n", self.moe_cache_mode.as_str()));
        if self.expert_cache_slots_per_layer > 0 {
            out.push_str(&format!("moe_cache_slots = {}\n", self.expert_cache_slots_per_layer));
        }
        out.push_str(&format!("kv_pool_gb = {:.1}\n", self.kv_pool_gb));
        out.push_str(&format!("ram_prefix_gb = {}\n", self.ram_prefix_gb));
        if let Some(ref d) = self.prefix_disk_dir {
            out.push_str(&format!("prefix_disk_dir = \"{}\"\n", escape_toml_str(d)));
        }
        out.push_str("\n[speculation]\n");
        out.push_str(&format!(
            "drafter = \"{}\"\n",
            escape_toml_str(self.drafter_dir.as_deref().unwrap_or("off"))
        ));
        out.push_str(&format!("mtp_k = {}\n", self.mtp_k));
        out.push_str(&format!("batch_dflash2 = {}\n", self.batch_dflash2));
        match &self.quant {
            QuantSelection::LucyVq(p) => {
                out.push_str("\n[quant]\n");
                out.push_str(&format!("lvq_file = \"{}\"\n", escape_toml_str(p)));
            }
            QuantSelection::FitqGguf(p) => {
                out.push_str("\n[quant]\n");
                out.push_str(&format!("fitq_dir = \"{}\"\n", escape_toml_str(p)));
            }
            QuantSelection::Auto | QuantSelection::Awq => {}
        }
        if !self.advanced_env.is_empty() {
            out.push_str("\n[advanced]\n");
            for (k, v) in &self.advanced_env {
                out.push_str(&format!("{} = \"{}\"\n", k, escape_toml_str(v)));
            }
        }
        out
    }
}

fn escape_toml_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Peeks safetensors header(s) in `dir` to detect whether a drafter requires MTP t1 conditioning.
/// Returns `false` for pure DFlash2 checkpoints (or non-existent simulated paths).
fn detect_drafter_has_t1(dir: &str) -> bool {
    let p = Path::new(dir);
    let Ok(rd) = std::fs::read_dir(p) else {
        return false;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            continue;
        }
        let Ok(mut f) = std::fs::File::open(&path) else {
            continue;
        };
        use std::io::Read;
        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let hlen = u64::from_le_bytes(len_buf) as usize;
        if hlen == 0 || hlen > 16 * 1024 * 1024 {
            continue;
        }
        let mut hbuf = vec![0u8; hlen];
        if f.read_exact(&mut hbuf).is_err() {
            continue;
        }
        if let Ok(hs) = std::str::from_utf8(&hbuf) {
            if hs.contains("mtp_prefix_conditioner.linear_fc.weight") {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Unit tests (100% CPU-only, no CUDA / no process env mutation)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// `lucy-engine doctor`: one-shot hardware, runtime & model readiness check
// ---------------------------------------------------------------------------

fn arch_label_for_cc(major: i32, minor: i32) -> &'static str {
    match (major, minor) {
        (6, 0) => "Pascal (Tesla P100 — native sm_60 __hfma2)",
        (6, 1) => "Pascal (Tesla P40 / GTX 10-series — sm_61 dp4a)",
        (7, 0) => "Volta (Tesla V100 — native sm_70 WMMA)",
        (7, 5) => "Turing (sm_75)",
        (8, 0) => "Ampere (A100 — sm_80)",
        (8, 6) => "Ampere (RTX 30 / A10 — sm_86)",
        (8, 9) => "Ada Lovelace (RTX 40 / L40 — sm_89)",
        (9, 0) => "Hopper (H100 — sm_90)",
        (10, _) | (12, 0) => "Blackwell (sm_120)",
        (12, 1) => "Blackwell GB10 / DGX Spark (sm_121)",
        _ => "CUDA GPU",
    }
}

fn query_nvidia_driver_version() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=driver_version", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn find_cuda_kernel_lib() -> Option<String> {
    let lib_name = if cfg!(windows) { "v100_sm70.dll" } else { "libv100_sm70.so" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join(lib_name);
            if cand.is_file() {
                return Some(cand.display().to_string());
            }
            let rel = dir.join("../../../cuda/build").join(lib_name);
            if rel.is_file() {
                return Some(rel.display().to_string());
            }
        }
    }
    for p in [
        format!("./{}", lib_name),
        format!("./cuda/build/{}", lib_name),
    ] {
        if Path::new(&p).is_file() {
            return Some(p);
        }
    }
    None
}

pub fn format_doctor_report(probe: &HardwareProbe, driver_ver: Option<&str>, kernel_lib: Option<&str>) -> String {
    let mut out = String::new();
    let sim_tag = if probe.simulated { " [SIMULATED]" } else { "" };
    out.push_str(&format!(
        "=== Lucy Engine v{} Doctor{} ===\n",
        env!("CARGO_PKG_VERSION"),
        sim_tag
    ));
    out.push_str(&format!(
        "  [OK] Platform     : {} / {} | CUDA feature={}\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        if cfg!(feature = "cuda") { "enabled" } else { "cpu-only" }
    ));
    out.push_str(&format!(
        "  [OK] Host RAM     : {} GiB total ({} GiB available)\n",
        probe.host_ram_total_gb, probe.host_ram_avail_gb
    ));
    if let Some(dv) = driver_ver {
        out.push_str(&format!("  [OK] NVIDIA Driver: {}\n", dv));
    } else if !probe.simulated {
        out.push_str("  [WARN] NVIDIA Driver: nvidia-smi not found (install NVIDIA driver >= 535)\n");
    }
    if let Some(lib) = kernel_lib {
        out.push_str(&format!("  [OK] Kernel Lib   : {}\n", lib));
    } else if !probe.simulated {
        out.push_str("  [WARN] Kernel Lib   : libv100_sm70.so not next to binary (run `./build.sh auto` or extract a prebuilt release)\n");
    }

    if probe.gpus.is_empty() {
        out.push_str("  [ERR] GPUs        : 0 CUDA GPUs detected (check nvidia-smi / CUDA visibility)\n");
    } else {
        out.push_str(&format!("  [OK] GPUs         : {} detected\n", probe.gpus.len()));
        for g in &probe.gpus {
            out.push_str(&format!(
                "       GPU {} : {} | sm_{}{} ({}) | {:.1} GiB VRAM\n",
                g.index,
                g.name,
                g.cc_major,
                g.cc_minor,
                arch_label_for_cc(g.cc_major, g.cc_minor),
                g.vram_gb
            ));
        }
        let topo = if probe.gpus.len() <= 1 {
            "single_gpu".to_string()
        } else if probe.has_nvlink {
            format!("NVLink P2P ({} pairs)", probe.nvlink_pairs.len())
        } else {
            "PCIe DDIO Zero-Copy (no NVLink required)".to_string()
        };
        out.push_str(&format!("  [OK] Interconnect : {}\n", topo));
    }

    let env_warns = audit_process_env();
    if env_warns.is_empty() {
        out.push_str(&format!(
            "  [OK] Environment  : 0 unknown LUCY_* vars ({} registered)\n",
            KNOWN_LUCY_ENV_VARS.len()
        ));
    } else {
        out.push_str(&format!(
            "  [WARN] Environment: {} unknown LUCY_* var(s) (run `--check-env` for details)\n",
            env_warns.len()
        ));
    }

    if !probe.gpus.is_empty() {
        let n = probe.gpus.len();
        let min_vram = probe.gpus.iter().map(|g| g.vram_gb).fold(f64::INFINITY, f64::min);
        let cc_maj = probe.gpus[0].cc_major;
        let cc_min = probe.gpus[0].cc_minor;
        let build_hint = match (cc_maj, cc_min, probe.has_nvlink) {
            (6, 0, _) => "./build.sh p100",
            (6, 1, _) => "./build.sh pascal",
            (7, 0, true) => "./build.sh v100-nvlink",
            (7, 0, false) => "./build.sh v100-pcie",
            (12, 1, _) => "./build.sh sm121",
            (12, 0, _) => "./build.sh sm120",
            _ => "./build.sh auto",
        };
        out.push_str("\nRecommended Build & Models for This Machine:\n");
        out.push_str(&format!("  Build profile     : {}\n", build_hint));
        if n >= 4 && min_vram >= 28.0 {
            out.push_str("  1) Mistral 5 95B (30L Vision, 16K 64 slots / 128K 13 slots):\n");
            out.push_str("     ./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 16384\n");
            out.push_str("  2) Muse-Glimmer 30B (50L Vision, 16K 64 slots / 128K 27 slots):\n");
            out.push_str("     ./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0,1,2,3 --port 18097 --max-context 16384\n");
            out.push_str("  3) Qwen3.8-Flash-Next 125B / Qwen4-35B-A3B:\n");
            out.push_str("     ./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0,1 --port 18090\n");
        } else if n >= 4 && min_vram >= 15.0 {
            out.push_str("  1) Mistral 5 95B (auto HOST_EMB=1, 4K 28 slots / 8K 15 slots / 16K 7 slots, 30L Vision):\n");
            out.push_str("     ./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 8192\n");
            out.push_str("  2) Muse-Glimmer 30B (16K 64 slots TP4 or 40 slots TP2, 50L Vision):\n");
            out.push_str("     ./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0,1,2,3 --port 18097 --max-context 16384\n");
        } else if n >= 2 && min_vram >= 15.0 {
            out.push_str("  1) Muse-Glimmer 30B TP2 (16K 40+ slots, 50L Vision):\n");
            out.push_str("     ./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0,1 --port 18097 --max-context 16384\n");
            out.push_str("  2) Qwen4-35B-A3B TP2:\n");
            out.push_str("     ./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0,1 --port 18090\n");
        } else if min_vram >= 15.0 {
            out.push_str("  1) Muse-Glimmer 30B 1x16GB Full VRAM (auto HostEmb + Stream 50L Vision, 16K 1 slot):\n");
            out.push_str("     ./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0 --port 18097 --max-context 16384\n");
            out.push_str("  2) Qwen4-35B-A3B TP1 (auto LRU / Host-RAM MoE offload):\n");
            out.push_str("     ./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0 --port 18092\n");
        } else {
            out.push_str("  1) Qwen4-35B-A3B TP1 (auto Per-Expert LRU + CPU SIMD MoE offload):\n");
            out.push_str("     ./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0 --port 18092\n");
        }
        out.push_str("  Web UI & APIs     : http://127.0.0.1:<port>/ui (OpenAI /v1/chat/completions, Anthropic /v1/messages, Ollama /api/*)\n");
        out.push_str("  Community Bench   : python3 benchmarks/lucy_bench.py --base-url http://127.0.0.1:<port> --model <name> --tracks c1\n");
    }
    out
}

pub fn run_doctor_report(sim_spec: Option<&str>) -> Result<String, String> {
    let probe = match sim_spec {
        Some(s) => HardwareProbe::from_sim_spec(s)?,
        None => HardwareProbe::detect_cpu_only(),
    };
    let dv = if probe.simulated { Some("simulated".to_string()) } else { query_nvidia_driver_version() };
    let lib = if probe.simulated { Some("simulated".to_string()) } else { find_cuda_kernel_lib() };
    Ok(format_doctor_report(&probe, dv.as_deref(), lib.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_env_typo_detection_and_suggestion() {
        let warns = audit_env_pairs([
            ("LUCY_KV_POOL_GB", "7.5"),
            ("LUCY_DF_SURV_TRESH", "0.25"),
            ("LUCY_FORCE_DDIO", "1"),
            ("LUCY_GPU_MOE_LAYER", "24"),
            ("UNRELATED_PATH", "/usr/bin"),
        ]);
        assert_eq!(warns.len(), 2);
        assert_eq!(warns[0].name, "LUCY_DF_SURV_TRESH");
        assert_eq!(warns[0].suggestion, Some("LUCY_DF_SURV_THRESH"));
        assert_eq!(warns[1].name, "LUCY_GPU_MOE_LAYER");
        assert_eq!(warns[1].suggestion, Some("LUCY_GPU_MOE_LAYERS"));
    }

    #[test]
    fn test_sim_p100_16gb_tp1_auto_offload() {
        let probe = HardwareProbe::from_sim_spec("1x16:6.0:pcie:128").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(plan.tp_size, 1);
        assert_eq!(plan.devices, vec![0]);
        assert_eq!(plan.interconnect, "single_gpu");
        // Default low-VRAM mode distributes available MoE VRAM across all 40 layers as per-expert LRU cache
        assert_eq!(plan.gpu_moe_layers, 0);
        assert_eq!(plan.host_moe_layers, 40);
        assert!(plan.expert_cache_slots_per_layer >= 145 && plan.expert_cache_slots_per_layer <= 165);
        assert_eq!(plan.mtp_k, 0);
        assert!(!plan.mtp_weights_loaded);
        assert!((plan.kv_pool_gb - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_sim_p100_16gb_tp1_legacy_whole_layer_offload() {
        let probe = HardwareProbe::from_sim_spec("1x16:6.0:pcie:128").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            moe_cache: Some(crate::moe_cache::MoeCacheMode::Off),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(plan.gpu_moe_layers, 24);
        assert_eq!(plan.host_moe_layers, 16);
        assert_eq!(plan.expert_cache_slots_per_layer, 0);
        assert_eq!(plan.mtp_k, 0);
    }

    #[test]
    fn test_sim_16gb_and_12gb_pure_dflash2_skips_mtp_weights() {
        let probe16 = HardwareProbe::from_sim_spec("1x16:8.9:pcie:64").unwrap();
        let cli16 = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            drafter: Some(DrafterChoice::Dir("/models/qwen4-35b-dflash2".into())),
            ..Default::default()
        };
        let p16 = resolve_plan(&cli16, None, &ServeLayer::default(), &probe16).unwrap();
        assert_eq!(p16.gpu_moe_layers, 0);
        assert_eq!(p16.host_moe_layers, 40);
        assert!(!p16.mtp_weights_loaded);
        assert!(p16.drafter_dir.is_some());
        assert!(p16.expert_cache_slots_per_layer >= 130 && p16.expert_cache_slots_per_layer <= 145);

        let probe12 = HardwareProbe::from_sim_spec("1x12:8.6:pcie:64").unwrap();
        let p12 = resolve_plan(&cli16, None, &ServeLayer::default(), &probe12).unwrap();
        assert_eq!(p12.host_moe_layers, 40);
        assert!(!p12.mtp_weights_loaded);
        assert!(p12.expert_cache_slots_per_layer >= 75 && p12.expert_cache_slots_per_layer <= 90);
    }

    #[test]
    fn test_sim_v100_32gb_tp1_full_gpu() {
        let probe = HardwareProbe::from_sim_spec("1x32:7.0:nvlink:256").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(plan.tp_size, 1);
        assert_eq!(plan.gpu_moe_layers, 40);
        assert_eq!(plan.host_moe_layers, 0);
        assert_eq!(plan.mtp_k, 3);
        assert!((plan.kv_pool_gb - 7.5).abs() < 1e-6);
    }

    #[test]
    fn test_sim_v100_tp2_nvlink_vs_pcie_profile() {
        let probe = HardwareProbe::from_sim_spec("2x32:7.0:nvlink:256").unwrap();
        let cli_auto = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            ..Default::default()
        };
        let p_auto = resolve_plan(&cli_auto, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(p_auto.tp_size, 2);
        assert_eq!(p_auto.interconnect, "nvlink");
        assert!(!p_auto.force_ddio);
        assert_eq!(p_auto.gpu_moe_layers, 40);

        let cli_pcie = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            profile: Some(Profile::Pcie),
            ..Default::default()
        };
        let p_pcie = resolve_plan(&cli_pcie, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(p_pcie.interconnect, "pcie_ddio");
        assert!(p_pcie.force_ddio);
    }

    #[test]
    fn test_sim_125b_tp4_pcie_and_rejects_tp2() {
        let probe4 = HardwareProbe::from_sim_spec("4x32:7.0:pcie:256").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/qwen3.8-flash-next-125b".into()),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, None, &ServeLayer::default(), &probe4).unwrap();
        assert_eq!(plan.model_family, ModelFamily::Qwen38FlashNext125B);
        assert_eq!(plan.tp_size, 4);
        assert_eq!(plan.interconnect, "pcie_ddio");
        assert!(plan.force_ddio);
        assert!((plan.kv_pool_gb - 7.0).abs() < 1e-6);

        let probe2 = HardwareProbe::from_sim_spec("2x32:7.0:nvlink").unwrap();
        assert!(resolve_plan(&cli, None, &ServeLayer::default(), &probe2).is_err());
    }

    #[test]
    fn test_precedence_cli_gt_toml_gt_env_gt_auto() {
        let probe = HardwareProbe::from_sim_spec("2x32:7.0:nvlink:256").unwrap();
        let env = ServeLayer::from_env_pairs([
            ("LUCY_KV_POOL_GB", "3.0"),
            ("LUCY_SERVE_MTP_K", "1"),
            ("LUCY_RAM_PREFIX_GB", "10"),
        ])
        .unwrap();
        let toml = ServeLayer::from_toml_str(
            r#"
[serve]
model = "/models/qwen4-35b-a3b-awq"
bind = "127.0.0.1:19000"

[memory]
kv_pool_gb = 4.5

[speculation]
mtp_k = 2
"#,
        )
        .unwrap();
        let cli = ServeLayer {
            kv_pool_gb: Some(AutoOrF64::Fixed(6.0)),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, Some(&toml), &env, &probe).unwrap();
        // CLI wins over TOML & Env
        assert!((plan.kv_pool_gb - 6.0).abs() < 1e-6);
        // TOML wins over Env
        assert_eq!(plan.mtp_k, 2);
        assert_eq!(plan.bind, "127.0.0.1:19000");
        // Env wins over Auto
        assert_eq!(plan.ram_prefix_gb, 10);
    }

    #[test]
    fn test_toml_emit_and_roundtrip() {
        let probe = HardwareProbe::from_sim_spec("1x16:6.0:pcie:64").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/qwen4-35b-a3b-awq".into()),
            profile: Some(Profile::LowVram),
            ..Default::default()
        };
        let p1 = resolve_plan(&cli, None, &ServeLayer::default(), &probe).unwrap();
        let emitted = p1.emit_toml();
        let parsed = ServeLayer::from_toml_str(&emitted).unwrap();
        let p2 = resolve_plan(&ServeLayer::default(), Some(&parsed), &ServeLayer::default(), &probe).unwrap();
        assert_eq!(p1.model_dir, p2.model_dir);
        assert_eq!(p1.devices, p2.devices);
        assert_eq!(p1.gpu_moe_layers, p2.gpu_moe_layers);
        assert_eq!(p1.host_moe_layers, p2.host_moe_layers);
        assert_eq!(p1.expert_cache_slots_per_layer, p2.expert_cache_slots_per_layer);
        assert!((p1.kv_pool_gb - p2.kv_pool_gb).abs() < 1e-6);
        assert_eq!(p1.ram_prefix_gb, p2.ram_prefix_gb);
        assert_eq!(p1.mtp_k, p2.mtp_k);
        assert_eq!(p1.bind, p2.bind);
    }

    #[test]
    fn test_toml_rejects_unknown_key_with_hint() {
        let bad = "[memory]\nkv_pol_gb = 4.0\n";
        let err = ServeLayer::from_toml_str(bad).unwrap_err();
        assert!(err.contains("kv_pool_gb"), "err was: {}", err);

        let bad_adv = "[advanced]\nLUCY_DF_SURV_TRESH = \"0.2\"\n";
        let err2 = ServeLayer::from_toml_str(bad_adv).unwrap_err();
        assert!(err2.contains("LUCY_DF_SURV_THRESH"), "err was: {}", err2);
    }

    #[test]
    fn test_parse_nvidia_smi_topo_islands() {
        let sample = r#"
	GPU0	GPU1	GPU2	GPU3	GPU4	GPU5
GPU0	 X 	NV4	NV4	NV4	SYS	SYS
GPU1	NV4	 X 	NV4	NV4	SYS	SYS
GPU2	NV4	NV4	 X 	NV4	SYS	SYS
GPU3	NV4	NV4	NV4	 X 	SYS	SYS
GPU4	SYS	SYS	SYS	SYS	 X 	NV4
GPU5	SYS	SYS	SYS	SYS	NV4	 X 
"#;
        let (has_nv, pairs) = parse_nvidia_smi_topo_nvlink(sample);
        assert!(has_nv);
        assert!(pairs.contains(&(0, 1)));
        assert!(pairs.contains(&(4, 5)));
        assert!(!pairs.contains(&(0, 4)));
    }

    #[test]
    fn test_health_json_format() {
        set_launch_meta("auto", "cli");
        let snap = RuntimeHealthSnapshot {
            model_family: "qwen4-35b-a3b",
            tp_size: 2,
            devices: &[6, 7],
            cc_major: 7,
            cc_minor: 0,
            vram_gb: 32.0,
            interconnect: "nvlink",
            quant: "awq",
            gpu_moe_layers: 40,
            host_moe_layers: 0,
            expert_cache_slots_per_layer: 0,
            kv_pool_gb: 7.5,
            ram_prefix_gb: 64,
            drafter: "off",
            mtp_k: 3,
            mtp_weights_loaded: true,
            max_slots: 32,
            max_seq: 131072,
        };
        let js = build_runtime_health_json(&snap);
        assert!(js.contains("\"model_family\":\"qwen4-35b-a3b\""));
        assert!(js.contains("\"devices\":[6,7]"));
        assert!(js.contains("\"interconnect\":\"nvlink\""));
        assert!(js.contains("\"gpu_moe_layers\":40"));
        assert!(js.contains("\"expert_cache_slots_per_layer\":0"));
        assert!(js.contains("\"mtp_weights_loaded\":true"));
    }

    #[test]
    fn test_cli_parse_serve_flags() {
        let args: Vec<String> = vec![
            "/models/qwen4-35b-a3b-awq",
            "--profile", "low-vram",
            "--gpus", "0,1",
            "--kv-gb", "3.5",
            "--gpu-moe-layers", "28",
            "--drafter", "off",
            "--plan",
            "--simulate-gpu", "2x16:6.0:pcie",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_serve_cli_args(&args).unwrap();
        assert!(opts.plan_only);
        assert_eq!(opts.layer.profile, Some(Profile::LowVram));
        assert_eq!(opts.layer.gpus, Some(GpuSelection::Explicit(vec![0, 1])));
        assert_eq!(opts.layer.gpu_moe_layers, Some(AutoOrUsize::Fixed(28)));
        assert_eq!(opts.layer.drafter, Some(DrafterChoice::Off));
    }

    #[test]
    fn test_detect_mistral5_and_muse_glimmer_families() {
        assert_eq!(detect_model_family("/models/NemoChonk-Nano-95B-A7B-Preview"), ModelFamily::Mistral5_95B);
        assert_eq!(detect_model_family("/models/Mistral-5-Nano"), ModelFamily::Mistral5_95B);
        assert_eq!(detect_model_family("/models/Muse-Glimmer-1.5-30B-INT4"), ModelFamily::MuseGlimmer30B);
        assert_eq!(ModelFamily::parse("mistral5").unwrap(), ModelFamily::Mistral5_95B);
        assert_eq!(ModelFamily::parse("muse-glimmer").unwrap(), ModelFamily::MuseGlimmer30B);
    }

    #[test]
    fn test_sim_mistral5_v100_and_p100_auto_host_emb() {
        let p_v100 = HardwareProbe::from_sim_spec("4x32:7.0:nvlink:256").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/NemoChonk-Nano-95B-A7B-Preview".into()),
            ..Default::default()
        };
        let plan_v = resolve_plan(&cli, None, &ServeLayer::default(), &p_v100).unwrap();
        assert_eq!(plan_v.model_family, ModelFamily::Mistral5_95B);
        assert_eq!(plan_v.tp_size, 4);
        assert_eq!(plan_v.max_seq, 16384);
        assert_eq!(plan_v.max_slots, 64);
        assert_eq!(plan_v.bind, "0.0.0.0:18095");

        let p_p100 = HardwareProbe::from_sim_spec("4x16:6.0:pcie:128").unwrap();
        let plan_p = resolve_plan(&cli, None, &ServeLayer::default(), &p_p100).unwrap();
        assert_eq!(plan_p.model_family, ModelFamily::Mistral5_95B);
        assert_eq!(plan_p.max_seq, 8192);
        assert_eq!(plan_p.max_slots, 15);
        assert!(plan_p.notes.iter().any(|n| n.contains("HOST_EMB")));
    }

    #[test]
    fn test_sim_muse_glimmer_1x_p100_16gb_auto_plan() {
        let probe = HardwareProbe::from_sim_spec("1x16:6.0:pcie:64").unwrap();
        let cli = ServeLayer {
            model_dir: Some("/models/Muse-Glimmer-1.5-30B-INT4".into()),
            ..Default::default()
        };
        let plan = resolve_plan(&cli, None, &ServeLayer::default(), &probe).unwrap();
        assert_eq!(plan.model_family, ModelFamily::MuseGlimmer30B);
        assert_eq!(plan.tp_size, 1);
        assert_eq!(plan.max_slots, 1);
        assert_eq!(plan.max_seq, 16384);
        assert!(plan.notes.iter().any(|n| n.contains("HostFq4Embed")));
    }

    #[test]
    fn test_serve_cli_port_max_context_and_vision_flags() {
        let args: Vec<String> = [
            "./models/Mistral-5-Nano",
            "--gpus", "0,1,2,3",
            "--port", "18095",
            "--max-context", "131072",
            "--vision", "stream",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let opts = parse_serve_cli_args(&args).unwrap();
        assert_eq!(opts.layer.bind.as_deref(), Some("0.0.0.0:18095"));
        assert_eq!(opts.layer.max_seq, Some(131072));
        assert_eq!(opts.layer.vision_mode.as_deref(), Some("stream"));
    }

    #[test]
    fn test_format_doctor_report_simulated_v100_and_p100() {
        let r_v = run_doctor_report(Some("4x32:7.0:nvlink:256")).unwrap();
        assert!(r_v.contains("sm_70"));
        assert!(r_v.contains("Mistral 5 95B"));
        assert!(r_v.contains("./build.sh v100-nvlink"));
        let r_p = run_doctor_report(Some("1x16:6.0:pcie:64")).unwrap();
        assert!(r_p.contains("sm_60"));
        assert!(r_p.contains("Muse-Glimmer 30B 1x16GB"));
        assert!(r_p.contains("./build.sh p100"));
    }
}
