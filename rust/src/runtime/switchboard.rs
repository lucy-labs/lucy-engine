//! RuntimeSwitchBoard: Unified independently-toggleable feature switches with
//! deterministic precedence (CLI > LUCY_SW_* > legacy LUCY_* aliases > ModelSpec > ArchGuard)
//! and non-silent 4-Gen GPU hardware guards (SM60 / SM70 / SM89 / SM121).
//!
//! Pure Rust stdlib only (zero external crates).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSwitch {
    Off,
    Mtp { depth: usize },
    DFlash2 { block: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpCommSwitch {
    Auto,
    Ll8b,
    P2p1Bar,
    HostSync,
    SingleGpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantSwitch {
    Auto,
    Fp16,
    W8A16,
    Int4Affine,
    Mxfp4,
    Fp8,
    Nvfp4,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSwitchBoard {
    // Layer 2: KV & Memory
    pub paged_kv: bool,
    pub kv_block_size: usize,
    pub cow_prefix: bool,
    pub prefix_ckpt_stride: usize,
    pub l2_pinned_gb: f64,
    // Layer 1: Scheduler
    pub chunked_prefill: bool,
    pub prefill_chunk_tokens: usize,
    pub prefill_decode_interval: usize,
    pub mixed_prefill_decode: bool,
    // Layer 1/4: Speculative
    pub spec_mode: SpecSwitch,
    pub spec_max_batch: usize,
    // Layer 3: Execution / Graph / TP
    pub bucket_graph: bool,
    pub tp_comm: TpCommSwitch,
    // Layer 4: Quant & MoE & Hardware capabilities
    pub quant_family: QuantSwitch,
    pub moe_wmma: bool,
    pub fp8_native: bool,
    pub nvfp4_native: bool,
    pub ldg256: bool,
}

impl Default for RuntimeSwitchBoard {
    fn default() -> Self {
        Self {
            paged_kv: true,
            kv_block_size: 64,
            cow_prefix: true,
            prefix_ckpt_stride: 256,
            l2_pinned_gb: 0.0,
            chunked_prefill: true,
            prefill_chunk_tokens: 128,
            prefill_decode_interval: 2,
            mixed_prefill_decode: true,
            spec_mode: SpecSwitch::Off,
            spec_max_batch: 8,
            bucket_graph: true,
            tp_comm: TpCommSwitch::Auto,
            quant_family: QuantSwitch::Auto,
            moe_wmma: true,
            fp8_native: false,
            nvfp4_native: false,
            ldg256: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareArchGuard {
    /// Compute capability as major*10 + minor (e.g., 60, 70, 86, 89, 120, 121).
    pub sm_arch: u32,
    pub tp_size: usize,
    pub p2p_ok: bool,
    pub is_uma: bool,
}

fn env_bool(name: &str) -> Option<bool> {
    std::env::var(name).ok().and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    })
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|x| x.is_finite() && *x >= 0.0)
}

impl RuntimeSwitchBoard {
    /// Build default SwitchBoard tuned for Mistral 5 95B TP4.
    pub fn mistral5_default() -> Self {
        Self {
            spec_mode: SpecSwitch::Mtp { depth: 3 },
            spec_max_batch: 8,
            prefix_ckpt_stride: 256,
            ..Self::default()
        }
    }

    /// Build default SwitchBoard tuned for Muse-Glimmer-1.5-30B.
    pub fn muse_glimmer_default() -> Self {
        Self {
            spec_mode: SpecSwitch::DFlash2 { block: 16 },
            spec_max_batch: 4,
            prefix_ckpt_stride: 256,
            ..Self::default()
        }
    }

    /// Build default SwitchBoard tuned for standard Dense GQA (Llama / Qwen / Gemma).
    pub fn dense_gqa_default() -> Self {
        Self {
            spec_mode: SpecSwitch::Off,
            spec_max_batch: 4,
            prefix_ckpt_stride: 256,
            ..Self::default()
        }
    }

    /// Overlay legacy `LUCY_*` aliases and canonical `LUCY_SW_*` env vars onto `self`.
    /// Precedence: `LUCY_SW_*` > legacy `LUCY_*` > `self` (ModelSpec defaults).
    pub fn apply_env_overrides(&mut self) {
        // Legacy aliases first
        if let Some(v) = env_bool("LUCY_SERVE_NO_GRAPH") {
            if v { self.bucket_graph = false; }
        }
        if let Some(v) = env_bool("LUCY_NEMOCHONK_GRAPH") {
            self.bucket_graph = v;
        }
        if let Some(v) = env_bool("LUCY_MUSE_GRAPH") {
            self.bucket_graph = v;
        }
        if let Some(v) = env_bool("LUCY_NEMOCHONK_MTP") {
            if !v { self.spec_mode = SpecSwitch::Off; }
        }
        if let Some(v) = env_bool("LUCY_MUSE_DFLASH") {
            if !v { self.spec_mode = SpecSwitch::Off; }
        }
        if let Some(v) = env_bool("LUCY_NEMOCHONK_W8A16") {
            if v { self.quant_family = QuantSwitch::W8A16; }
        }
        if let Some(v) = env_f64("LUCY_NEMOCHONK_PREFIX_CACHE_GB") {
            self.l2_pinned_gb = v;
        }
        if let Some(v) = env_f64("LUCY_MUSE_PREFIX_CACHE_GB") {
            self.l2_pinned_gb = v;
        }
        if let Some(v) = env_bool("LUCY_SM121_NVFP4_W4A4") {
            self.nvfp4_native = v;
        }

        // Canonical LUCY_SW_* overrides (win over legacy aliases)
        if let Some(v) = env_bool("LUCY_SW_PAGED_KV") { self.paged_kv = v; }
        if let Some(bs) = env_usize("LUCY_SW_KV_BLOCK_SIZE") {
            if matches!(bs, 16 | 32 | 64 | 128 | 256) {
                self.kv_block_size = bs;
            }
        }
        if let Some(v) = env_bool("LUCY_SW_COW_PREFIX") { self.cow_prefix = v; }
        if let Some(s) = env_usize("LUCY_SW_PREFIX_CKPT_STRIDE") {
            if s >= 64 { self.prefix_ckpt_stride = s; }
        }
        if let Some(gb) = env_f64("LUCY_SW_L2_PINNED_GB") { self.l2_pinned_gb = gb; }
        let env_chunked = env_bool("LUCY_SW_CHUNKED_PREFILL");
        let env_mixed = env_bool("LUCY_SW_MIXED_PREFILL");
        if let Some(v) = env_chunked { self.chunked_prefill = v; }
        if let Some(c) = env_usize("LUCY_SW_PREFILL_CHUNK") { self.prefill_chunk_tokens = c.clamp(16, 4096); }
        if let Some(iv) = env_usize("LUCY_SW_PF_INTERVAL") { self.prefill_decode_interval = iv.clamp(1, 64); }
        if let Some(v) = env_mixed {
            self.mixed_prefill_decode = v;
        } else if env_chunked == Some(false) {
            self.mixed_prefill_decode = false;
        }
        if let Some(b) = env_usize("LUCY_SW_SPEC_MAX_BATCH") { self.spec_max_batch = b.clamp(0, 16); }
        if let Some(v) = env_bool("LUCY_SW_BUCKET_GRAPH") { self.bucket_graph = v; }
        if let Some(v) = env_bool("LUCY_SW_MOE_WMMA") { self.moe_wmma = v; }
        if let Some(v) = env_bool("LUCY_SW_FP8_NATIVE") { self.fp8_native = v; }
        if let Some(v) = env_bool("LUCY_SW_NVFP4_NATIVE") { self.nvfp4_native = v; }
        if let Some(v) = env_bool("LUCY_SW_LDG256") { self.ldg256 = v; }
        if let Ok(raw) = std::env::var("LUCY_SW_TP_COMM") {
            self.tp_comm = match raw.trim().to_ascii_lowercase().as_str() {
                "ll8b" => TpCommSwitch::Ll8b,
                "p2p1bar" | "p2p" => TpCommSwitch::P2p1Bar,
                "hostsync" | "host" => TpCommSwitch::HostSync,
                "single" | "singlegpu" => TpCommSwitch::SingleGpu,
                _ => TpCommSwitch::Auto,
            };
        }
        if let Ok(raw) = std::env::var("LUCY_SW_QUANT") {
            self.quant_family = match raw.trim().to_ascii_lowercase().as_str() {
                "fp16" => QuantSwitch::Fp16,
                "w8a16" => QuantSwitch::W8A16,
                "int4" | "int4affine" => QuantSwitch::Int4Affine,
                "mxfp4" => QuantSwitch::Mxfp4,
                "fp8" => QuantSwitch::Fp8,
                "nvfp4" => QuantSwitch::Nvfp4,
                _ => QuantSwitch::Auto,
            };
        }
    }

    /// Validate cross-switch dependencies & apply 4-Gen GPU HardwareArchGuard.
    /// Returns human-readable warnings for every auto-disabled/adjusted switch (zero silent drops).
    pub fn resolve(&mut self, hw: HardwareArchGuard) -> Vec<String> {
        let mut warnings = Vec::new();

        // Dependency 1: cow_prefix requires paged_kv
        if !self.paged_kv && self.cow_prefix {
            self.cow_prefix = false;
            warnings.push("cow_prefix disabled automatically because paged_kv=OFF".to_string());
        }
        // Dependency 2: mixed_prefill_decode requires chunked_prefill
        if self.mixed_prefill_decode && !self.chunked_prefill {
            self.chunked_prefill = true;
            warnings.push("chunked_prefill forced ON because mixed_prefill_decode=ON".to_string());
        }
        // Dependency 3: block size validation
        if !matches!(self.kv_block_size, 16 | 32 | 64 | 128 | 256) {
            warnings.push(format!("invalid kv_block_size={} reset to 64", self.kv_block_size));
            self.kv_block_size = 64;
        }
        // Dependency 4: spec_max_batch == 0 turns spec off
        if self.spec_max_batch == 0 && self.spec_mode != SpecSwitch::Off {
            self.spec_mode = SpecSwitch::Off;
            warnings.push("spec_mode disabled because spec_max_batch=0".to_string());
        }

        // Hardware Arch Guards (SM60 / SM70 / SM89 / SM120 / SM121)
        if hw.sm_arch < 70 {
            if self.moe_wmma {
                self.moe_wmma = false;
                warnings.push(format!("moe_wmma auto-disabled on sm_{} (falling back to scalar grp8)", hw.sm_arch));
            }
        }
        if hw.sm_arch < 89 {
            if self.fp8_native {
                self.fp8_native = false;
                warnings.push(format!("fp8_native auto-disabled on sm_{} (using biased_h2 SW unpack)", hw.sm_arch));
            }
        } else {
            // Enable native FP8 on SM89+ unless explicitly disabled via env
            if env_bool("LUCY_SW_FP8_NATIVE").is_none() {
                self.fp8_native = true;
            }
        }
        if hw.sm_arch < 120 {
            if self.nvfp4_native {
                self.nvfp4_native = false;
                warnings.push(format!("nvfp4_native auto-disabled on sm_{} (using 2^-4 shift W4A16)", hw.sm_arch));
            }
            if self.ldg256 {
                self.ldg256 = false;
                warnings.push(format!("ldg256 auto-disabled on sm_{} (using LDG.128)", hw.sm_arch));
            }
        } else {
            if env_bool("LUCY_SW_NVFP4_NATIVE").is_none() && env_bool("LUCY_SM121_NVFP4_W4A4").is_none() {
                self.nvfp4_native = true;
            }
            if env_bool("LUCY_SW_LDG256").is_none() {
                self.ldg256 = true;
            }
        }
        // GB10 Unified Memory (UMA): L1<->L2 copy is redundant
        if hw.is_uma && self.l2_pinned_gb > 0.0 {
            warnings.push(format!("l2_pinned_gb ({:.1} GiB) set to 0.0 on UMA unified-memory device", self.l2_pinned_gb));
            self.l2_pinned_gb = 0.0;
        }
        // TP comm resolution
        if hw.tp_size <= 1 {
            self.tp_comm = TpCommSwitch::SingleGpu;
        } else if !hw.p2p_ok && matches!(self.tp_comm, TpCommSwitch::Ll8b | TpCommSwitch::P2p1Bar) {
            warnings.push(format!("tp_comm {:?} downgraded to HostSync because P2P is unavailable", self.tp_comm));
            self.tp_comm = TpCommSwitch::HostSync;
        }
        warnings
    }

    pub fn format_summary(&self) -> String {
        format!(
            "SwitchBoard[paged_kv={} blk={} cow={} ckpt={} l2={:.1}G | chunked={}({}/iv={}) mixed={} | spec={:?}(B<={}) | bgraph={} tp={:?} | moe_wmma={} fp8_hw={} nvfp4_hw={} ldg256={}]",
            self.paged_kv, self.kv_block_size, self.cow_prefix, self.prefix_ckpt_stride, self.l2_pinned_gb,
            self.chunked_prefill, self.prefill_chunk_tokens, self.prefill_decode_interval, self.mixed_prefill_decode,
            self.spec_mode, self.spec_max_batch, self.bucket_graph, self.tp_comm,
            self.moe_wmma, self.fp8_native, self.nvfp4_native, self.ldg256
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_switchboard_4gen_arch_guards() {
        // SM60 P100: moe_wmma, fp8_native, nvfp4_native, ldg256 all auto-off with warnings
        let mut sb60 = RuntimeSwitchBoard::mistral5_default();
        sb60.fp8_native = true;
        sb60.nvfp4_native = true;
        sb60.ldg256 = true;
        let w60 = sb60.resolve(HardwareArchGuard { sm_arch: 60, tp_size: 1, p2p_ok: false, is_uma: false });
        assert!(!sb60.moe_wmma);
        assert!(!sb60.fp8_native);
        assert!(!sb60.nvfp4_native);
        assert!(!sb60.ldg256);
        assert_eq!(sb60.tp_comm, TpCommSwitch::SingleGpu);
        assert!(w60.len() >= 4);

        // SM70 V100 TP4 NVLink
        let mut sb70 = RuntimeSwitchBoard::mistral5_default();
        let w70 = sb70.resolve(HardwareArchGuard { sm_arch: 70, tp_size: 4, p2p_ok: true, is_uma: false });
        assert!(sb70.moe_wmma && sb70.paged_kv && sb70.cow_prefix && sb70.bucket_graph);
        assert!(!sb70.fp8_native && !sb70.nvfp4_native);
        assert!(w70.is_empty());

        // SM89 Ada
        let mut sb89 = RuntimeSwitchBoard::dense_gqa_default();
        sb89.resolve(HardwareArchGuard { sm_arch: 89, tp_size: 1, p2p_ok: false, is_uma: false });
        assert!(sb89.moe_wmma && sb89.fp8_native && !sb89.nvfp4_native);

        // SM121 GB10 UMA
        let mut sb121 = RuntimeSwitchBoard::dense_gqa_default();
        sb121.l2_pinned_gb = 32.0;
        let w121 = sb121.resolve(HardwareArchGuard { sm_arch: 121, tp_size: 1, p2p_ok: false, is_uma: true });
        assert!(sb121.moe_wmma && sb121.fp8_native && sb121.nvfp4_native && sb121.ldg256);
        assert_eq!(sb121.l2_pinned_gb, 0.0);
        assert!(!w121.is_empty());
    }

    #[test]
    fn test_switchboard_dependencies() {
        let mut sb = RuntimeSwitchBoard::default();
        sb.paged_kv = false;
        sb.cow_prefix = true;
        sb.chunked_prefill = false;
        sb.mixed_prefill_decode = true;
        let w = sb.resolve(HardwareArchGuard { sm_arch: 70, tp_size: 4, p2p_ok: true, is_uma: false });
        assert!(!sb.cow_prefix);
        assert!(sb.chunked_prefill);
        assert_eq!(w.len(), 2);
    }
}
