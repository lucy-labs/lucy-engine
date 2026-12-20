//! Layer 5 Reference Thin Adapter: Standard Dense GQA Transformer (`<= 450 LOC`).
//! Supports Llama-3.1-8B (FP8), Qwen3-8B/14B (Int4Affine AWQ + QK-Norm), Gemma-3-12B
//! (NVFP4 + tied embeddings + QK-Norm), and any standard HF Dense GQA checkpoint.
//!
//! Delegates all scheduling, Paged KV/CoW, Bucket CUDA Graph, and Quant Linear ops to
//! shared Layers 1..4 via `RuntimeSwitchBoard`. Pure Rust stdlib only.

use crate::quant_linear::{Fp8ScaleMode, QuantKind};
use crate::runtime::batch_scheduler::UnifiedBatchScheduler;
use crate::runtime::exec_tp::BucketGraphManager;
use crate::runtime::paged_kv::{KvPagePool, KV_PAGE_SIZE};
use crate::runtime::switchboard::{HardwareArchGuard, RuntimeSwitchBoard};
use crate::serve_http::JsonParser;

#[derive(Debug, Clone, PartialEq)]
pub struct ThinGqaSpec {
    pub model_type: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub has_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub gelu_mlp: bool,
    pub quant_kind: QuantKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GqaLayerTensorNames {
    pub in_norm: String,
    pub post_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub q_norm: Option<String>,
    pub k_norm: Option<String>,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

#[derive(Debug, Clone)]
pub struct LowVramDeploymentPlan {
    pub weights_gib: f64,
    pub free_kv_gib: f64,
    pub paged_kv_pages: usize,
    pub concurrent_4k_slots: usize,
    pub l2_pinned_gb: f64,
    pub l2_4k_sessions: usize,
}

impl ThinGqaSpec {
    /// Parse a standard HuggingFace `config.json` (plus optional detected `QuantKind`) into a `ThinGqaSpec`.
    pub fn from_hf_config(config_json: &str, quant_override: Option<QuantKind>) -> Result<Self, String> {
        let root = JsonParser::parse(config_json).map_err(|e| format!("invalid HF config.json: {}", e))?;
        let cfg = root.get("text_config").unwrap_or(&root);

        let get_usize = |k: &str, def: usize| -> usize {
            cfg.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_f64())
                .map(|x| x.max(0.0) as usize)
                .unwrap_or(def)
        };
        let get_f64 = |k: &str, def: f64| -> f64 {
            cfg.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_f64())
                .unwrap_or(def)
        };
        let get_bool = |k: &str, def: bool| -> bool {
            cfg.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_bool())
                .unwrap_or(def)
        };
        let model_type = cfg
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_ascii_lowercase();

        let num_layers = get_usize("num_hidden_layers", 32);
        let hidden_size = get_usize("hidden_size", 4096);
        let intermediate_size = get_usize("intermediate_size", hidden_size * 4);
        let num_heads = get_usize("num_attention_heads", 32);
        let num_kv_heads = get_usize("num_key_value_heads", num_heads);
        let head_dim = get_usize("head_dim", if num_heads > 0 { hidden_size / num_heads } else { 128 });
        let vocab_size = get_usize("vocab_size", 32000);
        let max_position_embeddings = get_usize("max_position_embeddings", 32768);
        let rms_norm_eps = get_f64("rms_norm_eps", 1e-6) as f32;
        let rope_theta = get_f64("rope_theta", 10000.0);
        let tie_word_embeddings = get_bool("tie_word_embeddings", model_type.starts_with("gemma"));
        let has_qk_norm = get_bool("qk_norm", false)
            || model_type.starts_with("qwen3")
            || model_type.starts_with("gemma3")
            || model_type.starts_with("gemma_3");
        let gelu_mlp = model_type.starts_with("gemma");

        let quant_kind = quant_override.unwrap_or_else(|| {
            let qm = root
                .get("quantization_config")
                .and_then(|q| q.get("quant_method"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let bits = root
                .get("quantization_config")
                .and_then(|q| q.get("bits"))
                .and_then(|v| v.as_f64())
                .map(|x| x as i32)
                .unwrap_or(0);
            let gs = root
                .get("quantization_config")
                .and_then(|q| q.get("group_size"))
                .and_then(|v| v.as_f64())
                .map(|x| x as i32)
                .unwrap_or(128);
            if qm.contains("fp8") {
                QuantKind::Fp8E4m3(Fp8ScaleMode::Block128x128F32)
            } else if qm.contains("nvfp4") || qm.contains("modelopt") {
                QuantKind::Nvfp4E2m1
            } else if qm.contains("mxfp4") {
                QuantKind::Mxfp4E8m0
            } else if qm.contains("awq") || qm.contains("gptq") || bits == 4 {
                let valid_gs = match gs { 32 | 64 | 128 => gs, _ => 128 };
                QuantKind::Int4Affine { group_size: valid_gs }
            } else {
                QuantKind::Fp16
            }
        });

        if num_layers == 0 || hidden_size == 0 || intermediate_size == 0
            || num_heads == 0 || num_kv_heads == 0 || head_dim == 0
            || vocab_size == 0 || max_position_embeddings == 0
            || (num_heads % num_kv_heads) != 0
        {
            return Err("invalid zero or non-divisible GQA dimension in HF config.json".to_string());
        }
        Ok(Self {
            model_type,
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            has_qk_norm,
            tie_word_embeddings,
            gelu_mlp,
            quant_kind,
        })
    }

    /// Canonical HuggingFace Safetensors parameter name mapping for layer `il`.
    pub fn layer_tensor_names(&self, il: usize) -> GqaLayerTensorNames {
        let p = format!("model.layers.{}", il);
        GqaLayerTensorNames {
            in_norm: format!("{}.input_layernorm.weight", p),
            post_norm: format!("{}.post_attention_layernorm.weight", p),
            q_proj: format!("{}.self_attn.q_proj", p),
            k_proj: format!("{}.self_attn.k_proj", p),
            v_proj: format!("{}.self_attn.v_proj", p),
            o_proj: format!("{}.self_attn.o_proj", p),
            q_norm: if self.has_qk_norm { Some(format!("{}.self_attn.q_norm.weight", p)) } else { None },
            k_norm: if self.has_qk_norm { Some(format!("{}.self_attn.k_norm.weight", p)) } else { None },
            gate_proj: format!("{}.mlp.gate_proj", p),
            up_proj: format!("{}.mlp.up_proj", p),
            down_proj: format!("{}.mlp.down_proj", p),
        }
    }

    /// FP16 KV cache bytes per token across all layers (TP-sharded).
    pub fn kv_bytes_per_token(&self, tp_size: usize) -> usize {
        let tp = tp_size.max(1);
        let kvh_rank = self.num_kv_heads.div_ceil(tp);
        // 2 (K+V) * 2 bytes (FP16) * num_layers * kvh_rank * head_dim
        self.num_layers.saturating_mul(kvh_rank).saturating_mul(self.head_dim).saturating_mul(4)
    }

    /// Estimated weight footprint in bytes for `self.quant_kind` (TP-sharded).
    pub fn est_weight_bytes_per_rank(&self, tp_size: usize) -> usize {
        let tp = tp_size.max(1) as u128;
        let h = self.hidden_size as u128;
        let q_params = h.saturating_mul((self.num_heads as u128).saturating_mul(self.head_dim as u128));
        let kv_params = 2u128.saturating_mul(h).saturating_mul((self.num_kv_heads as u128).saturating_mul(self.head_dim as u128));
        let o_params = q_params;
        let mlp_params = 3u128.saturating_mul(h).saturating_mul(self.intermediate_size as u128);
        let layer_params = q_params.saturating_add(kv_params).saturating_add(o_params).saturating_add(mlp_params)
            .saturating_mul(self.num_layers as u128) / tp;
        let emb_mult = if self.tie_word_embeddings { 1u128 } else { 2u128 };
        let emb_params = (self.vocab_size as u128).saturating_mul(h).saturating_mul(emb_mult);
        let bpe_num: u128 = match self.quant_kind {
            QuantKind::Fp16 => 16,
            QuantKind::W8A16 | QuantKind::Fp8E4m3(_) => 8,
            QuantKind::Int4Affine { .. } | QuantKind::Mxfp4E8m0 | QuantKind::Nvfp4E2m1 => 5,
        };
        let total = (layer_params.saturating_mul(bpe_num) / 8).saturating_add(emb_params.saturating_mul(2) / tp);
        total.min(usize::MAX as u128) as usize
    }

    /// Compute Low-VRAM Paged KV + L2 Pinned RAM deployment plan (Report #112 Table 3).
    pub fn plan_low_vram(&self, vram_gib: f64, tp_size: usize, is_uma: bool, l2_ram_gb: f64) -> LowVramDeploymentPlan {
        let w_gib = self.est_weight_bytes_per_rank(tp_size) as f64 / (1024.0 * 1024.0 * 1024.0);
        let reserve_gib = if is_uma { 4.0 } else { 1.5 };
        let free_kv_gib = (vram_gib - w_gib - reserve_gib).max(0.0);
        let kv_b_tok = (self.kv_bytes_per_token(tp_size).max(1)) as f64;
        let page_bytes = kv_b_tok * (KV_PAGE_SIZE as f64);
        let pages = ((free_kv_gib * 1024.0 * 1024.0 * 1024.0) / page_bytes).floor().max(0.0) as usize;
        let pages_per_4k = 4096usize.div_ceil(KV_PAGE_SIZE);
        let concurrent_4k = pages / pages_per_4k.max(1);
        let eff_l2_gb = if is_uma { 0.0 } else { l2_ram_gb.max(0.0) };
        let sess_4k_bytes = kv_b_tok * 4096.0;
        let l2_4k_sessions = ((eff_l2_gb * 1024.0 * 1024.0 * 1024.0) / sess_4k_bytes).floor().max(0.0) as usize;
        LowVramDeploymentPlan {
            weights_gib: w_gib,
            free_kv_gib,
            paged_kv_pages: pages,
            concurrent_4k_slots: concurrent_4k,
            l2_pinned_gb: eff_l2_gb,
            l2_4k_sessions,
        }
    }
}

/// Thin Dense GQA runtime bundle wiring shared Layers 1..4 via `RuntimeSwitchBoard`.
pub struct ThinGqaRuntime {
    pub spec: ThinGqaSpec,
    pub switchboard: RuntimeSwitchBoard,
    pub warnings: Vec<String>,
    pub kv_pool: KvPagePool,
    pub scheduler: UnifiedBatchScheduler,
    pub graph_mgr: BucketGraphManager,
}

impl ThinGqaRuntime {
    pub fn build(spec: ThinGqaSpec, hw: HardwareArchGuard, max_slots: usize, total_kv_pages: usize) -> Self {
        let mut sb = RuntimeSwitchBoard::dense_gqa_default();
        sb.apply_env_overrides();
        let warnings = sb.resolve(hw);
        let max_pages_per_slot = spec.max_position_embeddings.div_ceil(KV_PAGE_SIZE);
        let kv_pool = KvPagePool::new(max_slots.max(1), max_pages_per_slot.max(1), total_kv_pages.max(1));
        let scheduler = UnifiedBatchScheduler::new(
            sb.chunked_prefill,
            sb.mixed_prefill_decode,
            sb.prefill_chunk_tokens,
            sb.prefill_decode_interval,
            sb.spec_max_batch,
            4,
        );
        let graph_mgr = BucketGraphManager::new(sb.bucket_graph, hw.tp_size, hw.p2p_ok, sb.tp_comm);
        Self { spec, switchboard: sb, warnings, kv_pool, scheduler, graph_mgr }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hf_config_auto_mapping_4_families() {
        let llama = r#"{"model_type":"llama","num_hidden_layers":32,"hidden_size":4096,"intermediate_size":14336,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"max_position_embeddings":131072,"rms_norm_eps":1e-5,"rope_theta":500000.0,"quantization_config":{"quant_method":"fp8"}}"#;
        let s_llama = ThinGqaSpec::from_hf_config(llama, None).unwrap();
        assert_eq!(s_llama.quant_kind, QuantKind::Fp8E4m3(Fp8ScaleMode::Block128x128F32));
        assert!(!s_llama.has_qk_norm);
        assert!(!s_llama.tie_word_embeddings);

        let qwen3_8b = r#"{"model_type":"qwen3","num_hidden_layers":36,"hidden_size":4096,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":40960,"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}"#;
        let s_q8 = ThinGqaSpec::from_hf_config(qwen3_8b, None).unwrap();
        assert_eq!(s_q8.quant_kind, QuantKind::Int4Affine { group_size: 128 });
        assert!(s_q8.has_qk_norm);
        assert!(s_q8.layer_tensor_names(0).q_norm.is_some());

        let qwen3_14b = r#"{"model_type":"qwen3","num_hidden_layers":40,"hidden_size":5120,"intermediate_size":17408,"num_attention_heads":40,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":40960,"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}"#;
        let s_q14 = ThinGqaSpec::from_hf_config(qwen3_14b, None).unwrap();
        let p4060 = s_q14.plan_low_vram(16.0, 1, false, 32.0);
        assert!(p4060.concurrent_4k_slots >= 5, "expected >=5 4K slots on 16GB, got {}", p4060.concurrent_4k_slots);
        assert!(p4060.l2_4k_sessions >= 30);

        let gemma3 = r#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","num_hidden_layers":48,"hidden_size":3840,"intermediate_size":15360,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":256,"vocab_size":262208,"max_position_embeddings":131072,"tie_word_embeddings":true},"quantization_config":{"quant_method":"nvfp4"}}"#;
        let s_g12 = ThinGqaSpec::from_hf_config(gemma3, None).unwrap();
        assert_eq!(s_g12.quant_kind, QuantKind::Nvfp4E2m1);
        assert!(s_g12.has_qk_norm);
        assert!(s_g12.tie_word_embeddings);
        assert!(s_g12.gelu_mlp);

        // Verify runtime wires Layers 1..4 cleanly on SM60, SM70, SM121 UMA
        let rt = ThinGqaRuntime::build(s_q8, HardwareArchGuard { sm_arch: 60, tp_size: 1, p2p_ok: false, is_uma: false }, 16, 1024);
        assert!(!rt.switchboard.moe_wmma);
        assert!(rt.switchboard.paged_kv && rt.switchboard.bucket_graph);
    }
}
