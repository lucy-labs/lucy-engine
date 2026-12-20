//! 새 모델이 나와도 CUDA 커널은 그대로 두고, 모델 명세만 추가해 바로 올리는 공용 레지스트리.

use std::collections::BTreeMap;
use crate::ffi::V100Quant;
use crate::speculative::RelaxConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    StandardGqa,
    HybridGdnLinear,
    DeepSeekMla,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeculativeMode {
    None,
    Mtp {
        k_spec: usize,
        relax: RelaxConfig,
    },
    DFlash2 {
        k_spec: usize,
        ngram_assist: bool,
        relax: RelaxConfig,
    },
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: String,
    pub display_name: String,
    pub weight_path: String,
    pub tp_size: usize,
    pub islands_required: usize,
    pub quant: V100Quant,
    pub kv_fp8: bool,
    pub attention: AttentionKind,
    pub is_moe: bool,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_model_len: usize,
    pub max_num_seqs_per_island: usize,
    pub speculative: SpeculativeMode,
    pub lut_path_template: Option<String>,
}

impl ModelSpec {
    /// 1) Qwen3.8-27B NVFP4 + DFlash2(k=7, ngram_assist) — 단건(294.7) ~ 중규모 병렬(C16 1,140 tok/s)
    pub fn qwen38_27b_dflash2() -> Self {
        Self {
            id: "qwen27b-dflash2".into(),
            display_name: "Qwen3.8-27B NVFP4 + DFlash2(k=7)".into(),
            weight_path: "./models/qwen-27b-nvfp4".into(),
            tp_size: 4,
            islands_required: 1,
            quant: V100Quant::Nvfp4,
            kv_fp8: true,
            attention: AttentionKind::HybridGdnLinear,
            is_moe: false,
            num_layers: 64,
            hidden_size: 5120,
            num_heads: 40,
            num_kv_heads: 8,
            head_dim: 128,
            max_model_len: 131072,
            max_num_seqs_per_island: 16,
            speculative: SpeculativeMode::DFlash2 {
                k_spec: 7,
                ngram_assist: true,
                relax: RelaxConfig::relaxed_c035(),
            },
            lut_path_template: None,
        }
    }

    /// 2) Qwen3.8-27B NVFP4 대량 병렬(C64×2 = C128, 합산 2,569~3,290 tok/s)
    pub fn qwen38_27b_batch64() -> Self {
        Self {
            id: "qwen27b-batch64".into(),
            display_name: "Qwen3.8-27B NVFP4 비동기 C64".into(),
            weight_path: "./models/qwen-27b-nvfp4".into(),
            tp_size: 4,
            islands_required: 1,
            quant: V100Quant::Nvfp4,
            kv_fp8: true,
            attention: AttentionKind::HybridGdnLinear,
            is_moe: false,
            num_layers: 64,
            hidden_size: 5120,
            num_heads: 40,
            num_kv_heads: 8,
            head_dim: 128,
            max_model_len: 262144,
            max_num_seqs_per_island: 64,
            speculative: SpeculativeMode::None,
            lut_path_template: None,
        }
    }

    /// 3) QwenNext-Flash(QwenNext-Flash AWQ g32 + MTP + Relaxed Greedy + LUT 고정)
    pub fn qwen_next_flash_relaxed() -> Self {
        Self {
            id: "flashnext-relaxed".into(),
            display_name: "QwenNext-Flash AWQ-g32 + MTP Relaxed".into(),
            weight_path: "./models/qwen4-moe-awq-g32".into(),
            tp_size: 4,
            islands_required: 1,
            quant: V100Quant::AwqInt4G32,
            kv_fp8: true,
            attention: AttentionKind::HybridGdnLinear,
            is_moe: true,
            num_layers: 48,
            hidden_size: 2560,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            max_model_len: 262144,
            max_num_seqs_per_island: 16,
            speculative: SpeculativeMode::Mtp {
                k_spec: 6,
                relax: RelaxConfig::relaxed_c035(),
            },
            lut_path_template: Some("./cache/lut_i{island}/{device}.bin".into()),
        }
    }

    /// 4) 딥시크 V4.1 Flash 4비트 (TP8, MoE + MLA)
    pub fn deepseek_v41_flash() -> Self {
        Self {
            id: "deepseek-v41".into(),
            display_name: "DeepSeek V4.1 Flash 4-bit (TP8)".into(),
            weight_path: "./models/deepseek-moe-fp4".into(),
            tp_size: 8,
            islands_required: 2,
            quant: V100Quant::Nvfp4,
            kv_fp8: true,
            attention: AttentionKind::DeepSeekMla,
            is_moe: true,
            num_layers: 61,
            hidden_size: 7168,
            num_heads: 128,
            num_kv_heads: 128,
            head_dim: 128,
            max_model_len: 131072,
            max_num_seqs_per_island: 32,
            speculative: SpeculativeMode::Mtp {
                k_spec: 4,
                relax: RelaxConfig::relaxed_c035(),
            },
            lut_path_template: None,
        }
    }

    /// 5) Mistral 5 95B TP4 (MXFP4 LatentMoE + 32L GDP + 8L DSA + 30L Pixtral Vision + MTP-3)
    pub fn mistral5_95b_tp4() -> Self {
        Self {
            id: "mistral5-95b".into(),
            display_name: "Mistral 5 95B TP4 (MXFP4 + 32L GDP + 8L DSA + Pixtral Vision + MTP-3)".into(),
            weight_path: "./models/mistral-5-95b".into(),
            tp_size: 4,
            islands_required: 1,
            quant: V100Quant::Nvfp4,
            kv_fp8: false,
            attention: AttentionKind::HybridGdnLinear,
            is_moe: true,
            num_layers: 40,
            hidden_size: 3072,
            num_heads: 32,
            num_kv_heads: 1,
            head_dim: 256,
            max_model_len: 262144,
            max_num_seqs_per_island: 64,
            speculative: SpeculativeMode::Mtp {
                k_spec: 3,
                relax: RelaxConfig::strict(),
            },
            lut_path_template: None,
        }
    }

    /// 6) Muse-Glimmer-1.5-30B (Int4Affine FQ4 + 39L SWA-2048 + 13L Global MQA + 50L ViT + DFlash-2)
    pub fn muse_glimmer_30b() -> Self {
        Self {
            id: "muse-glimmer-30b".into(),
            display_name: "Muse-Glimmer-1.5-30B (Int4Affine FQ4 + 39L SWA + 13L Global + 50L ViT + DFlash-2)".into(),
            weight_path: "./models/muse-glimmer-1.5-30b".into(),
            tp_size: 4,
            islands_required: 1,
            quant: V100Quant::AwqInt4G32,
            kv_fp8: false,
            attention: AttentionKind::StandardGqa,
            is_moe: false,
            num_layers: 52,
            hidden_size: 6656,
            num_heads: 32,
            num_kv_heads: 2,
            head_dim: 128,
            max_model_len: 131072,
            max_num_seqs_per_island: 64,
            speculative: SpeculativeMode::DFlash2 {
                k_spec: 15,
                ngram_assist: false,
                relax: RelaxConfig::strict(),
            },
            lut_path_template: None,
        }
    }

    /// 모델이 공용 CUDA 커널 6종 중 어떤 블록을 쓰는지 자동 매핑.
    pub fn required_kernel_blocks(&self) -> Vec<&'static str> {
        let mut blocks = vec![
            "1. quant_linear_f16 (NVFP4/AWQ/FP8)",
            "3. fused_rmsnorm_rope_f16",
            "4. attention_step_f16",
            "5. nvlink_allreduce_f16",
        ];
        if self.is_moe {
            blocks.push("2. moe_grouped_linear_f16");
        }
        if !matches!(self.speculative, SpeculativeMode::None) {
            blocks.push("6. relaxed_verify_topk");
        }
        blocks
    }
}

pub struct ModelRegistry {
    specs: BTreeMap<String, ModelSpec>,
}

impl ModelRegistry {
    pub fn with_defaults() -> Self {
        let mut reg = Self { specs: BTreeMap::new() };
        reg.register(ModelSpec::qwen38_27b_dflash2());
        reg.register(ModelSpec::qwen38_27b_batch64());
        reg.register(ModelSpec::qwen_next_flash_relaxed());
        reg.register(ModelSpec::deepseek_v41_flash());
        reg.register(ModelSpec::mistral5_95b_tp4());
        reg.register(ModelSpec::muse_glimmer_30b());
        reg
    }

    pub fn register(&mut self, spec: ModelSpec) {
        self.specs.insert(spec.id.clone(), spec);
    }

    pub fn get(&self, id: &str) -> Option<&ModelSpec> {
        self.specs.get(id)
    }

    pub fn list(&self) -> Vec<&ModelSpec> {
        self.specs.values().collect()
    }
}
