//! 실제 27B(`./models/qwen-27b-nvfp4`) · QwenNext-Flash(`./models/qwen4-moe-awq-g32`) `.safetensors` 가중치를
//! TP4(GPU 0~3 또는 GPU 4~7) VRAM으로 열/행 분할 적재하는 순수 러스트 로더.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use crate::model_loader::{ModelWeightMap, ShardedTensorRef};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardAxis {
    Replicated, // RMSNorm, A_log, dt_bias 등 모든 랭크 복제
    ColSplit,   // Q/K/V, Gate/Up, in_proj_qkv, lm_head (출력 차원 N을 TP4로 분할)
    RowSplit,   // O_proj, Down_proj, out_proj (입력 차원 K를 TP4로 분할 -> 직후 NVLink AllReduce)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    GdnLinearAttention, // 27B/QwenNext-Flash 75% 층 (layers 0,1,2, 4,5,6, ...)
    FullGqaAttention,   // 27B/QwenNext-Flash 25% 층 (layers 3,7,11, ...)
}

#[derive(Debug, Clone)]
pub struct LayerTensorPlan {
    pub layer_idx: usize,
    pub kind: LayerKind,
    pub is_moe: bool,
    pub tensor_count: usize,
    pub vram_bytes_per_rank: usize,
}

#[derive(Debug, Clone)]
pub struct Tp4LoadPlan {
    pub tp_size: usize,
    pub rank: usize,
    pub num_layers: usize,
    pub gdn_layers: usize,
    pub gqa_layers: usize,
    pub total_vram_bytes_per_rank: usize,
    pub layers: Vec<LayerTensorPlan>,
}

/// 텐서 이름 규칙만으로 TP4 분할 축(복제/열분할/행분할)을 자동 결정 (27B·QwenNext-Flash·딥시크·신모델 공용).
pub fn infer_shard_axis(name: &str) -> ShardAxis {
    if name.contains("o_proj.") || name.contains("out_proj.") || name.contains("down_proj.") {
        ShardAxis::RowSplit
    } else if name.contains("q_proj.") || name.contains("k_proj.") || name.contains("v_proj.")
        || name.contains("in_proj_") || name.contains("gate_proj.") || name.contains("up_proj.")
        || name.contains("lm_head.")
    {
        ShardAxis::ColSplit
    } else {
        ShardAxis::Replicated
    }
}

/// 실제 모델 가중치 지도를 분석해 TP4 랭크별 VRAM 배치 계획을 수립 (V100 GPU 없이도 100% 검증 가능).
pub fn build_tp4_plan(wm: &ModelWeightMap, tp_size: usize, rank: usize) -> Tp4LoadPlan {
    let mut max_layer: Option<usize> = None;
    for name in wm.tensors.keys() {
        if let Some(rest) = name.split(".layers.").nth(1) {
            if let Some(num_str) = rest.split('.').next() {
                if let Ok(idx) = num_str.parse::<usize>() {
                    max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
                }
            }
        }
    }
    let num_layers = max_layer.map_or(0, |m| m + 1);
    let mut layer_plans: Vec<LayerTensorPlan> = (0..num_layers).map(|i| LayerTensorPlan {
        layer_idx: i,
        kind: LayerKind::FullGqaAttention,
        is_moe: false,
        tensor_count: 0,
        vram_bytes_per_rank: 0,
    }).collect();

    let mut total_per_rank = 0usize;
    for (name, tref) in &wm.tensors {
        if name.starts_with("model.visual.") {
            continue; // 언어 추론 전용 경로에서는 비전 인코더 VRAM 제외 가능
        }
        let raw_bytes = tref.meta.data_end.saturating_sub(tref.meta.data_start);
        let per_rank = match infer_shard_axis(name) {
            ShardAxis::Replicated => raw_bytes,
            ShardAxis::ColSplit | ShardAxis::RowSplit => (raw_bytes + tp_size - 1) / tp_size,
        };
        total_per_rank += per_rank;

        if let Some(rest) = name.split(".layers.").nth(1) {
            if let Some(num_str) = rest.split('.').next() {
                if let Ok(idx) = num_str.parse::<usize>() {
                    let lp = &mut layer_plans[idx];
                    lp.tensor_count += 1;
                    lp.vram_bytes_per_rank += per_rank;
                    if name.contains(".linear_attn.") {
                        lp.kind = LayerKind::GdnLinearAttention;
                    }
                    if name.contains(".mlp.experts.") {
                        lp.is_moe = true;
                    }
                }
            }
        }
    }
    let gdn_layers = layer_plans.iter().filter(|l| l.kind == LayerKind::GdnLinearAttention).count();
    let gqa_layers = layer_plans.iter().filter(|l| l.kind == LayerKind::FullGqaAttention).count();
    Tp4LoadPlan {
        tp_size, rank, num_layers, gdn_layers, gqa_layers,
        total_vram_bytes_per_rank: total_per_rank, layers: layer_plans,
    }
}

/// 단일 텐서의 현재 TP4 랭크 슬라이스 바이트를 디스크에서 직접 읽어 반환 (실제 H2D 업로드 직전 단계).
pub fn read_tensor_rank_slice(
    tref: &ShardedTensorRef, tp_size: usize, rank: usize,
) -> Result<Vec<u8>, String> {
    let total = tref.meta.data_end.saturating_sub(tref.meta.data_start);
    let axis = infer_shard_axis(&tref.meta.name);
    let (offset, len) = match axis {
        ShardAxis::Replicated => (tref.meta.data_start, total),
        ShardAxis::ColSplit | ShardAxis::RowSplit => {
            let chunk = total / tp_size;
            (tref.meta.data_start + rank * chunk, chunk)
        }
    };
    let mut f = File::open(&tref.shard_path).map_err(|e| format!("open shard: {}", e))?;
    f.seek(SeekFrom::Start(offset as u64)).map_err(|e| format!("seek shard: {}", e))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|e| format!("read shard: {}", e))?;
    Ok(buf)
}
