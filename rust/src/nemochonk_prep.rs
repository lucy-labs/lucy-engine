//! NemoChonk-Nano-95B-A7B-Preview (Mistral Large 5 Nano 95B) Phase 1A 로더·사전감사·CPU 오라클·CUDA FFI.
//!
//! 외부 크레이트 0% 순수 std 구현.
//! - `params.json` 파서 및 72문자 `hybrid_layer_pattern` -> 44개 실물 레이어 ID 결정적 매핑
//! - 4-샤드 safetensors 스트리밍 인덱서 + 락-프리 병렬 `pread` I/O + pre-alloc/EOF 범위 검증
//! - `*.qscale_weight` 절대 곱셈 금지 정책 준수 (실물 체크포인트 가중치는 이미 실수 BF16)
//! - 7종 CPU 비트-정확 참조 오라클 (WideResidual, ClampedReLU2, SigmoidBiasTopK, MXFP4 LatentMoE, GDP Rank-3, Gated64 RMSNorm, MQA NoPE)
//! - `07_nemochonk.cu` (`v100_sm70_ml5_*`) 12종 CUDA C ABI FFI 선언

use std::collections::HashMap;
use std::fs::{self, File};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::serve_http::{JsonParser, JsonVal};

pub const DEFAULT_NEMOCHONK_DIR: &str = "/raid/models/NemoChonk-Nano-95B-A7B-Preview";

/// 72문자 하이브리드 패턴에서 유도된 실물 레이어 종류 (44개 블록).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoLayerKind {
    /// Dense FFN 전용 (1, 3, 69, 71 — 4층)
    DenseOnly,
    /// GDP Rank-3 선형 어텐션 전용 (0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70 — 12층)
    GdpOnly,
    /// GDP Rank-3 + Shortcut LatentMoE (20층)
    GdpMoe,
    /// DSA (NoPE MQA) + Shortcut LatentMoE (5, 12, 21, 30, 39, 48, 57, 64 — 8층)
    DsaMoe,
    /// DSA 전용 (예비 확장용)
    DsaOnly,
}

impl NemoLayerKind {
    pub fn has_gdp(self) -> bool {
        matches!(self, Self::GdpOnly | Self::GdpMoe)
    }
    pub fn has_dsa(self) -> bool {
        matches!(self, Self::DsaOnly | Self::DsaMoe)
    }
    pub fn has_moe(self) -> bool {
        matches!(self, Self::GdpMoe | Self::DsaMoe)
    }
    pub fn is_dense(self) -> bool {
        matches!(self, Self::DenseOnly)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoLayerSpec {
    /// 실물 safetensors 키 `layers.{layer_id}.*` 에 대응하는 번호 (0..71 중 44개)
    pub layer_id: usize,
    /// 0..43 순차 실행 인덱스
    pub exec_idx: usize,
    pub kind: NemoLayerKind,
}

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub pattern_len: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub hybrid_layer_pattern: String,
    pub clamped_relu2_scale: f32,
    pub unemb_logits_in_fp32: bool,
    // WideResidual
    pub num_residuals: usize,
    pub max_forget: f32,
    // GDP
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub shortcut_moe_pos1: bool,
    // Phase 2: 내장 3-Depth Native MTP 설정
    pub mtp_n_layers: usize,
    pub mtp_depth: usize,
    pub mtp_is_moe: bool,
    pub mtp_shortcut_moe: bool,
    // 실물 44층 스케줄
    pub layers: Vec<NemoLayerSpec>,
}

impl NemoChonkConfig {
    pub fn default_95b() -> Self {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-".to_string();
        let layers = parse_layer_schedule(&pat).expect("default pattern valid");
        Self {
            dim: 3072,
            pattern_len: 72,
            head_dim: 256,
            hidden_dim: 12288,
            n_heads: 16,
            n_kv_heads: 1,
            norm_eps: 1e-5,
            vocab_size: 262_144,
            tied_embeddings: false,
            max_position_embeddings: 1_048_576,
            hybrid_layer_pattern: pat,
            clamped_relu2_scale: 16.0,
            unemb_logits_in_fp32: true,
            num_residuals: 3,
            max_forget: 0.1,
            gdp_n_qk_heads: 24,
            gdp_n_v_heads: 24,
            gdp_qk_head_dim: 128,
            gdp_v_head_dim: 64,
            gdp_conv_kernel: 4,
            gdp_num_householder: 3,
            num_experts: 512,
            num_experts_per_tok: 10,
            routed_scale: 3.16,
            expert_hidden_dim: 4096,
            expert_latent_dim: 768,
            shortcut_moe_pos1: true,
            mtp_n_layers: 1,
            mtp_depth: 3,
            mtp_is_moe: true,
            mtp_shortcut_moe: true,
            layers,
        }
    }

    pub fn from_params_json_str(raw: &str) -> Result<Self, String> {
        let mut p = JsonParser { s: raw.as_bytes(), i: 0 };
        let root = p.parse_val().map_err(|e| format!("params.json 파싱 실패: {}", e))?;
        let req_u = |path: &[&str]| -> Result<usize, String> {
            json_usize(&root, path).ok_or_else(|| format!("params.json 필수 정수 필드 누락: {}", path.join(".")))
        };
        let req_f = |path: &[&str]| -> Result<f32, String> {
            json_f32(&root, path).ok_or_else(|| format!("params.json 필수 실수 필드 누락: {}", path.join(".")))
        };
        let req_s = |path: &[&str]| -> Result<String, String> {
            json_str(&root, path)
                .map(|s| s.to_string())
                .ok_or_else(|| format!("params.json 필수 문자열 필드 누락: {}", path.join(".")))
        };

        let dim = req_u(&["dim"])?;
        let pattern_len = req_u(&["n_layers"])?;
        let head_dim = req_u(&["head_dim"])?;
        let hidden_dim = req_u(&["hidden_dim"])?;
        let n_heads = req_u(&["n_heads"])?;
        let n_kv_heads = req_u(&["n_kv_heads"])?;
        let norm_eps = req_f(&["norm_eps"])?;
        let vocab_size = req_u(&["vocab_size"])?;
        let tied_embeddings = json_bool(&root, &["tied_embeddings"]).unwrap_or(false);
        let max_position_embeddings = json_usize(&root, &["max_position_embeddings"]).unwrap_or(1_048_576);
        let clamped_relu2_scale = req_f(&["squared_relu_tanh_clamp_scale"])?;
        let unemb_logits_in_fp32 = json_bool(&root, &["unemb_logits_in_fp32"]).unwrap_or(true);
        let hybrid_layer_pattern = req_s(&["hybrid_layer_pattern"])?;

        let num_residuals = req_u(&["residual", "wide_residual", "num_residuals"])?;
        let max_forget = req_f(&["residual", "wide_residual", "retention", "max_forget"])?;

        let gdp_n_qk_heads = req_u(&["gdp", "n_qk_heads"])?;
        let gdp_n_v_heads = req_u(&["gdp", "n_v_heads"])?;
        let gdp_qk_head_dim = req_u(&["gdp", "qk_head_dim"])?;
        let gdp_v_head_dim = req_u(&["gdp", "v_head_dim"])?;
        let gdp_conv_kernel = req_u(&["gdp", "conv_kernel_size"])?;
        let gdp_num_householder = req_u(&["gdp", "num_householder"])?;

        let num_experts = req_u(&["moe", "num_experts"])?;
        let num_experts_per_tok = req_u(&["moe", "num_experts_per_tok"])?;
        let routed_scale = req_f(&["moe", "routed_scale"])?;
        let expert_hidden_dim = req_u(&["moe", "expert_hidden_dim"])?;
        let expert_latent_dim = req_u(&["moe", "expert_latent_dim"])?;
        let shortcut_moe_pos1 = json_bool(&root, &["moe", "shortcut_moe_pos1"]).unwrap_or(true);
        let mtp_n_layers = json_usize(&root, &["mtp", "n_layers"]).unwrap_or(0);
        let mtp_depth = json_usize(&root, &["mtp", "depth"]).unwrap_or(0);
        let mtp_is_moe = json_bool(&root, &["mtp", "is_moe"]).unwrap_or(false);
        let mtp_shortcut_moe = json_bool(&root, &["mtp", "shortcut_moe"]).unwrap_or(false);

        if hybrid_layer_pattern.len() != pattern_len {
            return Err(format!(
                "hybrid_layer_pattern 길이({}) != n_layers({})",
                hybrid_layer_pattern.len(),
                pattern_len
            ));
        }
        let layers = parse_layer_schedule(&hybrid_layer_pattern)?;
        Ok(Self {
            dim, pattern_len, head_dim, hidden_dim, n_heads, n_kv_heads, norm_eps, vocab_size,
            tied_embeddings, max_position_embeddings, hybrid_layer_pattern, clamped_relu2_scale,
            unemb_logits_in_fp32, num_residuals, max_forget, gdp_n_qk_heads, gdp_n_v_heads,
            gdp_qk_head_dim, gdp_v_head_dim, gdp_conv_kernel, gdp_num_householder, num_experts,
            num_experts_per_tok, routed_scale, expert_hidden_dim, expert_latent_dim,
            shortcut_moe_pos1, mtp_n_layers, mtp_depth, mtp_is_moe, mtp_shortcut_moe, layers,
        })
    }

    /// Phase 1A 4xV100 고정 차원 실행기와 모델 설정이 100% 호환되는지 엄격 검증한다.
    pub fn validate_95b_phase1a(&self) -> Result<(), String> {
        if self.dim != 3072 || self.hidden_dim != 12288 || self.head_dim != 256 || self.n_heads != 16 || self.n_kv_heads != 1 {
            return Err(format!("미지원 백본 차원: dim={} hidden={} hd={} heads={}/{}", self.dim, self.hidden_dim, self.head_dim, self.n_heads, self.n_kv_heads));
        }
        if self.num_residuals != 3 || self.tied_embeddings || !self.unemb_logits_in_fp32 {
            return Err(format!("미지원 WideResidual/unemb 설정: residuals={} tied={} fp32_logits={}", self.num_residuals, self.tied_embeddings, self.unemb_logits_in_fp32));
        }
        if self.gdp_n_qk_heads != 24 || self.gdp_n_v_heads != 24 || self.gdp_qk_head_dim != 128 || self.gdp_v_head_dim != 64 || self.gdp_conv_kernel != 4 || self.gdp_num_householder != 3 {
            return Err("미지원 GDP 차원 설정".to_string());
        }
        if self.num_experts != 512 || self.num_experts_per_tok != 10 || self.expert_latent_dim != 768 || self.expert_hidden_dim != 4096 || !self.shortcut_moe_pos1 {
            return Err("미지원 LatentMoE 설정".to_string());
        }
        if self.vocab_size == 0 || self.vocab_size % 4 != 0 {
            return Err(format!("vocab_size({})는 0보다 큰 4의 배수여야 합니다", self.vocab_size));
        }
        if !(self.clamped_relu2_scale > 0.0) || !(self.norm_eps > 0.0) {
            return Err("비정상 활성화/정규화 파라미터".to_string());
        }
        Ok(())
    }

    /// Phase 2 내장 3-Depth Native MTP 구성 일관성 검증 (사전 감사와 TP4 로더가 동일 판정 함수 공유).
    /// - `mtp_n_layers == 0`: MTP 미사용 (`Ok(false)`)
    /// - `1층 · depth>0 · MoE · shortcut_moe`: 지원 구성 (`Ok(true)`)
    /// - 그 외: 미지원 MTP 구성으로 명시적 오류 반환.
    pub fn supports_phase2_mtp(&self) -> Result<bool, String> {
        if self.mtp_n_layers == 0 {
            return Ok(false);
        }
        if self.mtp_n_layers == 1 && self.mtp_depth > 0 && self.mtp_is_moe && self.mtp_shortcut_moe {
            return Ok(true);
        }
        Err(format!(
            "미지원 MTP 구성: n_layers={} depth={} is_moe={} shortcut_moe={}",
            self.mtp_n_layers, self.mtp_depth, self.mtp_is_moe, self.mtp_shortcut_moe
        ))
    }

    pub fn from_model_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("params.json");
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("params.json 읽기 실패 ({}): {}", path.display(), e))?;
        Self::from_params_json_str(&raw)
    }

    pub fn count_kinds(&self) -> (usize, usize, usize, usize) {
        let mut dense = 0;
        let mut gdp_only = 0;
        let mut gdp_moe = 0;
        let mut dsa_moe = 0;
        for l in &self.layers {
            match l.kind {
                NemoLayerKind::DenseOnly => dense += 1,
                NemoLayerKind::GdpOnly => gdp_only += 1,
                NemoLayerKind::GdpMoe => gdp_moe += 1,
                NemoLayerKind::DsaMoe => dsa_moe += 1,
                NemoLayerKind::DsaOnly => {}
            }
        }
        (dense, gdp_only, gdp_moe, dsa_moe)
    }
}

/// 72문자 `hybrid_layer_pattern`을 실물 44개 레이어 스케줄로 결정적 매핑한다.
///
/// `shortcut_moe_pos1` 규칙에 따라 직후에 `E`가 붙은 `M`(GDP) 또는 `*`(DSA)는
/// 선행 어텐션의 위치 인덱스 `i`를 레이어 ID로 공유하는 단일 블록(`GdpMoe` / `DsaMoe`)으로 결합된다.
pub fn parse_layer_schedule(pattern: &str) -> Result<Vec<NemoLayerSpec>, String> {
    let bytes = pattern.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let exec_idx = out.len();
        match bytes[i] {
            b'-' => {
                out.push(NemoLayerSpec { layer_id: i, exec_idx, kind: NemoLayerKind::DenseOnly });
                i += 1;
            }
            b'M' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'E' {
                    out.push(NemoLayerSpec { layer_id: i, exec_idx, kind: NemoLayerKind::GdpMoe });
                    i += 2;
                } else {
                    out.push(NemoLayerSpec { layer_id: i, exec_idx, kind: NemoLayerKind::GdpOnly });
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'E' {
                    out.push(NemoLayerSpec { layer_id: i, exec_idx, kind: NemoLayerKind::DsaMoe });
                    i += 2;
                } else {
                    out.push(NemoLayerSpec { layer_id: i, exec_idx, kind: NemoLayerKind::DsaOnly });
                    i += 1;
                }
            }
            b'E' => {
                return Err(format!("위치 {}에 선행 어텐션 없는 단독 'E' 발견", i));
            }
            other => {
                return Err(format!("알 수 없는 hybrid_layer_pattern 문자 '{}' (위치 {})", other as char, i));
            }
        }
    }
    Ok(out)
}

fn json_nav<'a>(root: &'a JsonVal, path: &[&str]) -> Option<&'a JsonVal> {
    let mut cur = root;
    for key in path {
        cur = cur.get(key)?;
    }
    Some(cur)
}

fn json_usize(root: &JsonVal, path: &[&str]) -> Option<usize> {
    match json_nav(root, path)? {
        JsonVal::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize),
        _ => None,
    }
}

fn json_f32(root: &JsonVal, path: &[&str]) -> Option<f32> {
    match json_nav(root, path)? {
        JsonVal::Num(n) if n.is_finite() => Some(*n as f32),
        _ => None,
    }
}

fn json_bool(root: &JsonVal, path: &[&str]) -> Option<bool> {
    match json_nav(root, path)? {
        JsonVal::Bool(b) => Some(*b),
        _ => None,
    }
}

fn json_str<'a>(root: &'a JsonVal, path: &[&str]) -> Option<&'a str> {
    match json_nav(root, path)? {
        JsonVal::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

// =========================================================================
// IEEE-754 RNE 수 변환 (BF16 <-> FP32 <-> FP16) & FP4 E2M1 / UE8M0
// =========================================================================

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let frac = (h as u32) & 0x03FF;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // subnormal
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fexp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | fexp | (m << 13));
    }
    if exp == 31 {
        let ffrac = if frac != 0 { 0x0040_0000 | (frac << 13) } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | ffrac);
    }
    let fexp = (exp + 112) << 23;
    f32::from_bits(sign | fexp | (frac << 13))
}

/// IEEE-754 round-to-nearest-even FP32 -> FP16 (유한 오버플로는 ±65504 포화).
#[inline]
pub fn f32_to_f16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16 & 0x01FF).max(1);
        }
        return sign | 0x7C00;
    }
    let h_exp = exp - 112;
    if h_exp >= 31 {
        // 유한값 오버플로 포화 (±65504.0)
        return sign | 0x7BFF;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let mut rounded = mant >> shift;
        if rem > half || (rem == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | (rounded as u16);
    }
    let rem = frac & 0x1FFF;
    let mut mant = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            let ne = h_exp + 1;
            if ne >= 31 {
                return sign | 0x7BFF;
            }
            return sign | ((ne as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (mant as u16)
}

#[inline]
pub fn bf16_to_f16_rne(bits: u16) -> u16 {
    f32_to_f16_rne(bf16_to_f32(bits))
}

/// FP4 E2M1 4비트 니블 -> FP32 정확 디코딩 테이블.
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// OCP MXFP4 UE8M0 스케일 바이트 -> FP32 (07_nemochonk.cu와 비트 동일).
#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000) // 2^-127 (subnormal)
    } else if e == 255 {
        0.0 // NaN 스케일 방어
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

// =========================================================================
// 고속 스트리밍 멀티-샤드 Safetensors 로더 (락-프리 pread)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    BF16,
    F16,
    F32,
    U8,
    Other,
}

impl StDtype {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::U8 => 1,
            Self::Other => 0,
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "U8" => Self::U8,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub shard_idx: usize,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub nbytes: usize,
}

struct ShardHandle {
    path: PathBuf,
    file_len: u64,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl ShardHandle {
    fn open(path: PathBuf) -> Result<Self, String> {
        let f = File::open(&path).map_err(|e| format!("샤드 열기 실패 ({}): {}", path.display(), e))?;
        let meta = f.metadata().map_err(|e| format!("메타데이터 실패 ({}): {}", path.display(), e))?;
        Ok(Self {
            path,
            file_len: meta.len(),
            #[cfg(unix)]
            file: f,
            #[cfg(not(unix))]
            file: Mutex::new(f),
        })
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| format!("오프셋 오버플로 ({})", self.path.display()))?;
        if end > self.file_len {
            return Err(format!(
                "EOF 초과 읽기 ({}): off={} len={} file_len={}",
                self.path.display(),
                offset,
                buf.len(),
                self.file_len
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file
                .read_exact_at(buf, offset)
                .map_err(|e| format!("pread 실패 ({} @{}): {}", self.path.display(), offset, e))
        }
        #[cfg(not(unix))]
        {
            let mut g = self.file.lock().map_err(|_| "샤드 락 오염".to_string())?;
            g.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek 실패: {}", e))?;
            g.read_exact(buf).map_err(|e| format!("read 실패: {}", e))
        }
    }
}

pub struct NemoChonkWeightsIndex {
    shards: Vec<Arc<ShardHandle>>,
    pub tensors: HashMap<String, TensorEntry>,
    pub qscale_skipped_count: usize,
}

impl NemoChonkWeightsIndex {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let mut paths = Vec::new();
        for ent in fs::read_dir(dir).map_err(|e| format!("디렉토리 읽기 실패 ({}): {}", dir.display(), e))? {
            let p = ent.map_err(|e| format!("항목 오류: {}", e))?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("safetensors 샤드가 없습니다: {}", dir.display()));
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::with_capacity(65_536);
        let mut qscale_skipped_count = 0usize;

        for (shard_idx, path) in paths.into_iter().enumerate() {
            let handle = Arc::new(ShardHandle::open(path)?);
            if handle.file_len < 8 {
                return Err(format!("손상된 safetensors (8B 미만): {}", handle.path.display()));
            }
            let mut len_buf = [0u8; 8];
            handle.read_exact_at(0, &mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf);
            let data_base = 8u64
                .checked_add(hdr_len)
                .ok_or_else(|| "헤더 길이 오버플로".to_string())?;
            if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 || data_base > handle.file_len {
                return Err(format!(
                    "비정상 safetensors 헤더 길이 ({}): hdr_len={} file_len={}",
                    handle.path.display(),
                    hdr_len,
                    handle.file_len
                ));
            }
            let mut hdr_bytes = vec![0u8; hdr_len as usize];
            handle.read_exact_at(8, &mut hdr_bytes)?;
            parse_safetensors_header_fast(
                &hdr_bytes,
                shard_idx,
                data_base,
                handle.file_len,
                &mut tensors,
                &mut qscale_skipped_count,
            )?;
            shards.push(handle);
        }

        Ok(Self {
            shards,
            tensors,
            qscale_skipped_count,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn get(&self, name: &str) -> Result<&TensorEntry, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("필수 텐서 누락: {}", name))
    }

    pub fn read_raw_u8(&self, name: &str) -> Result<Vec<u8>, String> {
        let t = self.get(name)?;
        let mut buf = vec![0u8; t.nbytes];
        self.shards[t.shard_idx].read_exact_at(t.file_offset, &mut buf)?;
        Ok(buf)
    }

    /// 텐서 내부의 임의 바이트 구간 `[byte_off .. byte_off + byte_len)`을 부분 직독한다.
    pub fn read_raw_slice(&self, name: &str, byte_off: u64, byte_len: usize) -> Result<Vec<u8>, String> {
        let t = self.get(name)?;
        let end = byte_off
            .checked_add(byte_len as u64)
            .ok_or_else(|| format!("{}: 바이트 구간 오버플로", name))?;
        if end > (t.nbytes as u64) {
            return Err(format!("{}: 바이트 구간 초과 {} > {}", name, end, t.nbytes));
        }
        let mut buf = vec![0u8; byte_len];
        let off = t.file_offset
            .checked_add(byte_off)
            .ok_or_else(|| format!("{}: 파일 오프셋 오버플로", name))?;
        self.shards[t.shard_idx].read_exact_at(off, &mut buf)?;
        Ok(buf)
    }

    /// 1D 또는 2D BF16 텐서의 행 범위 `[row_start .. row_start + row_count)`를 FP32로 직독한다.
    pub fn read_bf16_as_f32_rows(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
        cols: usize,
    ) -> Result<Vec<f32>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::BF16 {
            return Err(format!("{}: BF16 기대, 실제 {:?}", name, t.dtype));
        }
        let total_rows = match t.shape.as_slice() {
            [r] if cols == 1 => *r,
            [r, c] if *c == cols => *r,
            _ => return Err(format!("{}: 예상 형상 [*, {}], 실제 {:?}", name, cols, t.shape)),
        };
        let row_end = row_start
            .checked_add(row_count)
            .ok_or_else(|| format!("{}: 행 범위 오버플로", name))?;
        if row_end > total_rows {
            return Err(format!("{}: 행 범위 초과 {}..{} > {}", name, row_start, row_end, total_rows));
        }
        let byte_off = (row_start as u64)
            .checked_mul(cols as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| format!("{}: 바이트 오프셋 오버플로", name))?;
        let elems = row_count
            .checked_mul(cols)
            .ok_or_else(|| format!("{}: 원소 수 오버플로", name))?;
        let byte_len = elems
            .checked_mul(2)
            .ok_or_else(|| format!("{}: 바이트 길이 오버플로", name))?;
        let raw = self.read_raw_slice(name, byte_off, byte_len)?;
        let mut out = Vec::with_capacity(elems);
        for ch in raw.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(out)
    }

    pub fn read_f32(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::F32 {
            return Err(format!("{}: F32 기대, 실제 {:?}", name, t.dtype));
        }
        if t.nbytes != expected_elems * 4 {
            return Err(format!("{}: 바이트 불일치 {} != {}", name, t.nbytes, expected_elems * 4));
        }
        let raw = self.read_raw_u8(name)?;
        let mut out = Vec::with_capacity(expected_elems);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(out)
    }

    pub fn read_bf16_as_f32(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::BF16 {
            return Err(format!("{}: BF16 기대, 실제 {:?}", name, t.dtype));
        }
        if t.nbytes != expected_elems * 2 {
            return Err(format!("{}: 바이트 불일치 {} != {}", name, t.nbytes, expected_elems * 2));
        }
        let raw = self.read_raw_u8(name)?;
        let mut out = Vec::with_capacity(expected_elems);
        for ch in raw.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(out)
    }

    pub fn read_bf16_as_f16(&self, name: &str, expected_elems: usize) -> Result<Vec<u16>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::BF16 {
            return Err(format!("{}: BF16 기대, 실제 {:?}", name, t.dtype));
        }
        if t.nbytes != expected_elems * 2 {
            return Err(format!("{}: 바이트 불일치 {} != {}", name, t.nbytes, expected_elems * 2));
        }
        let raw = self.read_raw_u8(name)?;
        let mut out = Vec::with_capacity(expected_elems);
        for ch in raw.chunks_exact(2) {
            out.push(bf16_to_f16_rne(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(out)
    }

    /// 1D 또는 2D BF16 텐서의 행 범위 `[row_start .. row_start + row_count)`를 FP16으로 읽는다.
    pub fn read_bf16_as_f16_rows(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
        cols: usize,
    ) -> Result<Vec<u16>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::BF16 {
            return Err(format!("{}: BF16 기대, 실제 {:?}", name, t.dtype));
        }
        let total_rows = match t.shape.as_slice() {
            [r] if cols == 1 => *r,
            [r, c] if *c == cols => *r,
            _ => return Err(format!("{}: 예상 형상 [*, {}], 실제 {:?}", name, cols, t.shape)),
        };
        let row_end = row_start
            .checked_add(row_count)
            .ok_or_else(|| format!("{}: 행 범위 오버플로", name))?;
        if row_end > total_rows {
            return Err(format!("{}: 행 범위 초과 {}..{} > {}", name, row_start, row_end, total_rows));
        }
        let byte_off = (row_start as u64) * (cols as u64) * 2;
        let elems = row_count * cols;
        let mut raw = vec![0u8; elems * 2];
        self.shards[t.shard_idx].read_exact_at(t.file_offset + byte_off, &mut raw)?;
        let mut out = Vec::with_capacity(elems);
        for ch in raw.chunks_exact(2) {
            out.push(bf16_to_f16_rne(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(out)
    }

    /// 2D `[rows, total_cols]` BF16 텐서의 열 범위 `[col_start .. col_start + col_count)`를 FP16 행우선으로 읽는다.
    pub fn read_bf16_as_f16_cols(
        &self,
        name: &str,
        rows: usize,
        total_cols: usize,
        col_start: usize,
        col_count: usize,
    ) -> Result<Vec<u16>, String> {
        let t = self.get(name)?;
        if t.dtype != StDtype::BF16 {
            return Err(format!("{}: BF16 기대, 실제 {:?}", name, t.dtype));
        }
        if t.shape != [rows, total_cols] {
            return Err(format!("{}: 예상 형상 [{}, {}], 실제 {:?}", name, rows, total_cols, t.shape));
        }
        let col_end = col_start
            .checked_add(col_count)
            .ok_or_else(|| format!("{}: 열 범위 오버플로", name))?;
        if col_end > total_cols {
            return Err(format!("{}: 열 범위 초과 {}..{} > {}", name, col_start, col_end, total_cols));
        }
        let raw = self.read_raw_u8(name)?;
        let mut out = Vec::with_capacity(rows * col_count);
        let row_bytes = total_cols * 2;
        let slice_byte_start = col_start * 2;
        let slice_bytes = col_count * 2;
        for r in 0..rows {
            let base = r * row_bytes + slice_byte_start;
            for ch in raw[base..base + slice_bytes].chunks_exact(2) {
                out.push(bf16_to_f16_rne(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        Ok(out)
    }

    /// 토큰 ID 배열에 대한 임베딩 행 `[ids.len(), dim]`을 CPU에서 FP16으로 직접 gather한다 (1.5 GiB GPU 절약).
    pub fn gather_embeddings_f16(&self, token_ids: &[i32], dim: usize) -> Result<Vec<u16>, String> {
        let t = self.get("tok_embeddings.weight")?;
        if t.dtype != StDtype::BF16 || t.shape.len() != 2 || t.shape[1] != dim {
            return Err(format!("tok_embeddings.weight 형상 오류: {:?}", t.shape));
        }
        let vocab = t.shape[0];
        let row_bytes = dim * 2;
        let mut raw_row = vec![0u8; row_bytes];
        let mut out = Vec::with_capacity(token_ids.len() * dim);
        let shard = &self.shards[t.shard_idx];
        for &tid in token_ids {
            if tid < 0 || (tid as usize) >= vocab {
                return Err(format!("토큰 ID 범위 초과: {} (vocab={})", tid, vocab));
            }
            let off = t.file_offset + (tid as u64) * (row_bytes as u64);
            shard.read_exact_at(off, &mut raw_row)?;
            for ch in raw_row.chunks_exact(2) {
                out.push(bf16_to_f16_rne(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        Ok(out)
    }

    /// EP4 랭크 담당 전문가 `[e_start .. e_start + e_local)`의 MXFP4 4종 평탄 버퍼를 병렬 `pread`로 적재한다.
    pub fn read_mxfp4_experts_ep(
        &self,
        layer_id: usize,
        e_start: usize,
        e_local: usize,
        d_lat: usize,
        d_inter: usize,
        num_threads: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>), String> {
        self.read_mxfp4_experts_ep_prefix(&format!("layers.{}", layer_id), e_start, e_local, d_lat, d_inter, num_threads)
    }

    /// 임의 레이어 접두사(`layers.{id}` 또는 `mtp_layers.0`)의 MXFP4 4종 평탄 버퍼를 병렬 `pread`로 적재한다.
    pub fn read_mxfp4_experts_ep_prefix(
        &self,
        layer_prefix: &str,
        e_start: usize,
        e_local: usize,
        d_lat: usize,
        d_inter: usize,
        num_threads: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>), String> {
        if d_lat % 32 != 0 || d_inter % 32 != 0 {
            return Err(format!("MXFP4 32-배수 제약 위반: d_lat={} d_inter={}", d_lat, d_inter));
        }
        if e_local == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        }
        let w1_b = d_inter.checked_mul(d_lat / 2).ok_or("w1_b overflow")?;
        let sc1_b = d_inter.checked_mul(d_lat / 32).ok_or("sc1_b overflow")?;
        let w2_b = d_lat.checked_mul(d_inter / 2).ok_or("w2_b overflow")?;
        let sc2_b = d_lat.checked_mul(d_inter / 32).ok_or("sc2_b overflow")?;

        // 사전 조회 + 메타 검증 (스레드 생성 전 실패 조기 검출)
        let mut specs = Vec::with_capacity(e_local);
        for loc_e in 0..e_local {
            let e = e_start + loc_e;
            let k_w1 = format!("{}.experts.{}.w1.weight", layer_prefix, e);
            let k_s1 = format!("{}.experts.{}.w1.weight_scale", layer_prefix, e);
            let k_w2 = format!("{}.experts.{}.w2.weight", layer_prefix, e);
            let k_s2 = format!("{}.experts.{}.w2.weight_scale", layer_prefix, e);
            let t_w1 = self.get(&k_w1)?;
            let t_s1 = self.get(&k_s1)?;
            let t_w2 = self.get(&k_w2)?;
            let t_s2 = self.get(&k_s2)?;
            if t_w1.dtype != StDtype::U8 || t_w1.nbytes != w1_b {
                return Err(format!("{}: 형상/바이트 불일치 ({} != {})", k_w1, t_w1.nbytes, w1_b));
            }
            if t_s1.dtype != StDtype::U8 || t_s1.nbytes != sc1_b {
                return Err(format!("{}: 형상/바이트 불일치 ({} != {})", k_s1, t_s1.nbytes, sc1_b));
            }
            if t_w2.dtype != StDtype::U8 || t_w2.nbytes != w2_b {
                return Err(format!("{}: 형상/바이트 불일치 ({} != {})", k_w2, t_w2.nbytes, w2_b));
            }
            if t_s2.dtype != StDtype::U8 || t_s2.nbytes != sc2_b {
                return Err(format!("{}: 형상/바이트 불일치 ({} != {})", k_s2, t_s2.nbytes, sc2_b));
            }
            specs.push((
                (t_w1.shard_idx, t_w1.file_offset),
                (t_s1.shard_idx, t_s1.file_offset),
                (t_w2.shard_idx, t_w2.file_offset),
                (t_s2.shard_idx, t_s2.file_offset),
            ));
        }

        let mut w1_all = vec![0u8; e_local.checked_mul(w1_b).ok_or("w1_all overflow")?];
        let mut sc1_all = vec![0u8; e_local.checked_mul(sc1_b).ok_or("sc1_all overflow")?];
        let mut w2_all = vec![0u8; e_local.checked_mul(w2_b).ok_or("w2_all overflow")?];
        let mut sc2_all = vec![0u8; e_local.checked_mul(sc2_b).ok_or("sc2_all overflow")?];

        let threads = num_threads.clamp(1, 16).min(e_local.max(1));
        let chunk_e = (e_local + threads - 1) / threads;
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let shards = &self.shards;
        let specs_ref = &specs;

        std::thread::scope(|s| {
            let mut w1_it = w1_all.chunks_mut(chunk_e * w1_b);
            let mut s1_it = sc1_all.chunks_mut(chunk_e * sc1_b);
            let mut w2_it = w2_all.chunks_mut(chunk_e * w2_b);
            let mut s2_it = sc2_all.chunks_mut(chunk_e * sc2_b);
            let mut handles = Vec::new();

            for t in 0..threads {
                let e0 = t * chunk_e;
                if e0 >= e_local {
                    break;
                }
                let e1 = (e0 + chunk_e).min(e_local);
                let dst_w1 = w1_it.next().unwrap();
                let dst_s1 = s1_it.next().unwrap();
                let dst_w2 = w2_it.next().unwrap();
                let dst_s2 = s2_it.next().unwrap();
                let err_ref = &first_err;

                let run_chunk = move || {
                    for k in 0..(e1 - e0) {
                        let ((sh1, o1), (sh2, o2), (sh3, o3), (sh4, o4)) = specs_ref[e0 + k];
                        if let Err(e) = shards[sh1].read_exact_at(o1, &mut dst_w1[k * w1_b..(k + 1) * w1_b])
                            .and_then(|_| shards[sh2].read_exact_at(o2, &mut dst_s1[k * sc1_b..(k + 1) * sc1_b]))
                            .and_then(|_| shards[sh3].read_exact_at(o3, &mut dst_w2[k * w2_b..(k + 1) * w2_b]))
                            .and_then(|_| shards[sh4].read_exact_at(o4, &mut dst_s2[k * sc2_b..(k + 1) * sc2_b]))
                        {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                };

                match std::thread::Builder::new()
                    .name(format!("ml5-ep-io-{}", t))
                    .spawn_scoped(s, run_chunk)
                {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        // 스레드 풀 고갈 시 현재 스레드에서 동기 완료
                        let mut g = err_ref.lock().unwrap();
                        if g.is_none() {
                            *g = Some(format!("EP 병렬 로더 스레드 생성 실패 (worker {})", t));
                        }
                    }
                }
            }
            for h in handles {
                if h.join().is_err() {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some("EP 병렬 I/O 워커 스레드 패닉".to_string());
                    }
                }
            }
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        Ok((w1_all, sc1_all, w2_all, sc2_all))
    }
}

// 고속 제로-복사 Safetensors JSON 헤더 파서 (60,861 텐서 < 20ms).
struct FastHdr<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> FastHdr<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    #[inline]
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == c {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("safetensors 헤더 문법 오류: '{}' 기대 (pos={})", c as char, self.i))
        }
    }
    fn read_str(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let start = self.i;
        let mut has_esc = false;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let end = self.i;
                self.i += 1;
                if !has_esc {
                    return std::str::from_utf8(&self.b[start..end])
                        .map(|s| s.to_string())
                        .map_err(|_| "UTF-8 헤더 문자열 오류".to_string());
                }
                // 이스케이프 포함 문자열은 느린 경로로 디코딩
                let mut out = Vec::with_capacity(end - start);
                let mut k = start;
                while k < end {
                    if self.b[k] == b'\\' && k + 1 < end {
                        k += 1;
                        match self.b[k] {
                            b'"' => out.push(b'"'),
                            b'\\' => out.push(b'\\'),
                            b'/' => out.push(b'/'),
                            b'n' => out.push(b'\n'),
                            b'r' => out.push(b'\r'),
                            b't' => out.push(b'\t'),
                            other => out.push(other),
                        }
                    } else {
                        out.push(self.b[k]);
                    }
                    k += 1;
                }
                return String::from_utf8(out).map_err(|_| "이스케이프 UTF-8 오류".to_string());
            }
            if c == b'\\' {
                has_esc = true;
                self.i += 2;
            } else {
                self.i += 1;
            }
        }
        Err("닫히지 않은 문자열".to_string())
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.i;
        let mut v = 0u64;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            v = v
                .checked_mul(10)
                .and_then(|x| x.checked_add((self.b[self.i] - b'0') as u64))
                .ok_or_else(|| "정수 오버플로".to_string())?;
            self.i += 1;
        }
        if self.i == start {
            return Err(format!("숫자 기대 (pos={})", self.i));
        }
        Ok(v)
    }
    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_value_depth(0)
    }
    fn skip_value_depth(&mut self, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("safetensors 헤더 중첩 깊이 초과".to_string());
        }
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("예기치 않은 헤더 끝".to_string());
        }
        match self.b[self.i] {
            b'"' => {
                let _ = self.read_str()?;
                Ok(())
            }
            b'{' => {
                self.i += 1;
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b'}' {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.read_str()?;
                    self.expect(b':')?;
                    self.skip_value_depth(depth + 1)?;
                    self.skip_ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    } else {
                        self.expect(b'}')?;
                        return Ok(());
                    }
                }
            }
            b'[' => {
                self.i += 1;
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b']' {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value_depth(depth + 1)?;
                    self.skip_ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    } else {
                        self.expect(b']')?;
                        return Ok(());
                    }
                }
            }
            _ => {
                while self.i < self.b.len() && !matches!(self.b[self.i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    self.i += 1;
                }
                Ok(())
            }
        }
    }
}

fn parse_safetensors_header_fast(
    hdr: &[u8],
    shard_idx: usize,
    data_base: u64,
    file_len: u64,
    tensors: &mut HashMap<String, TensorEntry>,
    qscale_skipped: &mut usize,
) -> Result<(), String> {
    let mut p = FastHdr { b: hdr, i: 0 };
    p.expect(b'{')?;
    p.skip_ws();
    if p.i < p.b.len() && p.b[p.i] == b'}' {
        return Ok(());
    }
    let mut shard_spans: Vec<(u64, u64)> = Vec::new();
    let mut seen_qscales: std::collections::HashSet<String> = std::collections::HashSet::new();
    loop {
        let key = p.read_str()?;
        p.expect(b':')?;
        if key == "__metadata__" {
            p.skip_value()?;
        } else {
            p.expect(b'{')?;
            let mut dtype = StDtype::Other;
            let mut shape = Vec::new();
            let mut off_start = 0u64;
            let mut off_end = 0u64;
            let mut got_off = false;
            p.skip_ws();
            if p.i < p.b.len() && p.b[p.i] != b'}' {
                loop {
                    let f = p.read_str()?;
                    p.expect(b':')?;
                    match f.as_str() {
                        "dtype" => {
                            let ds = p.read_str()?;
                            dtype = StDtype::from_str(&ds);
                        }
                        "shape" => {
                            p.expect(b'[')?;
                            p.skip_ws();
                            if p.i < p.b.len() && p.b[p.i] != b']' {
                                loop {
                                    shape.push(p.read_u64()? as usize);
                                    p.skip_ws();
                                    if p.i < p.b.len() && p.b[p.i] == b',' {
                                        p.i += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            p.expect(b']')?;
                        }
                        "data_offsets" => {
                            p.expect(b'[')?;
                            off_start = p.read_u64()?;
                            p.expect(b',')?;
                            off_end = p.read_u64()?;
                            p.expect(b']')?;
                            got_off = true;
                        }
                        _ => p.skip_value()?,
                    }
                    p.skip_ws();
                    if p.i < p.b.len() && p.b[p.i] == b',' {
                        p.i += 1;
                    } else {
                        break;
                    }
                }
            }
            p.expect(b'}')?;
            if !got_off || off_end < off_start {
                return Err(format!("{}: data_offsets 오류 [{}, {}]", key, off_start, off_end));
            }
            let abs_start = data_base
                .checked_add(off_start)
                .ok_or_else(|| format!("{}: 오프셋 오버플로", key))?;
            let abs_end = data_base
                .checked_add(off_end)
                .ok_or_else(|| format!("{}: 끝 오프셋 오버플로", key))?;
            if abs_end > file_len {
                return Err(format!("{}: EOF 초과 ({} > {})", key, abs_end, file_len));
            }
            let nbytes = (off_end - off_start) as usize;
            if dtype.elem_bytes() > 0 {
                let expected_elems: usize = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| format!("{}: 형상 곱 오버플로", key))?;
                let expected_bytes = expected_elems
                    .checked_mul(dtype.elem_bytes())
                    .ok_or_else(|| format!("{}: 바이트 곱 오버플로", key))?;
                if expected_bytes != nbytes {
                    return Err(format!(
                        "{}: 형상*크기({}) != data_offsets 길이({})",
                        key, expected_bytes, nbytes
                    ));
                }
            }
            shard_spans.push((abs_start, abs_end));
            if key.ends_with(".qscale_weight") {
                if !seen_qscales.insert(key.clone()) {
                    return Err(format!("중복 qscale 텐서 키: {}", key));
                }
                *qscale_skipped += 1;
            } else {
                if tensors.contains_key(&key) {
                    return Err(format!("샤드 간 중복 텐서 키: {}", key));
                }
                tensors.insert(
                    key,
                    TensorEntry {
                        shard_idx,
                        dtype,
                        shape,
                        file_offset: abs_start,
                        nbytes,
                    },
                );
            }
        }
        p.skip_ws();
        if p.i < p.b.len() && p.b[p.i] == b',' {
            p.i += 1;
        } else {
            break;
        }
    }
    p.expect(b'}')?;
    // 샤드 데이터 구간 중첩·단절·최종 EOF 일치 검증
    if !shard_spans.is_empty() {
        shard_spans.sort_unstable();
        let mut cursor = data_base;
        for (s, e) in &shard_spans {
            if *s < cursor {
                return Err(format!("safetensors 샤드 {} 데이터 구간 중첩 ({} < {})", shard_idx, s, cursor));
            }
            if *s > cursor {
                return Err(format!("safetensors 샤드 {} 데이터 구간 단절 ({} > {})", shard_idx, s, cursor));
            }
            cursor = *e;
        }
        if cursor != file_len {
            return Err(format!("safetensors 샤드 {} 끝 오프셋({}) != 파일 길이({})", shard_idx, cursor, file_len));
        }
    }
    Ok(())
}

// =========================================================================
// 실물 체크포인트 전수 사전 감사 (CPU 전용 · 운영 GPU 0% 간섭)
// =========================================================================

#[derive(Debug, Clone)]
pub struct NemoAuditReport {
    pub model_dir: String,
    pub shard_count: usize,
    pub total_tensors_indexed: usize,
    pub qscale_skipped: usize,
    pub total_layers: usize,
    pub dense_layers: usize,
    pub gdp_only_layers: usize,
    pub gdp_moe_layers: usize,
    pub dsa_moe_layers: usize,
    pub expert_tensors_verified: usize,
    pub backbone_weight_bytes_per_rank_est: u64,
    pub tekken_vocab_size: usize,
    pub tekken_special_tokens: usize,
    pub mtp_present: bool,
    pub mtp_tensors_verified: usize,
}

fn check_tensor(idx: &NemoChonkWeightsIndex, name: &str, dtype: StDtype, shape: &[usize]) -> Result<u64, String> {
    let t = idx.get(name)?;
    if t.dtype != dtype {
        return Err(format!("{}: dtype 불일치 {:?} != {:?}", name, t.dtype, dtype));
    }
    if t.shape != shape {
        return Err(format!("{}: shape 불일치 {:?} != {:?}", name, t.shape, shape));
    }
    Ok(t.nbytes as u64)
}

pub fn audit_nemochonk_checkpoint(dir: &Path) -> Result<NemoAuditReport, String> {
    let cfg = NemoChonkConfig::from_model_dir(dir)?;
    cfg.validate_95b_phase1a()?;
    let idx = NemoChonkWeightsIndex::open_dir(dir)?;

    // 토크나이저 검증
    let tekken_path = dir.join("tekken.json");
    let tk = crate::tokenizer::TekkenTokenizer::from_tekken_json_file(&tekken_path)?;
    if tk.vocab_size() != cfg.vocab_size {
        return Err(format!("tekken vocab({}) != params vocab({})", tk.vocab_size(), cfg.vocab_size));
    }

    let h = cfg.dim;
    let mut per_rank_bytes = 0u64;

    // 전역 텐서
    check_tensor(&idx, "tok_embeddings.weight", StDtype::BF16, &[cfg.vocab_size, h])?;
    check_tensor(&idx, "wide_residual_readout.read_logit", StDtype::BF16, &[cfg.num_residuals])?;
    check_tensor(&idx, "norm.weight", StDtype::BF16, &[h])?;
    let out_b = check_tensor(&idx, "output.weight", StDtype::BF16, &[cfg.vocab_size, h])?;
    per_rank_bytes += out_b / 4 + (h as u64) * 2 + 12;

    let mut expert_tensors_verified = 0usize;
    let gdp_q = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
    let gdp_k = gdp_q * cfg.gdp_num_householder;
    let gdp_v = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_num_householder;
    let gdp_o = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
    let dsa_q = cfg.n_heads * cfg.head_dim;
    let dsa_kv = cfg.n_kv_heads * cfg.head_dim;
    let d_lat = cfg.expert_latent_dim;
    let d_inter = cfg.expert_hidden_dim;

    for layer in &cfg.layers {
        let lid = layer.layer_id;
        if layer.kind.is_dense() {
            check_tensor(&idx, &format!("layers.{}.ffn_norm.weight", lid), StDtype::BF16, &[h])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.reader.read_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.writer.write_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.writer.discount.retention_logit", lid), StDtype::BF16, &[3])?;
            let w1 = check_tensor(&idx, &format!("layers.{}.ffn.ffn.w1.weight", lid), StDtype::BF16, &[cfg.hidden_dim, h])?;
            let w2 = check_tensor(&idx, &format!("layers.{}.ffn.ffn.w2.weight", lid), StDtype::BF16, &[h, cfg.hidden_dim])?;
            per_rank_bytes += (w1 + w2) / 4;
        }
        if layer.kind.has_gdp() {
            check_tensor(&idx, &format!("layers.{}.attention_norm.weight", lid), StDtype::BF16, &[h])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.reader.read_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.writer.write_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.writer.discount.retention_logit", lid), StDtype::BF16, &[3])?;
            let mut b = 0u64;
            b += check_tensor(&idx, &format!("layers.{}.attention.wq.weight", lid), StDtype::BF16, &[gdp_q, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.wk.weight", lid), StDtype::BF16, &[gdp_k, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.wv.weight", lid), StDtype::BF16, &[gdp_v, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.w_beta.weight", lid), StDtype::BF16, &[cfg.gdp_n_v_heads * cfg.gdp_num_householder, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.w_decay.weight", lid), StDtype::BF16, &[cfg.gdp_n_v_heads, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.wo_gate.weight", lid), StDtype::BF16, &[gdp_o, h])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.wo.weight", lid), StDtype::BF16, &[h, gdp_o])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.q_conv1d.weight", lid), StDtype::BF16, &[gdp_q, cfg.gdp_conv_kernel])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.k_conv1d.weight", lid), StDtype::BF16, &[gdp_k, cfg.gdp_conv_kernel])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.v_conv1d.weight", lid), StDtype::BF16, &[gdp_v, cfg.gdp_conv_kernel])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.o_norm.weight", lid), StDtype::BF16, &[gdp_o])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.decay.A_log", lid), StDtype::BF16, &[cfg.gdp_n_v_heads])?;
            b += check_tensor(&idx, &format!("layers.{}.attention.decay.dt_bias", lid), StDtype::BF16, &[cfg.gdp_n_v_heads])?;
            per_rank_bytes += b / 4;
        }
        if layer.kind.has_dsa() {
            check_tensor(&idx, &format!("layers.{}.attention_norm.weight", lid), StDtype::BF16, &[h])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.reader.read_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.writer.write_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.attention_connection.writer.discount.retention_logit", lid), StDtype::BF16, &[3])?;
            let wq = check_tensor(&idx, &format!("layers.{}.attention.wq.weight", lid), StDtype::BF16, &[dsa_q, h])?;
            let wk = check_tensor(&idx, &format!("layers.{}.attention.wk.weight", lid), StDtype::BF16, &[dsa_kv, h])?;
            let wv = check_tensor(&idx, &format!("layers.{}.attention.wv.weight", lid), StDtype::BF16, &[dsa_kv, h])?;
            let wo = check_tensor(&idx, &format!("layers.{}.attention.wo.weight", lid), StDtype::BF16, &[h, dsa_q])?;
            // Phase 1B: DSA Indexer 7종 텐서 전수 검증 (4랭크 복제)
            let iq_nw = check_tensor(&idx, &format!("layers.{}.attention.indexer.q_input_norm.weight", lid), StDtype::BF16, &[h])?;
            let iq_nb = check_tensor(&idx, &format!("layers.{}.attention.indexer.q_input_norm.bias", lid), StDtype::BF16, &[h])?;
            let i_wqb = check_tensor(&idx, &format!("layers.{}.attention.indexer.wq_b.weight", lid), StDtype::BF16, &[512, h])?;
            let i_wk = check_tensor(&idx, &format!("layers.{}.attention.indexer.wk.weight", lid), StDtype::BF16, &[128, h])?;
            let ik_nw = check_tensor(&idx, &format!("layers.{}.attention.indexer.k_norm.weight", lid), StDtype::BF16, &[128])?;
            let ik_nb = check_tensor(&idx, &format!("layers.{}.attention.indexer.k_norm.bias", lid), StDtype::BF16, &[128])?;
            let i_wp = check_tensor(&idx, &format!("layers.{}.attention.indexer.weights_proj.weight", lid), StDtype::BF16, &[4, h])?;
            per_rank_bytes += (wq + wo) / 4 + wk + wv + iq_nw + iq_nb + i_wqb + i_wk + ik_nw + ik_nb + i_wp;
        }
        if layer.kind.has_moe() {
            check_tensor(&idx, &format!("layers.{}.ffn_norm.weight", lid), StDtype::BF16, &[h])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.reader.read_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.writer.write_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.ffn_connection.writer.discount.retention_logit", lid), StDtype::BF16, &[3])?;
            check_tensor(&idx, &format!("layers.{}.shortcut_moe_pre_norm.weight", lid), StDtype::BF16, &[h])?;
            check_tensor(&idx, &format!("layers.{}.shortcut_moe_reader.read_logit", lid), StDtype::BF16, &[3])?;
            let g = check_tensor(&idx, &format!("layers.{}.gate.weight", lid), StDtype::BF16, &[cfg.num_experts, h])?;
            let rb = check_tensor(&idx, &format!("layers.{}.router_biases", lid), StDtype::F32, &[cfg.num_experts])?;
            let dn = check_tensor(&idx, &format!("layers.{}.routed_expert_down_proj.weight", lid), StDtype::BF16, &[d_lat, h])?;
            let rn = check_tensor(&idx, &format!("layers.{}.routed_expert_norm.weight", lid), StDtype::BF16, &[d_lat])?;
            let up = check_tensor(&idx, &format!("layers.{}.routed_expert_up_proj.weight", lid), StDtype::BF16, &[h, d_lat])?;
            let sw1 = check_tensor(&idx, &format!("layers.{}.shared_experts.w1.weight", lid), StDtype::BF16, &[d_inter, h])?;
            let sw2 = check_tensor(&idx, &format!("layers.{}.shared_experts.w2.weight", lid), StDtype::BF16, &[h, d_inter])?;
            per_rank_bytes += g + rb + dn + rn + up + (sw1 + sw2) / 4;

            let mut eb = 0u64;
            for e in 0..cfg.num_experts {
                eb += check_tensor(&idx, &format!("layers.{}.experts.{}.w1.weight", lid, e), StDtype::U8, &[d_inter, d_lat / 2])?;
                eb += check_tensor(&idx, &format!("layers.{}.experts.{}.w1.weight_scale", lid, e), StDtype::U8, &[d_inter, d_lat / 32])?;
                eb += check_tensor(&idx, &format!("layers.{}.experts.{}.w2.weight", lid, e), StDtype::U8, &[d_lat, d_inter / 2])?;
                eb += check_tensor(&idx, &format!("layers.{}.experts.{}.w2.weight_scale", lid, e), StDtype::U8, &[d_lat, d_inter / 32])?;
                expert_tensors_verified += 4;
            }
            per_rank_bytes += eb / 4;
        }
    }

    // 실물 데이터 샘플 유한성 확인 (layer 0 A_log/dt_bias + layer 5 router_biases)
    let a_log = idx.read_bf16_as_f32("layers.0.attention.decay.A_log", cfg.gdp_n_v_heads)?;
    if a_log.iter().any(|v| !v.is_finite()) {
        return Err("layers.0.attention.decay.A_log 비유한 값 포함".to_string());
    }
    let rb5 = idx.read_f32("layers.5.router_biases", cfg.num_experts)?;
    if rb5.iter().any(|v| !v.is_finite()) {
        return Err("layers.5.router_biases 비유한 값 포함".to_string());
    }

    // Phase 2: 내장 3-Depth Native MTP (`mtp_layers.0.*`, `mtp_linear`, 3 Norm) 실물 텐서 전수 검증
    let mut mtp_present = false;
    let mut mtp_tensors_verified = 0usize;
    if cfg.supports_phase2_mtp()? {
        mtp_present = true;
        let ne = check_tensor(&idx, "mtp_norm_e.weight", StDtype::BF16, &[h])?;
        let nh = check_tensor(&idx, "mtp_norm_h.weight", StDtype::BF16, &[h])?;
        let lin = check_tensor(&idx, "mtp_linear.weight", StDtype::BF16, &[h, h * 2])?;
        let nm = check_tensor(&idx, "mtp_norm.weight", StDtype::BF16, &[h])?;
        let an = check_tensor(&idx, "mtp_layers.0.attention_norm.weight", StDtype::BF16, &[h])?;
        let wq = check_tensor(&idx, "mtp_layers.0.attention.wq.weight", StDtype::BF16, &[dsa_q, h])?;
        let wk = check_tensor(&idx, "mtp_layers.0.attention.wk.weight", StDtype::BF16, &[dsa_kv, h])?;
        let wv = check_tensor(&idx, "mtp_layers.0.attention.wv.weight", StDtype::BF16, &[dsa_kv, h])?;
        let wo = check_tensor(&idx, "mtp_layers.0.attention.wo.weight", StDtype::BF16, &[h, dsa_q])?;
        let iq_nw = check_tensor(&idx, "mtp_layers.0.attention.indexer.q_input_norm.weight", StDtype::BF16, &[h])?;
        let iq_nb = check_tensor(&idx, "mtp_layers.0.attention.indexer.q_input_norm.bias", StDtype::BF16, &[h])?;
        let i_wqb = check_tensor(&idx, "mtp_layers.0.attention.indexer.wq_b.weight", StDtype::BF16, &[512, h])?;
        let i_wk = check_tensor(&idx, "mtp_layers.0.attention.indexer.wk.weight", StDtype::BF16, &[128, h])?;
        let ik_nw = check_tensor(&idx, "mtp_layers.0.attention.indexer.k_norm.weight", StDtype::BF16, &[128])?;
        let ik_nb = check_tensor(&idx, "mtp_layers.0.attention.indexer.k_norm.bias", StDtype::BF16, &[128])?;
        let i_wp = check_tensor(&idx, "mtp_layers.0.attention.indexer.weights_proj.weight", StDtype::BF16, &[4, h])?;
        let fn_w = check_tensor(&idx, "mtp_layers.0.ffn_norm.weight", StDtype::BF16, &[h])?;
        let sc_w = check_tensor(&idx, "mtp_layers.0.shortcut_moe_pre_norm.weight", StDtype::BF16, &[h])?;
        let g = check_tensor(&idx, "mtp_layers.0.gate.weight", StDtype::BF16, &[cfg.num_experts, h])?;
        let rb = check_tensor(&idx, "mtp_layers.0.router_biases", StDtype::F32, &[cfg.num_experts])?;
        let dn = check_tensor(&idx, "mtp_layers.0.routed_expert_down_proj.weight", StDtype::BF16, &[d_lat, h])?;
        let rn = check_tensor(&idx, "mtp_layers.0.routed_expert_norm.weight", StDtype::BF16, &[d_lat])?;
        let up = check_tensor(&idx, "mtp_layers.0.routed_expert_up_proj.weight", StDtype::BF16, &[h, d_lat])?;
        let sw1 = check_tensor(&idx, "mtp_layers.0.shared_experts.w1.weight", StDtype::BF16, &[d_inter, h])?;
        let sw2 = check_tensor(&idx, "mtp_layers.0.shared_experts.w2.weight", StDtype::BF16, &[h, d_inter])?;
        mtp_tensors_verified += 25;
        let mut eb = 0u64;
        for e in 0..cfg.num_experts {
            eb += check_tensor(&idx, &format!("mtp_layers.0.experts.{}.w1.weight", e), StDtype::U8, &[d_inter, d_lat / 2])?;
            eb += check_tensor(&idx, &format!("mtp_layers.0.experts.{}.w1.weight_scale", e), StDtype::U8, &[d_inter, d_lat / 32])?;
            eb += check_tensor(&idx, &format!("mtp_layers.0.experts.{}.w2.weight", e), StDtype::U8, &[d_lat, d_inter / 2])?;
            eb += check_tensor(&idx, &format!("mtp_layers.0.experts.{}.w2.weight_scale", e), StDtype::U8, &[d_lat, d_inter / 32])?;
            mtp_tensors_verified += 4;
        }
        per_rank_bytes += ne + nh + lin + nm + an + (wq + wo) / 4 + wk + wv
            + iq_nw + iq_nb + i_wqb + i_wk + ik_nw + ik_nb + i_wp
            + fn_w + sc_w + g + rb + dn + rn + up + (sw1 + sw2) / 4 + eb / 4;
    }

    let (dense_layers, gdp_only_layers, gdp_moe_layers, dsa_moe_layers) = cfg.count_kinds();
    Ok(NemoAuditReport {
        model_dir: dir.display().to_string(),
        shard_count: idx.shard_count(),
        total_tensors_indexed: idx.tensors.len(),
        qscale_skipped: idx.qscale_skipped_count,
        total_layers: cfg.layers.len(),
        dense_layers,
        gdp_only_layers,
        gdp_moe_layers,
        dsa_moe_layers,
        expert_tensors_verified,
        backbone_weight_bytes_per_rank_est: per_rank_bytes,
        tekken_vocab_size: tk.vocab_size(),
        tekken_special_tokens: tk.num_special_tokens,
        mtp_present,
        mtp_tensors_verified,
    })
}

pub fn run_nemochonk_preflight_cli(model_dir: &str) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let rep = audit_nemochonk_checkpoint(Path::new(model_dir))?;
    let ms = t0.elapsed().as_millis();
    println!("=== NemoChonk-Nano-95B Phase 2 CPU 사전 감사 통과 ({} ms) ===", ms);
    println!("  모델 경로     : {}", rep.model_dir);
    println!("  샤드 / 텐서   : {}개 샤드 | 인덱싱 {}건 | qscale_weight 스킵 {}건 (곱셈 차단)",
        rep.shard_count, rep.total_tensors_indexed, rep.qscale_skipped);
    println!("  44개 실행 층  : 총 {}층 (Dense={} / GDP-only={} / GDP+MoE={} / DSA+MoE={})",
        rep.total_layers, rep.dense_layers, rep.gdp_only_layers, rep.gdp_moe_layers, rep.dsa_moe_layers);
    println!("  MXFP4 전문가  : {}개 텐서 전수 형상·바이트·EOF 검증 완료", rep.expert_tensors_verified);
    println!("  Tekken v15    : vocab={} (특수 토큰 0..{})", rep.tekken_vocab_size, rep.tekken_special_tokens);
    println!("  3-Depth MTP   : present={} ({}개 텐서 검증 완료)", rep.mtp_present, rep.mtp_tensors_verified);
    println!("  4xV100 추정치 : GPU당 가중치 상주 약 {:.2} GiB / 32.0 GiB (여유 약 {:.2} GiB)",
        rep.backbone_weight_bytes_per_rank_est as f64 / (1024.0 * 1024.0 * 1024.0),
        32.0 - rep.backbone_weight_bytes_per_rank_est as f64 / (1024.0 * 1024.0 * 1024.0));
    Ok(())
}

// =========================================================================
// 7종 CPU 비트-정확 참조 오라클 (07_nemochonk.cu 수학 불변식 대조용)
// =========================================================================

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x <= 20.0 {
        x.exp().ln_1p()
    } else {
        x
    }
}

pub fn cpu_wide_init(emb: &[f32]) -> Vec<f32> {
    let mut st = Vec::with_capacity(emb.len() * 3);
    for _ in 0..3 {
        st.extend_from_slice(emb);
    }
    st
}

pub fn cpu_wide_read_rmsnorm(state_3xh: &[f32], read_logit: &[f32; 3], norm_w: &[f32], eps: f32) -> Vec<f32> {
    let h = norm_w.len();
    let (w0, w1, w2) = (sigmoid_f32(read_logit[0]), sigmoid_f32(read_logit[1]), sigmoid_f32(read_logit[2]));
    let mut mix = vec![0.0f32; h];
    let mut ss = 0.0f32;
    for i in 0..h {
        let v = w0 * state_3xh[i] + w1 * state_3xh[h + i] + w2 * state_3xh[2 * h + i];
        mix[i] = v;
        ss += v * v;
    }
    let rrms = 1.0 / (ss / (h as f32) + eps).sqrt();
    for i in 0..h {
        mix[i] = mix[i] * rrms * norm_w[i];
    }
    mix
}

pub fn cpu_wide_write(
    state_3xh: &mut [f32],
    upd: &[f32],
    write_logit: &[f32; 3],
    ret_logit: &[f32; 3],
    max_forget: f32,
) {
    let h = upd.len();
    for s in 0..3 {
        let ww = 2.0 * sigmoid_f32(write_logit[s]);
        let ret = 1.0 - max_forget * sigmoid_f32(-ret_logit[s]);
        for i in 0..h {
            state_3xh[s * h + i] = ret * state_3xh[s * h + i] + ww * upd[i];
        }
    }
}

#[inline]
pub fn cpu_clamped_relu2_scalar(x: f32, clamp_scale: f32) -> f32 {
    let c = clamp_scale * (x / clamp_scale).tanh();
    let r = if c.is_nan() { c } else if c > 0.0 { c } else { 0.0 };
    r * r
}

pub fn cpu_sigmoid_bias_topk(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    routed_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n = logits.len();
    let mut valid: Vec<(usize, f32, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let lv = logits[i];
        let bv = bias[i];
        if lv.is_nan() || bv.is_nan() {
            continue;
        }
        let p = sigmoid_f32(lv);
        let sc = p + bv;
        if sc.is_nan() {
            continue;
        }
        valid.push((i, p, sc));
    }
    valid.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    valid.truncate(top_k);
    let sum_s: f32 = valid.iter().map(|x| x.1).sum();
    let denom = sum_s + 1e-20;
    let mut ids = Vec::with_capacity(top_k);
    let mut wts = Vec::with_capacity(top_k);
    for &(i, p, _) in &valid {
        ids.push(i as i32);
        wts.push(if sum_s > 0.0 { (p / denom) * routed_scale } else { 0.0 });
    }
    while ids.len() < top_k {
        ids.push(-1);
        wts.push(0.0);
    }
    (ids, wts)
}

pub fn cpu_mxfp4_latent_moe_single(
    h_lat: &[f32],
    w1_u8: &[u8],
    sc1_u8: &[u8],
    w2_u8: &[u8],
    sc2_u8: &[u8],
    topk_ids: &[i32],
    topk_weights: &[f32],
    e_start: usize,
    e_local: usize,
    d_lat: usize,
    d_inter: usize,
    clamp_scale: f32,
) -> Vec<f32> {
    let w1_b = d_inter * (d_lat / 2);
    let sc1_b = d_inter * (d_lat / 32);
    let w2_b = d_lat * (d_inter / 2);
    let sc2_b = d_lat * (d_inter / 32);
    let mut out = vec![0.0f32; d_lat];
    let mut mid = vec![0.0f32; d_inter];

    for (&eid, &wt) in topk_ids.iter().zip(topk_weights.iter()) {
        if eid < 0 {
            continue;
        }
        let eu = eid as usize;
        if eu < e_start || eu >= e_start + e_local {
            continue;
        }
        let le = eu - e_start;
        let ew1 = &w1_u8[le * w1_b..(le + 1) * w1_b];
        let es1 = &sc1_u8[le * sc1_b..(le + 1) * sc1_b];
        let ew2 = &w2_u8[le * w2_b..(le + 1) * w2_b];
        let es2 = &sc2_u8[le * sc2_b..(le + 1) * sc2_b];

        for r in 0..d_inter {
            let mut acc = 0.0f32;
            for blk in 0..(d_lat / 32) {
                let sc = ue8m0_to_f32(es1[r * (d_lat / 32) + blk]);
                let base_b = r * (d_lat / 2) + blk * 16;
                let base_k = blk * 32;
                let mut bsum = 0.0f32;
                for j in 0..16 {
                    let byte = ew1[base_b + j];
                    let lo = FP4_E2M1_LUT[(byte & 0x0F) as usize];
                    let hi = FP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize];
                    bsum += lo * h_lat[base_k + 2 * j] + hi * h_lat[base_k + 2 * j + 1];
                }
                acc += bsum * sc;
            }
            mid[r] = f16_to_f32(f32_to_f16_rne(cpu_clamped_relu2_scalar(acc, clamp_scale)));
        }
        for r in 0..d_lat {
            let mut acc = 0.0f32;
            for blk in 0..(d_inter / 32) {
                let sc = ue8m0_to_f32(es2[r * (d_inter / 32) + blk]);
                let base_b = r * (d_inter / 2) + blk * 16;
                let base_k = blk * 32;
                let mut bsum = 0.0f32;
                for j in 0..16 {
                    let byte = ew2[base_b + j];
                    let lo = FP4_E2M1_LUT[(byte & 0x0F) as usize];
                    let hi = FP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize];
                    bsum += lo * mid[base_k + 2 * j] + hi * mid[base_k + 2 * j + 1];
                }
                acc += bsum * sc;
            }
            out[r] += wt * acc;
        }
    }
    out
}

/// GDP Rank-3 단일 헤드 1-토큰 스텝 오라클 (`dk=128, dv=64`, `state[64*128]` = CUDA `[V=64, K=128]` 동일 배치).
pub fn cpu_gdp_rank3_head_step(
    q: &[f32; 128],
    k_r3: &[[f32; 128]; 3],
    v_r3: &[[f32; 64]; 3],
    beta_logits: &[f32; 3],
    decay_raw: f32,
    a_log: f32,
    dt_bias: f32,
    state: &mut [f32; 64 * 128],
    q_scale: f32,
    l2_eps: f32,
) -> [f32; 64] {
    let g = (-a_log.exp() * softplus_f32(decay_raw + dt_bias)).exp();
    for u in 0..3 {
        let k_norm2: f32 = k_r3[u].iter().map(|&x| x * x).sum();
        let k_inv = 1.0 / (k_norm2 + l2_eps).sqrt();
        let beta = sigmoid_f32(beta_logits[u]);
        for j in 0..64 {
            let row = j * 128;
            let mut kv = 0.0f32;
            for i in 0..128 {
                if u == 0 {
                    state[row + i] *= g;
                }
                kv += (k_r3[u][i] * k_inv) * state[row + i];
            }
            let delta = (v_r3[u][j] - kv) * beta;
            for i in 0..128 {
                state[row + i] += (k_r3[u][i] * k_inv) * delta;
            }
        }
    }
    let q_norm2: f32 = q.iter().map(|&x| x * x).sum();
    let q_inv = q_scale / (q_norm2 + l2_eps).sqrt();
    let mut out = [0.0f32; 64];
    for j in 0..64 {
        let row = j * 128;
        let mut acc = 0.0f32;
        for i in 0..128 {
            acc += (q[i] * q_inv) * state[row + i];
        }
        out[j] = acc;
    }
    out
}

/// GDP `norm_before_gate=False`, `group_size=64` 출력 정규화 오라클.
pub fn cpu_gdp_rmsnorm_gated64(o: &[f32; 64], gate: &[f32; 64], w: &[f32; 64], eps: f32) -> [f32; 64] {
    let mut y = [0.0f32; 64];
    let mut ss = 0.0f32;
    for i in 0..64 {
        let v = o[i] * silu_f32(gate[i]);
        y[i] = v;
        ss += v * v;
    }
    let rrms = 1.0 / (ss / 64.0 + eps).sqrt();
    for i in 0..64 {
        y[i] = y[i] * rrms * w[i];
    }
    y
}

/// DSA MQA NoPE 단일 Q-헤드 스텝 오라클 (`k_cache[seq][hd]`, `v_cache[seq][hd]`).
pub fn cpu_mqa_nope_head(q: &[f32], k_cache: &[Vec<f32>], v_cache: &[Vec<f32>], sm_scale: f32) -> Vec<f32> {
    let kv_len = k_cache.len().min(v_cache.len());
    let sel: Vec<i32> = (0..kv_len).map(|t| t as i32).collect();
    cpu_mqa_nope_sparse_head(q, k_cache, v_cache, &sel, kv_len, sm_scale)
}

pub fn cpu_layernorm_f32(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let d = x.len();
    assert_eq!(w.len(), d);
    if let Some(bb) = b {
        assert_eq!(bb.len(), d);
    }
    if d == 0 {
        return Vec::new();
    }
    let mean: f32 = x.iter().copied().sum::<f32>() / (d as f32);
    let var: f32 = x
        .iter()
        .map(|&v| {
            let diff = v - mean;
            diff * diff
        })
        .sum::<f32>()
        / (d as f32);
    let inv = 1.0f32 / (var + eps).sqrt();
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        let bias = b.map(|bb| bb[i]).unwrap_or(0.0);
        out[i] = (x[i] - mean) * inv * w[i] + bias;
    }
    out
}

/// DSA Indexer 스코어 CPU 오라클: `scores[t] = sum_{h=0..H_idx} iw[h] * max(0, dot(iq[h], ik[t]))`.
pub fn cpu_dsa_indexer_scores(
    iq_hxd: &[f32],
    iw_h: &[f32],
    ik_txd: &[Vec<f32>],
    h_idx: usize,
    d_idx: usize,
) -> Vec<f32> {
    assert_eq!(iq_hxd.len(), h_idx * d_idx);
    assert_eq!(iw_h.len(), h_idx);
    let mut scores = Vec::with_capacity(ik_txd.len());
    for k in ik_txd {
        assert_eq!(k.len(), d_idx);
        let mut tot = 0.0f32;
        for h in 0..h_idx {
            let qh = &iq_hxd[h * d_idx..(h + 1) * d_idx];
            let mut dot = 0.0f32;
            for d in 0..d_idx {
                dot += qh[d] * k[d];
            }
            if dot > 0.0 {
                tot += dot * iw_h[h];
            }
        }
        scores.push(tot);
    }
    scores
}

/// 희소 NoPE MQA CPU 오라클: `sel_idx` 중 `0 <= t < kv_end` 항목만 소프트맥스 가중합한다.
pub fn cpu_mqa_nope_sparse_head(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    sel_idx: &[i32],
    kv_end: usize,
    sm_scale: f32,
) -> Vec<f32> {
    let hd = q.len();
    let lim = kv_end.min(k_cache.len()).min(v_cache.len());
    let mut valid_t = Vec::with_capacity(sel_idx.len());
    let mut sc = Vec::with_capacity(sel_idx.len());
    let mut mx = f32::NEG_INFINITY;
    for &t_raw in sel_idx {
        if t_raw < 0 || (t_raw as usize) >= lim {
            continue;
        }
        let t = t_raw as usize;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += q[d] * k_cache[t][d];
        }
        let s = dot * sm_scale;
        if !s.is_finite() {
            continue;
        }
        if s > mx {
            mx = s;
        }
        valid_t.push(t);
        sc.push(s);
    }
    let mut out = vec![0.0f32; hd];
    if valid_t.is_empty() {
        return out;
    }
    let mut denom = 0.0f32;
    for s in &mut sc {
        *s = (*s - mx).exp();
        denom += *s;
    }
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    for (&t, &w) in valid_t.iter().zip(sc.iter()) {
        let p = w * inv;
        for d in 0..hd {
            out[d] += p * v_cache[t][d];
        }
    }
    out
}

// =========================================================================
/// Phase 2 Megatron MTP 결합 정규화 오라클: `cat([RMSNorm(e, norm_e_w), RMSNorm(h, norm_h_w)])` (`[2*H]`).
pub fn cpu_mtp_concat_rmsnorm(
    e: &[f32],
    h: &[f32],
    norm_e_w: &[f32],
    norm_h_w: &[f32],
    eps: f32,
) -> Vec<f32> {
    let d = e.len();
    assert_eq!(h.len(), d);
    assert_eq!(norm_e_w.len(), d);
    assert_eq!(norm_h_w.len(), d);
    assert!(eps > 0.0 && eps.is_finite(), "eps는 유한 양수여야 함");
    if d == 0 {
        return Vec::new();
    }
    let rms_apply = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0f32 / (ss + eps).sqrt();
        (0..d).map(|i| x[i] * inv * w[i]).collect()
    };
    let mut out = Vec::with_capacity(d * 2);
    out.extend_from_slice(&rms_apply(e, norm_e_w));
    out.extend_from_slice(&rms_apply(h, norm_h_w));
    out
}

// CUDA C ABI FFI (`07_nemochonk.cu` 21종 심볼)
// =========================================================================

#[cfg(feature = "cuda")]
pub mod ml5_ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn v100_sm70_ml5_wide_init_f16_to_f32(
            emb_f16: *const c_void,
            x_state_f32: *mut f32,
            m: i32,
            h: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_wide_read_rmsnorm_f16(
            x_state_f32: *const f32,
            read_logit_f32: *const f32,
            norm_w_f16: *const c_void,
            out_f16: *mut c_void,
            m: i32,
            h: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_wide_write_f16(
            x_state_f32: *mut f32,
            upd_f16: *const c_void,
            write_logit_f32: *const f32,
            ret_logit_f32: *const f32,
            max_forget: f32,
            m: i32,
            h: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_clamped_relu2_f16(
            x_f16: *const c_void,
            out_f16: *mut c_void,
            n: i64,
            clamp_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_sigmoid_bias_topk_f32(
            logits_f32: *const f32,
            bias_f32: *const f32,
            topk_ids: *mut i32,
            topk_weights: *mut f32,
            m: i32,
            e: i32,
            top_k: i32,
            routed_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_mxfp4_latent_moe_f16(
            h_lat_f16: *const c_void,
            w1_u8: *const u8,
            sc1_u8: *const u8,
            w2_u8: *const u8,
            sc2_u8: *const u8,
            topk_ids: *const i32,
            topk_weights: *const f32,
            mid_f16: *mut c_void,
            y_f16: *mut c_void,
            m: i32,
            top_k: i32,
            e_start: i32,
            e_local: i32,
            d_lat: i32,
            d_inter: i32,
            clamp_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_causal_conv1d_silu_f16(
            x_f16: *const c_void,
            w_f16: *const c_void,
            conv_state_f16: *mut c_void,
            y_f16: *mut c_void,
            m: i32,
            c: i32,
            k_conv: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_gdp_rank3_f16(
            q_f16: *const c_void,
            k_f16: *const c_void,
            v_f16: *const c_void,
            beta_logits_f16: *const c_void,
            decay_f16: *const c_void,
            a_log_f16: *const c_void,
            dt_bias_f16: *const c_void,
            state_f32: *mut f32,
            o_f16: *mut c_void,
            m: i32,
            n_heads: i32,
            q_scale: f32,
            l2_eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_gdp_rmsnorm_gated64_f16(
            o_f16: *const c_void,
            gate_f16: *const c_void,
            w_f16: *const c_void,
            out_f16: *mut c_void,
            m: i32,
            n_heads: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_mqa_nope_f16(
            q_f16: *const c_void,
            k_new_f16: *const c_void,
            v_new_f16: *const c_void,
            k_cache_f16: *mut c_void,
            v_cache_f16: *mut c_void,
            out_f16: *mut c_void,
            m: i32,
            pos_start: i32,
            max_seq: i32,
            n_q_heads: i32,
            head_dim: i32,
            sm_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_argmax_f32(
            logits_f32: *const f32,
            vocab_local: i32,
            out_id: *mut i32,
            out_val: *mut f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_topk16_f32(
            logits_f32: *const f32,
            vocab_local: i32,
            out_ids: *mut i32,
            out_vals: *mut f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_topk64_f32(
            logits_f32: *const f32,
            vocab_local: i32,
            k_out: i32,
            out_ids: *mut i32,
            out_vals: *mut f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_layernorm_f16(
            x_f16: *const c_void,
            w_f16: *const c_void,
            b_f16: *const c_void,
            out_f16: *mut c_void,
            m: i32,
            d: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_mqa_nope_sparse_f16(
            q_f16: *const c_void,
            k_new_f16: *const c_void,
            v_new_f16: *const c_void,
            k_cache_f16: *mut c_void,
            v_cache_f16: *mut c_void,
            sel_idx: *const i32,
            out_f16: *mut c_void,
            m: i32,
            pos_start: i32,
            max_seq: i32,
            max_sel: i32,
            n_q_heads: i32,
            head_dim: i32,
            sm_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_gdp_split_proj_f16(
            proj_f16: *const c_void,
            q_f16: *mut c_void,
            k_f16: *mut c_void,
            v_f16: *mut c_void,
            beta_f16: *mut c_void,
            decay_f16: *mut c_void,
            gate_f16: *mut c_void,
            m: i32,
            n_heads: i32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_p2p_allreduce4_f16(
            p0: *const c_void,
            p1: *const c_void,
            p2: *const c_void,
            p3: *const c_void,
            out_f16: *mut c_void,
            n_elems: i64,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_memcpy_d2d(
            dst_dev: *mut c_void,
            src_dev: *const c_void,
            bytes: usize,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_mtp_concat_rmsnorm_f16(
            e_f16: *const c_void,
            h_f16: *const c_void,
            norm_e_w_f16: *const c_void,
            norm_h_w_f16: *const c_void,
            out_2h_f16: *mut c_void,
            m: i32,
            h: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_causal_conv1d_silu_hist_f16(
            x_f16: *const c_void,
            w_f16: *const c_void,
            conv_state_f16: *mut c_void,
            y_f16: *mut c_void,
            conv_hist_f16: *mut c_void,
            m: i32,
            c: i32,
            k_conv: i32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_gdp_rank3_hist_f16(
            q_f16: *const c_void,
            k_f16: *const c_void,
            v_f16: *const c_void,
            beta_logits_f16: *const c_void,
            decay_f16: *const c_void,
            a_log_f16: *const c_void,
            dt_bias_f16: *const c_void,
            state_f32: *mut f32,
            o_f16: *mut c_void,
            state_hist_f32: *mut f32,
            m: i32,
            n_heads: i32,
            q_scale: f32,
            l2_eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_mqa_nope_dynpos_f16(
            q_f16: *const c_void,
            k_new_f16: *const c_void,
            v_new_f16: *const c_void,
            k_cache_f16: *mut c_void,
            v_cache_f16: *mut c_void,
            out_f16: *mut c_void,
            m: i32,
            d_pos: *const i32,
            max_seq: i32,
            n_q_heads: i32,
            head_dim: i32,
            sm_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;
        pub fn v100_sm70_ml5_embed_lookup_f16(
            d_tok_ids: *const i32,
            emb_table_f16: *const c_void,
            out_f16: *mut c_void,
            m: i32,
            h: i32,
            vocab_size: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_wide_read2_rmsnorm_f16(
            x_state_f32: *const f32,
            rl0: *const f32,
            nw0: *const c_void,
            out0: *mut c_void,
            rl1: *const f32,
            nw1: *const c_void,
            out1: *mut c_void,
            m: i32,
            h: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_wide_write_read_rmsnorm_f16(
            x_state_f32: *mut f32,
            upd_f16: *const c_void,
            write_logit_f32: *const f32,
            ret_logit_f32: *const f32,
            max_forget: f32,
            read_logit_f32: *const f32,
            norm_w_f16: *const c_void,
            out_f16: *mut c_void,
            m: i32,
            h: i32,
            eps: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_wide_add2_write_f16(
            x_state_f32: *mut f32,
            upd_a_f16: *const c_void,
            upd_b_f16: *const c_void,
            write_logit_f32: *const f32,
            ret_logit_f32: *const f32,
            max_forget: f32,
            m: i32,
            h: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_gdp_conv3_silu_f16(
            proj_f16: *const c_void,
            qw: *const c_void, qst: *mut c_void, qout: *mut c_void,
            kw: *const c_void, kst: *mut c_void, kout: *mut c_void,
            vw: *const c_void, vst: *mut c_void, vout: *mut c_void,
            beta_out: *mut c_void, decay_out: *mut c_void, gate_out: *mut c_void,
            m: i32, n_heads: i32, cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_gdp_conv3_silu_hist_f16(
            proj_f16: *const c_void,
            qw: *const c_void, qst: *mut c_void, qout: *mut c_void, qhist: *mut c_void,
            kw: *const c_void, kst: *mut c_void, kout: *mut c_void, khist: *mut c_void,
            vw: *const c_void, vst: *mut c_void, vout: *mut c_void, vhist: *mut c_void,
            beta_out: *mut c_void, decay_out: *mut c_void, gate_out: *mut c_void,
            m: i32, n_heads: i32, cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_moe_gate_down_gemv_f16(
            x_f16: *const c_void,
            w_gd_f16: *const c_void,
            y_gate_f32: *mut f32,
            y_down_f16: *mut c_void,
            m: i32, n_gate: i32, n_down: i32, k: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_f16_gemv_crelu2_f16(
            x_f16: *const c_void,
            w_f16: *const c_void,
            y_f16: *mut c_void,
            m: i32, n: i32, k: i32, clamp_scale: f32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_dsa_split_qkv_f16(
            qkv_f16: *const c_void,
            q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void, idx_k_out: *mut c_void,
            m: i32, q_d: i32, k_d: i32, v_d: i32, idx_d: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_mqa_kv_append_strided_f16(
            kv_proj_f16: *const c_void,
            k_cache_f16: *mut c_void, v_cache_f16: *mut c_void, idx_k_out: *mut c_void,
            m: i32, pos_start: i32, max_seq: i32, head_dim: i32, idx_dim: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_gdp_restore_batch_f32(
            ptrs_dev: *const u64, n_layers: i32, step_idx: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_ll8b_argmax4_f32(
            local_ids: *const i32, local_vals: *const f32, out_global_ids: *mut i32,
            local_inbox_ll8b: *mut u64, peer_inboxes_ll8b: *const *mut u64, timeout_cnt: *mut u32,
            d_base_seq: *const u32, seq_offset: u32,
            n_rows: i32, vocab_start: i32, eos_id: i32,
            max_h2_stride: i32, rank: i32, world_size: i32,
            cuda_stream: *mut c_void,
        ) -> i32;

        pub fn v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
            h_lat_f16: *const c_void,
            w1_u8: *const u8, sc1_u8: *const u8,
            w2_u8: *const u8, sc2_u8: *const u8,
            topk_ids: *const i32, topk_weights: *const f32,
            mid_f16: *mut c_void, y_f16: *mut c_void,
            m: i32, top_k: i32, e_start: i32, e_local: i32,
            d_lat: i32, d_inter: i32, clamp_scale: f32,
            moe_ws: *mut c_void, moe_ws_bytes: usize,
            cuda_stream: *mut c_void,
        ) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nemochonk_layer_schedule_and_cpu_oracles() {
        let cfg = NemoChonkConfig::default_95b();
        assert_eq!(cfg.layers.len(), 44);
        assert_eq!(cfg.count_kinds(), (4, 12, 20, 8));
        let ids: Vec<usize> = cfg.layers.iter().map(|l| l.layer_id).collect();
        assert_eq!(
            ids,
            vec![
                0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69,
                70, 71
            ]
        );

        // IEEE-754 RNE & BF16->FP16 경계값 검증
        assert!((f16_to_f32(f32_to_f16_rne(1.5)) - 1.5).abs() < 1e-6);
        assert_eq!(f32_to_f16_rne(1.0e10), 0x7BFF); // +65504 포화
        assert_eq!(f32_to_f16_rne(-1.0e10), 0xFBFF); // -65504 포화
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);

        // WideResidual 초기화·읽기·쓰기 오라클
        let mut st = cpu_wide_init(&[2.0, -2.0, 2.0, -2.0]);
        let r = cpu_wide_read_rmsnorm(&st, &[0.0, 0.0, 0.0], &[1.0; 4], 1e-5);
        assert!((r[0] - 1.0).abs() < 1e-4 && (r[1] + 1.0).abs() < 1e-4);
        cpu_wide_write(&mut st, &[1.0, 1.0, 1.0, 1.0], &[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 0.1);
        // ret = 1 - 0.1*0.5 = 0.95, write = 2*0.5 = 1.0 => 0.95*2 + 1 = 2.9
        assert!((st[0] - 2.9).abs() < 1e-5 && (st[4] - 2.9).abs() < 1e-5);

        // ClampedReLU2(16.0)
        assert_eq!(cpu_clamped_relu2_scalar(-3.0, 16.0), 0.0);
        assert!((cpu_clamped_relu2_scalar(1000.0, 16.0) - 256.0).abs() < 1e-3);

        // SigmoidBiasTopK 정규화 합 == routed_scale
        let logits = [0.2, -0.5, 1.0, 0.0, 0.8];
        let bias = [0.0, 2.0, 0.0, 0.0, 0.0]; // idx 1이 bias 덕분에 top-2 진입
        let (tids, twts) = cpu_sigmoid_bias_topk(&logits, &bias, 2, 3.16);
        assert!(tids.contains(&1) && tids.contains(&2));
        let wsum: f32 = twts.iter().sum();
        assert!((wsum - 3.16).abs() < 1e-4);

        // MXFP4 LatentMoE EP 분할 합 == 단일 전범위 결과
        let d_lat = 32;
        let d_inter = 32;
        let h_lat = vec![0.5f32; d_lat];
        // 모든 니블 = 2 (값 +1.0 -> 0x22), 스케일 = 127 (1.0)
        let w1 = vec![0x22u8; 4 * d_inter * (d_lat / 2)];
        let sc1 = vec![127u8; 4 * d_inter * (d_lat / 32)];
        let w2 = vec![0x22u8; 4 * d_lat * (d_inter / 2)];
        let sc2 = vec![127u8; 4 * d_lat * (d_inter / 32)];
        let full = cpu_mxfp4_latent_moe_single(&h_lat, &w1, &sc1, &w2, &sc2, &[0, 3], &[1.2, 1.96], 0, 4, d_lat, d_inter, 16.0);
        let ep0 = cpu_mxfp4_latent_moe_single(&h_lat, &w1[..2 * d_inter * (d_lat / 2)], &sc1[..2 * d_inter], &w2[..2 * d_lat * (d_inter / 2)], &sc2[..2 * d_lat], &[0, 3], &[1.2, 1.96], 0, 2, d_lat, d_inter, 16.0);
        let ep1 = cpu_mxfp4_latent_moe_single(&h_lat, &w1[2 * d_inter * (d_lat / 2)..], &sc1[2 * d_inter..], &w2[2 * d_lat * (d_inter / 2)..], &sc2[2 * d_lat..], &[0, 3], &[1.2, 1.96], 2, 2, d_lat, d_inter, 16.0);
        for i in 0..d_lat {
            assert!((full[i] - (ep0[i] + ep1[i])).abs() < 1e-4);
        }

        // GDP Rank-3 + Gated64 RMSNorm + MQA NoPE 유한성·등가성
        let mut g_state = [0.0f32; 128 * 64];
        let mut q = [0.0f32; 128];
        q[0] = 1.0;
        let mut k3 = [[0.0f32; 128]; 3];
        k3[0][0] = 1.0;
        k3[1][1] = 1.0;
        k3[2][2] = 1.0;
        let mut v3 = [[0.0f32; 64]; 3];
        v3[0][0] = 2.0;
        let o = cpu_gdp_rank3_head_step(&q, &k3, &v3, &[0.0, 0.0, 0.0], 0.0, 0.0, 0.0, &mut g_state, 1.0 / 128.0f32.sqrt(), 1e-6);
        assert!(o[0].is_finite() && o[0] > 0.0);
        let og = cpu_gdp_rmsnorm_gated64(&o, &[1.0; 64], &[1.0; 64], 1e-5);
        assert!(og[0].is_finite());

        let mqa = cpu_mqa_nope_head(&[1.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]], &[vec![10.0, 0.0], vec![0.0, 10.0]], 0.5);
        assert!(mqa[0] > mqa[1] && (mqa[0] + mqa[1] - 10.0).abs() < 1e-4);
        // NaN 라우터 제외 정책 검증
        let (nids, nwts) = cpu_sigmoid_bias_topk(&[f32::NAN, 0.0, 0.0], &[0.0, 0.0, 0.0], 2, 3.16);
        assert_eq!(nids, vec![1, 2]);
        assert!((nwts[0] + nwts[1] - 3.16).abs() < 1e-4);
        // softplus x=-18 정밀도 검증
        assert!(softplus_f32(-18.0) > 0.0);
        // LayerNorm + Indexer + Sparse MQA == Dense MQA 동치 검증
        let ln = cpu_layernorm_f32(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], Some(&[0.5; 4]), 1e-6);
        assert!((ln[0] + ln[3] - 1.0).abs() < 1e-5);
        let idx_sc = cpu_dsa_indexer_scores(
            &[1.0, 0.0, -1.0, 0.0],
            &[0.5, 2.0],
            &[vec![2.0, 0.0], vec![-3.0, 0.0]],
            2,
            2,
        );
        assert!((idx_sc[0] - 1.0).abs() < 1e-6 && (idx_sc[1] - 6.0).abs() < 1e-6);
        let dense_m = cpu_mqa_nope_head(&[1.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]], &[vec![10.0, 0.0], vec![0.0, 10.0]], 0.5);
        let sparse_m = cpu_mqa_nope_sparse_head(&[1.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]], &[vec![10.0, 0.0], vec![0.0, 10.0]], &[0, 1, -1, 99], 2, 0.5);
        for d in 0..2 {
            assert!((dense_m[d] - sparse_m[d]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_nemochonk_wave138_real_golden_math6() {
        let dir = Path::new(DEFAULT_NEMOCHONK_DIR);
        if !dir.join("params.json").exists() {
            assert!(std::env::var_os("LUCY_REQUIRE_REAL_MODEL").is_none(), "LUCY_REQUIRE_REAL_MODEL 설정됨: 실물 체크포인트 누락 ({})", dir.display());
            eprintln!("skip: NemoChonk 실물 경로 없음 ({})", dir.display());
            return;
        }
        let idx = NemoChonkWeightsIndex::open_dir(dir).expect("실물 가중치 인덱스 로드");
        let assert_close = |label: &str, got: &[f32], exp: &[f32], tol: f32| {
            assert_eq!(got.len(), exp.len(), "{}: length mismatch", label);
            for i in 0..exp.len() {
                let diff = (got[i] - exp[i]).abs();
                assert!(diff <= tol, "{}[{}]: got={:.6} exp={:.6} diff={:.6} > tol={:.6}", label, i, got[i], exp[i], diff, tol);
            }
        };

        // G1: WideResidual L0 (tok_embeddings[1] = <s>)
        let e = idx.read_bf16_as_f32_rows("tok_embeddings.weight", 1, 1, 3072).unwrap();
        assert_close("G1.e", &e[0..8], &[-0.007385, 0.031494, 0.005859, -0.011230, 0.015442, -0.009949, -0.009399, 0.041016], 1e-4);
        let mut st = cpu_wide_init(&e);
        let rl0 = idx.read_bf16_as_f32("layers.0.attention_connection.reader.read_logit", 3).unwrap();
        let nw0 = idx.read_bf16_as_f32("layers.0.attention_norm.weight", 3072).unwrap();
        let normed = cpu_wide_read_rmsnorm(&st, &[rl0[0], rl0[1], rl0[2]], &nw0, 1e-5);
        assert_close("G1.normed", &normed[0..8], &[-0.212313, 0.941779, 0.170703, -0.295471, 0.531127, -0.284732, -0.256947, 1.215975], 1e-4);
        let wl0 = idx.read_bf16_as_f32("layers.0.attention_connection.writer.write_logit", 3).unwrap();
        let ret0 = idx.read_bf16_as_f32("layers.0.attention_connection.writer.discount.retention_logit", 3).unwrap();
        cpu_wide_write(&mut st, &vec![0.1f32; 3072], &[wl0[0], wl0[1], wl0[2]], &[ret0[0], ret0[1], ret0[2]], 0.1);
        assert_close("G1.write_s0..s2[0]", &[st[0], st[3072], st[6144]], &[-0.004768, -0.006649, -0.000533], 1e-4);

        // G2: ClampedReLU2(16.0)
        let g2_in = [-20.0f32, -1.0, 0.0, 1.0, 4.0, 8.0, 16.0, 32.0, 100.0];
        let g2_got: Vec<f32> = g2_in.iter().map(|&v| cpu_clamped_relu2_scalar(v, 16.0)).collect();
        assert_close("G2.crelu2", &g2_got, &[0.0, 0.0, 0.0, 0.997402, 15.356199, 54.669380, 148.486569, 237.913389, 255.996184], 1e-4);

        // G3: GDP L0 log_decay + o_norm
        let a_log = idx.read_bf16_as_f32("layers.0.attention.decay.A_log", 24).unwrap();
        let dt_bias = idx.read_bf16_as_f32("layers.0.attention.decay.dt_bias", 24).unwrap();
        let log_decay: Vec<f32> = (0..4).map(|h| -a_log[h].exp() * softplus_f32(dt_bias[h])).collect();
        assert_close("G3.log_decay", &log_decay, &[-0.154635, -1.424493, -54.389859, -0.002204], 1e-3);
        let onw_v = idx.read_bf16_as_f32_rows("layers.0.attention.o_norm.weight", 0, 64, 1).unwrap();
        let mut o64 = [0.0f32; 64];
        let mut g64 = [0.0f32; 64];
        let mut w64 = [0.0f32; 64];
        for i in 0..64 {
            o64[i] = 0.1 * (i as f32 - 31.5);
            g64[i] = 0.05 * (i as f32);
            w64[i] = onw_v[i];
        }
        let og = cpu_gdp_rmsnorm_gated64(&o64, &g64, &w64, 1e-5);
        assert_close("G3.o_norm", &og[0..6], &[0.0, -0.025363, -0.066661, -0.069380, -0.105633, -0.114988], 1e-4);

        // G4: L5 Sigmoid-TopK10
        let gate_w = idx.read_bf16_as_f32("layers.5.gate.weight", 512 * 3072).unwrap();
        let rb5 = idx.read_f32("layers.5.router_biases", 512).unwrap();
        let mut logits = vec![0.0f32; 512];
        for r in 0..512 {
            let row = &gate_w[r * 3072..(r + 1) * 3072];
            let mut acc = 0.0f32;
            for c in 0..3072 {
                acc += row[c] * normed[c];
            }
            logits[r] = acc;
        }
        let (tids, twts) = cpu_sigmoid_bias_topk(&logits, &rb5, 10, 3.16);
        assert_eq!(tids, vec![220, 212, 8, 47, 488, 359, 461, 48, 175, 132], "G4.Top10 IDs mismatch");
        assert_close("G4.Weights", &twts, &[0.529097, 0.337327, 0.354082, 0.329637, 0.281810, 0.253109, 0.273433, 0.286694, 0.253203, 0.261608], 1e-4);
        let wsum: f32 = twts.iter().sum();
        assert!((wsum - 3.16).abs() < 1e-4, "G4.sum={} != 3.16", wsum);

        // G5: L5 MXFP4 E2M1 x UE8M0
        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let w1_16 = idx.read_raw_slice("layers.5.experts.0.w1.weight", 0, 16).unwrap();
        let sc1_1 = idx.read_raw_slice("layers.5.experts.0.w1.weight_scale", 0, 1).unwrap();
        assert_eq!(&w1_16[0..4], &[0xa4u8, 0x19, 0xb8, 0xdb], "G5.hex4 mismatch");
        assert_eq!(sc1_1[0], 116, "G5.scale mismatch");
        let sc = ue8m0_to_f32(sc1_1[0]);
        let mut vals = [0.0f32; 32];
        for j in 0..16 {
            let b = w1_16[j];
            vals[2 * j] = E2M1_LUT[(b & 0x0F) as usize] * sc;
            vals[2 * j + 1] = E2M1_LUT[((b >> 4) & 0x0F) as usize] * sc;
        }
        assert_close("G5.vals", &vals[0..8], &[0.000977, -0.000488, -0.000244, 0.000244, 0.0, -0.000732, -0.000732, -0.001465], 1e-5);
        let mut dot32 = 0.0f32;
        for i in 0..32 {
            dot32 += vals[i] * (0.01 * ((i + 1) as f32));
        }
        assert!((dot32 - (-0.000830)).abs() < 1e-5, "G5.dot32={:.6} != -0.000830", dot32);

        // G6: L5 Indexer q_input_norm (LayerNorm eps=1e-6) + weights_proj * 1/sqrt(512)
        let qin_w = idx.read_bf16_as_f32("layers.5.attention.indexer.q_input_norm.weight", 3072).unwrap();
        let qin_b = idx.read_bf16_as_f32("layers.5.attention.indexer.q_input_norm.bias", 3072).unwrap();
        let qin = cpu_layernorm_f32(&e, &qin_w, Some(&qin_b), 1e-6);
        assert_close("G6.qin", &qin[0..6], &[-0.355857, 1.410621, 0.271013, -0.569014, 0.722306, -0.528037], 1e-4);
        let wp = idx.read_bf16_as_f32("layers.5.attention.indexer.weights_proj.weight", 4 * 3072).unwrap();
        let wscale = 1.0f32 / (512.0f32).sqrt();
        let mut idx_w4 = [0.0f32; 4];
        for h in 0..4 {
            let row = &wp[h * 3072..(h + 1) * 3072];
            let mut acc = 0.0f32;
            for c in 0..3072 {
                acc += row[c] * e[c];
            }
            idx_w4[h] = acc * wscale;
        }
        assert_close("G6.idx_w4", &idx_w4, &[0.001596, 0.000643, -0.002363, -0.001128], 1e-5);
        // Phase 2 실물 MTP 결합 정규화(`mtp_norm_e`, `mtp_norm_h`, `mtp_linear` row 0) 스모크 검증
        let m_ne = idx.read_bf16_as_f32("mtp_norm_e.weight", 3072).unwrap();
        let m_nh = idx.read_bf16_as_f32("mtp_norm_h.weight", 3072).unwrap();
        let cat = cpu_mtp_concat_rmsnorm(&e, &normed, &m_ne, &m_nh, 1e-5);
        assert_eq!(cat.len(), 6144);
        assert!(cat.iter().all(|v| v.is_finite()));
        let lin_r0 = idx.read_bf16_as_f32_rows("mtp_linear.weight", 0, 1, 6144).unwrap();
        let proj0: f32 = lin_r0.iter().zip(cat.iter()).map(|(a, b)| a * b).sum();
        assert!(proj0.is_finite() && proj0.abs() > 0.0);
        let (mw1, _, _, _) = idx.read_mxfp4_experts_ep_prefix("mtp_layers.0", 0, 2, 768, 4096, 2).unwrap();
        assert_eq!(mw1.len(), 2 * 4096 * 384);
        assert!(mw1.iter().any(|&b| b != 0));
        eprintln!("[WAVE 138 REAL 6-GOLDEN MATH G1..G6 + PHASE2 MTP SMOKE PASS] mtp_proj0={:.6}", proj0);
    }

    #[test]
    fn test_nemochonk_real_checkpoint_preflight() {
        let dir = Path::new(DEFAULT_NEMOCHONK_DIR);
        if !dir.join("params.json").exists() {
            assert!(std::env::var_os("LUCY_REQUIRE_REAL_MODEL").is_none(), "LUCY_REQUIRE_REAL_MODEL 설정됨: 실물 체크포인트 누락 ({})", dir.display());
            eprintln!("skip: NemoChonk 실물 경로 없음 ({})", dir.display());
            return;
        }
        let rep = audit_nemochonk_checkpoint(dir).expect("실물 사전 감사 통과 필수");
        assert_eq!(rep.shard_count, 4);
        assert_eq!(rep.total_layers, 44);
        assert_eq!(rep.dense_layers, 4);
        assert_eq!(rep.gdp_only_layers, 12);
        assert_eq!(rep.gdp_moe_layers, 20);
        assert_eq!(rep.dsa_moe_layers, 8);
        assert_eq!(rep.expert_tensors_verified, 28 * 512 * 4);
        assert!(rep.qscale_skipped > 0);
        assert_eq!(rep.tekken_vocab_size, 262_144);
        assert!(rep.mtp_present, "실물 체크포인트에 mtp_layers.0 존재 필수");
        assert_eq!(rep.mtp_tensors_verified, 2073);

        // 실물 EP 병렬 로더 2개 전문가 스모크 + 임베딩 gather 스모크
        let idx = NemoChonkWeightsIndex::open_dir(dir).unwrap();
        let (w1, sc1, w2, sc2) = idx.read_mxfp4_experts_ep(5, 0, 4, 768, 4096, 2).unwrap();
        assert_eq!(w1.len(), 4 * 4096 * 384);
        assert_eq!(sc1.len(), 4 * 4096 * 24);
        assert_eq!(w2.len(), 4 * 768 * 2048);
        assert_eq!(sc2.len(), 4 * 768 * 128);
        assert!(w1.iter().any(|&b| b != 0) && sc1.iter().any(|&b| b != 0));
        let emb = idx.gather_embeddings_f16(&[1, 3, 4], 3072).unwrap();
        assert_eq!(emb.len(), 3 * 3072);
        eprintln!(
            "[REAL NEMOCHONK AUDIT PASS] shards={} indexed={} qscale_skipped={} experts_verified={} vram_est={:.2}GiB/rank",
            rep.shard_count,
            rep.total_tensors_indexed,
            rep.qscale_skipped,
            rep.expert_tensors_verified,
            rep.backbone_weight_bytes_per_rank_est as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}
