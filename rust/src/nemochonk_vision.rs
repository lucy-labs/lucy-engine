//! Mistral 5 (NemoChonk-Nano-95B-A7B) 30-layer Native Pixtral Vision Encoder (SM70 V100 / SM60 P100)
//! - Reads `consolidated-00003-of-00004.safetensors` directly (276 pure BF16 tensors, 3.11 GiB)
//! - Exact match to `mistral_common.tokens.tokenizers.image.ImageEncoder` + Pixtral 2D complex RoPE
//!   + RMSNorm (1e-5) + SwiGLU + pre_mm_projector_norm + 2x2 PatchMerger + VisionLanguageAdapter (GELU tanh)
//! - Auto-Tier memory placement:
//!   * `Vram`: keeps 3.11 GiB FP16 vision tower on GPU 0 when free VRAM >= 5.5 GiB (4x V100 32GB)
//!   * `Stream`: keeps FP16 weights in Pinned Host RAM (0 MiB persistent VRAM, 4x P100 16GB safe)

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::nemochonk_prep::NemoChonkWeightsIndex;
use crate::vision_decode::decode_image_source_to_rgb_http;

pub const NC_VIS_LAYERS: usize = 30;
pub const NC_VIS_H: usize = 2048;
pub const NC_VIS_INTER: usize = 6144;
pub const NC_VIS_HEADS: usize = 16;
pub const NC_VIS_HD: usize = 128;
pub const NC_VIS_PATCH: usize = 14;
pub const NC_VIS_MERGE: usize = 2;
pub const NC_VIS_PATCH_DIM: usize = 3 * NC_VIS_PATCH * NC_VIS_PATCH; // 588
pub const NC_VIS_MERGED_IN: usize = NC_VIS_H * NC_VIS_MERGE * NC_VIS_MERGE; // 8192
pub const NC_VIS_TEXT_H: usize = 3072;
pub const NC_VIS_EPS: f32 = 1e-5;
pub const NC_VIS_ROPE_THETA: f32 = 10000.0;

pub const NC_IMG_TOKEN_ID: i32 = 10;       // [IMG]
pub const NC_IMG_BREAK_TOKEN_ID: i32 = 12; // [IMG_BREAK]
pub const NC_IMG_END_TOKEN_ID: i32 = 13;   // [IMG_END]

const DATASET_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const DATASET_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoVisionMode {
    Auto,
    Vram,
    Stream,
    Off,
}

pub fn nemo_vision_mode_from_env() -> NemoVisionMode {
    match std::env::var("LUCY_NEMO_VISION_MODE")
        .unwrap_or_else(|_| "auto".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "vram" | "gpu" | "full" => NemoVisionMode::Vram,
        "stream" | "host" | "cpu" | "pinned" => NemoVisionMode::Stream,
        "off" | "0" | "false" | "none" => NemoVisionMode::Off,
        _ => NemoVisionMode::Auto,
    }
}

pub fn nemo_vision_max_size_from_env() -> usize {
    std::env::var("LUCY_NEMO_VISION_MAX_SIZE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(224, 1540))
        .unwrap_or(1540)
}

/// Exact port of `mistral_common.tokens.tokenizers.image.ImageEncoder._image_to_num_tokens`.
/// Returns `(h_tokens, w_tokens)` after 2x2 spatial merge; resized pixel size is `(h_tok*28, w_tok*28)`.
pub fn nc_image_to_num_tokens(height: usize, width: usize, max_image_size: usize) -> (usize, usize) {
    let mut w = width.max(1) as f64;
    let mut h = height.max(1) as f64;
    let max_s = max_image_size.max(28) as f64;
    let ratio = (h / max_s).max(w / max_s);
    if ratio > 1.0 {
        w = (w / ratio).round().max(1.0);
        h = (h / ratio).round().max(1.0);
    }
    let step = NC_VIS_PATCH * NC_VIS_MERGE; // 28
    let w_tok = ((w as usize).saturating_sub(1)) / step + 1;
    let h_tok = ((h as usize).saturating_sub(1)) / step + 1;
    (h_tok, w_tok)
}

/// Build exact Mistral 5 image token sequence: `([IMG]*w_tok + [IMG_BREAK])*h_tok` with final token replaced by `[IMG_END]`.
pub fn nc_build_image_tokens(h_tok: usize, w_tok: usize) -> Vec<i32> {
    let mut toks = Vec::with_capacity(h_tok * (w_tok + 1));
    for r in 0..h_tok {
        for _ in 0..w_tok {
            toks.push(NC_IMG_TOKEN_ID);
        }
        if r + 1 < h_tok {
            toks.push(NC_IMG_BREAK_TOKEN_ID);
        } else {
            toks.push(NC_IMG_END_TOKEN_ID);
        }
    }
    toks
}

/// Catmull-Rom / OpenCV INTER_CUBIC kernel (`a = -0.75`).
#[inline]
fn bicubic_w(x: f64) -> f64 {
    let a = -0.75;
    let ax = x.abs();
    if ax <= 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((a * ax - 5.0 * a) * ax) + 8.0 * a) * ax - 4.0 * a
    } else {
        0.0
    }
}

fn resize_rgb_bicubic(rgb: &[u8], in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Vec<f32> {
    if in_h == out_h && in_w == out_w {
        return rgb.iter().map(|&v| v as f32).collect();
    }
    let sx = (in_w as f64) / (out_w as f64);
    let mut tmp = vec![0.0f32; in_h * out_w * 3];
    for ox in 0..out_w {
        let center = (ox as f64 + 0.5) * sx - 0.5;
        let fl = center.floor() as isize;
        let mut idxs = [0usize; 4];
        let mut ws = [0.0f64; 4];
        let mut wsum = 0.0f64;
        for k in 0..4isize {
            let ix = (fl - 1 + k).clamp(0, in_w as isize - 1) as usize;
            let w = bicubic_w(center - (fl - 1 + k) as f64);
            idxs[k as usize] = ix;
            ws[k as usize] = w;
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 0.0 };
        for y in 0..in_h {
            let row = y * in_w * 3;
            let mut c = [0.0f64; 3];
            for k in 0..4 {
                let p = row + idxs[k] * 3;
                let w = ws[k] * inv;
                c[0] += (rgb[p] as f64) * w;
                c[1] += (rgb[p + 1] as f64) * w;
                c[2] += (rgb[p + 2] as f64) * w;
            }
            let dst = (y * out_w + ox) * 3;
            tmp[dst] = c[0] as f32;
            tmp[dst + 1] = c[1] as f32;
            tmp[dst + 2] = c[2] as f32;
        }
    }
    let sy = (in_h as f64) / (out_h as f64);
    let mut out = vec![0.0f32; out_h * out_w * 3];
    for oy in 0..out_h {
        let center = (oy as f64 + 0.5) * sy - 0.5;
        let fl = center.floor() as isize;
        let mut idxs = [0usize; 4];
        let mut ws = [0.0f64; 4];
        let mut wsum = 0.0f64;
        for k in 0..4isize {
            let iy = (fl - 1 + k).clamp(0, in_h as isize - 1) as usize;
            let w = bicubic_w(center - (fl - 1 + k) as f64);
            idxs[k as usize] = iy;
            ws[k as usize] = w;
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 0.0 };
        for ox in 0..out_w {
            let mut c = [0.0f64; 3];
            for k in 0..4 {
                let p = (idxs[k] * out_w + ox) * 3;
                let w = ws[k] * inv;
                c[0] += (tmp[p] as f64) * w;
                c[1] += (tmp[p + 1] as f64) * w;
                c[2] += (tmp[p + 2] as f64) * w;
            }
            let dst = (oy * out_w + ox) * 3;
            out[dst] = c[0] as f32;
            out[dst + 1] = c[1] as f32;
            out[dst + 2] = c[2] as f32;
        }
    }
    out
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    crate::vision_decode::f32_to_f16_bits(val)
}

#[inline]
fn bf16_to_f16_bits(b: u16) -> u16 {
    f32_to_f16_bits(f32::from_bits((b as u32) << 16))
}

#[derive(Clone)]
pub struct NcPreprocessedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub h_tok: usize,
    pub w_tok: usize,
    /// im2col patches `[grid_h * grid_w, 3 * 14 * 14 = 588]` in FP16 bits matching `patch_conv.weight [2048, 3, 14, 14]`.
    pub patches_f16: Vec<u16>,
    pub hash: u64,
}

pub fn nc_preprocess_rgb(h: usize, w: usize, rgb: &[u8], max_image_size: usize) -> Result<NcPreprocessedImage, String> {
    let expected_rgb = h
        .checked_mul(w)
        .filter(|&px| px > 0 && px <= 16_000_000)
        .and_then(|px| px.checked_mul(3));
    if h == 0 || w == 0 || h > 8192 || w > 8192 || expected_rgb.map_or(true, |n| rgb.len() < n) {
        return Err(format!("잘못된 RGB 버퍼 또는 치수 초과: {}x{}, len={}", w, h, rgb.len()));
    }
    let (h_tok, w_tok) = nc_image_to_num_tokens(h, w, max_image_size);
    let rh = h_tok * NC_VIS_PATCH * NC_VIS_MERGE;
    let rw = w_tok * NC_VIS_PATCH * NC_VIS_MERGE;
    let resized = resize_rgb_bicubic(rgb, h, w, rh, rw);
    let gh = rh / NC_VIS_PATCH;
    let gw = rw / NC_VIS_PATCH;
    let n_patches = gh * gw;
    let mut patches_f16 = vec![0u16; n_patches * NC_VIS_PATCH_DIM];
    let mut hash: u64 = 0xcbf29ce484222325 ^ ((gh as u64) << 16) ^ (gw as u64);
    for gy in 0..gh {
        for gx in 0..gw {
            let base = (gy * gw + gx) * NC_VIS_PATCH_DIM;
            for c in 0..3 {
                let mean = DATASET_MEAN[c];
                let std = DATASET_STD[c];
                for py in 0..NC_VIS_PATCH {
                    let y = gy * NC_VIS_PATCH + py;
                    for px in 0..NC_VIS_PATCH {
                        let x = gx * NC_VIS_PATCH + px;
                        let v = resized[(y * rw + x) * 3 + c];
                        let norm = (v / 255.0 - mean) / std;
                        let bits = f32_to_f16_bits(norm);
                        let off = c * (NC_VIS_PATCH * NC_VIS_PATCH) + py * NC_VIS_PATCH + px;
                        patches_f16[base + off] = bits;
                        hash ^= bits as u64;
                        hash = hash.wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
    }
    Ok(NcPreprocessedImage {
        grid_h: gh,
        grid_w: gw,
        h_tok,
        w_tok,
        patches_f16,
        hash,
    })
}

/// Exact port of `vllm.model_executor.models.pixtral.precompute_freqs_cis_2d`.
/// Returns `(cos, sin)` of shape `[gh * gw, NC_VIS_HD / 2 = 64]` for complex interleaved 2D RoPE (`mode=1`).
pub fn nc_vision_cos_sin(gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let half = NC_VIS_HD / 2; // 64
    let qtr = half / 2; // 32
    let mut freqs_h_base = [0.0f32; 32];
    let mut freqs_w_base = [0.0f32; 32];
    for i in 0..half {
        let f = 1.0 / NC_VIS_ROPE_THETA.powf((2 * i) as f32 / (NC_VIS_HD as f32));
        if i % 2 == 0 {
            freqs_h_base[i / 2] = f;
        } else {
            freqs_w_base[i / 2] = f;
        }
    }
    let s = gh * gw;
    let mut cos = vec![0.0f32; s * half];
    let mut sin = vec![0.0f32; s * half];
    for r in 0..gh {
        let rf = r as f32;
        for c in 0..gw {
            let cf = c as f32;
            let base = (r * gw + c) * half;
            for j in 0..qtr {
                let (sh, ch) = (rf * freqs_h_base[j]).sin_cos();
                let (sw, cw) = (cf * freqs_w_base[j]).sin_cos();
                cos[base + j] = ch;
                sin[base + j] = sh;
                cos[base + qtr + j] = cw;
                sin[base + qtr + j] = sw;
            }
        }
    }
    (cos, sin)
}

#[derive(Clone)]
pub struct NemoEncodedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub h_tok: usize,
    pub w_tok: usize,
    pub num_img_tokens: usize,
    pub token_ids: Vec<i32>,
    pub hash: u64,
    /// `[num_img_tokens, NC_VIS_TEXT_H (3072)]` in FP16 bits.
    pub embeds_f16: Vec<u16>,
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use std::ffi::c_void;

    extern "C" {
        fn v100_sm70_set_device(dev: i32) -> i32;
        fn v100_sm70_stream_create(st: *mut *mut c_void) -> i32;
        fn v100_sm70_stream_destroy(st: *mut c_void) -> i32;
        fn v100_sm70_stream_sync(st: *mut c_void) -> i32;
        fn v100_sm70_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_free(ptr: *mut c_void) -> i32;
        fn v100_sm70_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_mg_host_alloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_mg_host_free_pinned(ptr: *mut c_void) -> i32;
        fn v100_sm70_mg_mem_info(dev_id: i32, free_bytes: *mut usize, total_bytes: *mut usize) -> i32;

        fn v100_sm70_vis_gemm_f16(a: *const c_void, b: *const c_void, c: *mut c_void, m: i32, n: i32, k: i32, acc: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_gemm_f16_to_f32(a: *const c_void, b: *const c_void, c: *mut f32, m: i32, n: i32, k: i32, acc: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_rmsnorm_f32_to_f16(x: *const f32, w: *const c_void, y: *mut c_void, m: i32, d: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_vis_gelu_f16(x: *mut c_void, n: i64, tanh_approx: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_swiglu_f16(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_vis_rope2d_f16(q: *mut c_void, k: *mut c_void, cos: *const f32, sin: *const f32, s: i32, nh: i32, hd: i32, mode: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_varlen_attn_f16(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, cu: *const i32, n_segs: i32, s: i32, nh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_patch_merge_2x2_f16(src: *const c_void, dst: *mut c_void, gh: i32, gw: i32, d: i32, st: *mut c_void) -> i32;
    }

    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 { Ok(()) } else { Err(format!("Nemo Vision CUDA error rc={} at {}", rc, ctx)) }
    }

    struct DevBuf { ptr: *mut c_void, bytes: usize, dev: i32 }
    unsafe impl Send for DevBuf {}
    unsafe impl Sync for DevBuf {}
    impl DevBuf {
        fn alloc(dev: i32, bytes: usize) -> Result<Self, String> {
            let b = bytes.max(64);
            let mut ptr = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev), "nc_vis_dev")?;
                ck(v100_sm70_malloc(&mut ptr, b), "nc_vis_malloc")?;
            }
            Ok(Self { ptr, bytes: b, dev })
        }
        fn upload(dev: i32, data: &[u8], st: *mut c_void) -> Result<Self, String> {
            let buf = Self::alloc(dev, data.len())?;
            unsafe {
                ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len(), st), "nc_vis_h2d")?;
                ck(v100_sm70_stream_sync(st), "nc_vis_h2d_sync")?;
            }
            Ok(buf)
        }
    }
    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev);
                    let _ = v100_sm70_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct PinnedBuf { ptr: *mut c_void, bytes: usize }
    unsafe impl Send for PinnedBuf {}
    unsafe impl Sync for PinnedBuf {}
    impl PinnedBuf {
        fn from_bytes(data: &[u8]) -> Result<Self, String> {
            let b = data.len().max(64);
            let mut ptr = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_mg_host_alloc_pinned(&mut ptr, b), "nc_vis_pinned")?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            }
            Ok(Self { ptr, bytes: data.len() })
        }
    }
    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { let _ = v100_sm70_mg_host_free_pinned(self.ptr); }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    enum BufStore {
        Gpu(DevBuf),
        Host(PinnedBuf),
    }
    impl BufStore {
        fn create(dev: i32, data: &[u8], stream_mode: bool, st: *mut c_void) -> Result<Self, String> {
            if stream_mode {
                Ok(BufStore::Host(PinnedBuf::from_bytes(data)?))
            } else {
                Ok(BufStore::Gpu(DevBuf::upload(dev, data, st)?))
            }
        }
        fn bytes(&self) -> usize {
            match self {
                BufStore::Gpu(d) => d.bytes,
                BufStore::Host(h) => h.bytes,
            }
        }
        fn ptr_on_gpu(&self, stage: &DevBuf, st: *mut c_void) -> Result<*const c_void, String> {
            match self {
                BufStore::Gpu(d) => Ok(d.ptr as *const c_void),
                BufStore::Host(h) => {
                    if h.bytes > stage.bytes {
                        return Err(format!("nc vision stage overflow: {} > {}", h.bytes, stage.bytes));
                    }
                    unsafe {
                        ck(v100_sm70_memcpy_h2d(stage.ptr, h.ptr as *const c_void, h.bytes, st), "nc_stage_h2d")?;
                    }
                    Ok(stage.ptr as *const c_void)
                }
            }
        }
    }

    struct StreamWrap { raw: *mut c_void, dev: i32 }
    unsafe impl Send for StreamWrap {}
    unsafe impl Sync for StreamWrap {}
    impl Drop for StreamWrap {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev);
                    let _ = v100_sm70_stream_destroy(self.raw);
                }
            }
        }
    }

    struct NcVisLayer {
        attn_norm: BufStore,
        wq: BufStore,
        wk: BufStore,
        wv: BufStore,
        wo: BufStore,
        ffn_norm: BufStore,
        w1: BufStore,
        w2: BufStore,
        w3: BufStore,
    }

    fn load_bf16_as_f16_store(
        idx: &NemoChonkWeightsIndex, dev: i32, name: &str, expected_elems: usize, stream_mode: bool, st: *mut c_void,
    ) -> Result<BufStore, String> {
        let info = idx.get(name)?;
        let raw = idx.read_raw_u8(name)?;
        let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| format!("nc vision size overflow for {}", name))?;
        let dt = format!("{:?}", info.dtype).to_ascii_uppercase();
        let bytes = match dt.as_str() {
            "BF16" => {
                if raw.len() % 2 != 0 {
                    return Err(format!("unaligned BF16 bytes {} for {}", raw.len(), name));
                }
                let mut out = Vec::with_capacity(raw.len());
                for c in raw.chunks_exact(2) {
                    let b = u16::from_le_bytes([c[0], c[1]]);
                    out.extend_from_slice(&bf16_to_f16_bits(b).to_le_bytes());
                }
                out
            }
            "F16" => {
                if raw.len() % 2 != 0 {
                    return Err(format!("unaligned F16 bytes {} for {}", raw.len(), name));
                }
                raw
            }
            "F32" => {
                if raw.len() % 4 != 0 {
                    return Err(format!("unaligned F32 bytes {} for {}", raw.len(), name));
                }
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                out
            }
            other => return Err(format!("unsupported nc vision dtype {} for {}", other, name)),
        };
        if bytes.len() != expected_bytes {
            return Err(format!("nc vision tensor {} byte mismatch: got {}, expected {} ({} elems)", name, bytes.len(), expected_bytes, expected_elems));
        }
        BufStore::create(dev, &bytes, stream_mode, st)
    }

    struct NemoVisionInner {
        dev_id: i32,
        stream_mode: bool,
        max_size: usize,
        stream: StreamWrap,
        patch_conv: BufStore,
        ln_pre: BufStore,
        pre_mm_norm: BufStore,
        patch_merger: BufStore,
        adapter_w_in: BufStore,
        adapter_w_out: BufStore,
        layers: Vec<NcVisLayer>,
        cache: VecDeque<(u64, Arc<NemoEncodedImage>)>,
    }

    pub struct NemoVisionTower {
        inner: Mutex<NemoVisionInner>,
        pub stream_mode: bool,
        pub dev_id: i32,
        pub resident_vram_bytes: usize,
    }

    impl NemoVisionTower {
        /// Load Mistral 5 30L Pixtral Vision Tower from `idx` (already opened from `model_dir`).
        pub fn load(idx: &NemoChonkWeightsIndex, dev_id: i32, mode: NemoVisionMode) -> Result<Option<Self>, String> {
            if mode == NemoVisionMode::Off {
                return Ok(None);
            }
            if !idx.tensors.contains_key("vision_encoder.patch_conv.weight") {
                return Ok(None);
            }
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            unsafe { ck(v100_sm70_mg_mem_info(dev_id, &mut free_b, &mut total_b), "nc_vis_mem")?; }
            // Auto-tier: keep 3.11 GiB in VRAM if >= 5.5 GiB free (4x V100 32GB), else Pinned Host streaming (4x P100 16GB)
            let stream_mode = match mode {
                NemoVisionMode::Vram => false,
                NemoVisionMode::Stream => true,
                NemoVisionMode::Auto => free_b < 5_500 * 1024 * 1024,
                NemoVisionMode::Off => return Ok(None),
            };
            let mut raw_st = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "nc_vis_set_dev")?;
                ck(v100_sm70_stream_create(&mut raw_st), "nc_vis_stream")?;
            }
            let stream = StreamWrap { raw: raw_st, dev: dev_id };
            let st = stream.raw;

            let patch_conv = load_bf16_as_f16_store(idx, dev_id, "vision_encoder.patch_conv.weight", NC_VIS_H * NC_VIS_PATCH_DIM, stream_mode, st)?;
            let ln_pre = load_bf16_as_f16_store(idx, dev_id, "vision_encoder.ln_pre.weight", NC_VIS_H, stream_mode, st)?;
            let pre_mm_norm = load_bf16_as_f16_store(idx, dev_id, "pre_mm_projector_norm.weight", NC_VIS_H, stream_mode, st)?;
            let patch_merger = load_bf16_as_f16_store(idx, dev_id, "patch_merger.merging_layer.weight", NC_VIS_H * NC_VIS_MERGED_IN, stream_mode, st)?;
            let adapter_w_in = load_bf16_as_f16_store(idx, dev_id, "vision_language_adapter.w_in.weight", NC_VIS_TEXT_H * NC_VIS_H, stream_mode, st)?;
            let adapter_w_out = load_bf16_as_f16_store(idx, dev_id, "vision_language_adapter.w_out.weight", NC_VIS_TEXT_H * NC_VIS_TEXT_H, stream_mode, st)?;

            let mut layers = Vec::with_capacity(NC_VIS_LAYERS);
            for il in 0..NC_VIS_LAYERS {
                let p = format!("vision_encoder.transformer.layers.{}", il);
                layers.push(NcVisLayer {
                    attn_norm: load_bf16_as_f16_store(idx, dev_id, &format!("{}.attention_norm.weight", p), NC_VIS_H, stream_mode, st)?,
                    wq: load_bf16_as_f16_store(idx, dev_id, &format!("{}.attention.wq.weight", p), NC_VIS_H * NC_VIS_H, stream_mode, st)?,
                    wk: load_bf16_as_f16_store(idx, dev_id, &format!("{}.attention.wk.weight", p), NC_VIS_H * NC_VIS_H, stream_mode, st)?,
                    wv: load_bf16_as_f16_store(idx, dev_id, &format!("{}.attention.wv.weight", p), NC_VIS_H * NC_VIS_H, stream_mode, st)?,
                    wo: load_bf16_as_f16_store(idx, dev_id, &format!("{}.attention.wo.weight", p), NC_VIS_H * NC_VIS_H, stream_mode, st)?,
                    ffn_norm: load_bf16_as_f16_store(idx, dev_id, &format!("{}.ffn_norm.weight", p), NC_VIS_H, stream_mode, st)?,
                    w1: load_bf16_as_f16_store(idx, dev_id, &format!("{}.feed_forward.w1.weight", p), NC_VIS_INTER * NC_VIS_H, stream_mode, st)?,
                    w2: load_bf16_as_f16_store(idx, dev_id, &format!("{}.feed_forward.w2.weight", p), NC_VIS_H * NC_VIS_INTER, stream_mode, st)?,
                    w3: load_bf16_as_f16_store(idx, dev_id, &format!("{}.feed_forward.w3.weight", p), NC_VIS_INTER * NC_VIS_H, stream_mode, st)?,
                });
            }
            unsafe { ck(v100_sm70_stream_sync(st), "nc_vis_load_sync")?; }

            let resident_vram_bytes = if stream_mode {
                0
            } else {
                let mut b = patch_conv.bytes() + ln_pre.bytes() + pre_mm_norm.bytes()
                    + patch_merger.bytes() + adapter_w_in.bytes() + adapter_w_out.bytes();
                for l in &layers {
                    b += l.attn_norm.bytes() + l.wq.bytes() + l.wk.bytes() + l.wv.bytes() + l.wo.bytes()
                        + l.ffn_norm.bytes() + l.w1.bytes() + l.w2.bytes() + l.w3.bytes();
                }
                b
            };
            let max_size = nemo_vision_max_size_from_env();
            eprintln!(
                "[NC-VISION] loaded 30L Pixtral ViT on GPU {} mode={} resident_vram={:.1} MiB max_size={}",
                dev_id,
                if stream_mode { "stream(pinned-ram)" } else { "vram" },
                resident_vram_bytes as f64 / (1024.0 * 1024.0),
                max_size
            );
            Ok(Some(Self {
                inner: Mutex::new(NemoVisionInner {
                    dev_id,
                    stream_mode,
                    max_size,
                    stream,
                    patch_conv,
                    ln_pre,
                    pre_mm_norm,
                    patch_merger,
                    adapter_w_in,
                    adapter_w_out,
                    layers,
                    cache: VecDeque::with_capacity(16),
                }),
                stream_mode,
                dev_id,
                resident_vram_bytes,
            }))
        }

        pub fn load_from_dir(model_dir: &Path, dev_id: i32, mode: NemoVisionMode) -> Result<Option<Self>, String> {
            let idx = NemoChonkWeightsIndex::open_dir(model_dir)?;
            Self::load(&idx, dev_id, mode)
        }

        pub fn encode_image_source(&self, source: &str) -> Result<Arc<NemoEncodedImage>, String> {
            let dec = decode_image_source_to_rgb_http(source)?;
            self.encode_rgb(dec.h, dec.w, &dec.rgb)
        }

        pub fn encode_rgb(&self, h: usize, w: usize, rgb: &[u8]) -> Result<Arc<NemoEncodedImage>, String> {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let pre = nc_preprocess_rgb(h, w, rgb, g.max_size)?;
            if let Some(pos) = g.cache.iter().position(|(hh, _)| *hh == pre.hash) {
                let item = g.cache.remove(pos).unwrap();
                let out = Arc::clone(&item.1);
                g.cache.push_back(item);
                return Ok(out);
            }
            let enc = Arc::new(Self::forward_locked(&g, &pre)?);
            if g.cache.len() >= 16 {
                g.cache.pop_front();
            }
            g.cache.push_back((pre.hash, Arc::clone(&enc)));
            Ok(enc)
        }

        fn forward_locked(g: &NemoVisionInner, pre: &NcPreprocessedImage) -> Result<NemoEncodedImage, String> {
            let dev = g.dev_id;
            let st = g.stream.raw;
            let gh = pre.grid_h;
            let gw = pre.grid_w;
            let s = gh * gw;
            let m_tok = pre.h_tok * pre.w_tok;
            unsafe { ck(v100_sm70_set_device(dev), "nc_vis_fwd_dev")?; }

            // Transient staging buffer for Stream mode (largest weight: patch_merger 2048x8192x2 = 32 MiB)
            let stage_w_bytes = if g.stream_mode { NC_VIS_H * NC_VIS_MERGED_IN * 2 } else { 64 };
            let d_stage_w = DevBuf::alloc(dev, stage_w_bytes)?;
            let d_stage_n = DevBuf::alloc(dev, if g.stream_mode { NC_VIS_H * 2 } else { 64 })?;

            // 1. patch_conv (im2col GEMM) + ln_pre -> FP32 residual stream
            let px_bytes = unsafe { std::slice::from_raw_parts(pre.patches_f16.as_ptr() as *const u8, pre.patches_f16.len() * 2) };
            let d_px = DevBuf::upload(dev, px_bytes, st)?;
            let d_h_f32 = DevBuf::alloc(dev, s * NC_VIS_H * 4)?;
            let d_h_f16 = DevBuf::alloc(dev, s * NC_VIS_H * 2)?;
            let pc_w = g.patch_conv.ptr_on_gpu(&d_stage_w, st)?;
            let ln_w = g.ln_pre.ptr_on_gpu(&d_stage_n, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16_to_f32(d_px.ptr, pc_w, d_h_f32.ptr as *mut f32, s as i32, NC_VIS_H as i32, NC_VIS_PATCH_DIM as i32, 0, st), "nc_patch_conv")?;
                ck(v100_sm70_vis_rmsnorm_f32_to_f16(d_h_f32.ptr as *const f32, ln_w, d_h_f16.ptr, s as i32, NC_VIS_H as i32, NC_VIS_EPS, st), "nc_ln_pre")?;
                ck(v100_sm70_vis_f16_to_f32(d_h_f16.ptr, d_h_f32.ptr as *mut f32, (s * NC_VIS_H) as i64, st), "nc_ln_f32")?;
            }
            drop(d_px);

            // 2. 2D RoPE cos/sin + cu_seqlens
            let (cos, sin) = nc_vision_cos_sin(gh, gw);
            let cu_full: [i32; 2] = [0, s as i32];
            let d_cos = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) }, st)?;
            let d_sin = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) }, st)?;
            let d_cu = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cu_full.as_ptr() as *const u8, 8) }, st)?;

            // 3. 30 Pixtral Transformer layers (FP32 residual stream -> immune to L29 >120K outlier)
            let d_q = DevBuf::alloc(dev, s * NC_VIS_H * 2)?;
            let d_k = DevBuf::alloc(dev, s * NC_VIS_H * 2)?;
            let d_v = DevBuf::alloc(dev, s * NC_VIS_H * 2)?;
            let d_ao = DevBuf::alloc(dev, s * NC_VIS_H * 2)?;
            let d_g1 = DevBuf::alloc(dev, s * NC_VIS_INTER * 2)?;
            let d_g3 = DevBuf::alloc(dev, s * NC_VIS_INTER * 2)?;
            let scale = (NC_VIS_HD as f32).powf(-0.5);

            for lyr in &g.layers {
                let nw = lyr.attn_norm.ptr_on_gpu(&d_stage_n, st)?;
                unsafe { ck(v100_sm70_vis_rmsnorm_f32_to_f16(d_h_f32.ptr as *const f32, nw, d_h_f16.ptr, s as i32, NC_VIS_H as i32, NC_VIS_EPS, st), "nc_anorm")?; }
                let wq = lyr.wq.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16(d_h_f16.ptr, wq, d_q.ptr, s as i32, NC_VIS_H as i32, NC_VIS_H as i32, 0, st), "nc_wq")?; }
                let wk = lyr.wk.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16(d_h_f16.ptr, wk, d_k.ptr, s as i32, NC_VIS_H as i32, NC_VIS_H as i32, 0, st), "nc_wk")?; }
                let wv = lyr.wv.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16(d_h_f16.ptr, wv, d_v.ptr, s as i32, NC_VIS_H as i32, NC_VIS_H as i32, 0, st), "nc_wv")?; }
                unsafe {
                    ck(v100_sm70_vis_rope2d_f16(d_q.ptr, d_k.ptr, d_cos.ptr as *const f32, d_sin.ptr as *const f32, s as i32, NC_VIS_HEADS as i32, NC_VIS_HD as i32, 1, st), "nc_rope")?;
                    ck(v100_sm70_vis_varlen_attn_f16(d_q.ptr, d_k.ptr, d_v.ptr, d_ao.ptr, d_cu.ptr as *const i32, 1, s as i32, NC_VIS_HEADS as i32, NC_VIS_HD as i32, scale, st), "nc_attn")?;
                }
                let wo = lyr.wo.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16_to_f32(d_ao.ptr, wo, d_h_f32.ptr as *mut f32, s as i32, NC_VIS_H as i32, NC_VIS_H as i32, 1, st), "nc_wo")?; }

                let fnw = lyr.ffn_norm.ptr_on_gpu(&d_stage_n, st)?;
                unsafe { ck(v100_sm70_vis_rmsnorm_f32_to_f16(d_h_f32.ptr as *const f32, fnw, d_h_f16.ptr, s as i32, NC_VIS_H as i32, NC_VIS_EPS, st), "nc_fnorm")?; }
                let w1 = lyr.w1.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16(d_h_f16.ptr, w1, d_g1.ptr, s as i32, NC_VIS_INTER as i32, NC_VIS_H as i32, 0, st), "nc_w1")?; }
                let w3 = lyr.w3.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16(d_h_f16.ptr, w3, d_g3.ptr, s as i32, NC_VIS_INTER as i32, NC_VIS_H as i32, 0, st), "nc_w3")?; }
                unsafe { ck(v100_sm70_vis_swiglu_f16(d_g1.ptr, d_g3.ptr, d_g1.ptr, (s * NC_VIS_INTER) as i64, st), "nc_swiglu")?; }
                let w2 = lyr.w2.ptr_on_gpu(&d_stage_w, st)?;
                unsafe { ck(v100_sm70_vis_gemm_f16_to_f32(d_g1.ptr, w2, d_h_f32.ptr as *mut f32, s as i32, NC_VIS_H as i32, NC_VIS_INTER as i32, 1, st), "nc_w2")?; }
            }
            drop(d_q); drop(d_k); drop(d_v); drop(d_ao); drop(d_g1); drop(d_g3);

            // 4. pre_mm_projector_norm -> 2x2 patch_merger -> vision_language_adapter (GELU tanh)
            let pmn = g.pre_mm_norm.ptr_on_gpu(&d_stage_n, st)?;
            let d_merged = DevBuf::alloc(dev, m_tok * NC_VIS_MERGED_IN * 2)?;
            let d_mproj = DevBuf::alloc(dev, m_tok * NC_VIS_H * 2)?;
            let d_ad1 = DevBuf::alloc(dev, m_tok * NC_VIS_TEXT_H * 2)?;
            let d_out = DevBuf::alloc(dev, m_tok * NC_VIS_TEXT_H * 2)?;
            unsafe {
                ck(v100_sm70_vis_rmsnorm_f32_to_f16(d_h_f32.ptr as *const f32, pmn, d_h_f16.ptr, s as i32, NC_VIS_H as i32, NC_VIS_EPS, st), "nc_pmn")?;
                ck(v100_sm70_vis_patch_merge_2x2_f16(d_h_f16.ptr, d_merged.ptr, gh as i32, gw as i32, NC_VIS_H as i32, st), "nc_pmerge")?;
            }
            let pmw = g.patch_merger.ptr_on_gpu(&d_stage_w, st)?;
            unsafe { ck(v100_sm70_vis_gemm_f16(d_merged.ptr, pmw, d_mproj.ptr, m_tok as i32, NC_VIS_H as i32, NC_VIS_MERGED_IN as i32, 0, st), "nc_pm_gemm")?; }
            let win = g.adapter_w_in.ptr_on_gpu(&d_stage_w, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16(d_mproj.ptr, win, d_ad1.ptr, m_tok as i32, NC_VIS_TEXT_H as i32, NC_VIS_H as i32, 0, st), "nc_win")?;
                ck(v100_sm70_vis_gelu_f16(d_ad1.ptr, (m_tok * NC_VIS_TEXT_H) as i64, 1, st), "nc_gelu")?;
            }
            let wout = g.adapter_w_out.ptr_on_gpu(&d_stage_w, st)?;
            unsafe { ck(v100_sm70_vis_gemm_f16(d_ad1.ptr, wout, d_out.ptr, m_tok as i32, NC_VIS_TEXT_H as i32, NC_VIS_TEXT_H as i32, 0, st), "nc_wout")?; }

            let mut embeds_f16 = vec![0u16; m_tok * NC_VIS_TEXT_H];
            unsafe {
                ck(v100_sm70_memcpy_d2h(embeds_f16.as_mut_ptr() as *mut c_void, d_out.ptr, embeds_f16.len() * 2, st), "nc_vis_d2h")?;
                ck(v100_sm70_stream_sync(st), "nc_vis_sync")?;
            }
            Ok(NemoEncodedImage {
                grid_h: gh,
                grid_w: gw,
                h_tok: pre.h_tok,
                w_tok: pre.w_tok,
                num_img_tokens: m_tok,
                token_ids: nc_build_image_tokens(pre.h_tok, pre.w_tok),
                hash: pre.hash,
                embeds_f16,
            })
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::NemoVisionTower;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nc_image_tokens_and_rope() {
        let (ht, wt) = nc_image_to_num_tokens(336, 448, 1540);
        assert_eq!((ht, wt), (12, 16));
        let toks = nc_build_image_tokens(ht, wt);
        assert_eq!(toks.len(), 12 * 17);
        assert_eq!(toks.iter().filter(|&&t| t == NC_IMG_TOKEN_ID).count(), 192);
        assert_eq!(toks.iter().filter(|&&t| t == NC_IMG_BREAK_TOKEN_ID).count(), 11);
        assert_eq!(*toks.last().unwrap(), NC_IMG_END_TOKEN_ID);

        let (cos, sin) = nc_vision_cos_sin(24, 32);
        assert_eq!(cos.len(), 24 * 32 * 64);
        assert_eq!(sin.len(), 24 * 32 * 64);
        // (0, 0) has angle 0 -> cos=1, sin=0
        for j in 0..64 {
            assert!((cos[j] - 1.0).abs() < 1e-6);
            assert!(sin[j].abs() < 1e-6);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn test_nc_vision_golden_v100() {
        let dev = std::env::var("LUCY_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(7i32);
        let model_dir = Path::new("/raid/models/NemoChonk-Nano-95B-A7B-Preview");
        let img_path = "file:///tmp/lucy_vis_test.png";
        let golden_raw = std::fs::read("/tmp/nc_vis_golden_fp32.bin").expect("read nc golden");
        let golden: Vec<f32> = golden_raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let dec = crate::vision_decode::decode_image_source_to_rgb_local(img_path).expect("decode img");
        for mode in [NemoVisionMode::Vram, NemoVisionMode::Stream] {
            let t_load = std::time::Instant::now();
            let tower = NemoVisionTower::load_from_dir(model_dir, dev, mode).expect("load").expect("present");
            let t_enc = std::time::Instant::now();
            let enc = tower.encode_rgb(dec.h, dec.w, &dec.rgb).expect("encode");
            let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(enc.embeds_f16.len(), golden.len());
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&h16, &gf) in enc.embeds_f16.iter().zip(golden.iter()) {
                let af = f16_bits_to_f32(h16) as f64;
                let bf = gf as f64;
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!("[NC-GOLDEN {:?}] load={:.2}s enc={:.1}ms resident={:.1}MiB cosine={:.6}",
                mode, t_load.elapsed().as_secs_f64(), enc_ms, tower.resident_vram_bytes as f64 / 1048576.0, cos);
            assert!(cos >= 0.999, "NC Vision cosine too low: {}", cos);
        }
    }

    #[cfg(feature = "cuda")]
    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1F) as u32;
        let frac = (h & 0x3FF) as u32;
        if exp == 0 {
            if frac == 0 { return f32::from_bits(sign); }
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x400) == 0 { f <<= 1; e -= 1; }
            f &= 0x3FF;
            return f32::from_bits(sign | (e << 23) | (f << 13));
        } else if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}
