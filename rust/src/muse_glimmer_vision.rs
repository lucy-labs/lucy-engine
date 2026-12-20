//! Muse-Glimmer-1.5-30B 50-layer Native Vision Encoder (SM70 V100 / SM60 P100)
//! - Reads `model-00004-of-00004.safetensors` directly (no re-quantization needed)
//! - int4_affine (gs=32) for 200 modules + int8_symmetric (gs=32) for 100 modules + BF16 norms/patch/adapter/proj
//! - Auto-Tier memory placement:
//!   * `Vram`: keeps 1.54 GiB vision shard on GPU 0 for sub-100ms image encoding
//!   * `Stream`: keeps weights in Pinned Host RAM (0 MiB persistent VRAM) and streams 1 layer at a time (16GB cards)

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::vision_decode::decode_image_source_to_rgb_http;
use crate::safetensors::{SafetensorsIndex, TensorMeta};

struct VisShardedSt {
    shards: Vec<(PathBuf, SafetensorsIndex)>,
    map: HashMap<String, usize>,
}

impl VisShardedSt {
    fn open_vision(dir: &Path) -> Result<Self, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {}", dir.display(), e))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        paths.sort();
        let mut shards = Vec::new();
        let mut map = HashMap::new();
        for p in paths {
            let idx = SafetensorsIndex::from_file_filtered(&p, |k| k.contains("vision"))?;
            if idx.tensors.is_empty() {
                continue;
            }
            let si = shards.len();
            for k in idx.tensors.keys() {
                map.insert(k.clone(), si);
            }
            shards.push((p, idx));
        }
        Ok(Self { shards, map })
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorMeta> {
        let &si = self.map.get(name)?;
        self.shards[si].1.tensors.get(name)
    }
    fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let &si = self.map.get(name).ok_or_else(|| format!("vision tensor missing: {}", name))?;
        let (ref p, ref idx) = self.shards[si];
        let meta = idx.tensors.get(name).ok_or_else(|| format!("vision meta missing: {}", name))?;
        let len = meta.data_end - meta.data_start;
        let mut f = File::open(p).map_err(|e| format!("open {}: {}", p.display(), e))?;
        f.seek(SeekFrom::Start(meta.data_start as u64)).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| format!("read {}: {}", name, e))?;
        Ok(buf)
    }
}

pub const MG_VIS_LAYERS: usize = 50;
pub const MG_VIS_H: usize = 1536;
pub const MG_VIS_INTER: usize = 8960;
pub const MG_VIS_HEADS: usize = 16;
pub const MG_VIS_HD: usize = 96;
pub const MG_VIS_PATCH: usize = 14;
pub const MG_VIS_TEMPORAL: usize = 2;
pub const MG_VIS_PATCH_DIM: usize = MG_VIS_TEMPORAL * 3 * MG_VIS_PATCH * MG_VIS_PATCH; // 1176
pub const MG_VIS_MERGE: usize = 2;
pub const MG_VIS_POS_SIDE: usize = 32;
pub const MG_VIS_WINDOW_SIZE: usize = MG_VIS_POS_SIDE * MG_VIS_PATCH; // 448
pub const MG_VIS_OUT_H: usize = MG_VIS_H * MG_VIS_MERGE * MG_VIS_MERGE; // 6144
pub const MG_VIS_PROJ_H: usize = 4096;
pub const MG_VIS_TEXT_H: usize = 6656;
pub const MG_VIS_EPS: f32 = 1e-5;
pub const MG_VIS_ROPE_THETA: f32 = 10000.0;

pub const MG_IMAGE_START_ID: i32 = 200080;
pub const MG_IMAGE_END_ID: i32 = 200081;
pub const MG_IMAGE_PATCH_ID: i32 = 200092;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseVisionMode {
    Auto,
    Vram,
    Stream,
    Off,
}

pub fn muse_vision_mode_from_env() -> MuseVisionMode {
    match std::env::var("LUCY_MUSE_VISION_MODE")
        .unwrap_or_else(|_| "auto".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "vram" | "gpu" | "full" => MuseVisionMode::Vram,
        "stream" | "host" | "cpu" | "pinned" => MuseVisionMode::Stream,
        "off" | "0" | "false" | "none" => MuseVisionMode::Off,
        _ => MuseVisionMode::Auto,
    }
}

pub fn muse_vision_max_tokens_from_env() -> usize {
    std::env::var("LUCY_MUSE_VISION_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(64, 4096))
        .unwrap_or(2048)
}

/// Exact port of `MuseGlimmerImageProcessor.smart_resize` (`patch_size = 14 * 2 = 28`).
pub fn mg_smart_resize(height: usize, width: usize, max_tokens: usize) -> (usize, usize) {
    let ps = (MG_VIS_PATCH * MG_VIS_MERGE) as f64; // 28.0
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let mut ih = h / ps;
    let mut iw = w / ps;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    let mt = max_tokens.max(1) as f64;
    if ih * iw > mt {
        ih = (mt / ratio).sqrt();
        iw = ih * ratio;
    }
    let hs = [ih.floor() as isize, ih.ceil() as isize];
    let ws = [iw.floor() as isize, iw.ceil() as isize];
    let mut cands: Vec<(usize, usize)> = Vec::with_capacity(4);
    for &ch in &hs {
        for &cw in &ws {
            if ch >= 1 && cw >= 1 {
                let uh = ch as usize;
                let uw = cw as usize;
                if uh * uw <= max_tokens && !cands.contains(&(uh, uw)) {
                    cands.push((uh, uw));
                }
            }
        }
    }
    if cands.is_empty() {
        let mt_u = max_tokens.max(1);
        let mut fh = (ih.round().max(1.0) as usize).min(mt_u);
        let mut fw = (iw.round().max(1.0) as usize).min(mt_u);
        if fh.saturating_mul(fw) > mt_u {
            if fh >= fw {
                fh = (mt_u / fw).max(1);
            } else {
                fw = (mt_u / fh).max(1);
            }
        }
        cands.push((fh.max(1), fw.max(1)));
    }
    let target_aspect = h / w;
    let (best_h, best_w) = *cands
        .iter()
        .min_by(|a, b| {
            let da = ((a.0 as f64) / (a.1 as f64) - target_aspect).abs();
            let db = ((b.0 as f64) / (b.1 as f64) - target_aspect).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    (best_h * MG_VIS_PATCH * MG_VIS_MERGE, best_w * MG_VIS_PATCH * MG_VIS_MERGE)
}

/// Antialiased Lanczos-3 separable 2D resize (matches PIL/torchvision LANCZOS).
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

fn resize_rgb_lanczos3(rgb: &[u8], in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Vec<f32> {
    if in_h == out_h && in_w == out_w {
        return rgb.iter().map(|&v| v as f32).collect();
    }
    // Horizontal pass: [in_h, out_w, 3]
    let scale_x = (in_w as f64) / (out_w as f64);
    let filter_scale_x = scale_x.max(1.0);
    let support_x = 3.0 * filter_scale_x;
    let mut tmp = vec![0.0f32; in_h * out_w * 3];
    for ox in 0..out_w {
        let center = (ox as f64 + 0.5) * scale_x - 0.5;
        let lo = (center - support_x).ceil().max(0.0) as usize;
        let hi = ((center + support_x).floor() as isize).min(in_w as isize - 1).max(0) as usize;
        let mut ws = Vec::with_capacity(hi - lo + 1);
        let mut wsum = 0.0f64;
        for ix in lo..=hi {
            let w = lanczos3((ix as f64 - center) / filter_scale_x);
            ws.push(w);
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 0.0 };
        for y in 0..in_h {
            let mut r = 0.0f64;
            let mut g = 0.0f64;
            let mut b = 0.0f64;
            let row_off = y * in_w * 3;
            for (k, ix) in (lo..=hi).enumerate() {
                let w = ws[k] * inv;
                let p = row_off + ix * 3;
                r += (rgb[p] as f64) * w;
                g += (rgb[p + 1] as f64) * w;
                b += (rgb[p + 2] as f64) * w;
            }
            let dst = (y * out_w + ox) * 3;
            tmp[dst] = r.clamp(0.0, 255.0) as f32;
            tmp[dst + 1] = g.clamp(0.0, 255.0) as f32;
            tmp[dst + 2] = b.clamp(0.0, 255.0) as f32;
        }
    }
    // Vertical pass: [out_h, out_w, 3]
    let scale_y = (in_h as f64) / (out_h as f64);
    let filter_scale_y = scale_y.max(1.0);
    let support_y = 3.0 * filter_scale_y;
    let mut out = vec![0.0f32; out_h * out_w * 3];
    for oy in 0..out_h {
        let center = (oy as f64 + 0.5) * scale_y - 0.5;
        let lo = (center - support_y).ceil().max(0.0) as usize;
        let hi = ((center + support_y).floor() as isize).min(in_h as isize - 1).max(0) as usize;
        let mut ws = Vec::with_capacity(hi - lo + 1);
        let mut wsum = 0.0f64;
        for iy in lo..=hi {
            let w = lanczos3((iy as f64 - center) / filter_scale_y);
            ws.push(w);
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 0.0 };
        for ox in 0..out_w {
            let mut r = 0.0f64;
            let mut g = 0.0f64;
            let mut b = 0.0f64;
            for (k, iy) in (lo..=hi).enumerate() {
                let w = ws[k] * inv;
                let p = (iy * out_w + ox) * 3;
                r += (tmp[p] as f64) * w;
                g += (tmp[p + 1] as f64) * w;
                b += (tmp[p + 2] as f64) * w;
            }
            let dst = (oy * out_w + ox) * 3;
            out[dst] = r.clamp(0.0, 255.0) as f32;
            out[dst + 1] = g.clamp(0.0, 255.0) as f32;
            out[dst + 2] = b.clamp(0.0, 255.0) as f32;
        }
    }
    out
}

/// Preprocessed patches ready for `patch_embedding`: `[gh * gw, 1176]` in f16 bits.
#[derive(Clone)]
pub struct MgPreprocessedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_merged_tokens: usize,
    pub patches_f16: Vec<u16>,
    pub hash: u64,
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    crate::vision_decode::f32_to_f16_bits(val)
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn bf16_to_f16_bits(b: u16) -> u16 {
    f32_to_f16_bits(bf16_to_f32(b))
}

pub fn mg_preprocess_rgb(h: usize, w: usize, rgb: &[u8], max_tokens: usize) -> Result<MgPreprocessedImage, String> {
    let expected_rgb = h
        .checked_mul(w)
        .filter(|&px| px > 0 && px <= 16_000_000)
        .and_then(|px| px.checked_mul(3));
    if h == 0 || w == 0 || h > 8192 || w > 8192 || expected_rgb.map_or(true, |n| rgb.len() < n) {
        return Err(format!("잘못된 RGB 버퍼 또는 치수 초과: {}x{}, len={}", w, h, rgb.len()));
    }
    let (rh, rw) = mg_smart_resize(h, w, max_tokens);
    let resized = resize_rgb_lanczos3(rgb, h, w, rh, rw);
    let gh = rh / MG_VIS_PATCH;
    let gw = rw / MG_VIS_PATCH;
    let n_patches = gh * gw;
    let half_dim = 3 * MG_VIS_PATCH * MG_VIS_PATCH; // 588
    let mut patches_f16 = vec![0u16; n_patches * MG_VIS_PATCH_DIM];
    // FNV-1a hash of resized pixel values
    let mut hash: u64 = 0xcbf29ce484222325 ^ ((gh as u64) << 16) ^ (gw as u64);
    for gy in 0..gh {
        for gx in 0..gw {
            let p_idx = gy * gw + gx;
            let base = p_idx * MG_VIS_PATCH_DIM;
            for c in 0..3 {
                for py in 0..MG_VIS_PATCH {
                    let y = gy * MG_VIS_PATCH + py;
                    for px in 0..MG_VIS_PATCH {
                        let x = gx * MG_VIS_PATCH + px;
                        let v = resized[(y * rw + x) * 3 + c];
                        // IMAGENET_STANDARD_MEAN = 0.5, STD = 0.5 -> (v/255 - 0.5)/0.5 = v/127.5 - 1.0
                        let norm = (v / 255.0 - 0.5) / 0.5;
                        let bits = f32_to_f16_bits(norm);
                        let off = c * (MG_VIS_PATCH * MG_VIS_PATCH) + py * MG_VIS_PATCH + px;
                        // temporal_patch_size = 2: layout is (t, c, py, px)
                        patches_f16[base + off] = bits;
                        patches_f16[base + half_dim + off] = bits;
                        hash ^= bits as u64;
                        hash = hash.wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
    }
    Ok(MgPreprocessedImage {
        grid_h: gh,
        grid_w: gw,
        num_merged_tokens: (gh / MG_VIS_MERGE) * (gw / MG_VIS_MERGE),
        patches_f16,
        hash,
    })
}

/// Bilinear position embedding interpolation (`align_corners=False`, `padding="zeros"`).
/// `table_f32`: `[32 * 32, 1536]`, returns `[gh * gw, 1536]` in f16 bits.
pub fn mg_interpolate_pos_emb_f16(table_f32: &[f32], gh: usize, gw: usize) -> Vec<u16> {
    let side = MG_VIS_POS_SIDE as f32;
    let side_i = MG_VIS_POS_SIDE as isize;
    let mut out = vec![0u16; gh * gw * MG_VIS_H];

    let axis_taps = |idx: usize, size: usize| -> [(usize, f32); 2] {
        let src = (idx as f32 + 0.5) * side / (size as f32) - 0.5;
        let fl = src.floor();
        let fl_i = fl as isize;
        let mut res = [(0usize, 0.0f32); 2];
        for k in 0..2isize {
            let raw = fl_i + k;
            let clamped = raw.clamp(0, side_i - 1) as usize;
            let dist = (src - fl - (k as f32)).abs();
            let mut w = (1.0 - dist).max(0.0);
            if raw < 0 || raw >= side_i {
                w = 0.0;
            }
            res[k as usize] = (clamped, w);
        }
        res
    };

    for r in 0..gh {
        let ht = axis_taps(r, gh);
        for c in 0..gw {
            let wt = axis_taps(c, gw);
            let dst = &mut out[(r * gw + c) * MG_VIS_H..(r * gw + c + 1) * MG_VIS_H];
            let mut acc = [0.0f32; MG_VIS_H];
            for &(hr, hw) in &ht {
                if hw == 0.0 { continue; }
                for &(wc, ww) in &wt {
                    let w2 = hw * ww;
                    if w2 == 0.0 { continue; }
                    let row = &table_f32[(hr * MG_VIS_POS_SIDE + wc) * MG_VIS_H..(hr * MG_VIS_POS_SIDE + wc + 1) * MG_VIS_H];
                    for d in 0..MG_VIS_H {
                        acc[d] += row[d] * w2;
                    }
                }
            }
            for d in 0..MG_VIS_H {
                dst[d] = f32_to_f16_bits(acc[d]);
            }
        }
    }
    out
}

/// Exact port of `get_vision_window_index` (`spatial_merge_size = 1`, `window_size = 448`, `patch_size = 14`).
pub fn mg_window_index_and_seqlens(gh: usize, gw: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let win = MG_VIS_WINDOW_SIZE / MG_VIS_PATCH; // 32
    let pad_h = win - (gh % win);
    let pad_w = win - (gw % win);
    let nwh = (gh + pad_h) / win;
    let nww = (gw + pad_w) / win;
    let mut window_index: Vec<i32> = Vec::with_capacity(gh * gw);
    let mut cu_win: Vec<i32> = vec![0];
    for wh in 0..nwh {
        for ww in 0..nww {
            let mut cnt = 0i32;
            for dy in 0..win {
                let y = wh * win + dy;
                if y >= gh { continue; }
                for dx in 0..win {
                    let x = ww * win + dx;
                    if x >= gw { continue; }
                    window_index.push((y * gw + x) as i32);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                cu_win.push(*cu_win.last().unwrap() + cnt);
            }
        }
    }
    let mut rev = vec![0i32; gh * gw];
    for (new_pos, &orig_pos) in window_index.iter().enumerate() {
        rev[orig_pos as usize] = new_pos as i32;
    }
    (window_index, rev, cu_win)
}

/// Exact port of `MuseGlimmerVisionRotaryEmbedding` after `position_ids.flip(-1) + 1` and `window_index` reorder.
/// Returns `(cos, sin)` of shape `[gh * gw, 96]`.
pub fn mg_vision_cos_sin(_gh: usize, gw: usize, window_index: &[i32]) -> (Vec<f32>, Vec<f32>) {
    let spatial_dim = MG_VIS_HD / 2; // 48
    let half_s = spatial_dim / 2; // 24
    let mut inv_freq = [0.0f32; 24];
    for i in 0..half_s {
        inv_freq[i] = 1.0 / MG_VIS_ROPE_THETA.powf((2 * i) as f32 / (spatial_dim as f32));
    }
    let s = window_index.len();
    let mut cos = vec![0.0f32; s * MG_VIS_HD];
    let mut sin = vec![0.0f32; s * MG_VIS_HD];
    for (idx, &orig) in window_index.iter().enumerate() {
        let o = orig as usize;
        let h_id = (o / gw) as f32 + 1.0;
        let w_id = (o % gw) as f32 + 1.0;
        // position_ids = [h, w], flip(-1) + 1 -> [w+1, h+1]; freq = [w*inv, h*inv, w*inv, h*inv]
        let base = idx * MG_VIS_HD;
        for i in 0..half_s {
            let fw = w_id * inv_freq[i];
            let fh = h_id * inv_freq[i];
            let (sw, cw) = fw.sin_cos();
            let (sh, ch) = fh.sin_cos();
            cos[base + i] = cw;
            sin[base + i] = sw;
            cos[base + half_s + i] = ch;
            sin[base + half_s + i] = sh;
            cos[base + spatial_dim + i] = cw;
            sin[base + spatial_dim + i] = sw;
            cos[base + spatial_dim + half_s + i] = ch;
            sin[base + spatial_dim + half_s + i] = sh;
        }
    }
    (cos, sin)
}

#[derive(Clone)]
pub struct MuseEncodedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_tokens: usize,
    pub hash: u64,
    /// `[num_tokens, MG_VIS_TEXT_H (6656)]` in FP16 bits (post `perception_emb_norm`).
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
        fn v100_sm70_vis_deq_q4a_f16(packed: *const u8, scale: *const c_void, vmin: *const c_void, out: *mut c_void, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_deq_q8s_f16(weight: *const i8, scale: *const c_void, out: *mut c_void, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_layernorm_f32_to_f16(x: *const f32, w: *const c_void, b: *const c_void, y: *mut c_void, m: i32, d: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_rmsnorm_f32_to_f16(x: *const f32, w: *const c_void, y: *mut c_void, m: i32, d: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_add_bias_f16(x: *mut c_void, bias: *const c_void, m: i32, d: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_add_bias_f32(x: *mut f32, bias: *const c_void, m: i32, d: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_add_f16_to_f32(dst: *mut f32, src: *const c_void, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_vis_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, st: *mut c_void) -> i32;
        fn v100_sm70_vis_gelu_f16(x: *mut c_void, n: i64, tanh_approx: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_rope2d_f16(q: *mut c_void, k: *mut c_void, cos: *const f32, sin: *const f32, s: i32, nh: i32, hd: i32, mode: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_varlen_attn_f16(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, cu: *const i32, n_segs: i32, s: i32, nh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_gather_rows_f32(src: *const f32, idx: *const i32, dst: *mut f32, n_rows: i32, d: i32, st: *mut c_void) -> i32;
        fn v100_sm70_vis_patch_merge_2x2_f16(src: *const c_void, dst: *mut c_void, gh: i32, gw: i32, d: i32, st: *mut c_void) -> i32;
    }

    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 { Ok(()) } else { Err(format!("MG Vision CUDA error rc={} at {}", rc, ctx)) }
    }

    struct DevBuf { ptr: *mut c_void, bytes: usize, dev: i32 }
    unsafe impl Send for DevBuf {}
    unsafe impl Sync for DevBuf {}
    impl DevBuf {
        fn alloc(dev: i32, bytes: usize) -> Result<Self, String> {
            let b = bytes.max(64);
            let mut ptr = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev), "vis_set_dev")?;
                ck(v100_sm70_malloc(&mut ptr, b), "vis_malloc")?;
            }
            Ok(Self { ptr, bytes: b, dev })
        }
        fn upload(dev: i32, data: &[u8], st: *mut c_void) -> Result<Self, String> {
            let buf = Self::alloc(dev, data.len())?;
            unsafe {
                ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len(), st), "vis_h2d")?;
                ck(v100_sm70_stream_sync(st), "vis_h2d_sync")?;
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
                ck(v100_sm70_mg_host_alloc_pinned(&mut ptr, b), "vis_pinned_alloc")?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            }
            Ok(Self { ptr, bytes: data.len() })
        }
        fn as_ptr(&self) -> *const c_void { self.ptr as *const c_void }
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
                        return Err(format!("vision stage overflow: need {} > {}", h.bytes, stage.bytes));
                    }
                    unsafe {
                        ck(v100_sm70_memcpy_h2d(stage.ptr, h.as_ptr(), h.bytes, st), "vis_stage_h2d")?;
                    }
                    Ok(stage.ptr as *const c_void)
                }
            }
        }
    }

    struct Q4aStore {
        packed: BufStore,
        scale: BufStore,
        vmin: BufStore,
        bias: BufStore,
        n: i32,
        k: i32,
    }

    struct Q8sStore {
        weight: BufStore,
        scale: BufStore,
        bias: BufStore,
        n: i32,
        k: i32,
    }

    struct MgVisLayer {
        is_full: bool,
        norm1_w: BufStore,
        norm1_b: BufStore,
        norm2_w: BufStore,
        norm2_b: BufStore,
        q: Q4aStore,
        k: Q4aStore,
        v: Q8sStore,
        proj: Q4aStore,
        fc1: Q4aStore,
        fc2: Q8sStore,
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

    fn read_bf16_as_f16_bytes(st_files: &VisShardedSt, name: &str, expected_elems: usize) -> Result<Vec<u8>, String> {
        let info = st_files.tensor_info(name).ok_or_else(|| format!("vision tensor missing: {}", name))?;
        let raw = st_files.read_bytes(name)?;
        let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| format!("size overflow for {}", name))?;
        let out = match info.dtype.as_str() {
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
            other => return Err(format!("unsupported dtype {} for {}", other, name)),
        };
        if out.len() != expected_bytes {
            return Err(format!("vision tensor {} byte mismatch: got {}, expected {} ({} elems)", name, out.len(), expected_bytes, expected_elems));
        }
        Ok(out)
    }

    fn read_bf16_as_f32_vec(st_files: &VisShardedSt, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
        let info = st_files.tensor_info(name).ok_or_else(|| format!("vision tensor missing: {}", name))?;
        let raw = st_files.read_bytes(name)?;
        let out: Vec<f32> = match info.dtype.as_str() {
            "BF16" => {
                if raw.len() % 2 != 0 {
                    return Err(format!("unaligned BF16 bytes {} for {}", raw.len(), name));
                }
                raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
            }
            "F32" => {
                if raw.len() % 4 != 0 {
                    return Err(format!("unaligned F32 bytes {} for {}", raw.len(), name));
                }
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            }
            other => return Err(format!("unsupported pos_emb dtype {} for {}", other, name)),
        };
        if out.len() != expected_elems {
            return Err(format!("vision tensor {} elem mismatch: got {}, expected {}", name, out.len(), expected_elems));
        }
        Ok(out)
    }

    fn load_q4a(
        st_files: &VisShardedSt, dev: i32, prefix: &str, n: i32, k: i32, stream_mode: bool, st: *mut c_void,
    ) -> Result<Q4aStore, String> {
        if n <= 0 || k <= 0 || (k & 31) != 0 {
            return Err(format!("invalid Q4A shape {}x{} for {}", n, k, prefix));
        }
        let nu = n as usize;
        let ku = k as usize;
        let exp_pk = nu.checked_mul(ku / 2).ok_or_else(|| format!("Q4A packed overflow for {}", prefix))?;
        let exp_grp = nu.checked_mul(ku / 32).ok_or_else(|| format!("Q4A group overflow for {}", prefix))?;
        let pk = st_files.read_bytes(&format!("{}.weight_packed", prefix))?;
        if pk.len() != exp_pk {
            return Err(format!("{}.weight_packed size mismatch: got {}, expected {}", prefix, pk.len(), exp_pk));
        }
        let sc = read_bf16_as_f16_bytes(st_files, &format!("{}.weight_scale", prefix), exp_grp)?;
        let mn = read_bf16_as_f16_bytes(st_files, &format!("{}.weight_min", prefix), exp_grp)?;
        let bi = read_bf16_as_f16_bytes(st_files, &format!("{}.bias", prefix), nu)?;
        Ok(Q4aStore {
            packed: BufStore::create(dev, &pk, stream_mode, st)?,
            scale: BufStore::create(dev, &sc, stream_mode, st)?,
            vmin: BufStore::create(dev, &mn, stream_mode, st)?,
            bias: BufStore::create(dev, &bi, stream_mode, st)?,
            n,
            k,
        })
    }

    fn load_q8s(
        st_files: &VisShardedSt, dev: i32, prefix: &str, n: i32, k: i32, stream_mode: bool, st: *mut c_void,
    ) -> Result<Q8sStore, String> {
        if n <= 0 || k <= 0 || (k & 31) != 0 {
            return Err(format!("invalid Q8S shape {}x{} for {}", n, k, prefix));
        }
        let nu = n as usize;
        let ku = k as usize;
        let exp_wt = nu.checked_mul(ku).ok_or_else(|| format!("Q8S weight overflow for {}", prefix))?;
        let exp_grp = nu.checked_mul(ku / 32).ok_or_else(|| format!("Q8S group overflow for {}", prefix))?;
        let wt = st_files.read_bytes(&format!("{}.weight", prefix))?;
        if wt.len() != exp_wt {
            return Err(format!("{}.weight size mismatch: got {}, expected {}", prefix, wt.len(), exp_wt));
        }
        let sc = read_bf16_as_f16_bytes(st_files, &format!("{}.weight_scale", prefix), exp_grp)?;
        let bi = read_bf16_as_f16_bytes(st_files, &format!("{}.bias", prefix), nu)?;
        Ok(Q8sStore {
            weight: BufStore::create(dev, &wt, stream_mode, st)?,
            scale: BufStore::create(dev, &sc, stream_mode, st)?,
            bias: BufStore::create(dev, &bi, stream_mode, st)?,
            n,
            k,
        })
    }

    struct MuseVisionInner {
        dev_id: i32,
        stream_mode: bool,
        max_tokens: usize,
        stream: StreamWrap,
        pos_emb_f32: Vec<f32>,
        patch_emb: BufStore,
        ln_pre_w: BufStore,
        ln_pre_b: BufStore,
        ln_post_w: BufStore,
        ln_post_b: BufStore,
        adapter_fc1: BufStore,
        adapter_fc2: BufStore,
        vision_proj: BufStore,
        layers: Vec<MgVisLayer>,
        cache: VecDeque<(u64, Arc<MuseEncodedImage>)>,
    }

    pub struct MuseVisionTower {
        inner: Mutex<MuseVisionInner>,
        pub stream_mode: bool,
        pub dev_id: i32,
        pub resident_vram_bytes: usize,
    }

    impl MuseVisionTower {
        /// Load Muse-Glimmer 50L Vision Tower from `model_dir`.
        /// Returns `Ok(None)` if `LUCY_MUSE_VISION_MODE=off` or vision tensors are absent in the directory.
        pub fn load(model_dir: &Path, dev_id: i32, mode: MuseVisionMode) -> Result<Option<Self>, String> {
            if mode == MuseVisionMode::Off {
                return Ok(None);
            }
            let st_files = VisShardedSt::open_vision(model_dir)?;
            if st_files.tensor_info("model.vision_tower.patch_embedder.patch_embedding.weight").is_none() {
                return Ok(None);
            }
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            unsafe { ck(v100_sm70_mg_mem_info(dev_id, &mut free_b, &mut total_b), "vis_mem_info")?; }
            // Auto-tier: keep full 1.54 GiB shard in VRAM if >= 3.5 GiB free (32GB V100 or TP2/TP4), else Pinned Host streaming
            let stream_mode = match mode {
                MuseVisionMode::Vram => false,
                MuseVisionMode::Stream => true,
                MuseVisionMode::Auto => free_b < 3_500 * 1024 * 1024,
                MuseVisionMode::Off => return Ok(None),
            };
            let mut raw_st = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "vis_init_dev")?;
                ck(v100_sm70_stream_create(&mut raw_st), "vis_stream_create")?;
            }
            let stream = StreamWrap { raw: raw_st, dev: dev_id };
            let st = stream.raw;

            let pos_emb_f32 = read_bf16_as_f32_vec(&st_files, "model.vision_tower.patch_embedder.position_embedding_table.weight", MG_VIS_POS_SIDE * MG_VIS_POS_SIDE * MG_VIS_H)?;
            let patch_emb = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_tower.patch_embedder.patch_embedding.weight", MG_VIS_H * MG_VIS_PATCH_DIM)?, stream_mode, st)?;
            let ln_pre_w = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_tower.ln_pre.weight", MG_VIS_H)?, stream_mode, st)?;
            let ln_pre_b = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_tower.ln_pre.bias", MG_VIS_H)?, stream_mode, st)?;
            let ln_post_w = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_tower.ln_post.weight", MG_VIS_H)?, stream_mode, st)?;
            let ln_post_b = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_tower.ln_post.bias", MG_VIS_H)?, stream_mode, st)?;
            let adapter_fc1 = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_adapter.fc1.weight", MG_VIS_PROJ_H * MG_VIS_OUT_H)?, stream_mode, st)?;
            let adapter_fc2 = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_adapter.fc2.weight", MG_VIS_PROJ_H * MG_VIS_PROJ_H)?, stream_mode, st)?;
            let vision_proj = BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, "model.vision_projection.weight", MG_VIS_TEXT_H * MG_VIS_PROJ_H)?, stream_mode, st)?;

            let mut layers = Vec::with_capacity(MG_VIS_LAYERS);
            for il in 0..MG_VIS_LAYERS {
                let p = format!("model.vision_tower.layers.{}", il);
                let is_full = (il % 4 == 3) || (il == MG_VIS_LAYERS - 1);
                layers.push(MgVisLayer {
                    is_full,
                    norm1_w: BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, &format!("{}.norm1.weight", p), MG_VIS_H)?, stream_mode, st)?,
                    norm1_b: BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, &format!("{}.norm1.bias", p), MG_VIS_H)?, stream_mode, st)?,
                    norm2_w: BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, &format!("{}.norm2.weight", p), MG_VIS_H)?, stream_mode, st)?,
                    norm2_b: BufStore::create(dev_id, &read_bf16_as_f16_bytes(&st_files, &format!("{}.norm2.bias", p), MG_VIS_H)?, stream_mode, st)?,
                    q: load_q4a(&st_files, dev_id, &format!("{}.attn.q_proj", p), MG_VIS_H as i32, MG_VIS_H as i32, stream_mode, st)?,
                    k: load_q4a(&st_files, dev_id, &format!("{}.attn.k_proj", p), MG_VIS_H as i32, MG_VIS_H as i32, stream_mode, st)?,
                    v: load_q8s(&st_files, dev_id, &format!("{}.attn.v_proj", p), MG_VIS_H as i32, MG_VIS_H as i32, stream_mode, st)?,
                    proj: load_q4a(&st_files, dev_id, &format!("{}.attn.proj", p), MG_VIS_H as i32, MG_VIS_H as i32, stream_mode, st)?,
                    fc1: load_q4a(&st_files, dev_id, &format!("{}.mlp.fc1", p), MG_VIS_INTER as i32, MG_VIS_H as i32, stream_mode, st)?,
                    fc2: load_q8s(&st_files, dev_id, &format!("{}.mlp.fc2", p), MG_VIS_H as i32, MG_VIS_INTER as i32, stream_mode, st)?,
                });
            }
            unsafe { ck(v100_sm70_stream_sync(st), "vis_load_sync")?; }

            let resident_vram_bytes = if stream_mode {
                0
            } else {
                let mut b = patch_emb.bytes() + ln_pre_w.bytes() + ln_pre_b.bytes() + ln_post_w.bytes() + ln_post_b.bytes()
                    + adapter_fc1.bytes() + adapter_fc2.bytes() + vision_proj.bytes();
                for l in &layers {
                    b += l.norm1_w.bytes() + l.norm1_b.bytes() + l.norm2_w.bytes() + l.norm2_b.bytes()
                        + l.q.packed.bytes() + l.q.scale.bytes() + l.q.vmin.bytes() + l.q.bias.bytes()
                        + l.k.packed.bytes() + l.k.scale.bytes() + l.k.vmin.bytes() + l.k.bias.bytes()
                        + l.v.weight.bytes() + l.v.scale.bytes() + l.v.bias.bytes()
                        + l.proj.packed.bytes() + l.proj.scale.bytes() + l.proj.vmin.bytes() + l.proj.bias.bytes()
                        + l.fc1.packed.bytes() + l.fc1.scale.bytes() + l.fc1.vmin.bytes() + l.fc1.bias.bytes()
                        + l.fc2.weight.bytes() + l.fc2.scale.bytes() + l.fc2.bias.bytes();
                }
                b
            };
            let max_tokens = muse_vision_max_tokens_from_env();
            eprintln!(
                "[MG-VISION] loaded 50L ViT on GPU {} mode={} resident_vram={:.1} MiB max_tokens={}",
                dev_id,
                if stream_mode { "stream(pinned-ram)" } else { "vram" },
                resident_vram_bytes as f64 / (1024.0 * 1024.0),
                max_tokens
            );
            Ok(Some(Self {
                inner: Mutex::new(MuseVisionInner {
                    dev_id,
                    stream_mode,
                    max_tokens,
                    stream,
                    pos_emb_f32,
                    patch_emb,
                    ln_pre_w,
                    ln_pre_b,
                    ln_post_w,
                    ln_post_b,
                    adapter_fc1,
                    adapter_fc2,
                    vision_proj,
                    layers,
                    cache: VecDeque::with_capacity(16),
                }),
                stream_mode,
                dev_id,
                resident_vram_bytes,
            }))
        }

        pub fn encode_image_source(&self, source: &str) -> Result<Arc<MuseEncodedImage>, String> {
            let dec = decode_image_source_to_rgb_http(source)?;
            self.encode_rgb(dec.h, dec.w, &dec.rgb)
        }

        pub fn encode_rgb(&self, h: usize, w: usize, rgb: &[u8]) -> Result<Arc<MuseEncodedImage>, String> {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let pre = mg_preprocess_rgb(h, w, rgb, g.max_tokens)?;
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

        fn forward_locked(g: &MuseVisionInner, pre: &MgPreprocessedImage) -> Result<MuseEncodedImage, String> {
            let dev = g.dev_id;
            let st = g.stream.raw;
            let gh = pre.grid_h;
            let gw = pre.grid_w;
            let s = gh * gw;
            let m_tok = pre.num_merged_tokens;
            unsafe { ck(v100_sm70_set_device(dev), "vis_fwd_dev")?; }

            // Staging buffers (reused for all layers; allocated transiently so Stream mode keeps 0 MiB at rest)
            let max_w_f16_bytes = (MG_VIS_PROJ_H * MG_VIS_TEXT_H).max(MG_VIS_INTER * MG_VIS_H) * 2; // 54.5 MiB
            let d_deq = DevBuf::alloc(dev, max_w_f16_bytes)?;
            let d_stage_p = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_INTER * MG_VIS_H } else { 64 })?; // 13.7 MiB max (fc2 i8)
            let d_stage_s = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_INTER * (MG_VIS_H / 32) * 2 } else { 64 })?;
            let d_stage_m = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_INTER * (MG_VIS_H / 32) * 2 } else { 64 })?;
            let d_stage_b = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_INTER * 2 } else { 64 })?;
            let d_stage_nw = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_H * 2 } else { 64 })?;
            let d_stage_nb = DevBuf::alloc(dev, if g.stream_mode { MG_VIS_H * 2 } else { 64 })?;

            // Helper closures for Q4A / Q8S linear: Y = X @ W^T + bias (FP16 or FP32 residual accumulate)
            let run_q4a = |x_ptr: *const c_void, w: &Q4aStore, y_ptr: *mut c_void, m_rows: i32, acc: i32| -> Result<(), String> {
                let p_ptr = w.packed.ptr_on_gpu(&d_stage_p, st)?;
                let s_ptr = w.scale.ptr_on_gpu(&d_stage_s, st)?;
                let mn_ptr = w.vmin.ptr_on_gpu(&d_stage_m, st)?;
                let b_ptr = w.bias.ptr_on_gpu(&d_stage_b, st)?;
                unsafe {
                    ck(v100_sm70_vis_deq_q4a_f16(p_ptr as *const u8, s_ptr, mn_ptr, d_deq.ptr, w.n, w.k, st), "deq_q4a")?;
                    ck(v100_sm70_vis_gemm_f16(x_ptr, d_deq.ptr, y_ptr, m_rows, w.n, w.k, acc, st), "gemm_q4a")?;
                    ck(v100_sm70_vis_add_bias_f16(y_ptr, b_ptr, m_rows, w.n, st), "bias_q4a")?;
                }
                Ok(())
            };
            let run_q4a_f32 = |x_ptr: *const c_void, w: &Q4aStore, y_f32: *mut f32, m_rows: i32, acc: i32| -> Result<(), String> {
                let p_ptr = w.packed.ptr_on_gpu(&d_stage_p, st)?;
                let s_ptr = w.scale.ptr_on_gpu(&d_stage_s, st)?;
                let mn_ptr = w.vmin.ptr_on_gpu(&d_stage_m, st)?;
                let b_ptr = w.bias.ptr_on_gpu(&d_stage_b, st)?;
                unsafe {
                    ck(v100_sm70_vis_deq_q4a_f16(p_ptr as *const u8, s_ptr, mn_ptr, d_deq.ptr, w.n, w.k, st), "deq_q4a")?;
                    ck(v100_sm70_vis_gemm_f16_to_f32(x_ptr, d_deq.ptr, y_f32, m_rows, w.n, w.k, acc, st), "gemm_q4a_f32")?;
                    ck(v100_sm70_vis_add_bias_f32(y_f32, b_ptr, m_rows, w.n, st), "bias_q4a_f32")?;
                }
                Ok(())
            };
            let run_q8s = |x_ptr: *const c_void, w: &Q8sStore, y_ptr: *mut c_void, m_rows: i32, acc: i32| -> Result<(), String> {
                let w_ptr = w.weight.ptr_on_gpu(&d_stage_p, st)?;
                let s_ptr = w.scale.ptr_on_gpu(&d_stage_s, st)?;
                let b_ptr = w.bias.ptr_on_gpu(&d_stage_b, st)?;
                unsafe {
                    ck(v100_sm70_vis_deq_q8s_f16(w_ptr as *const i8, s_ptr, d_deq.ptr, w.n, w.k, st), "deq_q8s")?;
                    ck(v100_sm70_vis_gemm_f16(x_ptr, d_deq.ptr, y_ptr, m_rows, w.n, w.k, acc, st), "gemm_q8s")?;
                    ck(v100_sm70_vis_add_bias_f16(y_ptr, b_ptr, m_rows, w.n, st), "bias_q8s")?;
                }
                Ok(())
            };
            let run_q8s_f32 = |x_ptr: *const c_void, w: &Q8sStore, y_f32: *mut f32, m_rows: i32, acc: i32| -> Result<(), String> {
                let w_ptr = w.weight.ptr_on_gpu(&d_stage_p, st)?;
                let s_ptr = w.scale.ptr_on_gpu(&d_stage_s, st)?;
                let b_ptr = w.bias.ptr_on_gpu(&d_stage_b, st)?;
                unsafe {
                    ck(v100_sm70_vis_deq_q8s_f16(w_ptr as *const i8, s_ptr, d_deq.ptr, w.n, w.k, st), "deq_q8s")?;
                    ck(v100_sm70_vis_gemm_f16_to_f32(x_ptr, d_deq.ptr, y_f32, m_rows, w.n, w.k, acc, st), "gemm_q8s_f32")?;
                    ck(v100_sm70_vis_add_bias_f32(y_f32, b_ptr, m_rows, w.n, st), "bias_q8s_f32")?;
                }
                Ok(())
            };

            // 1. Patch embedding + bilinear pos_emb + ln_pre (FP32 residual stream)
            let px_bytes = unsafe { std::slice::from_raw_parts(pre.patches_f16.as_ptr() as *const u8, pre.patches_f16.len() * 2) };
            let d_px = DevBuf::upload(dev, px_bytes, st)?;
            let d_h_f32 = DevBuf::alloc(dev, s * MG_VIS_H * 4)?;
            let d_h_f32_tmp = DevBuf::alloc(dev, s * MG_VIS_H * 4)?;
            let d_h_f16 = DevBuf::alloc(dev, s * MG_VIS_H * 2)?;
            let pe_ptr = g.patch_emb.ptr_on_gpu(&d_deq, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16_to_f32(d_px.ptr, pe_ptr, d_h_f32.ptr as *mut f32, s as i32, MG_VIS_H as i32, MG_VIS_PATCH_DIM as i32, 0, st), "patch_emb")?;
            }
            drop(d_px);

            let pos_f16 = mg_interpolate_pos_emb_f16(&g.pos_emb_f32, gh, gw);
            let pos_bytes = unsafe { std::slice::from_raw_parts(pos_f16.as_ptr() as *const u8, pos_f16.len() * 2) };
            let d_pos = DevBuf::upload(dev, pos_bytes, st)?;
            let ln_pre_w = g.ln_pre_w.ptr_on_gpu(&d_stage_nw, st)?;
            let ln_pre_b = g.ln_pre_b.ptr_on_gpu(&d_stage_nb, st)?;
            unsafe {
                ck(v100_sm70_vis_add_f16_to_f32(d_h_f32.ptr as *mut f32, d_pos.ptr, (s * MG_VIS_H) as i64, st), "add_pos")?;
                ck(v100_sm70_vis_layernorm_f32_to_f16(d_h_f32.ptr as *const f32, ln_pre_w, ln_pre_b, d_h_f16.ptr, s as i32, MG_VIS_H as i32, MG_VIS_EPS, st), "ln_pre")?;
                ck(v100_sm70_vis_f16_to_f32(d_h_f16.ptr, d_h_f32_tmp.ptr as *mut f32, (s * MG_VIS_H) as i64, st), "ln_pre_f32")?;
            }
            drop(d_pos);

            // 2. Window reorder + RoPE cos/sin + cu_seqlens
            let (win_idx, rev_idx, cu_win) = mg_window_index_and_seqlens(gh, gw);
            let cu_full: [i32; 2] = [0, s as i32];
            let (cos, sin) = mg_vision_cos_sin(gh, gw, &win_idx);
            let d_win_idx = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(win_idx.as_ptr() as *const u8, win_idx.len() * 4) }, st)?;
            let d_rev_idx = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(rev_idx.as_ptr() as *const u8, rev_idx.len() * 4) }, st)?;
            let d_cu_win = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cu_win.as_ptr() as *const u8, cu_win.len() * 4) }, st)?;
            let d_cu_full = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cu_full.as_ptr() as *const u8, 8) }, st)?;
            let d_cos = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) }, st)?;
            let d_sin = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) }, st)?;
            unsafe {
                ck(v100_sm70_vis_gather_rows_f32(d_h_f32_tmp.ptr as *const f32, d_win_idx.ptr as *const i32, d_h_f32.ptr as *mut f32, s as i32, MG_VIS_H as i32, st), "win_gather")?;
            }

            // 3. 50 ViT layers (FP32 residual stream -> immune to BF16 >65504 outliers)
            let d_q = DevBuf::alloc(dev, s * MG_VIS_H * 2)?;
            let d_k = DevBuf::alloc(dev, s * MG_VIS_H * 2)?;
            let d_v = DevBuf::alloc(dev, s * MG_VIS_H * 2)?;
            let d_ao = DevBuf::alloc(dev, s * MG_VIS_H * 2)?;
            let d_mlp = DevBuf::alloc(dev, s * MG_VIS_INTER * 2)?;
            let scale = (MG_VIS_HD as f32).powf(-0.5);
            let n_win_segs = (cu_win.len() - 1) as i32;

            for lyr in &g.layers {
                let n1w = lyr.norm1_w.ptr_on_gpu(&d_stage_nw, st)?;
                let n1b = lyr.norm1_b.ptr_on_gpu(&d_stage_nb, st)?;
                unsafe {
                    ck(v100_sm70_vis_layernorm_f32_to_f16(d_h_f32.ptr as *const f32, n1w, n1b, d_h_f16.ptr, s as i32, MG_VIS_H as i32, MG_VIS_EPS, st), "n1")?;
                }
                run_q4a(d_h_f16.ptr, &lyr.q, d_q.ptr, s as i32, 0)?;
                run_q4a(d_h_f16.ptr, &lyr.k, d_k.ptr, s as i32, 0)?;
                run_q8s(d_h_f16.ptr, &lyr.v, d_v.ptr, s as i32, 0)?;
                unsafe {
                    ck(v100_sm70_vis_rope2d_f16(d_q.ptr, d_k.ptr, d_cos.ptr as *const f32, d_sin.ptr as *const f32, s as i32, MG_VIS_HEADS as i32, MG_VIS_HD as i32, 0, st), "rope2d")?;
                    let (cu_ptr, n_segs) = if lyr.is_full { (d_cu_full.ptr as *const i32, 1) } else { (d_cu_win.ptr as *const i32, n_win_segs) };
                    ck(v100_sm70_vis_varlen_attn_f16(d_q.ptr, d_k.ptr, d_v.ptr, d_ao.ptr, cu_ptr, n_segs, s as i32, MG_VIS_HEADS as i32, MG_VIS_HD as i32, scale, st), "attn")?;
                }
                // h_f32 += proj(ao)
                run_q4a_f32(d_ao.ptr, &lyr.proj, d_h_f32.ptr as *mut f32, s as i32, 1)?;

                let n2w = lyr.norm2_w.ptr_on_gpu(&d_stage_nw, st)?;
                let n2b = lyr.norm2_b.ptr_on_gpu(&d_stage_nb, st)?;
                unsafe {
                    ck(v100_sm70_vis_layernorm_f32_to_f16(d_h_f32.ptr as *const f32, n2w, n2b, d_h_f16.ptr, s as i32, MG_VIS_H as i32, MG_VIS_EPS, st), "n2")?;
                }
                run_q4a(d_h_f16.ptr, &lyr.fc1, d_mlp.ptr, s as i32, 0)?;
                unsafe {
                    ck(v100_sm70_vis_gelu_f16(d_mlp.ptr, (s * MG_VIS_INTER) as i64, 0, st), "mlp_gelu")?;
                }
                // h_f32 += fc2(mlp)
                run_q8s_f32(d_mlp.ptr, &lyr.fc2, d_h_f32.ptr as *mut f32, s as i32, 1)?;
            }
            drop(d_q); drop(d_k); drop(d_v); drop(d_ao); drop(d_mlp);

            // 4. Un-window -> ln_post -> pixel_shuffle (2x2 merge) -> vision_adapter -> vision_projection -> perception_emb_norm
            let ln_post_w = g.ln_post_w.ptr_on_gpu(&d_stage_nw, st)?;
            let ln_post_b = g.ln_post_b.ptr_on_gpu(&d_stage_nb, st)?;
            let d_merged = DevBuf::alloc(dev, m_tok * MG_VIS_OUT_H * 2)?;
            let d_ad1 = DevBuf::alloc(dev, m_tok * MG_VIS_PROJ_H * 2)?;
            let d_ad2 = DevBuf::alloc(dev, m_tok * MG_VIS_PROJ_H * 2)?;
            let d_proj_f32 = DevBuf::alloc(dev, m_tok * MG_VIS_TEXT_H * 4)?;
            let d_out = DevBuf::alloc(dev, m_tok * MG_VIS_TEXT_H * 2)?;
            unsafe {
                ck(v100_sm70_vis_gather_rows_f32(d_h_f32.ptr as *const f32, d_rev_idx.ptr as *const i32, d_h_f32_tmp.ptr as *mut f32, s as i32, MG_VIS_H as i32, st), "rev_gather")?;
                ck(v100_sm70_vis_layernorm_f32_to_f16(d_h_f32_tmp.ptr as *const f32, ln_post_w, ln_post_b, d_h_f16.ptr, s as i32, MG_VIS_H as i32, MG_VIS_EPS, st), "ln_post")?;
                ck(v100_sm70_vis_patch_merge_2x2_f16(d_h_f16.ptr, d_merged.ptr, gh as i32, gw as i32, MG_VIS_H as i32, st), "pixel_shuffle")?;
            }
            let af1 = g.adapter_fc1.ptr_on_gpu(&d_deq, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16(d_merged.ptr, af1, d_ad1.ptr, m_tok as i32, MG_VIS_PROJ_H as i32, MG_VIS_OUT_H as i32, 0, st), "ad_fc1")?;
                ck(v100_sm70_vis_gelu_f16(d_ad1.ptr, (m_tok * MG_VIS_PROJ_H) as i64, 0, st), "ad_gelu1")?;
            }
            let af2 = g.adapter_fc2.ptr_on_gpu(&d_deq, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16(d_ad1.ptr, af2, d_ad2.ptr, m_tok as i32, MG_VIS_PROJ_H as i32, MG_VIS_PROJ_H as i32, 0, st), "ad_fc2")?;
                ck(v100_sm70_vis_gelu_f16(d_ad2.ptr, (m_tok * MG_VIS_PROJ_H) as i64, 0, st), "ad_gelu2")?;
            }
            let vp = g.vision_proj.ptr_on_gpu(&d_deq, st)?;
            unsafe {
                ck(v100_sm70_vis_gemm_f16_to_f32(d_ad2.ptr, vp, d_proj_f32.ptr as *mut f32, m_tok as i32, MG_VIS_TEXT_H as i32, MG_VIS_PROJ_H as i32, 0, st), "vis_proj")?;
                ck(v100_sm70_vis_rmsnorm_f32_to_f16(d_proj_f32.ptr as *const f32, std::ptr::null(), d_out.ptr, m_tok as i32, MG_VIS_TEXT_H as i32, MG_VIS_EPS, st), "perc_norm")?;
            }

            let mut embeds_f16 = vec![0u16; m_tok * MG_VIS_TEXT_H];
            unsafe {
                ck(v100_sm70_memcpy_d2h(embeds_f16.as_mut_ptr() as *mut c_void, d_out.ptr, embeds_f16.len() * 2, st), "vis_d2h")?;
                ck(v100_sm70_stream_sync(st), "vis_sync")?;
            }
            Ok(MuseEncodedImage {
                grid_h: gh,
                grid_w: gw,
                num_tokens: m_tok,
                hash: pre.hash,
                embeds_f16,
            })
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::MuseVisionTower;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mg_smart_resize_and_window() {
        assert_eq!(mg_smart_resize(336, 448, 4096), (336, 448));
        let (rh, rw) = mg_smart_resize(2000, 3000, 1024);
        assert_eq!(rh % 28, 0);
        assert_eq!(rw % 28, 0);
        assert!((rh / 28) * (rw / 28) <= 1024);

        let (wi, ri, cu) = mg_window_index_and_seqlens(24, 32);
        assert_eq!(wi.len(), 24 * 32);
        assert_eq!(cu, vec![0, 768]);
        for (i, &orig) in wi.iter().enumerate() {
            assert_eq!(ri[orig as usize], i as i32);
        }
        // Larger than 32x32 window -> multiple windows
        let (wi2, ri2, cu2) = mg_window_index_and_seqlens(40, 40);
        assert_eq!(wi2.len(), 1600);
        assert_eq!(*cu2.last().unwrap(), 1600);
        assert_eq!(cu2.len(), 5); // 2x2 windows -> 4 segments + 0
        for (i, &orig) in wi2.iter().enumerate() {
            assert_eq!(ri2[orig as usize], i as i32);
        }
    }

    #[test]
    fn test_mg_rope_cos_sin_shape() {
        let (wi, _, _) = mg_window_index_and_seqlens(24, 32);
        let (cos, sin) = mg_vision_cos_sin(24, 32, &wi);
        assert_eq!(cos.len(), 768 * 96);
        assert_eq!(sin.len(), 768 * 96);
        // First half equals second half (interleaved [fw, fh, fw, fh])
        for i in 0..48 {
            assert!((cos[i] - cos[48 + i]).abs() < 1e-6);
            assert!((sin[i] - sin[48 + i]).abs() < 1e-6);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn test_mg_vision_golden_v100() {
        let dev = std::env::var("LUCY_TEST_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(7i32);
        let model_dir = Path::new("/raid/models/Muse-Glimmer-1.5-30B-INT4");
        let img_path = "file:///tmp/lucy_vis_test.png";
        let golden_raw = std::fs::read("/tmp/mg_vis_golden_fp32.bin").expect("read mg golden");
        let golden: Vec<f32> = golden_raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let dec = crate::vision_decode::decode_image_source_to_rgb_local(img_path).expect("decode img");
        for mode in [MuseVisionMode::Vram, MuseVisionMode::Stream] {
            let t_load = std::time::Instant::now();
            let tower = MuseVisionTower::load(model_dir, dev, mode).expect("load").expect("present");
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
            eprintln!("[MG-GOLDEN {:?}] load={:.2}s enc={:.1}ms resident={:.1}MiB cosine={:.6}",
                mode, t_load.elapsed().as_secs_f64(), enc_ms, tower.resident_vram_bytes as f64 / 1048576.0, cos);
            assert!(cos >= 0.999, "MG Vision cosine too low: {}", cos);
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

    #[test]
    fn test_mg_smart_resize_extreme_aspect_respects_budget() {
        let (rh, rw) = mg_smart_resize(1, 8192, 64);
        let toks = (rh / (MG_VIS_PATCH * MG_VIS_MERGE)) * (rw / (MG_VIS_PATCH * MG_VIS_MERGE));
        assert!(toks >= 1 && toks <= 64, "toks={} exceeded 64 ({}x{})", toks, rh, rw);
        let (rh2, rw2) = mg_smart_resize(8192, 1, 64);
        let toks2 = (rh2 / (MG_VIS_PATCH * MG_VIS_MERGE)) * (rw2 / (MG_VIS_PATCH * MG_VIS_MERGE));
        assert!(toks2 >= 1 && toks2 <= 64, "toks2={} exceeded 64 ({}x{})", toks2, rh2, rw2);
    }
}
