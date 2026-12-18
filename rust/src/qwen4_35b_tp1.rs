use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
fn read_exact_at_compat(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, offset)
}
#[cfg(windows)]
fn read_exact_at_compat(f: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof"));
        }
        offset += n as u64;
        let tmp = buf;
        buf = &mut tmp[n..];
    }
    Ok(())
}

use std::path::{Path, PathBuf};

use crate::safetensors::SafetensorsIndex;
use crate::tokenizer::{format_qwen3_chat, BpeTokenizer, ChatMessage};

const NUM_LAYERS: usize = 40;
const H: usize = 2048;
const HC: usize = 4;
const HC_H: usize = 8192;
const HC_LR: usize = 256;
const NUM_EXPERTS: usize = 256;
const EXPERTS_PER_RANK: usize = 256;
const TOP_K: usize = 8;
const MOE_INTER: usize = 512;
const SHARED_INTER: usize = 512;
const SHARED_INTER_RANK: usize = 512;
const VOCAB: usize = 248320;
const EOS_ID: i64 = 248044;
const PLE_LAYER: usize = 1;
const PLE_SHARDS: usize = 128;
const PLE_SHARD_ROWS: usize = 1_250_028;
const PLE_HEAD_DIM: usize = 128;
const PLE_NGRAM_HEADS: usize = 16;
const GDN_NKH_RANK: usize = 16;
const GDN_NVH_RANK: usize = 32;
const GDN_CONV_CH_RANK: usize = 8192;
const GDN_Z_RANK: usize = 4096;
const GQA_NQH_RANK: usize = 16;
const GQA_NKVH_RANK: usize = 2;
const GQA_HD: usize = 256;
const GQA_ROPE_DIM: usize = 64;
const ROPE_THETA: f32 = 10_000_000.0;
const RMS_EPS: f32 = 1e-6;

#[derive(Clone)]
struct TensorLoc {
    file: PathBuf,
    data_start: u64,
    nbytes: usize,
    dtype: String,
    shape: Vec<usize>,
}

fn index_model_dir(dir: &Path) -> Result<HashMap<String, TensorLoc>, String> {
    let mut map = HashMap::with_capacity(140_000);
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    for sp in shards {
        let sf = SafetensorsIndex::from_file(&sp)?;
        for (name, meta) in sf.tensors {
            map.insert(
                name,
                TensorLoc {
                    file: sp.clone(),
                    data_start: meta.data_start as u64,
                    nbytes: (meta.data_end - meta.data_start) as usize,
                    dtype: meta.dtype,
                    shape: meta.shape,
                },
            );
        }
    }
    Ok(map)
}

fn read_bytes(loc: &TensorLoc) -> Result<Vec<u8>, String> {
    let mut f = File::open(&loc.file).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(loc.data_start)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; loc.nbytes];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32(u: u16) -> f32 {
    let s = ((u >> 15) & 1) as u32;
    let e = ((u >> 10) & 31) as i32;
    let m = (u & 1023) as u32;
    let sign = if s != 0 { -1.0f32 } else { 1.0f32 };
    if e == 0 {
        sign * (m as f32) * 2.0f32.powi(-24)
    } else if e == 31 {
        0.0f32
    } else {
        sign * (1.0f32 + (m as f32) / 1024.0f32) * 2.0f32.powi(e - 15)
    }
}

#[inline]
fn f32_to_f16_u16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007fffff) >> 13;
    if exp <= 0 { return sign; }
    if exp >= 31 { return sign | 0x7c00; }
    sign | ((exp as u16) << 10) | (mant as u16)
}

#[inline]
fn fp8_e4m3_to_f32(v: u8) -> f32 {
    let sign = if (v & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((v >> 3) & 0x0f) as i32;
    let man = (v & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        sign * (1.0f32 + (man as f32) * 0.125f32) * 2.0f32.powi(exp - 7)
    }
}

fn read_f16_u16_vec(map: &HashMap<String, TensorLoc>, key: &str) -> Result<Vec<u16>, String> {
    let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
    let raw = read_bytes(loc)?;
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    if loc.dtype == "F16" {
        for i in 0..n { out.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])); }
    } else if loc.dtype == "BF16" {
        for i in 0..n {
            let b = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
            out.push(f32_to_f16_u16(bf16_to_f32(b)));
        }
    } else {
        return Err(format!("unexpected dtype {} for {}", loc.dtype, key));
    }
    Ok(out)
}

fn read_linear_f16(map: &HashMap<String, TensorLoc>, base: &str) -> Result<Vec<u16>, String> {
    let wk = format!("{}.weight", base);
    if map.contains_key(&wk) {
        return read_f16_u16_vec(map, &wk);
    }
    let pk = format!("{}.weight_packed", base);
    let sk = format!("{}.weight_scale", base);
    let zk = format!("{}.weight_zero_point", base);
    let loc_p = map.get(&pk).ok_or_else(|| format!("missing tensor: {} or {}", wk, pk))?;
    let loc_s = map.get(&sk).ok_or_else(|| format!("missing tensor: {}", sk))?;
    let loc_z = map.get(&zk).ok_or_else(|| format!("missing tensor: {}", zk))?;
    let n_rows = loc_p.shape[0];
    let k8 = loc_p.shape[1];
    let k_cols = k8 * 8;
    let n_g32 = k_cols / 32;
    let raw_p = read_bytes(loc_p)?;
    let raw_s = read_bytes(loc_s)?;
    let raw_z = read_bytes(loc_z)?;
    let mut out = vec![0u16; n_rows * k_cols];
    for r in 0..n_rows {
        let z_row = r >> 3;
        let z_sh = (r & 7) << 2;
        for g in 0..n_g32 {
            let s_idx = r * n_g32 + g;
            let sc = f16_to_f32(u16::from_le_bytes([raw_s[2 * s_idx], raw_s[2 * s_idx + 1]]));
            let z_idx = z_row * n_g32 + g;
            let zpack = u32::from_le_bytes([raw_z[4 * z_idx], raw_z[4 * z_idx + 1], raw_z[4 * z_idx + 2], raw_z[4 * z_idx + 3]]);
            let zp = ((zpack >> z_sh) & 0xF) as f32;
            for p in 0..4 {
                let p_idx = r * k8 + g * 4 + p;
                let wpack = u32::from_le_bytes([raw_p[4 * p_idx], raw_p[4 * p_idx + 1], raw_p[4 * p_idx + 2], raw_p[4 * p_idx + 3]]);
                let dst_base = r * k_cols + g * 32 + p * 8;
                for j in 0..8 {
                    let q = ((wpack >> (j << 2)) & 0xF) as f32;
                    out[dst_base + j] = f32_to_f16_u16((q - zp) * sc);
                }
            }
        }
    }
    Ok(out)
}

fn read_f32_vec(map: &HashMap<String, TensorLoc>, key: &str) -> Result<Vec<f32>, String> {
    let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
    let raw = read_bytes(loc)?;
    if loc.dtype == "BF16" {
        let n = raw.len() / 2;
        let mut out = Vec::with_capacity(n);
        for i in 0..n { out.push(bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]))); }
        Ok(out)
    } else if loc.dtype == "F32" {
        let n = raw.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n { out.push(f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])); }
        Ok(out)
    } else {
        Err(format!("unexpected dtype {} for {}", loc.dtype, key))
    }
}

fn read_i64_vec(map: &HashMap<String, TensorLoc>, key: &str) -> Result<Vec<i64>, String> {
    let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
    let raw = read_bytes(loc)?;
    let n = raw.len() / 8;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(i64::from_le_bytes([
            raw[8 * i], raw[8 * i + 1], raw[8 * i + 2], raw[8 * i + 3],
            raw[8 * i + 4], raw[8 * i + 5], raw[8 * i + 6], raw[8 * i + 7],
        ]));
    }
    Ok(out)
}

#[cfg(unix)]
struct PleMmap {
    ptr: *const u8,
    len: usize,
}
#[cfg(unix)]
unsafe impl Send for PleMmap {}
#[cfg(unix)]
unsafe impl Sync for PleMmap {}
#[cfg(unix)]
impl PleMmap {
    fn map_file(f: &File) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
        }
        let len = f.metadata().ok()?.len() as usize;
        if len == 0 { return None; }
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
        if p.is_null() || (p as isize) == -1 { return None; }
        Some(Self { ptr: p as *const u8, len })
    }
    #[inline(always)]
    fn slice(&self, off: usize, n: usize) -> Option<&[u8]> {
        if off.checked_add(n)? <= self.len {
            Some(unsafe { std::slice::from_raw_parts(self.ptr.add(off), n) })
        } else {
            None
        }
    }
}
#[cfg(unix)]
impl Drop for PleMmap {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { munmap(self.ptr as *mut std::ffi::c_void, self.len); }
        }
    }
}

struct HostPleTable35 {
    multipliers: [i64; 3],
    vocab_sizes: [i64; PLE_NGRAM_HEADS],
    offsets: [i64; PLE_NGRAM_HEADS],
    fp8_lut: [u16; 256],
    shard_locs: Vec<TensorLoc>,
    shard_files: Vec<File>,
    #[cfg(unix)]
    mmaps: Vec<PleMmap>,
    #[cfg(unix)]
    shard_mmap_idx: Vec<Option<usize>>,
}

impl HostPleTable35 {
    fn load(map: &HashMap<String, TensorLoc>) -> Result<Self, String> {
        let pref = format!("model.language_model.layers.{}.ple.ple_embedding", PLE_LAYER);
        let m_v = read_i64_vec(map, &format!("{}.layer_multipliers", pref))?;
        let vs_v = read_i64_vec(map, &format!("{}.ngram_heads_vocab_sizes", pref))?;
        let off_v = read_i64_vec(map, &format!("{}.ngram_heads_offsets", pref))?;
        let ws_v = read_f32_vec(map, &format!("{}.ngram_embedding.weight_scale", pref))?;
        let mut multipliers = [0i64; 3]; multipliers.copy_from_slice(&m_v);
        let mut vocab_sizes = [0i64; PLE_NGRAM_HEADS]; vocab_sizes.copy_from_slice(&vs_v);
        let mut offsets = [0i64; PLE_NGRAM_HEADS]; offsets.copy_from_slice(&off_v);
        let weight_scale = ws_v[0];
        let mut fp8_lut = [0u16; 256];
        for b in 0..256usize {
            fp8_lut[b] = f32_to_f16_u16(fp8_e4m3_to_f32(b as u8) * weight_scale);
        }
        let mut shard_locs = Vec::with_capacity(PLE_SHARDS);
        for s in 0..PLE_SHARDS {
            let k = format!("{}.ngram_embedding.shard_{}.weight", pref, s);
            shard_locs.push(map.get(&k).ok_or_else(|| format!("missing PLE shard {}", k))?.clone());
        }
        let mut shard_files = Vec::with_capacity(shard_locs.len());
        for loc in &shard_locs { shard_files.push(File::open(&loc.file).map_err(|e| e.to_string())?); }
        #[cfg(unix)]
        let (mmaps, shard_mmap_idx) = {
            let mut mmaps: Vec<PleMmap> = Vec::new();
            let mut path_to_idx: HashMap<PathBuf, Option<usize>> = HashMap::new();
            let mut shard_mmap_idx: Vec<Option<usize>> = Vec::with_capacity(shard_locs.len());
            for (si, loc) in shard_locs.iter().enumerate() {
                let midx = *path_to_idx.entry(loc.file.clone()).or_insert_with(|| {
                    PleMmap::map_file(&shard_files[si]).map(|mm| {
                        let idx = mmaps.len();
                        mmaps.push(mm);
                        idx
                    })
                });
                shard_mmap_idx.push(midx);
            }
            (mmaps, shard_mmap_idx)
        };
        Ok(Self {
            multipliers, vocab_sizes, offsets, fp8_lut, shard_locs, shard_files,
            #[cfg(unix)] mmaps,
            #[cfg(unix)] shard_mmap_idx,
        })
    }

    fn lookup_sequence(&self, prev2: &mut [i64; 2], input_ids: &[i64]) -> Result<Vec<u16>, String> {
        let mut hist = Vec::with_capacity(2 + input_ids.len());
        hist.push(prev2[0]); hist.push(prev2[1]); hist.extend_from_slice(input_ids);
        let total = hist.len();
        if total >= 2 { prev2[0] = hist[total - 2]; prev2[1] = hist[total - 1]; }
        let mut last_eos = vec![-1isize; total];
        let mut cur_eos: isize = -1;
        for i in 0..total {
            last_eos[i] = cur_eos;
            if hist[i] == EOS_ID { cur_eos = i as isize; }
        }
        let shift_at = |i: usize, sh: usize| -> i64 {
            if sh == 0 { return hist[i]; }
            let pos_in_seg = (i as isize) - (last_eos[i] + 1);
            if pos_in_seg >= (sh as isize) && i >= sh { hist[i - sh] } else { EOS_ID }
        };
        let mut out = vec![0u16; input_ids.len() * H];
        let mut row_buf = [0u8; PLE_HEAD_DIM];
        let lut = &self.fp8_lut;
        for (ti, pos) in (2..total).enumerate() {
            let t0 = shift_at(pos, 0); let t1 = shift_at(pos, 1); let t2 = shift_at(pos, 2);
            let mix2 = t0.wrapping_mul(self.multipliers[0]) ^ t1.wrapping_mul(self.multipliers[1]);
            let mix3 = mix2 ^ t2.wrapping_mul(self.multipliers[2]);
            for h_idx in 0..PLE_NGRAM_HEADS {
                let mixed = if h_idx < 8 { mix2 } else { mix3 };
                let gid = (mixed.rem_euclid(self.vocab_sizes[h_idx]) + self.offsets[h_idx]) as usize;
                let shard_id = gid / PLE_SHARD_ROWS;
                let local_row = gid % PLE_SHARD_ROWS;
                let byte_off = self.shard_locs[shard_id].data_start + (local_row * PLE_HEAD_DIM) as u64;
                let dst = &mut out[ti * H + h_idx * PLE_HEAD_DIM..ti * H + (h_idx + 1) * PLE_HEAD_DIM];
                #[cfg(unix)]
                if let Some(midx) = self.shard_mmap_idx[shard_id] {
                    if let Some(src_bytes) = self.mmaps[midx].slice(byte_off as usize, PLE_HEAD_DIM) {
                        for d in 0..PLE_HEAD_DIM {
                            dst[d] = lut[src_bytes[d] as usize];
                        }
                        continue;
                    }
                }
                read_exact_at_compat(&self.shard_files[shard_id], &mut row_buf, byte_off).map_err(|e| e.to_string())?;
                for d in 0..PLE_HEAD_DIM {
                    dst[d] = lut[row_buf[d] as usize];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use std::ffi::c_void;
    use std::sync::{Arc, Barrier};
    use std::time::Instant;
    use crate::serve_http::{handle_openai_conn, sample_from_candidates, SamplingParams, ServeReq, TokEvent};
    use crate::speculative::{verify_topk_sequence, RelaxConfig};
    #[derive(Clone)]
    enum StepCmd {
        Idle,
        RestoreFull {
            slot: usize,
            restore_cache_id: u64,
        },
        PrefillChunk {
            slot: usize,
            start_pos: usize,
            is_first: bool,
            is_last: bool,
            tokens: Vec<i64>,
            ple_flat: Vec<u16>,
            restore_cache_id: Option<u64>,
            save_cache_id: Option<u64>,
            evict_cache_ids: Vec<u64>,
            use_topk: bool,
        },
        Decode {
            slots: Vec<i32>,
            pos: Vec<i32>,
            tokens: Vec<i64>,
            ple_flat: Vec<u16>,
            use_topk: bool,
        },
        DecodeMtp {
            slot: usize,
            pos: usize,
            cur_tok: i64,
            ple_prev2: [i64; 2],
        },
    }

    extern "C" {
        fn v100_sm70_set_device(dev: i32) -> i32;
        fn v100_sm70_enable_peer_access(src: i32, dst: i32) -> i32;
        fn v100_sm70_stream_create(out: *mut *mut c_void) -> i32;
        fn v100_sm70_stream_destroy(st: *mut c_void) -> i32;
        fn v100_sm70_stream_sync(st: *mut c_void) -> i32;
        fn v100_sm70_malloc(out: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_free(p: *mut c_void) -> i32;
        fn v100_sm70_memset_zero(p: *mut c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_f16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_scale_silu_inplace_f16(x: *mut c_void, scale: f32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_expand_hc_f16(x: *const c_void, h: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_group_rmsnorm_f16(hi: *const c_void, w: *const c_void, ho: *mut c_void, m: i32, hc: i32, dim: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(hi: *const c_void, w: *const c_void, ho: *mut c_void, m: i32, hc: i32, dim: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_inject_f16(hi: *mut c_void, bo: *const c_void, ir: *const c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_gate_f16(kn: *const c_void, qn: *const c_void, v: *const c_void, go: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_add_f16(gv: *const c_void, gn: *const c_void, cs: *mut c_void, cw: *const c_void, hi: *mut c_void, m: i32, c: i32, prefill: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_router_topk_f16(rl: *const c_void, ids: *mut i32, ws: *mut f32, m: i32, ne: i32, tk: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_shared_gate_add_f16(mo: *mut c_void, so: *const c_void, gs: *const c_void, m: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_mtp_add_embed_f16(h4: *const c_void, e1: *const c_void, out4: *mut c_void, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_ab_batch_f16(x: *const c_void, wa: *const c_void, wb: *const c_void, al: *const f32, db: *const f32, dec: *mut f32, beta: *mut f32, b: i32, nvh: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, st32: *mut f32, out: *mut c_void, s: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prefill_causal_gated_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_repack_ct_awq_g32_to_w4a8_g128(wp: *const u32, wz: *const u32, ws: *const c_void, oqw: *mut u32, osc: *mut c_void, el: i32, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w4a8_g128_moe_ep4_f16(x_f16: *const c_void, gqw: *const u32, gsc: *const c_void, uqw: *const u32, usc: *const c_void, dqw: *const u32, dsc: *const c_void, ids: *const i32, ws: *const f32, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_down_silu_inj_f16(x: *const c_void, di: *const c_void, ds: *const c_void, lr: *mut c_void, ii: *const c_void, isc: *const c_void, io: *mut c_void, m: i32, hc_lr: i32, hc: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_dual_linear_f16(x: *const c_void, w0: *const c_void, s0: *const c_void, y0: *mut c_void, n0: i32, w1: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_triple_linear_f16(x: *const c_void, w0: *const c_void, s0: *const c_void, y0: *mut c_void, n0: i32, w1: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, w2: *const c_void, s2: *const c_void, y2: *mut c_void, n2: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_sh_down_gate_add_f16(sh_g: *const c_void, wi: *const c_void, ws: *const c_void, gs: *const c_void, moe_io: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_linear_f16(x: *const c_void, wi8: *const c_void, wsc: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_up_mix_2048_multim_f16(hn: *const c_void, lr: *const c_void, ui8: *const c_void, usc: *const c_void, mo: *mut c_void, m: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(x: *const c_void, gi8: *const c_void, gsc: *const c_void, ui8: *const c_void, usc: *const c_void, out: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_nvlink_allreduce_p2p128_f16(src: *const c_void, dst: *mut c_void, ps0: *const *mut c_void, ps1: *const *mut c_void, lf: *mut u32, pf: *const *mut u32, pdf: *const *mut u32, step: u32, n: i32, rank: i32, ws: i32, st: *mut c_void) -> i32;
        fn v100_sm70_argmax_batch_f16(logits: *const c_void, b: i32, n: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_begin_capture(st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_end_instantiate(st: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn v100_sm70_q4_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_batch_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, st32: *mut f32, out: *mut c_void, b: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, s: i32, d_pos_off: *const i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_verify_causal_gated_indirect(qi: *const c_void, gi: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, s: i32, d_pos_off: *const i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_mix_f16(hn: *const c_void, ml: *const c_void, mo: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gather_rows_vec_f16(xin: *const c_void, idx: *const i32, xout: *mut c_void, me: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_awq_g32_dequant_fast_nk_f16(qw: *const u32, qz: *const u32, sc: *const c_void, out: *mut c_void, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_scatter_add_weighted_f32(src: *const c_void, idx: *const i32, w: *const f32, y32: *mut f32, me: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f32_to_f16(src: *const f32, dst: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_2d_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_destroy(exec: *mut c_void) -> i32;
        fn v100_sm70_swiglu_f16(g: *const c_void, u: *const c_void, o: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_mix_vec_f16(hn: *const c_void, ml: *const c_void, mo: *mut c_void, m: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_moe_ep4_decode_f16(x: *const c_void, gqw: *const u32, gqz: *const u32, gsc: *const c_void, uqw: *const u32, uqz: *const u32, usc: *const c_void, dqw: *const u32, dqz: *const u32, dsc: *const c_void, ids: *const i32, ws: *const f32, mid: *mut c_void, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(x: *const c_void, gqw: *const u32, gqz: *const u32, gsc: *const c_void, uqw: *const u32, uqz: *const u32, usc: *const c_void, dqw: *const u32, dqz: *const u32, dsc: *const c_void, ids: *const i32, ws: *const f32, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_topk16_batch_f16(logits: *const c_void, b: i32, n: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(q: *const c_void, g: *const c_void, k_pool_i8: *const c_void, v_pool_i8: *const c_void, k_scale_f16: *const c_void, v_scale_f16: *const c_void, page_table: *const i32, slots: *const i32, pos_arr: *const i32, part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void, out: *mut c_void, b: i32, max_pages_per_slot: i32, nqh: i32, nkvh: i32, hd: i32, num_splits: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(gv: *const c_void, gn: *const c_void, cs: *mut c_void, cw: *const c_void, hio: *mut c_void, slots: *const i32, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_slots_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, slots: *const i32, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(qkv: *const c_void, z: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, sf: *mut f32, out: *mut c_void, slots: *const i32, b: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_paged_q8(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, ks: *mut c_void, vs: *mut c_void, pt: *const i32, slot: i32, max_pages_per_slot: i32, s: i32, pos_offset: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prefill_causal_gated_paged_q8(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, ks: *const c_void, vs: *const c_void, pt: *const i32, slot: i32, max_pages_per_slot: i32, out: *mut c_void, s: i32, pos_offset: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, ks: *mut c_void, vs: *mut c_void, pt: *const i32, slots: *const i32, pos: *const i32, b: i32, max_pages_per_slot: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, ks: *const c_void, vs: *const c_void, pt: *const i32, slots: *const i32, pos: *const i32, out: *mut c_void, b: i32, max_pages_per_slot: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_p2p128_hc_inject_2048_smallm_graph(hyper_io: *mut c_void, inject_raw: *const c_void, ps0: *const *mut c_void, ps1: *const *mut c_void, lf: *mut u32, pf: *const *mut u32, pdf: *const *mut u32, d_ar_seq: *mut u32, m: i32, bank: i32, rank: i32, ws: i32, st: *mut c_void) -> i32;
    }

    fn dev_alloc(bytes: usize) -> Result<*mut c_void, String> {
        let mut p: *mut c_void = std::ptr::null_mut();
        unsafe { if v100_sm70_malloc(&mut p, bytes) != 0 { return Err(format!("cudaMalloc({}) failed", bytes)); } }
        Ok(p)
    }

    fn upload_u16(v: &[u16], st: *mut c_void) -> Result<*mut c_void, String> {
        let p = dev_alloc(v.len() * 2)?;
        unsafe { if v100_sm70_memcpy_h2d(p, v.as_ptr() as *const c_void, v.len() * 2, st) != 0 { return Err("h2d failed".into()); } }
        Ok(p)
    }

    fn upload_f32(v: &[f32], st: *mut c_void) -> Result<*mut f32, String> {
        let p = dev_alloc(v.len() * 4)? as *mut f32;
        unsafe { if v100_sm70_memcpy_h2d(p as *mut c_void, v.as_ptr() as *const c_void, v.len() * 4, st) != 0 { return Err("h2d f32 failed".into()); } }
        Ok(p)
    }

    #[derive(Clone, Copy)]
    struct W8Mat { i8p: *mut c_void, sc: *mut c_void }

    fn upload_w8a16(v: &[u16], rows: usize, cols: usize, st: *mut c_void) -> Result<W8Mat, String> {
        let mut qi = vec![0u8; rows * cols];
        let mut sc_u16 = vec![0u16; rows];
        for r in 0..rows {
            let row = &v[r * cols..(r + 1) * cols];
            let mut amax = 0.0f32;
            for &u in row { let a = f16_to_f32(u).abs(); if a > amax { amax = a; } }
            let sc = (amax / 127.0f32).max(1e-8f32);
            let inv = 1.0f32 / sc;
            sc_u16[r] = f32_to_f16_u16(sc);
            let dst = &mut qi[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let q = (f16_to_f32(row[c]) * inv).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q as u8;
            }
        }
        let i8p = dev_alloc(qi.len())?;
        unsafe { if v100_sm70_memcpy_h2d(i8p, qi.as_ptr() as *const c_void, qi.len(), st) != 0 { return Err("w8 h2d failed".into()); } }
        let sc = upload_u16(&sc_u16, st)?;
        Ok(W8Mat { i8p, sc })
    }

    fn slice_rows_u16(v: &[u16], cols: usize, r0: usize, n_rows: usize) -> Vec<u16> {
        v[r0 * cols..(r0 + n_rows) * cols].to_vec()
    }


    fn maybe_merge_lm_head_lora_shard(shard: &mut [u16], row_start: usize, n_rows: usize, cols: usize) -> Result<(), String> {
        let path = match std::env::var("LUCY_LM_HEAD_LORA") {
            Ok(v) if !v.trim().is_empty() => v,
            _ => return Ok(()),
        };
        let lm = index_model_dir(Path::new(&path))?;
        let a_f32 = read_f32_vec(&lm, "base_model.model.lm_head.lora_A.weight")?;
        let b_f32 = read_f32_vec(&lm, "base_model.model.lm_head.lora_B.weight")?;
        let rank = a_f32.len() / cols;
        if rank == 0 || b_f32.len() < (row_start + n_rows) * rank {
            return Err("invalid lm_head LoRA shape".into());
        }
        for i in 0..n_rows {
            let b_row = &b_f32[(row_start + i) * rank..(row_start + i + 1) * rank];
            let dst = &mut shard[i * cols..(i + 1) * cols];
            for k in 0..cols {
                let mut delta = 0.0f32;
                for rr in 0..rank {
                    delta += b_row[rr] * a_f32[rr * cols + k];
                }
                dst[k] = f32_to_f16_u16(f16_to_f32(dst[k]) + delta);
            }
        }
        Ok(())
    }

    fn slice_cols_u16(v: &[u16], rows: usize, cols: usize, c0: usize, n_cols: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(rows * n_cols);
        for r in 0..rows { out.extend_from_slice(&v[r * cols + c0..r * cols + c0 + n_cols]); }
        out
    }

    fn pack_ct_experts_w4a8(
        map: &HashMap<String, TensorLoc>,
        exp_prefix: &str,
        e_start: usize,
        proj: &str,
        k_dim: usize,
        n_dim: usize,
        st: *mut c_void,
    ) -> Result<(*mut u32, *mut c_void), String> {
        let k8 = k_dim / 8;
        let n_g32 = k_dim / 32;
        let n_z = n_dim / 8;
        let mut h_wp = vec![0u8; EXPERTS_PER_RANK * n_dim * k8 * 4];
        let mut h_wz = vec![0u8; EXPERTS_PER_RANK * n_z * n_g32 * 4];
        let mut h_ws = vec![0u8; EXPERTS_PER_RANK * n_dim * n_g32 * 2];
        let bp = n_dim * k8 * 4;
        let bz = n_z * n_g32 * 4;
        let bs = n_dim * n_g32 * 2;
        for le in 0..EXPERTS_PER_RANK {
            let e = e_start + le;
            let p = format!("{}.{}.{}", exp_prefix, e, proj);
            let lp = map.get(&format!("{}.weight_packed", p)).ok_or_else(|| format!("missing {}.weight_packed", p))?;
            let lz = map.get(&format!("{}.weight_zero_point", p)).ok_or_else(|| format!("missing {}.weight_zero_point", p))?;
            let ls = map.get(&format!("{}.weight_scale", p)).ok_or_else(|| format!("missing {}.weight_scale", p))?;
            let rp = read_bytes(lp)?; let rz = read_bytes(lz)?; let rs = read_bytes(ls)?;
            h_wp[le * bp..(le + 1) * bp].copy_from_slice(&rp);
            if rz.len() == bz {
                h_wz[le * bz..(le + 1) * bz].copy_from_slice(&rz);
            } else if rz.len() * 4 == bz {
                let n_g128 = n_g32 / 4;
                let dst = &mut h_wz[le * bz..(le + 1) * bz];
                for r in 0..n_z {
                    for g in 0..n_g128 {
                        let s_off = (r * n_g128 + g) * 4;
                        let v = &rz[s_off..s_off + 4];
                        for sub in 0..4 {
                            let d_off = (r * n_g32 + g * 4 + sub) * 4;
                            dst[d_off..d_off + 4].copy_from_slice(v);
                        }
                    }
                }
            } else {
                return Err(format!("unexpected wz len {} vs bz {} for {}", rz.len(), bz, p));
            }
            let bf16_to_f16 = |b: u16| -> u16 {
                let f = f32::from_bits((b as u32) << 16);
                let bits = f.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xFF) as i32;
                let mant = bits & 0x7FFFFF;
                if exp == 255 { return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }; }
                let e = exp - 127 + 15;
                if e >= 31 { return sign | 0x7BFF; }
                if e <= 0 {
                    if e < -10 { return sign; }
                    let m = (mant | 0x800000) >> (1 - e + 13);
                    return sign | (m as u16);
                }
                sign | ((e as u16) << 10) | ((mant >> 13) as u16)
            };
            let is_bf16 = ls.dtype == "BF16";
            let conv_u16 = |bytes: &[u8]| -> [u8; 2] {
                let v = u16::from_le_bytes([bytes[0], bytes[1]]);
                let out = if is_bf16 { bf16_to_f16(v) } else { v };
                out.to_le_bytes()
            };
            if rs.len() == bs {
                if !is_bf16 {
                    h_ws[le * bs..(le + 1) * bs].copy_from_slice(&rs);
                } else {
                    let dst = &mut h_ws[le * bs..(le + 1) * bs];
                    for i in (0..bs).step_by(2) {
                        let c = conv_u16(&rs[i..i + 2]);
                        dst[i..i + 2].copy_from_slice(&c);
                    }
                }
            } else if rs.len() * 4 == bs {
                let n_g128 = n_g32 / 4;
                let dst = &mut h_ws[le * bs..(le + 1) * bs];
                for r in 0..n_dim {
                    for g in 0..n_g128 {
                        let s_off = (r * n_g128 + g) * 2;
                        let c = conv_u16(&rs[s_off..s_off + 2]);
                        for sub in 0..4 {
                            let d_off = (r * n_g32 + g * 4 + sub) * 2;
                            dst[d_off..d_off + 2].copy_from_slice(&c);
                        }
                    }
                }
            } else {
                return Err(format!("unexpected ws len {} vs bs {} for {}", rs.len(), bs, p));
            }
        }
        let d_wp = dev_alloc(h_wp.len())? as *mut u32;
        let d_wz = dev_alloc(h_wz.len())? as *mut u32;
        let d_ws = dev_alloc(h_ws.len())?;
        let d_oqw = dev_alloc(EXPERTS_PER_RANK * n_dim * k8 * 4)? as *mut u32;
        let d_osc = dev_alloc(EXPERTS_PER_RANK * n_dim * (k_dim / 128) * 2)?;
        unsafe {
            v100_sm70_memcpy_h2d(d_wp as *mut c_void, h_wp.as_ptr() as *const c_void, h_wp.len(), st);
            v100_sm70_memcpy_h2d(d_wz as *mut c_void, h_wz.as_ptr() as *const c_void, h_wz.len(), st);
            v100_sm70_memcpy_h2d(d_ws, h_ws.as_ptr() as *const c_void, h_ws.len(), st);
            assert_eq!(v100_sm70_repack_ct_awq_g32_to_w4a8_g128(d_wp, d_wz, d_ws, d_oqw, d_osc, EXPERTS_PER_RANK as i32, k_dim as i32, n_dim as i32, st), 0);
            v100_sm70_stream_sync(st);
            v100_sm70_free(d_wp as *mut c_void);
            v100_sm70_free(d_wz as *mut c_void);
            v100_sm70_free(d_ws);
        }
        Ok((d_oqw, d_osc))
    }

    #[derive(Clone, Copy)]
    struct P2pRing { s0: [usize; 4], s1: [usize; 4], flags: [usize; 4], done_flags: [usize; 4] }

    pub fn run_q35_tp1_mtp_generate(model_dir: &str, k_draft: usize, max_new_tokens: usize) -> Result<(), String> {
        let dev: i32 = std::env::var("LUCY_DEV").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(4);
        let devs = [dev];
        let r = 0usize;
        let dir = Path::new(model_dir);
        let map = index_model_dir(dir)?;
        let ple_host = HostPleTable35::load(&map)?;
        let embed_host = read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?;
        let tok = BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?;
        let max_m: usize = (1 + k_draft).max(8);
        unsafe { v100_sm70_set_device(dev); }
        let mut st: *mut c_void = std::ptr::null_mut();
        unsafe { if v100_sm70_stream_create(&mut st) != 0 { return Err("stream_create failed".into()); } }
        let t_load = Instant::now();
        let e_start = 0usize;

                struct W8Hc { hc_norm: *mut c_void, down: W8Mat, up: W8Mat, inject: Option<W8Mat> }
                struct W8Gdn { in_qkv: W8Mat, in_z: W8Mat, in_a: *mut c_void, in_b: *mut c_void, conv1d: *mut c_void, a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void, out_proj: W8Mat }
                struct W8Gqa { q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat, q_norm: *mut c_void, k_norm: *mut c_void }
                enum W8Attn { Gdn(W8Gdn), Gqa(W8Gqa) }
                struct PleGpu { key_proj: *mut c_void, value_proj: *mut c_void, norm_key: *mut c_void, norm_query: *mut c_void, norm_conv: *mut c_void, conv1d: *mut c_void }
                struct W8Moe { router: W8Mat, sh_gate: W8Mat, sh_up: W8Mat, sh_down: W8Mat, sh_gate_scalar: *mut c_void, gate_qw: *mut u32, gate_sc: *mut c_void, up_qw: *mut u32, up_sc: *mut c_void, down_qw: *mut u32, down_sc: *mut c_void }
                struct W8Layer { ple: Option<PleGpu>, attn_hc: W8Hc, attn: W8Attn, mlp_hc: W8Hc, moe: W8Moe }

                let load_hc_w8 = |pref: &str, use_inj: bool| -> Result<W8Hc, String> {
                    Ok(W8Hc {
                        hc_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.hc_norm.weight", pref))?, st)?,
                        down: upload_w8a16(&read_linear_f16(&map, &format!("{}.input_mix_weight_down", pref))?, HC_LR, HC_H, st)?,
                        up: upload_w8a16(&read_linear_f16(&map, &format!("{}.input_mix_weight_up", pref))?, HC_H, HC_LR, st)?,
                        inject: if use_inj { Some(upload_w8a16(&read_linear_f16(&map, &format!("{}.block_inject_weight", pref))?, HC, HC_H, st)?) } else { None },
                    })
                };

                let mut layers = Vec::with_capacity(NUM_LAYERS);
                for l in 0..NUM_LAYERS {
                    let p = format!("model.language_model.layers.{}", l);
                    let ple = if l == PLE_LAYER {
                        Some(PleGpu {
                            key_proj: upload_u16(&read_linear_f16(&map, &format!("{}.ple.key_proj", p))?, st)?,
                            value_proj: upload_u16(&read_linear_f16(&map, &format!("{}.ple.value_proj", p))?, st)?,
                            norm_key: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_key.weight", p))?, st)?,
                            norm_query: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_query.weight", p))?, st)?,
                            norm_conv: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_conv.weight", p))?, st)?,
                            conv1d: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.conv1d.weight", p))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc_w8(&format!("{}.attn_hyper_connection", p), true)?;
                    let mlp_hc = load_hc_w8(&format!("{}.mlp_hyper_connection", p), true)?;
                    let attn = if l % 4 == 3 {
                        let qp_full = read_linear_f16(&map, &format!("{}.self_attn.q_proj", p))?;
                        let kp_full = read_linear_f16(&map, &format!("{}.self_attn.k_proj", p))?;
                        let vp_full = read_linear_f16(&map, &format!("{}.self_attn.v_proj", p))?;
                        let op_full = read_linear_f16(&map, &format!("{}.self_attn.o_proj", p))?;
                        let kv_idx = r / 2;
                        W8Attn::Gqa(W8Gqa {
                            q_proj: upload_w8a16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&kp_full, GQA_NKVH_RANK * GQA_HD, H, st)?,
                            v_proj: upload_w8a16(&vp_full, GQA_NKVH_RANK * GQA_HD, H, st)?,
                            o_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 16 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_sh = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_qkv", p))?;
                        let conv_sh = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let z_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_z", p))?;
                        let a_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_a", p))?;
                        let b_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_b", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        let op_full = read_linear_f16(&map, &format!("{}.linear_attn.out_proj", p))?;
                        W8Attn::Gdn(W8Gdn {
                            in_qkv: upload_w8a16(&qkv_sh, GDN_CONV_CH_RANK, H, st)?,
                            in_z: upload_w8a16(&slice_rows_u16(&z_full, H, r * GDN_Z_RANK, GDN_Z_RANK), GDN_Z_RANK, H, st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            dt_bias: upload_f32(&db_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 32 * 128, r * GDN_Z_RANK, GDN_Z_RANK), H, GDN_Z_RANK, st)?,
                        })
                    };
                    let sh_g_full = read_linear_f16(&map, &format!("{}.mlp.shared_expert.gate_proj", p))?;
                    let sh_u_full = read_linear_f16(&map, &format!("{}.mlp.shared_expert.up_proj", p))?;
                    let sh_d_full = read_linear_f16(&map, &format!("{}.mlp.shared_expert.down_proj", p))?;
                    let ep = format!("{}.mlp.experts", p);
                    let (gate_qw, gate_sc) = pack_ct_experts_w4a8(&map, &ep, e_start, "gate_proj", H, MOE_INTER, st)?;
                    let (up_qw, up_sc) = pack_ct_experts_w4a8(&map, &ep, e_start, "up_proj", H, MOE_INTER, st)?;
                    let (down_qw, down_sc) = pack_ct_experts_w4a8(&map, &ep, e_start, "down_proj", MOE_INTER, H, st)?;
                    let moe = W8Moe {
                        router: upload_w8a16(&read_linear_f16(&map, &format!("{}.mlp.gate", p))?, NUM_EXPERTS, H, st)?,
                        sh_gate: upload_w8a16(&slice_rows_u16(&sh_g_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_up: upload_w8a16(&slice_rows_u16(&sh_u_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_down: upload_w8a16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), H, SHARED_INTER_RANK, st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_sc, up_qw, up_sc, down_qw, down_sc,
                    };
                    layers.push(W8Layer { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc_w8("model.language_model.hyper_connection_mixer", false)?;
                let vocab_rank = VOCAB;
                let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                let mut lm_sh = slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank);
                maybe_merge_lm_head_lora_shard(&mut lm_sh, r * vocab_rank, vocab_rank, H)?;
                let lm_head = upload_w8a16(&lm_sh, vocab_rank, H, st)?;

                let mtp_norm_emb = upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_embedding.weight")?, st)?;
                let mtp_norm_hid = upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_hidden.weight")?, st)?;
                let mtp_fc_emb = upload_w8a16(&read_linear_f16(&map, "mtp.fc_embedding")?, H, H, st)?;
                let mtp_fc_hid = upload_w8a16(&read_linear_f16(&map, "mtp.fc_hidden")?, H, H, st)?;
                let mtp_attn_hc = load_hc_w8("mtp.layers.0.attn_hyper_connection", true)?;
                let mtp_mlp_hc = load_hc_w8("mtp.layers.0.mlp_hyper_connection", true)?;
                let mtp_final_hc = load_hc_w8("mtp.hyper_connection_mixer", false)?;
                let kv_idx = r / 2;
                let mq = read_linear_f16(&map, "mtp.layers.0.self_attn.q_proj")?;
                let mk = read_linear_f16(&map, "mtp.layers.0.self_attn.k_proj")?;
                let mv = read_linear_f16(&map, "mtp.layers.0.self_attn.v_proj")?;
                let mo = read_linear_f16(&map, "mtp.layers.0.self_attn.o_proj")?;
                let mtp_gqa = W8Gqa {
                    q_proj: upload_w8a16(&slice_rows_u16(&mq, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                    k_proj: upload_w8a16(&mk, GQA_NKVH_RANK * GQA_HD, H, st)?,
                    v_proj: upload_w8a16(&mv, GQA_NKVH_RANK * GQA_HD, H, st)?,
                    o_proj: upload_w8a16(&slice_cols_u16(&mo, H, 16 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                    q_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_norm.weight")?, st)?,
                    k_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_norm.weight")?, st)?,
                };
                let mshg = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.gate_proj")?;
                let mshu = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.up_proj")?;
                let mshd = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.down_proj")?;
                let (mgqw, mgsc) = if k_draft > 0 { pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "gate_proj", H, MOE_INTER, st)? } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                let (muqw, musc) = if k_draft > 0 { pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "up_proj", H, MOE_INTER, st)? } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                let (mdqw, mdsc) = if k_draft > 0 { pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "down_proj", MOE_INTER, H, st)? } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                let mtp_moe = W8Moe {
                    router: upload_w8a16(&read_linear_f16(&map, "mtp.layers.0.mlp.gate")?, NUM_EXPERTS, H, st)?,
                    sh_gate: upload_w8a16(&slice_rows_u16(&mshg, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                    sh_up: upload_w8a16(&slice_rows_u16(&mshu, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                    sh_down: upload_w8a16(&slice_cols_u16(&mshd, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), H, SHARED_INTER_RANK, st)?,
                    sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert_gate.weight")?, st)?,
                    gate_qw: mgqw, gate_sc: mgsc, up_qw: muqw, up_sc: musc, down_qw: mdqw, down_sc: mdsc,
                };

                unsafe { v100_sm70_stream_sync(st); }
                
                if r == 0 { println!("[Lucy Qwen4-35B-A3B TP1 + MTP-{} GPU {:?}] 40층 + 1층 MTP 로드 완료: {:.2}s", k_draft, devs, t_load.elapsed().as_secs_f64()); }

                let max_seq: usize = 512;
                let d_x_in = dev_alloc(max_m * H * 2)?;
                let d_hyper = dev_alloc(max_m * HC_H * 2)?;
                let d_verify_hyper = dev_alloc(max_m * HC_H * 2)?;
                let d_last_hyper = dev_alloc(HC_H * 2)?;
                let d_hnorm = dev_alloc(max_m * HC_H * 2)?;
                let d_hc_lr = dev_alloc(max_m * HC_LR * 2)?;
                let d_hc_inj = dev_alloc(max_m * HC * 2)?;
                let d_mixed = dev_alloc(max_m * H * 2)?;
                let d_ar_out = dev_alloc(max_m * H * 2)?;
                let d_ple_emb = dev_alloc(max_m * H * 2)?;
                let d_ple_k = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_kn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_qn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_v = dev_alloc(max_m * H * 2)?;
                let d_ple_gv = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_gn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_conv_st = dev_alloc(9 * HC_H * 2)?;
                let d_ple_conv_snap = dev_alloc(9 * HC_H * 2)?;
                let d_qkv = dev_alloc(max_m * GDN_CONV_CH_RANK * 2)?;
                let d_qkv_out = dev_alloc(max_m * GDN_CONV_CH_RANK * 2)?;
                let d_z = dev_alloc(max_m * GDN_Z_RANK * 2)?;
                let d_gdn_out = dev_alloc(max_m * GDN_Z_RANK * 2)?;
                let d_dec = dev_alloc(max_m * GDN_NVH_RANK * 4)? as *mut f32;
                let d_beta = dev_alloc(max_m * GDN_NVH_RANK * 4)? as *mut f32;
                let d_gqa_qproj = dev_alloc(max_m * GQA_NQH_RANK * GQA_HD * 2 * 2)?;
                let d_gqa_kproj = dev_alloc(max_m * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_vproj = dev_alloc(max_m * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_q = dev_alloc(max_m * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_gate = dev_alloc(max_m * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_out = dev_alloc(max_m * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_router = dev_alloc(max_m * NUM_EXPERTS * 2)?;
                let d_topk_ids = dev_alloc(max_m * TOP_K * 4)? as *mut i32;
                let d_topk_w = dev_alloc(max_m * TOP_K * 4)? as *mut f32;
                let d_sh_g = dev_alloc(max_m * SHARED_INTER_RANK * 2)?;
                let d_sh_o = dev_alloc(max_m * H * 2)?;
                let d_sh_gs = dev_alloc(max_m * 2)?;
                let d_logits = dev_alloc(max_m * vocab_rank * 2)?;
                let d_arg_id = dev_alloc(max_m * 4)? as *mut i32;
                let d_arg_val = dev_alloc(max_m * 4)? as *mut f32;
                let d_mtp_e = dev_alloc(H * 2)?; let d_mtp_en = dev_alloc(H * 2)?; let d_mtp_ef = dev_alloc(H * 2)?;
                let d_mtp_hn = dev_alloc(HC_H * 2)?; let d_mtp_hf = dev_alloc(HC_H * 2)?;
                let d_mtp_k = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_mtp_v = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                unsafe {
                    v100_sm70_memset_zero(d_mtp_k, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                    v100_sm70_memset_zero(d_mtp_v, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                    v100_sm70_memset_zero(d_ple_conv_st, 9 * HC_H * 2, st);
                }
                let mut gdn_conv_st = Vec::new(); let mut gdn_rec_st = Vec::new();
                let mut gdn_conv_snap = Vec::new(); let mut gdn_rec_snap = Vec::new();
                let mut gdn_saved_qkv = Vec::new(); let mut gdn_saved_dec = Vec::new(); let mut gdn_saved_beta = Vec::new();
                let mut gqa_k_cache = Vec::new(); let mut gqa_v_cache = Vec::new();
                for l in 0..NUM_LAYERS {
                    if l % 4 == 3 {
                        let kc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                        let vc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                        unsafe { v100_sm70_memset_zero(kc, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st); v100_sm70_memset_zero(vc, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st); }
                        gqa_k_cache.push(kc); gqa_v_cache.push(vc);
                    } else {
                        let cs = dev_alloc(3 * GDN_CONV_CH_RANK * 2)?;
                        let rs_p = dev_alloc(GDN_NVH_RANK * 128 * 128 * 4)? as *mut f32;
                        let csn = dev_alloc(3 * GDN_CONV_CH_RANK * 2)?;
                        let rsn = dev_alloc(GDN_NVH_RANK * 128 * 128 * 4)? as *mut f32;
                        unsafe {
                            v100_sm70_memset_zero(cs, 3 * GDN_CONV_CH_RANK * 2, st);
                            v100_sm70_memset_zero(rs_p as *mut c_void, GDN_NVH_RANK * 128 * 128 * 4, st);
                        }
                        gdn_conv_st.push(cs); gdn_rec_st.push(rs_p);
                        gdn_conv_snap.push(csn); gdn_rec_snap.push(rsn);
                        gdn_saved_qkv.push(dev_alloc(max_m * GDN_CONV_CH_RANK * 2)?);
                        gdn_saved_dec.push(dev_alloc(max_m * GDN_NVH_RANK * 4)? as *mut f32);
                        gdn_saved_beta.push(dev_alloc(max_m * GDN_NVH_RANK * 4)? as *mut f32);
                    }
                }
                let mut ar_step: u32 = 1;
                let cur_ar_src = |_step: u32| -> *mut c_void { d_ar_out };
                let do_allreduce = |_m: i32, _step: u32| {};
                let run_hc_mix_w8 = |hc: &W8Hc, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    let (ii, isc) = if need_inj { if let Some(inj) = hc.inject { (inj.i8p as *const c_void, inj.sc as *const c_void) } else { (std::ptr::null(), std::ptr::null()) } } else { (std::ptr::null(), std::ptr::null()) };
                    v100_sm70_w8a16_hc_down_silu_inj_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, ii, isc, d_hc_inj, m, HC_LR as i32, HC as i32, HC_H as i32, st);
                    v100_sm70_w8a16_hc_up_mix_2048_multim_f16(d_hnorm, d_hc_lr, hc.up.i8p, hc.up.sc, d_mixed, m, st);
                };
                let tp4_argmax_batch = |m: usize| -> Vec<i32> {
                    let mut loc_ids = vec![0i32; m];
                    unsafe {
                        v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, m as i32, vocab_rank as i32, H as i32, st);
                        v100_sm70_argmax_batch_f16(d_logits, m as i32, vocab_rank as i32, d_arg_id, d_arg_val, st);
                        v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, m * 4, st);
                        v100_sm70_stream_sync(st);
                    }
                    loc_ids
                };

                let mut run_mtp_step = |tok_id: i64, d_in_h: *const c_void, mpos: usize, do_sample: bool, ar_s: &mut u32| -> i32 {
                    let emb = &embed_host[(tok_id as usize) * H..(tok_id as usize + 1) * H];
                    unsafe {
                        v100_sm70_memcpy_h2d(d_mtp_e, emb.as_ptr() as *const c_void, H * 2, st);
                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_mtp_e, mtp_norm_emb, d_mtp_en, 1, 1, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(d_mtp_en, mtp_fc_emb.i8p, mtp_fc_emb.sc, d_mtp_ef, 1, H as i32, H as i32, st);
                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_in_h, mtp_norm_hid, d_mtp_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(d_mtp_hn, mtp_fc_hid.i8p, mtp_fc_hid.sc, d_mtp_hf, HC as i32, H as i32, H as i32, st);
                        v100_sm70_qwen4_mtp_add_embed_f16(d_mtp_hf, d_mtp_ef, d_hyper, H as i32, st);
                        run_hc_mix_w8(&mtp_attn_hc, 1, true);
                        let ar_in = cur_ar_src(*ar_s);
                        v100_sm70_w8a16_linear_f16(d_mixed, mtp_gqa.q_proj.i8p, mtp_gqa.q_proj.sc, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_mixed, mtp_gqa.k_proj.i8p, mtp_gqa.k_proj.sc, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_mixed, mtp_gqa.v_proj.i8p, mtp_gqa.v_proj.sc, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                        v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp_gqa.q_norm, mtp_gqa.k_norm,
                            d_gqa_q, d_gqa_gate, d_mtp_k, d_mtp_v, 1, mpos as i32,
                            GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                        );
                        v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                            d_gqa_q, d_gqa_gate, d_mtp_k, d_mtp_v, d_gqa_out,
                            1, mpos as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                            GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                        );
                        v100_sm70_w8a16_linear_f16(d_gqa_out, mtp_gqa.o_proj.i8p, mtp_gqa.o_proj.sc, ar_in, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                        run_hc_mix_w8(&mtp_mlp_hc, 1, true);
                        let moe_in = cur_ar_src(*ar_s);
                        v100_sm70_w8a16_linear_f16(d_mixed, mtp_moe.router.i8p, mtp_moe.router.sc, d_router, 1, NUM_EXPERTS as i32, H as i32, st);
                        v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, 1, NUM_EXPERTS as i32, TOP_K as i32, st);
                        v100_sm70_w4a8_g128_moe_ep4_f16(
                            d_mixed, mtp_moe.gate_qw, mtp_moe.gate_sc, mtp_moe.up_qw, mtp_moe.up_sc, mtp_moe.down_qw, mtp_moe.down_sc,
                            d_topk_ids, d_topk_w, moe_in, 1, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                        );
                        v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, mtp_moe.sh_gate.i8p, mtp_moe.sh_gate.sc, mtp_moe.sh_up.i8p, mtp_moe.sh_up.sc, d_sh_g, 1, SHARED_INTER_RANK as i32, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_sh_g, mtp_moe.sh_down.i8p, mtp_moe.sh_down.sc, d_sh_o, 1, H as i32, SHARED_INTER_RANK as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_moe.sh_gate_scalar, d_sh_gs, 1, 1, H as i32, st);
                        v100_sm70_qwen4_shared_gate_add_f16(moe_in, d_sh_o, d_sh_gs, 1, H as i32, st);
                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                    }
                    if do_sample { run_hc_mix_w8(&mtp_final_hc, 1, false); tp4_argmax_batch(1)[0] } else { 0 }
                };

                let mut run_target_batch = |ids: &[i64], ple_p2: &mut [i64; 2], pos_off: usize, save_gdn: bool, ar_s: &mut u32| -> Result<Vec<i32>, String> {
                    let m = ids.len(); let mi = m as i32;
                    let mut h_emb = Vec::with_capacity(m * H);
                    for &id in ids { h_emb.extend_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]); }
                    let h_ple = ple_host.lookup_sequence(ple_p2, ids)?;
                    unsafe {
                        v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, m * H * 2, st);
                        v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, m * H * 2, st);
                        v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mi, HC as i32, H as i32, st);
                    }
                    let mut gi = 0usize; let mut qi = 0usize;
                    for l in 0..NUM_LAYERS {
                        let lg = &layers[l];
                        if let Some(ple) = &lg.ple {
                            unsafe {
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, mi, HC_H as i32, H as i32, st);
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, mi, H as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, mi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, mi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, mi, HC as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, mi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, mi, HC_H as i32, 1, st);
                            }
                        }
                        run_hc_mix_w8(&lg.attn_hc, mi, true);
                        let ar_in = cur_ar_src(*ar_s);
                        match &lg.attn {
                            W8Attn::Gdn(g) => {
                                unsafe {
                                    v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mi, H as i32, st);
                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mi, GDN_NVH_RANK as i32, H as i32, st);
                                    if save_gdn {
                                        v100_sm70_memcpy_d2d(gdn_saved_qkv[gi], d_qkv, m * GDN_CONV_CH_RANK * 2, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_dec[gi] as *mut c_void, d_dec as *const c_void, m * GDN_NVH_RANK * 4, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_beta[gi] as *mut c_void, d_beta as *const c_void, m * GDN_NVH_RANK * 4, st);
                                    }
                                    v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, mi, GDN_CONV_CH_RANK as i32, st);
                                    v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, mi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mi, H as i32, GDN_Z_RANK as i32, st);
                                }
                                gi += 1;
                            }
                            W8Attn::Gqa(a) => {
                                unsafe {
                                    v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mi, H as i32, st);
                                    v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
                                        d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi],
                                        mi, pos_off as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                    );
                                    v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi], d_gqa_out,
                                        mi, pos_off as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                    );
                                    v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                }
                                qi += 1;
                            }
                        }
                        do_allreduce(mi, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                        run_hc_mix_w8(&lg.mlp_hc, mi, true);
                        let moe_in = cur_ar_src(*ar_s);
                        unsafe {
                            v100_sm70_w8a16_linear_f16(d_mixed, lg.moe.router.i8p, lg.moe.router.sc, d_router, mi, NUM_EXPERTS as i32, H as i32, st);
                            v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, TOP_K as i32, st);
                            v100_sm70_w4a8_g128_moe_ep4_f16(
                                d_mixed, lg.moe.gate_qw, lg.moe.gate_sc, lg.moe.up_qw, lg.moe.up_sc, lg.moe.down_qw, lg.moe.down_sc,
                                d_topk_ids, d_topk_w, moe_in, mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                            );
                            v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, lg.moe.sh_gate.i8p, lg.moe.sh_gate.sc, lg.moe.sh_up.i8p, lg.moe.sh_up.sc, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                            v100_sm70_w8a16_linear_f16(d_sh_g, lg.moe.sh_down.i8p, lg.moe.sh_down.sc, d_sh_o, mi, H as i32, SHARED_INTER_RANK as i32, st);
                            v100_sm70_f16_linear_f16(d_mixed, lg.moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                            v100_sm70_qwen4_shared_gate_add_f16(moe_in, d_sh_o, d_sh_gs, mi, H as i32, st);
                        }
                        do_allreduce(mi, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                    }
                    unsafe { v100_sm70_memcpy_d2d(d_verify_hyper, d_hyper, m * HC_H * 2, st); }
                    run_hc_mix_w8(&final_hc, mi, false);
                    Ok(tp4_argmax_batch(m))
                };

                let p_kind = std::env::var("LUCY_PROMPT").unwrap_or_default();
                let user_text = match p_kind.as_str() {
                    "code" => "Write a clean Python implementation of Merge Sort and Binary Search with type hints and docstrings.",
                    "json" => "대한민국 주요 5대 도시(서울, 부산, 인천, 대구, 대전)의 인구, 특징, 대표 명소를 JSON 배열 형식으로 출력해 주세요.",
                    _ => "대한민국의 수도인 서울의 역사와 특징을 세 문장으로 설명해 주세요.",
                };
                let msgs = vec![ChatMessage { role: "user".into(), content: user_text.into() }];
                let prompt = format_qwen3_chat(&msgs, false, true);
                let prompt_ids: Vec<i64> = tok.encode(&prompt).into_iter().map(|x| x as i64).collect();
                let mut ple_prev2 = [EOS_ID, EOS_ID];
                let mut cur_tok = 0i64;
                for t in 0..prompt_ids.len() {
                    let outs = run_target_batch(&[prompt_ids[t]], &mut ple_prev2, t, false, &mut ar_step)?;
                    unsafe { v100_sm70_memcpy_d2d(d_last_hyper, d_verify_hyper, HC_H * 2, st); }
                    if k_draft > 0 && t + 1 < prompt_ids.len() {
                        run_mtp_step(prompt_ids[t + 1], d_last_hyper, t, false, &mut ar_step);
                    } else if t + 1 == prompt_ids.len() {
                        cur_tok = outs[0] as i64;
                    }
                }
                let mut cur_pos = prompt_ids.len();
                let mut generated: Vec<i32> = vec![cur_tok as i32];
                let d_vpos = dev_alloc(4)? as *mut i32;
                let d_var_seq = dev_alloc(4)? as *mut u32;
                let mut verify_graph: *mut c_void = std::ptr::null_mut();
                let vm = 1 + k_draft;
                let vmi = vm as i32;
                if vm <= 8 {
                    let ar_buf0 = d_ar_out; let ar_buf1 = d_ar_out;
                    unsafe {
                        v100_sm70_stream_sync(st);
                        assert_eq!(v100_sm70_q4_graph_begin_capture(st), 0);
                        v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, vmi, HC as i32, H as i32, st);
                        let mut gi = 0usize; let mut qi = 0usize;
                        for l in 0..NUM_LAYERS {
                            let lg = &layers[l];
                            if let Some(ple) = &lg.ple {
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, vmi, HC_H as i32, H as i32, st);
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, vmi, H as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, vmi, HC as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, vmi, HC_H as i32, 1, st);
                            }
                            run_hc_mix_w8(&lg.attn_hc, vmi, true);
                            match &lg.attn {
                                W8Attn::Gdn(g) => {
                                    v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, vmi, H as i32, st);
                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, vmi, GDN_NVH_RANK as i32, H as i32, st);
                                    if vm == 1 {
                                        v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, 1, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, 1, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    } else {
                                        v100_sm70_memcpy_d2d(gdn_saved_qkv[gi], d_qkv, vm * GDN_CONV_CH_RANK * 2, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_dec[gi] as *mut c_void, d_dec as *const c_void, vm * GDN_NVH_RANK * 4, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_beta[gi] as *mut c_void, d_beta as *const c_void, vm * GDN_NVH_RANK * 4, st);
                                        v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, vmi, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    }
                                    v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, vmi, H as i32, GDN_Z_RANK as i32, st);
                                    gi += 1;
                                }
                                W8Attn::Gqa(a) => {
                                    v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, vmi, H as i32, st);
                                    v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
                                        d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi],
                                        vmi, d_vpos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                    );
                                    v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi], d_gqa_out,
                                        vmi, d_vpos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                    );
                                    v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, vmi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                    qi += 1;
                                }
                            }
                            v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, vmi, HC as i32, H as i32, st);
                            run_hc_mix_w8(&lg.mlp_hc, vmi, true);
                            v100_sm70_w8a16_linear_f16(d_mixed, lg.moe.router.i8p, lg.moe.router.sc, d_router, vmi, NUM_EXPERTS as i32, H as i32, st);
                            v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, vmi, NUM_EXPERTS as i32, TOP_K as i32, st);
                            v100_sm70_w4a8_g128_moe_ep4_f16(
                                d_mixed, lg.moe.gate_qw, lg.moe.gate_sc, lg.moe.up_qw, lg.moe.up_sc, lg.moe.down_qw, lg.moe.down_sc,
                                d_topk_ids, d_topk_w, ar_buf1, vmi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                            );
                            v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, lg.moe.sh_gate.i8p, lg.moe.sh_gate.sc, lg.moe.sh_up.i8p, lg.moe.sh_up.sc, d_sh_g, vmi, SHARED_INTER_RANK as i32, H as i32, st);
                            v100_sm70_f16_linear_f16(d_mixed, lg.moe.sh_gate_scalar, d_sh_gs, vmi, 1, H as i32, st);
                            v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, lg.moe.sh_down.i8p, lg.moe.sh_down.sc, d_sh_gs, ar_buf1, vmi, H as i32, SHARED_INTER_RANK as i32, st);
                            v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, vmi, HC as i32, H as i32, st);
                        }
                        if vm > 1 { v100_sm70_memcpy_d2d(d_verify_hyper, d_hyper, vm * HC_H * 2, st); }
                        run_hc_mix_w8(&final_hc, vmi, false);
                        v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, vmi, vocab_rank as i32, H as i32, st);
                        v100_sm70_argmax_batch_f16(d_logits, vmi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                        assert_eq!(v100_sm70_q4_graph_end_instantiate(st, &mut verify_graph), 0);
                        v100_sm70_stream_sync(st);
                    }
                }
                unsafe { v100_sm70_stream_sync(st); }
                
                let decode_t0 = Instant::now();
                let mut total_verify_steps = 0usize;
                let mut total_accepted_drafts = 0usize;
                let mut total_drafts = 0usize;
                let mut acc_per_k = vec![0usize; k_draft];
                let mut t_draft = 0.0f64; let mut t_verify = 0.0f64;

                while generated.len() < max_new_tokens {
                    let td0 = Instant::now();
                    let mut drafts = Vec::with_capacity(k_draft);
                    let mut d_tok = cur_tok;
                    for k in 0..k_draft {
                        let in_h: *const c_void = if k == 0 { d_last_hyper as *const c_void } else { d_hyper as *const c_void };
                        let dt = run_mtp_step(d_tok, in_h, cur_pos - 1 + k, true, &mut ar_step);
                        drafts.push(dt as i64);
                        d_tok = dt as i64;
                    }
                    t_draft += td0.elapsed().as_secs_f64();
                    total_drafts += k_draft;

                    let ple_p2_snap = ple_prev2;
                    if k_draft > 0 {
                        unsafe {
                            v100_sm70_memcpy_d2d(d_ple_conv_snap, d_ple_conv_st, 9 * HC_H * 2, st);
                            for gi in 0..gdn_conv_st.len() {
                                v100_sm70_memcpy_d2d(gdn_conv_snap[gi], gdn_conv_st[gi], 3 * GDN_CONV_CH_RANK * 2, st);
                                v100_sm70_memcpy_d2d(gdn_rec_snap[gi] as *mut c_void, gdn_rec_st[gi] as *const c_void, GDN_NVH_RANK * 128 * 128 * 4, st);
                            }
                        }
                    }
                    let tv0 = Instant::now();
                    let mut cand = Vec::with_capacity(1 + k_draft);
                    cand.push(cur_tok); cand.extend_from_slice(&drafts);
                    let target_outs = if !verify_graph.is_null() {
                        let mut h_emb = Vec::with_capacity(vm * H);
                        for &id in &cand { h_emb.extend_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]); }
                        let h_ple = ple_host.lookup_sequence(&mut ple_prev2, &cand)?;
                        let pos_i = cur_pos as i32;
                        let seq_u = ar_step;
                        let mut loc_ids = vec![0i32; vm];
                        let mut loc_vals = vec![-1e30f32; vm];
                        unsafe {
                            v100_sm70_memcpy_h2d(d_vpos as *mut c_void, &pos_i as *const i32 as *const c_void, 4, st);
                            v100_sm70_memcpy_h2d(d_var_seq as *mut c_void, &seq_u as *const u32 as *const c_void, 4, st);
                            v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, vm * H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, vm * H * 2, st);
                            v100_sm70_q4_graph_launch(verify_graph, st);
                            v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, vm * 4, st);
                            v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, vm * 4, st);
                            v100_sm70_stream_sync(st);
                        }
                        ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                        loc_ids
                    } else {
                        run_target_batch(&cand, &mut ple_prev2, cur_pos, k_draft > 0, &mut ar_step)?
                    };
                    t_verify += tv0.elapsed().as_secs_f64();
                    total_verify_steps += 1;

                    let mut n_accept = 0usize;
                    while n_accept < k_draft && target_outs[n_accept] as i64 == drafts[n_accept] {
                        acc_per_k[n_accept] += 1;
                        n_accept += 1;
                    }
                    total_accepted_drafts += n_accept;

                    let mut hit_eos = false;
                    for k in 0..n_accept {
                        let tk = drafts[k] as i32;
                        generated.push(tk);
                        if tk as i64 == EOS_ID || tk == 248046 || generated.len() >= max_new_tokens { hit_eos = true; break; }
                    }
                    let bonus = target_outs[n_accept];
                    if !hit_eos {
                        generated.push(bonus);
                        if bonus as i64 == EOS_ID || bonus == 248046 { hit_eos = true; }
                    }
                    if hit_eos { break; }

                    unsafe { v100_sm70_memcpy_d2d(d_last_hyper, (d_verify_hyper as *const u8).add(n_accept * HC_H * 2) as *const c_void, HC_H * 2, st); }
                    if n_accept < k_draft {
                        ple_prev2 = ple_p2_snap;
                        let keep_m = (n_accept + 1) as i32;
                        let _ = ple_host.lookup_sequence(&mut ple_prev2, &cand[0..=n_accept])?;
                        unsafe {
                            v100_sm70_memcpy_d2d(d_ple_conv_st, d_ple_conv_snap, 9 * HC_H * 2, st);
                            if let Some(ple) = &layers[PLE_LAYER].ple {
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, keep_m, HC_H as i32, 1, st);
                            }
                            let mut gi = 0usize;
                            for l in 0..NUM_LAYERS {
                                if let W8Attn::Gdn(g) = &layers[l].attn {
                                    v100_sm70_memcpy_d2d(gdn_conv_st[gi], gdn_conv_snap[gi], 3 * GDN_CONV_CH_RANK * 2, st);
                                    v100_sm70_memcpy_d2d(gdn_rec_st[gi] as *mut c_void, gdn_rec_snap[gi] as *const c_void, GDN_NVH_RANK * 128 * 128 * 4, st);
                                    v100_sm70_gdn_conv1d_silu_prefill_f16(gdn_saved_qkv[gi], gdn_conv_st[gi], g.conv1d, d_qkv_out, keep_m, GDN_CONV_CH_RANK as i32, st);
                                    v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, gdn_saved_dec[gi], gdn_saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, keep_m, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    gi += 1;
                                }
                            }
                        }
                    }
                    for aj in 0..n_accept {
                        let h_ptr = unsafe { (d_verify_hyper as *const u8).add(aj * HC_H * 2) as *const c_void };
                        run_mtp_step(drafts[aj], h_ptr, cur_pos + aj, false, &mut ar_step);
                    }
                    unsafe { v100_sm70_stream_sync(st); }
                    cur_pos += n_accept + 1;
                    cur_tok = bonus as i64;
                }
                if r == 0 {
                    let dt = decode_t0.elapsed().as_secs_f64();
                    let tps = generated.len() as f64 / dt.max(1e-6);
                    let avg_tok = generated.len() as f64 / total_verify_steps.max(1) as f64;
                    let acc_rate = 100.0 * total_accepted_drafts as f64 / total_drafts.max(1) as f64;
                    let ns = total_verify_steps.max(1) as f64;
                    println!("[Lucy Qwen4-35B-A3B TP1 + MTP-{} GPU {:?}] 단일 E2E: {}토큰 / {:.2}s = {:.2} tok/s ({:.2} ms/tok) | 평균 {:.2} tok/step (수락률 {:.1}%)",
                        k_draft, devs, generated.len(), dt, tps, 1000.0 / tps.max(1e-6), avg_tok, acc_rate);
                    println!("  [MTP PROF] per-k acc={:?}/{:.0} | draft={:.2}ms verify={:.2}ms / step", acc_per_k, ns, t_draft*1e3/ns, t_verify*1e3/ns);
                    println!("  출력: {}", tok.decode(&generated, false));
                }
                unsafe { v100_sm70_stream_destroy(st); }
        Ok(())
    }

}

#[cfg(feature = "cuda")]
pub use cuda_impl::run_q35_tp1_mtp_generate;
#[cfg(not(feature = "cuda"))]
pub fn run_q35_tp1_mtp_generate(_: &str, _: usize, _: usize) -> Result<(), String> { Err("built without cuda feature".into()) }
