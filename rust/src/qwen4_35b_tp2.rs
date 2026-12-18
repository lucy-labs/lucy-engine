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
const EXPERTS_PER_RANK: usize = 128;
const TOP_K: usize = 8;
const MOE_INTER: usize = 512;
const SHARED_INTER: usize = 512;
const SHARED_INTER_RANK: usize = 256;
const VOCAB: usize = 248320;
const EOS_ID: i64 = 248044;
const PLE_LAYER: usize = 1;
const PLE_SHARDS: usize = 128;
const PLE_SHARD_ROWS: usize = 1_250_028;
const PLE_HEAD_DIM: usize = 128;
const PLE_NGRAM_HEADS: usize = 16;
const GDN_NKH_RANK: usize = 8;
const GDN_NVH_RANK: usize = 16;
const GDN_CONV_CH_RANK: usize = 4096;
const GDN_Z_RANK: usize = 2048;
const GQA_NQH_RANK: usize = 8;
const GQA_NKVH_RANK: usize = 1;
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

fn read_bf16_u16_vec(map: &HashMap<String, TensorLoc>, key: &str) -> Result<Vec<u16>, String> {
    let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
    let raw = read_bytes(loc)?;
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n { out.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])); }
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
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, f.as_raw_fd(), 0) };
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

    #[inline]
    fn advance_prev2(prev2: &mut [i64; 2], input_ids: &[i64]) {
        let n = input_ids.len();
        if n >= 2 {
            prev2[0] = input_ids[n - 2];
            prev2[1] = input_ids[n - 1];
        } else if n == 1 {
            prev2[0] = prev2[1];
            prev2[1] = input_ids[0];
        }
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
    use crate::serve_http::{build_candidate_dist, handle_openai_conn, sample_from_candidates, sample_from_dist, splitmix64, verify_speculative_sampling, SamplingParams, ServeReq, SpecStats, TokEvent};
    use crate::json_guided::{JsonGuideState, VocabGuideIndex};
    use crate::think_budget::{clamp_room, ThinkBudget, ThinkMarkers};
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
            next_save_pos: usize,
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
            suf_drafts: Option<Vec<i64>>,
            max_k: usize,
            sampling: SamplingParams,
            draft_seed: u64,
            guided: bool,
        },
        DecodeMtpBatch {
            slots: Vec<i32>,
            pos: Vec<i32>,
            cur_toks: Vec<i64>,
            ple_prev2s: Vec<[i64; 2]>,
            bmtp_k: usize,
            samplings: Vec<SamplingParams>,
            draft_seeds: Vec<u64>,
            use_topk: bool,
        },
    }

    extern "C" {
        fn v100_sm70_alloc_zero_copy(bytes: usize) -> *mut std::ffi::c_void;
        fn v100_sm70_set_ddio_mode(enabled: i32);
        fn v100_sm70_get_ddio_mode() -> i32;
        fn v100_sm70_device_info(dev: i32, cc_major: *mut i32, cc_minor: *mut i32, total_bytes: *mut u64, free_bytes: *mut u64) -> i32;
        fn v100_sm70_alloc_pinned_host(bytes: usize) -> *mut c_void;
        fn v100_sm70_free_pinned_host(p: *mut c_void) -> i32;
        fn v100_sm70_set_device(dev: i32) -> i32;
        fn v100_sm70_enable_peer_access(src: i32, dst: i32) -> i32;
        fn v100_sm70_stream_create(out: *mut *mut c_void) -> i32;
        fn v100_sm70_stream_destroy(st: *mut c_void) -> i32;
        fn v100_sm70_stream_sync(st: *mut c_void) -> i32;
        fn v100_sm70_event_create(out: *mut *mut c_void) -> i32;
        fn v100_sm70_event_destroy(ev: *mut c_void) -> i32;
        fn v100_sm70_event_record(ev: *mut c_void, st: *mut c_void) -> i32;
        fn v100_sm70_event_query(ev: *mut c_void) -> i32;
        fn v100_sm70_stream_wait_event(st: *mut c_void, ev: *mut c_void) -> i32;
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
        fn v100_sm70_dflash2_qk_norm_rope_f16(qk: *mut c_void, nw: *const c_void, b: i32, nh: i32, hd: i32, pos_start: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_attn_f16(q: *const c_void, kc: *const c_void, vc: *const c_void, kn: *const c_void, vn: *const c_void, out: *mut c_void, b: i32, c: i32, lo: i32, pos_start: i32, win: i32, nh: i32, nkv: i32, hd: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_qk_norm_rope_dpos_f16(qk: *mut c_void, nw: *const c_void, b: i32, nh: i32, hd: i32, d_meta: *const i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_attn_dpos_f16(q: *const c_void, kc: *const c_void, vc: *const c_void, kn: *const c_void, vn: *const c_void, out: *mut c_void, b: i32, d_meta: *const i32, win: i32, nh: i32, nkv: i32, hd: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_rmsnorm_f32_to_f16(x: *const f32, w: *const c_void, y: *mut c_void, b: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_add_f16_to_f32(dst: *mut f32, src: *const c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_f16_to_f32(src: *const c_void, dst: *mut f32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_f32_out(x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_tc_f16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f32_to_f16(x: *const c_void, dyn_p: *const f32, base: *const c_void, out: *mut c_void, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f32_add_f32(x: *const f32, dyn_p: *const f32, base: *const c_void, res: *mut f32, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_swiglu_f16(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_topk16_mapped_f16(logits: *const c_void, v: i32, vmap: *const i32, part_v: *mut f32, part_i: *mut i32, top_v: *mut f32, top_i: *mut i32, b: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_rmsnorm_f16_to_f16(x: *const c_void, w: *const c_void, y: *mut c_void, b: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_t1_prep_f16(h_f32: *const f32, mtp_hid: *const c_void, norm1: *const c_void, norm2: *const c_void, cat_out: *mut c_void, c_loc: i32, b_blk: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_t1_add_f16_to_f32(h_f32: *mut f32, delta: *const c_void, c_loc: i32, b_blk: i32, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_dyn_conv_f16_to_f16(x: *const c_void, dyn_p: *const c_void, base: *const c_void, out: *mut c_void, c_loc: i32, b_blk: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_dyn_conv_f16_add_f32(x: *const c_void, dyn_p: *const c_void, base: *const c_void, res: *mut f32, c_loc: i32, b_blk: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_qk_norm_rope_batch_f16(qk: *mut c_void, nw: *const c_void, c_loc: i32, b_blk: i32, nh: i32, hd: i32, d_meta: *const i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_attn_ring_batch_f16(q: *const c_void, kc: *const c_void, vc: *const c_void, kn: *const c_void, vn: *const c_void, out: *mut c_void, c_loc: i32, b_blk: i32, d_meta: *const i32, win: i32, nh: i32, nkv: i32, hd: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_gather_pred_rows_off_f16(src: *const c_void, dst: *mut c_void, c_loc: i32, b_blk: i32, pred_start: i32, m_pred: i32, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_kv_write_ring_batch_f16(k_in: *const c_void, v_in: *const c_void, k_norm: *const c_void, kc_all: *mut c_void, vc_all: *mut c_void, d_slots: *const i32, d_pos: *const i32, n_tok: i32, win: i32, nkv: i32, hd: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_ab_batch_f16(x: *const c_void, wa: *const c_void, wb: *const c_void, al: *const f32, db: *const f32, dec: *mut f32, beta: *mut f32, b: i32, nvh: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, st32: *mut f32, out: *mut c_void, s: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prefill_causal_gated_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_paged_kv_gather_q8(kp: *const c_void, vp: *const c_void, ksp: *const c_void, vsp: *const c_void, pt: *const i32, slot: i32, max_pages: i32, ko: *mut c_void, vo: *mut c_void, kso: *mut c_void, vso: *mut c_void, plen: i32, kv_bpt: i32, sc_bpt: i32, st: *mut c_void) -> i32;
        fn v100_sm70_paged_kv_scatter_q8(ki: *const c_void, vi: *const c_void, ksi: *const c_void, vsi: *const c_void, pt: *const i32, slot: i32, max_pages: i32, kp: *mut c_void, vp: *mut c_void, ksp: *mut c_void, vsp: *mut c_void, plen: i32, kv_bpt: i32, sc_bpt: i32, st: *mut c_void) -> i32;
        fn v100_sm70_repack_ct_awq_g32_to_w4a8_g128(wp: *const u32, wz: *const u32, ws: *const c_void, oqw: *mut u32, osc: *mut c_void, el: i32, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_lucy_vq_set_cb256(cb_1024b: *const c_void) -> i32;
        fn v100_sm70_lucy_vq_moe_ep4_f16(x: *const c_void, g: *const u8, u: *const u8, d: *const u8, ids: *const i32, ws: *const f32, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, profile: i32, st: *mut c_void) -> i32;
        fn v100_sm70_lucy_vq_moe_ep4_f32acc(x: *const c_void, g: *const u8, u: *const u8, d: *const u8, ids: *const i32, ws: *const f32, y_f32: *mut f32, zero_y: i32, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, profile: i32, st: *mut c_void) -> i32;
        fn v100_sm70_fitq_t5_moe_ep4_f16(x: *const c_void, g_t5: *const u8, u_t5: *const u8, d_t5: *const u8, ids: *const i32, ws: *const f32, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_fitq_t5_moe_ep4_f32acc(x: *const c_void, g_t5: *const u8, u_t5: *const u8, d_t5: *const u8, ids: *const i32, ws: *const f32, y_f32: *mut f32, zero_y: i32, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w4a8_g128_moe_ep4_f16(x_f16: *const c_void, gqw: *const u32, gsc: *const c_void, uqw: *const u32, usc: *const c_void, dqw: *const u32, dsc: *const c_void, ids: *const i32, ws: *const f32, y: *mut c_void, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w4a8_g128_moe_ep4_f32acc(x_f16: *const c_void, gqw: *const u32, gsc: *const c_void, uqw: *const u32, usc: *const c_void, dqw: *const u32, dsc: *const c_void, ids: *const i32, ws: *const f32, y_f32: *mut f32, zero_y: i32, m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_down_silu_inj_f16(x: *const c_void, di: *const c_void, ds: *const c_void, lr: *mut c_void, ii: *const c_void, isc: *const c_void, io: *mut c_void, m: i32, hc_lr: i32, hc: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_dual_linear_f16(x: *const c_void, w0: *const c_void, s0: *const c_void, y0: *mut c_void, n0: i32, w1: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_triple_linear_f16(x: *const c_void, w0: *const c_void, s0: *const c_void, y0: *mut c_void, n0: i32, w1: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, w2: *const c_void, s2: *const c_void, y2: *mut c_void, n2: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_sh_down_gate_add_f16(sh_g: *const c_void, wi: *const c_void, ws: *const c_void, gs: *const c_void, moe_io: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_batch_copy_slot_u4(dst_arr: *const *mut c_void, src_arr: *const *mut c_void, n_bufs: i32, bytes_per_buf: i32, dst_slot_off: i32, src_slot_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_linear_f16(x: *const c_void, wi8: *const c_void, wsc: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_up_mix_2048_multim_f16(hn: *const c_void, lr: *const c_void, ui8: *const c_void, usc: *const c_void, mo: *mut c_void, m: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(x: *const c_void, gi8: *const c_void, gsc: *const c_void, ui8: *const c_void, usc: *const c_void, out: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(x: *const c_void, gi8: *const c_void, gsc: *const c_void, ui8: *const c_void, usc: *const c_void, gsw: *const c_void, out: *mut c_void, gs_out: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_linear_f32_out(x: *const c_void, wi8: *const c_void, wsc: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_router_topk256_f16(x: *const c_void, wi8: *const c_void, wsc: *const c_void, ids: *mut i32, ws: *mut f32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_df_tap_copy_f16(src: *const c_void, d_tap: *mut c_void, m: i32, tidx: i32, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_mtp_add_embed_batch_f16(h4: *const c_void, e1: *const c_void, out4: *mut c_void, m: i32, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_lucy_vq_set_oea_thresh(thresh: f32);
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
        fn v100_sm70_add_f32_pair_to_f16(a: *const f32, b: *const f32, dst: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_2d_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_destroy(exec: *mut c_void) -> i32;
        fn v100_sm70_mem_free_mb() -> i32;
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
        fn v100_sm70_p2p128_hc_inject_2048_vram_graph(hyper_io: *mut c_void, inject_raw: *const c_void, local_vram: *const c_void, ps0: *const *mut c_void, ps1: *const *mut c_void, lf: *mut u32, pf: *const *mut u32, pdf: *const *mut u32, d_ar_seq: *mut u32, m: i32, bank: i32, cyclic_slot: i32, rank: i32, ws: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bmtp_gather_rows_f16(src: *const c_void, row_ids: *const i32, dst: *mut c_void, b: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bmtp_scatter_accept_hyper_f16(verify_hyper: *const c_void, slot_ids_c: *const i32, keep_k: *const i32, dst_last_hyper_slots: *mut c_void, c: i32, vm: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_slots_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, slot_ids: *const i32, pos_arr: *const i32, b: i32, max_seq: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_slots_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, slot_ids: *const i32, pos_arr: *const i32, b: i32, max_seq: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_only_slots_f16(kp: *const c_void, vp: *const c_void, kn: *const c_void, kc: *mut c_void, vc: *mut c_void, slot_ids: *const i32, pos_arr: *const i32, b: i32, max_seq: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(gv: *const c_void, gn: *const c_void, cs: *const c_void, cw: *const c_void, hio: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_conv_commit_batch_f16(gn: *const c_void, cs: *mut c_void, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_verify_batch_f16(qi: *const c_void, cs: *const c_void, cw: *const c_void, qo: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv_commit_all30_f16(saved_qkv_in_ptrs: *const *const c_void, conv_state_ptrs: *const *mut c_void, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, c: i32, num_layers: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, sf: *const f32, out: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_rec_commit_all30_f16(saved_qkv_out_ptrs: *const *const c_void, saved_dec_ptrs: *const *const f32, saved_beta_ptrs: *const *const f32, state_f32_ptrs: *const *mut f32, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, nkh: i32, nvh: i32, num_layers: i32, st: *mut c_void) -> i32;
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

    fn pack_ct_experts_w4a8_ex(
        map: &HashMap<String, TensorLoc>,
        exp_prefix: &str,
        e_start: usize,
        e_local: usize,
        proj: &str,
        k_dim: usize,
        n_dim: usize,
        offload_host: bool,
        st: *mut c_void,
    ) -> Result<(*mut u32, *mut c_void), String> {
        let k8 = k_dim / 8;
        let n_g32 = k_dim / 32;
        let n_z = n_dim / 8;
        let bp = n_dim * k8 * 4;
        let bz = n_z * n_g32 * 4;
        let bs = n_dim * n_g32 * 2;
        let b_oqw = n_dim * k8 * 4;
        let b_osc = n_dim * (k_dim / 128) * 2;
        let tot_oqw = e_local * b_oqw;
        let tot_osc = e_local * b_osc;
        let (out_qw, out_sc) = if offload_host {
            let hq = unsafe { v100_sm70_alloc_pinned_host(tot_oqw) } as *mut u32;
            let hs = unsafe { v100_sm70_alloc_pinned_host(tot_osc) };
            if hq.is_null() || hs.is_null() {
                return Err("v100_sm70_alloc_pinned_host failed for W4A8 experts".into());
            }
            (hq, hs)
        } else {
            (dev_alloc(tot_oqw)? as *mut u32, dev_alloc(tot_osc)?)
        };
        let chunk_e = if offload_host { 32usize } else { 64usize }.min(e_local.max(1));
        let d_wp = dev_alloc(chunk_e * bp)? as *mut u32;
        let d_wz = dev_alloc(chunk_e * bz)? as *mut u32;
        let d_ws = dev_alloc(chunk_e * bs)?;
        let d_tmp_oqw = if offload_host { dev_alloc(chunk_e * b_oqw)? as *mut u32 } else { std::ptr::null_mut() };
        let d_tmp_osc = if offload_host { dev_alloc(chunk_e * b_osc)? } else { std::ptr::null_mut() };
        let mut h_wp = vec![0u8; chunk_e * bp];
        let mut h_wz = vec![0u8; chunk_e * bz];
        let mut h_ws = vec![0u8; chunk_e * bs];
        let mut off = 0usize;
        while off < e_local {
            let cnt = (e_local - off).min(chunk_e);
            for j in 0..cnt {
                let e = e_start + off + j;
                let p = format!("{}.{}.{}", exp_prefix, e, proj);
                let lp = map.get(&format!("{}.weight_packed", p)).ok_or_else(|| format!("missing {}.weight_packed", p))?;
                let lz = map.get(&format!("{}.weight_zero_point", p)).ok_or_else(|| format!("missing {}.weight_zero_point", p))?;
                let ls = map.get(&format!("{}.weight_scale", p)).ok_or_else(|| format!("missing {}.weight_scale", p))?;
                let rp = read_bytes(lp)?; let rz = read_bytes(lz)?; let rs = read_bytes(ls)?;
                h_wp[j * bp..(j + 1) * bp].copy_from_slice(&rp);
                h_wz[j * bz..(j + 1) * bz].copy_from_slice(&rz);
                h_ws[j * bs..(j + 1) * bs].copy_from_slice(&rs);
            }
            unsafe {
                v100_sm70_memcpy_h2d(d_wp as *mut c_void, h_wp.as_ptr() as *const c_void, cnt * bp, st);
                v100_sm70_memcpy_h2d(d_wz as *mut c_void, h_wz.as_ptr() as *const c_void, cnt * bz, st);
                v100_sm70_memcpy_h2d(d_ws, h_ws.as_ptr() as *const c_void, cnt * bs, st);
                let dst_qw = if offload_host { d_tmp_oqw } else { (out_qw as *mut u8).add(off * b_oqw) as *mut u32 };
                let dst_sc = if offload_host { d_tmp_osc } else { (out_sc as *mut u8).add(off * b_osc) as *mut c_void };
                assert_eq!(v100_sm70_repack_ct_awq_g32_to_w4a8_g128(d_wp, d_wz, d_ws, dst_qw, dst_sc, cnt as i32, k_dim as i32, n_dim as i32, st), 0);
                if offload_host {
                    v100_sm70_memcpy_d2h((out_qw as *mut u8).add(off * b_oqw) as *mut c_void, d_tmp_oqw as *const c_void, cnt * b_oqw, st);
                    v100_sm70_memcpy_d2h((out_sc as *mut u8).add(off * b_osc) as *mut c_void, d_tmp_osc as *const c_void, cnt * b_osc, st);
                }
                v100_sm70_stream_sync(st);
            }
            off += cnt;
        }
        unsafe {
            v100_sm70_free(d_wp as *mut c_void);
            v100_sm70_free(d_wz as *mut c_void);
            v100_sm70_free(d_ws);
            if !d_tmp_oqw.is_null() { v100_sm70_free(d_tmp_oqw as *mut c_void); }
            if !d_tmp_osc.is_null() { v100_sm70_free(d_tmp_osc); }
        }
        Ok((out_qw, out_sc))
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
        pack_ct_experts_w4a8_ex(map, exp_prefix, e_start, EXPERTS_PER_RANK, proj, k_dim, n_dim, false, st)
    }

    #[derive(Clone, Copy)]
    struct P2pRing { s0: [usize; 4], s1: [usize; 4], flags: [usize; 4], done_flags: [usize; 4] }

    pub fn run_q35_tp2_mtp_generate(model_dir: &str, k_draft: usize, max_new_tokens: usize) -> Result<(), String> {
        let devs: [i32; 2] = std::env::var("LUCY_DEVS").ok().and_then(|v| {
            let ps: Vec<i32> = v.split(',').filter_map(|x| x.trim().parse::<i32>().ok()).collect();
            if ps.len() == 2 { Some([ps[0], ps[1]]) } else { None }
        }).unwrap_or([0i32, 1]);
        let dir = Path::new(model_dir);
        let map = Arc::new(index_model_dir(dir)?);
        let ple_host = Arc::new(HostPleTable35::load(&map)?);
        let embed_host = Arc::new(read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);
        unsafe { v100_sm70_set_ddio_mode(1); }
        println!("[Lucy Qwen4-35B TP2] GPU {:?} DDIO Zero-Copy Pinned AllReduce 활성화", devs);
        let max_m: usize = (1 + k_draft).max(8);
        let mut s0 = [0usize; 4]; let mut s1 = [0usize; 4]; let mut fl = [0usize; 4]; let mut df = [0usize; 4];
        for r in 0..2 {
            unsafe { v100_sm70_set_device(devs[r]); }
            s0[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
            s1[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
            fl[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
            df[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(2));
        let argmax_slots: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>> = Arc::new(
            (0..max_m).map(|_| [
                std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
            ]).collect()
        );
        let mut handles = Vec::new();
        for r in 0..2 {
            let map = Arc::clone(&map); let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host); let tok = Arc::clone(&tok);
            let bar = Arc::clone(&bar); let argmax_slots = Arc::clone(&argmax_slots);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                unsafe { v100_sm70_set_device(devs[r]); }
                let mut st: *mut c_void = std::ptr::null_mut();
                unsafe { if v100_sm70_stream_create(&mut st) != 0 { return Err("stream_create failed".into()); } }
                let t_load = Instant::now();
                let e_start = r * EXPERTS_PER_RANK;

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
                        let kv_idx = r;
                        W8Attn::Gqa(W8Gqa {
                            q_proj: upload_w8a16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&slice_rows_u16(&kp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            v_proj: upload_w8a16(&slice_rows_u16(&vp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            o_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 16 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_qkv", p))?;
                        let mut qkv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * 1024, 1024));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * 1024, 1024));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * 2048, 2048));
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * 1024, 1024));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * 1024, 1024));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * 2048, 2048));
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
                let vocab_rank = VOCAB / 2;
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
                let kv_idx = r;
                let mq = read_linear_f16(&map, "mtp.layers.0.self_attn.q_proj")?;
                let mk = read_linear_f16(&map, "mtp.layers.0.self_attn.k_proj")?;
                let mv = read_linear_f16(&map, "mtp.layers.0.self_attn.v_proj")?;
                let mo = read_linear_f16(&map, "mtp.layers.0.self_attn.o_proj")?;
                let mtp_gqa = W8Gqa {
                    q_proj: upload_w8a16(&slice_rows_u16(&mq, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                    k_proj: upload_w8a16(&slice_rows_u16(&mk, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                    v_proj: upload_w8a16(&slice_rows_u16(&mv, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                    o_proj: upload_w8a16(&slice_cols_u16(&mo, H, 16 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                    q_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_norm.weight")?, st)?,
                    k_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_norm.weight")?, st)?,
                };
                let mshg = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.gate_proj")?;
                let mshu = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.up_proj")?;
                let mshd = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.down_proj")?;
                let (mgqw, mgsc) = pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "gate_proj", H, MOE_INTER, st)?;
                let (muqw, musc) = pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "up_proj", H, MOE_INTER, st)?;
                let (mdqw, mdsc) = pack_ct_experts_w4a8(&map, "mtp.layers.0.mlp.experts", e_start, "down_proj", MOE_INTER, H, st)?;
                let mtp_moe = W8Moe {
                    router: upload_w8a16(&read_linear_f16(&map, "mtp.layers.0.mlp.gate")?, NUM_EXPERTS, H, st)?,
                    sh_gate: upload_w8a16(&slice_rows_u16(&mshg, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                    sh_up: upload_w8a16(&slice_rows_u16(&mshu, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                    sh_down: upload_w8a16(&slice_cols_u16(&mshd, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), H, SHARED_INTER_RANK, st)?,
                    sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert_gate.weight")?, st)?,
                    gate_qw: mgqw, gate_sc: mgsc, up_qw: muqw, up_sc: musc, down_qw: mdqw, down_sc: mdsc,
                };

                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();
                if r == 0 { println!("[Lucy Qwen4-35B-A3B TP2 + MTP-{} GPU {:?}] 40층 + 1층 MTP 로드 완료: {:.2}s", k_draft, devs, t_load.elapsed().as_secs_f64()); }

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
                let d_ar_vram0 = dev_alloc(max_m * H * 2)?;
                let d_ar_vram1 = dev_alloc(max_m * H * 2)?;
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
                let ps0_host = [ring.s0[0] as *mut c_void, ring.s0[1] as *mut c_void];
                let ps1_host = [ring.s1[0] as *mut c_void, ring.s1[1] as *mut c_void];
                let pf_host = [ring.flags[0] as *mut u32, ring.flags[1] as *mut u32];
                let pdf_host = [(ring.flags[0] + 8) as *mut u32, (ring.flags[1] + 8) as *mut u32];
                let d_ps0 = dev_alloc(16)? as *mut *mut c_void; let d_ps1 = dev_alloc(16)? as *mut *mut c_void;
                let d_pf = dev_alloc(16)? as *mut *mut u32; let d_pdf = dev_alloc(16)? as *mut *mut u32;
                unsafe {
                    v100_sm70_memcpy_h2d(d_ps0 as *mut c_void, ps0_host.as_ptr() as *const c_void, 16, st);
                    v100_sm70_memcpy_h2d(d_ps1 as *mut c_void, ps1_host.as_ptr() as *const c_void, 16, st);
                    v100_sm70_memcpy_h2d(d_pf as *mut c_void, pf_host.as_ptr() as *const c_void, 16, st);
                    v100_sm70_memcpy_h2d(d_pdf as *mut c_void, pdf_host.as_ptr() as *const c_void, 16, st);
                    v100_sm70_stream_sync(st);
                }
                let mut ar_step: u32 = 1;
                let cur_ar_src = |step: u32| -> *mut c_void { if (step & 1) == 0 { d_ar_vram0 } else { d_ar_vram1 } };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    let src = cur_ar_src(step);
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        src, d_ar_out, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, 2, st,
                    );
                };
                let run_hc_mix_w8 = |hc: &W8Hc, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    let (ii, isc) = if need_inj { if let Some(inj) = hc.inject { (inj.i8p as *const c_void, inj.sc as *const c_void) } else { (std::ptr::null(), std::ptr::null()) } } else { (std::ptr::null(), std::ptr::null()) };
                    v100_sm70_w8a16_hc_down_silu_inj_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, ii, isc, d_hc_inj, m, HC_LR as i32, HC as i32, HC_H as i32, st);
                    v100_sm70_w8a16_hc_up_mix_2048_multim_f16(d_hnorm, d_hc_lr, hc.up.i8p, hc.up.sc, d_mixed, m, st);
                };
                let tp4_argmax_batch = |m: usize| -> Vec<i32> {
                    let mut loc_ids = vec![0i32; m]; let mut loc_vals = vec![-1e30f32; m];
                    unsafe {
                        v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, m as i32, vocab_rank as i32, H as i32, st);
                        v100_sm70_argmax_batch_f16(d_logits, m as i32, vocab_rank as i32, d_arg_id, d_arg_val, st);
                        v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, m * 4, st);
                        v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, m * 4, st);
                        v100_sm70_stream_sync(st);
                    }
                    for bi in 0..m {
                        let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                        argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), std::sync::atomic::Ordering::Release);
                    }
                    bar.wait();
                    let mut out = vec![0i32; m];
                    for bi in 0..m {
                        let mut bv = -1e30f32; let mut bid = 0i32;
                        for k in 0..2 {
                            let p = argmax_slots[bi][k].load(std::sync::atomic::Ordering::Acquire);
                            let v = f32::from_bits((p >> 32) as u32); let id = (p & 0xFFFF_FFFF) as i32;
                            if v > bv { bv = v; bid = id; }
                        }
                        out[bi] = bid;
                    }
                    out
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
                    let bank0 = (ar_step & 1) as i32;
                    let bank1 = ((ar_step + 1) & 1) as i32;
                    let ar_buf0 = if bank0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                    let ar_buf1 = if bank1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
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
                            v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                d_hyper, d_hc_inj, ar_buf0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_var_seq, vmi, bank0, ((l & 1) * 2) as i32, r as i32, 2, st,
                            );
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
                            v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                d_hyper, d_hc_inj, ar_buf1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_var_seq, vmi, bank1, ((l & 1) * 2 + 1) as i32, r as i32, 2, st,
                            );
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
                bar.wait();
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
                        for bi in 0..vm {
                            let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                            argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), std::sync::atomic::Ordering::Release);
                        }
                        bar.wait();
                        let mut out = vec![0i32; vm];
                        for bi in 0..vm {
                            let mut bv = -1e30f32; let mut bid = 0i32;
                            for k in 0..2 {
                                let p = argmax_slots[bi][k].load(std::sync::atomic::Ordering::Acquire);
                                let v = f32::from_bits((p >> 32) as u32); let id = (p & 0xFFFF_FFFF) as i32;
                                if v > bv { bv = v; bid = id; }
                            }
                            out[bi] = bid;
                        }
                        out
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
                        HostPleTable35::advance_prev2(&mut ple_prev2, &cand[0..=n_accept]);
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
                    println!("[Lucy Qwen4-35B-A3B TP2 + MTP-{} GPU {:?}] 단일 E2E: {}토큰 / {:.2}s = {:.2} tok/s ({:.2} ms/tok) | 평균 {:.2} tok/step (수락률 {:.1}%)",
                        k_draft, devs, generated.len(), dt, tps, 1000.0 / tps.max(1e-6), avg_tok, acc_rate);
                    println!("  [MTP PROF] per-k acc={:?}/{:.0} | draft={:.2}ms verify={:.2}ms / step", acc_per_k, ns, t_draft*1e3/ns, t_verify*1e3/ns);
                    println!("  출력: {}", tok.decode(&generated, false));
                }
                unsafe { v100_sm70_stream_destroy(st); }
                Ok(())
            }));
        }
        for h in handles { h.join().map_err(|_| "thread panic".to_string())??; }
        Ok(())
    }

    struct PleGpu { key_proj: *mut c_void, value_proj: *mut c_void, norm_key: *mut c_void, norm_query: *mut c_void, norm_conv: *mut c_void, conv1d: *mut c_void }
    struct GqaWeights { q_proj: *mut c_void, k_proj: *mut c_void, v_proj: *mut c_void, o_proj: *mut c_void, q_norm: *mut c_void, k_norm: *mut c_void }
    struct SrvW8Hc { hc_norm: *mut c_void, down: W8Mat, up: W8Mat, inject: Option<W8Mat> }
    fn load_hc_w8_srv(map: &HashMap<String, TensorLoc>, pref: &str, use_inj: bool, st: *mut c_void) -> Result<SrvW8Hc, String> {
        Ok(SrvW8Hc {
            hc_norm: upload_u16(&read_f16_u16_vec(map, &format!("{}.hc_norm.weight", pref))?, st)?,
            down: upload_w8a16(&read_linear_f16(map, &format!("{}.input_mix_weight_down", pref))?, HC_LR, HC_H, st)?,
            up: upload_w8a16(&read_linear_f16(map, &format!("{}.input_mix_weight_up", pref))?, HC_H, HC_LR, st)?,
            inject: if use_inj { Some(upload_w8a16(&read_linear_f16(map, &format!("{}.block_inject_weight", pref))?, HC, HC_H, st)?) } else { None },
        })
    }

    pub fn run_q35_tp1_serve(
        model_dir: &str,
        dev: i32,
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        run_q35_serve_impl(model_dir, &[dev], bind_addr, model_name, max_slots, max_seq)
    }

    pub fn run_q35_tp2_serve(
        model_dir: &str,
        devs: [i32; 2],
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        run_q35_serve_impl(model_dir, &devs, bind_addr, model_name, max_slots, max_seq)
    }

    pub fn run_q35_tp4_serve(
        model_dir: &str,
        devs: [i32; 4],
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        run_q35_serve_impl(model_dir, &devs, bind_addr, model_name, max_slots, max_seq)
    }

    fn run_q35_serve_impl(
        model_dir: &str,
        devs: &[i32],
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        let tp_size: usize = devs.len();
        if tp_size != 1 && tp_size != 2 && tp_size != 4 {
            return Err(format!("unsupported tp_size={} (expected 1, 2, or 4)", tp_size));
        }
        let experts_per_rank: usize = NUM_EXPERTS / tp_size;
        let shared_inter_rank: usize = SHARED_INTER / tp_size;
        let gdn_nkh_rank: usize = 16 / tp_size;
        let gdn_nvh_rank: usize = 32 / tp_size;
        let gdn_conv_ch_rank: usize = 8192 / tp_size;
        let gdn_z_rank: usize = 4096 / tp_size;
        let gqa_nqh_rank: usize = 16 / tp_size;
        let gqa_nkvh_rank: usize = if tp_size >= 2 { 1 } else { 2 };
        let gdn_qk_rank: usize = gdn_nkh_rank * 128;
        let gdn_v_rank: usize = gdn_nvh_rank * 128;
        use std::collections::VecDeque;
                use std::net::TcpListener;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{mpsc, Mutex};

        let dir = Path::new(model_dir);
        let t_load = Instant::now();
        let map = Arc::new(index_model_dir(dir)?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);
        let vocab_guide = Arc::new(VocabGuideIndex::from_tokenizer(&tok, EOS_ID as i32, &[248046]));
        let ple_host = Arc::new(HostPleTable35::load(&map)?);
        let fitq_dense_on = std::env::var("LUCY_FITQ_DENSE").map(|v| v != "0").unwrap_or(true);
        let fitq_dir_top = std::env::var("LUCY_FITQ_GGUF_DIR").ok().filter(|v| !v.is_empty());
        let embed_host = Arc::new(if fitq_dense_on && fitq_dir_top.is_some() {
            let fidx0 = crate::gguf_fitq::GgufFitqIndex::open(fitq_dir_top.as_deref().unwrap())?;
            if fidx0.tensors.contains_key("token_embd.weight") {
                eprintln!("[Lucy 35B TP2 FITQ_DENSE] Loading Q8_0 token_embd + dense attention/GDN/shared layers from {}", fitq_dir_top.as_deref().unwrap());
                fidx0.read_q8_0_as_f16("token_embd.weight")?
            } else {
                read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?
            }
        } else {
            read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?
        });

        let chunk_cap: usize = 2048usize.max(max_slots);
        let force_ddio = std::env::var("LUCY_FORCE_DDIO").map(|v| v == "1").unwrap_or(false);
        let compiled_ddio = unsafe { v100_sm70_get_ddio_mode() != 0 };
        let use_p2p = if tp_size == 1 {
            true
        } else {
            !force_ddio && !compiled_ddio && unsafe {
                let mut ok = true;
                for i in 0..tp_size {
                    for j in 0..tp_size {
                        if i != j && v100_sm70_enable_peer_access(devs[i], devs[j]) != 0 {
                            ok = false;
                        }
                    }
                }
                ok
            }
        };
        if tp_size > 1 {
            unsafe { v100_sm70_set_ddio_mode(if use_p2p { 0 } else { 1 }); }
            if use_p2p {
                println!("[Lucy Qwen4-35B TP{} Serve] GPU {:?} NVLink/P2P VRAM AllReduce enabled", tp_size, devs);
            } else {
                println!("[Lucy Qwen4-35B TP{} Serve] GPU {:?} PCIe DDIO Zero-Copy Pinned AllReduce enabled", tp_size, devs);
            }
        } else {
            println!("[Lucy Qwen4-35B TP1 Serve] Single-GPU mode on GPU {} (zero-sync AllReduce bypass)", devs[0]);
        }
        let mut cc_maj = 0i32; let mut cc_min = 0i32; let mut vram_tot = 0u64; let mut vram_free = 0u64;
        let vram_gb: Option<f64> = if unsafe { v100_sm70_device_info(devs[0], &mut cc_maj, &mut cc_min, &mut vram_tot, &mut vram_free) } == 0 && vram_tot > 0 {
            Some(vram_tot as f64 / (1024.0 * 1024.0 * 1024.0))
        } else { None };
        let lvq_file_top = std::env::var("LUCY_VQ_FILE").ok().filter(|v| !v.is_empty());
        let moe_layer_bytes_est: usize = if let Some(ref lf) = lvq_file_top {
            let bpg = crate::lucy_vq::LucyVqIndex::open(lf).map(|x| x.bytes_per_grp).unwrap_or(82);
            experts_per_rank * (2 * MOE_INTER * (H / 128) * bpg + H * (MOE_INTER / 128) * bpg)
        } else if fitq_dir_top.is_some() {
            experts_per_rank * (2 * MOE_INTER * (H / 128) * 82 + H * (MOE_INTER / 128) * 82)
        } else {
            experts_per_rank * (2 * (MOE_INTER * (H / 8) * 4 + MOE_INTER * (H / 128) * 2) + (H * (MOE_INTER / 8) * 4 + H * (MOE_INTER / 128) * 2))
        };
        let moe_layer_gb = (moe_layer_bytes_est as f64) / (1024.0 * 1024.0 * 1024.0);
        let mtp_env_explicit = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let spec_disabled_by_env = mtp_env_explicit == Some(0);
        let dflash2_dir: Option<String> = if spec_disabled_by_env {
            None
        } else {
            std::env::var("LUCY_DFLASH2_DIR").ok().or_else(|| std::env::var("LUCY_DMTP_DIR").ok()).filter(|v| !v.is_empty())
        };
        let use_dflash2 = dflash2_dir.is_some();
        let df_map: Option<Arc<HashMap<String, TensorLoc>>> = if let Some(ref dd) = dflash2_dir {
            Some(Arc::new(index_model_dir(std::path::Path::new(dd))?))
        } else { None };
        let df_has_t1 = df_map.as_ref().map(|dm| dm.contains_key("mtp_prefix_conditioner.linear_fc.weight")).unwrap_or(false);
        let pure_dflash2 = use_dflash2 && !df_has_t1;
        let base_non_moe_gb = (if tp_size == 1 { 4.2 } else if tp_size == 2 { 2.3 } else { 1.8 })
            + (if use_dflash2 { 0.85 } else { 0.0 });
        let mtp_gb_unit = if tp_size == 1 { 0.7 } else if tp_size == 2 { 0.45 } else { 0.30 };
        let full_needs_mtp_w = (!pure_dflash2 && mtp_env_explicit.unwrap_or(3) > 0) || (use_dflash2 && df_has_t1);
        let full_model_vram_gb = base_non_moe_gb + (if full_needs_mtp_w { mtp_gb_unit } else { 0.0 }) + (NUM_LAYERS as f64) * moe_layer_gb;
        let full_fits_vram = vram_gb.map(|v| v >= full_model_vram_gb + 1.5).unwrap_or(true);
        let kv_pool_gb: f64 = if let Ok(v) = std::env::var("LUCY_KV_POOL_GB") {
            v.trim().parse::<f64>().unwrap_or(7.5).max(0.1)
        } else if full_fits_vram {
            crate::host_prefix_cache::resolve_kv_pool_gb(vram_gb, full_model_vram_gb, 7.5).0
        } else {
            let v = vram_gb.unwrap_or(16.0);
            if v >= 22.0 { 2.0 } else if v >= 14.0 { 1.0 } else { 0.5 }
        };
        let explicit_gpu_moe_layers: Option<usize> = match std::env::var("LUCY_GPU_MOE_LAYERS") {
            Ok(s) if !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto") => {
                Some(s.trim().parse::<usize>().unwrap_or(NUM_LAYERS).min(NUM_LAYERS))
            }
            _ => None,
        };
        let moe_cache_mode = crate::moe_cache::MoeCacheMode::from_env();
        let explicit_cache_slots: Option<usize> = std::env::var("LUCY_MOE_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let explicit_cache_gb: Option<f64> = std::env::var("LUCY_MOE_CACHE_GB")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok());
        let mtp_extra_est = if (use_dflash2 && df_has_t1)
            || (!pure_dflash2 && mtp_env_explicit.unwrap_or(if full_fits_vram { 3 } else { 0 }) > 0)
        {
            mtp_gb_unit
        } else {
            0.0
        };
        let avail_for_moe_gb = match vram_gb {
            Some(v) => {
                let safety_gb = if v <= 10.0 || tp_size >= 2 { 0.8 } else { 1.2 };
                (v - base_non_moe_gb - mtp_extra_est - kv_pool_gb - safety_gb).max(0.0)
            }
            None => (NUM_LAYERS as f64) * moe_layer_gb + 1.0,
        };
        let moe_plan = crate::moe_cache::plan_moe_vram_layout(
            NUM_LAYERS,
            experts_per_rank,
            moe_layer_bytes_est,
            tp_size,
            avail_for_moe_gb,
            explicit_gpu_moe_layers,
            moe_cache_mode,
            explicit_cache_slots,
            explicit_cache_gb,
        );
        let gpu_moe_layers = moe_plan.gpu_moe_layers;
        let offload_moe_layers = moe_plan.host_moe_layers;
        let cache_slots_per_layer = moe_plan.cache_slots_per_layer;
        let default_mtp_k: usize = if offload_moe_layers > 0 { 0 } else { 3 };
        let eff_mtp_k_top = mtp_env_explicit.unwrap_or(default_mtp_k);
        let mtp_weights_loaded_top = (eff_mtp_k_top > 0 && !pure_dflash2) || (use_dflash2 && df_has_t1);
        let cpu_cold_mode = crate::moe_cpu_simd::CpuColdMode::from_env();
        let use_cpu_cold_moe = cpu_cold_mode.is_enabled(vram_gb, offload_moe_layers)
            && fitq_dir_top.is_some()
            && lvq_file_top.is_none();
        let cpu_moe_threads_per_rank = if use_cpu_cold_moe {
            (crate::moe_cpu_simd::resolve_cpu_moe_threads() / tp_size).max(1)
        } else {
            0
        };
        let cpu_min_cold = crate::moe_cpu_simd::resolve_cpu_min_cold(vram_gb);
        let cpu_promote_hits = crate::moe_cpu_simd::resolve_cpu_promote_hits();
        let cpu_simd_tier = crate::moe_cpu_simd::CpuSimdTier::detect();
        println!(
            "[Lucy Qwen4-35B TP{} Serve] GPU {:?} (cc {}.{}, VRAM={:.1} GiB) | MoE GPU={}/{} HostRAM={} ({:.0} MiB/L) | ExpertLRU={}/{}/L ({:.1} GiB) | KV={:.1} GiB | Drafter={} (mtp_w={})",
            tp_size, devs, cc_maj, cc_min, vram_gb.unwrap_or(0.0),
            gpu_moe_layers, NUM_LAYERS, offload_moe_layers, moe_layer_gb * 1024.0,
            cache_slots_per_layer, experts_per_rank, moe_plan.est_cache_vram_gb, kv_pool_gb,
            if pure_dflash2 { "pure_dflash2" } else if use_dflash2 { "dflash2+mtp" } else { "off" },
            if mtp_weights_loaded_top { "on" } else { "skip" }
        );
        if use_cpu_cold_moe {
            println!(
                "[Lucy Qwen4-35B TP{} Serve] Stage2 CPU-Cold MoE: tier={} threads={}/rank min_cold={} promote_hits={}",
                tp_size, cpu_simd_tier.as_str(), cpu_moe_threads_per_rank, cpu_min_cold, cpu_promote_hits
            );
        }
        let mut s0 = [0usize; 4]; let mut s1 = [0usize; 4]; let mut fl = [0usize; 4]; let mut df = [0usize; 4];
        for r in 0..tp_size {
            unsafe { v100_sm70_set_device(devs[r]); }
            if use_p2p {
                s0[r] = dev_alloc(chunk_cap * H * 2)? as usize;
                s1[r] = dev_alloc(chunk_cap * H * 2)? as usize;
                fl[r] = dev_alloc(64 * 4)? as usize;
                df[r] = dev_alloc(64 * 4)? as usize;
            } else {
                s0[r] = unsafe { v100_sm70_alloc_zero_copy(chunk_cap * H * 2) } as usize;
                s1[r] = unsafe { v100_sm70_alloc_zero_copy(chunk_cap * H * 2) } as usize;
                fl[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                df[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
            }
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(tp_size));
        let argmax_slots: Arc<Vec<[AtomicU64; 4]>> = Arc::new(
            (0..max_slots.max(256)).map(|_| std::array::from_fn(|_| AtomicU64::new(0))).collect()
        );
        let topk_slots: Arc<Vec<[[AtomicU64; 16]; 4]>> = Arc::new(
            (0..max_slots.max(256)).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))).collect()
        );
        let spec_accept_slots: Arc<Vec<AtomicU64>> = Arc::new(
            (0..max_slots.max(32)).map(|_| AtomicU64::new(0)).collect()
        );
        let req_queue: Arc<Mutex<VecDeque<ServeReq>>> = Arc::new(Mutex::new(VecDeque::new()));
        use crate::host_prefix_cache::{
            HostPrefixConfig, HostPrefixIndex, HostPrefixMetrics, KvPagePool, KvPoolMetrics,
            RankSnapshot, KV_PAGE_SIZE,
        };
        const PLE_CONV_BYTES_PER_RANK: usize = 9 * HC_H * 2;
        let gdn_conv_bytes_per_layer: usize = 3 * gdn_conv_ch_rank * 2;
        let gdn_rec_bytes_per_layer: usize = gdn_nvh_rank * 128 * 128 * 4;
        let gqa_kv_bytes_per_tok: usize = gqa_nkvh_rank * GQA_HD;
        let gqa_scale_bytes_per_tok: usize = gqa_nkvh_rank * 2;
        const GDN_NUM_LAYERS: usize = 30;
        const GQA_NUM_LAYERS: usize = 10;
        let prefix_cfg = HostPrefixConfig::from_env();
        let prefix_metrics = HostPrefixMetrics::new(prefix_cfg.capacity_bytes);
        {
            let quant_tag = if lvq_file_top.is_some() {
                "lucy_vq"
            } else if fitq_dir_top.is_some() {
                "fitq_gguf"
            } else {
                "awq"
            };
            let drafter_tag = if std::env::var("LUCY_DFLASH2_DIR").ok().filter(|v| !v.is_empty()).is_some() {
                "dflash2"
            } else if std::env::var("LUCY_DMTP_DIR").ok().filter(|v| !v.is_empty()).is_some() {
                "dmtp"
            } else {
                "off"
            };
            let ic_tag = if tp_size == 1 { "single_gpu" } else if use_p2p { "nvlink" } else { "pcie_ddio" };
            let snap = crate::config::RuntimeHealthSnapshot {
                model_family: "qwen4-35b-a3b",
                tp_size,
                devices: &devs[..tp_size],
                cc_major: cc_maj,
                cc_minor: cc_min,
                vram_gb: vram_gb.unwrap_or(0.0),
                interconnect: ic_tag,
                quant: quant_tag,
                gpu_moe_layers,
                host_moe_layers: offload_moe_layers,
                expert_cache_slots_per_layer: cache_slots_per_layer,
                kv_pool_gb,
                ram_prefix_gb: prefix_cfg.capacity_gb(),
                drafter: drafter_tag,
                mtp_k: eff_mtp_k_top,
                mtp_weights_loaded: mtp_weights_loaded_top,
                max_slots,
                max_seq,
            };
            crate::config::publish_runtime_health_config(&snap);
        }
        let bytes_per_page_all_layers = GQA_NUM_LAYERS
            * KV_PAGE_SIZE
            * 2
            * (gqa_kv_bytes_per_tok + gqa_scale_bytes_per_tok);
        let num_kv_pages = (((kv_pool_gb * 1024.0 * 1024.0 * 1024.0) as usize)
            / bytes_per_page_all_layers)
            .max(max_slots * 2);
        let max_pages_per_slot = (max_seq + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        let kv_metrics = KvPoolMetrics::new(num_kv_pages);
        let shared_page_table: Arc<Mutex<Vec<i32>>> =
            Arc::new(Mutex::new(vec![-1i32; max_slots * max_pages_per_slot]));
        let pt_dirty: Arc<[std::sync::atomic::AtomicBool; 4]> = Arc::new([
            std::sync::atomic::AtomicBool::new(false),
            std::sync::atomic::AtomicBool::new(false),
            std::sync::atomic::AtomicBool::new(false),
            std::sync::atomic::AtomicBool::new(false),
        ]);

        let active_count = Arc::new(AtomicUsize::new(0));
        let queued_count = Arc::new(AtomicUsize::new(0));
        let total_reqs = Arc::new(AtomicU64::new(0));
        let shared_cmd: Arc<Mutex<StepCmd>> = Arc::new(Mutex::new(StepCmd::Idle));
        let bind_owned = bind_addr.to_string();
        let model_owned = model_name.to_string();

        let mut handles = Vec::with_capacity(4);
        let df_drafts_shared: Arc<Mutex<Vec<i64>>> = Arc::new(Mutex::new(Vec::new()));
        let df_draft_dists_shared: Arc<Mutex<Vec<Vec<(i32, f32)>>>> = Arc::new(Mutex::new(Vec::new()));
        let bdf_drafts_shared: Arc<Mutex<Vec<Vec<i64>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let bdf_draft_dists_shared: Arc<Mutex<Vec<Vec<Vec<(i32, f32)>>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let graph_cap_flags: Arc<[std::sync::atomic::AtomicU32; 4]> = Arc::new(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)));
        for r in 0..tp_size {
            let map = Arc::clone(&map);
            let tok = Arc::clone(&tok);
            let vocab_guide = Arc::clone(&vocab_guide);
            let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host);
            let bar = Arc::clone(&bar);
            let argmax_slots = Arc::clone(&argmax_slots);
            let topk_slots = Arc::clone(&topk_slots);
            let spec_accept_slots = Arc::clone(&spec_accept_slots);
            let req_queue = Arc::clone(&req_queue);
            let active_count = Arc::clone(&active_count);
            let queued_count = Arc::clone(&queued_count);
            let total_reqs = Arc::clone(&total_reqs);
            let prefix_metrics = Arc::clone(&prefix_metrics);
            let kv_metrics = Arc::clone(&kv_metrics);
            let shared_page_table = Arc::clone(&shared_page_table);
            let pt_dirty = Arc::clone(&pt_dirty);
            let shared_cmd = Arc::clone(&shared_cmd);
            let dflash2_dir = dflash2_dir.clone();
            let df_map = df_map.as_ref().map(Arc::clone);
            let df_drafts_shared = Arc::clone(&df_drafts_shared);
            let df_draft_dists_shared = Arc::clone(&df_draft_dists_shared);
            let bdf_drafts_shared = Arc::clone(&bdf_drafts_shared);
            let bdf_draft_dists_shared = Arc::clone(&bdf_draft_dists_shared);
            let graph_cap_flags = Arc::clone(&graph_cap_flags);
            let bind_s = bind_owned.clone();
            let model_s = model_owned.clone();
            let devs: Vec<i32> = devs.to_vec();
            let dev = devs[r];
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                unsafe { v100_sm70_set_device(dev); }
                let mut st: *mut c_void = std::ptr::null_mut();
                if unsafe { v100_sm70_stream_create(&mut st) } != 0 { return Err("stream_create".into()); }

                let mut ps0_host = [std::ptr::null_mut::<c_void>(); 4];
                let mut ps1_host = [std::ptr::null_mut::<c_void>(); 4];
                let mut pf_host = [std::ptr::null_mut::<u32>(); 4];
                let mut pdf_host = [std::ptr::null_mut::<u32>(); 4];
                for k in 0..tp_size {
                    ps0_host[k] = ring.s0[k] as *mut c_void;
                    ps1_host[k] = ring.s1[k] as *mut c_void;
                    pf_host[k] = ring.flags[k] as *mut u32;
                    pdf_host[k] = (ring.flags[k] + 8) as *mut u32;
                }
                let d_ps0 = dev_alloc(4 * std::mem::size_of::<*mut c_void>())?;
                let d_ps1 = dev_alloc(4 * std::mem::size_of::<*mut c_void>())?;
                let d_pf = dev_alloc(4 * std::mem::size_of::<*mut u32>())?;
                let d_pdf = dev_alloc(4 * std::mem::size_of::<*mut u32>())?;
                unsafe {
                    v100_sm70_memcpy_h2d(d_ps0, ps0_host.as_ptr() as *const c_void, 4 * std::mem::size_of::<*mut c_void>(), st);
                    v100_sm70_memcpy_h2d(d_ps1, ps1_host.as_ptr() as *const c_void, 4 * std::mem::size_of::<*mut c_void>(), st);
                    v100_sm70_memcpy_h2d(d_pf, pf_host.as_ptr() as *const c_void, 4 * std::mem::size_of::<*mut u32>(), st);
                    v100_sm70_memcpy_h2d(d_pdf, pdf_host.as_ptr() as *const c_void, 4 * std::mem::size_of::<*mut u32>(), st);
                }

                #[derive(Clone, Copy)]
                
                struct SrvW8Gdn { in_qkv: W8Mat, in_z: W8Mat, in_a: *mut c_void, in_b: *mut c_void, conv1d: *mut c_void, a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void, out_proj: W8Mat }
                struct SrvW8Gqa { q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat, q_norm: *mut c_void, k_norm: *mut c_void }
                enum SrvW8Attn { Gdn(SrvW8Gdn), Gqa(SrvW8Gqa) }
                struct SrvW8Moe {
                    router: W8Mat, sh_gate: W8Mat, sh_up: W8Mat, sh_down: W8Mat, sh_gate_scalar: *mut c_void,
                    gate_qw: *mut u32, gate_qz: *mut u32, gate_sc: *mut c_void,
                    up_qw: *mut u32, up_qz: *mut u32, up_sc: *mut c_void,
                    down_qw: *mut u32, down_qz: *mut u32, down_sc: *mut c_void,
                    is_w4a8_g128: bool, lvq_profile: i32,
                    offloaded_host: bool,
                    exp_gu_bytes: usize, exp_dn_bytes: usize, exp_gu_sc_bytes: usize, exp_dn_sc_bytes: usize,
                }
                let fitq_dir = std::env::var("LUCY_FITQ_GGUF_DIR").ok().filter(|v| !v.is_empty());
                let lvq_file = std::env::var("LUCY_VQ_FILE").ok().filter(|v| !v.is_empty());
                let lvq_idx: Option<crate::lucy_vq::LucyVqIndex> = if let Some(ref lf) = lvq_file {
                    let idx = crate::lucy_vq::LucyVqIndex::open(lf)?;
                    if r == 0 { eprintln!("[Lucy 35B TP2 LVQ] Loading profile={} ({}B/128) from {}", idx.profile, idx.bytes_per_grp, lf); }
                    if let Some(ref cb) = idx.cb256 {
                        unsafe { v100_sm70_lucy_vq_set_cb256(cb.as_ptr() as *const c_void); }
                    }
                    Some(idx)
                } else { None };
                let srv_use_suffix = std::env::var("LUCY_SUFFIX_DRAFT").map(|v| v != "0").unwrap_or(true);
                let fitq_idx: Option<crate::gguf_fitq::GgufFitqIndex> = if let Some(ref fd) = fitq_dir {
                    if r == 0 { eprintln!("[Lucy 35B TP2 FITQ_T5] Loading 5.125bpw MoE + KO-merged lm_head from {} (suffix={})", fd, srv_use_suffix); }
                    Some(crate::gguf_fitq::GgufFitqIndex::open(fd)?)
                } else { None };
                struct SrvW8Layer { ple: Option<PleGpu>, attn_hc: SrvW8Hc, attn: SrvW8Attn, mlp_hc: SrvW8Hc, moe: SrvW8Moe }
                let load_hc_w8 = |map: &_, pref: &str, use_inj: bool, st: *mut c_void| -> Result<SrvW8Hc, String> {
                    let hc_norm = upload_u16(&read_f16_u16_vec(map, &format!("{}.hc_norm.weight", pref))?, st)?;
                    let down = upload_w8a16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_down.weight", pref))?, HC_LR, HC_H, st)?;
                    let up = upload_w8a16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_up.weight", pref))?, HC_H, HC_LR, st)?;
                    let inject = if use_inj { Some(upload_w8a16(&read_f16_u16_vec(map, &format!("{}.block_inject_weight.weight", pref))?, HC, HC_H, st)?) } else { None };
                    Ok(SrvW8Hc { hc_norm, down, up, inject })
                };
                let mut layers: Vec<SrvW8Layer> = Vec::with_capacity(NUM_LAYERS);
                let e_start = r * experts_per_rank;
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
                    let attn_hc = load_hc_w8_srv(&map, &format!("{}.attn_hyper_connection", p), true, st)?;
                    let mlp_hc = load_hc_w8_srv(&map, &format!("{}.mlp_hyper_connection", p), true, st)?;
                    let use_fq_dense = fitq_idx.is_some() && std::env::var("LUCY_FITQ_DENSE").map(|v| v != "0").unwrap_or(true);
                    let attn = if l % 4 == 3 {
                        let qp_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_q.weight", l)) {
                            fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.attn_q.weight", l))?
                        } else { read_linear_f16(&map, &format!("{}.self_attn.q_proj", p))? };
                        let kp_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_k.weight", l)) {
                            fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.attn_k.weight", l))?
                        } else { read_linear_f16(&map, &format!("{}.self_attn.k_proj", p))? };
                        let vp_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_v.weight", l)) {
                            fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.attn_v.weight", l))?
                        } else { read_linear_f16(&map, &format!("{}.self_attn.v_proj", p))? };
                        let op_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_output.weight", l)) {
                            fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.attn_output.weight", l))?
                        } else { read_linear_f16(&map, &format!("{}.self_attn.o_proj", p))? };
                        let kv_rows = gqa_nkvh_rank * GQA_HD;
                        let kv_start_row = (if tp_size == 4 { r / 2 } else { r * gqa_nkvh_rank }) * GQA_HD;
                        SrvW8Attn::Gqa(SrvW8Gqa {
                            q_proj: upload_w8a16(&slice_rows_u16(&qp_full, H, r * (gqa_nqh_rank * GQA_HD * 2), gqa_nqh_rank * GQA_HD * 2), gqa_nqh_rank * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&slice_rows_u16(&kp_full, H, kv_start_row, kv_rows), kv_rows, H, st)?,
                            v_proj: upload_w8a16(&slice_rows_u16(&vp_full, H, kv_start_row, kv_rows), kv_rows, H, st)?,
                            o_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 16 * GQA_HD, r * (gqa_nqh_rank * GQA_HD), gqa_nqh_rank * GQA_HD), H, gqa_nqh_rank * GQA_HD, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let fq_gdn = use_fq_dense
                            && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_qkv.weight", l))
                            && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.attn_gate.weight", l))
                            && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.ssm_out.weight", l));
                        let mut qkv_sh = Vec::with_capacity(gdn_conv_ch_rank * H);
                        let mut z_sh = Vec::with_capacity(gdn_z_rank * H);
                        let mut op_sh = Vec::with_capacity(H * gdn_z_rank);
                        if fq_gdn {
                            let fidx = fitq_idx.as_ref().unwrap();
                            let qkv_gg = fidx.read_q8_0_as_f16(&format!("blk.{}.attn_qkv.weight", l))?;
                            qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_gg, H, r * gdn_qk_rank, gdn_qk_rank));
                            qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_gg, H, 2048 + r * gdn_qk_rank, gdn_qk_rank));
                            for hh in (r * gdn_nvh_rank)..((r + 1) * gdn_nvh_rank) {
                                let hg = (hh & 1) * 16 + (hh >> 1);
                                qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_gg, H, 4096 + hg * 128, 128));
                            }
                            let z_gg = fidx.read_q8_0_as_f16(&format!("blk.{}.attn_gate.weight", l))?;
                            for hh in (r * gdn_nvh_rank)..((r + 1) * gdn_nvh_rank) {
                                let hg = (hh & 1) * 16 + (hh >> 1);
                                z_sh.extend_from_slice(&slice_rows_u16(&z_gg, H, hg * 128, 128));
                            }
                            let op_gg = fidx.read_q8_0_as_f16(&format!("blk.{}.ssm_out.weight", l))?;
                            for row in 0..H {
                                let rbase = row * 4096;
                                for hh in (r * gdn_nvh_rank)..((r + 1) * gdn_nvh_rank) {
                                    let hg = (hh & 1) * 16 + (hh >> 1);
                                    let c0 = rbase + hg * 128;
                                    op_sh.extend_from_slice(&op_gg[c0..c0 + 128]);
                                }
                            }
                        } else {
                            let qkv_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_qkv", p))?;
                            qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * gdn_qk_rank, gdn_qk_rank));
                            qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * gdn_qk_rank, gdn_qk_rank));
                            qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * gdn_v_rank, gdn_v_rank));
                            let z_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_z", p))?;
                            z_sh = slice_rows_u16(&z_full, H, r * gdn_z_rank, gdn_z_rank);
                            let op_full = read_linear_f16(&map, &format!("{}.linear_attn.out_proj", p))?;
                            op_sh = slice_cols_u16(&op_full, H, 32 * 128, r * gdn_z_rank, gdn_z_rank);
                        }
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(gdn_conv_ch_rank * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * gdn_qk_rank, gdn_qk_rank));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * gdn_qk_rank, gdn_qk_rank));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * gdn_v_rank, gdn_v_rank));
                        let a_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_a", p))?;
                        let b_full = read_linear_f16(&map, &format!("{}.linear_attn.in_proj_b", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        SrvW8Attn::Gdn(SrvW8Gdn {
                            in_qkv: upload_w8a16(&qkv_sh, gdn_conv_ch_rank, H, st)?,
                            in_z: upload_w8a16(&z_sh, gdn_z_rank, H, st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * gdn_nvh_rank, gdn_nvh_rank), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * gdn_nvh_rank, gdn_nvh_rank), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * gdn_nvh_rank..(r + 1) * gdn_nvh_rank], st)?,
                            dt_bias: upload_f32(&db_full[r * gdn_nvh_rank..(r + 1) * gdn_nvh_rank], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_w8a16(&op_sh, H, gdn_z_rank, st)?,
                        })
                    };
                    let sh_g_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.ffn_gate_shexp.weight", l)) {
                        fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.ffn_gate_shexp.weight", l))?
                    } else { read_linear_f16(&map, &format!("{}.mlp.shared_expert.gate_proj", p))? };
                    let sh_u_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.ffn_up_shexp.weight", l)) {
                        fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.ffn_up_shexp.weight", l))?
                    } else { read_linear_f16(&map, &format!("{}.mlp.shared_expert.up_proj", p))? };
                    let sh_d_full = if use_fq_dense && fitq_idx.as_ref().unwrap().tensors.contains_key(&format!("blk.{}.ffn_down_shexp.weight", l)) {
                        fitq_idx.as_ref().unwrap().read_q8_0_as_f16(&format!("blk.{}.ffn_down_shexp.weight", l))?
                    } else { read_linear_f16(&map, &format!("{}.mlp.shared_expert.down_proj", p))? };
                    let ep = format!("{}.mlp.experts", p);
                    let lvq_profile_val: i32 = lvq_idx.as_ref().map(|x| x.profile as i32).unwrap_or(0);
                    let offload_layer = l >= gpu_moe_layers;
                    let upload_or_pin = |raw: &[u8]| -> Result<*mut u32, String> {
                        if offload_layer {
                            let hp = unsafe { v100_sm70_alloc_pinned_host(raw.len()) };
                            if hp.is_null() {
                                return Err(format!("v100_sm70_alloc_pinned_host({}) failed on layer {}", raw.len(), l));
                            }
                            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), hp as *mut u8, raw.len()); }
                            Ok(hp as *mut u32)
                        } else {
                            let d = dev_alloc(raw.len())?;
                            unsafe { v100_sm70_memcpy_h2d(d, raw.as_ptr() as *const c_void, raw.len(), st); }
                            Ok(d as *mut u32)
                        }
                    };
                    let (use_w4a8_g128, gate_qw, gate_sc, up_qw, up_sc, down_qw, down_sc, exp_gu_bytes, exp_dn_bytes, exp_gu_sc_bytes, exp_dn_sc_bytes) = if let Some(ref lidx) = lvq_idx {
                        let gb = lidx.read_layer_experts(l, 0, e_start, experts_per_rank)?;
                        let ub = lidx.read_layer_experts(l, 1, e_start, experts_per_rank)?;
                        let db = lidx.read_layer_experts(l, 2, e_start, experts_per_rank)?;
                        (false, upload_or_pin(&gb)?, std::ptr::null_mut(), upload_or_pin(&ub)?, std::ptr::null_mut(), upload_or_pin(&db)?, std::ptr::null_mut(), gb.len() / experts_per_rank, db.len() / experts_per_rank, 0usize, 0usize)
                    } else if let Some(ref fidx) = fitq_idx {
                        let gb = fidx.read_fitq_t5_experts(&format!("blk.{}.ffn_gate_exps.weight", l), e_start, experts_per_rank, MOE_INTER, H)?;
                        let ub = fidx.read_fitq_t5_experts(&format!("blk.{}.ffn_up_exps.weight", l), e_start, experts_per_rank, MOE_INTER, H)?;
                        let db = fidx.read_fitq_t5_experts(&format!("blk.{}.ffn_down_exps.weight", l), e_start, experts_per_rank, H, MOE_INTER)?;
                        (false, upload_or_pin(&gb)?, std::ptr::null_mut(), upload_or_pin(&ub)?, std::ptr::null_mut(), upload_or_pin(&db)?, std::ptr::null_mut(), gb.len() / experts_per_rank, db.len() / experts_per_rank, 0usize, 0usize)
                    } else {
                        let (gqw, gsc) = pack_ct_experts_w4a8_ex(&map, &ep, e_start, experts_per_rank, "gate_proj", H, MOE_INTER, offload_layer, st)?;
                        let (uqw, usc) = pack_ct_experts_w4a8_ex(&map, &ep, e_start, experts_per_rank, "up_proj", H, MOE_INTER, offload_layer, st)?;
                        let (dqw, dsc) = pack_ct_experts_w4a8_ex(&map, &ep, e_start, experts_per_rank, "down_proj", MOE_INTER, H, offload_layer, st)?;
                        (true, gqw, gsc, uqw, usc, dqw, dsc, MOE_INTER * (H / 8) * 4, H * (MOE_INTER / 8) * 4, MOE_INTER * (H / 128) * 2, H * (MOE_INTER / 128) * 2)
                    };
                    let gate_qz: *mut u32 = std::ptr::null_mut();
                    let up_qz: *mut u32 = std::ptr::null_mut();
                    let down_qz: *mut u32 = std::ptr::null_mut();
                    let moe = SrvW8Moe {
                        router: upload_w8a16(&read_linear_f16(&map, &format!("{}.mlp.gate", p))?, NUM_EXPERTS, H, st)?,
                        sh_gate: upload_w8a16(&slice_rows_u16(&sh_g_full, H, r * shared_inter_rank, shared_inter_rank), shared_inter_rank, H, st)?,
                        sh_up: upload_w8a16(&slice_rows_u16(&sh_u_full, H, r * shared_inter_rank, shared_inter_rank), shared_inter_rank, H, st)?,
                        sh_down: upload_w8a16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * shared_inter_rank, shared_inter_rank), H, shared_inter_rank, st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc,
                        is_w4a8_g128: use_w4a8_g128, lvq_profile: lvq_profile_val,
                        offloaded_host: offload_layer,
                        exp_gu_bytes, exp_dn_bytes, exp_gu_sc_bytes, exp_dn_sc_bytes,
                    };
                    layers.push(SrvW8Layer { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc_w8_srv(&map, "model.language_model.hyper_connection_mixer", false, st)?;
                let vocab_rank = VOCAB / tp_size;
                let mut lm_full_r0: Option<Vec<u16>> = None;
                let lm_sh = if let Some(ref fidx) = fitq_idx {
                    if fidx.tensors.contains_key("output.weight") {
                        let lm_full = fidx.read_q8_0_as_f16("output.weight")?;
                        let sh = slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank);
                        if use_dflash2 { lm_full_r0 = Some(lm_full); }
                        sh
                    } else {
                        let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                        let sh = slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank);
                        if use_dflash2 { lm_full_r0 = Some(lm_full); }
                        sh
                    }
                } else {
                    let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                    let mut sh = slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank);
                    maybe_merge_lm_head_lora_shard(&mut sh, r * vocab_rank, vocab_rank, H)?;
                    if use_dflash2 { lm_full_r0 = Some(lm_full); }
                    sh
                };
                let lm_head = upload_w8a16(&lm_sh, vocab_rank, H, st)?;
                struct DfLayer {
                    in_ln: *mut c_void, post_ln: *mut c_void,
                    ac_kp: W8Mat, ac_b0: *mut c_void, ac_b1: *mut c_void,
                    mc_kp: W8Mat, mc_b0: *mut c_void, mc_b1: *mut c_void,
                    q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat,
                    q_norm: *mut c_void, k_norm: *mut c_void,
                    gate: W8Mat, up: W8Mat, down: W8Mat,
                }
                struct DfState {
                    fc: W8Mat, hidden_norm: *mut c_void, norm: *mut c_void, hp_w: W8Mat,
                    t1_norm1: *mut c_void, t1_norm2: *mut c_void, t1_fc: Option<W8Mat>,
                    has_t1: bool, block_size: usize, pred_start: usize,
                    d_t1_cat: *mut c_void, d_t1_delta_f16: *mut c_void, d_mtp_hid_save: *mut c_void,
                    layers: Vec<DfLayer>,
                    kc: Vec<*mut c_void>, vc: Vec<*mut c_void>,
                    d_tap: *mut c_void, d_tap_compact: *mut c_void, d_tap_idx: *mut i32,
                    d_ctx_f16: *mut c_void, d_ctx_hn: *mut c_void,
                    d_ctx_k: *mut c_void, d_ctx_v: *mut c_void,
                    d_ctx_slots: *mut i32, d_ctx_pos: *mut i32,
                    d_h: *mut c_void, d_h_f32: *mut f32, d_x: *mut c_void, d_x2: *mut c_void,
                    d_dyn_f16: *mut c_void, d_q: *mut c_void, d_kn: *mut c_void, d_vn: *mut c_void,
                    d_ao: *mut c_void, d_o_f16: *mut c_void,
                    d_gate: *mut c_void, d_up: *mut c_void, d_mid: *mut c_void,
                    d_out: *mut c_void, d_pred_in: *mut c_void, d_hp: *mut c_void,
                    head_64k: W8Mat, d_vocab_map: *mut i32, vocab_n: i32,
                    d_df_logits: *mut c_void, d_part_v: *mut f32, d_part_i: *mut i32,
                    d_top_v: *mut f32, d_top_i: *mut i32, d_meta: *mut i32,
                    sel_a: Vec<u16>, sel_b: Vec<u16>,
                }
                const DF_MAX_CTX: usize = 2048;
                const DF_MASK_ID: i64 = 248077;
                const BDF_MAX_C_LOC: usize = 16;
                let parse_cfg_block_size = |dir_p: &str| -> usize {
                    let txt = match std::fs::read_to_string(format!("{}/config.json", dir_p)) {
                        Ok(s) => s,
                        Err(_) => return 8,
                    };
                    let mut found: Option<usize> = None;
                    for pat in [r#""block_size""#, r#""gamma""#] {
                        if let Some(p) = txt.find(pat) {
                            let rest = &txt[p + pat.len()..];
                            if let Some(c) = rest.find(':') {
                                let num_s: String = rest[c + 1..].trim_start().chars().take_while(|ch| ch.is_ascii_digit()).collect();
                                if let Ok(v) = num_s.parse::<usize>() {
                                    if v >= 4 && v <= 16 {
                                        found = Some(v);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    found.unwrap_or(8)
                };
                let df_state: Option<DfState> = if use_dflash2 {
                    let dm = df_map.as_ref().unwrap();
                    let dd = dflash2_dir.as_deref().unwrap();
                    let cfg_blk = parse_cfg_block_size(dd);
                    let df_b: usize = std::env::var("LUCY_DF_MAX_BLOCK").ok().and_then(|v| v.trim().parse::<usize>().ok()).map(|v| v.clamp(4, cfg_blk)).unwrap_or(cfg_blk);
                    let fc = upload_w8a16(&read_f16_u16_vec(dm, "fc.weight")?, H, 5 * H, st)?;
                    let hidden_norm = upload_u16(&read_f16_u16_vec(dm, "hidden_norm.weight")?, st)?;
                    let norm = upload_u16(&read_f16_u16_vec(dm, "norm.weight")?, st)?;
                    let hp_w = upload_w8a16(&read_f16_u16_vec(dm, "candidate_selector.hidden_projection.weight")?, 256, H, st)?;
                    let has_t1 = dm.contains_key("mtp_prefix_conditioner.linear_fc.weight");
                    let (t1_norm1, t1_norm2, t1_fc) = if has_t1 {
                        (
                            upload_u16(&read_f16_u16_vec(dm, "mtp_prefix_conditioner.norm1.weight")?, st)?,
                            upload_u16(&read_f16_u16_vec(dm, "mtp_prefix_conditioner.norm2.weight")?, st)?,
                            Some(upload_w8a16(&read_f16_u16_vec(dm, "mtp_prefix_conditioner.linear_fc.weight")?, H, 2 * H, st)?),
                        )
                    } else { (std::ptr::null_mut(), std::ptr::null_mut(), None) };
                    let sel_a = read_bf16_u16_vec(dm, "candidate_selector.predecessor_codebook")?;
                    let sel_b = read_bf16_u16_vec(dm, "candidate_selector.successor_codebook")?;
                    let mut df_layers = Vec::with_capacity(5);
                    let mut kc = Vec::with_capacity(5);
                    let mut vc = Vec::with_capacity(5);
                    for dl in 0..5 {
                        let p = format!("layers.{}", dl);
                        let ac_bk = read_f16_u16_vec(dm, &format!("{}.attention_conv.base_kernel", p))?;
                        let mc_bk = read_f16_u16_vec(dm, &format!("{}.mlp_conv.base_kernel", p))?;
                        let half_bk = ac_bk.len() / 2;
                        df_layers.push(DfLayer {
                            in_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.input_layernorm.weight", p))?, st)?,
                            post_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.post_attention_layernorm.weight", p))?, st)?,
                            ac_kp: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.attention_conv.kernel_projection.weight", p))?, 512, H, st)?,
                            ac_b0: upload_u16(&ac_bk[..half_bk], st)?,
                            ac_b1: upload_u16(&ac_bk[half_bk..], st)?,
                            mc_kp: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp_conv.kernel_projection.weight", p))?, 512, H, st)?,
                            mc_b0: upload_u16(&mc_bk[..half_bk], st)?,
                            mc_b1: upload_u16(&mc_bk[half_bk..], st)?,
                            q_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_proj.weight", p))?, 2048, H, st)?,
                            k_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_proj.weight", p))?, 256, H, st)?,
                            v_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.v_proj.weight", p))?, 256, H, st)?,
                            o_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.o_proj.weight", p))?, H, 2048, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                            gate: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.gate_proj.weight", p))?, 6144, H, st)?,
                            up: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.up_proj.weight", p))?, 6144, H, st)?,
                            down: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.down_proj.weight", p))?, H, 6144, st)?,
                        });
                        kc.push(dev_alloc(max_slots * DF_MAX_CTX * 256 * 2)?);
                        vc.push(dev_alloc(max_slots * DF_MAX_CTX * 256 * 2)?);
                    }
                    let pred_start: usize = if has_t1 { 2 } else { 1 };
                    let bdf_max_n: usize = BDF_MAX_C_LOC * df_b;
                    let bdf_max_pred: usize = BDF_MAX_C_LOC * (df_b - pred_start);
                    let want_128k = std::env::var("LUCY_DF_VOCAB").map(|v| v.eq_ignore_ascii_case("128k")).unwrap_or(false);
                    let vfile128 = format!("{}/qwen4_enko_vocab128k_ids.txt", dd);
                    let vfile1 = format!("{}/qwen4_ko_vocab64k_ids.txt", dd);
                    let vfile2 = format!("{}/vocab64k_ko_en.txt", dd);
                    let vpath = if want_128k && std::path::Path::new(&vfile128).exists() {
                        vfile128
                    } else if std::path::Path::new(&vfile1).exists() {
                        vfile1
                    } else {
                        vfile2
                    };
                    let vmap: Vec<i32> = if let Ok(txt) = std::fs::read_to_string(&vpath) {
                        txt.lines().filter_map(|l| l.trim().parse::<i32>().ok()).filter(|&id| id >= 0 && (id as usize) < VOCAB).collect()
                    } else {
                        (0..VOCAB as i32).collect()
                    };
                    let vocab_n = vmap.len() as i32;
                    let lm_full = lm_full_r0.take().unwrap();
                    let mut h64 = Vec::with_capacity(vmap.len() * H);
                    for &vid in &vmap {
                        let u = vid as usize;
                        h64.extend_from_slice(&lm_full[u * H..(u + 1) * H]);
                    }
                    drop(lm_full);
                    let head_64k = upload_w8a16(&h64, vmap.len(), H, st)?;
                    let d_vocab_map = dev_alloc(vmap.len() * 4)? as *mut i32;
                    unsafe { v100_sm70_memcpy_h2d(d_vocab_map as *mut c_void, vmap.as_ptr() as *const c_void, vmap.len() * 4, st); }
                    let max_tap = chunk_cap.max(128);
                    if r == 0 {
                        eprintln!("[Lucy 35B TP2 Drafter] Loaded 5-layer drafter on both ranks from {} (block={}, k_max={}, vocab_n={}, t1_cond={}, win={}, slots={})", dd, df_b, df_b - 1, vocab_n, has_t1, DF_MAX_CTX, max_slots);
                    }
                    Some(DfState {
                        fc, hidden_norm, norm, hp_w, t1_norm1, t1_norm2, t1_fc, has_t1, block_size: df_b, pred_start,
                        d_t1_cat: dev_alloc(BDF_MAX_C_LOC * 2 * H * 2)?,
                        d_t1_delta_f16: dev_alloc(BDF_MAX_C_LOC * H * 2)?,
                        d_mtp_hid_save: dev_alloc(BDF_MAX_C_LOC * H * 2)?,
                        layers: df_layers, kc, vc,
                        d_tap: dev_alloc(max_tap * 5 * H * 2)?,
                        d_tap_compact: dev_alloc(128 * 5 * H * 2)?,
                        d_tap_idx: dev_alloc(128 * 4)? as *mut i32,
                        d_ctx_f16: dev_alloc(max_tap * H * 2)?,
                        d_ctx_hn: dev_alloc(max_tap * H * 2)?,
                        d_ctx_k: dev_alloc(max_tap * 256 * 2)?,
                        d_ctx_v: dev_alloc(max_tap * 256 * 2)?,
                        d_ctx_slots: dev_alloc(max_tap * 4)? as *mut i32,
                        d_ctx_pos: dev_alloc(max_tap * 4)? as *mut i32,
                        d_h: dev_alloc(bdf_max_n * H * 2)?,
                        d_h_f32: dev_alloc(bdf_max_n * H * 4)? as *mut f32,
                        d_x: dev_alloc(bdf_max_n * H * 2)?,
                        d_x2: dev_alloc(bdf_max_n * H * 2)?,
                        d_dyn_f16: dev_alloc(bdf_max_n * 512 * 2)?,
                        d_q: dev_alloc(bdf_max_n * 2048 * 2)?,
                        d_kn: dev_alloc(bdf_max_n * 256 * 2)?,
                        d_vn: dev_alloc(bdf_max_n * 256 * 2)?,
                        d_ao: dev_alloc(bdf_max_n * 2048 * 2)?,
                        d_o_f16: dev_alloc(bdf_max_n * H * 2)?,
                        d_gate: dev_alloc(bdf_max_n * 6144 * 2)?,
                        d_up: dev_alloc(bdf_max_n * 6144 * 2)?,
                        d_mid: dev_alloc(bdf_max_n * 6144 * 2)?,
                        d_out: dev_alloc(bdf_max_n * H * 2)?,
                        d_pred_in: dev_alloc(bdf_max_pred * H * 2)?,
                        d_hp: dev_alloc(bdf_max_pred * 256 * 2)?,
                        head_64k, d_vocab_map, vocab_n,
                        d_df_logits: dev_alloc(bdf_max_pred * vmap.len() * 2)?,
                        d_part_v: dev_alloc(bdf_max_pred * 16 * 16 * 4)? as *mut f32,
                        d_part_i: dev_alloc(bdf_max_pred * 16 * 16 * 4)? as *mut i32,
                        d_top_v: dev_alloc(bdf_max_pred * 16 * 4)? as *mut f32,
                        d_top_i: dev_alloc(bdf_max_pred * 16 * 4)? as *mut i32,
                        d_meta: dev_alloc(BDF_MAX_C_LOC * 4 * 4)? as *mut i32,
                        sel_a, sel_b,
                    })
                } else { None };
                let mut df_slot_ctx_start: Vec<usize> = vec![usize::MAX; max_slots];
                let mut df_slot_ctx_end: Vec<usize> = vec![0; max_slots];
                let df_b_model: usize = df_state.as_ref().map(|d| d.block_size).unwrap_or(8);
                let df_k_model: usize = df_b_model.saturating_sub(1);
                let df_trunc_blk: bool = std::env::var("LUCY_DF_TRUNC_BLK").ok().map(|v| v.trim() != "0").unwrap_or(df_b_model >= 16);
                let mut bdf_graphs: std::collections::HashMap<(usize, usize, usize), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut bdf_graph_warmed: std::collections::HashMap<(usize, usize, usize), usize> = std::collections::HashMap::new();
                let df_append_ctx_ring = |df: &DfState, tap_src: *const c_void, slots_v: &[i32], pos_v: &[i32]| {
                    let n_tok = slots_v.len();
                    if n_tok == 0 || n_tok > chunk_cap { return; }
                    let nt = n_tok as i32;
                    unsafe {
                        v100_sm70_memcpy_h2d(df.d_ctx_slots as *mut c_void, slots_v.as_ptr() as *const c_void, n_tok * 4, st);
                        v100_sm70_memcpy_h2d(df.d_ctx_pos as *mut c_void, pos_v.as_ptr() as *const c_void, n_tok * 4, st);
                        v100_sm70_w8a16_linear_f16(tap_src, df.fc.i8p, df.fc.sc, df.d_ctx_f16, nt, H as i32, (5 * H) as i32, st);
                        v100_sm70_bdf_rmsnorm_f16_to_f16(df.d_ctx_f16, df.hidden_norm, df.d_ctx_hn, nt, H as i32, RMS_EPS, st);
                        for dl in 0..5 {
                            if n_tok <= 8 {
                                v100_sm70_w8a16_dual_linear_f16(df.d_ctx_hn, df.layers[dl].k_proj.i8p, df.layers[dl].k_proj.sc, df.d_ctx_k, 256, df.layers[dl].v_proj.i8p, df.layers[dl].v_proj.sc, df.d_ctx_v, 256, nt, H as i32, st);
                            } else {
                                v100_sm70_w8a16_linear_f16(df.d_ctx_hn, df.layers[dl].k_proj.i8p, df.layers[dl].k_proj.sc, df.d_ctx_k, nt, 256, H as i32, st);
                                v100_sm70_w8a16_linear_f16(df.d_ctx_hn, df.layers[dl].v_proj.i8p, df.layers[dl].v_proj.sc, df.d_ctx_v, nt, 256, H as i32, st);
                            }
                            v100_sm70_bdf_kv_write_ring_batch_f16(
                                df.d_ctx_k, df.d_ctx_v, df.layers[dl].k_norm,
                                df.kc[dl], df.vc[dl],
                                df.d_ctx_slots, df.d_ctx_pos,
                                nt, DF_MAX_CTX as i32, 2, 128, 10_000_000.0, RMS_EPS, st,
                            );
                        }
                    }
                };
                let run_bdf_body = |df: &DfState, c_loc: usize, b_eff: usize, m_pred_slot: usize| unsafe {
                    let ci = c_loc as i32;
                    let be = b_eff as i32;
                    let bi = (c_loc * b_eff) as i32;
                    let m_pred_tot = (c_loc * m_pred_slot) as i32;
                    v100_sm70_dflash2_f16_to_f32(df.d_h, df.d_h_f32, bi * H as i32, st);
                    if let Some(t1_fc) = df.t1_fc { if df.has_t1 {
                        v100_sm70_bdf_t1_prep_f16(df.d_h_f32, df.d_mtp_hid_save, df.t1_norm1, df.t1_norm2, df.d_t1_cat, ci, be, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(df.d_t1_cat, t1_fc.i8p, t1_fc.sc, df.d_t1_delta_f16, ci, H as i32, (2 * H) as i32, st);
                        v100_sm70_bdf_t1_add_f16_to_f32(df.d_h_f32, df.d_t1_delta_f16, ci, be, H as i32, st);
                    } }
                    for dl in 0..5 {
                        let lyr = &df.layers[dl];
                        v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.in_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(df.d_x, lyr.ac_kp.i8p, lyr.ac_kp.sc, df.d_dyn_f16, bi, 512, H as i32, st);
                        v100_sm70_bdf_dyn_conv_f16_to_f16(df.d_x, df.d_dyn_f16, lyr.ac_b0, df.d_x2, ci, be, H as i32, 16, 512, 0, st);
                        if bi <= 16 {
                            v100_sm70_w8a16_triple_linear_f16(df.d_x2, lyr.q_proj.i8p, lyr.q_proj.sc, df.d_q, 2048, lyr.k_proj.i8p, lyr.k_proj.sc, df.d_kn, 256, lyr.v_proj.i8p, lyr.v_proj.sc, df.d_vn, 256, bi, H as i32, st);
                        } else {
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.q_proj.i8p, lyr.q_proj.sc, df.d_q, bi, 2048, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.k_proj.i8p, lyr.k_proj.sc, df.d_kn, bi, 256, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.v_proj.i8p, lyr.v_proj.sc, df.d_vn, bi, 256, H as i32, st);
                        }
                        v100_sm70_bdf_qk_norm_rope_batch_f16(df.d_q, lyr.q_norm, ci, be, 16, 128, df.d_meta, 10_000_000.0, RMS_EPS, st);
                        v100_sm70_bdf_qk_norm_rope_batch_f16(df.d_kn, lyr.k_norm, ci, be, 2, 128, df.d_meta, 10_000_000.0, RMS_EPS, st);
                        v100_sm70_bdf_attn_ring_batch_f16(df.d_q, df.kc[dl], df.vc[dl], df.d_kn, df.d_vn, df.d_ao, ci, be, df.d_meta, DF_MAX_CTX as i32, 16, 2, 128, st);
                        v100_sm70_w8a16_linear_f16(df.d_ao, lyr.o_proj.i8p, lyr.o_proj.sc, df.d_o_f16, bi, H as i32, 2048, st);
                        v100_sm70_bdf_dyn_conv_f16_add_f32(df.d_o_f16, df.d_dyn_f16, lyr.ac_b1, df.d_h_f32, ci, be, H as i32, 16, 512, 256, st);
                        v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.post_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(df.d_x, lyr.mc_kp.i8p, lyr.mc_kp.sc, df.d_dyn_f16, bi, 512, H as i32, st);
                        v100_sm70_bdf_dyn_conv_f16_to_f16(df.d_x, df.d_dyn_f16, lyr.mc_b0, df.d_x2, ci, be, H as i32, 16, 512, 0, st);
                        let df_gu_ok = bi <= 64
                            && v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(df.d_x2, lyr.gate.i8p, lyr.gate.sc, lyr.up.i8p, lyr.up.sc, df.d_mid, bi, 6144, H as i32, st) == 0;
                        if !df_gu_ok {
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.gate.i8p, lyr.gate.sc, df.d_gate, bi, 6144, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.up.i8p, lyr.up.sc, df.d_up, bi, 6144, H as i32, st);
                            v100_sm70_dflash2_swiglu_f16(df.d_gate, df.d_up, df.d_mid, bi * 6144, st);
                        }
                        v100_sm70_w8a16_linear_f16(df.d_mid, lyr.down.i8p, lyr.down.sc, df.d_o_f16, bi, H as i32, 6144, st);
                        v100_sm70_bdf_dyn_conv_f16_add_f32(df.d_o_f16, df.d_dyn_f16, lyr.mc_b1, df.d_h_f32, ci, be, H as i32, 16, 512, 256, st);
                    }
                    v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, df.norm, df.d_out, bi, H as i32, RMS_EPS, st);
                    v100_sm70_bdf_gather_pred_rows_off_f16(df.d_out, df.d_pred_in, ci, be, df.pred_start as i32, m_pred_slot as i32, H as i32, st);
                    if m_pred_tot <= 16 {
                        v100_sm70_w8a16_dual_linear_f16(df.d_pred_in, df.hp_w.i8p, df.hp_w.sc, df.d_hp, 256, df.head_64k.i8p, df.head_64k.sc, df.d_df_logits, df.vocab_n, m_pred_tot, H as i32, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(df.d_pred_in, df.hp_w.i8p, df.hp_w.sc, df.d_hp, m_pred_tot, 256, H as i32, st);
                        v100_sm70_w8a16_linear_f16(df.d_pred_in, df.head_64k.i8p, df.head_64k.sc, df.d_df_logits, m_pred_tot, df.vocab_n, H as i32, st);
                    }
                    v100_sm70_dflash2_topk16_mapped_f16(df.d_df_logits, df.vocab_n, df.d_vocab_map, df.d_part_v, df.d_part_i, df.d_top_v, df.d_top_i, m_pred_tot, st);
                };
                struct SrvVerifyScratch {
                    d_verify_hyper: *mut c_void,
                    d_ple_conv: *mut c_void,
                    gdn_conv: Vec<*mut c_void>,
                    gdn_rec: Vec<*mut f32>,
                    saved_qkv: Vec<*mut c_void>,
                    saved_dec: Vec<*mut f32>,
                    saved_beta: Vec<*mut f32>,
                }
                struct SrvMtpWeights {
                    norm_emb: *mut c_void, norm_hid: *mut c_void, fc_emb: W8Mat, fc_hid: W8Mat,
                    attn_hc: SrvW8Hc, mlp_hc: SrvW8Hc, final_hc: SrvW8Hc,
                    gqa: SrvW8Gqa, router: W8Mat,
                    sh_g: W8Mat, sh_u: W8Mat, sh_d: W8Mat, sh_gs: *mut c_void,
                    gate_qw: *mut u32, gate_sc: *mut c_void, up_qw: *mut u32, up_sc: *mut c_void, down_qw: *mut u32, down_sc: *mut c_void,
                    d_e: *mut c_void, d_en: *mut c_void, d_ef: *mut c_void, d_hn: *mut c_void, d_hf: *mut c_void,
                    d_k: *mut c_void, d_v: *mut c_void, max_kv: usize,
                }
                let srv_mtp_k: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default_mtp_k).min(15);
                let need_mtp_weights = (srv_mtp_k > 0 && !pure_dflash2) || (use_dflash2 && df_has_t1);
                let spec_enabled = need_mtp_weights || use_dflash2;
                let use_batch_mtp: bool = std::env::var("LUCY_BATCH_MTP").map(|v| v != "0").unwrap_or(true);
                let use_batch_dflash2: bool = use_dflash2 && std::env::var("LUCY_BATCH_DFLASH2").map(|v| v != "0").unwrap_or(true);
                let bmtp_max_m: usize = if offload_moe_layers > 0 { 32 } else { 128 };
                let need_bmtp = spec_enabled && max_slots > 1 && (use_batch_mtp || use_dflash2);
                let mtp_vm_alloc = (1 + srv_mtp_k).max(df_b_model).max(9);
                let verify_scratch: Option<SrvVerifyScratch> = if spec_enabled {
                    let alloc_legacy_gdn = !need_bmtp;
                    let mut gdn_conv = Vec::new();
                    let mut gdn_rec = Vec::new();
                    let mut saved_qkv = Vec::new();
                    let mut saved_dec = Vec::new();
                    let mut saved_beta = Vec::new();
                    let d_ple_conv = if alloc_legacy_gdn {
                        gdn_conv.reserve(30); gdn_rec.reserve(30);
                        saved_qkv.reserve(30); saved_dec.reserve(30); saved_beta.reserve(30);
                        for _ in 0..30 {
                            gdn_conv.push(dev_alloc(3 * gdn_conv_ch_rank * 2)?);
                            gdn_rec.push(dev_alloc(gdn_nvh_rank * 128 * 128 * 4)? as *mut f32);
                            saved_qkv.push(dev_alloc(mtp_vm_alloc * gdn_conv_ch_rank * 2)?);
                            saved_dec.push(dev_alloc(mtp_vm_alloc * gdn_nvh_rank * 4)? as *mut f32);
                            saved_beta.push(dev_alloc(mtp_vm_alloc * gdn_nvh_rank * 4)? as *mut f32);
                        }
                        dev_alloc(9 * HC_H * 2)?
                    } else {
                        std::ptr::null_mut()
                    };
                    Some(SrvVerifyScratch {
                        d_verify_hyper: dev_alloc(mtp_vm_alloc * HC_H * 2)?,
                        d_ple_conv,
                        gdn_conv, gdn_rec, saved_qkv, saved_dec, saved_beta,
                    })
                } else {
                    None
                };
                let srv_mtp: Option<SrvMtpWeights> = if need_mtp_weights {
                    let mq = read_linear_f16(&map, "mtp.layers.0.self_attn.q_proj")?;
                    let mk = read_linear_f16(&map, "mtp.layers.0.self_attn.k_proj")?;
                    let mv = read_linear_f16(&map, "mtp.layers.0.self_attn.v_proj")?;
                    let mo = read_linear_f16(&map, "mtp.layers.0.self_attn.o_proj")?;
                    let kv_rows_m = gqa_nkvh_rank * GQA_HD;
                    let kv_start_row_m = (if tp_size == 4 { r / 2 } else { r * gqa_nkvh_rank }) * GQA_HD;
                    let mtp_gqa = SrvW8Gqa {
                        q_proj: upload_w8a16(&slice_rows_u16(&mq, H, r * (gqa_nqh_rank * GQA_HD * 2), gqa_nqh_rank * GQA_HD * 2), gqa_nqh_rank * GQA_HD * 2, H, st)?,
                        k_proj: upload_w8a16(&slice_rows_u16(&mk, H, kv_start_row_m, kv_rows_m), kv_rows_m, H, st)?,
                        v_proj: upload_w8a16(&slice_rows_u16(&mv, H, kv_start_row_m, kv_rows_m), kv_rows_m, H, st)?,
                        o_proj: upload_w8a16(&slice_cols_u16(&mo, H, 16 * GQA_HD, r * (gqa_nqh_rank * GQA_HD), gqa_nqh_rank * GQA_HD), H, gqa_nqh_rank * GQA_HD, st)?,
                        q_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_norm.weight")?, st)?,
                        k_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_norm.weight")?, st)?,
                    };
                    let mshg = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.gate_proj")?;
                    let mshu = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.up_proj")?;
                    let mshd = read_linear_f16(&map, "mtp.layers.0.mlp.shared_expert.down_proj")?;
                    let max_kv = max_seq.min(16384);
                    let d_k = dev_alloc(max_kv * gqa_nkvh_rank * GQA_HD * 2)?;
                    let d_v = dev_alloc(max_kv * gqa_nkvh_rank * GQA_HD * 2)?;
                    unsafe {
                        v100_sm70_memset_zero(d_k, max_kv * gqa_nkvh_rank * GQA_HD * 2, st);
                        v100_sm70_memset_zero(d_v, max_kv * gqa_nkvh_rank * GQA_HD * 2, st);
                    }
                    let (mgqw, mgsc) = pack_ct_experts_w4a8_ex(&map, "mtp.layers.0.mlp.experts", e_start, experts_per_rank, "gate_proj", H, MOE_INTER, false, st)?;
                    let (muqw, musc) = pack_ct_experts_w4a8_ex(&map, "mtp.layers.0.mlp.experts", e_start, experts_per_rank, "up_proj", H, MOE_INTER, false, st)?;
                    let (mdqw, mdsc) = pack_ct_experts_w4a8_ex(&map, "mtp.layers.0.mlp.experts", e_start, experts_per_rank, "down_proj", MOE_INTER, H, false, st)?;
                    Some(SrvMtpWeights {
                        norm_emb: upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_embedding.weight")?, st)?,
                        norm_hid: upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_hidden.weight")?, st)?,
                        fc_emb: upload_w8a16(&read_linear_f16(&map, "mtp.fc_embedding")?, H, H, st)?,
                        fc_hid: upload_w8a16(&read_linear_f16(&map, "mtp.fc_hidden")?, H, H, st)?,
                        attn_hc: load_hc_w8_srv(&map, "mtp.layers.0.attn_hyper_connection", true, st)?,
                        mlp_hc: load_hc_w8_srv(&map, "mtp.layers.0.mlp_hyper_connection", true, st)?,
                        final_hc: load_hc_w8_srv(&map, "mtp.hyper_connection_mixer", false, st)?,
                        gqa: mtp_gqa,
                        router: upload_w8a16(&read_linear_f16(&map, "mtp.layers.0.mlp.gate")?, NUM_EXPERTS, H, st)?,
                        sh_g: upload_w8a16(&slice_rows_u16(&mshg, H, r * shared_inter_rank, shared_inter_rank), shared_inter_rank, H, st)?,
                        sh_u: upload_w8a16(&slice_rows_u16(&mshu, H, r * shared_inter_rank, shared_inter_rank), shared_inter_rank, H, st)?,
                        sh_d: upload_w8a16(&slice_cols_u16(&mshd, H, SHARED_INTER, r * shared_inter_rank, shared_inter_rank), H, shared_inter_rank, st)?,
                        sh_gs: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert_gate.weight")?, st)?,
                        gate_qw: mgqw, gate_sc: mgsc, up_qw: muqw, up_sc: musc, down_qw: mdqw, down_sc: mdsc,
                        d_e: dev_alloc(H * 2)?, d_en: dev_alloc(H * 2)?, d_ef: dev_alloc(H * 2)?,
                        d_hn: dev_alloc(HC_H * 2)?, d_hf: dev_alloc(HC_H * 2)?,
                        d_k, d_v, max_kv,
                    })
                } else {
                    if r == 0 && pure_dflash2 {
                        eprintln!("[Lucy 35B TP{} Serve] Pure DFlash2 mode: skipped unused MTP weights (-{:.2} GiB VRAM)", tp_size, mtp_gb_unit);
                    }
                    None
                };
                let d_last_hyper_slots = dev_alloc(max_slots * HC_H * 2)?;
                let mut mtp_kv_owner: Option<usize> = None;
                let mut mtp_kv_pos: usize = 0;
                let mut mtp_verify_graphs: std::collections::HashMap<(usize, i32, bool), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut mtp_verify_warmed: std::collections::HashSet<(usize, i32, bool)> = std::collections::HashSet::new();
                let mut mtp_draft_graphs: std::collections::HashMap<(bool, i32), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut mtp_draft_warmed: std::collections::HashSet<(bool, i32)> = std::collections::HashSet::new();
                let mut mtp_kv_graphs: std::collections::HashMap<usize, Option<*mut c_void>> = std::collections::HashMap::new();
                let mut mtp_kv_warmed: std::collections::HashSet<usize> = std::collections::HashSet::new();
                let mut gdn_restore_graphs: std::collections::HashMap<(usize, i32), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut gdn_restore_warmed: std::collections::HashSet<(usize, i32)> = std::collections::HashSet::new();
                let d_mtp_in_h = dev_alloc(HC_H * 2)?;
                let d_mtp_pos = dev_alloc(4)? as *mut i32;
                unsafe { v100_sm70_stream_sync(st); }

                let d_x_in = dev_alloc(chunk_cap * H * 2)?;
                let d_hyper = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_hnorm = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_hc_lr = dev_alloc(chunk_cap * HC_LR * 2)?;
                let d_hc_ml = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_hc_inj = dev_alloc(chunk_cap * HC * 2)?;
                let d_mixed = dev_alloc(chunk_cap * H * 2)?;
                let d_ar_out = dev_alloc(chunk_cap * H * 2)?;
                let (d_ar_vram0, d_ar_vram1) = if !use_p2p && tp_size > 1 {
                    (dev_alloc(chunk_cap * H * 2)?, dev_alloc(chunk_cap * H * 2)?)
                } else {
                    (ring.s0[r] as *mut c_void, ring.s1[r] as *mut c_void)
                };
                let d_ple_emb = dev_alloc(chunk_cap * H * 2)?;
                let d_ple_k = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_kn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_qn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_v = dev_alloc(chunk_cap * H * 2)?;
                let d_ple_gv = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_gn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_conv_st = dev_alloc(max_slots * 9 * HC_H * 2)?;
                let d_qkv = dev_alloc(chunk_cap * gdn_conv_ch_rank * 2)?;
                let d_qkv_out = dev_alloc(chunk_cap * gdn_conv_ch_rank * 2)?;
                let d_z = dev_alloc(chunk_cap * gdn_z_rank * 2)?;
                let d_gdn_out = dev_alloc(chunk_cap * gdn_z_rank * 2)?;
                let d_dec = dev_alloc(chunk_cap * gdn_nvh_rank * 4)? as *mut f32;
                let d_beta = dev_alloc(chunk_cap * gdn_nvh_rank * 4)? as *mut f32;
                let d_gqa_qproj = dev_alloc(chunk_cap * gqa_nqh_rank * GQA_HD * 2 * 2)?;
                let d_gqa_kproj = dev_alloc(chunk_cap * gqa_nkvh_rank * GQA_HD * 2)?;
                let d_gqa_vproj = dev_alloc(chunk_cap * gqa_nkvh_rank * GQA_HD * 2)?;
                let d_gqa_q = dev_alloc(chunk_cap * gqa_nqh_rank * GQA_HD * 2)?;
                let d_gqa_gate = dev_alloc(chunk_cap * gqa_nqh_rank * GQA_HD * 2)?;
                let d_gqa_out = dev_alloc(chunk_cap * gqa_nqh_rank * GQA_HD * 2)?;
                let d_router = dev_alloc(chunk_cap * NUM_EXPERTS * 2)?;
                let d_topk_ids = dev_alloc(chunk_cap * TOP_K * 4)? as *mut i32;
                let d_topk_w = dev_alloc(chunk_cap * TOP_K * 4)? as *mut f32;
                let d_moe_mid = dev_alloc(max_slots.max(512) * TOP_K * MOE_INTER * 2)?;
                let d_sh_g = dev_alloc(chunk_cap * shared_inter_rank * 2)?;
                let d_sh_u = dev_alloc(chunk_cap * shared_inter_rank * 2)?;
                let d_sh_o = dev_alloc(chunk_cap * H * 2)?;
                let d_sh_gs = dev_alloc(chunk_cap * 2)?;
                let d_w_deq = dev_alloc(H * MOE_INTER * 2)?;
                let d_x_gath = dev_alloc(chunk_cap * H * 2)?;
                let d_e_g = dev_alloc(chunk_cap * MOE_INTER * 2)?;
                let d_e_u = dev_alloc(chunk_cap * MOE_INTER * 2)?;
                let d_e_o = dev_alloc(chunk_cap * H * 2)?;
                let d_y_f32 = dev_alloc(chunk_cap * H * 4)? as *mut f32;
                let d_gath_idx = dev_alloc(chunk_cap * TOP_K * 4)? as *mut i32;
                let d_gath_w = dev_alloc(chunk_cap * TOP_K * 4)? as *mut f32;
                const BMTP_MAX_KV: usize = 512;
                let bdf_k_override: Option<usize> = std::env::var("LUCY_BDF_K").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v >= 1 && v <= df_k_model);
                let bmtp_k_override: Option<usize> = std::env::var("LUCY_BATCH_MTP_K").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v >= 1 && v <= 7);
                let logit_cap = if need_bmtp { max_slots.max(bmtp_max_m) } else if spec_enabled { max_slots.max(16) } else { max_slots };
                let d_logits = dev_alloc(logit_cap * vocab_rank * 2)?;
                let d_arg_id = dev_alloc(logit_cap * 4)? as *mut i32;
                let d_arg_val = dev_alloc(logit_cap * 4)? as *mut f32;
                let d_topk_id = dev_alloc(max_slots.max(128) * 16 * 4)? as *mut i32;
                let d_topk_val = dev_alloc(max_slots.max(128) * 16 * 4)? as *mut f32;
                struct BmtpState {
                    k_cache: *mut c_void,
                    v_cache: *mut c_void,
                    d_verify_hyper: *mut c_void,
                    d_in_h: *mut c_void,
                    d_e: *mut c_void,
                    d_en: *mut c_void,
                    d_ef: *mut c_void,
                    d_hn: *mut c_void,
                    d_hf: *mut c_void,
                    d_slot_c: *mut i32,
                    d_pos_c: *mut i32,
                    d_keep_k: *mut i32,
                    d_ref_idx: *mut i32,
                    d_ref_slot: *mut i32,
                    d_ref_pos: *mut i32,
                    saved_qkv_in: Vec<*mut c_void>,
                    saved_qkv_out: Vec<*mut c_void>,
                    saved_dec: Vec<*mut f32>,
                    saved_beta: Vec<*mut f32>,
                    d_saved_qkv_in_ptrs: *mut *const c_void,
                    d_saved_qkv_out_ptrs: *mut *const c_void,
                    d_saved_dec_ptrs: *mut *const f32,
                    d_saved_beta_ptrs: *mut *const f32,
                }
                let bmtp_state: Option<BmtpState> = if need_bmtp {
                    let (k_cache, v_cache) = if need_mtp_weights {
                        let bmtp_kv_bytes = max_slots * BMTP_MAX_KV * gqa_nkvh_rank * GQA_HD * 2;
                        let kc = dev_alloc(bmtp_kv_bytes)?;
                        let vc = dev_alloc(bmtp_kv_bytes)?;
                        unsafe {
                            v100_sm70_memset_zero(kc, bmtp_kv_bytes, st);
                            v100_sm70_memset_zero(vc, bmtp_kv_bytes, st);
                        }
                        (kc, vc)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    let mut saved_qkv_in = Vec::with_capacity(30);
                    let mut saved_qkv_out = Vec::with_capacity(30);
                    let mut saved_dec = Vec::with_capacity(30);
                    let mut saved_beta = Vec::with_capacity(30);
                    for _ in 0..30 {
                        saved_qkv_in.push(dev_alloc(bmtp_max_m * gdn_conv_ch_rank * 2)?);
                        saved_qkv_out.push(dev_alloc(bmtp_max_m * gdn_conv_ch_rank * 2)?);
                        saved_dec.push(dev_alloc(bmtp_max_m * gdn_nvh_rank * 4)? as *mut f32);
                        saved_beta.push(dev_alloc(bmtp_max_m * gdn_nvh_rank * 4)? as *mut f32);
                    }
                    let d_saved_qkv_in_ptrs = dev_alloc(30 * 8)? as *mut *const c_void;
                    let d_saved_qkv_out_ptrs = dev_alloc(30 * 8)? as *mut *const c_void;
                    let d_saved_dec_ptrs = dev_alloc(30 * 8)? as *mut *const f32;
                    let d_saved_beta_ptrs = dev_alloc(30 * 8)? as *mut *const f32;
                    let h_qin: Vec<*const c_void> = saved_qkv_in.iter().map(|&p| p as *const c_void).collect();
                    let h_qout: Vec<*const c_void> = saved_qkv_out.iter().map(|&p| p as *const c_void).collect();
                    let h_dec: Vec<*const f32> = saved_dec.iter().map(|&p| p as *const f32).collect();
                    let h_beta: Vec<*const f32> = saved_beta.iter().map(|&p| p as *const f32).collect();
                    unsafe {
                        v100_sm70_memcpy_h2d(d_saved_qkv_in_ptrs as *mut c_void, h_qin.as_ptr() as *const c_void, 30 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_qkv_out_ptrs as *mut c_void, h_qout.as_ptr() as *const c_void, 30 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_dec_ptrs as *mut c_void, h_dec.as_ptr() as *const c_void, 30 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_beta_ptrs as *mut c_void, h_beta.as_ptr() as *const c_void, 30 * 8, st);
                    }
                    Some(BmtpState {
                        k_cache, v_cache,
                        d_verify_hyper: dev_alloc(bmtp_max_m * HC_H * 2)?,
                        d_in_h: dev_alloc(bmtp_max_m * HC_H * 2)?,
                        d_e: dev_alloc(bmtp_max_m * H * 2)?,
                        d_en: dev_alloc(bmtp_max_m * H * 2)?,
                        d_ef: dev_alloc(bmtp_max_m * H * 2)?,
                        d_hn: dev_alloc(bmtp_max_m * HC_H * 2)?,
                        d_hf: dev_alloc(bmtp_max_m * HC_H * 2)?,
                        d_slot_c: dev_alloc(logit_cap * 4)? as *mut i32,
                        d_pos_c: dev_alloc(logit_cap * 4)? as *mut i32,
                        d_keep_k: dev_alloc(logit_cap * 4)? as *mut i32,
                        d_ref_idx: dev_alloc(bmtp_max_m * 4)? as *mut i32,
                        d_ref_slot: dev_alloc(bmtp_max_m * 4)? as *mut i32,
                        d_ref_pos: dev_alloc(bmtp_max_m * 4)? as *mut i32,
                        saved_qkv_in, saved_qkv_out, saved_dec, saved_beta,
                        d_saved_qkv_in_ptrs, d_saved_qkv_out_ptrs, d_saved_dec_ptrs, d_saved_beta_ptrs,
                    })
                } else {
                    None
                };
                let mut bmtp_kv_pos: Vec<usize> = vec![0; max_slots];
                let mut bmtp_kv_last_pos: Vec<usize> = vec![usize::MAX; max_slots];
                let mut bmtp_draft_graphs: HashMap<(usize, i32), Option<*mut c_void>> = HashMap::new();
                let mut bmtp_draft_warmed: HashMap<(usize, i32), usize> = HashMap::new();
                let mut bmtp_verify_graphs: HashMap<(usize, usize, i32, bool), Option<*mut c_void>> = HashMap::new();
                let mut bmtp_verify_warmed: HashMap<(usize, usize, i32, bool), usize> = HashMap::new();
                let d_ar_seq = dev_alloc(4)? as *mut u32;
                const GQA_SPLITK_MAX_M: usize = 128;
                const GQA_SPLITK_SPLITS: usize = 8;
                let d_gqa_part_o = dev_alloc(GQA_SPLITK_MAX_M * gqa_nqh_rank * GQA_SPLITK_SPLITS * GQA_HD * 4)?;
                let d_gqa_part_m = dev_alloc(GQA_SPLITK_MAX_M * gqa_nqh_rank * GQA_SPLITK_SPLITS * 4)?;
                let d_gqa_part_l = dev_alloc(GQA_SPLITK_MAX_M * gqa_nqh_rank * GQA_SPLITK_SPLITS * 4)?;
                let use_legacy_moe = std::env::var("LUCY_MOE_LEGACY").map(|v| v == "1").unwrap_or(false);
                let moe_oea_thresh: f32 = std::env::var("LUCY_MOE_OEA").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(0.0);
                unsafe { v100_sm70_lucy_vq_set_oea_thresh(moe_oea_thresh); }
                if r == 0 && moe_oea_thresh > 0.0 { eprintln!("[Lucy 35B TP2] OEA enabled (thresh={:.4})", moe_oea_thresh); }
                let force_dp4a_m1 = std::env::var("LUCY_MOE_DP4A_M1").map(|v| v == "1").unwrap_or(false);
                let use_gqa_splitk = std::env::var("LUCY_GQA_SPLITK").map(|v| v != "0").unwrap_or(true);
                let use_serve_graph = offload_moe_layers == 0 && std::env::var("LUCY_SERVE_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
                let mtp_k: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default_mtp_k).min(7);
                let mtp_relax: f32 = std::env::var("LUCY_SERVE_MTP_RELAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0f32).max(0.0f32);
                let mtp_use_relax = mtp_relax > 0.0;
                let mtp_relax_cfg = if mtp_use_relax {
                    RelaxConfig { max_logit_margin: mtp_relax, min_prob_ratio: (-mtp_relax).exp(), top_k: 8, strict_greedy: false }
                } else {
                    RelaxConfig::strict()
                };
                let mtp_k_max: usize = mtp_k;
                let mtp_vm_cap: usize = (1 + mtp_k_max).max(df_b_model).max(9).min(logit_cap);
                let srv_suf_max_k: usize = std::env::var("LUCY_SUFFIX_MAX_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if use_dflash2 { df_k_model.max(8) } else { 8usize }).min(mtp_vm_cap.saturating_sub(1));
                let use_adaptive_k: bool = std::env::var("LUCY_SERVE_ADAPTIVE_K").map(|v| v != "0").unwrap_or(true);
                let mut adaptive_k = crate::speculative::AdaptiveSpecController::new(2, mtp_k_max.max(2), mtp_k_max.max(2));
                let mut offload_df_ctrl = crate::moe_cache::OffloadDFlashController::from_env(df_k_model);
                let moe_cache_trace: bool = std::env::var("LUCY_MOE_CACHE_TRACE").map(|v| v == "1").unwrap_or(false);
                let mut offload_decode_steps: u64 = 0;
                let mtp_vm: usize = 1 + mtp_k;
                let mut decode_graph_warmed: HashMap<(usize, i32, bool), usize> = HashMap::new();
                let sync_both_ok = |ok: bool| -> bool {
                    graph_cap_flags[r].store(if ok { 1 } else { 0 }, Ordering::Release);
                    bar.wait();
                    let mut both = true;
                    for k in 0..tp_size {
                        if graph_cap_flags[k].load(Ordering::Acquire) == 0 { both = false; }
                    }
                    bar.wait();
                    both
                };
                let mut decode_graphs: HashMap<(usize, i32, bool), Option<*mut c_void>> = HashMap::new();
                let mut bdf_ema_ms: [[f32; 16]; 33] = [[0.0f32; 16]; 33];
                let mut bdf_ema_n: [[u32; 16]; 33] = [[0u32; 16]; 33];
                let d_slot_ids = dev_alloc(logit_cap * 4)? as *mut i32;
                let d_pos_arr = dev_alloc(logit_cap * 4)? as *mut i32;

                let mut gdn_conv_st = Vec::with_capacity(30);
                let mut gdn_rec_st = Vec::with_capacity(30);
                let mut gqa_k_cache = Vec::with_capacity(10);
                let mut gqa_v_cache = Vec::with_capacity(10);
                let mut gqa_k_scale = Vec::with_capacity(10);
                let mut gqa_v_scale = Vec::with_capacity(10);
                let d_page_table = dev_alloc(max_slots * max_pages_per_slot * 4)? as *mut i32;
                let mut local_page_table = vec![-1i32; max_slots * max_pages_per_slot];
                for l in 0..NUM_LAYERS {
                    if l % 4 == 3 {
                        let kc = dev_alloc(num_kv_pages * KV_PAGE_SIZE * gqa_nkvh_rank * GQA_HD)?;
                        let vc = dev_alloc(num_kv_pages * KV_PAGE_SIZE * gqa_nkvh_rank * GQA_HD)?;
                        let ks = dev_alloc(num_kv_pages * KV_PAGE_SIZE * gqa_nkvh_rank * 2)?;
                        let vs = dev_alloc(num_kv_pages * KV_PAGE_SIZE * gqa_nkvh_rank * 2)?;
                        gqa_k_cache.push(kc);
                        gqa_v_cache.push(vc);
                        gqa_k_scale.push(ks);
                        gqa_v_scale.push(vs);
                    } else {
                        let cs = dev_alloc(max_slots * 3 * gdn_conv_ch_rank * 2)?;
                        let rs = dev_alloc(max_slots * gdn_nvh_rank * 128 * 128 * 4)?;
                        gdn_conv_st.push(cs);
                        gdn_rec_st.push(rs as *mut f32);
                    }
                }
                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();

                if r == 0 {
                    println!(
                        "[Lucy v1.5 Serve TP{} GPU {:?}] 40L loaded ({:.2}s) | moe_gpu={}/40 offload_ram={} | max_slots={} max_seq={} | kv=paged_q8 ({:.1}GiB, {} pages, {} tok) | ram_prefix_gb={} min_prefix_tok={} stride={} | http://{} (model={})",
                        tp_size, devs, t_load.elapsed().as_secs_f64(), gpu_moe_layers, offload_moe_layers, max_slots, max_seq,
                        kv_pool_gb, num_kv_pages, num_kv_pages * KV_PAGE_SIZE,
                        prefix_cfg.capacity_gb(), prefix_cfg.min_prefix_tokens, prefix_cfg.stride_tokens,
                        bind_s, model_s
                    );
                    let q_http = Arc::clone(&req_queue);
                    let tok_http = Arc::clone(&tok);
                    let act_http = Arc::clone(&active_count);
                    let qcnt_http = Arc::clone(&queued_count);
                    let tot_http = Arc::clone(&total_reqs);
                    let pm_http = Arc::clone(&prefix_metrics);
                    let km_http = Arc::clone(&kv_metrics);
                    let mname_http = model_s.clone();
                    std::thread::spawn(move || {
                        let listener = TcpListener::bind(&bind_s).expect("TcpListener bind failed");
                        for conn in listener.incoming() {
                            if let Ok(stream) = conn {
                                let q_c = Arc::clone(&q_http);
                                let tok_c = Arc::clone(&tok_http);
                                let act_c = Arc::clone(&act_http);
                                let qcnt_c = Arc::clone(&qcnt_http);
                                let tot_c = Arc::clone(&tot_http);
                                let pm_c = Arc::clone(&pm_http);
                                let km_c = Arc::clone(&km_http);
                                let mname_c = mname_http.clone();
                                std::thread::spawn(move || {
                                    let _ = handle_openai_conn(stream, q_c, tok_c, act_c, qcnt_c, tot_c, pm_c, km_c, &mname_c, max_slots, max_seq);
                                });
                            }
                        }
                    });
                }

                let cur_ar_src = |step: u32| -> *mut c_void {
                    if (step & 1) == 0 { d_ar_vram0 } else { d_ar_vram1 }
                };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        cur_ar_src(step), d_ar_out,
                        d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, tp_size as i32, st,
                    );
                };
                let (d_gdn_conv_ptrs, d_mtp_conv_ptrs, d_gdn_rec_ptrs, d_mtp_rec_ptrs) = if let Some(ref vscr) = verify_scratch {
                    let ng = 30usize;
                    let dc = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let dr = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let h_dc: Vec<*mut c_void> = gdn_conv_st.iter().copied().collect();
                    let h_dr: Vec<*mut c_void> = gdn_rec_st.iter().map(|&x| x as *mut c_void).collect();
                    unsafe {
                        v100_sm70_memcpy_h2d(dc as *mut c_void, h_dc.as_ptr() as *const c_void, ng * 8, st);
                        v100_sm70_memcpy_h2d(dr as *mut c_void, h_dr.as_ptr() as *const c_void, ng * 8, st);
                    }
                    let (mc, mr) = if !vscr.gdn_conv.is_empty() {
                        let mc = dev_alloc(ng * 8)? as *mut *mut c_void;
                        let mr = dev_alloc(ng * 8)? as *mut *mut c_void;
                        let h_mc: Vec<*mut c_void> = vscr.gdn_conv.iter().copied().collect();
                        let h_mr: Vec<*mut c_void> = vscr.gdn_rec.iter().map(|&x| x as *mut c_void).collect();
                        unsafe {
                            v100_sm70_memcpy_h2d(mc as *mut c_void, h_mc.as_ptr() as *const c_void, ng * 8, st);
                            v100_sm70_memcpy_h2d(mr as *mut c_void, h_mr.as_ptr() as *const c_void, ng * 8, st);
                        }
                        (mc, mr)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    (dc, mc, dr, mr)
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };
                let run_hc_mix = |hc: &SrvW8Hc, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    let (ii, isc) = if need_inj { if let Some(inj) = hc.inject { (inj.i8p as *const c_void, inj.sc as *const c_void) } else { (std::ptr::null(), std::ptr::null()) } } else { (std::ptr::null(), std::ptr::null()) };
                    v100_sm70_w8a16_hc_down_silu_inj_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, ii, isc, d_hc_inj, m, HC_LR as i32, HC as i32, HC_H as i32, st);
                    if m <= 64 {
                        v100_sm70_w8a16_hc_up_mix_2048_multim_f16(d_hnorm, d_hc_lr, hc.up.i8p, hc.up.sc, d_mixed, m, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(d_hc_lr, hc.up.i8p, hc.up.sc, d_hc_ml, m, HC_H as i32, HC_LR as i32, st);
                        v100_sm70_qwen4_hc_mix_f16(d_hnorm, d_hc_ml, d_mixed, m, HC as i32, H as i32, st);
                    }
                };
                const STAGE_MAX_E: usize = 64;
                struct MoeOffloadStage {
                    d_gate: *mut u32,
                    d_up: *mut u32,
                    d_down: *mut u32,
                    d_gate_sc: *mut c_void,
                    d_up_sc: *mut c_void,
                    d_down_sc: *mut c_void,
                    d_topk_ids: *mut i32,
                    d_y_f32: *mut f32,
                    h_ids_d2h: *mut i32,
                    h_ids_remap: *mut i32,
                    remap_stride: usize,
                    copy_stream: *mut c_void,
                    h_w_d2h: *mut f32,
                    h_x_d2h: *mut u16,
                    h_y_cold_f32: *mut f32,
                    d_y_cold_f32: *mut f32,
                }
                struct LayerGpuCache {
                    d_gate: *mut u32,
                    d_up: *mut u32,
                    d_down: *mut u32,
                    d_gate_sc: *mut c_void,
                    d_up_sc: *mut c_void,
                    d_down_sc: *mut c_void,
                    lru: crate::moe_cache::LayerExpertLru,
                    compute_done_ev: *mut c_void,
                    promo_done_ev: *mut c_void,
                }
                let moe_stage: Option<MoeOffloadStage> = if offload_moe_layers > 0 {
                    let mut max_gu = 0usize; let mut max_dn = 0usize;
                    let mut max_gu_sc = 0usize; let mut max_dn_sc = 0usize;
                    for lg in &layers {
                        if lg.moe.offloaded_host {
                            max_gu = max_gu.max(lg.moe.exp_gu_bytes);
                            max_dn = max_dn.max(lg.moe.exp_dn_bytes);
                            max_gu_sc = max_gu_sc.max(lg.moe.exp_gu_sc_bytes);
                            max_dn_sc = max_dn_sc.max(lg.moe.exp_dn_sc_bytes);
                        }
                    }
                    let d_gate = dev_alloc((STAGE_MAX_E * max_gu).max(64))? as *mut u32;
                    let d_up = dev_alloc((STAGE_MAX_E * max_gu).max(64))? as *mut u32;
                    let d_down = dev_alloc((STAGE_MAX_E * max_dn).max(64))? as *mut u32;
                    let d_gate_sc = if max_gu_sc > 0 { dev_alloc(STAGE_MAX_E * max_gu_sc)? } else { std::ptr::null_mut() };
                    let d_up_sc = if max_gu_sc > 0 { dev_alloc(STAGE_MAX_E * max_gu_sc)? } else { std::ptr::null_mut() };
                    let d_down_sc = if max_dn_sc > 0 { dev_alloc(STAGE_MAX_E * max_dn_sc)? } else { std::ptr::null_mut() };
                    let remap_stride = 512 * TOP_K;
                    let d_topk_ids_st = dev_alloc(remap_stride * 4)? as *mut i32;
                    let d_y_f32_st = dev_alloc(512 * H * 4)? as *mut f32;
                    let h_ids_d2h = unsafe { v100_sm70_alloc_pinned_host(remap_stride * 4) } as *mut i32;
                    let h_ids_remap = unsafe { v100_sm70_alloc_pinned_host(4 * remap_stride * 4) } as *mut i32;
                    if h_ids_d2h.is_null() || h_ids_remap.is_null() {
                        return Err("v100_sm70_alloc_pinned_host failed for MoE staging".into());
                    }
                    let (copy_stream, h_w_d2h, h_x_d2h, h_y_cold_f32, d_y_cold_f32) = if use_cpu_cold_moe {
                        let mut cs: *mut c_void = std::ptr::null_mut();
                        if unsafe { v100_sm70_stream_create(&mut cs) } != 0 {
                            return Err("v100_sm70_stream_create failed for copy_stream".into());
                        }
                        let hw = unsafe { v100_sm70_alloc_pinned_host(16 * TOP_K * 4) } as *mut f32;
                        let hx = unsafe { v100_sm70_alloc_pinned_host(16 * H * 2) } as *mut u16;
                        let hy = unsafe { v100_sm70_alloc_pinned_host(16 * H * 4) } as *mut f32;
                        let dy = dev_alloc(16 * H * 4)? as *mut f32;
                        if hw.is_null() || hx.is_null() || hy.is_null() {
                            return Err("v100_sm70_alloc_pinned_host failed for Stage2 CPU-cold buffers".into());
                        }
                        (cs, hw, hx, hy, dy)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    Some(MoeOffloadStage {
                        d_gate, d_up, d_down, d_gate_sc, d_up_sc, d_down_sc,
                        d_topk_ids: d_topk_ids_st, d_y_f32: d_y_f32_st, h_ids_d2h, h_ids_remap, remap_stride,
                        copy_stream, h_w_d2h, h_x_d2h, h_y_cold_f32, d_y_cold_f32,
                    })
                } else {
                    None
                };
                let mut layer_caches_vec: Vec<Option<LayerGpuCache>> = Vec::with_capacity(NUM_LAYERS);
                let mut allocated_cache_layers = 0usize;
                for lg in &layers {
                    if lg.moe.offloaded_host && cache_slots_per_layer > 0 {
                        let cap = cache_slots_per_layer.min(experts_per_rank.saturating_sub(1));
                        let d_gate = dev_alloc((cap * lg.moe.exp_gu_bytes).max(64))? as *mut u32;
                        let d_up = dev_alloc((cap * lg.moe.exp_gu_bytes).max(64))? as *mut u32;
                        let d_down = dev_alloc((cap * lg.moe.exp_dn_bytes).max(64))? as *mut u32;
                        let d_gate_sc = if lg.moe.exp_gu_sc_bytes > 0 { dev_alloc(cap * lg.moe.exp_gu_sc_bytes)? } else { std::ptr::null_mut() };
                        let d_up_sc = if lg.moe.exp_gu_sc_bytes > 0 { dev_alloc(cap * lg.moe.exp_gu_sc_bytes)? } else { std::ptr::null_mut() };
                        let d_down_sc = if lg.moe.exp_dn_sc_bytes > 0 { dev_alloc(cap * lg.moe.exp_dn_sc_bytes)? } else { std::ptr::null_mut() };
                        let (compute_done_ev, promo_done_ev) = if use_cpu_cold_moe {
                            let mut ce: *mut c_void = std::ptr::null_mut();
                            let mut pe: *mut c_void = std::ptr::null_mut();
                            if unsafe { v100_sm70_event_create(&mut ce) } != 0
                                || unsafe { v100_sm70_event_create(&mut pe) } != 0
                            {
                                return Err("v100_sm70_event_create failed for Stage2 LRU cache".into());
                            }
                            (ce, pe)
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        layer_caches_vec.push(Some(LayerGpuCache {
                            d_gate, d_up, d_down, d_gate_sc, d_up_sc, d_down_sc,
                            lru: crate::moe_cache::LayerExpertLru::new(cap, experts_per_rank),
                            compute_done_ev, promo_done_ev,
                        }));
                        allocated_cache_layers += 1;
                    } else {
                        layer_caches_vec.push(None);
                    }
                }
                if r == 0 && allocated_cache_layers > 0 {
                    eprintln!(
                        "[Lucy 35B TP{} Serve] Per-Expert LRU VRAM cache allocated: {} layers x {}/{} experts ({:.2} GiB VRAM)",
                        tp_size, allocated_cache_layers, cache_slots_per_layer, experts_per_rank, moe_plan.est_cache_vram_gb
                    );
                }
                let cpu_cold_pool: Option<std::cell::RefCell<crate::moe_cpu_simd::ColdMoeThreadPool>> = if use_cpu_cold_moe {
                    let pool = crate::moe_cpu_simd::ColdMoeThreadPool::new(cpu_moe_threads_per_rank);
                    if r == 0 {
                        eprintln!(
                            "[Lucy 35B TP{} Serve] Stage2 CPU-Cold spin-pool ready: tier={} threads={}/rank",
                            tp_size, pool.tier().as_str(), pool.num_threads()
                        );
                    }
                    Some(std::cell::RefCell::new(pool))
                } else {
                    None
                };
                let layer_caches = std::cell::RefCell::new(layer_caches_vec);
                let cache_step_stats = std::cell::Cell::new((0usize, 0usize));
                let cache_tot_stats = std::cell::Cell::new((0u64, 0u64));
                let cpu_cold_stats = std::cell::Cell::new((0u64, 0u64));
                let run_moe = |layer_idx: usize, moe: &SrvW8Moe, m: usize, out_buf: *mut c_void| unsafe {
                    let mi = m as i32;
                    let mut sh_precomputed = false;
                    let rtr_ok = m <= 64 && NUM_EXPERTS == 256 && TOP_K == 8
                        && v100_sm70_w8a16_router_topk256_f16(d_mixed, moe.router.i8p, moe.router.sc, d_topk_ids, d_topk_w, mi, H as i32, st) == 0;
                    if !rtr_ok {
                        v100_sm70_w8a16_linear_f16(d_mixed, moe.router.i8p, moe.router.sc, d_router, mi, NUM_EXPERTS as i32, H as i32, st);
                        v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, TOP_K as i32, st);
                    }
                    if moe.offloaded_host {
                        let stg = moe_stage.as_ref().unwrap();
                        let mut lc_guard = layer_caches.borrow_mut();
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(512);
                            let n_ids = sub * TOP_K;
                            let sub_x = (d_mixed as *const u8).add(off * H * 2) as *const c_void;
                            let sub_out = (out_buf as *mut u8).add(off * H * 2) as *mut c_void;
                            let sub_w = d_topk_w.add(off * TOP_K);
                            let can_cpu_cold = use_cpu_cold_moe && sub <= 16 && moe.lvq_profile == 0 && moe.gate_sc.is_null();
                            if let Some(ref mut lc) = lc_guard[layer_idx] {
                                if lc.lru.has_pending_promotions() && !lc.promo_done_ev.is_null() {
                                    if v100_sm70_event_query(lc.promo_done_ev) == 0 {
                                        lc.lru.commit_promotions();
                                    }
                                }
                            }
                            v100_sm70_memcpy_d2h(stg.h_ids_d2h as *mut c_void, d_topk_ids.add(off * TOP_K) as *const c_void, n_ids * 4, st);
                            if can_cpu_cold {
                                v100_sm70_memcpy_d2h(stg.h_w_d2h as *mut c_void, sub_w as *const c_void, n_ids * 4, st);
                                v100_sm70_memcpy_d2h(stg.h_x_d2h as *mut c_void, sub_x, sub * H * 2, st);
                            }
                            v100_sm70_stream_sync(st);
                            let ids_slice = std::slice::from_raw_parts(stg.h_ids_d2h, n_ids);
                            let mut freq = [0u32; NUM_EXPERTS];
                            for &eid in ids_slice {
                                if eid >= 0 {
                                    let eu = eid as usize;
                                    if eu >= e_start && eu < e_start + experts_per_rank {
                                        freq[eu - e_start] += 1;
                                    }
                                }
                            }
                            let mut unique_le = [0usize; NUM_EXPERTS];
                            let mut u_cnt = 0usize;
                            for le in 0..experts_per_rank {
                                if freq[le] > 0 {
                                    unique_le[u_cnt] = le;
                                    u_cnt += 1;
                                }
                            }
                            let mut handled_hybrid = false;
                            if u_cnt == 0 {
                                v100_sm70_memset_zero(sub_out, sub * H * 2, st);
                                handled_hybrid = true;
                            } else if can_cpu_cold {
                                if let Some(ref mut lc) = lc_guard[layer_idx] {
                                    let mut raw_misses = 0usize;
                                    for i in 0..u_cnt {
                                        if !lc.lru.is_resident(unique_le[i]) {
                                            raw_misses += 1;
                                        }
                                    }
                                    if raw_misses == 0 || raw_misses >= cpu_min_cold {
                                        let plan = lc.lru.plan_hybrid(&unique_le[..u_cnt], &freq, cpu_promote_hits, 2);
                                        let (sh, sm) = cache_step_stats.get();
                                        cache_step_stats.set((sh + plan.step_hits, sm + plan.step_misses));
                                        let (th, tm) = cache_tot_stats.get();
                                        cache_tot_stats.set((th + plan.step_hits as u64, tm + plan.step_misses as u64));
                                        if !plan.cold_experts.is_empty() || !plan.async_promotions.is_empty() {
                                            let (ce, cp) = cpu_cold_stats.get();
                                            cpu_cold_stats.set((
                                                ce + plan.cold_experts.len() as u64,
                                                cp + plan.async_promotions.len() as u64,
                                            ));
                                        }
                                        // T=0: Non-blocking CPU-Cold launch first so workers run in parallel with GPU Hot
                                        let mut cpu_submitted = false;
                                        let mut pool_opt = cpu_cold_pool.as_ref().map(|p| p.borrow_mut());
                                        if !plan.cold_experts.is_empty() {
                                            if let Some(ref mut pool) = pool_opt {
                                                let w_slice = std::slice::from_raw_parts(stg.h_w_d2h, n_ids);
                                                cpu_submitted = pool.submit_fitq_t5_cold(
                                                    moe.gate_qw as *const u8,
                                                    moe.up_qw as *const u8,
                                                    moe.down_qw as *const u8,
                                                    moe.exp_gu_bytes,
                                                    moe.exp_dn_bytes,
                                                    stg.h_x_d2h as *const u16,
                                                    ids_slice,
                                                    w_slice,
                                                    e_start,
                                                    experts_per_rank,
                                                    &plan.cold_experts,
                                                    sub,
                                                    TOP_K,
                                                    H,
                                                    MOE_INTER,
                                                    stg.h_y_cold_f32,
                                                );
                                            }
                                        }
                                        // T=1: GPU Hot-Experts on compute stream (overlapped with CPU Cold)
                                        if !plan.async_promotions.is_empty() && !lc.compute_done_ev.is_null() {
                                            v100_sm70_event_record(lc.compute_done_ev, st);
                                        }
                                        if plan.hot_count > 0 {
                                            let h_remap_ptr = stg.h_ids_remap;
                                            let remap_slice = std::slice::from_raw_parts_mut(h_remap_ptr, n_ids);
                                            for j in 0..n_ids {
                                                let eid = ids_slice[j];
                                                if eid >= 0 {
                                                    let eu = eid as usize;
                                                    if eu >= e_start && eu < e_start + experts_per_rank {
                                                        remap_slice[j] = plan.hot_le_to_slot[eu - e_start];
                                                    } else {
                                                        remap_slice[j] = -1;
                                                    }
                                                } else {
                                                    remap_slice[j] = -1;
                                                }
                                            }
                                            v100_sm70_memcpy_h2d(stg.d_topk_ids as *mut c_void, h_remap_ptr as *const c_void, n_ids * 4, st);
                                            let e_loc = plan.cache_e_local as i32;
                                            if cpu_submitted {
                                                v100_sm70_fitq_t5_moe_ep4_f32acc(
                                                    sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                                    stg.d_topk_ids, sub_w, stg.d_y_f32, 1,
                                                    sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                                );
                                            } else {
                                                v100_sm70_fitq_t5_moe_ep4_f16(
                                                    sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                                    stg.d_topk_ids, sub_w, sub_out,
                                                    sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                                );
                                            }
                                        }
                                        // T=2: 2-Hit async H2D promotions on copy_stream (overlapped with GPU Hot + CPU Cold)
                                        if !plan.async_promotions.is_empty() && !stg.copy_stream.is_null() {
                                            if !lc.compute_done_ev.is_null() {
                                                v100_sm70_stream_wait_event(stg.copy_stream, lc.compute_done_ev);
                                            }
                                            for &(le0, sl0) in &plan.async_promotions {
                                                v100_sm70_memcpy_h2d(
                                                    (lc.d_gate as *mut u8).add(sl0 * moe.exp_gu_bytes) as *mut c_void,
                                                    (moe.gate_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                                    moe.exp_gu_bytes, stg.copy_stream,
                                                );
                                                v100_sm70_memcpy_h2d(
                                                    (lc.d_up as *mut u8).add(sl0 * moe.exp_gu_bytes) as *mut c_void,
                                                    (moe.up_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                                    moe.exp_gu_bytes, stg.copy_stream,
                                                );
                                                v100_sm70_memcpy_h2d(
                                                    (lc.d_down as *mut u8).add(sl0 * moe.exp_dn_bytes) as *mut c_void,
                                                    (moe.down_qw as *const u8).add(le0 * moe.exp_dn_bytes) as *const c_void,
                                                    moe.exp_dn_bytes, stg.copy_stream,
                                                );
                                            }
                                            if !lc.promo_done_ev.is_null() {
                                                v100_sm70_event_record(lc.promo_done_ev, stg.copy_stream);
                                            }
                                        }
                                        // T=2.5: Overlap GPU Shared Expert (sh_gate/up/swiglu/down -> d_sh_o) with CPU Cold MoE!
                                        if cpu_submitted && off == 0 && sub == m {
                                            let sh_ok = m <= 64
                                                && v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(
                                                    d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc,
                                                    moe.sh_up.i8p, moe.sh_up.sc, moe.sh_gate_scalar,
                                                    d_sh_g, d_sh_gs, mi, shared_inter_rank as i32, H as i32, st,
                                                ) == 0;
                                            if !sh_ok {
                                                v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc, d_sh_g, mi, shared_inter_rank as i32, H as i32, st);
                                                v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_up.i8p, moe.sh_up.sc, d_sh_u, mi, shared_inter_rank as i32, H as i32, st);
                                                v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, mi * shared_inter_rank as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                                            }
                                            v100_sm70_w8a16_linear_f16(d_sh_g, moe.sh_down.i8p, moe.sh_down.sc, d_sh_o, mi, H as i32, shared_inter_rank as i32, st);
                                            sh_precomputed = true;
                                        }
                                        // T=3: Caller thread joins CPU Cold spin-pool as worker 0
                                        if cpu_submitted {
                                            if let Some(ref mut pool) = pool_opt {
                                                pool.help_and_wait();
                                            }
                                        }
                                        drop(pool_opt);
                                        // T=4: Upload tiny CPU-Cold FP32 output (8..128 KiB) & exact FP32 merge -> FP16
                                        if cpu_submitted {
                                            v100_sm70_memcpy_h2d(
                                                stg.d_y_cold_f32 as *mut c_void,
                                                stg.h_y_cold_f32 as *const c_void,
                                                sub * H * 4,
                                                st,
                                            );
                                            if plan.hot_count > 0 {
                                                v100_sm70_add_f32_pair_to_f16(
                                                    stg.d_y_f32,
                                                    stg.d_y_cold_f32,
                                                    sub_out,
                                                    (sub * H) as i32,
                                                    st,
                                                );
                                            } else {
                                                v100_sm70_f32_to_f16(
                                                    stg.d_y_cold_f32,
                                                    sub_out,
                                                    (sub * H) as i32,
                                                    st,
                                                );
                                            }
                                        } else if plan.hot_count == 0 {
                                            v100_sm70_memset_zero(sub_out, sub * H * 2, st);
                                        }
                                        handled_hybrid = true;
                                    }
                                } else if let Some(ref pool_cell) = cpu_cold_pool {
                                    // 0-slot ultra-low-VRAM mode: execute all cold experts on CPU SIMD pool
                                    let w_slice = std::slice::from_raw_parts(stg.h_w_d2h, n_ids);
                                    let mut pool = pool_cell.borrow_mut();
                                    let ok = pool.submit_fitq_t5_cold(
                                        moe.gate_qw as *const u8,
                                        moe.up_qw as *const u8,
                                        moe.down_qw as *const u8,
                                        moe.exp_gu_bytes,
                                        moe.exp_dn_bytes,
                                        stg.h_x_d2h as *const u16,
                                        ids_slice,
                                        w_slice,
                                        e_start,
                                        experts_per_rank,
                                        &unique_le[..u_cnt],
                                        sub,
                                        TOP_K,
                                        H,
                                        MOE_INTER,
                                        stg.h_y_cold_f32,
                                    );
                                    if ok {
                                        pool.help_and_wait();
                                        drop(pool);
                                        let (ce, cp) = cpu_cold_stats.get();
                                        cpu_cold_stats.set((ce + u_cnt as u64, cp));
                                        v100_sm70_memcpy_h2d(
                                            stg.d_y_cold_f32 as *mut c_void,
                                            stg.h_y_cold_f32 as *const c_void,
                                            sub * H * 4,
                                            st,
                                        );
                                        v100_sm70_f32_to_f16(stg.d_y_cold_f32, sub_out, (sub * H) as i32, st);
                                        handled_hybrid = true;
                                    }
                                }
                            }
                            if handled_hybrid {
                                // Already computed via Stage 2 GPU-Hot / CPU-Cold hybrid path
                            } else if let Some(ref mut lc) = lc_guard[layer_idx] {
                                if lc.lru.has_pending_promotions() && !stg.copy_stream.is_null() {
                                    v100_sm70_stream_sync(stg.copy_stream);
                                    lc.lru.commit_promotions();
                                }
                                let allow_evict = sub <= 16;
                                let plan = lc.lru.plan_step(&unique_le[..u_cnt], &freq, allow_evict);
                                if allow_evict {
                                    let (sh, sm) = cache_step_stats.get();
                                    cache_step_stats.set((sh + plan.step_hits, sm + plan.step_misses));
                                    let (th, tm) = cache_tot_stats.get();
                                    cache_tot_stats.set((th + plan.step_hits as u64, tm + plan.step_misses as u64));
                                }
                                // H2D copy only newly admitted cache misses (with contiguous run coalescing)
                                let copies = &plan.copies_to_cache;
                                let mut ci_c = 0usize;
                                while ci_c < copies.len() {
                                    let (le0, sl0) = copies[ci_c];
                                    let mut run = 1usize;
                                    while ci_c + run < copies.len()
                                        && copies[ci_c + run].0 == le0 + run
                                        && copies[ci_c + run].1 == sl0 + run
                                    {
                                        run += 1;
                                    }
                                    v100_sm70_memcpy_h2d(
                                        (lc.d_gate as *mut u8).add(sl0 * moe.exp_gu_bytes) as *mut c_void,
                                        (moe.gate_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                        run * moe.exp_gu_bytes, st,
                                    );
                                    v100_sm70_memcpy_h2d(
                                        (lc.d_up as *mut u8).add(sl0 * moe.exp_gu_bytes) as *mut c_void,
                                        (moe.up_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                        run * moe.exp_gu_bytes, st,
                                    );
                                    v100_sm70_memcpy_h2d(
                                        (lc.d_down as *mut u8).add(sl0 * moe.exp_dn_bytes) as *mut c_void,
                                        (moe.down_qw as *const u8).add(le0 * moe.exp_dn_bytes) as *const c_void,
                                        run * moe.exp_dn_bytes, st,
                                    );
                                    if moe.is_w4a8_g128 {
                                        v100_sm70_memcpy_h2d(
                                            (lc.d_gate_sc as *mut u8).add(sl0 * moe.exp_gu_sc_bytes) as *mut c_void,
                                            (moe.gate_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                            run * moe.exp_gu_sc_bytes, st,
                                        );
                                        v100_sm70_memcpy_h2d(
                                            (lc.d_up_sc as *mut u8).add(sl0 * moe.exp_gu_sc_bytes) as *mut c_void,
                                            (moe.up_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                            run * moe.exp_gu_sc_bytes, st,
                                        );
                                        v100_sm70_memcpy_h2d(
                                            (lc.d_down_sc as *mut u8).add(sl0 * moe.exp_dn_sc_bytes) as *mut c_void,
                                            (moe.down_sc as *const u8).add(le0 * moe.exp_dn_sc_bytes) as *const c_void,
                                            run * moe.exp_dn_sc_bytes, st,
                                        );
                                    }
                                    ci_c += run;
                                }
                                if plan.stage_misses.is_empty() {
                                    // Fast single-pass resident execution directly from per-layer LRU VRAM cache
                                    let h_remap_ptr = stg.h_ids_remap;
                                    let remap_slice = std::slice::from_raw_parts_mut(h_remap_ptr, n_ids);
                                    for j in 0..n_ids {
                                        let eid = ids_slice[j];
                                        if eid >= 0 {
                                            let eu = eid as usize;
                                            if eu >= e_start && eu < e_start + experts_per_rank {
                                                remap_slice[j] = plan.cache_le_to_slot[eu - e_start];
                                            } else {
                                                remap_slice[j] = -1;
                                            }
                                        } else {
                                            remap_slice[j] = -1;
                                        }
                                    }
                                    v100_sm70_memcpy_h2d(stg.d_topk_ids as *mut c_void, h_remap_ptr as *const c_void, n_ids * 4, st);
                                    let e_loc = plan.cache_e_local as i32;
                                    if moe.lvq_profile > 0 {
                                        v100_sm70_lucy_vq_moe_ep4_f16(
                                            sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                                        );
                                    } else if moe.gate_sc.is_null() {
                                        v100_sm70_fitq_t5_moe_ep4_f16(
                                            sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                        );
                                    } else {
                                        v100_sm70_w4a8_g128_moe_ep4_f16(
                                            sub_x, lc.d_gate, lc.d_gate_sc, lc.d_up, lc.d_up_sc, lc.d_down, lc.d_down_sc,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                        );
                                    }
                                } else {
                                    // Split Pass 0 (cache hits in VRAM) + Pass 1..K (overflow misses via staging)
                                    let mut pass_idx = 0usize;
                                    let mut wrote_y = false;
                                    if plan.cache_pass_count > 0 {
                                        let h_remap_ptr = stg.h_ids_remap.add((pass_idx & 3) * stg.remap_stride);
                                        let remap_slice = std::slice::from_raw_parts_mut(h_remap_ptr, n_ids);
                                        for j in 0..n_ids {
                                            let eid = ids_slice[j];
                                            if eid >= 0 {
                                                let eu = eid as usize;
                                                if eu >= e_start && eu < e_start + experts_per_rank {
                                                    remap_slice[j] = plan.cache_le_to_slot[eu - e_start];
                                                } else {
                                                    remap_slice[j] = -1;
                                                }
                                            } else {
                                                remap_slice[j] = -1;
                                            }
                                        }
                                        v100_sm70_memcpy_h2d(stg.d_topk_ids as *mut c_void, h_remap_ptr as *const c_void, n_ids * 4, st);
                                        let e_loc = plan.cache_e_local as i32;
                                        if moe.lvq_profile > 0 {
                                            v100_sm70_lucy_vq_moe_ep4_f32acc(
                                                sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, 1,
                                                sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                                            );
                                        } else if moe.gate_sc.is_null() {
                                            v100_sm70_fitq_t5_moe_ep4_f32acc(
                                                sub_x, lc.d_gate as *const u8, lc.d_up as *const u8, lc.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, 1,
                                                sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                            );
                                        } else {
                                            v100_sm70_w4a8_g128_moe_ep4_f32acc(
                                                sub_x, lc.d_gate, lc.d_gate_sc, lc.d_up, lc.d_up_sc, lc.d_down, lc.d_down_sc,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, 1,
                                                sub as i32, TOP_K as i32, 0, e_loc, H as i32, MOE_INTER as i32, st,
                                            );
                                        }
                                        wrote_y = true;
                                        pass_idx += 1;
                                    }
                                    let mut miss_list = plan.stage_misses;
                                    miss_list.sort_unstable();
                                    let m_cnt = miss_list.len();
                                    let mut p_start = 0usize;
                                    while p_start < m_cnt {
                                        let pass_u = (m_cnt - p_start).min(STAGE_MAX_E);
                                        let mut le_to_slot = [-1i32; NUM_EXPERTS];
                                        for i in 0..pass_u {
                                            le_to_slot[miss_list[p_start + i]] = i as i32;
                                        }
                                        let h_remap_ptr = stg.h_ids_remap.add((pass_idx & 3) * stg.remap_stride);
                                        let remap_slice = std::slice::from_raw_parts_mut(h_remap_ptr, n_ids);
                                        for j in 0..n_ids {
                                            let eid = ids_slice[j];
                                            if eid >= 0 {
                                                let eu = eid as usize;
                                                if eu >= e_start && eu < e_start + experts_per_rank {
                                                    remap_slice[j] = le_to_slot[eu - e_start];
                                                } else {
                                                    remap_slice[j] = -1;
                                                }
                                            } else {
                                                remap_slice[j] = -1;
                                            }
                                        }
                                        v100_sm70_memcpy_h2d(stg.d_topk_ids as *mut c_void, h_remap_ptr as *const c_void, n_ids * 4, st);
                                        let mut si = 0usize;
                                        while si < pass_u {
                                            let le0 = miss_list[p_start + si];
                                            let mut run = 1usize;
                                            while si + run < pass_u && miss_list[p_start + si + run] == le0 + run {
                                                run += 1;
                                            }
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_gate as *mut u8).add(si * moe.exp_gu_bytes) as *mut c_void,
                                                (moe.gate_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                                run * moe.exp_gu_bytes, st,
                                            );
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_up as *mut u8).add(si * moe.exp_gu_bytes) as *mut c_void,
                                                (moe.up_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                                run * moe.exp_gu_bytes, st,
                                            );
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_down as *mut u8).add(si * moe.exp_dn_bytes) as *mut c_void,
                                                (moe.down_qw as *const u8).add(le0 * moe.exp_dn_bytes) as *const c_void,
                                                run * moe.exp_dn_bytes, st,
                                            );
                                            if moe.is_w4a8_g128 {
                                                v100_sm70_memcpy_h2d(
                                                    (stg.d_gate_sc as *mut u8).add(si * moe.exp_gu_sc_bytes) as *mut c_void,
                                                    (moe.gate_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                                    run * moe.exp_gu_sc_bytes, st,
                                                );
                                                v100_sm70_memcpy_h2d(
                                                    (stg.d_up_sc as *mut u8).add(si * moe.exp_gu_sc_bytes) as *mut c_void,
                                                    (moe.up_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                                    run * moe.exp_gu_sc_bytes, st,
                                                );
                                                v100_sm70_memcpy_h2d(
                                                    (stg.d_down_sc as *mut u8).add(si * moe.exp_dn_sc_bytes) as *mut c_void,
                                                    (moe.down_sc as *const u8).add(le0 * moe.exp_dn_sc_bytes) as *const c_void,
                                                    run * moe.exp_dn_sc_bytes, st,
                                                );
                                            }
                                            si += run;
                                        }
                                        let zero_y = if wrote_y { 0i32 } else { 1i32 };
                                        if moe.lvq_profile > 0 {
                                            v100_sm70_lucy_vq_moe_ep4_f32acc(
                                                sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                                            );
                                        } else if moe.gate_sc.is_null() {
                                            v100_sm70_fitq_t5_moe_ep4_f32acc(
                                                sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                            );
                                        } else {
                                            v100_sm70_w4a8_g128_moe_ep4_f32acc(
                                                sub_x, stg.d_gate, stg.d_gate_sc, stg.d_up, stg.d_up_sc, stg.d_down, stg.d_down_sc,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                            );
                                        }
                                        wrote_y = true;
                                        p_start += pass_u;
                                        pass_idx += 1;
                                        if (pass_idx & 3) == 0 && p_start < m_cnt {
                                            v100_sm70_stream_sync(st);
                                        }
                                    }
                                    v100_sm70_f32_to_f16(stg.d_y_f32, sub_out, (sub * H) as i32, st);
                                }
                            } else {
                                let multi_pass = u_cnt > STAGE_MAX_E;
                                let mut p_start = 0usize;
                                let mut pass_idx = 0usize;
                                while p_start < u_cnt {
                                    let pass_u = (u_cnt - p_start).min(STAGE_MAX_E);
                                    let mut le_to_slot = [-1i32; NUM_EXPERTS];
                                    for i in 0..pass_u {
                                        le_to_slot[unique_le[p_start + i]] = i as i32;
                                    }
                                    let h_remap_ptr = stg.h_ids_remap.add((pass_idx & 3) * stg.remap_stride);
                                    let remap_slice = std::slice::from_raw_parts_mut(h_remap_ptr, n_ids);
                                    for j in 0..n_ids {
                                        let eid = ids_slice[j];
                                        if eid >= 0 {
                                            let eu = eid as usize;
                                            if eu >= e_start && eu < e_start + experts_per_rank {
                                                remap_slice[j] = le_to_slot[eu - e_start];
                                            } else {
                                                remap_slice[j] = -1;
                                            }
                                        } else {
                                            remap_slice[j] = -1;
                                        }
                                    }
                                    v100_sm70_memcpy_h2d(stg.d_topk_ids as *mut c_void, h_remap_ptr as *const c_void, n_ids * 4, st);
                                    let mut si = 0usize;
                                    while si < pass_u {
                                        let le0 = unique_le[p_start + si];
                                        let mut run = 1usize;
                                        while si + run < pass_u && unique_le[p_start + si + run] == le0 + run {
                                            run += 1;
                                        }
                                        v100_sm70_memcpy_h2d(
                                            (stg.d_gate as *mut u8).add(si * moe.exp_gu_bytes) as *mut c_void,
                                            (moe.gate_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                            run * moe.exp_gu_bytes, st,
                                        );
                                        v100_sm70_memcpy_h2d(
                                            (stg.d_up as *mut u8).add(si * moe.exp_gu_bytes) as *mut c_void,
                                            (moe.up_qw as *const u8).add(le0 * moe.exp_gu_bytes) as *const c_void,
                                            run * moe.exp_gu_bytes, st,
                                        );
                                        v100_sm70_memcpy_h2d(
                                            (stg.d_down as *mut u8).add(si * moe.exp_dn_bytes) as *mut c_void,
                                            (moe.down_qw as *const u8).add(le0 * moe.exp_dn_bytes) as *const c_void,
                                            run * moe.exp_dn_bytes, st,
                                        );
                                        if moe.is_w4a8_g128 {
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_gate_sc as *mut u8).add(si * moe.exp_gu_sc_bytes) as *mut c_void,
                                                (moe.gate_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                                run * moe.exp_gu_sc_bytes, st,
                                            );
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_up_sc as *mut u8).add(si * moe.exp_gu_sc_bytes) as *mut c_void,
                                                (moe.up_sc as *const u8).add(le0 * moe.exp_gu_sc_bytes) as *const c_void,
                                                run * moe.exp_gu_sc_bytes, st,
                                            );
                                            v100_sm70_memcpy_h2d(
                                                (stg.d_down_sc as *mut u8).add(si * moe.exp_dn_sc_bytes) as *mut c_void,
                                                (moe.down_sc as *const u8).add(le0 * moe.exp_dn_sc_bytes) as *const c_void,
                                                run * moe.exp_dn_sc_bytes, st,
                                            );
                                        }
                                        si += run;
                                    }
                                    if multi_pass {
                                        let zero_y = if p_start == 0 { 1i32 } else { 0i32 };
                                        if moe.lvq_profile > 0 {
                                            v100_sm70_lucy_vq_moe_ep4_f32acc(
                                                sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                                            );
                                        } else if moe.gate_sc.is_null() {
                                            v100_sm70_fitq_t5_moe_ep4_f32acc(
                                                sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                            );
                                        } else {
                                            v100_sm70_w4a8_g128_moe_ep4_f32acc(
                                                sub_x, stg.d_gate, stg.d_gate_sc, stg.d_up, stg.d_up_sc, stg.d_down, stg.d_down_sc,
                                                stg.d_topk_ids, sub_w, stg.d_y_f32, zero_y,
                                                sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                            );
                                        }
                                    } else if moe.lvq_profile > 0 {
                                        v100_sm70_lucy_vq_moe_ep4_f16(
                                            sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                                        );
                                    } else if moe.gate_sc.is_null() {
                                        v100_sm70_fitq_t5_moe_ep4_f16(
                                            sub_x, stg.d_gate as *const u8, stg.d_up as *const u8, stg.d_down as *const u8,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                        );
                                    } else {
                                        v100_sm70_w4a8_g128_moe_ep4_f16(
                                            sub_x, stg.d_gate, stg.d_gate_sc, stg.d_up, stg.d_up_sc, stg.d_down, stg.d_down_sc,
                                            stg.d_topk_ids, sub_w, sub_out,
                                            sub as i32, TOP_K as i32, 0, pass_u as i32, H as i32, MOE_INTER as i32, st,
                                        );
                                    }
                                    p_start += pass_u;
                                    pass_idx += 1;
                                    if multi_pass && (pass_idx & 3) == 0 && p_start < u_cnt {
                                        v100_sm70_stream_sync(st);
                                    }
                                }
                                if multi_pass {
                                    v100_sm70_f32_to_f16(stg.d_y_f32, sub_out, (sub * H) as i32, st);
                                }
                            }
                            off += sub;
                        }
                    } else if moe.lvq_profile > 0 {
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(2048);
                            v100_sm70_lucy_vq_moe_ep4_f16(
                                (d_mixed as *const u8).add(off * H * 2) as *const c_void,
                                moe.gate_qw as *const u8, moe.up_qw as *const u8, moe.down_qw as *const u8,
                                d_topk_ids.add(off * TOP_K),
                                d_topk_w.add(off * TOP_K),
                                (out_buf as *mut u8).add(off * H * 2) as *mut c_void,
                                sub as i32, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, moe.lvq_profile, st,
                            );
                            off += sub;
                        }
                    } else if moe.gate_sc.is_null() {
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(2048);
                            v100_sm70_fitq_t5_moe_ep4_f16(
                                (d_mixed as *const u8).add(off * H * 2) as *const c_void,
                                moe.gate_qw as *const u8, moe.up_qw as *const u8, moe.down_qw as *const u8,
                                d_topk_ids.add(off * TOP_K),
                                d_topk_w.add(off * TOP_K),
                                (out_buf as *mut u8).add(off * H * 2) as *mut c_void,
                                sub as i32, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st,
                            );
                            off += sub;
                        }
                    } else if moe.is_w4a8_g128 {
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(512);
                            v100_sm70_w4a8_g128_moe_ep4_f16(
                                (d_mixed as *const u8).add(off * H * 2) as *const c_void,
                                moe.gate_qw, moe.gate_sc,
                                moe.up_qw, moe.up_sc,
                                moe.down_qw, moe.down_sc,
                                d_topk_ids.add(off * TOP_K),
                                d_topk_w.add(off * TOP_K),
                                (out_buf as *mut u8).add(off * H * 2) as *mut c_void,
                                sub as i32, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st,
                            );
                            off += sub;
                        }
                    } else if moe.gate_qz.is_null() {
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(512);
                            v100_sm70_w4a8_g128_moe_ep4_f16(
                                (d_mixed as *const u8).add(off * H * 2) as *const c_void,
                                moe.gate_qw, moe.gate_sc, moe.up_qw, moe.up_sc, moe.down_qw, moe.down_sc,
                                d_topk_ids.add(off * TOP_K), d_topk_w.add(off * TOP_K),
                                (out_buf as *mut u8).add(off * H * 2) as *mut c_void,
                                sub as i32, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st,
                            );
                            off += sub;
                        }
                    } else if !use_legacy_moe && ((m >= 2 && m <= 512) || force_dp4a_m1) {
                        v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(
                            d_mixed,
                            moe.gate_qw, moe.gate_qz, moe.gate_sc,
                            moe.up_qw, moe.up_qz, moe.up_sc,
                            moe.down_qw, moe.down_qz, moe.down_sc,
                            d_topk_ids, d_topk_w, out_buf,
                            mi, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else if m <= 512 {
                        v100_sm70_qwen4_moe_ep4_decode_f16(
                            d_mixed,
                            moe.gate_qw, moe.gate_qz, moe.gate_sc,
                            moe.up_qw, moe.up_qz, moe.up_sc,
                            moe.down_qw, moe.down_qz, moe.down_sc,
                            d_topk_ids, d_topk_w, d_moe_mid, out_buf,
                            mi, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else {
                        let mut h_ids = vec![0i32; m * TOP_K];
                        let mut h_w = vec![0f32; m * TOP_K];
                        v100_sm70_memcpy_d2h(h_ids.as_mut_ptr() as *mut c_void, d_topk_ids as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_memcpy_d2h(h_w.as_mut_ptr() as *mut c_void, d_topk_w as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_stream_sync(st);
                        let mut buckets: Vec<(Vec<i32>, Vec<f32>)> = (0..experts_per_rank).map(|_| (Vec::new(), Vec::new())).collect();
                        for tok_i in 0..m {
                            for tk in 0..TOP_K {
                                let eid = h_ids[tok_i * TOP_K + tk] as usize;
                                if eid >= e_start && eid < e_start + experts_per_rank {
                                    let le = eid - e_start;
                                    buckets[le].0.push(tok_i as i32);
                                    buckets[le].1.push(h_w[tok_i * TOP_K + tk]);
                                }
                            }
                        }
                        let mut flat_idx = Vec::with_capacity(m * TOP_K / 3);
                        let mut flat_w = Vec::with_capacity(m * TOP_K / 3);
                        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(experts_per_rank);
                        for (le, (tids, tws)) in buckets.iter().enumerate() {
                            if !tids.is_empty() {
                                let off = flat_idx.len();
                                flat_idx.extend_from_slice(tids);
                                flat_w.extend_from_slice(tws);
                                ranges.push((le, off, tids.len()));
                            }
                        }
                        v100_sm70_memset_zero(d_y_f32 as *mut c_void, m * H * 4, st);
                        if !flat_idx.is_empty() {
                            v100_sm70_memcpy_h2d(d_gath_idx as *mut c_void, flat_idx.as_ptr() as *const c_void, flat_idx.len() * 4, st);
                            v100_sm70_memcpy_h2d(d_gath_w as *mut c_void, flat_w.as_ptr() as *const c_void, flat_w.len() * 4, st);
                        }
                        let qw_gu_st = H * (MOE_INTER / 8);
                        let qz_gu_st = (H / 32) * (MOE_INTER / 8);
                        let sc_gu_st = (H / 32) * MOE_INTER;
                        let qw_dn_st = MOE_INTER * (H / 8);
                        let qz_dn_st = (MOE_INTER / 32) * (H / 8);
                        let sc_dn_st = (MOE_INTER / 32) * H;
                        for &(le, off, cnt) in &ranges {
                            let me = cnt as i32;
                            let p_idx = d_gath_idx.add(off);
                            let p_w = d_gath_w.add(off);
                            v100_sm70_gather_rows_vec_f16(d_mixed, p_idx, d_x_gath, me, H as i32, st);
                            v100_sm70_awq_g32_dequant_fast_nk_f16(moe.gate_qw.add(le * qw_gu_st), moe.gate_qz.add(le * qz_gu_st), (moe.gate_sc as *const u16).add(le * sc_gu_st) as *const c_void, d_w_deq, H as i32, MOE_INTER as i32, st);
                            v100_sm70_f16_linear_f16(d_x_gath, d_w_deq, d_e_g, me, MOE_INTER as i32, H as i32, st);
                            v100_sm70_awq_g32_dequant_fast_nk_f16(moe.up_qw.add(le * qw_gu_st), moe.up_qz.add(le * qz_gu_st), (moe.up_sc as *const u16).add(le * sc_gu_st) as *const c_void, d_w_deq, H as i32, MOE_INTER as i32, st);
                            v100_sm70_f16_linear_f16(d_x_gath, d_w_deq, d_e_u, me, MOE_INTER as i32, H as i32, st);
                            v100_sm70_swiglu_f16(d_e_g, d_e_u, d_e_g, me * MOE_INTER as i32, st);
                            v100_sm70_awq_g32_dequant_fast_nk_f16(moe.down_qw.add(le * qw_dn_st), moe.down_qz.add(le * qz_dn_st), (moe.down_sc as *const u16).add(le * sc_dn_st) as *const c_void, d_w_deq, MOE_INTER as i32, H as i32, st);
                            v100_sm70_f16_linear_f16(d_e_g, d_w_deq, d_e_o, me, H as i32, MOE_INTER as i32, st);
                            v100_sm70_scatter_add_weighted_f32(d_e_o, p_idx, p_w, d_y_f32, me, H as i32, st);
                        }
                        v100_sm70_f32_to_f16(d_y_f32, out_buf, mi * H as i32, st);
                    }
                    if sh_precomputed {
                        v100_sm70_qwen4_shared_gate_add_f16(out_buf, d_sh_o, d_sh_gs, mi, H as i32, st);
                    } else if m <= 64
                        && v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc, moe.sh_up.i8p, moe.sh_up.sc, moe.sh_gate_scalar, d_sh_g, d_sh_gs, mi, shared_inter_rank as i32, H as i32, st) == 0
                    {
                        v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, moe.sh_down.i8p, moe.sh_down.sc, d_sh_gs, out_buf, mi, H as i32, shared_inter_rank as i32, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc, d_sh_g, mi, shared_inter_rank as i32, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_up.i8p, moe.sh_up.sc, d_sh_u, mi, shared_inter_rank as i32, H as i32, st);
                        v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, mi * shared_inter_rank as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_sh_g, moe.sh_down.i8p, moe.sh_down.sc, d_sh_o, mi, H as i32, shared_inter_rank as i32, st);
                        v100_sm70_qwen4_shared_gate_add_f16(out_buf, d_sh_o, d_sh_gs, mi, H as i32, st);
                    }
                };
                let mut run_mtp_kv_batch_srv = |mtp: &SrvMtpWeights, tok_ids: &[i64], d_in_h: *const c_void, mpos: usize, allow_graph: bool| {
                    let b = tok_ids.len();
                    if b == 0 || mpos + b > mtp.max_kv { return; }
                    let bi = b as i32;
                    let mut h_e = Vec::with_capacity(b * H);
                    for &tid in tok_ids {
                        let idx = (tid as usize).min(VOCAB - 1);
                        h_e.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                    }
                    unsafe { v100_sm70_memcpy_h2d(d_x_in, h_e.as_ptr() as *const c_void, b * H * 2, st); }
                    let mpos_i = mpos as i32;
                    let use_g = allow_graph && use_serve_graph && b <= 8;
                    let mut ran_g = false;
                    if use_g {
                        unsafe { v100_sm70_memcpy_h2d(d_mtp_pos as *mut c_void, &mpos_i as *const i32 as *const c_void, 4, st); }
                        if mtp_kv_warmed.contains(&b) {
                            if !mtp_kv_graphs.contains_key(&b) {
                                let mut exec: *mut c_void = std::ptr::null_mut();
                                let cap_ok = unsafe {
                                    if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_x_in, mtp.norm_emb, d_mixed, bi, 1, H as i32, RMS_EPS, st);
                                        v100_sm70_w8a16_linear_f16(d_mixed, mtp.fc_emb.i8p, mtp.fc_emb.sc, d_ple_emb, bi, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(verify_scratch.as_ref().unwrap().d_verify_hyper, mtp.norm_hid, d_hnorm, bi, HC as i32, H as i32, RMS_EPS, st);
                                        let mut ci_h = 0usize;
                                        while ci_h < b {
                                            let sub = (b - ci_h).min(2);
                                            v100_sm70_w8a16_linear_f16((d_hnorm as *const u8).add(ci_h * HC_H * 2) as *const c_void, mtp.fc_hid.i8p, mtp.fc_hid.sc, (d_hc_ml as *mut u8).add(ci_h * HC_H * 2) as *mut c_void, (sub * HC) as i32, H as i32, H as i32, st);
                                            ci_h += sub;
                                        }
                                        v100_sm70_qwen4_mtp_add_embed_batch_f16(d_hc_ml, d_ple_emb, d_hyper, bi, H as i32, st);
                                        run_hc_mix(&mtp.attn_hc, bi, false);
                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, bi, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm, d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, bi, d_mtp_pos, gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st);
                                        v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                    } else { false }
                                };
                                mtp_kv_graphs.insert(b, if cap_ok { Some(exec) } else { None });
                            }
                            if let Some(Some(exec)) = mtp_kv_graphs.get(&b).copied() {
                                unsafe { v100_sm70_q4_graph_launch(exec, st); }
                                ran_g = true;
                            }
                        }
                    }
                    if !ran_g {
                        unsafe {
                            v100_sm70_qwen4_hc_group_rmsnorm_f16(d_x_in, mtp.norm_emb, d_mixed, bi, 1, H as i32, RMS_EPS, st);
                            v100_sm70_w8a16_linear_f16(d_mixed, mtp.fc_emb.i8p, mtp.fc_emb.sc, d_ple_emb, bi, H as i32, H as i32, st);
                            v100_sm70_qwen4_hc_group_rmsnorm_f16(d_in_h, mtp.norm_hid, d_hnorm, bi, HC as i32, H as i32, RMS_EPS, st);
                            v100_sm70_w8a16_linear_f16(d_hnorm, mtp.fc_hid.i8p, mtp.fc_hid.sc, d_hc_ml, bi * HC as i32, H as i32, H as i32, st);
                            v100_sm70_qwen4_mtp_add_embed_batch_f16(d_hc_ml, d_ple_emb, d_hyper, bi, H as i32, st);
                            run_hc_mix(&mtp.attn_hc, bi, false);
                            if b <= 8 {
                                v100_sm70_w8a16_dual_linear_f16(d_mixed, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, bi, H as i32, st);
                            } else {
                                v100_sm70_w8a16_linear_f16(d_mixed, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, bi, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                                v100_sm70_w8a16_linear_f16(d_mixed, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, bi, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                            }
                            v100_sm70_qwen35_gqa_prep_kv_prefill_f16(d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm, d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, bi, mpos_i, gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st);
                        }
                        if use_g { mtp_kv_warmed.insert(b); }
                    }
                };

                struct ActiveSlot {
                    tx: mpsc::Sender<TokEvent>,
                    ple_prev2: [i64; 2],
                    pos: usize,
                    cur_tok: i64,
                    prompt_tokens: usize,
                    generated: Vec<i32>,
                    max_new: usize,
                    in_thinking: bool,
                    answer_tokens: usize,
                    think_tokens: usize,
                    think_budget: Option<ThinkBudget>,
                    stop_strs: Vec<String>,
                    emitted_bytes: usize,
                    emitted_tok_idx: usize,
                    sampling: SamplingParams,
                    rng_state: u64,
                    has_last_hyper: bool,
                    suffix_hist: Vec<i64>,
                    bmtp_acc_num: f32,
                    bmtp_acc_den: f32,
                    spec_stats: SpecStats,
                    json_guide: Option<JsonGuideState>,
                }
                let init_rng_state = |seed: u64, salt: u64| -> u64 {
                    let x = if seed != 0 { seed } else { 0x9E37_79B9_7F4A_7C15u64 ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9) };
                    if x == 0 { 1 } else { x }
                };
                const THINK_START_ID: i32 = 248068;
                const THINK_END_ID: i32 = 248069;
                let think_markers = ThinkMarkers::from_tokenizer(&tok);
                let think_excl_max_new: bool = std::env::var("LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false")).unwrap_or(true);
                let max_think_safety: usize = std::env::var("LUCY_MAX_THINK_SAFETY")
                    .ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
                let observe_tok = |in_th: &mut bool, ans: &mut usize, think_toks: &mut usize, nt: i32| {
                    if *in_th {
                        if nt == THINK_END_ID {
                            *in_th = false;
                        } else if nt != THINK_START_ID {
                            *think_toks += 1;
                        }
                    } else if nt == THINK_START_ID {
                        *in_th = true;
                    } else {
                        *ans += 1;
                    }
                };
                let eff_think_safety = |tb: Option<&ThinkBudget>| -> usize {
                    tb.map_or(max_think_safety, |b| max_think_safety.max(b.budget().saturating_add(16)))
                };
                let hit_max_new = |in_th: bool, ans: usize, gl: usize, mn: usize, tb: Option<&ThinkBudget>| -> bool {
                    if think_excl_max_new && in_th { gl >= eff_think_safety(tb) } else if think_excl_max_new { ans >= mn } else { gl >= mn }
                };
                let rem_budget = |in_th: bool, ans: usize, gl: usize, mn: usize, tb: Option<&ThinkBudget>| -> usize {
                    let base = if think_excl_max_new && in_th { eff_think_safety(tb).saturating_sub(gl) } else if think_excl_max_new { mn.saturating_sub(ans) } else { mn.saturating_sub(gl) };
                    clamp_room(base, tb.and_then(|b| b.room()))
                };
                struct PendingPrefill {
                    slot: usize,
                    req: ServeReq,
                    ple_prev2: [i64; 2],
                    offset: usize,
                    restore_cache_id: Option<u64>,
                    full_hit_first_tok: Option<i32>,
                    save_points: Vec<usize>,
                    save_cursor: usize,
                    last_save_id: Option<u64>,
                }
                let kv_snap_scratch: std::cell::Cell<(*mut c_void, usize)> = std::cell::Cell::new((std::ptr::null_mut(), 0));
                let ensure_kv_snap_scratch = |need_bytes: usize| -> *mut c_void {
                    let (ptr, cap) = kv_snap_scratch.get();
                    if !ptr.is_null() && cap >= need_bytes {
                        return ptr;
                    }
                    unsafe {
                        if !ptr.is_null() {
                            let _ = v100_sm70_free(ptr);
                        }
                        let mut np: *mut c_void = std::ptr::null_mut();
                        let alloc_bytes = need_bytes.max(1 << 20);
                        if v100_sm70_malloc(&mut np, alloc_bytes) == 0 && !np.is_null() {
                            kv_snap_scratch.set((np, alloc_bytes));
                            return np;
                        }
                    }
                    kv_snap_scratch.set((std::ptr::null_mut(), 0));
                    std::ptr::null_mut()
                };
                let restore_slot_from_snapshot = |slot: usize, snap: &RankSnapshot, pt: &[i32]| unsafe {
                    let ple_slot = (d_ple_conv_st as *mut u8).add(slot * PLE_CONV_BYTES_PER_RANK) as *mut c_void;
                    v100_sm70_memcpy_h2d(ple_slot, snap.ple_conv_st.as_ptr() as *const c_void, PLE_CONV_BYTES_PER_RANK, st);
                    for gi in 0..GDN_NUM_LAYERS {
                        let cs_slot = (gdn_conv_st[gi] as *mut u8).add(slot * gdn_conv_bytes_per_layer) as *mut c_void;
                        let rs_slot = (gdn_rec_st[gi] as *mut u8).add(slot * gdn_rec_bytes_per_layer) as *mut c_void;
                        v100_sm70_memcpy_h2d(
                            cs_slot,
                            snap.gdn_conv_st[gi * gdn_conv_bytes_per_layer..].as_ptr() as *const c_void,
                            gdn_conv_bytes_per_layer,
                            st,
                        );
                        v100_sm70_memcpy_h2d(
                            rs_slot,
                            snap.gdn_rec_st[gi * gdn_rec_bytes_per_layer..].as_ptr() as *const c_void,
                            gdn_rec_bytes_per_layer,
                            st,
                        );
                    }
                    let plen = snap.prefix_len;
                    if plen > 0 {
                        let kv_layer = plen * gqa_kv_bytes_per_tok;
                        let sc_layer = plen * gqa_scale_bytes_per_tok;
                        let kv_al = (kv_layer + 255) & !255;
                        let sc_al = (sc_layer + 255) & !255;
                        let buf = if (gqa_kv_bytes_per_tok & 15) == 0 && (gqa_scale_bytes_per_tok & 1) == 0 {
                            ensure_kv_snap_scratch(kv_al * 2 + sc_al * 2)
                        } else {
                            std::ptr::null_mut()
                        };
                        if !buf.is_null() {
                            let d_kf = buf;
                            let d_vf = (buf as *mut u8).add(kv_al) as *mut c_void;
                            let d_ksf = (buf as *mut u8).add(kv_al * 2) as *mut c_void;
                            let d_vsf = (buf as *mut u8).add(kv_al * 2 + sc_al) as *mut c_void;
                            for qi in 0..GQA_NUM_LAYERS {
                                v100_sm70_memcpy_h2d(d_kf, snap.gqa_k_cache[qi * kv_layer..].as_ptr() as *const c_void, kv_layer, st);
                                v100_sm70_memcpy_h2d(d_vf, snap.gqa_v_cache[qi * kv_layer..].as_ptr() as *const c_void, kv_layer, st);
                                v100_sm70_memcpy_h2d(d_ksf, snap.gqa_k_scale[qi * sc_layer..].as_ptr() as *const c_void, sc_layer, st);
                                v100_sm70_memcpy_h2d(d_vsf, snap.gqa_v_scale[qi * sc_layer..].as_ptr() as *const c_void, sc_layer, st);
                                v100_sm70_paged_kv_scatter_q8(
                                    d_kf, d_vf, d_ksf, d_vsf,
                                    d_page_table as *const i32, slot as i32, max_pages_per_slot as i32,
                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                    plen as i32, gqa_kv_bytes_per_tok as i32, gqa_scale_bytes_per_tok as i32, st,
                                );
                            }
                        } else {
                            let n_pages = (plen + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
                            let pt_base = slot * max_pages_per_slot;
                            for qi in 0..GQA_NUM_LAYERS {
                                for pi in 0..n_pages {
                                    let phys = pt[pt_base + pi] as usize;
                                    let tok_start = pi * KV_PAGE_SIZE;
                                    let tok_cnt = (plen - tok_start).min(KV_PAGE_SIZE);
                                    let kv_bytes = tok_cnt * gqa_kv_bytes_per_tok;
                                    let sc_bytes = tok_cnt * gqa_scale_bytes_per_tok;
                                    let gpu_kv_off = phys * KV_PAGE_SIZE * gqa_kv_bytes_per_tok;
                                    let gpu_sc_off = phys * KV_PAGE_SIZE * gqa_scale_bytes_per_tok;
                                    let host_kv_off = qi * kv_layer + tok_start * gqa_kv_bytes_per_tok;
                                    let host_sc_off = qi * sc_layer + tok_start * gqa_scale_bytes_per_tok;
                                    v100_sm70_memcpy_h2d((gqa_k_cache[qi] as *mut u8).add(gpu_kv_off) as *mut c_void, snap.gqa_k_cache[host_kv_off..].as_ptr() as *const c_void, kv_bytes, st);
                                    v100_sm70_memcpy_h2d((gqa_v_cache[qi] as *mut u8).add(gpu_kv_off) as *mut c_void, snap.gqa_v_cache[host_kv_off..].as_ptr() as *const c_void, kv_bytes, st);
                                    v100_sm70_memcpy_h2d((gqa_k_scale[qi] as *mut u8).add(gpu_sc_off) as *mut c_void, snap.gqa_k_scale[host_sc_off..].as_ptr() as *const c_void, sc_bytes, st);
                                    v100_sm70_memcpy_h2d((gqa_v_scale[qi] as *mut u8).add(gpu_sc_off) as *mut c_void, snap.gqa_v_scale[host_sc_off..].as_ptr() as *const c_void, sc_bytes, st);
                                }
                            }
                        }
                    }
                };
                let capture_slot_to_snapshot = |slot: usize, prefix_len: usize, pt: &[i32]| -> RankSnapshot {
                    let mut snap = RankSnapshot::allocate_sized(prefix_len, PLE_CONV_BYTES_PER_RANK, GDN_NUM_LAYERS * gdn_conv_bytes_per_layer, GDN_NUM_LAYERS * gdn_rec_bytes_per_layer, GQA_NUM_LAYERS * prefix_len * gqa_kv_bytes_per_tok, GQA_NUM_LAYERS * prefix_len * gqa_scale_bytes_per_tok);
                    unsafe {
                        let ple_slot = (d_ple_conv_st as *const u8).add(slot * PLE_CONV_BYTES_PER_RANK) as *const c_void;
                        v100_sm70_memcpy_d2h(snap.ple_conv_st.as_mut_ptr() as *mut c_void, ple_slot, PLE_CONV_BYTES_PER_RANK, st);
                        for gi in 0..GDN_NUM_LAYERS {
                            let cs_slot = (gdn_conv_st[gi] as *const u8).add(slot * gdn_conv_bytes_per_layer) as *const c_void;
                            let rs_slot = (gdn_rec_st[gi] as *const u8).add(slot * gdn_rec_bytes_per_layer) as *const c_void;
                            v100_sm70_memcpy_d2h(
                                snap.gdn_conv_st[gi * gdn_conv_bytes_per_layer..].as_mut_ptr() as *mut c_void,
                                cs_slot,
                                gdn_conv_bytes_per_layer,
                                st,
                            );
                            v100_sm70_memcpy_d2h(
                                snap.gdn_rec_st[gi * gdn_rec_bytes_per_layer..].as_mut_ptr() as *mut c_void,
                                rs_slot,
                                gdn_rec_bytes_per_layer,
                                st,
                            );
                        }
                        if prefix_len > 0 {
                            let kv_layer = prefix_len * gqa_kv_bytes_per_tok;
                            let sc_layer = prefix_len * gqa_scale_bytes_per_tok;
                            let kv_al = (kv_layer + 255) & !255;
                            let sc_al = (sc_layer + 255) & !255;
                            let buf = if (gqa_kv_bytes_per_tok & 15) == 0 && (gqa_scale_bytes_per_tok & 1) == 0 {
                                ensure_kv_snap_scratch(kv_al * 2 + sc_al * 2)
                            } else {
                                std::ptr::null_mut()
                            };
                            if !buf.is_null() {
                                let d_kf = buf;
                                let d_vf = (buf as *mut u8).add(kv_al) as *mut c_void;
                                let d_ksf = (buf as *mut u8).add(kv_al * 2) as *mut c_void;
                                let d_vsf = (buf as *mut u8).add(kv_al * 2 + sc_al) as *mut c_void;
                                for qi in 0..GQA_NUM_LAYERS {
                                    v100_sm70_paged_kv_gather_q8(
                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                        d_page_table as *const i32, slot as i32, max_pages_per_slot as i32,
                                        d_kf, d_vf, d_ksf, d_vsf,
                                        prefix_len as i32, gqa_kv_bytes_per_tok as i32, gqa_scale_bytes_per_tok as i32, st,
                                    );
                                    v100_sm70_memcpy_d2h(snap.gqa_k_cache[qi * kv_layer..].as_mut_ptr() as *mut c_void, d_kf, kv_layer, st);
                                    v100_sm70_memcpy_d2h(snap.gqa_v_cache[qi * kv_layer..].as_mut_ptr() as *mut c_void, d_vf, kv_layer, st);
                                    v100_sm70_memcpy_d2h(snap.gqa_k_scale[qi * sc_layer..].as_mut_ptr() as *mut c_void, d_ksf, sc_layer, st);
                                    v100_sm70_memcpy_d2h(snap.gqa_v_scale[qi * sc_layer..].as_mut_ptr() as *mut c_void, d_vsf, sc_layer, st);
                                }
                            } else {
                                let n_pages = (prefix_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
                                let pt_base = slot * max_pages_per_slot;
                                for qi in 0..GQA_NUM_LAYERS {
                                    for pi in 0..n_pages {
                                        let phys = pt[pt_base + pi] as usize;
                                        let tok_start = pi * KV_PAGE_SIZE;
                                        let tok_cnt = (prefix_len - tok_start).min(KV_PAGE_SIZE);
                                        let kv_bytes = tok_cnt * gqa_kv_bytes_per_tok;
                                        let sc_bytes = tok_cnt * gqa_scale_bytes_per_tok;
                                        let gpu_kv_off = phys * KV_PAGE_SIZE * gqa_kv_bytes_per_tok;
                                        let gpu_sc_off = phys * KV_PAGE_SIZE * gqa_scale_bytes_per_tok;
                                        let host_kv_off = qi * kv_layer + tok_start * gqa_kv_bytes_per_tok;
                                        let host_sc_off = qi * sc_layer + tok_start * gqa_scale_bytes_per_tok;
                                        v100_sm70_memcpy_d2h(snap.gqa_k_cache[host_kv_off..].as_mut_ptr() as *mut c_void, (gqa_k_cache[qi] as *const u8).add(gpu_kv_off) as *const c_void, kv_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_v_cache[host_kv_off..].as_mut_ptr() as *mut c_void, (gqa_v_cache[qi] as *const u8).add(gpu_kv_off) as *const c_void, kv_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_k_scale[host_sc_off..].as_mut_ptr() as *mut c_void, (gqa_k_scale[qi] as *const u8).add(gpu_sc_off) as *const c_void, sc_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_v_scale[host_sc_off..].as_mut_ptr() as *mut c_void, (gqa_v_scale[qi] as *const u8).add(gpu_sc_off) as *const c_void, sc_bytes, st);
                                    }
                                }
                            }
                        }
                        v100_sm70_stream_sync(st);
                    }
                    snap
                };
                let mut active_slots: Vec<Option<ActiveSlot>> = (0..max_slots).map(|_| None).collect();
                let mut pending_prefill: Option<PendingPrefill> = None;
                let is_sm60: bool = cc_maj == 6;
                let df_c1_max_k: usize = std::env::var("LUCY_DF_C1_MAX_K")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(if is_sm60 && df_b_model >= 16 { 11 } else { df_k_model })
                    .clamp(1, df_k_model.max(1));
                let mut c1_df_ema_acc: Vec<f32> = vec![6.0f32; max_slots];
                let mut c1_df_steps: Vec<u32> = vec![0u32; max_slots];
                let df_conf_thresh: f32 = std::env::var("LUCY_DF_CONF_THRESH").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(if df_b_model >= 16 { 0.0 } else { 0.50 });
                let df_surv_thresh: f32 = std::env::var("LUCY_DF_SURV_THRESH").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(if is_sm60 && df_b_model >= 16 { 0.30 } else if df_b_model >= 16 { 0.20 } else { 0.0 });
                let df_bucket: bool = std::env::var("LUCY_DF_BUCKET").ok().map(|v| v.trim() != "0").unwrap_or(df_b_model >= 16);
                let mut prefix_index = HostPrefixIndex::new(prefix_cfg, Arc::clone(&prefix_metrics));
                struct DfRingSnap {
                    ctx_start: usize,
                    ctx_end: usize,
                    kc: Vec<u16>,
                    vc: Vec<u16>,
                }
                let df_snap_max: usize = std::env::var("LUCY_DF_SNAP_MAX")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(if use_dflash2 { 2048 } else { 512 })
                    .clamp(1, DF_MAX_CTX);
                if r == 0 {
                    eprintln!("[Lucy 35B TP{}] DF_SNAP_MAX={} | FullSpec(df_b={} k_max={} c1_k={} stoch={} bucket={} surv={:.2} conf={:.2} trunc={} batch_df={} suf_max_k={})", tp_size, df_snap_max, df_b_model, df_k_model, df_c1_max_k, use_dflash2 && !df_has_t1, df_bucket, df_surv_thresh, df_conf_thresh, df_trunc_blk, use_batch_dflash2, srv_suf_max_k);
                }
                let mut rank_snapshots: HashMap<u64, RankSnapshot> = HashMap::new();
                let mut df_snapshots: HashMap<u64, DfRingSnap> = HashMap::new();
                let capture_df_snap = |slot: usize, df: &DfState, c_start: usize, c_end: usize| -> Option<DfRingSnap> {
                    if c_start == usize::MAX || c_end <= c_start { return None; }
                    let lo = c_start.max(c_end.saturating_sub(df_snap_max)).max(c_end.saturating_sub(DF_MAX_CTX));
                    let cnt = c_end - lo;
                    if cnt == 0 { return None; }
                    let mut kc = vec![0u16; 5 * cnt * 256];
                    let mut vc = vec![0u16; 5 * cnt * 256];
                    let r0 = lo % DF_MAX_CTX;
                    let seg1 = (DF_MAX_CTX - r0).min(cnt);
                    let seg2 = cnt - seg1;
                    unsafe {
                        for dl in 0..5 {
                            let slot_base = slot * DF_MAX_CTX * 256 * 2;
                            let dst_off = dl * cnt * 256;
                            v100_sm70_memcpy_d2h(
                                kc[dst_off..].as_mut_ptr() as *mut c_void,
                                (df.kc[dl] as *const u8).add(slot_base + r0 * 256 * 2) as *const c_void,
                                seg1 * 256 * 2, st,
                            );
                            v100_sm70_memcpy_d2h(
                                vc[dst_off..].as_mut_ptr() as *mut c_void,
                                (df.vc[dl] as *const u8).add(slot_base + r0 * 256 * 2) as *const c_void,
                                seg1 * 256 * 2, st,
                            );
                            if seg2 > 0 {
                                v100_sm70_memcpy_d2h(
                                    kc[dst_off + seg1 * 256..].as_mut_ptr() as *mut c_void,
                                    (df.kc[dl] as *const u8).add(slot_base) as *const c_void,
                                    seg2 * 256 * 2, st,
                                );
                                v100_sm70_memcpy_d2h(
                                    vc[dst_off + seg1 * 256..].as_mut_ptr() as *mut c_void,
                                    (df.vc[dl] as *const u8).add(slot_base) as *const c_void,
                                    seg2 * 256 * 2, st,
                                );
                            }
                        }
                    }
                    Some(DfRingSnap { ctx_start: lo, ctx_end: c_end, kc, vc })
                };
                let restore_df_snap = |slot: usize, df: &DfState, ds: &DfRingSnap| {
                    let cnt = ds.ctx_end.saturating_sub(ds.ctx_start);
                    if cnt == 0 { return; }
                    let r0 = ds.ctx_start % DF_MAX_CTX;
                    let seg1 = (DF_MAX_CTX - r0).min(cnt);
                    let seg2 = cnt - seg1;
                    unsafe {
                        for dl in 0..5 {
                            let slot_base = slot * DF_MAX_CTX * 256 * 2;
                            let src_off = dl * cnt * 256;
                            v100_sm70_memcpy_h2d(
                                (df.kc[dl] as *mut u8).add(slot_base + r0 * 256 * 2) as *mut c_void,
                                ds.kc[src_off..].as_ptr() as *const c_void,
                                seg1 * 256 * 2, st,
                            );
                            v100_sm70_memcpy_h2d(
                                (df.vc[dl] as *mut u8).add(slot_base + r0 * 256 * 2) as *mut c_void,
                                ds.vc[src_off..].as_ptr() as *const c_void,
                                seg1 * 256 * 2, st,
                            );
                            if seg2 > 0 {
                                v100_sm70_memcpy_h2d(
                                    (df.kc[dl] as *mut u8).add(slot_base) as *mut c_void,
                                    ds.kc[src_off + seg1 * 256..].as_ptr() as *const c_void,
                                    seg2 * 256 * 2, st,
                                );
                                v100_sm70_memcpy_h2d(
                                    (df.vc[dl] as *mut u8).add(slot_base) as *mut c_void,
                                    ds.vc[src_off + seg1 * 256..].as_ptr() as *const c_void,
                                    seg2 * 256 * 2, st,
                                );
                            }
                        }
                    }
                };
                let prefix_disk_dir = crate::host_prefix_cache::disk_vault_dir_from_env();
                if r == 0 {
                    if let Some(ref d) = prefix_disk_dir {
                        let loaded = prefix_index.load_disk_index(d);
                        if loaded > 0 {
                            println!("[Lucy KV Vault] Restored {} persistent prefix entries from {}", loaded, d.display());
                        }
                    }
                }
                let mut kv_pool = KvPagePool::new(max_slots, max_pages_per_slot, num_kv_pages);
                let mark_pt_dirty = || {
                    for k in 0..tp_size {
                        pt_dirty[k].store(true, Ordering::Release);
                    }
                };
                let mut ar_step: u32 = 1;
                let mut decode_round: usize = 0;

                loop {

                    if r == 0 {
                        let mut cmd = StepCmd::Idle;

                        if pending_prefill.is_none() {

                            let n_act = active_slots.iter().filter(|s| s.is_some()).count();
                            let should_admit = n_act < max_slots && (n_act == 0 || (decode_round % 2 == 0));
                            if should_admit {
                                let maybe_req = {
                                    let mut q = req_queue.lock().unwrap();
                                    let can_pop = match q.front() {
                                        Some(front) => kv_pool.can_admit((front.prompt_ids.len() + 64).min(max_seq)),
                                        None => false,
                                    };
                                    let v = if can_pop { q.pop_front() } else { None };
                                    queued_count.store(q.len(), Ordering::Relaxed);
                                    v
                                };
                                if let Some(req) = maybe_req {
                                    if let Some(free_idx) = active_slots.iter().position(|s| s.is_none()) {
                                        {
                                            let mut pt = shared_page_table.lock().unwrap();
                                            let need_toks = (req.prompt_ids.len() + 1).min(max_seq);
                                            let _ = kv_pool.ensure_pages(free_idx, need_toks, &mut pt);
                                            kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                            mark_pt_dirty();
                                        }
                                        let lookup_slice = if (req.sampling.is_greedy() && req.json_schema_guide.is_none()) || req.prompt_ids.len() <= 1 {
                                            &req.prompt_ids[..]
                                        } else {
                                            &req.prompt_ids[..req.prompt_ids.len() - 1]
                                        };
                                        let hit = prefix_index.lookup_longest(lookup_slice);
                                        let (offset, ple_prev2, restore_cache_id, full_hit_first_tok, save_points) = match hit {
                                            Some(h) if h.is_full_exact && h.first_tok.is_some() => {
                                                (req.prompt_ids.len(), h.ple_prev2, Some(h.id), h.first_tok, Vec::new())
                                            }
                                            Some(h) => {
                                                let pts = prefix_index.plan_save_points(&req.prompt_ids, h.prefix_len, chunk_cap);
                                                (h.prefix_len, h.ple_prev2, Some(h.id), None, pts)
                                            }
                                            None => {
                                                let pts = prefix_index.plan_save_points(&req.prompt_ids, 0, chunk_cap);
                                                (0, [EOS_ID, EOS_ID], None, None, pts)
                                            }
                                        };
                                        pending_prefill = Some(PendingPrefill {
                                            slot: free_idx,
                                            req,
                                            ple_prev2,
                                            offset,
                                            restore_cache_id,
                                            full_hit_first_tok,
                                            save_points,
                                            save_cursor: 0,
                                            last_save_id: None,
                                        });
                                    }
                                }
                            }
                        }
                        if let Some(ref mut pf) = pending_prefill {
                            if pf.full_hit_first_tok.is_some() {
                                let cid = pf.restore_cache_id.take().unwrap();
                                cmd = StepCmd::RestoreFull {
                                    slot: pf.slot,
                                    restore_cache_id: cid,
                                };
                            } else {
                                let total_p = pf.req.prompt_ids.len();
                                let mut end = (pf.offset + chunk_cap).min(total_p);
                                while pf.save_cursor < pf.save_points.len() && pf.save_points[pf.save_cursor] <= pf.offset {
                                    pf.save_cursor += 1;
                                }
                                let mut want_save = false;
                                if pf.save_cursor < pf.save_points.len() && pf.save_points[pf.save_cursor] <= end {
                                    end = pf.save_points[pf.save_cursor];
                                    pf.save_cursor += 1;
                                    want_save = true;
                                }
                                let start_pos = pf.offset;
                                let slice = pf.req.prompt_ids[start_pos..end].to_vec();
                                let ple_flat = ple_host.lookup_sequence(&mut pf.ple_prev2, &slice).unwrap_or_else(|_| vec![0u16; slice.len() * H]);
                                let restore_id = pf.restore_cache_id.take();
                                let (save_cache_id, evict_cache_ids) = if want_save {
                                    match prefix_index.reserve_insert(
                                        pf.req.prompt_ids[..end].to_vec(),
                                        pf.ple_prev2,
                                        None,
                                        restore_id,
                                    ) {
                                        Some((sid, evs)) => (Some(sid), evs),
                                        None => (None, Vec::new()),
                                    }
                                } else {
                                    (None, Vec::new())
                                };
                                if end == total_p {
                                    pf.last_save_id = save_cache_id;
                                }
                                let next_save_pos = if want_save {
                                    end
                                } else if pf.save_cursor < pf.save_points.len() {
                                    pf.save_points[pf.save_cursor]
                                } else {
                                    total_p
                                };
                                cmd = StepCmd::PrefillChunk {
                                    slot: pf.slot,
                                    start_pos,
                                    next_save_pos,
                                    is_first: start_pos == 0,
                                    is_last: end == total_p,
                                    tokens: slice,
                                    ple_flat,
                                    restore_cache_id: restore_id,
                                    save_cache_id,
                                    evict_cache_ids,
                                    use_topk: !pf.req.sampling.is_greedy() || pf.req.json_schema_guide.is_some(),
                                };
                                pf.offset = end;
                            }
                        } else {

                            let mut slots = Vec::new();
                            let mut pos = Vec::new();
                            let mut tokens = Vec::new();
                            let mut ple_prev2_before: Vec<[i64; 2]> = Vec::new();
                            let mut pt_changed = false;
                            let mut oom_slots: Vec<usize> = Vec::new();
                            {
                                let mut pt = shared_page_table.lock().unwrap();
                                for (si, opt) in active_slots.iter_mut().enumerate() {
                                    if let Some(st_s) = opt {
                                        match kv_pool.ensure_pages(si, st_s.pos + 1, &mut pt) {
                                            Ok(added) => {
                                                if added { pt_changed = true; }
                                                slots.push(si as i32);
                                                pos.push(st_s.pos as i32);
                                                tokens.push(st_s.cur_tok);
                                                ple_prev2_before.push(st_s.ple_prev2);
                                            }
                                            Err(()) => {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "length",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                kv_pool.free_slot(si, &mut pt);
                                                pt_changed = true;
                                                oom_slots.push(si);
                                            }
                                        }
                                    }
                                }
                            }
                            for si in oom_slots {
                                active_slots[si] = None;
                            }
                            if pt_changed {
                                kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                                mark_pt_dirty();
                            }
                            if !slots.is_empty() {
                                decode_round = decode_round.wrapping_add(1);
                                let mut dispatched_mtp = false;
                                let df_allow_stoch = use_dflash2 && df_state.as_ref().map(|d| !d.has_t1).unwrap_or(false);
                                let c1_spec_active = (use_dflash2 && df_state.is_some() && (!df_has_t1 || srv_mtp.is_some())) || (srv_mtp.is_some() && mtp_k > 0);
                                if c1_spec_active && slots.len() == 1 {
                                    let si = slots[0] as usize;
                                    let mut single_disp: Option<(usize, i64, Option<Vec<i64>>, usize, SamplingParams, bool)> = None;
                                    if let Some(st_s) = active_slots[si].as_ref() {
                                        let rb_s = rem_budget(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref());
                                        let single_k_cap = if use_dflash2 {
                                            if let Some(ov) = bdf_k_override {
                                                ov.min(mtp_vm_cap.saturating_sub(1))
                                            } else if offload_moe_layers > 0 {
                                                offload_df_ctrl.current_k().min(df_k_model).min(mtp_vm_cap.saturating_sub(1))
                                            } else {
                                                df_k_model.min(mtp_vm_cap.saturating_sub(1))
                                            }
                                        } else { mtp_k_max };
                                        let step_max_k = single_k_cap.min(rb_s.saturating_sub(1)).min(max_seq.saturating_sub(st_s.pos + 2));
                                        let is_guided = st_s.json_guide.is_some();
                                        let guided_spec_ok = !is_guided || (use_dflash2 && df_state.is_some());
                                        if st_s.has_last_hyper && guided_spec_ok && (st_s.sampling.is_greedy() || df_allow_stoch) && step_max_k >= 1 {
                                            let mut suf_drafts: Option<Vec<i64>> = None;
                                            if !is_guided && st_s.sampling.is_greedy() && srv_use_suffix && srv_suf_max_k >= 2 && st_s.suffix_hist.len() >= 6 {
                                                let sh = &st_s.suffix_hist;
                                                let hlen = sh.len();
                                                let max_n = 8usize.min(hlen - 2);
                                                let max_by_seq = max_seq.saturating_sub(st_s.pos + 2);
                                                let max_by_new = rem_budget(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref()).saturating_sub(1);
                                                let suf_cap = srv_suf_max_k.min(max_by_seq).min(max_by_new);
                                                let suf_min_n: usize = if use_dflash2 { 5 } else { 3 };
                                                let suf_min_avail: usize = if use_dflash2 { 6 } else { 2 };
                                                if suf_cap >= suf_min_avail && max_n >= suf_min_n {
                                                    'suf_q35: for n in (suf_min_n..=max_n).rev() {
                                                        let pat = &sh[hlen - n..hlen];
                                                        for spos in (0..hlen - n - 1).rev() {
                                                            if &sh[spos..spos + n] == pat {
                                                                let avail = (hlen - 1) - (spos + n);
                                                                if avail >= suf_min_avail {
                                                                    let take = avail.min(suf_cap);
                                                                    let mut sv = Vec::with_capacity(take);
                                                                    sv.extend_from_slice(&sh[spos + n..spos + n + take]);
                                                                    suf_drafts = Some(sv);
                                                                    break 'suf_q35;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            let need_vm = suf_drafts.as_ref().map(|v| 1 + v.len()).unwrap_or(1 + step_max_k);
                                            let mut pt = shared_page_table.lock().unwrap();
                                            if let Ok(added) = kv_pool.ensure_pages(si, st_s.pos + need_vm, &mut pt) {
                                                if added {
                                                    kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                                    mark_pt_dirty();
                                                }
                                                single_disp = Some((st_s.pos, st_s.cur_tok, suf_drafts, step_max_k, st_s.sampling, is_guided));
                                            }
                                        }
                                    }
                                    if let Some((s_pos, s_tok, suf_drafts, step_max_k, sampling_c, guided_c)) = single_disp {
                                        let draft_seed = if sampling_c.is_greedy() { 0 } else {
                                            splitmix64(&mut active_slots[si].as_mut().unwrap().rng_state)
                                        };
                                        cmd = StepCmd::DecodeMtp { slot: si, pos: s_pos, cur_tok: s_tok, ple_prev2: ple_prev2_before[0], suf_drafts, max_k: step_max_k, sampling: sampling_c, draft_seed, guided: guided_c };
                                        dispatched_mtp = true;
                                    }
                                } else if bmtp_state.is_some() && slots.iter().all(|&si| active_slots[si as usize].as_ref().map(|a| a.json_guide.is_none()).unwrap_or(true)) && ((use_batch_dflash2 && df_state.is_some() && (!df_has_t1 || srv_mtp.is_some()) && slots.len() <= BDF_MAX_C_LOC * tp_size) || (srv_mtp.is_some() && mtp_k > 0)) && slots.len() >= 2 && slots.len() <= max_slots.min(32) {
                                    let c_now = slots.len();
                                    let max_k_lim = if use_batch_dflash2 {
                                        if offload_moe_layers > 0 { offload_df_ctrl.max_k.min(df_k_model) } else { df_k_model }
                                    } else { mtp_k_max };
                                    let max_k_by_m = (bmtp_max_m / c_now).saturating_sub(1).min(max_k_lim);
                                    let auto_k = {
                                        let (mut sn, mut sd) = (0.0f32, 0.0f32);
                                        for &si_i in &slots {
                                            if let Some(st_s) = active_slots[si_i as usize].as_ref() {
                                                sn += st_s.bmtp_acc_num; sd += st_s.bmtp_acc_den;
                                            }
                                        }
                                        let p_hat = if sd > 0.0 { (sn / sd).clamp(0.0, 0.99) } else { 0.86 };
                                        if use_batch_dflash2 {
                                            let cands: &[usize] = if is_sm60 {
                                                if c_now <= 4 {
                                                    if df_k_model > 7 { &[3, 5, 7] } else { &[2, 4, 7] }
                                                } else if c_now <= 8 {
                                                    &[2, 3, 5]
                                                } else if c_now <= 16 {
                                                    &[1, 2, 3]
                                                } else {
                                                    &[]
                                                }
                                            } else if c_now <= 4 {
                                                if df_k_model > 7 { &[3, 5, 7, 11, 15] } else { &[2, 4, 7] }
                                            } else if c_now <= 8 {
                                                if df_k_model > 7 { &[3, 5, 7, 11, 15] } else { &[2, 4, 7] }
                                            } else if c_now <= 16 {
                                                &[3, 5, 7]
                                            } else {
                                                &[2, 3]
                                            };
                                            let mut best_k = 0usize;
                                            let mut best_score = 1.02f32;
                                            let mut prev_k = 0usize;
                                            for &raw_k in cands {
                                                let k = raw_k.min(max_k_by_m);
                                                if k == 0 || k == prev_k { continue; }
                                                prev_k = k;
                                                let p_eff = p_hat.powf(0.75);
                                                let mut emit_k = 1.0f32;
                                                let mut pw = p_eff;
                                                for _ in 0..k {
                                                    emit_k += pw;
                                                    pw *= p_eff;
                                                }
                                                let cost_k = if c_now <= 32 && k < 16 && bdf_ema_n[c_now][0] >= 2 && bdf_ema_n[c_now][k] >= 2 && bdf_ema_ms[c_now][0] > 0.5 {
                                                    (bdf_ema_ms[c_now][k] / bdf_ema_ms[c_now][0]).clamp(1.25, 6.5)
                                                } else if is_sm60 {
                                                    if c_now <= 4 {
                                                        match k { 1 => 1.75, 2 => 2.00, 3 => 2.20, 4 => 2.40, 5 => 2.55, 6 => 2.70, 7 => 2.85, _ => 4.20 }
                                                    } else if c_now <= 8 {
                                                        match k { 1 => 1.60, 2 => 1.90, 3 => 2.15, 4 => 2.55, 5 => 3.05, 6 => 3.55, 7 => 4.00, _ => 5.20 }
                                                    } else if c_now <= 16 {
                                                        match k { 1 => 1.65, 2 => 2.20, 3 => 2.90, _ => 4.00 }
                                                    } else {
                                                        match k { 1 => 2.10, 2 => 3.15, 3 => 4.20, _ => 5.20 }
                                                    }
                                                } else if c_now <= 4 {
                                                    match k { 1 => 1.75, 2 => 2.00, 3 => 2.20, 4 => 2.40, 5 => 2.58, 6 => 2.72, 7 => 2.85, 8..=11 => 4.05, _ => 4.95 }
                                                } else if c_now <= 8 {
                                                    match k { 1 => 1.85, 2 => 2.20, 3 => 2.45, 4 => 2.70, 5 => 2.95, 6 => 3.18, 7 => 3.35, 8..=11 => 4.70, _ => 5.75 }
                                                } else if c_now <= 16 {
                                                    match k { 1 => 1.75, 2 => 2.15, 3 => 2.45, 4 => 2.72, 5 => 2.95, 6 => 3.15, _ => 3.30 }
                                                } else {
                                                    match k { 1 => 1.60, 2 => 1.95, 3 => 2.25, 4 => 2.55, 5 => 2.85, 6 => 3.10, _ => 3.35 }
                                                };
                                                let sc = emit_k / cost_k;
                                                if sc > best_score {
                                                    best_score = sc;
                                                    best_k = k;
                                                }
                                            }
                                            if best_k > 0 {
                                                best_k
                                            } else if !cands.is_empty() && (decode_round & 31) == 0 {
                                                let pk = if is_sm60 {
                                                    if c_now <= 4 { 3usize } else if c_now <= 8 { 2usize } else { 1usize }
                                                } else if c_now <= 8 { 2usize } else { 3usize };
                                                pk.min(max_k_by_m)
                                            } else {
                                                0
                                            }
                                        } else {
                                            let hi_th = if c_now <= 8 { 0.62 } else { 0.78 };
                                            if p_hat >= hi_th { 3 } else if p_hat >= 0.50 { 2 } else if (decode_round & 31) == 0 { 1 } else { 0 }
                                        }
                                    };
                                    let want_k = if use_batch_dflash2 { bdf_k_override.or(bmtp_k_override).unwrap_or(auto_k) } else { bmtp_k_override.unwrap_or(auto_k) }.min(max_k_by_m);
                                    if want_k >= 1 {
                                        let mut eff_k = want_k;
                                        let mut all_ok = true;
                                        let mut samplings: Vec<SamplingParams> = Vec::with_capacity(slots.len());
                                        for &si_i in &slots {
                                            let si = si_i as usize;
                                            if let Some(st_s) = active_slots[si].as_ref() {
                                                if !st_s.has_last_hyper || (!st_s.sampling.is_greedy() && !(use_batch_dflash2 && df_allow_stoch)) {
                                                    all_ok = false;
                                                    break;
                                                }
                                                let rb = rem_budget(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref());
                                                let sr = max_seq.saturating_sub(st_s.pos + 1);
                                                eff_k = eff_k.min(rb.saturating_sub(1)).min(sr.saturating_sub(1));
                                                if eff_k == 0 { all_ok = false; break; }
                                                samplings.push(st_s.sampling);
                                            } else {
                                                all_ok = false;
                                                break;
                                            }
                                        }
                                        if all_ok && eff_k >= 1 {
                                            let mut pt = shared_page_table.lock().unwrap();
                                            let mut pages_ok = true;
                                            let mut added_any = false;
                                            for &si_i in &slots {
                                                let si = si_i as usize;
                                                let st_pos = active_slots[si].as_ref().unwrap().pos;
                                                match kv_pool.ensure_pages(si, st_pos + 1 + eff_k, &mut pt) {
                                                    Ok(added) => { if added { added_any = true; } }
                                                    Err(()) => { pages_ok = false; break; }
                                                }
                                            }
                                            if added_any {
                                                kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                                mark_pt_dirty();
                                            }
                                            if pages_ok {
                                                let use_topk = samplings.iter().any(|sp| !sp.is_greedy());
                                                let mut draft_seeds: Vec<u64> = Vec::with_capacity(slots.len());
                                                for (bi, &si_i) in slots.iter().enumerate() {
                                                    if samplings[bi].is_greedy() {
                                                        draft_seeds.push(0);
                                                    } else {
                                                        draft_seeds.push(splitmix64(&mut active_slots[si_i as usize].as_mut().unwrap().rng_state));
                                                    }
                                                }
                                                cmd = StepCmd::DecodeMtpBatch {
                                                    slots: slots.clone(),
                                                    pos: pos.clone(),
                                                    cur_toks: tokens.clone(),
                                                    ple_prev2s: ple_prev2_before.clone(),
                                                    bmtp_k: eff_k,
                                                    samplings,
                                                    draft_seeds,
                                                    use_topk,
                                                };
                                                dispatched_mtp = true;
                                            }
                                        }
                                    }
                                }
                                if !dispatched_mtp {
                                    let mut ple_flat = Vec::with_capacity(slots.len() * H);
                                    for &si_i in &slots {
                                        let st_s = active_slots[si_i as usize].as_mut().unwrap();
                                        let one_ple = ple_host.lookup_sequence(&mut st_s.ple_prev2, &[st_s.cur_tok]).unwrap_or_else(|_| vec![0u16; H]);
                                        ple_flat.extend_from_slice(&one_ple);
                                    }
                                    let use_topk = slots.iter().any(|&si| active_slots[si as usize].as_ref().map(|a| !a.sampling.is_greedy() || a.json_guide.is_some()).unwrap_or(false));
                                    cmd = StepCmd::Decode { slots, pos, tokens, ple_flat, use_topk };
                                }
                            }
                        }
                        *shared_cmd.lock().unwrap() = cmd;
                    }
                    bar.wait();
                    let cmd = shared_cmd.lock().unwrap().clone();
                    if pt_dirty[r].swap(false, Ordering::AcqRel) {
                        let src = shared_page_table.lock().unwrap();
                        local_page_table.copy_from_slice(&src);
                        drop(src);
                        unsafe {
                            v100_sm70_memcpy_h2d(
                                d_page_table as *mut c_void,
                                local_page_table.as_ptr() as *const c_void,
                                local_page_table.len() * 4,
                                st,
                            );
                        }
                    }
                    bar.wait();

                    match cmd {
                        StepCmd::Idle => {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        StepCmd::RestoreFull { slot, restore_cache_id } => {
                            bmtp_kv_pos[slot] = 0;
                            bmtp_kv_last_pos[slot] = usize::MAX;
                            df_slot_ctx_start[slot] = usize::MAX;
                            df_slot_ctx_end[slot] = 0;
                            if !rank_snapshots.contains_key(&restore_cache_id) {
                                if let Some(ref d) = prefix_disk_dir {
                                    if let Some(snap) = RankSnapshot::load_from_disk(d, restore_cache_id, r) {
                                        prefix_metrics.disk_loads.fetch_add(1, Ordering::Relaxed);
                                        rank_snapshots.insert(restore_cache_id, snap);
                                    }
                                }
                            }
                            if let Some(snap) = rank_snapshots.get(&restore_cache_id) {
                                restore_slot_from_snapshot(slot, snap, &local_page_table);
                            }
                            if let (Some(ref df), Some(ds)) = (&df_state, df_snapshots.get(&restore_cache_id)) {
                                restore_df_snap(slot, df, ds);
                                df_slot_ctx_start[slot] = ds.ctx_start;
                                df_slot_ctx_end[slot] = ds.ctx_end;
                            }
                            unsafe { v100_sm70_stream_sync(st); }
                            bar.wait();
                            if r == 0 {
                                let pf = pending_prefill.take().unwrap();
                                let mut think_budget = pf.req.thinking_token_budget.and_then(|b| {
                                    think_markers.clone().map(|m| ThinkBudget::new(b, m, &pf.req.prompt_ids, pf.req.enable_thinking))
                                });
                                let mut nt = pf.full_hit_first_tok.unwrap();
                                if let Some(tb) = &mut think_budget {
                                    nt = tb.filter(nt).0;
                                }
                                let p_len = pf.req.prompt_ids.len();
                                let is_eos = nt as i64 == EOS_ID || nt == 248046;
                                let mut generated = Vec::with_capacity(pf.req.max_new.min(1024));
                                let mut in_thinking = think_excl_max_new && pf.req.enable_thinking;
                                let mut answer_tokens: usize = 0;
                                let mut think_tokens: usize = 0;
                                let mut done_reason: Option<&'static str> = None;
                                let mut emitted_bytes = 0usize;
                                if is_eos {
                                    done_reason = Some("stop");
                                } else {
                                    generated.push(nt);
                                    observe_tok(&mut in_thinking, &mut answer_tokens, &mut think_tokens, nt);
                                    let full_txt = tok.decode(&generated, false);
                                    let mut hit_stop = false;
                                    let mut out_txt = full_txt.clone();
                                    for stp in &pf.req.stop_strs {
                                        if !stp.is_empty() {
                                            if let Some(idx) = out_txt.find(stp) {
                                                out_txt.truncate(idx);
                                                hit_stop = true;
                                            }
                                        }
                                    }
                                    if out_txt.len() > emitted_bytes {
                                        let _ = pf.req.tx.send(TokEvent::Delta(out_txt[emitted_bytes..].to_string()));
                                        emitted_bytes = out_txt.len();
                                    }
                                    if hit_stop { done_reason = Some("stop"); }
                                    else if hit_max_new(in_thinking, answer_tokens, generated.len(), pf.req.max_new, think_budget.as_ref()) || p_len + 1 >= max_seq { done_reason = Some("length"); }
                                }
                                if let Some(fr) = done_reason {
                                    let _ = pf.req.tx.send(TokEvent::Done {
                                        finish_reason: fr,
                                        prompt_tokens: p_len,
                                        completion_tokens: generated.len(),
                                        reasoning_tokens: think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(think_tokens),
                                        think_budget_forced: think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                        spec_stats: SpecStats::default(),
                                    });
                                    let mut pt = shared_page_table.lock().unwrap();
                                    kv_pool.free_slot(pf.slot, &mut pt);
                                    kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                    mark_pt_dirty();
                                } else {
                                    let rng_state = init_rng_state(pf.req.sampling.seed, (pf.slot as u64).wrapping_add(p_len as u64).wrapping_add(total_reqs.load(Ordering::Relaxed) as u64));
                                    active_slots[pf.slot] = Some(ActiveSlot {
                                        tx: pf.req.tx,
                                        ple_prev2: pf.ple_prev2,
                                        pos: p_len,
                                        cur_tok: nt as i64,
                                        prompt_tokens: p_len,
                                        generated,
                                        max_new: pf.req.max_new, in_thinking, answer_tokens, think_tokens, think_budget,
                                        stop_strs: pf.req.stop_strs,
                                        emitted_bytes,
                                        emitted_tok_idx: if emitted_bytes > 0 { 1 } else { 0 },
                                        sampling: pf.req.sampling,
                                        rng_state,
                                        has_last_hyper: false,
                                        suffix_hist: { let mut sh = pf.req.prompt_ids.clone(); sh.push(nt as i64); sh },
                                        bmtp_acc_num: 1.72, bmtp_acc_den: 2.0,
                                        spec_stats: SpecStats::default(),
                                        json_guide: None,
                                    });
                                    active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                                }
                            }
                        }
                        StepCmd::PrefillChunk { slot, start_pos, next_save_pos, is_first, is_last, tokens, ple_flat, restore_cache_id, save_cache_id, evict_cache_ids, use_topk } => {
                            if is_first {
                                bmtp_kv_pos[slot] = 0;
                                bmtp_kv_last_pos[slot] = usize::MAX;
                            }
                            let clen = tokens.len();
                            let ci = clen as i32;
                            let mut h_emb = Vec::with_capacity(clen * H);
                            for &tid in &tokens {
                                let idx = (tid as usize).min(VOCAB - 1);
                                h_emb.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                            }
                            unsafe {
                                if let Some(cid) = restore_cache_id {
                                    if !rank_snapshots.contains_key(&cid) {
                                        if let Some(ref d) = prefix_disk_dir {
                                            if let Some(snap) = RankSnapshot::load_from_disk(d, cid, r) {
                                                prefix_metrics.disk_loads.fetch_add(1, Ordering::Relaxed);
                                                rank_snapshots.insert(cid, snap);
                                            }
                                        }
                                    }
                                    if let Some(snap) = rank_snapshots.get(&cid) {
                                        restore_slot_from_snapshot(slot, snap, &local_page_table);
                                    }
                                    if let (Some(ref df), Some(ds)) = (&df_state, df_snapshots.get(&cid)) {
                                        restore_df_snap(slot, df, ds);
                                        df_slot_ctx_start[slot] = ds.ctx_start;
                                        df_slot_ctx_end[slot] = ds.ctx_end;
                                    } else {
                                        df_slot_ctx_start[slot] = usize::MAX;
                                        df_slot_ctx_end[slot] = 0;
                                    }
                                } else if is_first {
                                    let ple_slot = (d_ple_conv_st as *mut u8).add(slot * 9 * HC_H * 2) as *mut c_void;
                                    v100_sm70_memset_zero(ple_slot, 9 * HC_H * 2, st);
                                    for gi in 0..30 {
                                        let cs_slot = (gdn_conv_st[gi] as *mut u8).add(slot * 3 * gdn_conv_ch_rank * 2) as *mut c_void;
                                        let rs_slot = gdn_rec_st[gi].add(slot * gdn_nvh_rank * 128 * 128) as *mut c_void;
                                        v100_sm70_memset_zero(cs_slot, 3 * gdn_conv_ch_rank * 2, st);
                                        v100_sm70_memset_zero(rs_slot, gdn_nvh_rank * 128 * 128 * 4, st);
                                    }
                                }
                                v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, clen * H * 2, st);
                                v100_sm70_memcpy_h2d(d_ple_emb, ple_flat.as_ptr() as *const c_void, clen * H * 2, st);
                                v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, ci, HC as i32, H as i32, st);
                            }
                            let mut gi = 0usize; let mut qi = 0usize;
                            for l in 0..NUM_LAYERS {
                                let lg = &layers[l];
                                if let Some(ple) = &lg.ple {
                                    unsafe {
                                        let ple_slot = (d_ple_conv_st as *mut u8).add(slot * 9 * HC_H * 2) as *mut c_void;
                                        v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, ci, HC_H as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, ci, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, ci, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, ci, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, ci, HC as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, ci, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, ple_slot, ple.conv1d, d_hyper, ci, HC_H as i32, 1, st);
                                    }
                                }
                                run_hc_mix(&lg.attn_hc, ci, true);
                                if let Some(ref df) = df_state {
                                    if clen <= chunk_cap && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
                                        let tidx = (l - 20) / 4;
                                        unsafe { v100_sm70_df_tap_copy_f16(d_mixed, df.d_tap, ci, tidx as i32, H as i32, st); }
                                    }
                                }
                                let ar_in = cur_ar_src(ar_step);
                                match &lg.attn {
                                    SrvW8Attn::Gdn(g) => {
                                        let cs_slot = unsafe { (gdn_conv_st[gi] as *mut u8).add(slot * 3 * gdn_conv_ch_rank * 2) as *mut c_void };
                                        let rs_slot = unsafe { gdn_rec_st[gi].add(slot * gdn_nvh_rank * 128 * 128) };
                                        unsafe {
                                            v100_sm70_w8a16_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, ci, gdn_conv_ch_rank as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, g.in_z.i8p, g.in_z.sc, d_z, ci, gdn_z_rank as i32, H as i32, st);
                                        }
                                        unsafe {
                                            v100_sm70_gdn_conv1d_silu_prefill_2d_f16(d_qkv, cs_slot, g.conv1d, d_qkv_out, ci, gdn_conv_ch_rank as i32, st);
                                            v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, ci, gdn_nvh_rank as i32, H as i32, st);
                                        }
                                        unsafe {
                                            v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, rs_slot, d_gdn_out, ci, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                        }
                                        unsafe {
                                            v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, ci, H as i32, gdn_z_rank as i32, st);
                                        }
                                        gi += 1;
                                    }
                                    SrvW8Attn::Gqa(a) => {
                                        unsafe {
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, ci, (gqa_nqh_rank * GQA_HD * 2) as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, ci, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, ci, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                                        }
                                        unsafe {
                                            v100_sm70_qwen35_gqa_prep_kv_prefill_paged_q8(
                                                d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                d_gqa_q, d_gqa_gate,
                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                d_page_table, slot as i32, max_pages_per_slot as i32,
                                                ci, start_pos as i32, gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                            );
                                        }
                                        unsafe {
                                            v100_sm70_qwen35_gqa_prefill_causal_gated_paged_q8(
                                                d_gqa_q, d_gqa_gate,
                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                d_page_table, slot as i32, max_pages_per_slot as i32,
                                                d_gqa_out, ci, start_pos as i32, gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                            );
                                        }
                                        unsafe {
                                            v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, ci, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                        }
                                        qi += 1;
                                    }
                                }
                                do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st); }
                                run_hc_mix(&lg.mlp_hc, ci, true);
                                let moe_in = cur_ar_src(ar_step);
                                run_moe(l, &lg.moe, clen, moe_in);
                                do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st); }
                            }
                            if let Some(ref df) = df_state {
                                if start_pos == 0 {
                                    df_slot_ctx_start[slot] = 0;
                                    df_slot_ctx_end[slot] = 0;
                                } else if restore_cache_id.is_some() && df_slot_ctx_end[slot] != start_pos {
                                    df_slot_ctx_start[slot] = start_pos;
                                    df_slot_ctx_end[slot] = start_pos;
                                }
                                let need_df_ring = save_cache_id.is_some()
                                    || (start_pos + clen > next_save_pos.saturating_sub(DF_MAX_CTX));
                                if !need_df_ring {
                                    df_slot_ctx_start[slot] = start_pos + clen;
                                    df_slot_ctx_end[slot] = start_pos + clen;
                                } else if clen <= chunk_cap && df_slot_ctx_start[slot] != usize::MAX && start_pos == df_slot_ctx_end[slot] {
                                    let sv: Vec<i32> = vec![slot as i32; clen];
                                    let pv: Vec<i32> = (0..clen).map(|k| (start_pos + k) as i32).collect();
                                    df_append_ctx_ring(df, df.d_tap, &sv, &pv);
                                    df_slot_ctx_end[slot] = start_pos + clen;
                                }
                            }
                            let pending_df_snap = save_cache_id.and_then(|sid| df_state.as_ref().and_then(|df| capture_df_snap(slot, df, df_slot_ctx_start[slot], df_slot_ctx_end[slot]).map(|ds| (sid, ds))));
                            let pending_snap = save_cache_id.map(|sid| (sid, capture_slot_to_snapshot(slot, start_pos + clen, &local_page_table)));
                            let prefill_needs_mtp = srv_mtp.is_some() && !(use_dflash2 && df_state.as_ref().map(|d| !d.has_t1).unwrap_or(false));
                            if prefill_needs_mtp && start_pos > 0 && mtp_kv_owner == Some(slot) && mtp_kv_pos == start_pos - 1 {
                                unsafe { v100_sm70_memcpy_d2d(d_mtp_in_h, (d_last_hyper_slots as *const u8).add(slot * HC_H * 2) as *const c_void, HC_H * 2, st); }
                            }
                            if !is_last {
                                if prefill_needs_mtp { if let Some(ref mtp) = srv_mtp {
                                    unsafe {
                                        let last_h = (d_hyper as *const u8).add((clen - 1) * HC_H * 2) as *const c_void;
                                        v100_sm70_memcpy_d2d((d_last_hyper_slots as *mut u8).add(slot * HC_H * 2) as *mut c_void, last_h, HC_H * 2, st);
                                    }
                                    if restore_cache_id.is_some() {
                                        mtp_kv_owner = None; mtp_kv_pos = 0;
                                    } else if start_pos == 0 {
                                        mtp_kv_owner = Some(slot); mtp_kv_pos = 0;
                                        if clen >= 2 && clen <= mtp.max_kv {
                                            run_mtp_kv_batch_srv(mtp, &tokens[1..clen], d_hyper as *const c_void, 0, false);
                                            mtp_kv_pos = clen - 1;
                                        }
                                    } else if mtp_kv_owner == Some(slot) && mtp_kv_pos == start_pos - 1 && start_pos + clen <= mtp.max_kv {
                                        run_mtp_kv_batch_srv(mtp, &tokens[0..1], d_mtp_in_h as *const c_void, start_pos - 1, false);
                                        if clen >= 2 {
                                            run_mtp_kv_batch_srv(mtp, &tokens[1..clen], d_hyper as *const c_void, start_pos, false);
                                        }
                                        mtp_kv_pos = start_pos + clen - 1;
                                    }
                                } }
                            }
                            if is_last {
                                let mut loc_id: i32 = 0;
                                let mut loc_val: f32 = -1e30;
                                unsafe {
                                    let last_h = (d_hyper as *const u8).add((clen - 1) * HC_H * 2) as *const c_void;
                                    v100_sm70_memcpy_d2d((d_last_hyper_slots as *mut u8).add(slot * HC_H * 2) as *mut c_void, last_h, HC_H * 2, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(last_h, final_hc.hc_norm, d_hnorm, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_w8a16_linear_f16(d_hnorm, final_hc.down.i8p, final_hc.down.sc, d_hc_lr, 1, HC_LR as i32, HC_H as i32, st);
                                    v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), HC_LR as i32, st);
                                    v100_sm70_w8a16_hc_up_mix_2048_multim_f16(d_hnorm, d_hc_lr, final_hc.up.i8p, final_hc.up.sc, d_mixed, 1, st);
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, 1, vocab_rank as i32, H as i32, st);
                                    if !use_topk {
                                        v100_sm70_argmax_batch_f16(d_logits, 1, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                        v100_sm70_memcpy_d2h(&mut loc_id as *mut i32 as *mut c_void, d_arg_id as *const c_void, 4, st);
                                        v100_sm70_memcpy_d2h(&mut loc_val as *mut f32 as *mut c_void, d_arg_val as *const c_void, 4, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                }
                                let mut loc_topk_ids = [0i32; 16];
                                let mut loc_topk_vals = [-1e30f32; 16];
                                if use_topk {
                                    unsafe {
                                        v100_sm70_topk16_batch_f16(d_logits, 1, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                        v100_sm70_memcpy_d2h(loc_topk_ids.as_mut_ptr() as *mut c_void, d_topk_id as *const c_void, 16 * 4, st);
                                        v100_sm70_memcpy_d2h(loc_topk_vals.as_mut_ptr() as *mut c_void, d_topk_val as *const c_void, 16 * 4, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                }
                                if prefill_needs_mtp { if let Some(ref mtp) = srv_mtp {
                                    if restore_cache_id.is_some() {
                                        mtp_kv_owner = None; mtp_kv_pos = 0;
                                    } else if start_pos == 0 {
                                        mtp_kv_owner = Some(slot); mtp_kv_pos = 0;
                                        if clen >= 2 && clen <= mtp.max_kv {
                                            run_mtp_kv_batch_srv(mtp, &tokens[1..clen], d_hyper as *const c_void, 0, false);
                                            mtp_kv_pos = clen - 1;
                                        }
                                    } else if mtp_kv_owner == Some(slot) && mtp_kv_pos == start_pos - 1 && start_pos + clen <= mtp.max_kv {
                                        run_mtp_kv_batch_srv(mtp, &tokens[0..1], d_mtp_in_h as *const c_void, start_pos - 1, false);
                                        if clen >= 2 {
                                            run_mtp_kv_batch_srv(mtp, &tokens[1..clen], d_hyper as *const c_void, start_pos, false);
                                        }
                                        mtp_kv_pos = start_pos + clen - 1;
                                    }
                                } }
                                if let Some((sid, snap)) = pending_snap {
                                    if let Some(ref d) = prefix_disk_dir {
                                        if snap.save_to_disk(d, sid, r).is_ok() {
                                            prefix_metrics.disk_saves.fetch_add(1, Ordering::Relaxed);
                                        }
                                        if r == 0 {
                                            let _ = prefix_index.save_disk_index(d);
                                        }
                                    }
                                    rank_snapshots.insert(sid, snap);
                                }
                                if let Some((sid, ds)) = pending_df_snap {
                                    df_snapshots.insert(sid, ds);
                                }
                                for eid in &evict_cache_ids {
                                    rank_snapshots.remove(eid);
                                    df_snapshots.remove(eid);
                                    if let Some(ref d) = prefix_disk_dir {
                                        RankSnapshot::remove_from_disk(d, *eid, r);
                                    }
                                }
                                if use_topk {
                                    for tk in 0..16 {
                                        let gid = (r * vocab_rank) as u32 + (loc_topk_ids[tk] as u32);
                                        topk_slots[0][r][tk].store(((loc_topk_vals[tk].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    }
                                } else {
                                    let gid = (r * vocab_rank) as u32 + (loc_id as u32);
                                    argmax_slots[0][r].store(((loc_val.to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                                bar.wait();
                                if r == 0 {
                                    let pf = pending_prefill.take().unwrap();
                                    let mut rng_state = init_rng_state(pf.req.sampling.seed, (pf.slot as u64).wrapping_add(pf.req.prompt_ids.len() as u64).wrapping_add(total_reqs.load(Ordering::Relaxed) as u64));
                                    let mut json_guide = pf.req.json_schema_guide.as_ref().map(|s| JsonGuideState::new(Arc::clone(s)));
                                    let nt = if use_topk {
                                        let mut cands = Vec::with_capacity(16 * tp_size);
                                        for kr in 0..tp_size {
                                            for tk in 0..16 {
                                                let p = topk_slots[0][kr][tk].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                cands.push((id, v));
                                            }
                                        }
                                        if let Some(ref mut jg) = json_guide {
                                            let filtered = vocab_guide.filter_candidates(jg, &cands);
                                            let chosen = if !filtered.is_empty() {
                                                if pf.req.sampling.is_greedy() {
                                                    filtered.iter().copied().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0
                                                } else {
                                                    sample_from_candidates(&filtered, &pf.req.sampling, &mut rng_state)
                                                }
                                            } else {
                                                vocab_guide.fallback_token(jg)
                                            };
                                            vocab_guide.advance_token(jg, chosen);
                                            chosen
                                        } else {
                                            sample_from_candidates(&cands, &pf.req.sampling, &mut rng_state)
                                        }
                                    } else {
                                        let mut bv = -1e30f32; let mut best = 0i32;
                                        for k in 0..tp_size {
                                            let p = argmax_slots[0][k].load(Ordering::Acquire);
                                            let v = f32::from_bits((p >> 32) as u32);
                                            let id = (p & 0xFFFF_FFFF) as i32;
                                            if v > bv { bv = v; best = id; }
                                        }
                                        best
                                    };
                                    if let Some(sid) = pf.last_save_id {
                                        if json_guide.is_none() {
                                            prefix_index.set_first_tok(sid, nt); if let Some(ref d) = prefix_disk_dir { let _ = prefix_index.save_disk_index(d); }
                                        }
                                    }
                                    let mut think_budget = pf.req.thinking_token_budget.and_then(|b| {
                                        think_markers.clone().map(|m| ThinkBudget::new(b, m, &pf.req.prompt_ids, pf.req.enable_thinking))
                                    });
                                    let nt = if let Some(tb) = &mut think_budget { tb.filter(nt).0 } else { nt };
                                    let p_len = pf.req.prompt_ids.len();
                                    let is_eos = nt as i64 == EOS_ID || nt == 248046;
                                    let mut generated = Vec::with_capacity(pf.req.max_new.min(1024));
                                    let mut in_thinking = think_excl_max_new && pf.req.enable_thinking;
                                    let mut answer_tokens: usize = 0;
                                    let mut think_tokens: usize = 0;
                                    let mut done_reason: Option<&'static str> = None;
                                    let mut emitted_bytes = 0usize;
                                    if is_eos {
                                        done_reason = Some("stop");
                                    } else {
                                        generated.push(nt);
                                        observe_tok(&mut in_thinking, &mut answer_tokens, &mut think_tokens, nt);
                                        let full_txt = tok.decode(&generated, false);
                                        let mut hit_stop = false;
                                        let mut out_txt = full_txt.clone();
                                        for stp in &pf.req.stop_strs {
                                            if !stp.is_empty() {
                                                if let Some(idx) = out_txt.find(stp) {
                                                    out_txt.truncate(idx);
                                                    hit_stop = true;
                                                }
                                            }
                                        }
                                        if out_txt.len() > emitted_bytes {
                                            let _ = pf.req.tx.send(TokEvent::Delta(out_txt[emitted_bytes..].to_string()));
                                            emitted_bytes = out_txt.len();
                                        }
                                        if hit_stop { done_reason = Some("stop"); }
                                        else if hit_max_new(in_thinking, answer_tokens, generated.len(), pf.req.max_new, think_budget.as_ref()) || p_len + 1 >= max_seq { done_reason = Some("length"); }
                                    }
                                    if let Some(fr) = done_reason {
                                        let _ = pf.req.tx.send(TokEvent::Done {
                                            finish_reason: fr,
                                            prompt_tokens: p_len,
                                            completion_tokens: generated.len(),
                                            reasoning_tokens: think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(think_tokens),
                                            think_budget_forced: think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                            spec_stats: SpecStats::default(),
                                        });
                                        let mut pt = shared_page_table.lock().unwrap();
                                        kv_pool.free_slot(pf.slot, &mut pt);
                                        kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                        mark_pt_dirty();
                                    } else {
                                        active_slots[pf.slot] = Some(ActiveSlot {
                                            tx: pf.req.tx,
                                            ple_prev2: pf.ple_prev2,
                                            pos: p_len,
                                            cur_tok: nt as i64,
                                            prompt_tokens: p_len,
                                            generated,
                                            max_new: pf.req.max_new, in_thinking, answer_tokens, think_tokens, think_budget,
                                            stop_strs: pf.req.stop_strs,
                                            emitted_bytes,
                                            emitted_tok_idx: if emitted_bytes > 0 { 1 } else { 0 },
                                            sampling: pf.req.sampling,
                                            rng_state,
                                            has_last_hyper: true,
                                            suffix_hist: { let mut sh = pf.req.prompt_ids.clone(); sh.push(nt as i64); sh },
                                            bmtp_acc_num: 1.72, bmtp_acc_den: 2.0,
                                            spec_stats: SpecStats::default(),
                                            json_guide,
                                        });
                                        active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                                    }
                                }
                            } else {
                                unsafe { v100_sm70_stream_sync(st); }
                                if let Some((sid, snap)) = pending_snap {
                                    if let Some(ref d) = prefix_disk_dir {
                                        if snap.save_to_disk(d, sid, r).is_ok() {
                                            prefix_metrics.disk_saves.fetch_add(1, Ordering::Relaxed);
                                        }
                                        if r == 0 {
                                            let _ = prefix_index.save_disk_index(d);
                                        }
                                    }
                                    rank_snapshots.insert(sid, snap);
                                }
                                if let Some((sid, ds)) = pending_df_snap {
                                    df_snapshots.insert(sid, ds);
                                }
                                for eid in &evict_cache_ids {
                                    rank_snapshots.remove(eid);
                                    df_snapshots.remove(eid);
                                    if let Some(ref d) = prefix_disk_dir {
                                        RankSnapshot::remove_from_disk(d, *eid, r);
                                    }
                                }
                                bar.wait();
                            }
                        }
                        StepCmd::Decode { slots, pos, tokens, ple_flat, use_topk } => {
                            cache_step_stats.set((0, 0));
                            let step_t0 = if r == 0 { Some(std::time::Instant::now()) } else { None };
                            let mut just_captured_dec = false;
                            let m = slots.len();
                            let mi = m as i32;
                            let mut h_emb = Vec::with_capacity(m * H);
                            for &tid in &tokens {
                                let idx = (tid as usize).min(VOCAB - 1);
                                h_emb.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                            }
                            unsafe {
                                v100_sm70_memcpy_h2d(d_slot_ids as *mut c_void, slots.as_ptr() as *const c_void, m * 4, st);
                                v100_sm70_memcpy_h2d(d_pos_arr as *mut c_void, pos.as_ptr() as *const c_void, m * 4, st);
                                v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, m * H * 2, st);
                                v100_sm70_memcpy_h2d(d_ple_emb, ple_flat.as_ptr() as *const c_void, m * H * 2, st);
                            }
                            let bank0 = (ar_step & 1) as i32;
                            let bank1 = bank0 ^ 1;
                            let gkey = (m, bank0, use_topk);
                            let mut ran_graph = false;
                            let dgw_cnt = *decode_graph_warmed.get(&gkey).unwrap_or(&0);
                            let dgw_ok = (m == 1 && dgw_cnt >= 1) || (m > 1 && dgw_cnt >= 4);
                            if use_serve_graph && m <= GQA_SPLITK_MAX_M && dgw_ok {
                                if !decode_graphs.contains_key(&gkey) {
                                    just_captured_dec = true;
                                    let ar_buf0 = if bank0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let ar_buf1 = if bank1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let can_cap = sync_both_ok((m == 1 || decode_graphs.len() < 64) && unsafe { v100_sm70_mem_free_mb() } >= 128);
                                    let mut exec: *mut c_void = std::ptr::null_mut();
                                    let cap_ok = if can_cap { unsafe {
                                        if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                            v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mi, HC as i32, H as i32, st);
                                            let mut gi = 0usize; let mut qi = 0usize;
                                            for l in 0..NUM_LAYERS {
                                                let lg = &layers[l];
                                                if let Some(ple) = &lg.ple {
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, mi, HC_H as i32, H as i32, st);
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, mi, H as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, mi, HC as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, d_slot_ids, mi, HC_H as i32, st);
                                                }
                                                run_hc_mix(&lg.attn_hc, mi, true);
                                                match &lg.attn {
                                                    SrvW8Attn::Gdn(g) => {
                                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mi, H as i32, st);
                                                        v100_sm70_gdn_conv1d_silu_slots_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, d_slot_ids, mi, gdn_conv_ch_rank as i32, st);
                                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mi, gdn_nvh_rank as i32, H as i32, st);
                                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, d_slot_ids, mi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mi, H as i32, gdn_z_rank as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank0, ((l & 1) * 2) as i32, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(l, &lg.moe, m, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank1, ((l & 1) * 2 + 1) as i32, r as i32, tp_size as i32, st,
                                                );
                                            }
                                            run_hc_mix(&final_hc, mi, false);
                                            v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                            if use_topk {
                                                v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                            } else {
                                                v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                            }
                                            v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                        } else {
                                            false
                                        }
                                    } } else { false };
                                    let both_ok = sync_both_ok(cap_ok);
                                    if !both_ok && cap_ok && !exec.is_null() { unsafe { v100_sm70_q4_graph_destroy(exec); } }
                                    decode_graphs.insert(gkey, if both_ok { Some(exec) } else { None });
                                }
                                if let Some(Some(exec)) = decode_graphs.get(&gkey).copied() {
                                    unsafe {
                                        v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, &ar_step as *const u32 as *const c_void, 4, st);
                                        v100_sm70_q4_graph_launch(exec, st);
                                    }
                                    ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                                    ran_graph = true;
                                }
                            }
                            if !ran_graph {
                                if use_serve_graph && m <= GQA_SPLITK_MAX_M {
                                    *decode_graph_warmed.entry(gkey).or_insert(0) += 1;
                                }
                                unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mi, HC as i32, H as i32, st); }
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
                                            v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, d_slot_ids, mi, HC_H as i32, st);
                                        }
                                    }
                                    run_hc_mix(&lg.attn_hc, mi, true);
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mi, H as i32, st);
                                                v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mi, gdn_nvh_rank as i32, H as i32, st);
                                                v100_sm70_gdn_conv1d_silu_slots_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, d_slot_ids, mi, gdn_conv_ch_rank as i32, st);
                                            }
                                            unsafe {
                                                v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, d_slot_ids, mi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                            }
                                            unsafe {
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mi, H as i32, gdn_z_rank as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                            }
                                            unsafe {
                                                if use_gqa_splitk && m <= GQA_SPLITK_MAX_M {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                            }
                                            unsafe {
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1); unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mi, true);
                                    let moe_in = cur_ar_src(ar_step);
                                    run_moe(l, &lg.moe, m, moe_in);
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1); unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                }
                                run_hc_mix(&final_hc, mi, false);
                                unsafe {
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                }
                                unsafe {
                                    if use_topk {
                                        v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                    } else {
                                        v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                }
                            }
                            if spec_enabled {
                                unsafe {
                                    for bi in 0..m {
                                        let sidx = slots[bi] as usize;
                                        v100_sm70_memcpy_d2d(
                                            (d_last_hyper_slots as *mut u8).add(sidx * HC_H * 2) as *mut c_void,
                                            (d_hyper as *const u8).add(bi * HC_H * 2) as *const c_void,
                                            HC_H * 2, st,
                                        );
                                    }
                                }
                            }
                            if use_topk {
                                let mut loc_tids = vec![0i32; m * 16];
                                let mut loc_tvals = vec![-1e30f32; m * 16];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_tids.as_mut_ptr() as *mut c_void, d_topk_id as *const c_void, m * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(loc_tvals.as_mut_ptr() as *mut c_void, d_topk_val as *const c_void, m * 16 * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..m {
                                    for tk in 0..16 {
                                        let gid = (r * vocab_rank) as u32 + (loc_tids[bi * 16 + tk] as u32);
                                        topk_slots[bi][r][tk].store(((loc_tvals[bi * 16 + tk].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    }
                                }
                            } else {
                                let mut loc_ids = vec![0i32; m];
                                let mut loc_vals = vec![-1e30f32; m];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, m * 4, st);
                                    v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, m * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..m {
                                    let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                                    argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                            }
                            bar.wait();
                            if offload_moe_layers > 0 {
                                offload_decode_steps += 1;
                                if r == 0 && (moe_cache_trace || offload_decode_steps == 8 || offload_decode_steps == 24 || (offload_decode_steps % 64) == 0) {
                                    let (th, tm) = cache_tot_stats.get();
                                    let tot_hr = if th + tm > 0 { (th as f64) * 100.0 / ((th + tm) as f64) } else { 0.0 };
                                    let (ce, cp) = cpu_cold_stats.get();
                                    eprintln!(
                                        "[Lucy Offload LRU] step={} | cache_hits={} misses={} ({:.1}%) | mode=decode batch={} | cpu_cold={} promos={}",
                                        offload_decode_steps, th, tm, tot_hr, m, ce, cp
                                    );
                                }
                            }
                            if r == 0 {
                                if let Some(t0) = step_t0 {
                                    if ran_graph && !just_captured_dec && m >= 2 && m <= 32 {
                                        let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                        if bdf_ema_n[m][0] == 0 { bdf_ema_ms[m][0] = dt_ms; }
                                        else { bdf_ema_ms[m][0] = bdf_ema_ms[m][0] * 0.75 + dt_ms * 0.25; }
                                        bdf_ema_n[m][0] = bdf_ema_n[m][0].saturating_add(1);
                                    }
                                }
                                for bi in 0..m {
                                    let si = slots[bi] as usize;
                                    let mut remove_slot = false;
                                    if let Some(st_s) = active_slots[si].as_mut() {
                                        let nt = if let Some(ref mut jg) = st_s.json_guide {
                                            let mut cands = Vec::with_capacity(16 * tp_size);
                                            for kr in 0..tp_size {
                                                for tk in 0..16 {
                                                    let p = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                                    let v = f32::from_bits((p >> 32) as u32);
                                                    let id = (p & 0xFFFF_FFFF) as i32;
                                                    cands.push((id, v));
                                                }
                                            }
                                            let filtered = vocab_guide.filter_candidates(jg, &cands);
                                            let chosen = if !filtered.is_empty() {
                                                if st_s.sampling.is_greedy() {
                                                    filtered.iter().copied().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0
                                                } else {
                                                    sample_from_candidates(&filtered, &st_s.sampling, &mut st_s.rng_state)
                                                }
                                            } else {
                                                vocab_guide.fallback_token(jg)
                                            };
                                            vocab_guide.advance_token(jg, chosen);
                                            chosen
                                        } else if use_topk && !st_s.sampling.is_greedy() {
                                            let mut cands = Vec::with_capacity(16 * tp_size);
                                            for kr in 0..tp_size {
                                                for tk in 0..16 {
                                                    let p = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                                    let v = f32::from_bits((p >> 32) as u32);
                                                    let id = (p & 0xFFFF_FFFF) as i32;
                                                    cands.push((id, v));
                                                }
                                            }
                                            sample_from_candidates(&cands, &st_s.sampling, &mut st_s.rng_state)
                                        } else if use_topk {
                                            let mut bv = -1e30f32; let mut best = 0i32;
                                            for kr in 0..tp_size {
                                                let p = topk_slots[bi][kr][0].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                if v > bv { bv = v; best = id; }
                                            }
                                            best
                                        } else {
                                            let mut bv = -1e30f32; let mut best = 0i32;
                                            for k in 0..tp_size {
                                                let p = argmax_slots[bi][k].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                if v > bv { bv = v; best = id; }
                                            }
                                            best
                                        };
                                        st_s.pos += 1;
                                        st_s.spec_stats.record_decode_step();
                                        st_s.has_last_hyper = true;
                                        let nt = if let Some(tb) = &mut st_s.think_budget { tb.filter(nt).0 } else { nt };
                                        let is_eos = nt as i64 == EOS_ID || nt == 248046;
                                        if is_eos {
                                            let _ = st_s.tx.send(TokEvent::Done {
                                                finish_reason: "stop",
                                                prompt_tokens: st_s.prompt_tokens,
                                                completion_tokens: st_s.generated.len(),
                                                reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                spec_stats: st_s.spec_stats,
                                            });
                                            remove_slot = true;
                                        } else {
                                            st_s.generated.push(nt);
                                            observe_tok(&mut st_s.in_thinking, &mut st_s.answer_tokens, &mut st_s.think_tokens, nt);
                                            st_s.cur_tok = nt as i64;
                                            st_s.suffix_hist.push(nt as i64);
                                            let mut hit_stop = false;
                                            if st_s.stop_strs.is_empty() {
                                                let chunk = tok.decode(&st_s.generated[st_s.emitted_tok_idx..], false);
                                                if !chunk.is_empty() && !chunk.ends_with('\u{FFFD}') {
                                                    st_s.emitted_bytes += chunk.len();
                                                    st_s.emitted_tok_idx = st_s.generated.len();
                                                    if st_s.tx.send(TokEvent::Delta(chunk)).is_err() { remove_slot = true; }
                                                }
                                            } else {
                                                let mut out_txt = tok.decode(&st_s.generated, false);
                                                for stp in &st_s.stop_strs {
                                                    if !stp.is_empty() {
                                                        if let Some(idx) = out_txt.find(stp) { out_txt.truncate(idx); hit_stop = true; }
                                                    }
                                                }
                                                let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                                if safe_end > st_s.emitted_bytes {
                                                    if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() { remove_slot = true; }
                                                    st_s.emitted_bytes = safe_end;
                                                }
                                            }
                                            if !remove_slot && hit_stop {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "stop",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                remove_slot = true;
                                            } else if !remove_slot && (hit_max_new(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref()) || st_s.pos + 1 >= max_seq) {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "length",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                remove_slot = true;
                                            }
                                        }
                                    }
                                    if remove_slot {
                                        active_slots[si] = None;
                                        let mut pt = shared_page_table.lock().unwrap();
                                        kv_pool.free_slot(si, &mut pt);
                                        kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                        mark_pt_dirty();
                                    }
                                }
                                active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                            }
                        }
                        StepCmd::DecodeMtp { slot, pos, cur_tok, ple_prev2, suf_drafts, max_k, sampling, draft_seed, guided } => {
                            cache_step_stats.set((0, 0));
                            let vscr = verify_scratch.as_ref().unwrap();
                            let step_use_df = use_dflash2 && suf_drafts.is_none();
                            let step_df_needs_mtp = step_use_df && df_state.as_ref().map(|d| d.has_t1).unwrap_or(true);
                            let mtp_k: usize = if let Some(ref sv) = suf_drafts { sv.len().max(1).min(mtp_vm_cap.saturating_sub(1)) } else if step_use_df { max_k.min(df_c1_max_k).min(mtp_vm_cap.saturating_sub(1)) } else if use_adaptive_k && mtp_k_max >= 2 { adaptive_k.current_k.min(max_k) } else { max_k };
                            let mtp_vm: usize = 1 + mtp_k;
                            if let Some(ref mtp) = srv_mtp {
                                if mtp_kv_owner != Some(slot) || mtp_kv_pos + mtp_vm >= mtp.max_kv {
                                    mtp_kv_owner = Some(slot);
                                    mtp_kv_pos = 0;
                                }
                            }
                            let mut run_mtp_step_srv = |mtp: &SrvMtpWeights, tok_id: i64, d_in_h: *const c_void, mpos: usize, do_sample: bool, ar_s: &mut u32| -> i32 {
                                let idx = (tok_id as usize).min(VOCAB - 1);
                                let emb = &embed_host[idx * H..(idx + 1) * H];
                                let b0 = (*ar_s & 1) as i32;
                                let b1 = b0 ^ 1;
                                let gkey = (do_sample, b0);
                                let mpos_i = mpos as i32;
                                unsafe {
                                    v100_sm70_memcpy_h2d(mtp.d_e, emb.as_ptr() as *const c_void, H * 2, st);
                                    v100_sm70_memcpy_d2d(d_mtp_in_h, d_in_h, HC_H * 2, st);
                                    v100_sm70_memcpy_h2d(d_mtp_pos as *mut c_void, &mpos_i as *const i32 as *const c_void, 4, st);
                                }
                                let mut ran_dg = false;
                                if use_serve_graph && mtp_draft_warmed.contains(&gkey) {
                                    if !mtp_draft_graphs.contains_key(&gkey) {
                                        let ar_b0 = if b0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                        let ar_b1 = if b1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                        let mut exec: *mut c_void = std::ptr::null_mut();
                                        let cap_ok = unsafe {
                                            if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(mtp.d_e, mtp.norm_emb, mtp.d_en, 1, 1, H as i32, RMS_EPS, st);
                                                v100_sm70_w8a16_linear_f16(mtp.d_en, mtp.fc_emb.i8p, mtp.fc_emb.sc, mtp.d_ef, 1, H as i32, H as i32, st);
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_mtp_in_h, mtp.norm_hid, mtp.d_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                                                v100_sm70_w8a16_linear_f16(mtp.d_hn, mtp.fc_hid.i8p, mtp.fc_hid.sc, mtp.d_hf, HC as i32, H as i32, H as i32, st);
                                                v100_sm70_qwen4_mtp_add_embed_f16(mtp.d_hf, mtp.d_ef, d_hyper, H as i32, st);
                                                run_hc_mix(&mtp.attn_hc, 1, true);
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, mtp.gqa.q_proj.i8p, mtp.gqa.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, 1, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                                    d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, 1, d_mtp_pos,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
                                                    d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, d_gqa_out,
                                                    1, d_mtp_pos, gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                    GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                );
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, mtp.gqa.o_proj.i8p, mtp.gqa.o_proj.sc, ar_b0, 1, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_b0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, 1, b0, -1, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&mtp.mlp_hc, 1, true);
                                                v100_sm70_w8a16_router_topk256_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_topk_ids, d_topk_w, 1, H as i32, st);
                                                v100_sm70_w4a8_g128_moe_ep4_f16(d_mixed, mtp.gate_qw, mtp.gate_sc, mtp.up_qw, mtp.up_sc, mtp.down_qw, mtp.down_sc, d_topk_ids, d_topk_w, ar_b1, 1, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st);
                                                v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, mtp.sh_u.i8p, mtp.sh_u.sc, mtp.sh_gs, d_sh_g, d_sh_gs, 1, shared_inter_rank as i32, H as i32, st);
                                                v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_gs, ar_b1, 1, H as i32, shared_inter_rank as i32, st);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_b1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, 1, b1, -1, r as i32, tp_size as i32, st,
                                                );
                                                if do_sample {
                                                    run_hc_mix(&mtp.final_hc, 1, false);
                                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, 1, vocab_rank as i32, H as i32, st);
                                                    v100_sm70_argmax_batch_f16(d_logits, 1, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                                }
                                                v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                            } else { false }
                                        };
                                        mtp_draft_graphs.insert(gkey, if cap_ok { Some(exec) } else { None });
                                    }
                                    if let Some(Some(exec)) = mtp_draft_graphs.get(&gkey).copied() {
                                        unsafe {
                                            v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, ar_s as *const u32 as *const c_void, 4, st);
                                            v100_sm70_q4_graph_launch(exec, st);
                                        }
                                        *ar_s = (*ar_s).wrapping_add(2);
                                        ran_dg = true;
                                    }
                                }
                                if !ran_dg {
                                    unsafe {
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(mtp.d_e, mtp.norm_emb, mtp.d_en, 1, 1, H as i32, RMS_EPS, st);
                                        v100_sm70_w8a16_linear_f16(mtp.d_en, mtp.fc_emb.i8p, mtp.fc_emb.sc, mtp.d_ef, 1, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_mtp_in_h, mtp.norm_hid, mtp.d_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_w8a16_linear_f16(mtp.d_hn, mtp.fc_hid.i8p, mtp.fc_hid.sc, mtp.d_hf, HC as i32, H as i32, H as i32, st);
                                        v100_sm70_qwen4_mtp_add_embed_f16(mtp.d_hf, mtp.d_ef, d_hyper, H as i32, st);
                                        run_hc_mix(&mtp.attn_hc, 1, true);
                                        let ar_in = cur_ar_src(*ar_s);
                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, mtp.gqa.q_proj.i8p, mtp.gqa.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, 1, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                            d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, 1, mpos_i,
                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                        );
                                        v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                                            d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, d_gqa_out,
                                            1, mpos_i, gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                            GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_w8a16_linear_f16(d_gqa_out, mtp.gqa.o_proj.i8p, mtp.gqa.o_proj.sc, ar_in, 1, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                                        run_hc_mix(&mtp.mlp_hc, 1, true);
                                        let ar_b1 = cur_ar_src(*ar_s);
                                        v100_sm70_w8a16_router_topk256_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_topk_ids, d_topk_w, 1, H as i32, st);
                                        v100_sm70_w4a8_g128_moe_ep4_f16(d_mixed, mtp.gate_qw, mtp.gate_sc, mtp.up_qw, mtp.up_sc, mtp.down_qw, mtp.down_sc, d_topk_ids, d_topk_w, ar_b1, 1, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st);
                                        v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, mtp.sh_u.i8p, mtp.sh_u.sc, mtp.sh_gs, d_sh_g, d_sh_gs, 1, shared_inter_rank as i32, H as i32, st);
                                        v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_gs, ar_b1, 1, H as i32, shared_inter_rank as i32, st);
                                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                                        if do_sample {
                                            run_hc_mix(&mtp.final_hc, 1, false);
                                            v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, 1, vocab_rank as i32, H as i32, st);
                                            v100_sm70_argmax_batch_f16(d_logits, 1, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                        }
                                    }
                                    mtp_draft_warmed.insert(gkey);
                                }
                                if do_sample {
                                    let mut loc_id: i32 = 0;
                                    let mut loc_val: f32 = -1e30;
                                    unsafe {
                                        v100_sm70_memcpy_d2h(&mut loc_id as *mut i32 as *mut c_void, d_arg_id as *const c_void, 4, st);
                                        v100_sm70_memcpy_d2h(&mut loc_val as *mut f32 as *mut c_void, d_arg_val as *const c_void, 4, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                    let gid = (r * vocab_rank) as u32 + (loc_id as u32);
                                    argmax_slots[0][r].store(((loc_val.to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    bar.wait();
                                    let mut bv = -1e30f32; let mut best = 0i32;
                                    for k in 0..tp_size {
                                        let pv = argmax_slots[0][k].load(Ordering::Acquire);
                                        let v = f32::from_bits((pv >> 32) as u32);
                                        let id = (pv & 0xFFFF_FFFF) as i32;
                                        if v > bv { bv = v; best = id; }
                                    }
                                    best
                                } else { 0 }
                            };
                            let used_suf = suf_drafts.is_some();
                            let drafts: Vec<i64> = if let Some(sv) = suf_drafts {
                                sv
                            } else if step_use_df {
                                let t1: i64 = if step_df_needs_mtp {
                                    let slot_last_h = unsafe { (d_last_hyper_slots as *const u8).add(slot * HC_H * 2) as *const c_void };
                                    run_mtp_step_srv(srv_mtp.as_ref().unwrap(), cur_tok, slot_last_h, mtp_kv_pos, true, &mut ar_step) as i64
                                } else { 0 };
                                if r == 0 { if let Some(ref df) = df_state {
                                    let df_k_max = mtp_k.min(df.block_size - 1);
                                    if active_slots[slot].as_ref().map(|s| s.spec_stats.spec_steps == 0).unwrap_or(false) {
                                        c1_df_ema_acc[slot] = 6.0;
                                        c1_df_steps[slot] = 0;
                                    }
                                    let c1_k_lim: usize = if is_sm60 && df_trunc_blk && !guided && c1_df_steps[slot] >= 3 && c1_df_ema_acc[slot] < 2.8 {
                                        df_k_max.min(3)
                                    } else {
                                        df_k_max
                                    };
                                    let b_eff: usize = if df_trunc_blk {
                                        if c1_k_lim + 1 <= 4 { 4 } else if c1_k_lim + 1 <= 8 { 8 } else { df.block_size }
                                    } else {
                                        df.block_size
                                    }.min(df.block_size);
                                    let m_pred_slot = b_eff - df.pred_start;
                                    let m_pred_run = if df.has_t1 { c1_k_lim.saturating_sub(1).min(m_pred_slot) } else { c1_k_lim.min(m_pred_slot) };
                                    let has_ctx = df_slot_ctx_start[slot] <= pos && df_slot_ctx_end[slot] > df_slot_ctx_start[slot];
                                    let lo = if has_ctx { df_slot_ctx_start[slot].max(pos.saturating_sub(DF_MAX_CTX - 1)) } else { pos };
                                    let c_len = if has_ctx { df_slot_ctx_end[slot].min(pos).saturating_sub(lo) } else { 0 };
                                    let mut h_in = Vec::with_capacity(b_eff * H);
                                    let cidx = (cur_tok as usize).min(VOCAB - 1);
                                    h_in.extend_from_slice(&embed_host[cidx * H..(cidx + 1) * H]);
                                    let midx = (DF_MASK_ID as usize).min(VOCAB - 1);
                                    if df.has_t1 {
                                        let t1idx = (t1 as usize).min(VOCAB - 1);
                                        h_in.extend_from_slice(&embed_host[t1idx * H..(t1idx + 1) * H]);
                                        for _ in 2..b_eff { h_in.extend_from_slice(&embed_host[midx * H..(midx + 1) * H]); }
                                    } else {
                                        for _ in 1..b_eff { h_in.extend_from_slice(&embed_host[midx * H..(midx + 1) * H]); }
                                    }
                                    let mut top_v = vec![0.0f32; m_pred_slot * 16];
                                    let mut top_i = vec![0i32; m_pred_slot * 16];
                                    let mut hp_u16 = vec![0u16; m_pred_slot * 256];
                                    let meta_h: [i32; 4] = [slot as i32, pos as i32, c_len as i32, lo as i32];
                                    unsafe {
                                        if df.has_t1 { v100_sm70_memcpy_d2d(df.d_mtp_hid_save, d_mixed, H * 2, st); }
                                        v100_sm70_memcpy_h2d(df.d_meta as *mut c_void, meta_h.as_ptr() as *const c_void, 16, st);
                                        v100_sm70_memcpy_h2d(df.d_h, h_in.as_ptr() as *const c_void, b_eff * H * 2, st);
                                    }
                                    let gkey_df = (1usize, b_eff, m_pred_slot);
                                    let mut ran_df_g = false;
                                    if use_serve_graph && *bdf_graph_warmed.get(&gkey_df).unwrap_or(&0) >= 2 {
                                        if !bdf_graphs.contains_key(&gkey_df) {
                                            let mut exec: *mut c_void = std::ptr::null_mut();
                                            let cap_ok = if bdf_graphs.len() < 64 && unsafe { v100_sm70_mem_free_mb() } >= 128 {
                                                unsafe {
                                                    if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                        run_bdf_body(df, 1, b_eff, m_pred_slot);
                                                        v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                                    } else { false }
                                                }
                                            } else { false };
                                            bdf_graphs.insert(gkey_df, if cap_ok { Some(exec) } else { None });
                                        }
                                        if let Some(Some(exec)) = bdf_graphs.get(&gkey_df).copied() {
                                            unsafe { v100_sm70_q4_graph_launch(exec, st); }
                                            ran_df_g = true;
                                        }
                                    }
                                    if !ran_df_g {
                                        run_bdf_body(df, 1, b_eff, m_pred_slot);
                                        if use_serve_graph { *bdf_graph_warmed.entry(gkey_df).or_insert(0) += 1; }
                                    }
                                    unsafe {
                                        v100_sm70_memcpy_d2h(top_v.as_mut_ptr() as *mut c_void, df.d_top_v as *const c_void, m_pred_slot * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(top_i.as_mut_ptr() as *mut c_void, df.d_top_i as *const c_void, m_pred_slot * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(hp_u16.as_mut_ptr() as *mut c_void, df.d_hp, m_pred_slot * 256 * 2, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                    let mut hp = [0.0f32; 16 * 256];
                                    for i in 0..(m_pred_run * 256) { hp[i] = f16_to_f32(hp_u16[i]); }
                                    let mut jg_draft: Option<JsonGuideState> = if guided {
                                        active_slots[slot].as_ref().and_then(|s| s.json_guide.clone())
                                    } else {
                                        None
                                    };
                                    let mut pred = cidx;
                                    let mut path = Vec::with_capacity(df_k_max);
                                    let mut q_dists: Vec<Vec<(i32, f32)>> = if !sampling.is_greedy() { Vec::with_capacity(df_k_max) } else { Vec::new() };
                                    let mut d_rng = draft_seed;
                                    let mut stop_draft_eos = false;
                                    if df.has_t1 {
                                        let t1_eff: i32 = if let Some(ref mut jg) = jg_draft {
                                            let cand_t1 = t1 as i32;
                                            let eff = if vocab_guide.allows_token(jg, cand_t1) { cand_t1 } else { vocab_guide.fallback_token(jg) };
                                            vocab_guide.advance_token(jg, eff);
                                            if eff as i64 == EOS_ID || eff == 248046 { stop_draft_eos = true; }
                                            eff
                                        } else {
                                            t1 as i32
                                        };
                                        pred = (t1_eff.max(0) as usize).min(VOCAB - 1);
                                        path.push(t1_eff as i64);
                                    }
                                    let mut surv = 1.0f32;
                                    let mut surv_cut: Option<usize> = None;
                                    let need_prob = df_surv_thresh > 0.0 || df_conf_thresh > 0.0;
                                    for i in 0..m_pred_run {
                                        if stop_draft_eos { break; }
                                        let a_row = &df.sel_a[pred * 256..(pred + 1) * 256];
                                        let hp_row = &hp[i * 256..(i + 1) * 256];
                                        let mut ah = [0.0f32; 256];
                                        for d in 0..256 {
                                            ah[d] = f32::from_bits((a_row[d] as u32) << 16) * hp_row[d];
                                        }
                                        let mut scs = [-1e30f32; 16];
                                        let mut best_sc = -1e30f32;
                                        let mut best_id = top_i[i * 16];
                                        let mut has_allowed = false;
                                        let mut cand16: Vec<(i32, f32)> = if !sampling.is_greedy() || jg_draft.is_some() { Vec::with_capacity(16) } else { Vec::new() };
                                        for j in 0..16 {
                                            let unary = top_v[i * 16 + j];
                                            let cid = top_i[i * 16 + j];
                                            if cid < 0 || (cid as usize) >= VOCAB { continue; }
                                            if let Some(ref jg) = jg_draft {
                                                if !vocab_guide.allows_token(jg, cid) { continue; }
                                            }
                                            let b_row = &df.sel_b[(cid as usize) * 256..(cid as usize + 1) * 256];
                                            let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                            let mut d = 0usize;
                                            while d < 256 {
                                                d0 += f32::from_bits((b_row[d] as u32) << 16) * ah[d];
                                                d1 += f32::from_bits((b_row[d + 1] as u32) << 16) * ah[d + 1];
                                                d2 += f32::from_bits((b_row[d + 2] as u32) << 16) * ah[d + 2];
                                                d3 += f32::from_bits((b_row[d + 3] as u32) << 16) * ah[d + 3];
                                                d += 4;
                                            }
                                            let sc = unary + (d0 + d1) + (d2 + d3);
                                            scs[j] = sc;
                                            if !sampling.is_greedy() || jg_draft.is_some() { cand16.push((cid, sc)); }
                                            if !has_allowed || sc > best_sc { best_sc = sc; best_id = cid; has_allowed = true; }
                                        }
                                        if let Some(ref jg) = jg_draft {
                                            if !has_allowed {
                                                best_id = vocab_guide.fallback_token(jg);
                                                best_sc = 0.0;
                                                cand16.push((best_id, 0.0));
                                            }
                                        }
                                        if need_prob && jg_draft.is_none() {
                                            let mut sum_e = 0.0f32;
                                            for j in 0..16 {
                                                if scs[j] > -1e20 { sum_e += (scs[j] - best_sc).exp(); }
                                            }
                                            let best_p = 1.0f32 / sum_e.max(1.0);
                                            let step_p = if sampling.is_greedy() || is_sm60 { best_p } else { best_p.sqrt() };
                                            if df_surv_thresh > 0.0 {
                                                surv *= step_p;
                                                if surv_cut.is_none() && !path.is_empty() && surv < df_surv_thresh {
                                                    surv_cut = Some(path.len());
                                                    if !df_bucket { break; }
                                                }
                                            } else if df_conf_thresh > 0.0 && !path.is_empty() && step_p < df_conf_thresh {
                                                break;
                                            }
                                        }
                                        let chosen_id = if sampling.is_greedy() {
                                            best_id
                                        } else {
                                            let q_i = build_candidate_dist(&cand16, &sampling);
                                            let tok = sample_from_dist(&q_i, &mut d_rng);
                                            q_dists.push(q_i);
                                            tok
                                        };
                                        if let Some(ref mut jg) = jg_draft {
                                            vocab_guide.advance_token(jg, chosen_id);
                                            if chosen_id as i64 == EOS_ID || chosen_id == 248046 {
                                                stop_draft_eos = true;
                                            }
                                        }
                                        pred = (chosen_id.max(0) as usize).min(VOCAB - 1);
                                        path.push(chosen_id as i64);
                                        if df_bucket {
                                            if let Some(cut) = surv_cut {
                                                let target_k = if is_sm60 && df_c1_max_k <= 7 {
                                                    if cut <= 2 { 2 } else if cut <= 3 { 3 } else if cut <= 5 { 5 } else { c1_k_lim }
                                                } else {
                                                    if cut <= 3 { 3 } else if cut <= 7 { 7 } else if cut <= 11 { 11 } else { c1_k_lim }
                                                };
                                                let lim = target_k.min(c1_k_lim);
                                                if path.len() >= lim {
                                                    path.truncate(lim);
                                                    if !q_dists.is_empty() { q_dists.truncate(lim); }
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    let min_bk = if is_sm60 && df_c1_max_k <= 7 { 2 } else { 3 };
                                    if df_bucket && surv_cut.is_some() && path.len() > min_bk {
                                        let cut = surv_cut.unwrap();
                                        let target_k = if is_sm60 && df_c1_max_k <= 7 {
                                            if cut <= 2 { 2 } else if cut <= 3 { 3 } else if cut <= 5 { 5 } else { c1_k_lim }
                                        } else {
                                            if cut <= 3 { 3 } else if cut <= 7 { 7 } else if cut <= 11 { 11 } else { c1_k_lim }
                                        };
                                        if path.len() > target_k {
                                            path.truncate(target_k);
                                            if !q_dists.is_empty() { q_dists.truncate(target_k); }
                                        }
                                    }
                                    *df_drafts_shared.lock().unwrap() = path;
                                    if !sampling.is_greedy() { *df_draft_dists_shared.lock().unwrap() = q_dists; }
                                } }
                                bar.wait();
                                df_drafts_shared.lock().unwrap().clone()
                            } else {
                                let mut dv = Vec::with_capacity(mtp_k);
                                let mut d_tok = cur_tok;
                                let slot_last_h = unsafe { (d_last_hyper_slots as *const u8).add(slot * HC_H * 2) as *const c_void };
                                for k in 0..mtp_k {
                                    let in_h = if k == 0 { slot_last_h } else { d_hyper as *const c_void };
                                    let dt = run_mtp_step_srv(srv_mtp.as_ref().unwrap(), d_tok, in_h, mtp_kv_pos + k, true, &mut ar_step);
                                    dv.push(dt as i64);
                                    d_tok = dt as i64;
                                }
                                dv
                            };
                            let mtp_k: usize = drafts.len().max(1);
                            let mtp_vm: usize = 1 + mtp_k;
                            let mtp_vmi: i32 = mtp_vm as i32;
                            let ple_st_bytes = 9 * HC_H * 2;
                            let gdn_c_bytes = 3 * gdn_conv_ch_rank * 2;
                            let gdn_r_bytes = gdn_nvh_rank * 128 * 128 * 4;
                            let slot_ple_ptr = unsafe { (d_ple_conv_st as *mut u8).add(slot * ple_st_bytes) as *mut c_void };
                            let c1_ro_gdn = bmtp_state.is_some() && mtp_vm <= bmtp_max_m;
                            unsafe {
                                if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                    let slot_i32 = slot as i32;
                                    v100_sm70_memcpy_h2d(bmtp.d_slot_c as *mut c_void, &slot_i32 as *const i32 as *const c_void, 4, st);
                                } else {
                                    v100_sm70_memcpy_d2d(vscr.d_ple_conv, slot_ple_ptr, ple_st_bytes, st);
                                    v100_sm70_batch_copy_slot_u4(d_mtp_conv_ptrs as *const *mut c_void, d_gdn_conv_ptrs as *const *mut c_void, 30, gdn_c_bytes as i32, 0, slot as i32, st);
                                    v100_sm70_batch_copy_slot_u4(d_mtp_rec_ptrs as *const *mut c_void, d_gdn_rec_ptrs as *const *mut c_void, 30, gdn_r_bytes as i32, 0, slot as i32, st);
                                }
                            }
                            let mut cand = Vec::with_capacity(mtp_vm);
                            cand.push(cur_tok);
                            cand.extend_from_slice(&drafts);
                            let mut h_emb = Vec::with_capacity(mtp_vm * H);
                            for &tid in &cand {
                                let idx = (tid as usize).min(VOCAB - 1);
                                h_emb.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                            }
                            let mut ple_p2_work = ple_prev2;
                            let h_ple = ple_host.lookup_sequence(&mut ple_p2_work, &cand).unwrap_or_else(|_| vec![0u16; mtp_vm * H]);
                            let slots_v: Vec<i32> = vec![slot as i32; mtp_vm];
                            let pos_v: Vec<i32> = (0..mtp_vm).map(|k| (pos + k) as i32).collect();
                            unsafe {
                                v100_sm70_memcpy_h2d(d_slot_ids as *mut c_void, slots_v.as_ptr() as *const c_void, mtp_vm * 4, st);
                                v100_sm70_memcpy_h2d(d_pos_arr as *mut c_void, pos_v.as_ptr() as *const c_void, mtp_vm * 4, st);
                                v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, mtp_vm * H * 2, st);
                                v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, mtp_vm * H * 2, st);
                            }
                            let bank0 = (ar_step & 1) as i32;
                            let bank1 = bank0 ^ 1;
                            let need_topk = mtp_use_relax || !sampling.is_greedy() || guided;
                            let mut ran_vg = false;
                            let vg_key = (mtp_k, bank0, need_topk); if use_serve_graph && mtp_vm <= GQA_SPLITK_MAX_M && mtp_verify_warmed.contains(&vg_key) {
                                if !mtp_verify_graphs.contains_key(&vg_key) {
                                    let ar_buf0 = if bank0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let ar_buf1 = if bank1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let mut exec: *mut c_void = std::ptr::null_mut();
                                    let cap_ok = unsafe {
                                        if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                            v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mtp_vmi, HC as i32, H as i32, st);
                                            let mut gi = 0usize; let mut qi = 0usize;
                                            for l in 0..NUM_LAYERS {
                                                let lg = &layers[l];
                                                if let Some(ple) = &lg.ple {
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, mtp_vmi, HC_H as i32, H as i32, st);
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, mtp_vmi, H as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, mtp_vmi, HC as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                                    if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                                        v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, bmtp.d_slot_c, 1, mtp_vmi, HC_H as i32, st);
                                                    } else {
                                                        v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, vscr.d_ple_conv, ple.conv1d, d_hyper, mtp_vmi, HC_H as i32, 1, st);
                                                    }
                                                }
                                                run_hc_mix(&lg.attn_hc, mtp_vmi, true);
                                                if let Some(ref df) = df_state {
                                                    if l == 20 || l == 24 || l == 28 || l == 32 || l == 36 {
                                                        let tidx = (l - 20) / 4;
                                                        v100_sm70_df_tap_copy_f16(d_mixed, df.d_tap, mtp_vmi, tidx as i32, H as i32, st);
                                                    }
                                                }
                                                match &lg.attn {
                                                    SrvW8Attn::Gdn(g) => {
                                                        if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                                            v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mtp_vmi, H as i32, st);
                                                            v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mtp_vmi, gdn_nvh_rank as i32, H as i32, st);
                                                            v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, 1, mtp_vmi, gdn_conv_ch_rank as i32, st);
                                                            v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, 1, mtp_vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                        } else {
                                                            v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, vscr.saved_qkv[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mtp_vmi, H as i32, st);
                                                            v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, vscr.saved_dec[gi], vscr.saved_beta[gi], mtp_vmi, gdn_nvh_rank as i32, H as i32, st);
                                                            v100_sm70_gdn_conv1d_silu_prefill_f16(vscr.saved_qkv[gi], vscr.gdn_conv[gi], g.conv1d, d_qkv_out, mtp_vmi, gdn_conv_ch_rank as i32, st);
                                                            v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, vscr.saved_dec[gi], vscr.saved_beta[gi], g.norm_w, vscr.gdn_rec[gi], d_gdn_out, mtp_vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mtp_vmi, H as i32, gdn_z_rank as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp_vmi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mtp_vmi, max_pages_per_slot as i32,
                                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mtp_vmi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mtp_vmi, bank0, ((l & 1) * 2) as i32, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mtp_vmi, true);
                                                run_moe(l, &lg.moe, mtp_vm, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mtp_vmi, bank1, ((l & 1) * 2 + 1) as i32, r as i32, tp_size as i32, st,
                                                );
                                            }
                                            v100_sm70_memcpy_d2d(vscr.d_verify_hyper, d_hyper, mtp_vm * HC_H * 2, st);
                                            run_hc_mix(&final_hc, mtp_vmi, false);
                                            v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mtp_vmi, vocab_rank as i32, H as i32, st);
                                            if need_topk {
                                                v100_sm70_topk16_batch_f16(d_logits, mtp_vmi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                            } else {
                                                v100_sm70_argmax_batch_f16(d_logits, mtp_vmi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                            }
                                            v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                        } else { false }
                                    };
                                    mtp_verify_graphs.insert(vg_key, if cap_ok { Some(exec) } else { None });
                                }
                                if let Some(Some(exec)) = mtp_verify_graphs.get(&vg_key).copied() {
                                    unsafe {
                                        v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, &ar_step as *const u32 as *const c_void, 4, st);
                                        v100_sm70_q4_graph_launch(exec, st);
                                    }
                                    ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                                    ran_vg = true;
                                }
                            }
                            if !ran_vg {
                                if use_serve_graph && mtp_vm <= GQA_SPLITK_MAX_M {
                                    mtp_verify_warmed.insert((mtp_k, bank0, need_topk));
                                }
                                unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mtp_vmi, HC as i32, H as i32, st); }
                                let mut gi = 0usize; let mut qi = 0usize;
                                for l in 0..NUM_LAYERS {
                                    let lg = &layers[l];
                                    if let Some(ple) = &lg.ple {
                                        unsafe {
                                            v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, mtp_vmi, HC_H as i32, H as i32, st);
                                            v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, mtp_vmi, H as i32, H as i32, st);
                                            v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                            v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                            v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, mtp_vmi, HC as i32, H as i32, st);
                                            v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, mtp_vmi, HC as i32, H as i32, RMS_EPS, st);
                                            if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                                v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, bmtp.d_slot_c, 1, mtp_vmi, HC_H as i32, st);
                                            } else {
                                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, vscr.d_ple_conv, ple.conv1d, d_hyper, mtp_vmi, HC_H as i32, 1, st);
                                            }
                                        }
                                    }
                                    run_hc_mix(&lg.attn_hc, mtp_vmi, true);
                                    if let Some(ref df) = df_state {
                                        if l == 20 || l == 24 || l == 28 || l == 32 || l == 36 {
                                            let tidx = (l - 20) / 4;
                                            unsafe { v100_sm70_df_tap_copy_f16(d_mixed, df.d_tap, mtp_vmi, tidx as i32, H as i32, st); }
                                        }
                                    }
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                                    v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mtp_vmi, H as i32, st);
                                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mtp_vmi, gdn_nvh_rank as i32, H as i32, st);
                                                    v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, 1, mtp_vmi, gdn_conv_ch_rank as i32, st);
                                                    v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, 1, mtp_vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                } else {
                                                    v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, vscr.saved_qkv[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mtp_vmi, H as i32, st);
                                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, vscr.saved_dec[gi], vscr.saved_beta[gi], mtp_vmi, gdn_nvh_rank as i32, H as i32, st);
                                                    v100_sm70_gdn_conv1d_silu_prefill_f16(vscr.saved_qkv[gi], vscr.gdn_conv[gi], g.conv1d, d_qkv_out, mtp_vmi, gdn_conv_ch_rank as i32, st);
                                                    v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, vscr.saved_dec[gi], vscr.saved_beta[gi], g.norm_w, vscr.gdn_rec[gi], d_gdn_out, mtp_vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mtp_vmi, H as i32, gdn_z_rank as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp_vmi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mtp_vmi, max_pages_per_slot as i32,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                if use_gqa_splitk {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mtp_vmi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mtp_vmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mtp_vmi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mtp_vmi, true);
                                    let moe_in = cur_ar_src(ar_step);
                                    run_moe(l, &lg.moe, mtp_vm, moe_in);
                                    do_allreduce(mtp_vmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mtp_vmi, HC as i32, H as i32, st); }
                                }
                                unsafe { v100_sm70_memcpy_d2d(vscr.d_verify_hyper, d_hyper, mtp_vm * HC_H * 2, st); }
                                run_hc_mix(&final_hc, mtp_vmi, false);
                                unsafe {
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mtp_vmi, vocab_rank as i32, H as i32, st);
                                    if need_topk {
                                        v100_sm70_topk16_batch_f16(d_logits, mtp_vmi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                    } else {
                                        v100_sm70_argmax_batch_f16(d_logits, mtp_vmi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                }
                            }
                            let (n_accept, bonus): (usize, i32) = if guided || !sampling.is_greedy() {
                                let mut loc_tids = vec![0i32; mtp_vm * 16];
                                let mut loc_tvals = vec![-1e30f32; mtp_vm * 16];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_tids.as_mut_ptr() as *mut c_void, d_topk_id as *const c_void, mtp_vm * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(loc_tvals.as_mut_ptr() as *mut c_void, d_topk_val as *const c_void, mtp_vm * 16 * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..mtp_vm {
                                    for tk in 0..16 {
                                        let gid = (r * vocab_rank) as u32 + (loc_tids[bi * 16 + tk] as u32);
                                        topk_slots[bi][r][tk].store(((loc_tvals[bi * 16 + tk].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    }
                                }
                                bar.wait();
                                if r == 0 {
                                    let (na, b_tok) = if guided && sampling.is_greedy() {
                                        let mut jg_ver = active_slots[slot].as_ref().unwrap().json_guide.clone().unwrap();
                                        let mut na_acc = 0usize;
                                        let mut bonus_tok = EOS_ID as i32;
                                        for bi in 0..mtp_vm {
                                            let mut cands: Vec<(i32, f32)> = Vec::with_capacity(16 * tp_size);
                                            for kr in 0..tp_size {
                                                for tk in 0..16 {
                                                    let pv = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                                    cands.push(((pv & 0xFFFF_FFFF) as i32, f32::from_bits((pv >> 32) as u32)));
                                                }
                                            }
                                            let filtered = vocab_guide.filter_candidates(&jg_ver, &cands);
                                            let target_tok = if !filtered.is_empty() {
                                                filtered.iter().copied().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0
                                            } else {
                                                vocab_guide.fallback_token(&jg_ver)
                                            };
                                            if bi < mtp_k && target_tok as i64 == drafts[bi] {
                                                vocab_guide.advance_token(&mut jg_ver, target_tok);
                                                na_acc += 1;
                                            } else {
                                                bonus_tok = target_tok;
                                                break;
                                            }
                                        }
                                        (na_acc, bonus_tok)
                                    } else {
                                        let mut jg_ver_opt = if guided {
                                            active_slots[slot].as_ref().and_then(|s| s.json_guide.clone())
                                        } else {
                                            None
                                        };
                                        let mut target_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(mtp_vm);
                                        for bi in 0..mtp_vm {
                                            let mut cands: Vec<(i32, f32)> = Vec::with_capacity(16 * tp_size);
                                            for kr in 0..tp_size {
                                                for tk in 0..16 {
                                                    let pv = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                                    cands.push(((pv & 0xFFFF_FFFF) as i32, f32::from_bits((pv >> 32) as u32)));
                                                }
                                            }
                                            if let Some(ref mut jg_ver) = jg_ver_opt {
                                                let filtered = vocab_guide.filter_candidates(jg_ver, &cands);
                                                let eff = if !filtered.is_empty() { filtered } else { vec![(vocab_guide.fallback_token(jg_ver), 0.0)] };
                                                target_dists.push(build_candidate_dist(&eff, &sampling));
                                                if bi < mtp_k {
                                                    vocab_guide.advance_token(jg_ver, drafts[bi] as i32);
                                                }
                                            } else {
                                                target_dists.push(build_candidate_dist(&cands, &sampling));
                                            }
                                        }
                                        let draft_dists = df_draft_dists_shared.lock().unwrap().clone();
                                        verify_speculative_sampling(
                                            &drafts, &draft_dists, &target_dists,
                                            &mut active_slots[slot].as_mut().unwrap().rng_state,
                                        )
                                    };
                                    spec_accept_slots[0].store(((na as u64) << 32) | ((b_tok as u32) as u64), Ordering::Release);
                                }
                                bar.wait();
                                let pk = spec_accept_slots[0].load(Ordering::Acquire);
                                ((pk >> 32) as usize, (pk & 0xFFFF_FFFF) as i32)
                            } else if mtp_use_relax {
                                let mut loc_tids = vec![0i32; mtp_vm * 16];
                                let mut loc_tvals = vec![-1e30f32; mtp_vm * 16];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_tids.as_mut_ptr() as *mut c_void, d_topk_id as *const c_void, mtp_vm * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(loc_tvals.as_mut_ptr() as *mut c_void, d_topk_val as *const c_void, mtp_vm * 16 * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..mtp_vm {
                                    for tk in 0..16 {
                                        let gid = (r * vocab_rank) as u32 + (loc_tids[bi * 16 + tk] as u32);
                                        topk_slots[bi][r][tk].store(((loc_tvals[bi * 16 + tk].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    }
                                }
                                bar.wait();
                                let mut all_ids: Vec<Vec<i32>> = Vec::with_capacity(mtp_vm);
                                let mut all_lgs: Vec<Vec<f32>> = Vec::with_capacity(mtp_vm);
                                for bi in 0..mtp_vm {
                                    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
                                    for kr in 0..tp_size {
                                        for tk in 0..16 {
                                            let pv = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                            cands.push(((pv & 0xFFFF_FFFF) as i32, f32::from_bits((pv >> 32) as u32)));
                                        }
                                    }
                                    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                                    all_ids.push(cands.iter().take(16).map(|x| x.0).collect());
                                    all_lgs.push(cands.iter().take(16).map(|x| x.1).collect());
                                }
                                let id_refs: Vec<&[i32]> = all_ids.iter().map(|v| v.as_slice()).collect();
                                let lg_refs: Vec<&[f32]> = all_lgs.iter().map(|v| v.as_slice()).collect();
                                let d_i32: Vec<i32> = drafts.iter().map(|&x| x as i32).collect();
                                let vres = verify_topk_sequence(&d_i32, &id_refs, &lg_refs, mtp_relax_cfg);
                                (vres.accepted_draft_count, *vres.emitted_tokens.last().unwrap())
                            } else {
                                let mut loc_ids = vec![0i32; mtp_vm];
                                let mut loc_vals = vec![-1e30f32; mtp_vm];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, mtp_vm * 4, st);
                                    v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, mtp_vm * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..mtp_vm {
                                    let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                                    argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                                bar.wait();
                                let mut target_outs = vec![0i32; mtp_vm];
                                for bi in 0..mtp_vm {
                                    let mut bv = -1e30f32; let mut best = 0i32;
                                    for k in 0..tp_size {
                                        let pv = argmax_slots[bi][k].load(Ordering::Acquire);
                                        let v = f32::from_bits((pv >> 32) as u32);
                                        let id = (pv & 0xFFFF_FFFF) as i32;
                                        if v > bv { bv = v; best = id; }
                                    }
                                    target_outs[bi] = best;
                                }
                                let mut na = 0usize;
                                while na < mtp_k && target_outs[na] as i64 == drafts[na] { na += 1; }
                                (na, target_outs[na])
                            };
                            unsafe {
                                if used_suf {
                                    v100_sm70_memcpy_d2d(d_mtp_in_h, (d_last_hyper_slots as *const u8).add(slot * HC_H * 2) as *const c_void, HC_H * 2, st);
                                }
                                v100_sm70_memcpy_d2d(
                                    (d_last_hyper_slots as *mut u8).add(slot * HC_H * 2) as *mut c_void,
                                    (vscr.d_verify_hyper as *const u8).add(n_accept * HC_H * 2) as *const c_void,
                                    HC_H * 2, st,
                                );
                                if let Some(ref bmtp) = bmtp_state.as_ref().filter(|_| c1_ro_gdn) {
                                    let keep_m = (n_accept + 1) as i32;
                                    v100_sm70_memcpy_h2d(bmtp.d_keep_k as *mut c_void, &keep_m as *const i32 as *const c_void, 4, st);
                                    v100_sm70_qwen4_ple_conv_commit_batch_f16(d_ple_gn, d_ple_conv_st, bmtp.d_slot_c, bmtp.d_keep_k, 1, mtp_vmi, HC_H as i32, st);
                                    v100_sm70_gdn_conv_commit_all30_f16(bmtp.d_saved_qkv_in_ptrs, d_gdn_conv_ptrs as *const *mut c_void, bmtp.d_slot_c, bmtp.d_keep_k, 1, mtp_vmi, gdn_conv_ch_rank as i32, 30, st);
                                    v100_sm70_gdn_rec_commit_all30_f16(bmtp.d_saved_qkv_out_ptrs, bmtp.d_saved_dec_ptrs, bmtp.d_saved_beta_ptrs, d_gdn_rec_ptrs as *const *mut f32, bmtp.d_slot_c, bmtp.d_keep_k, 1, mtp_vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, 30, st);
                                } else if n_accept == mtp_k {
                                    v100_sm70_memcpy_d2d(slot_ple_ptr, vscr.d_ple_conv, ple_st_bytes, st);
                                    v100_sm70_batch_copy_slot_u4(d_gdn_conv_ptrs as *const *mut c_void, d_mtp_conv_ptrs as *const *mut c_void, 30, gdn_c_bytes as i32, slot as i32, 0, st);
                                    v100_sm70_batch_copy_slot_u4(d_gdn_rec_ptrs as *const *mut c_void, d_mtp_rec_ptrs as *const *mut c_void, 30, gdn_r_bytes as i32, slot as i32, 0, st);
                                } else {
                                    let keep_m = (n_accept + 1) as i32;
                                    let rg_key = (slot, keep_m);
                                    let mut ran_rg = false;
                                    if use_serve_graph && gdn_restore_warmed.contains(&rg_key) {
                                        if !gdn_restore_graphs.contains_key(&rg_key) {
                                            let mut exec: *mut c_void = std::ptr::null_mut();
                                            let cap_ok = if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                if let Some(ple) = &layers[PLE_LAYER].ple {
                                                    v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, slot_ple_ptr, ple.conv1d, d_hyper, keep_m, HC_H as i32, 1, st);
                                                }
                                                let mut gi = 0usize;
                                                for l in 0..NUM_LAYERS {
                                                    if let SrvW8Attn::Gdn(g) = &layers[l].attn {
                                                        let dc = (gdn_conv_st[gi] as *mut u8).add(slot * gdn_c_bytes) as *mut c_void;
                                                        let dr = (gdn_rec_st[gi] as *mut u8).add(slot * gdn_r_bytes) as *mut f32;
                                                        v100_sm70_gdn_conv1d_silu_prefill_f16(vscr.saved_qkv[gi], dc, g.conv1d, d_qkv_out, keep_m, gdn_conv_ch_rank as i32, st);
                                                        v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, vscr.saved_dec[gi], vscr.saved_beta[gi], g.norm_w, dr, d_gdn_out, keep_m, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                        gi += 1;
                                                    }
                                                }
                                                v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                            } else { false };
                                            gdn_restore_graphs.insert(rg_key, if cap_ok { Some(exec) } else { None });
                                        }
                                        if let Some(Some(exec)) = gdn_restore_graphs.get(&rg_key).copied() {
                                            v100_sm70_q4_graph_launch(exec, st);
                                            ran_rg = true;
                                        }
                                    }
                                    if !ran_rg {
                                        if let Some(ple) = &layers[PLE_LAYER].ple {
                                            v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, slot_ple_ptr, ple.conv1d, d_hyper, keep_m, HC_H as i32, 1, st);
                                        }
                                        let mut gi = 0usize;
                                        for l in 0..NUM_LAYERS {
                                            if let SrvW8Attn::Gdn(g) = &layers[l].attn {
                                                let dc = (gdn_conv_st[gi] as *mut u8).add(slot * gdn_c_bytes) as *mut c_void;
                                                let dr = (gdn_rec_st[gi] as *mut u8).add(slot * gdn_r_bytes) as *mut f32;
                                                v100_sm70_gdn_conv1d_silu_prefill_f16(vscr.saved_qkv[gi], dc, g.conv1d, d_qkv_out, keep_m, gdn_conv_ch_rank as i32, st);
                                                v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, vscr.saved_dec[gi], vscr.saved_beta[gi], g.norm_w, dr, d_gdn_out, keep_m, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                gi += 1;
                                            }
                                        }
                                        if use_serve_graph { gdn_restore_warmed.insert(rg_key); }
                                    }
                                }
                            }
                            if let Some(ref df) = df_state {
                                let na_tot = n_accept + 1;
                                let sv: Vec<i32> = vec![slot as i32; na_tot];
                                let pv: Vec<i32> = (0..na_tot).map(|k| (pos + k) as i32).collect();
                                df_append_ctx_ring(df, df.d_tap, &sv, &pv);
                                if df_slot_ctx_start[slot] == usize::MAX || df_slot_ctx_end[slot] != pos {
                                    df_slot_ctx_start[slot] = pos;
                                }
                                df_slot_ctx_end[slot] = pos + na_tot;
                            }
                            if !step_use_df || step_df_needs_mtp {
                                if let Some(ref mtp) = srv_mtp {
                                    if !used_suf {
                                        if n_accept > 0 {
                                            run_mtp_kv_batch_srv(mtp, &drafts[..n_accept], vscr.d_verify_hyper as *const c_void, mtp_kv_pos + 1, true);
                                        }
                                        mtp_kv_pos += n_accept + 1;
                                    } else {
                                        run_mtp_kv_batch_srv(mtp, &[cur_tok], d_mtp_in_h as *const c_void, mtp_kv_pos, false);
                                        if n_accept > 0 {
                                            run_mtp_kv_batch_srv(mtp, &drafts[..n_accept], vscr.d_verify_hyper as *const c_void, mtp_kv_pos + 1, true);
                                        }
                                        mtp_kv_pos += n_accept + 1;
                                    }
                                }
                            }
                            unsafe { v100_sm70_stream_sync(st); }
                            if !used_suf && use_adaptive_k && mtp_k_max >= 2 { adaptive_k.observe_step(mtp_k, n_accept, 1); }
                            if offload_moe_layers > 0 {
                                offload_decode_steps += 1;
                                let (sh, sm) = cache_step_stats.get();
                                let step_hr = if sh + sm > 0 { Some((sh as f32) / ((sh + sm) as f32)) } else { None };
                                if step_use_df && !used_suf {
                                    offload_df_ctrl.observe_step(mtp_k, n_accept, step_hr);
                                }
                                if r == 0 && (moe_cache_trace || offload_decode_steps == 8 || offload_decode_steps == 24 || (offload_decode_steps % 64) == 0) {
                                    let (th, tm) = cache_tot_stats.get();
                                    let tot_hr = if th + tm > 0 { (th as f64) * 100.0 / ((th + tm) as f64) } else { 0.0 };
                                    let (ce, cp) = cpu_cold_stats.get();
                                    eprintln!(
                                        "[Lucy Offload LRU] step={} | cache_hits={} misses={} ({:.1}%) | df_k={} accept={} -> next_k={} (B={}, ema_p={:.2}) | cpu_cold={} promos={}",
                                        offload_decode_steps, th, tm, tot_hr, mtp_k, n_accept, offload_df_ctrl.current_k(), offload_df_ctrl.current_k() + 1, offload_df_ctrl.ema_p, ce, cp
                                    );
                                }
                            }
                            if r == 0 {
                                let mut remove_slot = false;
                                if let Some(st_s) = active_slots[slot].as_mut() {
                                    let mut emitted_list: Vec<i32> = Vec::with_capacity(n_accept + 1);
                                    for k in 0..n_accept { emitted_list.push(drafts[k] as i32); }
                                    emitted_list.push(bonus);
                                    let mut p2_new = ple_prev2;
                                    HostPleTable35::advance_prev2(&mut p2_new, &cand[0..=n_accept]);
                                    st_s.ple_prev2 = p2_new;
                                    st_s.pos += n_accept + 1;
                                    st_s.spec_stats.record_spec_step(n_accept + 1);
                                    if step_use_df && !used_suf {
                                        let acc_f = (n_accept + 1) as f32;
                                        if c1_df_steps[slot] == 0 {
                                            c1_df_ema_acc[slot] = acc_f;
                                        } else {
                                            c1_df_ema_acc[slot] = c1_df_ema_acc[slot] * 0.65 + acc_f * 0.35;
                                        }
                                        if n_accept >= mtp_k && mtp_k <= 3 {
                                            c1_df_ema_acc[slot] = c1_df_ema_acc[slot].max(4.0);
                                        }
                                        c1_df_steps[slot] = c1_df_steps[slot].saturating_add(1);
                                    }
                                    st_s.has_last_hyper = true;
                                    for &raw_nt in &emitted_list {
                                        let nt = if let Some(tb) = &mut st_s.think_budget { tb.filter(raw_nt).0 } else { raw_nt };
                                        let is_eos = nt as i64 == EOS_ID || nt == 248046;
                                        if is_eos {
                                            let _ = st_s.tx.send(TokEvent::Done {
                                                finish_reason: "stop",
                                                prompt_tokens: st_s.prompt_tokens,
                                                completion_tokens: st_s.generated.len(),
                                                reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                spec_stats: st_s.spec_stats,
                                            });
                                            remove_slot = true;
                                            break;
                                        }
                                        if let Some(ref mut jg) = st_s.json_guide {
                                            vocab_guide.advance_token(jg, nt);
                                        }
                                        st_s.generated.push(nt);
                                        observe_tok(&mut st_s.in_thinking, &mut st_s.answer_tokens, &mut st_s.think_tokens, nt);
                                        st_s.cur_tok = nt as i64;
                                        st_s.suffix_hist.push(nt as i64);
                                        let mut hit_stop = false;
                                        if st_s.stop_strs.is_empty() {
                                            let chunk = tok.decode(&st_s.generated[st_s.emitted_tok_idx..], false);
                                            if !chunk.is_empty() && !chunk.ends_with('\u{FFFD}') {
                                                st_s.emitted_bytes += chunk.len();
                                                st_s.emitted_tok_idx = st_s.generated.len();
                                                if st_s.tx.send(TokEvent::Delta(chunk)).is_err() { remove_slot = true; break; }
                                            }
                                        } else {
                                            let mut out_txt = tok.decode(&st_s.generated, false);
                                            for stp in &st_s.stop_strs {
                                                if !stp.is_empty() {
                                                    if let Some(idx) = out_txt.find(stp) { out_txt.truncate(idx); hit_stop = true; }
                                                }
                                            }
                                            let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                            if safe_end > st_s.emitted_bytes {
                                                if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() { remove_slot = true; break; }
                                                st_s.emitted_bytes = safe_end;
                                            }
                                        }
                                        if hit_stop {
                                            let _ = st_s.tx.send(TokEvent::Done {
                                                finish_reason: "stop",
                                                prompt_tokens: st_s.prompt_tokens,
                                                completion_tokens: st_s.generated.len(),
                                                reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                spec_stats: st_s.spec_stats,
                                            });
                                            remove_slot = true;
                                            break;
                                        }
                                        if hit_max_new(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref()) || st_s.pos + 1 >= max_seq {
                                            let _ = st_s.tx.send(TokEvent::Done {
                                                finish_reason: "length",
                                                prompt_tokens: st_s.prompt_tokens,
                                                completion_tokens: st_s.generated.len(),
                                                reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                spec_stats: st_s.spec_stats,
                                            });
                                            remove_slot = true;
                                            break;
                                        }
                                    }
                                }
                                if remove_slot {
                                    active_slots[slot] = None;
                                    let mut pt = shared_page_table.lock().unwrap();
                                    kv_pool.free_slot(slot, &mut pt);
                                    kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                    mark_pt_dirty();
                                }
                                active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                            }
                            bar.wait();
                        }
                        StepCmd::DecodeMtpBatch { slots, pos, cur_toks, ple_prev2s, bmtp_k, samplings, draft_seeds, use_topk } => {
                            cache_step_stats.set((0, 0));
                            let step_t0 = if r == 0 { Some(std::time::Instant::now()) } else { None };
                            let mut step_bdf_graphed = true;
                            let mut just_captured_any = false;
                            let bmtp = bmtp_state.as_ref().unwrap();
                            let c = slots.len();
                            let ci = c as i32;
                            let vm = 1 + bmtp_k;
                            let vmi = vm as i32;
                            let m = c * vm;
                            let mi = m as i32;
                            for bi in 0..c {
                                let s = slots[bi] as usize;
                                if bmtp_kv_last_pos[s] != pos[bi] as usize || bmtp_kv_pos[s] + vm >= BMTP_MAX_KV {
                                    bmtp_kv_pos[s] = 0;
                                }
                            }
                            unsafe {
                                v100_sm70_memcpy_h2d(bmtp.d_slot_c as *mut c_void, slots.as_ptr() as *const c_void, c * 4, st);
                                v100_sm70_bmtp_gather_rows_f16(d_last_hyper_slots, bmtp.d_slot_c, bmtp.d_in_h, ci, HC_H as i32, st);
                            }
                            let mut cur_d = cur_toks.clone();
                            let step_use_bdf = use_batch_dflash2 && df_state.is_some() && (bmtp_k >= 2 || !df_state.as_ref().unwrap().has_t1);
                            let bdf_needs_mtp = step_use_bdf && df_state.as_ref().unwrap().has_t1;
                            let mtp_draft_steps = if step_use_bdf { if bdf_needs_mtp { 1 } else { 0 } } else { bmtp_k };
                            let mut drafts: Vec<Vec<i64>> = (0..c).map(|_| Vec::with_capacity(bmtp_k)).collect();
                            let mut h_e_step = vec![0u16; c * H];
                            let mut pos_step = vec![0i32; c];
                            for dk in 0..mtp_draft_steps {
                                let mtp = srv_mtp.as_ref().unwrap();
                                for bi in 0..c {
                                    let idx = (cur_d[bi] as usize).min(VOCAB - 1);
                                    h_e_step[bi * H..(bi + 1) * H].copy_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                                    pos_step[bi] = (bmtp_kv_pos[slots[bi] as usize] + dk) as i32;
                                }
                                let b0 = (ar_step & 1) as i32;
                                let b1 = b0 ^ 1;
                                unsafe {
                                    v100_sm70_memcpy_h2d(bmtp.d_e, h_e_step.as_ptr() as *const c_void, c * H * 2, st);
                                    v100_sm70_memcpy_h2d(bmtp.d_pos_c as *mut c_void, pos_step.as_ptr() as *const c_void, c * 4, st);
                                    if dk > 0 {
                                        v100_sm70_memcpy_d2d(bmtp.d_in_h, d_hyper, c * HC_H * 2, st);
                                    }
                                }
                                let dg_key = (c, b0);
                                let mut ran_dg = false;
                                if use_serve_graph && *bmtp_draft_warmed.get(&dg_key).unwrap_or(&0) >= 4 {
                                    if !bmtp_draft_graphs.contains_key(&dg_key) {
                                        just_captured_any = true;
                                        let ar_b0 = if b0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                        let ar_b1 = if b1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                        let can_cap = sync_both_ok(bmtp_draft_graphs.len() < 48 && unsafe { v100_sm70_mem_free_mb() } >= 128);
                                        let mut exec: *mut c_void = std::ptr::null_mut();
                                        let cap_ok = if can_cap { unsafe {
                                            if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_e, mtp.norm_emb, bmtp.d_en, ci, 1, H as i32, RMS_EPS, st);
                                                v100_sm70_w8a16_linear_f16(bmtp.d_en, mtp.fc_emb.i8p, mtp.fc_emb.sc, bmtp.d_ef, ci, H as i32, H as i32, st);
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_in_h, mtp.norm_hid, bmtp.d_hn, ci, HC as i32, H as i32, RMS_EPS, st);
                                                v100_sm70_w8a16_linear_f16(bmtp.d_hn, mtp.fc_hid.i8p, mtp.fc_hid.sc, bmtp.d_hf, (c * HC) as i32, H as i32, H as i32, st);
                                                v100_sm70_qwen4_mtp_add_embed_batch_f16(bmtp.d_hf, bmtp.d_ef, d_hyper, ci, H as i32, st);
                                                run_hc_mix(&mtp.attn_hc, ci, true);
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, mtp.gqa.q_proj.i8p, mtp.gqa.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, ci, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_f16(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                                    d_gqa_q, d_gqa_gate, bmtp.k_cache, bmtp.v_cache,
                                                    bmtp.d_slot_c, bmtp.d_pos_c, ci, BMTP_MAX_KV as i32,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                v100_sm70_qwen35_gqa_decode_gated_slots_f16(
                                                    d_gqa_q, d_gqa_gate, bmtp.k_cache, bmtp.v_cache, d_gqa_out,
                                                    bmtp.d_slot_c, bmtp.d_pos_c, ci, BMTP_MAX_KV as i32,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                );
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, mtp.gqa.o_proj.i8p, mtp.gqa.o_proj.sc, ar_b0, ci, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_b0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, ci, b0, -1, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&mtp.mlp_hc, ci, true);
                                                if c <= 8 && NUM_EXPERTS == 256 && TOP_K == 8 {
                                                    v100_sm70_w8a16_router_topk256_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_topk_ids, d_topk_w, ci, H as i32, st);
                                                } else {
                                                    v100_sm70_w8a16_linear_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_router, ci, NUM_EXPERTS as i32, H as i32, st);
                                                    v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, ci, NUM_EXPERTS as i32, TOP_K as i32, st);
                                                }
                                                v100_sm70_w4a8_g128_moe_ep4_f16(d_mixed, mtp.gate_qw, mtp.gate_sc, mtp.up_qw, mtp.up_sc, mtp.down_qw, mtp.down_sc, d_topk_ids, d_topk_w, ar_b1, ci, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st);
                                                if c <= 8 {
                                                    v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, mtp.sh_u.i8p, mtp.sh_u.sc, mtp.sh_gs, d_sh_g, d_sh_gs, ci, shared_inter_rank as i32, H as i32, st);
                                                    v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_gs, ar_b1, ci, H as i32, shared_inter_rank as i32, st);
                                                } else {
                                                    v100_sm70_w8a16_linear_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, d_sh_g, ci, shared_inter_rank as i32, H as i32, st);
                                                    v100_sm70_w8a16_linear_f16(d_mixed, mtp.sh_u.i8p, mtp.sh_u.sc, d_sh_u, ci, shared_inter_rank as i32, H as i32, st);
                                                    v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, ci * shared_inter_rank as i32, st);
                                                    v100_sm70_f16_linear_f16(d_mixed, mtp.sh_gs, d_sh_gs, ci, 1, H as i32, st);
                                                    v100_sm70_w8a16_linear_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_o, ci, H as i32, shared_inter_rank as i32, st);
                                                    v100_sm70_qwen4_shared_gate_add_f16(ar_b1, d_sh_o, d_sh_gs, ci, H as i32, st);
                                                }
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_b1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, ci, b1, -1, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&mtp.final_hc, ci, false);
                                                v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, ci, vocab_rank as i32, H as i32, st);
                                                v100_sm70_argmax_batch_f16(d_logits, ci, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                                v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                            } else { false }
                                        } } else { false };
                                        let both_ok = sync_both_ok(cap_ok);
                                        if !both_ok && cap_ok && !exec.is_null() { unsafe { v100_sm70_q4_graph_destroy(exec); } }
                                        bmtp_draft_graphs.insert(dg_key, if both_ok { Some(exec) } else { None });
                                    }
                                    if let Some(Some(exec)) = bmtp_draft_graphs.get(&dg_key).copied() {
                                        unsafe {
                                            v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, &ar_step as *const u32 as *const c_void, 4, st);
                                            v100_sm70_q4_graph_launch(exec, st);
                                        }
                                        ar_step = ar_step.wrapping_add(2);
                                        ran_dg = true;
                                    }
                                }
                                if !ran_dg {
                                    unsafe {
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_e, mtp.norm_emb, bmtp.d_en, ci, 1, H as i32, RMS_EPS, st);
                                        v100_sm70_w8a16_linear_f16(bmtp.d_en, mtp.fc_emb.i8p, mtp.fc_emb.sc, bmtp.d_ef, ci, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_in_h, mtp.norm_hid, bmtp.d_hn, ci, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_w8a16_linear_f16(bmtp.d_hn, mtp.fc_hid.i8p, mtp.fc_hid.sc, bmtp.d_hf, (c * HC) as i32, H as i32, H as i32, st);
                                        v100_sm70_qwen4_mtp_add_embed_batch_f16(bmtp.d_hf, bmtp.d_ef, d_hyper, ci, H as i32, st);
                                        run_hc_mix(&mtp.attn_hc, ci, true);
                                        let ar_in = cur_ar_src(ar_step);
                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, mtp.gqa.q_proj.i8p, mtp.gqa.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, ci, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_slots_f16(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                            d_gqa_q, d_gqa_gate, bmtp.k_cache, bmtp.v_cache,
                                            bmtp.d_slot_c, bmtp.d_pos_c, ci, BMTP_MAX_KV as i32,
                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                        );
                                        v100_sm70_qwen35_gqa_decode_gated_slots_f16(
                                            d_gqa_q, d_gqa_gate, bmtp.k_cache, bmtp.v_cache, d_gqa_out,
                                            bmtp.d_slot_c, bmtp.d_pos_c, ci, BMTP_MAX_KV as i32,
                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32, GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_w8a16_linear_f16(d_gqa_out, mtp.gqa.o_proj.i8p, mtp.gqa.o_proj.sc, ar_in, ci, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                        do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st);
                                        run_hc_mix(&mtp.mlp_hc, ci, true);
                                        let ar_in2 = cur_ar_src(ar_step);
                                        if c <= 8 && NUM_EXPERTS == 256 && TOP_K == 8 {
                                            v100_sm70_w8a16_router_topk256_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_topk_ids, d_topk_w, ci, H as i32, st);
                                        } else {
                                            v100_sm70_w8a16_linear_f16(d_mixed, mtp.router.i8p, mtp.router.sc, d_router, ci, NUM_EXPERTS as i32, H as i32, st);
                                            v100_sm70_qwen4_router_topk_f16(d_router, d_topk_ids, d_topk_w, ci, NUM_EXPERTS as i32, TOP_K as i32, st);
                                        }
                                        v100_sm70_w4a8_g128_moe_ep4_f16(d_mixed, mtp.gate_qw, mtp.gate_sc, mtp.up_qw, mtp.up_sc, mtp.down_qw, mtp.down_sc, d_topk_ids, d_topk_w, ar_in2, ci, TOP_K as i32, e_start as i32, experts_per_rank as i32, H as i32, MOE_INTER as i32, st);
                                        if c <= 8 {
                                            v100_sm70_w8a16_shared_gate_up_swiglu_gs_multim_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, mtp.sh_u.i8p, mtp.sh_u.sc, mtp.sh_gs, d_sh_g, d_sh_gs, ci, shared_inter_rank as i32, H as i32, st);
                                            v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_gs, ar_in2, ci, H as i32, shared_inter_rank as i32, st);
                                        } else {
                                            v100_sm70_w8a16_linear_f16(d_mixed, mtp.sh_g.i8p, mtp.sh_g.sc, d_sh_g, ci, shared_inter_rank as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, mtp.sh_u.i8p, mtp.sh_u.sc, d_sh_u, ci, shared_inter_rank as i32, H as i32, st);
                                            v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, ci * shared_inter_rank as i32, st);
                                            v100_sm70_f16_linear_f16(d_mixed, mtp.sh_gs, d_sh_gs, ci, 1, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_sh_g, mtp.sh_d.i8p, mtp.sh_d.sc, d_sh_o, ci, H as i32, shared_inter_rank as i32, st);
                                            v100_sm70_qwen4_shared_gate_add_f16(ar_in2, d_sh_o, d_sh_gs, ci, H as i32, st);
                                        }
                                        do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st);
                                        run_hc_mix(&mtp.final_hc, ci, false);
                                        v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, ci, vocab_rank as i32, H as i32, st);
                                        v100_sm70_argmax_batch_f16(d_logits, ci, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                    if use_serve_graph { *bmtp_draft_warmed.entry(dg_key).or_insert(0) += 1; }
                                }
                                let mut loc_ids = vec![0i32; c];
                                let mut loc_vals = vec![-1e30f32; c];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, c * 4, st);
                                    v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, c * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for bi in 0..c {
                                    let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                                    argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                                bar.wait();
                                for bi in 0..c {
                                    let mut bv = -1e30f32; let mut best = 0i32;
                                    for k in 0..tp_size {
                                        let pv = argmax_slots[bi][k].load(Ordering::Acquire);
                                        let v = f32::from_bits((pv >> 32) as u32);
                                        let id = (pv & 0xFFFF_FFFF) as i32;
                                        if v > bv { bv = v; best = id; }
                                    }
                                    drafts[bi].push(best as i64);
                                    cur_d[bi] = best as i64;
                                }
                            }
                            if step_use_bdf {
                                let df = df_state.as_ref().unwrap();
                                let (start_bi, end_bi) = if tp_size == 1 {
                                    (0usize, c)
                                } else {
                                    let chunk = (c + tp_size - 1) / tp_size;
                                    ((r * chunk).min(c), ((r + 1) * chunk).min(c))
                                };
                                let c_loc = end_bi - start_bi;
                                if c_loc > 0 {
                                    let b_eff: usize = if df_trunc_blk {
                                        if bmtp_k + 1 <= 4 { 4 } else if bmtp_k + 1 <= 8 { 8 } else { df.block_size }
                                    } else {
                                        df.block_size
                                    }.min(df.block_size);
                                    let m_pred_max = b_eff - df.pred_start;
                                    let need_more = if df.has_t1 { (bmtp_k - 1).min(m_pred_max) } else { bmtp_k.min(m_pred_max) };
                                    let m_pred_slot = need_more.max(1);
                                    let mut h_in = Vec::with_capacity(c_loc * b_eff * H);
                                    let mut meta_h = Vec::with_capacity(c_loc * 4);
                                    let midx = (DF_MASK_ID as usize).min(VOCAB - 1);
                                    for bi in start_bi..end_bi {
                                        let s = slots[bi] as usize;
                                        let p_u = pos[bi] as usize;
                                        let has_ctx = df_slot_ctx_start[s] <= p_u && df_slot_ctx_end[s] > df_slot_ctx_start[s];
                                        let lo = if has_ctx { df_slot_ctx_start[s].max(p_u.saturating_sub(DF_MAX_CTX - 1)) } else { p_u };
                                        let c_len = if has_ctx { df_slot_ctx_end[s].min(p_u).saturating_sub(lo) } else { 0 };
                                        meta_h.push(s as i32);
                                        meta_h.push(p_u as i32);
                                        meta_h.push(c_len as i32);
                                        meta_h.push(lo as i32);
                                        let cidx = (cur_toks[bi] as usize).min(VOCAB - 1);
                                        h_in.extend_from_slice(&embed_host[cidx * H..(cidx + 1) * H]);
                                        if df.has_t1 {
                                            let t1idx = (drafts[bi][0] as usize).min(VOCAB - 1);
                                            h_in.extend_from_slice(&embed_host[t1idx * H..(t1idx + 1) * H]);
                                            for _ in 2..b_eff { h_in.extend_from_slice(&embed_host[midx * H..(midx + 1) * H]); }
                                        } else {
                                            for _ in 1..b_eff { h_in.extend_from_slice(&embed_host[midx * H..(midx + 1) * H]); }
                                        }
                                    }
                                    let tot_pred = c_loc * m_pred_slot;
                                    let mut top_v = vec![0.0f32; tot_pred * 16];
                                    let mut top_i = vec![0i32; tot_pred * 16];
                                    let mut hp_u16 = vec![0u16; tot_pred * 256];
                                    unsafe {
                                        if df.has_t1 {
                                            let mtp_src = (d_mixed as *const u8).add(start_bi * H * 2) as *const c_void;
                                            v100_sm70_memcpy_d2d(df.d_mtp_hid_save, mtp_src, c_loc * H * 2, st);
                                        }
                                        v100_sm70_memcpy_h2d(df.d_meta as *mut c_void, meta_h.as_ptr() as *const c_void, c_loc * 16, st);
                                        v100_sm70_memcpy_h2d(df.d_h, h_in.as_ptr() as *const c_void, c_loc * b_eff * H * 2, st);
                                    }
                                    let gkey_bdf = (c_loc, b_eff, m_pred_slot);
                                    let mut ran_bdf_g = false;
                                    if use_serve_graph && *bdf_graph_warmed.get(&gkey_bdf).unwrap_or(&0) >= 2 {
                                        if !bdf_graphs.contains_key(&gkey_bdf) {
                                            just_captured_any = true;
                                            let mut exec: *mut c_void = std::ptr::null_mut();
                                            let cap_ok = if bdf_graphs.len() < 64 && unsafe { v100_sm70_mem_free_mb() } >= 128 {
                                                unsafe {
                                                    if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                        run_bdf_body(df, c_loc, b_eff, m_pred_slot);
                                                        v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                                    } else { false }
                                                }
                                            } else { false };
                                            bdf_graphs.insert(gkey_bdf, if cap_ok { Some(exec) } else { None });
                                        }
                                        if let Some(Some(exec)) = bdf_graphs.get(&gkey_bdf).copied() {
                                            unsafe { v100_sm70_q4_graph_launch(exec, st); }
                                            ran_bdf_g = true;
                                        }
                                    }
                                    if !ran_bdf_g {
                                        run_bdf_body(df, c_loc, b_eff, m_pred_slot);
                                        if use_serve_graph { *bdf_graph_warmed.entry(gkey_bdf).or_insert(0) += 1; }
                                    }
                                    step_bdf_graphed = ran_bdf_g;
                                    unsafe {
                                        v100_sm70_memcpy_d2h(top_v.as_mut_ptr() as *mut c_void, df.d_top_v as *const c_void, tot_pred * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(top_i.as_mut_ptr() as *mut c_void, df.d_top_i as *const c_void, tot_pred * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(hp_u16.as_mut_ptr() as *mut c_void, df.d_hp, tot_pred * 256 * 2, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                    let mut loc_paths: Vec<Vec<i64>> = Vec::with_capacity(c_loc);
                                    let mut loc_dists: Vec<Vec<Vec<(i32, f32)>>> = if use_topk { Vec::with_capacity(c_loc) } else { Vec::new() };
                                    for loc_i in 0..c_loc {
                                        let bi = start_bi + loc_i;
                                        let sp = samplings[bi];
                                        let mut d_rng = draft_seeds[bi];
                                        let mut pred = if df.has_t1 { (drafts[bi][0] as usize).min(VOCAB - 1) } else { (cur_toks[bi] as usize).min(VOCAB - 1) };
                                        let mut path = Vec::with_capacity(bmtp_k);
                                        let mut q_dists: Vec<Vec<(i32, f32)>> = if !sp.is_greedy() { Vec::with_capacity(bmtp_k) } else { Vec::new() };
                                        if df.has_t1 { path.push(drafts[bi][0]); }
                                        for step_j in 0..need_more {
                                            let row_idx = loc_i * m_pred_slot + step_j;
                                            let a_row = &df.sel_a[pred * 256..(pred + 1) * 256];
                                            let hp_row = &hp_u16[row_idx * 256..(row_idx + 1) * 256];
                                            let mut ah = [0.0f32; 256];
                                            for d in 0..256 { ah[d] = bf16_to_f32(a_row[d]) * f16_to_f32(hp_row[d]); }
                                            let mut best_sc = -1e30f32;
                                            let mut best_id = top_i[row_idx * 16];
                                            let mut cand16: Vec<(i32, f32)> = if !sp.is_greedy() { Vec::with_capacity(16) } else { Vec::new() };
                                            for j in 0..16 {
                                                let unary = top_v[row_idx * 16 + j];
                                                let cid = top_i[row_idx * 16 + j];
                                                if cid < 0 || (cid as usize) >= VOCAB { continue; }
                                                let b_row = &df.sel_b[(cid as usize) * 256..(cid as usize + 1) * 256];
                                                let mut dot = 0.0f32;
                                                for d in 0..256 { dot += bf16_to_f32(b_row[d]) * ah[d]; }
                                                let sc = unary + dot;
                                                if !sp.is_greedy() { cand16.push((cid, sc)); }
                                                if sc > best_sc { best_sc = sc; best_id = cid; }
                                            }
                                            let chosen_id = if sp.is_greedy() {
                                                best_id
                                            } else {
                                                let q_j = build_candidate_dist(&cand16, &sp);
                                                let tok = sample_from_dist(&q_j, &mut d_rng);
                                                q_dists.push(q_j);
                                                tok
                                            };
                                            pred = (chosen_id.max(0) as usize).min(VOCAB - 1);
                                            path.push(chosen_id as i64);
                                        }
                                        loc_paths.push(path);
                                        if use_topk { loc_dists.push(q_dists); }
                                    }
                                    {
                                        let mut sh = bdf_drafts_shared.lock().unwrap();
                                        for loc_i in 0..c_loc { sh[start_bi + loc_i] = std::mem::take(&mut loc_paths[loc_i]); }
                                    }
                                    if use_topk {
                                        let mut shd = bdf_draft_dists_shared.lock().unwrap();
                                        for loc_i in 0..c_loc { shd[start_bi + loc_i] = std::mem::take(&mut loc_dists[loc_i]); }
                                    }
                                }
                                bar.wait();
                                {
                                    let sh = bdf_drafts_shared.lock().unwrap();
                                    for bi in 0..c { drafts[bi] = sh[bi].clone(); }
                                }
                            }
                            let mut cand_per_slot: Vec<Vec<i64>> = Vec::with_capacity(c);
                            let mut h_emb = Vec::with_capacity(m * H);
                            let mut h_ple = Vec::with_capacity(m * H);
                            let mut slots_v = Vec::with_capacity(m);
                            let mut pos_v = Vec::with_capacity(m);
                            for bi in 0..c {
                                let mut cand = Vec::with_capacity(vm);
                                cand.push(cur_toks[bi]);
                                cand.extend_from_slice(&drafts[bi]);
                                for (k, &tid) in cand.iter().enumerate() {
                                    let idx = (tid as usize).min(VOCAB - 1);
                                    h_emb.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                                    slots_v.push(slots[bi]);
                                    pos_v.push(pos[bi] + k as i32);
                                }
                                let mut p2_work = ple_prev2s[bi];
                                let s_ple = ple_host.lookup_sequence(&mut p2_work, &cand).unwrap_or_else(|_| vec![0u16; vm * H]);
                                h_ple.extend_from_slice(&s_ple);
                                cand_per_slot.push(cand);
                            }
                            unsafe {
                                v100_sm70_memcpy_h2d(d_slot_ids as *mut c_void, slots_v.as_ptr() as *const c_void, m * 4, st);
                                v100_sm70_memcpy_h2d(d_pos_arr as *mut c_void, pos_v.as_ptr() as *const c_void, m * 4, st);
                                v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, m * H * 2, st);
                                v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, m * H * 2, st);
                            }
                            let bank0 = (ar_step & 1) as i32;
                            let bank1 = bank0 ^ 1;
                            let vg_key = (c, bmtp_k, bank0, use_topk);
                            let mut ran_vg = false;
                            if use_serve_graph && m <= GQA_SPLITK_MAX_M && *bmtp_verify_warmed.get(&vg_key).unwrap_or(&0) >= 2 {
                                if !bmtp_verify_graphs.contains_key(&vg_key) {
                                    just_captured_any = true;
                                    let ar_buf0 = if bank0 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let ar_buf1 = if bank1 == 0 { d_ar_vram0 } else { d_ar_vram1 };
                                    let can_cap = sync_both_ok(bmtp_verify_graphs.len() < 64 && unsafe { v100_sm70_mem_free_mb() } >= 256);
                                    let mut exec: *mut c_void = std::ptr::null_mut();
                                    let cap_ok = if can_cap { unsafe {
                                        if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                            v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mi, HC as i32, H as i32, st);
                                            let mut gi = 0usize; let mut qi = 0usize;
                                            for l in 0..NUM_LAYERS {
                                                let lg = &layers[l];
                                                if let Some(ple) = &lg.ple {
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, mi, HC_H as i32, H as i32, st);
                                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, mi, H as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, mi, HC as i32, H as i32, st);
                                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, mi, HC as i32, H as i32, RMS_EPS, st);
                                                    v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, bmtp.d_slot_c, ci, vmi, HC_H as i32, st);
                                                }
                                                run_hc_mix(&lg.attn_hc, mi, true);
                                                if let Some(ref df) = df_state {
                                                    if l == 20 || l == 24 || l == 28 || l == 32 || l == 36 {
                                                        let tidx = (l - 20) / 4;
                                                        v100_sm70_df_tap_copy_f16(d_mixed, df.d_tap, mi, tidx as i32, H as i32, st);
                                                    }
                                                }
                                                match &lg.attn {
                                                    SrvW8Attn::Gdn(g) => {
                                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mi, H as i32, st);
                                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mi, gdn_nvh_rank as i32, H as i32, st);
                                                        v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, ci, vmi, gdn_conv_ch_rank as i32, st);
                                                        v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, ci, vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mi, H as i32, gdn_z_rank as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                            gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                                gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf0, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank0, ((l & 1) * 2) as i32, r as i32, tp_size as i32, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(l, &lg.moe, m, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_2048_vram_graph(
                                                    d_hyper, d_hc_inj, ar_buf1, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank1, ((l & 1) * 2 + 1) as i32, r as i32, tp_size as i32, st,
                                                );
                                            }
                                            v100_sm70_memcpy_d2d(bmtp.d_verify_hyper, d_hyper, m * HC_H * 2, st);
                                            run_hc_mix(&final_hc, mi, false);
                                            v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                            if use_topk {
                                                v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                            } else {
                                                v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                            }
                                            v100_sm70_q4_graph_end_instantiate(st, &mut exec) == 0 && !exec.is_null()
                                        } else { false }
                                    } } else { false };
                                    let both_ok = sync_both_ok(cap_ok);
                                    if !both_ok && cap_ok && !exec.is_null() { unsafe { v100_sm70_q4_graph_destroy(exec); } }
                                    bmtp_verify_graphs.insert(vg_key, if both_ok { Some(exec) } else { None });
                                }
                                if let Some(Some(exec)) = bmtp_verify_graphs.get(&vg_key).copied() {
                                    unsafe {
                                        v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, &ar_step as *const u32 as *const c_void, 4, st);
                                        v100_sm70_q4_graph_launch(exec, st);
                                    }
                                    ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                                    ran_vg = true;
                                }
                            }
                            if !ran_vg {
                                if use_serve_graph && m <= GQA_SPLITK_MAX_M {
                                    *bmtp_verify_warmed.entry(vg_key).or_insert(0) += 1;
                                }
                                unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, mi, HC as i32, H as i32, st); }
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
                                            v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, bmtp.d_slot_c, ci, vmi, HC_H as i32, st);
                                        }
                                    }
                                    run_hc_mix(&lg.attn_hc, mi, true);
                                    if let Some(ref df) = df_state {
                                        if l == 20 || l == 24 || l == 28 || l == 32 || l == 36 {
                                            let tidx = (l - 20) / 4;
                                            unsafe { v100_sm70_df_tap_copy_f16(d_mixed, df.d_tap, mi, tidx as i32, H as i32, st); }
                                        }
                                    }
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], gdn_conv_ch_rank as i32, g.in_z.i8p, g.in_z.sc, d_z, gdn_z_rank as i32, mi, H as i32, st);
                                                v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mi, gdn_nvh_rank as i32, H as i32, st);
                                                v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, ci, vmi, gdn_conv_ch_rank as i32, st);
                                                v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, ci, vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, st);
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mi, H as i32, gdn_z_rank as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (gqa_nqh_rank * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (gqa_nkvh_rank * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (gqa_nkvh_rank * GQA_HD) as i32, mi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                    gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                if use_gqa_splitk {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                        gqa_nqh_rank as i32, gqa_nkvh_rank as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mi, H as i32, (gqa_nqh_rank * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mi, true);
                                    let ar_in2 = cur_ar_src(ar_step);
                                    run_moe(l, &lg.moe, m, ar_in2);
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                }
                                unsafe {
                                    v100_sm70_memcpy_d2d(bmtp.d_verify_hyper, d_hyper, m * HC_H * 2, st);
                                    run_hc_mix(&final_hc, mi, false);
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                    if use_topk {
                                        v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                    } else {
                                        v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                }
                            }
                            let mut na_vec = vec![0usize; c];
                            let mut bonus_vec = vec![0i32; c];
                            let mut keep_k = vec![1i32; c];
                            if use_topk {
                                let mut loc_tids = vec![0i32; m * 16];
                                let mut loc_tvals = vec![-1e30f32; m * 16];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_tids.as_mut_ptr() as *mut c_void, d_topk_id as *const c_void, m * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(loc_tvals.as_mut_ptr() as *mut c_void, d_topk_val as *const c_void, m * 16 * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for row in 0..m {
                                    for tk in 0..16 {
                                        let gid = (r * vocab_rank) as u32 + (loc_tids[row * 16 + tk] as u32);
                                        topk_slots[row][r][tk].store(((loc_tvals[row * 16 + tk].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                    }
                                }
                                bar.wait();
                                if r == 0 {
                                    let all_draft_dists = bdf_draft_dists_shared.lock().unwrap().clone();
                                    for bi in 0..c {
                                        let sp = samplings[bi];
                                        let (na, b_tok) = if sp.is_greedy() {
                                            let mut t_outs = Vec::with_capacity(vm);
                                            for k in 0..vm {
                                                let row = bi * vm + k;
                                                let mut bv = -1e30f32; let mut best = 0i32;
                                                for kr in 0..tp_size {
                                                    let pv = topk_slots[row][kr][0].load(Ordering::Acquire);
                                                    let v = f32::from_bits((pv >> 32) as u32);
                                                    let id = (pv & 0xFFFF_FFFF) as i32;
                                                    if v > bv { bv = v; best = id; }
                                                }
                                                t_outs.push(best);
                                            }
                                            let mut na = 0usize;
                                            while na < bmtp_k && t_outs[na] as i64 == drafts[bi][na] { na += 1; }
                                            (na, t_outs[na])
                                        } else {
                                            let mut target_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(vm);
                                            for k in 0..vm {
                                                let row = bi * vm + k;
                                                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(16 * tp_size);
                                                for kr in 0..tp_size {
                                                    for tk in 0..16 {
                                                        let pv = topk_slots[row][kr][tk].load(Ordering::Acquire);
                                                        cands.push(((pv & 0xFFFF_FFFF) as i32, f32::from_bits((pv >> 32) as u32)));
                                                    }
                                                }
                                                target_dists.push(build_candidate_dist(&cands, &sp));
                                            }
                                            verify_speculative_sampling(
                                                &drafts[bi], &all_draft_dists[bi], &target_dists,
                                                &mut active_slots[slots[bi] as usize].as_mut().unwrap().rng_state,
                                            )
                                        };
                                        spec_accept_slots[bi].store(((na as u64) << 32) | ((b_tok as u32) as u64), Ordering::Release);
                                    }
                                }
                                bar.wait();
                                for bi in 0..c {
                                    let pk = spec_accept_slots[bi].load(Ordering::Acquire);
                                    na_vec[bi] = (pk >> 32) as usize;
                                    bonus_vec[bi] = (pk & 0xFFFF_FFFF) as i32;
                                    keep_k[bi] = (na_vec[bi] + 1) as i32;
                                }
                            } else {
                                let mut loc_ids = vec![0i32; m];
                                let mut loc_vals = vec![-1e30f32; m];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, m * 4, st);
                                    v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, m * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for row in 0..m {
                                    let gid = (r * vocab_rank) as u32 + (loc_ids[row] as u32);
                                    argmax_slots[row][r].store(((loc_vals[row].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                                bar.wait();
                                for bi in 0..c {
                                    let mut t_outs = Vec::with_capacity(vm);
                                    for k in 0..vm {
                                        let row = bi * vm + k;
                                        let mut bv = -1e30f32; let mut best = 0i32;
                                        for kr in 0..tp_size {
                                            let pv = argmax_slots[row][kr].load(Ordering::Acquire);
                                            let v = f32::from_bits((pv >> 32) as u32);
                                            let id = (pv & 0xFFFF_FFFF) as i32;
                                            if v > bv { bv = v; best = id; }
                                        }
                                        t_outs.push(best);
                                    }
                                    let mut na = 0usize;
                                    while na < bmtp_k && t_outs[na] as i64 == drafts[bi][na] { na += 1; }
                                    na_vec[bi] = na;
                                    bonus_vec[bi] = t_outs[na];
                                    keep_k[bi] = (na + 1) as i32;
                                }
                            }
                            unsafe {
                                v100_sm70_memcpy_h2d(bmtp.d_keep_k as *mut c_void, keep_k.as_ptr() as *const c_void, c * 4, st);
                                v100_sm70_bmtp_scatter_accept_hyper_f16(bmtp.d_verify_hyper, bmtp.d_slot_c, bmtp.d_keep_k, d_last_hyper_slots, ci, vmi, HC_H as i32, st);
                                v100_sm70_qwen4_ple_conv_commit_batch_f16(d_ple_gn, d_ple_conv_st, bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, HC_H as i32, st);
                                v100_sm70_gdn_conv_commit_all30_f16(bmtp.d_saved_qkv_in_ptrs, d_gdn_conv_ptrs as *const *mut c_void, bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, gdn_conv_ch_rank as i32, 30, st);
                                v100_sm70_gdn_rec_commit_all30_f16(bmtp.d_saved_qkv_out_ptrs, bmtp.d_saved_dec_ptrs, bmtp.d_saved_beta_ptrs, d_gdn_rec_ptrs as *const *mut f32, bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, gdn_nkh_rank as i32, gdn_nvh_rank as i32, 30, st);
                            }
                            if let Some(ref df) = df_state {
                                let mut acc_rows: Vec<i32> = Vec::with_capacity(m);
                                let mut acc_slots: Vec<i32> = Vec::with_capacity(m);
                                let mut acc_pos: Vec<i32> = Vec::with_capacity(m);
                                for bi in 0..c {
                                    let s = slots[bi] as usize;
                                    let p0 = pos[bi] as usize;
                                    let kk = na_vec[bi] + 1;
                                    for j in 0..kk {
                                        acc_rows.push((bi * vm + j) as i32);
                                        acc_slots.push(slots[bi]);
                                        acc_pos.push((p0 + j) as i32);
                                    }
                                    if df_slot_ctx_start[s] == usize::MAX || df_slot_ctx_end[s] != p0 {
                                        df_slot_ctx_start[s] = p0;
                                    }
                                    df_slot_ctx_end[s] = p0 + kk;
                                }
                                if !acc_rows.is_empty() {
                                    unsafe {
                                        v100_sm70_memcpy_h2d(df.d_tap_idx as *mut c_void, acc_rows.as_ptr() as *const c_void, acc_rows.len() * 4, st);
                                        v100_sm70_bmtp_gather_rows_f16(df.d_tap, df.d_tap_idx, df.d_tap_compact, acc_rows.len() as i32, (5 * H) as i32, st);
                                    }
                                    df_append_ctx_ring(df, df.d_tap_compact, &acc_slots, &acc_pos);
                                }
                            }
                            let mut ref_rows: Vec<i32> = Vec::new();
                            let mut ref_slots: Vec<i32> = Vec::new();
                            let mut ref_pos: Vec<i32> = Vec::new();
                            let mut ref_emb: Vec<u16> = Vec::new();
                            if !step_use_bdf || bdf_needs_mtp {
                                for bi in 0..c {
                                    let s = slots[bi] as usize;
                                    let base_kv = bmtp_kv_pos[s];
                                    for j in 0..na_vec[bi] {
                                        if base_kv + 1 + j < BMTP_MAX_KV {
                                            ref_rows.push((bi * vm + j) as i32);
                                            ref_slots.push(slots[bi]);
                                            ref_pos.push((base_kv + 1 + j) as i32);
                                            let idx = (drafts[bi][j] as usize).min(VOCAB - 1);
                                            ref_emb.extend_from_slice(&embed_host[idx * H..(idx + 1) * H]);
                                        }
                                    }
                                    bmtp_kv_pos[s] = base_kv + na_vec[bi] + 1;
                                    bmtp_kv_last_pos[s] = pos[bi] as usize + na_vec[bi] + 1;
                                }
                            }
                            let n_ref = ref_rows.len();
                            if n_ref > 0 {
                                let mtp = srv_mtp.as_ref().unwrap();
                                let nri = n_ref as i32;
                                unsafe {
                                    v100_sm70_memcpy_h2d(bmtp.d_ref_idx as *mut c_void, ref_rows.as_ptr() as *const c_void, n_ref * 4, st);
                                    v100_sm70_memcpy_h2d(bmtp.d_ref_slot as *mut c_void, ref_slots.as_ptr() as *const c_void, n_ref * 4, st);
                                    v100_sm70_memcpy_h2d(bmtp.d_ref_pos as *mut c_void, ref_pos.as_ptr() as *const c_void, n_ref * 4, st);
                                    v100_sm70_memcpy_h2d(bmtp.d_e, ref_emb.as_ptr() as *const c_void, n_ref * H * 2, st);
                                    v100_sm70_bmtp_gather_rows_f16(bmtp.d_verify_hyper, bmtp.d_ref_idx, bmtp.d_in_h, nri, HC_H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_e, mtp.norm_emb, bmtp.d_en, nri, 1, H as i32, RMS_EPS, st);
                                    v100_sm70_w8a16_linear_f16(bmtp.d_en, mtp.fc_emb.i8p, mtp.fc_emb.sc, bmtp.d_ef, nri, H as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(bmtp.d_in_h, mtp.norm_hid, bmtp.d_hn, nri, HC as i32, H as i32, RMS_EPS, st);
                                    let mut off_h = 0usize;
                                    while off_h < n_ref {
                                        let sub = (n_ref - off_h).min(16);
                                        v100_sm70_w8a16_linear_f16(
                                            (bmtp.d_hn as *const u8).add(off_h * HC_H * 2) as *const c_void,
                                            mtp.fc_hid.i8p, mtp.fc_hid.sc,
                                            (bmtp.d_hf as *mut u8).add(off_h * HC_H * 2) as *mut c_void,
                                            (sub * HC) as i32, H as i32, H as i32, st,
                                        );
                                        off_h += sub;
                                    }
                                    v100_sm70_qwen4_mtp_add_embed_batch_f16(bmtp.d_hf, bmtp.d_ef, d_hyper, nri, H as i32, st);
                                    run_hc_mix(&mtp.attn_hc, nri, false);
                                    v100_sm70_w8a16_linear_f16(d_mixed, mtp.gqa.k_proj.i8p, mtp.gqa.k_proj.sc, d_gqa_kproj, nri, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_w8a16_linear_f16(d_mixed, mtp.gqa.v_proj.i8p, mtp.gqa.v_proj.sc, d_gqa_vproj, nri, (gqa_nkvh_rank * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_qwen35_gqa_prep_kv_only_slots_f16(
                                        d_gqa_kproj, d_gqa_vproj, mtp.gqa.k_norm,
                                        bmtp.k_cache, bmtp.v_cache,
                                        bmtp.d_ref_slot, bmtp.d_ref_pos, nri, BMTP_MAX_KV as i32,
                                        gqa_nkvh_rank as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                    );
                                }
                            }
                            unsafe { v100_sm70_stream_sync(st); }
                            if offload_moe_layers > 0 {
                                offload_decode_steps += 1;
                                if r == 0 && (moe_cache_trace || offload_decode_steps == 8 || offload_decode_steps == 24 || (offload_decode_steps % 64) == 0) {
                                    let (th, tm) = cache_tot_stats.get();
                                    let tot_hr = if th + tm > 0 { (th as f64) * 100.0 / ((th + tm) as f64) } else { 0.0 };
                                    let avg_acc = if c > 0 { na_vec.iter().sum::<usize>() as f64 / (c as f64) } else { 0.0 };
                                    let (ce, cp) = cpu_cold_stats.get();
                                    eprintln!(
                                        "[Lucy Offload LRU] step={} | cache_hits={} misses={} ({:.1}%) | mode=batch c={} df_k={} avg_accept={:.2} | cpu_cold={} promos={}",
                                        offload_decode_steps, th, tm, tot_hr, c, bmtp_k, avg_acc, ce, cp
                                    );
                                }
                            }
                            if r == 0 {
                                if let Some(t0) = step_t0 {
                                    if ran_vg && !just_captured_any && (!step_use_bdf || step_bdf_graphed) && c >= 2 && c <= 32 && bmtp_k <= 15 {
                                        let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                        if bdf_ema_n[c][bmtp_k] == 0 { bdf_ema_ms[c][bmtp_k] = dt_ms; }
                                        else { bdf_ema_ms[c][bmtp_k] = bdf_ema_ms[c][bmtp_k] * 0.75 + dt_ms * 0.25; }
                                        bdf_ema_n[c][bmtp_k] = bdf_ema_n[c][bmtp_k].saturating_add(1);
                                    }
                                }
                                let mut freed_any = false;
                                for bi in 0..c {
                                    let slot = slots[bi] as usize;
                                    let n_accept = na_vec[bi];
                                    let bonus = bonus_vec[bi];
                                    let mut remove_slot = false;
                                    if let Some(st_s) = active_slots[slot].as_mut() {
                                        let mut emitted_list: Vec<i32> = Vec::with_capacity(n_accept + 1);
                                        for k in 0..n_accept { emitted_list.push(drafts[bi][k] as i32); }
                                        emitted_list.push(bonus);
                                        let mut p2_new = ple_prev2s[bi];
                                        HostPleTable35::advance_prev2(&mut p2_new, &cand_per_slot[bi][0..=n_accept]);
                                        st_s.ple_prev2 = p2_new;
                                        st_s.pos += n_accept + 1;
                                        st_s.spec_stats.record_spec_step(n_accept + 1);
                                        st_s.has_last_hyper = true;
                                        let trials = (n_accept + 1).min(bmtp_k) as f32;
                                        st_s.bmtp_acc_num = st_s.bmtp_acc_num * 0.65 + (n_accept as f32);
                                        st_s.bmtp_acc_den = st_s.bmtp_acc_den * 0.65 + trials;
                                        for &raw_nt in &emitted_list {
                                            let nt = if let Some(tb) = &mut st_s.think_budget { tb.filter(raw_nt).0 } else { raw_nt };
                                            let is_eos = nt as i64 == EOS_ID || nt == 248046;
                                            if is_eos {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "stop",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                remove_slot = true;
                                                break;
                                            }
                                            st_s.generated.push(nt);
                                            observe_tok(&mut st_s.in_thinking, &mut st_s.answer_tokens, &mut st_s.think_tokens, nt);
                                            st_s.cur_tok = nt as i64;
                                            st_s.suffix_hist.push(nt as i64);
                                            let mut hit_stop = false;
                                            if st_s.stop_strs.is_empty() {
                                                let chunk = tok.decode(&st_s.generated[st_s.emitted_tok_idx..], false);
                                                if !chunk.is_empty() && !chunk.ends_with('\u{FFFD}') {
                                                    st_s.emitted_bytes += chunk.len();
                                                    st_s.emitted_tok_idx = st_s.generated.len();
                                                    if st_s.tx.send(TokEvent::Delta(chunk)).is_err() { remove_slot = true; break; }
                                                }
                                            } else {
                                                let mut out_txt = tok.decode(&st_s.generated, false);
                                                for stp in &st_s.stop_strs {
                                                    if !stp.is_empty() {
                                                        if let Some(idx) = out_txt.find(stp) { out_txt.truncate(idx); hit_stop = true; }
                                                    }
                                                }
                                                let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                                if safe_end > st_s.emitted_bytes {
                                                    if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() { remove_slot = true; break; }
                                                    st_s.emitted_bytes = safe_end;
                                                }
                                            }
                                            if hit_stop {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "stop",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                remove_slot = true;
                                                break;
                                            }
                                            if hit_max_new(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref()) || st_s.pos + 1 >= max_seq {
                                                let _ = st_s.tx.send(TokEvent::Done {
                                                    finish_reason: "length",
                                                    prompt_tokens: st_s.prompt_tokens,
                                                    completion_tokens: st_s.generated.len(),
                                                    reasoning_tokens: st_s.think_budget.as_ref().map(|tb| tb.total_think_tokens()).unwrap_or(st_s.think_tokens),
                                                    think_budget_forced: st_s.think_budget.as_ref().map(|tb| tb.forced_count > 0).unwrap_or(false),
                                                    spec_stats: st_s.spec_stats,
                                                });
                                                remove_slot = true;
                                                break;
                                            }
                                        }
                                    }
                                    if remove_slot {
                                        active_slots[slot] = None;
                                        let mut pt = shared_page_table.lock().unwrap();
                                        kv_pool.free_slot(slot, &mut pt);
                                        freed_any = true;
                                    }
                                }
                                if freed_any {
                                    kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                    mark_pt_dirty();
                                }
                                active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                            }
                            bar.wait();
                        }
                    }
                }
            }));
        }
        for h in handles { h.join().map_err(|_| "thread panic".to_string())??; }
        Ok(())
    }


}

#[cfg(feature = "cuda")]
pub use cuda_impl::{run_q35_tp1_serve, run_q35_tp2_mtp_generate, run_q35_tp2_serve, run_q35_tp4_serve};
