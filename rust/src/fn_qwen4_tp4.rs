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

const NUM_LAYERS: usize = 48;
const H: usize = 2560;
const HC: usize = 4;
const HC_H: usize = 10240;
const HC_LR: usize = 320;
const NUM_EXPERTS: usize = 512;
const EXPERTS_PER_RANK: usize = 128;
const TOP_K: usize = 10;
const MOE_INTER: usize = 640;
const SHARED_INTER: usize = 640;
const SHARED_INTER_RANK: usize = 160;
const VOCAB: usize = 248320;
const EOS_ID: i64 = 248044;
const PLE_LAYER: usize = 1;
const PLE_SHARDS: usize = 128;
const PLE_SHARD_ROWS: usize = 2_500_012;
const PLE_HEAD_DIM: usize = 160;
const PLE_NGRAM_HEADS: usize = 16;
const GDN_NKH_RANK: usize = 4;
const GDN_NVH_RANK: usize = 12;
const GDN_CONV_CH_RANK: usize = 2560;
const GDN_Z_RANK: usize = 1536;
const GQA_NQH_RANK: usize = 6;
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
    let mut map = HashMap::with_capacity(230_000);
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
fn f32_to_f16_u16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007fffff) >> 13;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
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
        for i in 0..n {
            out.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        }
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

fn read_f32_vec(map: &HashMap<String, TensorLoc>, key: &str) -> Result<Vec<f32>, String> {
    let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
    let raw = read_bytes(loc)?;
    if loc.dtype == "BF16" {
        let n = raw.len() / 2;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])));
        }
        Ok(out)
    } else if loc.dtype == "F32" {
        let n = raw.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]));
        }
        Ok(out)
    } else {
        Err(format!("unexpected f32/bf16 dtype {} for {}", loc.dtype, key))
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

pub struct HostPleTable {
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

impl HostPleTable {
    fn load(map: &HashMap<String, TensorLoc>) -> Result<Self, String> {
        let pref = format!("model.language_model.layers.{}.ple.ple_embedding", PLE_LAYER);
        let m_v = read_i64_vec(map, &format!("{}.layer_multipliers", pref))?;
        let vs_v = read_i64_vec(map, &format!("{}.ngram_heads_vocab_sizes", pref))?;
        let off_v = read_i64_vec(map, &format!("{}.ngram_heads_offsets", pref))?;
        let ws_v = read_f32_vec(map, &format!("{}.ngram_embedding.weight_scale", pref))?;
        if m_v.len() != 3 || vs_v.len() != PLE_NGRAM_HEADS || off_v.len() != PLE_NGRAM_HEADS || ws_v.is_empty() {
            return Err("PLE metadata shape mismatch".into());
        }
        let mut multipliers = [0i64; 3];
        multipliers.copy_from_slice(&m_v);
        let mut vocab_sizes = [0i64; PLE_NGRAM_HEADS];
        vocab_sizes.copy_from_slice(&vs_v);
        let mut offsets = [0i64; PLE_NGRAM_HEADS];
        offsets.copy_from_slice(&off_v);
        let weight_scale = ws_v[0];
        let mut fp8_lut = [0u16; 256];
        for b in 0..256usize {
            fp8_lut[b] = f32_to_f16_u16(fp8_e4m3_to_f32(b as u8) * weight_scale);
        }
        let mut shard_locs = Vec::with_capacity(PLE_SHARDS);
        for s in 0..PLE_SHARDS {
            let k = format!("{}.ngram_embedding.shard_{}.weight", pref, s);
            let loc = map.get(&k).ok_or_else(|| format!("missing PLE shard {}", k))?.clone();
            shard_locs.push(loc);
        }
        let mut shard_files = Vec::with_capacity(shard_locs.len());
        for loc in &shard_locs {
            shard_files.push(File::open(&loc.file).map_err(|e| e.to_string())?);
        }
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
            multipliers,
            vocab_sizes,
            offsets,
            fp8_lut,
            shard_locs,
            shard_files,
            #[cfg(unix)] mmaps,
            #[cfg(unix)] shard_mmap_idx,
        })
    }

    fn lookup_sequence(&self, prev2: &mut [i64; 2], input_ids: &[i64]) -> Result<Vec<u16>, String> {
        let mut hist = Vec::with_capacity(2 + input_ids.len());
        hist.push(prev2[0]);
        hist.push(prev2[1]);
        hist.extend_from_slice(input_ids);
        let total = hist.len();
        if total >= 2 {
            prev2[0] = hist[total - 2];
            prev2[1] = hist[total - 1];
        }

        let mut last_eos = vec![-1isize; total];
        let mut cur_eos: isize = -1;
        for i in 0..total {
            last_eos[i] = cur_eos;
            if hist[i] == EOS_ID {
                cur_eos = i as isize;
            }
        }
        let shift_at = |i: usize, sh: usize| -> i64 {
            if sh == 0 {
                return hist[i];
            }
            let seg_start = last_eos[i] + 1;
            let pos_in_seg = (i as isize) - seg_start;
            if pos_in_seg >= (sh as isize) && i >= sh {
                hist[i - sh]
            } else {
                EOS_ID
            }
        };
        let mut out = vec![0u16; input_ids.len() * H];
        let mut row_buf = [0u8; PLE_HEAD_DIM];
        let lut = &self.fp8_lut;
        for (ti, pos) in (2..total).enumerate() {
            let t0 = shift_at(pos, 0);
            let t1 = shift_at(pos, 1);
            let t2 = shift_at(pos, 2);
            let mix2 = t0.wrapping_mul(self.multipliers[0]) ^ t1.wrapping_mul(self.multipliers[1]);
            let mix3 = mix2 ^ t2.wrapping_mul(self.multipliers[2]);
            for h_idx in 0..PLE_NGRAM_HEADS {
                let mixed = if h_idx < 8 { mix2 } else { mix3 };
                let vs = self.vocab_sizes[h_idx];
                let rem = mixed.rem_euclid(vs);
                let gid = (rem + self.offsets[h_idx]) as usize;
                let shard_id = gid / PLE_SHARD_ROWS;
                let local_row = gid % PLE_SHARD_ROWS;
                let loc = &self.shard_locs[shard_id];
                let byte_off = loc.data_start + (local_row * PLE_HEAD_DIM) as u64;
                let dst_base = ti * H + h_idx * PLE_HEAD_DIM;
                #[cfg(unix)]
                if let Some(midx) = self.shard_mmap_idx[shard_id] {
                    if let Some(src_bytes) = self.mmaps[midx].slice(byte_off as usize, PLE_HEAD_DIM) {
                        for d in 0..PLE_HEAD_DIM {
                            out[dst_base + d] = lut[src_bytes[d] as usize];
                        }
                        continue;
                    }
                }
                read_exact_at_compat(&self.shard_files[shard_id], &mut row_buf, byte_off).map_err(|e| e.to_string())?;
                for d in 0..PLE_HEAD_DIM {
                    out[dst_base + d] = lut[row_buf[d] as usize];
                }
            }
        }
        Ok(out)
    }
}

pub fn audit_fn_full_cpu_only(model_dir: &str) -> Result<(), String> {
    let dir = Path::new(model_dir);
    let map = index_model_dir(dir)?;
    let mut missing = Vec::new();
    let mut non_expert_bytes_per_rank: usize = 0;
    let mut expert_bytes_per_rank: usize = 0;

    let mut req = |k: &str, div: usize| {
        if let Some(loc) = map.get(k) {
            let f16_bytes = if loc.dtype == "BF16" || loc.dtype == "F16" {
                loc.nbytes
            } else {
                loc.nbytes
            };
            non_expert_bytes_per_rank += f16_bytes / div;
        } else {
            missing.push(k.to_string());
        }
    };

    req("model.language_model.embed_tokens.weight", 4);
    req("lm_head.weight", 4);
    req("model.language_model.hyper_connection_mixer.hc_norm.weight", 1);
    req("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 1);
    req("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 1);

    let mut exp_missing = Vec::new();
    for l in 0..NUM_LAYERS {
        let p = format!("model.language_model.layers.{}", l);
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            req(&format!("{}.{}.hc_norm.weight", p, hc), 1);
            req(&format!("{}.{}.input_mix_weight_down.weight", p, hc), 1);
            req(&format!("{}.{}.input_mix_weight_up.weight", p, hc), 1);
            req(&format!("{}.{}.block_inject_weight.weight", p, hc), 1);
        }
        if l % 4 == 3 {
            req(&format!("{}.self_attn.q_proj.weight", p), 4);
            req(&format!("{}.self_attn.k_proj.weight", p), 2);
            req(&format!("{}.self_attn.v_proj.weight", p), 2);
            req(&format!("{}.self_attn.o_proj.weight", p), 4);
            req(&format!("{}.self_attn.q_norm.weight", p), 1);
            req(&format!("{}.self_attn.k_norm.weight", p), 1);
        } else {
            req(&format!("{}.linear_attn.in_proj_qkv.weight", p), 4);
            req(&format!("{}.linear_attn.in_proj_z.weight", p), 4);
            req(&format!("{}.linear_attn.in_proj_a.weight", p), 4);
            req(&format!("{}.linear_attn.in_proj_b.weight", p), 4);
            req(&format!("{}.linear_attn.conv1d.weight", p), 4);
            req(&format!("{}.linear_attn.A_log", p), 4);
            req(&format!("{}.linear_attn.dt_bias", p), 4);
            req(&format!("{}.linear_attn.norm.weight", p), 1);
            req(&format!("{}.linear_attn.out_proj.weight", p), 4);
        }
        req(&format!("{}.mlp.gate.weight", p), 1);
        req(&format!("{}.mlp.shared_expert.gate_proj.weight", p), 4);
        req(&format!("{}.mlp.shared_expert.up_proj.weight", p), 4);
        req(&format!("{}.mlp.shared_expert.down_proj.weight", p), 4);
        req(&format!("{}.mlp.shared_expert_gate.weight", p), 1);
        if l == PLE_LAYER {
            req(&format!("{}.ple.key_proj.weight", p), 1);
            req(&format!("{}.ple.value_proj.weight", p), 1);
            req(&format!("{}.ple.norm_key.weight", p), 1);
            req(&format!("{}.ple.norm_query.weight", p), 1);
            req(&format!("{}.ple.norm_conv.weight", p), 1);
            req(&format!("{}.ple.conv1d.weight", p), 1);
        }
        for e in 0..EXPERTS_PER_RANK {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suf in ["qweight", "qzeros", "scales"] {
                    let k = format!("{}.mlp.experts.{}.{}.{}", p, e, proj, suf);
                    if let Some(loc) = map.get(&k) {
                        expert_bytes_per_rank += loc.nbytes;
                    } else {
                        exp_missing.push(k);
                    }
                }
            }
        }
    }
    drop(req);
    missing.extend(exp_missing);

    let tok_path = dir.join("tokenizer.json");
    let tok = BpeTokenizer::from_tokenizer_json_file(tok_path.to_str().unwrap())?;
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "대한민국의 수도는 어디인가요?".into(),
    }];
    let prompt = format_qwen3_chat(&msgs, false, true);
    let ids_u32 = tok.encode(&prompt);
    let ids_i64: Vec<i64> = ids_u32.iter().map(|&x| x as i64).collect();
    let ple = HostPleTable::load(&map)?;
    let mut prev2 = [EOS_ID, EOS_ID];
    let ple_emb = ple.lookup_sequence(&mut prev2, &ids_i64)?;
    let nonzero = ple_emb.iter().filter(|&&v| v != 0 && v != 0x8000).count();

    let exp_gib = expert_bytes_per_rank as f64 / (1024.0 * 1024.0 * 1024.0);
    let non_gib = non_expert_bytes_per_rank as f64 / (1024.0 * 1024.0 * 1024.0);
    println!("=== [Lucy v1.1 QwenNext-Flash 풀 사전 검증 (CPU 전용 · GPU 0% 터치)] ===");
    println!("  체크포인트 텐서 수     : {}", map.len());
    println!("  필수 텐서 누락         : {} 개", missing.len());
    if !missing.is_empty() {
        return Err(format!("누락 텐서 발생 (샘플): {:?}", &missing[..missing.len().min(5)]));
    }
    println!("  4장 EP4/TP4 장당 VRAM  : 익스퍼트 {:.2} GiB + 비익스퍼트 {:.2} GiB = 총 {:.2} GiB / 32 GiB (여유 {:.2} GiB)",
        exp_gib, non_gib, exp_gib + non_gib, 32.0 - (exp_gib + non_gib));
    println!("  PLE 호스트 FP8 조회    : 128샤드 OK (mmap), scale={:.6}, 프롬프트 {}토큰 -> {}개 FP16 값 (0아님 {}개)",
        ple.fp8_lut[0x38], ids_i64.len(), ple_emb.len(), nonzero);
    println!("  실측 준비 상태         : 100% READY (--gen-fn-tp4 / --bench-fn-tp4 / --bench-fn-dp2-tp4)");
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn run_fn_tp4_generate(_model_dir: &str, _max_new_tokens: usize) -> Result<(), String> {
    Err("--features cuda 빌드 필요".into())
}

#[cfg(not(feature = "cuda"))]
pub fn run_fn_tp4_bench(_model_dir: &str, _dp2: bool) -> Result<(), String> {
    Err("--features cuda 빌드 필요".into())
}

#[cfg(feature = "cuda")]
mod cuda_rt {
    use super::*;
    use std::ffi::c_void;
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    extern "C" {
        fn v100_sm70_alloc_zero_copy(bytes: usize) -> *mut c_void;
        fn v100_sm70_set_ddio_mode(enabled: i32);
        fn v100_sm70_get_ddio_mode() -> i32;
        fn v100_sm70_device_info(dev: i32, cc_major: *mut i32, cc_minor: *mut i32, total_bytes: *mut u64, free_bytes: *mut u64) -> i32;
        fn v100_sm70_set_device(device_id: i32) -> i32;
        fn v100_sm70_enable_peer_access(dev_a: i32, dev_b: i32) -> i32;
        fn v100_sm70_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn v100_sm70_free(dev_ptr: *mut c_void) -> i32;
        fn v100_sm70_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_memset_zero(dst: *mut c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_p2p128_hc_inject_m1_graph(
            hyper_io: *mut c_void, inject_raw: *const c_void,
            ps0: *const *mut c_void, ps1: *const *mut c_void,
            local_flags: *mut u32, pf: *const *mut u32, pdf: *const *mut u32,
            d_ar_seq: *mut u32, bank: i32, rank: i32, world_size: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
            qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void,
            qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, s: i32, pos_offset: i32,
            nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_m1_indirect(
            qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void,
            qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, max_seq: i32, d_pos: *const i32,
            nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_m1_indirect(
            qi: *const c_void, gi: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void,
            max_seq: i32, d_pos: *const i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_inc_i32(d_p: *mut i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_up_mix_m1_f16(hnorm: *const c_void, hc_lr: *const c_void, up_w: *const c_void, mixed_out: *mut c_void, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_begin_capture(st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_end_instantiate(st: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn v100_sm70_q4_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;
        fn v100_sm70_q4_graph_destroy(exec: *mut c_void) -> i32;
        fn v100_sm70_qwen4_mtp_add_embed_f16(h4: *const c_void, e1: *const c_void, out4: *mut c_void, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_moe_fp16_ep4_f16(
            x_f16: *const c_void, gate_up_w: *const c_void, down_w: *const c_void,
            topk_ids: *const i32, topk_weights: *const f32, mid_f16: *mut c_void, y_f16: *mut c_void,
            m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, i: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        fn v100_sm70_p2p128_hc_inject_smallm_graph(
            hyper_io: *mut c_void, inject_raw: *const c_void,
            ps0: *const *mut c_void, ps1: *const *mut c_void,
            local_flags: *mut u32, pf: *const *mut u32, pdf: *const *mut u32,
            d_ar_seq: *mut u32, m: i32, bank: i32, rank: i32, world_size: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
            qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void,
            qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, s: i32, d_pos_off: *const i32,
            nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
            qi: *const c_void, gi: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void,
            s: i32, d_pos_off: *const i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_stream_create(out: *mut *mut c_void) -> i32;
        fn v100_sm70_stream_sync(st: *mut c_void) -> i32;
        fn v100_sm70_stream_destroy(st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_f16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_scale_silu_inplace_f16(x: *mut c_void, scale: f32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_swiglu_f16(g: *const c_void, u: *const c_void, o: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_expand_hc_f16(x: *const c_void, h: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_group_rmsnorm_f16(hi: *const c_void, w: *const c_void, ho: *mut c_void, m: i32, hc: i32, dim: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_mix_f16(hn: *const c_void, ml: *const c_void, mo: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_inject_f16(hi: *mut c_void, bo: *const c_void, ir: *const c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_gate_f16(kn: *const c_void, qn: *const c_void, v: *const c_void, go: *mut c_void, m: i32, hc: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_add_f16(gv: *const c_void, gn: *const c_void, cs: *mut c_void, cw: *const c_void, hi: *mut c_void, m: i32, c: i32, prefill: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_router_top10_f16(rl: *const c_void, ids: *mut i32, ws: *mut f32, m: i32, ne: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_shared_gate_add_f16(mo: *mut c_void, so: *const c_void, gs: *const c_void, m: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_down_silu_inj_f16(x: *const c_void, wd_i8: *const c_void, wd_sc: *const c_void, y_down: *mut c_void, wi_i8: *const c_void, wi_sc: *const c_void, y_inj: *mut c_void, m: i32, n_down: i32, n_inj: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_dual_linear_f16(x: *const c_void, w1_i8: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, w2_i8: *const c_void, s2: *const c_void, y2: *mut c_void, n2: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_triple_linear_f16(x: *const c_void, w1_i8: *const c_void, s1: *const c_void, y1: *mut c_void, n1: i32, w2_i8: *const c_void, s2: *const c_void, y2: *mut c_void, n2: i32, w3_i8: *const c_void, s3: *const c_void, y3: *mut c_void, n3: i32, m: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_sh_down_gate_add_f16(x: *const c_void, w_i8: *const c_void, sc: *const c_void, gs: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_batch_copy_slot_u4(dst_arr: *const *mut c_void, src_arr: *const *mut c_void, n_bufs: i32, bytes_per_buf: i32, dst_slot_off: i32, src_slot_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_moe_ep4_decode_f16(
            x: *const c_void,
            gqw: *const u32, gqz: *const u32, gsc: *const c_void,
            uqw: *const u32, uqz: *const u32, usc: *const c_void,
            dqw: *const u32, dqz: *const u32, dsc: *const c_void,
            ids: *const i32, ws: *const f32, mid: *mut c_void, y: *mut c_void,
            m: i32, tk: i32, e_start: i32, e_local: i32, dim: i32, inter: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(
            x: *const c_void,
            gqw: *const u32, gqz: *const u32, gsc: *const c_void,
            uqw: *const u32, uqz: *const u32, usc: *const c_void,
            dqw: *const u32, dqz: *const u32, dsc: *const c_void,
            ids: *const i32, ws: *const f32, y: *mut c_void,
            m: i32, tk: i32, e_start: i32, e_local: i32, dim: i32, inter: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_awq_g32_dequant_nk_f16(qw: *const u32, qz: *const u32, sc: *const c_void, out: *mut c_void, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gather_rows_f16(xin: *const c_void, idx: *const i32, xout: *mut c_void, me: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_scatter_add_weighted_f32(src: *const c_void, idx: *const i32, w: *const f32, y32: *mut f32, me: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f32_to_f16(src: *const f32, dst: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_batch_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_ab_batch_f16(x: *const c_void, wa: *const c_void, wb: *const c_void, al: *const f32, db: *const f32, dec: *mut f32, beta: *mut f32, b: i32, nvh: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, st32: *mut f32, out: *mut c_void, b: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, st32: *mut f32, out: *mut c_void, s: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_batch_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, b: i32, max_seq: i32, pos: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_batch_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, b: i32, max_seq: i32, seq_len: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prefill_causal_gated_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qsa_prep_qk_prefill_f16(qk_in: *const c_void, q_norm: *const c_void, k_norm: *const c_void, q_out: *mut c_void, blk_k: *mut c_void, s: i32, pos_off: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qsa_topk512_radix_f16(scores_4h: *const c_void, top_blocks: *mut i32, sub_c: i32, stride_blocks: i32, q_abs_start: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qsa_gqa_prefill_sparse_gated_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, top_blocks: *const i32, out: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_awq_g32_dequant_fast_nk_f16(qw: *const u32, qz: *const u32, sc: *const c_void, out: *mut c_void, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_awq_g32_dequant_gate_up_fast_nk_f16(gqw: *const u32, gqz: *const u32, gsc: *const c_void, uqw: *const u32, uqz: *const u32, usc: *const c_void, out: *mut c_void, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_swiglu_split_f16(gu: *const c_void, out: *mut c_void, m: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gather_rows_vec_f16(xin: *const c_void, idx: *const i32, xout: *mut c_void, me: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_gqa_prep_kv_int8_prefill_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc_i8: *mut c_void, vc_i8: *mut c_void, ks_f16: *mut c_void, vs_f16: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qsa_gqa_prefill_sparse_int8_gated_f16(q: *const c_void, g: *const c_void, kc_i8: *const c_void, vc_i8: *const c_void, ks_f16: *const c_void, vs_f16: *const c_void, top_blocks: *const i32, out: *mut c_void, s: i32, pos_off: i32, nqh: i32, nkvh: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qsa_gqa_prefill_sparse_int8_6h_gated_f16(q: *const c_void, g: *const c_void, kc_i8: *const c_void, vc_i8: *const c_void, ks_f16: *const c_void, vs_f16: *const c_void, top_blocks: *const i32, out: *mut c_void, s: i32, pos_off: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(hi: *const c_void, w: *const c_void, ho: *mut c_void, m: i32, hc: i32, dim: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_mix_vec_f16(hn: *const c_void, ml: *const c_void, mo: *mut c_void, m: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_nvlink_allreduce_hc_inject_vec_f16(hyper_io: *mut c_void, inj_raw: *const c_void, ps0: *const *mut c_void, ps1: *const *mut c_void, lf: *mut u32, pf: *const *mut u32, pdf: *const *mut u32, step: u32, m: i32, dim: i32, rank: i32, ws: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_prefill_2d_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, s: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_ab_act_f16(ai: *const c_void, bi: *const c_void, al: *const f32, db: *const f32, dec: *mut f32, beta: *mut f32, s: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_hc_up_mix_multim_f16(hn: *const c_void, lr: *const c_void, upw: *const c_void, mo: *mut c_void, m: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_shared_gate_up_swiglu_multim_f16(x: *const c_void, wg: *const c_void, wu: *const c_void, out: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_repack_awq_g32_to_w4a8_g128(
            awq_qw: *const u32, awq_qz: *const u32, awq_sc: *const c_void,
            out_qw: *mut u32, out_sc: *mut c_void,
            e_local: i32, k: i32, n: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_fitq_t5_moe_ep4_f16(
            x: *const c_void,
            gt5: *const u8, ut5: *const u8, dt5: *const u8,
            topk_ids: *const i32, topk_w: *const f32, y: *mut c_void,
            m: i32, top_k: i32, e_start: i32, e_local: i32, h: i32, inter: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_w4a8_g128_moe_ep4_f16(
            x_f16: *const c_void,
            gate_qw: *const u32, gate_sc: *const c_void,
            up_qw: *const u32, up_sc: *const c_void,
            down_qw: *const u32, down_sc: *const c_void,
            topk_ids: *const i32, topk_weights: *const f32,
            y_f16: *mut c_void,
            m: i32, top_k: i32, e_start: i32, e_local: i32,
            h: i32, inter: i32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_w8a16_linear_f16(x: *const c_void, wi8: *const c_void, wsc: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_up_mix_multim_f16(hn: *const c_void, lr: *const c_void, ui8: *const c_void, usc: *const c_void, mo: *mut c_void, m: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(x: *const c_void, gi8: *const c_void, gsc: *const c_void, ui8: *const c_void, usc: *const c_void, out: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_nvlink_allreduce_p2p128_f16(src: *const c_void, dst: *mut c_void, ps0: *const *mut c_void, ps1: *const *mut c_void, lf: *mut u32, pf: *const *mut u32, pdf: *const *mut u32, step: u32, n: i32, rank: i32, ws: i32, st: *mut c_void) -> i32;
        fn v100_sm70_argmax_batch_f16(logits: *const c_void, b: i32, n: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_topk16_batch_f16(logits: *const c_void, b: i32, n: i32, out_ids: *mut i32, out_vals: *mut f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_router_topk_f16(rl: *const c_void, ids: *mut i32, ws: *mut f32, m: i32, ne: i32, tk: i32, st: *mut c_void) -> i32;
        fn v100_sm70_w8a16_hc_up_mix_2048_multim_f16(hn: *const c_void, lr: *const c_void, ui8: *const c_void, usc: *const c_void, mo: *mut c_void, m: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dequant_ct_awq_g32_to_f16(wp: *const u32, wz: *const u32, ws: *const c_void, out: *mut c_void, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_repack_ct_awq_g32_to_w4a8_g128(wp: *const u32, wz: *const u32, ws: *const c_void, oqw: *mut u32, osc: *mut c_void, el: i32, k: i32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_hc_mean_strided_f16(hc_in: *const c_void, mean_out: *mut c_void, m: i32, h: i32, out_stride: i32, out_offset: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f16(x: *const c_void, dyn_p: *const c_void, base: *const c_void, out: *mut c_void, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_qk_norm_rope_f16(qk: *mut c_void, nw: *const c_void, b: i32, nh: i32, hd: i32, pos_start: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_attn_f16(q: *const c_void, kc: *const c_void, vc: *const c_void, kn: *const c_void, vn: *const c_void, out: *mut c_void, b: i32, c: i32, lo: i32, pos_start: i32, win: i32, nh: i32, nkv: i32, hd: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_topk16_f16(logits: *const c_void, top_vals: *mut f32, top_ids: *mut i32, b: i32, v_shard: i32, vocab_offset: i32, st: *mut c_void) -> i32;
        fn v100_sm70_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_rmsnorm_f32_to_f16(x: *const f32, w: *const c_void, y: *mut c_void, b: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_add_f16_to_f32(dst: *mut f32, src: *const c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_f16_to_f32(src: *const c_void, dst: *mut f32, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_f32_out(x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_f16_linear_tc_f16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f32_to_f16(x: *const c_void, dyn_p: *const f32, base: *const c_void, out: *mut c_void, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_dyn_conv_f32_add_f32(x: *const f32, dyn_p: *const f32, base: *const c_void, res: *mut f32, b: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_swiglu_f16(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i32, st: *mut c_void) -> i32;
        fn v100_sm70_dflash2_topk16_mapped_f16(logits: *const c_void, v: i32, vmap: *const i32, part_v: *mut f32, part_i: *mut i32, top_v: *mut f32, top_i: *mut i32, b: i32, st: *mut c_void) -> i32;

        fn v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
            q: *const c_void, g: *const c_void,
            k_pool_i8: *const c_void, v_pool_i8: *const c_void,
            k_scale_f16: *const c_void, v_scale_f16: *const c_void,
            page_table: *const i32, slots: *const i32, pos_arr: *const i32,
            part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void,
            out: *mut c_void, b: i32, max_pages_per_slot: i32,
            nqh: i32, nkvh: i32, hd: i32, num_splits: i32, scale: f32, st: *mut c_void,
        ) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(gv: *const c_void, gn: *const c_void, cs: *mut c_void, cw: *const c_void, hio: *mut c_void, slots: *const i32, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_slots_f16(qi: *const c_void, cs: *mut c_void, cw: *const c_void, qo: *mut c_void, slots: *const i32, b: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(qkv: *const c_void, z: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, sf: *mut f32, out: *mut c_void, slots: *const i32, b: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_slots_f16(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, slots: *const i32, pos: *const i32, b: i32, max_seq: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_slots_f16(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void, slots: *const i32, pos: *const i32, b: i32, max_seq: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_prefill_paged_q8(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, ks: *mut c_void, vs: *mut c_void, pt: *const i32, slot: i32, max_pages_per_slot: i32, s: i32, pos_offset: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prefill_causal_gated_paged_q8(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, ks: *const c_void, vs: *const c_void, pt: *const i32, slot: i32, max_pages_per_slot: i32, out: *mut c_void, s: i32, pos_offset: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void, qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void, ks: *mut c_void, vs: *mut c_void, pt: *const i32, slots: *const i32, pos: *const i32, b: i32, max_pages_per_slot: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, ks: *const c_void, vs: *const c_void, pt: *const i32, slots: *const i32, pos: *const i32, out: *mut c_void, b: i32, max_pages_per_slot: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, st: *mut c_void) -> i32;
        fn v100_sm70_mem_free_mb() -> i32;
        fn v100_sm70_bdf_rmsnorm_f16_to_f16(x: *const c_void, w: *const c_void, y: *mut c_void, b: i32, h: i32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_dyn_conv_f16_to_f16(x: *const c_void, dyn_p: *const c_void, base: *const c_void, out: *mut c_void, c_loc: i32, b_blk: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_dyn_conv_f16_add_f32(x: *const c_void, dyn_p: *const c_void, base: *const c_void, res: *mut f32, c_loc: i32, b_blk: i32, h: i32, gs: i32, dyn_stride: i32, dyn_off: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_qk_norm_rope_batch_f16(qk: *mut c_void, nw: *const c_void, c_loc: i32, b_blk: i32, nh: i32, hd: i32, d_meta: *const i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_attn_ring_batch_f16(q: *const c_void, kc: *const c_void, vc: *const c_void, kn: *const c_void, vn: *const c_void, out: *mut c_void, c_loc: i32, b_blk: i32, d_meta: *const i32, win: i32, nh: i32, nkv: i32, hd: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_gather_pred_rows_off_f16(src: *const c_void, dst: *mut c_void, c_loc: i32, b_blk: i32, pred_start: i32, m_pred: i32, h: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bdf_kv_write_ring_batch_f16(k_in: *const c_void, v_in: *const c_void, k_norm: *const c_void, kc_all: *mut c_void, vc_all: *mut c_void, d_slots: *const i32, d_pos: *const i32, n_tok: i32, win: i32, nkv: i32, hd: i32, theta: f32, eps: f32, st: *mut c_void) -> i32;
        fn v100_sm70_bmtp_gather_rows_f16(src: *const c_void, row_ids: *const i32, dst: *mut c_void, b: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_bmtp_scatter_accept_hyper_f16(verify_hyper: *const c_void, slot_ids_c: *const i32, keep_k: *const i32, dst_last_hyper_slots: *mut c_void, c: i32, vm: i32, dim: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_dilated_conv_verify_batch_f16(gv: *const c_void, gn: *const c_void, cs: *const c_void, cw: *const c_void, hio: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_qwen4_ple_conv_commit_batch_f16(gn: *const c_void, cs: *mut c_void, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv1d_silu_verify_batch_f16(qi: *const c_void, cs: *const c_void, cw: *const c_void, qo: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, c: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_conv_commit_all30_f16(saved_qkv_in_ptrs: *const *const c_void, conv_state_ptrs: *const *mut c_void, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, c: i32, num_layers: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(qo: *const c_void, zb: *const c_void, dec: *const f32, beta: *const f32, nw: *const c_void, sf: *const f32, out: *mut c_void, slot_ids_c: *const i32, b_slots: i32, vm: i32, nkh: i32, nvh: i32, st: *mut c_void) -> i32;
        fn v100_sm70_gdn_rec_commit_all30_f16(saved_qkv_out_ptrs: *const *const c_void, saved_dec_ptrs: *const *const f32, saved_beta_ptrs: *const *const f32, state_f32_ptrs: *const *mut f32, slot_ids_c: *const i32, keep_k: *const i32, b_slots: i32, vm: i32, nkh: i32, nvh: i32, num_layers: i32, st: *mut c_void) -> i32;
        fn v100_sm70_paged_kv_gather_q8(kp: *const c_void, vp: *const c_void, ksp: *const c_void, vsp: *const c_void, pt: *const i32, slot: i32, max_pages: i32, ko: *mut c_void, vo: *mut c_void, kso: *mut c_void, vso: *mut c_void, plen: i32, kv_bpt: i32, sc_bpt: i32, st: *mut c_void) -> i32;
        fn v100_sm70_paged_kv_scatter_q8(ki: *const c_void, vi: *const c_void, ksi: *const c_void, vsi: *const c_void, pt: *const i32, slot: i32, max_pages: i32, kp: *mut c_void, vp: *mut c_void, ksp: *mut c_void, vsp: *mut c_void, plen: i32, kv_bpt: i32, sc_bpt: i32, st: *mut c_void) -> i32;
    }

    fn dbg_f16(ptr: *const c_void, st: *mut c_void, label: &str) {
        let mut h5 = [0u16; 5];
        unsafe { v100_sm70_memcpy_d2h(h5.as_mut_ptr() as *mut c_void, ptr, 10, st); v100_sm70_stream_sync(st); }
        let f5: Vec<f32> = h5.iter().map(|&u| {
            let sign = if (u & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
            let e = ((u >> 10) & 0x1f) as i32;
            let m = (u & 0x3ff) as i32;
            if e == 0 { sign * (m as f32) * 2f32.powi(-24) } else { sign * (1.0 + (m as f32)/1024.0) * 2f32.powi(e - 15) }
        }).collect();
        println!("[DEBUG_L0] {} = {:?}", label, f5);
    }
    fn dev_alloc(bytes: usize) -> Result<*mut c_void, String> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { v100_sm70_malloc(&mut p, bytes.max(256)) };
        if rc != 0 || p.is_null() { Err(format!("cudaMalloc failed {} bytes", bytes)) } else { Ok(p) }
    }
    fn upload_u16(v: &[u16], st: *mut c_void) -> Result<*mut c_void, String> {
        let bytes = v.len() * 2;
        let p = dev_alloc(bytes)?;
        unsafe { v100_sm70_memcpy_h2d(p, v.as_ptr() as *const c_void, bytes, st) };
        Ok(p)
    }
    fn upload_f32(v: &[f32], st: *mut c_void) -> Result<*mut f32, String> {
        let bytes = v.len() * 4;
        let p = dev_alloc(bytes)?;
        unsafe { v100_sm70_memcpy_h2d(p, v.as_ptr() as *const c_void, bytes, st) };
        Ok(p as *mut f32)
    }
    fn upload_bytes(v: &[u8], st: *mut c_void) -> Result<*mut c_void, String> {
        let p = dev_alloc(v.len())?;
        unsafe { v100_sm70_memcpy_h2d(p, v.as_ptr() as *const c_void, v.len(), st) };
        Ok(p)
    }
    #[derive(Clone, Copy)]
    struct W8Mat { i8p: *mut c_void, sc: *mut c_void }
    #[inline]
    fn f16_u16_to_f32_fast(u: u16) -> f32 {
        let sign = if (u & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((u >> 10) & 0x1f) as i32;
        let m = (u & 0x3ff) as i32;
        if e == 0 { sign * (m as f32) * 5.9604645e-8f32 } else { sign * (1.0 + (m as f32) * 9.765625e-4f32) * f32::from_bits(((e - 15 + 127) as u32) << 23) }
    }
    fn upload_w8a16(v: &[u16], rows: usize, cols: usize, st: *mut c_void) -> Result<W8Mat, String> {
        let mut qi = vec![0u8; rows * cols];
        let mut sc_u16 = vec![0u16; rows];
        for r in 0..rows {
            let row = &v[r * cols..(r + 1) * cols];
            let mut amax = 0.0f32;
            for &u in row {
                let a = f16_u16_to_f32_fast(u).abs();
                if a > amax { amax = a; }
            }
            let sc = (amax / 127.0f32).max(1e-8f32);
            let inv = 1.0f32 / sc;
            sc_u16[r] = f32_to_f16_u16(sc);
            let dst = &mut qi[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let q = (f16_u16_to_f32_fast(row[c]) * inv).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q as u8;
            }
        }
        Ok(W8Mat { i8p: upload_bytes(&qi, st)?, sc: upload_u16(&sc_u16, st)? })
    }
    fn slice_rows_u16(src: &[u16], cols: usize, r0: usize, rn: usize) -> Vec<u16> {
        src[r0 * cols..(r0 + rn) * cols].to_vec()
    }
    fn slice_cols_u16(src: &[u16], rows: usize, cols: usize, c0: usize, cn: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(rows * cn);
        for r in 0..rows {
            out.extend_from_slice(&src[r * cols + c0..r * cols + c0 + cn]);
        }
        out
    }

    struct HcWeights {
        hc_norm: *mut c_void,
        down: *mut c_void,
        up: *mut c_void,
        inject: *mut c_void,
    }
    struct PleGpuWeights {
        key_proj: *mut c_void,
        value_proj: *mut c_void,
        norm_key: *mut c_void,
        norm_query: *mut c_void,
        norm_conv: *mut c_void,
        conv1d: *mut c_void,
    }
    struct GdnWeights {
        in_qkv: *mut c_void,
        in_z: *mut c_void,
        in_a: *mut c_void,
        in_b: *mut c_void,
        conv1d: *mut c_void,
        a_log: *mut f32,
        dt_bias: *mut f32,
        norm_w: *mut c_void,
        out_proj: *mut c_void,
    }
    struct GqaWeights {
        q_proj: *mut c_void,
        k_proj: *mut c_void,
        v_proj: *mut c_void,
        o_proj: *mut c_void,
        q_norm: *mut c_void,
        k_norm: *mut c_void,
    }
    enum AttnBlock { Gdn(GdnWeights), Gqa(GqaWeights) }
    struct MoeWeights {
        router: *mut c_void,
        sh_gate: *mut c_void,
        sh_up: *mut c_void,
        sh_down: *mut c_void,
        sh_gate_scalar: *mut c_void,
        gate_qw: *mut u32, gate_qz: *mut u32, gate_sc: *mut c_void,
        up_qw: *mut u32, up_qz: *mut u32, up_sc: *mut c_void,
        down_qw: *mut u32, down_qz: *mut u32, down_sc: *mut c_void,
    }
    struct LayerGpu {
        ple: Option<PleGpuWeights>,
        attn_hc: HcWeights,
        attn: AttnBlock,
        mlp_hc: HcWeights,
        moe: MoeWeights,
    }

    fn load_hc(map: &HashMap<String, TensorLoc>, pref: &str, use_combine: bool, st: *mut c_void) -> Result<HcWeights, String> {
        let hc_norm = upload_u16(&read_f16_u16_vec(map, &format!("{}.hc_norm.weight", pref))?, st)?;
        let down = upload_u16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_down.weight", pref))?, st)?;
        let up = upload_u16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_up.weight", pref))?, st)?;
        let inject = if use_combine {
            upload_u16(&read_f16_u16_vec(map, &format!("{}.block_inject_weight.weight", pref))?, st)?
        } else {
            std::ptr::null_mut()
        };
        Ok(HcWeights { hc_norm, down, up, inject })
    }

    fn pack_local_experts(map: &HashMap<String, TensorLoc>, l: usize, e_start: usize, proj: &str, st: *mut c_void) -> Result<(*mut u32, *mut u32, *mut c_void), String> {
        let mut qw_all = Vec::new();
        let mut qz_all = Vec::new();
        let mut sc_all = Vec::new();
        for e in e_start..(e_start + EXPERTS_PER_RANK) {
            let base = format!("model.language_model.layers.{}.mlp.experts.{}.{}", l, e, proj);
            qw_all.extend_from_slice(&read_bytes(map.get(&format!("{}.qweight", base)).ok_or("missing qw")?)?);
            qz_all.extend_from_slice(&read_bytes(map.get(&format!("{}.qzeros", base)).ok_or("missing qz")?)?);
            sc_all.extend_from_slice(&read_bytes(map.get(&format!("{}.scales", base)).ok_or("missing sc")?)?);
        }
        let d_qw = upload_bytes(&qw_all, st)? as *mut u32;
        let d_qz = upload_bytes(&qz_all, st)? as *mut u32;
        let d_sc = upload_bytes(&sc_all, st)?;
        Ok((d_qw, d_qz, d_sc))
    }

    #[derive(Clone, Copy)]
    struct P2pRing {
        s0: [usize; 4],
        s1: [usize; 4],
        flags: [usize; 4],
        done_flags: [usize; 4],
    }

    fn run_island(model_dir: &str, devs: [i32; 4], max_new_tokens: usize, run_bench: bool) -> Result<(), String> {
        let dir = Path::new(model_dir);
        let map = Arc::new(index_model_dir(dir)?);
        let ple_host = Arc::new(HostPleTable::load(&map)?);
        let embed_host = Arc::new(read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);

        let max_m: usize = if run_bench { 4096 } else { 128 };
        let force_ddio = std::env::var("LUCY_FORCE_DDIO").map(|v| v == "1").unwrap_or(false);
        let compiled_ddio = unsafe { v100_sm70_get_ddio_mode() != 0 };
        let mut all_p2p = !force_ddio && !compiled_ddio;
        if all_p2p {
            for a in 0..4 {
                for b in 0..4 {
                    if a != b && unsafe { v100_sm70_enable_peer_access(devs[a], devs[b]) } != 0 {
                        all_p2p = false;
                    }
                }
            }
        }
        let use_p2p = all_p2p;
        unsafe { v100_sm70_set_ddio_mode(if use_p2p { 0 } else { 1 }); }
        let mut s0 = [0usize; 4];
        let mut s1 = [0usize; 4];
        let mut fl = [0usize; 4];
        let mut df = [0usize; 4];
        for r in 0..4 {
            unsafe { v100_sm70_set_device(devs[r]); }
            if use_p2p {
                s0[r] = dev_alloc(max_m * H * 2)? as usize;
                s1[r] = dev_alloc(max_m * H * 2)? as usize;
                fl[r] = dev_alloc(64 * 4)? as usize;
                df[r] = dev_alloc(64 * 4)? as usize;
            } else {
                s0[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
                s1[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
                fl[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                df[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                if s0[r] == 0 || s1[r] == 0 || fl[r] == 0 || df[r] == 0 { return Err("alloc_zero_copy failed".into()); }
            }
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(4));
        let next_tok_shared = Arc::new(std::sync::atomic::AtomicI32::new(0));
        let argmax_slots: Arc<[std::sync::atomic::AtomicU64; 4]> = Arc::new([std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]);
        let mut handles = Vec::new();

        for r in 0..4 {
            let map = Arc::clone(&map);
            let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host);
            let tok = Arc::clone(&tok);
            let bar = Arc::clone(&bar);
            let next_tok_shared = Arc::clone(&next_tok_shared);
            let argmax_slots = Arc::clone(&argmax_slots);
            let dev = devs[r];
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                unsafe { v100_sm70_set_device(dev); }
                let mut st: *mut c_void = std::ptr::null_mut();
                unsafe { v100_sm70_stream_create(&mut st); }
                let e_start = r * EXPERTS_PER_RANK;

                let t_load = Instant::now();
                let mut layers = Vec::with_capacity(NUM_LAYERS);
                for l in 0..NUM_LAYERS {
                    let p = format!("model.language_model.layers.{}", l);
                    let ple = if l == PLE_LAYER {
                        Some(PleGpuWeights {
                            key_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.key_proj.weight", p))?, st)?,
                            value_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.value_proj.weight", p))?, st)?,
                            norm_key: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_key.weight", p))?, st)?,
                            norm_query: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_query.weight", p))?, st)?,
                            norm_conv: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_conv.weight", p))?, st)?,
                            conv1d: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.conv1d.weight", p))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc(&map, &format!("{}.attn_hyper_connection", p), true, st)?;
                    let mlp_hc = load_hc(&map, &format!("{}.mlp_hyper_connection", p), true, st)?;
                    let attn = if l % 4 == 3 {
                        let qp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.q_proj.weight", p))?;
                        let kp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.k_proj.weight", p))?;
                        let vp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.v_proj.weight", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.self_attn.o_proj.weight", p))?;
                        let kv_idx = r / 2;
                        AttnBlock::Gqa(GqaWeights {
                            q_proj: upload_u16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), st)?,
                            k_proj: upload_u16(&slice_rows_u16(&kp_full, H, kv_idx * GQA_HD, GQA_HD), st)?,
                            v_proj: upload_u16(&slice_rows_u16(&vp_full, H, kv_idx * GQA_HD, GQA_HD), st)?,
                            o_proj: upload_u16(&slice_cols_u16(&op_full, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_qkv.weight", p))?;
                        let mut qkv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * 1536, 1536));
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * 1536, 1536));
                        let z_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_z.weight", p))?;
                        let a_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_a.weight", p))?;
                        let b_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_b.weight", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.out_proj.weight", p))?;
                        AttnBlock::Gdn(GdnWeights {
                            in_qkv: upload_u16(&qkv_sh, st)?,
                            in_z: upload_u16(&slice_rows_u16(&z_full, H, r * GDN_Z_RANK, GDN_Z_RANK), st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            dt_bias: upload_f32(&db_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_u16(&slice_cols_u16(&op_full, H, 48 * 128, r * GDN_Z_RANK, GDN_Z_RANK), st)?,
                        })
                    };
                    let sh_g_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.gate_proj.weight", p))?;
                    let sh_u_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.up_proj.weight", p))?;
                    let sh_d_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.down_proj.weight", p))?;
                    let use_w4a8_b = std::env::var("LUCY_MOE_W4A8_G128").map(|v| v != "0").unwrap_or(true);
                    let (mut gate_qw, mut gate_qz, mut gate_sc) = pack_local_experts(&map, l, e_start, "gate_proj", st)?;
                    let (mut up_qw, mut up_qz, mut up_sc) = pack_local_experts(&map, l, e_start, "up_proj", st)?;
                    let (mut down_qw, mut down_qz, mut down_sc) = pack_local_experts(&map, l, e_start, "down_proj", st)?;
                    if use_w4a8_b {
                        let repack = |qw: *mut u32, qz: *mut u32, sc: *mut c_void, kd: usize, nd: usize| -> Result<(*mut u32, *mut c_void), String> {
                            let nqw = dev_alloc(EXPERTS_PER_RANK * nd * (kd / 8) * 4)? as *mut u32;
                            let nsc = dev_alloc(EXPERTS_PER_RANK * nd * (kd / 128) * 2)?;
                            unsafe {
                                assert_eq!(v100_sm70_repack_awq_g32_to_w4a8_g128(qw, qz, sc, nqw, nsc, EXPERTS_PER_RANK as i32, kd as i32, nd as i32, st), 0);
                                v100_sm70_stream_sync(st);
                                v100_sm70_free(qw as *mut c_void); v100_sm70_free(qz as *mut c_void); v100_sm70_free(sc);
                            }
                            Ok((nqw, nsc))
                        };
                        let (gqw, gsc) = repack(gate_qw, gate_qz, gate_sc, H, MOE_INTER)?;
                        let (uqw, usc) = repack(up_qw, up_qz, up_sc, H, MOE_INTER)?;
                        let (dqw, dsc) = repack(down_qw, down_qz, down_sc, MOE_INTER, H)?;
                        gate_qw = gqw; gate_qz = std::ptr::null_mut(); gate_sc = gsc;
                        up_qw = uqw; up_qz = std::ptr::null_mut(); up_sc = usc;
                        down_qw = dqw; down_qz = std::ptr::null_mut(); down_sc = dsc;
                    }
                    let moe = MoeWeights {
                        router: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.gate.weight", p))?, st)?,
                        sh_gate: upload_u16(&slice_rows_u16(&sh_g_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_up: upload_u16(&slice_rows_u16(&sh_u_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_down: upload_u16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc,
                    };
                    layers.push(LayerGpu { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc(&map, "model.language_model.hyper_connection_mixer", false, st)?;
                let vocab_rank = VOCAB / 4;
                let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                let lm_head = upload_u16(&slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank), st)?;
                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();
                if r == 0 {
                    println!("[Lucy Qwen4-Exp GPU {:?}] 48층 EP4/TP4 로드 완료: {:.2}s", devs, t_load.elapsed().as_secs_f64());
                }

                let max_seq: usize = if run_bench { 4224 } else { 2560 };
                let d_x_in = dev_alloc(max_m * H * 2)?;
                let d_hyper = dev_alloc(max_m * HC_H * 2)?;
                let d_hnorm = dev_alloc(max_m * HC_H * 2)?;
                let d_hc_lr = dev_alloc(max_m * HC_LR * 2)?;
                let d_hc_ml = dev_alloc(max_m * HC_H * 2)?;
                let d_hc_inj = dev_alloc(max_m * HC * 2)?;
                let d_mixed = dev_alloc(max_m * H * 2)?;
                let d_blk_out = dev_alloc(max_m * H * 2)?;
                let d_ar_out = dev_alloc(max_m * H * 2)?;
                let d_ple_emb = dev_alloc(max_m * H * 2)?;
                let d_ple_k = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_kn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_qn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_v = dev_alloc(max_m * H * 2)?;
                let d_ple_gv = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_gn = dev_alloc(max_m * HC_H * 2)?;
                let d_ple_conv_st = dev_alloc(max_m.min(256) * 9 * HC_H * 2)?;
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
                let d_moe_mid = dev_alloc(max_m * TOP_K * MOE_INTER * 2)?;
                let d_sh_g = dev_alloc(max_m * SHARED_INTER_RANK * 2)?;
                let d_sh_u = dev_alloc(max_m * SHARED_INTER_RANK * 2)?;
                let d_sh_o = dev_alloc(max_m * H * 2)?;
                let d_sh_gs = dev_alloc(max_m * 2)?;

                let d_w_deq = dev_alloc(H * MOE_INTER * 2)?;
                let d_x_gath = dev_alloc(max_m * H * 2)?;
                let d_e_g = dev_alloc(max_m * MOE_INTER * 2)?;
                let d_e_u = dev_alloc(max_m * MOE_INTER * 2)?;
                let d_e_o = dev_alloc(max_m * H * 2)?;
                let d_y_f32 = dev_alloc(max_m * H * 4)? as *mut f32;
                let d_gath_idx = dev_alloc(max_m * TOP_K * 4)? as *mut i32;
                let d_gath_w = dev_alloc(max_m * TOP_K * 4)? as *mut f32;
                let d_logits = dev_alloc(vocab_rank * 2)?;
                let d_arg_id = dev_alloc(128 * 4)? as *mut i32;
                let d_arg_val = dev_alloc(128 * 4)? as *mut f32;

                let mut gdn_conv_st = Vec::new();
                let mut gdn_rec_st = Vec::new();
                let mut gqa_k_cache = Vec::new();
                let mut gqa_v_cache = Vec::new();
                for l in 0..NUM_LAYERS {
                    if l % 4 == 3 {
                        let kc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                        let vc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD * 2)?;
                        unsafe {
                            v100_sm70_memset_zero(kc, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                            v100_sm70_memset_zero(vc, max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                        }
                        gqa_k_cache.push(kc);
                        gqa_v_cache.push(vc);
                    } else {
                        let cs = dev_alloc(3 * GDN_CONV_CH_RANK * 2)?;
                        let rs = dev_alloc(GDN_NVH_RANK * 128 * 128 * 4)? as *mut f32;
                        unsafe {
                            v100_sm70_memset_zero(cs, 3 * GDN_CONV_CH_RANK * 2, st);
                            v100_sm70_memset_zero(rs as *mut c_void, GDN_NVH_RANK * 128 * 128 * 4, st);
                        }
                        gdn_conv_st.push(cs);
                        gdn_rec_st.push(rs);
                    }
                }
                unsafe { v100_sm70_memset_zero(d_ple_conv_st, 9 * HC_H * 2, st); }

                let ps0_host = [ring.s0[0] as *mut c_void, ring.s0[1] as *mut c_void, ring.s0[2] as *mut c_void, ring.s0[3] as *mut c_void];
                let ps1_host = [ring.s1[0] as *mut c_void, ring.s1[1] as *mut c_void, ring.s1[2] as *mut c_void, ring.s1[3] as *mut c_void];
                let pf_host = [ring.flags[0] as *mut u32, ring.flags[1] as *mut u32, ring.flags[2] as *mut u32, ring.flags[3] as *mut u32];
                let pdf_host = [(ring.flags[0] + 8) as *mut u32, (ring.flags[1] + 8) as *mut u32, (ring.flags[2] + 8) as *mut u32, (ring.flags[3] + 8) as *mut u32];
                let d_ps0 = dev_alloc(32)? as *mut *mut c_void;
                let d_ps1 = dev_alloc(32)? as *mut *mut c_void;
                let d_pf = dev_alloc(32)? as *mut *mut u32;
                let d_pdf = dev_alloc(32)? as *mut *mut u32;
                unsafe {
                    v100_sm70_memcpy_h2d(d_ps0 as *mut c_void, ps0_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_ps1 as *mut c_void, ps1_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pf as *mut c_void, pf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pdf as *mut c_void, pdf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_stream_sync(st);
                }
                let mut ar_step: u32 = 1;
                let cur_ar_src = |step: u32| -> *mut c_void {
                    if (step & 1) == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void }
                };

                let run_hc_mix = |hc: &HcWeights, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    v100_sm70_f16_linear_f16(d_hnorm, hc.down, d_hc_lr, m, HC_LR as i32, HC_H as i32, st);
                    v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), m * HC_LR as i32, st);
                    if m == 1 {
                        v100_sm70_qwen4_hc_up_mix_m1_f16(d_hnorm, d_hc_lr, hc.up, d_mixed, st);
                    } else {
                        v100_sm70_f16_linear_f16(d_hc_lr, hc.up, d_hc_ml, m, HC_H as i32, HC_LR as i32, st);
                        v100_sm70_qwen4_hc_mix_f16(d_hnorm, d_hc_ml, d_mixed, m, HC as i32, H as i32, st);
                    }
                    if need_inj {
                        v100_sm70_f16_linear_f16(d_hnorm, hc.inject, d_hc_inj, m, HC as i32, HC_H as i32, st);
                    }
                };

                let do_allreduce = |m: i32, step: u32| unsafe {
                    let src = cur_ar_src(step);
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        src, d_ar_out, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, 4, st,
                    );
                };

                let use_legacy_moe = std::env::var("LUCY_MOE_LEGACY").map(|v| v == "1").unwrap_or(false);
                let force_dp4a_m1 = std::env::var("LUCY_MOE_DP4A_M1").map(|v| v == "1").unwrap_or(false);
                let run_moe = |moe: &MoeWeights, m: usize, out_buf: *mut c_void| unsafe {
                    let mi = m as i32;
                    v100_sm70_f16_linear_f16(d_mixed, moe.router, d_router, mi, NUM_EXPERTS as i32, H as i32, st);
                    v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, st);
                    if !use_legacy_moe && (m >= 2 || force_dp4a_m1) {

                        v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(
                            d_mixed,
                            moe.gate_qw, moe.gate_qz, moe.gate_sc,
                            moe.up_qw, moe.up_qz, moe.up_sc,
                            moe.down_qw, moe.down_qz, moe.down_sc,
                            d_topk_ids, d_topk_w, out_buf,
                            mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else if m <= 512 {
                        v100_sm70_qwen4_moe_ep4_decode_f16(
                            d_mixed,
                            moe.gate_qw, moe.gate_qz, moe.gate_sc,
                            moe.up_qw, moe.up_qz, moe.up_sc,
                            moe.down_qw, moe.down_qz, moe.down_sc,
                            d_topk_ids, d_topk_w, d_moe_mid, out_buf,
                            mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else {

                        let mut h_ids = vec![0i32; m * TOP_K];
                        let mut h_w = vec![0f32; m * TOP_K];
                        v100_sm70_memcpy_d2h(h_ids.as_mut_ptr() as *mut c_void, d_topk_ids as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_memcpy_d2h(h_w.as_mut_ptr() as *mut c_void, d_topk_w as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_stream_sync(st);
                        let mut buckets: Vec<(Vec<i32>, Vec<f32>)> = (0..EXPERTS_PER_RANK).map(|_| (Vec::new(), Vec::new())).collect();
                        for tok_i in 0..m {
                            for tk in 0..TOP_K {
                                let eid = h_ids[tok_i * TOP_K + tk] as usize;
                                if eid >= e_start && eid < e_start + EXPERTS_PER_RANK {
                                    let le = eid - e_start;
                                    buckets[le].0.push(tok_i as i32);
                                    buckets[le].1.push(h_w[tok_i * TOP_K + tk]);
                                }
                            }
                        }
                        let mut flat_idx = Vec::with_capacity(m * TOP_K / 3);
                        let mut flat_w = Vec::with_capacity(m * TOP_K / 3);
                        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(EXPERTS_PER_RANK);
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
                            v100_sm70_gather_rows_f16(d_mixed, p_idx, d_x_gath, me, H as i32, st);
                            v100_sm70_awq_g32_dequant_nk_f16(moe.gate_qw.add(le * qw_gu_st), moe.gate_qz.add(le * qz_gu_st), (moe.gate_sc as *const u16).add(le * sc_gu_st) as *const c_void, d_w_deq, H as i32, MOE_INTER as i32, st);
                            v100_sm70_f16_linear_f16(d_x_gath, d_w_deq, d_e_g, me, MOE_INTER as i32, H as i32, st);
                            v100_sm70_awq_g32_dequant_nk_f16(moe.up_qw.add(le * qw_gu_st), moe.up_qz.add(le * qz_gu_st), (moe.up_sc as *const u16).add(le * sc_gu_st) as *const c_void, d_w_deq, H as i32, MOE_INTER as i32, st);
                            v100_sm70_f16_linear_f16(d_x_gath, d_w_deq, d_e_u, me, MOE_INTER as i32, H as i32, st);
                            v100_sm70_swiglu_f16(d_e_g, d_e_u, d_e_g, me * MOE_INTER as i32, st);
                            v100_sm70_awq_g32_dequant_nk_f16(moe.down_qw.add(le * qw_dn_st), moe.down_qz.add(le * qz_dn_st), (moe.down_sc as *const u16).add(le * sc_dn_st) as *const c_void, d_w_deq, MOE_INTER as i32, H as i32, st);
                            v100_sm70_f16_linear_f16(d_e_g, d_w_deq, d_e_o, me, H as i32, MOE_INTER as i32, st);
                            v100_sm70_scatter_add_weighted_f32(d_e_o, p_idx, p_w, d_y_f32, me, H as i32, st);
                        }
                        v100_sm70_f32_to_f16(d_y_f32, out_buf, mi * H as i32, st);
                    }

                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_up, d_sh_u, mi, SHARED_INTER_RANK as i32, H as i32, st);
                    v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, mi * SHARED_INTER_RANK as i32, st);
                    v100_sm70_f16_linear_f16(d_sh_g, moe.sh_down, d_sh_o, mi, H as i32, SHARED_INTER_RANK as i32, st);
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                    v100_sm70_qwen4_shared_gate_add_f16(out_buf, d_sh_o, d_sh_gs, mi, H as i32, st);
                };

                let msgs = vec![ChatMessage { role: "user".into(), content: "대한민국의 수도인 서울의 역사와 특징을 세 문장으로 설명해 주세요.".into() }];
                let prompt = format_qwen3_chat(&msgs, false, true);
                let prompt_ids: Vec<i64> = tok.encode(&prompt).into_iter().map(|x| x as i64).collect();
                let mut ple_prev2 = [EOS_ID, EOS_ID];
                let mut generated: Vec<i32> = Vec::new();
                let mut cur_pos: usize = 0;
                let mut decode_t0 = Instant::now();

                let d_pos = dev_alloc(4)? as *mut i32;
                let d_ar_seq = dev_alloc(4)? as *mut u32;
                let mut decode_graph: *mut c_void = std::ptr::null_mut();
                let total_steps = prompt_ids.len() + max_new_tokens;
                let mut cur_tok = prompt_ids[0];
                for step in 0..total_steps {
                    if step == prompt_ids.len() {
                        let pos_i32 = cur_pos as i32;
                        let seq_u32 = ar_step;
                        unsafe {
                            v100_sm70_memcpy_h2d(d_pos as *mut c_void, &pos_i32 as *const i32 as *const c_void, 4, st);
                            v100_sm70_memcpy_h2d(d_ar_seq as *mut c_void, &seq_u32 as *const u32 as *const c_void, 4, st);
                            v100_sm70_stream_sync(st);
                        }

                        let capture_bank0 = (ar_step & 1) as i32;
                        let capture_bank1 = ((ar_step + 1) & 1) as i32;
                        let ar_buf0 = if capture_bank0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                        let ar_buf1 = if capture_bank1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                        unsafe {
                            assert_eq!(v100_sm70_q4_graph_begin_capture(st), 0);
                            v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, 1, HC as i32, H as i32, st);
                            let mut gi = 0usize;
                            let mut qi = 0usize;
                            for l in 0..NUM_LAYERS {
                                let lg = &layers[l];
                                if let Some(ple) = &lg.ple {
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, 1, HC_H as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, 1, H as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, 1, HC as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, 1, HC_H as i32, 0, st);
                                }
                                run_hc_mix(&lg.attn_hc, 1, true);
                                match &lg.attn {
                                    AttnBlock::Gdn(g) => {
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, 1, GDN_CONV_CH_RANK as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, 1, GDN_Z_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, 1, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, 1, GDN_NVH_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, 1, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                        v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_buf0, 1, H as i32, GDN_Z_RANK as i32, st);
                                        gi += 1;
                                    }
                                    AttnBlock::Gqa(a) => {
                                        v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_m1_indirect(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                            d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi],
                                            max_seq as i32, d_pos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                        );
                                        v100_sm70_qwen35_gqa_decode_gated_m1_indirect(
                                            d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi], d_gqa_out,
                                            max_seq as i32, d_pos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_buf0, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                        qi += 1;
                                    }
                                }
                                v100_sm70_p2p128_hc_inject_m1_graph(
                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                                    d_ar_seq, capture_bank0, r as i32, 4, st,
                                );
                                run_hc_mix(&lg.mlp_hc, 1, true);
                                run_moe(&lg.moe, 1, ar_buf1);
                                v100_sm70_p2p128_hc_inject_m1_graph(
                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                                    d_ar_seq, capture_bank1, r as i32, 4, st,
                                );
                            }
                            run_hc_mix(&final_hc, 1, false);
                            v100_sm70_f16_linear_f16(d_mixed, lm_head, d_logits, 1, vocab_rank as i32, H as i32, st);
                            v100_sm70_argmax_batch_f16(d_logits, 1, vocab_rank as i32, d_arg_id, d_arg_val, st);
                            v100_sm70_inc_i32(d_pos, st);
                            assert_eq!(v100_sm70_q4_graph_end_instantiate(st, &mut decode_graph), 0);
                            v100_sm70_stream_sync(st);
                        }
                        bar.wait();
                        decode_t0 = Instant::now();
                    }
                    let tid = if step < prompt_ids.len() { prompt_ids[step] } else { cur_tok };
                    let emb_slice = &embed_host[(tid as usize) * H..(tid as usize + 1) * H];
                    let ple_slice = ple_host.lookup_sequence(&mut ple_prev2, &[tid])?;
                    if !decode_graph.is_null() {
                        let mut loc_id: i32 = 0;
                        let mut loc_val: f32 = -1e30;
                        unsafe {
                            v100_sm70_memcpy_h2d(d_x_in, emb_slice.as_ptr() as *const c_void, H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, ple_slice.as_ptr() as *const c_void, H * 2, st);
                            v100_sm70_q4_graph_launch(decode_graph, st);
                            v100_sm70_memcpy_d2h(&mut loc_id as *mut i32 as *mut c_void, d_arg_id as *const c_void, 4, st);
                            v100_sm70_memcpy_d2h(&mut loc_val as *mut f32 as *mut c_void, d_arg_val as *const c_void, 4, st);
                            v100_sm70_stream_sync(st);
                        }
                        let gid = (r * vocab_rank) as u32 + (loc_id as u32);
                        argmax_slots[r].store(((loc_val.to_bits() as u64) << 32) | (gid as u64), std::sync::atomic::Ordering::Release);
                        bar.wait();
                        let mut best_v = -1e30f32;
                        let mut nt: i32 = 0;
                        for k in 0..4 {
                            let p = argmax_slots[k].load(std::sync::atomic::Ordering::Acquire);
                            let v = f32::from_bits((p >> 32) as u32);
                            let id = (p & 0xFFFF_FFFF) as i32;
                            if v > best_v { best_v = v; nt = id; }
                        }
                        cur_tok = nt as i64;
                        generated.push(nt);
                        cur_pos += 1;
                        ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                        if nt as i64 == EOS_ID || nt == 248046 { break; }
                        continue;
                    }
                    unsafe {
                        v100_sm70_memcpy_h2d(d_x_in, emb_slice.as_ptr() as *const c_void, H * 2, st);
                        v100_sm70_memcpy_h2d(d_ple_emb, ple_slice.as_ptr() as *const c_void, H * 2, st);
                        v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, 1, HC as i32, H as i32, st);
                    }
                    let do_prof = r == 0 && step + 1 == prompt_ids.len() && std::env::var("LUCY_PROF").is_ok();
                    let mut t_hc = 0.0f64; let mut t_attn = 0.0f64; let mut t_ar = 0.0f64;
                    let mut t_moe = 0.0f64; let mut t_sh = 0.0f64;
                    let mut gdn_idx = 0usize;
                    let mut gqa_idx = 0usize;
                    for l in 0..NUM_LAYERS {
                        let lg = &layers[l];
                        if let Some(ple) = &lg.ple {
                            unsafe {
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, 1, HC_H as i32, H as i32, st);
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, 1, H as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, 1, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, 1, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, 1, HC as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, 1, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, 1, HC_H as i32, 0, st);
                            }
                        }
                        let tp0 = if do_prof { unsafe { v100_sm70_stream_sync(st); } Instant::now() } else { decode_t0 };
                        run_hc_mix(&lg.attn_hc, 1, true);
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_hc += tp0.elapsed().as_secs_f64() * 1000.0; }
                        let tp1 = if do_prof { Instant::now() } else { decode_t0 };
                        let ar_in = cur_ar_src(ar_step);
                        match &lg.attn {
                            AttnBlock::Gdn(g) => {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, 1, GDN_CONV_CH_RANK as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, 1, GDN_Z_RANK as i32, H as i32, st);
                                    v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, gdn_conv_st[gdn_idx], g.conv1d, d_qkv_out, 1, GDN_CONV_CH_RANK as i32, st);
                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, 1, GDN_NVH_RANK as i32, H as i32, st);
                                    v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gdn_idx], d_gdn_out, 1, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_in, 1, H as i32, GDN_Z_RANK as i32, st);
                                }
                                gdn_idx += 1;
                            }
                            AttnBlock::Gqa(a) => {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_qwen35_gqa_prep_kv_batch_f16(
                                        d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[gqa_idx], gqa_v_cache[gqa_idx],
                                        1, max_seq as i32, cur_pos as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                    );
                                    v100_sm70_qwen35_gqa_decode_gated_batch_f16(
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[gqa_idx], gqa_v_cache[gqa_idx], d_gqa_out,
                                        1, max_seq as i32, (cur_pos + 1) as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                    );
                                    v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_in, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                }
                                gqa_idx += 1;
                            }
                        }
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_attn += tp1.elapsed().as_secs_f64() * 1000.0; }
                        let tp2 = if do_prof { Instant::now() } else { decode_t0 };
                        do_allreduce(1, ar_step); ar_step = ar_step.wrapping_add(1);
                        unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st); }
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_ar += tp2.elapsed().as_secs_f64() * 1000.0; }
                        let tp3 = if do_prof { Instant::now() } else { decode_t0 };
                        run_hc_mix(&lg.mlp_hc, 1, true);
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_hc += tp3.elapsed().as_secs_f64() * 1000.0; }
                        let tp4 = if do_prof { Instant::now() } else { decode_t0 };
                        let moe_in = cur_ar_src(ar_step);
                        run_moe(&lg.moe, 1, moe_in);
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_moe += tp4.elapsed().as_secs_f64() * 1000.0; }
                        let tp5 = if do_prof { Instant::now() } else { decode_t0 };
                        do_allreduce(1, ar_step); ar_step = ar_step.wrapping_add(1);
                        unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st); }
                        if do_prof { unsafe { v100_sm70_stream_sync(st); } t_ar += tp5.elapsed().as_secs_f64() * 1000.0; }
                    }
                    if do_prof {
                        println!("[PROF 1-tok] HC={:.2}ms  Attn(GDN+GQA)={:.2}ms  MoE+Router+Shared={:.2}ms  AR+Inj={:.2}ms  Sum={:.2}ms", t_hc, t_attn, t_moe, t_ar, t_hc+t_attn+t_moe+t_ar);
                    }
                    run_hc_mix(&final_hc, 1, false);
                    if step + 1 >= prompt_ids.len() {
                        let mut loc_id: i32 = 0;
                        let mut loc_val: f32 = -1e30;
                        unsafe {
                            v100_sm70_f16_linear_f16(d_mixed, lm_head, d_logits, 1, vocab_rank as i32, H as i32, st);
                            v100_sm70_argmax_batch_f16(d_logits, 1, vocab_rank as i32, d_arg_id, d_arg_val, st);
                            v100_sm70_memcpy_d2h(&mut loc_id as *mut i32 as *mut c_void, d_arg_id as *const c_void, 4, st);
                            v100_sm70_memcpy_d2h(&mut loc_val as *mut f32 as *mut c_void, d_arg_val as *const c_void, 4, st);
                            v100_sm70_stream_sync(st);
                        }
                        let gid = (r * vocab_rank) as u32 + (loc_id as u32);
                        argmax_slots[r].store(((loc_val.to_bits() as u64) << 32) | (gid as u64), std::sync::atomic::Ordering::Release);
                        bar.wait();
                        let mut best_v = -1e30f32;
                        let mut nt: i32 = 0;
                        for k in 0..4 {
                            let p = argmax_slots[k].load(std::sync::atomic::Ordering::Acquire);
                            let v = f32::from_bits((p >> 32) as u32);
                            let id = (p & 0xFFFF_FFFF) as i32;
                            if v > best_v { best_v = v; nt = id; }
                        }
                        cur_tok = nt as i64;
                        generated.push(nt);
                        if nt as i64 == EOS_ID || nt == 248046 { break; }
                    }
                    cur_pos += 1;
                }
                if r == 0 {
                    let dt = decode_t0.elapsed().as_secs_f64();
                    let tps = generated.len() as f64 / dt.max(1e-6);
                    println!("[Lucy Qwen4-Exp GPU {:?}] 단일 E2E: {}토큰 / {:.2}s = {:.2} tok/s ({:.2} ms/tok)",
                        devs, generated.len(), dt, tps, 1000.0 / tps.max(1e-6));
                    println!("  출력: {}", tok.decode(&generated, false));
                }

                if run_bench {
                    for &seq_s in &[512usize, 2048usize, 4096usize] {
                        let ids: Vec<i64> = (0..seq_s).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
                        let mut h_emb = Vec::with_capacity(seq_s * H);
                        for &id in &ids {
                            h_emb.extend_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]);
                        }
                        let mut p2 = [EOS_ID, EOS_ID];
                        let h_ple = ple_host.lookup_sequence(&mut p2, &ids)?;
                        unsafe {
                            v100_sm70_memset_zero(d_ple_conv_st, 9 * HC_H * 2, st);
                            for cs in &gdn_conv_st { v100_sm70_memset_zero(*cs, 3 * GDN_CONV_CH_RANK * 2, st); }
                            for rs in &gdn_rec_st { v100_sm70_memset_zero(*rs as *mut c_void, GDN_NVH_RANK * 128 * 128 * 4, st); }
                            v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, seq_s * H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, seq_s * H * 2, st);
                            v100_sm70_stream_sync(st);
                        }
                        bar.wait();
                        let t0 = Instant::now();
                        let si = seq_s as i32;
                        unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, si, HC as i32, H as i32, st); }
                        let mut gdn_idx = 0usize;
                        let mut gqa_idx = 0usize;
                        for l in 0..NUM_LAYERS {
                            let lg = &layers[l];
                            if let Some(ple) = &lg.ple {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, si, HC_H as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, si, H as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, si, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, si, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, si, HC as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, si, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, si, HC_H as i32, 1, st);
                                }
                            }
                            run_hc_mix(&lg.attn_hc, si, true);
                            let ar_in = cur_ar_src(ar_step);
                            match &lg.attn {
                                AttnBlock::Gdn(g) => {
                                    unsafe {
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, si, GDN_CONV_CH_RANK as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, si, GDN_Z_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, gdn_conv_st[gdn_idx], g.conv1d, d_qkv_out, si, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, si, GDN_NVH_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gdn_idx], d_gdn_out, si, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                        v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_in, si, H as i32, GDN_Z_RANK as i32, st);
                                    }
                                    gdn_idx += 1;
                                }
                                AttnBlock::Gqa(a) => {
                                    unsafe {
                                        v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, si, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, si, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, si, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                            d_gqa_q, d_gqa_gate, gqa_k_cache[gqa_idx], gqa_v_cache[gqa_idx],
                                            si, 0, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                        );
                                        v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                                            d_gqa_q, d_gqa_gate, gqa_k_cache[gqa_idx], gqa_v_cache[gqa_idx], d_gqa_out,
                                            si, 0, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_in, si, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                    }
                                    gqa_idx += 1;
                                }
                            }
                            do_allreduce(si, ar_step); ar_step = ar_step.wrapping_add(1);
                            unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, si, HC as i32, H as i32, st); }
                            run_hc_mix(&lg.mlp_hc, si, true);
                            let moe_in = cur_ar_src(ar_step);
                            run_moe(&lg.moe, seq_s, moe_in);
                            do_allreduce(si, ar_step); ar_step = ar_step.wrapping_add(1);
                            unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, si, HC as i32, H as i32, st); }
                        }
                        run_hc_mix(&final_hc, si, false);
                        unsafe { v100_sm70_stream_sync(st); }
                        bar.wait();
                        if r == 0 {
                            let dt = t0.elapsed().as_secs_f64();
                            println!("[Lucy Qwen4-Exp GPU {:?}] Causal Prefill pp{}: TTFT {:.1} ms -> {:.1} tok/s (1섬)",
                                devs, seq_s, dt * 1000.0, seq_s as f64 / dt.max(1e-6));
                        }
                    }

                    for &p in &gdn_conv_st { unsafe { v100_sm70_free(p); } }
                    for &p in &gdn_rec_st { unsafe { v100_sm70_free(p as *mut c_void); } }
                    for &p in &gqa_k_cache { unsafe { v100_sm70_free(p); } }
                    for &p in &gqa_v_cache { unsafe { v100_sm70_free(p); } }
                    let b_max_seq: usize = 64;
                    for &bm in &[16usize, 32usize, 64usize, 128usize, 256usize] {
                        let bmi = bm as i32;
                        let mut b_gdn_conv = Vec::with_capacity(36);
                        let mut b_gdn_rec = Vec::with_capacity(36);
                        let mut b_gqa_k = Vec::with_capacity(12);
                        let mut b_gqa_v = Vec::with_capacity(12);
                        let mut alloc_ok = true;
                        for l in 0..NUM_LAYERS {
                            if l % 4 == 3 {
                                match (dev_alloc(bm * b_max_seq * GQA_NKVH_RANK * GQA_HD * 2), dev_alloc(bm * b_max_seq * GQA_NKVH_RANK * GQA_HD * 2)) {
                                    (Ok(kc), Ok(vc)) => {
                                        unsafe {
                                            v100_sm70_memset_zero(kc, bm * b_max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                                            v100_sm70_memset_zero(vc, bm * b_max_seq * GQA_NKVH_RANK * GQA_HD * 2, st);
                                        }
                                        b_gqa_k.push(kc); b_gqa_v.push(vc);
                                    }
                                    _ => { alloc_ok = false; break; }
                                }
                            } else {
                                match (dev_alloc(bm * 3 * GDN_CONV_CH_RANK * 2), dev_alloc(bm * GDN_NVH_RANK * 128 * 128 * 4)) {
                                    (Ok(cs), Ok(rs_p)) => {
                                        unsafe {
                                            v100_sm70_memset_zero(cs, bm * 3 * GDN_CONV_CH_RANK * 2, st);
                                            v100_sm70_memset_zero(rs_p, bm * GDN_NVH_RANK * 128 * 128 * 4, st);
                                        }
                                        b_gdn_conv.push(cs); b_gdn_rec.push(rs_p as *mut f32);
                                    }
                                    _ => { alloc_ok = false; break; }
                                }
                            }
                        }
                        if !alloc_ok {
                            for &p in &b_gdn_conv { unsafe { v100_sm70_free(p); } }
                            for &p in &b_gdn_rec { unsafe { v100_sm70_free(p as *mut c_void); } }
                            for &p in &b_gqa_k { unsafe { v100_sm70_free(p); } }
                            for &p in &b_gqa_v { unsafe { v100_sm70_free(p); } }
                            if r == 0 { println!("[Lucy Qwen4-Exp GPU {:?}] Batch M={} OOM skip", devs, bm); }
                            continue;
                        }
                        let mut b_emb = vec![0u16; bm * H];
                        let mut b_ple = vec![0u16; bm * H];
                        let mut p2 = [EOS_ID, EOS_ID];
                        let one_ple = ple_host.lookup_sequence(&mut p2, &[prompt_ids[0]])?;
                        for bi in 0..bm {
                            let tid = prompt_ids[bi % prompt_ids.len()] as usize;
                            b_emb[bi * H..(bi + 1) * H].copy_from_slice(&embed_host[tid * H..(tid + 1) * H]);
                            b_ple[bi * H..(bi + 1) * H].copy_from_slice(&one_ple);
                        }
                        unsafe {
                            v100_sm70_memset_zero(d_ple_conv_st, bm * 9 * HC_H * 2, st);
                            v100_sm70_memcpy_h2d(d_x_in, b_emb.as_ptr() as *const c_void, bm * H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, b_ple.as_ptr() as *const c_void, bm * H * 2, st);
                            v100_sm70_stream_sync(st);
                        }
                        bar.wait();
                        let n_steps = 12usize;
                        let mut bt0 = Instant::now();
                        for bs in 0..(n_steps + 2) {
                            if bs == 2 {
                                unsafe { v100_sm70_stream_sync(st); }
                                bar.wait();
                                bt0 = Instant::now();
                            }
                            unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, bmi, HC as i32, H as i32, st); }
                            let mut gi = 0usize;
                            let mut qi = 0usize;
                            for l in 0..NUM_LAYERS {
                                let lg = &layers[l];
                                if let Some(ple) = &lg.ple {
                                    unsafe {
                                        v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, bmi, HC_H as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, bmi, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, bmi, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, bmi, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, bmi, HC as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, bmi, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, bmi, HC_H as i32, 0, st);
                                    }
                                }
                                run_hc_mix(&lg.attn_hc, bmi, true);
                                let ar_in = cur_ar_src(ar_step);
                                match &lg.attn {
                                    AttnBlock::Gdn(g) => {
                                        unsafe {
                                            v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, bmi, GDN_CONV_CH_RANK as i32, H as i32, st);
                                            v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, bmi, GDN_Z_RANK as i32, H as i32, st);
                                            v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, b_gdn_conv[gi], g.conv1d, d_qkv_out, bmi, GDN_CONV_CH_RANK as i32, st);
                                            v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, bmi, GDN_NVH_RANK as i32, H as i32, st);
                                            v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, b_gdn_rec[gi], d_gdn_out, bmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                            v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_in, bmi, H as i32, GDN_Z_RANK as i32, st);
                                        }
                                        gi += 1;
                                    }
                                    AttnBlock::Gqa(a) => {
                                        unsafe {
                                            v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, bmi, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                            v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, bmi, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                            v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, bmi, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                            v100_sm70_qwen35_gqa_prep_kv_batch_f16(
                                                d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                d_gqa_q, d_gqa_gate, b_gqa_k[qi], b_gqa_v[qi],
                                                bmi, b_max_seq as i32, bs as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                            );
                                            v100_sm70_qwen35_gqa_decode_gated_batch_f16(
                                                d_gqa_q, d_gqa_gate, b_gqa_k[qi], b_gqa_v[qi], d_gqa_out,
                                                bmi, b_max_seq as i32, (bs + 1) as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                            );
                                            v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_in, bmi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                        }
                                        qi += 1;
                                    }
                                }
                                do_allreduce(bmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, bmi, HC as i32, H as i32, st); }
                                run_hc_mix(&lg.mlp_hc, bmi, true);
                                let moe_in = cur_ar_src(ar_step);
                                run_moe(&lg.moe, bm, moe_in);
                                do_allreduce(bmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, bmi, HC as i32, H as i32, st); }
                            }
                            run_hc_mix(&final_hc, bmi, false);
                        }
                        unsafe { v100_sm70_stream_sync(st); }
                        bar.wait();
                        if r == 0 {
                            let dt = bt0.elapsed().as_secs_f64();
                            let tot_tps = (bm * n_steps) as f64 / dt.max(1e-6);
                            println!("[Lucy Qwen4-Exp GPU {:?}] Batch M={:3}/섬: {:.1} tok/s (1섬) | {:.2} tok/s/req | {:.2} ms/step",
                                devs, bm, tot_tps, tot_tps / bm as f64, (dt * 1000.0) / n_steps as f64);
                        }
                        for &p in &b_gdn_conv { unsafe { v100_sm70_free(p); } }
                        for &p in &b_gdn_rec { unsafe { v100_sm70_free(p as *mut c_void); } }
                        for &p in &b_gqa_k { unsafe { v100_sm70_free(p); } }
                        for &p in &b_gqa_v { unsafe { v100_sm70_free(p); } }
                    }
                }
                unsafe { v100_sm70_stream_destroy(st); }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| "thread panic".to_string())??;
        }
        Ok(())
    }

    fn read_f16_u16_slice(map: &HashMap<String, TensorLoc>, key: &str, start_elem: usize, count_elem: usize) -> Result<Vec<u16>, String> {
        let loc = map.get(key).ok_or_else(|| format!("missing tensor: {}", key))?;
        let mut f = File::open(&loc.file).map_err(|e| e.to_string())?;
        let byte_off = loc.data_start + (start_elem * 2) as u64;
        f.seek(SeekFrom::Start(byte_off)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; count_elem * 2];
        f.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(count_elem);
        if loc.dtype == "BF16" {
            for i in 0..count_elem {
                let b = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                out.push(f32_to_f16_u16(bf16_to_f32(b)));
            }
        } else {
            for i in 0..count_elem {
                out.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
        }
        Ok(out)
    }

    pub fn run_fn_tp4_mtp_generate(model_dir: &str, k_draft: usize, max_new_tokens: usize) -> Result<(), String> {
        let devs: [i32; 4] = std::env::var("LUCY_DEVS").ok().and_then(|v| {
            let ps: Vec<i32> = v.split(',').filter_map(|x| x.trim().parse::<i32>().ok()).collect();
            if ps.len() == 4 { Some([ps[0], ps[1], ps[2], ps[3]]) } else { None }
        }).unwrap_or([0i32, 1, 2, 3]);
        let dflash2_dir: Option<String> = std::env::var("LUCY_DFLASH2_DIR").ok().filter(|v| !v.is_empty());
        let use_dflash2 = dflash2_dir.is_some() && k_draft > 0;
        let hybrid_df = use_dflash2 && std::env::var("LUCY_HYBRID_DFLASH2").ok().as_deref() == Some("1");
        let k_mtp: usize = std::env::var("LUCY_HYBRID_KMTP").ok().and_then(|v| v.parse().ok()).unwrap_or(3usize).min(k_draft.max(1));
        let hybrid_promote_k: usize = std::env::var("LUCY_HYBRID_PROMOTE_K").ok().and_then(|v| v.parse().ok()).unwrap_or(k_mtp);
        let use_suffix_draft: bool = std::env::var("LUCY_SUFFIX_DRAFT").ok().as_deref() != Some("0") && (hybrid_df || !use_dflash2) && k_draft > 0;
        let df_map: Option<Arc<HashMap<String, TensorLoc>>> = if let Some(ref dd) = dflash2_dir {
            Some(Arc::new(index_model_dir(Path::new(dd))?))
        } else { None };
        let read_raw_u16 = |m: &HashMap<String, TensorLoc>, k: &str| -> Result<Vec<u16>, String> {
            let loc = m.get(k).ok_or_else(|| format!("missing {}", k))?;
            let raw = read_bytes(loc)?;
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n { out.push(u16::from_le_bytes([raw[2*i], raw[2*i+1]])); }
            Ok(out)
        };
        let df_sel_a: Arc<Vec<u16>> = Arc::new(if let Some(ref dm) = df_map { read_raw_u16(dm, "candidate_selector.predecessor_codebook")? } else { Vec::new() });
        let df_sel_b: Arc<Vec<u16>> = Arc::new(if let Some(ref dm) = df_map { read_raw_u16(dm, "candidate_selector.successor_codebook")? } else { Vec::new() });
        let df_out_shared: Arc<std::sync::Mutex<Vec<u16>>> = Arc::new(std::sync::Mutex::new(vec![0u16; k_draft.max(1) * H]));
        let df_hp_shared: Arc<std::sync::Mutex<Vec<f32>>> = Arc::new(std::sync::Mutex::new(vec![0.0f32; k_draft.max(1) * 256]));
        let df_topk_vals: Arc<std::sync::Mutex<Vec<Vec<f32>>>> = Arc::new(std::sync::Mutex::new(vec![vec![-1e30f32; k_draft.max(1) * 16]; 4]));
        let df_topk_ids: Arc<std::sync::Mutex<Vec<Vec<i32>>>> = Arc::new(std::sync::Mutex::new(vec![vec![0i32; k_draft.max(1) * 16]; 4]));
        let df_drafts_shared: Arc<std::sync::Mutex<Vec<i64>>> = Arc::new(std::sync::Mutex::new(vec![0i64; k_draft.max(1)]));
        let dir = Path::new(model_dir);
        let map = Arc::new(index_model_dir(dir)?);
        let ple_host = Arc::new(HostPleTable::load(&map)?);
        let embed_host = Arc::new(read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);

        let max_m: usize = (1 + k_draft).max(16);
        let force_ddio = std::env::var("LUCY_FORCE_DDIO").map(|v| v == "1").unwrap_or(false);
        let compiled_ddio = unsafe { v100_sm70_get_ddio_mode() != 0 };
        let mut all_p2p = !force_ddio && !compiled_ddio;
        if all_p2p {
            for a in 0..4 {
                for b in 0..4 {
                    if a != b && unsafe { v100_sm70_enable_peer_access(devs[a], devs[b]) } != 0 { all_p2p = false; }
                }
            }
        }
        let use_p2p = all_p2p;
        unsafe { v100_sm70_set_ddio_mode(if use_p2p { 0 } else { 1 }); }
        let mut s0 = [0usize; 4]; let mut s1 = [0usize; 4];
        let mut fl = [0usize; 4]; let mut df = [0usize; 4];
        for r in 0..4 {
            unsafe { v100_sm70_set_device(devs[r]); }
            if use_p2p {
                s0[r] = dev_alloc(max_m * H * 2)? as usize;
                s1[r] = dev_alloc(max_m * H * 2)? as usize;
                fl[r] = dev_alloc(64 * 4)? as usize;
                df[r] = dev_alloc(64 * 4)? as usize;
            } else {
                s0[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
                s1[r] = unsafe { v100_sm70_alloc_zero_copy(max_m * H * 2) } as usize;
                fl[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                df[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                if s0[r] == 0 || s1[r] == 0 || fl[r] == 0 || df[r] == 0 { return Err("alloc_zero_copy failed".into()); }
            }
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(4));
        let argmax_slots: Arc<Vec<[std::sync::atomic::AtomicU64; 4]>> = Arc::new(
            (0..max_m).map(|_| [
                std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
            ]).collect()
        );
        let mut handles = Vec::new();
        for r in 0..4 {
            let map = Arc::clone(&map); let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host); let tok = Arc::clone(&tok);
            let bar = Arc::clone(&bar); let argmax_slots = Arc::clone(&argmax_slots);
            let df_map = df_map.as_ref().map(Arc::clone); let dflash2_dir = dflash2_dir.clone();
            let df_sel_a = Arc::clone(&df_sel_a); let df_sel_b = Arc::clone(&df_sel_b);
            let df_out_shared = Arc::clone(&df_out_shared); let df_hp_shared = Arc::clone(&df_hp_shared);
            let df_topk_vals = Arc::clone(&df_topk_vals); let df_topk_ids = Arc::clone(&df_topk_ids);
            let df_drafts_shared = Arc::clone(&df_drafts_shared);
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
                struct W8Moe { router: W8Mat, sh_gate: W8Mat, sh_up: W8Mat, sh_down: W8Mat, sh_gate_scalar: *mut c_void, gate_qw: *mut u32, gate_qz: *mut u32, gate_sc: *mut c_void, up_qw: *mut u32, up_qz: *mut u32, up_sc: *mut c_void, down_qw: *mut u32, down_qz: *mut u32, down_sc: *mut c_void }
                struct W8Layer { ple: Option<PleGpuWeights>, attn_hc: W8Hc, attn: W8Attn, mlp_hc: W8Hc, moe: W8Moe }
                let load_hc_w8 = |pref: &str, use_inj: bool| -> Result<W8Hc, String> {
                    let hc_norm = upload_u16(&read_f16_u16_vec(&map, &format!("{}.hc_norm.weight", pref))?, st)?;
                    let down = upload_w8a16(&read_f16_u16_vec(&map, &format!("{}.input_mix_weight_down.weight", pref))?, HC_LR, HC_H, st)?;
                    let up = upload_w8a16(&read_f16_u16_vec(&map, &format!("{}.input_mix_weight_up.weight", pref))?, HC_H, HC_LR, st)?;
                    let inject = if use_inj { Some(upload_w8a16(&read_f16_u16_vec(&map, &format!("{}.block_inject_weight.weight", pref))?, HC, HC_H, st)?) } else { None };
                    Ok(W8Hc { hc_norm, down, up, inject })
                };
                let mut layers = Vec::with_capacity(NUM_LAYERS);
                for l in 0..NUM_LAYERS {
                    let p = format!("model.language_model.layers.{}", l);
                    let ple = if l == PLE_LAYER {
                        Some(PleGpuWeights {
                            key_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.key_proj.weight", p))?, st)?,
                            value_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.value_proj.weight", p))?, st)?,
                            norm_key: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_key.weight", p))?, st)?,
                            norm_query: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_query.weight", p))?, st)?,
                            norm_conv: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_conv.weight", p))?, st)?,
                            conv1d: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.conv1d.weight", p))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc_w8(&format!("{}.attn_hyper_connection", p), true)?;
                    let mlp_hc = load_hc_w8(&format!("{}.mlp_hyper_connection", p), true)?;
                    let attn = if l % 4 == 3 {
                        let qp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.q_proj.weight", p))?;
                        let kp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.k_proj.weight", p))?;
                        let vp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.v_proj.weight", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.self_attn.o_proj.weight", p))?;
                        let kv_idx = r / 2;
                        W8Attn::Gqa(W8Gqa {
                            q_proj: upload_w8a16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&slice_rows_u16(&kp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            v_proj: upload_w8a16(&slice_rows_u16(&vp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            o_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_qkv.weight", p))?;
                        let mut qkv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * 1536, 1536));
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * 1536, 1536));
                        let z_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_z.weight", p))?;
                        let a_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_a.weight", p))?;
                        let b_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_b.weight", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.out_proj.weight", p))?;
                        W8Attn::Gdn(W8Gdn {
                            in_qkv: upload_w8a16(&qkv_sh, GDN_CONV_CH_RANK, H, st)?,
                            in_z: upload_w8a16(&slice_rows_u16(&z_full, H, r * GDN_Z_RANK, GDN_Z_RANK), GDN_Z_RANK, H, st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            dt_bias: upload_f32(&db_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 48 * 128, r * GDN_Z_RANK, GDN_Z_RANK), H, GDN_Z_RANK, st)?,
                        })
                    };
                    let sh_g_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.gate_proj.weight", p))?;
                    let sh_u_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.up_proj.weight", p))?;
                    let sh_d_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.down_proj.weight", p))?;
                    let fitq_dir_cli = std::env::var("LUCY_FITQ_GGUF_DIR").ok().filter(|s| !s.is_empty());
                    let (gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc, router_vec) = if let Some(ref fdir) = fitq_dir_cli {
                        let gidx = crate::gguf_fitq::GgufFitqIndex::open(fdir)?;
                        if r == 0 && l == 0 { println!("[Lucy FITQ_T5] Loading 5.125bpw MoE experts from {}", fdir); }
                        let gb = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_gate_exps.weight", l), e_start, EXPERTS_PER_RANK, MOE_INTER, H)?;
                        let ub = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_up_exps.weight", l), e_start, EXPERTS_PER_RANK, MOE_INTER, H)?;
                        let db = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_down_exps.weight", l), e_start, EXPERTS_PER_RANK, H, MOE_INTER)?;
                        let rv = gidx.read_bf16_as_f16(&format!("blk.{}.ffn_gate_inp.weight", l))?;
                        (upload_bytes(&gb, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(),
                         upload_bytes(&ub, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(),
                         upload_bytes(&db, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(), rv)
                    } else {
                        let use_w4a8_b = std::env::var("LUCY_MOE_W4A8_G128").map(|v| v != "0").unwrap_or(true);
                        let (mut gate_qw, mut gate_qz, mut gate_sc) = pack_local_experts(&map, l, e_start, "gate_proj", st)?;
                        let (mut up_qw, mut up_qz, mut up_sc) = pack_local_experts(&map, l, e_start, "up_proj", st)?;
                        let (mut down_qw, mut down_qz, mut down_sc) = pack_local_experts(&map, l, e_start, "down_proj", st)?;
                        if use_w4a8_b {
                            let repack = |qw: *mut u32, qz: *mut u32, sc: *mut c_void, kd: usize, nd: usize| -> Result<(*mut u32, *mut c_void), String> {
                                let nqw = dev_alloc(EXPERTS_PER_RANK * nd * (kd / 8) * 4)? as *mut u32;
                                let nsc = dev_alloc(EXPERTS_PER_RANK * nd * (kd / 128) * 2)?;
                                unsafe {
                                    assert_eq!(v100_sm70_repack_awq_g32_to_w4a8_g128(qw, qz, sc, nqw, nsc, EXPERTS_PER_RANK as i32, kd as i32, nd as i32, st), 0);
                                    v100_sm70_stream_sync(st);
                                    v100_sm70_free(qw as *mut c_void); v100_sm70_free(qz as *mut c_void); v100_sm70_free(sc);
                                }
                                Ok((nqw, nsc))
                            };
                            let (gqw, gsc) = repack(gate_qw, gate_qz, gate_sc, H, MOE_INTER)?;
                            let (uqw, usc) = repack(up_qw, up_qz, up_sc, H, MOE_INTER)?;
                            let (dqw, dsc) = repack(down_qw, down_qz, down_sc, MOE_INTER, H)?;
                            gate_qw = gqw; gate_qz = std::ptr::null_mut(); gate_sc = gsc;
                            up_qw = uqw; up_qz = std::ptr::null_mut(); up_sc = usc;
                            down_qw = dqw; down_qz = std::ptr::null_mut(); down_sc = dsc;
                        }
                        let rv = read_f16_u16_vec(&map, &format!("{}.mlp.gate.weight", p))?;
                        (gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc, rv)
                    };
                    let moe = W8Moe {
                        router: upload_w8a16(&router_vec, NUM_EXPERTS, H, st)?,
                        sh_gate: upload_w8a16(&slice_rows_u16(&sh_g_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_up: upload_w8a16(&slice_rows_u16(&sh_u_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_down: upload_w8a16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), H, SHARED_INTER_RANK, st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc,
                    };
                    layers.push(W8Layer { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc_w8("model.language_model.hyper_connection_mixer", false)?;
                let vocab_rank = VOCAB / 4;
                let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                let lm_head = upload_w8a16(&slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank), vocab_rank, H, st)?;
                struct DfLayer {
                    in_ln: *mut c_void, post_ln: *mut c_void,
                    ac_kp: *mut c_void, ac_b0: *mut c_void, ac_b1: *mut c_void,
                    mc_kp: *mut c_void, mc_b0: *mut c_void, mc_b1: *mut c_void,
                    q_proj: *mut c_void, k_proj: *mut c_void, v_proj: *mut c_void, o_proj: *mut c_void,
                    q_norm: *mut c_void, k_norm: *mut c_void,
                    gate: *mut c_void, up: *mut c_void, down: *mut c_void,
                }
                struct DfState {
                    fc: *mut c_void, hidden_norm: *mut c_void, norm: *mut c_void, hp_w: *mut c_void,
                    head_64k: *mut c_void, d_vocab_map: *mut i32, vocab_n: i32,
                    d_df_logits: *mut c_void, d_part_v: *mut f32, d_part_i: *mut i32,
                    layers: Vec<DfLayer>,
                    kc: Vec<*mut c_void>, vc: Vec<*mut c_void>,
                    d_tap: *mut c_void, d_ctx_f32: *mut f32, d_ctx_hn: *mut c_void,
                    d_h: *mut c_void, d_h_f32: *mut f32, d_x: *mut c_void, d_x2: *mut c_void, d_dyn_f32: *mut f32,
                    d_q: *mut c_void, d_kn: *mut c_void, d_vn: *mut c_void, d_ao: *mut c_void,
                    d_o_f32: *mut f32, d_gate: *mut c_void, d_up: *mut c_void, d_mid: *mut c_void, d_out: *mut c_void, d_hp: *mut c_void,
                }
                let df_state: Option<DfState> = if use_dflash2 && r == 0 {
                    let dm = df_map.as_ref().unwrap();
                    let fc = upload_u16(&read_f16_u16_vec(dm, "fc.weight")?, st)?;
                    let hidden_norm = upload_u16(&read_f16_u16_vec(dm, "hidden_norm.weight")?, st)?;
                    let norm = upload_u16(&read_f16_u16_vec(dm, "norm.weight")?, st)?;
                    let hp_w = upload_u16(&read_f16_u16_vec(dm, "candidate_selector.hidden_projection.weight")?, st)?;
                    let vpath = std::env::var("LUCY_DFLASH2_VOCAB").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| {
                        format!("{}/vocab64k_ko_en.txt", dflash2_dir.as_deref().unwrap_or(""))
                    });
                    let (head_64k, d_vocab_map, vocab_n) = if std::path::Path::new(&vpath).exists() {
                        let txt = std::fs::read_to_string(&vpath).map_err(|e| format!("read vocab64k: {}", e))?;
                        let ids: Vec<i32> = txt.lines().filter_map(|l| l.trim().parse::<i32>().ok()).filter(|&id| id >= 0 && (id as usize) < VOCAB).collect();
                        let vn = ids.len();
                        let mut h64 = Vec::with_capacity(vn * H);
                        for &id in &ids {
                            let u = id as usize;
                            h64.extend_from_slice(&lm_full[u * H..(u + 1) * H]);
                        }
                        let d_h64 = upload_u16(&h64, st)?;
                        let d_vm = dev_alloc(vn * 4)? as *mut i32;
                        unsafe { v100_sm70_memcpy_h2d(d_vm as *mut c_void, ids.as_ptr() as *const c_void, vn * 4, st); }
                        eprintln!("[Lucy DFlash2] Loaded FP16+FP32-accum + 64K vocab shortlist ({} tokens) from {}", vn, vpath);
                        (d_h64, d_vm, vn as i32)
                    } else {
                        eprintln!("[Lucy DFlash2] Loaded FP16+FP32-accum (full 248K lm_head, no vocab64k)");
                        (std::ptr::null_mut(), std::ptr::null_mut(), 0i32)
                    };
                    let mut dfl = Vec::with_capacity(5);
                    let mut kc = Vec::with_capacity(5);
                    let mut vc = Vec::with_capacity(5);
                    for dl in 0..5 {
                        let dp = format!("layers.{}", dl);
                        let ac_b = read_f16_u16_vec(dm, &format!("{}.attention_conv.base_kernel", dp))?;
                        let mc_b = read_f16_u16_vec(dm, &format!("{}.mlp_conv.base_kernel", dp))?;
                        dfl.push(DfLayer {
                            in_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.input_layernorm.weight", dp))?, st)?,
                            post_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.post_attention_layernorm.weight", dp))?, st)?,
                            ac_kp: upload_u16(&read_f16_u16_vec(dm, &format!("{}.attention_conv.kernel_projection.weight", dp))?, st)?,
                            ac_b0: upload_u16(&ac_b[0..2*H], st)?,
                            ac_b1: upload_u16(&ac_b[2*H..4*H], st)?,
                            mc_kp: upload_u16(&read_f16_u16_vec(dm, &format!("{}.mlp_conv.kernel_projection.weight", dp))?, st)?,
                            mc_b0: upload_u16(&mc_b[0..2*H], st)?,
                            mc_b1: upload_u16(&mc_b[2*H..4*H], st)?,
                            q_proj: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_proj.weight", dp))?, st)?,
                            k_proj: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_proj.weight", dp))?, st)?,
                            v_proj: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.v_proj.weight", dp))?, st)?,
                            o_proj: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.o_proj.weight", dp))?, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_norm.weight", dp))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_norm.weight", dp))?, st)?,
                            gate: upload_u16(&read_f16_u16_vec(dm, &format!("{}.mlp.gate_proj.weight", dp))?, st)?,
                            up: upload_u16(&read_f16_u16_vec(dm, &format!("{}.mlp.up_proj.weight", dp))?, st)?,
                            down: upload_u16(&read_f16_u16_vec(dm, &format!("{}.mlp.down_proj.weight", dp))?, st)?,
                        });
                        let kbuf = dev_alloc(2048 * 1024 * 2)?; let vbuf = dev_alloc(2048 * 1024 * 2)?;
                        unsafe { v100_sm70_memset_zero(kbuf, 2048 * 1024 * 2, st); v100_sm70_memset_zero(vbuf, 2048 * 1024 * 2, st); }
                        kc.push(kbuf); vc.push(vbuf);
                    }
                    let d_df_logits = if vocab_n > 0 { dev_alloc(max_m * (vocab_n as usize) * 2)? } else { std::ptr::null_mut() };
                    let d_part_v = if vocab_n > 0 { dev_alloc(max_m * 16 * 16 * 4)? as *mut f32 } else { std::ptr::null_mut() };
                    let d_part_i = if vocab_n > 0 { dev_alloc(max_m * 16 * 16 * 4)? as *mut i32 } else { std::ptr::null_mut() };
                    Some(DfState {
                        fc, hidden_norm, norm, hp_w, head_64k, d_vocab_map, vocab_n, d_df_logits, d_part_v, d_part_i, layers: dfl, kc, vc,
                        d_tap: dev_alloc(max_m * 5 * H * 2)?,
                        d_ctx_f32: dev_alloc(max_m * H * 4)? as *mut f32,
                        d_ctx_hn: dev_alloc(max_m * H * 2)?,
                        d_h: dev_alloc(max_m * H * 2)?,
                        d_h_f32: dev_alloc(max_m * H * 4)? as *mut f32,
                        d_x: dev_alloc(max_m * H * 2)?,
                        d_x2: dev_alloc(max_m * H * 2)?,
                        d_dyn_f32: dev_alloc(max_m * 640 * 4)? as *mut f32,
                        d_q: dev_alloc(max_m * 4096 * 2)?,
                        d_kn: dev_alloc(max_m * 1024 * 2)?,
                        d_vn: dev_alloc(max_m * 1024 * 2)?,
                        d_ao: dev_alloc(max_m * 4096 * 2)?,
                        d_o_f32: dev_alloc(max_m * H * 4)? as *mut f32,
                        d_gate: dev_alloc(max_m * 7680 * 2)?,
                        d_up: dev_alloc(max_m * 7680 * 2)?,
                        d_mid: dev_alloc(max_m * 7680 * 2)?,
                        d_out: dev_alloc(max_m * H * 2)?,
                        d_hp: dev_alloc(max_m * 256 * 2)?,
                    })
                } else { None };
                let d_df_topv = dev_alloc(max_m * 16 * 4)? as *mut f32;
                let d_df_topi = dev_alloc(max_m * 16 * 4)? as *mut i32;

                let mtp_norm_emb = upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_embedding.weight")?, st)?;
                let mtp_norm_hid = upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_hidden.weight")?, st)?;
                let mtp_fc_emb = upload_u16(&read_f16_u16_vec(&map, "mtp.fc_embedding.weight")?, st)?;
                let mtp_fc_hid = upload_u16(&read_f16_u16_vec(&map, "mtp.fc_hidden.weight")?, st)?;
                let mtp_attn_hc = load_hc(&map, "mtp.layers.0.attn_hyper_connection", true, st)?;
                let mtp_mlp_hc = load_hc(&map, "mtp.layers.0.mlp_hyper_connection", true, st)?;
                let mtp_final_hc = load_hc(&map, "mtp.hyper_connection_mixer", false, st)?;
                let kv_idx = r / 2;
                let mq = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_proj.weight")?;
                let mk = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_proj.weight")?;
                let mv = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.v_proj.weight")?;
                let mo = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.o_proj.weight")?;
                let mtp_gqa = GqaWeights {
                    q_proj: upload_u16(&slice_rows_u16(&mq, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), st)?,
                    k_proj: upload_u16(&slice_rows_u16(&mk, H, kv_idx * GQA_HD, GQA_HD), st)?,
                    v_proj: upload_u16(&slice_rows_u16(&mv, H, kv_idx * GQA_HD, GQA_HD), st)?,
                    o_proj: upload_u16(&slice_cols_u16(&mo, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), st)?,
                    q_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_norm.weight")?, st)?,
                    k_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_norm.weight")?, st)?,
                };
                let mtp_router = upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.gate.weight")?, st)?;
                let mshg = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.gate_proj.weight")?;
                let mshu = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.up_proj.weight")?;
                let mshd = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.down_proj.weight")?;
                let mtp_sh_g = upload_u16(&slice_rows_u16(&mshg, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?;
                let mtp_sh_u = upload_u16(&slice_rows_u16(&mshu, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?;
                let mtp_sh_d = upload_u16(&slice_cols_u16(&mshd, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?;
                let mtp_sh_gs = upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert_gate.weight")?, st)?;
                let mtp_gu = upload_u16(&read_f16_u16_slice(&map, "mtp.layers.0.mlp.experts.gate_up_proj", e_start * (2 * MOE_INTER * H), EXPERTS_PER_RANK * (2 * MOE_INTER * H))?, st)?;
                let mtp_dn = upload_u16(&read_f16_u16_slice(&map, "mtp.layers.0.mlp.experts.down_proj", e_start * (H * MOE_INTER), EXPERTS_PER_RANK * (H * MOE_INTER))?, st)?;

                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();
                if r == 0 { println!("[Lucy Qwen4-Exp + MTP-{} GPU {:?}] 48층 + 1층 MTP 로드 완료: {:.2}s", k_draft, devs, t_load.elapsed().as_secs_f64()); }

                let max_seq: usize = 512;
                let d_x_in = dev_alloc(max_m * H * 2)?;
                let d_hyper = dev_alloc(max_m * HC_H * 2)?;
                let d_verify_hyper = dev_alloc(max_m * HC_H * 2)?;
                let d_last_hyper = dev_alloc(HC_H * 2)?;
                let d_hnorm = dev_alloc(max_m * HC_H * 2)?;
                let d_hc_lr = dev_alloc(max_m * HC_LR * 2)?;
                let d_hc_ml = dev_alloc(max_m * HC_H * 2)?;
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
                let d_moe_mid = dev_alloc(max_m * TOP_K * MOE_INTER * 2)?;
                let d_sh_g = dev_alloc(max_m * SHARED_INTER_RANK * 2)?;
                let d_sh_u = dev_alloc(max_m * SHARED_INTER_RANK * 2)?;
                let d_sh_o = dev_alloc(max_m * H * 2)?;
                let d_sh_gs = dev_alloc(max_m * 2)?;
                let d_logits = dev_alloc(max_m * vocab_rank * 2)?;
                let d_arg_id = dev_alloc(max_m * 4)? as *mut i32;
                let d_arg_val = dev_alloc(max_m * 4)? as *mut f32;
                let d_mtp_e = dev_alloc(H * 2)?;
                let d_mtp_en = dev_alloc(H * 2)?;
                let d_mtp_ef = dev_alloc(H * 2)?;
                let d_mtp_hn = dev_alloc(HC_H * 2)?;
                let d_mtp_hf = dev_alloc(HC_H * 2)?;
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
                let ps0_host = [ring.s0[0] as *mut c_void, ring.s0[1] as *mut c_void, ring.s0[2] as *mut c_void, ring.s0[3] as *mut c_void];
                let ps1_host = [ring.s1[0] as *mut c_void, ring.s1[1] as *mut c_void, ring.s1[2] as *mut c_void, ring.s1[3] as *mut c_void];
                let pf_host = [ring.flags[0] as *mut u32, ring.flags[1] as *mut u32, ring.flags[2] as *mut u32, ring.flags[3] as *mut u32];
                let pdf_host = [(ring.flags[0] + 8) as *mut u32, (ring.flags[1] + 8) as *mut u32, (ring.flags[2] + 8) as *mut u32, (ring.flags[3] + 8) as *mut u32];
                let d_ps0 = dev_alloc(32)? as *mut *mut c_void; let d_ps1 = dev_alloc(32)? as *mut *mut c_void;
                let d_pf = dev_alloc(32)? as *mut *mut u32; let d_pdf = dev_alloc(32)? as *mut *mut u32;
                unsafe {
                    v100_sm70_memcpy_h2d(d_ps0 as *mut c_void, ps0_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_ps1 as *mut c_void, ps1_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pf as *mut c_void, pf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pdf as *mut c_void, pdf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_stream_sync(st);
                }
                let mut ar_step: u32 = 1;
                let cur_ar_src = |step: u32| -> *mut c_void { if (step & 1) == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void } };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    let src = cur_ar_src(step);
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        src, d_ar_out, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, 4, st,
                    );
                };
                let run_hc_mix = |hc: &HcWeights, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    v100_sm70_f16_linear_f16(d_hnorm, hc.down, d_hc_lr, m, HC_LR as i32, HC_H as i32, st);
                    v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), m * HC_LR as i32, st);
                    v100_sm70_qwen4_hc_up_mix_multim_f16(d_hnorm, d_hc_lr, hc.up, d_mixed, m, st);
                    if need_inj { v100_sm70_f16_linear_f16(d_hnorm, hc.inject, d_hc_inj, m, HC as i32, HC_H as i32, st); }
                };
                let run_hc_mix_w8 = |hc: &W8Hc, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    let (ii, isc) = if need_inj { if let Some(inj) = hc.inject { (inj.i8p as *const c_void, inj.sc as *const c_void) } else { (std::ptr::null(), std::ptr::null()) } } else { (std::ptr::null(), std::ptr::null()) };
                    v100_sm70_w8a16_hc_down_silu_inj_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, ii, isc, d_hc_inj, m, HC_LR as i32, HC as i32, HC_H as i32, st);
                    v100_sm70_w8a16_hc_up_mix_multim_f16(d_hnorm, d_hc_lr, hc.up.i8p, hc.up.sc, d_mixed, m, st);
                };
                let tp4_argmax_batch = |m: usize| -> Vec<i32> {
                    let mut loc_ids = vec![0i32; m];
                    let mut loc_vals = vec![-1e30f32; m];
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
                        for k in 0..4 {
                            let p = argmax_slots[bi][k].load(std::sync::atomic::Ordering::Acquire);
                            let v = f32::from_bits((p >> 32) as u32);
                            let id = (p & 0xFFFF_FFFF) as i32;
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
                        v100_sm70_f16_linear_f16(d_mtp_en, mtp_fc_emb, d_mtp_ef, 1, H as i32, H as i32, st);
                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_in_h, mtp_norm_hid, d_mtp_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                        v100_sm70_f16_linear_f16(d_mtp_hn, mtp_fc_hid, d_mtp_hf, HC as i32, H as i32, H as i32, st);
                        v100_sm70_qwen4_mtp_add_embed_f16(d_mtp_hf, d_mtp_ef, d_hyper, H as i32, st);
                        run_hc_mix(&mtp_attn_hc, 1, true);
                        let ar_in = cur_ar_src(*ar_s);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_gqa.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_gqa.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_gqa.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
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
                        v100_sm70_f16_linear_f16(d_gqa_out, mtp_gqa.o_proj, ar_in, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                        run_hc_mix(&mtp_mlp_hc, 1, true);
                        let moe_in = cur_ar_src(*ar_s);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_router, d_router, 1, NUM_EXPERTS as i32, H as i32, st);
                        v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, 1, NUM_EXPERTS as i32, st);
                        v100_sm70_qwen4_moe_fp16_ep4_f16(d_mixed, mtp_gu, mtp_dn, d_topk_ids, d_topk_w, d_moe_mid, moe_in, 1, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_sh_g, d_sh_g, 1, SHARED_INTER_RANK as i32, H as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_sh_u, d_sh_u, 1, SHARED_INTER_RANK as i32, H as i32, st);
                        v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, SHARED_INTER_RANK as i32, st);
                        v100_sm70_f16_linear_f16(d_sh_g, mtp_sh_d, d_sh_o, 1, H as i32, SHARED_INTER_RANK as i32, st);
                        v100_sm70_f16_linear_f16(d_mixed, mtp_sh_gs, d_sh_gs, 1, 1, H as i32, st);
                        v100_sm70_qwen4_shared_gate_add_f16(moe_in, d_sh_o, d_sh_gs, 1, H as i32, st);
                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                    }
                    if do_sample {
                        run_hc_mix(&mtp_final_hc, 1, false);
                        tp4_argmax_batch(1)[0]
                    } else { 0 }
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
                            v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, st);
                            if lg.moe.gate_qz.is_null() && lg.moe.gate_sc.is_null() {
                                v100_sm70_fitq_t5_moe_ep4_f16(
                                    d_mixed, lg.moe.gate_qw as *const u8, lg.moe.up_qw as *const u8, lg.moe.down_qw as *const u8,
                                    d_topk_ids, d_topk_w, moe_in,
                                    mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            } else if lg.moe.gate_qz.is_null() {
                                v100_sm70_w4a8_g128_moe_ep4_f16(
                                    d_mixed, lg.moe.gate_qw, lg.moe.gate_sc,
                                    lg.moe.up_qw, lg.moe.up_sc, lg.moe.down_qw, lg.moe.down_sc,
                                    d_topk_ids, d_topk_w, moe_in,
                                    mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            } else {
                                v100_sm70_qwen4_moe_ep4_decode_f16(
                                    d_mixed, lg.moe.gate_qw, lg.moe.gate_qz, lg.moe.gate_sc,
                                    lg.moe.up_qw, lg.moe.up_qz, lg.moe.up_sc,
                                    lg.moe.down_qw, lg.moe.down_qz, lg.moe.down_sc,
                                    d_topk_ids, d_topk_w, d_moe_mid, moe_in,
                                    mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            }
                            v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, lg.moe.sh_gate.i8p, lg.moe.sh_gate.sc, lg.moe.sh_up.i8p, lg.moe.sh_up.sc, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                            v100_sm70_f16_linear_f16(d_mixed, lg.moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                            v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, lg.moe.sh_down.i8p, lg.moe.sh_down.sc, d_sh_gs, moe_in, mi, H as i32, SHARED_INTER_RANK as i32, st);
                        }
                        do_allreduce(mi, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                        unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                        if let Some(ref df) = df_state {
                            if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                let tidx = ((l - 5) / 10) as i32;
                                unsafe { v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mi, H as i32, (5 * H) as i32, tidx * H as i32, st); }
                            }
                        }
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
                let df_append_ctx = |n_toks: usize, pos_start: usize| {
                    if let Some(ref df) = df_state {
                        let nt = n_toks as i32;
                        unsafe {
                            v100_sm70_f16_linear_f32_out(df.d_tap, df.fc, df.d_ctx_f32, nt, H as i32, (5 * H) as i32, st);
                            v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_ctx_f32, df.hidden_norm, df.d_ctx_hn, nt, H as i32, RMS_EPS, st);
                            for dl in 0..5 {
                                let byte_off = pos_start * 1024 * 2;
                                let kdst = (df.kc[dl] as *mut u8).add(byte_off) as *mut c_void;
                                let vdst = (df.vc[dl] as *mut u8).add(byte_off) as *mut c_void;
                                v100_sm70_f16_linear_tc_f16(df.d_ctx_hn, df.layers[dl].k_proj, kdst, nt, 1024, H as i32, st);
                                v100_sm70_f16_linear_tc_f16(df.d_ctx_hn, df.layers[dl].v_proj, vdst, nt, 1024, H as i32, st);
                                v100_sm70_dflash2_qk_norm_rope_f16(kdst, df.layers[dl].k_norm, nt, 8, 128, pos_start as i32, 10000.0, RMS_EPS, st);
                            }
                        }
                    }
                };
                for t in 0..prompt_ids.len() {
                    let outs = run_target_batch(&[prompt_ids[t]], &mut ple_prev2, t, false, &mut ar_step)?;
                    unsafe { v100_sm70_memcpy_d2d(d_last_hyper, d_verify_hyper, HC_H * 2, st); }
                    if use_dflash2 {
                        df_append_ctx(1, t);
                    }
                    if (hybrid_df || !use_dflash2) && k_draft > 0 && t + 1 < prompt_ids.len() {
                        run_mtp_step(prompt_ids[t + 1], d_last_hyper, t, false, &mut ar_step);
                    }
                    if t + 1 == prompt_ids.len() {
                        cur_tok = outs[0] as i64;
                    }
                }
                let mut cur_pos = prompt_ids.len();
                let mut generated: Vec<i32> = vec![cur_tok as i32];
                let mut suffix_hist: Vec<i64> = prompt_ids.clone();
                suffix_hist.push(cur_tok);

                let d_vpos = dev_alloc(4)? as *mut i32;
                let d_var_seq = dev_alloc(4)? as *mut u32;
                let vm = 1 + k_draft;
                let vm_mtp = 1 + k_mtp;
                let capture_vg = |cap_vm: usize| -> *mut c_void {
                    let mut vg: *mut c_void = std::ptr::null_mut();
                    let cap_vmi = cap_vm as i32;
                    if cap_vm <= 8 {
                    let bank0 = (ar_step & 1) as i32;
                    let bank1 = ((ar_step + 1) & 1) as i32;
                    let ar_buf0 = if bank0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                    let ar_buf1 = if bank1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                    unsafe {
                        v100_sm70_stream_sync(st);
                        assert_eq!(v100_sm70_q4_graph_begin_capture(st), 0);
                        v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, cap_vmi, HC as i32, H as i32, st);
                        let mut gi = 0usize; let mut qi = 0usize;
                        for l in 0..NUM_LAYERS {
                            let lg = &layers[l];
                            if let Some(ple) = &lg.ple {
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, cap_vmi, HC_H as i32, H as i32, st);
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, cap_vmi, H as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, cap_vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, cap_vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, cap_vmi, HC as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, cap_vmi, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, cap_vmi, HC_H as i32, 1, st);
                            }
                            run_hc_mix_w8(&lg.attn_hc, cap_vmi, true);
                            match &lg.attn {
                                W8Attn::Gdn(g) => {
                                    v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, cap_vmi, H as i32, st);
                                    v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, cap_vmi, GDN_NVH_RANK as i32, H as i32, st);
                                    if cap_vm == 1 {
                                        v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, 1, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, 1, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    } else {
                                        v100_sm70_memcpy_d2d(gdn_saved_qkv[gi], d_qkv, cap_vm * GDN_CONV_CH_RANK * 2, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_dec[gi] as *mut c_void, d_dec as *const c_void, cap_vm * GDN_NVH_RANK * 4, st);
                                        v100_sm70_memcpy_d2d(gdn_saved_beta[gi] as *mut c_void, d_beta as *const c_void, cap_vm * GDN_NVH_RANK * 4, st);
                                        v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, cap_vmi, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, cap_vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    }
                                    v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, cap_vmi, H as i32, GDN_Z_RANK as i32, st);
                                    gi += 1;
                                }
                                W8Attn::Gqa(a) => {
                                    v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, cap_vmi, H as i32, st);
                                    v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
                                        d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi],
                                        cap_vmi, d_vpos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                    );
                                    v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
                                        d_gqa_q, d_gqa_gate, gqa_k_cache[qi], gqa_v_cache[qi], d_gqa_out,
                                        cap_vmi, d_vpos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                    );
                                    v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, cap_vmi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                    qi += 1;
                                }
                            }
                            v100_sm70_p2p128_hc_inject_smallm_graph(
                                d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_var_seq, cap_vmi, bank0, r as i32, 4, st,
                            );
                            run_hc_mix_w8(&lg.mlp_hc, cap_vmi, true);
                            v100_sm70_w8a16_linear_f16(d_mixed, lg.moe.router.i8p, lg.moe.router.sc, d_router, cap_vmi, NUM_EXPERTS as i32, H as i32, st);
                            v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, cap_vmi, NUM_EXPERTS as i32, st);
                            if lg.moe.gate_qz.is_null() && lg.moe.gate_sc.is_null() {
                                v100_sm70_fitq_t5_moe_ep4_f16(
                                    d_mixed, lg.moe.gate_qw as *const u8, lg.moe.up_qw as *const u8, lg.moe.down_qw as *const u8,
                                    d_topk_ids, d_topk_w, ar_buf1,
                                    cap_vmi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            } else if lg.moe.gate_qz.is_null() {
                                v100_sm70_w4a8_g128_moe_ep4_f16(
                                    d_mixed, lg.moe.gate_qw, lg.moe.gate_sc,
                                    lg.moe.up_qw, lg.moe.up_sc, lg.moe.down_qw, lg.moe.down_sc,
                                    d_topk_ids, d_topk_w, ar_buf1,
                                    cap_vmi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            } else if cap_vm >= 2 {
                                v100_sm70_qwen4_moe_ep4_grouped_dp4a_f16(
                                    d_mixed, lg.moe.gate_qw, lg.moe.gate_qz, lg.moe.gate_sc,
                                    lg.moe.up_qw, lg.moe.up_qz, lg.moe.up_sc,
                                    lg.moe.down_qw, lg.moe.down_qz, lg.moe.down_sc,
                                    d_topk_ids, d_topk_w, ar_buf1,
                                    cap_vmi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            } else {
                                v100_sm70_qwen4_moe_ep4_decode_f16(
                                    d_mixed, lg.moe.gate_qw, lg.moe.gate_qz, lg.moe.gate_sc,
                                    lg.moe.up_qw, lg.moe.up_qz, lg.moe.up_sc,
                                    lg.moe.down_qw, lg.moe.down_qz, lg.moe.down_sc,
                                    d_topk_ids, d_topk_w, d_moe_mid, ar_buf1,
                                    cap_vmi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                                );
                            }
                            v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, lg.moe.sh_gate.i8p, lg.moe.sh_gate.sc, lg.moe.sh_up.i8p, lg.moe.sh_up.sc, d_sh_g, cap_vmi, SHARED_INTER_RANK as i32, H as i32, st);
                            v100_sm70_f16_linear_f16(d_mixed, lg.moe.sh_gate_scalar, d_sh_gs, cap_vmi, 1, H as i32, st);
                            v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, lg.moe.sh_down.i8p, lg.moe.sh_down.sc, d_sh_gs, ar_buf1, cap_vmi, H as i32, SHARED_INTER_RANK as i32, st);
                            v100_sm70_p2p128_hc_inject_smallm_graph(
                                d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_var_seq, cap_vmi, bank1, r as i32, 4, st,
                            );
                            if let Some(ref df) = df_state {
                                if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                    let tidx = ((l - 5) / 10) as i32;
                                    v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, cap_vmi, H as i32, (5 * H) as i32, tidx * H as i32, st);
                                }
                            }
                        }
                        if cap_vm > 1 { v100_sm70_memcpy_d2d(d_verify_hyper, d_hyper, cap_vm * HC_H * 2, st); }
                        run_hc_mix_w8(&final_hc, cap_vmi, false);
                        v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, cap_vmi, vocab_rank as i32, H as i32, st);
                        v100_sm70_argmax_batch_f16(d_logits, cap_vmi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                        assert_eq!(v100_sm70_q4_graph_end_instantiate(st, &mut vg), 0);
                        v100_sm70_stream_sync(st);
                        }
                    }
                    vg
                };
                let verify_graph = capture_vg(vm);
                let verify_graph_mtp = if hybrid_df && vm_mtp != vm { capture_vg(vm_mtp) } else { verify_graph };
                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();
                let decode_t0 = Instant::now();
                let mut total_verify_steps = 0usize;
                let mut total_accepted_drafts = 0usize;
                let mut total_drafts = 0usize;
                let mut acc_per_k = vec![0usize; k_draft];
                let mut t_draft = 0.0f64; let mut t_snap = 0.0f64; let mut t_verify = 0.0f64; let mut t_rb = 0.0f64; let mut t_msync = 0.0f64;

                let mut df_active = false;
                let mut df_cooldown: usize = 0;
                let mut n_df_steps: usize = 0;
                let mut n_mtp_steps: usize = 0;
                let mut n_suf_steps: usize = 0;
                while generated.len() < max_new_tokens {
                    let mut suf_drafts: Option<Vec<i64>> = None;
                    if use_suffix_draft && suffix_hist.len() >= 6 {
                        let hlen = suffix_hist.len();
                        let max_n = 8usize.min(hlen - 2);
                        'suf_outer: for n in (3..=max_n).rev() {
                            let pat = &suffix_hist[hlen - n..hlen];
                            for pos in (0..hlen - n - 1).rev() {
                                if &suffix_hist[pos..pos + n] == pat {
                                    let avail = (hlen - 1) - (pos + n);
                                    if avail >= 2 {
                                        let want = if hybrid_df && avail >= k_mtp + 1 { k_draft } else if hybrid_df { k_mtp } else { k_draft };
                                        let take = avail.min(want);
                                        let mut sv = Vec::with_capacity(want);
                                        sv.extend_from_slice(&suffix_hist[pos + n..pos + n + take]);
                                        while sv.len() < want { sv.push(EOS_ID); }
                                        suf_drafts = Some(sv);
                                        break 'suf_outer;
                                    }
                                }
                            }
                        }
                    }
                    let step_use_suf = suf_drafts.is_some();
                    let step_use_df = if step_use_suf { false } else if hybrid_df { df_active } else { use_dflash2 };
                    let step_k = if let Some(ref sv) = suf_drafts { sv.len() } else if step_use_df { k_draft } else if hybrid_df { k_mtp } else { k_draft };
                    let step_vm = 1 + step_k;
                    let td0 = Instant::now();
                    let drafts: Vec<i64> = if let Some(sv) = suf_drafts { sv } else if step_use_df {
                        let b = 1 + k_draft;
                        let bi = b as i32;
                        if let Some(ref df) = df_state {
                            let mut h_emb = Vec::with_capacity(b * H);
                            h_emb.extend_from_slice(&embed_host[(cur_tok as usize) * H..(cur_tok as usize + 1) * H]);
                            let mask_id: usize = 248077;
                            for _ in 1..b { h_emb.extend_from_slice(&embed_host[mask_id * H..(mask_id + 1) * H]); }
                            let lo = cur_pos.saturating_sub(2047);
                            let c_len = cur_pos - lo;
                            let mut top_v = vec![0.0f32; k_draft * 16];
                            let mut top_i = vec![0i32; k_draft * 16];
                            let mut hp_u16 = vec![0u16; k_draft * 256];
                            unsafe {
                                v100_sm70_memcpy_h2d(df.d_h, h_emb.as_ptr() as *const c_void, b * H * 2, st);
                                v100_sm70_dflash2_f16_to_f32(df.d_h, df.d_h_f32, bi * H as i32, st);
                                for dl in 0..5 {
                                    let lyr = &df.layers[dl];
                                    v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.in_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                                    v100_sm70_f16_linear_f32_out(df.d_x, lyr.ac_kp, df.d_dyn_f32, bi, 640, H as i32, st);
                                    v100_sm70_dflash2_dyn_conv_f32_to_f16(df.d_x, df.d_dyn_f32, lyr.ac_b0, df.d_x2, bi, H as i32, 16, 640, 0, st);
                                    v100_sm70_f16_linear_tc_f16(df.d_x2, lyr.q_proj, df.d_q, bi, 4096, H as i32, st);
                                    v100_sm70_f16_linear_tc_f16(df.d_x2, lyr.k_proj, df.d_kn, bi, 1024, H as i32, st);
                                    v100_sm70_f16_linear_tc_f16(df.d_x2, lyr.v_proj, df.d_vn, bi, 1024, H as i32, st);
                                    v100_sm70_dflash2_qk_norm_rope_f16(df.d_q, lyr.q_norm, bi, 32, 128, cur_pos as i32, 10000.0, RMS_EPS, st);
                                    v100_sm70_dflash2_qk_norm_rope_f16(df.d_kn, lyr.k_norm, bi, 8, 128, cur_pos as i32, 10000.0, RMS_EPS, st);
                                    v100_sm70_dflash2_attn_f16(df.d_q, df.kc[dl], df.vc[dl], df.d_kn, df.d_vn, df.d_ao, bi, c_len as i32, lo as i32, cur_pos as i32, 2048, 32, 8, 128, st);
                                    v100_sm70_f16_linear_f32_out(df.d_ao, lyr.o_proj, df.d_o_f32, bi, H as i32, 4096, st);
                                    v100_sm70_dflash2_dyn_conv_f32_add_f32(df.d_o_f32, df.d_dyn_f32, lyr.ac_b1, df.d_h_f32, bi, H as i32, 16, 640, 320, st);
                                    v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.post_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                                    v100_sm70_f16_linear_f32_out(df.d_x, lyr.mc_kp, df.d_dyn_f32, bi, 640, H as i32, st);
                                    v100_sm70_dflash2_dyn_conv_f32_to_f16(df.d_x, df.d_dyn_f32, lyr.mc_b0, df.d_x2, bi, H as i32, 16, 640, 0, st);
                                    v100_sm70_f16_linear_tc_f16(df.d_x2, lyr.gate, df.d_gate, bi, 7680, H as i32, st);
                                    v100_sm70_f16_linear_tc_f16(df.d_x2, lyr.up, df.d_up, bi, 7680, H as i32, st);
                                    v100_sm70_dflash2_swiglu_f16(df.d_gate, df.d_up, df.d_mid, bi * 7680, st);
                                    v100_sm70_f16_linear_f32_out(df.d_mid, lyr.down, df.d_o_f32, bi, H as i32, 7680, st);
                                    v100_sm70_dflash2_dyn_conv_f32_add_f32(df.d_o_f32, df.d_dyn_f32, lyr.mc_b1, df.d_h_f32, bi, H as i32, 16, 640, 320, st);
                                }
                                v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, df.norm, df.d_out, bi, H as i32, RMS_EPS, st);
                                let out1 = (df.d_out as *const u8).add(H * 2) as *const c_void;
                                v100_sm70_f16_linear_tc_f16(out1, df.hp_w, df.d_hp, k_draft as i32, 256, H as i32, st);
                                v100_sm70_f16_linear_tc_f16(out1, df.head_64k, df.d_df_logits, k_draft as i32, df.vocab_n, H as i32, st);
                                v100_sm70_dflash2_topk16_mapped_f16(df.d_df_logits, df.vocab_n, df.d_vocab_map, df.d_part_v, df.d_part_i, d_df_topv, d_df_topi, k_draft as i32, st);
                                v100_sm70_memcpy_d2h(top_v.as_mut_ptr() as *mut c_void, d_df_topv as *const c_void, k_draft * 16 * 4, st);
                                v100_sm70_memcpy_d2h(top_i.as_mut_ptr() as *mut c_void, d_df_topi as *const c_void, k_draft * 16 * 4, st);
                                v100_sm70_memcpy_d2h(hp_u16.as_mut_ptr() as *mut c_void, df.d_hp, k_draft * 256 * 2, st);
                                v100_sm70_stream_sync(st);
                            }
                            let mut hp = vec![0.0f32; k_draft * 256];
                            for i in 0..hp_u16.len() { hp[i] = f16_u16_to_f32_fast(hp_u16[i]); }
                            let mut pred = cur_tok as usize;
                            let mut path = Vec::with_capacity(k_draft);
                            for i in 0..k_draft {
                                let a_row = &df_sel_a[pred * 256..(pred + 1) * 256];
                                let hp_row = &hp[i * 256..(i + 1) * 256];
                                let mut ah = [0.0f32; 256];
                                for d in 0..256 { ah[d] = bf16_to_f32(a_row[d]) * hp_row[d]; }
                                let mut best_sc = -1e30f32;
                                let mut best_id = top_i[i * 16];
                                for j in 0..16 {
                                    let unary = top_v[i * 16 + j];
                                    let cid = top_i[i * 16 + j];
                                    if cid < 0 || (cid as usize) >= VOCAB { continue; }
                                    let b_row = &df_sel_b[(cid as usize) * 256..(cid as usize + 1) * 256];
                                    let mut dot = 0.0f32;
                                    for d in 0..256 { dot += bf16_to_f32(b_row[d]) * ah[d]; }
                                    let sc = unary + dot;
                                    if sc > best_sc { best_sc = sc; best_id = cid; }
                                }
                                pred = best_id as usize;
                                path.push(best_id as i64);
                            }
                            *df_drafts_shared.lock().unwrap() = path;
                        }
                        bar.wait();
                        df_drafts_shared.lock().unwrap().clone()
                    } else {
                        let mut dvec = Vec::with_capacity(step_k);
                        let mut d_tok = cur_tok;
                        for k in 0..step_k {
                            let in_h: *const c_void = if k == 0 { d_last_hyper as *const c_void } else { d_hyper as *const c_void };
                            let dt = run_mtp_step(d_tok, in_h, cur_pos - 1 + k, true, &mut ar_step);
                            dvec.push(dt as i64);
                            d_tok = dt as i64;
                        }
                        dvec
                    };
                    t_draft += td0.elapsed().as_secs_f64();
                    total_drafts += step_k;

                    let ts0 = Instant::now();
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
                    t_snap += ts0.elapsed().as_secs_f64();
                    let tv0 = Instant::now();

                    let mut cand = Vec::with_capacity(step_vm);
                    cand.push(cur_tok);
                    cand.extend_from_slice(&drafts);
                    let cur_vg = if step_vm == vm { verify_graph } else { verify_graph_mtp };
                    let target_outs = if !cur_vg.is_null() {
                        let mut h_emb = Vec::with_capacity(step_vm * H);
                        for &id in &cand { h_emb.extend_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]); }
                        let h_ple = ple_host.lookup_sequence(&mut ple_prev2, &cand)?;
                        let pos_i = cur_pos as i32;
                        let seq_u = ar_step;
                        let mut loc_ids = vec![0i32; step_vm];
                        let mut loc_vals = vec![-1e30f32; step_vm];
                        unsafe {
                            v100_sm70_memcpy_h2d(d_vpos as *mut c_void, &pos_i as *const i32 as *const c_void, 4, st);
                            v100_sm70_memcpy_h2d(d_var_seq as *mut c_void, &seq_u as *const u32 as *const c_void, 4, st);
                            v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, step_vm * H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, h_ple.as_ptr() as *const c_void, step_vm * H * 2, st);
                            v100_sm70_q4_graph_launch(cur_vg, st);
                            v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, step_vm * 4, st);
                            v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, step_vm * 4, st);
                            v100_sm70_stream_sync(st);
                        }
                        ar_step = ar_step.wrapping_add((NUM_LAYERS * 2) as u32);
                        for bi in 0..step_vm {
                            let gid = (r * vocab_rank) as u32 + (loc_ids[bi] as u32);
                            argmax_slots[bi][r].store(((loc_vals[bi].to_bits() as u64) << 32) | (gid as u64), std::sync::atomic::Ordering::Release);
                        }
                        bar.wait();
                        let mut out = vec![0i32; step_vm];
                        for bi in 0..step_vm {
                            let mut bv = -1e30f32; let mut bid = 0i32;
                            for k in 0..4 {
                                let p = argmax_slots[bi][k].load(std::sync::atomic::Ordering::Acquire);
                                let v = f32::from_bits((p >> 32) as u32);
                                let id = (p & 0xFFFF_FFFF) as i32;
                                if v > bv { bv = v; bid = id; }
                            }
                            out[bi] = bid;
                        }
                        out
                    } else {
                        run_target_batch(&cand, &mut ple_prev2, cur_pos, true, &mut ar_step)?
                    };
                    t_verify += tv0.elapsed().as_secs_f64();
                    total_verify_steps += 1;

                    let mut n_accept = 0usize;
                    while n_accept < step_k && target_outs[n_accept] as i64 == drafts[n_accept] {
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

                    if (hybrid_df || !use_dflash2) && (step_use_df || step_use_suf) {
                        run_mtp_step(cur_tok, d_last_hyper, cur_pos - 1, false, &mut ar_step);
                    }
                    unsafe {
                        v100_sm70_memcpy_d2d(d_last_hyper, (d_verify_hyper as *const u8).add(n_accept * HC_H * 2) as *const c_void, HC_H * 2, st);
                    }
                    let trb0 = Instant::now();
                    if n_accept < step_k {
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
                    t_rb += trb0.elapsed().as_secs_f64();
                    let tms0 = Instant::now();
                    if use_dflash2 {
                        df_append_ctx(n_accept + 1, cur_pos);
                    }
                    if hybrid_df || !use_dflash2 {
                        for aj in 0..n_accept {
                            let h_ptr = unsafe { (d_verify_hyper as *const u8).add(aj * HC_H * 2) as *const c_void };
                            run_mtp_step(drafts[aj], h_ptr, cur_pos + aj, false, &mut ar_step);
                        }
                    }
                    if step_use_suf {
                        n_suf_steps += 1;
                    } else if hybrid_df {
                        if step_use_df {
                            n_df_steps += 1;
                            if n_accept < 3 {
                                df_active = false;
                                df_cooldown = 2;
                            }
                        } else {
                            n_mtp_steps += 1;
                            if df_cooldown > 0 {
                                df_cooldown -= 1;
                            } else if n_accept >= hybrid_promote_k {
                                df_active = true;
                            }
                        }
                    }
                    unsafe { v100_sm70_stream_sync(st); }
                    t_msync += tms0.elapsed().as_secs_f64();
                    for k in 0..n_accept { suffix_hist.push(drafts[k]); }
                    suffix_hist.push(bonus as i64);
                    cur_pos += n_accept + 1;
                    cur_tok = bonus as i64;
                }
                if r == 0 {
                    let dt = decode_t0.elapsed().as_secs_f64();
                    let tps = generated.len() as f64 / dt.max(1e-6);
                    let avg_tok = generated.len() as f64 / total_verify_steps.max(1) as f64;
                    let acc_rate = 100.0 * total_accepted_drafts as f64 / total_drafts.max(1) as f64;
                    let ns = total_verify_steps.max(1) as f64;
                    let dtag = if hybrid_df { "Hybrid-MTP+DFlash2" } else if use_dflash2 { "DFlash2" } else { "MTP" };
                    println!("[Lucy Qwen4-Exp + {}-{} GPU {:?}] 단일 E2E: {}토큰 / {:.2}s = {:.2} tok/s ({:.2} ms/tok) | 평균 {:.2} tok/step (수락률 {:.1}%)",
                        dtag, k_draft, devs, generated.len(), dt, tps, 1000.0 / tps.max(1e-6), avg_tok, acc_rate);
                    println!("  [MTP PROF] per-k acc={:?}/{:.0} | draft={:.2}ms snap={:.2}ms verify={:.2}ms rb={:.2}ms msync={:.2}ms / step | hybrid mtp={} df={} suf={}",
                        acc_per_k, ns, t_draft*1e3/ns, t_snap*1e3/ns, t_verify*1e3/ns, t_rb*1e3/ns, t_msync*1e3/ns, n_mtp_steps, n_df_steps, n_suf_steps);
                    println!("  출력: {}", tok.decode(&generated, false));
                }
                unsafe { v100_sm70_stream_destroy(st); }
                Ok(())
            }));
        }
        for h in handles { h.join().map_err(|_| "thread panic".to_string())??; }
        Ok(())
    }

    fn run_long_prefill_island(model_dir: &str, devs: [i32; 4], max_k: usize, niah: bool) -> Result<(), String> {
        let dir = Path::new(model_dir);
        let map = Arc::new(index_model_dir(dir)?);
        let ple_host = Arc::new(HostPleTable::load(&map)?);
        let embed_host = Arc::new(read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);
        let force_ddio = std::env::var("LUCY_FORCE_DDIO").map(|v| v == "1").unwrap_or(false);
        let compiled_ddio = unsafe { v100_sm70_get_ddio_mode() != 0 };
        let mut all_p2p = !force_ddio && !compiled_ddio;
        if all_p2p {
            for a in 0..4 { for b in 0..4 { if a != b && unsafe { v100_sm70_enable_peer_access(devs[a], devs[b]) } != 0 { all_p2p = false; } } }
        }
        let use_p2p = all_p2p;
        unsafe { v100_sm70_set_ddio_mode(if use_p2p { 0 } else { 1 }); }
        let chunk_s: usize = if max_k <= 256 { 16384 } else { 8192 };
        let total_tokens: usize = max_k * 1024;
        let max_seq: usize = total_tokens + 256;
        let max_blocks: usize = (max_seq / 4) + 16;
        let theta_eff: f32 = if total_tokens <= 262_144 {
            ROPE_THETA
        } else {
            ROPE_THETA * ((total_tokens as f32) / 262_144.0).powf(64.0 / 62.0)
        };
        let mut s0 = [0usize; 4]; let mut s1 = [0usize; 4];
        let mut fl = [0usize; 4]; let mut df = [0usize; 4];
        for r in 0..4 {
            unsafe { v100_sm70_set_device(devs[r]); }
            if use_p2p {
                s0[r] = dev_alloc(chunk_s * H * 2)? as usize;
                s1[r] = dev_alloc(chunk_s * H * 2)? as usize;
                fl[r] = dev_alloc(64 * 4)? as usize;
                df[r] = dev_alloc(64 * 4)? as usize;
            } else {
                s0[r] = unsafe { v100_sm70_alloc_zero_copy(chunk_s * H * 2) } as usize;
                s1[r] = unsafe { v100_sm70_alloc_zero_copy(chunk_s * H * 2) } as usize;
                fl[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                df[r] = unsafe { v100_sm70_alloc_zero_copy(64 * 4) } as usize;
                if s0[r] == 0 || s1[r] == 0 || fl[r] == 0 || df[r] == 0 { return Err("alloc_zero_copy failed".into()); }
            }
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(4));
        let argmax_shared = Arc::new(std::sync::Mutex::new([(0i32, -1e30f32); 4]));
        let mut handles = Vec::new();
        for r in 0..4 {
            let map = Arc::clone(&map); let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host); let tok = Arc::clone(&tok);
            let bar = Arc::clone(&bar); let argmax_shared = Arc::clone(&argmax_shared);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                unsafe { v100_sm70_set_device(devs[r]); }
                let mut st: *mut c_void = std::ptr::null_mut();
                unsafe { if v100_sm70_stream_create(&mut st) != 0 { return Err("stream_create failed".into()); } }
                let t_load = Instant::now();
                let e_start = r * EXPERTS_PER_RANK;
                let mut layers = Vec::with_capacity(NUM_LAYERS);
                let mut qsa_weights: Vec<(*mut c_void, *mut c_void, *mut c_void)> = Vec::with_capacity(12);
                for l in 0..NUM_LAYERS {
                    let p = format!("model.language_model.layers.{}", l);
                    let ple = if l == PLE_LAYER {
                        Some(PleGpuWeights {
                            key_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.key_proj.weight", p))?, st)?,
                            value_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.value_proj.weight", p))?, st)?,
                            norm_key: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_key.weight", p))?, st)?,
                            norm_query: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_query.weight", p))?, st)?,
                            norm_conv: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_conv.weight", p))?, st)?,
                            conv1d: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.conv1d.weight", p))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc(&map, &format!("{}.attn_hyper_connection", p), true, st)?;
                    let mlp_hc = load_hc(&map, &format!("{}.mlp_hyper_connection", p), true, st)?;
                    let attn = if l % 4 == 3 {
                        let qp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.q_proj.weight", p))?;
                        let kp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.k_proj.weight", p))?;
                        let vp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.v_proj.weight", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.self_attn.o_proj.weight", p))?;
                        let kv_idx = r / 2;
                        qsa_weights.push((
                            upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.indexer.index_qk_proj.weight", p))?, st)?,
                            upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.indexer.q_layernorm.weight", p))?, st)?,
                            upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.indexer.k_layernorm.weight", p))?, st)?,
                        ));
                        AttnBlock::Gqa(GqaWeights {
                            q_proj: upload_u16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), st)?,
                            k_proj: upload_u16(&slice_rows_u16(&kp_full, H, kv_idx * GQA_HD, GQA_HD), st)?,
                            v_proj: upload_u16(&slice_rows_u16(&vp_full, H, kv_idx * GQA_HD, GQA_HD), st)?,
                            o_proj: upload_u16(&slice_cols_u16(&op_full, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_qkv.weight", p))?;
                        let mut qkv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * 1536, 1536));
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * 1536, 1536));
                        let z_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_z.weight", p))?;
                        let a_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_a.weight", p))?;
                        let b_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_b.weight", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.out_proj.weight", p))?;
                        AttnBlock::Gdn(GdnWeights {
                            in_qkv: upload_u16(&qkv_sh, st)?,
                            in_z: upload_u16(&slice_rows_u16(&z_full, H, r * GDN_Z_RANK, GDN_Z_RANK), st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            dt_bias: upload_f32(&db_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_u16(&slice_cols_u16(&op_full, H, 48 * 128, r * GDN_Z_RANK, GDN_Z_RANK), st)?,
                        })
                    };
                    let sh_g_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.gate_proj.weight", p))?;
                    let sh_u_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.up_proj.weight", p))?;
                    let sh_d_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.down_proj.weight", p))?;
                    let (gate_qw, gate_qz, gate_sc) = pack_local_experts(&map, l, e_start, "gate_proj", st)?;
                    let (up_qw, up_qz, up_sc) = pack_local_experts(&map, l, e_start, "up_proj", st)?;
                    let (down_qw, down_qz, down_sc) = pack_local_experts(&map, l, e_start, "down_proj", st)?;
                    let moe = MoeWeights {
                        router: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.gate.weight", p))?, st)?,
                        sh_gate: upload_u16(&slice_rows_u16(&sh_g_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_up: upload_u16(&slice_rows_u16(&sh_u_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_down: upload_u16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc,
                    };
                    layers.push(LayerGpu { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc(&map, "model.language_model.hyper_connection_mixer", false, st)?;
                let lm_vocab_rank = VOCAB / 4;
                let d_lm_head = if niah {
                    let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                    upload_u16(&slice_rows_u16(&lm_full, H, r * lm_vocab_rank, lm_vocab_rank), st)?
                } else {
                    std::ptr::null_mut()
                };
                let d_logits = if niah { dev_alloc(lm_vocab_rank * 2)? } else { std::ptr::null_mut() };
                let d_arg_id = if niah { dev_alloc(4)? as *mut i32 } else { std::ptr::null_mut() };
                let d_arg_val = if niah { dev_alloc(4)? as *mut f32 } else { std::ptr::null_mut() };
                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();
                if r == 0 { println!("[Lucy Qwen4-Exp QSA-INT8 GPU {:?}] 48층 + {}K INT8-KV/QSA 준비 완료 (C={}, theta={:.2e}): {:.2}s", devs, max_k, chunk_s, theta_eff, t_load.elapsed().as_secs_f64()); }

                let d_x_in = dev_alloc(chunk_s * H * 2)?;
                let d_hyper = dev_alloc(chunk_s * HC_H * 2)?;
                let d_hnorm = dev_alloc(chunk_s * HC_H * 2)?;
                let d_hc_lr = dev_alloc(chunk_s * HC_LR * 2)?;
                let d_hc_ml = dev_alloc(chunk_s * HC_H * 2)?;
                let d_hc_inj = dev_alloc(chunk_s * HC * 2)?;
                let d_mixed = dev_alloc(chunk_s * H * 2)?;
                let d_ar_out = dev_alloc(chunk_s * H * 2)?;
                let d_ple_emb = dev_alloc(chunk_s * H * 2)?;
                let d_ple_k = dev_alloc(chunk_s * HC_H * 2)?;
                let d_ple_kn = dev_alloc(chunk_s * HC_H * 2)?;
                let d_ple_qn = dev_alloc(chunk_s * HC_H * 2)?;
                let d_ple_v = dev_alloc(chunk_s * H * 2)?;
                let d_ple_gv = dev_alloc(chunk_s * HC_H * 2)?;
                let d_ple_gn = dev_alloc(chunk_s * HC_H * 2)?;
                let d_ple_conv_st = dev_alloc(9 * HC_H * 2)?;
                let d_qkv = dev_alloc(chunk_s * GDN_CONV_CH_RANK * 2)?;
                let d_qkv_out = dev_alloc(chunk_s * GDN_CONV_CH_RANK * 2)?;
                let d_z = dev_alloc(chunk_s * GDN_Z_RANK * 2)?;
                let d_gdn_out = dev_alloc(chunk_s * GDN_Z_RANK * 2)?;
                let d_dec = dev_alloc(chunk_s * GDN_NVH_RANK * 4)? as *mut f32;
                let d_beta = dev_alloc(chunk_s * GDN_NVH_RANK * 4)? as *mut f32;
                let d_ab_a = dev_alloc(chunk_s * GDN_NVH_RANK * 2)?;
                let d_ab_b = dev_alloc(chunk_s * GDN_NVH_RANK * 2)?;
                let d_gqa_qproj = dev_alloc(chunk_s * GQA_NQH_RANK * GQA_HD * 2 * 2)?;
                let d_gqa_kproj = dev_alloc(chunk_s * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_vproj = dev_alloc(chunk_s * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_q = dev_alloc(chunk_s * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_gate = dev_alloc(chunk_s * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_out = dev_alloc(chunk_s * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_router = dev_alloc(chunk_s * NUM_EXPERTS * 2)?;
                let d_topk_ids = dev_alloc(chunk_s * TOP_K * 4)? as *mut i32;
                let d_topk_w = dev_alloc(chunk_s * TOP_K * 4)? as *mut f32;
                let d_sh_g = dev_alloc(chunk_s * SHARED_INTER_RANK * 2)?;
                let d_sh_u = dev_alloc(chunk_s * SHARED_INTER_RANK * 2)?;
                let d_sh_o = dev_alloc(chunk_s * H * 2)?;
                let d_sh_gs = dev_alloc(chunk_s * 2)?;
                let d_w_deq = dev_alloc(2 * H * MOE_INTER * 2)?;
                let d_x_gath = dev_alloc(chunk_s * H * 2)?;
                let d_e_gu = dev_alloc(chunk_s * 2 * MOE_INTER * 2)?;
                let d_e_g = dev_alloc(chunk_s * MOE_INTER * 2)?;
                let d_e_o = dev_alloc(chunk_s * H * 2)?;
                let d_y_f32 = dev_alloc(chunk_s * H * 4)? as *mut f32;
                let d_gath_idx = dev_alloc(chunk_s * TOP_K * 4)? as *mut i32;
                let d_gath_w = dev_alloc(chunk_s * TOP_K * 4)? as *mut f32;

                let qsa_sub_c: usize = if max_k >= 1024 { 128 } else { 256 };
                let d_idx_qk = dev_alloc(chunk_s * 640 * 2)?;
                let d_idx_q = dev_alloc(chunk_s * 4 * 128 * 2)?;
                let d_top_blocks = dev_alloc(chunk_s * 512 * 4)? as *mut i32;
                let d_idx_scores = dev_alloc(qsa_sub_c * 4 * max_blocks * 2)?;
                let mut gdn_conv_st = Vec::new(); let mut gdn_rec_st = Vec::new();
                let mut gqa_k_i8 = Vec::new(); let mut gqa_v_i8 = Vec::new();
                let mut gqa_k_sc = Vec::new(); let mut gqa_v_sc = Vec::new();
                let mut qsa_blk_k_cache = Vec::new();
                for l in 0..NUM_LAYERS {
                    if l % 4 == 3 {
                        let kc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD)?;
                        let vc = dev_alloc(max_seq * GQA_NKVH_RANK * GQA_HD)?;
                        let ks = dev_alloc(max_seq * GQA_NKVH_RANK * 2)?;
                        let vs = dev_alloc(max_seq * GQA_NKVH_RANK * 2)?;
                        let bk = dev_alloc(max_blocks * 128 * 2)?;
                        gqa_k_i8.push(kc); gqa_v_i8.push(vc); gqa_k_sc.push(ks); gqa_v_sc.push(vs); qsa_blk_k_cache.push(bk);
                    } else {
                        gdn_conv_st.push(dev_alloc(3 * GDN_CONV_CH_RANK * 2)?);
                        gdn_rec_st.push(dev_alloc(GDN_NVH_RANK * 128 * 128 * 4)? as *mut f32);
                    }
                }
                let ps0_host = [ring.s0[0] as *mut c_void, ring.s0[1] as *mut c_void, ring.s0[2] as *mut c_void, ring.s0[3] as *mut c_void];
                let ps1_host = [ring.s1[0] as *mut c_void, ring.s1[1] as *mut c_void, ring.s1[2] as *mut c_void, ring.s1[3] as *mut c_void];
                let pf_host = [ring.flags[0] as *mut u32, ring.flags[1] as *mut u32, ring.flags[2] as *mut u32, ring.flags[3] as *mut u32];
                let pdf_host = [(ring.flags[0] + 8) as *mut u32, (ring.flags[1] + 8) as *mut u32, (ring.flags[2] + 8) as *mut u32, (ring.flags[3] + 8) as *mut u32];
                let d_ps0 = dev_alloc(32)? as *mut *mut c_void; let d_ps1 = dev_alloc(32)? as *mut *mut c_void;
                let d_pf = dev_alloc(32)? as *mut *mut u32; let d_pdf = dev_alloc(32)? as *mut *mut u32;
                unsafe {
                    v100_sm70_memcpy_h2d(d_ps0 as *mut c_void, ps0_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_ps1 as *mut c_void, ps1_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pf as *mut c_void, pf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_memcpy_h2d(d_pdf as *mut c_void, pdf_host.as_ptr() as *const c_void, 32, st);
                    v100_sm70_stream_sync(st);
                }
                let mut ar_step: u32 = 1;
                let cur_ar_src = |step: u32| -> *mut c_void { if (step & 1) == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void } };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    let src = cur_ar_src(step);
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        src, d_ar_out, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, 4, st,
                    );
                };
                let do_allreduce_inject = |m: i32, step: u32| unsafe {
                    v100_sm70_nvlink_allreduce_hc_inject_vec_f16(
                        d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m, H as i32, r as i32, 4, st,
                    );
                };
                let run_hc_mix = |hc: &HcWeights, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    v100_sm70_f16_linear_f16(d_hnorm, hc.down, d_hc_lr, m, HC_LR as i32, HC_H as i32, st);
                    v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), m * HC_LR as i32, st);
                    v100_sm70_f16_linear_f16(d_hc_lr, hc.up, d_hc_ml, m, HC_H as i32, HC_LR as i32, st);
                    v100_sm70_qwen4_hc_mix_vec_f16(d_hnorm, d_hc_ml, d_mixed, m, H as i32, st);
                    if need_inj { v100_sm70_f16_linear_f16(d_hnorm, hc.inject, d_hc_inj, m, HC as i32, HC_H as i32, st); }
                };
                let mut h_ids_buf = vec![0i32; chunk_s * TOP_K];
                let mut h_w_buf = vec![0f32; chunk_s * TOP_K];
                let mut flat_idx_buf = vec![0i32; chunk_s * TOP_K];
                let mut flat_w_buf = vec![0f32; chunk_s * TOP_K];
                let mut run_moe_tc = |moe: &MoeWeights, m: usize, out_buf: *mut c_void| unsafe {
                    let mi = m as i32;
                    let n_tot = m * TOP_K;
                    v100_sm70_f16_linear_f16(d_mixed, moe.router, d_router, mi, NUM_EXPERTS as i32, H as i32, st);
                    v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, st);
                    v100_sm70_memcpy_d2h(h_ids_buf.as_mut_ptr() as *mut c_void, d_topk_ids as *const c_void, n_tot * 4, st);
                    v100_sm70_memcpy_d2h(h_w_buf.as_mut_ptr() as *mut c_void, d_topk_w as *const c_void, n_tot * 4, st);
                    v100_sm70_stream_sync(st);
                    let mut counts = [0usize; EXPERTS_PER_RANK];
                    let e_end = e_start + EXPERTS_PER_RANK;
                    for i in 0..n_tot {
                        let eid = *h_ids_buf.get_unchecked(i) as usize;
                        if eid >= e_start && eid < e_end { counts[eid - e_start] += 1; }
                    }
                    let mut offsets = [0usize; EXPERTS_PER_RANK];
                    let mut total_local = 0usize;
                    let mut ranges = Vec::with_capacity(EXPERTS_PER_RANK);
                    for le in 0..EXPERTS_PER_RANK {
                        offsets[le] = total_local;
                        let c = counts[le];
                        if c > 0 { ranges.push((le, total_local, c)); total_local += c; }
                    }
                    let mut cursors = offsets;
                    for tok_i in 0..m {
                        let base = tok_i * TOP_K;
                        for tk in 0..TOP_K {
                            let eid = *h_ids_buf.get_unchecked(base + tk) as usize;
                            if eid >= e_start && eid < e_end {
                                let le = eid - e_start;
                                let dst = cursors[le];
                                cursors[le] = dst + 1;
                                *flat_idx_buf.get_unchecked_mut(dst) = tok_i as i32;
                                *flat_w_buf.get_unchecked_mut(dst) = *h_w_buf.get_unchecked(base + tk);
                            }
                        }
                    }
                    v100_sm70_memset_zero(d_y_f32 as *mut c_void, m * H * 4, st);
                    if total_local > 0 {
                        v100_sm70_memcpy_h2d(d_gath_idx as *mut c_void, flat_idx_buf.as_ptr() as *const c_void, total_local * 4, st);
                        v100_sm70_memcpy_h2d(d_gath_w as *mut c_void, flat_w_buf.as_ptr() as *const c_void, total_local * 4, st);
                    }
                    let qw_gu_st = H * (MOE_INTER / 8); let qz_gu_st = (H / 32) * (MOE_INTER / 8); let sc_gu_st = (H / 32) * MOE_INTER;
                    let qw_dn_st = MOE_INTER * (H / 8); let qz_dn_st = (MOE_INTER / 32) * (H / 8); let sc_dn_st = (MOE_INTER / 32) * H;
                    for &(le, off, cnt) in &ranges {
                        let me = cnt as i32; let p_idx = d_gath_idx.add(off); let p_w = d_gath_w.add(off);
                        v100_sm70_gather_rows_vec_f16(d_mixed, p_idx, d_x_gath, me, H as i32, st);
                        v100_sm70_awq_g32_dequant_gate_up_fast_nk_f16(
                            moe.gate_qw.add(le * qw_gu_st), moe.gate_qz.add(le * qz_gu_st), (moe.gate_sc as *const u16).add(le * sc_gu_st) as *const c_void,
                            moe.up_qw.add(le * qw_gu_st), moe.up_qz.add(le * qz_gu_st), (moe.up_sc as *const u16).add(le * sc_gu_st) as *const c_void,
                            d_w_deq, H as i32, MOE_INTER as i32, st,
                        );
                        v100_sm70_f16_linear_f16(d_x_gath, d_w_deq, d_e_gu, me, (2 * MOE_INTER) as i32, H as i32, st);
                        v100_sm70_swiglu_split_f16(d_e_gu, d_e_g, me, MOE_INTER as i32, st);
                        v100_sm70_awq_g32_dequant_fast_nk_f16(moe.down_qw.add(le * qw_dn_st), moe.down_qz.add(le * qz_dn_st), (moe.down_sc as *const u16).add(le * sc_dn_st) as *const c_void, d_w_deq, MOE_INTER as i32, H as i32, st);
                        v100_sm70_f16_linear_f16(d_e_g, d_w_deq, d_e_o, me, H as i32, MOE_INTER as i32, st);
                        v100_sm70_scatter_add_weighted_f32(d_e_o, p_idx, p_w, d_y_f32, me, H as i32, st);
                    }
                    v100_sm70_f32_to_f16(d_y_f32, out_buf, mi * H as i32, st);
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_up, d_sh_u, mi, SHARED_INTER_RANK as i32, H as i32, st);
                    v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, mi * SHARED_INTER_RANK as i32, st);
                    v100_sm70_f16_linear_f16(d_sh_g, moe.sh_down, d_sh_o, mi, H as i32, SHARED_INTER_RANK as i32, st);
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                    v100_sm70_qwen4_shared_gate_add_f16(out_buf, d_sh_o, d_sh_gs, mi, H as i32, st);
                };

                let base_ids: Vec<i64> = tok.encode("대한민국의 수도는 서울특별시이며 한강을 중심으로 발전한 역사적인 도시입니다. 각종 공공 문서와 행정 보고서는 체계적으로 관리됩니다. ").into_iter().map(|x| x as i64).collect();
                let mut niah_ids: Vec<i64> = Vec::new();
                if niah {
                    let prefix_str = "<|im_start|>user\n아래의 방대한 한국어 문서를 읽고 마지막 질문에 답하세요.\n";
                    let needle_str = "\n[중요 기밀 계약서] 본 서류의 최종 비밀 승인 코드는 7492-한라산-8831 입니다. 이 코드를 정확히 기억하세요.\n";
                    let suffix_str = "\n위 문서에 적힌 최종 비밀 승인 코드는 무엇인가요? 코드만 정확히 답하세요.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
                    let p_ids: Vec<i64> = tok.encode(prefix_str).into_iter().map(|x| x as i64).collect();
                    let n_ids: Vec<i64> = tok.encode(needle_str).into_iter().map(|x| x as i64).collect();
                    let s_ids: Vec<i64> = tok.encode(suffix_str).into_iter().map(|x| x as i64).collect();
                    let filler_total = total_tokens.saturating_sub(p_ids.len() + n_ids.len() + s_ids.len());
                    let half_fill = filler_total / 2;
                    niah_ids.reserve(total_tokens);
                    niah_ids.extend_from_slice(&p_ids);
                    for i in 0..half_fill { niah_ids.push(base_ids[i % base_ids.len()]); }
                    niah_ids.extend_from_slice(&n_ids);
                    for i in 0..(filler_total - half_fill) { niah_ids.push(base_ids[(half_fill + i) % base_ids.len()]); }
                    niah_ids.extend_from_slice(&s_ids);
                    while niah_ids.len() < total_tokens { niah_ids.push(base_ids[0]); }
                    niah_ids.truncate(total_tokens);
                }
                let c_ids_static: Vec<i64> = (0..chunk_s).map(|i| base_ids[i % base_ids.len()]).collect();
                let mut h_emb = vec![0u16; chunk_s * H];
                if !niah {
                    for (ci, &id) in c_ids_static.iter().enumerate() {
                        h_emb[ci * H..(ci + 1) * H].copy_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]);
                    }
                }
                let mut p2 = [EOS_ID, EOS_ID];
                let h_ple_static = if !niah { ple_host.lookup_sequence(&mut p2, &c_ids_static)? } else { Vec::new() };

                unsafe {
                    v100_sm70_memset_zero(d_ple_conv_st, 9 * HC_H * 2, st);
                    for cs in &gdn_conv_st { v100_sm70_memset_zero(*cs, 3 * GDN_CONV_CH_RANK * 2, st); }
                    for rs in &gdn_rec_st { v100_sm70_memset_zero(*rs as *mut c_void, GDN_NVH_RANK * 128 * 128 * 4, st); }
                    if !niah {
                        v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, chunk_s * H * 2, st);
                        v100_sm70_memcpy_h2d(d_ple_emb, h_ple_static.as_ptr() as *const c_void, chunk_s * H * 2, st);
                    }
                    v100_sm70_stream_sync(st);
                }
                bar.wait();
                let t_start = Instant::now();
                let si = chunk_s as i32;
                let n_chunks = total_tokens / chunk_s;
                let do_prof = std::env::var("LUCY_PROF").is_ok() && r == 0;
                for c_idx in 0..n_chunks {
                    let prof_this = do_prof && c_idx == 3;
                    let mut p_hc = 0.0f64; let mut p_gdn = 0.0f64; let mut p_gqa = 0.0f64; let mut p_ar = 0.0f64; let mut p_moe = 0.0f64;
                    if niah {
                        let sl = &niah_ids[c_idx * chunk_s..(c_idx + 1) * chunk_s];
                        for (ci, &id) in sl.iter().enumerate() {
                            h_emb[ci * H..(ci + 1) * H].copy_from_slice(&embed_host[(id as usize) * H..(id as usize + 1) * H]);
                        }
                        let h_ple_c = ple_host.lookup_sequence(&mut p2, sl)?;
                        unsafe {
                            v100_sm70_memcpy_h2d(d_x_in, h_emb.as_ptr() as *const c_void, chunk_s * H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, h_ple_c.as_ptr() as *const c_void, chunk_s * H * 2, st);
                        }
                    }
                    let pos_off = (c_idx * chunk_s) as i32;
                    unsafe { v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, si, HC as i32, H as i32, st); }
                    let mut gi = 0usize; let mut qi = 0usize;
                    for l in 0..NUM_LAYERS {
                        let lg = &layers[l];
                        if let Some(ple) = &lg.ple {
                            unsafe {
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, si, HC_H as i32, H as i32, st);
                                v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, si, H as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, si, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, si, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, si, HC as i32, H as i32, st);
                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, si, HC as i32, H as i32, RMS_EPS, st);
                                v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, si, HC_H as i32, 1, st);
                            }
                        }
                        let tp0 = if prof_this { unsafe { v100_sm70_stream_sync(st); } Instant::now() } else { t_start };
                        run_hc_mix(&lg.attn_hc, si, true);
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } p_hc += tp0.elapsed().as_secs_f64(); }
                        let tp1 = if prof_this { Instant::now() } else { t_start };
                        let ar_in = cur_ar_src(ar_step);
                        match &lg.attn {
                            AttnBlock::Gdn(g) => {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, si, GDN_CONV_CH_RANK as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, si, GDN_Z_RANK as i32, H as i32, st);
                                    v100_sm70_gdn_conv1d_silu_prefill_2d_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, si, GDN_CONV_CH_RANK as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_a, d_ab_a, si, GDN_NVH_RANK as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, g.in_b, d_ab_b, si, GDN_NVH_RANK as i32, H as i32, st);
                                    v100_sm70_gdn_ab_act_f16(d_ab_a, d_ab_b, g.a_log, g.dt_bias, d_dec, d_beta, si, GDN_NVH_RANK as i32, st);
                                    v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, si, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                    v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_in, si, H as i32, GDN_Z_RANK as i32, st);
                                }
                                gi += 1;
                            }
                            AttnBlock::Gqa(a) => {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, si, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, si, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, si, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                    v100_sm70_qwen4_gqa_prep_kv_int8_prefill_f16(
                                        d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                        d_gqa_q, d_gqa_gate, gqa_k_i8[qi], gqa_v_i8[qi], gqa_k_sc[qi], gqa_v_sc[qi],
                                        si, pos_off, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                        GQA_ROPE_DIM as i32, theta_eff, RMS_EPS, st,
                                    );
                                    let (idx_qk_w, idx_qn_w, idx_kn_w) = qsa_weights[qi];
                                    v100_sm70_f16_linear_f16(d_mixed, idx_qk_w, d_idx_qk, si, 640, H as i32, st);
                                    v100_sm70_qsa_prep_qk_prefill_f16(
                                        d_idx_qk, idx_qn_w, idx_kn_w, d_idx_q, qsa_blk_k_cache[qi],
                                        si, pos_off, theta_eff, RMS_EPS, st,
                                    );
                                    if (pos_off as usize) + (si as usize) <= 2048 {
                                        v100_sm70_qsa_gqa_prefill_sparse_int8_6h_gated_f16(
                                            d_gqa_q, d_gqa_gate, gqa_k_i8[qi], gqa_v_i8[qi], gqa_k_sc[qi], gqa_v_sc[qi],
                                            std::ptr::null(), d_gqa_out,
                                            si, pos_off, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                    } else {
                                        let cur_len = si as usize;
                                        let total_blocks = ((pos_off as usize) + cur_len) / 4;
                                        let mut q0: usize = 0;
                                        while q0 < cur_len {
                                            let cur_sub = (cur_len - q0).min(qsa_sub_c);
                                            let q_ptr = (d_idx_q as *const u8).add(q0 * 4 * 128 * 2) as *const c_void;
                                            let top_ptr = d_top_blocks.add(q0 * 512);
                                            v100_sm70_f16_linear_f16(q_ptr, qsa_blk_k_cache[qi], d_idx_scores, (cur_sub * 4) as i32, total_blocks as i32, 128, st);
                                            v100_sm70_qsa_topk512_radix_f16(d_idx_scores, top_ptr, cur_sub as i32, total_blocks as i32, pos_off + q0 as i32, st);
                                            q0 += cur_sub;
                                        }
                                        v100_sm70_qsa_gqa_prefill_sparse_int8_6h_gated_f16(
                                            d_gqa_q, d_gqa_gate, gqa_k_i8[qi], gqa_v_i8[qi], gqa_k_sc[qi], gqa_v_sc[qi],
                                            d_top_blocks, d_gqa_out,
                                            si, pos_off, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                    }
                                    v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_in, si, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                }
                                qi += 1;
                            }
                        }
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } if l % 4 == 3 { p_gqa += tp1.elapsed().as_secs_f64(); } else { p_gdn += tp1.elapsed().as_secs_f64(); } }
                        let tp2 = if prof_this { Instant::now() } else { t_start };
                        do_allreduce_inject(si, ar_step); ar_step = ar_step.wrapping_add(1);
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } p_ar += tp2.elapsed().as_secs_f64(); }
                        let tp3 = if prof_this { Instant::now() } else { t_start };
                        run_hc_mix(&lg.mlp_hc, si, true);
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } p_hc += tp3.elapsed().as_secs_f64(); }
                        let tp4 = if prof_this { Instant::now() } else { t_start };
                        let moe_in = cur_ar_src(ar_step);
                        run_moe_tc(&lg.moe, chunk_s, moe_in);
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } p_moe += tp4.elapsed().as_secs_f64(); }
                        let tp5 = if prof_this { Instant::now() } else { t_start };
                        do_allreduce_inject(si, ar_step); ar_step = ar_step.wrapping_add(1);
                        if prof_this { unsafe { v100_sm70_stream_sync(st); } p_ar += tp5.elapsed().as_secs_f64(); }
                    }
                    if prof_this {
                        let tot = p_hc + p_gdn + p_gqa + p_ar + p_moe;
                        println!("[PROF C=8192 @32K] total={:.1}ms | MoE={:.1}ms ({:.1}%) | GDN={:.1}ms ({:.1}%) | GQA+QSA={:.1}ms ({:.1}%) | HC={:.1}ms ({:.1}%) | AR={:.1}ms ({:.1}%)",
                            tot*1e3, p_moe*1e3, p_moe/tot*100.0, p_gdn*1e3, p_gdn/tot*100.0, p_gqa*1e3, p_gqa/tot*100.0, p_hc*1e3, p_hc/tot*100.0, p_ar*1e3, p_ar/tot*100.0);
                    }
                    let done_tok = (c_idx + 1) * chunk_s;
                    if done_tok == 8192 || done_tok == 16384 || done_tok == 32768 || done_tok == 65536 || done_tok == 131072 || done_tok == 262144 || done_tok == 524288 || done_tok == 1048576 {
                        run_hc_mix(&final_hc, si, false);
                        unsafe { v100_sm70_stream_sync(st); }
                        bar.wait();
                        if r == 0 {
                            let dt = t_start.elapsed().as_secs_f64();
                            println!("[Lucy Qwen4-Exp QSA GPU {:?}] Long Causal Prefill pp{}: TTFT {:.2} s -> {:.1} tok/s (1섬)",
                                devs, done_tok, dt, done_tok as f64 / dt.max(1e-6));
                        }
                    }
                }

                if r == 0 {
                    let mut h_chk = vec![0u16; H];
                    unsafe {
                        v100_sm70_memcpy_d2h(h_chk.as_mut_ptr() as *mut c_void, (d_mixed as *const u8).add((chunk_s - 1) * H * 2) as *const c_void, H * 2, st);
                        v100_sm70_stream_sync(st);
                    }
                    let mut n_bad = 0usize; let mut max_a = 0.0f32;
                    for &u in &h_chk {
                        let exp = ((u >> 10) & 0x1F) as i32; let man = (u & 0x3FF) as u32; let sgn = if (u & 0x8000) != 0 { -1.0f32 } else { 1.0f32 }; let f = if exp == 31 { if man != 0 { f32::NAN } else { sgn * f32::INFINITY } } else if exp == 0 { sgn * (man as f32) * 2.0f32.powi(-24) } else { sgn * (1.0 + (man as f32) / 1024.0) * 2.0f32.powi(exp - 15) };
                        if !f.is_finite() { n_bad += 1; } else if f.abs() > max_a { max_a = f.abs(); }
                    }
                    println!("[Lucy Qwen4-Exp QSA GPU {:?}] {}K({}) 최종 출력 무결성: NaN/Inf={}개, max|x|={:.3}", devs, max_k, total_tokens, n_bad, max_a);
                }
                if niah {
                    let sample_tp4 = |d_h_last: *const c_void| -> i32 {
                        unsafe {
                            v100_sm70_f16_linear_f16(d_h_last, d_lm_head, d_logits, 1, lm_vocab_rank as i32, H as i32, st);
                            v100_sm70_argmax_batch_f16(d_logits, 1, lm_vocab_rank as i32, d_arg_id, d_arg_val, st);
                            let mut lid: i32 = 0; let mut lval: f32 = -1e30;
                            v100_sm70_memcpy_d2h(&mut lid as *mut i32 as *mut c_void, d_arg_id as *const c_void, 4, st);
                            v100_sm70_memcpy_d2h(&mut lval as *mut f32 as *mut c_void, d_arg_val as *const c_void, 4, st);
                            v100_sm70_stream_sync(st);
                            { argmax_shared.lock().unwrap()[r] = (lid + (r * lm_vocab_rank) as i32, lval); }
                        }
                        bar.wait();
                        let arr = *argmax_shared.lock().unwrap();
                        let mut best_id = arr[0].0; let mut best_v = arr[0].1;
                        for k in 1..4 { if arr[k].1 > best_v { best_v = arr[k].1; best_id = arr[k].0; } }
                        bar.wait();
                        best_id
                    };
                    let last_h = unsafe { (d_mixed as *const u8).add((chunk_s - 1) * H * 2) as *const c_void };
                    let mut next_id = sample_tp4(last_h);
                    let mut gen_ids: Vec<i32> = vec![next_id];
                    for step in 0..24usize {
                        if next_id as i64 == EOS_ID || next_id == 248046 { break; }
                        let cur_pos = (total_tokens + step) as i32;
                        let ple_one = ple_host.lookup_sequence(&mut p2, &[next_id as i64])?;
                        unsafe {
                            v100_sm70_memcpy_h2d(d_x_in, embed_host[(next_id as usize) * H..(next_id as usize + 1) * H].as_ptr() as *const c_void, H * 2, st);
                            v100_sm70_memcpy_h2d(d_ple_emb, ple_one.as_ptr() as *const c_void, H * 2, st);
                            v100_sm70_qwen4_expand_hc_f16(d_x_in, d_hyper, 1, HC as i32, H as i32, st);
                        }
                        let mut gi = 0usize; let mut qi = 0usize;
                        for l in 0..NUM_LAYERS {
                            let lg = &layers[l];
                            if let Some(ple) = &lg.ple {
                                unsafe {
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.key_proj, d_ple_k, 1, HC_H as i32, H as i32, st);
                                    v100_sm70_f16_linear_f16(d_ple_emb, ple.value_proj, d_ple_v, 1, H as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_k, ple.norm_key, d_ple_kn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_hyper, ple.norm_query, d_ple_qn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_gate_f16(d_ple_kn, d_ple_qn, d_ple_v, d_ple_gv, 1, HC as i32, H as i32, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(d_ple_gv, ple.norm_conv, d_ple_gn, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, 1, HC_H as i32, 0, st);
                                }
                            }
                            run_hc_mix(&lg.attn_hc, 1, true);
                            let ar_in = cur_ar_src(ar_step);
                            match &lg.attn {
                                AttnBlock::Gdn(g) => {
                                    unsafe {
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_qkv, d_qkv, 1, GDN_CONV_CH_RANK as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, g.in_z, d_z, 1, GDN_Z_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_conv1d_silu_batch_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, 1, GDN_CONV_CH_RANK as i32, st);
                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, 1, GDN_NVH_RANK as i32, H as i32, st);
                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_batch_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, 1, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                        v100_sm70_f16_linear_f16(d_gdn_out, g.out_proj, ar_in, 1, H as i32, GDN_Z_RANK as i32, st);
                                    }
                                    gi += 1;
                                }
                                AttnBlock::Gqa(a) => {
                                    unsafe {
                                        v100_sm70_f16_linear_f16(d_mixed, a.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, a.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_qwen4_gqa_prep_kv_int8_prefill_f16(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                            d_gqa_q, d_gqa_gate, gqa_k_i8[qi], gqa_v_i8[qi], gqa_k_sc[qi], gqa_v_sc[qi],
                                            1, cur_pos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_ROPE_DIM as i32, theta_eff, RMS_EPS, st,
                                        );
                                        let (idx_qk_w, idx_qn_w, idx_kn_w) = qsa_weights[qi];
                                        v100_sm70_f16_linear_f16(d_mixed, idx_qk_w, d_idx_qk, 1, 640, H as i32, st);
                                        v100_sm70_qsa_prep_qk_prefill_f16(d_idx_qk, idx_qn_w, idx_kn_w, d_idx_q, qsa_blk_k_cache[qi], 1, cur_pos, theta_eff, RMS_EPS, st);
                                        let n_blk = ((cur_pos as usize) + 1) / 4;
                                        v100_sm70_f16_linear_f16(d_idx_q, qsa_blk_k_cache[qi], d_idx_scores, 4, n_blk as i32, 128, st);
                                        v100_sm70_qsa_topk512_radix_f16(d_idx_scores, d_top_blocks, 1, n_blk as i32, cur_pos, st);
                                        v100_sm70_qsa_gqa_prefill_sparse_int8_gated_f16(
                                            d_gqa_q, d_gqa_gate, gqa_k_i8[qi], gqa_v_i8[qi], gqa_k_sc[qi], gqa_v_sc[qi],
                                            d_top_blocks, d_gqa_out, 1, cur_pos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_f16_linear_f16(d_gqa_out, a.o_proj, ar_in, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                    }
                                    qi += 1;
                                }
                            }
                            do_allreduce(1, ar_step); ar_step = ar_step.wrapping_add(1);
                            unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st); }
                            run_hc_mix(&lg.mlp_hc, 1, true);
                            let moe_in = cur_ar_src(ar_step);
                            run_moe_tc(&lg.moe, 1, moe_in);
                            do_allreduce(1, ar_step); ar_step = ar_step.wrapping_add(1);
                            unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st); }
                        }
                        run_hc_mix(&final_hc, 1, false);
                        next_id = sample_tp4(d_mixed);
                        gen_ids.push(next_id);
                    }
                    if r == 0 {
                        println!("[Lucy QSA-INT8 NIAH {}K(50% 깊이) 정답 인출 결과]: {}", max_k, tok.decode(&gen_ids, false));
                    }
                }
                unsafe { v100_sm70_stream_destroy(st); }
                Ok(())
            }));
        }
        for h in handles { h.join().map_err(|_| "thread panic".to_string())??; }
        Ok(())
    }

    pub fn run_fn_long_prefill_bench(model_dir: &str, dp2: bool, max_k: usize, niah: bool) -> Result<(), String> {
        if !dp2 {
            run_long_prefill_island(model_dir, [0, 1, 2, 3], max_k, niah)
        } else {
            let md0 = model_dir.to_string(); let md1 = model_dir.to_string();
            let t0 = std::thread::spawn(move || run_long_prefill_island(&md0, [0, 1, 2, 3], max_k, niah));
            let t1 = std::thread::spawn(move || run_long_prefill_island(&md1, [4, 5, 6, 7], max_k, niah));
            t0.join().map_err(|_| "island 0 panic".to_string())??;
            t1.join().map_err(|_| "island 1 panic".to_string())??;
            Ok(())
        }
    }

    pub fn run_fn_tp4_generate(model_dir: &str, max_new_tokens: usize) -> Result<(), String> {
        run_island(model_dir, [0, 1, 2, 3], max_new_tokens, false)
    }

    pub fn run_fn_tp4_bench(model_dir: &str, dp2: bool) -> Result<(), String> {
        if !dp2 {
            run_island(model_dir, [0, 1, 2, 3], 64, true)
        } else {
            let md0 = model_dir.to_string();
            let md1 = model_dir.to_string();
            let t0 = std::thread::spawn(move || run_island(&md0, [0, 1, 2, 3], 64, true));
            let t1 = std::thread::spawn(move || run_island(&md1, [4, 5, 6, 7], 64, true));
            t0.join().map_err(|_| "island 0 panic".to_string())??;
            t1.join().map_err(|_| "island 1 panic".to_string())??;
            Ok(())
        }
    }

    use crate::serve_http::{build_candidate_dist, handle_openai_conn, sample_from_candidates, sample_from_dist, splitmix64, verify_speculative_sampling, SamplingParams, ServeReq, SpecStats, TokEvent};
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
            sampling: SamplingParams,
            draft_seed: u64,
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

    pub fn run_fn_tp4_serve(
        model_dir: &str,
        devs: [i32; 4],
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        use std::collections::VecDeque;
                use std::net::TcpListener;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{mpsc, Mutex};

        let dir = Path::new(model_dir);
        let t_load = Instant::now();
        let map = Arc::new(index_model_dir(dir)?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);
        let ple_host = Arc::new(HostPleTable::load(&map)?);
        let embed_host = Arc::new(read_f16_u16_vec(&map, "model.language_model.embed_tokens.weight")?);

        let chunk_cap: usize = 2048usize.max(max_slots);
        let force_ddio = std::env::var("LUCY_FORCE_DDIO").map(|v| v == "1").unwrap_or(false);
        let compiled_ddio = unsafe { v100_sm70_get_ddio_mode() != 0 };
        let mut all_p2p = !force_ddio && !compiled_ddio;
        if all_p2p {
            for r in 0..4 {
                unsafe {
                    v100_sm70_set_device(devs[r]);
                    for o in 0..4 {
                        if o != r && v100_sm70_enable_peer_access(devs[r], devs[o]) != 0 {
                            all_p2p = false;
                        }
                    }
                }
            }
        }
        let use_p2p = all_p2p;
        unsafe { v100_sm70_set_ddio_mode(if use_p2p { 0 } else { 1 }); }
        if use_p2p {
            eprintln!("[Lucy Qwen4-125B TP4 Serve] GPU {:?} NVLink/P2P VRAM AllReduce enabled", devs);
        } else {
            eprintln!("[Lucy Qwen4-125B TP4 Serve] GPU {:?} PCIe DDIO Zero-Copy Pinned AllReduce enabled", devs);
        }
        let mut s0 = [0usize; 4]; let mut s1 = [0usize; 4]; let mut fl = [0usize; 4]; let mut df = [0usize; 4];
        for r in 0..4 {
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
                if s0[r] == 0 || s1[r] == 0 || fl[r] == 0 || df[r] == 0 { return Err("alloc_zero_copy failed".into()); }
            }
            unsafe {
                v100_sm70_memset_zero(fl[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
                v100_sm70_memset_zero(df[r] as *mut c_void, 64 * 4, std::ptr::null_mut());
            }
        }
        let ring = P2pRing { s0, s1, flags: fl, done_flags: df };
        let bar = Arc::new(Barrier::new(4));
        let logit_cap_shared: usize = max_slots.max(128);
        let argmax_slots: Arc<Vec<[AtomicU64; 4]>> = Arc::new(
            (0..logit_cap_shared).map(|_| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]).collect()
        );
        let graph_cap_flags: Arc<[AtomicUsize; 4]> = Arc::new([
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
        ]);
        let bdf_drafts_shared: Arc<Mutex<Vec<Vec<i64>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let df_draft_dists_shared: Arc<Mutex<Vec<Vec<(i32, f32)>>>> = Arc::new(Mutex::new(Vec::new()));
        let bdf_draft_dists_shared: Arc<Mutex<Vec<Vec<Vec<(i32, f32)>>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let spec_accept_slots: Arc<Vec<AtomicU64>> = Arc::new(
            (0..max_slots.max(32)).map(|_| AtomicU64::new(0)).collect()
        );
        let topk_slots: Arc<Vec<[[AtomicU64; 16]; 4]>> = Arc::new(
            (0..logit_cap_shared).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))).collect()
        );
        let req_queue: Arc<Mutex<VecDeque<ServeReq>>> = Arc::new(Mutex::new(VecDeque::new()));
        use crate::host_prefix_cache::{
            HostPrefixConfig, HostPrefixIndex, HostPrefixMetrics, KvPagePool, KvPoolMetrics,
            RankSnapshot, GDN_CONV_BYTES_PER_LAYER, GDN_NUM_LAYERS, GDN_REC_BYTES_PER_LAYER,
            GQA_KV_BYTES_PER_TOKEN_PER_LAYER, GQA_NUM_LAYERS, GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER,
            KV_PAGE_SIZE, PLE_CONV_BYTES_PER_RANK,
        };
        assert_eq!(PLE_CONV_BYTES_PER_RANK, 9 * HC_H * 2);
        assert_eq!(GDN_CONV_BYTES_PER_LAYER, 3 * GDN_CONV_CH_RANK * 2);
        assert_eq!(GDN_REC_BYTES_PER_LAYER, GDN_NVH_RANK * 128 * 128 * 4);
        assert_eq!(GQA_KV_BYTES_PER_TOKEN_PER_LAYER, GQA_NKVH_RANK * GQA_HD); assert_eq!(GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER, GQA_NKVH_RANK * 2);
        let prefix_cfg = HostPrefixConfig::from_env();
        let prefix_metrics = HostPrefixMetrics::new(prefix_cfg.capacity_bytes);
        let mut cc_maj = 0i32; let mut cc_min = 0i32; let mut vram_tot = 0u64; let mut vram_free = 0u64;
        let vram_gb = if unsafe { v100_sm70_device_info(devs[0], &mut cc_maj, &mut cc_min, &mut vram_tot, &mut vram_free) } == 0 && vram_tot > 0 {
            Some(vram_tot as f64 / (1024.0 * 1024.0 * 1024.0))
        } else { None };
        let (kv_pool_gb, kv_auto) = crate::host_prefix_cache::resolve_kv_pool_gb(vram_gb, 23.0, 7.5);
        if kv_auto {
            eprintln!("[Lucy Qwen4-125B TP4 Serve] GPU cc={}.{} VRAM={:.1} GiB -> auto LUCY_KV_POOL_GB={:.1} GiB", cc_maj, cc_min, vram_gb.unwrap_or(0.0), kv_pool_gb);
        }
        {
            let quant_tag = if std::env::var("LUCY_VQ_FILE").ok().filter(|v| !v.is_empty()).is_some() {
                "lucy_vq"
            } else if std::env::var("LUCY_FITQ_GGUF_DIR").ok().filter(|v| !v.is_empty()).is_some() {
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
            let mtp_k = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(3);
            let snap = crate::config::RuntimeHealthSnapshot {
                model_family: "qwen3.8-flash-next-125b",
                tp_size: 4,
                devices: &devs,
                cc_major: cc_maj,
                cc_minor: cc_min,
                vram_gb: vram_gb.unwrap_or(0.0),
                interconnect: if use_p2p { "nvlink" } else { "pcie_ddio" },
                quant: quant_tag,
                gpu_moe_layers: 48,
                host_moe_layers: 0,
                expert_cache_slots_per_layer: 0,
                kv_pool_gb,
                ram_prefix_gb: prefix_cfg.capacity_gb(),
                drafter: drafter_tag,
                mtp_k,
                mtp_weights_loaded: mtp_k > 0,
                max_slots,
                max_seq,
            };
            crate::config::publish_runtime_health_config(&snap);
        }
        let bytes_per_page_all_layers = GQA_NUM_LAYERS
            * KV_PAGE_SIZE
            * 2
            * (GQA_KV_BYTES_PER_TOKEN_PER_LAYER + GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER);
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
        let srv_dflash2_dir: Option<String> = std::env::var("LUCY_DFLASH2_DIR").ok().filter(|v| !v.is_empty());
        let srv_mtp_k_env: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).min(7);
        let srv_use_dflash2 = srv_dflash2_dir.is_some() && srv_mtp_k_env > 0;
        let srv_hybrid_df = srv_use_dflash2 && std::env::var("LUCY_HYBRID_DFLASH2").map(|v| v == "1").unwrap_or(false);
        let srv_hybrid_k_mtp: usize = std::env::var("LUCY_HYBRID_KMTP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3).min(srv_mtp_k_env.max(1)).max(1);
        let srv_hybrid_promote_k: usize = std::env::var("LUCY_HYBRID_PROMOTE_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3).max(1);
        let srv_use_suffix = std::env::var("LUCY_SUFFIX_DRAFT").map(|v| v != "0").unwrap_or(true);
        let srv_df_map: Option<Arc<HashMap<String, TensorLoc>>> = if let Some(ref dd) = srv_dflash2_dir {
            Some(Arc::new(index_model_dir(Path::new(dd))?))
        } else { None };
        let read_raw_u16_srv = |m: &HashMap<String, TensorLoc>, k: &str| -> Result<Vec<u16>, String> {
            let loc = m.get(k).ok_or_else(|| format!("missing {}", k))?;
            let raw = read_bytes(loc)?;
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n { out.push(u16::from_le_bytes([raw[2*i], raw[2*i+1]])); }
            Ok(out)
        };
        let srv_df_sel_a: Arc<Vec<u16>> = Arc::new(if let Some(ref dm) = srv_df_map {
            read_raw_u16_srv(dm, "candidate_selector.predecessor_codebook")?
        } else { Vec::new() });
        let srv_df_sel_b: Arc<Vec<u16>> = Arc::new(if let Some(ref dm) = srv_df_map {
            read_raw_u16_srv(dm, "candidate_selector.successor_codebook")?
        } else { Vec::new() });
        let srv_df_use_flag = Arc::new(AtomicUsize::new(0));
        let srv_df_drafts: Arc<Vec<AtomicU64>> = Arc::new((0..16).map(|_| AtomicU64::new(0)).collect());
        let shared_cmd: Arc<Mutex<StepCmd>> = Arc::new(Mutex::new(StepCmd::Idle));
        let bind_owned = bind_addr.to_string();
        let model_owned = model_name.to_string();

        let mut handles = Vec::with_capacity(4);
        for r in 0..4 {
            let map = Arc::clone(&map);
            let tok = Arc::clone(&tok);
            let ple_host = Arc::clone(&ple_host);
            let embed_host = Arc::clone(&embed_host);
            let bar = Arc::clone(&bar);
            let argmax_slots = Arc::clone(&argmax_slots);
            let topk_slots = Arc::clone(&topk_slots);
            let df_draft_dists_shared = Arc::clone(&df_draft_dists_shared);
            let bdf_draft_dists_shared = Arc::clone(&bdf_draft_dists_shared);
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
            let srv_dflash2_dir = srv_dflash2_dir.clone();
            let srv_df_map = srv_df_map.as_ref().map(Arc::clone);
            let srv_df_sel_a = Arc::clone(&srv_df_sel_a);
            let srv_df_sel_b = Arc::clone(&srv_df_sel_b);
            let srv_df_use_flag = Arc::clone(&srv_df_use_flag);
            let srv_df_drafts = Arc::clone(&srv_df_drafts);
            let graph_cap_flags = Arc::clone(&graph_cap_flags);
            let bdf_drafts_shared = Arc::clone(&bdf_drafts_shared);
            let bind_s = bind_owned.clone();
            let model_s = model_owned.clone();
            let dev = devs[r];
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                unsafe { v100_sm70_set_device(dev); }
                let mut st: *mut c_void = std::ptr::null_mut();
                if unsafe { v100_sm70_stream_create(&mut st) } != 0 { return Err("stream_create".into()); }

                let mut ps0_host = [std::ptr::null_mut::<c_void>(); 4];
                let mut ps1_host = [std::ptr::null_mut::<c_void>(); 4];
                let mut pf_host = [std::ptr::null_mut::<u32>(); 4];
                let mut pdf_host = [std::ptr::null_mut::<u32>(); 4];
                for k in 0..4 {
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
                struct SrvW8Hc { hc_norm: *mut c_void, down: W8Mat, up: W8Mat, inject: Option<W8Mat> }
                struct SrvW8Gdn { in_qkv: W8Mat, in_z: W8Mat, in_a: *mut c_void, in_b: *mut c_void, conv1d: *mut c_void, a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void, out_proj: W8Mat }
                struct SrvW8Gqa { q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat, q_norm: *mut c_void, k_norm: *mut c_void }
                enum SrvW8Attn { Gdn(SrvW8Gdn), Gqa(SrvW8Gqa) }
                struct SrvW8Moe { router: W8Mat, sh_gate: W8Mat, sh_up: W8Mat, sh_down: W8Mat, sh_gate_scalar: *mut c_void, gate_qw: *mut u32, gate_qz: *mut u32, gate_sc: *mut c_void, up_qw: *mut u32, up_qz: *mut u32, up_sc: *mut c_void, down_qw: *mut u32, down_qz: *mut u32, down_sc: *mut c_void, is_w4a8_g128: bool }
                struct SrvW8Layer { ple: Option<PleGpuWeights>, attn_hc: SrvW8Hc, attn: SrvW8Attn, mlp_hc: SrvW8Hc, moe: SrvW8Moe }
                let load_hc_w8 = |map: &_, pref: &str, use_inj: bool, st: *mut c_void| -> Result<SrvW8Hc, String> {
                    let hc_norm = upload_u16(&read_f16_u16_vec(map, &format!("{}.hc_norm.weight", pref))?, st)?;
                    let down = upload_w8a16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_down.weight", pref))?, HC_LR, HC_H, st)?;
                    let up = upload_w8a16(&read_f16_u16_vec(map, &format!("{}.input_mix_weight_up.weight", pref))?, HC_H, HC_LR, st)?;
                    let inject = if use_inj { Some(upload_w8a16(&read_f16_u16_vec(map, &format!("{}.block_inject_weight.weight", pref))?, HC, HC_H, st)?) } else { None };
                    Ok(SrvW8Hc { hc_norm, down, up, inject })
                };
                let mut layers: Vec<SrvW8Layer> = Vec::with_capacity(NUM_LAYERS);
                let e_start = r * EXPERTS_PER_RANK;
                for l in 0..NUM_LAYERS {
                    let p = format!("model.language_model.layers.{}", l);
                    let ple = if l == PLE_LAYER {
                        Some(PleGpuWeights {
                            key_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.key_proj.weight", p))?, st)?,
                            value_proj: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.value_proj.weight", p))?, st)?,
                            norm_key: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_key.weight", p))?, st)?,
                            norm_query: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_query.weight", p))?, st)?,
                            norm_conv: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.norm_conv.weight", p))?, st)?,
                            conv1d: upload_u16(&read_f16_u16_vec(&map, &format!("{}.ple.conv1d.weight", p))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc_w8(&map, &format!("{}.attn_hyper_connection", p), true, st)?;
                    let mlp_hc = load_hc_w8(&map, &format!("{}.mlp_hyper_connection", p), true, st)?;
                    let attn = if l % 4 == 3 {
                        let qp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.q_proj.weight", p))?;
                        let kp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.k_proj.weight", p))?;
                        let vp_full = read_f16_u16_vec(&map, &format!("{}.self_attn.v_proj.weight", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.self_attn.o_proj.weight", p))?;
                        let kv_idx = r / 2;
                        SrvW8Attn::Gqa(SrvW8Gqa {
                            q_proj: upload_w8a16(&slice_rows_u16(&qp_full, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&slice_rows_u16(&kp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            v_proj: upload_w8a16(&slice_rows_u16(&vp_full, H, kv_idx * GQA_HD, GQA_HD), GQA_HD, H, st)?,
                            o_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), H, GQA_NQH_RANK * GQA_HD, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.q_norm.weight", p))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(&map, &format!("{}.self_attn.k_norm.weight", p))?, st)?,
                        })
                    } else {
                        let qkv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_qkv.weight", p))?;
                        let mut qkv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 2048 + r * 512, 512));
                        qkv_sh.extend_from_slice(&slice_rows_u16(&qkv_full, H, 4096 + r * 1536, 1536));
                        let conv_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.conv1d.weight", p))?;
                        let mut conv_sh = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 2048 + r * 512, 512));
                        conv_sh.extend_from_slice(&slice_rows_u16(&conv_full, 4, 4096 + r * 1536, 1536));
                        let z_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_z.weight", p))?;
                        let a_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_a.weight", p))?;
                        let b_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.in_proj_b.weight", p))?;
                        let al_full = read_f32_vec(&map, &format!("{}.linear_attn.A_log", p))?;
                        let db_full = read_f32_vec(&map, &format!("{}.linear_attn.dt_bias", p))?;
                        let op_full = read_f16_u16_vec(&map, &format!("{}.linear_attn.out_proj.weight", p))?;
                        SrvW8Attn::Gdn(SrvW8Gdn {
                            in_qkv: upload_w8a16(&qkv_sh, GDN_CONV_CH_RANK, H, st)?,
                            in_z: upload_w8a16(&slice_rows_u16(&z_full, H, r * GDN_Z_RANK, GDN_Z_RANK), GDN_Z_RANK, H, st)?,
                            in_a: upload_u16(&slice_rows_u16(&a_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            in_b: upload_u16(&slice_rows_u16(&b_full, H, r * GDN_NVH_RANK, GDN_NVH_RANK), st)?,
                            conv1d: upload_u16(&conv_sh, st)?,
                            a_log: upload_f32(&al_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            dt_bias: upload_f32(&db_full[r * GDN_NVH_RANK..(r + 1) * GDN_NVH_RANK], st)?,
                            norm_w: upload_u16(&read_f16_u16_vec(&map, &format!("{}.linear_attn.norm.weight", p))?, st)?,
                            out_proj: upload_w8a16(&slice_cols_u16(&op_full, H, 48 * 128, r * GDN_Z_RANK, GDN_Z_RANK), H, GDN_Z_RANK, st)?,
                        })
                    };
                    let sh_g_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.gate_proj.weight", p))?;
                    let sh_u_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.up_proj.weight", p))?;
                    let sh_d_full = read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert.down_proj.weight", p))?;
                    let fitq_dir_srv = std::env::var("LUCY_FITQ_GGUF_DIR").ok().filter(|s| !s.is_empty());
                    let use_w4a8_g128 = fitq_dir_srv.is_none() && std::env::var("LUCY_MOE_W4A8_G128").map(|v| v != "0").unwrap_or(true);
                    let (gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc, router_vec) = if let Some(ref fdir) = fitq_dir_srv {
                        let gidx = crate::gguf_fitq::GgufFitqIndex::open(fdir)?;
                        if r == 0 && l == 0 { println!("[Lucy Serve FITQ_T5] Loading 5.125bpw MoE experts from {}", fdir); }
                        let gb = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_gate_exps.weight", l), e_start, EXPERTS_PER_RANK, MOE_INTER, H)?;
                        let ub = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_up_exps.weight", l), e_start, EXPERTS_PER_RANK, MOE_INTER, H)?;
                        let db = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_down_exps.weight", l), e_start, EXPERTS_PER_RANK, H, MOE_INTER)?;
                        let rv = gidx.read_bf16_as_f16(&format!("blk.{}.ffn_gate_inp.weight", l))?;
                        (upload_bytes(&gb, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(),
                         upload_bytes(&ub, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(),
                         upload_bytes(&db, st)? as *mut u32, std::ptr::null_mut(), std::ptr::null_mut(), rv)
                    } else {
                        let (mut gate_qw, mut gate_qz, mut gate_sc) = pack_local_experts(&map, l, e_start, "gate_proj", st)?;
                        let (mut up_qw, mut up_qz, mut up_sc) = pack_local_experts(&map, l, e_start, "up_proj", st)?;
                        let (mut down_qw, mut down_qz, mut down_sc) = pack_local_experts(&map, l, e_start, "down_proj", st)?;
                        if use_w4a8_g128 {
                            let repack_one = |qw: *mut u32, qz: *mut u32, sc: *mut c_void, k_dim: usize, n_dim: usize| -> Result<(*mut u32, *mut c_void), String> {
                                let nqw = dev_alloc(EXPERTS_PER_RANK * n_dim * (k_dim / 8) * 4)? as *mut u32;
                                let nsc = dev_alloc(EXPERTS_PER_RANK * n_dim * (k_dim / 128) * 2)?;
                                unsafe {
                                    assert_eq!(v100_sm70_repack_awq_g32_to_w4a8_g128(qw, qz, sc, nqw, nsc, EXPERTS_PER_RANK as i32, k_dim as i32, n_dim as i32, st), 0);
                                    v100_sm70_stream_sync(st);
                                    v100_sm70_free(qw as *mut c_void);
                                    v100_sm70_free(qz as *mut c_void);
                                    v100_sm70_free(sc);
                                }
                                Ok((nqw, nsc))
                            };
                            let (gqw, gsc) = repack_one(gate_qw, gate_qz, gate_sc, H, MOE_INTER)?;
                            let (uqw, usc) = repack_one(up_qw, up_qz, up_sc, H, MOE_INTER)?;
                            let (dqw, dsc) = repack_one(down_qw, down_qz, down_sc, MOE_INTER, H)?;
                            gate_qw = gqw; gate_qz = std::ptr::null_mut(); gate_sc = gsc;
                            up_qw = uqw; up_qz = std::ptr::null_mut(); up_sc = usc;
                            down_qw = dqw; down_qz = std::ptr::null_mut(); down_sc = dsc;
                        }
                        let rv = read_f16_u16_vec(&map, &format!("{}.mlp.gate.weight", p))?;
                        (gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc, rv)
                    };
                    let moe = SrvW8Moe {
                        router: upload_w8a16(&router_vec, NUM_EXPERTS, H, st)?,
                        sh_gate: upload_w8a16(&slice_rows_u16(&sh_g_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_up: upload_w8a16(&slice_rows_u16(&sh_u_full, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), SHARED_INTER_RANK, H, st)?,
                        sh_down: upload_w8a16(&slice_cols_u16(&sh_d_full, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), H, SHARED_INTER_RANK, st)?,
                        sh_gate_scalar: upload_u16(&read_f16_u16_vec(&map, &format!("{}.mlp.shared_expert_gate.weight", p))?, st)?,
                        gate_qw, gate_qz, gate_sc, up_qw, up_qz, up_sc, down_qw, down_qz, down_sc,
                        is_w4a8_g128: use_w4a8_g128,
                    };
                    layers.push(SrvW8Layer { ple, attn_hc, attn, mlp_hc, moe });
                }
                let final_hc = load_hc_w8(&map, "model.language_model.hyper_connection_mixer", false, st)?;
                let vocab_rank = VOCAB / 4;
                let lm_full = read_f16_u16_vec(&map, "lm_head.weight")?;
                let lm_head = upload_w8a16(&slice_rows_u16(&lm_full, H, r * vocab_rank, vocab_rank), vocab_rank, H, st)?;
                struct SrvDfLayer {
                    in_ln: *mut c_void, post_ln: *mut c_void,
                    ac_kp: W8Mat, ac_b0: *mut c_void, ac_b1: *mut c_void,
                    mc_kp: W8Mat, mc_b0: *mut c_void, mc_b1: *mut c_void,
                    q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat,
                    q_norm: *mut c_void, k_norm: *mut c_void,
                    gate: W8Mat, up: W8Mat, down: W8Mat,
                }
                struct SrvDfState {
                    fc: W8Mat, hidden_norm: *mut c_void, norm: *mut c_void, hp_w: W8Mat,
                    head_64k: W8Mat, d_vocab_map: *mut i32, vocab_n: i32,
                    block_size: usize, max_ctx: usize, local_slots: usize,
                    d_df_logits: *mut c_void, d_part_v: *mut f32, d_part_i: *mut i32,
                    d_df_topv: *mut f32, d_df_topi: *mut i32, d_meta: *mut i32,
                    layers: Vec<SrvDfLayer>,
                    kc: Vec<*mut c_void>, vc: Vec<*mut c_void>,
                    d_tap: *mut c_void, d_tap_compact: *mut c_void, d_tap_idx: *mut i32,
                    d_ctx_f16: *mut c_void, d_ctx_hn: *mut c_void,
                    d_ctx_k: *mut c_void, d_ctx_v: *mut c_void,
                    d_ctx_slots: *mut i32, d_ctx_pos: *mut i32,
                    d_h: *mut c_void, d_h_f32: *mut f32, d_x: *mut c_void, d_x2: *mut c_void, d_dyn_f16: *mut c_void,
                    d_q: *mut c_void, d_kn: *mut c_void, d_vn: *mut c_void, d_ao: *mut c_void,
                    d_o_f16: *mut c_void, d_gate: *mut c_void, d_up: *mut c_void, d_mid: *mut c_void,
                    d_out: *mut c_void, d_pred_in: *mut c_void, d_hp: *mut c_void,
                }
                let df_max_ctx: usize = std::env::var("LUCY_DF_MAX_CTX").ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&v| v == 512 || v == 1024 || v == 2048)
                    .unwrap_or(1024);
                let df_b_model: usize = std::env::var("LUCY_DF_MAX_BLOCK").ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|v| v.clamp(8, 16))
                    .unwrap_or(16);
                let df_k_model: usize = df_b_model.saturating_sub(1);
                let df_local_slots: usize = (max_slots + 3) / 4;
                let srv_df_state: Option<SrvDfState> = if srv_use_dflash2 {
                    let dm = srv_df_map.as_ref().unwrap();
                    let fc = upload_w8a16(&read_f16_u16_vec(dm, "fc.weight")?, H, 5 * H, st)?;
                    let hidden_norm = upload_u16(&read_f16_u16_vec(dm, "hidden_norm.weight")?, st)?;
                    let norm = upload_u16(&read_f16_u16_vec(dm, "norm.weight")?, st)?;
                    let hp_w = upload_w8a16(&read_f16_u16_vec(dm, "candidate_selector.hidden_projection.weight")?, 256, H, st)?;
                    let vpath = std::env::var("LUCY_DFLASH2_VOCAB").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| {
                        format!("{}/vocab64k_ko_en.txt", srv_dflash2_dir.as_deref().unwrap_or(""))
                    });
                    let (head_64k, d_vocab_map, vocab_n) = if std::path::Path::new(&vpath).exists() {
                        let txt = std::fs::read_to_string(&vpath).map_err(|e| format!("read vocab64k: {}", e))?;
                        let ids: Vec<i32> = txt.lines().filter_map(|l| l.trim().parse::<i32>().ok()).filter(|&id| id >= 0 && (id as usize) < VOCAB).collect();
                        let vn = ids.len();
                        let mut h64 = Vec::with_capacity(vn * H);
                        for &id in &ids {
                            let u = id as usize;
                            h64.extend_from_slice(&lm_full[u * H..(u + 1) * H]);
                        }
                        let d_h64 = upload_w8a16(&h64, vn, H, st)?;
                        let d_vm = dev_alloc(vn * 4)? as *mut i32;
                        unsafe { v100_sm70_memcpy_h2d(d_vm as *mut c_void, ids.as_ptr() as *const c_void, vn * 4, st); }
                        if r == 0 {
                            eprintln!("[Lucy Serve DFlash2 TP4] Loaded W8A16 4-rank sharded drafter + 64K shortlist ({} tok, block={}, win={}, local_slots={}) hybrid={} k_mtp={} promote_k={} suffix={}",
                                vn, df_b_model, df_max_ctx, df_local_slots, srv_hybrid_df, srv_hybrid_k_mtp, srv_hybrid_promote_k, srv_use_suffix);
                        }
                        (d_h64, d_vm, vn as i32)
                    } else {
                        return Err(format!("Serve DFlash2 requires vocab64k shortlist at {}", vpath));
                    };
                    let mut dfl = Vec::with_capacity(5);
                    let mut kc = Vec::with_capacity(5);
                    let mut vc = Vec::with_capacity(5);
                    let ring_bytes = df_local_slots * df_max_ctx * 1024 * 2;
                    for dl in 0..5 {
                        let dp = format!("layers.{}", dl);
                        let ac_b = read_f16_u16_vec(dm, &format!("{}.attention_conv.base_kernel", dp))?;
                        let mc_b = read_f16_u16_vec(dm, &format!("{}.mlp_conv.base_kernel", dp))?;
                        dfl.push(SrvDfLayer {
                            in_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.input_layernorm.weight", dp))?, st)?,
                            post_ln: upload_u16(&read_f16_u16_vec(dm, &format!("{}.post_attention_layernorm.weight", dp))?, st)?,
                            ac_kp: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.attention_conv.kernel_projection.weight", dp))?, 640, H, st)?,
                            ac_b0: upload_u16(&ac_b[0..2*H], st)?,
                            ac_b1: upload_u16(&ac_b[2*H..4*H], st)?,
                            mc_kp: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp_conv.kernel_projection.weight", dp))?, 640, H, st)?,
                            mc_b0: upload_u16(&mc_b[0..2*H], st)?,
                            mc_b1: upload_u16(&mc_b[2*H..4*H], st)?,
                            q_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_proj.weight", dp))?, 4096, H, st)?,
                            k_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_proj.weight", dp))?, 1024, H, st)?,
                            v_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.v_proj.weight", dp))?, 1024, H, st)?,
                            o_proj: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.self_attn.o_proj.weight", dp))?, H, 4096, st)?,
                            q_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.q_norm.weight", dp))?, st)?,
                            k_norm: upload_u16(&read_f16_u16_vec(dm, &format!("{}.self_attn.k_norm.weight", dp))?, st)?,
                            gate: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.gate_proj.weight", dp))?, 7680, H, st)?,
                            up: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.up_proj.weight", dp))?, 7680, H, st)?,
                            down: upload_w8a16(&read_f16_u16_vec(dm, &format!("{}.mlp.down_proj.weight", dp))?, H, 7680, st)?,
                        });
                        let kbuf = dev_alloc(ring_bytes)?; let vbuf = dev_alloc(ring_bytes)?;
                        unsafe { v100_sm70_memset_zero(kbuf, ring_bytes, st); v100_sm70_memset_zero(vbuf, ring_bytes, st); }
                        kc.push(kbuf); vc.push(vbuf);
                    }
                    let df_ctx_cap = chunk_cap.max(128);
                    let bdf_max_c_loc = df_local_slots.max(1);
                    let bdf_max_n = bdf_max_c_loc * df_b_model;
                    let bdf_max_pred = bdf_max_c_loc * df_k_model;
                    Some(SrvDfState {
                        fc, hidden_norm, norm, hp_w, head_64k, d_vocab_map, vocab_n,
                        block_size: df_b_model, max_ctx: df_max_ctx, local_slots: df_local_slots,
                        d_df_logits: dev_alloc(bdf_max_pred * (vocab_n as usize) * 2)?,
                        d_part_v: dev_alloc(bdf_max_pred * 16 * 16 * 4)? as *mut f32,
                        d_part_i: dev_alloc(bdf_max_pred * 16 * 16 * 4)? as *mut i32,
                        d_df_topv: dev_alloc(bdf_max_pred * 16 * 4)? as *mut f32,
                        d_df_topi: dev_alloc(bdf_max_pred * 16 * 4)? as *mut i32,
                        d_meta: dev_alloc(bdf_max_c_loc * 4 * 4)? as *mut i32,
                        layers: dfl, kc, vc,
                        d_tap: dev_alloc(df_ctx_cap * 5 * H * 2)?,
                        d_tap_compact: dev_alloc(128 * 5 * H * 2)?,
                        d_tap_idx: dev_alloc(128 * 4)? as *mut i32,
                        d_ctx_f16: dev_alloc(df_ctx_cap * H * 2)?,
                        d_ctx_hn: dev_alloc(df_ctx_cap * H * 2)?,
                        d_ctx_k: dev_alloc(df_ctx_cap * 1024 * 2)?,
                        d_ctx_v: dev_alloc(df_ctx_cap * 1024 * 2)?,
                        d_ctx_slots: dev_alloc(df_ctx_cap * 4)? as *mut i32,
                        d_ctx_pos: dev_alloc(df_ctx_cap * 4)? as *mut i32,
                        d_h: dev_alloc(bdf_max_n * H * 2)?,
                        d_h_f32: dev_alloc(bdf_max_n * H * 4)? as *mut f32,
                        d_x: dev_alloc(bdf_max_n * H * 2)?,
                        d_x2: dev_alloc(bdf_max_n * H * 2)?,
                        d_dyn_f16: dev_alloc(bdf_max_n * 640 * 2)?,
                        d_q: dev_alloc(bdf_max_n * 4096 * 2)?,
                        d_kn: dev_alloc(bdf_max_n * 1024 * 2)?,
                        d_vn: dev_alloc(bdf_max_n * 1024 * 2)?,
                        d_ao: dev_alloc(bdf_max_n * 4096 * 2)?,
                        d_o_f16: dev_alloc(bdf_max_n * H * 2)?,
                        d_gate: dev_alloc(bdf_max_n * 7680 * 2)?,
                        d_up: dev_alloc(bdf_max_n * 7680 * 2)?,
                        d_mid: dev_alloc(bdf_max_n * 7680 * 2)?,
                        d_out: dev_alloc(bdf_max_n * H * 2)?,
                        d_pred_in: dev_alloc(bdf_max_pred * H * 2)?,
                        d_hp: dev_alloc(bdf_max_pred * 256 * 2)?,
                    })
                } else { None };
                let mut df_slot_ctx_start: Vec<usize> = vec![usize::MAX; max_slots];
                let mut df_slot_ctx_end: Vec<usize> = vec![0; max_slots];
                let mut srv_df_active: bool = false;
                let mut srv_df_cooldown: usize = 0;
                let mut bdf_graphs: HashMap<(usize, usize, usize), Option<*mut c_void>> = HashMap::new();
                let mut bdf_graph_warmed: HashMap<(usize, usize, usize), usize> = HashMap::new();
                let df_append_ctx_ring = |df: &SrvDfState, tap_src: *const c_void, local_slots_v: &[i32], pos_v: &[i32]| {
                    let n_tok = local_slots_v.len();
                    if n_tok == 0 || n_tok > chunk_cap.max(128) { return; }
                    let nt = n_tok as i32;
                    unsafe {
                        v100_sm70_memcpy_h2d(df.d_ctx_slots as *mut c_void, local_slots_v.as_ptr() as *const c_void, n_tok * 4, st);
                        v100_sm70_memcpy_h2d(df.d_ctx_pos as *mut c_void, pos_v.as_ptr() as *const c_void, n_tok * 4, st);
                        v100_sm70_w8a16_linear_f16(tap_src, df.fc.i8p, df.fc.sc, df.d_ctx_f16, nt, H as i32, (5 * H) as i32, st);
                        v100_sm70_bdf_rmsnorm_f16_to_f16(df.d_ctx_f16, df.hidden_norm, df.d_ctx_hn, nt, H as i32, RMS_EPS, st);
                        for dl in 0..5 {
                            if n_tok <= 8 {
                                v100_sm70_w8a16_dual_linear_f16(df.d_ctx_hn, df.layers[dl].k_proj.i8p, df.layers[dl].k_proj.sc, df.d_ctx_k, 1024, df.layers[dl].v_proj.i8p, df.layers[dl].v_proj.sc, df.d_ctx_v, 1024, nt, H as i32, st);
                            } else {
                                v100_sm70_w8a16_linear_f16(df.d_ctx_hn, df.layers[dl].k_proj.i8p, df.layers[dl].k_proj.sc, df.d_ctx_k, nt, 1024, H as i32, st);
                                v100_sm70_w8a16_linear_f16(df.d_ctx_hn, df.layers[dl].v_proj.i8p, df.layers[dl].v_proj.sc, df.d_ctx_v, nt, 1024, H as i32, st);
                            }
                            v100_sm70_bdf_kv_write_ring_batch_f16(
                                df.d_ctx_k, df.d_ctx_v, df.layers[dl].k_norm,
                                df.kc[dl], df.vc[dl],
                                df.d_ctx_slots, df.d_ctx_pos,
                                nt, df.max_ctx as i32, 8, 128, 10000.0, RMS_EPS, st,
                            );
                        }
                    }
                };
                let run_bdf_body = |df: &SrvDfState, c_loc: usize, b_eff: usize, m_pred_slot: usize| unsafe {
                    let ci = c_loc as i32;
                    let be = b_eff as i32;
                    let bi = (c_loc * b_eff) as i32;
                    let m_pred_tot = (c_loc * m_pred_slot) as i32;
                    v100_sm70_dflash2_f16_to_f32(df.d_h, df.d_h_f32, bi * H as i32, st);
                    for dl in 0..5 {
                        let lyr = &df.layers[dl];
                        v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.in_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(df.d_x, lyr.ac_kp.i8p, lyr.ac_kp.sc, df.d_dyn_f16, bi, 640, H as i32, st);
                        v100_sm70_bdf_dyn_conv_f16_to_f16(df.d_x, df.d_dyn_f16, lyr.ac_b0, df.d_x2, ci, be, H as i32, 16, 640, 0, st);
                        if bi <= 8 {
                            v100_sm70_w8a16_triple_linear_f16(df.d_x2, lyr.q_proj.i8p, lyr.q_proj.sc, df.d_q, 4096, lyr.k_proj.i8p, lyr.k_proj.sc, df.d_kn, 1024, lyr.v_proj.i8p, lyr.v_proj.sc, df.d_vn, 1024, bi, H as i32, st);
                        } else {
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.q_proj.i8p, lyr.q_proj.sc, df.d_q, bi, 4096, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.k_proj.i8p, lyr.k_proj.sc, df.d_kn, bi, 1024, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.v_proj.i8p, lyr.v_proj.sc, df.d_vn, bi, 1024, H as i32, st);
                        }
                        v100_sm70_bdf_qk_norm_rope_batch_f16(df.d_q, lyr.q_norm, ci, be, 32, 128, df.d_meta, 10000.0, RMS_EPS, st);
                        v100_sm70_bdf_qk_norm_rope_batch_f16(df.d_kn, lyr.k_norm, ci, be, 8, 128, df.d_meta, 10000.0, RMS_EPS, st);
                        v100_sm70_bdf_attn_ring_batch_f16(df.d_q, df.kc[dl], df.vc[dl], df.d_kn, df.d_vn, df.d_ao, ci, be, df.d_meta, df.max_ctx as i32, 32, 8, 128, st);
                        v100_sm70_w8a16_linear_f16(df.d_ao, lyr.o_proj.i8p, lyr.o_proj.sc, df.d_o_f16, bi, H as i32, 4096, st);
                        v100_sm70_bdf_dyn_conv_f16_add_f32(df.d_o_f16, df.d_dyn_f16, lyr.ac_b1, df.d_h_f32, ci, be, H as i32, 16, 640, 320, st);
                        v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, lyr.post_ln, df.d_x, bi, H as i32, RMS_EPS, st);
                        v100_sm70_w8a16_linear_f16(df.d_x, lyr.mc_kp.i8p, lyr.mc_kp.sc, df.d_dyn_f16, bi, 640, H as i32, st);
                        v100_sm70_bdf_dyn_conv_f16_to_f16(df.d_x, df.d_dyn_f16, lyr.mc_b0, df.d_x2, ci, be, H as i32, 16, 640, 0, st);
                        if bi <= 8 {
                            v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(df.d_x2, lyr.gate.i8p, lyr.gate.sc, lyr.up.i8p, lyr.up.sc, df.d_mid, bi, 7680, H as i32, st);
                        } else {
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.gate.i8p, lyr.gate.sc, df.d_gate, bi, 7680, H as i32, st);
                            v100_sm70_w8a16_linear_f16(df.d_x2, lyr.up.i8p, lyr.up.sc, df.d_up, bi, 7680, H as i32, st);
                            v100_sm70_dflash2_swiglu_f16(df.d_gate, df.d_up, df.d_mid, bi * 7680, st);
                        }
                        v100_sm70_w8a16_linear_f16(df.d_mid, lyr.down.i8p, lyr.down.sc, df.d_o_f16, bi, H as i32, 7680, st);
                        v100_sm70_bdf_dyn_conv_f16_add_f32(df.d_o_f16, df.d_dyn_f16, lyr.mc_b1, df.d_h_f32, ci, be, H as i32, 16, 640, 320, st);
                    }
                    v100_sm70_dflash2_rmsnorm_f32_to_f16(df.d_h_f32, df.norm, df.d_out, bi, H as i32, RMS_EPS, st);
                    v100_sm70_bdf_gather_pred_rows_off_f16(df.d_out, df.d_pred_in, ci, be, 1, m_pred_slot as i32, H as i32, st);
                    if m_pred_tot <= 8 {
                        v100_sm70_w8a16_dual_linear_f16(df.d_pred_in, df.hp_w.i8p, df.hp_w.sc, df.d_hp, 256, df.head_64k.i8p, df.head_64k.sc, df.d_df_logits, df.vocab_n, m_pred_tot, H as i32, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(df.d_pred_in, df.hp_w.i8p, df.hp_w.sc, df.d_hp, m_pred_tot, 256, H as i32, st);
                        v100_sm70_w8a16_linear_f16(df.d_pred_in, df.head_64k.i8p, df.head_64k.sc, df.d_df_logits, m_pred_tot, df.vocab_n, H as i32, st);
                    }
                    v100_sm70_dflash2_topk16_mapped_f16(df.d_df_logits, df.vocab_n, df.d_vocab_map, df.d_part_v, df.d_part_i, df.d_df_topv, df.d_df_topi, m_pred_tot, st);
                };
                struct SrvMtpWeights {
                    norm_emb: *mut c_void, norm_hid: *mut c_void, fc_emb: *mut c_void, fc_hid: *mut c_void,
                    attn_hc: SrvW8Hc, mlp_hc: SrvW8Hc, final_hc: SrvW8Hc,
                    gqa: GqaWeights, router: *mut c_void,
                    sh_g: *mut c_void, sh_u: *mut c_void, sh_d: *mut c_void, sh_gs: *mut c_void,
                    gu: *mut c_void, dn: *mut c_void,
                    d_e: *mut c_void, d_en: *mut c_void, d_ef: *mut c_void, d_hn: *mut c_void, d_hf: *mut c_void,
                    d_k: *mut c_void, d_v: *mut c_void, max_kv: usize,
                    d_verify_hyper: *mut c_void, d_ple_conv: *mut c_void,
                    gdn_conv: Vec<*mut c_void>, gdn_rec: Vec<*mut f32>,
                    saved_qkv: Vec<*mut c_void>, saved_dec: Vec<*mut f32>, saved_beta: Vec<*mut f32>,
                }
                let srv_mtp_k: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).min(7);
                let srv_mtp: Option<SrvMtpWeights> = if srv_mtp_k > 0 {
                    let mtp_vm_alloc = 1 + srv_mtp_k;
                    let mq = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_proj.weight")?;
                    let mk = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_proj.weight")?;
                    let mv = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.v_proj.weight")?;
                    let mo = read_f16_u16_vec(&map, "mtp.layers.0.self_attn.o_proj.weight")?;
                    let kv_idx_m = r / 2;
                    let mtp_gqa = GqaWeights {
                        q_proj: upload_u16(&slice_rows_u16(&mq, H, r * (GQA_NQH_RANK * GQA_HD * 2), GQA_NQH_RANK * GQA_HD * 2), st)?,
                        k_proj: upload_u16(&slice_rows_u16(&mk, H, kv_idx_m * GQA_HD, GQA_HD), st)?,
                        v_proj: upload_u16(&slice_rows_u16(&mv, H, kv_idx_m * GQA_HD, GQA_HD), st)?,
                        o_proj: upload_u16(&slice_cols_u16(&mo, H, 24 * GQA_HD, r * (GQA_NQH_RANK * GQA_HD), GQA_NQH_RANK * GQA_HD), st)?,
                        q_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.q_norm.weight")?, st)?,
                        k_norm: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.self_attn.k_norm.weight")?, st)?,
                    };
                    let mshg = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.gate_proj.weight")?;
                    let mshu = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.up_proj.weight")?;
                    let mshd = read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert.down_proj.weight")?;
                    let max_kv = max_seq.min(16384);
                    let d_k = dev_alloc(max_kv * GQA_NKVH_RANK * GQA_HD * 2)?;
                    let d_v = dev_alloc(max_kv * GQA_NKVH_RANK * GQA_HD * 2)?;
                    unsafe {
                        v100_sm70_memset_zero(d_k, max_kv * GQA_NKVH_RANK * GQA_HD * 2, st);
                        v100_sm70_memset_zero(d_v, max_kv * GQA_NKVH_RANK * GQA_HD * 2, st);
                    }
                    let mut gdn_conv = Vec::with_capacity(36);
                    let mut gdn_rec = Vec::with_capacity(36);
                    let mut saved_qkv = Vec::with_capacity(36);
                    let mut saved_dec = Vec::with_capacity(36);
                    let mut saved_beta = Vec::with_capacity(36);
                    for _ in 0..36 {
                        gdn_conv.push(dev_alloc(3 * GDN_CONV_CH_RANK * 2)?);
                        gdn_rec.push(dev_alloc(GDN_NVH_RANK * 128 * 128 * 4)? as *mut f32);
                        saved_qkv.push(dev_alloc(mtp_vm_alloc * GDN_CONV_CH_RANK * 2)?);
                        saved_dec.push(dev_alloc(mtp_vm_alloc * GDN_NVH_RANK * 4)? as *mut f32);
                        saved_beta.push(dev_alloc(mtp_vm_alloc * GDN_NVH_RANK * 4)? as *mut f32);
                    }
                    Some(SrvMtpWeights {
                        norm_emb: upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_embedding.weight")?, st)?,
                        norm_hid: upload_u16(&read_f16_u16_vec(&map, "mtp.pre_fc_norm_hidden.weight")?, st)?,
                        fc_emb: upload_u16(&read_f16_u16_vec(&map, "mtp.fc_embedding.weight")?, st)?,
                        fc_hid: upload_u16(&read_f16_u16_vec(&map, "mtp.fc_hidden.weight")?, st)?,
                        attn_hc: load_hc_w8(&map, "mtp.layers.0.attn_hyper_connection", true, st)?,
                        mlp_hc: load_hc_w8(&map, "mtp.layers.0.mlp_hyper_connection", true, st)?,
                        final_hc: load_hc_w8(&map, "mtp.hyper_connection_mixer", false, st)?,
                        gqa: mtp_gqa,
                        router: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.gate.weight")?, st)?,
                        sh_g: upload_u16(&slice_rows_u16(&mshg, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_u: upload_u16(&slice_rows_u16(&mshu, H, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_d: upload_u16(&slice_cols_u16(&mshd, H, SHARED_INTER, r * SHARED_INTER_RANK, SHARED_INTER_RANK), st)?,
                        sh_gs: upload_u16(&read_f16_u16_vec(&map, "mtp.layers.0.mlp.shared_expert_gate.weight")?, st)?,
                        gu: upload_u16(&read_f16_u16_slice(&map, "mtp.layers.0.mlp.experts.gate_up_proj", e_start * (2 * MOE_INTER * H), EXPERTS_PER_RANK * (2 * MOE_INTER * H))?, st)?,
                        dn: upload_u16(&read_f16_u16_slice(&map, "mtp.layers.0.mlp.experts.down_proj", e_start * (H * MOE_INTER), EXPERTS_PER_RANK * (H * MOE_INTER))?, st)?,
                        d_e: dev_alloc(H * 2)?, d_en: dev_alloc(H * 2)?, d_ef: dev_alloc(H * 2)?,
                        d_hn: dev_alloc(HC_H * 2)?, d_hf: dev_alloc(HC_H * 2)?,
                        d_k, d_v, max_kv,
                        d_verify_hyper: dev_alloc(mtp_vm_alloc * HC_H * 2)?,
                        d_ple_conv: dev_alloc(9 * HC_H * 2)?,
                        gdn_conv, gdn_rec, saved_qkv, saved_dec, saved_beta,
                    })
                } else {
                    None
                };
                let d_last_hyper_slots = dev_alloc(max_slots * HC_H * 2)?;
                let mut mtp_kv_owner: Option<usize> = None;
                let mut mtp_kv_pos: usize = 0;
                let mut mtp_verify_graphs: std::collections::HashMap<(usize, i32, bool), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut mtp_verify_warmed: std::collections::HashSet<(usize, i32, bool)> = std::collections::HashSet::new();
                let mut mtp_draft_graphs: std::collections::HashMap<(bool, i32), Option<*mut c_void>> = std::collections::HashMap::new();
                let mut mtp_draft_warmed: std::collections::HashSet<(bool, i32)> = std::collections::HashSet::new();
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
                let d_ple_emb = dev_alloc(chunk_cap * H * 2)?;
                let d_ple_k = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_kn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_qn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_v = dev_alloc(chunk_cap * H * 2)?;
                let d_ple_gv = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_gn = dev_alloc(chunk_cap * HC_H * 2)?;
                let d_ple_conv_st = dev_alloc(max_slots * 9 * HC_H * 2)?;
                let d_qkv = dev_alloc(chunk_cap * GDN_CONV_CH_RANK * 2)?;
                let d_qkv_out = dev_alloc(chunk_cap * GDN_CONV_CH_RANK * 2)?;
                let d_z = dev_alloc(chunk_cap * GDN_Z_RANK * 2)?;
                let d_gdn_out = dev_alloc(chunk_cap * GDN_Z_RANK * 2)?;
                let d_dec = dev_alloc(chunk_cap * GDN_NVH_RANK * 4)? as *mut f32;
                let d_beta = dev_alloc(chunk_cap * GDN_NVH_RANK * 4)? as *mut f32;
                let d_gqa_qproj = dev_alloc(chunk_cap * GQA_NQH_RANK * GQA_HD * 2 * 2)?;
                let d_gqa_kproj = dev_alloc(chunk_cap * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_vproj = dev_alloc(chunk_cap * GQA_NKVH_RANK * GQA_HD * 2)?;
                let d_gqa_q = dev_alloc(chunk_cap * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_gate = dev_alloc(chunk_cap * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_gqa_out = dev_alloc(chunk_cap * GQA_NQH_RANK * GQA_HD * 2)?;
                let d_router = dev_alloc(chunk_cap * NUM_EXPERTS * 2)?;
                let d_topk_ids = dev_alloc(chunk_cap * TOP_K * 4)? as *mut i32;
                let d_topk_w = dev_alloc(chunk_cap * TOP_K * 4)? as *mut f32;
                let d_moe_mid = dev_alloc(max_slots.max(512) * TOP_K * MOE_INTER * 2)?;
                let d_sh_g = dev_alloc(chunk_cap * SHARED_INTER_RANK * 2)?;
                let d_sh_u = dev_alloc(chunk_cap * SHARED_INTER_RANK * 2)?;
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
                const BMTP_MAX_M: usize = 128;
                let use_batch_dflash2: bool = srv_use_dflash2 && std::env::var("LUCY_BATCH_DFLASH2").map(|v| v != "0").unwrap_or(true);
                let bdf_k_override: Option<usize> = std::env::var("LUCY_BDF_K").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v >= 1 && v <= df_k_model);
                let logit_cap = max_slots.max(BMTP_MAX_M);
                let d_logits = dev_alloc(logit_cap * vocab_rank * 2)?;
                let d_arg_id = dev_alloc(logit_cap * 4)? as *mut i32;
                let d_arg_val = dev_alloc(logit_cap * 4)? as *mut f32;
                let d_topk_id = dev_alloc(logit_cap * 16 * 4)? as *mut i32;
                let d_topk_val = dev_alloc(logit_cap * 16 * 4)? as *mut f32;
                struct BmtpState {
                    d_verify_hyper: *mut c_void,
                    d_slot_c: *mut i32,
                    d_keep_k: *mut i32,
                    saved_qkv_in: Vec<*mut c_void>,
                    saved_qkv_out: Vec<*mut c_void>,
                    saved_dec: Vec<*mut f32>,
                    saved_beta: Vec<*mut f32>,
                    d_saved_qkv_in_ptrs: *mut *const c_void,
                    d_saved_qkv_out_ptrs: *mut *const c_void,
                    d_saved_dec_ptrs: *mut *const f32,
                    d_saved_beta_ptrs: *mut *const f32,
                }
                let bmtp_state: Option<BmtpState> = if use_batch_dflash2 && max_slots > 1 {
                    let mut saved_qkv_in = Vec::with_capacity(36);
                    let mut saved_qkv_out = Vec::with_capacity(36);
                    let mut saved_dec = Vec::with_capacity(36);
                    let mut saved_beta = Vec::with_capacity(36);
                    for _ in 0..36 {
                        saved_qkv_in.push(dev_alloc(BMTP_MAX_M * GDN_CONV_CH_RANK * 2)?);
                        saved_qkv_out.push(dev_alloc(BMTP_MAX_M * GDN_CONV_CH_RANK * 2)?);
                        saved_dec.push(dev_alloc(BMTP_MAX_M * GDN_NVH_RANK * 4)? as *mut f32);
                        saved_beta.push(dev_alloc(BMTP_MAX_M * GDN_NVH_RANK * 4)? as *mut f32);
                    }
                    let d_saved_qkv_in_ptrs = dev_alloc(36 * 8)? as *mut *const c_void;
                    let d_saved_qkv_out_ptrs = dev_alloc(36 * 8)? as *mut *const c_void;
                    let d_saved_dec_ptrs = dev_alloc(36 * 8)? as *mut *const f32;
                    let d_saved_beta_ptrs = dev_alloc(36 * 8)? as *mut *const f32;
                    let h_qin: Vec<*const c_void> = saved_qkv_in.iter().map(|&p| p as *const c_void).collect();
                    let h_qout: Vec<*const c_void> = saved_qkv_out.iter().map(|&p| p as *const c_void).collect();
                    let h_dec: Vec<*const f32> = saved_dec.iter().map(|&p| p as *const f32).collect();
                    let h_beta: Vec<*const f32> = saved_beta.iter().map(|&p| p as *const f32).collect();
                    unsafe {
                        v100_sm70_memcpy_h2d(d_saved_qkv_in_ptrs as *mut c_void, h_qin.as_ptr() as *const c_void, 36 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_qkv_out_ptrs as *mut c_void, h_qout.as_ptr() as *const c_void, 36 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_dec_ptrs as *mut c_void, h_dec.as_ptr() as *const c_void, 36 * 8, st);
                        v100_sm70_memcpy_h2d(d_saved_beta_ptrs as *mut c_void, h_beta.as_ptr() as *const c_void, 36 * 8, st);
                    }
                    Some(BmtpState {
                        d_verify_hyper: dev_alloc(BMTP_MAX_M * HC_H * 2)?,
                        d_slot_c: dev_alloc(logit_cap * 4)? as *mut i32,
                        d_keep_k: dev_alloc(logit_cap * 4)? as *mut i32,
                        saved_qkv_in, saved_qkv_out, saved_dec, saved_beta,
                        d_saved_qkv_in_ptrs, d_saved_qkv_out_ptrs, d_saved_dec_ptrs, d_saved_beta_ptrs,
                    })
                } else { None };
                let mut bmtp_verify_graphs: HashMap<(usize, usize, i32, bool), Option<*mut c_void>> = HashMap::new();
                let mut bmtp_verify_warmed: HashMap<(usize, usize, i32, bool), usize> = HashMap::new();
                let d_ar_seq = dev_alloc(4)? as *mut u32;
                const GQA_SPLITK_MAX_M: usize = 128;
                const GQA_SPLITK_SPLITS: usize = 8;
                let d_gqa_part_o = dev_alloc(GQA_SPLITK_MAX_M * GQA_NQH_RANK * GQA_SPLITK_SPLITS * GQA_HD * 4)?;
                let d_gqa_part_m = dev_alloc(GQA_SPLITK_MAX_M * GQA_NQH_RANK * GQA_SPLITK_SPLITS * 4)?;
                let d_gqa_part_l = dev_alloc(GQA_SPLITK_MAX_M * GQA_NQH_RANK * GQA_SPLITK_SPLITS * 4)?;
                let use_legacy_moe = std::env::var("LUCY_MOE_LEGACY").map(|v| v == "1").unwrap_or(false);
                let force_dp4a_m1 = std::env::var("LUCY_MOE_DP4A_M1").map(|v| v == "1").unwrap_or(false);
                let use_gqa_splitk = std::env::var("LUCY_GQA_SPLITK").map(|v| v != "0").unwrap_or(true);
                let use_serve_graph = std::env::var("LUCY_SERVE_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
                let mtp_k: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).min(7);
                let mtp_relax: f32 = std::env::var("LUCY_SERVE_MTP_RELAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0f32).max(0.0f32);
                let mtp_use_relax = mtp_relax > 0.0;
                let mtp_relax_cfg = if mtp_use_relax {
                    RelaxConfig { max_logit_margin: mtp_relax, min_prob_ratio: (-mtp_relax).exp(), top_k: 8, strict_greedy: false }
                } else {
                    RelaxConfig::strict()
                };
                let mtp_k_max: usize = mtp_k;
                let use_adaptive_k: bool = std::env::var("LUCY_SERVE_ADAPTIVE_K").map(|v| v != "0").unwrap_or(true);
                let mut adaptive_k = crate::speculative::AdaptiveSpecController::new(2, mtp_k_max.max(2), mtp_k_max.max(2));
                let mtp_vm: usize = 1 + mtp_k;
                let mtp_vmi: i32 = mtp_vm as i32;
                let sync_all_ok = |ok: bool| -> bool {
                    graph_cap_flags[r].store(if ok { 1 } else { 0 }, Ordering::Release);
                    bar.wait();
                    let all = (0..4).all(|k| graph_cap_flags[k].load(Ordering::Acquire) != 0);
                    bar.wait();
                    all
                };
                let mut decode_graph_warmed: HashMap<(usize, i32, bool), usize> = HashMap::new();
                let mut decode_graphs: HashMap<(usize, i32, bool), Option<*mut c_void>> = HashMap::new();
                let mut bdf_ema_ms: [[f32; 16]; 33] = [[0.0f32; 16]; 33];
                let mut bdf_ema_n: [[u32; 16]; 33] = [[0u32; 16]; 33];
                let mut bdf_base_tries: [u8; 33] = [0u8; 33];
                let bdf_trace: bool = std::env::var("LUCY_BDF_TRACE").ok().as_deref() == Some("1");
                let d_slot_ids = dev_alloc(logit_cap * 4)? as *mut i32;
                let d_pos_arr = dev_alloc(logit_cap * 4)? as *mut i32;

                let mut gdn_conv_st = Vec::with_capacity(36);
                let mut gdn_rec_st = Vec::with_capacity(36);
                let mut gqa_k_cache = Vec::with_capacity(12);
                let mut gqa_v_cache = Vec::with_capacity(12);
                let mut gqa_k_scale = Vec::with_capacity(12);
                let mut gqa_v_scale = Vec::with_capacity(12);
                let d_page_table = dev_alloc(max_slots * max_pages_per_slot * 4)? as *mut i32;
                let mut local_page_table = vec![-1i32; max_slots * max_pages_per_slot];
                for l in 0..NUM_LAYERS {
                    if l % 4 == 3 {
                        let kc = dev_alloc(num_kv_pages * KV_PAGE_SIZE * GQA_NKVH_RANK * GQA_HD)?;
                        let vc = dev_alloc(num_kv_pages * KV_PAGE_SIZE * GQA_NKVH_RANK * GQA_HD)?;
                        let ks = dev_alloc(num_kv_pages * KV_PAGE_SIZE * GQA_NKVH_RANK * 2)?;
                        let vs = dev_alloc(num_kv_pages * KV_PAGE_SIZE * GQA_NKVH_RANK * 2)?;
                        gqa_k_cache.push(kc);
                        gqa_v_cache.push(vc);
                        gqa_k_scale.push(ks);
                        gqa_v_scale.push(vs);
                    } else {
                        let cs = dev_alloc(max_slots * 3 * GDN_CONV_CH_RANK * 2)?;
                        let rs = dev_alloc(max_slots * GDN_NVH_RANK * 128 * 128 * 4)?;
                        gdn_conv_st.push(cs);
                        gdn_rec_st.push(rs as *mut f32);
                    }
                }
                unsafe { v100_sm70_stream_sync(st); }
                bar.wait();

                if r == 0 {
                    println!(
                        "[Lucy v1.1 Serve GPU {:?}] 48층 로드 완료 ({:.2}s) | max_slots={} max_seq={} | kv=paged_q8 ({:.1}GiB, {} pages, {} tok) | ram_prefix_gb={} min_prefix_tok={} stride={} | http://{} (model={})",
                        devs, t_load.elapsed().as_secs_f64(), max_slots, max_seq,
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
                    if (step & 1) == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void }
                };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    v100_sm70_nvlink_allreduce_p2p128_f16(
                        cur_ar_src(step), d_ar_out,
                        d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                        pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32,
                        step, m * H as i32, r as i32, 4, st,
                    );
                };
                let (d_gdn_conv_ptrs, d_mtp_conv_ptrs, d_gdn_rec_ptrs, d_mtp_rec_ptrs) = if let Some(ref mtp) = srv_mtp {
                    let ng = 36usize;
                    let dc = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let mc = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let dr = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let mr = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let h_dc: Vec<*mut c_void> = gdn_conv_st.iter().copied().collect();
                    let h_mc: Vec<*mut c_void> = mtp.gdn_conv.iter().copied().collect();
                    let h_dr: Vec<*mut c_void> = gdn_rec_st.iter().map(|&x| x as *mut c_void).collect();
                    let h_mr: Vec<*mut c_void> = mtp.gdn_rec.iter().map(|&x| x as *mut c_void).collect();
                    unsafe {
                        v100_sm70_memcpy_h2d(dc as *mut c_void, h_dc.as_ptr() as *const c_void, ng * 8, st);
                        v100_sm70_memcpy_h2d(mc as *mut c_void, h_mc.as_ptr() as *const c_void, ng * 8, st);
                        v100_sm70_memcpy_h2d(dr as *mut c_void, h_dr.as_ptr() as *const c_void, ng * 8, st);
                        v100_sm70_memcpy_h2d(mr as *mut c_void, h_mr.as_ptr() as *const c_void, ng * 8, st);
                    }
                    (dc, mc, dr, mr)
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };
                let run_hc_mix = |hc: &SrvW8Hc, m: i32, need_inj: bool| unsafe {
                    v100_sm70_qwen4_hc_group_rmsnorm_vec_f16(d_hyper, hc.hc_norm, d_hnorm, m, HC as i32, H as i32, RMS_EPS, st);
                    if m <= 8 {
                        let (ii, isc) = if need_inj { if let Some(inj) = hc.inject { (inj.i8p as *const c_void, inj.sc as *const c_void) } else { (std::ptr::null(), std::ptr::null()) } } else { (std::ptr::null(), std::ptr::null()) };
                        v100_sm70_w8a16_hc_down_silu_inj_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, ii, isc, d_hc_inj, m, HC_LR as i32, HC as i32, HC_H as i32, st);
                        v100_sm70_w8a16_hc_up_mix_multim_f16(d_hnorm, d_hc_lr, hc.up.i8p, hc.up.sc, d_mixed, m, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(d_hnorm, hc.down.i8p, hc.down.sc, d_hc_lr, m, HC_LR as i32, HC_H as i32, st);
                        v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), m * (HC_LR as i32), st);
                        v100_sm70_w8a16_linear_f16(d_hc_lr, hc.up.i8p, hc.up.sc, d_hc_ml, m, HC_H as i32, HC_LR as i32, st);
                        v100_sm70_qwen4_hc_mix_f16(d_hnorm, d_hc_ml, d_mixed, m, HC as i32, H as i32, st);
                        if need_inj {
                            if let Some(inj) = hc.inject {
                                v100_sm70_w8a16_linear_f16(d_hnorm, inj.i8p, inj.sc, d_hc_inj, m, HC as i32, HC_H as i32, st);
                            }
                        }
                    }
                };
                let run_moe = |moe: &SrvW8Moe, m: usize, out_buf: *mut c_void| unsafe {
                    let mi = m as i32;
                    v100_sm70_w8a16_linear_f16(d_mixed, moe.router.i8p, moe.router.sc, d_router, mi, NUM_EXPERTS as i32, H as i32, st);
                    v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, mi, NUM_EXPERTS as i32, st);
                    if moe.gate_qz.is_null() && moe.gate_sc.is_null() {
                        let mut off = 0usize;
                        while off < m {
                            let sub = (m - off).min(512);
                            v100_sm70_fitq_t5_moe_ep4_f16(
                                (d_mixed as *const u8).add(off * H * 2) as *const c_void,
                                moe.gate_qw as *const u8, moe.up_qw as *const u8, moe.down_qw as *const u8,
                                d_topk_ids.add(off * TOP_K),
                                d_topk_w.add(off * TOP_K),
                                (out_buf as *mut u8).add(off * H * 2) as *mut c_void,
                                sub as i32, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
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
                                sub as i32, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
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
                                sub as i32, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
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
                            mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else if m <= 512 {
                        v100_sm70_qwen4_moe_ep4_decode_f16(
                            d_mixed,
                            moe.gate_qw, moe.gate_qz, moe.gate_sc,
                            moe.up_qw, moe.up_qz, moe.up_sc,
                            moe.down_qw, moe.down_qz, moe.down_sc,
                            d_topk_ids, d_topk_w, d_moe_mid, out_buf,
                            mi, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st,
                        );
                    } else {
                        let mut h_ids = vec![0i32; m * TOP_K];
                        let mut h_w = vec![0f32; m * TOP_K];
                        v100_sm70_memcpy_d2h(h_ids.as_mut_ptr() as *mut c_void, d_topk_ids as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_memcpy_d2h(h_w.as_mut_ptr() as *mut c_void, d_topk_w as *const c_void, m * TOP_K * 4, st);
                        v100_sm70_stream_sync(st);
                        let mut buckets: Vec<(Vec<i32>, Vec<f32>)> = (0..EXPERTS_PER_RANK).map(|_| (Vec::new(), Vec::new())).collect();
                        for tok_i in 0..m {
                            for tk in 0..TOP_K {
                                let eid = h_ids[tok_i * TOP_K + tk] as usize;
                                if eid >= e_start && eid < e_start + EXPERTS_PER_RANK {
                                    let le = eid - e_start;
                                    buckets[le].0.push(tok_i as i32);
                                    buckets[le].1.push(h_w[tok_i * TOP_K + tk]);
                                }
                            }
                        }
                        let mut flat_idx = Vec::with_capacity(m * TOP_K / 3);
                        let mut flat_w = Vec::with_capacity(m * TOP_K / 3);
                        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(EXPERTS_PER_RANK);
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
                    if m <= 8 {
                        v100_sm70_w8a16_shared_gate_up_swiglu_multim_f16(d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc, moe.sh_up.i8p, moe.sh_up.sc, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_gate.i8p, moe.sh_gate.sc, d_sh_g, mi, SHARED_INTER_RANK as i32, H as i32, st);
                        v100_sm70_w8a16_linear_f16(d_mixed, moe.sh_up.i8p, moe.sh_up.sc, d_sh_u, mi, SHARED_INTER_RANK as i32, H as i32, st);
                        v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, mi * SHARED_INTER_RANK as i32, st);
                    }
                    v100_sm70_f16_linear_f16(d_mixed, moe.sh_gate_scalar, d_sh_gs, mi, 1, H as i32, st);
                    if m <= 64 {
                        v100_sm70_w8a16_sh_down_gate_add_f16(d_sh_g, moe.sh_down.i8p, moe.sh_down.sc, d_sh_gs, out_buf, mi, H as i32, SHARED_INTER_RANK as i32, st);
                    } else {
                        v100_sm70_w8a16_linear_f16(d_sh_g, moe.sh_down.i8p, moe.sh_down.sc, d_sh_o, mi, H as i32, SHARED_INTER_RANK as i32, st);
                        v100_sm70_qwen4_shared_gate_add_f16(out_buf, d_sh_o, d_sh_gs, mi, H as i32, st);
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
                    sampling: SamplingParams,
                    rng_state: u64,
                    has_last_hyper: bool,
                    suffix_hist: Vec<i64>,
                    bmtp_acc_num: f32,
                    bmtp_acc_den: f32,
                    spec_stats: SpecStats,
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
                        let cs_slot = (gdn_conv_st[gi] as *mut u8).add(slot * GDN_CONV_BYTES_PER_LAYER) as *mut c_void;
                        let rs_slot = (gdn_rec_st[gi] as *mut u8).add(slot * GDN_REC_BYTES_PER_LAYER) as *mut c_void;
                        v100_sm70_memcpy_h2d(
                            cs_slot,
                            snap.gdn_conv_st[gi * GDN_CONV_BYTES_PER_LAYER..].as_ptr() as *const c_void,
                            GDN_CONV_BYTES_PER_LAYER,
                            st,
                        );
                        v100_sm70_memcpy_h2d(
                            rs_slot,
                            snap.gdn_rec_st[gi * GDN_REC_BYTES_PER_LAYER..].as_ptr() as *const c_void,
                            GDN_REC_BYTES_PER_LAYER,
                            st,
                        );
                    }
                    let plen = snap.prefix_len;
                    if plen > 0 {
                        let kv_layer = plen * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                        let sc_layer = plen * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                        let kv_al = (kv_layer + 255) & !255;
                        let sc_al = (sc_layer + 255) & !255;
                        let buf = if (GQA_KV_BYTES_PER_TOKEN_PER_LAYER & 15) == 0 && (GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER & 1) == 0 {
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
                                    plen as i32, GQA_KV_BYTES_PER_TOKEN_PER_LAYER as i32, GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER as i32, st,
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
                                    let kv_bytes = tok_cnt * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                    let sc_bytes = tok_cnt * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                                    let gpu_kv_off = phys * KV_PAGE_SIZE * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                    let gpu_sc_off = phys * KV_PAGE_SIZE * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                                    let host_kv_off = qi * kv_layer + tok_start * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                    let host_sc_off = qi * sc_layer + tok_start * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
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
                    let mut snap = RankSnapshot::allocate(prefix_len);
                    unsafe {
                        let ple_slot = (d_ple_conv_st as *const u8).add(slot * PLE_CONV_BYTES_PER_RANK) as *const c_void;
                        v100_sm70_memcpy_d2h(snap.ple_conv_st.as_mut_ptr() as *mut c_void, ple_slot, PLE_CONV_BYTES_PER_RANK, st);
                        for gi in 0..GDN_NUM_LAYERS {
                            let cs_slot = (gdn_conv_st[gi] as *const u8).add(slot * GDN_CONV_BYTES_PER_LAYER) as *const c_void;
                            let rs_slot = (gdn_rec_st[gi] as *const u8).add(slot * GDN_REC_BYTES_PER_LAYER) as *const c_void;
                            v100_sm70_memcpy_d2h(
                                snap.gdn_conv_st[gi * GDN_CONV_BYTES_PER_LAYER..].as_mut_ptr() as *mut c_void,
                                cs_slot,
                                GDN_CONV_BYTES_PER_LAYER,
                                st,
                            );
                            v100_sm70_memcpy_d2h(
                                snap.gdn_rec_st[gi * GDN_REC_BYTES_PER_LAYER..].as_mut_ptr() as *mut c_void,
                                rs_slot,
                                GDN_REC_BYTES_PER_LAYER,
                                st,
                            );
                        }
                        if prefix_len > 0 {
                            let kv_layer = prefix_len * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                            let sc_layer = prefix_len * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                            let kv_al = (kv_layer + 255) & !255;
                            let sc_al = (sc_layer + 255) & !255;
                            let buf = if (GQA_KV_BYTES_PER_TOKEN_PER_LAYER & 15) == 0 && (GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER & 1) == 0 {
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
                                        prefix_len as i32, GQA_KV_BYTES_PER_TOKEN_PER_LAYER as i32, GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER as i32, st,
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
                                        let kv_bytes = tok_cnt * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                        let sc_bytes = tok_cnt * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                                        let gpu_kv_off = phys * KV_PAGE_SIZE * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                        let gpu_sc_off = phys * KV_PAGE_SIZE * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                                        let host_kv_off = qi * kv_layer + tok_start * GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
                                        let host_sc_off = qi * sc_layer + tok_start * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
                                        v100_sm70_memcpy_d2h(snap.gqa_k_cache[host_kv_off..].as_mut_ptr() as *mut c_void, (gqa_k_cache[qi] as *const u8).add(gpu_kv_off) as *const c_void, kv_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_v_cache[host_kv_off..].as_mut_ptr() as *mut c_void, (gqa_v_cache[qi] as *const u8).add(gpu_kv_off) as *const c_void, kv_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_k_scale[host_sc_off..].as_mut_ptr() as *mut c_void, (gqa_k_scale[qi] as *const u8).add(gpu_sc_off) as *const c_void, sc_bytes, st);
                                        v100_sm70_memcpy_d2h(snap.gqa_v_scale[host_sc_off..].as_mut_ptr() as *mut c_void, (gqa_v_scale[qi] as *const u8).add(gpu_sc_off) as *const c_void, sc_bytes, st);
                                    }
                                }
                            }
                        }
                    }
                    snap
                };
                let mut active_slots: Vec<Option<ActiveSlot>> = (0..max_slots).map(|_| None).collect();
                let mut pending_prefill: Option<PendingPrefill> = None;
                let mut prefix_index = HostPrefixIndex::new(prefix_cfg, Arc::clone(&prefix_metrics));
                let mut rank_snapshots: HashMap<u64, RankSnapshot> = HashMap::new();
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
                    for k in 0..4 {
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
                                        let lookup_slice = if req.sampling.is_greedy() || req.prompt_ids.len() <= 1 {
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
                                cmd = StepCmd::PrefillChunk {
                                    slot: pf.slot,
                                    start_pos,
                                    is_first: start_pos == 0,
                                    is_last: end == total_p,
                                    tokens: slice,
                                    ple_flat,
                                    restore_cache_id: restore_id,
                                    save_cache_id,
                                    evict_cache_ids,
                                    use_topk: !pf.req.sampling.is_greedy(),
                                };
                                pf.offset = end;
                            }
                        } else {

                            let mut slots = Vec::new();
                            let mut pos = Vec::new();
                            let mut tokens = Vec::new();
                            let mut ple_flat = Vec::new();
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
                                                let one_ple = ple_host.lookup_sequence(&mut st_s.ple_prev2, &[st_s.cur_tok]).unwrap_or_else(|_| vec![0u16; H]);
                                                ple_flat.extend_from_slice(&one_ple);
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
                                if mtp_k > 0 && slots.len() == 1 {
                                    let si = slots[0] as usize;
                                    let mut single_disp: Option<(usize, i64, Option<Vec<i64>>, SamplingParams)> = None;
                                    if let Some(st_s) = active_slots[si].as_ref() {
                                        let df_ok_s = srv_df_state.is_some() && df_slot_ctx_start[si] <= st_s.pos && df_slot_ctx_end[si] == st_s.pos;
                                        let spec_ok = st_s.sampling.is_greedy() || df_ok_s;
                                        if st_s.has_last_hyper && spec_ok && st_s.pos + mtp_vm < max_seq && rem_budget(st_s.in_thinking, st_s.answer_tokens, st_s.generated.len(), st_s.max_new, st_s.think_budget.as_ref()) >= mtp_vm {
                                            let mut pt = shared_page_table.lock().unwrap();
                                            if let Ok(added) = kv_pool.ensure_pages(si, st_s.pos + mtp_vm, &mut pt) {
                                                if added {
                                                    kv_metrics.pages_used.store(kv_pool.used_pages(), Ordering::Relaxed);
                                                    mark_pt_dirty();
                                                }
                                                let mut suf_drafts: Option<Vec<i64>> = None;
                                                if st_s.sampling.is_greedy() && srv_use_suffix && st_s.suffix_hist.len() >= 6 {
                                                    let sh = &st_s.suffix_hist;
                                                    let hlen = sh.len();
                                                    let max_n = 8usize.min(hlen - 2);
                                                    'suf_srv: for n in (3..=max_n).rev() {
                                                        let pat = &sh[hlen - n..hlen];
                                                        for spos in (0..hlen - n - 1).rev() {
                                                            if &sh[spos..spos + n] == pat {
                                                                let avail = (hlen - 1) - (spos + n);
                                                                if avail >= 2 {
                                                                    let want = if srv_hybrid_df && avail >= srv_hybrid_k_mtp + 1 { mtp_k } else if srv_hybrid_df { srv_hybrid_k_mtp } else { mtp_k };
                                                                    let take = avail.min(want);
                                                                    let mut sv = Vec::with_capacity(want);
                                                                    sv.extend_from_slice(&sh[spos + n..spos + n + take]);
                                                                    while sv.len() < want { sv.push(EOS_ID); }
                                                                    suf_drafts = Some(sv);
                                                                    break 'suf_srv;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                single_disp = Some((st_s.pos, st_s.cur_tok, suf_drafts, st_s.sampling));
                                            }
                                        }
                                    }
                                    if let Some((s_pos, s_tok, suf_drafts, sampling_c)) = single_disp {
                                        let draft_seed = if sampling_c.is_greedy() { 0 } else {
                                            splitmix64(&mut active_slots[si].as_mut().unwrap().rng_state)
                                        };
                                        cmd = StepCmd::DecodeMtp { slot: si, pos: s_pos, cur_tok: s_tok, ple_prev2: ple_prev2_before[0], suf_drafts, sampling: sampling_c, draft_seed };
                                        dispatched_mtp = true;
                                    }
                                } else if use_batch_dflash2 && bmtp_state.is_some() && slots.len() >= 2 && slots.len() <= max_slots.min(32) {
                                    let c_now = slots.len();
                                    let max_k_by_m = (BMTP_MAX_M / c_now).saturating_sub(1).min(df_k_model);
                                    let auto_k = {
                                        let (mut sn, mut sd) = (0.0f32, 0.0f32);
                                        for &si_i in &slots {
                                            if let Some(st_s) = active_slots[si_i as usize].as_ref() {
                                                sn += st_s.bmtp_acc_num;
                                                sd += st_s.bmtp_acc_den;
                                            }
                                        }
                                        if c_now <= 32 && bdf_ema_n[c_now][0] < 2 && bdf_base_tries[c_now] < 8 {
                                            bdf_base_tries[c_now] = bdf_base_tries[c_now].saturating_add(1);
                                            0usize
                                        } else if sd < 0.5 {
                                            2usize.min(max_k_by_m)
                                        } else {
                                            let p_hat = (sn / sd).clamp(0.0, 0.99);
                                            let cands: &[usize] = if c_now <= 4 {
                                                &[2, 3, 5, 7, 11]
                                            } else if c_now <= 8 {
                                                &[2, 3, 5, 7]
                                            } else if c_now <= 16 {
                                                &[2, 3, 5, 7]
                                            } else {
                                                &[2, 3]
                                            };
                                            let mut best_k = 0usize;
                                            let mut best_score = 1.08f32;
                                            let mut best_cost = 1.0f32;
                                            let mut prev_k = 0usize;
                                            for &raw_k in cands {
                                                let k = raw_k.min(max_k_by_m);
                                                if k == 0 || k == prev_k { continue; }
                                                prev_k = k;
                                                let p_eff = p_hat;
                                                let mut emit_k = 1.0f32;
                                                let mut pw = p_eff;
                                                for _ in 0..k {
                                                    emit_k += pw;
                                                    pw *= p_eff;
                                                }
                                                let cost_k = if c_now <= 32 && k < 16 && bdf_ema_n[c_now][0] >= 2 && bdf_ema_n[c_now][k] >= 2 && bdf_ema_ms[c_now][0] > 0.5 {
                                                    (bdf_ema_ms[c_now][k] / bdf_ema_ms[c_now][0]).clamp(1.20, 6.5)
                                                } else if c_now <= 4 {
                                                    match k { 1 => 1.85, 2 => 2.15, 3 => 2.40, 4 => 2.65, 5 => 2.90, 6 => 3.10, 7 => 3.30, 8..=11 => 4.30, _ => 5.20 }
                                                } else if c_now <= 8 {
                                                    match k { 1 => 1.90, 2 => 2.25, 3 => 2.55, 4 => 2.85, 5 => 3.15, 6 => 3.40, 7 => 3.65, _ => 4.80 }
                                                } else if c_now <= 16 {
                                                    match k { 1 => 1.85, 2 => 2.20, 3 => 2.55, 4 => 2.85, 5 => 3.15, 6 => 3.40, _ => 3.65 }
                                                } else {
                                                    match k { 1 => 1.70, 2 => 2.05, 3 => 2.40, 4 => 2.75, 5 => 3.05, _ => 3.50 }
                                                };
                                                let sc = emit_k / cost_k;
                                                if sc > best_score {
                                                    best_score = sc;
                                                    best_k = k;
                                                    best_cost = cost_k;
                                                }
                                            }
                                            let chosen = if best_k > 0 {
                                                best_k
                                            } else if (decode_round & 63) == 0 {
                                                2usize.min(max_k_by_m)
                                            } else {
                                                0
                                            };
                                            if bdf_trace && (decode_round & 31) == 0 {
                                                let e0 = if c_now <= 32 { bdf_ema_ms[c_now][0] } else { 0.0 };
                                                let ek = if c_now <= 32 && chosen < 16 { bdf_ema_ms[c_now][chosen] } else { 0.0 };
                                                eprintln!("[BDF_TRACE] c={} k={} p={:.3} sc={:.3} cost={:.2} ema0={:.2}ms(n={}) emak={:.2}ms(n={})", c_now, chosen, p_hat, best_score, best_cost, e0, if c_now <= 32 { bdf_ema_n[c_now][0] } else { 0 }, ek, if c_now <= 32 && chosen < 16 { bdf_ema_n[c_now][chosen] } else { 0 });
                                            }
                                            chosen
                                        }
                                    };
                                    let want_k = bdf_k_override.unwrap_or(auto_k).min(max_k_by_m);
                                    if want_k >= 1 {
                                        let mut eff_k = want_k;
                                        let mut all_ok = true;
                                        let mut samplings: Vec<SamplingParams> = Vec::with_capacity(slots.len());
                                        for &si_i in &slots {
                                            let si = si_i as usize;
                                            if let Some(st_s) = active_slots[si].as_ref() {
                                                if !st_s.has_last_hyper {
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
                                    let use_topk = slots.iter().any(|&si| active_slots[si as usize].as_ref().map(|a| !a.sampling.is_greedy()).unwrap_or(false));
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
                            df_slot_ctx_start[slot] = usize::MAX;
                            df_slot_ctx_end[slot] = 0;
                            if r == 0 { srv_df_active = false; srv_df_cooldown = 0; }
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
                                        sampling: pf.req.sampling,
                                        rng_state,
                                        has_last_hyper: false,
                                        suffix_hist: { let mut sh = pf.req.prompt_ids.clone(); sh.push(nt as i64); sh },
                                        bmtp_acc_num: 0.0,
                                        bmtp_acc_den: 0.0,
                                        spec_stats: SpecStats::default(),
                                    });
                                    active_count.store(active_slots.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
                                }
                            }
                        }
                        StepCmd::PrefillChunk { slot, start_pos, is_first, is_last, tokens, ple_flat, restore_cache_id, save_cache_id, evict_cache_ids, use_topk } => {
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
                                } else if is_first {
                                    let ple_slot = (d_ple_conv_st as *mut u8).add(slot * 9 * HC_H * 2) as *mut c_void;
                                    v100_sm70_memset_zero(ple_slot, 9 * HC_H * 2, st);
                                    for gi in 0..36 {
                                        let cs_slot = (gdn_conv_st[gi] as *mut u8).add(slot * 3 * GDN_CONV_CH_RANK * 2) as *mut c_void;
                                        let rs_slot = gdn_rec_st[gi].add(slot * GDN_NVH_RANK * 128 * 128) as *mut c_void;
                                        v100_sm70_memset_zero(cs_slot, 3 * GDN_CONV_CH_RANK * 2, st);
                                        v100_sm70_memset_zero(rs_slot, GDN_NVH_RANK * 128 * 128 * 4, st);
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
                                let ar_in = cur_ar_src(ar_step);
                                match &lg.attn {
                                    SrvW8Attn::Gdn(g) => {
                                        unsafe {
                                            let cs_slot = (gdn_conv_st[gi] as *mut u8).add(slot * 3 * GDN_CONV_CH_RANK * 2) as *mut c_void;
                                            let rs_slot = gdn_rec_st[gi].add(slot * GDN_NVH_RANK * 128 * 128);
                                            v100_sm70_w8a16_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, ci, GDN_CONV_CH_RANK as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, g.in_z.i8p, g.in_z.sc, d_z, ci, GDN_Z_RANK as i32, H as i32, st);
                                            v100_sm70_gdn_conv1d_silu_prefill_2d_f16(d_qkv, cs_slot, g.conv1d, d_qkv_out, ci, GDN_CONV_CH_RANK as i32, st);
                                            v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, ci, GDN_NVH_RANK as i32, H as i32, st);
                                            v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, rs_slot, d_gdn_out, ci, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, ci, H as i32, GDN_Z_RANK as i32, st);
                                        }
                                        gi += 1;
                                    }
                                    SrvW8Attn::Gqa(a) => {
                                        unsafe {
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, ci, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, ci, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                            v100_sm70_w8a16_linear_f16(d_mixed, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, ci, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                            v100_sm70_qwen35_gqa_prep_kv_prefill_paged_q8(
                                                d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                d_gqa_q, d_gqa_gate,
                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                d_page_table, slot as i32, max_pages_per_slot as i32,
                                                ci, start_pos as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                            );
                                            v100_sm70_qwen35_gqa_prefill_causal_gated_paged_q8(
                                                d_gqa_q, d_gqa_gate,
                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                d_page_table, slot as i32, max_pages_per_slot as i32,
                                                d_gqa_out, ci, start_pos as i32, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                            );
                                            v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, ci, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                        }
                                        qi += 1;
                                    }
                                }
                                do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st); }
                                run_hc_mix(&lg.mlp_hc, ci, true);
                                let moe_in = cur_ar_src(ar_step);
                                run_moe(&lg.moe, clen, moe_in);
                                do_allreduce(ci, ar_step); ar_step = ar_step.wrapping_add(1);
                                unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, ci, HC as i32, H as i32, st); }
                                if (slot % 4) == r {
                                    if let Some(ref df) = srv_df_state {
                                        if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                            let tidx = ((l - 5) / 10) as i32;
                                            unsafe { v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, ci, H as i32, (5 * H) as i32, tidx * H as i32, st); }
                                        }
                                    }
                                }
                            }
                            if srv_df_state.is_some() {
                                if is_first || restore_cache_id.is_some() || df_slot_ctx_start[slot] == usize::MAX || df_slot_ctx_end[slot] != start_pos {
                                    df_slot_ctx_start[slot] = start_pos;
                                }
                                df_slot_ctx_end[slot] = start_pos + clen;
                                if r == 0 && is_first { srv_df_active = false; srv_df_cooldown = 0; }
                                if (slot % 4) == r {
                                    let df = srv_df_state.as_ref().unwrap();
                                    let lslots: Vec<i32> = vec![(slot / 4) as i32; clen];
                                    let lpos: Vec<i32> = (0..clen).map(|k| (start_pos + k) as i32).collect();
                                    df_append_ctx_ring(df, df.d_tap, &lslots, &lpos);
                                }
                            }
                            let pending_snap = save_cache_id.map(|sid| (sid, capture_slot_to_snapshot(slot, start_pos + clen, &local_page_table)));
                            if is_last {
                                let mut loc_id: i32 = 0;
                                let mut loc_val: f32 = -1e30;
                                unsafe {
                                    let last_h = (d_hyper as *const u8).add((clen - 1) * HC_H * 2) as *const c_void;
                                    v100_sm70_memcpy_d2d((d_last_hyper_slots as *mut u8).add(slot * HC_H * 2) as *mut c_void, last_h, HC_H * 2, st);
                                    v100_sm70_qwen4_hc_group_rmsnorm_f16(last_h, final_hc.hc_norm, d_hnorm, 1, HC as i32, H as i32, RMS_EPS, st);
                                    v100_sm70_w8a16_linear_f16(d_hnorm, final_hc.down.i8p, final_hc.down.sc, d_hc_lr, 1, HC_LR as i32, HC_H as i32, st);
                                    v100_sm70_scale_silu_inplace_f16(d_hc_lr, 1.0 / (HC as f32), HC_LR as i32, st);
                                    v100_sm70_w8a16_hc_up_mix_multim_f16(d_hnorm, d_hc_lr, final_hc.up.i8p, final_hc.up.sc, d_mixed, 1, st);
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
                                for eid in &evict_cache_ids {
                                    rank_snapshots.remove(eid);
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
                                    let nt = if use_topk {
                                        let mut cands = Vec::with_capacity(64);
                                        for kr in 0..4 {
                                            for tk in 0..16 {
                                                let p = topk_slots[0][kr][tk].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                cands.push((id, v));
                                            }
                                        }
                                        sample_from_candidates(&cands, &pf.req.sampling, &mut rng_state)
                                    } else {
                                        let mut bv = -1e30f32; let mut best = 0i32;
                                        for k in 0..4 {
                                            let p = argmax_slots[0][k].load(Ordering::Acquire);
                                            let v = f32::from_bits((p >> 32) as u32);
                                            let id = (p & 0xFFFF_FFFF) as i32;
                                            if v > bv { bv = v; best = id; }
                                        }
                                        best
                                    };
                                    if let Some(sid) = pf.last_save_id {
                                        prefix_index.set_first_tok(sid, nt); if let Some(ref d) = prefix_disk_dir { let _ = prefix_index.save_disk_index(d); }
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
                                            sampling: pf.req.sampling,
                                            rng_state,
                                            has_last_hyper: true,
                                            suffix_hist: { let mut sh = pf.req.prompt_ids.clone(); sh.push(nt as i64); sh },
                                            bmtp_acc_num: 0.0,
                                            bmtp_acc_den: 0.0,
                                            spec_stats: SpecStats::default(),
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
                                for eid in &evict_cache_ids {
                                    rank_snapshots.remove(eid);
                                    if let Some(ref d) = prefix_disk_dir {
                                        RankSnapshot::remove_from_disk(d, *eid, r);
                                    }
                                }
                                bar.wait();
                            }
                        }
                        StepCmd::Decode { slots, pos, tokens, ple_flat, use_topk } => {
                            let step_t0 = if r == 0 { Some(Instant::now()) } else { None };
                            let mut just_captured_any = false;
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
                            let dgw_ok = *decode_graph_warmed.get(&gkey).unwrap_or(&0) >= 2;
                            if use_serve_graph && m <= GQA_SPLITK_MAX_M && dgw_ok {
                                if !decode_graphs.contains_key(&gkey) {
                                    just_captured_any = true;
                                    let ar_buf0 = if bank0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                    let ar_buf1 = if bank1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                    let can_cap = sync_all_ok(decode_graphs.len() < 32 && unsafe { v100_sm70_mem_free_mb() } >= 384);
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
                                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mi, H as i32, st);
                                                        v100_sm70_gdn_conv1d_silu_slots_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, d_slot_ids, mi, GDN_CONV_CH_RANK as i32, st);
                                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mi, GDN_NVH_RANK as i32, H as i32, st);
                                                        v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, d_slot_ids, mi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mi, H as i32, GDN_Z_RANK as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                            GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank0, r as i32, 4, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(&lg.moe, m, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank1, r as i32, 4, st,
                                                );
                                                if let Some(ref df) = srv_df_state {
                                                    if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                                        let tidx = ((l - 5) / 10) as i32;
                                                        v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mi, H as i32, (5 * H) as i32, tidx * H as i32, st);
                                                    }
                                                }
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
                                    let all_ok = sync_all_ok(cap_ok);
                                    if !all_ok && cap_ok && !exec.is_null() { unsafe { v100_sm70_q4_graph_destroy(exec); } }
                                    decode_graphs.insert(gkey, if all_ok { Some(exec) } else { None });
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
                                unsafe {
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
                                            v100_sm70_qwen4_ple_dilated_conv_add_slots_f16(d_ple_gv, d_ple_gn, d_ple_conv_st, ple.conv1d, d_hyper, d_slot_ids, mi, HC_H as i32, st);
                                        }
                                    }
                                    run_hc_mix(&lg.attn_hc, mi, true);
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mi, H as i32, st);
                                                v100_sm70_gdn_conv1d_silu_slots_f16(d_qkv, gdn_conv_st[gi], g.conv1d, d_qkv_out, d_slot_ids, mi, GDN_CONV_CH_RANK as i32, st);
                                                v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mi, GDN_NVH_RANK as i32, H as i32, st);
                                                v100_sm70_gdn_delta_rule_gated_norm_sigmoid_slots_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, gdn_rec_st[gi], d_gdn_out, d_slot_ids, mi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mi, H as i32, GDN_Z_RANK as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                    GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                if use_gqa_splitk && m <= GQA_SPLITK_MAX_M {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mi, true);
                                    let moe_in = cur_ar_src(ar_step);
                                    run_moe(&lg.moe, m, moe_in);
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    if let Some(ref df) = srv_df_state {
                                        if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                            let tidx = ((l - 5) / 10) as i32;
                                            unsafe { v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mi, H as i32, (5 * H) as i32, tidx * H as i32, st); }
                                        }
                                    }
                                }
                                run_hc_mix(&final_hc, mi, false);
                                unsafe {
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                    if use_topk {
                                        v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                    } else {
                                        v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                }
                            }
                            if srv_mtp.is_some() || bmtp_state.is_some() {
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
                            if let Some(ref df) = srv_df_state {
                                let mut loc_rows: Vec<i32> = Vec::new();
                                let mut loc_lslots: Vec<i32> = Vec::new();
                                let mut loc_pos: Vec<i32> = Vec::new();
                                for bi in 0..m {
                                    let s = slots[bi] as usize;
                                    let p_u = pos[bi] as usize;
                                    if df_slot_ctx_start[s] == usize::MAX || df_slot_ctx_end[s] != p_u {
                                        df_slot_ctx_start[s] = p_u;
                                    }
                                    df_slot_ctx_end[s] = p_u + 1;
                                    if (s % 4) == r {
                                        loc_rows.push(bi as i32);
                                        loc_lslots.push((s / 4) as i32);
                                        loc_pos.push(p_u as i32);
                                    }
                                }
                                if !loc_rows.is_empty() {
                                    if loc_rows.len() == m {
                                        df_append_ctx_ring(df, df.d_tap, &loc_lslots, &loc_pos);
                                    } else {
                                        unsafe {
                                            v100_sm70_memcpy_h2d(df.d_tap_idx as *mut c_void, loc_rows.as_ptr() as *const c_void, loc_rows.len() * 4, st);
                                            v100_sm70_bmtp_gather_rows_f16(df.d_tap, df.d_tap_idx, df.d_tap_compact, loc_rows.len() as i32, (5 * H) as i32, st);
                                        }
                                        df_append_ctx_ring(df, df.d_tap_compact, &loc_lslots, &loc_pos);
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
                            if r == 0 {
                                if let Some(t0) = step_t0 {
                                    if ran_graph && !just_captured_any && m >= 2 && m <= 32 {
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
                                        let nt = if use_topk && !st_s.sampling.is_greedy() {
                                            let mut cands = Vec::with_capacity(64);
                                            for kr in 0..4 {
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
                                            for kr in 0..4 {
                                                let p = topk_slots[bi][kr][0].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                if v > bv { bv = v; best = id; }
                                            }
                                            best
                                        } else {
                                            let mut bv = -1e30f32; let mut best = 0i32;
                                            for k in 0..4 {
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
                                            let full_txt = tok.decode(&st_s.generated, false);
                                            let mut hit_stop = false;
                                            let mut out_txt = full_txt;
                                            for stp in &st_s.stop_strs {
                                                if !stp.is_empty() {
                                                    if let Some(idx) = out_txt.find(stp) {
                                                        out_txt.truncate(idx);
                                                        hit_stop = true;
                                                    }
                                                }
                                            }
                                            let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                            if safe_end > st_s.emitted_bytes {
                                                if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() {
                                                    remove_slot = true;
                                                }
                                                st_s.emitted_bytes = safe_end;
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
                        StepCmd::DecodeMtp { slot, pos, cur_tok, ple_prev2, suf_drafts, sampling, draft_seed } => {
                            let mtp = srv_mtp.as_ref().unwrap();
                            if r == 0 {
                                let df_ok = srv_df_state.is_some() && df_slot_ctx_start[slot] <= pos && df_slot_ctx_end[slot] == pos;
                                let (mode, sk): (usize, usize) = if !sampling.is_greedy() && df_ok {
                                    (1usize, mtp_k_max.min(df_k_model))
                                } else if let Some(ref sv) = suf_drafts {
                                    (2usize, sv.len().min(mtp_k_max))
                                } else if df_ok && (!srv_hybrid_df || srv_df_active) {
                                    (1usize, mtp_k_max.min(df_k_model))
                                } else {
                                    let k0 = if srv_hybrid_df { srv_hybrid_k_mtp.min(mtp_k_max) } else if use_adaptive_k && mtp_k_max >= 2 { adaptive_k.current_k.min(mtp_k_max) } else { mtp_k_max };
                                    (0usize, k0)
                                };
                                srv_df_use_flag.store((mode << 8) | sk, Ordering::Release);
                            }
                            bar.wait();
                            let mode_flag = srv_df_use_flag.load(Ordering::Acquire);
                            let step_mode = mode_flag >> 8;
                            let mtp_k: usize = (mode_flag & 0xFF).max(1).min(mtp_k_max);
                            let mtp_vm: usize = 1 + mtp_k;
                            let mtp_vmi: i32 = mtp_vm as i32;
                            if mtp_kv_owner != Some(slot) || mtp_kv_pos + mtp_vm >= mtp.max_kv {
                                mtp_kv_owner = Some(slot);
                                mtp_kv_pos = 0;
                            }
                            let mut run_mtp_step_srv = |tok_id: i64, d_in_h: *const c_void, mpos: usize, do_sample: bool, ar_s: &mut u32| -> i32 {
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
                                        let ar_b0 = if b0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                        let ar_b1 = if b1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                        let mut exec: *mut c_void = std::ptr::null_mut();
                                        let cap_ok = unsafe {
                                            if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(mtp.d_e, mtp.norm_emb, mtp.d_en, 1, 1, H as i32, RMS_EPS, st);
                                                v100_sm70_f16_linear_f16(mtp.d_en, mtp.fc_emb, mtp.d_ef, 1, H as i32, H as i32, st);
                                                v100_sm70_qwen4_hc_group_rmsnorm_f16(d_mtp_in_h, mtp.norm_hid, mtp.d_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                                                v100_sm70_f16_linear_f16(mtp.d_hn, mtp.fc_hid, mtp.d_hf, HC as i32, H as i32, H as i32, st);
                                                v100_sm70_qwen4_mtp_add_embed_f16(mtp.d_hf, mtp.d_ef, d_hyper, H as i32, st);
                                                run_hc_mix(&mtp.attn_hc, 1, true);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_prefill_indirect(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                                    d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, 1, d_mtp_pos,
                                                    GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                v100_sm70_qwen35_gqa_verify_causal_gated_indirect(
                                                    d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, d_gqa_out,
                                                    1, d_mtp_pos, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                    GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                );
                                                v100_sm70_f16_linear_f16(d_gqa_out, mtp.gqa.o_proj, ar_b0, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, 1, b0, r as i32, 4, st,
                                                );
                                                run_hc_mix(&mtp.mlp_hc, 1, true);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.router, d_router, 1, NUM_EXPERTS as i32, H as i32, st);
                                                v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, 1, NUM_EXPERTS as i32, st);
                                        v100_sm70_qwen4_moe_fp16_ep4_f16(d_mixed, mtp.gu, mtp.dn, d_topk_ids, d_topk_w, d_moe_mid, ar_b1, 1, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.sh_g, d_sh_g, 1, SHARED_INTER_RANK as i32, H as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.sh_u, d_sh_u, 1, SHARED_INTER_RANK as i32, H as i32, st);
                                                v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, SHARED_INTER_RANK as i32, st);
                                                v100_sm70_f16_linear_f16(d_sh_g, mtp.sh_d, d_sh_o, 1, H as i32, SHARED_INTER_RANK as i32, st);
                                                v100_sm70_f16_linear_f16(d_mixed, mtp.sh_gs, d_sh_gs, 1, 1, H as i32, st);
                                                v100_sm70_qwen4_shared_gate_add_f16(ar_b1, d_sh_o, d_sh_gs, 1, H as i32, st);
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, 1, b1, r as i32, 4, st,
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
                                        v100_sm70_f16_linear_f16(mtp.d_en, mtp.fc_emb, mtp.d_ef, 1, H as i32, H as i32, st);
                                        v100_sm70_qwen4_hc_group_rmsnorm_f16(d_mtp_in_h, mtp.norm_hid, mtp.d_hn, 1, HC as i32, H as i32, RMS_EPS, st);
                                        v100_sm70_f16_linear_f16(mtp.d_hn, mtp.fc_hid, mtp.d_hf, HC as i32, H as i32, H as i32, st);
                                        v100_sm70_qwen4_mtp_add_embed_f16(mtp.d_hf, mtp.d_ef, d_hyper, H as i32, st);
                                        run_hc_mix(&mtp.attn_hc, 1, true);
                                        let ar_in = cur_ar_src(*ar_s);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.q_proj, d_gqa_qproj, 1, (GQA_NQH_RANK * GQA_HD * 2) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.k_proj, d_gqa_kproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.gqa.v_proj, d_gqa_vproj, 1, (GQA_NKVH_RANK * GQA_HD) as i32, H as i32, st);
                                        v100_sm70_qwen35_gqa_prep_kv_prefill_f16(
                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, mtp.gqa.q_norm, mtp.gqa.k_norm,
                                            d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, 1, mpos_i,
                                            GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32, GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                        );
                                        v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                                            d_gqa_q, d_gqa_gate, mtp.d_k, mtp.d_v, d_gqa_out,
                                            1, mpos_i, GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                            GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                        );
                                        v100_sm70_f16_linear_f16(d_gqa_out, mtp.gqa.o_proj, ar_in, 1, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                        do_allreduce(1, *ar_s); *ar_s = (*ar_s).wrapping_add(1);
                                        v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, 1, HC as i32, H as i32, st);
                                        run_hc_mix(&mtp.mlp_hc, 1, true);
                                        let ar_b1 = cur_ar_src(*ar_s);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.router, d_router, 1, NUM_EXPERTS as i32, H as i32, st);
                                        v100_sm70_qwen4_router_top10_f16(d_router, d_topk_ids, d_topk_w, 1, NUM_EXPERTS as i32, st);
                                        v100_sm70_qwen4_moe_fp16_ep4_f16(d_mixed, mtp.gu, mtp.dn, d_topk_ids, d_topk_w, d_moe_mid, ar_b1, 1, TOP_K as i32, e_start as i32, EXPERTS_PER_RANK as i32, H as i32, MOE_INTER as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.sh_g, d_sh_g, 1, SHARED_INTER_RANK as i32, H as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.sh_u, d_sh_u, 1, SHARED_INTER_RANK as i32, H as i32, st);
                                        v100_sm70_swiglu_f16(d_sh_g, d_sh_u, d_sh_g, SHARED_INTER_RANK as i32, st);
                                        v100_sm70_f16_linear_f16(d_sh_g, mtp.sh_d, d_sh_o, 1, H as i32, SHARED_INTER_RANK as i32, st);
                                        v100_sm70_f16_linear_f16(d_mixed, mtp.sh_gs, d_sh_gs, 1, 1, H as i32, st);
                                        v100_sm70_qwen4_shared_gate_add_f16(ar_b1, d_sh_o, d_sh_gs, 1, H as i32, st);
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
                                    for k in 0..4 {
                                        let pv = argmax_slots[0][k].load(Ordering::Acquire);
                                        let v = f32::from_bits((pv >> 32) as u32);
                                        let id = (pv & 0xFFFF_FFFF) as i32;
                                        if v > bv { bv = v; best = id; }
                                    }
                                    best
                                } else { 0 }
                            };
                            let drafts: Vec<i64> = if step_mode == 2 {
                                suf_drafts.unwrap()
                            } else if step_mode == 1 {
                                if (slot % 4) == r {
                                    let df = srv_df_state.as_ref().unwrap();
                                    let b = (1 + mtp_k).min(df.block_size);
                                    let mut h_emb = Vec::with_capacity(b * H);
                                    h_emb.extend_from_slice(&embed_host[(cur_tok as usize).min(VOCAB - 1) * H..((cur_tok as usize).min(VOCAB - 1) + 1) * H]);
                                    let mask_id: usize = 248077;
                                    for _ in 1..b { h_emb.extend_from_slice(&embed_host[mask_id * H..(mask_id + 1) * H]); }
                                    let has_ctx = df_slot_ctx_start[slot] <= pos && df_slot_ctx_end[slot] > df_slot_ctx_start[slot];
                                    let lo = if has_ctx { df_slot_ctx_start[slot].max(pos.saturating_sub(df.max_ctx - 1)) } else { pos };
                                    let c_len = if has_ctx { df_slot_ctx_end[slot].min(pos).saturating_sub(lo) } else { 0 };
                                    let meta_h: [i32; 4] = [(slot / 4) as i32, pos as i32, c_len as i32, lo as i32];
                                    let mut top_v = vec![0.0f32; mtp_k * 16];
                                    let mut top_i = vec![0i32; mtp_k * 16];
                                    let mut hp_u16 = vec![0u16; mtp_k * 256];
                                    unsafe {
                                        v100_sm70_memcpy_h2d(df.d_meta as *mut c_void, meta_h.as_ptr() as *const c_void, 16, st);
                                        v100_sm70_memcpy_h2d(df.d_h, h_emb.as_ptr() as *const c_void, b * H * 2, st);
                                    }
                                    let gkey_bdf = (1usize, b, mtp_k);
                                    let mut ran_bdf_g = false;
                                    if use_serve_graph && *bdf_graph_warmed.get(&gkey_bdf).unwrap_or(&0) >= 2 {
                                        if !bdf_graphs.contains_key(&gkey_bdf) {
                                            let mut exec: *mut c_void = std::ptr::null_mut();
                                            let cap_ok = if bdf_graphs.len() < 24 && unsafe { v100_sm70_mem_free_mb() } >= 384 {
                                                unsafe {
                                                    if v100_sm70_q4_graph_begin_capture(st) == 0 {
                                                        run_bdf_body(df, 1, b, mtp_k);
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
                                        run_bdf_body(df, 1, b, mtp_k);
                                        if use_serve_graph { *bdf_graph_warmed.entry(gkey_bdf).or_insert(0) += 1; }
                                    }
                                    unsafe {
                                        v100_sm70_memcpy_d2h(top_v.as_mut_ptr() as *mut c_void, df.d_df_topv as *const c_void, mtp_k * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(top_i.as_mut_ptr() as *mut c_void, df.d_df_topi as *const c_void, mtp_k * 16 * 4, st);
                                        v100_sm70_memcpy_d2h(hp_u16.as_mut_ptr() as *mut c_void, df.d_hp, mtp_k * 256 * 2, st);
                                        v100_sm70_stream_sync(st);
                                    }
                                    let mut hp = vec![0.0f32; mtp_k * 256];
                                    for i in 0..hp_u16.len() { hp[i] = f16_u16_to_f32_fast(hp_u16[i]); }
                                    let mut pred = (cur_tok as usize).min(VOCAB - 1);
                                    let mut d_rng = draft_seed;
                                    let mut q_dists: Vec<Vec<(i32, f32)>> = if !sampling.is_greedy() { Vec::with_capacity(mtp_k) } else { Vec::new() };
                                    for i in 0..mtp_k {
                                        let a_row = &srv_df_sel_a[pred * 256..(pred + 1) * 256];
                                        let hp_row = &hp[i * 256..(i + 1) * 256];
                                        let mut ah = [0.0f32; 256];
                                        for d in 0..256 { ah[d] = bf16_to_f32(a_row[d]) * hp_row[d]; }
                                        let mut best_sc = -1e30f32;
                                        let mut best_id = top_i[i * 16];
                                        let mut cand16: Vec<(i32, f32)> = if !sampling.is_greedy() { Vec::with_capacity(16) } else { Vec::new() };
                                        for j in 0..16 {
                                            let unary = top_v[i * 16 + j];
                                            let cid = top_i[i * 16 + j];
                                            if cid < 0 || (cid as usize) >= VOCAB { continue; }
                                            let b_row = &srv_df_sel_b[(cid as usize) * 256..(cid as usize + 1) * 256];
                                            let mut dot = 0.0f32;
                                            for d in 0..256 { dot += bf16_to_f32(b_row[d]) * ah[d]; }
                                            let sc = unary + dot;
                                            if !sampling.is_greedy() { cand16.push((cid, sc)); }
                                            if sc > best_sc { best_sc = sc; best_id = cid; }
                                        }
                                        let chosen_id = if sampling.is_greedy() {
                                            best_id
                                        } else {
                                            let q_i = build_candidate_dist(&cand16, &sampling);
                                            let tok = sample_from_dist(&q_i, &mut d_rng);
                                            q_dists.push(q_i);
                                            tok
                                        };
                                        srv_df_drafts[i].store(chosen_id as u64, Ordering::Release);
                                        pred = (chosen_id.max(0) as usize).min(VOCAB - 1);
                                    }
                                    if !sampling.is_greedy() { *df_draft_dists_shared.lock().unwrap() = q_dists; }
                                }
                                bar.wait();
                                (0..mtp_k).map(|i| srv_df_drafts[i].load(Ordering::Acquire) as i64).collect()
                            } else {
                                let mut dv = Vec::with_capacity(mtp_k);
                                let mut d_tok = cur_tok;
                                let slot_last_h = unsafe { (d_last_hyper_slots as *const u8).add(slot * HC_H * 2) as *const c_void };
                                for k in 0..mtp_k {
                                    let in_h = if k == 0 { slot_last_h } else { d_hyper as *const c_void };
                                    let dt = run_mtp_step_srv(d_tok, in_h, mtp_kv_pos + k, true, &mut ar_step);
                                    dv.push(dt as i64);
                                    d_tok = dt as i64;
                                }
                                dv
                            };
                            let ple_st_bytes = 9 * HC_H * 2;
                            let gdn_c_bytes = 3 * GDN_CONV_CH_RANK * 2;
                            let gdn_r_bytes = GDN_NVH_RANK * 128 * 128 * 4;
                            let slot_ple_ptr = unsafe { (d_ple_conv_st as *mut u8).add(slot * ple_st_bytes) as *mut c_void };
                            unsafe {
                                v100_sm70_memcpy_d2d(mtp.d_ple_conv, slot_ple_ptr, ple_st_bytes, st);
                                v100_sm70_batch_copy_slot_u4(d_mtp_conv_ptrs as *const *mut c_void, d_gdn_conv_ptrs as *const *mut c_void, 36, gdn_c_bytes as i32, 0, slot as i32, st);
                                v100_sm70_batch_copy_slot_u4(d_mtp_rec_ptrs as *const *mut c_void, d_gdn_rec_ptrs as *const *mut c_void, 36, gdn_r_bytes as i32, 0, slot as i32, st);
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
                            let need_topk = mtp_use_relax || !sampling.is_greedy();
                            let mut ran_vg = false;
                            let vg_key = (mtp_k, bank0, need_topk); if use_serve_graph && mtp_vm <= GQA_SPLITK_MAX_M && mtp_verify_warmed.contains(&vg_key) {
                                if !mtp_verify_graphs.contains_key(&vg_key) {
                                    let ar_buf0 = if bank0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                    let ar_buf1 = if bank1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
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
                                                    v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, mtp.d_ple_conv, ple.conv1d, d_hyper, mtp_vmi, HC_H as i32, 1, st);
                                                }
                                                run_hc_mix(&lg.attn_hc, mtp_vmi, true);
                                                match &lg.attn {
                                                    SrvW8Attn::Gdn(g) => {
                                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mtp_vmi, H as i32, st);
                                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mtp_vmi, GDN_NVH_RANK as i32, H as i32, st);
                                                        v100_sm70_memcpy_d2d(mtp.saved_qkv[gi], d_qkv, mtp_vm * GDN_CONV_CH_RANK * 2, st);
                                                        v100_sm70_memcpy_d2d(mtp.saved_dec[gi] as *mut c_void, d_dec as *const c_void, mtp_vm * GDN_NVH_RANK * 4, st);
                                                        v100_sm70_memcpy_d2d(mtp.saved_beta[gi] as *mut c_void, d_beta as *const c_void, mtp_vm * GDN_NVH_RANK * 4, st);
                                                        v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, mtp.gdn_conv[gi], g.conv1d, d_qkv_out, mtp_vmi, GDN_CONV_CH_RANK as i32, st);
                                                        v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, mtp.gdn_rec[gi], d_gdn_out, mtp_vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mtp_vmi, H as i32, GDN_Z_RANK as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mtp_vmi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mtp_vmi, max_pages_per_slot as i32,
                                                            GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mtp_vmi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mtp_vmi, bank0, r as i32, 4, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mtp_vmi, true);
                                                run_moe(&lg.moe, mtp_vm, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mtp_vmi, bank1, r as i32, 4, st,
                                                );
                                                if let Some(ref df) = srv_df_state {
                                                    if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                                        let tidx = ((l - 5) / 10) as i32;
                                                        v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mtp_vmi, H as i32, (5 * H) as i32, tidx * H as i32, st);
                                                    }
                                                }
                                            }
                                            v100_sm70_memcpy_d2d(mtp.d_verify_hyper, d_hyper, mtp_vm * HC_H * 2, st);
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
                                    mtp_verify_warmed.insert(vg_key);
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
                                            v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, mtp.d_ple_conv, ple.conv1d, d_hyper, mtp_vmi, HC_H as i32, 1, st);
                                        }
                                    }
                                    run_hc_mix(&lg.attn_hc, mtp_vmi, true);
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, d_qkv, GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mtp_vmi, H as i32, st);
                                                v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, d_dec, d_beta, mtp_vmi, GDN_NVH_RANK as i32, H as i32, st);
                                                v100_sm70_memcpy_d2d(mtp.saved_qkv[gi], d_qkv, mtp_vm * GDN_CONV_CH_RANK * 2, st);
                                                v100_sm70_memcpy_d2d(mtp.saved_dec[gi] as *mut c_void, d_dec as *const c_void, mtp_vm * GDN_NVH_RANK * 4, st);
                                                v100_sm70_memcpy_d2d(mtp.saved_beta[gi] as *mut c_void, d_beta as *const c_void, mtp_vm * GDN_NVH_RANK * 4, st);
                                                v100_sm70_gdn_conv1d_silu_prefill_f16(d_qkv, mtp.gdn_conv[gi], g.conv1d, d_qkv_out, mtp_vmi, GDN_CONV_CH_RANK as i32, st);
                                                v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, d_dec, d_beta, g.norm_w, mtp.gdn_rec[gi], d_gdn_out, mtp_vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mtp_vmi, H as i32, GDN_Z_RANK as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mtp_vmi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mtp_vmi, max_pages_per_slot as i32,
                                                    GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                if use_gqa_splitk {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mtp_vmi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mtp_vmi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mtp_vmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mtp_vmi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mtp_vmi, true);
                                    let moe_in = cur_ar_src(ar_step);
                                    run_moe(&lg.moe, mtp_vm, moe_in);
                                    do_allreduce(mtp_vmi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mtp_vmi, HC as i32, H as i32, st); }
                                    if let Some(ref df) = srv_df_state {
                                        if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                            let tidx = ((l - 5) / 10) as i32;
                                            unsafe { v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mtp_vmi, H as i32, (5 * H) as i32, tidx * H as i32, st); }
                                        }
                                    }
                                }
                                unsafe { v100_sm70_memcpy_d2d(mtp.d_verify_hyper, d_hyper, mtp_vm * HC_H * 2, st); }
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
                            let (n_accept, bonus): (usize, i32) = if !sampling.is_greedy() {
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
                                    let mut target_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(mtp_vm);
                                    for bi in 0..mtp_vm {
                                        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
                                        for kr in 0..4 {
                                            for tk in 0..16 {
                                                let pv = topk_slots[bi][kr][tk].load(Ordering::Acquire);
                                                cands.push(((pv & 0xFFFF_FFFF) as i32, f32::from_bits((pv >> 32) as u32)));
                                            }
                                        }
                                        target_dists.push(build_candidate_dist(&cands, &sampling));
                                    }
                                    let draft_dists = df_draft_dists_shared.lock().unwrap().clone();
                                    let (na, b_tok) = verify_speculative_sampling(
                                        &drafts, &draft_dists, &target_dists,
                                        &mut active_slots[slot].as_mut().unwrap().rng_state,
                                    );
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
                                    for kr in 0..4 {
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
                                    for k in 0..4 {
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
                                v100_sm70_memcpy_d2d(
                                    (d_last_hyper_slots as *mut u8).add(slot * HC_H * 2) as *mut c_void,
                                    (mtp.d_verify_hyper as *const u8).add(n_accept * HC_H * 2) as *const c_void,
                                    HC_H * 2, st,
                                );
                                if n_accept == mtp_k {
                                    v100_sm70_memcpy_d2d(slot_ple_ptr, mtp.d_ple_conv, ple_st_bytes, st);
                                    v100_sm70_batch_copy_slot_u4(d_gdn_conv_ptrs as *const *mut c_void, d_mtp_conv_ptrs as *const *mut c_void, 36, gdn_c_bytes as i32, slot as i32, 0, st);
                                    v100_sm70_batch_copy_slot_u4(d_gdn_rec_ptrs as *const *mut c_void, d_mtp_rec_ptrs as *const *mut c_void, 36, gdn_r_bytes as i32, slot as i32, 0, st);
                                } else {
                                    let keep_m = (n_accept + 1) as i32;
                                    if let Some(ple) = &layers[PLE_LAYER].ple {
                                        v100_sm70_qwen4_ple_dilated_conv_add_f16(d_ple_gv, d_ple_gn, slot_ple_ptr, ple.conv1d, d_hyper, keep_m, HC_H as i32, 1, st);
                                    }
                                    let mut gi = 0usize;
                                    for l in 0..NUM_LAYERS {
                                        if let SrvW8Attn::Gdn(g) = &layers[l].attn {
                                            let dc = (gdn_conv_st[gi] as *mut u8).add(slot * gdn_c_bytes) as *mut c_void;
                                            let dr = (gdn_rec_st[gi] as *mut u8).add(slot * gdn_r_bytes) as *mut f32;
                                            v100_sm70_gdn_conv1d_silu_prefill_f16(mtp.saved_qkv[gi], dc, g.conv1d, d_qkv_out, keep_m, GDN_CONV_CH_RANK as i32, st);
                                            v100_sm70_gdn_delta_rule_prefill_smem64k_sigmoid_f16(d_qkv_out, d_z, mtp.saved_dec[gi], mtp.saved_beta[gi], g.norm_w, dr, d_gdn_out, keep_m, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                            gi += 1;
                                        }
                                    }
                                }
                            }
                            if let Some(ref df) = srv_df_state {
                                let keep = n_accept + 1;
                                if df_slot_ctx_start[slot] == usize::MAX || df_slot_ctx_end[slot] != pos {
                                    df_slot_ctx_start[slot] = pos;
                                }
                                df_slot_ctx_end[slot] = pos + keep;
                                if (slot % 4) == r {
                                    let lslots: Vec<i32> = vec![(slot / 4) as i32; keep];
                                    let lpos: Vec<i32> = (0..keep).map(|k| (pos + k) as i32).collect();
                                    df_append_ctx_ring(df, df.d_tap, &lslots, &lpos);
                                }
                            }
                            if r == 0 && srv_hybrid_df && step_mode != 2 && sampling.is_greedy() {
                                if step_mode == 1 {
                                    if n_accept <= 2 { srv_df_active = false; srv_df_cooldown = 4; }
                                } else if srv_df_cooldown > 0 {
                                    srv_df_cooldown -= 1;
                                } else if n_accept >= srv_hybrid_promote_k && df_slot_ctx_start[slot] <= pos + n_accept + 1 && df_slot_ctx_end[slot] == pos + n_accept + 1 {
                                    srv_df_active = true;
                                }
                            }
                            if step_mode == 0 {
                                for aj in 0..n_accept {
                                    let h_ptr = unsafe { (mtp.d_verify_hyper as *const u8).add(aj * HC_H * 2) as *const c_void };
                                    run_mtp_step_srv(drafts[aj], h_ptr, mtp_kv_pos + aj, false, &mut ar_step);
                                }
                                mtp_kv_pos += n_accept + 1;
                            } else {
                                mtp_kv_owner = None;
                                mtp_kv_pos = 0;
                            }
                            unsafe { v100_sm70_stream_sync(st); }
                            if step_mode == 0 && !srv_hybrid_df && use_adaptive_k && mtp_k_max >= 2 { adaptive_k.observe_step(mtp_k, n_accept, 1); }
                            if r == 0 {
                                let mut remove_slot = false;
                                if let Some(st_s) = active_slots[slot].as_mut() {
                                    let mut emitted_list: Vec<i32> = Vec::with_capacity(n_accept + 1);
                                    for k in 0..n_accept { emitted_list.push(drafts[k] as i32); }
                                    emitted_list.push(bonus);
                                    let mut p2_new = ple_prev2;
                                    let _ = ple_host.lookup_sequence(&mut p2_new, &cand[0..=n_accept]);
                                    st_s.ple_prev2 = p2_new;
                                    st_s.pos += n_accept + 1;
                                    st_s.spec_stats.record_spec_step(n_accept + 1);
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
                                        st_s.generated.push(nt);
                                        observe_tok(&mut st_s.in_thinking, &mut st_s.answer_tokens, &mut st_s.think_tokens, nt);
                                        st_s.cur_tok = nt as i64;
                                        st_s.suffix_hist.push(nt as i64);
                                        let full_txt = tok.decode(&st_s.generated, false);
                                        let mut hit_stop = false;
                                        let mut out_txt = full_txt;
                                        for stp in &st_s.stop_strs {
                                            if !stp.is_empty() {
                                                if let Some(idx) = out_txt.find(stp) {
                                                    out_txt.truncate(idx);
                                                    hit_stop = true;
                                                }
                                            }
                                        }
                                        let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                        if safe_end > st_s.emitted_bytes {
                                            if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() {
                                                remove_slot = true;
                                                break;
                                            }
                                            st_s.emitted_bytes = safe_end;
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
                            let step_t0 = if r == 0 { Some(Instant::now()) } else { None };
                            let mut just_captured_any = false;
                            let mut step_bdf_graphed = false;
                            let bmtp = bmtp_state.as_ref().unwrap();
                            let df = srv_df_state.as_ref().unwrap();
                            let c = slots.len();
                            let ci = c as i32;
                            let vm = 1 + bmtp_k;
                            let vmi = vm as i32;
                            let m = c * vm;
                            let mi = m as i32;
                            unsafe {
                                v100_sm70_memcpy_h2d(bmtp.d_slot_c as *mut c_void, slots.as_ptr() as *const c_void, c * 4, st);
                            }
                            // 1) 4-rank parallel W8A16 + CUDA-graphed DFlash2 draft generation
                            let mut loc_bis: Vec<usize> = Vec::with_capacity(c);
                            for bi in 0..c {
                                if ((slots[bi] as usize) % 4) == r {
                                    loc_bis.push(bi);
                                }
                            }
                            let c_loc = loc_bis.len();
                            if c_loc > 0 {
                                let b_eff: usize = if bmtp_k <= 7 { 8 } else { 16 }.min(df.block_size);
                                let m_pred_slot = bmtp_k.min(b_eff - 1).max(1);
                                let mut h_in = Vec::with_capacity(c_loc * b_eff * H);
                                let mut meta_h = Vec::with_capacity(c_loc * 4);
                                let mask_id: usize = 248077;
                                for &bi in &loc_bis {
                                    let s = slots[bi] as usize;
                                    let p_u = pos[bi] as usize;
                                    let has_ctx = df_slot_ctx_start[s] <= p_u && df_slot_ctx_end[s] > df_slot_ctx_start[s];
                                    let lo = if has_ctx { df_slot_ctx_start[s].max(p_u.saturating_sub(df.max_ctx - 1)) } else { p_u };
                                    let c_len = if has_ctx { df_slot_ctx_end[s].min(p_u).saturating_sub(lo) } else { 0 };
                                    meta_h.push((s / 4) as i32);
                                    meta_h.push(p_u as i32);
                                    meta_h.push(c_len as i32);
                                    meta_h.push(lo as i32);
                                    let cidx = (cur_toks[bi] as usize).min(VOCAB - 1);
                                    h_in.extend_from_slice(&embed_host[cidx * H..(cidx + 1) * H]);
                                    for _ in 1..b_eff {
                                        h_in.extend_from_slice(&embed_host[mask_id * H..(mask_id + 1) * H]);
                                    }
                                }
                                let tot_pred = c_loc * m_pred_slot;
                                let mut top_v = vec![0.0f32; tot_pred * 16];
                                let mut top_i = vec![0i32; tot_pred * 16];
                                let mut hp_u16 = vec![0u16; tot_pred * 256];
                                unsafe {
                                    v100_sm70_memcpy_h2d(df.d_meta as *mut c_void, meta_h.as_ptr() as *const c_void, c_loc * 16, st);
                                    v100_sm70_memcpy_h2d(df.d_h, h_in.as_ptr() as *const c_void, c_loc * b_eff * H * 2, st);
                                }
                                let gkey_bdf = (c_loc, b_eff, m_pred_slot);
                                let mut ran_bdf_g = false;
                                if use_serve_graph && *bdf_graph_warmed.get(&gkey_bdf).unwrap_or(&0) >= 2 {
                                    if !bdf_graphs.contains_key(&gkey_bdf) {
                                        just_captured_any = true;
                                        let mut exec: *mut c_void = std::ptr::null_mut();
                                        let cap_ok = if bdf_graphs.len() < 24 && unsafe { v100_sm70_mem_free_mb() } >= 384 {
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
                                    v100_sm70_memcpy_d2h(top_v.as_mut_ptr() as *mut c_void, df.d_df_topv as *const c_void, tot_pred * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(top_i.as_mut_ptr() as *mut c_void, df.d_df_topi as *const c_void, tot_pred * 16 * 4, st);
                                    v100_sm70_memcpy_d2h(hp_u16.as_mut_ptr() as *mut c_void, df.d_hp, tot_pred * 256 * 2, st);
                                    v100_sm70_stream_sync(st);
                                }
                                let mut loc_paths: Vec<(usize, Vec<i64>)> = Vec::with_capacity(c_loc);
                                let mut loc_dists: Vec<(usize, Vec<Vec<(i32, f32)>>)> = if use_topk { Vec::with_capacity(c_loc) } else { Vec::new() };
                                for (loc_i, &bi) in loc_bis.iter().enumerate() {
                                    let sp = samplings[bi];
                                    let mut d_rng = draft_seeds[bi];
                                    let mut pred = (cur_toks[bi] as usize).min(VOCAB - 1);
                                    let mut path = Vec::with_capacity(bmtp_k);
                                    let mut q_dists: Vec<Vec<(i32, f32)>> = if !sp.is_greedy() { Vec::with_capacity(bmtp_k) } else { Vec::new() };
                                    for step_j in 0..m_pred_slot {
                                        let row_idx = loc_i * m_pred_slot + step_j;
                                        let a_row = &srv_df_sel_a[pred * 256..(pred + 1) * 256];
                                        let hp_row = &hp_u16[row_idx * 256..(row_idx + 1) * 256];
                                        let mut ah = [0.0f32; 256];
                                        for d in 0..256 { ah[d] = bf16_to_f32(a_row[d]) * f16_u16_to_f32_fast(hp_row[d]); }
                                        let mut best_sc = -1e30f32;
                                        let mut best_id = top_i[row_idx * 16];
                                        let mut cand16: Vec<(i32, f32)> = if !sp.is_greedy() { Vec::with_capacity(16) } else { Vec::new() };
                                        for j in 0..16 {
                                            let unary = top_v[row_idx * 16 + j];
                                            let cid = top_i[row_idx * 16 + j];
                                            if cid < 0 || (cid as usize) >= VOCAB { continue; }
                                            let b_row = &srv_df_sel_b[(cid as usize) * 256..(cid as usize + 1) * 256];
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
                                    while path.len() < bmtp_k {
                                        path.push(EOS_ID);
                                        if !sp.is_greedy() { q_dists.push(vec![(EOS_ID as i32, 1.0f32)]); }
                                    }
                                    loc_paths.push((bi, path));
                                    if use_topk { loc_dists.push((bi, q_dists)); }
                                }
                                {
                                    let mut sh = bdf_drafts_shared.lock().unwrap();
                                    for (bi, path) in loc_paths { sh[bi] = path; }
                                }
                                if use_topk {
                                    let mut shd = bdf_draft_dists_shared.lock().unwrap();
                                    for (bi, qd) in loc_dists { shd[bi] = qd; }
                                }
                            } else {
                                step_bdf_graphed = true;
                            }
                            bar.wait();
                            let mut drafts: Vec<Vec<i64>> = Vec::with_capacity(c);
                            {
                                let sh = bdf_drafts_shared.lock().unwrap();
                                for bi in 0..c { drafts.push(sh[bi].clone()); }
                            }
                            // 2) Pack target verify batch (M = C * (1 + bmtp_k))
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
                            // 3) 48-layer target batch verification (CUDA graph + 4-rank sync_all_ok)
                            let bank0 = (ar_step & 1) as i32;
                            let bank1 = bank0 ^ 1;
                            let vg_key = (c, bmtp_k, bank0, use_topk);
                            let mut ran_vg = false;
                            if use_serve_graph && m <= GQA_SPLITK_MAX_M && *bmtp_verify_warmed.get(&vg_key).unwrap_or(&0) >= 2 {
                                if !bmtp_verify_graphs.contains_key(&vg_key) {
                                    just_captured_any = true;
                                    let ar_buf0 = if bank0 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                    let ar_buf1 = if bank1 == 0 { ring.s0[r] as *mut c_void } else { ring.s1[r] as *mut c_void };
                                    let can_cap = sync_all_ok(bmtp_verify_graphs.len() < 24 && unsafe { v100_sm70_mem_free_mb() } >= 512);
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
                                                match &lg.attn {
                                                    SrvW8Attn::Gdn(g) => {
                                                        v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mi, H as i32, st);
                                                        v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mi, GDN_NVH_RANK as i32, H as i32, st);
                                                        v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, ci, vmi, GDN_CONV_CH_RANK as i32, st);
                                                        v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, ci, vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                        v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_buf0, mi, H as i32, GDN_Z_RANK as i32, st);
                                                        gi += 1;
                                                    }
                                                    SrvW8Attn::Gqa(a) => {
                                                        v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mi, H as i32, st);
                                                        v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                            d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                            d_gqa_q, d_gqa_gate,
                                                            gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                            d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                            GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                            GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                        );
                                                        if use_gqa_splitk {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr,
                                                                d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                                d_gqa_out, mi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        } else {
                                                            v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                                d_gqa_q, d_gqa_gate,
                                                                gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                                d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                                GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                                GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                            );
                                                        }
                                                        v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_buf0, mi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                                        qi += 1;
                                                    }
                                                }
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank0, r as i32, 4, st,
                                                );
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(&lg.moe, m, ar_buf1);
                                                v100_sm70_p2p128_hc_inject_smallm_graph(
                                                    d_hyper, d_hc_inj, d_ps0 as *const *mut c_void, d_ps1 as *const *mut c_void,
                                                    pf_host[r], d_pf as *const *mut u32, d_pdf as *const *mut u32, d_ar_seq, mi, bank1, r as i32, 4, st,
                                                );
                                                if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                                    let tidx = ((l - 5) / 10) as i32;
                                                    v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mi, H as i32, (5 * H) as i32, tidx * H as i32, st);
                                                }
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
                                    let all_ok = sync_all_ok(cap_ok);
                                    if !all_ok && cap_ok && !exec.is_null() { unsafe { v100_sm70_q4_graph_destroy(exec); } }
                                    bmtp_verify_graphs.insert(vg_key, if all_ok { Some(exec) } else { None });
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
                                    let ar_in = cur_ar_src(ar_step);
                                    match &lg.attn {
                                        SrvW8Attn::Gdn(g) => {
                                            unsafe {
                                                v100_sm70_w8a16_dual_linear_f16(d_mixed, g.in_qkv.i8p, g.in_qkv.sc, bmtp.saved_qkv_in[gi], GDN_CONV_CH_RANK as i32, g.in_z.i8p, g.in_z.sc, d_z, GDN_Z_RANK as i32, mi, H as i32, st);
                                                v100_sm70_gdn_ab_batch_f16(d_mixed, g.in_a, g.in_b, g.a_log, g.dt_bias, bmtp.saved_dec[gi], bmtp.saved_beta[gi], mi, GDN_NVH_RANK as i32, H as i32, st);
                                                v100_sm70_gdn_conv1d_silu_verify_batch_f16(bmtp.saved_qkv_in[gi], gdn_conv_st[gi], g.conv1d, bmtp.saved_qkv_out[gi], bmtp.d_slot_c, ci, vmi, GDN_CONV_CH_RANK as i32, st);
                                                v100_sm70_gdn_delta_rule_verify_batch_sigmoid_f16(bmtp.saved_qkv_out[gi], d_z, bmtp.saved_dec[gi], bmtp.saved_beta[gi], g.norm_w, gdn_rec_st[gi], d_gdn_out, bmtp.d_slot_c, ci, vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, st);
                                                v100_sm70_w8a16_linear_f16(d_gdn_out, g.out_proj.i8p, g.out_proj.sc, ar_in, mi, H as i32, GDN_Z_RANK as i32, st);
                                            }
                                            gi += 1;
                                        }
                                        SrvW8Attn::Gqa(a) => {
                                            unsafe {
                                                v100_sm70_w8a16_triple_linear_f16(d_mixed, a.q_proj.i8p, a.q_proj.sc, d_gqa_qproj, (GQA_NQH_RANK * GQA_HD * 2) as i32, a.k_proj.i8p, a.k_proj.sc, d_gqa_kproj, (GQA_NKVH_RANK * GQA_HD) as i32, a.v_proj.i8p, a.v_proj.sc, d_gqa_vproj, (GQA_NKVH_RANK * GQA_HD) as i32, mi, H as i32, st);
                                                v100_sm70_qwen35_gqa_prep_kv_slots_paged_q8(
                                                    d_gqa_qproj, d_gqa_kproj, d_gqa_vproj, a.q_norm, a.k_norm,
                                                    d_gqa_q, d_gqa_gate,
                                                    gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                    d_page_table, d_slot_ids, d_pos_arr, mi, max_pages_per_slot as i32,
                                                    GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                    GQA_HD as i32, GQA_ROPE_DIM as i32, ROPE_THETA, RMS_EPS, st,
                                                );
                                                if use_gqa_splitk && m <= GQA_SPLITK_MAX_M {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8_splitk(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr,
                                                        d_gqa_part_o, d_gqa_part_m, d_gqa_part_l,
                                                        d_gqa_out, mi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, GQA_SPLITK_SPLITS as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                } else {
                                                    v100_sm70_qwen35_gqa_decode_gated_slots_paged_q8(
                                                        d_gqa_q, d_gqa_gate,
                                                        gqa_k_cache[qi], gqa_v_cache[qi], gqa_k_scale[qi], gqa_v_scale[qi],
                                                        d_page_table, d_slot_ids, d_pos_arr, d_gqa_out, mi, max_pages_per_slot as i32,
                                                        GQA_NQH_RANK as i32, GQA_NKVH_RANK as i32,
                                                        GQA_HD as i32, (GQA_HD as f32).powf(-0.5), st,
                                                    );
                                                }
                                                v100_sm70_w8a16_linear_f16(d_gqa_out, a.o_proj.i8p, a.o_proj.sc, ar_in, mi, H as i32, (GQA_NQH_RANK * GQA_HD) as i32, st);
                                            }
                                            qi += 1;
                                        }
                                    }
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    run_hc_mix(&lg.mlp_hc, mi, true);
                                    let moe_in = cur_ar_src(ar_step);
                                    run_moe(&lg.moe, m, moe_in);
                                    do_allreduce(mi, ar_step); ar_step = ar_step.wrapping_add(1);
                                    unsafe { v100_sm70_qwen4_hc_inject_f16(d_hyper, d_ar_out, d_hc_inj, mi, HC as i32, H as i32, st); }
                                    if l == 5 || l == 15 || l == 25 || l == 35 || l == 45 {
                                        let tidx = ((l - 5) / 10) as i32;
                                        unsafe { v100_sm70_hc_mean_strided_f16(d_hyper, df.d_tap, mi, H as i32, (5 * H) as i32, tidx * H as i32, st); }
                                    }
                                }
                                unsafe { v100_sm70_memcpy_d2d(bmtp.d_verify_hyper, d_hyper, m * HC_H * 2, st); }
                                run_hc_mix(&final_hc, mi, false);
                                unsafe {
                                    v100_sm70_w8a16_linear_f16(d_mixed, lm_head.i8p, lm_head.sc, d_logits, mi, vocab_rank as i32, H as i32, st);
                                    if use_topk {
                                        v100_sm70_topk16_batch_f16(d_logits, mi, vocab_rank as i32, d_topk_id, d_topk_val, st);
                                    } else {
                                        v100_sm70_argmax_batch_f16(d_logits, mi, vocab_rank as i32, d_arg_id, d_arg_val, st);
                                    }
                                }
                                if use_serve_graph && m <= GQA_SPLITK_MAX_M {
                                    *bmtp_verify_warmed.entry(vg_key).or_insert(0) += 1;
                                }
                            }
                            // 4) Gather 4-rank argmax or lossless topk16 & determine accept counts
                            let mut na_vec = vec![0usize; c];
                            let mut bonus_vec = vec![0i32; c];
                            let mut keep_k_h = vec![1i32; c];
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
                                                for kr in 0..4 {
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
                                                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
                                                for kr in 0..4 {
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
                                    keep_k_h[bi] = (na_vec[bi] + 1) as i32;
                                }
                            } else {
                                let mut loc_ids = vec![0i32; m];
                                let mut loc_vals = vec![-1e30f32; m];
                                unsafe {
                                    v100_sm70_memcpy_d2h(loc_ids.as_mut_ptr() as *mut c_void, d_arg_id as *const c_void, m * 4, st);
                                    v100_sm70_memcpy_d2h(loc_vals.as_mut_ptr() as *mut c_void, d_arg_val as *const c_void, m * 4, st);
                                    v100_sm70_stream_sync(st);
                                }
                                for ri in 0..m {
                                    let gid = (r * vocab_rank) as u32 + (loc_ids[ri] as u32);
                                    argmax_slots[ri][r].store(((loc_vals[ri].to_bits() as u64) << 32) | (gid as u64), Ordering::Release);
                                }
                                bar.wait();
                                let mut target_outs = vec![0i32; m];
                                for ri in 0..m {
                                    let mut bv = -1e30f32; let mut best = 0i32;
                                    for k in 0..4 {
                                        let pv = argmax_slots[ri][k].load(Ordering::Acquire);
                                        let v = f32::from_bits((pv >> 32) as u32);
                                        let id = (pv & 0xFFFF_FFFF) as i32;
                                        if v > bv { bv = v; best = id; }
                                    }
                                    target_outs[ri] = best;
                                }
                                for bi in 0..c {
                                    let base = bi * vm;
                                    let mut na = 0usize;
                                    while na < bmtp_k && target_outs[base + na] as i64 == drafts[bi][na] {
                                        na += 1;
                                    }
                                    na_vec[bi] = na;
                                    bonus_vec[bi] = target_outs[base + na];
                                    keep_k_h[bi] = (na + 1) as i32;
                                }
                            }
                            // 5) Commit accepted PLE + 36 GDN conv/rec + last_hyper_slots + DFlash2 ring
                            unsafe {
                                v100_sm70_memcpy_h2d(bmtp.d_keep_k as *mut c_void, keep_k_h.as_ptr() as *const c_void, c * 4, st);
                                v100_sm70_bmtp_scatter_accept_hyper_f16(bmtp.d_verify_hyper, bmtp.d_slot_c, bmtp.d_keep_k, d_last_hyper_slots, ci, vmi, HC_H as i32, st);
                                if let Some(ple) = &layers[PLE_LAYER].ple {
                                    v100_sm70_qwen4_ple_conv_commit_batch_f16(d_ple_gn, d_ple_conv_st, bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, HC_H as i32, st);
                                }
                                v100_sm70_gdn_conv_commit_all30_f16(
                                    bmtp.d_saved_qkv_in_ptrs, d_gdn_conv_ptrs as *const *mut c_void,
                                    bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, GDN_CONV_CH_RANK as i32, 36, st,
                                );
                                v100_sm70_gdn_rec_commit_all30_f16(
                                    bmtp.d_saved_qkv_out_ptrs, bmtp.d_saved_dec_ptrs, bmtp.d_saved_beta_ptrs,
                                    d_gdn_rec_ptrs as *const *mut f32,
                                    bmtp.d_slot_c, bmtp.d_keep_k, ci, vmi, GDN_NKH_RANK as i32, GDN_NVH_RANK as i32, 36, st,
                                );
                            }
                            let mut acc_rows: Vec<i32> = Vec::new();
                            let mut acc_lslots: Vec<i32> = Vec::new();
                            let mut acc_pos: Vec<i32> = Vec::new();
                            for bi in 0..c {
                                let s = slots[bi] as usize;
                                let p_u = pos[bi] as usize;
                                let keep = na_vec[bi] + 1;
                                if df_slot_ctx_start[s] == usize::MAX || df_slot_ctx_end[s] != p_u {
                                    df_slot_ctx_start[s] = p_u;
                                }
                                df_slot_ctx_end[s] = p_u + keep;
                                if (s % 4) == r {
                                    for j in 0..keep {
                                        acc_rows.push((bi * vm + j) as i32);
                                        acc_lslots.push((s / 4) as i32);
                                        acc_pos.push((p_u + j) as i32);
                                    }
                                }
                            }
                            if !acc_rows.is_empty() {
                                unsafe {
                                    v100_sm70_memcpy_h2d(df.d_tap_idx as *mut c_void, acc_rows.as_ptr() as *const c_void, acc_rows.len() * 4, st);
                                    v100_sm70_bmtp_gather_rows_f16(df.d_tap, df.d_tap_idx, df.d_tap_compact, acc_rows.len() as i32, (5 * H) as i32, st);
                                }
                                df_append_ctx_ring(df, df.d_tap_compact, &acc_lslots, &acc_pos);
                            }
                            mtp_kv_owner = None;
                            mtp_kv_pos = 0;
                            unsafe { v100_sm70_stream_sync(st); }
                            if r == 0 {
                                if let Some(t0) = step_t0 {
                                    if ran_vg && !just_captured_any && step_bdf_graphed && c >= 2 && c <= 32 && bmtp_k <= 15 {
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
                                        let _ = ple_host.lookup_sequence(&mut p2_new, &cand_per_slot[bi][0..=n_accept]);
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
                                            let full_txt = tok.decode(&st_s.generated, false);
                                            let mut hit_stop = false;
                                            let mut out_txt = full_txt;
                                            for stp in &st_s.stop_strs {
                                                if !stp.is_empty() {
                                                    if let Some(idx) = out_txt.find(stp) {
                                                        out_txt.truncate(idx);
                                                        hit_stop = true;
                                                    }
                                                }
                                            }
                                            let safe_end = if out_txt.ends_with('\u{FFFD}') { st_s.emitted_bytes } else { out_txt.len() };
                                            if safe_end > st_s.emitted_bytes {
                                                if st_s.tx.send(TokEvent::Delta(out_txt[st_s.emitted_bytes..safe_end].to_string())).is_err() {
                                                    remove_slot = true;
                                                    break;
                                                }
                                                st_s.emitted_bytes = safe_end;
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
pub use cuda_rt::{run_fn_tp4_bench, run_fn_tp4_generate, run_fn_tp4_mtp_generate, run_fn_long_prefill_bench, run_fn_tp4_serve};
