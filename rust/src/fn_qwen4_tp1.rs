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
use crate::tokenizer::BpeTokenizer;

const NUM_LAYERS: usize = 48;
const H: usize = 2560;
const HC: usize = 4;
const HC_H: usize = 10240;
const HC_LR: usize = 320;
const NUM_EXPERTS: usize = 512;
const EXPERTS_PER_RANK: usize = 512;
const TOP_K: usize = 10;
const MOE_INTER: usize = 640;
const SHARED_INTER: usize = 640;
const SHARED_INTER_RANK: usize = 640;
const VOCAB: usize = 248320;
const EOS_ID: i64 = 248044;
const PLE_LAYER: usize = 1;
const PLE_SHARDS: usize = 128;
const PLE_SHARD_ROWS: usize = 2_500_012;
const PLE_HEAD_DIM: usize = 160;
const PLE_NGRAM_HEADS: usize = 16;
const GDN_NKH_RANK: usize = 16;
const GDN_NVH_RANK: usize = 48;
const GDN_CONV_CH_RANK: usize = 10240;
const GDN_Z_RANK: usize = 6144;
const GQA_NQH_RANK: usize = 24;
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

const TP1_GDN_CONV_BYTES_PER_LAYER: usize = 3 * GDN_CONV_CH_RANK * 2;
const TP1_GDN_REC_BYTES_PER_LAYER: usize = GDN_NVH_RANK * 128 * 128 * 4;
const TP1_GQA_KV_BYTES_PER_TOKEN_PER_LAYER: usize = GQA_NKVH_RANK * GQA_HD;
const TP1_GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER: usize = GQA_NKVH_RANK * 2;
const PLE_IQ4_ROW_BYTES: usize = (PLE_HEAD_DIM / 32) * 18;

pub struct HostPleTableGguf {
    multipliers: [i64; 3],
    vocab_sizes: [i64; PLE_NGRAM_HEADS],
    offsets: [i64; PLE_NGRAM_HEADS],
    data_offset: u64,
    file: File,
    #[cfg(unix)]
    mmap: Option<PleMmap>,
}

impl HostPleTableGguf {
    fn load(gidx: &crate::gguf_fitq::GgufFitqIndex) -> Result<Self, String> {
        let meta = gidx.ple_meta.as_ref().ok_or_else(|| "missing qwen4exp.ple metadata in GGUF".to_string())?;
        let loc = gidx.tensors.get("per_layer_token_embd.weight")
            .ok_or_else(|| "missing per_layer_token_embd.weight in GGUF".to_string())?;
        if loc.ttype != 20 {
            return Err(format!("per_layer_token_embd.weight expected IQ4_NL (ttype=20), got {}", loc.ttype));
        }
        let file = File::open(&loc.path).map_err(|e| format!("open PLE GGUF shard: {}", e))?;
        #[cfg(unix)]
        let mmap = PleMmap::map_file(&file);
        Ok(Self {
            multipliers: meta.multipliers,
            vocab_sizes: meta.vocab_sizes,
            offsets: meta.offsets,
            data_offset: loc.data_offset,
            file,
            #[cfg(unix)]
            mmap,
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
            if sh == 0 { return hist[i]; }
            let seg_start = last_eos[i] + 1;
            let pos_in_seg = (i as isize) - seg_start;
            if pos_in_seg >= (sh as isize) && i >= sh { hist[i - sh] } else { EOS_ID }
        };
        let mut out = vec![0u16; input_ids.len() * H];
        let mut row_buf = [0u8; PLE_IQ4_ROW_BYTES];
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
                let byte_off = self.data_offset + (gid as u64) * (PLE_IQ4_ROW_BYTES as u64);
                let dst_base = ti * H + h_idx * PLE_HEAD_DIM;
                #[cfg(unix)]
                if let Some(ref mm) = self.mmap {
                    if let Some(src_bytes) = mm.slice(byte_off as usize, PLE_IQ4_ROW_BYTES) {
                        crate::gguf_fitq::dequant_iq4_nl_row_to_f16(
                            src_bytes,
                            &mut out[dst_base..dst_base + PLE_HEAD_DIM],
                        );
                        continue;
                    }
                }
                read_exact_at_compat(&self.file, &mut row_buf, byte_off).map_err(|e| e.to_string())?;
                crate::gguf_fitq::dequant_iq4_nl_row_to_f16(
                    &row_buf,
                    &mut out[dst_base..dst_base + PLE_HEAD_DIM],
                );
            }
        }
        Ok(out)
    }
}

#[cfg(not(feature = "cuda"))]
pub fn run_fn_tp1_serve(
    _model_dir: &str,
    _dev_id: i32,
    _bind_addr: &str,
    _model_name: &str,
    _max_slots: usize,
    _max_seq: usize,
) -> Result<(), String> {
    Err("run_fn_tp1_serve requires --features cuda".into())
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

    pub fn run_fn_tp1_serve(
        model_dir: &str,
        dev_id: i32,
        bind_addr: &str,
        model_name: &str,
        max_slots: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        let devs: [i32; 1] = [dev_id];
        use std::collections::VecDeque;
                use std::net::TcpListener;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{mpsc, Mutex};

        let dir = Path::new(model_dir);
        let t_load = Instant::now();
        let gidx = Arc::new(crate::gguf_fitq::GgufFitqIndex::open(dir)?);
        let tok = Arc::new(BpeTokenizer::from_tokenizer_json_file(dir.join("tokenizer.json").to_str().unwrap())?);
        let ple_host = Arc::new(HostPleTableGguf::load(&gidx)?);
        let embed_host = Arc::new(gidx.read_any_as_f16("token_embd.weight")?);
        let chunk_cap: usize = 2048usize.max(max_slots);
        eprintln!("[Lucy Qwen4-125B TP1 Pure-GGUF Serve] GPU {} single-GPU mode (zero AllReduce)", dev_id);
        let bar = Arc::new(Barrier::new(1));
        let logit_cap_shared: usize = max_slots.max(128);
        let argmax_slots: Arc<Vec<[AtomicU64; 1]>> = Arc::new(
            (0..logit_cap_shared).map(|_| [AtomicU64::new(0)]).collect()
        );
        let graph_cap_flags: Arc<[AtomicUsize; 1]> = Arc::new([AtomicUsize::new(0)]);
        let bdf_drafts_shared: Arc<Mutex<Vec<Vec<i64>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let df_draft_dists_shared: Arc<Mutex<Vec<Vec<(i32, f32)>>>> = Arc::new(Mutex::new(Vec::new()));
        let bdf_draft_dists_shared: Arc<Mutex<Vec<Vec<Vec<(i32, f32)>>>>> = Arc::new(Mutex::new(vec![Vec::new(); max_slots.max(32)]));
        let spec_accept_slots: Arc<Vec<AtomicU64>> = Arc::new(
            (0..max_slots.max(32)).map(|_| AtomicU64::new(0)).collect()
        );
        let topk_slots: Arc<Vec<[[AtomicU64; 16]; 1]>> = Arc::new(
            (0..logit_cap_shared).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))).collect()
        );
        let req_queue: Arc<Mutex<VecDeque<ServeReq>>> = Arc::new(Mutex::new(VecDeque::new()));
        use crate::host_prefix_cache::{
            HostPrefixConfig, HostPrefixIndex, HostPrefixMetrics, KvPagePool, KvPoolMetrics,
            RankSnapshot, GDN_NUM_LAYERS, GQA_NUM_LAYERS, KV_PAGE_SIZE, PLE_CONV_BYTES_PER_RANK,
        };
        const GDN_CONV_BYTES_PER_LAYER: usize = TP1_GDN_CONV_BYTES_PER_LAYER;
        const GDN_REC_BYTES_PER_LAYER: usize = TP1_GDN_REC_BYTES_PER_LAYER;
        const GQA_KV_BYTES_PER_TOKEN_PER_LAYER: usize = TP1_GQA_KV_BYTES_PER_TOKEN_PER_LAYER;
        const GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER: usize = TP1_GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER;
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
        let (kv_pool_gb, kv_auto) = crate::host_prefix_cache::resolve_kv_pool_gb(vram_gb, 84.0, 8.0);
        if kv_auto {
            eprintln!("[Lucy Qwen4-125B TP1 Serve] GPU cc={}.{} VRAM={:.1} GiB -> auto LUCY_KV_POOL_GB={:.1} GiB", cc_maj, cc_min, vram_gb.unwrap_or(0.0), kv_pool_gb);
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
                tp_size: 1,
                devices: &devs,
                cc_major: cc_maj,
                cc_minor: cc_min,
                vram_gb: vram_gb.unwrap_or(0.0),
                interconnect: "single_gpu",
                quant: "fitq_gguf",
                gpu_moe_layers: 48,
                host_moe_layers: 0,
                expert_cache_slots_per_layer: 0,
                kv_pool_gb,
                ram_prefix_gb: prefix_cfg.capacity_gb(),
                drafter: drafter_tag,
                mtp_k,
                mtp_weights_loaded: false,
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
        let pt_dirty: Arc<[std::sync::atomic::AtomicBool; 1]> = Arc::new([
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

        let mut handles = Vec::with_capacity(1);
        for r in 0..1 {
            let gidx = Arc::clone(&gidx);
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

                let d_sub0 = dev_alloc(chunk_cap * H * 2)?;
                let d_sub1 = dev_alloc(chunk_cap * H * 2)?;

                #[derive(Clone, Copy)]
                struct SrvW8Hc { hc_norm: *mut c_void, down: W8Mat, up: W8Mat, inject: Option<W8Mat> }
                struct SrvW8Gdn { in_qkv: W8Mat, in_z: W8Mat, in_a: *mut c_void, in_b: *mut c_void, conv1d: *mut c_void, a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void, out_proj: W8Mat }
                struct SrvW8Gqa { q_proj: W8Mat, k_proj: W8Mat, v_proj: W8Mat, o_proj: W8Mat, q_norm: *mut c_void, k_norm: *mut c_void }
                enum SrvW8Attn { Gdn(SrvW8Gdn), Gqa(SrvW8Gqa) }
                struct SrvW8Moe { router: W8Mat, sh_gate: W8Mat, sh_up: W8Mat, sh_down: W8Mat, sh_gate_scalar: *mut c_void, gate_qw: *mut u32, gate_qz: *mut u32, gate_sc: *mut c_void, up_qw: *mut u32, up_qz: *mut u32, up_sc: *mut c_void, down_qw: *mut u32, down_qz: *mut u32, down_sc: *mut c_void, is_w4a8_g128: bool }
                struct SrvW8Layer { ple: Option<PleGpuWeights>, attn_hc: SrvW8Hc, attn: SrvW8Attn, mlp_hc: SrvW8Hc, moe: SrvW8Moe }
                let load_hc_gguf = |gidx: &crate::gguf_fitq::GgufFitqIndex, pref: &str, use_inj: bool, st: *mut c_void| -> Result<SrvW8Hc, String> {
                    let hc_norm = upload_u16(&gidx.read_norm_minus1_as_f16(&format!("{}_norm.weight", pref))?, st)?;
                    let down = upload_w8a16(&gidx.read_any_as_f16(&format!("{}_down.weight", pref))?, HC_LR, HC_H, st)?;
                    let up = upload_w8a16(&gidx.read_any_as_f16(&format!("{}_up.weight", pref))?, HC_H, HC_LR, st)?;
                    let inject = if use_inj {
                        Some(upload_w8a16(&gidx.read_any_as_f16(&format!("{}_inject.weight", pref))?, HC, HC_H, st)?)
                    } else { None };
                    Ok(SrvW8Hc { hc_norm, down, up, inject })
                };
                let mut layers: Vec<SrvW8Layer> = Vec::with_capacity(NUM_LAYERS);
                let e_start: usize = 0;
                for l in 0..NUM_LAYERS {
                    let ple = if l == PLE_LAYER {
                        Some(PleGpuWeights {
                            key_proj: upload_u16(&gidx.read_any_as_f16(&format!("blk.{}.ple_key.weight", l))?, st)?,
                            value_proj: upload_u16(&gidx.read_any_as_f16(&format!("blk.{}.ple_value.weight", l))?, st)?,
                            norm_key: upload_u16(&gidx.read_norm_minus1_as_f16(&format!("blk.{}.ple_norm_key.weight", l))?, st)?,
                            norm_query: upload_u16(&gidx.read_norm_minus1_as_f16(&format!("blk.{}.ple_norm_query.weight", l))?, st)?,
                            norm_conv: upload_u16(&gidx.read_norm_minus1_as_f16(&format!("blk.{}.ple_norm_conv.weight", l))?, st)?,
                            conv1d: upload_u16(&gidx.read_any_as_f16(&format!("blk.{}.ple_conv1d.weight", l))?, st)?,
                        })
                    } else { None };
                    let attn_hc = load_hc_gguf(&gidx, &format!("blk.{}.hc_attn", l), true, st)?;
                    let mlp_hc = load_hc_gguf(&gidx, &format!("blk.{}.hc_ffn", l), true, st)?;
                    let attn = if l % 4 == 3 {
                        SrvW8Attn::Gqa(SrvW8Gqa {
                            q_proj: upload_w8a16(&gidx.read_any_as_f16(&format!("blk.{}.attn_q.weight", l))?, GQA_NQH_RANK * GQA_HD * 2, H, st)?,
                            k_proj: upload_w8a16(&gidx.read_any_as_f16(&format!("blk.{}.attn_k.weight", l))?, GQA_NKVH_RANK * GQA_HD, H, st)?,
                            v_proj: upload_w8a16(&gidx.read_any_as_f16(&format!("blk.{}.attn_v.weight", l))?, GQA_NKVH_RANK * GQA_HD, H, st)?,
                            o_proj: upload_w8a16(&gidx.read_any_as_f16(&format!("blk.{}.attn_output.weight", l))?, H, GQA_NQH_RANK * GQA_HD, st)?,
                            q_norm: upload_u16(&gidx.read_norm_minus1_as_f16(&format!("blk.{}.attn_q_norm.weight", l))?, st)?,
                            k_norm: upload_u16(&gidx.read_norm_minus1_as_f16(&format!("blk.{}.attn_k_norm.weight", l))?, st)?,
                        })
                    } else {
                        let qkv_raw = gidx.read_any_as_f16(&format!("blk.{}.attn_qkv.weight", l))?;
                        let mut qkv_fixed = Vec::with_capacity(GDN_CONV_CH_RANK * H);
                        qkv_fixed.extend_from_slice(&qkv_raw[..4096 * H]);
                        qkv_fixed.extend_from_slice(&crate::gguf_fitq::unperm_gdn_v_rows_u16(&qkv_raw[4096 * H..10240 * H], 3, 16, 128, H));
                        let conv_raw = gidx.read_any_as_f16(&format!("blk.{}.ssm_conv1d.weight", l))?;
                        let mut conv_fixed = Vec::with_capacity(GDN_CONV_CH_RANK * 4);
                        conv_fixed.extend_from_slice(&conv_raw[..4096 * 4]);
                        conv_fixed.extend_from_slice(&crate::gguf_fitq::unperm_gdn_v_rows_u16(&conv_raw[4096 * 4..10240 * 4], 3, 16, 128, 4));
                        let z_fixed = crate::gguf_fitq::unperm_gdn_v_rows_u16(&gidx.read_any_as_f16(&format!("blk.{}.attn_gate.weight", l))?, 3, 16, 128, H);
                        let a_fixed = crate::gguf_fitq::unperm_gdn_v_rows_u16(&gidx.read_any_as_f16(&format!("blk.{}.ssm_alpha.weight", l))?, 3, 16, 1, H);
                        let b_fixed = crate::gguf_fitq::unperm_gdn_v_rows_u16(&gidx.read_any_as_f16(&format!("blk.{}.ssm_beta.weight", l))?, 3, 16, 1, H);
                        let al_fixed: Vec<f32> = crate::gguf_fitq::unperm_gdn_vec_f32(&gidx.read_any_as_f32(&format!("blk.{}.ssm_a", l))?, 3, 16)
                            .into_iter().map(|v| (-v).max(1e-9f32).ln()).collect();
                        let db_fixed = crate::gguf_fitq::unperm_gdn_vec_f32(&gidx.read_any_as_f32(&format!("blk.{}.ssm_dt.bias", l))?, 3, 16);
                        let op_fixed = crate::gguf_fitq::unperm_gdn_v_cols_u16(&gidx.read_any_as_f16(&format!("blk.{}.ssm_out.weight", l))?, H, 3, 16, 128);
                        SrvW8Attn::Gdn(SrvW8Gdn {
                            in_qkv: upload_w8a16(&qkv_fixed, GDN_CONV_CH_RANK, H, st)?,
                            in_z: upload_w8a16(&z_fixed, GDN_Z_RANK, H, st)?,
                            in_a: upload_u16(&a_fixed, st)?,
                            in_b: upload_u16(&b_fixed, st)?,
                            conv1d: upload_u16(&conv_fixed, st)?,
                            a_log: upload_f32(&al_fixed, st)?,
                            dt_bias: upload_f32(&db_fixed, st)?,
                            norm_w: upload_u16(&gidx.read_any_as_f16(&format!("blk.{}.ssm_norm.weight", l))?, st)?,
                            out_proj: upload_w8a16(&op_fixed, H, GDN_Z_RANK, st)?,
                        })
                    };
                    let gb = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_gate_exps.weight", l), 0, EXPERTS_PER_RANK, MOE_INTER, H)?;
                    let ub = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_up_exps.weight", l), 0, EXPERTS_PER_RANK, MOE_INTER, H)?;
                    let db = gidx.read_fitq_t5_experts(&format!("blk.{}.ffn_down_exps.weight", l), 0, EXPERTS_PER_RANK, H, MOE_INTER)?;
                    let router_vec = gidx.read_any_as_f16(&format!("blk.{}.ffn_gate_inp.weight", l))?;
                    let sh_g_full = gidx.read_any_as_f16(&format!("blk.{}.ffn_gate_shexp.weight", l))?;
                    let sh_u_full = gidx.read_any_as_f16(&format!("blk.{}.ffn_up_shexp.weight", l))?;
                    let sh_d_full = gidx.read_any_as_f16(&format!("blk.{}.ffn_down_shexp.weight", l))?;
                    let sh_gs_full = gidx.read_any_as_f16(&format!("blk.{}.ffn_gate_inp_shexp.weight", l))?;
                    let moe = SrvW8Moe {
                        router: upload_w8a16(&router_vec, NUM_EXPERTS, H, st)?,
                        sh_gate: upload_w8a16(&sh_g_full, SHARED_INTER_RANK, H, st)?,
                        sh_up: upload_w8a16(&sh_u_full, SHARED_INTER_RANK, H, st)?,
                        sh_down: upload_w8a16(&sh_d_full, H, SHARED_INTER_RANK, st)?,
                        sh_gate_scalar: upload_u16(&sh_gs_full, st)?,
                        gate_qw: upload_bytes(&gb, st)? as *mut u32, gate_qz: std::ptr::null_mut(), gate_sc: std::ptr::null_mut(),
                        up_qw: upload_bytes(&ub, st)? as *mut u32, up_qz: std::ptr::null_mut(), up_sc: std::ptr::null_mut(),
                        down_qw: upload_bytes(&db, st)? as *mut u32, down_qz: std::ptr::null_mut(), down_sc: std::ptr::null_mut(),
                        is_w4a8_g128: false,
                    };
                    layers.push(SrvW8Layer { ple, attn_hc, attn, mlp_hc, moe });
                    if (l + 1) % 8 == 0 || l == 0 {
                        eprintln!("[Lucy Qwen4-125B TP1 GGUF] Loaded layer {}/{} ({:.1}s, free={} MiB)", l + 1, NUM_LAYERS, t_load.elapsed().as_secs_f64(), unsafe { v100_sm70_mem_free_mb() });
                    }
                }
                let final_hc = load_hc_gguf(&gidx, "output_hc", false, st)?;
                let vocab_rank = VOCAB;
                let lm_full = gidx.read_any_as_f16("output.weight")?;
                let lm_head = upload_w8a16(&lm_full, vocab_rank, H, st)?;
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
                let df_local_slots: usize = max_slots;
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
                            eprintln!("[Lucy Serve DFlash2 TP1] Loaded W8A16 single-GPU drafter + 64K shortlist ({} tok, block={}, win={}, local_slots={}) hybrid={} k_mtp={} promote_k={} suffix={}",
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
                drop(lm_full);
                struct SrvMtpWeights {
                    d_verify_hyper: *mut c_void, d_ple_conv: *mut c_void,
                    gdn_conv: Vec<*mut c_void>, gdn_rec: Vec<*mut f32>,
                    saved_qkv: Vec<*mut c_void>, saved_dec: Vec<*mut f32>, saved_beta: Vec<*mut f32>,
                }
                let srv_mtp_k: usize = std::env::var("LUCY_SERVE_MTP_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).min(7);
                let srv_mtp: Option<SrvMtpWeights> = if srv_mtp_k > 0 && (srv_use_dflash2 || srv_use_suffix) {
                    let mtp_vm_alloc = 1 + srv_mtp_k;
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
                    let all = (0..1).all(|k| graph_cap_flags[k].load(Ordering::Acquire) != 0);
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
                        "[Lucy v1.5 QFN-125B TP1 Serve GPU {:?}] 48층 로드 완료 ({:.2}s) | max_slots={} max_seq={} | kv=paged_q8 ({:.1}GiB, {} pages, {} tok) | ram_prefix_gb={} min_prefix_tok={} stride={} | http://{} (model={})",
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
                    if (step & 1) == 0 { d_sub0 } else { d_sub1 }
                };
                let do_allreduce = |m: i32, step: u32| unsafe {
                    v100_sm70_memcpy_d2d(d_ar_out, cur_ar_src(step), (m as usize) * H * 2, st);
                };
                let (d_gdn_conv_ptrs, d_mtp_conv_ptrs, d_gdn_rec_ptrs, d_mtp_rec_ptrs) = {
                    let ng = 36usize;
                    let dc = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let dr = dev_alloc(ng * 8)? as *mut *mut c_void;
                    let h_dc: Vec<*mut c_void> = gdn_conv_st.iter().copied().collect();
                    let h_dr: Vec<*mut c_void> = gdn_rec_st.iter().map(|&x| x as *mut c_void).collect();
                    unsafe {
                        v100_sm70_memcpy_h2d(dc as *mut c_void, h_dc.as_ptr() as *const c_void, ng * 8, st);
                        v100_sm70_memcpy_h2d(dr as *mut c_void, h_dr.as_ptr() as *const c_void, ng * 8, st);
                    }
                    if let Some(ref mtp) = srv_mtp {
                        let mc = dev_alloc(ng * 8)? as *mut *mut c_void;
                        let mr = dev_alloc(ng * 8)? as *mut *mut c_void;
                        let h_mc: Vec<*mut c_void> = mtp.gdn_conv.iter().copied().collect();
                        let h_mr: Vec<*mut c_void> = mtp.gdn_rec.iter().map(|&x| x as *mut c_void).collect();
                        unsafe {
                            v100_sm70_memcpy_h2d(mc as *mut c_void, h_mc.as_ptr() as *const c_void, ng * 8, st);
                            v100_sm70_memcpy_h2d(mr as *mut c_void, h_mr.as_ptr() as *const c_void, ng * 8, st);
                        }
                        (dc, mc, dr, mr)
                    } else {
                        (dc, std::ptr::null_mut(), dr, std::ptr::null_mut())
                    }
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
                    let mut snap = RankSnapshot::allocate_sized(prefix_len, PLE_CONV_BYTES_PER_RANK, GDN_NUM_LAYERS * GDN_CONV_BYTES_PER_LAYER, GDN_NUM_LAYERS * GDN_REC_BYTES_PER_LAYER, GQA_NUM_LAYERS * prefix_len * GQA_KV_BYTES_PER_TOKEN_PER_LAYER, GQA_NUM_LAYERS * prefix_len * GQA_SCALE_BYTES_PER_TOKEN_PER_LAYER);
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
                    for k in 0..1 {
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
                                if mtp_k > 0 && srv_mtp.is_some() && slots.len() == 1 {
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
                                                if df_ok_s || suf_drafts.is_some() { single_disp = Some((st_s.pos, st_s.cur_tok, suf_drafts, st_s.sampling)); }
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
                                if true {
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
                                if true {
                                    let df = srv_df_state.as_ref().unwrap();
                                    let lslots: Vec<i32> = vec![slot as i32; clen];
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
                                        for kr in 0..1 {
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
                                        for k in 0..1 {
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
                                    let ar_buf0 = if bank0 == 0 { d_sub0 } else { d_sub1 };
                                    let ar_buf1 = if bank1 == 0 { d_sub0 } else { d_sub1 };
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
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf0, d_hc_inj, mi, HC as i32, H as i32, st);
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(&lg.moe, m, ar_buf1);
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf1, d_hc_inj, mi, HC as i32, H as i32, st);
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
                                    if true {
                                        loc_rows.push(bi as i32);
                                        loc_lslots.push(s as i32);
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
                                            for kr in 0..1 {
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
                                            for kr in 0..1 {
                                                let p = topk_slots[bi][kr][0].load(Ordering::Acquire);
                                                let v = f32::from_bits((p >> 32) as u32);
                                                let id = (p & 0xFFFF_FFFF) as i32;
                                                if v > bv { bv = v; best = id; }
                                            }
                                            best
                                        } else {
                                            let mut bv = -1e30f32; let mut best = 0i32;
                                            for k in 0..1 {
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
                            let df_ok = srv_df_state.is_some() && df_slot_ctx_start[slot] <= pos && df_slot_ctx_end[slot] == pos;
                            let (step_mode, mtp_k): (usize, usize) = if !sampling.is_greedy() && df_ok {
                                (1usize, mtp_k_max.min(df_k_model))
                            } else if let Some(ref sv) = suf_drafts {
                                (2usize, sv.len().min(mtp_k_max))
                            } else {
                                (1usize, mtp_k_max.min(df_k_model))
                            };
                            let mtp_k = mtp_k.max(1).min(mtp_k_max);
                            let mtp_vm: usize = 1 + mtp_k;
                            let mtp_vmi: i32 = mtp_vm as i32;
                            let drafts: Vec<i64> = if step_mode == 2 {
                                suf_drafts.unwrap()
                            } else {
                                if true {
                                    let df = srv_df_state.as_ref().unwrap();
                                    let b = (1 + mtp_k).min(df.block_size);
                                    let mut h_emb = Vec::with_capacity(b * H);
                                    h_emb.extend_from_slice(&embed_host[(cur_tok as usize).min(VOCAB - 1) * H..((cur_tok as usize).min(VOCAB - 1) + 1) * H]);
                                    let mask_id: usize = 248077;
                                    for _ in 1..b { h_emb.extend_from_slice(&embed_host[mask_id * H..(mask_id + 1) * H]); }
                                    let has_ctx = df_slot_ctx_start[slot] <= pos && df_slot_ctx_end[slot] > df_slot_ctx_start[slot];
                                    let lo = if has_ctx { df_slot_ctx_start[slot].max(pos.saturating_sub(df.max_ctx - 1)) } else { pos };
                                    let c_len = if has_ctx { df_slot_ctx_end[slot].min(pos).saturating_sub(lo) } else { 0 };
                                    let meta_h: [i32; 4] = [slot as i32, pos as i32, c_len as i32, lo as i32];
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
                                    let ar_buf0 = if bank0 == 0 { d_sub0 } else { d_sub1 };
                                    let ar_buf1 = if bank1 == 0 { d_sub0 } else { d_sub1 };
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
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf0, d_hc_inj, mtp_vmi, HC as i32, H as i32, st);
                                                run_hc_mix(&lg.mlp_hc, mtp_vmi, true);
                                                run_moe(&lg.moe, mtp_vm, ar_buf1);
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf1, d_hc_inj, mtp_vmi, HC as i32, H as i32, st);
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
                                        for kr in 0..1 {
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
                                    for kr in 0..1 {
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
                                    for k in 0..1 {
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
                                if true {
                                    let lslots: Vec<i32> = vec![slot as i32; keep];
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
                                if true {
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
                                    meta_h.push(s as i32);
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
                                    let ar_buf0 = if bank0 == 0 { d_sub0 } else { d_sub1 };
                                    let ar_buf1 = if bank1 == 0 { d_sub0 } else { d_sub1 };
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
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf0, d_hc_inj, mi, HC as i32, H as i32, st);
                                                run_hc_mix(&lg.mlp_hc, mi, true);
                                                run_moe(&lg.moe, m, ar_buf1);
                                                v100_sm70_qwen4_hc_inject_f16(d_hyper, ar_buf1, d_hc_inj, mi, HC as i32, H as i32, st);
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
                                                for kr in 0..1 {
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
                                                for kr in 0..1 {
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
                                    for k in 0..1 {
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
                                if true {
                                    for j in 0..keep {
                                        acc_rows.push((bi * vm + j) as i32);
                                        acc_lslots.push(s as i32);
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
#[cfg(feature = "cuda")]
pub use cuda_rt::run_fn_tp1_serve;
