//! 파이썬 0% · NCCL 0% 실제 4장(TP4) 및 8장(DP2xTP4, GPU 0~7) 대량 병렬 Qwen3.8-27B 한국어 E2E 엔진.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::fs::File;
#[cfg(feature = "cuda")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "cuda")]
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Barrier};
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(not(feature = "cuda"))]
pub fn run_q27_tp4_batch_bench(_model_dir: &str, _dp2: bool) -> Result<(), String> {
    Err("--features cuda 빌드 필요".into())
}

#[cfg(feature = "cuda")]
extern "C" {
    fn v100_sm70_set_device(device_id: i32) -> i32;
    fn v100_sm70_enable_peer_access(dev_a: i32, dev_b: i32) -> i32;
    fn v100_sm70_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn v100_sm70_free(dev_ptr: *mut c_void) -> i32;
    fn v100_sm70_memcpy_h2d(dst_dev: *mut c_void, src_host: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn v100_sm70_memcpy_d2h(dst_host: *mut c_void, src_dev: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn v100_sm70_stream_create(out_stream: *mut *mut c_void) -> i32;
    fn v100_sm70_stream_sync(stream: *mut c_void) -> i32;
    fn v100_sm70_stream_destroy(stream: *mut c_void) -> i32;
    fn v100_sm70_fp8_batch_linear_f16(
        x: *const c_void, w_fp8: *const u8, w_scale: f32, scratch: *mut c_void, y: *mut c_void,
        m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvfp4_f8scale_batch_linear_f16(
        x: *const c_void, w_u8: *const u8, w_s8: *const u8, w_s2: f32, scratch: *mut c_void, y: *mut c_void,
        m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_swiglu_f16(
        gate: *const c_void, up: *const c_void, out: *mut c_void, num_elems: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_fused_residual_rmsnorm_plus1_f16(
        hidden: *mut c_void, delta: *const c_void, weight: *const c_void, out: *mut c_void,
        num_tokens: i32, hidden_size: i32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_conv1d_silu_batch_f16(
        qkv_in: *const c_void, conv_state: *mut c_void, conv_w: *const c_void, qkv_out: *mut c_void,
        b: i32, c: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_ab_batch_f16(
        x: *const c_void, w_a: *const c_void, w_b: *const c_void, a_log: *const f32, dt_bias: *const f32,
        dec: *mut f32, beta: *mut f32, b: i32, nvh: i32, h: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_delta_rule_gated_norm_batch_f16(
        qkv_out: *const c_void, z_buf: *const c_void, dec: *const f32, beta: *const f32,
        norm_w: *const c_void, state_f32: *mut f32, out_f16: *mut c_void,
        b: i32, nkh: i32, nvh: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_qwen35_gqa_prep_kv_batch_f16(
        qp: *const c_void, kp: *const c_void, vp: *const c_void, qn: *const c_void, kn: *const c_void,
        qo: *mut c_void, go: *mut c_void, kc: *mut c_void, vc: *mut c_void,
        b: i32, max_seq: i32, pos: i32, nqh: i32, nkvh: i32, hd: i32, rdim: i32, theta: f32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_qwen35_gqa_decode_gated_batch_f16(
        q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void,
        b: i32, max_seq: i32, seq_len: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvlink_allreduce_ll8b_f16(
        local_buf_f16: *mut c_void, local_inbox_ll8b: *mut u64, peer_inboxes_ll8b: *mut *mut u64,
        step_seq: u32, num_elems: i32, rank: i32, world_size: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_conv1d_silu_prefill_f16(
        qkv_in: *const c_void, conv_state: *mut c_void, conv_w: *const c_void, qkv_out: *mut c_void,
        s: i32, c: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_delta_rule_prefill_smem64k_f16(
        qkv_out: *const c_void, z_buf: *const c_void, dec: *const f32, beta: *const f32,
        norm_w: *const c_void, state_f32: *mut f32, out_f16: *mut c_void,
        s: i32, nkh: i32, nvh: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
        q: *const c_void, g: *const c_void, kc: *const c_void, vc: *const c_void, out: *mut c_void,
        s: i32, pos_offset: i32, nqh: i32, nkvh: i32, hd: i32, scale: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvlink_allreduce_p2p128_f16(
        local_src: *const c_void, local_dst: *mut c_void,
        peer_s0: *const *mut c_void, peer_s1: *const *mut c_void,
        local_flags: *mut u32, peer_flags: *const *mut u32, peer_done_flags: *const *mut u32,
        step_seq: u32, num_elems: i32, rank: i32, world_size: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_argmax_batch_f16(
        logits: *const c_void, b: i32, n: i32, out_ids: *mut i32, out_vals: *mut f32, stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
fn f32_to_f16_u16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007fffff) >> 13;
    if exp <= 0 { return sign; }
    if exp >= 31 { return sign | 0x7c00; }
    sign | ((exp as u16) << 10) | (mant as u16)
}
#[cfg(feature = "cuda")]
fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

#[cfg(feature = "cuda")]
struct TensorLoc { file: PathBuf, data_start: u64, nbytes: usize }

#[cfg(feature = "cuda")]
fn index_dir(dir: &Path) -> Result<HashMap<String, TensorLoc>, String> {
    use crate::safetensors::SafetensorsIndex;
    let mut map = HashMap::new();
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    for sp in shards {
        let sf = SafetensorsIndex::from_file(&sp)?;
        for (name, meta) in sf.tensors {
            map.insert(name, TensorLoc {
                file: sp.clone(),
                data_start: meta.data_start as u64,
                nbytes: (meta.data_end - meta.data_start) as usize,
            });
        }
    }
    Ok(map)
}

#[cfg(feature = "cuda")]
fn read_bytes(loc: &TensorLoc) -> Result<Vec<u8>, String> {
    let mut f = File::open(&loc.file).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(loc.data_start)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; loc.nbytes];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

#[cfg(feature = "cuda")]
fn read_f32_scalar(map: &HashMap<String, TensorLoc>, key: &str) -> f32 {
    map.get(key).and_then(|loc| read_bytes(loc).ok()).filter(|b| b.len() >= 4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(1.0)
}

#[cfg(feature = "cuda")]
fn slice_cols(buf: &[u8], rows: usize, row_bytes: usize, col_off: usize, shard_row_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * shard_row_bytes);
    for r in 0..rows {
        let base = r * row_bytes + col_off;
        out.extend_from_slice(&buf[base..base + shard_row_bytes]);
    }
    out
}

#[cfg(feature = "cuda")]
fn bf16_bytes_to_f16(bf16: &[u8]) -> Vec<u8> {
    let mut f16 = vec![0u8; bf16.len()];
    for i in 0..(bf16.len() / 2) {
        let b = u16::from_le_bytes([bf16[2*i], bf16[2*i+1]]);
        let h = f32_to_f16_u16(bf16_to_f32(b)).to_le_bytes();
        f16[2*i] = h[0]; f16[2*i+1] = h[1];
    }
    f16
}

#[cfg(feature = "cuda")]
fn bf16_bytes_to_f32(bf16: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bf16.len() * 2);
    for i in 0..(bf16.len() / 2) {
        let b = u16::from_le_bytes([bf16[2*i], bf16[2*i+1]]);
        out.extend_from_slice(&bf16_to_f32(b).to_le_bytes());
    }
    out
}

#[cfg(feature = "cuda")]
fn upload_on(dev: i32, bytes: &[u8], st: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        v100_sm70_set_device(dev);
        if v100_sm70_malloc(&mut ptr, bytes.len()) != 0 { return Err(format!("GPU{} malloc {}B fail", dev, bytes.len())); }
        if v100_sm70_memcpy_h2d(ptr, bytes.as_ptr() as *const c_void, bytes.len(), st) != 0 { return Err("H2D fail".into()); }
    }
    allocs.push(ptr);
    Ok(ptr)
}

#[cfg(feature = "cuda")]
fn alloc_zero_on(dev: i32, bytes: usize, st: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let z = vec![0u8; bytes];
    unsafe {
        v100_sm70_set_device(dev);
        if v100_sm70_malloc(&mut ptr, bytes) != 0 { return Err(format!("GPU{} malloc {}B fail", dev, bytes)); }
        if v100_sm70_memcpy_h2d(ptr, z.as_ptr() as *const c_void, bytes, st) != 0 { return Err("H2D zero fail".into()); }
    }
    allocs.push(ptr);
    Ok(ptr)
}

#[cfg(feature = "cuda")]
struct Fp8W { w: *mut c_void, scale: f32 }
#[cfg(feature = "cuda")]
struct Nvfp4W { w: *mut c_void, s8: *mut c_void, s2: f32 }
#[cfg(feature = "cuda")]
struct GqaShard {
    q_proj: Fp8W, k_proj: Fp8W, v_proj: Fp8W, o_proj: Fp8W,
    q_norm: *mut c_void, k_norm: *mut c_void,
    k_cache: *mut c_void, v_cache: *mut c_void,
}
#[cfg(feature = "cuda")]
struct GdnShard {
    in_qkv: Fp8W, in_z: Fp8W, out_proj: Fp8W,
    conv_w: *mut c_void, w_a: *mut c_void, w_b: *mut c_void,
    a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void,
    conv_state: *mut c_void, ssm_state: *mut f32,
}
#[cfg(feature = "cuda")]
enum MixerShard { Gqa(GqaShard), Gdn(GdnShard) }
#[cfg(feature = "cuda")]
struct LayerShard { in_norm: *mut c_void, post_norm: *mut c_void, mixer: MixerShard, gate: Nvfp4W, up: Nvfp4W, down: Nvfp4W }

#[cfg(feature = "cuda")]
struct GpuRank {
    dev: i32, stream: *mut c_void, allocs: Vec<*mut c_void>, layers: Vec<LayerShard>,
    final_norm: *mut c_void, lm_head: Nvfp4W,
    hidden: *mut c_void, norm_out: *mut c_void, delta: *mut c_void,
    q_proj_buf: *mut c_void, k_proj_buf: *mut c_void, v_proj_buf: *mut c_void,
    q_buf: *mut c_void, gate_attn_buf: *mut c_void, attn_out_buf: *mut c_void,
    qkv_in_buf: *mut c_void, qkv_out_buf: *mut c_void, z_buf: *mut c_void,
    decay_buf: *mut f32, beta_buf: *mut f32,
    gate_buf: *mut c_void, up_buf: *mut c_void, swiglu_buf: *mut c_void,
    logits_dev: *mut c_void, argmax_ids: *mut i32, argmax_vals: *mut f32,
    inbox: *mut u64, d_peers: *mut *mut u64, w_scratch: *mut c_void, p2p_s0: *mut c_void, p2p_s1: *mut c_void, d_p2p_s0: *const *mut c_void, d_p2p_s1: *const *mut c_void, p2p_fl: *mut u32, d_p2p_fl: *const *mut u32, d_p2p_done: *const *mut u32,
}

#[cfg(feature = "cuda")]
fn run_island_batch(model_dir: &str, island_id: usize, gpu_base: i32, sync_bar: Option<Arc<Barrier>>) -> Result<Vec<(i32, f64, f64, String)>, String> {
    use crate::tokenizer::BpeTokenizer;
    const TP: usize = 4;
    const MAX_M: usize = 256;
    const MAX_PP: usize = 2048;
    const MAX_SEQ: usize = 128;
    let dir = Path::new(model_dir);
    let tok = BpeTokenizer::from_tokenizer_json_file(&dir.join("tokenizer.json"))?;
    let prompt = "<|im_start|>user\n대한민국의 수도는 어디인가요? 한 문장으로 간단히 답해주세요.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    let prompt_ids = tok.encode(prompt);

    let map = index_dir(dir)?;
    let emb_loc = map.get("model.language_model.embed_tokens.weight").ok_or("embed_tokens 없음")?;
    let mut emb_file = File::open(&emb_loc.file).map_err(|e| e.to_string())?;

    let t_load = Instant::now();
    let mut results: Vec<(i32, f64, f64, String)> = Vec::new();
    unsafe {
        for a in 0..TP as i32 {
            for b in 0..TP as i32 {
                if a != b && v100_sm70_enable_peer_access(gpu_base + a, gpu_base + b) != 0 {
                    return Err(format!("P2P {}->{} fail", gpu_base + a, gpu_base + b));
                }
            }
        }
        let mut streams = [std::ptr::null_mut(); TP];
        let mut allocs: [Vec<*mut c_void>; TP] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut inboxes: [*mut u64; TP] = [std::ptr::null_mut(); TP];
        let inbox_bytes = 1024 * 1024;
        for r in 0..TP {
            let dev = gpu_base + r as i32;
            v100_sm70_set_device(dev);
            v100_sm70_stream_create(&mut streams[r]);
            inboxes[r] = alloc_zero_on(dev, inbox_bytes, streams[r], &mut allocs[r])? as *mut u64;
        }
        let mut d_peers: [*mut *mut u64; TP] = [std::ptr::null_mut(); TP];
        let peer_bytes = std::slice::from_raw_parts(inboxes.as_ptr() as *const u8, TP * std::mem::size_of::<*mut u64>());
        for r in 0..TP {
            d_peers[r] = upload_on(gpu_base + r as i32, peer_bytes, streams[r], &mut allocs[r])? as *mut *mut u64;
        }
        let p2p_buf_bytes = MAX_PP * 5120 * 2;
        let mut p2p_s0: [*mut c_void; TP] = [std::ptr::null_mut(); TP];
        let mut p2p_s1: [*mut c_void; TP] = [std::ptr::null_mut(); TP];
        let mut p2p_fl: [*mut u32; TP] = [std::ptr::null_mut(); TP];
        let mut p2p_done_ptrs: [*mut u32; TP] = [std::ptr::null_mut(); TP];
        for r in 0..TP {
            let dev = gpu_base + r as i32;
            p2p_s0[r] = alloc_zero_on(dev, p2p_buf_bytes, streams[r], &mut allocs[r])?;
            p2p_s1[r] = alloc_zero_on(dev, p2p_buf_bytes, streams[r], &mut allocs[r])?;
            p2p_fl[r] = alloc_zero_on(dev, 16, streams[r], &mut allocs[r])? as *mut u32;
            p2p_done_ptrs[r] = p2p_fl[r].add(2);
        }
        let mut d_p2p_s0: [*const *mut c_void; TP] = [std::ptr::null(); TP];
        let mut d_p2p_s1: [*const *mut c_void; TP] = [std::ptr::null(); TP];
        let mut d_p2p_fl: [*const *mut u32; TP] = [std::ptr::null(); TP];
        let mut d_p2p_done: [*const *mut u32; TP] = [std::ptr::null(); TP];
        let s0_b = std::slice::from_raw_parts(p2p_s0.as_ptr() as *const u8, TP * std::mem::size_of::<*mut c_void>());
        let s1_b = std::slice::from_raw_parts(p2p_s1.as_ptr() as *const u8, TP * std::mem::size_of::<*mut c_void>());
        let fl_b = std::slice::from_raw_parts(p2p_fl.as_ptr() as *const u8, TP * std::mem::size_of::<*mut u32>());
        let dn_b = std::slice::from_raw_parts(p2p_done_ptrs.as_ptr() as *const u8, TP * std::mem::size_of::<*mut u32>());
        for r in 0..TP {
            let dev = gpu_base + r as i32;
            d_p2p_s0[r] = upload_on(dev, s0_b, streams[r], &mut allocs[r])? as *const *mut c_void;
            d_p2p_s1[r] = upload_on(dev, s1_b, streams[r], &mut allocs[r])? as *const *mut c_void;
            d_p2p_fl[r] = upload_on(dev, fl_b, streams[r], &mut allocs[r])? as *const *mut u32;
            d_p2p_done[r] = upload_on(dev, dn_b, streams[r], &mut allocs[r])? as *const *mut u32;
        }

        let mut per_gpu_layers: [Vec<LayerShard>; TP] = [Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64)];
        let conv_st_bytes = MAX_M * 2560 * 3 * 2;
        let ssm_st_bytes = MAX_M * 12 * 128 * 128 * 4;
        let kv_bytes = MAX_M * MAX_SEQ * 1 * 256 * 2;

        for l in 0..64usize {
            let pfx = format!("model.language_model.layers.{}", l);
            let in_norm_f16 = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.input_layernorm.weight", pfx)).unwrap())?);
            let post_norm_f16 = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.post_attention_layernorm.weight", pfx)).unwrap())?);
            let mut mixers: [Option<MixerShard>; TP] = [None, None, None, None];
            if l % 4 == 3 {
                let q_w = read_bytes(map.get(&format!("{}.self_attn.q_proj.weight", pfx)).unwrap())?;
                let q_s = read_f32_scalar(&map, &format!("{}.self_attn.q_proj.weight_scale", pfx));
                let k_w = read_bytes(map.get(&format!("{}.self_attn.k_proj.weight", pfx)).unwrap())?;
                let k_s = read_f32_scalar(&map, &format!("{}.self_attn.k_proj.weight_scale", pfx));
                let v_w = read_bytes(map.get(&format!("{}.self_attn.v_proj.weight", pfx)).unwrap())?;
                let v_s = read_f32_scalar(&map, &format!("{}.self_attn.v_proj.weight_scale", pfx));
                let o_w = read_bytes(map.get(&format!("{}.self_attn.o_proj.weight", pfx)).unwrap())?;
                let o_s = read_f32_scalar(&map, &format!("{}.self_attn.o_proj.weight_scale", pfx));
                let qn = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.self_attn.q_norm.weight", pfx)).unwrap())?);
                let kn = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.self_attn.k_norm.weight", pfx)).unwrap())?);
                for r in 0..TP {
                    let dev = gpu_base + r as i32;
                    let qs = &q_w[r * 3072 * 5120..(r + 1) * 3072 * 5120];
                    let ks = &k_w[r * 256 * 5120..(r + 1) * 256 * 5120];
                    let vs = &v_w[r * 256 * 5120..(r + 1) * 256 * 5120];
                    let os = slice_cols(&o_w, 5120, 6144, r * 1536, 1536);
                    mixers[r] = Some(MixerShard::Gqa(GqaShard {
                        q_proj: Fp8W { w: upload_on(dev, qs, streams[r], &mut allocs[r])?, scale: q_s },
                        k_proj: Fp8W { w: upload_on(dev, ks, streams[r], &mut allocs[r])?, scale: k_s },
                        v_proj: Fp8W { w: upload_on(dev, vs, streams[r], &mut allocs[r])?, scale: v_s },
                        o_proj: Fp8W { w: upload_on(dev, &os, streams[r], &mut allocs[r])?, scale: o_s },
                        q_norm: upload_on(dev, &qn, streams[r], &mut allocs[r])?,
                        k_norm: upload_on(dev, &kn, streams[r], &mut allocs[r])?,
                        k_cache: alloc_zero_on(dev, kv_bytes, streams[r], &mut allocs[r])?,
                        v_cache: alloc_zero_on(dev, kv_bytes, streams[r], &mut allocs[r])?,
                    }));
                }
            } else {
                let qkv_w = read_bytes(map.get(&format!("{}.linear_attn.in_proj_qkv.weight", pfx)).unwrap())?;
                let qkv_s = read_f32_scalar(&map, &format!("{}.linear_attn.in_proj_qkv.weight_scale", pfx));
                let z_w = read_bytes(map.get(&format!("{}.linear_attn.in_proj_z.weight", pfx)).unwrap())?;
                let z_s = read_f32_scalar(&map, &format!("{}.linear_attn.in_proj_z.weight_scale", pfx));
                let o_w = read_bytes(map.get(&format!("{}.linear_attn.out_proj.weight", pfx)).unwrap())?;
                let o_s = read_f32_scalar(&map, &format!("{}.linear_attn.out_proj.weight_scale", pfx));
                let cw = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.linear_attn.conv1d.weight", pfx)).unwrap())?);
                let wa = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.linear_attn.in_proj_a.weight", pfx)).unwrap())?);
                let wb = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.linear_attn.in_proj_b.weight", pfx)).unwrap())?);
                let al = bf16_bytes_to_f32(&read_bytes(map.get(&format!("{}.linear_attn.A_log", pfx)).unwrap())?);
                let dt = bf16_bytes_to_f32(&read_bytes(map.get(&format!("{}.linear_attn.dt_bias", pfx)).unwrap())?);
                let nw = bf16_bytes_to_f16(&read_bytes(map.get(&format!("{}.linear_attn.norm.weight", pfx)).unwrap())?);
                for r in 0..TP {
                    let dev = gpu_base + r as i32;
                    let mut qkv_sh = Vec::with_capacity(2560 * 5120);
                    qkv_sh.extend_from_slice(&qkv_w[r * 512 * 5120..(r + 1) * 512 * 5120]);
                    qkv_sh.extend_from_slice(&qkv_w[(2048 + r * 512) * 5120..(2048 + (r + 1) * 512) * 5120]);
                    qkv_sh.extend_from_slice(&qkv_w[(4096 + r * 1536) * 5120..(4096 + (r + 1) * 1536) * 5120]);
                    let mut cw_sh = Vec::with_capacity(2560 * 8);
                    cw_sh.extend_from_slice(&cw[r * 512 * 8..(r + 1) * 512 * 8]);
                    cw_sh.extend_from_slice(&cw[(2048 + r * 512) * 8..(2048 + (r + 1) * 512) * 8]);
                    cw_sh.extend_from_slice(&cw[(4096 + r * 1536) * 8..(4096 + (r + 1) * 1536) * 8]);
                    let zs = &z_w[r * 1536 * 5120..(r + 1) * 1536 * 5120];
                    let os = slice_cols(&o_w, 5120, 6144, r * 1536, 1536);
                    mixers[r] = Some(MixerShard::Gdn(GdnShard {
                        in_qkv: Fp8W { w: upload_on(dev, &qkv_sh, streams[r], &mut allocs[r])?, scale: qkv_s },
                        in_z: Fp8W { w: upload_on(dev, zs, streams[r], &mut allocs[r])?, scale: z_s },
                        out_proj: Fp8W { w: upload_on(dev, &os, streams[r], &mut allocs[r])?, scale: o_s },
                        conv_w: upload_on(dev, &cw_sh, streams[r], &mut allocs[r])?,
                        w_a: upload_on(dev, &wa[r * 12 * 5120 * 2..(r + 1) * 12 * 5120 * 2], streams[r], &mut allocs[r])?,
                        w_b: upload_on(dev, &wb[r * 12 * 5120 * 2..(r + 1) * 12 * 5120 * 2], streams[r], &mut allocs[r])?,
                        a_log: upload_on(dev, &al[r * 12 * 4..(r + 1) * 12 * 4], streams[r], &mut allocs[r])? as *mut f32,
                        dt_bias: upload_on(dev, &dt[r * 12 * 4..(r + 1) * 12 * 4], streams[r], &mut allocs[r])? as *mut f32,
                        norm_w: upload_on(dev, &nw, streams[r], &mut allocs[r])?,
                        conv_state: alloc_zero_on(dev, conv_st_bytes, streams[r], &mut allocs[r])?,
                        ssm_state: alloc_zero_on(dev, ssm_st_bytes, streams[r], &mut allocs[r])? as *mut f32,
                    }));
                }
            }
            let gw = read_bytes(map.get(&format!("{}.mlp.gate_proj.weight", pfx)).unwrap())?;
            let gs = read_bytes(map.get(&format!("{}.mlp.gate_proj.weight_scale", pfx)).unwrap())?;
            let gs2 = read_f32_scalar(&map, &format!("{}.mlp.gate_proj.weight_scale_2", pfx));
            let uw = read_bytes(map.get(&format!("{}.mlp.up_proj.weight", pfx)).unwrap())?;
            let us = read_bytes(map.get(&format!("{}.mlp.up_proj.weight_scale", pfx)).unwrap())?;
            let us2 = read_f32_scalar(&map, &format!("{}.mlp.up_proj.weight_scale_2", pfx));
            let dw = read_bytes(map.get(&format!("{}.mlp.down_proj.weight", pfx)).unwrap())?;
            let ds = read_bytes(map.get(&format!("{}.mlp.down_proj.weight_scale", pfx)).unwrap())?;
            let ds2 = read_f32_scalar(&map, &format!("{}.mlp.down_proj.weight_scale_2", pfx));
            for r in 0..TP {
                let dev = gpu_base + r as i32;
                let dw_sh = slice_cols(&dw, 5120, 8704, r * 2176, 2176);
                let ds_sh = slice_cols(&ds, 5120, 1088, r * 272, 272);
                per_gpu_layers[r].push(LayerShard {
                    in_norm: upload_on(dev, &in_norm_f16, streams[r], &mut allocs[r])?,
                    post_norm: upload_on(dev, &post_norm_f16, streams[r], &mut allocs[r])?,
                    mixer: mixers[r].take().unwrap(),
                    gate: Nvfp4W {
                        w: upload_on(dev, &gw[r * 4352 * 2560..(r + 1) * 4352 * 2560], streams[r], &mut allocs[r])?,
                        s8: upload_on(dev, &gs[r * 4352 * 320..(r + 1) * 4352 * 320], streams[r], &mut allocs[r])?,
                        s2: gs2,
                    },
                    up: Nvfp4W {
                        w: upload_on(dev, &uw[r * 4352 * 2560..(r + 1) * 4352 * 2560], streams[r], &mut allocs[r])?,
                        s8: upload_on(dev, &us[r * 4352 * 320..(r + 1) * 4352 * 320], streams[r], &mut allocs[r])?,
                        s2: us2,
                    },
                    down: Nvfp4W {
                        w: upload_on(dev, &dw_sh, streams[r], &mut allocs[r])?,
                        s8: upload_on(dev, &ds_sh, streams[r], &mut allocs[r])?,
                        s2: ds2,
                    },
                });
            }
        }

        let fn_f16 = bf16_bytes_to_f16(&read_bytes(map.get("model.language_model.norm.weight").unwrap())?);
        let lm_w = read_bytes(map.get("lm_head.weight").unwrap())?;
        let lm_s = read_bytes(map.get("lm_head.weight_scale").unwrap())?;
        let lm_s2 = read_f32_scalar(&map, "lm_head.weight_scale_2");
        let vocab_sh = 248320 / TP;

        let mut gpus: Vec<GpuRank> = Vec::with_capacity(TP);
        for r in 0..TP {
            let dev = gpu_base + r as i32;
            let st = streams[r];
            let al = &mut allocs[r];
            let final_norm = upload_on(dev, &fn_f16, st, al)?;
            let lm_head = Nvfp4W {
                w: upload_on(dev, &lm_w[r * vocab_sh * 2560..(r + 1) * vocab_sh * 2560], st, al)?,
                s8: upload_on(dev, &lm_s[r * vocab_sh * 320..(r + 1) * vocab_sh * 320], st, al)?,
                s2: lm_s2,
            };
            let hidden = alloc_zero_on(dev, MAX_PP * 5120 * 2, st, al)?;
            let norm_out = alloc_zero_on(dev, MAX_PP * 5120 * 2, st, al)?;
            let delta = alloc_zero_on(dev, MAX_PP * 5120 * 2, st, al)?;
            let q_proj_buf = alloc_zero_on(dev, MAX_PP * 3072 * 2, st, al)?;
            let k_proj_buf = alloc_zero_on(dev, MAX_PP * 256 * 2, st, al)?;
            let v_proj_buf = alloc_zero_on(dev, MAX_PP * 256 * 2, st, al)?;
            let q_buf = alloc_zero_on(dev, MAX_PP * 1536 * 2, st, al)?;
            let gate_attn_buf = alloc_zero_on(dev, MAX_PP * 1536 * 2, st, al)?;
            let attn_out_buf = alloc_zero_on(dev, MAX_PP * 1536 * 2, st, al)?;
            let qkv_in_buf = alloc_zero_on(dev, MAX_PP * 2560 * 2, st, al)?;
            let qkv_out_buf = alloc_zero_on(dev, MAX_PP * 2560 * 2, st, al)?;
            let z_buf = alloc_zero_on(dev, MAX_PP * 1536 * 2, st, al)?;
            let decay_buf = alloc_zero_on(dev, MAX_PP * 12 * 4, st, al)? as *mut f32;
            let beta_buf = alloc_zero_on(dev, MAX_PP * 12 * 4, st, al)? as *mut f32;
            let gate_buf = alloc_zero_on(dev, MAX_PP * 4352 * 2, st, al)?;
            let up_buf = alloc_zero_on(dev, MAX_PP * 4352 * 2, st, al)?;
            let swiglu_buf = alloc_zero_on(dev, MAX_PP * 4352 * 2, st, al)?;
            let logits_dev = alloc_zero_on(dev, MAX_M * vocab_sh * 2, st, al)?;
            let argmax_ids = alloc_zero_on(dev, MAX_M * 4, st, al)? as *mut i32;
            let argmax_vals = alloc_zero_on(dev, MAX_M * 4, st, al)? as *mut f32;
            let w_scratch = alloc_zero_on(dev, vocab_sh * 5120 * 2, st, al)?;
            v100_sm70_set_device(dev);
            v100_sm70_stream_sync(st);
            gpus.push(GpuRank {
                dev, stream: st, allocs: std::mem::take(al), layers: std::mem::take(&mut per_gpu_layers[r]),
                final_norm, lm_head, hidden, norm_out, delta, q_proj_buf, k_proj_buf, v_proj_buf,
                q_buf, gate_attn_buf, attn_out_buf, qkv_in_buf, qkv_out_buf, z_buf, decay_buf, beta_buf,
                gate_buf, up_buf, swiglu_buf, logits_dev, argmax_ids, argmax_vals, inbox: inboxes[r], d_peers: d_peers[r], w_scratch, p2p_s0: p2p_s0[r], p2p_s1: p2p_s1[r], d_p2p_s0: d_p2p_s0[r], d_p2p_s1: d_p2p_s1[r], p2p_fl: p2p_fl[r], d_p2p_fl: d_p2p_fl[r], d_p2p_done: d_p2p_done[r],
            });
        }
        println!("[Island {} GPU {}~{}] 64층 + MAX_M={} 상태 적재 완료 ({:.2}s)", island_id, gpu_base, gpu_base + 3, MAX_M, t_load.elapsed().as_secs_f64());

        let mut step_seq: u32 = 1;
        let mut row_bf16 = vec![0u8; 5120 * 2];
        let null_scr: *mut c_void = std::ptr::null_mut();

        let mut step_batch = |m_bs: i32, tok_id_broadcast: i32, pos: i32, need_logits: bool| -> Result<i32, String> {
            let off = emb_loc.data_start + (tok_id_broadcast as u64) * 5120 * 2;
            emb_file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            emb_file.read_exact(&mut row_bf16).map_err(|e| e.to_string())?;
            let row_f16 = bf16_bytes_to_f16(&row_bf16);
            let mut batch_h = Vec::with_capacity((m_bs as usize) * 5120 * 2);
            for _ in 0..m_bs { batch_h.extend_from_slice(&row_f16); }
            for g in &gpus {
                v100_sm70_set_device(g.dev);
                v100_sm70_memcpy_h2d(g.hidden, batch_h.as_ptr() as *const c_void, batch_h.len(), g.stream);
            }
            for l in 0..64usize {
                let seq_attn = step_seq; step_seq += 1;
                let seq_mlp = step_seq; step_seq += 1;
                for (r, g) in gpus.iter().enumerate() {
                    v100_sm70_set_device(g.dev);
                    let lp = &g.layers[l];
                    let prev_d = if l == 0 { std::ptr::null() } else { g.delta as *const c_void };
                    v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, prev_d, lp.in_norm, g.norm_out, m_bs, 5120, 1e-6, g.stream);
                    match &lp.mixer {
                        MixerShard::Gqa(q) => {
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.q_proj.w as *const u8, q.q_proj.scale, g.w_scratch, g.q_proj_buf, m_bs, 3072, 5120, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.k_proj.w as *const u8, q.k_proj.scale, g.w_scratch, g.k_proj_buf, m_bs, 256, 5120, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.v_proj.w as *const u8, q.v_proj.scale, g.w_scratch, g.v_proj_buf, m_bs, 256, 5120, g.stream);
                            v100_sm70_qwen35_gqa_prep_kv_batch_f16(
                                g.q_proj_buf, g.k_proj_buf, g.v_proj_buf, q.q_norm, q.k_norm,
                                g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache,
                                m_bs, MAX_SEQ as i32, pos, 6, 1, 256, 64, 10_000_000.0, 1e-6, g.stream,
                            );
                            v100_sm70_qwen35_gqa_decode_gated_batch_f16(
                                g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache, g.attn_out_buf,
                                m_bs, MAX_SEQ as i32, pos + 1, 6, 1, 256, 0.0625, g.stream,
                            );
                            let p_dst = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_fp8_batch_linear_f16(g.attn_out_buf, q.o_proj.w as *const u8, q.o_proj.scale, g.w_scratch, p_dst, m_bs, 5120, 1536, g.stream);
                        }
                        MixerShard::Gdn(d) => {
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, d.in_qkv.w as *const u8, d.in_qkv.scale, g.w_scratch, g.qkv_in_buf, m_bs, 2560, 5120, g.stream);
                            v100_sm70_gdn_conv1d_silu_batch_f16(g.qkv_in_buf, d.conv_state, d.conv_w, g.qkv_out_buf, m_bs, 2560, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, d.in_z.w as *const u8, d.in_z.scale, g.w_scratch, g.z_buf, m_bs, 1536, 5120, g.stream);
                            v100_sm70_gdn_ab_batch_f16(g.norm_out, d.w_a, d.w_b, d.a_log, d.dt_bias, g.decay_buf, g.beta_buf, m_bs, 12, 5120, g.stream);
                            v100_sm70_gdn_delta_rule_gated_norm_batch_f16(
                                g.qkv_out_buf, g.z_buf, g.decay_buf, g.beta_buf, d.norm_w, d.ssm_state, g.attn_out_buf, m_bs, 4, 12, g.stream,
                            );
                            let p_dst = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_fp8_batch_linear_f16(g.attn_out_buf, d.out_proj.w as *const u8, d.out_proj.scale, g.w_scratch, p_dst, m_bs, 5120, 1536, g.stream);
                        }
                    }
                    let p_src = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvlink_allreduce_p2p128_f16(p_src, g.delta, g.d_p2p_s0, g.d_p2p_s1, g.p2p_fl, g.d_p2p_fl, g.d_p2p_done, seq_attn, m_bs * 5120, r as i32, TP as i32, g.stream);
                }
                for (r, g) in gpus.iter().enumerate() {
                    v100_sm70_set_device(g.dev);
                    let lp = &g.layers[l];
                    v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, lp.post_norm, g.norm_out, m_bs, 5120, 1e-6, g.stream);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(g.norm_out, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, g.w_scratch, g.gate_buf, m_bs, 4352, 5120, g.stream);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(g.norm_out, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, g.w_scratch, g.up_buf, m_bs, 4352, 5120, g.stream);
                    v100_sm70_swiglu_f16(g.gate_buf, g.up_buf, g.swiglu_buf, m_bs * 4352, g.stream);
                    let p_dst = if (seq_mlp & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvfp4_f8scale_batch_linear_f16(g.swiglu_buf, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, g.w_scratch, p_dst, m_bs, 5120, 4352, g.stream);
                    let p_src = if (seq_mlp & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvlink_allreduce_p2p128_f16(p_src, g.delta, g.d_p2p_s0, g.d_p2p_s1, g.p2p_fl, g.d_p2p_fl, g.d_p2p_done, seq_mlp, m_bs * 5120, r as i32, TP as i32, g.stream);
                }
            }
            for g in &gpus {
                v100_sm70_set_device(g.dev);
                v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, g.final_norm, g.norm_out, m_bs, 5120, 1e-6, g.stream);
            }
            if !need_logits {
                for g in &gpus { v100_sm70_set_device(g.dev); v100_sm70_stream_sync(g.stream); }
                return Ok(0);
            }
            for g in &gpus {
                v100_sm70_set_device(g.dev);
                v100_sm70_nvfp4_f8scale_batch_linear_f16(g.norm_out, g.lm_head.w as *const u8, g.lm_head.s8 as *const u8, g.lm_head.s2, g.w_scratch, g.logits_dev, m_bs, vocab_sh as i32, 5120, g.stream);
                v100_sm70_argmax_batch_f16(g.logits_dev, m_bs, vocab_sh as i32, g.argmax_ids, g.argmax_vals, g.stream);
            }
            let mut best0_id = 0i32; let mut best0_val = f32::NEG_INFINITY;
            for (r, g) in gpus.iter().enumerate() {
                let mut lid = 0i32; let mut lval = 0.0f32;
                v100_sm70_set_device(g.dev);
                v100_sm70_memcpy_d2h(&mut lid as *mut i32 as *mut c_void, g.argmax_ids as *const c_void, 4, g.stream);
                v100_sm70_memcpy_d2h(&mut lval as *mut f32 as *mut c_void, g.argmax_vals as *const c_void, 4, g.stream);
                v100_sm70_stream_sync(g.stream);
                if lval.is_finite() && lval > best0_val { best0_val = lval; best0_id = lid + (r * vocab_sh) as i32; }
            }
            Ok(best0_id)
        };

        let zero_conv_all = vec![0u8; conv_st_bytes];
        let zero_ssm_all = vec![0u8; ssm_st_bytes];

        for &m_bs in &[64i32, 128i32, 256i32] {
            // Reset GDN states so seq0 generates exact Korean answer for every M!
            for g in &gpus {
                v100_sm70_set_device(g.dev);
                for lp in &g.layers {
                    if let MixerShard::Gdn(d) = &lp.mixer {
                        v100_sm70_memcpy_h2d(d.conv_state, zero_conv_all.as_ptr() as *const c_void, (m_bs as usize) * 2560 * 3 * 2, g.stream);
                        v100_sm70_memcpy_h2d(d.ssm_state as *mut c_void, zero_ssm_all.as_ptr() as *const c_void, (m_bs as usize) * 12 * 128 * 128 * 4, g.stream);
                    }
                }
                v100_sm70_stream_sync(g.stream);
            }
            // Prefill prompt tokens (28 tokens)
            let mut next_tok = 0i32;
            for (i, &tid) in prompt_ids.iter().enumerate() {
                next_tok = step_batch(m_bs, tid, i as i32, i + 1 == prompt_ids.len())?;
            }
            if let Some(ref bar) = sync_bar { bar.wait(); }
            let mut gen0 = vec![next_tok];
            let dec_steps = 10usize;
            let t_dec = Instant::now();
            let mut pos = prompt_ids.len() as i32;
            for _ in 0..dec_steps {
                next_tok = step_batch(m_bs, next_tok, pos, true)?;
                pos += 1;
                if next_tok != 248044 && next_tok != 248046 && gen0.len() < 12 {
                    gen0.push(next_tok);
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let ms_step = (dec_s * 1000.0) / (dec_steps as f64);
            let tps = ((m_bs as usize) * dec_steps) as f64 / dec_s.max(1e-6);
            let ans = tok.decode(&gen0, true).trim().to_string();
            println!("  [Island {} | 4xV100 TP4 E2E] M={:3}: {:6.2} ms/step -> {:7.1} tok/s | seq0='{}'", island_id, m_bs, ms_step, tps, ans);
            results.push((m_bs, ms_step, tps, ans));
        }

        // === Dedicated 64-layer Sequence Prefill (chunk=512/1024, 64KB SMEM GDN + Causal GQA) ===
        let mut prefill_chunk = |s_len: i32, pos_offset: i32| {
            for l in 0..64usize {
                let seq_attn = step_seq; step_seq += 1;
                let seq_mlp = step_seq; step_seq += 1;
                for (r, g) in gpus.iter().enumerate() {
                    v100_sm70_set_device(g.dev);
                    let lp = &g.layers[l];
                    let prev_d = if l == 0 { std::ptr::null() } else { g.delta as *const c_void };
                    v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, prev_d, lp.in_norm, g.norm_out, s_len, 5120, 1e-6, g.stream);
                    match &lp.mixer {
                        MixerShard::Gqa(q) => {
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.q_proj.w as *const u8, q.q_proj.scale, g.w_scratch, g.q_proj_buf, s_len, 3072, 5120, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.k_proj.w as *const u8, q.k_proj.scale, g.w_scratch, g.k_proj_buf, s_len, 256, 5120, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, q.v_proj.w as *const u8, q.v_proj.scale, g.w_scratch, g.v_proj_buf, s_len, 256, 5120, g.stream);
                            v100_sm70_qwen35_gqa_prep_kv_batch_f16(
                                g.q_proj_buf, g.k_proj_buf, g.v_proj_buf, q.q_norm, q.k_norm,
                                g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache,
                                s_len, 1, 0, 6, 1, 256, 64, 10_000_000.0, 1e-6, g.stream,
                            );
                            v100_sm70_qwen35_gqa_prefill_causal_gated_f16(
                                g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache, g.attn_out_buf,
                                s_len, pos_offset, 6, 1, 256, 0.0625, g.stream,
                            );
                            let p_dst = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_fp8_batch_linear_f16(g.attn_out_buf, q.o_proj.w as *const u8, q.o_proj.scale, g.w_scratch, p_dst, s_len, 5120, 1536, g.stream);
                        }
                        MixerShard::Gdn(d) => {
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, d.in_qkv.w as *const u8, d.in_qkv.scale, g.w_scratch, g.qkv_in_buf, s_len, 2560, 5120, g.stream);
                            v100_sm70_gdn_conv1d_silu_prefill_f16(g.qkv_in_buf, d.conv_state, d.conv_w, g.qkv_out_buf, s_len, 2560, g.stream);
                            v100_sm70_fp8_batch_linear_f16(g.norm_out, d.in_z.w as *const u8, d.in_z.scale, g.w_scratch, g.z_buf, s_len, 1536, 5120, g.stream);
                            v100_sm70_gdn_ab_batch_f16(g.norm_out, d.w_a, d.w_b, d.a_log, d.dt_bias, g.decay_buf, g.beta_buf, s_len, 12, 5120, g.stream);
                            v100_sm70_gdn_delta_rule_prefill_smem64k_f16(
                                g.qkv_out_buf, g.z_buf, g.decay_buf, g.beta_buf, d.norm_w, d.ssm_state, g.attn_out_buf, s_len, 4, 12, g.stream,
                            );
                            let p_dst = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_fp8_batch_linear_f16(g.attn_out_buf, d.out_proj.w as *const u8, d.out_proj.scale, g.w_scratch, p_dst, s_len, 5120, 1536, g.stream);
                        }
                    }
                    let p_src = if (seq_attn & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvlink_allreduce_p2p128_f16(p_src, g.delta, g.d_p2p_s0, g.d_p2p_s1, g.p2p_fl, g.d_p2p_fl, g.d_p2p_done, seq_attn, s_len * 5120, r as i32, TP as i32, g.stream);
                }
                for (r, g) in gpus.iter().enumerate() {
                    v100_sm70_set_device(g.dev);
                    let lp = &g.layers[l];
                    v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, lp.post_norm, g.norm_out, s_len, 5120, 1e-6, g.stream);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(g.norm_out, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, g.w_scratch, g.gate_buf, s_len, 4352, 5120, g.stream);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(g.norm_out, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, g.w_scratch, g.up_buf, s_len, 4352, 5120, g.stream);
                    v100_sm70_swiglu_f16(g.gate_buf, g.up_buf, g.swiglu_buf, s_len * 4352, g.stream);
                    let p_dst = if (seq_mlp & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvfp4_f8scale_batch_linear_f16(g.swiglu_buf, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, g.w_scratch, p_dst, s_len, 5120, 4352, g.stream);
                    let p_src = if (seq_mlp & 1) == 0 { g.p2p_s0 } else { g.p2p_s1 }; v100_sm70_nvlink_allreduce_p2p128_f16(p_src, g.delta, g.d_p2p_s0, g.d_p2p_s1, g.p2p_fl, g.d_p2p_fl, g.d_p2p_done, seq_mlp, s_len * 5120, r as i32, TP as i32, g.stream);
                }
            }
            for g in &gpus {
                v100_sm70_set_device(g.dev);
                v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, g.final_norm, g.norm_out, s_len, 5120, 1e-6, g.stream);
                v100_sm70_stream_sync(g.stream);
            }
        };
        for &(pp_len, ch) in &[(512usize, 512i32), (2048usize, 2048i32), (4096usize, 2048i32)] {
            let chunks = pp_len / (ch as usize);
            if let Some(ref bar) = sync_bar { bar.wait(); }
            let t_pp = Instant::now();
            for c_idx in 0..chunks {
                prefill_chunk(ch, (c_idx as i32) * ch);
            }
            let pp_s = t_pp.elapsed().as_secs_f64();
            let pp_ms = pp_s * 1000.0;
            let pp_tps = (pp_len as f64) / pp_s.max(1e-6);
            println!("  [Island {} | 4xV100 TP4 FastPrefill] pp{:4} (ch={:4}): {:7.1} ms TTFT -> {:7.1} tok/s", island_id, pp_len, ch, pp_ms, pp_tps);
        }
        for g in &gpus {
            v100_sm70_set_device(g.dev);
            for &p in &g.allocs { v100_sm70_free(p); }
            v100_sm70_stream_destroy(g.stream);
        }
    }
    Ok(results)
}

#[cfg(feature = "cuda")]
pub fn run_q27_tp4_batch_bench(model_dir: &str, dp2: bool) -> Result<(), String> {
    if !dp2 {
        println!("=== [4xV100 1섬 TP4] 실제 27B 64층(48 GDN + 16 GQA) 대량 병렬 E2E 실측 ===");
        let _ = run_island_batch(model_dir, 0, 0, None)?;
        return Ok(());
    }
    println!("=== [8xV100 2섬 DP2xTP4 (GPU 0~7 동시)] 실제 27B 64층 대량 병렬 E2E 실측 ===");
    let bar = Arc::new(Barrier::new(2));
    let dir0 = model_dir.to_string();
    let dir1 = model_dir.to_string();
    let b0 = bar.clone();
    let b1 = bar.clone();
    let h0 = std::thread::spawn(move || run_island_batch(&dir0, 0, 0, Some(b0)));
    let h1 = std::thread::spawn(move || run_island_batch(&dir1, 1, 4, Some(b1)));
    let r0 = h0.join().map_err(|_| "island0 panic".to_string())??;
    let r1 = h1.join().map_err(|_| "island1 panic".to_string())??;
    println!("\n=== [8xV100 2섬 합산 실측 결과 (허수 0%, 8장 동시 가동)] ===");
    for i in 0..r0.len() {
        let m = r0[i].0;
        let tot_tps = r0[i].2 + r1[i].2;
        println!("  M={:3}/섬 (총 {:3}동시): Island0 {:6.1} + Island1 {:6.1} = **{:7.1} tok/s** (2섬 8장 실측)", m, m * 2, r0[i].2, r1[i].2, tot_tps);
    }
    Ok(())
}
