//! 파이썬 0% 순수 러스트 + SM70 CUDA 실제 4장 NVLink TP4 (GPU 0~3) Qwen3.8-27B E2E 한국어 생성기.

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
use std::time::Instant;

#[cfg(not(feature = "cuda"))]
pub fn run_q27_tp4_generate(_model_dir: &str, _max_new_tokens: usize) -> Result<(), String> {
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
    fn v100_sm70_fp8_linear_f16(
        x: *const c_void, w_fp8: *const u8, w_scale: f32, y: *mut c_void,
        m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvfp4_f8scale_gemv_f16(
        x: *const c_void, w_u8: *const u8, w_scale_f8: *const u8, w_scale_2: f32,
        y: *mut c_void, m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_swiglu_f16(
        gate: *const c_void, up: *const c_void, out: *mut c_void, num_elems: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_fused_residual_rmsnorm_plus1_f16(
        hidden: *mut c_void, delta: *const c_void, weight: *const c_void, out: *mut c_void,
        num_tokens: i32, hidden_size: i32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_conv1d_silu_step_f16(
        qkv_in: *const c_void, conv_state: *mut c_void, conv_w: *const c_void, qkv_out: *mut c_void,
        channels: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_ab_step_f16(
        x: *const c_void, w_a: *const c_void, w_b: *const c_void, a_log: *const f32, dt_bias: *const f32,
        decay_exp_out: *mut f32, beta_out: *mut f32, num_v_heads: i32, hidden_size: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_gdn_delta_rule_gated_norm_step_f16(
        qkv_out: *const c_void, z_buf: *const c_void, decay_exp_buf: *const f32, beta_buf: *const f32,
        norm_w: *const c_void, state_f32: *mut f32, out_f16: *mut c_void,
        num_k_heads: i32, num_v_heads: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_qwen35_gqa_prep_kv_step_f16(
        q_proj_out: *const c_void, k_proj_out: *const c_void, v_proj_out: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void, q_out: *mut c_void, gate_out: *mut c_void,
        k_cache: *mut c_void, v_cache: *mut c_void, pos: i32, num_q_heads: i32, num_kv_heads: i32,
        head_dim: i32, rotary_dim: i32, rope_theta: f32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_qwen35_gqa_decode_gated_f16(
        q_in: *const c_void, gate_in: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        attn_out: *mut c_void, seq_len: i32, num_q_heads: i32, num_kv_heads: i32,
        head_dim: i32, scale: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvlink_allreduce_ll8b_f16(
        local_buf_f16: *mut c_void, local_inbox_ll8b: *mut u64, peer_inboxes_ll8b: *mut *mut u64,
        step_seq: u32, num_elems: i32, rank: i32, world_size: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_argmax_f16(
        logits_f16: *const c_void, n: i32, out_id: *mut i32, out_val: *mut f32, stream: *mut c_void,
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
    dev: i32,
    stream: *mut c_void,
    allocs: Vec<*mut c_void>,
    layers: Vec<LayerShard>,
    final_norm: *mut c_void,
    lm_head: Nvfp4W,
    hidden: *mut c_void, norm_out: *mut c_void, delta: *mut c_void,
    q_proj_buf: *mut c_void, k_proj_buf: *mut c_void, v_proj_buf: *mut c_void,
    q_buf: *mut c_void, gate_attn_buf: *mut c_void, attn_out_buf: *mut c_void,
    qkv_in_buf: *mut c_void, qkv_out_buf: *mut c_void, z_buf: *mut c_void,
    decay_buf: *mut f32, beta_buf: *mut f32,
    gate_buf: *mut c_void, up_buf: *mut c_void, swiglu_buf: *mut c_void,
    logits_dev: *mut c_void, argmax_id: *mut i32, argmax_val: *mut f32,
    inbox: *mut u64, d_peers: *mut *mut u64,
}

#[cfg(feature = "cuda")]
unsafe impl Send for GpuRank {}
#[cfg(feature = "cuda")]
unsafe impl Sync for GpuRank {}

#[cfg(feature = "cuda")]
pub fn run_q27_tp4_generate(model_dir: &str, max_new_tokens: usize) -> Result<(), String> {
    use crate::tokenizer::BpeTokenizer;
    const TP: usize = 4;
    let dir = Path::new(model_dir);
    let tok = BpeTokenizer::from_tokenizer_json_file(&dir.join("tokenizer.json"))?;
    let prompt = "<|im_start|>user\nV100 GPU 4장으로 27B 언어 모델을 병렬 추론할 때의 장점을 한국어로 3문장으로 설명해주세요.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    let prompt_ids = tok.encode(prompt);
    println!("[TP4 1/4] 4xV100 NVLink TP4 시작 (GPU 0~3), 프롬프트 {}토큰", prompt_ids.len());

    let map = index_dir(dir)?;
    let emb_loc = map.get("model.language_model.embed_tokens.weight").ok_or("embed_tokens 없음")?;
    let mut emb_file = File::open(&emb_loc.file).map_err(|e| e.to_string())?;

    let t_load = Instant::now();
    unsafe {
        for a in 0..TP as i32 {
            for b in 0..TP as i32 {
                if a != b && v100_sm70_enable_peer_access(a, b) != 0 {
                    return Err(format!("P2P {}->{} fail", a, b));
                }
            }
        }
        let mut streams = [std::ptr::null_mut(); TP];
        let mut allocs: [Vec<*mut c_void>; TP] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut inboxes: [*mut u64; TP] = [std::ptr::null_mut(); TP];
        let inbox_bytes = 2 * TP * (5120 / 2) * 8;
        let zero_inbox = vec![0u8; inbox_bytes];
        for r in 0..TP {
            v100_sm70_set_device(r as i32);
            v100_sm70_stream_create(&mut streams[r]);
            inboxes[r] = upload_on(r as i32, &zero_inbox, streams[r], &mut allocs[r])? as *mut u64;
        }
        let mut d_peers: [*mut *mut u64; TP] = [std::ptr::null_mut(); TP];
        let peer_bytes = std::slice::from_raw_parts(inboxes.as_ptr() as *const u8, TP * std::mem::size_of::<*mut u64>());
        for r in 0..TP {
            d_peers[r] = upload_on(r as i32, peer_bytes, streams[r], &mut allocs[r])? as *mut *mut u64;
        }

        let mut per_gpu_layers: [Vec<LayerShard>; TP] = [Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64)];
        let max_seq: usize = 512;
        let zero_conv = vec![0u8; 2560 * 3 * 2];
        let zero_ssm = vec![0u8; 12 * 128 * 128 * 4];
        let zero_kv = vec![0u8; max_seq * 1 * 256 * 2];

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
                    let qs = &q_w[r * 3072 * 5120..(r + 1) * 3072 * 5120];
                    let ks = &k_w[r * 256 * 5120..(r + 1) * 256 * 5120];
                    let vs = &v_w[r * 256 * 5120..(r + 1) * 256 * 5120];
                    let os = slice_cols(&o_w, 5120, 6144, r * 1536, 1536);
                    mixers[r] = Some(MixerShard::Gqa(GqaShard {
                        q_proj: Fp8W { w: upload_on(r as i32, qs, streams[r], &mut allocs[r])?, scale: q_s },
                        k_proj: Fp8W { w: upload_on(r as i32, ks, streams[r], &mut allocs[r])?, scale: k_s },
                        v_proj: Fp8W { w: upload_on(r as i32, vs, streams[r], &mut allocs[r])?, scale: v_s },
                        o_proj: Fp8W { w: upload_on(r as i32, &os, streams[r], &mut allocs[r])?, scale: o_s },
                        q_norm: upload_on(r as i32, &qn, streams[r], &mut allocs[r])?,
                        k_norm: upload_on(r as i32, &kn, streams[r], &mut allocs[r])?,
                        k_cache: upload_on(r as i32, &zero_kv, streams[r], &mut allocs[r])?,
                        v_cache: upload_on(r as i32, &zero_kv, streams[r], &mut allocs[r])?,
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
                        in_qkv: Fp8W { w: upload_on(r as i32, &qkv_sh, streams[r], &mut allocs[r])?, scale: qkv_s },
                        in_z: Fp8W { w: upload_on(r as i32, zs, streams[r], &mut allocs[r])?, scale: z_s },
                        out_proj: Fp8W { w: upload_on(r as i32, &os, streams[r], &mut allocs[r])?, scale: o_s },
                        conv_w: upload_on(r as i32, &cw_sh, streams[r], &mut allocs[r])?,
                        w_a: upload_on(r as i32, &wa[r * 12 * 5120 * 2..(r + 1) * 12 * 5120 * 2], streams[r], &mut allocs[r])?,
                        w_b: upload_on(r as i32, &wb[r * 12 * 5120 * 2..(r + 1) * 12 * 5120 * 2], streams[r], &mut allocs[r])?,
                        a_log: upload_on(r as i32, &al[r * 12 * 4..(r + 1) * 12 * 4], streams[r], &mut allocs[r])? as *mut f32,
                        dt_bias: upload_on(r as i32, &dt[r * 12 * 4..(r + 1) * 12 * 4], streams[r], &mut allocs[r])? as *mut f32,
                        norm_w: upload_on(r as i32, &nw, streams[r], &mut allocs[r])?,
                        conv_state: upload_on(r as i32, &zero_conv, streams[r], &mut allocs[r])?,
                        ssm_state: upload_on(r as i32, &zero_ssm, streams[r], &mut allocs[r])? as *mut f32,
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
                let dw_sh = slice_cols(&dw, 5120, 8704, r * 2176, 2176);
                let ds_sh = slice_cols(&ds, 5120, 1088, r * 272, 272);
                per_gpu_layers[r].push(LayerShard {
                    in_norm: upload_on(r as i32, &in_norm_f16, streams[r], &mut allocs[r])?,
                    post_norm: upload_on(r as i32, &post_norm_f16, streams[r], &mut allocs[r])?,
                    mixer: mixers[r].take().unwrap(),
                    gate: Nvfp4W {
                        w: upload_on(r as i32, &gw[r * 4352 * 2560..(r + 1) * 4352 * 2560], streams[r], &mut allocs[r])?,
                        s8: upload_on(r as i32, &gs[r * 4352 * 320..(r + 1) * 4352 * 320], streams[r], &mut allocs[r])?,
                        s2: gs2,
                    },
                    up: Nvfp4W {
                        w: upload_on(r as i32, &uw[r * 4352 * 2560..(r + 1) * 4352 * 2560], streams[r], &mut allocs[r])?,
                        s8: upload_on(r as i32, &us[r * 4352 * 320..(r + 1) * 4352 * 320], streams[r], &mut allocs[r])?,
                        s2: us2,
                    },
                    down: Nvfp4W {
                        w: upload_on(r as i32, &dw_sh, streams[r], &mut allocs[r])?,
                        s8: upload_on(r as i32, &ds_sh, streams[r], &mut allocs[r])?,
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
            let dev = r as i32;
            let st = streams[r];
            let al = &mut allocs[r];
            let final_norm = upload_on(dev, &fn_f16, st, al)?;
            let lm_head = Nvfp4W {
                w: upload_on(dev, &lm_w[r * vocab_sh * 2560..(r + 1) * vocab_sh * 2560], st, al)?,
                s8: upload_on(dev, &lm_s[r * vocab_sh * 320..(r + 1) * vocab_sh * 320], st, al)?,
                s2: lm_s2,
            };
            let hidden = upload_on(dev, &vec![0u8; 5120 * 2], st, al)?;
            let norm_out = upload_on(dev, &vec![0u8; 5120 * 2], st, al)?;
            let delta = upload_on(dev, &vec![0u8; 5120 * 2], st, al)?;
            let q_proj_buf = upload_on(dev, &vec![0u8; 3072 * 2], st, al)?;
            let k_proj_buf = upload_on(dev, &vec![0u8; 256 * 2], st, al)?;
            let v_proj_buf = upload_on(dev, &vec![0u8; 256 * 2], st, al)?;
            let q_buf = upload_on(dev, &vec![0u8; 1536 * 2], st, al)?;
            let gate_attn_buf = upload_on(dev, &vec![0u8; 1536 * 2], st, al)?;
            let attn_out_buf = upload_on(dev, &vec![0u8; 1536 * 2], st, al)?;
            let qkv_in_buf = upload_on(dev, &vec![0u8; 2560 * 2], st, al)?;
            let qkv_out_buf = upload_on(dev, &vec![0u8; 2560 * 2], st, al)?;
            let z_buf = upload_on(dev, &vec![0u8; 1536 * 2], st, al)?;
            let decay_buf = upload_on(dev, &vec![0u8; 12 * 4], st, al)? as *mut f32;
            let beta_buf = upload_on(dev, &vec![0u8; 12 * 4], st, al)? as *mut f32;
            let gate_buf = upload_on(dev, &vec![0u8; 4352 * 2], st, al)?;
            let up_buf = upload_on(dev, &vec![0u8; 4352 * 2], st, al)?;
            let swiglu_buf = upload_on(dev, &vec![0u8; 4352 * 2], st, al)?;
            let logits_dev = upload_on(dev, &vec![0u8; vocab_sh * 2], st, al)?;
            let argmax_id = upload_on(dev, &vec![0u8; 4], st, al)? as *mut i32;
            let argmax_val = upload_on(dev, &vec![0u8; 4], st, al)? as *mut f32;
            v100_sm70_set_device(dev);
            v100_sm70_stream_sync(st);
            gpus.push(GpuRank {
                dev, stream: st, allocs: std::mem::take(al), layers: std::mem::take(&mut per_gpu_layers[r]),
                final_norm, lm_head, hidden, norm_out, delta, q_proj_buf, k_proj_buf, v_proj_buf,
                q_buf, gate_attn_buf, attn_out_buf, qkv_in_buf, qkv_out_buf, z_buf, decay_buf, beta_buf,
                gate_buf, up_buf, swiglu_buf, logits_dev, argmax_id, argmax_val, inbox: inboxes[r], d_peers: d_peers[r],
            });
        }
        println!("[TP4 2/4] 4xV100(GPU 0~3) 64층 샤딩 적재 완료 (장당 ~4.1 GiB, 총 {:.2}s)", t_load.elapsed().as_secs_f64());

        let mut row_bf16 = vec![0u8; 5120 * 2];
        let mut step_seq: u32 = 1;

        let mut forward_one = |token_id: i32, pos: i32, need_logits: bool| -> Result<i32, String> {
            let off = emb_loc.data_start + (token_id as u64) * 5120 * 2;
            emb_file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            emb_file.read_exact(&mut row_bf16).map_err(|e| e.to_string())?;
            let row_f16 = bf16_bytes_to_f16(&row_bf16);
            let base_seq = step_seq;
            step_seq += 128;

            let mut local_res = [(0i32, f32::NEG_INFINITY); TP];
            std::thread::scope(|s| {
                let row_ref = &row_f16;
                let mut handles = Vec::with_capacity(TP);
                for (r, g) in gpus.iter().enumerate() {
                    handles.push(s.spawn(move || -> (i32, f32) {
                        v100_sm70_set_device(g.dev);
                        v100_sm70_memcpy_h2d(g.hidden, row_ref.as_ptr() as *const c_void, row_ref.len(), g.stream);
                        for l in 0..64usize {
                            let seq_attn = base_seq + (l as u32) * 2;
                            let seq_mlp = seq_attn + 1;
                            let lp = &g.layers[l];
                            let prev_d = if l == 0 { std::ptr::null() } else { g.delta as *const c_void };
                            v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, prev_d, lp.in_norm, g.norm_out, 1, 5120, 1e-6, g.stream);
                            match &lp.mixer {
                                MixerShard::Gqa(q) => {
                                    v100_sm70_fp8_linear_f16(g.norm_out, q.q_proj.w as *const u8, q.q_proj.scale, g.q_proj_buf, 1, 3072, 5120, g.stream);
                                    v100_sm70_fp8_linear_f16(g.norm_out, q.k_proj.w as *const u8, q.k_proj.scale, g.k_proj_buf, 1, 256, 5120, g.stream);
                                    v100_sm70_fp8_linear_f16(g.norm_out, q.v_proj.w as *const u8, q.v_proj.scale, g.v_proj_buf, 1, 256, 5120, g.stream);
                                    v100_sm70_qwen35_gqa_prep_kv_step_f16(
                                        g.q_proj_buf, g.k_proj_buf, g.v_proj_buf, q.q_norm, q.k_norm,
                                        g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache,
                                        pos, 6, 1, 256, 64, 10_000_000.0, 1e-6, g.stream,
                                    );
                                    v100_sm70_qwen35_gqa_decode_gated_f16(
                                        g.q_buf, g.gate_attn_buf, q.k_cache, q.v_cache, g.attn_out_buf,
                                        pos + 1, 6, 1, 256, 0.0625, g.stream,
                                    );
                                    v100_sm70_fp8_linear_f16(g.attn_out_buf, q.o_proj.w as *const u8, q.o_proj.scale, g.delta, 1, 5120, 1536, g.stream);
                                }
                                MixerShard::Gdn(d) => {
                                    v100_sm70_fp8_linear_f16(g.norm_out, d.in_qkv.w as *const u8, d.in_qkv.scale, g.qkv_in_buf, 1, 2560, 5120, g.stream);
                                    v100_sm70_gdn_conv1d_silu_step_f16(g.qkv_in_buf, d.conv_state, d.conv_w, g.qkv_out_buf, 2560, g.stream);
                                    v100_sm70_fp8_linear_f16(g.norm_out, d.in_z.w as *const u8, d.in_z.scale, g.z_buf, 1, 1536, 5120, g.stream);
                                    v100_sm70_gdn_ab_step_f16(g.norm_out, d.w_a, d.w_b, d.a_log, d.dt_bias, g.decay_buf, g.beta_buf, 12, 5120, g.stream);
                                    v100_sm70_gdn_delta_rule_gated_norm_step_f16(
                                        g.qkv_out_buf, g.z_buf, g.decay_buf, g.beta_buf, d.norm_w, d.ssm_state, g.attn_out_buf, 4, 12, g.stream,
                                    );
                                    v100_sm70_fp8_linear_f16(g.attn_out_buf, d.out_proj.w as *const u8, d.out_proj.scale, g.delta, 1, 5120, 1536, g.stream);
                                }
                            }
                            v100_sm70_nvlink_allreduce_ll8b_f16(g.delta, g.inbox, g.d_peers, seq_attn, 5120, r as i32, TP as i32, g.stream);
                            v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, lp.post_norm, g.norm_out, 1, 5120, 1e-6, g.stream);
                            v100_sm70_nvfp4_f8scale_gemv_f16(g.norm_out, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, g.gate_buf, 1, 4352, 5120, g.stream);
                            v100_sm70_nvfp4_f8scale_gemv_f16(g.norm_out, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, g.up_buf, 1, 4352, 5120, g.stream);
                            v100_sm70_swiglu_f16(g.gate_buf, g.up_buf, g.swiglu_buf, 4352, g.stream);
                            v100_sm70_nvfp4_f8scale_gemv_f16(g.swiglu_buf, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, g.delta, 1, 5120, 4352, g.stream);
                            v100_sm70_nvlink_allreduce_ll8b_f16(g.delta, g.inbox, g.d_peers, seq_mlp, 5120, r as i32, TP as i32, g.stream);
                        }
                        v100_sm70_fused_residual_rmsnorm_plus1_f16(g.hidden, g.delta, g.final_norm, g.norm_out, 1, 5120, 1e-6, g.stream);
                        if !need_logits {
                            v100_sm70_stream_sync(g.stream);
                            return (0, 0.0);
                        }
                        v100_sm70_nvfp4_f8scale_gemv_f16(g.norm_out, g.lm_head.w as *const u8, g.lm_head.s8 as *const u8, g.lm_head.s2, g.logits_dev, 1, vocab_sh as i32, 5120, g.stream);
                        v100_sm70_argmax_f16(g.logits_dev, vocab_sh as i32, g.argmax_id, g.argmax_val, g.stream);
                        let mut lid = 0i32; let mut lval = 0.0f32;
                        v100_sm70_memcpy_d2h(&mut lid as *mut i32 as *mut c_void, g.argmax_id as *const c_void, 4, g.stream);
                        v100_sm70_memcpy_d2h(&mut lval as *mut f32 as *mut c_void, g.argmax_val as *const c_void, 4, g.stream);
                        v100_sm70_stream_sync(g.stream);
                        (lid + (r * vocab_sh) as i32, lval)
                    }));
                }
                for (r, h) in handles.into_iter().enumerate() {
                    local_res[r] = h.join().unwrap();
                }
            });
            let mut best_id = 0i32; let mut best_val = f32::NEG_INFINITY;
            for &(id, v) in &local_res {
                if v.is_finite() && v > best_val { best_val = v; best_id = id; }
            }
            Ok(best_id)
        };

        let t_pre = Instant::now();
        let mut next_tok = 0i32;
        for (i, &tid) in prompt_ids.iter().enumerate() {
            next_tok = forward_one(tid, i as i32, i + 1 == prompt_ids.len())?;
        }
        println!("[TP4 3/4] 프롬프트 {}토큰 프리필 완료 ({:.1} ms), 첫 토큰 id={}", prompt_ids.len(), t_pre.elapsed().as_secs_f64() * 1000.0, next_tok);

        let mut gen_ids = vec![next_tok];
        let t_dec = Instant::now();
        let mut pos = prompt_ids.len() as i32;
        for _ in 1..max_new_tokens {
            if next_tok == 248044 || next_tok == 248046 { break; }
            next_tok = forward_one(next_tok, pos, true)?;
            pos += 1;
            if next_tok == 248044 || next_tok == 248046 { break; }
            gen_ids.push(next_tok);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let n_gen = gen_ids.len().saturating_sub(1).max(1);
        let ms_tok = (dec_s * 1000.0) / (n_gen as f64);
        let tps = (n_gen as f64) / dec_s.max(1e-6);
        println!("[TP4 4/4] 실제 4xV100 NVLink TP4 한국어 E2E 생성 완료 ({}토큰, {:.2} ms/tok = {:.1} tok/s):", gen_ids.len(), ms_tok, tps);
        println!("  >>> 답변: {}", tok.decode(&gen_ids, true).trim());

        for g in &gpus {
            v100_sm70_set_device(g.dev);
            for &p in &g.allocs { v100_sm70_free(p); }
            v100_sm70_stream_destroy(g.stream);
        }
    }
    Ok(())
}
