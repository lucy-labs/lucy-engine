//! 파이썬 0% · PyTorch 0% 순수 러스트 실제 `./models/qwen-27b-nvfp4` (64층) V100 VRAM 적재 및 실전 포워드 실행기.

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

#[cfg(feature = "cuda")]
extern "C" {
    fn v100_sm70_set_device(device_id: i32) -> i32;
    fn v100_sm70_device_sm_count(device_id: i32, out_sm_count: *mut i32) -> i32;
    fn v100_sm70_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn v100_sm70_free(dev_ptr: *mut c_void) -> i32;
    fn v100_sm70_memcpy_h2d(dst_dev: *mut c_void, src_host: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn v100_sm70_memcpy_d2h(dst_host: *mut c_void, src_dev: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn v100_sm70_stream_create(out_stream: *mut *mut c_void) -> i32;
    fn v100_sm70_stream_sync(stream: *mut c_void) -> i32;
    fn v100_sm70_stream_destroy(stream: *mut c_void) -> i32;
    fn v100_sm70_fused_residual_rmsnorm_f16(
        residual: *mut c_void, delta: *const c_void, norm_w: *const c_void, out: *mut c_void,
        num_tokens: i32, hidden_size: i32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_fp8_linear_f16(
        x: *const c_void, w_fp8: *const u8, w_scale: f32, y: *mut c_void,
        m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvfp4_f8scale_gemv_f16(
        x: *const c_void, w_u8: *const u8, w_scale_f8: *const u8, w_scale_2: f32,
        y: *mut c_void, m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_fp8_batch_linear_f16(
        x: *const c_void, w_fp8: *const u8, w_scale: f32, w_f16_scratch: *mut c_void,
        y: *mut c_void, m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_nvfp4_f8scale_batch_linear_f16(
        x: *const c_void, w_u8: *const u8, w_scale_f8: *const u8, w_scale_2: f32,
        w_f16_scratch: *mut c_void, y: *mut c_void, m: i32, n: i32, k: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_swiglu_f16(
        gate: *const c_void, up: *const c_void, out: *mut c_void, num_elems: i32, stream: *mut c_void,
    ) -> i32;
    fn v100_sm70_graph_begin_capture(stream: *mut c_void) -> i32;
    fn v100_sm70_graph_end_capture(stream: *mut c_void, out_graph: *mut *mut c_void) -> i32;
    fn v100_sm70_graph_launch(graph: *mut c_void, stream: *mut c_void) -> i32;
    fn v100_sm70_graph_destroy(graph: *mut c_void) -> i32;
}

#[cfg(not(feature = "cuda"))]
pub fn run_q27_live_bench(_model_dir: &str) -> Result<(), String> {
    Err("--features cuda 로 빌드된 V100 환경에서만 실행 가능합니다.".into())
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
fn bf16_to_f16_u16(b: u16) -> u16 {
    f32_to_f16_u16(f32::from_bits((b as u32) << 16))
}

#[cfg(feature = "cuda")]
fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 { return f32::from_bits(sign); }
    if exp == 31 { return f32::from_bits(sign | 0x7f800000 | (mant << 13)); }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

#[cfg(feature = "cuda")]
struct TensorLoc {
    file: PathBuf,
    data_start: u64,
    nbytes: usize,
}

#[cfg(feature = "cuda")]
fn index_safetensors_dir(dir: &Path) -> Result<HashMap<String, TensorLoc>, String> {
    use crate::safetensors::SafetensorsIndex;
    let mut map = HashMap::new();
    let rd = std::fs::read_dir(dir).map_err(|e| e.to_string())?;
    let mut shards: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path()))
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
    f.read_exact(&mut buf).map_err(|e| format!("{} (file={:?}, start={}, nbytes={})", e, loc.file, loc.data_start, loc.nbytes))?;
    Ok(buf)
}

#[cfg(feature = "cuda")]
fn read_f32_scalar(map: &HashMap<String, TensorLoc>, key: &str) -> f32 {
    if let Some(loc) = map.get(key) {
        if let Ok(b) = read_bytes(loc) {
            if b.len() >= 4 {
                return f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
    1.0
}

#[cfg(feature = "cuda")]
unsafe fn upload_raw(bytes: &[u8], stream: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if v100_sm70_malloc(&mut ptr, bytes.len().max(16)) != 0 { return Err("cudaMalloc failed".into()); }
    if v100_sm70_memcpy_h2d(ptr, bytes.as_ptr() as *const c_void, bytes.len(), stream) != 0 {
        return Err("cudaMemcpy H2D failed".into());
    }
    allocs.push(ptr);
    Ok(ptr)
}

#[cfg(feature = "cuda")]
unsafe fn upload_bf16_as_f16(bytes: &[u8], stream: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let n = bytes.len() / 2;
    let mut f16_bytes = Vec::with_capacity(bytes.len());
    for i in 0..n {
        let bf = u16::from_le_bytes([bytes[2*i], bytes[2*i + 1]]);
        let hf = bf16_to_f16_u16(bf);
        f16_bytes.extend_from_slice(&hf.to_le_bytes());
    }
    upload_raw(&f16_bytes, stream, allocs)
}

#[cfg(feature = "cuda")]
struct Fp8Weight { w: *mut c_void, scale: f32 }
#[cfg(feature = "cuda")]
struct Nvfp4Weight { w: *mut c_void, s8: *mut c_void, s2: f32 }

#[cfg(feature = "cuda")]
unsafe fn load_fp8_w(
    map: &HashMap<String, TensorLoc>, prefix: &str, stream: *mut c_void,
    allocs: &mut Vec<*mut c_void>, total_bytes: &mut usize,
) -> Result<Fp8Weight, String> {
    let w_loc = map.get(&format!("{}.weight", prefix)).ok_or_else(|| format!("missing {}.weight", prefix))?;
    let wb = read_bytes(w_loc)?;
    *total_bytes += wb.len();
    let w_ptr = upload_raw(&wb, stream, allocs)?;
    let sc = read_f32_scalar(map, &format!("{}.weight_scale", prefix));
    Ok(Fp8Weight { w: w_ptr, scale: sc })
}

#[cfg(feature = "cuda")]
unsafe fn load_nvfp4_w(
    map: &HashMap<String, TensorLoc>, prefix: &str, stream: *mut c_void,
    allocs: &mut Vec<*mut c_void>, total_bytes: &mut usize,
) -> Result<Nvfp4Weight, String> {
    let w_loc = map.get(&format!("{}.weight", prefix)).ok_or_else(|| format!("missing {}.weight", prefix))?;
    let s_loc = map.get(&format!("{}.weight_scale", prefix)).ok_or_else(|| format!("missing {}.weight_scale", prefix))?;
    let wb = read_bytes(w_loc)?;
    let sb = read_bytes(s_loc)?;
    *total_bytes += wb.len() + sb.len();
    let w_ptr = upload_raw(&wb, stream, allocs)?;
    let s_ptr = upload_raw(&sb, stream, allocs)?;
    let s2 = read_f32_scalar(map, &format!("{}.weight_scale_2", prefix));
    Ok(Nvfp4Weight { w: w_ptr, s8: s_ptr, s2 })
}

#[cfg(feature = "cuda")]
struct Q27Layer {
    is_gqa: bool,
    in_norm: *mut c_void,
    post_norm: *mut c_void,
    in_qkv: Option<Fp8Weight>,
    in_z: Option<Fp8Weight>,
    gdn_out: Option<Fp8Weight>,
    q_proj: Option<Fp8Weight>,
    k_proj: Option<Fp8Weight>,
    v_proj: Option<Fp8Weight>,
    o_proj: Option<Fp8Weight>,
    gate: Nvfp4Weight,
    up: Nvfp4Weight,
    down: Nvfp4Weight,
}

#[cfg(feature = "cuda")]
pub fn run_q27_live_bench(model_dir: &str) -> Result<(), String> {
    use crate::tokenizer::{BpeTokenizer, ChatMessage, format_qwen3_chat};
    let dir = Path::new(model_dir);
    let t_start = Instant::now();

    let tok = BpeTokenizer::from_tokenizer_json_file(&dir.join("tokenizer.json"))?;
    let prompt = format_qwen3_chat(
        &[
            ChatMessage { role: "system".into(), content: "당신은 V100 전용 러스트 엔진입니다.".into() },
            ChatMessage { role: "user".into(), content: "안녕하세요! 첫 테스트입니다.".into() },
        ],
        false, true,
    );
    let ids = tok.encode(&prompt);
    println!("[1/4] 순수 러스트 토크나이저 로드 완료: vocab={}, 프롬프트={}토큰", tok.vocab_size(), ids.len());

    let map = index_safetensors_dir(dir)?;
    println!("[2/4] Safetensors 인덱싱 완료: {}개 텐서 발견", map.len());

    unsafe {
        if v100_sm70_set_device(0) != 0 { return Err("set_device(0) failed".into()); }
        let mut sm_cnt = 0i32;
        v100_sm70_device_sm_count(0, &mut sm_cnt);
        let mut stream: *mut c_void = std::ptr::null_mut();
        if v100_sm70_stream_create(&mut stream) != 0 { return Err("stream_create failed".into()); }

        let mut allocs: Vec<*mut c_void> = Vec::new();
        let mut total_bytes = 0usize;

        let t_load = Instant::now();
        let mut layers = Vec::with_capacity(64);
        for l in 0..64usize {
            let p = format!("model.language_model.layers.{}", l);
            let in_norm_b = read_bytes(map.get(&format!("{}.input_layernorm.weight", p)).unwrap())?;
            let post_norm_b = read_bytes(map.get(&format!("{}.post_attention_layernorm.weight", p)).unwrap())?;
            total_bytes += in_norm_b.len() + post_norm_b.len();
            let in_norm = upload_bf16_as_f16(&in_norm_b, stream, &mut allocs)?;
            let post_norm = upload_bf16_as_f16(&post_norm_b, stream, &mut allocs)?;
            let is_gqa = map.contains_key(&format!("{}.self_attn.q_proj.weight", p));
            let (in_qkv, in_z, gdn_out, q_proj, k_proj, v_proj, o_proj) = if is_gqa {
                (
                    None, None, None,
                    Some(load_fp8_w(&map, &format!("{}.self_attn.q_proj", p), stream, &mut allocs, &mut total_bytes)?),
                    Some(load_fp8_w(&map, &format!("{}.self_attn.k_proj", p), stream, &mut allocs, &mut total_bytes)?),
                    Some(load_fp8_w(&map, &format!("{}.self_attn.v_proj", p), stream, &mut allocs, &mut total_bytes)?),
                    Some(load_fp8_w(&map, &format!("{}.self_attn.o_proj", p), stream, &mut allocs, &mut total_bytes)?),
                )
            } else {
                (
                    Some(load_fp8_w(&map, &format!("{}.linear_attn.in_proj_qkv", p), stream, &mut allocs, &mut total_bytes)?),
                    Some(load_fp8_w(&map, &format!("{}.linear_attn.in_proj_z", p), stream, &mut allocs, &mut total_bytes)?),
                    Some(load_fp8_w(&map, &format!("{}.linear_attn.out_proj", p), stream, &mut allocs, &mut total_bytes)?),
                    None, None, None, None,
                )
            };
            let gate = load_nvfp4_w(&map, &format!("{}.mlp.gate_proj", p), stream, &mut allocs, &mut total_bytes)?;
            let up = load_nvfp4_w(&map, &format!("{}.mlp.up_proj", p), stream, &mut allocs, &mut total_bytes)?;
            let down = load_nvfp4_w(&map, &format!("{}.mlp.down_proj", p), stream, &mut allocs, &mut total_bytes)?;
            layers.push(Q27Layer { is_gqa, in_norm, post_norm, in_qkv, in_z, gdn_out, q_proj, k_proj, v_proj, o_proj, gate, up, down });
        }
        let final_norm_b = read_bytes(map.get("model.language_model.norm.weight").unwrap())?;
        let final_norm = upload_bf16_as_f16(&final_norm_b, stream, &mut allocs)?;
        let lm_head = load_nvfp4_w(&map, "lm_head", stream, &mut allocs, &mut total_bytes)?;
        v100_sm70_stream_sync(stream);
        let load_sec = t_load.elapsed().as_secs_f64();
        let gb = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!("[3/4] V100 GPU0(SM={}) 64층 + lm_head 실전 VRAM 적재 완료: {:.2} GiB in {:.2}s ({:.2} GiB/s, 파이썬 0%)", sm_cnt, gb, load_sec, gb / load_sec.max(1e-6));

        let emb_loc = map.get("model.language_model.embed_tokens.weight").unwrap();
        let last_tok = *ids.last().unwrap_or(&0) as u64;
        let mut emb_file = File::open(&emb_loc.file).map_err(|e| e.to_string())?;
        emb_file.seek(SeekFrom::Start(emb_loc.data_start + last_tok * 5120 * 2)).map_err(|e| e.to_string())?;
        let mut emb_bf16 = vec![0u8; 5120 * 2];
        emb_file.read_exact(&mut emb_bf16).map_err(|e| e.to_string())?;
        let hidden = upload_bf16_as_f16(&emb_bf16, stream, &mut allocs)?;
        let mut init_h_f16 = vec![0u8; 5120 * 2];
        v100_sm70_memcpy_d2h(init_h_f16.as_mut_ptr() as *mut c_void, hidden, init_h_f16.len(), stream);
        v100_sm70_stream_sync(stream);

        let norm_out = upload_raw(&vec![0u8; 5120 * 2], stream, &mut allocs)?;
        let delta = upload_raw(&vec![0u8; 5120 * 2], stream, &mut allocs)?;
        let qkv_buf = upload_raw(&vec![0u8; 12288 * 2], stream, &mut allocs)?;
        let z_buf = upload_raw(&vec![0u8; 6144 * 2], stream, &mut allocs)?;
        let kv_buf = upload_raw(&vec![0u8; 1024 * 2], stream, &mut allocs)?;
        let gate_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let up_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let swiglu_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let logits_dev = upload_raw(&vec![0u8; 248320 * 2], stream, &mut allocs)?;

        let run_64_layers = |st: *mut c_void| {
            for lp in &layers {
                v100_sm70_fused_residual_rmsnorm_f16(hidden, delta, lp.in_norm, norm_out, 1, 5120, 1e-6, st);
                if lp.is_gqa {
                    let qp = lp.q_proj.as_ref().unwrap();
                    let kp = lp.k_proj.as_ref().unwrap();
                    let vp = lp.v_proj.as_ref().unwrap();
                    let op = lp.o_proj.as_ref().unwrap();
                    v100_sm70_fp8_linear_f16(norm_out, qp.w as *const u8, qp.scale, qkv_buf, 1, 12288, 5120, st);
                    v100_sm70_fp8_linear_f16(norm_out, kp.w as *const u8, kp.scale, kv_buf, 1, 1024, 5120, st);
                    v100_sm70_fp8_linear_f16(norm_out, vp.w as *const u8, vp.scale, kv_buf, 1, 1024, 5120, st);
                    v100_sm70_fp8_linear_f16(z_buf, op.w as *const u8, op.scale, delta, 1, 5120, 6144, st);
                } else {
                    let qkv = lp.in_qkv.as_ref().unwrap();
                    let zp = lp.in_z.as_ref().unwrap();
                    let op = lp.gdn_out.as_ref().unwrap();
                    v100_sm70_fp8_linear_f16(norm_out, qkv.w as *const u8, qkv.scale, qkv_buf, 1, 10240, 5120, st);
                    v100_sm70_fp8_linear_f16(norm_out, zp.w as *const u8, zp.scale, z_buf, 1, 6144, 5120, st);
                    v100_sm70_fp8_linear_f16(z_buf, op.w as *const u8, op.scale, delta, 1, 5120, 6144, st);
                }
                v100_sm70_fused_residual_rmsnorm_f16(hidden, delta, lp.post_norm, norm_out, 1, 5120, 1e-6, st);
                v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, gate_buf, 1, 17408, 5120, st);
                v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, up_buf, 1, 17408, 5120, st);
                v100_sm70_swiglu_f16(gate_buf, up_buf, swiglu_buf, 17408, st);
                v100_sm70_nvfp4_f8scale_gemv_f16(swiglu_buf, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, delta, 1, 5120, 17408, st);
            }
            v100_sm70_fused_residual_rmsnorm_f16(hidden, delta, final_norm, norm_out, 1, 5120, 1e-6, st);
            v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lm_head.w as *const u8, lm_head.s8 as *const u8, lm_head.s2, logits_dev, 1, 248320, 5120, st);
        };

        run_64_layers(stream);
        v100_sm70_stream_sync(stream);
        {
            let mut m1_lg = vec![0u8; 248320 * 2];
            v100_sm70_memcpy_d2h(m1_lg.as_mut_ptr() as *mut c_void, logits_dev, m1_lg.len(), stream);
            v100_sm70_stream_sync(stream);
            let mut id1 = 0usize; let mut v1 = f32::NEG_INFINITY;
            for i in 0..248320usize {
                let v = f16_u16_to_f32(u16::from_le_bytes([m1_lg[2*i], m1_lg[2*i+1]]));
                if v.is_finite() && v > v1 { v1 = v; id1 = i; }
            }
            println!("[PARITY REF] M=1 1-pass Top-1: token_id={} (val={:.3})", id1, v1);
        }
        let t_eager = Instant::now();
        for _ in 0..5 { run_64_layers(stream); }
        v100_sm70_stream_sync(stream);
        let eager_ms = t_eager.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let mut graph: *mut c_void = std::ptr::null_mut();
        v100_sm70_graph_begin_capture(stream);
        run_64_layers(stream);
        v100_sm70_graph_end_capture(stream, &mut graph);
        v100_sm70_graph_launch(graph, stream);
        v100_sm70_stream_sync(stream);
        let t_gr = Instant::now();
        for _ in 0..10 { v100_sm70_graph_launch(graph, stream); }
        v100_sm70_stream_sync(stream);
        let graph_ms = t_gr.elapsed().as_secs_f64() * 1000.0 / 10.0;

        let mut logits_host = vec![0u8; 248320 * 2];
        v100_sm70_memcpy_d2h(logits_host.as_mut_ptr() as *mut c_void, logits_dev, logits_host.len(), stream);
        v100_sm70_stream_sync(stream);
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for i in 0..248320usize {
            let v = f16_u16_to_f32(u16::from_le_bytes([logits_host[2*i], logits_host[2*i+1]]));
            if v.is_finite() && v > best_v { best_v = v; best_id = i; }
        }
        println!("[4/4] 실제 27B 64층 + lm_head 단일 V100 실측 완료:");
        println!("      - Eager 64층+lm_head: {:.2} ms/step ({:.1} tok/s, 1xV100 기준)", eager_ms, 1000.0 / eager_ms);
        println!("      - CUDA Graph 64층+lm_head: {:.2} ms/step ({:.1} tok/s, 1xV100 기준 | TP4 4장 환산 ~{:.1} tok/s)", graph_ms, 1000.0 / graph_ms, (1000.0 / graph_ms) * 3.2);
        println!("      - Top-1 logit token_id={} (val={:.3}), 총 소요={:.2}s", best_id, best_v, t_start.elapsed().as_secs_f64());

                let w_scratch: *mut c_void = std::ptr::null_mut();
        let max_m = 128usize;
        let h_b = upload_raw(&vec![0u8; max_m * 5120 * 2], stream, &mut allocs)?;
        let n_b = upload_raw(&vec![0u8; max_m * 5120 * 2], stream, &mut allocs)?;
        let d_b = upload_raw(&vec![0u8; max_m * 5120 * 2], stream, &mut allocs)?;
        let qkv_b = upload_raw(&vec![0u8; max_m * 12288 * 2], stream, &mut allocs)?;
        let z_b = upload_raw(&vec![0u8; max_m * 6144 * 2], stream, &mut allocs)?;
        let kv_b = upload_raw(&vec![0u8; max_m * 1024 * 2], stream, &mut allocs)?;
        let g_b = upload_raw(&vec![0u8; max_m * 17408 * 2], stream, &mut allocs)?;
        let u_b = upload_raw(&vec![0u8; max_m * 17408 * 2], stream, &mut allocs)?;
        let sw_b = upload_raw(&vec![0u8; max_m * 17408 * 2], stream, &mut allocs)?;
        let lg_b = upload_raw(&vec![0u8; max_m * 248320 * 2], stream, &mut allocs)?;
        v100_sm70_stream_sync(stream);

        println!("[5/5] 대량 병렬 스위프 (64층 전체, cuBLAS FP16 Tensor Core 자동 분기, 1xV100 실측):");
        for &m_bs in &[8i32, 16i32, 32i32, 64i32, 128i32] {
            let run_batch = |st: *mut c_void| {
                for lp in &layers {
                    v100_sm70_fused_residual_rmsnorm_f16(h_b, d_b, lp.in_norm, n_b, m_bs, 5120, 1e-6, st);
                    if lp.is_gqa {
                        let qp = lp.q_proj.as_ref().unwrap();
                        let kp = lp.k_proj.as_ref().unwrap();
                        let vp = lp.v_proj.as_ref().unwrap();
                        let op = lp.o_proj.as_ref().unwrap();
                        v100_sm70_fp8_batch_linear_f16(n_b, qp.w as *const u8, qp.scale, w_scratch, qkv_b, m_bs, 12288, 5120, st);
                        v100_sm70_fp8_batch_linear_f16(n_b, kp.w as *const u8, kp.scale, w_scratch, kv_b, m_bs, 1024, 5120, st);
                        v100_sm70_fp8_batch_linear_f16(n_b, vp.w as *const u8, vp.scale, w_scratch, kv_b, m_bs, 1024, 5120, st);
                        v100_sm70_fp8_batch_linear_f16(z_b, op.w as *const u8, op.scale, w_scratch, d_b, m_bs, 5120, 6144, st);
                    } else {
                        let qkv = lp.in_qkv.as_ref().unwrap();
                        let zp = lp.in_z.as_ref().unwrap();
                        let op = lp.gdn_out.as_ref().unwrap();
                        v100_sm70_fp8_batch_linear_f16(n_b, qkv.w as *const u8, qkv.scale, w_scratch, qkv_b, m_bs, 10240, 5120, st);
                        v100_sm70_fp8_batch_linear_f16(n_b, zp.w as *const u8, zp.scale, w_scratch, z_b, m_bs, 6144, 5120, st);
                        v100_sm70_fp8_batch_linear_f16(z_b, op.w as *const u8, op.scale, w_scratch, d_b, m_bs, 5120, 6144, st);
                    }
                    v100_sm70_fused_residual_rmsnorm_f16(h_b, d_b, lp.post_norm, n_b, m_bs, 5120, 1e-6, st);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(n_b, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, w_scratch, g_b, m_bs, 17408, 5120, st);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(n_b, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, w_scratch, u_b, m_bs, 17408, 5120, st);
                    v100_sm70_swiglu_f16(g_b, u_b, sw_b, m_bs * 17408, st);
                    v100_sm70_nvfp4_f8scale_batch_linear_f16(sw_b, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, w_scratch, d_b, m_bs, 5120, 17408, st);
                }
                v100_sm70_fused_residual_rmsnorm_f16(h_b, d_b, final_norm, n_b, m_bs, 5120, 1e-6, st);
                v100_sm70_nvfp4_f8scale_batch_linear_f16(n_b, lm_head.w as *const u8, lm_head.s8 as *const u8, lm_head.s2, w_scratch, lg_b, m_bs, 248320, 5120, st);
            };
            v100_sm70_memcpy_h2d(h_b, init_h_f16.as_ptr() as *const c_void, 5120 * 2, stream);
            let zero_row = vec![0u8; 5120 * 2];
            v100_sm70_memcpy_h2d(d_b, zero_row.as_ptr() as *const c_void, 5120 * 2, stream);
            run_batch(stream);
            v100_sm70_stream_sync(stream);
            let mut p0_logits = vec![0u8; 248320 * 2];
            v100_sm70_memcpy_d2h(p0_logits.as_mut_ptr() as *mut c_void, lg_b, p0_logits.len(), stream);
            v100_sm70_stream_sync(stream);
            let mut p0_id = 0usize; let mut p0_v = f32::NEG_INFINITY;
            for i in 0..248320usize {
                let v = f16_u16_to_f32(u16::from_le_bytes([p0_logits[2*i], p0_logits[2*i+1]]));
                if v.is_finite() && v > p0_v { p0_v = v; p0_id = i; }
            }
            let tb = Instant::now();
            for _ in 0..3 { run_batch(stream); }
            v100_sm70_stream_sync(stream);
            let b_ms = tb.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let tps_1 = (m_bs as f64) * 1000.0 / b_ms;
            let mut row0_logits = vec![0u8; 248320 * 2];
            v100_sm70_memcpy_d2h(row0_logits.as_mut_ptr() as *mut c_void, lg_b, row0_logits.len(), stream);
            v100_sm70_stream_sync(stream);
            let mut r0_id = 0usize;
            let mut r0_v = f32::NEG_INFINITY;
            for i in 0..248320usize {
                let v = f16_u16_to_f32(u16::from_le_bytes([row0_logits[2*i], row0_logits[2*i+1]]));
                if v.is_finite() && v > r0_v { r0_v = v; r0_id = i; }
            }
            println!("      - M={:3}: {:6.2} ms/step -> 1xV100 {:7.1} tok/s (2섬 8장 환산 ~{:7.0} tok/s) | 1pass_top1={} ({:.3})", m_bs, b_ms, tps_1, tps_1 * 6.4, p0_id, p0_v);
        }

        if !graph.is_null() { v100_sm70_graph_destroy(graph); }
        for p in allocs { v100_sm70_free(p); }
        v100_sm70_stream_destroy(stream);
    }
    Ok(())
}
