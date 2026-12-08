//! 파이썬 0% 순수 러스트 + SM70 CUDA 실제 Qwen3.8-27B (48 GDN + 16 Full GQA) E2E 한국어 생성기.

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
pub fn run_q27_e2e_generate(_model_dir: &str, _max_new_tokens: usize) -> Result<(), String> {
    Err("--features cuda 빌드 필요".into())
}

#[cfg(feature = "cuda")]
extern "C" {
    fn v100_sm70_set_device(device_id: i32) -> i32;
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
fn bf16_u16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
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
fn upload_raw(bytes: &[u8], stream: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        if v100_sm70_malloc(&mut ptr, bytes.len()) != 0 { return Err(format!("cudaMalloc {}B fail", bytes.len())); }
        if v100_sm70_memcpy_h2d(ptr, bytes.as_ptr() as *const c_void, bytes.len(), stream) != 0 { return Err("H2D fail".into()); }
    }
    allocs.push(ptr);
    Ok(ptr)
}

#[cfg(feature = "cuda")]
fn upload_bf16_as_f16(bf16: &[u8], stream: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut c_void, String> {
    let mut f16 = vec![0u8; bf16.len()];
    for i in 0..(bf16.len() / 2) {
        let b = u16::from_le_bytes([bf16[2*i], bf16[2*i+1]]);
        let h = f32_to_f16_u16(bf16_u16_to_f32(b)).to_le_bytes();
        f16[2*i] = h[0]; f16[2*i+1] = h[1];
    }
    upload_raw(&f16, stream, allocs)
}

#[cfg(feature = "cuda")]
fn upload_bf16_as_f32(bf16: &[u8], stream: *mut c_void, allocs: &mut Vec<*mut c_void>) -> Result<*mut f32, String> {
    let mut f32_bytes = Vec::with_capacity(bf16.len() * 2);
    for i in 0..(bf16.len() / 2) {
        let b = u16::from_le_bytes([bf16[2*i], bf16[2*i+1]]);
        f32_bytes.extend_from_slice(&bf16_u16_to_f32(b).to_le_bytes());
    }
    Ok(upload_raw(&f32_bytes, stream, allocs)? as *mut f32)
}

#[cfg(feature = "cuda")]
struct Fp8W { w: *mut c_void, scale: f32 }
#[cfg(feature = "cuda")]
struct Nvfp4W { w: *mut c_void, s8: *mut c_void, s2: f32 }

#[cfg(feature = "cuda")]
struct GqaLayer {
    q_proj: Fp8W, k_proj: Fp8W, v_proj: Fp8W, o_proj: Fp8W,
    q_norm: *mut c_void, k_norm: *mut c_void,
    k_cache: *mut c_void, v_cache: *mut c_void,
}

#[cfg(feature = "cuda")]
struct GdnLayer {
    in_qkv: Fp8W, in_z: Fp8W, out_proj: Fp8W,
    conv_w: *mut c_void, w_a: *mut c_void, w_b: *mut c_void,
    a_log: *mut f32, dt_bias: *mut f32, norm_w: *mut c_void,
    conv_state: *mut c_void, ssm_state: *mut f32,
}

#[cfg(feature = "cuda")]
enum Mixer { Gqa(GqaLayer), Gdn(GdnLayer) }

#[cfg(feature = "cuda")]
struct Layer { in_norm: *mut c_void, post_norm: *mut c_void, mixer: Mixer, gate: Nvfp4W, up: Nvfp4W, down: Nvfp4W }

#[cfg(feature = "cuda")]
pub fn run_q27_e2e_generate(model_dir: &str, max_new_tokens: usize) -> Result<(), String> {
    use crate::tokenizer::BpeTokenizer;
    let dir = Path::new(model_dir);
    let tok = BpeTokenizer::from_tokenizer_json_file(&dir.join("tokenizer.json"))?;
    let prompt = "<|im_start|>user\n대한민국의 수도는 어디인가요? 한 문장으로 간단히 답해주세요.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    let prompt_ids = tok.encode(prompt);
    println!("[E2E 1/4] 순수 러스트 토크나이저 인코딩 완료: {}토큰", prompt_ids.len());

    let map = index_dir(dir)?;
    let emb_loc = map.get("model.language_model.embed_tokens.weight").ok_or("embed_tokens 없음")?;
    let mut emb_file = File::open(&emb_loc.file).map_err(|e| e.to_string())?;

    let t_load = Instant::now();
    unsafe {
        v100_sm70_set_device(0);
        let mut stream: *mut c_void = std::ptr::null_mut();
        v100_sm70_stream_create(&mut stream);
        let mut allocs: Vec<*mut c_void> = Vec::new();
        let max_seq: usize = 512;

        let load_fp8 = |pfx: &str, allocs: &mut Vec<*mut c_void>| -> Result<Fp8W, String> {
            let w_bytes = read_bytes(map.get(&format!("{}.weight", pfx)).ok_or(format!("missing {}.weight", pfx))?)?;
            let scale = read_f32_scalar(&map, &format!("{}.weight_scale", pfx));
            Ok(Fp8W { w: upload_raw(&w_bytes, stream, allocs)?, scale })
        };
        let load_nvfp4 = |pfx: &str, allocs: &mut Vec<*mut c_void>| -> Result<Nvfp4W, String> {
            let wb = read_bytes(map.get(&format!("{}.weight", pfx)).ok_or(format!("missing {}.weight", pfx))?)?;
            let sb = read_bytes(map.get(&format!("{}.weight_scale", pfx)).ok_or(format!("missing {}.weight_scale", pfx))?)?;
            let s2 = read_f32_scalar(&map, &format!("{}.weight_scale_2", pfx));
            Ok(Nvfp4W { w: upload_raw(&wb, stream, allocs)?, s8: upload_raw(&sb, stream, allocs)?, s2 })
        };
        let load_f16 = |key: &str, allocs: &mut Vec<*mut c_void>| -> Result<*mut c_void, String> {
            let b = read_bytes(map.get(key).ok_or(format!("missing {}", key))?)?;
            upload_bf16_as_f16(&b, stream, allocs)
        };

        let mut layers: Vec<Layer> = Vec::with_capacity(64);
        let zero_conv = vec![0u8; 10240 * 3 * 2];
        let zero_ssm = vec![0u8; 48 * 128 * 128 * 4];
        let zero_kv = vec![0u8; max_seq * 4 * 256 * 2];

        for l in 0..64usize {
            let pfx = format!("model.language_model.layers.{}", l);
            let in_norm = load_f16(&format!("{}.input_layernorm.weight", pfx), &mut allocs)?;
            let post_norm = load_f16(&format!("{}.post_attention_layernorm.weight", pfx), &mut allocs)?;
            let mixer = if l % 4 == 3 {
                Mixer::Gqa(GqaLayer {
                    q_proj: load_fp8(&format!("{}.self_attn.q_proj", pfx), &mut allocs)?,
                    k_proj: load_fp8(&format!("{}.self_attn.k_proj", pfx), &mut allocs)?,
                    v_proj: load_fp8(&format!("{}.self_attn.v_proj", pfx), &mut allocs)?,
                    o_proj: load_fp8(&format!("{}.self_attn.o_proj", pfx), &mut allocs)?,
                    q_norm: load_f16(&format!("{}.self_attn.q_norm.weight", pfx), &mut allocs)?,
                    k_norm: load_f16(&format!("{}.self_attn.k_norm.weight", pfx), &mut allocs)?,
                    k_cache: upload_raw(&zero_kv, stream, &mut allocs)?,
                    v_cache: upload_raw(&zero_kv, stream, &mut allocs)?,
                })
            } else {
                let alog_b = read_bytes(map.get(&format!("{}.linear_attn.A_log", pfx)).ok_or("missing A_log")?)?;
                let dt_b = read_bytes(map.get(&format!("{}.linear_attn.dt_bias", pfx)).ok_or("missing dt_bias")?)?;
                Mixer::Gdn(GdnLayer {
                    in_qkv: load_fp8(&format!("{}.linear_attn.in_proj_qkv", pfx), &mut allocs)?,
                    in_z: load_fp8(&format!("{}.linear_attn.in_proj_z", pfx), &mut allocs)?,
                    out_proj: load_fp8(&format!("{}.linear_attn.out_proj", pfx), &mut allocs)?,
                    conv_w: load_f16(&format!("{}.linear_attn.conv1d.weight", pfx), &mut allocs)?,
                    w_a: load_f16(&format!("{}.linear_attn.in_proj_a.weight", pfx), &mut allocs)?,
                    w_b: load_f16(&format!("{}.linear_attn.in_proj_b.weight", pfx), &mut allocs)?,
                    a_log: upload_bf16_as_f32(&alog_b, stream, &mut allocs)?,
                    dt_bias: upload_bf16_as_f32(&dt_b, stream, &mut allocs)?,
                    norm_w: load_f16(&format!("{}.linear_attn.norm.weight", pfx), &mut allocs)?,
                    conv_state: upload_raw(&zero_conv, stream, &mut allocs)?,
                    ssm_state: upload_raw(&zero_ssm, stream, &mut allocs)? as *mut f32,
                })
            };
            let gate = load_nvfp4(&format!("{}.mlp.gate_proj", pfx), &mut allocs)?;
            let up = load_nvfp4(&format!("{}.mlp.up_proj", pfx), &mut allocs)?;
            let down = load_nvfp4(&format!("{}.mlp.down_proj", pfx), &mut allocs)?;
            layers.push(Layer { in_norm, post_norm, mixer, gate, up, down });
        }
        let final_norm = load_f16("model.language_model.norm.weight", &mut allocs)?;
        let lm_head = load_nvfp4("lm_head", &mut allocs)?;

        let hidden = upload_raw(&vec![0u8; 5120 * 2], stream, &mut allocs)?;
        let norm_out = upload_raw(&vec![0u8; 5120 * 2], stream, &mut allocs)?;
        let delta = upload_raw(&vec![0u8; 5120 * 2], stream, &mut allocs)?;
        let q_proj_buf = upload_raw(&vec![0u8; 12288 * 2], stream, &mut allocs)?;
        let k_proj_buf = upload_raw(&vec![0u8; 1024 * 2], stream, &mut allocs)?;
        let v_proj_buf = upload_raw(&vec![0u8; 1024 * 2], stream, &mut allocs)?;
        let q_buf = upload_raw(&vec![0u8; 6144 * 2], stream, &mut allocs)?;
        let gate_attn_buf = upload_raw(&vec![0u8; 6144 * 2], stream, &mut allocs)?;
        let attn_out_buf = upload_raw(&vec![0u8; 6144 * 2], stream, &mut allocs)?;
        let qkv_in_buf = upload_raw(&vec![0u8; 10240 * 2], stream, &mut allocs)?;
        let qkv_out_buf = upload_raw(&vec![0u8; 10240 * 2], stream, &mut allocs)?;
        let z_buf = upload_raw(&vec![0u8; 6144 * 2], stream, &mut allocs)?;
        let decay_buf = upload_raw(&vec![0u8; 48 * 4], stream, &mut allocs)? as *mut f32;
        let beta_buf = upload_raw(&vec![0u8; 48 * 4], stream, &mut allocs)? as *mut f32;
        let gate_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let up_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let swiglu_buf = upload_raw(&vec![0u8; 17408 * 2], stream, &mut allocs)?;
        let logits_dev = upload_raw(&vec![0u8; 248320 * 2], stream, &mut allocs)?;
        v100_sm70_stream_sync(stream);
        println!("[E2E 2/4] 64층(48 GDN + 16 GQA) + 전체 상태 VRAM 적재 완료: {:.2}s", t_load.elapsed().as_secs_f64());

        let mut row_bf16 = vec![0u8; 5120 * 2];
        let mut row_f16 = vec![0u8; 5120 * 2];
        let mut logits_host = vec![0u8; 248320 * 2];

        let mut forward_one = |token_id: i32, pos: i32, need_logits: bool| -> Result<i32, String> {
            let off = emb_loc.data_start + (token_id as u64) * 5120 * 2;
            emb_file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            emb_file.read_exact(&mut row_bf16).map_err(|e| e.to_string())?;
            for i in 0..5120usize {
                let b = u16::from_le_bytes([row_bf16[2*i], row_bf16[2*i+1]]);
                let h = f32_to_f16_u16(bf16_u16_to_f32(b)).to_le_bytes();
                row_f16[2*i] = h[0]; row_f16[2*i+1] = h[1];
            }
            v100_sm70_memcpy_h2d(hidden, row_f16.as_ptr() as *const c_void, row_f16.len(), stream);

            for (l_idx, lp) in layers.iter().enumerate() {
                let prev_d = if l_idx == 0 { std::ptr::null() } else { delta as *const c_void };
                v100_sm70_fused_residual_rmsnorm_plus1_f16(hidden, prev_d, lp.in_norm, norm_out, 1, 5120, 1e-6, stream);
                match &lp.mixer {
                    Mixer::Gqa(g) => {
                        v100_sm70_fp8_linear_f16(norm_out, g.q_proj.w as *const u8, g.q_proj.scale, q_proj_buf, 1, 12288, 5120, stream);
                        v100_sm70_fp8_linear_f16(norm_out, g.k_proj.w as *const u8, g.k_proj.scale, k_proj_buf, 1, 1024, 5120, stream);
                        v100_sm70_fp8_linear_f16(norm_out, g.v_proj.w as *const u8, g.v_proj.scale, v_proj_buf, 1, 1024, 5120, stream);
                        v100_sm70_qwen35_gqa_prep_kv_step_f16(
                            q_proj_buf, k_proj_buf, v_proj_buf, g.q_norm, g.k_norm,
                            q_buf, gate_attn_buf, g.k_cache, g.v_cache,
                            pos, 24, 4, 256, 64, 10_000_000.0, 1e-6, stream,
                        );
                        v100_sm70_qwen35_gqa_decode_gated_f16(
                            q_buf, gate_attn_buf, g.k_cache, g.v_cache, attn_out_buf,
                            pos + 1, 24, 4, 256, 0.0625, stream,
                        );
                        v100_sm70_fp8_linear_f16(attn_out_buf, g.o_proj.w as *const u8, g.o_proj.scale, delta, 1, 5120, 6144, stream);
                    }
                    Mixer::Gdn(g) => {
                        v100_sm70_fp8_linear_f16(norm_out, g.in_qkv.w as *const u8, g.in_qkv.scale, qkv_in_buf, 1, 10240, 5120, stream);
                        v100_sm70_gdn_conv1d_silu_step_f16(qkv_in_buf, g.conv_state, g.conv_w, qkv_out_buf, 10240, stream);
                        v100_sm70_fp8_linear_f16(norm_out, g.in_z.w as *const u8, g.in_z.scale, z_buf, 1, 6144, 5120, stream);
                        v100_sm70_gdn_ab_step_f16(norm_out, g.w_a, g.w_b, g.a_log, g.dt_bias, decay_buf, beta_buf, 48, 5120, stream);
                        v100_sm70_gdn_delta_rule_gated_norm_step_f16(
                            qkv_out_buf, z_buf, decay_buf, beta_buf, g.norm_w, g.ssm_state, attn_out_buf, 16, 48, stream,
                        );
                        v100_sm70_fp8_linear_f16(attn_out_buf, g.out_proj.w as *const u8, g.out_proj.scale, delta, 1, 5120, 6144, stream);
                    }
                }
                v100_sm70_fused_residual_rmsnorm_plus1_f16(hidden, delta, lp.post_norm, norm_out, 1, 5120, 1e-6, stream);
                v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lp.gate.w as *const u8, lp.gate.s8 as *const u8, lp.gate.s2, gate_buf, 1, 17408, 5120, stream);
                v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lp.up.w as *const u8, lp.up.s8 as *const u8, lp.up.s2, up_buf, 1, 17408, 5120, stream);
                v100_sm70_swiglu_f16(gate_buf, up_buf, swiglu_buf, 17408, stream);
                v100_sm70_nvfp4_f8scale_gemv_f16(swiglu_buf, lp.down.w as *const u8, lp.down.s8 as *const u8, lp.down.s2, delta, 1, 5120, 17408, stream);
            }
            v100_sm70_fused_residual_rmsnorm_plus1_f16(hidden, delta, final_norm, norm_out, 1, 5120, 1e-6, stream);
            if !need_logits { return Ok(0); }
            v100_sm70_nvfp4_f8scale_gemv_f16(norm_out, lm_head.w as *const u8, lm_head.s8 as *const u8, lm_head.s2, logits_dev, 1, 248320, 5120, stream);
            v100_sm70_memcpy_d2h(logits_host.as_mut_ptr() as *mut c_void, logits_dev, logits_host.len(), stream);
            v100_sm70_stream_sync(stream);
            let mut best_id = 0i32;
            let mut best_v = f32::NEG_INFINITY;
            for i in 0..248320usize {
                let v = f16_u16_to_f32(u16::from_le_bytes([logits_host[2*i], logits_host[2*i+1]]));
                if v.is_finite() && v > best_v { best_v = v; best_id = i as i32; }
            }
            Ok(best_id)
        };

        let t_prefill = Instant::now();
        let mut next_tok = 0i32;
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let is_last = i + 1 == prompt_ids.len();
            next_tok = forward_one(tid, i as i32, is_last)?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        println!("[E2E 3/4] 프롬프트 {}토큰 프리필 완료 ({:.1} ms), 첫 생성 토큰 id={}", prompt_ids.len(), prefill_ms, next_tok);

        let mut gen_ids: Vec<i32> = vec![next_tok];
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
        let dec_tps = (gen_ids.len().saturating_sub(1) as f64) / dec_s.max(1e-6);
        let decoded = tok.decode(&gen_ids, true);
        println!("[E2E 4/4] 실제 한국어 E2E 생성 완료 ({}토큰, 1xV100 Eager {:.2} ms/tok = {:.1} tok/s):", gen_ids.len(), (dec_s * 1000.0) / (gen_ids.len().saturating_sub(1).max(1) as f64), dec_tps);
        println!("  >>> 질문: 대한민국의 수도는 어디인가요? 한 문장으로 간단히 답해주세요.");
        println!("  >>> 답변: {}", decoded.trim());
        println!("  >>> 토큰 ID: {:?}", gen_ids);

        for p in allocs { v100_sm70_free(p); }
        v100_sm70_stream_destroy(stream);
    }
    Ok(())
}
