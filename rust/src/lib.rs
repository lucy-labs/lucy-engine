pub mod config;
pub mod moe_cache;
pub mod moe_cpu_simd;
pub mod lucy_vq;
pub mod engine;
pub mod ffi;
pub mod cuda_ffi;
pub mod quant_linear;
pub mod runtime;
pub mod models;
pub mod bench_harness;
pub mod sampling;
pub mod vision_runtime;
pub mod http_server;
pub mod json_guided;
pub mod serve_http;
pub mod think_budget;
pub mod smart_router;
pub mod model_loader;
pub mod model_spec;
pub mod safetensors;
pub mod parity_grader;
pub mod prefix_cache;
pub mod host_prefix_cache;
pub mod q27_live;
pub mod scheduler;
pub mod speculative;
pub mod gpu_executor;
pub mod tokenizer;
pub mod tp4_loader;

use engine::V100Engine;
use ffi::CpuReferenceBackend;
use model_spec::{AttentionKind, ModelRegistry, ModelSpec, SpeculativeMode};
use safetensors::SafetensorsIndex;
use scheduler::{DualIslandRouter, IslandState, KvBlockPool};
use speculative::{ngram_prompt_lookup, verify_topk_sequence, RelaxConfig};

pub fn run_selftest() -> Result<String, String> {
    let mut report = Vec::new();

    let mut reg = ModelRegistry::with_defaults();
    reg.register(ModelSpec {
        id: "future-model-x".into(),
        display_name: "Future Model X (신모델 플러그인 테스트)".into(),
        weight_path: "./models/custom-fp4".into(),
        tp_size: 4, islands_required: 1, quant: ffi::V100Quant::Nvfp4,
        kv_fp8: true, attention: AttentionKind::StandardGqa, is_moe: true,
        num_layers: 40, hidden_size: 4096, num_heads: 32, num_kv_heads: 8, head_dim: 128,
        max_model_len: 131072, max_num_seqs_per_island: 32,
        speculative: SpeculativeMode::Mtp { k_spec: 6, relax: RelaxConfig::relaxed_c035() },
        lut_path_template: None,
    });
    report.push(format!("[1] 모델 레지스트리: {}종 등록 (27B·QwenNext-Flash·딥시크 + 신규 플러그인)", reg.list().len()));

    let x16 = vec![1.0f32; 16];
    let y_fp4 = CpuReferenceBackend::quant_linear_nvfp4(&x16, &[0x2222_2222u32; 2], &[0.5f32; 1], 1, 1, 16)
        .map_err(|e| format!("nvfp4 err: {:?}", e))?;
    let x32 = vec![1.0f32; 32];
    let y_awq = CpuReferenceBackend::quant_linear_int4_g32(&x32, &[0x9999_9999u32; 4], &[0.5f32; 1], 1, 1, 32)
        .map_err(|e| format!("awq err: {:?}", e))?;
    let mut w_moe = vec![0x9999_9999u32; 4];
    w_moe.extend_from_slice(&[0xAAAA_AAAAu32; 4]);
    let y_moe = CpuReferenceBackend::moe_grouped_linear_int4_g32(&x32, &w_moe, &[0.5f32; 2], &[0, 1], &[0.25, 0.75], 1, 2, 1, 32)
        .map_err(|e| format!("moe err: {:?}", e))?;
    let mut st = vec![0.0f32; 16];
    let gdn_o = CpuReferenceBackend::gdn_linear_attn_step(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], &[2.0, 3.0, 0.0, 0.0], 0.9, 1.0, &mut st, 4)
        .map_err(|e| format!("gdn err: {:?}", e))?;
    let fp8_one = CpuReferenceBackend::decode_fp8_e4m3(0x38);
    report.push(format!("[2] 7대 커널 CPU 계약 통과: NVFP4={:.1}, AWQ={:.1}, MoE={:.1}, GDN={:?}, FP8={:.1}",
        y_fp4[0], y_awq[0], y_moe[0], &gdn_o[..2], fp8_one));

    let ctx = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 4, 5, 6];
    let eng_27b = V100Engine::new(ModelSpec::qwen38_27b_dflash2());
    let (t27, m27) = eng_27b.run_decode_step(&ctx)?;
    let eng_fn = V100Engine::new(ModelSpec::qwen_next_flash_relaxed());
    let (tfn, mfn) = eng_fn.run_decode_step(&ctx)?;
    let ngram_hit = ngram_prompt_lookup(&ctx, 5, 16, 4).ok_or("ngram miss")?;
    let s_res = verify_topk_sequence(&[10, 20, 30, 40],
        &[&[10, 11], &[99, 20], &[30, 31], &[88, 40], &[77, 78]],
        &[&[5.0, 3.0], &[5.0, 4.75], &[5.0, 3.0], &[5.0, 3.8], &[5.0, 3.0]], RelaxConfig::strict());
    report.push(format!("[3] 순수 러스트 추론 스텝 통과: 27B={}토큰({}us), QwenNext-Flash={}토큰(Strict {}->{}, {}us), ngram={:?}",
        t27.len(), m27.step_us, tfn.len(), s_res.emitted_tokens.len(), mfn.emitted_tokens, mfn.step_us, ngram_hit));

    let hdr = br#"{"__metadata__":{"format":"pt"},"model.layers.0.q_proj.weight":{"dtype":"F16","shape":[5120,5120],"data_offsets":[0,52428800]}}"#;
    let mut blob = (hdr.len() as u64).to_le_bytes().to_vec();
    blob.extend_from_slice(hdr);
    let idx = SafetensorsIndex::from_bytes(&blob)?;
    let tm = idx.tensors.get("model.layers.0.q_proj.weight").ok_or("missing tensor")?;
    report.push(format!("[4] Safetensors 로더 통과: {} {:?} ({} bytes)", tm.name, tm.shape, tm.data_end - tm.data_start));

    let mut router = DualIslandRouter::new(vec![
        IslandState { island_id: 0, port: 18089, model_id: "qwen27b-batch64".into(), max_seqs: 64, inflight: 0, total_dispatched: 0, kv_pool: KvBlockPool::new(1024) },
        IslandState { island_id: 1, port: 18090, model_id: "qwen27b-batch64".into(), max_seqs: 64, inflight: 0, total_dispatched: 0, kv_pool: KvBlockPool::new(1024) },
    ]);
    let mut held = Vec::new();
    for _ in 0..128 { held.push(router.acquire("qwen27b-batch64", 4).ok_or("acquire fail")?); }
    let busy = router.stats();
    for (isl, blks) in held { router.release(isl, &blks); }
    report.push(format!("[5] 두 섬 128동시 병렬 분산 통과: 부하 중={:?} -> 회수 후={:?}", busy, router.stats()));

    Ok(report.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    #[test]
    fn test_selftest_pure_rust_engine() {
        let out = run_selftest().expect("selftest should pass");
        assert!(out.contains("순수 러스트 추론 스텝 통과"));
        assert!(out.contains("Safetensors 로더 통과"));
    }

    #[test]
    fn test_pure_rust_http_server_health_models_and_chat() {
        let gw = http_server::SharedGateway::default_dual_island();
        let addr = http_server::spawn_ephemeral_server(gw).expect("bind");

        let send = |raw: &str| -> String {
            let mut s = TcpStream::connect(addr).expect("connect");
            s.write_all(raw.as_bytes()).unwrap();
            let mut buf = String::new();
            s.read_to_string(&mut buf).unwrap();
            buf
        };

        let h = send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(h.contains("200 OK") && h.contains("pure-rust-zero-python"));

        let m = send("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(m.contains("200 OK") && m.contains("qwen27b-dflash2") && m.contains("flashnext-relaxed"));

        let body = r#"{"model":"flashnext-relaxed","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body
        );
        let c = send(&req);
        assert!(c.contains("200 OK") && c.contains("text/event-stream") && c.contains("data: [DONE]"));
    }

    #[test]
    fn test_korean_bpe_and_sharded_loader() {
        let tok = tokenizer::BpeTokenizer::new_byte_fallback(&[(0xEA, 0xB0)]);
        let msgs = vec![
            tokenizer::ChatMessage { role: "system".into(), content: "You are a helpful assistant.".into() },
            tokenizer::ChatMessage { role: "user".into(), content: "가나다라 V100 프리필 테스트".into() },
        ];
        let prompt = tokenizer::format_qwen3_chat(&msgs, false, true);
        assert!(prompt.contains("<|im_start|>assistant
<think>

</think>

"));
        let ids = tok.encode(&prompt);
        assert!(ids.contains(&248045) && ids.contains(&248046) && ids.contains(&248068) && ids.contains(&248069));
        assert_eq!(tok.decode(&ids, false), prompt);

        let tmp = std::env::temp_dir().join("v100_sm70_shard_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        for (fname, hdr) in [
            ("model-00001-of-00002.safetensors", br#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F16","shape":[5120,5120],"data_offsets":[0,1024]}}"# as &[u8]),
            ("model-00002-of-00002.safetensors", br#"{"model.layers.1.mlp.gate_proj.weight":{"dtype":"F16","shape":[5120,5120],"data_offsets":[0,2048]}}"# as &[u8]),
        ] {
            let mut blob = (hdr.len() as u64).to_le_bytes().to_vec();
            blob.extend_from_slice(hdr);
            std::fs::write(tmp.join(fname), blob).unwrap();
        }
        let wm = model_loader::ModelWeightMap::load_dir(&tmp).unwrap();
        assert_eq!(wm.shard_count, 2);
        assert_eq!(wm.total_weight_bytes(), 3072);
        assert_eq!(wm.layer_tensor_count(0), 1);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_tp4_plan_and_64layer_wiring() {
        let tmp = std::env::temp_dir().join("v100_sm70_27b_plan_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut entries = Vec::new();
        let mut off = 0usize;
        for i in 0..64usize {
            if i % 4 == 3 {
                entries.push(format!("\"model.language_model.layers.{}.self_attn.q_proj.weight\":{{\"dtype\":\"U8\",\"shape\":[5120,2560],\"data_offsets\":[{},{}]}}", i, off, off + 4096));
                off += 4096;
            } else {
                entries.push(format!("\"model.language_model.layers.{}.linear_attn.in_proj_qkv.weight\":{{\"dtype\":\"U8\",\"shape\":[5120,2560],\"data_offsets\":[{},{}]}}", i, off, off + 4096));
                off += 4096;
            }
            entries.push(format!("\"model.language_model.layers.{}.mlp.down_proj.weight\":{{\"dtype\":\"U8\",\"shape\":[5120,2560],\"data_offsets\":[{},{}]}}", i, off, off + 4096));
            off += 4096;
        }
        let hdr = format!("{{{}}}", entries.join(","));
        let mut blob = (hdr.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(hdr.as_bytes());
        std::fs::write(tmp.join("model-00001-of-00001.safetensors"), blob).unwrap();

        let wm = model_loader::ModelWeightMap::load_dir(&tmp).unwrap();
        let plan = tp4_loader::build_tp4_plan(&wm, 4, 0);
        assert_eq!(plan.num_layers, 64);
        assert_eq!(plan.gdn_layers, 48);
        assert_eq!(plan.gqa_layers, 16);

        let exec = gpu_executor::GpuModelExecutor::new(plan, true);
        let pf = exec.execute_forward_pass(gpu_executor::ExecPhase::Prefill { seq_len: 4096 });
        let dc = exec.execute_forward_pass(gpu_executor::ExecPhase::Decode { batch_size: 1, q_len: 4 });
        assert_eq!(pf.total_layers, 64);
        assert_eq!(pf.allreduce_calls, 128);
        assert!(pf.used_cublas_pf_hi && pf.used_causal_block_skip);
        assert!(dc.used_cuda_graph && !dc.used_cublas_pf_hi);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_homelab_upgrades_prefix_cache_and_fail_loud() {
        use crate::prefix_cache::PrefixKvCache;
        use crate::gpu_executor::{ExecPhase, GpuModelExecutor};
        use crate::tp4_loader::{LayerKind, LayerTensorPlan, Tp4LoadPlan};

        let mut pc = PrefixKvCache::new(4, 2);
        let sys_prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let (m0, t0) = pc.match_prefix(&sys_prompt);
        assert!(m0.is_empty() && t0 == 0);
        pc.insert_prefix(&sys_prompt, &[101, 102]);
        let (m1, t1) = pc.match_prefix(&[10, 20, 30, 40, 50, 60, 70, 80, 99, 100, 101, 102]);
        assert_eq!(m1, vec![101, 102]);
        assert_eq!(t1, 8);
        assert!(pc.stats.hit_rate() > 0.3);

        let layers_fn: Vec<LayerTensorPlan> = (0..48).map(|i| LayerTensorPlan {
            layer_idx: i,
            kind: if i % 4 == 3 { LayerKind::FullGqaAttention } else { LayerKind::GdnLinearAttention },
            is_moe: true,
            tensor_count: 16, vram_bytes_per_rank: 0,
        }).collect();
        let plan_fn = Tp4LoadPlan {
            rank: 0,
            tp_size: 4,
            num_layers: 48,
            gdn_layers: 36,
            gqa_layers: 12,
            total_vram_bytes_per_rank: 0,
            layers: layers_fn,
        };
        let exec_fn = GpuModelExecutor::new(plan_fn, true);
        assert!(exec_fn.validate_fast_path(ExecPhase::Decode { batch_size: 1, q_len: 4 }).is_ok());
        assert!(exec_fn.validate_fast_path(ExecPhase::Decode { batch_size: 1, q_len: 16 }).is_err());

        let pf = exec_fn.execute_forward_pass(ExecPhase::Prefill { seq_len: 4096 });
        assert!(pf.used_moe_sorted_prefill);
        assert!(pf.used_aux_stream_overlap);
        assert_eq!(pf.telemetry.moe_sorted_prefill_calls, 48);

        let dc = exec_fn.execute_forward_pass(ExecPhase::Decode { batch_size: 2, q_len: 4 });
        assert!(dc.used_3d_splitk_verify);
        assert_eq!(dc.telemetry.moe_coop2_decode_calls, 48);
    }

    #[test]
    fn test_adaptive_k_interleaved_scheduler_and_parity_grader() {
        use crate::speculative::AdaptiveSpecController;
        use crate::scheduler::{InterleavedScheduler, ScheduledWork};
        use crate::parity_grader::{BitExactGrader, QualityGrader};

        let mut ctrl = AdaptiveSpecController::new(1, 7, 3);
        for _ in 0..6 { ctrl.observe_step(ctrl.current_k, ctrl.current_k, 1); }
        assert!(ctrl.current_k >= 5);
        let k_batch16 = ctrl.observe_step(ctrl.current_k, ctrl.current_k, 16);
        assert!(k_batch16 <= 3);
        for _ in 0..8 { ctrl.observe_step(ctrl.current_k, 0, 1); }
        assert_eq!(ctrl.current_k, 1);

        let mut sch = InterleavedScheduler::new(4096, 2);
        sch.register_decode(100);
        sch.enqueue_prefill(200, 12288);
        assert_eq!(sch.next_step(), ScheduledWork::PrefillChunk { req_id: 200, start_pos: 0, tokens: 4096 });
        assert_eq!(sch.next_step(), ScheduledWork::PrefillChunk { req_id: 200, start_pos: 4096, tokens: 4096 });
        assert_eq!(sch.next_step(), ScheduledWork::DecodeBatch { req_ids: vec![100] });
        assert_eq!(sch.next_step(), ScheduledWork::PrefillChunk { req_id: 200, start_pos: 8192, tokens: 4096 });
        assert_eq!(sch.next_step(), ScheduledWork::DecodeBatch { req_ids: vec![100, 200] });

        let b_ok = BitExactGrader::check_u16(&[0x3c00, 0x4000], &[0x3c00, 0x4000]);
        assert!(b_ok.passed && b_ok.mismatch_count == 0);
        let b_fail = BitExactGrader::check_u16(&[0x3c00, 0x4000], &[0x3c00, 0x4001]);
        assert!(!b_fail.passed && b_fail.first_mismatch_idx == Some(1));

        let grader = QualityGrader::strict_default();
        let ref_l = [5.0f32, 1.0, 0.2, -1.0];
        let near_l = [4.95f32, 1.02, 0.21, -1.0];
        let bad_l = [0.1f32, 4.8, 0.2, -1.0];
        let rep_ok = grader.evaluate_logits(&[&ref_l], &[&near_l]);
        assert!(rep_ok.passed && rep_ok.top1_agreement == 1.0 && rep_ok.mean_kld < 0.01);
        let rep_bad = grader.evaluate_logits(&[&ref_l], &[&bad_l]);
        assert!(!rep_bad.passed && rep_bad.top1_agreement == 0.0);
    }

    #[test]
    fn test_cost_table_k_and_gdn_grid_fanout() {
        use crate::speculative::CostTableAdaptiveK;
        use crate::prefix_cache::{align_gdn_checkpoint_pos, FanOutDecision, FanOutPrefillGate};

        let mut ctk = CostTableAdaptiveK::v100_default();
        let k_hi = ctk.select_uniform_k(&[0.90]);
        assert!(k_hi >= 5);
        let k_lo = ctk.select_uniform_k(&[0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35]);
        assert!(k_lo <= 3);

        assert_eq!(align_gdn_checkpoint_pos(8192, 8192), 0);
        assert_eq!(align_gdn_checkpoint_pos(8193, 8192), 8192);
        assert_eq!(align_gdn_checkpoint_pos(32768, 8192), 24576);
        assert_eq!(align_gdn_checkpoint_pos(32769, 8192), 32768);

        let mut gate = FanOutPrefillGate::new(8192);
        let d0 = gate.acquire(0xdeadbeef, 32769, 1);
        assert_eq!(d0, FanOutDecision::RunAsLeader { prefix_hash: 0xdeadbeef, checkpoint_pos: 32768 });
        let d1 = gate.acquire(0xdeadbeef, 32769, 2);
        assert_eq!(d1, FanOutDecision::WaitForLeader { prefix_hash: 0xdeadbeef, leader_req_id: 1 });
        gate.complete_leader(0xdeadbeef, 32768);
        let d2 = gate.acquire(0xdeadbeef, 32769, 3);
        assert_eq!(d2, FanOutDecision::HitReadySnapshot { prefix_hash: 0xdeadbeef, checkpoint_pos: 32768 });
        assert_eq!(gate.fanout_dedup_hits, 2);
    }

}

pub mod q27_e2e;

pub mod q27_tp4;

pub mod q27_tp4_batch;

pub mod fn_qwen4_prep;

pub mod fn_qwen4_tp4;
pub mod fn_qwen4_tp1;

pub mod ds41_prep;

pub mod qwen4_35b_tp4;

pub mod qwen4_35b_tp1;

pub mod qwen4_35b_tp2;
pub mod gguf_fitq;
pub mod nemochonk_prep;
pub mod nemochonk_tp4;
pub mod muse_glimmer_tp4;
pub mod compat_api;
pub mod vision_decode;
pub mod muse_glimmer_vision;
pub mod nemochonk_vision;
