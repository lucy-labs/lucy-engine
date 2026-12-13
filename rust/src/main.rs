use std::env;
use std::time::Instant;
use lucy_engine::http_server::{serve_blocking, SharedGateway};
use lucy_engine::model_spec::ModelRegistry;
use lucy_engine::gpu_executor::{ExecPhase, GpuModelExecutor};
use lucy_engine::model_loader::ModelWeightMap;
use lucy_engine::run_selftest;
use lucy_engine::tp4_loader::build_tp4_plan;
use lucy_engine::tokenizer::{format_qwen3_chat, BpeTokenizer, ChatMessage};

fn main() {
    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("Lucy Engine — Pure-Rust + CUDA (sm_70 / sm_60) LLM Inference Engine");
        println!();
        println!("Serving (OpenAI-compatible HTTP API):");
        println!("  --serve-fn <model_dir> <island(0|1)|g0,g1,g2,g3> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen3.8-Flash-Next 125B (TP4, 4x 32GB GPUs)");
        println!("  --serve-q35 <model_dir> <island(0|1)|g0,g1,g2,g3> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen4-35B-A3B (TP4, 4 GPUs)");
        println!("  --serve-q35-tp2 <model_dir> <g0,g1> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen4-35B-A3B (TP2, 2 GPUs — V100 PCIe/SXM2 or P100, run multiple instances for TP2x2 / TP2x4)");
        println!("  --serve-router <bind> --backend <model>=<host:port> [--alias <from>=<to>] [--default-model <model>]");
        println!("      Single OpenAI smart router (prefix-affinity, health failover, priority forwarding, SSE)");
        println!();
        println!("CLI Generation:");
        println!("  --gen-fn-mtp <model_dir> [mtp_k=3] [max_tokens=64]");
        println!("  --gen-q35-mtp <model_dir> [mtp_k=5] [max_tokens=64]");
        println!("  --gen-q35-tp2 <model_dir> [mtp_k=3] [max_tokens=128]   (set LUCY_DEVS=0,1)");
        println!("  --gen-q35-tp1 <model_dir> [mtp_k=0] [max_tokens=128]");
        println!();
        println!("Key Environment Variables:");
        println!("  LUCY_SERVE_MTP_K=<0..5>        MTP draft tokens (default: 4 for TP4, 3 for V100 TP2, 0 for P100 prose)");
        println!("  LUCY_SM60_NO_FAST_MOE=1        Required on P100 (sm_60); omit on V100 (sm_70)");
        println!("  CUDA_MODULE_LOADING=EAGER      Recommended for TP2 / multi-island startup");
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-router") {
        let cfg = match lucy_engine::smart_router::RouterConfig::from_cli_args(&cli_args[pos + 1..]) {
            Ok(c) => c,
            Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
        };
        if let Err(e) = lucy_engine::smart_router::run_smart_router(cfg) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-q35-tp2") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b-awq");
        let devs_s = cli_args.get(pos + 2).map(|s| s.as_str()).unwrap_or("0,1");
        let ps: Vec<i32> = devs_s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let devs = if ps.len() == 2 { [ps[0], ps[1]] } else { [0, 1] };
        let bind = cli_args.get(pos + 3).map(|s| s.as_str()).unwrap_or("0.0.0.0:18092");
        let max_slots: usize = cli_args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(32);
        let max_seq: usize = cli_args.get(pos + 5).and_then(|s| s.parse().ok()).unwrap_or(131072);
        let model_name = cli_args.get(pos + 6).map(|s| s.as_str()).unwrap_or("lucy-qwen4-35b-a3b");
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::qwen4_35b_tp2::run_q35_tp2_serve(dir, devs, bind, model_name, max_slots, max_seq) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-q35-tp2") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b-awq");
        let kd: usize = cli_args.get(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(3);
        let nt: usize = cli_args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(128);
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::qwen4_35b_tp2::run_q35_tp2_mtp_generate(dir, kd, nt) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-q35") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b-awq");
        let island_s = cli_args.get(pos + 2).map(|s| s.as_str()).unwrap_or("1");
        let ps: Vec<i32> = island_s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let (island, devs) = if ps.len() == 4 {
            (if ps[0] >= 4 { 1usize } else { 0usize }, [ps[0], ps[1], ps[2], ps[3]])
        } else {
            let idx = island_s.parse::<usize>().unwrap_or(1);
            (idx, if idx == 0 { [0, 1, 2, 3] } else { [4, 5, 6, 7] })
        };
        let bind = cli_args.get(pos + 3).map(|s| s.as_str()).unwrap_or(if island == 0 { "0.0.0.0:18089" } else { "0.0.0.0:18090" });
        let max_slots: usize = cli_args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(64);
        let max_seq: usize = cli_args.get(pos + 5).and_then(|s| s.parse().ok()).unwrap_or(8192);
        let model_name = cli_args.get(pos + 6).map(|s| s.as_str()).unwrap_or("lucy-qwen4-35b-a3b");
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::qwen4_35b_tp4::run_q35_tp4_serve(dir, devs, bind, model_name, max_slots, max_seq) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-fn") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        let island_s = cli_args.get(pos + 2).map(|s| s.as_str()).unwrap_or("0");
        let ps: Vec<i32> = island_s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let (island, devs) = if ps.len() == 4 {
            (if ps[0] >= 4 { 1usize } else { 0usize }, [ps[0], ps[1], ps[2], ps[3]])
        } else {
            let idx = island_s.parse::<usize>().unwrap_or(0);
            (idx, if idx == 0 { [0, 1, 2, 3] } else { [4, 5, 6, 7] })
        };
        let bind = cli_args.get(pos + 3).map(|s| s.as_str()).unwrap_or(if island == 0 { "0.0.0.0:18089" } else { "0.0.0.0:18090" });
        let max_slots: usize = cli_args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(64);
        let max_seq: usize = cli_args.get(pos + 5).and_then(|s| s.parse().ok()).unwrap_or(8192);
        let model_name = cli_args.get(pos + 6).map(|s| s.as_str()).unwrap_or("lucy-qwen4-flash-next");
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_tp4_serve(dir, devs, bind, model_name, max_slots, max_seq) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--audit-fn-full") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        if let Err(e) = lucy_engine::fn_qwen4_tp4::audit_fn_full_cpu_only(dir) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--bench-fn-long") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        let mode = cli_args.get(pos + 2).map(|s| s.as_str()).unwrap_or("dp2");
        let dp2 = mode == "dp2";
        let niah = mode == "niah";
        let max_k: usize = cli_args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(256);
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_long_prefill_bench(dir, dp2, max_k, niah) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-q35-tp1") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b");
        let kd: usize = cli_args.get(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(0);
        let nt: usize = cli_args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(128);
        if let Err(e) = lucy_engine::qwen4_35b_tp1::run_q35_tp1_mtp_generate(dir, kd, nt) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-q35-mtp") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b-awq");
        let kd: usize = cli_args.get(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(5);
        let nt: usize = cli_args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(64);
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::qwen4_35b_tp4::run_q35_tp4_mtp_generate(dir, kd, nt) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-fn-mtp") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        let kd: usize = cli_args.get(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(3);
        let nt: usize = cli_args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(64);
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_tp4_mtp_generate(dir, kd, nt) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-fn-tp4") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_tp4_generate(dir, 80) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--bench-fn-tp4") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_tp4_bench(dir, false) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--bench-fn-dp2-tp4") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        if let Err(e) = lucy_engine::fn_qwen4_tp4::run_fn_tp4_bench(dir, true) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--audit-ds41") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/deepseek-moe");
        if let Err(e) = lucy_engine::ds41_prep::audit_ds41_cpu_only(dir) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--audit-fn") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-moe-awq-g32");
        if let Err(e) = lucy_engine::fn_qwen4_prep::audit_fn_checkpoint_cpu_only(dir) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--bench-q27-tp4-batch") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen-27b-nvfp4");
        if let Err(e) = lucy_engine::q27_tp4_batch::run_q27_tp4_batch_bench(dir, false) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--bench-q27-dp2-tp4") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen-27b-nvfp4");
        if let Err(e) = lucy_engine::q27_tp4_batch::run_q27_tp4_batch_bench(dir, true) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-q27-tp4") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen-27b-nvfp4");
        if let Err(e) = lucy_engine::q27_tp4::run_q27_tp4_generate(dir, 80) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--gen-q27") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen-27b-nvfp4");
        if let Err(e) = lucy_engine::q27_e2e::run_q27_e2e_generate(dir, 40) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--run-q27") {
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen-27b-nvfp4");
        if let Err(e) = lucy_engine::q27_live::run_q27_live_bench(dir) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let args: Vec<String> = env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--plan-model") {
        let dir = args.get(pos + 1).expect("--plan-model <model_dir>");
        let wm = ModelWeightMap::load_dir(dir).expect("load model dir");
        let plan = build_tp4_plan(&wm, 4, 0);
        let exec = GpuModelExecutor::new(plan.clone(), true);
        let pf = exec.execute_forward_pass(ExecPhase::Prefill { seq_len: 4096 });
        let dc = exec.execute_forward_pass(ExecPhase::Decode { batch_size: 1, q_len: 4 });
        println!("모델 폴더: {} | 샤드={} | 전체 텐서={}", dir, wm.shard_count, wm.tensors.len());
        println!("TP4 랭크당 예상 VRAM: {:.2} GiB | 총 {}층 (GDN {}층 + GQA {}층)",
            plan.total_vram_bytes_per_rank as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.num_layers, plan.gdn_layers, plan.gqa_layers);
        println!("배선 검증: 프리필={}커널(cuBLAS={}, 인과스킵={}) | 디코드={}커널(CUDA Graph={}) | AllReduce={}",
            pf.kernel_launches, pf.used_cublas_pf_hi, pf.used_causal_block_skip,
            dc.kernel_launches, dc.used_cuda_graph, dc.allreduce_calls);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--test-tokenizer") {
        let path = args.get(pos + 1).expect("--test-tokenizer <path>");
        let t0 = Instant::now();
        let tok = BpeTokenizer::from_tokenizer_json_file(path).expect("load tokenizer.json");
        let load_ms = t0.elapsed().as_millis();
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "You are a helpful assistant.".into() },
            ChatMessage { role: "user".into(), content: "V100 프리필과 27B 병렬 속도를 정리해줘.".into() },
        ];
        let prompt = format_qwen3_chat(&msgs, false, true);
        let ids = tok.encode(&prompt);
        let decoded = tok.decode(&ids, false);
        println!("로드 완료: {}ms | 어휘={} | 병합={} | <|im_start|>={:?} | <think>={:?}",
            load_ms, tok.vocab_size(), tok.merges_len(), tok.special_id("<|im_start|>"), tok.special_id("<think>"));
        println!("인코딩 토큰 수: {} (원문 {}바이트) | 앞 12토큰: {:?}", ids.len(), prompt.len(), &ids[..ids.len().min(12)]);
        println!("UTF-8 100% 무손실 왕복 일치: {}", decoded == prompt);
        assert_eq!(decoded, prompt, "round-trip mismatch!");
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--serve") {
        let addr = args.get(pos + 1).map(|s| s.as_str()).unwrap_or("0.0.0.0:18000");
        if let Err(e) = serve_blocking(addr, SharedGateway::default_dual_island()) {
            eprintln!("서버 시작 실패: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--show-specs") {
        let reg = ModelRegistry::with_defaults();
        for s in reg.list() {
            println!("- {} [{}] | TP{} | {:?} | max_seqs/island={}",
                s.id, s.display_name, s.tp_size, s.quant, s.max_num_seqs_per_island);
        }
        return;
    }
    match run_selftest() {
        Ok(msg) => {
            println!("=== V100 SM70 순수 러스트 엔진(파이썬 0%) 자가진단 성공 ===");
            println!("{}", msg);
        }
        Err(err) => {
            eprintln!("자가진단 실패: {}", err);
            std::process::exit(1);
        }
    }
}
