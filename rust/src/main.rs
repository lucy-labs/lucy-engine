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
        println!("Lucy Engine — Pure-Rust + CUDA (sm_60 / sm_61 / sm_70 / sm_75+ ) LLM Inference Engine");
        println!();
        println!("Quick Start (Unified Auto-Detecting CLI):");
        println!("  lucy-engine doctor [--simulate-gpu <spec>]");
        println!("      Diagnoses NVIDIA driver, GPU compute capability, NVLink/PCIe topology, VRAM/RAM,");
        println!("      kernel library, LUCY_* env vars, and prints recommended commands for this machine.");
        println!("  lucy-engine serve <model_dir> [options]");
        println!("      Auto-detects model (Mistral 5 95B / Muse-Glimmer 30B / Qwen4-35B / Qwen3.8-125B),");
        println!("      GPU topology (NVLink/PCIe DDIO), Vision tier (Vram/Stream), KV & Prefix Cache.");
        println!("  Options for `serve` (precedence: CLI > TOML > Env > Auto):");
        println!("      --config <file.toml>          Load reproducible TOML config (or LUCY_CONFIG)");
        println!("      --plan | --dry-run            Print resolved execution plan without touching GPUs");
        println!("      --emit-config <file.toml>     Write resolved plan as a locked TOML file and exit");
        println!("      --profile <auto|speed|low-vram|pcie>");
        println!("      --gpus <auto|0|0,1|0,1,2,3>   Explicit GPU device indices (or --tp <1|2|4>)");
        println!("      --port <PORT> | --bind <h:p>  HTTP listen address (OpenAI, Anthropic, Ollama & /ui)");
        println!("      --max-context <N> | --max-seq <N>  Context window length (e.g. 16384, 131072)");
        println!("      --vision <auto|vram|stream|off>    Vision encoder tier (auto Vram / 0-MiB Stream)");
        println!("      --max-slots <N> --model-name <name> --model-family <mistral5|muse-glimmer|35b|125b>");
        println!("      --interconnect <auto|nvlink|ddio>   --gpu-moe-layers <auto|0..40>");
        println!("      --kv-gb <auto|f64>  --prefix-ram-gb <auto|u64>  --prefix-disk <dir>");
        println!("      --fitq-dir <dir>    --lvq <file.lvq>  --drafter <auto|off|dir>  --mtp-k <N>");
        println!("      --simulate-gpu <spec>         Offline planning (e.g. 1x16:6.0:pcie, 2x32:7.0:nvlink)");
        println!("  lucy-engine bench [--url <http://...>] [--model <m>] [-c 1,4] [--selftest]");
        println!("      Reproducible benchmark harness (tok/s, TTFT, ITL P50/P95/P99, VRAM, Watts, J/tok, KL/dPPL).");
        println!("  lucy-engine --check-env           Audit LUCY_* env vars and flag typos");
        println!();
        println!("Direct Serving Modes (100% backward compatible):");
        println!("  --serve-fn <model_dir> <island(0|1)|g0,g1,g2,g3> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen3.8-Flash-Next 125B (TP4, 4x 32GB GPUs — NVLink or PCIe DDIO Zero-Copy)");
        println!("  --serve-fn-tp1 <gguf_dir> <gpu_id> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen3.8-Flash-Next 125B (TP1, 1x 96-128GB unified/large-VRAM GPU, Pure-GGUF FITQ + DFlash2)");
        println!("  --serve-q35 <model_dir> <island(0|1)|g0,g1,g2,g3> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen4-35B-A3B (TP4, 4 GPUs — NVLink or PCIe DDIO Zero-Copy)");
        println!("  --serve-q35-tp2 <model_dir> <g0,g1> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen4-35B-A3B (TP2, 2 GPUs — V100/P100/P40/RTX, NVLink or PCIe DDIO, optional RAM offload)");
        println!("  --serve-q35-tp1 <model_dir> <gpu_id> <bind> <max_slots> <max_seq> <model_name>");
        println!("      Qwen4-35B-A3B (TP1, 1 GPU — full GPU on 32GB+, auto Pinned Host-RAM MoE offload on 12/16/24GB)");
        println!("  --serve-nemochonk-tp4 <model_dir> <g0,g1,g2,g3> <bind> <max_seq> <model_name>");
        println!("  --serve-muse-glimmer <model_dir> <g0[,g1[,g2,g3]]> <bind> <max_seq> <model_name>");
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
        println!("  LUCY_GPU_MOE_LAYERS=auto|<0..40>  GPU-resident MoE layers; overflow streams from Pinned Host RAM");
        println!("  LUCY_KV_POOL_GB=<f64>             Paged-Q8 KV pool size in GiB (auto-sized from GPU VRAM if unset)");
        println!("  LUCY_RAM_PREFIX_GB=<u64>          Host RAM Prefix Cache cap in GiB (auto-sized from /proc/meminfo)");
        println!("  LUCY_FORCE_DDIO=1                 Force PCIe DDIO Zero-Copy AllReduce instead of NVLink P2P");
        println!("  LUCY_SERVE_MTP_K=<0..5>           MTP draft tokens (default: 4 for TP4, 3 for TP2/TP1)");
        println!("  CUDA_MODULE_LOADING=EAGER         Recommended for multi-GPU / multi-island startup");
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "doctor" || a == "--doctor") {
        let sim = cli_args
            .get(pos + 1..)
            .and_then(|rest| rest.iter().position(|a| a == "--simulate-gpu").and_then(|i| rest.get(i + 1)))
            .map(|s| s.as_str());
        match lucy_engine::config::run_doctor_report(sim) {
            Ok(report) => print!("{}", report),
            Err(e) => {
                eprintln!("ERR: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "bench" || a == "--bench") {
        match lucy_engine::bench_harness::run_bench_cli(&cli_args[pos + 1..]) {
            Ok(report) => print!("{}", report),
            Err(e) => {
                eprintln!("ERR: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }
    if cli_args.iter().any(|a| a == "--check-env") {
        let (report, unknown_cnt) = lucy_engine::config::format_check_env_report();
        print!("{}", report);
        if unknown_cnt > 0 {
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "serve" || a == "--serve-auto") {
        lucy_engine::config::warn_unknown_env_vars();
        let opts = match lucy_engine::config::parse_serve_cli_args(&cli_args[pos + 1..]) {
            Ok(o) => o,
            Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
        };
        let toml_path = opts.config_path.clone().or_else(|| {
            std::env::var("LUCY_CONFIG").ok().filter(|v| !v.trim().is_empty())
        });
        let toml_layer = if let Some(ref path) = toml_path {
            let txt = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => { eprintln!("ERR: failed to read config '{}': {}", path, e); std::process::exit(1); }
            };
            match lucy_engine::config::ServeLayer::from_toml_str(&txt) {
                Ok(l) => Some(l),
                Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
            }
        } else {
            None
        };
        let env_layer = match lucy_engine::config::ServeLayer::from_process_env() {
            Ok(l) => l,
            Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
        };
        let probe = if let Some(ref sim) = opts.simulate_gpu {
            match lucy_engine::config::HardwareProbe::from_sim_spec(sim) {
                Ok(p) => p,
                Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
            }
        } else {
            lucy_engine::config::HardwareProbe::detect_cpu_only()
        };
        let plan = match lucy_engine::config::resolve_plan(&opts.layer, toml_layer.as_ref(), &env_layer, &probe) {
            Ok(p) => p,
            Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
        };
        print!("{}", plan.format_summary());
        if let Some(ref out_path) = opts.emit_config_path {
            let toml_out = plan.emit_toml();
            if let Err(e) = std::fs::write(out_path, toml_out) {
                eprintln!("ERR: failed to write config '{}': {}", out_path, e);
                std::process::exit(1);
            }
            println!("Wrote locked TOML config to {}", out_path);
            return;
        }
        if opts.plan_only {
            return;
        }
        if plan.simulated {
            eprintln!("ERR: --simulate-gpu is only valid with --plan or --emit-config");
            std::process::exit(1);
        }
        plan.apply_to_env();
        #[cfg(feature = "cuda")]
        {
            let res = match (plan.model_family, plan.tp_size) {
                (lucy_engine::config::ModelFamily::Qwen4_35B, 1) => {
                    lucy_engine::qwen4_35b_tp2::run_q35_tp1_serve(
                        &plan.model_dir, plan.devices[0], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq
                    )
                }
                (lucy_engine::config::ModelFamily::Qwen4_35B, 2) => {
                    lucy_engine::qwen4_35b_tp2::run_q35_tp2_serve(
                        &plan.model_dir, [plan.devices[0], plan.devices[1]], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq
                    )
                }
                (lucy_engine::config::ModelFamily::Qwen4_35B, 4) => {
                    if std::env::var("LUCY_LEGACY_TP4").map(|v| v == "1").unwrap_or(false) {
                        lucy_engine::qwen4_35b_tp4::run_q35_tp4_serve(
                            &plan.model_dir, [plan.devices[0], plan.devices[1], plan.devices[2], plan.devices[3]], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq
                        )
                    } else {
                        lucy_engine::qwen4_35b_tp2::run_q35_tp4_serve(
                            &plan.model_dir, [plan.devices[0], plan.devices[1], plan.devices[2], plan.devices[3]], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq
                        )
                    }
                }
                (lucy_engine::config::ModelFamily::Qwen38FlashNext125B, 1) => {
                    lucy_engine::fn_qwen4_tp1::run_fn_tp1_serve(&plan.model_dir, plan.devices[0], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq)
                }
                (lucy_engine::config::ModelFamily::Qwen38FlashNext125B, 4) => {
                    lucy_engine::fn_qwen4_tp4::run_fn_tp4_serve(
                        &plan.model_dir, [plan.devices[0], plan.devices[1], plan.devices[2], plan.devices[3]], &plan.bind, &plan.model_name, plan.max_slots, plan.max_seq
                    )
                }
                (lucy_engine::config::ModelFamily::Mistral5_95B, 4) => {
                    let gpus_csv: String = plan.devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                    lucy_engine::nemochonk_tp4::run_nemochonk_serve_cli(
                        &plan.model_dir, &gpus_csv, &plan.bind, plan.max_seq, &plan.model_name
                    )
                }
                (lucy_engine::config::ModelFamily::MuseGlimmer30B, 1 | 2 | 4) => {
                    let gpus_csv: String = plan.devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                    lucy_engine::muse_glimmer_tp4::run_muse_glimmer_serve_cli(
                        &plan.model_dir, &gpus_csv, &plan.bind, plan.max_seq, &plan.model_name
                    )
                }
                _ => Err(format!("unsupported dispatch: {:?} TP{}", plan.model_family, plan.tp_size)),
            };
            if let Err(e) = res {
                eprintln!("ERR: {}", e);
                std::process::exit(1);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            eprintln!("ERR: binary built without CUDA feature; rebuild with `./build.sh auto` or `--features cuda`");
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-router") {
        lucy_engine::config::warn_unknown_env_vars();
        let cfg = match lucy_engine::smart_router::RouterConfig::from_cli_args(&cli_args[pos + 1..]) {
            Ok(c) => c,
            Err(e) => { eprintln!("ERR: {}", e); std::process::exit(1); }
        };
        if let Err(e) = lucy_engine::smart_router::run_smart_router(cfg) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-q35-tp1") {
        lucy_engine::config::warn_unknown_env_vars();
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/qwen4-35b-a3b-awq");
        let dev: i32 = cli_args.get(pos + 2).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        let bind = cli_args.get(pos + 3).map(|s| s.as_str()).unwrap_or("0.0.0.0:18092");
        let max_slots: usize = cli_args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(16);
        let max_seq: usize = cli_args.get(pos + 5).and_then(|s| s.parse().ok()).unwrap_or(65536);
        let model_name = cli_args.get(pos + 6).map(|s| s.as_str()).unwrap_or("lucy-qwen4-35b-a3b-tp1");
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::qwen4_35b_tp2::run_q35_tp1_serve(dir, dev, bind, model_name, max_slots, max_seq) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-q35-tp2") {
        lucy_engine::config::warn_unknown_env_vars();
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
        lucy_engine::config::warn_unknown_env_vars();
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
        {
            let res = if std::env::var("LUCY_LEGACY_TP4").map(|v| v == "1").unwrap_or(false) {
                lucy_engine::qwen4_35b_tp4::run_q35_tp4_serve(dir, devs, bind, model_name, max_slots, max_seq)
            } else {
                lucy_engine::qwen4_35b_tp2::run_q35_tp4_serve(dir, devs, bind, model_name, max_slots, max_seq)
            };
            if let Err(e) = res { eprintln!("ERR: {}", e); std::process::exit(1); }
        }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-fn-tp1") {
        lucy_engine::config::warn_unknown_env_vars();
        let dir = cli_args.get(pos + 1).map(|s| s.as_str()).unwrap_or("./models/fn-fitq-5.1bpw");
        let dev: i32 = cli_args.get(pos + 2).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        let bind = cli_args.get(pos + 3).map(|s| s.as_str()).unwrap_or("0.0.0.0:18089");
        let max_slots: usize = cli_args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(16);
        let max_seq: usize = cli_args.get(pos + 5).and_then(|s| s.parse().ok()).unwrap_or(32768);
        let model_name = cli_args.get(pos + 6).map(|s| s.as_str()).unwrap_or("lucy-qwen4-flash-next-tp1");
        #[cfg(feature = "cuda")]
        if let Err(e) = lucy_engine::fn_qwen4_tp1::run_fn_tp1_serve(dir, dev, bind, model_name, max_slots, max_seq) { eprintln!("ERR: {}", e); std::process::exit(1); }
        return;
    }
    if let Some(pos) = cli_args.iter().position(|a| a == "--serve-fn") {
        lucy_engine::config::warn_unknown_env_vars();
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
    if let Some(pos) = args.iter().position(|a| a == "--nemochonk-preflight") {
        let dir = args.get(pos + 1).map(|s| s.as_str()).unwrap_or(lucy_engine::nemochonk_prep::DEFAULT_NEMOCHONK_DIR);
        if let Err(e) = lucy_engine::nemochonk_prep::run_nemochonk_preflight_cli(dir) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--nemochonk-generate") {
        let dir = args.get(pos + 1).map(|s| s.as_str()).unwrap_or(lucy_engine::nemochonk_prep::DEFAULT_NEMOCHONK_DIR);
        let gpus = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("0,1,2,3");
        let max_new: usize = args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(64);
        let prompt = args.get(pos + 4).map(|s| s.as_str()).unwrap_or("안녕하세요, 간단히 자기소개해 주세요.");
        if let Err(e) = lucy_engine::nemochonk_tp4::run_nemochonk_generate_cli(dir, gpus, max_new, prompt) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--generate-muse-glimmer-tp4" || a == "--generate-muse-glimmer") {
        let dir = args.get(pos + 1).map(|s| s.as_str()).unwrap_or(lucy_engine::muse_glimmer_tp4::DEFAULT_MUSE_DIR);
        let gpus = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("4,5,6,7");
        let max_new: usize = args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(64);
        let prompt = args.get(pos + 4).map(|s| s.as_str()).unwrap_or("안녕하세요, 간단히 자기소개해 주세요.");
        if let Err(e) = lucy_engine::muse_glimmer_tp4::run_muse_glimmer_generate_cli(dir, gpus, max_new, prompt) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--serve-muse-glimmer-tp4" || a == "--serve-muse-glimmer") {
        let dir = args.get(pos + 1).map(|s| s.as_str()).unwrap_or(lucy_engine::muse_glimmer_tp4::DEFAULT_MUSE_DIR);
        let gpus = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("4,5,6,7");
        let bind = args.get(pos + 3).map(|s| s.as_str()).unwrap_or("127.0.0.1:18097");
        let max_seq: usize = args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(lucy_engine::muse_glimmer_tp4::DEFAULT_MUSE_MAX_SEQ);
        let mname = args.get(pos + 5).map(|s| s.as_str()).unwrap_or(lucy_engine::muse_glimmer_tp4::DEFAULT_MUSE_MODEL_NAME);
        if let Err(e) = lucy_engine::muse_glimmer_tp4::run_muse_glimmer_serve_cli(dir, gpus, bind, max_seq, mname) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--serve-nemochonk-tp4") {
        let dir = args.get(pos + 1).map(|s| s.as_str()).unwrap_or(lucy_engine::nemochonk_prep::DEFAULT_NEMOCHONK_DIR);
        let gpus = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("0,1,2,3");
        let bind = args.get(pos + 3).map(|s| s.as_str()).unwrap_or("0.0.0.0:18095");
        let max_seq: usize = args.get(pos + 4).and_then(|s| s.parse().ok()).unwrap_or(lucy_engine::nemochonk_tp4::DEFAULT_MAX_SEQ);
        let mname = args.get(pos + 5).map(|s| s.as_str()).unwrap_or(lucy_engine::nemochonk_tp4::DEFAULT_NEMOCHONK_MODEL_NAME);
        if let Err(e) = lucy_engine::nemochonk_tp4::run_nemochonk_serve_cli(dir, gpus, bind, max_seq, mname) {
            eprintln!("ERR: {}", e);
            std::process::exit(1);
        }
        return;
    }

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
