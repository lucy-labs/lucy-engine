# Lucy Engine (v1.5)

[English](README.md) | [한국어](README_KO.md)

Pure-Rust + custom CUDA LLM inference engine built from scratch for legacy datacenter GPUs (**NVIDIA Tesla V100 `sm_70`** and **Tesla P100 `sm_60`**) with zero Python runtime overhead.

> **한국어 요약**: 파이썬 런타임 없이 순수 Rust + 커스텀 CUDA 커널로 구현한 V100(`sm_70`) · P100(`sm_60`) 전용 LLM 추론 엔진입니다. 자세한 한국어 문서는 [README_KO.md](README_KO.md)를 참고하세요.

![Lucy Engine v1.5 Architecture & Overview](docs/lucy_v15_overview.png)

## Key Features

| Area | Native Capability |
| --- | --- |
| **Zero-Python Single Binary** | Pure-Rust OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) with built-in BPE tokenizer (with per-chunk piece cache), `<think>` reasoning split, unique multi-turn `tool_call` IDs, `tools`/`tool_choice`, and `response_format` (`json_object` / `json_schema`). |
| **Custom Quantized CUDA Kernels** | Zero-spill `FITQ 5.1bpw` MoE (decode `g8pf` `M=4..64`, fused dual FWHT128, and software-pipelined zero-atomic `64x64` WMMA prefill), register-pipelined `sm_70` W8A16 WMMA (`BK64` `32x64`/`64x64`, `M=5..64` fused HC `down+silu+inj`, GDN dual & chunkwise `WY` `dv=32` WMMA, GQA triple, Router TopK-256, Shared Expert), `W4A8-g128` (`dp4a`), `512`-thread `93KB` dynamic-smem `Paged-Q8` GQA + Split-K (decode up to `M=128` & short-suffix prefill), vectorized `TopK-16`, and CUDA Graph batched decode. |
| **Pascal `sm_60` Native `__hfma2`** | Replaces emulated `dp4a` on Tesla P100 with bit-exact IEEE-754 half bit construction (`0x5000 = 32.0`, `-39.15625` bias) for FITQ 5.1bpw MoE and W8A16 projections, plus `M>=2` cuBLAS GEMM (+50.9% live throughput gain). |
| **Adaptive & Lossless `T > 0` Speculative Decoding** | **35B TP2** & **125B TP4**: Batched DFlash2 (`C=1..32`, `B=8/16`) with read-only GDN `C=1` verification + 3-kernel commit, **lossless `T > 0` speculative rejection sampling** across both `C=1` and `C=2..32` batched/mixed-temperature slots, 4-bucket survival-cutoff verification (`LUCY_DF_SURV_THRESH`, `LUCY_DF_BUCKET`, `LUCY_DF_TRUNC_BLK`), 4-rank sharded W8A16 drafter (125B), real-time EMA `auto_k`, hybrid MTP, and zero-cost `Suffix` drafting. |
| **Thinking Budget & Reasoning Effort** | Per-request `thinking_token_budget`, `reasoning_effort` (`off`..`xhigh`), and HTTP headers enforced consistently across 35B, 125B, and Smart Router with speculative-safe `</think>` boundary clamping and answer-scoped `max_tokens`. |
| **Memory & Prefix Cache Hierarchy** | Dynamic on-demand `Paged-Q8` `KvPagePool` (`1.04M–2.60M` tokens), full-state host RAM prefix cache (GQA KV + GDN recurrent + PLE states) with GPU-packed contiguous KV gather/scatter (`~62 ms` warm 32K restore), turn-boundary snapshotting, optional NVMe persistence (`LUCY_PREFIX_DISK_DIR`), and zero-VRAM `HostPleTable` streaming. |
| **Multi-Island Smart Router** | Prefix-affinity (HRW) load balancing across multiple GPU islands, burst balancing, priority queue (`-100..100`), health-checked failover, and configurable unlimited upstream read timeout (`LUCY_ROUTER_READ_SECS=0`) for long agentic workflows. |
| **Multi-GPU Interconnect** | **V100 (`sm_70`)**: NVLink P2P `uint4x4` AllReduce + vectorized `uint4` HyperConnection injection (`H=2048`/`2560`). **V100/P100 PCIe (`sm_70`/`sm_60`)**: PCIe Gen3 DDIO zero-copy AllReduce with hardware stream barriers. |

## Live Benchmark Summary

All results measured end-to-end on live OpenAI HTTP/SSE endpoints (`FITQ 5.1bpw`, `0 NaN`, `0` corrupt outputs, `0` CUDA Xid). Reported on a uniform **4-GPU basis** (8x V100 hosts scale linearly via `TP2x4` or `TP4x2`).

| Configuration (4-GPU Basis) | Quantization / Kernel Path | `C=1` Prose / sJSON / Code Peak | `C=16` sJSON | `C=32` Prose / sJSON | Peak Aggregate |
| --- | --- | ---: | ---: | ---: | ---: |
| **V100 4x32GB** · Qwen4-35B-A3B (`TP2x2`) | `FITQ 5.1bpw` + Pipelined `sm_70` WMMA + `B=16` DFlash2 | `169.6 / 474.3 / 625.1` | `2,036.8` | `1,780.4 / 2,472.3` | **2,737.0 tok/s** (`C=64` sJSON) |
| **V100 4x32GB** · Qwen3.8-Flash-Next 125B (`TP4`) | `FITQ 5.1bpw` + 4-Rank Sharded Batched DFlash2 | `106.2 / 108.0 / 155.3` | **623.7** | `433.5 / 594.6` | **623.7 tok/s** (`C=16` sJSON) |
| **P100 4x16GB** · Qwen4-35B-A3B (`TP2x2`) | `FITQ 5.1bpw` + `sm_60` Native `__hfma2` + cuBLAS | `69.1 / 99.7 / 107.7` | `316.3` | `409.4 / 408.6` | **453.8 tok/s** (`C=64` sJSON) |

### Long-Context Prefill & Lossless `T=0.7` Sampling (V100 Qwen4-35B-A3B)

| Workload | Hardware Scope | Live Measurement | Notes |
| --- | --- | ---: | --- |
| **Cold Prefill `4K` / `16K` / `32K`** | `2x V100` (`TP2`) | **`4,698` / `5,296` / `4,698` tok/s** | `0.865s` (4K) · `3.144s` (16K) · `6.900s` (32K, **2.09×** speedup) |
| **Warm `32K` Prefix Cache Hit** | `2x V100` (`TP2`) | **`62.4 ms` TTFT** | GPU-packed contiguous KV gather/scatter (**115×** vs cold, bit-exact) |
| **Lossless `T=0.7` (`top_p=0.9`) `C=1`** | `2x V100` (`TP2`) | **`386.7` avg / `587.3` peak tok/s** | 8-prompt suite (**2.88×** vs non-speculative `134.4 tok/s`) |
| **Lossless `T=0.7` Batched `C=32` / `C=64`** | `4x V100` (`TP2x2`) | **`1,671.6` (Prose) / `2,031.8` (sJSON) tok/s** | `93.9%–96.9%` of greedy `T=0.0` speed; mixed `T=0.0`/`0.7` batches supported |

![Live 4-GPU Serving Benchmark](docs/lucy_v15_3way_report.png)

## Build

Use the unified build script to compile both the CUDA kernel library and the Rust binary with the matching GPU/interconnect profile:

```bash
# V100 SXM2 / NVLink (sm_70 — TP4 / TP4x2)
./build.sh v100-nvlink

# V100 PCIe without NVLink (sm_70 + PCIe DDIO — TP2 / TP2x2 / TP2x4)
./build.sh v100-pcie

# P100 PCIe (sm_60 native __hfma2 + PCIe DDIO — TP2 / TP2x2)
./build.sh p100
```

## Configuration Matrix

| Hardware Setup | Build Profile | Model | Mode / Islands | Recommended Flags |
| --- | --- | --- | --- | --- |
| **V100 SXM2 4x/8x32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4` / `TP4 x 2` | `--serve-fn`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=7` |
| **V100 SXM2 4x/8x32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP2 x 2` / `TP2 x 4` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=15`, `LUCY_DF_SURV_THRESH=0.20`, `LUCY_DF_BUCKET=1`, `LUCY_DF_TRUNC_BLK=1` |
| **V100 PCIe 2x/4x32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` / `TP2 x 2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1` |
| **P100 PCIe 2x/4x16GB** | `p100` | Qwen4-35B-A3B | `TP2` / `TP2 x 2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_KV_POOL_GB=1.3`, `LUCY_BATCH_DFLASH2=0`, `LUCY_BATCH_MTP=0` |

> Place each 2-GPU TP2 pair on the same CPU socket / PCIe root for lowest DDIO AllReduce latency. For P100 AWQ-only deployments without `FITQ 5.1bpw`, set `LUCY_SM60_NO_FAST_MOE=1`.

## Run

Run `./rust/target/release/lucy-engine --help` to inspect all CLI modes and environment variables.

### V100 125B TP4 Serving (FITQ 5.1bpw + 4-Rank Sharded Batched DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

### V100 35B TP2 Serving (FITQ 5.1bpw + Batched `B=16` DFlash2)
```bash
# Island A (GPUs 0,1)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-b16 \
LUCY_BATCH_DFLASH2=1 LUCY_KV_POOL_GB=5.0 \
LUCY_SERVE_MTP_K=15 LUCY_SUFFIX_MAX_K=15 \
LUCY_DF_CONF_THRESH=0.0 LUCY_DF_SURV_THRESH=0.20 LUCY_DF_BUCKET=1 LUCY_DF_TRUNC_BLK=1 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 131072 lucy-qwen4-35b-a3b-tp2
```

### P100 35B TP2 Serving (FITQ 5.1bpw + Native `sm_60` `__hfma2`)
```bash
# Island A (GPUs 0,1 — add GPUs 2,3 on :18092 for 4-GPU TP2x2)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-drafter \
LUCY_BATCH_MTP=0 LUCY_BATCH_DFLASH2=0 LUCY_KV_POOL_GB=1.3 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 32 32768 lucy-qwen4-35b-a3b-tp2
```

### Smart Router (`--serve-router`)
Prefix-affinity (HRW) routing across multiple islands, burst load balancing, health-checked failover, priority forwarding, and zero-buffering SSE streaming. Set `LUCY_ROUTER_READ_SECS=0` to disable fixed read timeouts for long-running agentic sessions:
```bash
LUCY_ROUTER_READ_SECS=0 ./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend lucy-qwen4-flash-next=127.0.0.1:18089 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18090 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18091 \
  --alias auto=lucy-qwen4-35b-a3b-tp2 --alias fast=lucy-qwen4-35b-a3b-tp2 --alias smart=lucy-qwen4-flash-next \
  --default-model lucy-qwen4-35b-a3b-tp2
```

## Thinking Budget & Reasoning Effort Control

All serving backends (`--serve-fn`, `--serve-q35`, `--serve-q35-tp2`) and `--serve-router` enforce per-request thinking controls with speculative-safe `</think>` boundary clamping:

- **JSON fields**: `thinking_token_budget` (`>= 0` or `-1` unlimited), `reasoning_effort` (`off`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `enable_thinking`, `thinking: { type, budget_tokens }`, `reasoning: { effort }`, `output_config: { effort }`, and `chat_template_kwargs`.
- **HTTP headers**: `X-Lucy-Thinking-Budget` and `X-Lucy-Reasoning-Effort` (responses emit `X-Lucy-Think-Budget`, `X-Lucy-Reasoning-Effort`, `X-Lucy-Think-Tokens`, `X-Lucy-Think-Forced`, plus `usage.completion_tokens_details.reasoning_tokens`).
- **Effort budget overrides**: `LUCY_EFFORT_MINIMAL_BUDGET` (`128`), `LUCY_EFFORT_LOW_BUDGET` (`512`), `LUCY_EFFORT_MEDIUM_BUDGET` (`2048`), `LUCY_EFFORT_HIGH_BUDGET` (`8192`), `LUCY_EFFORT_XHIGH_BUDGET` (unlimited).
- **Answer-scoped `max_tokens`**: By default (`LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS=1`), `<think>...</think>` reasoning tokens do not consume `max_tokens` (bounded by `LUCY_MAX_THINK_SAFETY=16384`; default `max_tokens=4096` via `LUCY_DEFAULT_MAX_TOKENS`).

## License

MIT
