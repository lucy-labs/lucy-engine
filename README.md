# Lucy Engine (v1.5)

[English](README.md) | [한국어](README_KO.md)

Pure-Rust + custom CUDA inference engine built from scratch for legacy datacenter GPUs (**NVIDIA Tesla V100 `sm_70`** and **Tesla P100 `sm_60`**) with zero Python runtime overhead.

> **한국어 요약**: 파이썬 런타임 없이 순수 Rust + 커스텀 CUDA 커널로 구현한 V100(`sm_70`) · P100(`sm_60`) 전용 LLM 추론 엔진입니다. 자세한 한국어 설명은 [README_KO.md](README_KO.md)를 참고하세요.

## Key Features

- **Zero-Python Pure Rust Runtime**: OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`), continuous batching, slot-indexed paged KV cache, and host RAM prefix caching.
- **Custom Quantized CUDA Kernels**:
  - MoE `W4A8-g128` (`dp4a` fused dequant + GEMV/GEMM) and Dense `W8A16` projections.
  - Paged INT8 (`Paged-Q8`) KV cache with Split-K GQA decoding.
  - Multi-Token Prediction (`MTP-3` / `MTP-4`) with adaptive speculative verification and CUDA Graph capture.
- **Multi-GPU Tensor Parallelism**:
  - **V100 (`sm_70`)**: NVLink P2P AllReduce + fused HyperConnection injection (`TP4 x 2` on 8x V100-32GB).
  - **P100 (`sm_60`)**: PCIe Gen3 DDIO zero-copy AllReduce with hardware stream barriers (`cuStreamWriteValue32` / `cuStreamWaitValue32`) and CUDA Graph ping-pong synchronization (`TP2 x 2` on 4x P100-16GB).

## Benchmark Summary

All runs verified at `0 NaN` and `0` corrupt outputs.

| Configuration | Quantization | Single-Stream Peak | CLI No-MTP | CLI MTP-5 | Multi-Batch Aggregate | KV Cache Pool |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **V100 8x32GB** · Qwen3.8-Flash-Next 125B (TP4x2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **170.5–181.8 tok/s** (MTP-4) | 100.50 tok/s | 94.00 tok/s | **653.0 tok/s** (`2x M=8`) | 2.60M tok |
| **V100 8x32GB** · Qwen4-35B-A3B (TP4x2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **178.4 tok/s** (MTP-3) | 134.70 tok/s | 127.11 tok/s | **1,835.4 tok/s** (`2x M=32`) | 1.56M tok |
| **P100 4x16GB** · Qwen4-35B-A3B (TP2x2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **72.8 tok/s** (MTP-0) | 69.01 tok/s | 32.57 tok/s | **384.4 tok/s** (`2x M=32`) | 1.45M tok |

![3-Way Benchmark Comparison](docs/lucy_v15_3way_report.png)

## Build

Use the unified build script to compile both the CUDA library and the Rust binary with the matching interconnect profile:

```bash
# V100 SXM2 / NVLink (sm_70 — TP4 / TP4x2)
./build.sh v100-nvlink

# V100 PCIe without NVLink (sm_70 + PCIe DDIO — TP2 / TP2x2 / TP2x4)
./build.sh v100-pcie

# P100 PCIe (sm_60 + PCIe DDIO — TP2 / TP2x2)
./build.sh p100
```

## Configuration Matrix

| Hardware Setup | Build Profile | Model | Mode / Islands | Recommended Flags |
| --- | --- | --- | --- | --- |
| **V100 SXM2 8×32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4 × 2` (`0` + `1`) | `--serve-fn`, `LUCY_SERVE_MTP_K=4` |
| **V100 SXM2 8×32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP4 × 2` (`0` + `1`) | `--serve-q35`, `LUCY_SERVE_MTP_K=3` |
| **V100 SXM2 4×32GB** | `v100-nvlink` | 125B or 35B | `TP4` (`0`) | `--serve-fn` / `--serve-q35` |
| **V100 PCIe 2×16GB / 2×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` (`0,1`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **V100 PCIe 4×16GB / 4×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2 × 2` (`0,1` + `2,3`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **V100 8×32GB (High Concurrency)** | `v100-pcie` | Qwen4-35B-A3B | `TP2 × 4` (`0,1`..`6,7`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **P100 PCIe 2×16GB / 4×16GB** | `p100` | Qwen4-35B-A3B | `TP2` / `TP2 × 2` | `--serve-q35-tp2`, `LUCY_SM60_NO_FAST_MOE=1`, `LUCY_SERVE_MTP_K=0` (or `3` for code) |

## Run

Run `./rust/target/release/lucy-engine --help` to see all CLI modes and environment variables.

### V100 SXM2 TP4 Serving (125B — 1 or 2 Islands)
```bash
# Island 0 (GPUs 0-3)
LUCY_SERVE_MTP_K=4 ./rust/target/release/lucy-engine \
  --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next

# Island 1 (GPUs 4-7, optional second island)
LUCY_SERVE_MTP_K=4 ./rust/target/release/lucy-engine \
  --serve-fn ./models/qwen38-flash-next-awq 1 0.0.0.0:18090 64 131072 lucy-qwen4-flash-next
```

### V100 PCIe / Multi-Island TP2 Serving (35B — 2 GPUs per Island)
```bash
# Island A (GPUs 0,1)
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b

# Island B (GPUs 2,3 — add more processes for 4,5 / 6,7 on 4- or 8-GPU hosts)
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 2,3 0.0.0.0:18092 64 131072 lucy-qwen4-35b-a3b
```
> Place each 2-GPU pair on the same CPU socket / PCIe root for lowest DDIO AllReduce latency. `LUCY_SM60_NO_FAST_MOE=1` is not needed on `sm_70`.

### P100 PCIe TP2 Serving (35B — 2 GPUs per Island)
```bash
# Island A (GPUs 0,1)
CUDA_MODULE_LOADING=EAGER LUCY_SM60_NO_FAST_MOE=1 LUCY_SERVE_MTP_K=0 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```

### FITQ 5.1bpw (`FITQ_T5`), Suffix & MTP/DFlash2-64K Hybrid (V100)

Overlay 5.125bpw `FITQ_T5` MoE experts (with `cnt==2` multi-token weight reuse) from a GGUF directory onto the base checkpoint for near-Q6/Q8 precision (`0 NaN`) on both 125B TP4 and 35B TP2.

**125B TP4 Live HTTP Serving (`--serve-fn`) — FITQ 5.1bpw + Suffix + MTP-3/DFlash2-64K Hybrid** (`81.82 tok/s` non-thinking / `109.40 tok/s` thinking Korean prose, `105.03 tok/s` Python code, `108.66 tok/s` Korean JSON on 4× V100-32GB, with automatic multi-slot continuous-batching fallback):
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
LUCY_DFLASH2_DIR=./models/vx-p6-ko-dflash2-gen3 \
LUCY_HYBRID_DFLASH2=1 LUCY_HYBRID_KMTP=3 LUCY_HYBRID_PROMOTE_K=3 \
LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

**35B TP2 Live HTTP Serving (`--serve-q35-tp2`) — KO-FITQ 5.1bpw + MTP-4 + Suffix** (`115.74 tok/s` Korean prose, `127.90 tok/s` Python code, `120.55 tok/s` Korean JSON on 2× V100-32GB, `1.04M tok` paged Q8 KV pool):
```bash
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-ko-fitq-5.1bpw \
LUCY_KV_POOL_GB=5 LUCY_SERVE_MTP_K=4 LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 32768 lucy-qwen4-35b-a3b-tp2
```

**125B CLI Generation (`--gen-fn-mtp`) — Dual CUDA-Graph Hybrid** (`135.5 tok/s` Python code, `115.4 tok/s` Korean JSON, `83.6 tok/s` Korean prose on 4× V100-32GB):
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/vx-p6-ko-dflash2-gen3 \
LUCY_HYBRID_DFLASH2=1 LUCY_HYBRID_KMTP=3 LUCY_HYBRID_PROMOTE_K=3 \
LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --gen-fn-mtp ./models/qwen38-flash-next-awq 7 128
```

## License

MIT
