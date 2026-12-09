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

### Tesla V100 SXM2 / NVLink (`sm_70`)
```bash
cd cuda && ./build_sm70.sh
cd ../rust && cargo build --release --features cuda
```

### Tesla V100 PCIe (`sm_70`, TP2 without NVLink)
```bash
cd cuda && ./build_sm70_pcie.sh
cd ../rust && cargo build --release --features cuda
```

### Tesla P100 (`sm_60`)
```bash
cd cuda && ./build_sm60.sh
cd ../rust && cargo build --release --features cuda
```

## Run

### V100 TP4 Serving (125B)
```bash
LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine   --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

### V100 PCIe TP2 Serving (35B, 16GB×2 or 32GB×2)
```bash
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```
> Place both PCIe V100 cards on the same CPU socket / PCIe root for lowest DDIO AllReduce latency. `LUCY_SM60_NO_FAST_MOE=1` is not needed on `sm_70`.

### P100 TP2 Serving (35B)
```bash
CUDA_MODULE_LOADING=EAGER LUCY_SM60_NO_FAST_MOE=1 LUCY_SERVE_MTP_K=0 LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine   --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```

## License

MIT
