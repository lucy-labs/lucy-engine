# Lucy Engine (v1.5)

[English](README.md) | [한국어](README_KO.md)

파이썬 런타임 오버헤드 없이 순수 **Rust + 커스텀 CUDA 커널**로 직접 구현한 데이터센터 레거시 GPU(**NVIDIA Tesla V100 `sm_70`**, **Tesla P100 `sm_60`**) 전용 고성능 LLM 추론 엔진입니다.

## 핵심 특징

- **파이썬 0% 순수 Rust 서빙 런타임**: OpenAI 호환 HTTP API(`/v1/chat/completions`, `/v1/models`), 연속 배칭(Continuous Batching), 슬롯 인덱싱 Paged KV 캐시, 호스트 RAM 프리픽스 캐시를 단일 바이너리로 제공합니다.
- **커스텀 양자화 CUDA 커널**:
  - MoE `W4A8-g128`(`dp4a` 융합 역양자화 + GEMV/GEMM) 및 Dense `W8A16` 연산.
  - Paged INT8(`Paged-Q8`) KV 캐시 및 Split-K GQA 디코딩.
  - Multi-Token Prediction(`MTP-3` / `MTP-4`) 적응형 추측 검증 및 CUDA Graph 캡처.
- **멀티 GPU 텐서 병렬화**:
  - **V100 (`sm_70`)**: NVLink P2P AllReduce + 융합 HyperConnection 주입(8× V100-32GB `TP4 × 2`).
  - **P100 (`sm_60`)**: PCIe Gen3 DDIO Zero-Copy AllReduce, 하드웨어 스트림 배리어(`cuStreamWriteValue32` / `cuStreamWaitValue32`), CUDA Graph 핑퐁 동기화(4× P100-16GB `TP2 × 2`).

## 실측 벤치마크 요약

모든 구간에서 `0 NaN`, 비정상 출력 `0건`을 검증했습니다.

| 구성 | 양자화 스펙 | 단독 피크 | CLI No-MTP | CLI MTP-5 | 멀티배치 합산 | KV 캐시 풀 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **V100 8×32GB** · Qwen3.8-Flash-Next 125B (TP4×2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **170.5–181.8 tok/s** (MTP-4) | 100.50 tok/s | 94.00 tok/s | **653.0 tok/s** (`2× M=8`) | 2.60M tok |
| **V100 8×32GB** · Qwen4-35B-A3B (TP4×2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **178.4 tok/s** (MTP-3) | 134.70 tok/s | 127.11 tok/s | **1,835.4 tok/s** (`2× M=32`) | 1.56M tok |
| **P100 4×16GB** · Qwen4-35B-A3B (TP2×2) | MoE `W4A8-g128` / Dense `W8A16` / KV `Paged-Q8` | **72.8 tok/s** (MTP-0) | 69.01 tok/s | 32.57 tok/s | **384.4 tok/s** (`2× M=32`) | 1.45M tok |

![3종 벤치마크 비교](docs/lucy_v15_3way_report.png)

## 빌드 방법

### Tesla V100 SXM2 / NVLink (`sm_70`)
```bash
cd cuda && ./build_sm70.sh
cd ../rust && cargo build --release --features cuda
```

### Tesla V100 PCIe (`sm_70`, NVLink 없는 2장 구성)
```bash
cd cuda && ./build_sm70_pcie.sh
cd ../rust && cargo build --release --features cuda
```

### Tesla P100 (`sm_60`)
```bash
cd cuda && ./build_sm60.sh
cd ../rust && cargo build --release --features cuda
```

## 실행 예시

### V100 TP4 서빙 (125B)
```bash
LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine   --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

### V100 PCIe TP2 서빙 (35B, 16GB×2 또는 32GB×2)
```bash
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```
> DDIO AllReduce 지연 시간을 최소화하려면 두 장을 같은 CPU 소켓(같은 PCIe 루트/스위치)에 장착하는 것을 권장합니다. `sm_70`에서는 `LUCY_SM60_NO_FAST_MOE=1`을 넣지 않아도 됩니다.

### P100 TP2 서빙 (35B)
```bash
CUDA_MODULE_LOADING=EAGER LUCY_SM60_NO_FAST_MOE=1 LUCY_SERVE_MTP_K=0 LD_LIBRARY_PATH=./cuda/build ./rust/target/release/lucy-engine   --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```

## 라이선스

MIT
