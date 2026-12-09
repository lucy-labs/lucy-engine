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

환경에 맞는 프로필 하나만 지정해 CUDA 라이브러리와 Rust 바이너리를 한 번에 빌드할 수 있습니다.

```bash
# V100 SXM2 / NVLink (sm_70 — TP4 / TP4×2)
./build.sh v100-nvlink

# V100 PCIe (NVLink 없음, sm_70 + PCIe DDIO — TP2 / TP2×2 / TP2×4)
./build.sh v100-pcie

# P100 PCIe (sm_60 + PCIe DDIO — TP2 / TP2×2)
./build.sh p100
```

## 하드웨어 구성별 권장 옵션

| 하드웨어 구성 | 빌드 프로필 | 모델 | 병렬·섬 구성 | 권장 옵션 |
| --- | --- | --- | --- | --- |
| **V100 SXM2 8×32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4 × 2` (`0` + `1`) | `--serve-fn`, `LUCY_SERVE_MTP_K=4` |
| **V100 SXM2 8×32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP4 × 2` (`0` + `1`) | `--serve-q35`, `LUCY_SERVE_MTP_K=3` |
| **V100 SXM2 4×32GB** | `v100-nvlink` | 125B 또는 35B | `TP4` (`0`) | `--serve-fn` / `--serve-q35` |
| **V100 PCIe 2×16GB / 2×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` (`0,1`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **V100 PCIe 4×16GB / 4×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2 × 2` (`0,1` + `2,3`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **V100 8×32GB (다중 섬)** | `v100-pcie` | Qwen4-35B-A3B | `TP2 × 4` (`0,1`..`6,7`) | `--serve-q35-tp2`, `LUCY_SERVE_MTP_K=3` |
| **P100 PCIe 2×16GB / 4×16GB** | `p100` | Qwen4-35B-A3B | `TP2` / `TP2 × 2` | `--serve-q35-tp2`, `LUCY_SM60_NO_FAST_MOE=1`, `LUCY_SERVE_MTP_K=0` (코드는 `3`) |

## 실행 예시

전체 CLI 옵션과 환경변수는 `./rust/target/release/lucy-engine --help`로 확인할 수 있습니다.

### V100 SXM2 TP4 서빙 (125B — 1섬 또는 2섬)
```bash
# 섬 0 (GPU 0-3)
LUCY_SERVE_MTP_K=4 ./rust/target/release/lucy-engine \
  --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next

# 섬 1 (GPU 4-7, 8장 환경에서 추가 실행)
LUCY_SERVE_MTP_K=4 ./rust/target/release/lucy-engine \
  --serve-fn ./models/qwen38-flash-next-awq 1 0.0.0.0:18090 64 131072 lucy-qwen4-flash-next
```

### V100 PCIe / 멀티 섬 TP2 서빙 (35B — 섬당 2장)
```bash
# 섬 A (GPU 0,1)
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b

# 섬 B (GPU 2,3 — 4장/8장 환경에서는 4,5 / 6,7로 포트만 달리해 추가 실행)
CUDA_MODULE_LOADING=EAGER LUCY_SERVE_MTP_K=3 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 2,3 0.0.0.0:18092 64 131072 lucy-qwen4-35b-a3b
```
> DDIO AllReduce 지연 시간을 최소화하려면 2장씩 같은 CPU 소켓(같은 PCIe 루트/스위치)에 묶는 것을 권장합니다. `sm_70`에서는 `LUCY_SM60_NO_FAST_MOE=1`을 넣지 않아도 됩니다.

### P100 PCIe TP2 서빙 (35B — 섬당 2장)
```bash
# 섬 A (GPU 0,1)
CUDA_MODULE_LOADING=EAGER LUCY_SM60_NO_FAST_MOE=1 LUCY_SERVE_MTP_K=0 ./rust/target/release/lucy-engine \
  --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 64 131072 lucy-qwen4-35b-a3b
```

### 125B FITQ 5.1bpw (`FITQ_T5`) 및 MTP + DFlash2-64K 하이브리드 (V100 4×32GB)

GGUF 디렉터리의 5.125bpw `FITQ_T5` MoE 가중치를 125B 기본 체크포인트에 오버레이하면 V100 1섬(4장 128GB) 안에 Q6~Q8에 근접한 정밀도로 수납할 수 있습니다(`0 NaN`, No-MTP `91.3 tok/s`, MTP-4 서빙 한국어 `85.3` / 코드 `115.3 tok/s`):
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw LUCY_SERVE_MTP_K=4 ./rust/target/release/lucy-engine \
  --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

CLI 생성에서 이중 CUDA Graph 기반 **MTP-3 + DFlash2-64K** 하이브리드 핸드오프를 함께 켜면 V100 4장 기준으로 파이썬 코드 `140.9 tok/s`, 한국어 JSON `126.3 tok/s`, 한국어 산문 `77.4 tok/s`까지 가속됩니다:
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/vx-p6-ko-dflash2-gen3 \
LUCY_HYBRID_DFLASH2=1 LUCY_HYBRID_KMTP=3 \
  ./rust/target/release/lucy-engine --gen-fn-mtp ./models/qwen38-flash-next-awq 7 128
```

## 라이선스

MIT
