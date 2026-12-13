# Lucy Engine (v1.5)

[English](README.md) | [한국어](README_KO.md)

파이썬 런타임 오버헤드 없이 순수 **Rust + 커스텀 CUDA 커널**로 직접 구현한 데이터센터 레거시 GPU(**NVIDIA Tesla V100 `sm_70`**, **Tesla P100 `sm_60`**) 전용 고성능 LLM 추론 엔진입니다.

## 핵심 특징

| 영역 | 구현 기능 |
| --- | --- |
| **다중 슬롯 동시 서빙 · 우선순위 큐** | **125B 최대 64슬롯 · 35B 최대 32슬롯** 연속 배칭 및 CUDA Graph 배치 디코딩(`B=4` 실측 35B **268 tok/s**, 125B **199 tok/s**). 요청별 `"priority"` JSON 필드 및 `X-Lucy-Priority` 헤더(`-100..100`, 동일 우선순위 FIFO) 지원. |
| **동적 Paged Q8 KV 풀** | `KvPagePool`로 활성 페이지만 동적 할당 — 35B TP2 기준 **5 GiB VRAM으로 1.04M 토큰** KV 풀 운용. |
| **RAM 프리픽스 캐시 · NVMe 영구 KV 창고** | GQA KV뿐 아니라 GDN 순환 상태·PLE 상태까지 시스템 RAM(`LUCY_RAM_PREFIX_GB=128`)에 보관해 `RestoreFull` 즉시 복원. `LUCY_PREFIX_DISK_DIR` 지정 시 NVMe 디스크에 영구 저장해 재기동 후에도 재사용. |
| **0-VRAM CPU RAM PLE 스트리밍** | 대용량 PLE 임베딩 테이블을 호스트 RAM(`HostPleTable`)에 상주시켜 **VRAM 소비 0**으로 스트리밍 조회. |
| **커스텀 양자화 CUDA 커널** | `FITQ 5.1bpw`(가중치 재사용 다중 토큰 MoE), `W4A8-g128`(`dp4a`), Dense `W8A16`, `Paged-Q8` Split-K GQA, CUDA Graph 캡처. |
| **적응형 투기 디코딩** | **125B TP4**: 2상태 하이브리드(`MTP-3` ↔ `DFlash2-64K` + 무비용 `Suffix`, HTTP **82–109 tok/s**). **35B TP2**: `KO-FITQ-5.1bpw` + `MTP-4` + 동적 `Suffix`(`K≤8`, HTTP **113–134 tok/s**). |
| **파이썬 0% OpenAI 호환 API** | 단일 Rust 바이너리 HTTP/SSE 서버(`/v1/chat/completions`, `/v1/completions`, `/v1/models`), `<think>` 추론 분리, `tools` · `tool_choice`(`none` / `auto` / `required` / 함수 지정), `response_format`(`json_object` / `json_schema`, 코드 펜스 자동 제거). |
| **멀티 GPU 텐서 병렬화** | **V100 (`sm_70`)**: NVLink P2P AllReduce + 융합 HyperConnection 주입. **V100/P100 PCIe (`sm_70`/`sm_60`)**: PCIe Gen3 DDIO Zero-Copy AllReduce + 하드웨어 스트림 배리어. |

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

### FITQ 5.1bpw (`FITQ_T5`), Suffix 및 MTP/DFlash2-64K 하이브리드 (V100)

GGUF 디렉터리의 5.125bpw `FITQ_T5` MoE 가중치(`cnt==2` 다중 토큰 가중치 재사용 커널 포함)를 기본 체크포인트에 오버레이하면 V100 환경에서 Q6~Q8에 근접한 정밀도(`0 NaN`)로 125B TP4와 35B TP2를 모두 서빙할 수 있습니다.

**125B TP4 HTTP 서빙 (`--serve-fn`) — FITQ 5.1bpw + Suffix + MTP-3/DFlash2-64K 하이브리드** (V100 4×32GB 실측: 한국어 산문 비사고 `81.82 tok/s` / 사고 `109.40 tok/s`, 파이썬 코드 `105.03 tok/s`, 한국어 JSON `108.66 tok/s`, 다중 슬롯 연속 배칭 자동 폴백):
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
LUCY_DFLASH2_DIR=./models/vx-p6-ko-dflash2-gen3 \
LUCY_HYBRID_DFLASH2=1 LUCY_HYBRID_KMTP=3 LUCY_HYBRID_PROMOTE_K=3 \
LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

**35B TP2 HTTP 서빙 (`--serve-q35-tp2`) — KO-FITQ 5.1bpw + MTP-4 + Suffix** (V100 2×32GB 실측: 한국어 산문 `115.74 tok/s`, 파이썬 코드 `127.90 tok/s`, 한국어 JSON `120.55 tok/s`, Paged Q8 KV 풀 `1.04M tok`):
```bash
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-ko-fitq-5.1bpw \
LUCY_KV_POOL_GB=5 LUCY_SERVE_MTP_K=4 LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 32768 lucy-qwen4-35b-a3b-tp2
```

**단일 OpenAI 스마트 라우터 (`--serve-router`)** — 다중 백엔드 Prefix 고정 라우팅(HRW), 헬스체크 기반 장애 우회, 요청 우선순위 전달, 무지연 SSE 스트리밍 중계:
```bash
./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend lucy-qwen4-flash-next=127.0.0.1:18089 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18090 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18091 \
  --alias auto=lucy-qwen4-35b-a3b-tp2 --alias fast=lucy-qwen4-35b-a3b-tp2 --alias smart=lucy-qwen4-flash-next \
  --default-model lucy-qwen4-35b-a3b-tp2
```

**사고 모델 본문 전용 `max_tokens` 분리**: 기본값(`LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS=1`)에서 `<think>...</think>` 사고 토큰은 요청의 `max_tokens`를 차감하지 않고(`LUCY_MAX_THINK_SAFETY=16384` 안전 상한 유지), `</think>` 이후 본문 시작부터 `max_tokens`를 계산해 빈 답·중간 끊김을 방지합니다. 미지정 기본값은 `4096`(`LUCY_DEFAULT_MAX_TOKENS`)입니다.

**125B CLI 생성 (`--gen-fn-mtp`) — 이중 CUDA Graph 하이브리드** (V100 4×32GB 실측: 파이썬 코드 `135.5 tok/s`, 한국어 JSON `115.4 tok/s`, 한국어 산문 `83.6 tok/s`):
```bash
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/vx-p6-ko-dflash2-gen3 \
LUCY_HYBRID_DFLASH2=1 LUCY_HYBRID_KMTP=3 LUCY_HYBRID_PROMOTE_K=3 \
LUCY_SUFFIX_DRAFT=1 \
  ./rust/target/release/lucy-engine --gen-fn-mtp ./models/qwen38-flash-next-awq 7 128
```

## 라이선스

MIT
