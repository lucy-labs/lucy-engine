# Lucy Engine (v1.5)

[English](README.md) | [한국어](README_KO.md)

파이썬 런타임 오버헤드 없이 순수 **Rust + 커스텀 CUDA 커널**로 바닥부터 구현한 데이터센터 레거시 GPU(**NVIDIA Tesla V100 `sm_70`**, **Tesla P100 `sm_60`**) 전용 고성능 LLM 추론 엔진입니다.

![Lucy Engine v1.5 아키텍처 및 개요](docs/lucy_v15_overview_ko.png)

## 핵심 특징

| 영역 | 구현 기능 |
| --- | --- |
| **파이썬 0% 단일 바이너리** | 순수 Rust OpenAI 호환 HTTP/SSE 서버(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`), 내장 BPE 토크나이저(청크 단위 조각 캐시 포함), `<think>` 추론 분리, 다회차 고유 `tool_call` ID 생성, `tools`/`tool_choice`, `response_format`(`json_object` / `json_schema`). |
| **커스텀 양자화 CUDA 커널** | Zero-spill `FITQ 5.1bpw` MoE(디코드 `g8pf` `M=4..64`·이중 FWHT128 퓨전·소프트웨어 파이프라인 무-아토믹 `64x64` WMMA 프리필), 레지스터 파이프라인 `sm_70` W8A16 WMMA(`BK64` `32x64`/`64x64`, `M=5..64` 융합 HC `down+silu+inj`·GDN 듀얼 및 청크와이즈 `WY` `dv=32` WMMA·GQA 트리플·Router TopK-256·공유 전문가), `W4A8-g128`(`dp4a`), `512`스레드 `93KB` 동적 공유메모리 `Paged-Q8` GQA + Split-K(최대 `M=128` 디코드 및 짧은 접미 프리필), 벡터화 `TopK-16`, CUDA Graph 배치 디코딩. |
| **Pascal `sm_60` 네이티브 `__hfma2`** | P100의 소프트웨어 `dp4a` 에뮬레이션을 IEEE-754 반정밀도 비트 조립(`0x5000 = 32.0`, 편향 `-39.15625`) 기반 네이티브 `__hfma2` FITQ/W8A16 커널과 `M>=2` cuBLAS GEMM으로 교체해 실측 처리량 +50.9% 향상. |
| **적응형 · 무손실 `T > 0` 배치 투기 디코딩** | **35B TP2** 및 **125B TP4** 모두 배치 DFlash2(`C=1..32`, `B=8/16`) 지원. `C=1` 읽기 전용 GDN 검증 + 3-커널 커밋, **`C=1` 및 `C=2..32` 배치·혼합 온도 무손실 `T > 0` 기각 투기 샘플링**, 4-버킷 생존 컷오프(`LUCY_DF_SURV_THRESH`, `LUCY_DF_BUCKET`, `LUCY_DF_TRUNC_BLK`), 125B 4-랭크 분산 W8A16 드래프터, 실시간 EMA `auto_k`, 하이브리드 MTP 및 무비용 `Suffix` 드래프트 통합. |
| **사고 길이 예산 · 추론 강도 제어** | 요청별 `thinking_token_budget`, `reasoning_effort`(`off`..`xhigh`), HTTP 헤더를 35B·125B·스마트 라우터 전 구간에서 일관 강제. 투기 경계 안전 `</think>` 종료와 본문 전용 `max_tokens` 분리 지원. |
| **메모리 · 프리픽스 캐시 계층** | 활성 페이지만 동적 할당하는 `Paged-Q8` `KvPagePool`(`1.04M–2.60M` 토큰), GPU 연속 패킹 KV gather/scatter(`~62 ms` 웜 32K 복원) 및 턴 경계 스냅샷 기반 GQA+GDN+PLE 전체 상태 RAM 프리픽스 캐시, NVMe 영구 창고(`LUCY_PREFIX_DISK_DIR`), VRAM 0 호스트 RAM PLE 스트리밍. |
| **다중 섬 스마트 라우터** | Prefix 고정(HRW) 라우팅, 버스트 균등 분산, 우선순위 큐(`-100..100`), 헬스체크 장애 우회, 장기 에이전틱 작업을 위한 무제한 읽기(`LUCY_ROUTER_READ_SECS=0`) 지원. |
| **멀티 GPU 인터커넥트** | **V100 (`sm_70`)**: NVLink P2P `uint4x4` AllReduce + 벡터화 `uint4` HyperConnection 주입(`H=2048`/`2560`). **V100/P100 PCIe (`sm_70`/`sm_60`)**: PCIe Gen3 DDIO 무복사 AllReduce + 하드웨어 스트림 배리어. |

## 실측 벤치마크 요약

전 항목을 OpenAI HTTP/SSE 실기 엔드포인트에서 측정했으며(`FITQ 5.1bpw`, `0 NaN`, 비정상 출력 `0건`, CUDA `Xid 0건`), 공정 비교를 위해 **4-GPU 단위 기준**으로 정리했습니다(8장 V100 호스트는 `TP2x4` 또는 `TP4x2`로 선형 확장됩니다).

| 구성 (4-GPU 실측 기준) | 양자화 · 커널 경로 | `C=1` 산문 / 정형 JSON / 코드 피크 | `C=16` 정형 JSON | `C=32` 산문 / 정형 JSON | 최대 합산 처리량 |
| --- | --- | ---: | ---: | ---: | ---: |
| **V100 4x32GB** · Qwen4-35B-A3B (`TP2x2`) | `FITQ 5.1bpw` + 파이프라인 `sm_70` WMMA + `B=16` DFlash2 | `169.6 / 474.3 / 625.1` | `2,036.8` | `1,780.4 / 2,472.3` | **2,737.0 tok/s** (`C=64` 정형) |
| **V100 4x32GB** · Qwen3.8-Flash-Next 125B (`TP4`) | `FITQ 5.1bpw` + 4-랭크 분산 배치 DFlash2 | `106.2 / 108.0 / 155.3` | **623.7** | `433.5 / 594.6` | **623.7 tok/s** (`C=16` 정형) |
| **P100 4x16GB** · Qwen4-35B-A3B (`TP2x2`) | `FITQ 5.1bpw` + `sm_60` 네이티브 `__hfma2` + cuBLAS | `69.1 / 99.7 / 107.7` | `316.3` | `409.4 / 408.6` | **453.8 tok/s** (`C=64` 정형) |

### 장문 프리필 및 무손실 `T=0.7` 투기 샘플링 (V100 Qwen4-35B-A3B)

| 항목 | 측정 범위 | 실측 수치 | 비고 |
| --- | --- | ---: | --- |
| **콜드 프리필 `4K` / `16K` / `32K`** | `2x V100` (`TP2`) | **`4,698` / `5,296` / `4,698` tok/s** | `0.865s` (4K) · `3.144s` (16K) · `6.900s` (32K, **2.09×** 가속) |
| **웜 `32K` 프리픽스 캐시 히트** | `2x V100` (`TP2`) | **`62.4 ms` TTFT** | GPU 연속 패킹 KV gather/scatter (콜드 대비 **115×**, 비트 일치) |
| **무손실 `T=0.7` (`top_p=0.9`) `C=1`** | `2x V100` (`TP2`) | **평균 `386.7` / 피크 `587.3` tok/s** | 8종 벤치마크 기준 (비투기 `134.4 tok/s` 대비 **2.88×**) |
| **무손실 `T=0.7` 배치 `C=32` / `C=64`** | `4x V100` (`TP2x2`) | **`1,671.6` (산문) / `2,031.8` (정형) tok/s** | `T=0.0` 대비 `93.9%–96.9%` 유지 · `T=0.0`/`0.7` 혼합 배치 지원 |

![4-GPU 실기 서빙 3종 통합 벤치마크](docs/lucy_v15_3way_report_ko.png)

## 빌드 방법

환경에 맞는 프로필을 지정해 CUDA 커널 라이브러리와 Rust 바이너리를 한 번에 빌드할 수 있습니다.

```bash
# V100 SXM2 / NVLink (sm_70 — TP4 / TP4x2)
./build.sh v100-nvlink

# V100 PCIe (NVLink 없음, sm_70 + PCIe DDIO — TP2 / TP2x2 / TP2x4)
./build.sh v100-pcie

# P100 PCIe (sm_60 네이티브 __hfma2 + PCIe DDIO — TP2 / TP2x2)
./build.sh p100
```

## 하드웨어 구성별 권장 옵션

| 하드웨어 구성 | 빌드 프로필 | 모델 | 병렬 · 섬 구성 | 권장 옵션 |
| --- | --- | --- | --- | --- |
| **V100 SXM2 4x/8x32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4` / `TP4 x 2` | `--serve-fn`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=7` |
| **V100 SXM2 4x/8x32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP2 x 2` / `TP2 x 4` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=15`, `LUCY_DF_SURV_THRESH=0.20`, `LUCY_DF_BUCKET=1`, `LUCY_DF_TRUNC_BLK=1` |
| **V100 PCIe 2x/4x32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` / `TP2 x 2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1` |
| **P100 PCIe 2x/4x16GB** | `p100` | Qwen4-35B-A3B | `TP2` / `TP2 x 2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_KV_POOL_GB=1.3`, `LUCY_BATCH_DFLASH2=0`, `LUCY_BATCH_MTP=0` |

> DDIO AllReduce 지연 시간을 최소화하려면 TP2 2장씩 같은 CPU 소켓(같은 PCIe 루트)에 묶는 것을 권장합니다. P100에서 `FITQ 5.1bpw` 없이 AWQ만 단독 실행할 때는 `LUCY_SM60_NO_FAST_MOE=1`을 지정하세요.

## 실행 예시

전체 CLI 옵션과 환경변수는 `./rust/target/release/lucy-engine --help`로 확인할 수 있습니다.

### V100 125B TP4 서빙 (FITQ 5.1bpw + 4-랭크 분산 배치 DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

### V100 35B TP2 서빙 (FITQ 5.1bpw + 배치 `B=16` DFlash2)
```bash
# 섬 A (GPU 0,1)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-b16 \
LUCY_BATCH_DFLASH2=1 LUCY_KV_POOL_GB=5.0 \
LUCY_SERVE_MTP_K=15 LUCY_SUFFIX_MAX_K=15 \
LUCY_DF_CONF_THRESH=0.0 LUCY_DF_SURV_THRESH=0.20 LUCY_DF_BUCKET=1 LUCY_DF_TRUNC_BLK=1 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 131072 lucy-qwen4-35b-a3b-tp2
```

### P100 35B TP2 서빙 (FITQ 5.1bpw + 네이티브 `sm_60` `__hfma2`)
```bash
# 섬 A (GPU 0,1 — 4장 TP2x2 구성 시 GPU 2,3을 :18092로 추가)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-drafter \
LUCY_BATCH_MTP=0 LUCY_BATCH_DFLASH2=0 LUCY_KV_POOL_GB=1.3 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 32 32768 lucy-qwen4-35b-a3b-tp2
```

### 스마트 라우터 (`--serve-router`)
다중 백엔드 Prefix 고정(HRW) 라우팅, 버스트 균등 분산, 헬스체크 장애 우회, 요청 우선순위 전달, 무지연 SSE 스트리밍을 제공합니다. 긴 에이전틱 작업에서 고정 읽기 타임아웃을 해제하려면 `LUCY_ROUTER_READ_SECS=0`을 설정하세요.
```bash
LUCY_ROUTER_READ_SECS=0 ./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend lucy-qwen4-flash-next=127.0.0.1:18089 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18090 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18091 \
  --alias auto=lucy-qwen4-35b-a3b-tp2 --alias fast=lucy-qwen4-35b-a3b-tp2 --alias smart=lucy-qwen4-flash-next \
  --default-model lucy-qwen4-35b-a3b-tp2
```

## 사고 길이 예산 및 추론 강도 제어

모든 서빙 백엔드(`--serve-fn`, `--serve-q35`, `--serve-q35-tp2`)와 `--serve-router`에서 투기 디코딩 경계를 깨지 않는 요청별 사고 길이 제어를 지원합니다.

- **JSON 요청 필드**: `thinking_token_budget`(`>= 0` 또는 `-1` 무제한), `reasoning_effort`(`off`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `enable_thinking`, `thinking: { type, budget_tokens }`, `reasoning: { effort }`, `output_config: { effort }`, `chat_template_kwargs`.
- **HTTP 헤더**: 요청 `X-Lucy-Thinking-Budget` · `X-Lucy-Reasoning-Effort`, 응답 `X-Lucy-Think-Budget` · `X-Lucy-Reasoning-Effort` · `X-Lucy-Think-Tokens` · `X-Lucy-Think-Forced`, 그리고 `usage.completion_tokens_details.reasoning_tokens`.
- **단계별 기본 예산 오버라이드**: `LUCY_EFFORT_MINIMAL_BUDGET`(`128`), `LUCY_EFFORT_LOW_BUDGET`(`512`), `LUCY_EFFORT_MEDIUM_BUDGET`(`2048`), `LUCY_EFFORT_HIGH_BUDGET`(`8192`), `LUCY_EFFORT_XHIGH_BUDGET`(무제한).
- **본문 전용 `max_tokens` 분리**: 기본값(`LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS=1`)에서 `<think>...</think>` 사고 토큰은 `max_tokens`를 차감하지 않으며(`LUCY_MAX_THINK_SAFETY=16384` 안전 상한 유지), 미지정 기본값은 `4096`(`LUCY_DEFAULT_MAX_TOKENS`)입니다.

## 라이선스

MIT
