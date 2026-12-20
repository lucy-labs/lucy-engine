<p align="center">
  <img src="docs/lucy_banner.png" alt="Lucy Engine — Tesla V100 · P100 전용 파이썬 0% 순수 Rust + 커스텀 CUDA LLM/VLM 엔진" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Pure%20Rust%202021-orange?style=flat-square&logo=rust" alt="Pure Rust">
  <img src="https://img.shields.io/badge/CUDA-Tesla%20V100%20sm__70%20%C2%B7%20P100%20sm__60%20%2B%20sm__75%2B-76B900?style=flat-square&logo=nvidia" alt="CUDA">
  <img src="https://img.shields.io/badge/Runtime-Zero%20Python%20%C2%B7%205%20MB%20Binary-0284C7?style=flat-square" alt="Zero Python">
  <img src="https://img.shields.io/badge/API-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Ollama%20%C2%B7%20Web%20UI-10B981?style=flat-square" alt="APIs">
  <a href="https://github.com/lucy-labs/lucy-engine/actions/workflows/ci.yml"><img src="https://github.com/lucy-labs/lucy-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.5"><img src="https://img.shields.io/github/v/release/lucy-labs/lucy-engine?style=flat-square&color=0ea5e9" alt="Release"></a>
  <img src="https://img.shields.io/badge/License-MIT-slate?style=flat-square" alt="MIT License">
</p>

<p align="center">
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#지원-모델-및-가용-컨텍스트">지원 모델</a> ·
  <a href="#실측-벤치마크-tesla-v100--p100">벤치마크</a> ·
  <a href="docs/precision.md">정밀도 검증</a> ·
  <a href="docs/community.md">타장비 비교</a> ·
  <a href="docs/changelog.md">변경 이력</a> ·
  <a href="README.md"><b>English</b></a>
</p>

---

**Lucy Engine**은 파이썬 런타임이나 컨테이너 오버헤드 없이, 순수 **Rust + 커스텀 CUDA 커널**을 **5 MB 단일 바이너리**로 컴파일한 데이터센터 레거시 GPU(**NVIDIA Tesla V100 `sm_70`**, **Tesla P100 `sm_60`**) 특화 초고속 LLM · VLM 추론 엔진입니다(`sm_70..sm_90` fatbin, `sm_60+sm_61` Pascal, `sm_120`/`sm_121` 빌드도 지원).

최신 Blackwell 전용 엔진들이 지원하지 않는 V100 · P100에서 **Mistral 5 95B**, **Muse-Glimmer-1.5-30B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next 125B**와 **네이티브 CUDA 비전(50L / 30L)**, **무손실 `T > 0` 투기 디코딩**, **다중 GPU NVLink · PCIe DDIO 연속 배칭**, **내장 웹 채팅 UI + OpenAI / Anthropic / Ollama API**를 표준 Hugging Face 체크포인트 그대로 구동합니다.

<p align="center">
  <img src="docs/lucy_v155_benchmarks_ko.png" alt="Lucy Engine v1.5.5 V100 · P100 실측 벤치마크 리포트" width="100%">
</p>

## 빠른 시작

**요구 환경**: Linux (`x86_64` / `aarch64`) 또는 Windows 11 (`x86_64`), NVIDIA 드라이버 `>= 535`, CUDA `12.x` (`cuBLAS`). 리눅스 프리빌드 아카이브는 `rpath=$ORIGIN` 자족 실행을 지원해 `LD_LIBRARY_PATH`나 파이썬 설치가 전혀 필요 없습니다.

### 1. 프리빌드 다운로드 또는 소스 빌드

```bash
# 방법 A — 프리빌드 압축 해제 후 즉시 실행 (v100-nvlink / v100-pcie / p100):
tar -xzf lucy-engine-v1.5.5-linux-x86_64-v100-nvlink.tar.gz
cd lucy-engine-v1.5.5-linux-x86_64-v100-nvlink

# 방법 B — 소스 직접 빌드 (로컬 GPU 아키텍처·NVLink/PCIe 자동 감지):
git clone https://github.com/lucy-labs/lucy-engine.git && cd lucy-engine
./build.sh auto   # 또는 v100-nvlink | v100-pcie | p100 | fatbin | pascal
```

### 2. 내 장비 자동 진단 (`doctor`)

`lucy-engine doctor` 한 줄로 드라이버, GPU 아키텍처, NVLink/PCIe 토폴로지, VRAM/RAM, 커널 라이브러리, 환경변수 오타를 점검하고 내 장비에 맞는 추천 실행 명령을 바로 확인합니다.

```bash
./lucy-engine doctor
```

### 3. 통합 명령 1줄로 모델 실행 (`serve`)

표준 Hugging Face 체크포인트 폴더만 지정하면 `serve`가 모델 계열(Mistral 5 / Muse-Glimmer / Qwen4-35B / Qwen3.8-125B), GPU 토폴로지, 비전 계층(`Vram` / `0 MiB` `Stream`), 단일 16GB 호스트 임베딩 오프로드, 프리픽스 캐시를 자동 설정합니다.

```bash
# GPU를 건드리지 않고 자동 실행 계획만 먼저 확인:
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --plan

# 통합 실행 (Mistral 5 95B / Muse-Glimmer 30B / Qwen4-35B / Qwen3.8-125B 자동 감지):
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 16384

# P100 16GB 단 1장 — Muse-Glimmer 30B + 50L 비전 (추가 옵션 없이 풀 VRAM 완주):
./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0 --port 18097 --max-context 16384
```

### 4. 바로 연결해 쓰기 (웹 UI · OpenAI · Claude Code · Ollama)

- **내장 다크 웹 채팅 UI** (이미지 첨부, `<think>` 접기, 실시간 `tok/s` HUD): 브라우저에서 **`http://127.0.0.1:18095/ui`** 접속
- **OpenAI API**: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`
- **Anthropic API (Claude Code)**: `ANTHROPIC_BASE_URL=http://127.0.0.1:18095 ANTHROPIC_API_KEY=lucy claude`
- **Ollama API**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`

## 지원 모델 및 가용 컨텍스트

| 모델 | 가중치 형식 | 최소 하드웨어 (V100 · P100) | 가용 컨텍스트 (기본 / 최대) | 네이티브 비전 | 투기 디코딩 | 상세 문서 |
| --- | --- | --- | --- | --- | --- | --- |
| **Mistral 5 (`95B-A7B`)** | 공식 `MXFP4` safetensors | `4× V100` 또는 `4× P100` (`TP4`) | V100: `16K` (`64`슬롯) / **`128K` (`13`슬롯)**<br>P100: `4K` (`28`) / `8K` (`15`) / `64K` (`1`) | **30L Pixtral** (`155 ms` / `0 MiB` Stream) | 내장 `MTP-3` (무손실 `T>0`) | [가이드](docs/models/mistral5.md) · [정밀도](docs/precision.md) |
| **Muse-Glimmer-1.5 (`30B`)** | 공식 `QAD INT4` (`FQ4`) | **`1× P100 16GB`** · `1~4× V100` | `4× V100`: `16K` (`64`) / **`128K` (`27`슬롯)**<br>`2× P100`: `16K` (`40`) · `1× P100`: `16K` (`1`) | **50L ViT** (`381 ms` / `0 MiB` Stream) | 공식 `DFlash-2` (`4.32×` `T=0.7`) | [가이드](docs/models/muse-glimmer.md) · [정밀도](docs/precision.md) |
| **Qwen4-35B-A3B** | `AWQ` / `FITQ 5.1bpw` / `LVQ` | `1× 8GB+` (오프로드) · `2~4×` V100/P100 | `32K~128K` (`Paged-Q8` 동적 풀) | 텍스트 | `DFlash2 B=16` (`Apache-2.0`) + `MTP` | [가이드](docs/models/qwen4-35b.md) · [정밀도](docs/precision.md) |
| **Qwen3.8-Flash-Next (`125B`)** | `AWQ` / `FITQ 5.1bpw` | `4× V100 32GB` (`TP4`) | `128K~262K` (`Paged-Q8` 동적 풀) | 텍스트 | 4-랭크 분산 `DFlash2` + `MTP` | [가이드](docs/models/qwen38-flash-next.md) · [정밀도](docs/precision.md) |

> 모든 모델은 전용 포맷 변환 없이 공식 Hugging Face 체크포인트 폴더를 그대로 로드합니다.

## 실측 벤치마크 (Tesla V100 · P100)

아래 수치는 모두 **Tesla V100 SXM2 32GB (`sm_70`, NVLink)** 및 **Tesla P100 PCIe 16GB (`sm_60`)** 실기 HTTP/SSE 종단간 측정치(`0 NaN`, `0` 오류, `0` CUDA Xid)입니다. 10도메인 매트릭스, 1× 실시간 라이브 데모, `128K` 구간별 표는 [docs/benchmarks.md](docs/benchmarks.md)에서 확인할 수 있습니다.

| 모델 · 하드웨어 | `C=1` `T=0.0` | `C=1` 무손실 `T=0.7` | 최대 배치 처리량 | 웜 프리픽스 캐시 | 비전 · 비고 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Mistral 5 95B · `4× V100` (`TP4`)** | **`149.95`** (10도메인 `178.0`) | **`122.22`** (`k=40`: `133.97`) | **`1,076.40 tok/s`** (`C=64`) | `33.8K`: **`533.9 ms`** (`123.6×`) | 30L Pixtral **`155.1 ms`** (`cos 0.99997`) |
| **Mistral 5 95B · `4× P100` (`TP4`)** | **`83.36 tok/s`** (`+20.6%`) | **`80.13 tok/s`** (피크 `105.8`) | **`325.93 tok/s`** (`4K C=28`) | `12.8K`: **`252.0 ms`** (`145.5×`) | `8K C=15`: `236.6` · `HOST_EMB=1` 자동 |
| **Muse-Glimmer 30B · `4× V100`** | **`104.79`** (10도메인 **`284.5`**) | **`112.54 tok/s`** (**`4.32×`**) | **`732.91 tok/s`** (`TP1×4 C=128`) | `91.2K`: **`584.3 ms`** (`347.0×`) | 50L ViT **`380.9 ms`** (`cos 0.99993`) · `128K` `27`슬롯 |
| **Muse-Glimmer 30B · `2× P100` (`TP2`)** | **`14.40`** (`DF=0`: `25.4`) | **`15.62 tok/s`** (`DF=1`) | **`112.04 tok/s`** (`TP2×2 C=64`) | `12.7K`: **`201.9 ms`** (`296.6×`) | `40`슬롯 · 50L Stream TTFT `1,173.7 ms` |
| **Muse-Glimmer 30B · `1× P100 16GB`** | **`8.93 tok/s`** | **`8.26 tok/s`** | `1`슬롯 (`16.01 GiB` 풀 VRAM) | `16K` 컨텍스트 | **단일 16GB 완주** · 50L Stream **`1,212.8 ms`** |
| **Qwen4-35B-A3B · `4× V100` (`TP2×2`)** | **`323.6`** (피크 **`625.1`**) | **`386.7`** (피크 **`587.3`**) | **`2,737.0 tok/s`** (`C=64` 정형) | `32K`: **`62.4 ms`** (`115×`) | [1× 실시간 라이브 데모](docs/benchmarks.md#1-real-time-live-demos) |
| **Qwen4-35B-A3B · `4× P100` (`TP4`/`TP2×2`)** | **`172.1`** (피크 **`303.9`**) | **`176.0 tok/s`** | **`913.0 tok/s`** (`C=64`) | `T=0.7` 배치 **`846.0 tok/s`** | 네이티브 Pascal `sm_60` `__hfma2` |
| **Qwen3.8-Flash-Next 125B · `4× V100`** | **`108.0`** (피크 **`155.3`**) | 무손실 `T>0` 배치 | **`623.7 tok/s`** (`C=16` 정형) | GPU 연속 패킹 KV | 4-랭크 분산 `DFlash2` |

## 타장비 비교 & 커뮤니티 벤치마크

**V100 PCIe**, **P100**, **P40**, **T4**, **RTX 3090/4090**, **A100** 등 다른 장비에서 측정한 결과를 [docs/community.md](docs/community.md)에 PR로 공유해 주세요. 표준 스위트(`benchmarks/lucy_bench.py`)는 외부 파이썬 패키지 없이 바로 돌아갑니다.

```bash
./lucy-engine doctor
python3 benchmarks/lucy_bench.py --base-url http://127.0.0.1:18095 --model mistral-5-95b --tracks c1
```

## 문서 목차

- **모델별 가이드**: [Mistral 5 95B](docs/models/mistral5.md) · [Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md) · [Qwen4-35B-A3B](docs/models/qwen4-35b.md) · [Qwen3.8-Flash-Next 125B](docs/models/qwen38-flash-next.md)
- **실측 · 정밀도 · 타장비 비교**: [전체 벤치마크 및 1× 데모](docs/benchmarks.md) · [정밀도 · 정합성 리포트](docs/precision.md) · [벤치마크 규격](docs/BENCHMARK_SPEC.md) · [타장비 커뮤니티 실측](docs/community.md)
- **배포 · 기여**: [Dockerfile](Dockerfile) · [변경 이력](docs/changelog.md) · [기여 가이드](CONTRIBUTING.md) · [English README](README.md)

## 라이선스

[MIT](LICENSE)
