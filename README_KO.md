<p align="center">
  <img src="docs/lucy_banner.png" alt="Lucy Engine v1.5 — Tesla V100 및 P100 전용 순수 Rust + 커스텀 CUDA LLM 엔진" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Pure%20Rust%202021-orange?style=flat-square&logo=rust" alt="Pure Rust">
  <img src="https://img.shields.io/badge/CUDA-sm__60%20Pascal%20..%20sm__121%20Blackwell%20GB10-76B900?style=flat-square&logo=nvidia" alt="CUDA sm_60 to sm_121">
  <img src="https://img.shields.io/badge/Runtime-Zero%20Python%20%C2%B7%203%20MB%20Binary-0284C7?style=flat-square" alt="Zero Python 3 MB Binary">
  <img src="https://img.shields.io/badge/API-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Ollama%20%C2%B7%20Web%20UI-10B981?style=flat-square" alt="OpenAI API">
  <a href="https://github.com/lucy-labs/lucy-engine/actions/workflows/ci.yml"><img src="https://github.com/lucy-labs/lucy-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.5"><img src="https://img.shields.io/github/v/release/lucy-labs/lucy-engine?style=flat-square&color=0ea5e9" alt="Release"></a>
  <img src="https://img.shields.io/badge/License-MIT-slate?style=flat-square" alt="MIT License">
</p>

<p align="center">
  <a href="#live-demos">실시간 데모</a> ·
  <a href="#최근-업데이트">업데이트</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#실측-벤치마크">벤치마크</a> ·
  <a href="#장문-프리필-및-무손실-t07-샘플링">장문·무손실 T&gt;0</a> ·
  <a href="#지원-모델-및-내장-gpu-양자화기">모델·양자화</a> ·
  <a href="#하드웨어별-서빙-및-스마트-라우터">서빙</a> ·
  <a href="#아키텍처">아키텍처</a> ·
  <a href="README.md"><b>English</b></a>
</p>

---

**Lucy Engine**은 파이썬 런타임이나 무거운 프레임워크 오버헤드 없이, 순수 **Rust + 커스텀 CUDA 커널**을 **3 MB 단일 바이너리**로 컴파일한 데이터센터 레거시 GPU(**NVIDIA Tesla V100 `sm_70`**, **Tesla P100 `sm_60`**) 전용 고성능 LLM 추론 엔진입니다.

- **4× V100 32GB · Qwen4-35B-A3B (`TP2x2`)**: 단일 사용자 최대 **`625.1 tok/s`** (`C=1`), 배치 최대 **`2,737.0 tok/s`** (`C=64` 정형 JSON)
- **4× V100 32GB · Qwen3.8-Flash-Next 125B (`TP4`)**: 4-랭크 분산 배치 투기 디코딩 **`623.7 tok/s`** (`C=16`)
- **4× P100 16GB · Qwen4-35B-A3B (`TP4` / `TP2x2`)**: PCIe Gen3 네이티브 `sm_60` 커널 + DFlash2로 단독 최대 **`303.9 tok/s`** (`2× P100` `252.7 tok/s`), 배치 최대 **`913.0 tok/s`** (`C=64`, 무손실 `T=0.7` **`846.0 tok/s`**)
- **단일 GPU `TP1` (Blackwell GB10 · 8GB RTX)**: **GB10 128GB**에서 Qwen4-35B-A3B **평균 `138.9` / 피크 `271.5 tok/s`**(`C=16` **`717.4 tok/s`**, `57K` 웜 **`21.3 ms`**) 및 **Qwen3.8-Flash-Next 125B `TP1`** 순수 GGUF **평균 `66.0` / 피크 `108.8 tok/s`**(`C=8` **`227.6 tok/s`**, `29K` 웜 **`13.9 ms`**); **Windows 11 RTX 4060 Ti 8GB**(`0/40` GPU MoE + 20-슬롯 LRU + AVX2-VNNI)에서 **평균 `82.8–83.8` / 피크 `158.0 tok/s`**(`29K` 웜 **`47.5 ms`**)
- **장문 프리필 & 무손실 `T=0.7`**: 32K 콜드 프리필 **`6.90초`** (**2.09×** 가속), 32K 웜 프리픽스 캐시 **`62.4 ms`** (**115×**, 비트 일치), 무손실 `T=0.7` 투기 샘플링 **평균 `386.7` / 피크 `587.3 tok/s`** (비투기 대비 **2.88×**)

<a id="live-demos"></a>
## 1× 실시간 라이브 데모

아래 녹화본은 모두 **2× Tesla V100 SXM2 32GB** (300W, 1012 MHz HBM2 OC)에서 **Qwen4-35B-A3B** (`FITQ 5.1bpw` + `DFlash2 B=16` + `LUCY_DF_SNAP_MAX=2048`)의 무편집 SSE 타임스탬프를 그대로 재생한 엄격 **1× 실시간** 데모이며, 출력물은 100% 모델 원문입니다.

### 1. 24노드 GPU 클러스터 텔레메트리 로그 → 정형 JSON 추출 (`636.1 tok/s` · `1× 실시간`)

`2,820 토큰` / `4.433초` · `TTFT 29.7 ms` (웜 `1,786`토큰 프롬프트, `DF_SNAP=2048`; 콜드 디코드 `626.1 tok/s`) · 무손실 `T=0.7, top_p=0.9` · **24/24 노드 (`240/240` 필드) 전수 일치** · [무편집 원문 JSON 보기](docs/demos/telemetry_generated.json)

<p align="center">
  <img src="docs/demos/lucy_demo_telemetry.gif" alt="Lucy Engine v1.5 — 2x Tesla V100 636.1 tok/s 1배속 실시간 24노드 텔레메트리 JSON 추출" width="100%">
</p>

### 2. 움직이는 자전거 펠리컨 (`SVG + 2-Bone IK rAF` · `280.5 tok/s` · `1× 실시간`)

`2,687 토큰` / `9.58초` · `TTFT 47.9 ms` · 무손실 `T=0.7, top_p=0.9` · 점진적 SVG 렌더 + `</html>` 직후 `1×` 페달링 애니메이션 즉시 구동 · [무편집 원문 HTML 보기](docs/demos/pelican_generated.html)

<p align="center">
  <img src="docs/demos/lucy_demo_pelican.gif" alt="Lucy Engine v1.5 — 2x Tesla V100 280.5 tok/s 1배속 실시간 자전거 펠리컨 SVG+JS 생성" width="100%">
</p>

### 3. 회전 육각형 튕기는 공 (`HTML5 Canvas 물리` · `286.0 tok/s` · `1× 실시간`)

`1,636 토큰` / `5.72초` · `TTFT 34.8 ms` · 무손실 `T=0.0` · `</html>` 직후 `1×` Canvas 물리 시뮬레이션 즉시 구동 · [무편집 원문 HTML 보기](docs/demos/hexagon_generated.html)

<p align="center">
  <img src="docs/demos/lucy_demo_hexagon.gif" alt="Lucy Engine v1.5 — 2x Tesla V100 286.0 tok/s 1배속 실시간 회전 육각형 물리 데모" width="100%">
</p>

## 최근 업데이트

- **2026-12-20 (`v1.5.5` · Tesla V100 · P100 네이티브 50L/30L 비전, `1× 16GB` 풀 VRAM, `4.32×` 무손실 `T=0.7`, 웹 UI · Anthropic/Ollama API)** — **Tesla V100 (`sm_70`)** 및 **Tesla P100 (`sm_60`)** 전용으로 양 모델 네이티브 비전, 단일 16GB 카드 풀 VRAM, 무손실 전 어휘 샘플링 가속, 멀티 프로토콜 API 및 내장 웹 UI를 완성하고 프리빌드 바이너리 3종(`v100-nvlink` · `v100-pcie` · `p100`)을 공개했습니다:
  - **양 모델 네이티브 CUDA 비전 (`vision_v155_sm70.cuh`)**: **Muse-Glimmer-1.5-30B** 50층 ViT(`Vram` `380.9 ms` `1.54 GiB` / `Stream` `421.9 ms` **`0 MiB`**, `cosine=0.999933`)와 **Mistral 5 (`95B`)** 30층 Pixtral ViT(`Vram` `155.1 ms` `3.11 GiB` / `Stream` `507.4 ms` **`0 MiB`**, `cosine=0.999971`)를 순수 Rust + CUDA로 구현하고, 남은 VRAM에 따른 `auto` 계층 전환과 프리픽스 캐시 이미지 격리를 적용했습니다.
  - **단일 `1× 16GB` 풀 VRAM (`1× P100 16GB` · `1× V100 16GB`)**: `HostFq4Embed` 호스트 임베딩 오프로드와 저VRAM `RankScratch`를 자동 활성화해 **P100 16GB 단 1장**에서 추가 플래그 없이 `Muse-Glimmer-1.5-30B` (`16K` 컨텍스트 + `DFlash-2` + 50L 스트림 비전, 실사용 `16,009 MiB` / 비전 피크 `16,033 MiB`, `T=0` `8.93 tok/s`, 비전 TTFT `1,212.8 ms`)가 완주합니다.
  - **무손실 `T=0.7 (top_k=0)` `4.32×` 가속**: GPU FP64 `sum_exp` 커널과 `top_p` 경계(`±1e-4`) 전체 어휘 폴백으로 수학적 분포 동일성을 100% 보존하면서 `4× V100` Muse-Glimmer `T=0.7 top_k=0` 처리 속도를 **`26.05 → 112.54 tok/s` (`4.32×`)**, 구조화 출력을 **`39.32 → 151.69 tok/s` (`3.86×`)**로 끌어올렸습니다.
  - **`4× V100 NVLink` 다중 배치 및 `128K` 장문 실측 완료**: Mistral 5 `TP4 C=64` **`1,076.40 tok/s`** (`C=32` 무손실 `T=0.7` `806.52 tok/s`), Muse-Glimmer `TP4 C=64` **`576.92 tok/s`** · `TP1×4 C=128` **`732.91 tok/s`**; `128K` 풀 VRAM에서 Muse **27슬롯**(`91.2K` 웜 캐시 **`584.3 ms` · `347.0×`**), Mistral 5 **13슬롯**(`33.8K` 웜 캐시 **`533.9 ms` · `123.6×`**) 실측 완료.
  - **내장 웹 채팅 UI · Anthropic `/v1/messages` · Ollama `/api/*` (`compat_api.rs`)**: 추가 프록시 없이 브라우저에서 `GET /ui` (또는 `GET /`)로 이미지 첨부·`<think>` 접기·토큰/초 HUD가 포함된 다크 웹 UI를 바로 사용할 수 있으며, Claude Code(`/v1/messages`)와 Ollama 클라이언트(`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`)를 네이티브 지원합니다.
- **2026-12-20 (`v1.5.4` · V100 · P100 연속 배칭 · 무손실 `T>0` 투기 · 아키텍처 최적화)** — **Muse-Glimmer-1.5-30B**와 **Mistral 5 (`NemoChonk-Nano-95B-A7B`)** 양쪽 엔진을 `C=1` 전용에서 **`C=1..64` 연속 배칭 + 무손실 `T>0` 투기 디코딩 + V100/P100 전용 커널 최적화**로 대폭 업그레이드했습니다:
  - **Muse-Glimmer-1.5-30B (`--serve-muse-glimmer`)**: `MAX_BATCH=64` 연속 배칭(VRAM 자동 `max_slots` 산출, `LUCY_MUSE_MAX_SLOTS`), 무손실 `T>0` `DFlash-2` 기각 샘플링(전 어휘 `top_k=0` 및 `top_k<=64` 모두 지원), `PinnedArHost` 병렬 PCIe AllReduce, `ArMode::P2pGpu` NVLink, V100 `sm_70` `M=17..64` WMMA, P100 `sm_60` 무-HBM 역양자화 타일 커널 `sm60_mg_fq4_hfma2_tiled_kernel<8/16>`(`M=5..24` 적용, `M>=25` cuBLAS 자동 전환) 및 비-NVLink PCIe P2P 데드락 영구 차단 가드(`v100_sm70_mg_p2p_nvlink_ok`)를 적용했습니다. **`4× P100` 실측**: `TP4 C=8` **`73.46 tok/s`**(`+130.6%`), `C=16` **`87.16 tok/s`**(`+66.9%`), `C=64` **`109.54 tok/s`**; 동일 소켓 `PHB` **`TP2×2` (`DF=0`) `C=64` `112.04 tok/s`**(`C=92` 0오류, 4× P100 최고 처리량); `DF=1` `C=1` `T=0.0`/`0.7` 모두 `0/4` 일치.
  - **Mistral 5 (`NemoChonk-Nano-95B-A7B`, `--serve-nemochonk-tp4`)**: `MAX_BATCH=64` 연속 배칭(멀티슬롯 배치 커널 4종: `gdp_conv3_silu`·`gdp_rank3`·`fp4_pack_e8m0`·`mqa_nope`, `LUCY_NEMOCHONK_MAX_SLOTS`), 무손실 `T>0` `MTP-3` 기각 샘플링, `PinnedArHost` 병렬 PCIe AllReduce + MoE 통합 `72 AR/step` AllReduce, `MAX_C=8` MXFP4 LatentMoE 그룹 커널(`M=5..24` `c4`, `M>=25` `c8`), `ArMode::P2pGpu` NVLink를 적용했습니다. **`4× P100` 실측**: `C=1` 비투기 **`69.87 tok/s`**(`+61%`), `MTP-3` **`83.36 tok/s`**(피크 `106.86`, `+20.6%`), 무손실 `T=0.7` `MTP-3` **`80.13 tok/s`**(피크 `105.82`), `8K` `C=15` **`236.56 tok/s`**, **`4K` `C=28` `325.93 tok/s`**(`11.66 tok/s/req`, `0/4` 일치).
- **2026-12-20 (`v1.5.3` · V100 · P100 전용 공개)** — **Mistral 5 (`NemoChonk-Nano-95B-A7B`)** 및 **Muse-Glimmer-1.5-30B (`QAD INT4` + 공식 `DFlash-2`)** 네이티브 순수 Rust + CUDA 백엔드를 **Tesla V100 (`sm_70`)** 및 **Tesla P100 (`sm_60`)** 대상으로 공개했습니다:
  - **Mistral 5 (`NemoChonk-Nano-95B-A7B`, `--serve-nemochonk-tp4`)**: `MXFP4` MoE + `MTP-3` 메가그래프 + `LL8B` P2P AllReduce + `HostPrefixCache` 통합. **`4× V100 NVLink`** 10도메인 평균 **`178.0 tok/s`**(`+44.1%`, 피크 **`257.1`**, `10/10 0-mis`, `12.8K` 웜 **`181.8 ms` · `100.8×`**), **`4× P100 PCIe`** 호스트 임베딩 오프로드 + `sm_60` 커널로 10도메인 평균 **`69.1 tok/s`**(`+59.2%`, 피크 **`114.6`**, `10/10 0-mis`, `12.8K` 웜 **`252.0 ms` · `145.5×`**).
  - **Muse-Glimmer-1.5-30B (`--serve-muse-glimmer`)**: 공식 `fractional_q4` INT4 가중치 + 공식 `DFlash-2` (`B=16`) 드래프터 + **`TP1 / TP2 / TP4` 자동 분기** + 16바이트 NVLink GPU 배리어 `M=16` CUDA Graph + 1-stage 파이프라인 `FQ4 WMMA`. **`4× V100`** 평균 **`284.5 tok/s`**(**`3.44×`**, 피크 **`591.6`**, `T=0.7` `79.5`, `12.7K` 웜 **`265.0 ms` · `49.9×`**), **`2× V100`** **`194.1 tok/s`**(**`3.06×`**), **`1× V100`** **`118.7 tok/s`**(**`2.79×`**) 전 구간 `10/10 0-mis`. **`4× P100`** / **`2× P100`** PCIe에서는 비투기(`DF=0` **`31.0`** / **`25.4 tok/s`**), `T=0.7` **`31.2 tok/s`**, `12.7K` 웜 **`201.9 ms` (`296.6×`)** 실동작(P100은 Tensor Core 부재로 현재 `DF=0` 기본 권장, 구조화 `DFlash-2` 피크 `57.8 tok/s`).
- **2026-12-18 (`v1.5.2`)** — 단일 GPU **Qwen3.8-Flash-Next 125B 순수 GGUF `TP1`** 백엔드(`fn_qwen4_tp1.rs`, `--serve-fn-tp1` 및 `serve` 자동 분기)를 추가했습니다(`FITQ 5.1bpw` MoE + `Q8_0` Dense + `IQ4_NL` PLE를 분할 GGUF에서 직접 로드하며 배치 `DFlash2`·무손실 `T>0` 지원, 단일 Blackwell GB10 128GB 기준 **평균 `66.0` / 피크 `108.8` / `C=8` `227.6 tok/s`**, `29K` 웜 캐시 **`13.9 ms`**). 아울러 실기 검증된 버그 4건과 CPU 오프로드 가속을 반영했습니다: ① `FITQ T5`·`grouped_dp4a` 그룹 빌더 커널의 **512-전문가 `TP1` 공유메모리 OOB** 수정(`[256] → [512]` 및 256-스레드 스트라이드 루프), ② **`ColdMoeThreadPool` `SeqCst` 웨이크업 유실 데드락** 수정 및 `phase_barrier` 양보, ③ `config.rs`의 **Pure DFlash2 오프로드 자동 비활성화 오류** 및 GB10 통합 메모리 `nvidia-smi` `[N/A]` 폴백 수정, ④ **Windows 11 네이티브 포팅**(`GlobalMemoryStatusEx`, `seek_read`, `#ifndef _WIN32` 가드, `build.rs`의 `LUCY_CUDA_LIB_DIR`/`CUDA_PATH` 범용 링크) 및 **3-Way 공유 전문가/GPU 핫/CPU 콜드 중첩 실행**(RTX 4060 Ti 8GB `0/40` GPU MoE 기준 **평균 `82.8–83.8` / 피크 `158.0 tok/s`**, 비투기 `33.5 tok/s` 대비 **`2.5×`**).
- **2026-12-18 (`v1.5.1`)** — 공식 `RadixArk/Qwen4-35B-A3B-Dflash2` 기반 클린 증류 **`B=16` DFlash2 드래프터**(`Apache-2.0`, `606 MB` `.tar.gz`, [GitHub Releases `v1.5.1`](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.1))를 공개했습니다(`2× V100` 10도메인 평균 **`323.6 tok/s`** `+8.7%` · 한글 **`+14.0%`** · 피크 **`552.0`**, 순정 AWQ 그대로 호환 **`331.3` / 피크 `592.2 tok/s`**). 아울러 **P100 `sm_60` 최대 최적화**(`2× P100` 평균 `140.7` / 피크 `252.7`, `4× P100 TP4` 평균 `176.0` / 피크 `303.9`, `4× P100 TP2x2 C=64` **`913.0 tok/s`** · 무손실 `T=0.7` **`846.0 tok/s`**), 순수 Rust **JSON Schema PDA**(`json_guided.rs`), 레이어별 **LRU VRAM 전문가 캐시 + CPU SIMD 콜드 전문가 오프로드**(`moe_cache.rs`, `moe_cpu_simd.rs`), **Blackwell `sm_100a/120a/121a`** 스트리밍 로드(`sm121_blackwell.cuh`), 표준 벤치마크 스위트(`benchmarks/lucy_bench.py`, `docs/BENCHMARK_SPEC.md`)를 반영했습니다.
- **2026-12-17** — GPU·VRAM·호스트 RAM·NVLink/PCIe 토폴로지를 자동 감지하는 통합 **`lucy-engine serve`** CLI(`--plan`, `--dry-run`, `--profile auto|speed|low-vram|pcie`), 잠금 TOML 입출력(`--emit-config` / `--config`), 64종 **`--check-env`** 오타 감사, `/health` `"config"` 스냅샷을 추가했습니다. 아울러 **멀티아키텍처 빌드**(`./build.sh auto`, `sm_70..sm_90` 33 MB `fatbin`, `sm_60+sm_61` 8.4 MB `pascal` fatbin), **단일 GPU `--serve-q35-tp1`** 및 하이브리드 GPU/Pinned Host-RAM MoE 오프로딩(`0/40` GPU MoE 시 VRAM `5.2 GiB`, 단일 V100 `DFlash2` 최대 **`184.0 tok/s`**), 런타임 **PCIe DDIO Zero-Copy AllReduce** 폴백(`sm_70+` 시스템 스코프 `release/acquire`, 2× V100 TP2 **`113.1 tok/s`**)을 반영했습니다.
- **2026-12-16** — 웜 프리픽스 캐시 히트 시 `DFlash2` 드래프터 컨텍스트를 최대 `2,048`토큰 전체까지 복원할 수 있는 **`LUCY_DF_SNAP_MAX`**(`1..=2048`, 기본 `512`) 옵션을 추가하고(`1K–2.4K` 웜 프롬프트 기준 단일 **+7.7%~+11.5%** · `C=8` **+19.9%** 향상, 추가 GPU VRAM `0 MiB`), 엄격 **1× 실시간 라이브 데모 3종**(`636.1 tok/s` 정형 JSON 추출, `280.5 tok/s` 애니메이션 SVG+JS, `286.0 tok/s` Canvas 물리)을 공개했습니다.

- **2026-12-15** — **무손실 `T > 0` 기각 투기 샘플링**(`C=1` 및 `C=2..32` 배치·혼합 온도)과 **GPU 연속 패킹 KV 스냅샷 gather/scatter**(`32K` 웜 `62.4 ms` 복원)를 **35B TP2** 및 **125B TP4** 양쪽 모두에 적용하고, **32K 콜드 프리필 2.09× 가속** 커널(`GQA V4b/Split-K`, `FITQ V3`, `GDN WY V2`)을 반영했습니다.
- **2026-12-15** — 레지스터 파이프라인 `sm_70` W8A16 WMMA, Zero-spill `FITQ 5.1bpw` MoE, 읽기 전용 GDN 검증, 4-버킷 `B=16` DFlash2 생존 컷오프를 추가했습니다(4× V100 **`C=1` 625.1 / `C=64` 2,737.0 tok/s**).
- **2026-12-14** — Tesla P100 전용 `sm_60` 네이티브 `__hfma2` 커널(+50.9% 처리량), 전 백엔드·라우터 통합 `thinking_token_budget`·`reasoning_effort` 제어, 125B 4-랭크 분산 배치 DFlash2를 추가했습니다.

## 빠른 시작

**요구 환경**: Linux (`x86_64` / `aarch64`) 또는 Windows 11 (`x86_64`), NVIDIA 드라이버 `>= 535`, CUDA Toolkit `12.x` (`nvcc`, `cuBLAS`), Rust `1.75+` (`cargo`).

### 1. 클론 및 빌드

```bash
git clone https://github.com/lucy-labs/lucy-engine.git
cd lucy-engine

# 로컬 GPU 아키텍처와 NVLink/PCIe 토폴로지를 자동 감지해 빌드 (sm_60..sm_121):
./build.sh auto

# 또는 휴대용 멀티아키텍처 fatbin / 하드웨어 명시 프로필:
# ./build.sh fatbin        # Volta..Hopper 공용 (sm_70..sm_90 + PTX, 런타임 NVLink/DDIO)
# ./build.sh pascal        # Pascal 공용 (sm_60 P100 __hfma2 + sm_61 P40/1080Ti dp4a)
# ./build.sh v100-nvlink   # Tesla V100 SXM2 / NVLink (sm_70)
# ./build.sh v100-pcie     # Tesla V100 PCIe (NVLink 없음, sm_70 + PCIe DDIO)
# ./build.sh p100          # Tesla P100 PCIe (sm_60 네이티브 __hfma2 + PCIe DDIO)
# ./build.sh sm120         # Blackwell RTX 50 시리즈 (sm_120)
# ./build.sh sm121         # Blackwell GB10 / DGX Spark (sm_121)
```

CUDA 공유 라이브러리(`cuda/build/libv100_sm70.so`)와 `rpath`가 자동 연결된 단일 바이너리(`rust/target/release/lucy-engine`, 약 3 MB)가 한 번에 빌드됩니다.

### 2. OpenAI 호환 서버 실행

표준 Hugging Face AWQ safetensors 디렉터리(`config.json`, `tokenizer.json`, `model*.safetensors`)만 지정하면 `serve`가 GPU·VRAM·호스트 RAM·NVLink 쌍을 자동 감지해 실행합니다.

```bash
# 자동 산출된 TP·MoE GPU/호스트 RAM 분배·KV 풀·인터커넥트 실행 계획 확인:
./rust/target/release/lucy-engine serve ./models/qwen4-35b-a3b-awq --plan

# 추가 환경변수 없이 바로 실행 (TP1/TP2/TP4 및 NVLink/PCIe DDIO 자동 선택):
CUDA_MODULE_LOADING=EAGER ./rust/target/release/lucy-engine \
  serve ./models/qwen4-35b-a3b-awq --bind 0.0.0.0:18090

# 재현 가능한 TOML 설정 잠금 및 기동 (우선순위: CLI > TOML > Env > Auto):
./rust/target/release/lucy-engine serve ./models/qwen4-35b-a3b-awq \
  --gpus 0,1 --profile pcie --emit-config lucy.toml
CUDA_MODULE_LOADING=EAGER ./rust/target/release/lucy-engine serve --config lucy.toml

# 배포 전 LUCY_* 환경변수 오타 감사:
./rust/target/release/lucy-engine --check-env
```

> 기존 플래그(`--serve-q35-tp2`, `--serve-q35-tp1`, `--serve-fn`, `--serve-router`)도 100% 하위 호환됩니다. 최대 성능을 내려면 `--fitq-dir` / `--drafter`(또는 `LUCY_FITQ_GGUF_DIR` / `LUCY_DFLASH2_DIR`)를 함께 지정하세요([지원 모델 및 내장 GPU 양자화기](#지원-모델-및-내장-gpu-양자화기), [하드웨어별 서빙](#하드웨어별-서빙-및-스마트-라우터) 참고).

### 3. `curl` 동작 확인

```bash
# 헬스체크 및 KV 풀 상태 확인
curl -s http://127.0.0.1:18090/health

# 스트리밍 채팅 완성 (OpenAI 호환 SSE)
curl -N http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lucy-qwen4-35b-a3b-tp2",
    "messages": [{"role": "user", "content": "Rust로 빠른 링 버퍼를 구현해 줘."}],
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 256,
    "stream": true
  }'
```

## 핵심 장점

| 영역 | V100 · P100 실사용 효과 |
| --- | --- |
| **파이썬 0% · 3 MB 단일 바이너리** | Python·Conda·대용량 런타임 없이 즉시 기동. OpenAI HTTP/SSE 서버, 내장 BPE 토크나이저, `<think>` 분리, Tool-call, JSON 스키마 출력 기본 지원. |
| **무손실 `T > 0` 투기 샘플링** | `T=0.7, top_p=0.9`에서도 타깃 분포를 수학적으로 보존하면서 단일 **`2.88×`**(`386.7` 평균 / `587.3` 피크) 및 배치 `T=0.0` 대비 **`93.9%–96.9%`** 속도 유지(`T=0.0`/`0.7` 혼합 배치 지원). |
| **장문 프리필 2배 & 62 ms 웜 복원** | 32K 콜드 프리필을 `14.45초 → 6.90초`(**2.09×**)로 단축. GPU 연속 패킹 KV gather/scatter 기반 전체 상태 RAM 프리픽스 캐시로 32K 문맥을 **`62.4 ms`** 만에 복원. |
| **Pascal `sm_60` 네이티브 `__hfma2`** | 하드웨어 `dp4a`가 없는 P100에서 느린 에뮬레이션 대신 IEEE-754 반정밀도 비트 조립 + 네이티브 `__hfma2`와 cuBLAS GEMM으로 **+50.9%** 처리량 달성. |
| **요청별 사고 길이 예산 제어** | `thinking_token_budget` · `reasoning_effort`(`off`..`xhigh`)를 투기 경계 손상 없이 강제하며, `<think>` 토큰은 본문 `max_tokens`에서 분리. |
| **다중 섬 스마트 라우터** | 단일 `--serve-router`로 Prefix 고정(HRW) 라우팅, 버스트 균등 분산, 우선순위 큐, 헬스체크 장애 우회, 무제한 에이전틱 읽기(`LUCY_ROUTER_READ_SECS=0`) 통합 제공. |

<details>
<summary><b>세부 기술 사양: 커스텀 CUDA 커널 및 엔진 내부 구조</b></summary>

- **양자화 MoE · Dense GEMM (`sm_70`)**: Zero-spill `FITQ 5.1bpw` Hadamard-Trellis MoE(디코드 `g8pf` `M=4..64`, 이중 FWHT128 퓨전, 소프트웨어 파이프라인 무-아토믹 `64x64` WMMA 프리필), 레지스터 파이프라인 `sm_70` W8A16 WMMA(`BK64` `32x64`/`64x64`), `W4A8-g128`(`dp4a`), 융합 HyperConnection `down+silu+inj`, Router TopK-256, 공유 전문가 커널.
- **어텐션 · 선형 순환(GDN)**: `512`스레드 `93 KB` 동적 공유메모리 `Paged-Q8` GQA WMMA(`V4b`, 런타임 opt-in 폴백 포함), `GQA Split-K`(최대 `M=128` 디코드 및 짧은 접미 프리필), 청크와이즈 GDN `WY`(`dv=32` 4-워프 WMMA), 읽기 전용 GDN `C=1` 검증 + 3-커널 커밋, 벡터화 `TopK-16`.
- **Pascal `sm_60` 네이티브 경로**: IEEE-754 반정밀도 비트 조립(`0x5000 = 32.0`, 편향 `-39.15625`) 기반 P100 네이티브 `__hfma2` FITQ/W8A16 커널 및 `M>=2` cuBLAS GEMM.
- **투기 디코딩 파이프라인**: 35B TP2·125B TP4 배치 DFlash2(`C=1..32`, `B=8/16`), 4-버킷 생존 컷오프(`LUCY_DF_SURV_THRESH`, `LUCY_DF_BUCKET`, `LUCY_DF_TRUNC_BLK`), 125B 4-랭크 분산 W8A16 드래프터, 실시간 EMA `auto_k`, 하이브리드 MTP, 무비용 Suffix 드래프트.
- **메모리 · 인터커넥트**: 동적 할당 `Paged-Q8` `KvPagePool`(`1.04M–2.60M` 토큰), GPU 연속 패킹 KV gather/scatter(`v100_sm70_paged_kv_gather_q8`/`scatter_q8`), 턴 경계 스냅샷, 선택형 NVMe 영구 캐시(`LUCY_PREFIX_DISK_DIR`), VRAM 0 `HostPleTable`, NVLink P2P `uint4x4` AllReduce 및 PCIe Gen3 DDIO 무복사 AllReduce.

</details>

## 실측 벤치마크

![Lucy Engine v1.5.2 멀티 아키텍처 실측 벤치마크 리포트](docs/lucy_v152_benchmarks_ko.png)

전 항목을 OpenAI HTTP/SSE 실기 엔드포인트에서 종단간 측정했으며(`0 NaN`, 비정상 출력 `0건`, CUDA `Xid 0건`), 같은 모델 안에서 모든 하드웨어 구성을 직접 비교할 수 있도록 **모델별 2개 표**로 분리해 **가중치 크기**와 **`tok/s`** 단위를 명시했습니다.

### 모델 1 — `Qwen4-35B-A3B` (`35B MoE · 22 GB FITQ 5.1bpw` / `20 GB AWQ`)

| 하드웨어 · 구성 | 메모리 / VRAM | 비투기 `C=1` | `DFlash2` `C=1` 평균 (`tok/s`) | `C=1` 피크 (`tok/s`) | 동시 배치 최대 (`tok/s`) | 웜 프리픽스 캐시 / 비고 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **4× V100 32GB** (`sm_70` `TP2×2` NVLink) | `20.4 GiB/GPU` (`40/40`) | `134.4 tok/s` | `323.6` (`T=0.7` **`386.7`**) `tok/s` | **`625.1 tok/s`** | **`2,737.0 tok/s`** (`C=64` 정형) | `32K`: **`62.4 ms`** (`115×`) · `T=0.7` `2,031.8` |
| **2× V100 32GB** (`sm_70` `TP2` 순정 AWQ + `B=16`) | `20 GB` AWQ (`40/40`) | — | **`331.3 tok/s`** (10도메인) | **`592.2 tok/s`** | — | 영문 `362.3` / 한글 `300.4 tok/s` |
| **2× V100 32GB** (`sm_70` `TP2` FITQ + `B=16`) | `20.4 GiB/GPU` (`40/40`) | `134.4 tok/s` | `323.6` (`T=0.7` **`386.7`**) `tok/s` | **`552.0 tok/s`** | — | `T=0.7` 피크 **`587.3`** · 한글 `+14.0%` |
| **1× V100 32GB** (`sm_70` `TP1` 전체 GPU + `B=16`) | `28.7 GiB` (`40/40`) | — | **`184.0 tok/s`** | — | — | MTP-3 `140~164` · 오프로드 `11.9~20.4` |
| **4× P100 16GB** (`sm_60` `TP4` / `TP2×2` PCIe Gen3) | 네이티브 `__hfma2` | `76.9 tok/s` | `172.1` (`T=0.7` **`176.0`**) `tok/s` | **`303.9 tok/s`** | **`913.0 tok/s`** (`C=64`) | `T=0.7` 배치 **`846.0 tok/s`** (DDIO) |
| **2× P100 16GB** (`sm_60` `TP2` PCIe Gen3) | 네이티브 `__hfma2` | `82.2 tok/s` | `140.7` (`T=0.7` **`143.6`**) `tok/s` | **`252.7 tok/s`** | — | Pascal `sm_60` 네이티브 (`+50.9%`) |
| **1× GB10 128GB** (`sm_121a` `TP1` + `B=16`) | `~25 GiB` 통합 (`40/40`) | `54.7 tok/s` | `123.7` (`T=0.7` **`138.9`**) `tok/s` | **`271.5 tok/s`** | **`717.4 tok/s`** (`C=16` 정형) | `57K`: **`21.3 ms`** (`1,335×`) · `C=8` `633.1` · 코드 `513.0` |
| **2× V100 32GB** (`sm_70` `TP2` PCIe DDIO, 무NVLink) | `16.3 GiB/GPU` (`40/40`) | — | **`113.1 tok/s`** | — | — | Zero-Copy 핀드 AllReduce |
| **1× RTX 4060 Ti 8GB** (`Win11` `sm_89` `TP1` 오프로드) | `6.7 GiB` + `20/256` LRU + DDR5 | `33.5 tok/s` | **`82.8~83.8`** (`T=0.7` `81.8`) `tok/s` | **`158.0 tok/s`** | **`83.9 tok/s`** (`C=2`) | `29K`: **`47.5 ms`** (`1,351×`) · 3-Way 중첩 |

### 모델 2 — `Qwen3.8-Flash-Next 125B` (`125B MoE · 111 GB FITQ 5.1bpw`)

| 하드웨어 · 구성 | 메모리 / VRAM | 비투기 `C=1` | `DFlash2` `C=1` 평균 (`tok/s`) | `C=1` 피크 (`tok/s`) | 동시 배치 최대 (`tok/s`) | 웜 프리픽스 캐시 / 비고 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **4× V100 32GB** (`sm_70` `TP4` 4-랭크 분산) | `4× 32GB` HBM2 (`48/48`) | — | **`106.2~108.0 tok/s`** | **`155.3 tok/s`** | **`623.7 tok/s`** (`C=16` 정형) | `C=32` `594.6 tok/s` · GPU 패킹 KV |
| **1× GB10 128GB** (`sm_121a` `TP1` 순수 GGUF) | `98 GiB` 통합 (`48/48`) | `29.4 tok/s` | `62.4` (`T=0.7` **`66.0`**) `tok/s` | **`108.8 tok/s`** | **`227.6 tok/s`** (`C=8` 코드) | `29K`: **`13.9 ms`** (`2,495×`) · 정형 `218.0` |

### `v1.5.5` 통합 실측 — 네이티브 비전 · `1× 16GB` · `4× V100` 연속 배칭 · `128K` 가용 컨텍스트 (**Tesla V100 · P100 전용**)

![Lucy Engine v1.5.5 V100 · P100 실측 벤치마크 리포트](docs/lucy_v155_benchmarks_ko.png)

> **V100 · P100 전용 릴리즈 투명성**: 아래 표의 모든 수치는 **Tesla V100 SXM2 32GB (`sm_70`, NVLink, 1012 MHz HBM2)** 및 **Tesla P100 PCIe 16GB (`sm_60`)** 실기 HTTP/SSE 종단간 측정치(`0 NaN`, `0` 오류, `0` CUDA Xid)입니다. 바이너리는 `rpath=$ORIGIN`으로 링크되어 [GitHub Releases `v1.5.5`](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.5)에서 아키텍처별 프리빌드 3종(`v100-nvlink` · `v100-pcie` · `p100`)을 받아 압축 해제 직후 바로 실행할 수 있습니다.

#### 1) 하드웨어별 가용 컨텍스트 (`기본 / 최대` · 슬롯 수 · 슬롯당 KV 메모리)

| 모델 · 하드웨어 구성 | 기본 권장 컨텍스트 | 최대 컨텍스트 (실측/가용) | 동시 슬롯 수 (`max_slots`) | 슬롯당 KV 메모리 (GPU당) | 비고 (자동 구성) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse-Glimmer 30B · `4× V100 32GB` (`TP4`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / **`128K`: `27`** | `16K`: `145 MiB` / `128K`: `873 MiB` | `128K` 실측 `29.1 GiB/GPU`, `50L` 비전 `Vram` |
| **Muse-Glimmer 30B · `2× V100 32GB` (`TP2`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / `128K`: `~18` | `16K`: `145 MiB` / `128K`: `873 MiB` | `39L` SWA(`2,176t`) + `13L` 글로벌 FP16 |
| **Muse-Glimmer 30B · `1× V100 32GB` (`TP1`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `30+` / `128K`: `5` | `16K`: `291 MiB` / `128K`: `1.71 GiB` | `16GB` 프로파일 시 `HostEmb` + `Stream` 비전 |
| **Muse-Glimmer 30B · `4× P100 16GB` (`TP4`/`TP2×2`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` (`TP2×2`: `92`) / `128K`: `~9` | `16K`: `145 MiB` / `128K`: `873 MiB` | `16K` 64~92슬롯 풀 병렬 서빙 |
| **Muse-Glimmer 30B · `2× P100 16GB` (`TP2`)** | `16K` (`16,384`) | **`64K` (`65,536`)** | **`16K`: `40`** / `64K`: `~11` | `16K`: `145 MiB` / `64K`: `457 MiB` | 실측 `15.0 GiB/GPU`, `Stream` 비전 `0 MiB` |
| **Muse-Glimmer 30B · `1× P100 16GB` (`TP1`)** | **`16K` (`16,384`)** | **`16K` (`16,384`)** | **`1`** (단일 카드 풀 VRAM) | `16K`: `291 MiB` | **자동 `HostEmb` + `Stream` 비전 + `DFlash-2`** (`16.01 GiB`) |
| **Mistral 5 95B · `4× V100 32GB` (`TP4`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / **`128K`: `13`** | `16K`: `143 MiB` / `128K`: `1.07 GiB` | `128K` 실측 `30.8 GiB/GPU`, `vision=stream` 자동 |
| **Mistral 5 95B · `4× P100 16GB` (`TP4`)** | `4K` / `8K` | **`64K` (`65,536`)** | `4K`: **`28`** / `8K`: **`15`** / `16K`: `7` / `64K`: `1` | `4K`: `41 MiB` / `16K`: `143 MiB` / `64K`: `553 MiB` | `LUCY_NEMOCHONK_HOST_EMB=1` 필수 |

#### 2) `4× V100 32GB NVLink` `128K` 구간별 장문 콜드 vs 웜 프리픽스 캐시 실측

| 모델 (`4× V100`, `max_seq=131072`) | 프롬프트 길이 | 콜드 프리필 TTFT (속도) | 웜 프리픽스 캐시 TTFT (가속) | 장문 디코드 속도 | 슬롯 · VRAM |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `5,826` 토큰 (`5.8K`) | `5.35초` (`1,088.2 tok/s`) | **`95.3 ms`** (**`56.2×`**) | **`103.10 tok/s`** | `27슬롯` · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `45,675` 토큰 (`45.7K`) | `69.03초` (`661.7 tok/s`) | **`324.1 ms`** (**`213.0×`**) | **`46.44 tok/s`** | `27슬롯` · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `91,222` 토큰 (`91.2K`) | `202.74초` (`450.0 tok/s`) | **`584.3 ms`** (**`347.0×`**) | **`28.29 tok/s`** | `27슬롯` · `29.1 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `4,237` 토큰 (`4.2K`) | `4.25초` (`997.9 tok/s`) | **`104.7 ms`** (**`40.5×`**) | **`89.65 tok/s`** | `13슬롯` · `30.8 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `33,763` 토큰 (`33.8K`) | `66.01초` (`511.5 tok/s`) | **`533.9 ms`** (**`123.6×`**) | **`52.58 tok/s`** | `13슬롯` · `30.8 GiB/GPU` |

#### 3) `4× V100 32GB NVLink` 연속 배칭 확장 (`C=1..64/128`) & 무손실 `T=0.7 (top_k=0)` `4.32×` 가속

| 모델 · 구성 (`4× V100 NVLink`) | `C=1` `T=0.0` | `C=1` 무손실 `T=0.7 (top_k=0)` | `C=8` / `C=16` | `C=32` | 최대 처리량 (우승 구성) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mistral 5 95B (`TP4`, `MTP-3`)** | `149.95` (정형 `162.23`) | `122.22` (정형 `176.97` · `k=40` `133.97`) | `468.96` / **`700.35`** | **`892.22`** (`T=0.7` **`806.52`**) | **`1,076.40 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP4`, `DFlash-2`)** | `104.79` (정형 `142.59`) | **`112.54`** (**`4.32×`**, 정형 **`151.69`**) | `291.39` / **`439.68`** | **`532.45`** | **`576.92 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP2×2` / `TP1×4`)** | — | `v1.5.4` `26.05 → 112.54 tok/s` | — | — | `TP2×2 C=128`: `676.71` / **`TP1×4 C=128`: `732.91 tok/s`** |

#### 4) 네이티브 비전 (`50L / 30L`) 및 `1×/2× P100-16GB` · `1× V100` 16GB 프로파일 실측

| 모델 · 하드웨어 · 모드 | 추가 VRAM | 비전 인코딩 / VLM TTFT | 정합성 (`cosine`) | 텍스트 디코드 (`T=0.0` / `T=0.7 k=0`) | 비고 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse 50L ViT · `V100` `Vram`** | `1,575.5 MiB` | **`380.9 ms`** | `0.999933` | `104.79` / `112.54 tok/s` (`4× V100`) | 50층 ViT + `2×2` 스페이셜 머지 |
| **Muse 50L ViT · `V100` `Stream`** | **`0 MiB`** | **`421.9 ms`** | `0.999933` | 상동 | 레이어별 핀드 H2D 스트리밍 (`+41 ms`) |
| **Mistral 5 30L Pixtral · `V100` `Vram`** | `3,184.5 MiB` | **`155.1 ms`** | `0.999971` | `149.95` / `122.22 tok/s` (`4× V100`) | 30층 Pixtral ViT + `2D RoPE` |
| **Mistral 5 30L Pixtral · `V100` `Stream`** | **`0 MiB`** | **`507.4 ms`** | `0.999971` | 상동 | `128K` 시 자동 전환 (`0 MiB` 상주) |
| **Muse 30B · `1× P100 16GB` (`TP1` 자동)** | **`0 MiB`** (`Stream`) | **`1,212.8 ms`** (VLM TTFT) | `100%` 정답 | **`8.93`** / **`8.26 tok/s`** | 총 `16,009 MiB` (비전 피크 `16,033 MiB`, `16K` 1슬롯) |
| **Muse 30B · `2× P100 16GB` (`TP2`)** | **`0 MiB`** (`Stream`) | **`1,173.7 ms`** (VLM TTFT) | `100%` 정답 | **`14.40`** / **`15.62 tok/s`** | 총 `15.0 GiB/GPU` (`16K` 40슬롯) |
| **Muse 30B · `1× V100` (`16GB` 프로파일)** | **`0 MiB`** (`Stream`) | **`612.8 ms`** (VLM TTFT) | `100%` 정답 | **`37.58`** / **`33.23 tok/s`** | `LUCY_MUSE_HOST_EMB=1` + `Stream` 비전 |

<details>
<summary><b>v1.5.5 프리빌드 원클릭 실행 · 내장 웹 UI · Anthropic(Claude Code) · Ollama · 신규 환경변수 5종</b></summary>

```bash
# 1. 프리빌드 다운로드 (아키텍처 선택: v100-nvlink / v100-pcie / p100)
tar -xzf lucy-engine-v1.5.5-linux-x86_64-v100-nvlink.tar.gz
cd lucy-engine-v1.5.5-linux-x86_64-v100-nvlink

# 2. 1× P100 16GB 단일 카드 Muse-Glimmer (비전 + DFlash-2 + HostEmb 완전 자동)
./lucy-engine --serve-muse-glimmer ./models/Muse-Glimmer-1.5-30B-INT4 0 0.0.0.0:18097 16384 muse-glimmer-1.5-30b

# 3. 4× V100 128K 장문 + 50L 네이티브 비전 서빙 (27슬롯)
./lucy-engine --serve-muse-glimmer ./models/Muse-Glimmer-1.5-30B-INT4 0,1,2,3 0.0.0.0:18097 131072 muse-glimmer-1.5-30b

# 4. 4× V100 Mistral 5 95B + 30L Pixtral 비전 서빙 (16K 64슬롯 / 128K 13슬롯)
./lucy-engine --serve-nemochonk-tp4 ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 16384 mistral-5-95b

# 5. 내장 다크 웹 채팅 UI (이미지 첨부 · <think> 접기 · tok/s HUD): 브라우저에서 http://<서버IP>:18097/ui 접속
# 6. Claude Code (Anthropic /v1/messages) 즉시 연동:
ANTHROPIC_BASE_URL=http://127.0.0.1:18097 ANTHROPIC_API_KEY=lucy claude
# 7. Ollama API 호환 엔드포인트: /api/chat · /api/generate · /api/tags · /api/show · /api/version
```

| `v1.5.5` 신규 환경변수 | 기본값 | 설명 |
| --- | --- | --- |
| `LUCY_MUSE_VISION_MODE` | `auto` | Muse 50L ViT 배치 (`auto` / `vram` / `stream` / `off`). 여유 VRAM 부족 시 자동 `stream`(`0 MiB`) |
| `LUCY_MUSE_VISION_MAX_TOKENS` | `1024` | 이미지당 최대 비전 토큰 예산(극단 종횡비 자동 클램프 포함) |
| `LUCY_MUSE_HOST_EMB` | `auto` | 호스트 임베딩 오프로드 (`1× 16GB` 카드에서 자동 활성화) |
| `LUCY_NEMOCHONK_VISION_MODE` | `auto` | Mistral 5 30L Pixtral ViT 배치 (`auto` / `vram` / `stream` / `off`) |
| `LUCY_VISION_ALLOW_REMOTE_URL` | `0` | 원격 `http(s)://` 이미지 URL 허용 여부(기본 차단, 허용 시 공개 IP 핀닝 SSRF 방어) |

</details>

### 모델 3 & 4 — `Mistral 5` · `Muse-Glimmer-1.5-30B` 연속 배칭 · 무손실 `T>0` · 최대 병렬 처리량 조건 (**V100 · P100 · `v1.5.4`**)

![Lucy Engine v1.5.4 Muse-Glimmer 및 Mistral 5 연속 배칭·최적화 실측 리포트 (V100 · P100)](docs/lucy_v154_parallel_ko.png)

> **측정 투명성**: 아래 연속 배칭·무손실 `T=0.7` 다중 요청 수치는 **`4× Tesla P100-PCIE-16GB` (`sm_60`)** 실기 OpenAI HTTP/SSE 종단간 측정치(`0/4` 토큰 일치, `0` 오류, `0` Xid)입니다. **Tesla V100 (`sm_70`)** `C=1` 수치는 `v1.5.3` 실측치이며, `v1.5.4`의 `sm_70` `M=17..64` WMMA·`MAX_BATCH=64`·`ArMode::P2pGpu`·`72 AR/step` 통합·무손실 `T>0` 커널은 빌드·ABI(384 심볼)·단위 테스트 검증을 마쳤습니다(4× V100 `C=1..64/128` 및 `128K` 구간별 실측은 위 `v1.5.5` 섹션에 반영 완료).

#### `4× Tesla P100-PCIE-16GB` (`sm_60`) `v1.5.4` 연속 배칭 및 무손실 `T=0.7` 실측

| 모델 · 구성 | `C=1` `T=0.0` (비투기 / 투기) | `C=1` 무손실 `T=0.7` | `C=4` (`0/4` 일치) | `C=8` / `C=16` | 최대 병렬 처리량 (우승 조건) | 비고 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Mistral 5 (`95B` · `4K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (피크 `105.82`) | — | `C=16`: **`244.25`** | **`325.93 tok/s`** (`C=28`, `11.66/req`) | `HOST_EMB=1`, `MTP-3=1`, `max_slots=28` |
| **Mistral 5 (`95B` · `8K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (`+13.7%`) | **`169.25 tok/s`** (`42.33/req`) | `C=8`: `161.41` / `C=12`: `209.78` | **`236.56 tok/s`** (`C=15`, `15.79/req`) | `HOST_EMB=1`, `72 AR/step`, `MAX_C=8` MoE |
| **Muse-Glimmer (`30B` · `16K` `TP2×2`)** | `19.80` / `13.66` (단일 섬) | `12.89` (단일 섬 `DF=1`) | — | `C=16`: **`87.32`** | **`112.04 tok/s`** (`C=64`, `1.77/req`) | **동일 소켓 `PHB` 2쌍 (`DF=0`, 92슬롯)** |
| **Muse-Glimmer (`30B` · `16K` `TP4`)** | **`31.20`** / `21.87` (피크 `35.97`) | **`31.06`** (`DF=0`) / `20.94` (`DF=1`) | **`44.34 tok/s`** | `C=8`: **`73.46`** / `C=16`: **`87.16`** | **`109.54 tok/s`** (`C=64`, `1.72/req`) | `C=32`: `97.54`, `sm60 hfma2_tiled` (`M=5..24`) |

#### 최대 병렬 처리량 우승 조건 및 권장 실행 명령 (V100 · P100 전용)

| 목표 · 하드웨어 | 우승 구성 | 핵심 환경변수 · 경계 조건 | 이유 |
| --- | --- | --- | --- |
| **Muse-Glimmer · `4× P100` 최대 처리량** | **`TP2×2` (동일 소켓 `PHB` 2쌍) + `--serve-router`** | `LUCY_MUSE_DFLASH=0`, `max_seq=16384`, `C=32..64` | QPI 교차(`SYS`) 트래픽 완전 제거 + 슬롯 `46×2=92` 확보 (`C=64`: **`112.04 tok/s`** vs `TP4` `109.54`) |
| **Muse-Glimmer · `4× P100` 단일 인스턴스** | **`TP4` (`16K`, `max_slots=64`)** | `LUCY_MUSE_DFLASH=0` (일반 `C=1` `31.2 tok/s`), `C>=2` 자동 연속 배칭 | `M=5..24` 무-HBM 역양자화 타일(`+130.6%`), `M>=25` cuBLAS 자동 전환 (`C=64`: **`109.54 tok/s`**) |
| **Mistral 5 · `4× P100` 최대 처리량** | **`TP4` + `max_seq=4096` (`max_slots=28`)** | `LUCY_NEMOCHONK_HOST_EMB=1`, `LUCY_NEMOCHONK_MTP=1`, `C=24..28` | 호스트 임베딩으로 VRAM 확보 + 4K 슬롯 극대화 + `72 AR/step` 통합 (`C=28`: **`325.93 tok/s`**) |
| **Mistral 5 · `4× P100` `8K` 장문 병렬** | **`TP4` + `max_seq=8192` (`max_slots=15`)** | `LUCY_NEMOCHONK_HOST_EMB=1`, `LUCY_NEMOCHONK_MTP=1`, `C=12..15` | `M=5..24` `c4` / `M>=25` `c8` MXFP4 MoE (`C=15`: **`236.56 tok/s`**, `C=1 T=0.7`: `80.13`) |
| **Muse-Glimmer · `4× V100` NVLink** | **`TP4` (`C=1` 최소 지연) / `TP2×2`·`TP1×4` (최대 병렬)** | `LUCY_MUSE_DFLASH=1` (`T=0.0`/`T>0` 무손실), `LUCY_MUSE_GRAPH=1`, `max_seq=16384` | `C=1` **`284.5 tok/s`** (`3.44×`), 다중 배치 시 `sm_70 M=17..64` WMMA + `ArMode::P2pGpu` NVLink + 슬롯 `64×섬` |
| **Mistral 5 · `4× V100` NVLink** | **`TP4` (`16K`, `max_slots` 자동 최대 `64`)** | `LUCY_NEMOCHONK_MTP=1` (`T=0.0`/`T>0` 무손실), `LUCY_NEMOCHONK_GRAPH=1` | `C=1` **`178.0 tok/s`**, `LL8B`/`P2pGpu` NVLink + `72 AR/step` 통합 + `MAX_C=8` MXFP4 MoE |

### 모델 3 — `Mistral 5 (NemoChonk-Nano-95B-A7B)` (`95B MoE · MXFP4` · **V100 · P100**)

![Mistral 5 V100 · P100 실측 개요](docs/lucy_mistral5_v100_p100_overview_ko.png)

| 하드웨어 · 구성 | 비투기 `C=1` (`MTP=0`) | `MTP-3` `C=1` 평균 (`tok/s`) | `C=1` 피크 (`tok/s`) | `12.8K` 웜 프리픽스 캐시 | 정합성 |
| --- | ---: | ---: | ---: | ---: | --- |
| **4× V100 32GB** (`sm_70` `TP4` NVLink) | `123.5 tok/s` | **`178.0 tok/s`** (`+44.1%`) | **`257.1 tok/s`** | **`181.8 ms`** (`100.8×`, `exact`) | `10/10 0-mis · bad=0` |
| **4× P100 16GB** (`sm_60` `TP4` PCIe) | `43.4 tok/s` | **`69.1 tok/s`** (`+59.2%`) | **`114.6 tok/s`** | **`252.0 ms`** (`145.5×`, `exact`) | `10/10 0-mis · bad=0` |

<details>
<summary><b>Mistral 5 10도메인(영어 5 · 한국어 5) 세부 실측 매트릭스 보기 (V100 · P100)</b></summary>

![Mistral 5 V100 · P100 10도메인 매트릭스](docs/lucy_mistral5_v100_p100_10domain_matrix_ko.png)

</details>

### 모델 4 — `Muse-Glimmer-1.5-30B` (`30B Dense · QAD INT4 + DFlash-2` · **V100 · P100**)

![Muse-Glimmer 1.5 V100 · P100 실측 개요](docs/lucy_muse_glimmer_v100_p100_overview_ko.png)

| 하드웨어 · 구성 | 비투기 (`DF=0`) | `DFlash-2` `C=1` 평균 (`tok/s`) | `C=1` 피크 (`tok/s`) | `T=0.7` / `12.7K` 웜 캐시 | 비고 |
| --- | ---: | ---: | ---: | ---: | --- |
| **4× V100 32GB** (`sm_70` `TP4` NVLink) | `82.8 tok/s` | **`284.5 tok/s`** (**`3.44×`**) | **`591.6 tok/s`** | `T=0.7` **`79.5`** · 웜 **`265.0 ms`** (`49.9×`) | `10/10 0-mis · graph_m16` |
| **2× V100 32GB** (`sm_70` `TP2` NVLink) | `63.4 tok/s` | **`194.1 tok/s`** (**`3.06×`**) | **`403.1 tok/s`** | 영문 `225.3` / 한글 `162.9` | `10/10 0-mis · graph_m16` |
| **1× V100 32GB** (`sm_70` `TP1` 단일 GPU) | `42.5 tok/s` | **`118.7 tok/s`** (**`2.79×`**) | **`246.7 tok/s`** | 영문 `138.2` / 한글 `99.2` | `10/10 0-mis · 단일 32GB` |
| **4× P100 16GB** (`sm_60` `TP4` PCIe) | **`31.0 tok/s`** | `28.2 tok/s` (DF=0 기본 권장) | `57.8 tok/s` (구조화) | `T=0.7` **`31.2`** · 웜 **`201.9 ms`** (`296.6×`) | Tensor Core 부재로 DF=0 권장 |
| **2× P100 16GB** (`sm_60` `TP2` PCIe) | **`25.4 tok/s`** | `18.7 tok/s` (DF=0 기본 권장) | `38.6 tok/s` (구조화) | 2장 16GB PCIe 실동작 | DF=0 기본 권장 |

<details>
<summary><b>Muse-Glimmer-1.5-30B 10도메인 세부 실측 매트릭스 및 실행 명령 보기 (V100 · P100)</b></summary>

![Muse-Glimmer 1.5 V100 · P100 10도메인 매트릭스](docs/lucy_muse_glimmer_v100_p100_10domain_matrix_ko.png)

```bash
# Mistral 5 (NemoChonk-Nano-95B-A7B) — 4× V100 NVLink (16K, MTP-3 + 연속 배칭)
./rust/target/release/lucy-engine --serve-nemochonk-tp4 \
  ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 16384 nemochonk-nano-95b

# Mistral 5 — 4× P100 PCIe 최대 병렬 처리량 (4K -> max_slots=28, 325.9 tok/s; 8K -> max_slots=15, 236.6 tok/s)
LUCY_NEMOCHONK_HOST_EMB=1 LUCY_NEMOCHONK_MTP=1 \
  ./rust/target/release/lucy-engine --serve-nemochonk-tp4 \
  ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 4096 nemochonk-nano-95b

# Muse-Glimmer-1.5-30B-INT4 — V100(1/2/4장) 자동 TP1/TP2/TP4 + DFlash-2 (T=0.0 및 무손실 T>0)
./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 0,1,2,3 0.0.0.0:18097 16384 muse-glimmer-1.5-30b

# Muse-Glimmer-1.5-30B-INT4 — 4× P100 PCIe 최대 병렬 처리량 (동일 소켓 PHB TP2×2 + 스마트 라우터, 112.0 tok/s)
LUCY_MUSE_DFLASH=0 ./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 0,1 127.0.0.1:18097 16384 muse-glimmer-1.5-30b &
LUCY_MUSE_DFLASH=0 ./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 2,3 127.0.0.1:18098 16384 muse-glimmer-1.5-30b &
./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend muse-glimmer-1.5-30b=127.0.0.1:18097 \
  --backend muse-glimmer-1.5-30b=127.0.0.1:18098 --default-model muse-glimmer-1.5-30b
```

</details>

### 도메인별 실체감 속도 (`C=1`, `T=0.0` · 한국어 산문 · 코드 · JSON · 구조화)

표준 10개 도메인 스위트(`benchmarks/lucy_bench.py`) 기준 **한국어 산문(일반 대화·작문)**과 **코드·JSON** 실측치입니다:

| 하드웨어 · 모델 | 한국어 산문 (`ko_prose`) | 한국어 코드 (`ko_code`) | 한국어 JSON (자유 / 스키마) | 한글 구조화 / 영문 코드 | 10도메인 평균 (한 / 영) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **2× V100 32GB** · 35B FITQ + `B=16` | **`170.6 tok/s`** (영 `185.9`) | **`256.5 tok/s`** | `260.1` / `341.9 tok/s` | **`552.0`** / `290.1 tok/s` | **`323.6 tok/s`** (`316.2` / `330.9`) |
| **2× V100 32GB** · 35B 순정 AWQ + `B=16` | **`157.6 tok/s`** (영 `178.5`) | **`210.2 tok/s`** | `206.0` / `335.8 tok/s` | **`592.2`** / `308.9 tok/s` | **`331.3 tok/s`** (`300.4` / `362.3`) |
| **4× P100 16GB** · 35B `TP4` PCIe | **`93.1 tok/s`** (`T=0.7` `94.9`) | **`127.9 tok/s`** | `137.6` / `175.7 tok/s` | **`298.2`** / `164.8 tok/s` | **`172.1 tok/s`** (`T=0.7` `176.0`) |
| **2× P100 16GB** · 35B `TP2` PCIe | **`88.2 tok/s`** (영 `79.1`) | **`116.6 tok/s`** | `127.3` / `136.4 tok/s` | **`249.4`** / `118.6 tok/s` | **`140.7 tok/s`** (`T=0.7` `143.6`) |
| **1× GB10 128GB** · 35B `TP1` + `B=16` | **`73.8 tok/s`** (`T=0.7` `64.4`) | **`94.6 tok/s`** | `96.9` / `120.5 tok/s` | **`271.5`** / `112.4 tok/s` | **`123.7 tok/s`** (`T=0.7` `138.9`) |
| **1× RTX 4060 Ti 8GB** · 35B Win11 (`6.7 GiB`) | **`55.2 tok/s`** (`T=0.7` `48.6`) | **`60.9 tok/s`** (`T=0.7` `63.4`) | `64.7` / `84.6 tok/s` | **`147.4`** (영 `158.0`) / `67.7` | **`83.8 tok/s`** (`82.6` / `85.1`) |
| **1× GB10 128GB** · **125B `TP1` 순수 GGUF** | **`22.9 tok/s`** (영 `35.7`) | **`54.5 tok/s`** | `43.5` / `79.6 tok/s` | **`103.5`** (영 `108.8`) / `56.0` | **`62.4 tok/s`** (`T=0.7` `66.0`) |

<details>
<summary><b>기존 4-GPU V100/P100 3-Way 세부 차트 보기</b></summary>

![Lucy Engine v1.5 4-GPU 실기 통합 벤치마크 리포트](docs/lucy_v15_3way_report_ko.png)

</details>

### 장문 프리필 및 무손실 `T=0.7` 샘플링

**V100 · Qwen4-35B-A3B (`FITQ 5.1bpw`)** 실측 기준:

| 항목 | 측정 범위 | 실측 수치 | 비고 |
| --- | --- | ---: | --- |
| **콜드 프리필 `4K` / `16K` / `32K`** | `2× V100` (`TP2`) | **`4,698` / `5,296` / `4,698` tok/s** | 4,064t `0.865s` · 16,650t `3.144s` · 32,418t `6.900s` (`14.45s` 대비 **2.09×**) |
| **웜 `32K` 프리픽스 캐시 히트** | `2× V100` (`TP2`) | **`62.4 ms` TTFT** | GPU 연속 패킹 KV gather/scatter (콜드 대비 **115×**, 비트 일치) |
| **멀티턴 `32K` 부분 히트** | `2× V100` (`TP2`) | **`846 ms` TTFT** | 캐시된 32K 프리픽스 뒤 턴2 접미 처리 |
| **무손실 `T=0.7` (`top_p=0.9`) `C=1`** | `2× V100` (`TP2`) | **평균 `386.7` / 피크 `587.3` tok/s** | 8종 벤치마크 (비투기 `134.4 tok/s` 대비 **2.88×**, 시드 다양성 `3/3`) |
| **무손실 `T=0.7` 배치 `C=32` / `C=64`** | `4× V100` (`TP2x2`) | **`1,671.6` (산문) / `2,031.8` (정형) tok/s** | 동일 조건 `T=0.0`(`1,780.4`/`2,097.2`) 대비 `93.9%–96.9%` · 혼합 `C=32`: **`1,600.7 tok/s`** |

### 단일 GPU (`TP1`), 하이브리드 호스트 RAM 오프로딩 및 PCIe DDIO

**Tesla V100 32GB (`sm_70`)**, **Windows 11 RTX 4060 Ti 8GB (`sm_89` + 16T AVX2-VNNI DDR5 오프로드)**, **Blackwell GB10 128GB (`sm_121a`)** 실측 결과입니다(비정상 출력 `0건`, CUDA `Xid 0건`, 활성 설정은 `/health`의 `"config"`에 실시간 노출):

| 하드웨어 · 모드 | 모델 (가중치 크기) | MoE 배치 (GPU / RAM) | VRAM | `C=1` 생성 속도 (`tok/s`) | 비고 |
| --- | --- | --- | ---: | ---: | --- |
| **`2× V100`** (`serve` 자동 NVLink + `DFlash2 B=16`) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `20.4 GiB/GPU` | **`206.6 tok/s`** | `TTFT 66.7 ms`, 자동 `KV=7.5 GiB` |
| **`1× V100`** (`TP1` FITQ + `DFlash2 B=16`) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `28.7 GiB` | **`184.0 tok/s`** | `TTFT 80.3 ms`, 자동 `KV=4.6 GiB` |
| **`1× V100`** (`TP1` FITQ + MTP-3) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `29.2 GiB` | **`140.0–164.4 tok/s`** | `512`토큰 웜 캐시 `TTFT 37.6 ms` (`KV=5.6 GiB`) |
| **`2× V100`** (`serve --config` `--profile pcie` DDIO) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `16.3 GiB/GPU` | **`113.1 tok/s`** | 런타임 Zero-Copy 핀드 AllReduce (`KV=4.0 GiB`) |
| **`1× V100`** (`TP1` 순수 AWQ `W4A8-g128` 오프로드) | Qwen4-35B-A3B (`35B · 20 GB`) | `16/40` GPU · `24` RAM | `12.3 GiB` | **`20.4 tok/s`** | `16 GB` GPU 적재 가능 (`KV=2.0 GiB`) |
| **`1× V100`** (`TP1` FITQ 하이브리드 오프로드) | Qwen4-35B-A3B (`35B · 22 GB`) | `16/40` GPU · `24` RAM | `14.1 GiB` | **`15.5–17.2 tok/s`** | `16 GB` GPU 적재 가능 (`KV=2.0 GiB`) |
| **`1× V100`** (`TP1` 전체 호스트 RAM 오프로드) | Qwen4-35B-A3B (`35B · 22 GB`) | `0/40` GPU · `40` RAM | `5.2 GiB` | **`11.9 tok/s`** | `8 GB` GPU 적재 가능 (`KV=1.0 GiB`, PCIe 직접 스트리밍) |
| **`1× RTX 4060 Ti 8GB`** (`Win11` `sm_89` 비투기) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `0/40` GPU · `20/256` LRU | `6.1 GiB` | **`33.5 tok/s`** (피크 `38.0 tok/s`) | 16T AVX2-VNNI 콜드 MoE, `ALL_PASS` (`bad=0`) |
| **`1× RTX 4060 Ti 8GB`** (`Win11` `sm_89` Pure `DFlash2` + 3-Way) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `0/40` GPU · `20/256` LRU | `6.7 GiB` | **`82.8–83.8 tok/s`** (피크 **`158.0 tok/s`**) | `T=0.7` **`81.0–81.8 tok/s`** · `C=2` **`83.9 tok/s`** · `29K` 웜 **`47.5 ms`** (`1,351×`) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` `DFlash2 B=16`) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `40/40` 통합 메모리 | `~25 GiB` | **`123.7–138.9 tok/s`** (피크 **`271.5 tok/s`**) | `C=16` **`717.4 tok/s`** (정형) / `513.0` (코드) · `57K` 웜 **`21.3 ms`** (`1,335×`) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` 순수 GGUF 비투기) | **Qwen3.8-Flash-Next 125B** (`125B · 111 GB`) | `48/48` 통합 메모리 | `97 GiB` | **`29.4 tok/s`** (피크 `31.1 tok/s`) | `en 29.2 / ko 29.7 tok/s` · `ALL_PASS` (`bad=0`, 콜드 로드 `85초`) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` 순수 GGUF `DFlash2`) | **Qwen3.8-Flash-Next 125B** (`125B · 111 GB`) | `48/48` 통합 메모리 | `98 GiB` | **`62.4–66.0 tok/s`** (피크 **`108.8 tok/s`**) | `C=8` **`227.6 tok/s`** (코드) / **`218.0 tok/s`** (정형) · `29K` 웜 **`13.9 ms`** (`2,495×`) |

> **측정 조건 공개**: V100 실측은 **Tesla V100 SXM2 32GB (300W 전력 제한, 1012 MHz HBM2 OC)** 환경이며(기본 HBM2 클럭 877 MHz), P100 실측은 **Tesla P100 PCIe 16GB (1328 MHz)** 환경입니다. Ada `sm_89` 오프로드 실측은 **Windows 11 x86_64 + RTX 4060 Ti 8GB + 듀얼채널 DDR5 (16T AVX2-VNNI)** 환경에서 **35B 파라미터 `Qwen4-35B-A3B` (`22 GB` 가중치)** 전체를 `6.7 GiB` VRAM에 적재해 측정했으며, GB10 실측은 **NVIDIA GB10 128GB 통합 메모리(`sm_121a`)** 기준입니다. 모든 수치는 클라이언트 기준 OpenAI HTTP/SSE 전체 시간으로 측정했습니다.

## 지원 모델 및 내장 GPU 양자화기

표준 가중치로 바로 시작하거나, 저장소에 포함된 GPU 양자화기로 최대 성능 가중치를 직접 변환할 수 있습니다.

| 가중치 형식 | 실행 방법 | 설명 |
| --- | --- | --- |
| **AWQ Safetensors (`W4A16` / `W4A8-g128`)** | `--serve-q35-tp2` / `--serve-fn`에 `<model_dir>` 직접 전달 | 추가 환경변수 없이 즉시 기동 가능. P100에서 AWQ 단독 실행 시 `LUCY_SM60_NO_FAST_MOE=1` 지정. |
| **Lucy-VQ (`.lvq`, `LQ5` 5.125 bpw / `L2D4` 4.125 bpw)** | `cuda/tools/lucy_quant.py`로 FP8 MoE safetensors 변환 후 `LUCY_VQ_FILE=./model.lvq` 지정 | 저장소에 포함된 내장 GPU 양자화기로 직접 생성(아래 명령 참고). |
| **FITQ 5.1bpw GGUF + 선택형 DFlash2 드래프터** | `LUCY_FITQ_GGUF_DIR=...` 및 선택적으로 `LUCY_DFLASH2_DIR=...` 지정 | 위 실측 벤치마크의 최고 성능 구성(`B=8/16` 배치 투기 디코딩 포함). |

### 자체 증류 `B=16` DFlash2 드래프터 (`Qwen4-35B-A3B`, Apache-2.0)

[GitHub Releases (`v1.5.1`)](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.1)에서 `lucy-qwen4-35b-a3b-dflash2-b16.tar.gz` (`606 MB`, 압축 해제 시 `755 MB`, 자체 생성 `64K` / `128K` 어휘표 포함)를 내려받아 `--drafter ./lucy-qwen4-35b-a3b-dflash2-b16`(또는 `LUCY_DFLASH2_DIR=...`)로 지정하면 됩니다. `FITQ 5.1bpw`뿐 아니라 순정 AWQ 체크포인트에도 그대로 호환됩니다(`2× V100 TP2`, 10개 도메인 `T=0.0`, 오답·불일치 `0건`):

| 드래프터 · 타깃 모델 (`2× V100 TP2`) | 오프라인 `E[τ]` | 10도메인 평균 | 한글 5종 | 영문 5종 | 단독 피크 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공식 `RadixArk B=8` + FITQ 5.1bpw | `3.40` | `297.7 tok/s` | `277.4 tok/s` | `318.0 tok/s` | `510.1 tok/s` |
| **자체 `B=16` + FITQ 5.1bpw** | **`4.63` (+36.2%)** | **`323.6` (+8.7%)** | **`316.2` (+14.0%)** | `330.9` (+4.1%) | **`552.0 tok/s`** |
| **자체 `B=16` + 순정 AWQ** | **`4.17` (+22.6%)** | **`331.3` (+11.3%)** | **`300.4` (+8.3%)** | **`362.3` (+13.9%)** | **`592.2 tok/s`** |

### FP8 MoE 모델을 Lucy-VQ (`.lvq`)로 직접 양자화하기

```bash
# 1. GPU 양자화 공유 라이브러리 빌드
nvcc -O3 -arch=sm_70 -Xcompiler -fPIC -shared \
  cuda/tools/lucy_quant.cu -o cuda/tools/liblucy_quant.so

# 2. FP8 MoE safetensors 변환 (LQ5 = 5.125 bpw, L2D4 = 4.125 bpw)
python3 cuda/tools/lucy_quant.py \
  --model-dir ./models/qwen4-35b-fp8 \
  --out ./models/qwen4-35b-lq5.lvq \
  --profile lq5 --device 0
```

## 아키텍처

![Lucy Engine v1.5 아키텍처 개요](docs/lucy_v15_overview_ko.png)

## 하드웨어별 서빙 및 스마트 라우터

전체 CLI 옵션과 환경변수는 `./rust/target/release/lucy-engine --help`로 확인할 수 있습니다.

| 하드웨어 | 프로필 | 모델 | 병렬 구성 | 권장 옵션 |
| --- | --- | --- | --- | --- |
| **V100 SXM2 4×/8×32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4` / `TP4x2` | `--serve-fn`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=7` |
| **V100 SXM2 4×/8×32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP2x2` / `TP2x4` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=15`, `LUCY_DF_SURV_THRESH=0.20`, `LUCY_DF_BUCKET=1`, `LUCY_DF_TRUNC_BLK=1`, `LUCY_DF_SNAP_MAX=2048` |
| **V100 PCIe 2×/4×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` / `TP2x2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1` |
| **P100 PCIe 2×/4×16GB** | `p100` / `pascal` | Qwen4-35B-A3B | `TP2` / `TP2x2` | `serve --profile pcie` (또는 `--serve-q35-tp2`), `LUCY_FITQ_GGUF_DIR`, `LUCY_KV_POOL_GB=1.3`, `LUCY_BATCH_DFLASH2=0`, `LUCY_BATCH_MTP=0` |
| **Blackwell GB10 128GB** | `sm121` | Qwen3.8-Flash-Next 125B / Qwen4-35B-A3B | `TP1` 순수 GGUF | `--serve-fn-tp1` (또는 `serve --gpus 0`), `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_KV_POOL_GB=4.0` |
| **단일 GPU 1×8–32GB (Linux / Win11)** | `auto` / `fatbin` / `sm89` / `pascal` | Qwen4-35B-A3B | `TP1` + LRU/CPU 오프로드 | `serve --gpus 0` (또는 `--serve-q35-tp1`), `LUCY_GPU_MOE_LAYERS=auto\|0..40`, `LUCY_MOE_LRU_SLOTS=20`, `LUCY_CPU_MOE_THREADS=16` |

> DDIO AllReduce 지연을 최소화하려면 TP2 2장씩 같은 CPU 소켓(같은 PCIe 루트)에 배치하는 것을 권장합니다. PCIe 전용 4장 125B 호스트(`--serve-fn`)에서도 `serve --profile pcie` 또는 `LUCY_FORCE_DDIO=1`로 런타임 4-랭크 Zero-Copy DDIO 폴백이 자동 활성화됩니다.

<details>
<summary><b>운영 서빙 전체 실행 명령 (V100 125B · V100 35B · P100 35B · 스마트 라우터)</b></summary>

#### V100 125B TP4 서빙 (`FITQ 5.1bpw` + 4-랭크 분산 배치 DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

#### Blackwell GB10 128GB 단일 GPU 125B TP1 서빙 (순수 GGUF `FITQ 5.1bpw` + 배치 DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=4.0 LUCY_RAM_PREFIX_GB=4 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn-tp1 ./models/fn-fitq-5.1bpw 0 0.0.0.0:18089 8 65536 lucy-qwen4-flash-next-tp1
```

#### V100 35B TP2 서빙 (`FITQ 5.1bpw` + 배치 `B=16` DFlash2)
```bash
# 섬 A (GPU 0,1)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-b16 \
LUCY_BATCH_DFLASH2=1 LUCY_KV_POOL_GB=5.0 \
LUCY_SERVE_MTP_K=15 LUCY_SUFFIX_MAX_K=15 \
LUCY_DF_CONF_THRESH=0.0 LUCY_DF_SURV_THRESH=0.20 LUCY_DF_BUCKET=1 LUCY_DF_TRUNC_BLK=1 LUCY_DF_SNAP_MAX=2048 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 131072 lucy-qwen4-35b-a3b-tp2
```

#### P100 35B TP2 서빙 (`FITQ 5.1bpw` + 네이티브 `sm_60` `__hfma2`)
```bash
# 섬 A (GPU 0,1 — 4장 TP2x2 구성 시 GPU 2,3을 :18092로 추가)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-drafter \
LUCY_BATCH_MTP=0 LUCY_BATCH_DFLASH2=0 LUCY_KV_POOL_GB=1.3 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 32 32768 lucy-qwen4-35b-a3b-tp2
```

#### 다중 섬 스마트 라우터 (`--serve-router`)
```bash
LUCY_ROUTER_READ_SECS=0 ./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend lucy-qwen4-flash-next=127.0.0.1:18089 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18090 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18091 \
  --alias auto=lucy-qwen4-35b-a3b-tp2 --alias fast=lucy-qwen4-35b-a3b-tp2 --alias smart=lucy-qwen4-flash-next \
  --default-model lucy-qwen4-35b-a3b-tp2
```

</details>

## 사고 길이 예산 및 추론 강도 제어

모든 서빙 백엔드(`serve`, `--serve-fn`, `--serve-fn-tp1`, `--serve-q35`, `--serve-q35-tp1`, `--serve-q35-tp2`)와 `--serve-router`에서 투기 디코딩 경계를 깨지 않는 요청별 사고 길이 제어를 지원합니다.

- **JSON 요청 필드**: `thinking_token_budget`(`>= 0` 또는 `-1` 무제한), `reasoning_effort`(`off`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `enable_thinking`, `thinking: { type, budget_tokens }`, `reasoning: { effort }`, `output_config: { effort }`, `chat_template_kwargs`.
- **HTTP 헤더**: 요청 `X-Lucy-Thinking-Budget` · `X-Lucy-Reasoning-Effort`, 응답 `X-Lucy-Think-Budget` · `X-Lucy-Reasoning-Effort` · `X-Lucy-Think-Tokens` · `X-Lucy-Think-Forced`, 그리고 `usage.completion_tokens_details.reasoning_tokens`.
- **단계별 기본 예산**: `minimal=128`, `low=512`, `medium=2048`, `high=8192`, `xhigh=무제한` (`LUCY_EFFORT_*_BUDGET`로 조정 가능).
- **본문 전용 `max_tokens` 분리**: 기본값(`LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS=1`)에서 `<think>...</think>` 사고 토큰은 `max_tokens`를 차감하지 않으며(`LUCY_MAX_THINK_SAFETY=16384` 안전 상한 유지), 미지정 기본값은 `4096`(`LUCY_DEFAULT_MAX_TOKENS`)입니다.

## 라이선스

[MIT](LICENSE)
