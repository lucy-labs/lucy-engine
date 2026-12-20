<p align="center">
  <img src="docs/lucy_banner.png" alt="Lucy Engine v1.5 — Pure-Rust + Custom CUDA LLM Engine for Tesla V100 &amp; P100" width="100%">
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
  <a href="#live-demos">Live Demos</a> ·
  <a href="#latest-updates">Updates</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-benchmarks">Benchmarks</a> ·
  <a href="#long-context-prefill--lossless-t07-sampling">Long Context &amp; T&gt;0</a> ·
  <a href="#models--built-in-gpu-quantizer">Models &amp; Quantization</a> ·
  <a href="#serving-profiles--smart-router">Serving</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="README_KO.md"><b>한국어</b></a>
</p>

---

**Lucy Engine** is a pure-Rust + custom CUDA LLM inference engine built from scratch for legacy datacenter GPUs (**NVIDIA Tesla V100 `sm_70`** and **Tesla P100 `sm_60`**) — compiled into a single **3 MB native binary** with **zero Python or framework runtime overhead**.

- **4× V100 32GB · Qwen4-35B-A3B (`TP2x2`)**: up to **`625.1 tok/s`** single-user (`C=1`), **`2,737.0 tok/s`** batched (`C=64` sJSON)
- **4× V100 32GB · Qwen3.8-Flash-Next 125B (`TP4`)**: **`623.7 tok/s`** (`C=16`) with 4-rank sharded batched speculation
- **4× P100 16GB · Qwen4-35B-A3B (`TP4` / `TP2x2`)**: up to **`303.9 tok/s`** (`C=1` `TP4`, `2× P100` `252.7 tok/s`), **`913.0 tok/s`** batched (`C=64`, lossless `T=0.7` **`846.0 tok/s`**) on PCIe Gen3 with native Pascal `sm_60` kernels + DFlash2
- **Single-GPU `TP1` (Blackwell GB10 & 8 GB RTX)**: **GB10 128GB** Qwen4-35B-A3B **`138.9` avg / `271.5 tok/s` peak** (`C=16` **`717.4 tok/s`**, `57K` warm **`21.3 ms`**) and **Qwen3.8-Flash-Next 125B `TP1`** Pure-GGUF **`66.0` avg / `108.8 tok/s` peak** (`C=8` **`227.6 tok/s`**, `29K` warm **`13.9 ms`**); **Windows 11 RTX 4060 Ti 8GB** (`0/40` GPU MoE + 20-slot LRU + AVX2-VNNI) **`82.8–83.8` avg / `158.0 tok/s` peak** (`29K` warm **`47.5 ms`**)
- **Long Context & Lossless `T=0.7`**: **`6.90 s`** cold 32K prefill (**2.09×** speedup), **`62.4 ms`** warm 32K prefix cache hit (**115×**, bit-exact), and **`386.7 tok/s` avg / `587.3 tok/s` peak** lossless `T=0.7` speculation (**2.88×** over non-speculative decoding)

<a id="live-demos"></a>
## Live 1× Real-Time Demos

All recordings below are strict **1× real-time** playback from unedited SSE timestamps on **2× Tesla V100 SXM2 32GB** (300W, 1012 MHz HBM2 OC) running **Qwen4-35B-A3B** (`FITQ 5.1bpw` + `DFlash2 B=16` + `LUCY_DF_SNAP_MAX=2048`) — 100% verbatim model output.

### 1. 24-Node GPU Cluster Telemetry Log → Strict JSON (`636.1 tok/s` · `1× Real-Time`)

`2,820 tokens` in `4.433 s` · `TTFT 29.7 ms` (warm `1,786`-tok prompt, `DF_SNAP=2048`; cold decode `626.1 tok/s`) · Lossless `T=0.7, top_p=0.9` · **24/24 nodes (`240/240` fields) exact match** · [Inspect Verbatim JSON](docs/demos/telemetry_generated.json)

<p align="center">
  <img src="docs/demos/lucy_demo_telemetry.gif" alt="Lucy Engine v1.5 — 636.1 tok/s 1x Real-Time 24-Node Telemetry JSON Extraction on 2x Tesla V100" width="100%">
</p>

### 2. Animated Pelican Riding a Bicycle (`SVG + 2-Bone IK rAF` · `280.5 tok/s` · `1× Real-Time`)

`2,687 tokens` in `9.58 s` · `TTFT 47.9 ms` · Lossless `T=0.7, top_p=0.9` · Live progressive SVG + smooth `1×` pedaling kinematics immediately on `</html>` · [Inspect Verbatim HTML](docs/demos/pelican_generated.html)

<p align="center">
  <img src="docs/demos/lucy_demo_pelican.gif" alt="Lucy Engine v1.5 — 280.5 tok/s 1x Real-Time Animated Pelican SVG and JS Generation on 2x Tesla V100" width="100%">
</p>

### 3. Bouncing Ball in a Spinning Hexagon (`HTML5 Canvas Physics` · `286.0 tok/s` · `1× Real-Time`)

`1,636 tokens` in `5.72 s` · `TTFT 34.8 ms` · Lossless `T=0.0` · Live `1×` Canvas physics simulation immediately on `</html>` · [Inspect Verbatim HTML](docs/demos/hexagon_generated.html)

<p align="center">
  <img src="docs/demos/lucy_demo_hexagon.gif" alt="Lucy Engine v1.5 — 286.0 tok/s 1x Real-Time Bouncing Ball in Spinning Hexagon on 2x Tesla V100" width="100%">
</p>

## Latest Updates

- **2026-12-20 (`v1.5.5` · Tesla V100 & P100 Native 50L/30L Vision, `1× 16GB` Full VRAM, `4.32×` Lossless `T=0.7`, Web UI & Anthropic/Ollama API)** — Added native CUDA vision towers, automatic single-16GB full-VRAM serving, lossless full-vocab `T>0` acceleration, multi-protocol API compatibility, and self-contained prebuilt binaries (`v100-nvlink`, `v100-pcie`, `p100`) exclusively targeting **Tesla V100 (`sm_70`)** and **Tesla P100 (`sm_60`)**:
  - **Native CUDA Vision Towers (`vision_v155_sm70.cuh`)**: Pure-Rust + CUDA **50L ViT** for **Muse-Glimmer-1.5-30B** (`Vram` `380.9 ms` `1.54 GiB` / `Stream` `421.9 ms` **`0 MiB`**, `cosine=0.999933`) and **30L Pixtral ViT** for **Mistral 5 (`95B`)** (`Vram` `155.1 ms` `3.11 GiB` / `Stream` `507.4 ms` **`0 MiB`**, `cosine=0.999971`) with automatic `auto` VRAM-tier switching and prefix-cache image isolation.
  - **Single-Card `1× 16GB` Full VRAM (`1× P100 16GB` & `1× V100 16GB`)**: Automatic `HostFq4Embed` + low-VRAM `RankScratch` runs `Muse-Glimmer-1.5-30B` (`16K` context + `DFlash-2` + 50L Stream Vision) on a **single 16GB P100** with zero extra flags (`16,009 MiB` steady / `16,033 MiB` vision peak, `T=0` `8.93 tok/s`, Vision TTFT `1,212.8 ms`).
  - **`4.32×` Lossless `T=0.7 (top_k=0)` Speedup**: GPU FP64 `sum_exp` kernel with exact `±1e-4` `top_p` boundary full-vocab fallback accelerates `4× V100` Muse-Glimmer `T=0.7 top_k=0` from **`26.05 → 112.54 tok/s` (`4.32×`)** (structured output **`39.32 → 151.69 tok/s` · `3.86×`**) with exact distribution equivalence.
  - **Live `4× V100 NVLink` Multi-Batch & `128K` Context Tier Sweeps**: Mistral 5 `TP4 C=64` **`1,076.40 tok/s`** (`C=32` lossless `T=0.7` `806.52 tok/s`), Muse-Glimmer `TP4 C=64` **`576.92 tok/s`** · `TP1×4 C=128` **`732.91 tok/s`**; full `128K` VRAM supports **27 slots** on Muse (`91.2K` warm cache **`584.3 ms` · `347.0×`**) and **13 slots** on Mistral 5 (`33.8K` warm cache **`533.9 ms` · `123.6×`**).
  - **Built-in Web Chat UI · Anthropic `/v1/messages` · Ollama `/api/*` (`compat_api.rs`)**: Zero-dependency dark playground at `GET /ui` (or browser `GET /`) with image drag-and-drop, collapsible `<think>` blocks, and live `tok/s` HUD, plus native Claude Code (`/v1/messages`) and Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`) support.
- **2026-12-20 (`v1.5.4` · V100 & P100 Continuous Batching, Lossless `T>0` Speculation & Kernel Optimizations)** — Upgraded both **Muse-Glimmer-1.5-30B** and **Mistral 5 (`NemoChonk-Nano-95B-A7B`)** from `C=1`-only serving to **`C=1..64` continuous batching + lossless `T>0` speculative decoding + V100/P100 kernel optimizations**:
  - **Muse-Glimmer-1.5-30B (`--serve-muse-glimmer`)**: `MAX_BATCH=64` continuous batching (auto VRAM `max_slots` sizing + `LUCY_MUSE_MAX_SLOTS`), lossless `T>0` `DFlash-2` rejection sampling (both full-vocab `top_k=0` and `top_k<=64`), `PinnedArHost` parallel PCIe AllReduce, `ArMode::P2pGpu` NVLink, V100 `sm_70` `M=17..64` WMMA, zero-HBM-dequant Pascal `sm_60` `sm60_mg_fq4_hfma2_tiled_kernel<8/16>` (`M=5..24`, cuBLAS handoff at `M>=25`), and strict non-NVLink PCIe P2P deadlock guard (`v100_sm70_mg_p2p_nvlink_ok`). **Live `4× P100`**: `TP4 C=8` **`73.46 tok/s`** (`+130.6%`), `C=16` **`87.16 tok/s`** (`+66.9%`), `C=64` **`109.54 tok/s`**; same-socket `PHB` **`TP2×2` (`DF=0`) `C=64` `112.04 tok/s`** (`C=92` zero errors, best `4× P100` throughput); `0/4` exact parity.
  - **Mistral 5 (`NemoChonk-Nano-95B-A7B`, `--serve-nemochonk-tp4`)**: `MAX_BATCH=64` continuous batching (4 batched multi-slot kernels: `gdp_conv3_silu`, `gdp_rank3`, `fp4_pack_e8m0`, `mqa_nope` + `LUCY_NEMOCHONK_MAX_SLOTS`), lossless `T>0` `MTP-3` rejection sampling, `PinnedArHost` parallel PCIe AllReduce + coalesced `72 AR/step` MoE AllReduce, `MAX_C=8` MXFP4 LatentMoE grouped kernel (`M=5..24` `c4`, `M>=25` `c8`), and `ArMode::P2pGpu` NVLink. **Live `4× P100`**: `C=1` non-spec **`69.87 tok/s`** (`+61%`), `MTP-3` **`83.36 tok/s`** (peak `106.86`, `+20.6%`), lossless `T=0.7` `MTP-3` **`80.13 tok/s`** (peak `105.82`), `8K` `C=15` **`236.56 tok/s`**, **`4K` `C=28` `325.93 tok/s`** (`11.66 tok/s/req`, `0/4` exact parity).
- **2026-12-20 (`v1.5.3` · Tesla V100 & P100 Release)** — Added native pure-Rust + CUDA backends for **Mistral 5 (`NemoChonk-Nano-95B-A7B`)** and **Muse-Glimmer-1.5-30B (`QAD INT4` + official `DFlash-2`)** targeting **Tesla V100 (`sm_70`)** and **Tesla P100 (`sm_60`)**:
  - **Mistral 5 (`NemoChonk-Nano-95B-A7B`, `--serve-nemochonk-tp4`)**: `MXFP4` MoE + `MTP-3` mega-graph + `LL8B` P2P AllReduce + `HostPrefixCache`. **`4× V100 NVLink`**: **`178.0 tok/s`** 10-domain avg (`+44.1%`, peak **`257.1`**, `10/10 0-mis`, `12.8K` warm **`181.8 ms` · `100.8×`**). **`4× P100 PCIe`** (host embedding offload + `sm_60` kernels): **`69.1 tok/s`** avg (`+59.2%`, peak **`114.6`**, `10/10 0-mis`, `12.8K` warm **`252.0 ms` · `145.5×`**).
  - **Muse-Glimmer-1.5-30B (`--serve-muse-glimmer`)**: Official `fractional_q4` INT4 + official `DFlash-2` (`B=16`) drafter + **automatic `TP1 / TP2 / TP4` sharding** + 16-byte NVLink GPU barrier `M=16` CUDA Graph + 1-stage pipelined `FQ4 WMMA`. **`4× V100`**: **`284.5 tok/s`** avg (**`3.44×`**, peak **`591.6`**, `T=0.7` `79.5`, `12.7K` warm **`265.0 ms` · `49.9×`**); **`2× V100`**: **`194.1 tok/s`** (**`3.06×`**); **`1× V100`**: **`118.7 tok/s`** (**`2.79×`**), all `10/10 0-mis`. **`4× P100` / `2× P100` PCIe**: non-speculative `DF=0` **`31.0` / `25.4 tok/s`**, `T=0.7` **`31.2 tok/s`**, `12.7K` warm **`201.9 ms` (`296.6×`)** (`DF=0` currently recommended on P100 due to no Tensor Cores for `M=16` verify; `DFlash-2` structured peak `57.8 tok/s`).
- **2026-12-18 (`v1.5.2`)** — Added single-GPU **Qwen3.8-Flash-Next 125B Pure-GGUF `TP1`** backend (`fn_qwen4_tp1.rs`, `--serve-fn-tp1` & automatic `serve` dispatch for `TP1`: loads `FITQ 5.1bpw` MoE + `Q8_0` dense + `IQ4_NL` PLE directly from sharded GGUF with batched `DFlash2` and lossless `T>0`, delivering **`66.0` avg / `108.8` peak / `C=8` `227.6 tok/s`** and **`13.9 ms`** warm `29K` prefix hit on a single Blackwell GB10 128GB). Fixed four verified cross-platform and scaling bugs: (1) **512-expert `TP1` shared-memory OOB** in `FITQ T5` & `grouped_dp4a` group-builder kernels (`[256] → [512]` with strided `256`-thread loops), (2) **`ColdMoeThreadPool` `SeqCst` lost-wakeup deadlock** + `phase_barrier` yield under high-thread CPU offload, (3) **Pure DFlash2 offload auto-enable** + GB10 unified-memory `nvidia-smi` `[N/A]` VRAM fallback in `config.rs`, and (4) **native Windows 11 portability** (`GlobalMemoryStatusEx`, `seek_read`, `#ifndef _WIN32` guards, generic `LUCY_CUDA_LIB_DIR` / `CUDA_PATH` linking in `build.rs`) plus **3-Way Shared Expert / GPU Hot / CPU Cold overlap** (**`82.8–83.8` avg / `158.0 tok/s` peak** on RTX 4060 Ti 8GB at `0/40` GPU MoE, **`2.5×`** vs `33.5 tok/s` non-speculative).
- **2026-12-18 (`v1.5.1`)** — Released clean-room **`B=16` DFlash2 drafter** for `Qwen4-35B-A3B` (`Apache-2.0`, `606 MB` `.tar.gz` on [GitHub Releases](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.1), distilled from official `RadixArk/Qwen4-35B-A3B-Dflash2`: `2× V100` 10-domain **`323.6 tok/s`** `+8.7%` / KO **`+14.0%`** / peak **`552.0`**, and drop-in compatible with stock AWQ at **`331.3` avg / `592.2 tok/s` peak**). Also landed **Pascal `sm_60` max optimization** (`2× P100` `140.7` avg / `252.7` peak, `4× P100 TP4` `176.0` avg / `303.9` peak, `4× P100 TP2x2 C=64` **`913.0 tok/s`** / lossless `T=0.7` **`846.0 tok/s`**), pure-Rust **JSON Schema PDA** (`json_guided.rs`), per-layer **LRU VRAM expert cache + CPU SIMD cold-expert offload** (`moe_cache.rs`, `moe_cpu_simd.rs`), **Blackwell `sm_100a/120a/121a`** streaming loads (`sm121_blackwell.cuh`), and the reproducible benchmark suite (`benchmarks/lucy_bench.py`, `docs/BENCHMARK_SPEC.md`).
- **2026-12-17** — Added unified **`lucy-engine serve`** CLI with automatic GPU/VRAM/RAM/NVLink hardware planning (`--plan`, `--dry-run`, `--profile auto|speed|low-vram|pcie`), locked TOML round-trip (`--emit-config` / `--config`), 64-variable **`--check-env`** typo audit, and `/health` `"config"` snapshot; **multi-arch builds** (`./build.sh auto`, `sm_70..sm_90` 33 MB `fatbin`, `sm_60+sm_61` 8.4 MB `pascal` fatbin); **single-GPU `--serve-q35-tp1`** with hybrid GPU / Pinned Host-RAM MoE offloading (`5.2 GiB` VRAM at `0/40` GPU MoE, up to **`184.0 tok/s`** single-V100 with `DFlash2`); and runtime **PCIe DDIO Zero-Copy AllReduce** fallback (`sm_70+` system-scope `release/acquire`, **`113.1 tok/s`** on 2× V100 TP2).
- **2026-12-16** — Added configurable **`LUCY_DF_SNAP_MAX`** (`1..=2048`, default `512`) so warm prefix-cache hits restore up to the full `2,048`-token `DFlash2` drafter context (**+7.7% to +11.5%** `C=1` and **+19.9%** `C=8` throughput on `1K–2.4K` warm prompts, `0 MiB` extra GPU VRAM), and added three strict **1× real-time live demos** (`636.1 tok/s` structured JSON extraction, `280.5 tok/s` animated SVG+JS, `286.0 tok/s` Canvas physics).

- **2026-12-15** — Ported **lossless `T > 0` speculative rejection sampling** (`C=1` & `C=2..32` batched/mixed-temperature) and **GPU-packed contiguous KV snapshot gather/scatter** (`62.4 ms` warm 32K restore) to both **35B TP2** and **125B TP4**, alongside **2.09× faster 32K cold prefill** kernels (`GQA V4b/Split-K`, `FITQ V3`, `GDN WY V2`).
- **2026-12-15** — Landed register-pipelined `sm_70` W8A16 WMMA, zero-spill `FITQ 5.1bpw` MoE, read-only GDN verification, and 4-bucket `B=16` DFlash2 survival cutoff (**`625.1 tok/s` `C=1`**, **`2,737.0 tok/s` `C=64`** on 4× V100).
- **2026-12-14** — Added native Pascal `sm_60` `__hfma2` kernels for Tesla P100 (+50.9% throughput), per-request `thinking_token_budget` / `reasoning_effort` clamping across all backends & router, and 4-rank sharded batched DFlash2 for 125B.

## Quickstart

**Prerequisites**: Linux (`x86_64` / `aarch64`) or Windows 11 (`x86_64`), NVIDIA Driver `>= 535`, CUDA Toolkit `12.x` (`nvcc`, `cuBLAS`), Rust `1.75+` (`cargo`).

### 1. Clone & Build

```bash
git clone https://github.com/lucy-labs/lucy-engine.git
cd lucy-engine

# Auto-detect local GPU architecture & NVLink/PCIe topology (sm_60..sm_121):
./build.sh auto

# Or build portable multi-arch fatbins / explicit hardware profiles:
# ./build.sh fatbin        # Portable Volta..Hopper (sm_70..sm_90 + PTX, runtime NVLink/DDIO)
# ./build.sh pascal        # Portable Pascal (sm_60 P100 __hfma2 + sm_61 P40/1080Ti dp4a)
# ./build.sh v100-nvlink   # Tesla V100 SXM2 / NVLink (sm_70)
# ./build.sh v100-pcie     # Tesla V100 PCIe without NVLink (sm_70 + PCIe DDIO)
# ./build.sh p100          # Tesla P100 PCIe (sm_60 native __hfma2 + PCIe DDIO)
# ./build.sh sm120         # Blackwell RTX 50 series (sm_120)
# ./build.sh sm121         # Blackwell GB10 / DGX Spark (sm_121)
```

This compiles `cuda/build/libv100_sm70.so` and the standalone `rust/target/release/lucy-engine` binary (~3 MB) with `rpath` linked automatically.

### 2. Start the OpenAI-Compatible Server

Point `<model_dir>` to a standard Hugging Face AWQ safetensors directory (`config.json`, `tokenizer.json`, `model*.safetensors`) — `serve` automatically probes GPUs, VRAM, host RAM, and NVLink/PCIe pairs:

```bash
# Inspect the auto-selected TP, MoE GPU/Host-RAM split, KV budget, and interconnect:
./rust/target/release/lucy-engine serve ./models/qwen4-35b-a3b-awq --plan

# Launch with zero extra environment variables (auto TP1/TP2/TP4 + NVLink/PCIe DDIO):
CUDA_MODULE_LOADING=EAGER ./rust/target/release/lucy-engine \
  serve ./models/qwen4-35b-a3b-awq --bind 0.0.0.0:18090

# Lock a reproducible TOML deployment config (CLI > TOML > Env > Auto):
./rust/target/release/lucy-engine serve ./models/qwen4-35b-a3b-awq \
  --gpus 0,1 --profile pcie --emit-config lucy.toml
CUDA_MODULE_LOADING=EAGER ./rust/target/release/lucy-engine serve --config lucy.toml

# Audit LUCY_* environment variables for typos before deployment:
./rust/target/release/lucy-engine --check-env
```

> All legacy flags (`--serve-q35-tp2`, `--serve-q35-tp1`, `--serve-fn`, `--serve-router`) remain 100% supported. For maximum throughput, pass `--fitq-dir` / `--drafter` (or `LUCY_FITQ_GGUF_DIR` / `LUCY_DFLASH2_DIR`; see [Models & Built-in GPU Quantizer](#models--built-in-gpu-quantizer) and [Serving Profiles](#serving-profiles--smart-router)).

### 3. Verify with `curl`

```bash
# Health & KV pool status
curl -s http://127.0.0.1:18090/health

# Streaming chat completion (OpenAI-compatible SSE)
curl -N http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lucy-qwen4-35b-a3b-tp2",
    "messages": [{"role": "user", "content": "Write a fast Rust ring buffer."}],
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 256,
    "stream": true
  }'
```

## Why Lucy Engine?

| Capability | What It Gives You on V100 / P100 |
| --- | --- |
| **Zero-Python 3 MB Binary** | Starts cleanly without Python, Conda, or heavyweight containers. Native OpenAI HTTP/SSE server, built-in BPE tokenizer, `<think>` separation, tool calling, and JSON schema output. |
| **Lossless `T > 0` Speculation** | Keeps **`2.88×`** single-user speed (`386.7` avg / `587.3` peak) and **`93.9%–96.9%`** of greedy batch speed at `T=0.7, top_p=0.9` with mathematically exact target distribution preservation — even in mixed `T=0.0`/`T=0.7` batches. |
| **2× Faster Long-Context Prefill & 62 ms Warm Hit** | Cold 32K prefill cut from `14.45 s` to `6.90 s` (**2.09×**). Full-state RAM prefix cache (GQA KV + GDN recurrent + PLE) with GPU-packed contiguous gather/scatter restores 32K context in **`62.4 ms`**. |
| **Native Pascal `sm_60` `__hfma2`** | Tesla P100 lacks hardware `dp4a`. Lucy replaces emulated INT8 dot products with IEEE-754 half bit construction + native `__hfma2` and cuBLAS GEMM for **+50.9%** live throughput. |
| **Per-Request Thinking Budget** | Enforce `thinking_token_budget` or `reasoning_effort` (`off`..`xhigh`) per request without breaking speculative boundaries, with `<think>` tokens excluded from answer `max_tokens`. |
| **Multi-Island Smart Router** | Single `--serve-router` binary balances across 2-GPU / 4-GPU islands with prefix-affinity (HRW) routing, burst balancing, priority queuing, failover, and unlimited agentic read timeouts (`LUCY_ROUTER_READ_SECS=0`). |

<details>
<summary><b>Deep-Dive: Custom CUDA Kernels &amp; Engine Internals</b></summary>

- **Quantized MoE & Dense GEMM (`sm_70`)**: Zero-spill `FITQ 5.1bpw` Hadamard-Trellis MoE (decode `g8pf` `M=4..64`, fused dual FWHT128, software-pipelined zero-atomic `64x64` WMMA prefill), register-pipelined `sm_70` W8A16 WMMA (`BK64` `32x64`/`64x64`), `W4A8-g128` (`dp4a`), fused HyperConnection `down+silu+inj`, Router TopK-256, and Shared Expert kernels.
- **Attention & Linear Recurrence**: `512`-thread `93 KB` dynamic-smem `Paged-Q8` GQA WMMA (`V4b`) with runtime opt-in fallback, `GQA Split-K` (decode up to `M=128` and short-suffix prefill), chunkwise GDN `WY` (`dv=32` 4-warp WMMA), read-only GDN `C=1` speculative verification + 3-kernel commit, and vectorized `TopK-16`.
- **Pascal `sm_60` Native Path**: Bit-exact IEEE-754 half bit construction (`0x5000 = 32.0`, `-39.15625` bias) executing native `__hfma2` on P100 for FITQ 5.1bpw MoE and W8A16 projections, plus `M>=2` cuBLAS GEMM.
- **Speculative Decoding Pipeline**: Batched DFlash2 (`C=1..32`, `B=8/16`) on both 35B TP2 and 125B TP4, 4-bucket survival-cutoff verification (`LUCY_DF_SURV_THRESH`, `LUCY_DF_BUCKET`, `LUCY_DF_TRUNC_BLK`), 4-rank sharded W8A16 drafter (125B), real-time EMA `auto_k`, hybrid MTP, and zero-cost Suffix drafting.
- **Memory & Interconnect**: Dynamic on-demand `Paged-Q8` `KvPagePool` (`1.04M–2.60M` tokens), GPU-packed contiguous KV gather/scatter (`v100_sm70_paged_kv_gather_q8`/`scatter_q8`), turn-boundary snapshotting, optional NVMe persistence (`LUCY_PREFIX_DISK_DIR`), zero-VRAM `HostPleTable`, NVLink P2P `uint4x4` AllReduce, and PCIe Gen3 DDIO zero-copy AllReduce.

</details>

## Live Benchmarks

![Lucy Engine v1.5.2 Multi-Architecture Live Benchmarks](docs/lucy_v152_benchmarks.png)

All results below were measured end-to-end against live OpenAI HTTP/SSE endpoints (`0 NaN`, `0` corrupt outputs, `0` CUDA Xid), grouped by model with explicit **weight sizes** and **`tok/s`** units so every hardware configuration can be compared directly:

### Model 1 — `Qwen4-35B-A3B` (`35B MoE · 22 GB FITQ 5.1bpw` / `20 GB AWQ`)

| Hardware & Configuration | Memory / VRAM | No-Spec `C=1` | `DFlash2` `C=1` Avg (`tok/s`) | `C=1` Peak (`tok/s`) | Max Batched (`tok/s`) | Warm Prefix Cache / Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **4× V100 32GB** (`sm_70` `TP2×2` NVLink) | `20.4 GiB/GPU` (`40/40`) | `134.4 tok/s` | `323.6` (`T=0.7` **`386.7`**) `tok/s` | **`625.1 tok/s`** | **`2,737.0 tok/s`** (`C=64` sJSON) | `32K`: **`62.4 ms`** (`115×`) · `T=0.7` `2,031.8` |
| **2× V100 32GB** (`sm_70` `TP2` Stock AWQ + `B=16`) | `20 GB` AWQ (`40/40`) | — | **`331.3 tok/s`** (10-dom) | **`592.2 tok/s`** | — | EN `362.3` / KO `300.4 tok/s` |
| **2× V100 32GB** (`sm_70` `TP2` FITQ + `B=16`) | `20.4 GiB/GPU` (`40/40`) | `134.4 tok/s` | `323.6` (`T=0.7` **`386.7`**) `tok/s` | **`552.0 tok/s`** | — | `T=0.7` peak **`587.3`** · KO `+14.0%` |
| **1× V100 32GB** (`sm_70` `TP1` Full GPU + `B=16`) | `28.7 GiB` (`40/40`) | — | **`184.0 tok/s`** | — | — | MTP-3 `140–164` · Offload `11.9–20.4` |
| **4× P100 16GB** (`sm_60` `TP4` / `TP2×2` PCIe Gen3) | Native `__hfma2` | `76.9 tok/s` | `172.1` (`T=0.7` **`176.0`**) `tok/s` | **`303.9 tok/s`** | **`913.0 tok/s`** (`C=64`) | `T=0.7` batch **`846.0 tok/s`** (DDIO) |
| **2× P100 16GB** (`sm_60` `TP2` PCIe Gen3) | Native `__hfma2` | `82.2 tok/s` | `140.7` (`T=0.7` **`143.6`**) `tok/s` | **`252.7 tok/s`** | — | Native Pascal `sm_60` (`+50.9%`) |
| **1× GB10 128GB** (`sm_121a` `TP1` + `B=16`) | `~25 GiB` Unified (`40/40`) | `54.7 tok/s` | `123.7` (`T=0.7` **`138.9`**) `tok/s` | **`271.5 tok/s`** | **`717.4 tok/s`** (`C=16` sJSON) | `57K`: **`21.3 ms`** (`1,335×`) · `C=8` `633.1` · code `513.0` |
| **2× V100 32GB** (`sm_70` `TP2` PCIe DDIO, No NVLink) | `16.3 GiB/GPU` (`40/40`) | — | **`113.1 tok/s`** | — | — | Zero-copy pinned AllReduce |
| **1× RTX 4060 Ti 8GB** (`Win11` `sm_89` `TP1` Offload) | `6.7 GiB` + `20/256` LRU + DDR5 | `33.5 tok/s` | **`82.8–83.8`** (`T=0.7` `81.8`) `tok/s` | **`158.0 tok/s`** | **`83.9 tok/s`** (`C=2`) | `29K`: **`47.5 ms`** (`1,351×`) · 3-Way overlap |

### Model 2 — `Qwen3.8-Flash-Next 125B` (`125B MoE · 111 GB FITQ 5.1bpw`)

| Hardware & Configuration | Memory / VRAM | No-Spec `C=1` | `DFlash2` `C=1` Avg (`tok/s`) | `C=1` Peak (`tok/s`) | Max Batched (`tok/s`) | Warm Prefix Cache / Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **4× V100 32GB** (`sm_70` `TP4` 4-Rank Sharded) | `4× 32GB` HBM2 (`48/48`) | — | **`106.2–108.0 tok/s`** | **`155.3 tok/s`** | **`623.7 tok/s`** (`C=16` sJSON) | `C=32` `594.6 tok/s` · GPU-packed KV |
| **1× GB10 128GB** (`sm_121a` `TP1` Pure-GGUF) | `98 GiB` Unified (`48/48`) | `29.4 tok/s` | `62.4` (`T=0.7` **`66.0`**) `tok/s` | **`108.8 tok/s`** | **`227.6 tok/s`** (`C=8` code) | `29K`: **`13.9 ms`** (`2,495×`) · sJSON `218.0` |

### `v1.5.5` Live Report — Native Vision · `1× 16GB` · `4× V100` Batching · `128K` Context Matrix (**Tesla V100 & P100**)

![Lucy Engine v1.5.5 Live Benchmarks — Tesla V100 & P100](docs/lucy_v155_benchmarks.png)

> **V100 & P100 Release Transparency**: Every figure below was measured end-to-end over live HTTP/SSE on **Tesla V100 SXM2 32GB (`sm_70`, NVLink, 1012 MHz HBM2)** and **Tesla P100 PCIe 16GB (`sm_60`)** (`0 NaN`, `0` errors, `0` CUDA Xid). Self-contained prebuilt packages (`rpath=$ORIGIN`) for `v100-nvlink`, `v100-pcie`, and `p100` are published on [GitHub Releases `v1.5.5`](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.5).

#### 1) Available Context Window Matrix (`Default / Max`, Slot Capacity & Per-Slot KV Footprint)

| Model & Hardware Topology | Default Context | Max Context (Live / Capacity) | Concurrent Slots (`max_slots`) | Per-Slot KV (per GPU) | Notes (Auto Configuration) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse-Glimmer 30B · `4× V100 32GB` (`TP4`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / **`128K`: `27`** | `16K`: `145 MiB` / `128K`: `873 MiB` | Live `128K`: `29.1 GiB/GPU`, 50L Vision `Vram` |
| **Muse-Glimmer 30B · `2× V100 32GB` (`TP2`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / `128K`: `~18` | `16K`: `145 MiB` / `128K`: `873 MiB` | `39L` SWA (`2,176t`) + `13L` global FP16 |
| **Muse-Glimmer 30B · `1× V100 32GB` (`TP1`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `30+` / `128K`: `5` | `16K`: `291 MiB` / `128K`: `1.71 GiB` | `16GB` profile uses `HostEmb` + `Stream` Vision |
| **Muse-Glimmer 30B · `4× P100 16GB` (`TP4`/`TP2×2`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` (`TP2×2`: `92`) / `128K`: `~9` | `16K`: `145 MiB` / `128K`: `873 MiB` | Full `16K` 64–92 slot continuous batching |
| **Muse-Glimmer 30B · `2× P100 16GB` (`TP2`)** | `16K` (`16,384`) | **`64K` (`65,536`)** | **`16K`: `40`** / `64K`: `~11` | `16K`: `145 MiB` / `64K`: `457 MiB` | Live `15.0 GiB/GPU`, `Stream` Vision `0 MiB` |
| **Muse-Glimmer 30B · `1× P100 16GB` (`TP1`)** | **`16K` (`16,384`)** | **`16K` (`16,384`)** | **`1`** (single-card full VRAM) | `16K`: `291 MiB` | **Auto `HostEmb` + `Stream` Vision + `DFlash-2`** (`16.01 GiB`) |
| **Mistral 5 95B · `4× V100 32GB` (`TP4`)** | `16K` (`16,384`) | **`128K` (`131,072`)** | `16K`: `64` / **`128K`: `13`** | `16K`: `143 MiB` / `128K`: `1.07 GiB` | Live `128K`: `30.8 GiB/GPU`, auto `vision=stream` |
| **Mistral 5 95B · `4× P100 16GB` (`TP4`)** | `4K` / `8K` | **`64K` (`65,536`)** | `4K`: **`28`** / `8K`: **`15`** / `16K`: `7` / `64K`: `1` | `4K`: `41 MiB` / `16K`: `143 MiB` / `64K`: `553 MiB` | Requires `LUCY_NEMOCHONK_HOST_EMB=1` |

#### 2) Live `4× V100 32GB NVLink` `128K` Context Tiers: Cold Prefill vs Warm Prefix Cache

| Model (`4× V100`, `max_seq=131072`) | Prompt Length | Cold Prefill TTFT (Rate) | Warm Prefix Cache TTFT (Speedup) | Long-Ctx Decode | Slots & VRAM |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `5,826` tok (`5.8K`) | `5.35 s` (`1,088.2 tok/s`) | **`95.3 ms`** (**`56.2×`**) | **`103.10 tok/s`** | `27 slots` · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `45,675` tok (`45.7K`) | `69.03 s` (`661.7 tok/s`) | **`324.1 ms`** (**`213.0×`**) | **`46.44 tok/s`** | `27 slots` · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `91,222` tok (`91.2K`) | `202.74 s` (`450.0 tok/s`) | **`584.3 ms`** (**`347.0×`**) | **`28.29 tok/s`** | `27 slots` · `29.1 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `4,237` tok (`4.2K`) | `4.25 s` (`997.9 tok/s`) | **`104.7 ms`** (**`40.5×`**) | **`89.65 tok/s`** | `13 slots` · `30.8 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `33,763` tok (`33.8K`) | `66.01 s` (`511.5 tok/s`) | **`533.9 ms`** (**`123.6×`**) | **`52.58 tok/s`** | `13 slots` · `30.8 GiB/GPU` |

#### 3) Live `4× V100 32GB NVLink` Continuous Batching (`C=1..64/128`) & `4.32×` Lossless `T=0.7 (top_k=0)`

| Model & Setup (`4× V100 NVLink`) | `C=1` `T=0.0` | `C=1` Lossless `T=0.7 (top_k=0)` | `C=8` / `C=16` | `C=32` | Peak Throughput (Winner) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mistral 5 95B (`TP4`, `MTP-3`)** | `149.95` (struct `162.23`) | `122.22` (struct `176.97` · `k=40` `133.97`) | `468.96` / **`700.35`** | **`892.22`** (`T=0.7` **`806.52`**) | **`1,076.40 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP4`, `DFlash-2`)** | `104.79` (struct `142.59`) | **`112.54`** (**`4.32×`**, struct **`151.69`**) | `291.39` / **`439.68`** | **`532.45`** | **`576.92 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP2×2` / `TP1×4`)** | — | `v1.5.4` `26.05 → 112.54 tok/s` | — | — | `TP2×2 C=128`: `676.71` / **`TP1×4 C=128`: `732.91 tok/s`** |

#### 4) Native Vision (`50L / 30L`) & `1×/2× P100-16GB` / `1× V100` 16GB Profile

| Model · Hardware · Vision Mode | Extra VRAM | Vision Encode / VLM TTFT | Fidelity (`cosine`) | Decode (`T=0.0` / `T=0.7 k=0`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse 50L ViT · `V100` `Vram`** | `1,575.5 MiB` | **`380.9 ms`** | `0.999933` | `104.79` / `112.54 tok/s` (`4× V100`) | 50-layer ViT + `2×2` spatial merge |
| **Muse 50L ViT · `V100` `Stream`** | **`0 MiB`** | **`421.9 ms`** | `0.999933` | same | Layer-wise pinned H2D streaming (`+41 ms`) |
| **Mistral 5 30L Pixtral · `V100` `Vram`** | `3,184.5 MiB` | **`155.1 ms`** | `0.999971` | `149.95` / `122.22 tok/s` (`4× V100`) | 30-layer Pixtral ViT + `2D RoPE` |
| **Mistral 5 30L Pixtral · `V100` `Stream`** | **`0 MiB`** | **`507.4 ms`** | `0.999971` | same | Auto-selected at `128K` (`0 MiB` resident) |
| **Muse 30B · `1× P100 16GB` (`TP1` Auto)** | **`0 MiB`** (`Stream`) | **`1,212.8 ms`** (VLM TTFT) | `100%` exact | **`8.93`** / **`8.26 tok/s`** | `16,009 MiB` steady (`16,033 MiB` peak, `16K` 1 slot) |
| **Muse 30B · `2× P100 16GB` (`TP2`)** | **`0 MiB`** (`Stream`) | **`1,173.7 ms`** (VLM TTFT) | `100%` exact | **`14.40`** / **`15.62 tok/s`** | `15.0 GiB/GPU` (`16K` 40 slots) |
| **Muse 30B · `1× V100` (`16GB` Profile)** | **`0 MiB`** (`Stream`) | **`612.8 ms`** (VLM TTFT) | `100%` exact | **`37.58`** / **`33.23 tok/s`** | `LUCY_MUSE_HOST_EMB=1` + `Stream` Vision |

<details>
<summary><b>v1.5.5 Prebuilt Quickstart · Built-in Web UI · Anthropic (Claude Code) · Ollama · New Env Vars</b></summary>

```bash
# 1. Extract self-contained prebuilt package (v100-nvlink / v100-pcie / p100)
tar -xzf lucy-engine-v1.5.5-linux-x86_64-v100-nvlink.tar.gz
cd lucy-engine-v1.5.5-linux-x86_64-v100-nvlink

# 2. Single 1× P100 16GB Muse-Glimmer (auto HostEmb + Stream 50L Vision + DFlash-2)
./lucy-engine --serve-muse-glimmer ./models/Muse-Glimmer-1.5-30B-INT4 0 0.0.0.0:18097 16384 muse-glimmer-1.5-30b

# 3. 4× V100 128K Long Context + 50L Native Vision (27 slots)
./lucy-engine --serve-muse-glimmer ./models/Muse-Glimmer-1.5-30B-INT4 0,1,2,3 0.0.0.0:18097 131072 muse-glimmer-1.5-30b

# 4. 4× V100 Mistral 5 95B + 30L Pixtral Vision (16K 64 slots / 128K 13 slots)
./lucy-engine --serve-nemochonk-tp4 ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 16384 mistral-5-95b

# 5. Built-in Dark Web Chat UI (images, collapsible <think>, tok/s HUD): open http://<host>:18097/ui
# 6. Claude Code (Anthropic /v1/messages):
ANTHROPIC_BASE_URL=http://127.0.0.1:18097 ANTHROPIC_API_KEY=lucy claude
# 7. Ollama endpoints: /api/chat · /api/generate · /api/tags · /api/show · /api/version
```

| New `v1.5.5` Env Var | Default | Description |
| --- | --- | --- |
| `LUCY_MUSE_VISION_MODE` | `auto` | Muse 50L ViT placement (`auto` / `vram` / `stream` / `off`); falls back to `stream` (`0 MiB`) when tight |
| `LUCY_MUSE_VISION_MAX_TOKENS` | `1024` | Per-image vision token budget (clamped safely for extreme aspect ratios) |
| `LUCY_MUSE_HOST_EMB` | `auto` | Host-RAM FQ4 embedding offload (auto-enabled on `1× 16GB` cards) |
| `LUCY_NEMOCHONK_VISION_MODE` | `auto` | Mistral 5 30L Pixtral ViT placement (`auto` / `vram` / `stream` / `off`) |
| `LUCY_VISION_ALLOW_REMOTE_URL` | `0` | Opt-in for remote `http(s)://` image URLs (disabled by default; public-IP pinned SSRF guard when enabled) |

</details>

### Models 3 & 4 — `Mistral 5` & `Muse-Glimmer-1.5-30B` Continuous Batching, Lossless `T>0` & Optimal Parallel Conditions (**V100 & P100 · `v1.5.4`**)

![Lucy Engine v1.5.4 Continuous Batching & Kernel Optimization Report (V100 & P100)](docs/lucy_v154_parallel.png)

> **Measurement Transparency**: All multi-batch (`C=2..92`) and lossless `T=0.7` numbers below were measured end-to-end over OpenAI HTTP/SSE on **`4× Tesla P100-PCIE-16GB` (`sm_60`)** (`0/4` exact token match, `0` errors, `0` CUDA Xid). **Tesla V100 (`sm_70`)** `C=1` figures are live `v1.5.3` measurements; `v1.5.4` `sm_70` `M=17..64` WMMA, `MAX_BATCH=64`, `ArMode::P2pGpu`, coalesced `72 AR/step` MoE AllReduce, and lossless `T>0` paths are compiled, ABI-verified (384 symbols), and unit-tested (live 4× V100 `C=1..64/128` and `128K` context-tier sweeps are now published in the `v1.5.5` section above).

#### Live `4× Tesla P100-PCIE-16GB` (`sm_60`) `v1.5.4` Continuous Batching & Lossless `T=0.7`

| Model & Setup | `C=1` `T=0.0` (No-Spec / Spec) | `C=1` Lossless `T=0.7` | `C=4` (`0/4` exact) | `C=8` / `C=16` | Peak Parallel Throughput (Winner) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Mistral 5 (`95B` · `4K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (pk `105.82`) | — | `C=16`: **`244.25`** | **`325.93 tok/s`** (`C=28`, `11.66/req`) | `HOST_EMB=1`, `MTP-3=1`, `max_slots=28` |
| **Mistral 5 (`95B` · `8K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (`+13.7%`) | **`169.25 tok/s`** (`42.33/req`) | `C=8`: `161.41` / `C=12`: `209.78` | **`236.56 tok/s`** (`C=15`, `15.79/req`) | `HOST_EMB=1`, `72 AR/step`, `MAX_C=8` MoE |
| **Muse-Glimmer (`30B` · `16K` `TP2×2`)** | `19.80` / `13.66` (single island) | `12.89` (1-island `DF=1`) | — | `C=16`: **`87.32`** | **`112.04 tok/s`** (`C=64`, `1.77/req`) | **Same-socket `PHB` pairs (`DF=0`, 92 slots)** |
| **Muse-Glimmer (`30B` · `16K` `TP4`)** | **`31.20`** / `21.87` (pk `35.97`) | **`31.06`** (`DF=0`) / `20.94` (`DF=1`) | **`44.34 tok/s`** | `C=8`: **`73.46`** / `C=16`: **`87.16`** | **`109.54 tok/s`** (`C=64`, `1.72/req`) | `C=32`: `97.54`, `sm60 hfma2_tiled` (`M=5..24`) |

#### Optimal Parallel Throughput Conditions & Launch Profiles (V100 & P100)

| Target & Hardware | Winning Topology | Key Flags & Regime | Why It Wins |
| --- | --- | --- | --- |
| **Muse-Glimmer · `4× P100` Max Throughput** | **`TP2×2` (same-socket `PHB` pairs) + `--serve-router`** | `LUCY_MUSE_DFLASH=0`, `max_seq=16384`, `C=32..64` | Eliminates cross-socket QPI (`SYS`) AllReduce + unlocks `46×2=92` slots (`C=64`: **`112.04 tok/s`** vs `TP4` `109.54`) |
| **Muse-Glimmer · `4× P100` Single Instance** | **`TP4` (`16K`, `max_slots=64`)** | `LUCY_MUSE_DFLASH=0` (`C=1` `31.2 tok/s`), auto batch at `C>=2` | Zero-HBM-dequant `sm60` tiled kernel for `M=5..24` (`+130.6%`), cuBLAS for `M>=25` (`C=64`: **`109.54 tok/s`**) |
| **Mistral 5 · `4× P100` Max Throughput** | **`TP4` + `max_seq=4096` (`max_slots=28`)** | `LUCY_NEMOCHONK_HOST_EMB=1`, `LUCY_NEMOCHONK_MTP=1`, `C=24..28` | Host-RAM embeddings maximize KV/GDP slots + coalesced `72 AR/step` (`C=28`: **`325.93 tok/s`**) |
| **Mistral 5 · `4× P100` `8K` Long Context** | **`TP4` + `max_seq=8192` (`max_slots=15`)** | `LUCY_NEMOCHONK_HOST_EMB=1`, `LUCY_NEMOCHONK_MTP=1`, `C=12..15` | `M=5..24` `c4` / `M>=25` `c8` MXFP4 MoE (`C=15`: **`236.56 tok/s`**, `C=1 T=0.7`: `80.13`) |
| **Muse-Glimmer · `4× V100` NVLink** | **`TP4` (`C=1` latency) / `TP2×2` or `TP1×4` (max batch)** | `LUCY_MUSE_DFLASH=1` (`T=0.0` & lossless `T>0`), `LUCY_MUSE_GRAPH=1`, `16K` | `C=1` **`284.5 tok/s`** (`3.44×`); batched `sm_70 M=17..64` WMMA + `ArMode::P2pGpu` NVLink + `64` slots/island |
| **Mistral 5 · `4× V100` NVLink** | **`TP4` (`16K`, auto `max_slots` up to `64`)** | `LUCY_NEMOCHONK_MTP=1` (`T=0.0` & lossless `T>0`), `LUCY_NEMOCHONK_GRAPH=1` | `C=1` **`178.0 tok/s`**, `LL8B`/`P2pGpu` NVLink + coalesced `72 AR/step` + `MAX_C=8` MXFP4 MoE |

### Model 3 — `Mistral 5 (NemoChonk-Nano-95B-A7B)` (`95B MoE · MXFP4` · **V100 & P100**)

![Mistral 5 V100 & P100 Live Benchmarks](docs/lucy_mistral5_v100_p100_overview_ko.png)

| Hardware & Configuration | No-Spec `C=1` (`MTP=0`) | `MTP-3` `C=1` Avg (`tok/s`) | `C=1` Peak (`tok/s`) | `12.8K` Warm Prefix Cache | Verification |
| --- | ---: | ---: | ---: | ---: | --- |
| **4× V100 32GB** (`sm_70` `TP4` NVLink) | `123.5 tok/s` | **`178.0 tok/s`** (`+44.1%`) | **`257.1 tok/s`** | **`181.8 ms`** (`100.8×`, `exact`) | `10/10 0-mis · bad=0` |
| **4× P100 16GB** (`sm_60` `TP4` PCIe) | `43.4 tok/s` | **`69.1 tok/s`** (`+59.2%`) | **`114.6 tok/s`** | **`252.0 ms`** (`145.5×`, `exact`) | `10/10 0-mis · bad=0` |

<details>
<summary><b>Mistral 5 10-Domain Matrix (V100 & P100)</b></summary>

![Mistral 5 V100 & P100 10-Domain Matrix](docs/lucy_mistral5_v100_p100_10domain_matrix_ko.png)

</details>

### Model 4 — `Muse-Glimmer-1.5-30B` (`30B Dense · QAD INT4 + DFlash-2` · **V100 & P100**)

![Muse-Glimmer 1.5 V100 & P100 Live Benchmarks](docs/lucy_muse_glimmer_v100_p100_overview_ko.png)

| Hardware & Configuration | No-Spec (`DF=0`) | `DFlash-2` `C=1` Avg (`tok/s`) | `C=1` Peak (`tok/s`) | `T=0.7` / `12.7K` Warm Cache | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **4× V100 32GB** (`sm_70` `TP4` NVLink) | `82.8 tok/s` | **`284.5 tok/s`** (**`3.44×`**) | **`591.6 tok/s`** | `T=0.7` **`79.5`** · warm **`265.0 ms`** (`49.9×`) | `10/10 0-mis · graph_m16` |
| **2× V100 32GB** (`sm_70` `TP2` NVLink) | `63.4 tok/s` | **`194.1 tok/s`** (**`3.06×`**) | **`403.1 tok/s`** | EN `225.3` / KO `162.9` | `10/10 0-mis · graph_m16` |
| **1× V100 32GB** (`sm_70` `TP1` Single GPU) | `42.5 tok/s` | **`118.7 tok/s`** (**`2.79×`**) | **`246.7 tok/s`** | EN `138.2` / KO `99.2` | `10/10 0-mis · single 32GB` |
| **4× P100 16GB** (`sm_60` `TP4` PCIe) | **`31.0 tok/s`** | `28.2 tok/s` (DF=0 recommended) | `57.8 tok/s` (struct) | `T=0.7` **`31.2`** · warm **`201.9 ms`** (`296.6×`) | DF=0 default recommended on P100 |
| **2× P100 16GB** (`sm_60` `TP2` PCIe) | **`25.4 tok/s`** | `18.7 tok/s` (DF=0 recommended) | `38.6 tok/s` (struct) | 2× 16GB PCIe verified | DF=0 default recommended on P100 |

<details>
<summary><b>Muse-Glimmer-1.5-30B 10-Domain Matrix & Launch Commands (V100 & P100)</b></summary>

![Muse-Glimmer 1.5 V100 & P100 10-Domain Matrix](docs/lucy_muse_glimmer_v100_p100_10domain_matrix_ko.png)

```bash
# Mistral 5 (NemoChonk-Nano-95B-A7B) — 4× V100 NVLink (16K, MTP-3 + continuous batching)
./rust/target/release/lucy-engine --serve-nemochonk-tp4 \
  ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 16384 nemochonk-nano-95b

# Mistral 5 — 4× P100 PCIe max parallel throughput (4K -> max_slots=28, 325.9 tok/s; 8K -> max_slots=15, 236.6 tok/s)
LUCY_NEMOCHONK_HOST_EMB=1 LUCY_NEMOCHONK_MTP=1 \
  ./rust/target/release/lucy-engine --serve-nemochonk-tp4 \
  ./models/NemoChonk-Nano-95B-A7B-MXFP4 0,1,2,3 0.0.0.0:18095 4096 nemochonk-nano-95b

# Muse-Glimmer-1.5-30B-INT4 — V100 (1/2/4 GPUs) auto TP1/TP2/TP4 + DFlash-2 (T=0.0 & lossless T>0)
./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 0,1,2,3 0.0.0.0:18097 16384 muse-glimmer-1.5-30b

# Muse-Glimmer-1.5-30B-INT4 — 4× P100 PCIe max parallel throughput (same-socket PHB TP2×2 + Smart Router, 112.0 tok/s)
LUCY_MUSE_DFLASH=0 ./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 0,1 127.0.0.1:18097 16384 muse-glimmer-1.5-30b &
LUCY_MUSE_DFLASH=0 ./rust/target/release/lucy-engine --serve-muse-glimmer \
  ./models/Muse-Glimmer-1.5-30B-INT4 2,3 127.0.0.1:18098 16384 muse-glimmer-1.5-30b &
./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend muse-glimmer-1.5-30b=127.0.0.1:18097 \
  --backend muse-glimmer-1.5-30b=127.0.0.1:18098 --default-model muse-glimmer-1.5-30b
```

</details>

### Per-Domain Breakdown (`C=1`, `T=0.0` · Korean/English Prose, Code, JSON & Structured)

Measured with the standard 10-domain suite (`benchmarks/lucy_bench.py`) so natural prose and coding speed are transparent alongside structured-output peaks:

| Hardware & Model | Korean Prose (`ko_prose`) | Korean Code (`ko_code`) | Korean JSON (Free / Schema) | Korean Struct / EN Code | 10-Domain Avg (KO / EN) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **2× V100 32GB** · 35B FITQ + `B=16` | **`170.6 tok/s`** (EN `185.9`) | **`256.5 tok/s`** | `260.1` / `341.9 tok/s` | **`552.0`** / `290.1 tok/s` | **`323.6 tok/s`** (`316.2` / `330.9`) |
| **2× V100 32GB** · 35B Stock AWQ + `B=16` | **`157.6 tok/s`** (EN `178.5`) | **`210.2 tok/s`** | `206.0` / `335.8 tok/s` | **`592.2`** / `308.9 tok/s` | **`331.3 tok/s`** (`300.4` / `362.3`) |
| **4× P100 16GB** · 35B `TP4` PCIe | **`93.1 tok/s`** (`T=0.7` `94.9`) | **`127.9 tok/s`** | `137.6` / `175.7 tok/s` | **`298.2`** / `164.8 tok/s` | **`172.1 tok/s`** (`T=0.7` `176.0`) |
| **2× P100 16GB** · 35B `TP2` PCIe | **`88.2 tok/s`** (EN `79.1`) | **`116.6 tok/s`** | `127.3` / `136.4 tok/s` | **`249.4`** / `118.6 tok/s` | **`140.7 tok/s`** (`T=0.7` `143.6`) |
| **1× GB10 128GB** · 35B `TP1` + `B=16` | **`73.8 tok/s`** (`T=0.7` `64.4`) | **`94.6 tok/s`** | `96.9` / `120.5 tok/s` | **`271.5`** / `112.4 tok/s` | **`123.7 tok/s`** (`T=0.7` `138.9`) |
| **1× RTX 4060 Ti 8GB** · 35B Win11 (`6.7 GiB`) | **`55.2 tok/s`** (`T=0.7` `48.6`) | **`60.9 tok/s`** (`T=0.7` `63.4`) | `64.7` / `84.6 tok/s` | **`147.4`** (EN `158.0`) / `67.7` | **`83.8 tok/s`** (`82.6` / `85.1`) |
| **1× GB10 128GB** · **125B `TP1` Pure-GGUF** | **`22.9 tok/s`** (EN `35.7`) | **`54.5 tok/s`** | `43.5` / `79.6 tok/s` | **`103.5`** (EN `108.8`) / `56.0` | **`62.4 tok/s`** (`T=0.7` `66.0`) |

<details>
<summary><b>4-GPU V100/P100 Detailed 3-Way Chart (Legacy Reference)</b></summary>

![Lucy Engine v1.5 Live 4-GPU Benchmark Report](docs/lucy_v15_3way_report.png)

</details>

### Long-Context Prefill & Lossless `T=0.7` Sampling

Measured on **V100 · Qwen4-35B-A3B (`FITQ 5.1bpw`)**:

| Workload | Hardware Scope | Live Measurement | Notes |
| --- | --- | ---: | --- |
| **Cold Prefill `4K` / `16K` / `32K`** | `2× V100` (`TP2`) | **`4,698` / `5,296` / `4,698` tok/s** | 4,064t in `0.865s` · 16,650t in `3.144s` · 32,418t in `6.900s` (**2.09×** vs `14.45s`) |
| **Warm `32K` Prefix Cache Hit** | `2× V100` (`TP2`) | **`62.4 ms` TTFT** | GPU-packed contiguous KV gather/scatter (**115×** vs cold, bit-exact) |
| **Multi-Turn `32K` Partial Hit** | `2× V100` (`TP2`) | **`846 ms` TTFT** | Turn-2 suffix append on cached 32K prefix |
| **Lossless `T=0.7` (`top_p=0.9`) `C=1`** | `2× V100` (`TP2`) | **`386.7` avg / `587.3` peak tok/s** | 8-prompt suite (**2.88×** vs `134.4 tok/s` non-speculative; `3/3` seed diversity) |
| **Lossless `T=0.7` Batched `C=32` / `C=64`** | `4× V100` (`TP2x2`) | **`1,671.6` (Prose) / `2,031.8` (sJSON) tok/s** | `93.9%–96.9%` of paired `T=0.0` (`1,780.4` / `2,097.2`); mixed `T=0.0`/`0.7` `C=32`: **`1,600.7 tok/s`** |

### Single-GPU (`TP1`), Hybrid Host-RAM Offload & PCIe DDIO

Measured live across **Tesla V100 32GB (`sm_70`)**, **Windows 11 RTX 4060 Ti 8GB (`sm_89` + 16T AVX2-VNNI DDR5 offload)**, and **Blackwell GB10 128GB (`sm_121a`)** (`0` bad outputs, `0` CUDA Xid; active config exposed via `/health` `"config"`):

| Hardware & Mode | Model (Weights) | MoE Split (GPU / RAM) | VRAM | `C=1` Gen Speed (`tok/s`) | Notes |
| --- | --- | --- | ---: | ---: | --- |
| **`2× V100`** (`serve` Auto NVLink + `DFlash2 B=16`) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `20.4 GiB/GPU` | **`206.6 tok/s`** | `TTFT 66.7 ms`, auto `KV=7.5 GiB` |
| **`1× V100`** (`TP1` FITQ + `DFlash2 B=16`) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `28.7 GiB` | **`184.0 tok/s`** | `TTFT 80.3 ms`, auto `KV=4.6 GiB` |
| **`1× V100`** (`TP1` FITQ + MTP-3) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `29.2 GiB` | **`140.0–164.4 tok/s`** | `512`-tok warm hit `TTFT 37.6 ms` (`KV=5.6 GiB`) |
| **`2× V100`** (`serve --config` `--profile pcie` DDIO) | Qwen4-35B-A3B (`35B · 22 GB`) | `40/40` GPU · `0` RAM | `16.3 GiB/GPU` | **`113.1 tok/s`** | Runtime zero-copy pinned AllReduce (`KV=4.0 GiB`) |
| **`1× V100`** (`TP1` Pure AWQ `W4A8-g128` Offload) | Qwen4-35B-A3B (`35B · 20 GB`) | `16/40` GPU · `24` RAM | `12.3 GiB` | **`20.4 tok/s`** | Fits on `16 GB` GPU (`KV=2.0 GiB`) |
| **`1× V100`** (`TP1` FITQ Hybrid Offload) | Qwen4-35B-A3B (`35B · 22 GB`) | `16/40` GPU · `24` RAM | `14.1 GiB` | **`15.5–17.2 tok/s`** | Fits on `16 GB` GPU (`KV=2.0 GiB`) |
| **`1× V100`** (`TP1` Full Host-RAM MoE Offload) | Qwen4-35B-A3B (`35B · 22 GB`) | `0/40` GPU · `40` RAM | `5.2 GiB` | **`11.9 tok/s`** | Fits on `8 GB` GPU (`KV=1.0 GiB`, PCIe direct streaming) |
| **`1× RTX 4060 Ti 8GB`** (`Win11` `sm_89` No-Spec) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `0/40` GPU · `20/256` LRU | `6.1 GiB` | **`33.5 tok/s`** (pk `38.0 tok/s`) | 16T AVX2-VNNI cold MoE, `ALL_PASS` (`bad=0`) |
| **`1× RTX 4060 Ti 8GB`** (`Win11` `sm_89` Pure `DFlash2` + 3-Way) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `0/40` GPU · `20/256` LRU | `6.7 GiB` | **`82.8–83.8 tok/s`** (pk **`158.0 tok/s`**) | `T=0.7` **`81.0–81.8 tok/s`** · `C=2` **`83.9 tok/s`** · `29K` warm **`47.5 ms`** (`1,351×`) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` `DFlash2 B=16`) | **Qwen4-35B-A3B** (`35B · 22 GB`) | `40/40` Unified | `~25 GiB` | **`123.7–138.9 tok/s`** (pk **`271.5 tok/s`**) | `C=16` **`717.4 tok/s`** (sJSON) / `513.0` (code) · `57K` warm **`21.3 ms`** (`1,335×`) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` Pure-GGUF No-Spec) | **Qwen3.8-Flash-Next 125B** (`125B · 111 GB`) | `48/48` Unified | `97 GiB` | **`29.4 tok/s`** (pk `31.1 tok/s`) | `en 29.2 / ko 29.7 tok/s` · `ALL_PASS` (`bad=0`, `85s` cold load) |
| **`1× GB10 128GB`** (`sm_121a` `TP1` Pure-GGUF `DFlash2`) | **Qwen3.8-Flash-Next 125B** (`125B · 111 GB`) | `48/48` Unified | `98 GiB` | **`62.4–66.0 tok/s`** (pk **`108.8 tok/s`**) | `C=8` **`227.6 tok/s`** (code) / **`218.0 tok/s`** (sJSON) · `29K` warm **`13.9 ms`** (`2,495×`) |

> **Test Conditions & Transparency**: V100 measurements were taken on **Tesla V100 SXM2 32GB** at **300W power limit** with **1012 MHz HBM2 OC** (vs 877 MHz default HBM2); P100 measurements were taken on **Tesla P100 PCIe 16GB** at **1328 MHz**; Ada `sm_89` offload measurements were taken on **Windows 11 x86_64 + RTX 4060 Ti 8GB + dual-channel DDR5 (16T AVX2-VNNI)** running the full **35B-parameter `Qwen4-35B-A3B` (`22 GB` weights)** inside `6.7 GiB` VRAM; GB10 measurements were taken on **NVIDIA GB10 128GB unified memory (`sm_121a`)**. All serving numbers measure full client wall-clock throughput over OpenAI HTTP/SSE.

## Models & Built-in GPU Quantizer

Lucy Engine supports three weight paths so you can start immediately on standard weights or build maximum-throughput quantized experts on your own GPUs:

| Weight Format | How to Use | Notes |
| --- | --- | --- |
| **AWQ Safetensors (`W4A16` / `W4A8-g128`)** | Pass `<model_dir>` directly to `--serve-q35-tp2` / `--serve-fn` | Works out of the box with zero extra environment variables. On P100 AWQ-only setups, set `LUCY_SM60_NO_FAST_MOE=1`. |
| **Lucy-VQ (`.lvq`, `LQ5` 5.125 bpw / `L2D4` 4.125 bpw)** | Quantize FP8 MoE safetensors with `cuda/tools/lucy_quant.py` and load via `LUCY_VQ_FILE=./model.lvq` | Self-contained GPU quantizer included in this repository (see below). |
| **FITQ 5.1bpw GGUF + Optional DFlash2 Drafter** | Set `LUCY_FITQ_GGUF_DIR=...` and optionally `LUCY_DFLASH2_DIR=...` | Highest-throughput path used for the live benchmarks above (`B=8/16` batched speculation). |

### Pre-Distilled `B=16` DFlash2 Drafter (`Qwen4-35B-A3B`, Apache-2.0)

Download `lucy-qwen4-35b-a3b-dflash2-b16.tar.gz` (`606 MB`, expands to `755 MB`, includes clean-room `64K` / `128K` vocab shortlists) from [GitHub Releases (`v1.5.1`)](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.1) and pass `--drafter ./lucy-qwen4-35b-a3b-dflash2-b16` (or `LUCY_DFLASH2_DIR=...`). Works with both `FITQ 5.1bpw` and stock AWQ checkpoints (`2× V100 TP2`, 10 domains `T=0.0`, `0` bad outputs / `0` mismatches):

| Drafter + Target (`2× V100 TP2`) | Offline `E[τ]` | 10-Domain Avg | KO 5-Domain | EN 5-Domain | Peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official `RadixArk B=8` + FITQ 5.1bpw | `3.40` | `297.7 tok/s` | `277.4 tok/s` | `318.0 tok/s` | `510.1 tok/s` |
| **Clean `B=16` + FITQ 5.1bpw** | **`4.63` (+36.2%)** | **`323.6` (+8.7%)** | **`316.2` (+14.0%)** | `330.9` (+4.1%) | **`552.0 tok/s`** |
| **Clean `B=16` + Stock AWQ** | **`4.17` (+22.6%)** | **`331.3` (+11.3%)** | **`300.4` (+8.3%)** | **`362.3` (+13.9%)** | **`592.2 tok/s`** |

### Quantize Your Own FP8 MoE Model to Lucy-VQ (`.lvq`)

```bash
# 1. Build the GPU quantizer shared library
nvcc -O3 -arch=sm_70 -Xcompiler -fPIC -shared \
  cuda/tools/lucy_quant.cu -o cuda/tools/liblucy_quant.so

# 2. Quantize FP8 MoE safetensors (LQ5 = 5.125 bpw, L2D4 = 4.125 bpw)
python3 cuda/tools/lucy_quant.py \
  --model-dir ./models/qwen4-35b-fp8 \
  --out ./models/qwen4-35b-lq5.lvq \
  --profile lq5 --device 0
```

## Architecture

![Lucy Engine v1.5 Architecture Overview](docs/lucy_v15_overview.png)

## Serving Profiles & Smart Router

Run `./rust/target/release/lucy-engine --help` to inspect all CLI modes and environment variables.

| Hardware Setup | Build Profile | Model | Parallelism | Key Environment Variables |
| --- | --- | --- | --- | --- |
| **V100 SXM2 4×/8×32GB** | `v100-nvlink` | Qwen3.8-Flash-Next 125B | `TP4` / `TP4x2` | `--serve-fn`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=7` |
| **V100 SXM2 4×/8×32GB** | `v100-nvlink` | Qwen4-35B-A3B | `TP2x2` / `TP2x4` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_SERVE_MTP_K=15`, `LUCY_DF_SURV_THRESH=0.20`, `LUCY_DF_BUCKET=1`, `LUCY_DF_TRUNC_BLK=1`, `LUCY_DF_SNAP_MAX=2048` |
| **V100 PCIe 2×/4×32GB** | `v100-pcie` | Qwen4-35B-A3B | `TP2` / `TP2x2` | `--serve-q35-tp2`, `LUCY_FITQ_GGUF_DIR`, `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1` |
| **P100 PCIe 2×/4×16GB** | `p100` / `pascal` | Qwen4-35B-A3B | `TP2` / `TP2x2` | `serve --profile pcie` (or `--serve-q35-tp2`), `LUCY_FITQ_GGUF_DIR`, `LUCY_KV_POOL_GB=1.3`, `LUCY_BATCH_DFLASH2=0`, `LUCY_BATCH_MTP=0` |
| **Blackwell GB10 128GB** | `sm121` | Qwen3.8-Flash-Next 125B / Qwen4-35B-A3B | `TP1` Pure-GGUF | `--serve-fn-tp1` (or `serve --gpus 0`), `LUCY_DFLASH2_DIR`, `LUCY_BATCH_DFLASH2=1`, `LUCY_KV_POOL_GB=4.0` |
| **Single GPU 1×8–32GB (Linux / Win11)** | `auto` / `fatbin` / `sm89` / `pascal` | Qwen4-35B-A3B | `TP1` + LRU/CPU Offload | `serve --gpus 0` (or `--serve-q35-tp1`), `LUCY_GPU_MOE_LAYERS=auto\|0..40`, `LUCY_MOE_LRU_SLOTS=20`, `LUCY_CPU_MOE_THREADS=16` |

> Place each 2-GPU TP2 pair on the same CPU socket / PCIe root for lowest DDIO AllReduce latency. For PCIe-only 4-GPU 125B hosts (`--serve-fn`), `serve --profile pcie` or `LUCY_FORCE_DDIO=1` enables the runtime 4-rank zero-copy DDIO fallback automatically.

<details>
<summary><b>Full Production Launch Commands (V100 125B, V100 35B, P100 35B, Smart Router)</b></summary>

#### V100 125B TP4 Serving (`FITQ 5.1bpw` + 4-Rank Sharded Batched DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/fn-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=5.0 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn ./models/qwen38-flash-next-awq 0 0.0.0.0:18089 64 131072 lucy-qwen4-flash-next
```

#### Blackwell GB10 128GB Single-GPU 125B TP1 Serving (Pure-GGUF `FITQ 5.1bpw` + Batched DFlash2)
```bash
CUDA_MODULE_LOADING=EAGER \
LUCY_DFLASH2_DIR=./models/fn-dflash2-drafter \
LUCY_BATCH_DFLASH2=1 LUCY_HYBRID_DFLASH2=1 LUCY_SUFFIX_DRAFT=1 \
LUCY_KV_POOL_GB=4.0 LUCY_RAM_PREFIX_GB=4 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-fn-tp1 ./models/fn-fitq-5.1bpw 0 0.0.0.0:18089 8 65536 lucy-qwen4-flash-next-tp1
```

#### V100 35B TP2 Serving (`FITQ 5.1bpw` + Batched `B=16` DFlash2)
```bash
# Island A (GPUs 0,1)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-b16 \
LUCY_BATCH_DFLASH2=1 LUCY_KV_POOL_GB=5.0 \
LUCY_SERVE_MTP_K=15 LUCY_SUFFIX_MAX_K=15 \
LUCY_DF_CONF_THRESH=0.0 LUCY_DF_SURV_THRESH=0.20 LUCY_DF_BUCKET=1 LUCY_DF_TRUNC_BLK=1 LUCY_DF_SNAP_MAX=2048 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18090 32 131072 lucy-qwen4-35b-a3b-tp2
```

#### P100 35B TP2 Serving (`FITQ 5.1bpw` + Native `sm_60` `__hfma2`)
```bash
# Island A (GPUs 0,1 — add GPUs 2,3 on :18092 for 4-GPU TP2x2)
CUDA_MODULE_LOADING=EAGER \
LUCY_FITQ_GGUF_DIR=./models/qwen4-35b-fitq-5.1bpw \
LUCY_DFLASH2_DIR=./models/qwen4-35b-dflash2-drafter \
LUCY_BATCH_MTP=0 LUCY_BATCH_DFLASH2=0 LUCY_KV_POOL_GB=1.3 LUCY_SERVE_MTP_K=7 \
  ./rust/target/release/lucy-engine --serve-q35-tp2 ./models/qwen4-35b-a3b-awq 0,1 0.0.0.0:18091 32 32768 lucy-qwen4-35b-a3b-tp2
```

#### Multi-Island Smart Router (`--serve-router`)
```bash
LUCY_ROUTER_READ_SECS=0 ./rust/target/release/lucy-engine --serve-router 0.0.0.0:18088 \
  --backend lucy-qwen4-flash-next=127.0.0.1:18089 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18090 \
  --backend lucy-qwen4-35b-a3b-tp2=127.0.0.1:18091 \
  --alias auto=lucy-qwen4-35b-a3b-tp2 --alias fast=lucy-qwen4-35b-a3b-tp2 --alias smart=lucy-qwen4-flash-next \
  --default-model lucy-qwen4-35b-a3b-tp2
```

</details>

## Thinking Budget & Reasoning Effort Control

All serving backends (`serve`, `--serve-fn`, `--serve-fn-tp1`, `--serve-q35`, `--serve-q35-tp1`, `--serve-q35-tp2`) and `--serve-router` enforce per-request thinking limits with speculative-safe `</think>` clamping:

- **JSON fields**: `thinking_token_budget` (`>= 0` or `-1` unlimited), `reasoning_effort` (`off`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `enable_thinking`, `thinking: { type, budget_tokens }`, `reasoning: { effort }`, `output_config: { effort }`, and `chat_template_kwargs`.
- **HTTP headers**: `X-Lucy-Thinking-Budget` and `X-Lucy-Reasoning-Effort` (responses emit `X-Lucy-Think-Budget`, `X-Lucy-Reasoning-Effort`, `X-Lucy-Think-Tokens`, `X-Lucy-Think-Forced`, plus `usage.completion_tokens_details.reasoning_tokens`).
- **Default effort budgets**: `minimal=128`, `low=512`, `medium=2048`, `high=8192`, `xhigh=unlimited` (overridable via `LUCY_EFFORT_*_BUDGET`).
- **Answer-scoped `max_tokens`**: By default (`LUCY_THINK_EXCLUDED_FROM_MAX_TOKENS=1`), `<think>...</think>` reasoning tokens do not consume `max_tokens` (bounded by `LUCY_MAX_THINK_SAFETY=16384`; default `max_tokens=4096` via `LUCY_DEFAULT_MAX_TOKENS`).

## License

[MIT](LICENSE)
