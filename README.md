<p align="center">
  <img src="docs/lucy_banner.png" alt="Lucy Engine — Pure-Rust + Custom CUDA LLM & VLM Engine for Tesla V100 & P100" width="100%">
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
  <a href="#quick-start">Quick Start</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#live-benchmarks-tesla-v100--p100">Benchmarks</a> ·
  <a href="docs/precision.md">Precision</a> ·
  <a href="docs/community.md">Community Runs</a> ·
  <a href="docs/changelog.md">Changelog</a> ·
  <a href="README_KO.md"><b>한국어</b></a>
</p>

---

**Lucy Engine** is a **zero-Python, single-binary (~5 MB) pure-Rust + custom CUDA** LLM & VLM inference engine built from scratch for legacy datacenter GPUs (**NVIDIA Tesla V100 `sm_70`** and **Tesla P100 `sm_60`**), with portable multi-arch builds (`sm_70..sm_90` fatbin, `sm_60+sm_61` Pascal, `sm_120`/`sm_121`).

While newer Blackwell-only engines drop older cards, Lucy Engine brings frontier models (**Mistral 5 95B**, **Muse-Glimmer-1.5-30B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next 125B**), **native CUDA vision towers (50L / 30L)**, **lossless `T > 0` speculative decoding**, **multi-GPU NVLink & PCIe DDIO continuous batching**, and a built-in **Web Chat UI + OpenAI / Anthropic / Ollama API** directly to standard Hugging Face checkpoints — with zero Python runtime or container bloat.

<p align="center">
  <img src="docs/lucy_v155_benchmarks.png" alt="Lucy Engine v1.5.5 Live Benchmarks — Tesla V100 & P100" width="100%">
</p>

## Quick Start

**Requirements**: Linux (`x86_64` / `aarch64`) or Windows 11 (`x86_64`), NVIDIA Driver `>= 535`, CUDA `12.x` (`cuBLAS`). Prebuilt Linux archives are `rpath=$ORIGIN` self-contained (no `LD_LIBRARY_PATH` or Python needed).

### 1. Download a Prebuilt Release or Build from Source

```bash
# Option A — Self-contained prebuilt archive (v100-nvlink / v100-pcie / p100):
tar -xzf lucy-engine-v1.5.5-linux-x86_64-v100-nvlink.tar.gz
cd lucy-engine-v1.5.5-linux-x86_64-v100-nvlink

# Option B — Build from source (auto-detects local GPU arch & NVLink/PCIe):
git clone https://github.com/lucy-labs/lucy-engine.git && cd lucy-engine
./build.sh auto   # or: v100-nvlink | v100-pcie | p100 | fatbin | pascal
```

### 2. Check Your Hardware (`doctor`)

`lucy-engine doctor` inspects your NVIDIA driver, GPU compute capability, NVLink/PCIe topology, VRAM/RAM, kernel library, and prints ready-to-run commands for your machine:

```bash
./lucy-engine doctor
```

### 3. Serve Any Supported Model with One Command

Point `serve` at a standard Hugging Face checkpoint directory — Lucy auto-detects the model family, GPU topology, vision tier (`Vram` vs `0 MiB` `Stream`), host embedding offload (`1× 16GB`), and prefix cache:

```bash
# Inspect the resolved plan without touching GPUs:
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --plan

# Launch (Mistral 5 95B / Muse-Glimmer 30B / Qwen4-35B / Qwen3.8-125B auto-detected):
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 16384

# Single 1x P100 16GB card — Muse-Glimmer 30B + 50L Vision (100% auto full VRAM):
./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0 --port 18097 --max-context 16384
```

### 4. Use Immediately (Web UI · OpenAI · Claude Code · Ollama)

- **Built-in Dark Web Chat UI** (image drag-and-drop, collapsible `<think>`, live `tok/s` HUD): open **`http://127.0.0.1:18095/ui`**
- **OpenAI API**: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`
- **Anthropic API (Claude Code)**: `ANTHROPIC_BASE_URL=http://127.0.0.1:18095 ANTHROPIC_API_KEY=lucy claude`
- **Ollama API**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`

## Supported Models

| Model | Format | Min Hardware (V100 / P100) | Available Context (Default / Max) | Vision | Speculation | Guide & Precision |
| --- | --- | --- | --- | --- | --- | --- |
| **Mistral 5 (`95B-A7B`)** | Official `MXFP4` safetensors | `4× V100` or `4× P100` (`TP4`) | V100: `16K` (`64` slots) / **`128K` (`13` slots)**<br>P100: `4K` (`28`) / `8K` (`15`) / `64K` (`1`) | **30L Pixtral** (`155 ms` / `0 MiB` Stream) | Built-in `MTP-3` (lossless `T>0`) | [Model](docs/models/mistral5.md) · [Precision](docs/precision.md) |
| **Muse-Glimmer-1.5 (`30B`)** | Official `QAD INT4` (`FQ4`) | **`1× P100 16GB`** / `1–4× V100` | `4× V100`: `16K` (`64`) / **`128K` (`27` slots)**<br>`2× P100`: `16K` (`40`) · `1× P100`: `16K` (`1`) | **50L ViT** (`381 ms` / `0 MiB` Stream) | Official `DFlash-2` (`4.32×` `T=0.7`) | [Model](docs/models/muse-glimmer.md) · [Precision](docs/precision.md) |
| **Qwen4-35B-A3B** | `AWQ` / `FITQ 5.1bpw` / `LVQ` | `1× 8GB+` (LRU/CPU) · `2–4×` V100/P100 | `32K–128K` (`Paged-Q8` dynamic pool) | Text | `DFlash2 B=16` (`Apache-2.0`) + `MTP` | [Model](docs/models/qwen4-35b.md) · [Precision](docs/precision.md) |
| **Qwen3.8-Flash-Next (`125B`)** | `AWQ` / `FITQ 5.1bpw` | `4× V100 32GB` (`TP4`) | `128K–262K` (`Paged-Q8` dynamic pool) | Text | 4-rank sharded `DFlash2` + `MTP` | [Model](docs/models/qwen38-flash-next.md) · [Precision](docs/precision.md) |

> All checkpoints load directly from official Hugging Face directories — no proprietary pack conversion is required.

## Live Benchmarks (Tesla V100 & P100)

All numbers below are end-to-end live HTTP/SSE measurements (`0 NaN`, `0` errors, `0` CUDA Xid) on **Tesla V100 SXM2 32GB (`sm_70`, NVLink)** and **Tesla P100 PCIe 16GB (`sm_60`)**. Full 10-domain matrices, 1× real-time live demos, and `128K` context tier tables are in [docs/benchmarks.md](docs/benchmarks.md).

| Model & Hardware | `C=1` `T=0.0` | `C=1` Lossless `T=0.7` | Max Batched Throughput | Warm Prefix Cache | Vision / Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Mistral 5 95B · `4× V100` (`TP4`)** | **`149.95`** (10-dom `178.0`) | **`122.22`** (`k=40`: `133.97`) | **`1,076.40 tok/s`** (`C=64`) | `33.8K`: **`533.9 ms`** (`123.6×`) | 30L Pixtral **`155.1 ms`** (`cos 0.99997`) |
| **Mistral 5 95B · `4× P100` (`TP4`)** | **`83.36 tok/s`** (`+20.6%`) | **`80.13 tok/s`** (pk `105.8`) | **`325.93 tok/s`** (`4K C=28`) | `12.8K`: **`252.0 ms`** (`145.5×`) | `8K C=15`: `236.6` · auto `HOST_EMB=1` |
| **Muse-Glimmer 30B · `4× V100`** | **`104.79`** (10-dom **`284.5`**) | **`112.54 tok/s`** (**`4.32×`**) | **`732.91 tok/s`** (`TP1×4 C=128`) | `91.2K`: **`584.3 ms`** (`347.0×`) | 50L ViT **`380.9 ms`** (`cos 0.99993`) · `128K` `27` slots |
| **Muse-Glimmer 30B · `2× P100` (`TP2`)** | **`14.40`** (`DF=0`: `25.4`) | **`15.62 tok/s`** (`DF=1`) | **`112.04 tok/s`** (`TP2×2 C=64`) | `12.7K`: **`201.9 ms`** (`296.6×`) | `40` slots · 50L Stream TTFT `1,173.7 ms` |
| **Muse-Glimmer 30B · `1× P100 16GB`** | **`8.93 tok/s`** | **`8.26 tok/s`** | `1` slot (`16.01 GiB` full VRAM) | `16K` context | **Single 16GB card** · 50L Stream **`1,212.8 ms`** |
| **Qwen4-35B-A3B · `4× V100` (`TP2×2`)** | **`323.6`** (pk **`625.1`**) | **`386.7`** (pk **`587.3`**) | **`2,737.0 tok/s`** (`C=64` sJSON) | `32K`: **`62.4 ms`** (`115×`) | [1× Real-Time Live Demos](docs/benchmarks.md#1-real-time-live-demos) |
| **Qwen4-35B-A3B · `4× P100` (`TP4`/`TP2×2`)** | **`172.1`** (pk **`303.9`**) | **`176.0 tok/s`** | **`913.0 tok/s`** (`C=64`) | `T=0.7` batch **`846.0 tok/s`** | Native Pascal `sm_60` `__hfma2` |
| **Qwen3.8-Flash-Next 125B · `4× V100`** | **`108.0`** (pk **`155.3`**) | Lossless `T>0` batched | **`623.7 tok/s`** (`C=16` sJSON) | GPU-packed `Paged-Q8` KV | 4-rank sharded `DFlash2` |

## Compare Your GPU & Community Runs

Have a **V100 PCIe**, **P100**, **P40**, **T4**, **RTX 3090/4090**, or **A100**? Run the zero-dependency benchmark suite (`benchmarks/lucy_bench.py`) and submit a PR to [docs/community.md](docs/community.md) so users can compare real hardware side-by-side:

```bash
./lucy-engine doctor
python3 benchmarks/lucy_bench.py --base-url http://127.0.0.1:18095 --model mistral-5-95b --tracks c1
```

## Documentation

- **Models**: [Mistral 5 95B](docs/models/mistral5.md) · [Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md) · [Qwen4-35B-A3B](docs/models/qwen4-35b.md) · [Qwen3.8-Flash-Next 125B](docs/models/qwen38-flash-next.md)
- **Verification & Benchmarks**: [Full Benchmarks & 1× Live Demos](docs/benchmarks.md) · [Precision & Fidelity Report](docs/precision.md) · [Benchmark Spec](docs/BENCHMARK_SPEC.md) · [Community Hardware Runs](docs/community.md)
- **Operations & Contributing**: [Dockerfile](Dockerfile) · [Changelog](docs/changelog.md) · [Contributing](CONTRIBUTING.md) · [한국어 README](README_KO.md)

## License

[MIT](LICENSE)
