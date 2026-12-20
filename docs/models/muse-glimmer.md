# Muse-Glimmer-1.5-30B

Pure-Rust + custom CUDA backend for **Muse-Glimmer-1.5-30B (`QAD INT4` / `fractional_q4`)** with automatic **`TP1 / TP2 / TP4`** sharding, native **50-layer ViT (`2×2` spatial merge)**, official **DFlash-2 (`B=16`)** speculative decoding, **`4.32×` lossless `T=0.7 (top_k=0)` GPU FP64 `sum_exp`**, and zero-flag **`1× 16GB` (`1× P100 16GB` / `1× V100 16GB`) full-VRAM serving**.

## Checkpoint Download

Loads the official `fractional_q4` INT4 safetensors checkpoint and optional sibling `*-assistant` (`DFlash-2`) directory directly:

```bash
# Place target checkpoint in ./models/Muse-Glimmer-1.5-30B-INT4
# and optional drafter in ./models/Muse-Glimmer-1.5-30B-INT4-assistant
```

## Quick Run

```bash
# Single 1x P100 16GB card — full VRAM (16.01 GiB) + 50L Stream Vision + DFlash-2 auto:
./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0 --port 18097 --max-context 16384

# 2x P100 16GB TP2 (40 slots, 15.0 GiB/GPU, 50L Stream Vision):
./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0,1 --port 18097 --max-context 16384

# 4x V100 32GB NVLink 128K Long Context (27 slots, 50L Vram Vision, 4.32x lossless T=0.7):
./lucy-engine serve ./models/Muse-Glimmer-1.5-30B-INT4 --gpus 0,1,2,3 --port 18097 --max-context 131072
```

## Available Context & Slot Matrix (V100 · P100)

52 layers: 39 fixed SWA ring layers (`2,176` tokens) + 13 global FP16 layers (`kvh=2`, `head_dim=128`).

| Hardware | Context (`--max-context`) | Concurrent Slots | Per-Slot KV (per GPU) | Vision Mode | Measured Live Speed |
| --- | ---: | ---: | ---: | --- | --- |
| **4× V100 32GB (`TP4`)** | `16K` / **`128K`** | `64` / **`27`** | `145 MiB` / `873 MiB` | `Vram` (`380.9 ms`, `1.54 GiB`) | `C=1` `104.8` (10-dom **`284.5`**) · `T=0.7 k=0` **`112.54`** (`4.32×`) · `C=64` **`576.92`** |
| **4× V100 (`TP1×4` Router)** | `16K` | `64×4` | `291 MiB` | `Stream` / `Vram` | **`C=128`: `732.91 tok/s`** (`C=64`: `658.24`) |
| **2× V100 32GB (`TP2`)** | `16K` / `128K` | `64` / `~18` | `145 MiB` / `873 MiB` | `Vram` (`380.9 ms`) | `C=1` 10-dom **`194.1 tok/s`** (`3.06×`) |
| **1× V100 32GB (`TP1`)** | `16K` / `128K` | `30+` / `5` | `291 MiB` / `1.71 GiB` | `Vram` / `Stream` | `C=1` 10-dom **`118.7 tok/s`** (`16GB` profile: `37.6 tok/s`, vis `612.8 ms`) |
| **4× P100 16GB (`TP4`/`TP2×2`)** | `16K` / `128K` | `64` (`TP2×2`: `92`) / `~9` | `145 MiB` / `873 MiB` | `Stream` (`0 MiB`) | `TP4 C=64`: `109.54` · **`TP2×2 C=64`: `112.04 tok/s`** |
| **2× P100 16GB (`TP2`)** | **`16K`** / `64K` | **`40`** / `~11` | `145 MiB` / `457 MiB` | `Stream` (`1,173.7 ms` TTFT) | `T=0`: `14.40` (`DF=0` `25.4`) · `T=0.7 k=0`: **`15.62 tok/s`** |
| **1× P100 16GB (`TP1`)** | **`16K`** | **`1`** (`16.01 GiB`) | `291 MiB` | `Stream` (**`1,212.8 ms`** TTFT) | `T=0`: **`8.93`** · `T=0.7 k=0`: **`8.26 tok/s`** (auto `HostEmb`) |

## Key Flags & Environment Variables

- `--vision auto|vram|stream|off` (`LUCY_MUSE_VISION_MODE`): `Vram` (`380.9 ms`) vs `Stream` (`421.9 ms`, `0 MiB` extra VRAM, `cosine=0.999933`).
- `LUCY_MUSE_VISION_MAX_TOKENS=1024`: per-image vision token budget (aspect-ratio safe clamp).
- `LUCY_MUSE_HOST_EMB=auto|1|0`: host-RAM FQ4 embedding offload (auto-enabled on `1× 16GB`).
- `--drafter off` (`LUCY_MUSE_DFLASH=0`): recommended for maximum P100 `TP2`/`TP4` continuous batching throughput.

See [Precision Report](../precision.md) and [Full Benchmarks](../benchmarks.md).
