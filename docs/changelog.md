# Changelog

## v1.5.5 (2026-12-20) — Native 50L/30L Vision, `1× 16GB` Full VRAM, `4.32×` Lossless `T>0`, Web UI & Unified `serve` / `doctor`

- **Unified UX (`serve` + `doctor`)**: `lucy-engine serve <model_dir>` auto-detects **Mistral 5 95B**, **Muse-Glimmer 30B**, **Qwen4-35B-A3B**, and **Qwen3.8-Flash-Next 125B** with `--port`, `--max-context`, and `--vision auto|vram|stream|off`. Added `lucy-engine doctor` for one-line driver/GPU/NVLink/PCIe/library/env diagnostics and copy-paste launch recommendations.
- **Native CUDA Vision Towers (`vision_v155_sm70.cuh`)**: Muse-Glimmer 50L ViT (`Vram` `380.9 ms` `1.54 GiB` / `Stream` `421.9 ms` `0 MiB`, `cos=0.999933`) and Mistral 5 30L Pixtral ViT (`Vram` `155.1 ms` `3.11 GiB` / `Stream` `507.4 ms` `0 MiB`, `cos=0.999971`) with automatic VRAM-tier switching and prefix-cache image isolation.
- **Single-Card `1× 16GB` Full VRAM (`1× P100 16GB` · `1× V100 16GB`)**: Automatic `HostFq4Embed` + compact `RankScratch` runs Muse-Glimmer 30B (`16K` + `DFlash-2` + 50L Stream Vision) on a single 16GB P100 (`16,009 MiB` steady / `16,033 MiB` vision peak, `8.93 tok/s`, Vision TTFT `1,212.8 ms`).
- **`4.32×` Lossless `T=0.7 (top_k=0)`**: GPU FP64 `sum_exp` kernel + exact `±1e-4` `top_p` boundary full-vocab fallback accelerates `4× V100` Muse-Glimmer `T=0.7 top_k=0` from `26.05 → 112.54 tok/s` (`4.32×`, structured `39.32 → 151.69 tok/s`).
- **`4× V100 NVLink` Multi-Batch & `128K` Context Sweeps**: Mistral 5 `TP4 C=64` `1,076.40 tok/s` (`C=32 T=0.7` `806.52`), Muse `TP1×4 C=128` `732.91 tok/s`; `128K` full VRAM Muse `27` slots (`91.2K` warm `584.3 ms` / `347×`) and Mistral 5 `13` slots (`33.8K` warm `533.9 ms` / `124×`).
- **Built-in Web Chat UI & Multi-Protocol API (`compat_api.rs`)**: `GET /ui` dark playground, Anthropic `POST /v1/messages` (Claude Code), and Ollama `/api/chat`·`/api/generate`·`/api/tags`·`/api/show`·`/api/version`.
- **Documentation & Community**: Streamlined product README, separated `docs/models/`, `docs/precision.md`, `docs/community.md`, `Dockerfile`, and `CONTRIBUTING.md`.

## v1.5.4 (2026-12-20) — Continuous Batching (`C=1..64`) & Pascal/Volta Kernel Optimizations

- Upgraded **Muse-Glimmer-1.5-30B** and **Mistral 5 (`95B`)** to `MAX_BATCH=64` continuous batching, lossless `T>0` rejection sampling, `PinnedArHost` parallel PCIe AllReduce, `ArMode::P2pGpu` NVLink, V100 `sm_70` `M=17..64` WMMA, zero-HBM-dequant `sm_60` `hfma2_tiled` (`M=5..24`), and coalesced `72 AR/step` MoE AllReduce.
- Live `4× P100`: Mistral 5 `4K C=28` `325.93 tok/s`, `8K C=15` `236.56 tok/s`; Muse-Glimmer `TP2×2 C=64` `112.04 tok/s`, `TP4 C=64` `109.54 tok/s`.

## v1.5.3 (2026-12-20) — Native Mistral 5 & Muse-Glimmer Backends (V100 & P100)

- Added pure-Rust + CUDA backends for **Mistral 5 (`NemoChonk-Nano-95B`)** (`4× V100` `178.0 tok/s`, `4× P100` `69.1 tok/s`) and **Muse-Glimmer-1.5-30B** (`4× V100` `284.5 tok/s`, `2× V100` `194.1`, `1× V100` `118.7`, `10/10 0-mis`).

## v1.5.2 (2026-12-18) — Single-GPU 125B Pure-GGUF `TP1`, Windows 11 & Stability Fixes

- Added `fn_qwen4_tp1.rs`, fixed 512-expert `TP1` shared-memory OOB, `ColdMoeThreadPool` wakeup race, and native Windows 11 portability.

## v1.5.1 (2026-12-18) — Apache-2.0 `B=16` DFlash2 Drafter & Pascal `sm_60` Max Optimization

- Released `B=16` DFlash2 drafter for Qwen4-35B-A3B (`2× V100` `323.6` FITQ / `331.3` AWQ), native Pascal `sm_60` `__hfma2` (`+50.9%`), pure-Rust JSON Schema PDA, per-layer LRU VRAM expert cache, and `benchmarks/lucy_bench.py`.
