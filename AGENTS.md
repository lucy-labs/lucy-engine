# AGENTS.md — Lucy Engine Engineering Contract

Guidelines for engineers and coding agents working in `lucy-labs/lucy-engine`.

## 1. Core Design Philosophy

Lucy Engine is a **pure-Rust + custom CUDA (`sm_70` Tesla V100 / `sm_60` Tesla P100)** inference engine with:
- **Zero external Rust crates** (`rust/Cargo.toml` `[dependencies]` must remain empty; `std` only).
- **Zero Python runtime dependency** for serving, tokenization, image decoding, vision encoding, or routing.
- **Zero-overhead modularity**: shared Rust core layers (`cuda_ffi`, `sampling`, `vision_runtime`, `serve_http`, `compat_api`, `config`) eliminate cross-model duplication without adding extra threads, channels, or copies to the GPU decode hot path.

## 2. Repository Map

| Path | Ownership |
| --- | --- |
| `cuda/include/v100_sm70_abi.h` | Core C ABI enums, structs, and base kernel declarations |
| `cuda/src/v100_sm70_kernels.cu` + `*.cuh` | Custom SM70/SM60 CUDA kernels (`libv100_sm70.so`) |
| `rust/src/cuda_ffi.rs` | **Single source of truth** for all Rust `extern "C"` CUDA FFI bindings |
| `rust/src/sampling.rs` | **Single source of truth** for temperature/top-k/top-p/min-p sampling and mathematically lossless speculative rejection verification |
| `rust/src/vision_runtime.rs` | **Single source of truth** for native vision auto-tier placement (`Vram`/`Stream`), BF16/F32->F16 conversion, token/embedding 1:1 parity checks, and CUDA/pinned vision buffers |
| `rust/src/vision_decode.rs` | Pure-Rust PNG/JPEG/BMP/WebP & `data:` URI image decoder |
| `rust/src/serve_http.rs` | **Single HTTP serving layer** (`UnifiedHttpBackend` + `UnifiedTokenStream` + `serve_unified_http`) supporting OpenAI, Anthropic, Ollama, built-in Web UI, CORS, and strict RFC framing |
| `rust/src/compat_api.rs` | Anthropic `/v1/messages`, Ollama `/api/*`, and embedded Web UI playground |
| `rust/src/config.rs` & `rust/src/main.rs` | Auto-detection (`serve`), hardware/environment diagnostics (`doctor`), and TOML/env config resolution |
| `rust/src/*_tp4.rs`, `*_tp2.rs`, `*_vision.rs` | Model-specific weight loading, forward pass, KV/prefix cache, and thin `UnifiedHttpBackend` adapter |
| `tools/check_abi_parity.py` | Automated CUDA <-> Rust `extern "C"` symbol, arity, and single-FFI parity verifier |

## 3. Non-Negotiable Architecture Rules

1. **Keep `rust/Cargo.toml` dependency-free.** Do not add crates.io dependencies.
2. **Single CUDA FFI file (`rust/src/cuda_ffi.rs`).**
   - Never add `extern "C"` CUDA declarations inside model or vision files.
   - Declare every new `libv100_sm70.so` symbol once in `rust/src/cuda_ffi.rs` and import via `use crate::cuda_ffi::*;`.
   - POSIX / Linux libc symbols (`mmap`, `munmap`, `syscall` for Linux NUMA `SYS_mbind`) are the only permitted local `extern "C"` blocks.
3. **Single HTTP/API server (`rust/src/serve_http.rs`).**
   - Never copy-paste `TcpListener` / HTTP header parsing / SSE / Anthropic / Ollama loops into a model file.
   - Implement `serve_http::UnifiedHttpBackend` and `serve_http::UnifiedTokenStream`, then call `serve_http::serve_unified_http`.
4. **Single sampling & speculative verification (`rust/src/sampling.rs`).**
   - Never reimplement `min_p`, `top_p`, `top_k`, or speculative rejection sampling in model files.
   - Never create cross-model imports between two `*_tp4.rs` files for sampling or math helpers; move shared helpers to a common module.
5. **Single vision runtime (`rust/src/vision_runtime.rs`).**
   - Reuse `VisionTierMode`, `parse_vision_tier_env`, `convert_tensor_bytes_to_f16`, `validate_rgb_dims`, `validate_vision_token_embed_parity`, and `cuda_buf::{DevBuf, PinnedBuf, BufStore, StreamWrap}`.
6. **Preserve SM70 (V100) and SM60 (P100) compatibility.**
   - Guard WMMA / FP16-TC instructions behind `#ifndef LUCY_NO_WMMA` / `#ifdef LUCY_TARGET_SM60`.
   - Never break 16 GB P100 streaming (`Stream` vision tier) or 4-GPU NVLink/PCIe paths.
7. **Never silently swallow worker errors on streaming endpoints.**
   - On `StreamEv::Error`, timeout, or channel disconnect without `Done`, emit an explicit protocol error event (`data: {"error":...}`, Anthropic `event: error`, Ollama `{"error":...}`) and never emit a fake `done: true` / `message_stop`.

## 4. Required Verification Gates Before Every Commit

```bash
# 1. CUDA <-> Rust ABI parity & single-FFI invariant (must exit 0)
python3 tools/check_abi_parity.py --strict-single-ffi

# 2. Pure-Rust CPU unit test suite (works on any host without GPU)
cargo test --manifest-path rust/Cargo.toml --lib

# 3. CUDA release build + CUDA lib tests (on V100/P100 build host)
RUSTFLAGS='-C link-arg=-Wl,-rpath,$ORIGIN' cargo build --manifest-path rust/Cargo.toml --release --features cuda --bin lucy-engine
cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib
```

For kernel, quantization, or vision math changes, also re-run precision verification (KLD / Top-1 / vision cosine similarity) per `docs/precision.md`.

## 5. Adding a New Model

Follow the 5-step architecture guide in [`docs/architecture/adding-a-model.md`](docs/architecture/adding-a-model.md).
