# Adding a New Model to Lucy Engine

This guide explains how to integrate a new LLM or VLM architecture into Lucy Engine while keeping per-model code small, zero-overhead, and consistent across V100 (`sm_70`) and P100 (`sm_60`).

## Layered Architecture

```text
+-----------------------------------------------------------------------+
|  CLI & Diagnostics: main.rs (`serve`, `doctor`, `router`), config.rs  |
+-----------------------------------------------------------------------+
|  Unified Serving Layer: serve_http.rs (`UnifiedHttpBackend`)          |
|    - OpenAI /v1/chat/completions  - Anthropic /v1/messages            |
|    - Ollama /api/chat & /generate - Built-in Web UI (/ui) & CORS      |
+-----------------------------------------------------------------------+
|  Shared Runtime Primitives (zero external crates)                     |
|    - sampling.rs        (top-k / top-p / min-p / lossless rejection)  |
|    - vision_decode.rs   (PNG / JPEG / BMP / WebP / data: URI)         |
|    - vision_runtime.rs  (Auto/Vram/Stream, BF16->F16, DevBuf/BufStore)|
|    - cuda_ffi.rs        (Single extern "C" binding to libv100_sm70.so)|
+-----------------------------------------------------------------------+
|  Model Plugin (thin, architecture-specific only)                      |
|    - <model>_prep.rs    (safetensors index & weight packing)          |
|    - <model>_vision.rs  (optional: resize, 2D RoPE, vision tower)     |
|    - <model>_tp4.rs     (forward pass, KV/prefix cache, trait impl)   |
|    - cuda/src/<model>_sm70.cuh (only kernels not already in core)     |
+-----------------------------------------------------------------------+
```

## 5-Step Integration Checklist

### Step 1: Weight Index & Auto-Detection
1. Add `<model>_prep.rs` to inspect `config.json` and read safetensors shards using `crate::safetensors::SafetensorsIndex`.
2. Register automatic directory detection in `rust/src/config.rs` (`ModelFamily` + `detect_model_family`) and dispatch in `rust/src/main.rs` (`(plan.model_family, plan.tp_size)` under `lucy-engine serve <model_dir>`) so users can start the model with a single command and inspect memory plans via `--plan`.

### Step 2: CUDA Kernels & Single FFI Registration
1. Reuse existing kernels in `rust/src/cuda_ffi.rs` first (FP16/W4A8/AWQ/NVFP4/MXFP4 GEMMs, RMSNorm, RoPE, Paged KV / GQA, MoE, Vision GEMM/Attn/RoPE2D).
2. If the architecture introduces a new operator, add it in `cuda/src/<model>_sm70.cuh` with `extern "C"` entry points, `#include` it from `cuda/src/v100_sm70_kernels.cu`, and guard any WMMA path so both `cuda/build_sm70.sh` (V100) and `cuda/build_sm60.sh` (P100) compile cleanly.
3. Add the Rust signature **once** in `rust/src/cuda_ffi.rs` and run:
   ```bash
   python3 tools/check_abi_parity.py --strict-single-ffi
   ```

### Step 3: Native Vision Tower (for Multimodal Models)
1. Create `<model>_vision.rs` using `crate::vision_decode::decode_image_source_to_rgb_http` and `crate::vision_runtime::*`:
   - Use `VisionTierMode` and `parse_vision_tier_env("LUCY_<MODEL>_VISION_MODE")` for `Auto` / `Vram` / `Stream` / `Off`.
   - Use `validate_rgb_dims` before resizing and `convert_tensor_bytes_to_f16` for `BF16`/`F16`/`F32` tensor loading.
   - Use `vision_runtime::cuda_buf::{DevBuf, PinnedBuf, BufStore, StreamWrap}` so 32 GB V100 keeps weights resident in VRAM while 16 GB P100 streams layer-by-layer from pinned host memory with 0 MiB persistent VRAM.
2. Always call `vision_runtime::validate_vision_token_embed_parity(&ids, IMG_TOKEN_ID, vis_embeds.len(), HIDDEN_SIZE)` before submitting a multimodal prompt to the GPU workers.

### Step 4: Sampling & Unified HTTP Adapter
1. Use `crate::sampling::*` inside your decode/speculative worker loop:
   - `SamplingParams`, `build_filtered_probs`, `apply_min_p_filter`
   - `min_p_top64_covers` + `sample_from_top64_with_min_p` (fast path) and `sample_from_full_logits_with_fallback` (exact full-vocab fallback)
   - `try_exact_top64_probs_from_sum_exp` (exact `top_p < 1.0` without full-vocab D2H)
   - `verify_deterministic_draft_rejection*` / `verify_speculative_sampling` (lossless MTP / DFlash verification)
2. Do **not** write a custom HTTP server. Implement `serve_http::UnifiedHttpBackend` and `serve_http::UnifiedTokenStream` (typically ~80-100 lines) and call:
   ```rust
   crate::serve_http::serve_unified_http(bind_addr, backend, MAX_HTTP_CONNS)
   ```
   This automatically gives your model OpenAI, Anthropic (`/v1/messages`), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`), the built-in Web UI (`/ui`), CORS, strict RFC header validation, and proper streaming error/timeout handling.

### Step 5: Verification & Documentation
1. Add CPU unit tests in `<model>_tp4.rs` (tokenizer/chat template, math/dequant parity, vision resize/token layout) so `cargo test --lib` exercises your code without a GPU.
2. Run all verification gates from [`AGENTS.md`](../../AGENTS.md):
   - `python3 tools/check_abi_parity.py --strict-single-ffi`
   - `cargo test --manifest-path rust/Cargo.toml --lib`
   - `cargo build --manifest-path rust/Cargo.toml --release --features cuda --bin lucy-engine`
   - `cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib`
3. Record real-hardware benchmark numbers and KLD/Top-1 precision checks in `docs/models/<model>.md` and `docs/precision.md`.
