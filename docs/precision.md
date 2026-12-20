# Precision, Fidelity & Lossless Verification Report

Every speed optimization in Lucy Engine is verified against reference outputs before release. Below is the measured fidelity summary and exact commands to reproduce every check.

## 1. Native CUDA Vision Towers (`vision_v155_sm70.cuh`)

Measured against float32 reference image features on **Tesla V100 (`sm_70`)** (`Vram` resident and `Stream` `0 MiB` layer-streaming modes produce bit-consistent embeddings):

| Model & Vision Tower | Mode | Extra VRAM | Encode Latency | Cosine Similarity vs FP32 Ref | Golden Test |
| --- | --- | ---: | ---: | ---: | --- |
| **Mistral 5 (`95B`)** · 30L Pixtral ViT (`2D RoPE`) | `Vram` | `3,184.5 MiB` | **`155.1 ms`** (live) / `271.9 ms` (standalone) | **`0.999971`** | `test_nc_vision_golden_v100` |
| **Mistral 5 (`95B`)** · 30L Pixtral ViT (`2D RoPE`) | `Stream` | **`0 MiB`** | **`507.4 ms`** | **`0.999971`** | `test_nc_vision_golden_v100` |
| **Muse-Glimmer (`30B`)** · 50L ViT (`2×2` merge) | `Vram` | `1,575.5 MiB` | **`380.9 ms`** | **`0.999933`** | `test_mg_vision_golden_v100` |
| **Muse-Glimmer (`30B`)** · 50L ViT (`2×2` merge) | `Stream` | **`0 MiB`** | **`421.9 ms`** | **`0.999933`** | `test_mg_vision_golden_v100` |

## 2. Speculative Decoding Parity (`T=0.0` Greedy & Lossless `T > 0`)

| Backend & Speculator | Greedy Parity (`T=0.0`) | Lossless `T > 0` Guarantee | Verification Method |
| --- | --- | --- | --- |
| **Mistral 5 (`MTP-3`)** | **`10/10` domains `0` mismatch** (`C=4` `0/4` exact) | Exact rejection sampling (`q(x)/p(x)`) + residual resampling | `test_nemochonk_wave2_constants_and_lossless_mtp_rejection` |
| **Muse-Glimmer (`DFlash-2 B=16`)** | **`10/10` domains `0` mismatch** (`C=4` `0/4` exact) | GPU FP64 `sum_exp` + automatic full-vocab fallback whenever `abs(cum - top_p) <= 1e-4` (exact marginal equivalence even on flat/heavy-tail distributions) | `test_lossless_dflash_rejection_marginal_distribution`, `test_exact_top64_sum_exp_matches_full_vocab_lossless` |
| **Qwen4-35B & 125B (`DFlash2` / `MTP`)** | **`10/10` domains `0` mismatch** | Exact marginal distribution invariance across `C=1..64` and mixed `T=0.0`/`T=0.7` batches | `rejection_sampling_exact_marginal_invariance` |
| **Warm Prefix Cache (`32K–91K`)** | **Bit-exact** state restore (GQA KV + GDN/GDP recurrent + SWA ring) | Multimodal image prompts strictly isolated from text prefix cache | `disk_vault_roundtrip_across_restart` |

## 3. Tokenizer & Checkpoint Integrity

- **Tekken v15 (Mistral 5)**: 15-prompt golden suite (`test_tekken_v15_wave138_golden_15`) + round-trip offset verification (`test_tekken_v15_roundtrip_and_offset`).
- **ATEM (Muse-Glimmer)**: control-token & multimodal sentinel splitter (`test_atem_splitter_and_chat_format`), raw text control-byte preservation, and 1:1 image-token ↔ vision-embedding count cross-check.
- **CUDA Safety Audit**: LayerNorm shared-memory barrier synchronization, mutex-guarded cuBLAS handle + stream binding, FP64 softmax stabilization, and bounded image decode limits (`8192` max edge, `16M` max pixels, SSRF public-IP pinning when remote URLs are explicitly enabled).

## 4. Reproducing All Verification Tests

```bash
# CPU-only unit tests (112 tests: tokenizers, lossless rejection math, config/doctor, API compat):
cargo test --manifest-path rust/Cargo.toml --lib

# CUDA unit tests on a GPU machine:
cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib

# Environment & hardware audit:
./rust/target/release/lucy-engine doctor
./rust/target/release/lucy-engine --check-env
```
