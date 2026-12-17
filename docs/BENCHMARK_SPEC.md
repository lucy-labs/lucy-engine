# Lucy Bench Standard v1 — Official Evaluation & Comparison Specification

> Canonical, reproducible measurement specification for **Lucy Engine** across all GPU generations (`sm_60` Pascal, `sm_70` Volta, `sm_80..sm_90` Ampere/Ada/Hopper, `sm_121` Blackwell), tensor-parallel topologies (`TP1` / `TP2` / `TP4` / `TP2x2`), quantization profiles (`4.125 bpw L2D4`, `5.125 bpw FITQ/LQ5`, `AWQ`), and offload modes.

---

## 1. Measurement Principles

1. **Client-Side End-to-End Timing Only**: Every reported speed is measured from an external HTTP/SSE client against the OpenAI-compatible `/v1/chat/completions` endpoint (never internal kernel-only timers).
2. **Dual Speed Reporting**:
   - `gen_tps = (completion_tokens - 1) / (wall_s - ttft_s)` (steady-state decode speed, excluding prefill/TTFT)
   - `wall_tps = completion_tokens / wall_s` (end-to-end throughput including TTFT)
   - `ttft_ms = (t_first_token - t_request_sent) * 1000.0`
3. **Speculative Acceptance Metric `E[tau]`**:
   - Defined as average target-verified tokens emitted per speculative verification step: `E[tau] = spec_emitted_tokens / spec_steps` (`1.00` when non-speculative).
   - Exposed directly by the engine in both SSE and non-SSE `usage` (`spec_steps`, `spec_emitted_tokens`, `spec_mean_accept`) and response headers (`X-Lucy-Spec-Mean-Accept`, `X-Lucy-Spec-Steps`, `X-Lucy-Spec-Emitted`, `X-Lucy-Json-Guided`).
4. **Warmup & Repetition**: 1 unmeasured warmup request per domain/profile before timed runs; default `--repeat 1` for quick regression and `--repeat 3` (median reported) for release tables.
5. **Environment Sealing (`meta.json`)**: Every run records GPU model, driver/CUDA version, clocks (default vs OC explicitly noted), power limit, NVLink/PCIe topology, `TP` configuration, git SHA, quantization `bpw`, drafter config (`B=8/16`), and the full `/health` `config` JSON snapshot.

---

## 2. Five Standard Tracks

### Track 1 — `C=1` 10-Domain Lossless Decode Matrix (`EN 5 + KO 5`)

Fixed canonical prompt suite (`suite_version = "lucy-bench-v1"`, `enable_thinking = false`, `max_tokens = 256`):

| # | Domain ID | Label | Mode | Focus |
|---:|---|---|---|---| 
| 1 | `en_struct_200` | EN Structured (1->200) | Free | High-predictability upper bound (`E[tau]` ceiling) |
| 2 | `en_code` | EN Code | Free | Python algorithm & code generation |
| 3 | `en_json_free` | EN JSON Free | Free (`json_object` off) | Unconstrained JSON formatting |
| 4 | `en_json_guided` | EN JSON Guided | `response_format: json_schema` | Token-masked grammar-constrained JSON |
| 5 | `en_prose` | EN Prose | Free | Open-ended natural prose (`E[tau]` floor) |
| 6 | `ko_struct_200` | KO Structured (1->200) | Free | Korean structured sequence upper bound |
| 7 | `ko_code` | KO Code | Free | Korean-commented code & data handling |
| 8 | `ko_json_free` | KO JSON Free | Free | Unconstrained Korean JSON output |
| 9 | `ko_json_guided` | KO JSON Guided | `response_format: json_schema` | Token-masked Korean JSON schema output |
| 10 | `ko_prose` | KO Prose | Free | Korean natural prose (`E[tau]` floor) |

**Required Comparison Axes for Track 1**:
- **Quantization pair**: `4.125 bpw (L2D4)` vs `5.125 bpw (FITQ / LQ5)`
- **Sampling pair**: `T=0.0` (lossless greedy, verified `0 mismatch` vs non-speculative reference) vs `T=0.7, top_p=0.9` (lossless rejection sampling)
- **Topology pair**:
  - `TP4 (4+0 NVLink)`: maximum single-stream `C=1` speed on 4 GPUs
  - `TP2 (2x GPU)`: production dual-GPU serving speed
  - `TP1 (1x GPU)`: single-GPU / consumer workstation speed
- **Chart format**: Horizontal grouped bar chart (`track1_c1_domains.png`) displaying all 10 domains (`EN 5` top block, `KO 5` bottom block) with `(tau=X.XX)` annotations and `0 mismatch` footer.

### Track 2 — 4-GPU Batch Concurrency Scaling (`C=1..64`)

- Concurrency sweep: `C in {1, 8, 16, 32, 64}` (normalized to 4-GPU unit: `TP4` vs `TP2x2`)
- Workloads: `sjson` (structured JSON), `ko_biz` (Korean business prose), `code` (Python)
- Sampling: `T=0.0`, `T=0.7, top_p=0.9`, and mixed-temperature batch (`50% T=0.0 + 50% T=0.7`)
- Metrics: aggregate `tok/s`, per-request p50/p95 `TTFT (ms)`, `bad=0`.

### Track 3 — Long-Context Prefill & Warm Prefix Cache

- Cold prefill lengths: `4K` (~4,096 tok), `16K` (~16,384 tok), `32K` (~32,768 tok) -> `prefill_tps` & `ttft_ms`
- Warm `32K` full prefix cache hit -> `ttft_ms`, speedup vs cold, `0 mismatch` bit-exact first-token/output verification
- Multi-turn `32K` partial hit (cached 32K prefix + Turn-2 suffix) -> `ttft_ms`

### Track 4 — Low-VRAM & Hybrid Offload Profile

- VRAM budgets: `32 GB` (full GPU), `16 GB` (Stage 1 LRU + Stage 2 CPU SIMD), `8 GB` (minimal cache + Stage 2 CPU SIMD)
- Metrics: Idle/Peak VRAM (`MiB`), GPU/Host MoE layer split, LRU cache slots & `hit%`, CPU SIMD tier & `cpu_cold%`, `C=1` `gen_tps` and `wall_tps`.

### Track 5 — Mandatory Pass Gates

A benchmark result is valid for publication **only** if all gates pass:

| Gate | Requirement |
|---|---|
| **Lossless Exactness (`T=0.0`)** | `0 mismatch` across all 10 domains vs non-speculative `T=0.0` baseline |
| **Lossless Stochastic (`T=0.7`)** | Seed diversity >= 2/3 across distinct seeds (`101, 202, 303`), zero NaN/garble |
| **JSON Guided Validity** | `100%` valid JSON syntax + strict schema conformance (`required`, `properties`, `additionalProperties`, types, enums) |
| **Output Integrity** | `bad = 0` (zero empty replies, zero repetition collapse, zero `NaN`) |
| **Hardware Stability** | `dmesg` `CUDA Xid delta == 0` before and after run |

---

## 3. Standard CLI Workflow

```bash
# 0. Self-check suite definitions & schemas without a server
python3 benchmarks/lucy_bench.py --dry-run

# 1. Capture T=0.0 non-speculative reference baseline (for 0-mismatch verification)
python3 benchmarks/lucy_bench.py \
  --url http://127.0.0.1:18090 \
  --tracks c1 --temps 0.0 --tag ref_nonspec \
  --save-ref results/ref_t0.json --out results/ref_t0_run.json

# 2. Run Track 1 (10 domains, T=0.0 + T=0.7) with 0-mismatch & Xid check
python3 benchmarks/lucy_bench.py \
  --url http://127.0.0.1:18090 \
  --tracks c1 --temps 0.0,0.7 --repeat 3 \
  --verify-ref results/ref_t0.json --check-xid \
  --label "5.1bpw FITQ (TP4)" --out results/tp4_fitq51.json

# 3. Run Track 2 (batch) + Track 3 (long-context)
python3 benchmarks/lucy_bench.py \
  --url http://127.0.0.1:18088 \
  --tracks batch,longctx --concurrencies 1,8,16,32,64 \
  --out results/tp2x2_batch_longctx.json

# 4. Render publication charts from collected JSON runs
python3 benchmarks/render_charts.py \
  --c1-series results/tp4_l2d4.json:0.0:"4.125bpw L2D4 · T=0.0" \
  --c1-series results/tp4_l2d4.json:0.7:"4.125bpw L2D4 · T=0.7" \
  --c1-series results/tp4_fitq51.json:0.0:"5.1bpw FITQ · T=0.0" \
  --out-dir results/charts
```
