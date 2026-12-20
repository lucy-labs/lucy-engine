# Community Hardware Runs & Cross-GPU Comparison

Want to compare **Tesla V100 PCIe**, **Tesla P100**, **Tesla P40**, **T4**, **RTX 3090 / 4090**, **A100**, or **H100** against our reference baselines? Run the standard zero-dependency benchmark harness and open a PR adding your row below.

## Reference Baselines (Verified End-to-End HTTP/SSE)

| Hardware | Interconnect | Model | Context | `C=1` `T=0.0` (`tok/s`) | `C=1` `T=0.7` (`tok/s`) | Best Batched (`tok/s`) | Vision TTFT | Build Profile |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **4× Tesla V100 SXM2 32GB** | NVLink | Mistral 5 95B (`TP4`) | `16K` / `128K` | `149.95` (10-dom `178.0`) | `122.22` (`k=40`: `134.0`) | **`1,076.40`** (`C=64`) | `155.1 ms` (`Vram`) | `v100-nvlink` |
| **4× Tesla P100 PCIe 16GB** | PCIe Gen3 DDIO | Mistral 5 95B (`TP4`) | `4K` / `8K` | `83.36` | `80.13` | **`325.93`** (`4K C=28`) | `Stream 0 MiB` | `p100` |
| **4× Tesla V100 SXM2 32GB** | NVLink | Muse-Glimmer 30B (`TP4`/`TP1×4`) | `16K` / `128K` | `104.79` (10-dom `284.5`) | **`112.54`** (`4.32×`) | **`732.91`** (`TP1×4 C=128`) | `380.9 ms` (`Vram`) | `v100-nvlink` |
| **2× Tesla V100 SXM2 32GB** | NVLink | Muse-Glimmer 30B (`TP2`) | `16K` | `194.1` (10-dom) | — | — | `380.9 ms` | `v100-nvlink` |
| **1× Tesla V100 SXM2 32GB** | Single GPU | Muse-Glimmer 30B (`TP1`) | `16K` | `118.7` (10-dom) | `33.23` (`16GB` prof) | — | `612.8 ms` (`Stream`) | `v100-nvlink` |
| **4× Tesla P100 PCIe 16GB** | PCIe Gen3 DDIO | Muse-Glimmer 30B (`TP2×2`/`TP4`) | `16K` | `31.20` (`DF=0`) | `31.06` (`DF=0`) | **`112.04`** (`TP2×2 C=64`) | `Stream 0 MiB` | `p100` |
| **2× Tesla P100 PCIe 16GB** | PCIe Gen3 DDIO | Muse-Glimmer 30B (`TP2`) | `16K` | `14.40` (`DF=0` `25.4`) | `15.62` | `40` slots | `1,173.7 ms` | `p100` |
| **1× Tesla P100 PCIe 16GB** | Single GPU | Muse-Glimmer 30B (`TP1`) | `16K` | **`8.93`** | **`8.26`** | `1` slot (`16.01 GiB`) | **`1,212.8 ms`** | `p100` |
| **4× Tesla V100 SXM2 32GB** | NVLink | Qwen4-35B-A3B (`TP2×2` FITQ) | `128K` | `323.6` (pk `625.1`) | `386.7` (pk `587.3`) | **`2,737.0`** (`C=64` sJSON) | — | `v100-nvlink` |
| **4× Tesla P100 PCIe 16GB** | PCIe Gen3 DDIO | Qwen4-35B-A3B (`TP4`/`TP2×2`) | `32K` | `172.1` (pk `303.9`) | `176.0` | **`913.0`** (`C=64`) | — | `p100` |
| **4× Tesla V100 SXM2 32GB** | NVLink | Qwen3.8-Flash-Next 125B (`TP4`) | `128K` | `108.0` (pk `155.3`) | Lossless batched | **`623.7`** (`C=16` sJSON) | — | `v100-nvlink` |

## How to Run & Submit Your Hardware

1. Capture your system summary with `doctor`:

```bash
./lucy-engine doctor
```

2. Start your model and run the standard zero-dependency benchmark (`benchmarks/lucy_bench.py`, specification in [BENCHMARK_SPEC.md](BENCHMARK_SPEC.md)):

```bash
# Terminal 1 — serve
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 16384

# Terminal 2 — run Track 1 (10 domains, T=0.0 + T=0.7) and optional Track 2 (batching)
python3 benchmarks/lucy_bench.py   --base-url http://127.0.0.1:18095   --model mistral-5-95b   --tracks c1,batch   --out results_my_gpu.json
```

3. Open a Pull Request adding your row to the table above (include your `./lucy-engine doctor` output, exact command, `0` errors / `0` Xid confirmation, and whether HBM2/core clocks were stock or modified).
