# Full Live Benchmarks & 1× Real-Time Demos

All results below were measured end-to-end against live OpenAI HTTP/SSE endpoints (`0 NaN`, `0` corrupt outputs, `0` CUDA Xid).

- **V100 testbed**: Tesla V100 SXM2 32GB (NVLink, 300W power cap, 1012 MHz HBM2 OC; stock HBM2 is 877 MHz).
- **P100 testbed**: Tesla P100 PCIe 16GB (`sm_60`, 1328 MHz, PCIe Gen3).

---

## `v1.5.5` Overview (Tesla V100 · P100)

![Lucy Engine v1.5.5 Benchmarks](lucy_v155_benchmarks.png)

### 1) `4× V100 32GB NVLink` `128K` Context Tiers: Cold Prefill vs Warm Prefix Cache

| Model (`4× V100`, `max_seq=131072`) | Prompt Length | Cold Prefill TTFT (Rate) | Warm Prefix Cache TTFT (Speedup) | Long-Ctx Decode | Slots & VRAM |
| --- | ---: | ---: | ---: | ---: | --- |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `5,826` tok (`5.8K`) | `5.35 s` (`1,088.2 tok/s`) | **`95.3 ms`** (**`56.2×`**) | **`103.10 tok/s`** | `27` slots · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `45,675` tok (`45.7K`) | `69.03 s` (`661.7 tok/s`) | **`324.1 ms`** (**`213.0×`**) | **`46.44 tok/s`** | `27` slots · `29.1 GiB/GPU` |
| **Muse-Glimmer-1.5-30B (`TP4`)** | `91,222` tok (`91.2K`) | `202.74 s` (`450.0 tok/s`) | **`584.3 ms`** (**`347.0×`**) | **`28.29 tok/s`** | `27` slots · `29.1 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `4,237` tok (`4.2K`) | `4.25 s` (`997.9 tok/s`) | **`104.7 ms`** (**`40.5×`**) | **`89.65 tok/s`** | `13` slots · `30.8 GiB/GPU` |
| **Mistral 5 95B (`TP4`)** | `33,763` tok (`33.8K`) | `66.01 s` (`511.5 tok/s`) | **`533.9 ms`** (**`123.6×`**) | **`52.58 tok/s`** | `13` slots · `30.8 GiB/GPU` |

### 2) `4× V100 32GB NVLink` Continuous Batching (`C=1..64/128`) & `4.32×` Lossless `T=0.7 (top_k=0)`

| Model & Setup (`4× V100 NVLink`) | `C=1` `T=0.0` | `C=1` Lossless `T=0.7 (top_k=0)` | `C=8` / `C=16` | `C=32` | Peak Throughput (Winner) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mistral 5 95B (`TP4`, `MTP-3`)** | `149.95` (struct `162.23`) | `122.22` (struct `176.97` · `k=40` `133.97`) | `468.96` / **`700.35`** | **`892.22`** (`T=0.7` **`806.52`**) | **`1,076.40 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP4`, `DFlash-2`)** | `104.79` (struct `142.59`) | **`112.54`** (**`4.32×`**, struct **`151.69`**) | `291.39` / **`439.68`** | **`532.45`** | **`576.92 tok/s`** (`TP4 C=64`) |
| **Muse-Glimmer 30B (`TP2×2` / `TP1×4`)** | — | `v1.5.4` `26.05 → 112.54 tok/s` | — | — | `TP2×2 C=128`: `676.71` / **`TP1×4 C=128`: `732.91 tok/s`** |

### 3) `4× Tesla P100-PCIE-16GB` (`sm_60`) Continuous Batching & Optimal Parallel Topologies

![Lucy Engine v1.5.4 Parallel Report](lucy_v154_parallel.png)

| Model & Setup (`4× P100`) | `C=1` `T=0.0` (No-Spec / Spec) | `C=1` Lossless `T=0.7` | `C=4` (`0/4` exact) | `C=8` / `C=16` | Peak Parallel Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mistral 5 (`95B` · `4K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (pk `105.82`) | — | `C=16`: **`244.25`** | **`325.93 tok/s`** (`C=28`, `11.66/req`) |
| **Mistral 5 (`95B` · `8K` `TP4`)** | `69.87` / **`83.36 tok/s`** | **`80.13 tok/s`** (`+13.7%`) | **`169.25 tok/s`** | `C=8`: `161.41` / `C=12`: `209.78` | **`236.56 tok/s`** (`C=15`, `15.79/req`) |
| **Muse-Glimmer (`30B` · `16K` `TP2×2`)** | `19.80` / `13.66` (1 island) | `12.89` (1 island `DF=1`) | — | `C=16`: **`87.32`** | **`112.04 tok/s`** (`C=64`, same-socket `PHB`) |
| **Muse-Glimmer (`30B` · `16K` `TP4`)** | **`31.20`** / `21.87` (pk `35.97`) | **`31.06`** (`DF=0`) / `20.94` (`DF=1`) | **`44.34 tok/s`** | `C=8`: **`73.46`** / `C=16`: **`87.16`** | **`109.54 tok/s`** (`C=64`) |

### 4) 10-Domain Matrices (`Mistral 5` · `Muse-Glimmer` · `Qwen4-35B` · `125B`)

<details>
<summary><b>Mistral 5 & Muse-Glimmer 10-Domain Charts (V100 & P100)</b></summary>

![Mistral 5 Overview](lucy_mistral5_v100_p100_overview_ko.png)
![Mistral 5 10-Domain Matrix](lucy_mistral5_v100_p100_10domain_matrix_ko.png)
![Muse-Glimmer Overview](lucy_muse_glimmer_v100_p100_overview_ko.png)
![Muse-Glimmer 10-Domain Matrix](lucy_muse_glimmer_v100_p100_10domain_matrix_ko.png)

</details>

<a id="1-real-time-live-demos"></a>
## 1× Real-Time Live Demos (`2× Tesla V100 SXM2 32GB`, Qwen4-35B-A3B)

All recordings below are strict **1× real-time** playback from unedited SSE timestamps (`100%` verbatim model output):

1. **24-Node GPU Cluster Telemetry → Strict JSON (`636.1 tok/s`, lossless `T=0.7`, `240/240` fields exact)** · [Verbatim JSON](demos/telemetry_generated.json)
   <p align="center"><img src="demos/lucy_demo_telemetry.gif" width="100%"></p>
2. **Animated Pelican Riding a Bicycle (`280.5 tok/s`, lossless `T=0.7`, SVG + 2-Bone IK rAF)** · [Verbatim HTML](demos/pelican_generated.html)
   <p align="center"><img src="demos/lucy_demo_pelican.gif" width="100%"></p>
3. **Bouncing Ball in a Spinning Hexagon (`286.0 tok/s`, `T=0.0`, HTML5 Canvas Physics)** · [Verbatim HTML](demos/hexagon_generated.html)
   <p align="center"><img src="demos/lucy_demo_hexagon.gif" width="100%"></p>

## Architecture & Built-In GPU Quantizer

![Lucy Engine Architecture](lucy_v15_overview.png)

```bash
# Build the built-in Lucy-VQ GPU quantizer and convert FP8 MoE safetensors (LQ5 5.125 bpw / L2D4 4.125 bpw):
nvcc -O3 -arch=sm_70 -Xcompiler -fPIC -shared cuda/tools/lucy_quant.cu -o cuda/tools/liblucy_quant.so
python3 cuda/tools/lucy_quant.py --model-dir ./models/qwen4-35b-fp8 --out ./models/qwen4-35b-lq5.lvq --profile lq5 --device 0
```
