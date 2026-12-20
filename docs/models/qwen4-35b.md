# Qwen4-35B-A3B

High-throughput `TP1 / TP2 / TP4` backend for **Qwen4-35B-A3B (`35B` MoE)** supporting standard **AWQ safetensors**, **Lucy-VQ (`.lvq`)**, and **FITQ 5.1bpw GGUF**, plus the Apache-2.0 **`B=16` DFlash2 drafter** (`606 MB`, [v1.5.1 Release](https://github.com/lucy-labs/lucy-engine/releases/tag/v1.5.1)).

## Quick Run

```bash
# Auto-detect TP1/TP2/TP4, NVLink/PCIe DDIO, LRU VRAM expert cache & CPU SIMD offload:
./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0,1 --port 18090

# Maximum speed with FITQ 5.1bpw + B=16 DFlash2 drafter:
./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0,1 --port 18090   --fitq-dir ./models/qwen4-35b-fitq-5.1bpw --drafter ./models/lucy-qwen4-35b-a3b-dflash2-b16

# Lock a reproducible TOML deployment config:
./lucy-engine serve ./models/qwen4-35b-a3b-awq --gpus 0,1 --emit-config q35.toml
./lucy-engine serve --config q35.toml
```

## Highlights (V100 · P100)

- **4× V100 32GB (`TP2×2` NVLink)**: `C=1` **`323.6` avg / `625.1 tok/s` peak** (`T=0.7` **`386.7` avg / `587.3` peak**), **`C=64` `2,737.0 tok/s`** (`T=0.7` `2,031.8`), `32K` warm cache **`62.4 ms`** (`115×`).
- **2× V100 32GB (`TP2` Stock AWQ + `B=16`)**: 10-domain **`331.3 tok/s`** (peak **`592.2 tok/s`**).
- **4× P100 16GB (`sm_60` `__hfma2`, PCIe Gen3)**: `C=1` **`176.0` avg / `303.9 tok/s` peak**, **`C=64` `913.0 tok/s`** (`T=0.7` **`846.0 tok/s`**).
- **2× P100 16GB (`TP2`)**: `C=1` **`140.7` avg / `252.7 tok/s` peak** (`+50.9%` via native `sm_60` `__hfma2`).
- **1× V100 32GB (`TP1`)**: full GPU **`184.0 tok/s`** (`DFlash2`), or hybrid Host-RAM MoE offload down to `5.2 GiB` VRAM.
