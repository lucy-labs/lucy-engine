# Mistral 5 (`NemoChonk-Nano-95B-A7B`)

Pure-Rust + custom CUDA `TP4` backend for **Mistral 5 Nano Preview (`95B` MoE, `7B` active)** with native **30-layer Pixtral Vision**, **MXFP4 routed experts**, **MTP-3 speculative decoding** (lossless `T=0` & `T>0`), **DeltaProduct linear recurrence**, **DSA Top-2048 sparse attention**, and `C=1..64` continuous batching.

## Checkpoint Download

Lucy Engine loads Mistral's official consolidated safetensors directory directly (`consolidated-*.safetensors`, `params.json`, `tekken.json`) — no conversion step needed:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview
```

## Quick Run

```bash
# 4x Tesla V100 32GB NVLink (16K -> 64 slots, 128K -> 13 slots, 30L Vision auto):
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 16384

# 4x Tesla V100 32GB 128K Long Context + 128 GiB RAM Prefix Cache:
LUCY_NEMOCHONK_PREFIX_CACHE_GB=128   ./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 131072

# 4x Tesla P100 16GB PCIe (auto HOST_EMB=1; 4K -> 28 slots, 8K -> 15 slots):
./lucy-engine serve ./models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095 --max-context 8192
```

## Available Context & Slot Matrix (V100 · P100)

44 physical layers: 32 fixed-state DeltaProduct layers (`6.76 MiB/slot`) + 8 DSA MQA/Indexer layers (`8.53 KiB/token/GPU`).

| Hardware | Context (`--max-context`) | Concurrent Slots (`max_slots`) | Per-Slot KV (per GPU) | Vision Mode (`auto`) | Measured Throughput |
| --- | ---: | ---: | ---: | --- | --- |
| **4× V100 32GB NVLink** | `16K` (`16,384`) | **`64`** | `143 MiB` | `Vram` (`3.11 GiB`, `155.1 ms`) | `C=1`: **`149.95`** (10-dom `178.0`) · `C=64`: **`1,076.40 tok/s`** |
| **4× V100 32GB NVLink** | **`128K` (`131,072`)** | **`13`** (`30.8 GiB/GPU`) | `1.07 GiB` | `Stream` (`0 MiB`, `507.4 ms`) | `33.8K` warm **`533.9 ms`** (`123.6×`), decode **`52.58 tok/s`** |
| **4× P100 16GB PCIe** | `4K` (`4,096`) | **`28`** (`HOST_EMB=1`) | `41 MiB` | `Stream` (`0 MiB`) | `C=1`: `83.36` · **`C=28`: `325.93 tok/s`** |
| **4× P100 16GB PCIe** | `8K` (`8,192`) | **`15`** (`HOST_EMB=1`) | `75 MiB` | `Stream` (`0 MiB`) | `C=1 T=0.7`: `80.13` · **`C=15`: `236.56 tok/s`** |
| **4× P100 16GB PCIe** | `16K` / `32K` / `64K` | `7` / `3` / `1` | `143` / `280` / `553 MiB` | `Stream` (`0 MiB`) | `12.8K` warm **`252.0 ms`** (`145.5×`) |

## Key Flags & Environment Variables

- `--vision auto|vram|stream|off` (`LUCY_NEMOCHONK_VISION_MODE`): switches 30L Pixtral ViT between `Vram` (`155.1 ms`) and zero-VRAM `Stream` (`507.4 ms`, identical `cosine=0.999971`).
- `LUCY_NEMOCHONK_HOST_EMB=1`: moves `tok_embeddings` (`1.50 GiB/GPU`) to pinned host RAM (auto-enabled by `serve` on 16GB GPUs).
- `LUCY_NEMOCHONK_PREFIX_CACHE_GB=<1..128>`: host RAM prefix cache budget per instance.
- `LUCY_NEMOCHONK_MTP=1|0` / `LUCY_NEMOCHONK_GRAPH=1|0` / `LUCY_NEMOCHONK_MAX_SLOTS=<N>`.

See [Precision Report](../precision.md) and [Full Benchmarks](../benchmarks.md).
