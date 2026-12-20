# Qwen3.8-Flash-Next 125B

4-rank sharded **`TP4`** (and single-GPU `96–128GB` Pure-GGUF `TP1`) backend for **Qwen3.8-Flash-Next 125B (`111 GB` FITQ 5.1bpw / AWQ)** with 4-rank sharded batched `DFlash2`, `MTP`, GPU-packed `Paged-Q8` KV pool (`128K–262K`), and Host RAM Prefix Cache.

## Quick Run

```bash
# 4x Tesla V100 32GB NVLink (or PCIe DDIO):
./lucy-engine serve ./models/qwen38-flash-next-awq --gpus 0,1,2,3 --port 18089   --fitq-dir ./models/fn-fitq-5.1bpw --drafter ./models/fn-dflash2-drafter --max-context 131072
```

## Highlights (4× V100 32GB NVLink)

- **`C=1` Avg / Peak**: **`106.2–108.0 tok/s`** avg, **`155.3 tok/s`** peak.
- **Batched `C=16` / `C=32`**: **`623.7 tok/s`** (`C=16` sJSON), **`594.6 tok/s`** (`C=32`).
- **Context**: `128K–262K` with dynamic `Paged-Q8` KV pool + Host RAM Prefix Cache.
