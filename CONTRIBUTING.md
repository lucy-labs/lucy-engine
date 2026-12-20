# Contributing to Lucy Engine

Contributions of all kinds are welcome — especially **cross-GPU hardware benchmarks**, bug reports, CUDA kernel optimizations (`sm_60` / `sm_70` / `sm_75+`), and new model backends.

## 1. Submitting a Hardware Benchmark PR

The easiest way to help is sharing reproducible measurements on GPUs we do not have in-house (e.g., **V100 PCIe**, **P100**, **P40**, **T4**, **RTX 3090/4090**, **A100**, **H100**):

1. Run `./lucy-engine doctor` to capture driver, GPU compute capability, interconnect, and VRAM.
2. Run `python3 benchmarks/lucy_bench.py --base-url http://127.0.0.1:<port> --model <name> --tracks c1`.
3. Add your row to [docs/community.md](docs/community.md) and open a Pull Request.

## 2. Building & Running Tests

```bash
# CPU-only unit tests (works on any machine without GPUs):
cargo test --manifest-path rust/Cargo.toml --lib

# Full CUDA + Rust build (auto-detects local GPU arch):
./build.sh auto

# CUDA unit tests:
cargo test --manifest-path rust/Cargo.toml --release --features cuda --lib
```

## 3. Guidelines

- **Zero external Rust crates**: `rust/Cargo.toml` intentionally keeps zero third-party dependencies so builds stay fast and self-contained.
- **Verify fidelity before speed**: Any quantization or speculative decoding change must preserve `T=0.0` parity (`0` mismatch) and lossless `T > 0` marginal distribution equivalence.
- **Measurement transparency**: Report end-to-end HTTP/SSE `tok/s`, hardware clocks (stock vs OC), context window, and `0 NaN` / `0 Xid` status.
