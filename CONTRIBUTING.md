# Contributing to Lucy Engine

Contributions, hardware compatibility reports, and kernel/runtime PRs are welcome.

## Before Opening a Pull Request

1. **Zero external runtime dependencies**: Keep the Rust engine stdlib-only (`rust/Cargo.toml`) so the release binary stays compact and Python-free.
2. **Verify CPU unit tests**:
   ```bash
   cd rust && cargo test --lib
   ```
3. **Verify CUDA build** on your target architecture (`./build.sh auto` or explicit `v100-nvlink`, `p100`, `sm80`, `sm89`, `sm90`, `sm120`, `sm121`).
4. **Benchmark transparency**: For performance changes, include exact GPU model, clocks/power limit, quantization format, and end-to-end OpenAI HTTP/SSE numbers following [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md).
5. **Clean-room code & assets**: Submit only original MIT-compatible code and cleanly attributed assets.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
