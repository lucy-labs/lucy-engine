#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROFILE="${1:-}"

usage() {
  cat <<'EOF'
Usage: ./build.sh <profile>

Profiles:
  v100-nvlink   Tesla V100 SXM2 (sm_70, NVLink P2P - TP4 / TP4x2)
  v100-pcie     Tesla V100 PCIe (sm_70, PCIe DDIO Zero-Copy - TP2 / TP2x2 / TP2x4)
  p100          Tesla P100 PCIe (sm_60, PCIe DDIO Zero-Copy - TP2 / TP2x2)
EOF
}

case "$PROFILE" in
  v100-nvlink)
    "$ROOT_DIR/cuda/build_sm70.sh"
    ;;
  v100-pcie)
    "$ROOT_DIR/cuda/build_sm70_pcie.sh"
    ;;
  p100)
    "$ROOT_DIR/cuda/build_sm60.sh"
    ;;
  *)
    usage
    exit 1
    ;;
esac

cd "$ROOT_DIR/rust"
RUSTFLAGS="-L native=$ROOT_DIR/cuda/build -C link-arg=-Wl,-rpath,$ROOT_DIR/cuda/build"   cargo build --release --features cuda

echo "Build complete ($PROFILE): $ROOT_DIR/rust/target/release/lucy-engine"
