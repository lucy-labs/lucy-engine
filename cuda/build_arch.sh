#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ARCH="${1:-sm_70}"
DDIO="${2:-0}"

mkdir -p "$SCRIPT_DIR/build"

EXTRA_FLAGS=()
case "$ARCH" in
  sm_60)
    EXTRA_FLAGS+=(-DLUCY_TARGET_SM60=1 -DLUCY_NO_WMMA=1 -DLUCY_PCIE_DDIO=1 -allow-unsupported-compiler)
    ;;
  sm_61)
    EXTRA_FLAGS+=(-DLUCY_TARGET_SM61=1 -DLUCY_NO_WMMA=1 -DLUCY_PCIE_DDIO=1 -allow-unsupported-compiler)
    ;;
  sm_70|sm_75|sm_80|sm_86|sm_87|sm_89|sm_90)
    if [[ "$DDIO" == "1" ]]; then
      EXTRA_FLAGS+=(-DLUCY_PCIE_DDIO=1)
    fi
    ;;
  *)
    echo "Unsupported CUDA architecture: $ARCH" >&2
    echo "Supported: sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_87 sm_89 sm_90" >&2
    exit 1
    ;;
esac

echo "[Lucy CUDA] Compiling libv100_sm70.so for -arch=$ARCH ${EXTRA_FLAGS[*]:-}"
nvcc -O3 -arch="$ARCH" "${EXTRA_FLAGS[@]}" -Xcompiler -fPIC -shared \
  -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
  "$SCRIPT_DIR/src/v100_sm70_kernels.cu" \
  -o "$SCRIPT_DIR/build/libv100_sm70.so" \
  -lcublas -lcuda
echo "Built $SCRIPT_DIR/build/libv100_sm70.so ($ARCH, ddio=$DDIO)"
