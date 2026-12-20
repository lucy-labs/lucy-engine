#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FAMILY="${1:-sm70plus}"

mkdir -p "$SCRIPT_DIR/build"

GENCODE_FLAGS=()
EXTRA_FLAGS=()

case "$FAMILY" in
  sm70plus|volta-plus|fatbin)
    # Universal Volta -> Hopper+ fatbin with PTX forward-compatibility and runtime NVLink/PCIe DDIO auto-detect.
    GENCODE_FLAGS=(
      -gencode arch=compute_70,code=sm_70
      -gencode arch=compute_75,code=sm_75
      -gencode arch=compute_80,code=sm_80
      -gencode arch=compute_86,code=sm_86
      -gencode arch=compute_89,code=sm_89
      -gencode arch=compute_90,code=sm_90
      -gencode arch=compute_90,code=compute_90
    )
    ;;
  pascal|sm6x)
    # Unified Pascal fatbin: P100 (sm_60 native HFMA2) + P40/1080Ti (sm_61 native dp4a) with runtime CC dispatch.
    GENCODE_FLAGS=(
      -gencode arch=compute_60,code=sm_60
      -gencode arch=compute_61,code=sm_61
    )
    EXTRA_FLAGS=(-DLUCY_TARGET_SM60=1 -DLUCY_NO_WMMA=1 -DLUCY_PCIE_DDIO=1 -allow-unsupported-compiler)
    ;;
  *)
    echo "Unsupported fatbin family: $FAMILY" >&2
    echo "Supported: sm70plus | pascal" >&2
    exit 1
    ;;
esac

echo "[Lucy CUDA Fatbin] Compiling libv100_sm70.so ($FAMILY): ${GENCODE_FLAGS[*]} ${EXTRA_FLAGS[*]:-}"
nvcc -O3 -prec-div=false -prec-sqrt=false "${GENCODE_FLAGS[@]}" "${EXTRA_FLAGS[@]}" -Xcompiler -fPIC -shared \
  -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
  "$SCRIPT_DIR/src/v100_sm70_kernels.cu" \
  -o "$SCRIPT_DIR/build/libv100_sm70.so" \
  -lcublas -lcuda
echo "Built fatbin $SCRIPT_DIR/build/libv100_sm70.so ($FAMILY, $(du -h "$SCRIPT_DIR/build/libv100_sm70.so" | cut -f1))"
