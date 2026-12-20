#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/build"
nvcc -O3 -prec-div=false -prec-sqrt=false -arch=sm_60 -DLUCY_TARGET_SM60=1 -allow-unsupported-compiler -Xcompiler -fPIC -shared \
  -I"$SCRIPT_DIR/include" -I"$SCRIPT_DIR/src" \
  "$SCRIPT_DIR/src/v100_sm70_kernels.cu" \
  -o "$SCRIPT_DIR/build/libv100_sm70.so" \
  -lcublas -lcuda
echo "Built $SCRIPT_DIR/build/libv100_sm70.so (sm_60)"
