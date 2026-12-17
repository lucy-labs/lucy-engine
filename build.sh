#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROFILE="${1:-}"
EXTRA_ARG="${2:-}"

usage() {
  cat <<'EOF'
Usage: ./build.sh <profile> [pcie]

Profiles:
  auto          Auto-detect local GPU compute capability & NVLink/PCIe topology
  fatbin        Multi-arch sm_70..sm_90 + compute_90 PTX fatbin (Volta..Hopper+, runtime NVLink/DDIO)
  pascal        Multi-arch sm_60 + sm_61 Pascal fatbin (P100 HFMA2 + P40/1080Ti dp4a, PCIe DDIO)
  v100-nvlink   Tesla V100 SXM2 (sm_70, NVLink P2P - TP1 / TP2 / TP4)
  v100-pcie     Tesla V100 PCIe (sm_70, PCIe DDIO Zero-Copy - TP1 / TP2 / TP4)
  p100          Tesla P100 PCIe (sm_60, native FP16 HFMA2 + PCIe DDIO)
  p40           Tesla P40 / GTX 1080 Ti (sm_61, native dp4a + PCIe DDIO, no WMMA)
  sm75          Turing    (T4 / RTX 20 series, sm_75)
  sm80          Ampere    (A100 / A30, sm_80)
  sm86          Ampere    (RTX 30 / A10 / A40, sm_86)
  sm89          Ada       (RTX 40 / L40 / L4, sm_89)
  sm90          Hopper    (H100 / H200, sm_90)
  sm100         Blackwell (B200 / B100, sm_100)
  sm120         Blackwell (RTX 50 series, sm_120)
  sm121         Blackwell (GB10 Grace Blackwell, sm_121)

Optional second argument:
  pcie          Force PCIe DDIO Zero-Copy AllReduce default (for sm75..sm121)
EOF
}

detect_auto_arch_ddio() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Error: nvidia-smi not found. Specify an explicit profile (e.g. ./build.sh v100-pcie)." >&2
    exit 1
  fi
  local cap gpu_name
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1p' | tr -d '[:space:]')"
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"
  if [[ -z "$cap" ]]; then
    echo "Error: failed to query GPU compute capability from nvidia-smi." >&2
    exit 1
  fi
  local major="${cap%%.*}" minor="${cap#*.}"
  local arch="sm_${major}${minor}"
  case "$arch" in
    sm_60|sm_61|sm_70|sm_75|sm_80|sm_86|sm_87|sm_89|sm_90|sm_100|sm_120|sm_121) ;;
    sm_62) arch="sm_61" ;;
    sm_72) arch="sm_70" ;;
    *)
      if (( major >= 9 )); then
        arch="sm_90"
      else
        echo "Error: unsupported compute capability $cap ($gpu_name)." >&2
        exit 1
      fi
      ;;
  esac
  local ddio=1 topo_out
  if [[ "$arch" != "sm_60" && "$arch" != "sm_61" ]]; then
    topo_out="$(nvidia-smi topo -m 2>/dev/null || true)"
    if [[ "$topo_out" =~ NV[0-9] ]]; then
      ddio=0
    fi
  fi
  echo "[Lucy Auto-Build] GPU: $gpu_name (cc $cap) -> arch=$arch, ddio=$ddio"
  AUTO_ARCH="$arch"
  AUTO_DDIO="$ddio"
}

DDIO_FLAG=0
if [[ "$EXTRA_ARG" == "pcie" || "$EXTRA_ARG" == "ddio" ]]; then
  DDIO_FLAG=1
fi

case "$PROFILE" in
  auto)
    detect_auto_arch_ddio
    "$ROOT_DIR/cuda/build_arch.sh" "$AUTO_ARCH" "$AUTO_DDIO"
    ;;
  fatbin|sm70plus)
    "$ROOT_DIR/cuda/build_fatbin.sh" sm70plus
    ;;
  pascal|sm6x)
    "$ROOT_DIR/cuda/build_fatbin.sh" pascal
    ;;
  v100-nvlink)
    "$ROOT_DIR/cuda/build_arch.sh" sm_70 0
    ;;
  v100-pcie)
    "$ROOT_DIR/cuda/build_arch.sh" sm_70 1
    ;;
  p100)
    "$ROOT_DIR/cuda/build_arch.sh" sm_60 1
    ;;
  p40|sm61|sm_61)
    "$ROOT_DIR/cuda/build_arch.sh" sm_61 1
    ;;
  sm75|sm_75)
    "$ROOT_DIR/cuda/build_arch.sh" sm_75 "$DDIO_FLAG"
    ;;
  sm80|sm_80)
    "$ROOT_DIR/cuda/build_arch.sh" sm_80 "$DDIO_FLAG"
    ;;
  sm86|sm_86)
    "$ROOT_DIR/cuda/build_arch.sh" sm_86 "$DDIO_FLAG"
    ;;
  sm87|sm_87)
    "$ROOT_DIR/cuda/build_arch.sh" sm_87 "$DDIO_FLAG"
    ;;
  sm89|sm_89)
    "$ROOT_DIR/cuda/build_arch.sh" sm_89 "$DDIO_FLAG"
    ;;
  sm90|sm_90)
    "$ROOT_DIR/cuda/build_arch.sh" sm_90 "$DDIO_FLAG"
    ;;
  sm100|sm_100)
    "$ROOT_DIR/cuda/build_arch.sh" sm_100 "$DDIO_FLAG"
    ;;
  sm120|sm_120)
    "$ROOT_DIR/cuda/build_arch.sh" sm_120 "$DDIO_FLAG"
    ;;
  sm121|sm_121)
    "$ROOT_DIR/cuda/build_arch.sh" sm_121 "$DDIO_FLAG"
    ;;
  *)
    usage
    exit 1
    ;;
esac

(cd "$ROOT_DIR/rust" && cargo build --release --features cuda)

echo ""
echo "Build complete ($PROFILE):"
echo "  CUDA library : $ROOT_DIR/cuda/build/libv100_sm70.so"
echo "  Rust binary  : $ROOT_DIR/rust/target/release/lucy-engine"
