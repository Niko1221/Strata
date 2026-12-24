#!/bin/bash
# Build Hy4.1-Flash SYCL runner (strata-hy4-sycl) with Intel oneAPI icpx (Linux x86_64, GLIBC <= 2.35).
# Usage: build_hy4_sycl.sh [fat|bmg|acm] [out_dir]
#   fat (default): Battlemage Xe2 (bmg-g31 B70, bmg-g21 B60/B580) + Alchemist (acm-g10 A770/A750) + SPIR-V JIT
#   bmg:           Battlemage Xe2 AOT (bmg-g31, bmg-g21, spir64)
#   acm:           Alchemist-only AOT (acm-g10, spir64) with SG8 XMX
set -euo pipefail

ARCH_MODE="${1:-fat}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
OUT_DIR="${2:-$REPO_ROOT/build-hy4-sycl-$ARCH_MODE}"

if ! command -v icpx >/dev/null 2>&1; then
    if [ -f "${ONEAPI:-/opt/intel/oneapi}/setvars.sh" ]; then
        set +u
        # shellcheck disable=SC1091
        source "${ONEAPI:-/opt/intel/oneapi}/setvars.sh" >/dev/null 2>&1 || true
        set -u
    fi
fi
command -v icpx >/dev/null 2>&1 || { echo "build_hy4_sycl.sh: icpx not found (source oneAPI setvars.sh)" >&2; exit 2; }

case "$ARCH_MODE" in
    fat) AOT="bmg-g31,bmg-g21,acm-g10,spir64" ;;
    bmg) AOT="bmg-g31,bmg-g21,spir64" ;;
    acm) AOT="acm-g10,spir64" ;;
    *)
        echo "build_hy4_sycl.sh: unknown ARCH_MODE '$ARCH_MODE' (expected fat, bmg, or acm)" >&2
        exit 2
        ;;
esac

echo "== Configuring & Building strata-hy4-sycl (mode=$ARCH_MODE, AOT=$AOT) =="
cmake -S "$SCRIPT_DIR" -B "$OUT_DIR" \
    -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_SYCL_AOT="$AOT" \
    -DSTRATA_SYCL_LINK_JOBS="${STRATA_SYCL_LINK_JOBS:-8}"
cmake --build "$OUT_DIR" -j "${JOBS:-$(nproc)}"
ls -lh "$OUT_DIR/strata-hy4-sycl"
