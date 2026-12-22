#!/bin/bash
# Step 3: build the Strata engine (CUDA, incremental).
#
#   ./30_build.sh                 # default sm_75 (Tesla T4); CUDAARCHS=80 ./30_build.sh to switch
#   FLAVOR=tests ./30_build.sh    # also builds the xing4 ctest targets and runs ctest -R xing4
#
# Build dir /tmp/xing4-pipeline-build is reused across runs (incremental).
# The binary lands in /data/xing4/pipeline/bin/strata-xing4-<arch>.
set -euo pipefail

REPO="${REPO:-/work/Strata}"
BUILD="${BUILD:-/tmp/xing4-pipeline-build}"
BIN_DIR="${BIN_DIR:-/data/xing4/pipeline/bin}"
ARCH="${CUDAARCHS:-75}"
FLAVOR="${FLAVOR:-release}"

[ -x /usr/local/cuda/bin/nvcc ] || { command -v nvcc >/dev/null || { echo "[build] nvcc not found" >&2; exit 2; }; }
export PATH="/usr/local/cuda/bin:/venv/bin:$PATH"

mkdir -p "$BUILD" "$BIN_DIR"

if [ ! -s "$BUILD/CMakeCache.txt" ]; then
  echo "[build] configuring: arch ${ARCH}-real"
  cmake -S "$REPO/engine" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_BUILD_XING4_0=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${ARCH}-real" \
        -DSTRATA_BUILD_TESTS=ON
else
  echo "[build] reusing build dir: $BUILD"
fi

TARGETS="strata"
[ "$FLAVOR" = "tests" ] && TARGETS="$TARGETS xing4_ihc_cuda_test xing4_moe_gpu_test xing4_layer_gpu_test xing4_iq4_xs_test"

echo "[build] ninja $TARGETS"
ninja -C "$BUILD" $TARGETS

OUT="$BIN_DIR/strata-xing4-sm${ARCH}"
cp "$BUILD/strata" "$OUT"
chmod +x "$OUT"
echo "[build] binary: $OUT ($(du -h "$OUT" | cut -f1))"

if [ "$FLAVOR" = "tests" ]; then
  echo "[build] ctest -R xing4"
  ctest --test-dir "$BUILD" -R xing4 --output-on-failure
fi
