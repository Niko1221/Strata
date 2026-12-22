#!/bin/bash
# platinum graft rebased onto upstream main v0.2.29+ : build on ROCm 10.1 (bundled clang 24) -> build-rebase-1208
set -euo pipefail
SRC=/home/rpcribari/platinum-7273/rebase-v0229
BUILD=build-rebase-1208
LOG="$SRC/$BUILD.log"
exec >>"$LOG" 2>&1
echo "=== build start $(date)"
docker run --rm --name rebase-build-1208 \
  -v /home/rpcribari:/home/rpcribari \
  -w /home/rpcribari/platinum-7273/rebase-v0229 \
  -e ROCM_PATH=/opt/rocm -e HIP_PATH=/opt/rocm \
  -e LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib/rocm_sysdeps/lib \
  mixa3607/rocm-gfx906:10.1-complete bash -c '
    set -euo pipefail
    apt-get update -qq && apt-get install -y -qq cmake ninja-build build-essential python3-dev libcurl4-openssl-dev >/dev/null
    /opt/rocm/llvm/bin/clang++ --version | head -1
    cmake -S engine -B build-rebase-1208 \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_HIP_GFX906=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DSTRATA_PORTABLE=OFF \
      -DSTRATA_MMQ=ON \
      -DSTRATA_MMQ_KQUANTS=ON \
      -DSTRATA_PREFILL_MMQ=OFF \
      -DSTRATA_BUILD_INKLING=OFF \
      -DSTRATA_BUILD_INKLING2=OFF \
      -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm
    cmake --build build-rebase-1208 -j 48 --target strata
  '
sha256sum "$SRC/$BUILD/strata"
echo "=== build done $(date)"
