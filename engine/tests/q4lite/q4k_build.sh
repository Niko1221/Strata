#!/bin/bash
# q4lite KEXP: configure + build the kexp tests (CPU + CUDA) in the tree this script sits in.  Usage: q4k_build.sh <arch list, e.g. 86> [build dir]
set -e
here="$(cd "$(dirname "$0")/../.." && pwd)"
arch="${1:-86}"
bd="${2:-$here/build-q4k}"
cuflags="${3:-}"
export PATH=/usr/local/cuda/bin:$PATH
cmake -S "$here/src/q4lite/kexp_tests" -B "$bd" -DQ4K_CUDA=ON "-DQ4K_CUDA_ARCH=$arch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=${NVCC:-/usr/local/cuda/bin/nvcc} "-DCMAKE_CUDA_FLAGS=$cuflags" > "$bd.cfg.log" 2>&1 || { tail -30 "$bd.cfg.log"; exit 1; }
cmake --build "$bd" -j12 2>&1 | grep -v "^\[" | tail -80
ls -la "$bd"/q4_* | head
