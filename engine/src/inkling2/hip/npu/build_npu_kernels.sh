#!/usr/bin/env bash
# Build XDNA 2 (aie2p, 4-col Strix Point) xclbin + instruction binaries for Inkling-2-Mini NPU offload.
# Usage:
#   NPU_VENV=$HOME/tmp/npu-venv OUT_DIR=$HOME/tmp/ink-npu/gemm ./build_npu_kernels.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NPU_VENV="${NPU_VENV:-$HOME/tmp/npu-venv}"
OUT_DIR="${OUT_DIR:-$HOME/tmp/ink-npu/gemm}"
PY_BIN="$NPU_VENV/bin/python"

if [[ ! -x "$PY_BIN" ]]; then
    echo "error: Python virtualenv not found at $NPU_VENV (set NPU_VENV=...)" >&2
    exit 1
fi

SITE_PKGS="$("$PY_BIN" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
MLIR_AIE_DIR="$SITE_PKGS/mlir_aie"
PEANO_DIR="$SITE_PKGS/llvm-aie"

if [[ ! -d "$MLIR_AIE_DIR" || ! -d "$PEANO_DIR" ]]; then
    echo "error: mlir_aie or llvm-aie not installed in $SITE_PKGS" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
export TMPDIR="${TMPDIR:-$OUT_DIR/.tmp}"
mkdir -p "$TMPDIR"

# Keep site-packages out of PYTHONPATH so aiecc.py resolves mlir_aie cleanly.
export PATH="$NPU_VENV/bin:$MLIR_AIE_DIR/bin:$PEANO_DIR/bin:$PATH"
export PYTHONPATH="$MLIR_AIE_DIR/python"

cd "$OUT_DIR"

echo "[1/4] Compiling AIE2P C++ core kernels with Peano..."
"$PEANO_DIR/bin/clang++" -std=c++20 -O2 --target=aie2p-none-unknown-elf \
    -Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG \
    -I"$MLIR_AIE_DIR/include" \
    -c "$SCRIPT_DIR/mm_i8_32x128_bf16.cc" -o "$OUT_DIR/mm_i8_32x128_bf16.o"

"$PEANO_DIR/bin/clang++" -std=c++20 -O2 --target=aie2p-none-unknown-elf \
    -Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG \
    -I"$MLIR_AIE_DIR/include" \
    -c "$SCRIPT_DIR/mm_w4a8_16x256_bf16.cc" -o "$OUT_DIR/mm_w4a8_16x256_bf16.o"

echo "[2/4] Generating IRON MLIR and patching MemTile B repeat_count..."
"$PY_BIN" "$SCRIPT_DIR/gen_gemm_bf16_32x128.py" 2304 256 > gemm_bf16_32x128_m256_k2304.mlir
sed -E 's/(aie\.objectfifo @inB_mt_c[0-3]\([^)]+\)) : /\1 {repeat_count = 2 : i32} : /g' \
    gemm_bf16_32x128_m256_k2304.mlir > gemm_bf16_32x128_m256_k2304_rc.mlir

"$PY_BIN" "$SCRIPT_DIR/gen_gemm_w4a8_n1024.py" 256 > gemm_w4a8_m256_n1024_k2304.mlir
sed -E 's/(aie\.objectfifo @inB_mt_c[0-3]\([^)]+\)) : /\1 {repeat_count = 4 : i32} : /g' \
    gemm_w4a8_m256_n1024_k2304.mlir > gemm_w4a8_m256_n1024_k2304_rc.mlir

echo "[3/4] Compiling INT8 (M=256, N=512, K=2304) xclbin + insts..."
aiecc.py --peano="$PEANO_DIR" --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --aie-generate-npu-insts \
    --no-compile-host --no-xchesscc --no-xbridge \
    --xclbin-name=gemm_bf16_32x128_m256_k2304.xclbin \
    --npu-insts-name=insts_bf16_32x128_m256_k2304.bin \
    gemm_bf16_32x128_m256_k2304_rc.mlir

echo "[4/4] Compiling W4A8 (M=256, N=1024, K=2304) xclbin + insts..."
aiecc.py --peano="$PEANO_DIR" --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --aie-generate-npu-insts \
    --no-compile-host --no-xchesscc --no-xbridge \
    --xclbin-name=gemm_w4a8_m256_n1024_k2304.xclbin \
    --npu-insts-name=insts_w4a8_m256_n1024_k2304.bin \
    gemm_w4a8_m256_n1024_k2304_rc.mlir

echo "Done. Outputs in $OUT_DIR:"
ls -lh "$OUT_DIR"/gemm_*_m256_*.xclbin "$OUT_DIR"/insts_*_m256_*.bin
