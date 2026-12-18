#!/bin/bash
# =============================================================================
# engine/src/nemochonk/metal/build_mac.sh
#
# Builds `strata-nemochonk-metal` for Apple Silicon macOS (M1/M2/M3/M4/M5 Max/Ultra
# UMA) using Apple Command Line Tools clang++ (`-std=c++20 -fobjc-arc -x objective-c++`).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
ENGINE_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
OUT_DIR="${OUT_DIR:-$ENGINE_ROOT/build-nemochonk-metal/bin}"
OBJ_DIR="${OBJ_DIR:-$ENGINE_ROOT/build-nemochonk-metal/obj}"
ZSTD_DIR="$ENGINE_ROOT/third_party/zstd-dec"

mkdir -p "$OUT_DIR" "$OBJ_DIR/zstd"

NC_VER="$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' "$ENGINE_ROOT/CMakeLists.txt" | head -n 1)"
if [ -z "$NC_VER" ]; then
    echo "build_mac.sh: failed to parse shared version from engine/CMakeLists.txt" >&2
    exit 1
fi

for src in \
    "$ZSTD_DIR/common/debug.c" \
    "$ZSTD_DIR/common/entropy_common.c" \
    "$ZSTD_DIR/common/error_private.c" \
    "$ZSTD_DIR/common/fse_decompress.c" \
    "$ZSTD_DIR/common/xxhash.c" \
    "$ZSTD_DIR/common/zstd_common.c" \
    "$ZSTD_DIR/decompress/huf_decompress.c" \
    "$ZSTD_DIR/decompress/zstd_ddict.c" \
    "$ZSTD_DIR/decompress/zstd_decompress.c" \
    "$ZSTD_DIR/decompress/zstd_decompress_block.c"; do
    base="$(basename "$src" .c)"
    obj="$OBJ_DIR/zstd/${base}.o"
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        clang -O3 -DZSTD_DISABLE_ASM=1 -DXXH_NAMESPACE=ZSTD_ \
            -I"$ZSTD_DIR" -I"$ZSTD_DIR/common" -I"$ZSTD_DIR/decompress" \
            -c "$src" -o "$obj"
    fi
done

READER_OBJ="$OBJ_DIR/strata_reader.o"
if [ ! -f "$READER_OBJ" ] || [ "$ENGINE_ROOT/src/artifact/strata_reader.cpp" -nt "$READER_OBJ" ]; then
    clang++ -std=c++20 -O3 -I"$ENGINE_ROOT/include" -I"$ZSTD_DIR" \
        -c "$ENGINE_ROOT/src/artifact/strata_reader.cpp" -o "$READER_OBJ"
fi

clang++ -std=c++20 -O3 -fobjc-arc -x objective-c++ \
    -Wno-deprecated-declarations \
    -DNEMOCHONK_VERSION="\"$NC_VER\"" \
    -I"$ENGINE_ROOT/include" -I"$SCRIPT_DIR" -I"$ZSTD_DIR" \
    "$SCRIPT_DIR/nemochonk_metal_main.cpp" \
    "$READER_OBJ" "$OBJ_DIR/zstd/"*.o \
    -framework Metal -framework Foundation -lpthread \
    -o "$OUT_DIR/strata-nemochonk-metal"

cp -f "$SCRIPT_DIR/"*.metal "$OUT_DIR/"
echo "built: $OUT_DIR/strata-nemochonk-metal (version $NC_VER)"
