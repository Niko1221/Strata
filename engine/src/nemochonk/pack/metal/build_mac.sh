#!/bin/bash
# =============================================================================
# engine/src/nemochonk/pack/metal/build_mac.sh
#
# Builds `strata-nemochonk-metal` (Apple Silicon, Metal 3.1+) with the Apple Command Line Tools + Xcode Metal
# toolchain only (no cmake / brew): vendored zstd decoder, the pack reader, the .mm engine, and the metallib.
#   OUT_DIR   (default engine/build-nemochonk-metal/bin)
# Needs the Metal Toolchain component (xcodebuild -downloadComponent MetalToolchain) for `xcrun metal`.
# =============================================================================
set -euo pipefail
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"   # the app's minimum macOS (tools/packaging/binary_deps.py MAC_MIN_OS)

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
ENGINE_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd -P)"
OUT_DIR="${OUT_DIR:-$ENGINE_ROOT/build-nemochonk-metal/bin}"
OBJ_DIR="${OBJ_DIR:-$ENGINE_ROOT/build-nemochonk-metal/obj}"
ZSTD_DIR="$ENGINE_ROOT/third_party/zstd-dec"
NC_SRC="$ENGINE_ROOT/src/nemochonk/pack"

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
        clang -mcpu=apple-m1 -O3 -DZSTD_DISABLE_ASM=1 -DXXH_NAMESPACE=ZSTD_ \
            -I"$ZSTD_DIR" -I"$ZSTD_DIR/common" -I"$ZSTD_DIR/decompress" \
            -c "$src" -o "$obj"
    fi
done

# pack reader (single-file / multi-part .strata v1.2 / v3.1, manifest, expert directory)
READER_OBJ="$OBJ_DIR/nemochonk_file.o"
if [ ! -f "$READER_OBJ" ] || [ "$NC_SRC/nemochonk_file.cpp" -nt "$READER_OBJ" ]; then
    clang++ -mcpu=apple-m1 -std=c++20 -O2 -I"$ENGINE_ROOT/include" -I"$ZSTD_DIR" -c "$NC_SRC/nemochonk_file.cpp" -o "$READER_OBJ"
fi

# #11505: portable CPU Pixtral vision encoder (ncx_pack + ncx_vision_img + ncx_vision_cpu)
NCX_SRC="$ENGINE_ROOT/src/nemochonk/ncx"
STB_DIR="$ENGINE_ROOT/third_party/stb"
VIS_OBJS=()
for vsrc in \
    "$NCX_SRC/ncx_pack.cpp" \
    "$NCX_SRC/ncx_vision_img.cpp" \
    "$NCX_SRC/ncx_vision_cpu.cpp"; do
    vbase="$(basename "$vsrc" .cpp)"
    vobj="$OBJ_DIR/${vbase}.o"
    if [ ! -f "$vobj" ] || [ "$vsrc" -nt "$vobj" ]; then
        clang++ -mcpu=apple-m1 -std=c++20 -O3 -I"$NCX_SRC" -I"$ENGINE_ROOT/include" -I"$ZSTD_DIR" -I"$STB_DIR" \
            -c "$vsrc" -o "$vobj"
    fi
    VIS_OBJS+=("$vobj")
done

# Metal library
xcrun -sdk macosx metal -std=metal4.0 -O2 -fno-fast-math ${NC_METAL_FLAGS:-} -c "$SCRIPT_DIR/nc_kernels.metal" -o "$OBJ_DIR/nc_kernels.air"
xcrun -sdk macosx metallib "$OBJ_DIR/nc_kernels.air" -o "$OUT_DIR/nc_kernels.metallib"

clang++ -mcpu=apple-m1 -std=c++20 -O2 -fobjc-arc -x objective-c++ \
    -Wno-deprecated-declarations \
    -DNEMOCHONK_VERSION="\"$NC_VER\"" \
    -I"$ENGINE_ROOT/include" -I"$SCRIPT_DIR" -I"$NCX_SRC" -I"$ZSTD_DIR" \
    "$SCRIPT_DIR/nc_engine.mm" "$SCRIPT_DIR/nc_vision_metal.mm" \
    -x none "$READER_OBJ" "${VIS_OBJS[@]}" "$OBJ_DIR/zstd/"*.o \
    -framework Metal -framework MetalPerformanceShaders -framework Foundation -lpthread \
    -o "$OUT_DIR/strata-nemochonk-metal"

echo "built: $OUT_DIR/strata-nemochonk-metal (version $NC_VER) + nc_kernels.metallib"
