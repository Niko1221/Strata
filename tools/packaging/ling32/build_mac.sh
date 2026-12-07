#!/bin/bash
# Build the macOS (Metal) package of the Ling-3.2-Air engine, strata-ling32, with the Command Line Tools only (clang, no cmake needed).  Local only: nothing is uploaded.
#
#   tools/packaging/ling32/build_mac.sh            # run on the Mac, from a copy of the repository (engine/, tools/, terminal/strata_control/, LICENSE)
#
# The program is built from engine/src/ling32/metal/ling32_metal_main.cpp with the MSL kernel sources embedded (the CLT have no offline Metal compiler: they are compiled at run time),
# for macOS 15.0 and later (the packager refuses a program that needs more).  Mach-O imports are system frameworks only, so nothing is bundled.  The program prints
# `strata-ling32 <version> (metal, build <id>)`.  Mac rules (rules-mac.md): the build takes ~/strata-mac/locks/heavy.lock (mkdir lock, released on exit); nothing here uses the GPU.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd -P)
py=${PYTHON:-python3}
# the ONE version: the shared engine version (engine/CMakeLists.txt, tools/packaging/ling32/engine_version.py); a VERSION in the environment must equal it
ver=$("$py" "$repo/tools/packaging/ling32/engine_version.py") || exit 1
[ -z "${VERSION:-}" ] || [ "$VERSION" = "$ver" ] || { echo "build_mac.sh: VERSION=$VERSION is not the engine version $ver: the version is not taken by hand" >&2; exit 2; }
work=${WORK:-$repo/build-ling32-mac}
out=${OUT:-$repo/out-ling32-mac}
py=${PYTHON:-python3}
id=${BUILD_ID:-"release-$ver-ling32-metal"}
lock=$HOME/strata-mac/locks/heavy.lock
mkdir -p "$HOME/strata-mac/locks"
n=0; until mkdir "$lock" 2>/dev/null; do n=$((n + 1)); [ $n -lt 360 ] || { echo "build_mac.sh: heavy.lock is held (owner: $(cat "$HOME/strata-mac/locks/heavy.owner" 2>/dev/null))" >&2; exit 3; }; sleep 10; done
echo "L32-TERM ling32 package $ver $(date +%F\ %T)" > "$HOME/strata-mac/locks/heavy.owner"
trap 'rmdir "$lock" 2>/dev/null' EXIT

S=$repo/engine
M=$S/src/ling32/metal
Z=$S/third_party/zstd-dec
O=$work
rm -rf "$O"; mkdir -p "$O/zstd" "$O/gen" "$out"
min="-mmacosx-version-min=15.0"
CXXF="-std=c++17 -O2 -fobjc-arc -Wno-deprecated-declarations $min"
INC="-I$S/metal/src -I$S/include -I$Z"
clang++ $CXXF -DSTRATA_GGML_COMMON_DEFAULT='""' -DSTRATA_METAL_KERNELS_DEFAULT='""' $INC -c "$S/metal/src/mtl_rt.mm" -o "$O/mtl_rt.o"
for f in common/debug common/entropy_common common/error_private common/fse_decompress common/zstd_common common/xxhash decompress/huf_decompress decompress/zstd_ddict decompress/zstd_decompress decompress/zstd_decompress_block; do
  clang -O2 $min -DZSTD_DISABLE_ASM=1 -DXXH_NAMESPACE=ZSTD_ -I"$Z" -I"$Z/common" -I"$Z/decompress" -c "$Z/$f.c" -o "$O/zstd/$(basename "$f").o"
done
"$py" "$M/embed_metal.py" "$O/gen/l32_embedded.inc" "$M/ling32_core.metal" "$M/ling32_decode.metal" "$M/ling32_attn.metal" "$M/ling32_mtp.metal" "$M/ling32_mpp.metal" "$M/ling32_vision.metal"
clang++ $CXXF $INC -DL32_EMBED -I"$O/gen" -DLING32_VERSION="\"$ver\"" -DL32_BUILD_ID="\"$id\"" \
    "$M/ling32_metal_main.cpp" "$S/src/ling32/ling32_file.cpp" "$S/src/ling32/ling32_gguf.cpp" "$S/src/ling32/ling32_vision.cpp" "$S/src/artifact/strata_reader.cpp" "$S/src/quant/dequant.cpp" "$S/src/quant/types.cpp" "$O"/zstd/*.o "$O/mtl_rt.o" \
    -framework Metal -framework Foundation -lpthread -o "$O/strata-ling32"

stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-ling32-stage.XXXXXX")
trap 'rm -rf "$stage"; rmdir "$lock" 2>/dev/null' EXIT
cp "$O/strata-ling32" "$stage/"
chmod 755 "$stage/strata-ling32"
echo "{\"version\": \"$ver\", \"source\": \"tools/packaging/ling32/build_mac.sh\", \"backend\": \"metal\", \"shape\": \"ling32\", \"build_id\": \"$id\", \"kernels\": \"embedded\", \"macos_min\": \"15.0\"}" > "$stage/BUILD.json"
mkdir -p "$stage/licenses"
cp "$repo/LICENSE" "$stage/licenses/LICENSE-strata.txt" 2>/dev/null || true
cp "$repo/tools/packaging/ling32/NOTICE-ling32.txt" "$stage/licenses/NOTICE-ling32.txt"
first=$("$stage/strata-ling32" --version | head -n 1)
case "$first" in
  "strata-ling32 $ver "*) echo "build_mac.sh: $first" ;;
  *) echo "build_mac.sh: --version said '$first', not 'strata-ling32 $ver (metal, ...)'" >&2; exit 1 ;;
esac
"$py" "$repo/tools/packaging/package_engine.py" --src "$stage" --backend metal --version "$ver" --out "$out" --arch apple-gpu --platform macos-arm64 \
    --build-id "$id" --shape ling32 --entrypoint strata-ling32 --include 'licenses/*'
for d in "$out"/*/; do
  "$py" "$repo/tools/packaging/ling32/verify_pkg.py" "$d"
  "$py" "$repo/tools/packaging/binary_deps.py" --mac-min-os "$d"
done
echo "built: $out"
