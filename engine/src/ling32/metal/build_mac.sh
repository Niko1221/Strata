#!/bin/bash
# build_mac.sh (runs on m1002, CLT clang only): builds ~/strata-mac/ling32/bin/ling32-metal from ~/strata-mac/ling32/src/wt
# the MSL kernels are NOT embedded here: they are compiled at run time from --kernels DIR (src/wt/engine/src/ling32/metal)
set -e
H=$HOME/strata-mac/ling32
S=$H/src/wt/engine
O=$H/bin
mkdir -p $O/zstd
CXXF="-std=c++17 -O2 -fobjc-arc -Wno-deprecated-declarations"
INC="-I$S/metal/src -I$S/include -I$S/third_party/zstd-dec"
Z=$S/third_party/zstd-dec
if [ ! -f $O/mtl_rt.o ] || [ $S/metal/src/mtl_rt.mm -nt $O/mtl_rt.o ]; then
  clang++ $CXXF -DSTRATA_GGML_COMMON_DEFAULT='""' -DSTRATA_METAL_KERNELS_DEFAULT='""' $INC -c $S/metal/src/mtl_rt.mm -o $O/mtl_rt.o
fi
for f in $Z/common/debug.c $Z/common/entropy_common.c $Z/common/error_private.c $Z/common/fse_decompress.c $Z/common/zstd_common.c $Z/common/xxhash.c $Z/decompress/huf_decompress.c $Z/decompress/zstd_ddict.c $Z/decompress/zstd_decompress.c $Z/decompress/zstd_decompress_block.c; do
  b=$(basename $f .c)
  if [ ! -f $O/zstd/$b.o ] || [ $f -nt $O/zstd/$b.o ]; then clang -O2 -DZSTD_DISABLE_ASM=1 -DXXH_NAMESPACE=ZSTD_ -I$Z -I$Z/common -I$Z/decompress -c $f -o $O/zstd/$b.o; fi
done
FW="-framework Metal -framework Foundation"
M=$S/src/ling32/metal
# the MSL sources are embedded in the binary (the CLT have no offline metal compiler: they are compiled at run time); --kernels DIR still overrides
mkdir -p $O/gen
python3 $M/embed_metal.py $O/gen/l32_embedded.inc $M/ling32_core.metal $M/ling32_decode.metal $M/ling32_attn.metal $M/ling32_mtp.metal $M/ling32_mpp.metal $M/ling32_vision.metal
INC="$INC -DL32_EMBED -I$O/gen"
LV=$(python3 "$S/../tools/packaging/ling32/engine_version.py") || exit 1     # the shared engine version: no literal in the sources
clang++ $CXXF $INC -DLING32_VERSION="\"$LV\"" -I$Z $M/ling32_metal_main.cpp $S/src/ling32/ling32_file.cpp $S/src/ling32/ling32_gguf.cpp $S/src/ling32/ling32_vision.cpp $S/src/artifact/strata_reader.cpp $S/src/quant/dequant.cpp $S/src/quant/types.cpp $O/zstd/*.o $O/mtl_rt.o $FW -lpthread -o $O/ling32-metal
echo build done
