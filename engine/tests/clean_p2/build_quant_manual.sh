#!/bin/bash
# Builds strata_quant (x86 tiers, GCC) without cmake into $OUT (default qb/), flags as engine/cmake/backends/quant.cmake gives them.
# usage (from the directory holding engine/):  bash engine/tests/clean_p2/build_quant_manual.sh [outdir] [jobs]
# The library is qb/libstrata_quant.a ; compile extra test programs with:  g++ -std=c++20 -O2 -Iengine/include -Iengine/src/quant prog.cpp qb/libstrata_quant.a
# USE_CLEAN=1 compiles x_clean.cpp instead of x.cpp where it exists (same flags).
# EXTRA_SRCS="file.cpp ..." adds sources (compiled with $EXTRA_FLAGS), FORCE=1 rebuilds everything.
set -e
OUT=${1:-qb}
J=${2:-32}
mkdir -p "$OUT"
S=engine/src/quant
INC="-Iengine/include -I$S"
COMMON="-std=c++20 -O2 -DNDEBUG $INC -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1"
AVX2="-mavx2 -mfma -mf16c -ffp-contract=fast"
AVX="-mavx -mno-avx2 -mno-fma -mno-f16c -ffp-contract=fast"
AVX512="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=fast"
declare -A F
F[$S/dot_generic.cpp]="-ffp-contract=off"
F[$S/act_ref.cpp]="-ffp-contract=off"
F[$S/x86/dot_avx2.cpp]="$AVX2 $D2X"
F[$S/x86/act_avx2.cpp]="$AVX2"
F[$S/x86/dot_avx.cpp]="$AVX"
F[$S/x86/act_avx.cpp]="$AVX"
F[$S/x86/dot_avx512.cpp]="$AVX512"
F[$S/x86/act_avx512.cpp]="$AVX512"
F[$S/sk_codecs_base.cpp]="-ffp-contract=off -mno-avx -mno-avx2 -mno-fma -mno-f16c"
F[$S/x86/sk_codecs_avx2.cpp]="-mavx2 -mfma -mf16c -ffp-contract=off"
F[$S/x86/sk_codecs_avx512.cpp]="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=off"
SRCS="$S/types.cpp $S/isa.cpp $S/dispatch.cpp $S/selfcheck.cpp $S/act_ref.cpp $S/dot_generic.cpp $S/dequant.cpp $S/sk_dispatch.cpp $S/sk_codecs_base.cpp
 $S/x86/dot_avx2.cpp $S/x86/act_avx2.cpp $S/x86/dot_avx.cpp $S/x86/act_avx.cpp $S/x86/dot_avx512.cpp $S/x86/act_avx512.cpp $S/x86/sk_codecs_avx2.cpp $S/x86/sk_codecs_avx512.cpp"
OBJS=""
: > "$OUT/cmds.txt"
for f in $SRCS $EXTRA_SRCS; do
  o="$OUT/$(echo "$f" | tr '/' '_').o"
  OBJS="$OBJS $o"
  fl="${F[$f]}"
  if [ -z "$fl" ] && [ -n "$EXTRA_FLAGS" ]; then fl="$EXTRA_FLAGS"; fi
  if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ "${f%.cpp}_clean.cpp" -nt "$o" ] || [ -n "$FORCE" ]; then
    src="$f"
    if [ -n "$USE_CLEAN" ] && [ -f "${f%.cpp}_clean.cpp" ]; then src="${f%.cpp}_clean.cpp"; fi
    echo "g++ $COMMON $fl -fno-diagnostics-show-caret -c $src -o $o" >> "$OUT/cmds.txt"
  fi
done
xargs -P "$J" -I{} bash -c '{}' < "$OUT/cmds.txt"
rm -f "$OUT/libstrata_quant.a"
ar rcs "$OUT/libstrata_quant.a" $OBJS
echo "built $OUT/libstrata_quant.a ($(echo $OBJS | wc -w) objects)"
