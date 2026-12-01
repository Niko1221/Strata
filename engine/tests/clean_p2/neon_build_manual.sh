#!/bin/bash
# Builds strata_quant (Arm tier, Apple Clang or GCC aarch64) without cmake into $OUT, flags as engine/cmake/backends/quant.cmake gives them.
# usage (from the directory holding engine/):  bash engine/tests/clean_p2/neon_build_manual.sh [outdir] [jobs]
#   CXX=clang++ (default)   NEON_SRC=engine/src/quant/arm/dot_neon.cpp  (replace the tier file: e.g. dot_neon_clean.cpp)
#   ACT_INC_DEFINE="-DSTRATA_ARM_ACT_INC=\"arm_act_clean.inc\""  (see act_neon_inc_select below)
# The library is $OUT/libstrata_quant.a.  Compatible with bash 3.2 (macOS).
set -e
OUT=${1:-qb}
J=${2:-8}
CXX=${CXX:-clang++}
mkdir -p "$OUT"
S=engine/src/quant
INC="-Iengine/include -I$S"
COMMON="-std=c++20 -O2 -DNDEBUG $INC -DSTRATA_QUANT_ARM_TIERS=1 $EXTRA_DEFS"
ARCH="-march=armv8.2-a+dotprod+fp16+i8mm"
if $CXX --version 2>&1 | grep -qi "gcc\|g++"; then TIER="$ARCH -ffp-contract=fast"; REF="-ffp-contract=fast"; else TIER="$ARCH"; REF="-ffp-contract=on"; fi
NEON_SRC=${NEON_SRC:-$S/arm/dot_neon.cpp}
ACT_SRC=${ACT_SRC:-$S/arm/act_neon.cpp}
OBJS=""
: > "$OUT/cmds.txt"
add() {  # file flags
  local f="$1"; shift
  local o="$OUT/$(echo "$f" | tr '/' '_').o"
  OBJS="$OBJS $o"
  if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ -n "$FORCE" ]; then
    echo "$CXX $COMMON $* -c $f -o $o" >> "$OUT/cmds.txt"
  fi
}
add $S/types.cpp ""
add $S/isa.cpp ""
add $S/dispatch.cpp ""
add $S/selfcheck.cpp ""
add $S/sk_codecs.cpp ""
add $S/dot_generic.cpp "-ffp-contract=off"
add $S/act_ref.cpp "$REF"
add $S/dequant.cpp "$REF"
add $NEON_SRC "$TIER"
add $ACT_SRC "$TIER"
for e in $EXTRA_SRCS; do add $e "$TIER"; done
xargs -P "$J" -I{} bash -c '{}' < "$OUT/cmds.txt"
rm -f "$OUT/libstrata_quant.a"
ar rcs "$OUT/libstrata_quant.a" $OBJS 2>/dev/null
echo "built $OUT/libstrata_quant.a ($(echo $OBJS | wc -w) objects) with $CXX"
