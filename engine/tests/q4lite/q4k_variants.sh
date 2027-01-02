#!/bin/bash
# q4lite KEXP: build the bench with several compile-time variants of q4_moe.cu and print the N=1 / wide lines of each.  Usage: q4k_variants.sh <file.strata> <arch> "<flags1>" "<flags2>" ...
set -e
here="$(cd "$(dirname "$0")/../.." && pwd)"
file="$1"; arch="$2"; shift 2
i=0
for fl in "$@"; do
  i=$((i+1))
  bd="$here/build-v$i-$$"
  bash "$here/tests/q4lite/q4k_build.sh" "$arch" "$bd" "$fl" > "$bd.log" 2>&1 || { echo "variant $i [$fl] build failed"; tail -20 "$bd.log"; continue; }
  echo "=== variant $i [$fl]"
  "$bd/q4_moe_bench" "$file" 400 96 | grep -E "code pair|N= 1 |N= 8w|device|prefill"
done
