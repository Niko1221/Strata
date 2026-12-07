#!/bin/bash
# item_bigtile.sh: routed experts with 64-row big tiles (the default --moe-tb 64) against the 16-row tiles only (--moe-tb 0): 5 interleaved pairs of the steady-state prompt reading at an 8K and a 16K prompt, chunk 4096 (the launcher's).
# Run through bg_run3.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
for n in 8192 16384; do
  echo "== prompt $n, chunk 4096: --moe-tb 0 (A) vs big tiles (B)"
  bash $S/ab_flags.sh 5 4096 $n $B "--moe-tb 0" "" 2>&1 | grep -E "median|faster|^pair"
done
