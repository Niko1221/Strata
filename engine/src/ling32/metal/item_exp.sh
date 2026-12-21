#!/bin/bash
# item_exp.sh: expanded-form MLA prefill attention (new binary) against the previous binary (absorbed form only), 5 interleaved pairs of the steady-state prompt reading at an 8K, a 16K and a 4K prompt, chunk 4096 (the launcher's).
# Run through bg_run3.sh on m1002.  BIN_A = ling32-metal.prev11 (before), BIN_B = ling32-metal.
S=$HOME/strata-mac/ling32
for n in 8192 16384 4096; do
  echo "== prompt $n, chunk 4096: before (A) vs expanded-form attention (B)"
  bash $S/ab_prefill.sh 5 4096 $n $S/bin/ling32-metal.prev11 $S/bin/ling32-metal 2>&1 | grep -E "^pair|median|faster" | cut -c1-60
done
