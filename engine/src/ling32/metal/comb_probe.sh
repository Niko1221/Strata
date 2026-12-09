#!/bin/bash
# comb_probe.sh: TIMING PROBE of moe_combine_norm and add_rmsnorm (wrong results): plain decode speed (generated tok/s of 128 tokens after a 512-token prompt, ctx 4096) with phases skipped
# (bit 1 = the expert sum, 2 = the block reduction, 4 = the output write), interleaved, 3 rounds.  Run through bg_run3.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
run() {   # PROBE LABEL
  v=$(L32_COMB_PROBE=$1 $B --model $M --ctx 4096 --chunk 512 --bench-prompt 512 --gen 128 --reps 1 2>&1 | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/\1/')
  echo "$2: $v"
}
for r in 1 2 3; do
  run 0 "baseline"
  run 1 "no expert sum (combine)"
  run 2 "no reduction (both)"
  run 4 "no output write (both)"
done
