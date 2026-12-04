#!/bin/bash
# route_probe.sh: TIMING PROBE of the decode router kernel (wrong results): plain decode speed (generated tok/s of 128 tokens after a 512-token prompt, ctx 4096) with phases of alflb_route2 skipped
# (bit 1 = group scores, 2 = serial group selection, 4 = the rank loop), interleaved, 3 rounds.  Run through bg_run3.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
run() {   # PROBE LABEL
  v=$(L32_ROUTE_PROBE=$1 $B --model $M --ctx 4096 --chunk 512 --bench-prompt 512 --gen 128 --reps 1 2>&1 | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/\1/')
  echo "$2: $v"
}
for r in 1 2 3; do
  run 0 "baseline"
  run 1 "no group scores"
  run 2 "no group selection"
  run 4 "no rank loop"
  run 7 "none of the three"
done
L32_SKIP_DISP=",alflb_route2," $B --model $M --ctx 4096 --chunk 512 --bench-prompt 512 --gen 128 --reps 1 2>&1 | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/no router dispatch at all: \1/'
