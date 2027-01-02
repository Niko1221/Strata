#!/bin/bash
# prof_decode_full.sh: the aggregated profile of ONE decode step (N = 1, every dispatch of the step timed alone in its own command buffer, summed by kernel) at a 512-token and a 16K-token context, chunk 4096.
# Also prints the engine's plain decode speed (generated tok/s of 128 tokens) for the same contexts.  Run through bg_run3.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
for P in 512 16384; do
  echo "=== decode step after a $P-token prompt"
  $B --model $M --ctx $((P + 700)) --chunk 4096 --bench-prompt $P --gen 128 --reps 1 --profile 2>&1 | grep -E "^\[profile decode|^  [a-z_0-9]+ +x[0-9]+|sum of the parts|^prefill [0-9]" | sed 's/.*generated/generated/' | cut -c1-120
done
