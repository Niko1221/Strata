#!/bin/bash
# skip_probe.sh: TIMING PROBE for dispatch fusion (the generated tokens are garbage): the plain decode speed (generated tok/s of 128 tokens after a 512-token prompt, ctx 4096) with named dispatches removed from the tape,
# which bounds what fusing those kernels into their neighbours could save (their launch + barrier + own time).  Interleaved: baseline, then each variant, 3 rounds.  Run through bg_run3.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
run() {   # SKIP LABEL
  v=$(L32_SKIP_DISP="$1" $B --model $M --ctx 4096 --chunk 512 --bench-prompt 512 --gen 128 --reps 1 2>&1 | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/\1/')
  echo "$2: $v"
}
for r in 1 2 3; do
  run "" "baseline"
  run ",swiglu_k,fwht128_rows," "no swiglu_k + fwht128_rows"
  run ",moe_act," "no moe_act"
  run ",moe_combine_norm," "no moe_combine_norm"
  run ",alflb_route2," "no alflb_route2"
  run ",add_rmsnorm," "no add_rmsnorm"
done
