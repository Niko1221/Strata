#!/bin/bash
# prof_decode.sh PROMPT CTX [extra args]: the per-dispatch profile of one decode step (N = 1) and of one MLA layer after a PROMPT-token prompt (bench prompt, chunk 4096).  Run through l32run.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
P=$1; C=$2; shift 2
$B --model $M --ctx $C --chunk 4096 --bench-prompt $P --gen 2 --reps 1 --profile "$@" 2>&1 | grep -E "profile decode|^  (mla|kda_step|moe_|alflb|add_rms|embed|gemv|swiglu|rmsnorm|fwht)|^\[layer 5|sum [0-9]+\.[0-9] us" | head -40
