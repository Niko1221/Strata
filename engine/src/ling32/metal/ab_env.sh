#!/bin/bash
# ab_env.sh PAIRS PROMPT BIN "ENV_A" "ENV_B": interleaved A / B of the 1 / 2 / 3 / 4 / 6 / 8-row step times in ms (--bench-rows, after a PROMPT-token prompt, ctx 131072, chunk 4096; the metric is the 1-row step, smaller is faster),
# one binary, two environment settings (e.g. "L32_GEMV_UB=1" and "L32_GEMV_UB=4"; kernels are compiled at run time with the setting).  Call it through l32run.sh (GPU lock) / bg_run3.sh.
PAIRS=$1; TOK=$2; BIN=$3; EA=$4; EB=$5
M=$HOME/strata-mac/ling32/models/Ling-3.2-Air-SQ-96.strata
ra=(); rb=()
for i in $(seq 1 $PAIRS); do
  for w in A B; do
    if [ $w = A ]; then e=$EA; else e=$EB; fi
    out=$(env $e $BIN --model $M --ctx 131072 --chunk 4096 --bench-prompt $TOK --gen 64 --reps 2 --bench-rows 1 2>&1)
    r=$(echo "$out" | grep "^rows" | sed 's/rows \([0-9]*\): \([0-9.]*\) ms.*/\1=\2/' | tr '\n' ' ')
    v=$(echo "$out" | grep "^rows 1:" | sed 's/rows 1: \([0-9.]*\) ms.*/\1/')   # metric: ms of the 1-row step (smaller is faster)
    echo "pair $i $w ($e): 1-row step $v ms; rows $r"
    if [ $w = A ]; then ra+=($v); else rb+=($v); fi
  done
done
echo "A: ${ra[*]}"
echo "B: ${rb[*]}"
echo "${ra[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median A %s  ", a[int((NR+1)/2)]}'
echo "${rb[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median B %s\n", a[int((NR+1)/2)]}'
n=0; for i in $(seq 0 $((PAIRS - 1))); do if awk -v x="${rb[$i]}" -v y="${ra[$i]}" 'BEGIN {exit !(x < y)}'; then n=$((n + 1)); fi; done
echo "B faster in $n of $PAIRS pairs"
