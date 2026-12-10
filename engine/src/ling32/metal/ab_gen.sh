#!/bin/bash
# ab_gen.sh PAIRS CTX PROMPT BIN_A BIN_B [extra args for both]: interleaved A / B of the plain DECODE speed (generated tok/s of --gen 128 after a PROMPT-token prompt, max context CTX) of two binaries.
# Prints one line per process and the medians / pairs-faster at the end.  Call it through l32run.sh (GPU lock).
PAIRS=$1; CTX=$2; TOK=$3; A=$4; B=$5; shift 5
M=$HOME/strata-mac/ling32/models/Ling-3.2-Air-SQ-96.strata
ra=(); rb=()
for i in $(seq 1 $PAIRS); do
  for w in A B; do
    if [ $w = A ]; then bin=$A; else bin=$B; fi
    v=$($bin --model $M --ctx $CTX --chunk 2048 --bench-prompt $TOK --gen 128 --reps 1 "$@" 2>&1 | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/\1/')
    echo "pair $i $w: $v"
    if [ $w = A ]; then ra+=($v); else rb+=($v); fi
  done
done
echo "A: ${ra[*]}"
echo "B: ${rb[*]}"
echo "${ra[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median A %s  ", a[int((NR+1)/2)]}'
echo "${rb[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median B %s\n", a[int((NR+1)/2)]}'
n=0; for i in $(seq 0 $((PAIRS - 1))); do if awk -v x="${rb[$i]}" -v y="${ra[$i]}" 'BEGIN {exit !(x > y)}'; then n=$((n + 1)); fi; done
echo "B faster in $n of $PAIRS pairs"
