#!/bin/bash
# ab_flags.sh PAIRS CHUNK TOKENS BIN "FLAGS_A" "FLAGS_B": interleaved A / B of the steady-state prompt reading of ONE binary with two flag sets (runs 1 and 2 of a process; run 0 pays the compile).
# Prints one line per process and the medians / pairs-faster at the end.  Call it through l32run.sh (GPU lock).  For decode speed set METRIC=gen (generated tok/s of --gen 64).
PAIRS=$1; CH=$2; TOK=$3; BIN=$4; FA=$5; FB=$6
M=$HOME/strata-mac/ling32/models/Ling-3.2-Air-SQ-96.strata
GEN=${GEN:-2}
ra=(); rb=()
for i in $(seq 1 $PAIRS); do
  for w in A B; do
    if [ $w = A ]; then fl=$FA; else fl=$FB; fi
    out=$($BIN --model $M --ctx $((TOK + 512 + GEN)) --chunk $CH --bench-prompt $TOK --gen $GEN --reps 3 $fl 2>&1)
    if [ "${METRIC:-pre}" = gen ]; then
      v=$(echo "$out" | grep "^prefill [0-9]" | sed 's/.*generated [0-9]* tokens in [0-9.]* s (\([0-9.]*\) tok\/s).*/\1/')
    else
      v=$(echo "$out" | grep "^prefill run" | awk '/run 1|run 2/ {split($0,a,"= "); sub(" tok/s","",a[2]); s+=a[2]; n++} END {printf "%.1f", s/n}')
    fi
    echo "pair $i $w ($fl): $v"
    if [ $w = A ]; then ra+=($v); else rb+=($v); fi
  done
done
echo "A: ${ra[*]}"
echo "B: ${rb[*]}"
echo "${ra[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median A %s  ", a[int((NR+1)/2)]}'
echo "${rb[*]}" | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END {printf "median B %s\n", a[int((NR+1)/2)]}'
n=0; for i in $(seq 0 $((PAIRS - 1))); do if awk -v x="${rb[$i]}" -v y="${ra[$i]}" 'BEGIN {exit !(x > y)}'; then n=$((n + 1)); fi; done
echo "B faster in $n of $PAIRS pairs"
