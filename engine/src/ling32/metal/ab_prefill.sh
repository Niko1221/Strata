#!/bin/bash
# ab_prefill.sh PAIRS CHUNK TOKENS BIN_A BIN_B [extra args for both]: interleaved A / B of the steady-state prompt reading (runs 1 and 2 of a process; run 0 pays the compile).
# Prints one line per process and the medians / pairs-faster at the end.  Runs under the GPU lock (call it through l32run.sh).
PAIRS=$1; CH=$2; TOK=$3; A=$4; B=$5; shift 5
M=$HOME/strata-mac/ling32/models/Ling-3.2-Air-SQ-96.strata
ra=(); rb=()
for i in $(seq 1 $PAIRS); do
  for w in A B; do
    if [ $w = A ]; then bin=$A; else bin=$B; fi
    out=$($bin --model $M --ctx $((TOK + 512)) --chunk $CH --bench-prompt $TOK --gen 2 --reps 3 "$@" 2>&1 | grep "^prefill run")
    v=$(echo "$out" | awk '/run 1|run 2/ {gsub("tok/s","",$NF); split($0,a,"= "); s+=a[2]; n++} END {printf "%.1f", s/n}')
    echo "pair $i $w: $v tok/s  ($(echo $out | tr '\n' ' ' | sed 's/prefill run//g' | cut -c1-150))"
    if [ $w = A ]; then ra+=($v); else rb+=($v); fi
  done
done
echo "A: ${ra[*]}"
echo "B: ${rb[*]}"
awk -v a="${ra[*]}" -v b="${rb[*]}" 'BEGIN {na=split(a,x," "); nb=split(b,y," "); faster=0; for(i=1;i<=na;i++) if (y[i]>x[i]) faster++; asort(x); asort(y); printf "median A %.1f, median B %.1f, ratio %.3f, B faster in %d of %d pairs\n", x[int((na+1)/2)], y[int((nb+1)/2)], y[int((nb+1)/2)]/x[int((na+1)/2)], faster, na}'
