#!/bin/bash
# prefill_ab.sh PAIRS BIN_A BIN_B [extra engine args for both]: prompt reading through the serve path WITH the MTP sidecar (--mtp FILE --spec mtp, ctx 131072, chunk 4096), two binaries interleaved: one process per run,
# 4 different 16K prompts each (the first is the warm-up), median of the other three.  Run through l32run.sh on m1002.
S=$HOME/strata-mac/ling32
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
D=$S/dec
F=$D/s16000_0.txt,$D/s16000_20000.txt,$D/s16000_40000.txt,$D/s16000_60000.txt
PAIRS=$1; A=$2; B=$3; shift 3
a=(); b=()
for i in $(seq 1 $PAIRS); do
  v=$(python3 -I $S/serve_prefill_v1.py $A $F --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-adaptive "$@" 2>&1 | grep MEDIAN | awk '{print $2}')
  echo "pair $i A: $v"; a+=($v)
  v=$(python3 -I $S/serve_prefill_v1.py $B $F --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-adaptive "$@" 2>&1 | grep MEDIAN | awk '{print $2}')
  echo "pair $i B: $v"; b+=($v)
done
echo "A: ${a[*]}"
echo "B: ${b[*]}"
echo "${a[*]}" | tr ' ' '\n' | sort -n | awk '{x[NR]=$1} END {printf "median A %s  ", x[int((NR+1)/2)]}'
echo "${b[*]}" | tr ' ' '\n' | sort -n | awk '{x[NR]=$1} END {printf "median B %s\n", x[int((NR+1)/2)]}'
n=0; for i in $(seq 0 $((PAIRS - 1))); do if awk -v x="${b[$i]}" -v y="${a[$i]}" 'BEGIN {exit !(x > y)}'; then n=$((n + 1)); fi; done
echo "B faster in $n of $PAIRS pairs"
