#!/bin/bash
# prefill_sidecar.sh PAIRS: prompt reading through the serve path (launcher settings: ctx 131072, chunk 4096) WITH the MTP sidecar loaded (--mtp FILE --spec mtp) and WITHOUT it, interleaved:
# one process per run, 4 different 16K prompts each (the first is the warm-up), the median of the other three.  Prints one MEDIAN line per process and the medians of the pairs.  Run through l32run.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
D=$S/dec
F=$D/s16000_0.txt,$D/s16000_20000.txt,$D/s16000_40000.txt,$D/s16000_60000.txt
PAIRS=${1:-3}
a=(); b=()
for i in $(seq 1 $PAIRS); do
  v=$(python3 -I $S/serve_prefill_v1.py $B $F --model $M --ctx 131072 --chunk 4096 2>&1 | tee /dev/stderr | grep MEDIAN | awk '{print $2}')
  echo "pair $i plain (no sidecar): $v"
  a+=($v)
  v=$(python3 -I $S/serve_prefill_v1.py $B $F --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-adaptive 2>&1 | tee /dev/stderr | grep MEDIAN | awk '{print $2}')
  echo "pair $i with sidecar: $v"
  b+=($v)
done
echo "plain: ${a[*]}"
echo "sidecar: ${b[*]}"
echo "${a[*]}" | tr ' ' '\n' | sort -n | awk '{x[NR]=$1} END {printf "median plain %s  ", x[int((NR+1)/2)]}'
echo "${b[*]}" | tr ' ' '\n' | sort -n | awk '{x[NR]=$1} END {printf "median sidecar %s\n", x[int((NR+1)/2)]}'
