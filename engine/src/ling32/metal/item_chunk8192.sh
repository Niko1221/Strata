#!/bin/bash
# item_chunk8192.sh: chunk 8192 against 4096 (the launcher's chunk): 5 interleaved pairs of the steady-state prompt reading at an 8K and a 16K prompt, then the engine's resident memory at ctx 131072 with chunk 8192.
# Run on m1002 through l32run.sh (one lock for the whole script).
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
for n in 8192 16384; do
  echo "== prompt $n: chunk 4096 (A) vs chunk 8192 (B)"
  bash $S/ab_flags.sh 5 4096 $n $B "" "--chunk 8192" 2>&1 | grep -E "median|faster|^pair"
done
echo "== memory, ctx 131072, MTP sidecar, chunk 8192"
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
printf 'QUIT\n' | /usr/bin/time -l $B --model $M --ctx 131072 --chunk 8192 --mtp $MT --spec mtp --spec-adaptive --serve 2>&1 >/dev/null | grep -E "rss|maximum resident|peak memory footprint|ERR|error"
