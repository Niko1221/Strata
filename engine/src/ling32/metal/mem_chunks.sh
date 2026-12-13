#!/bin/bash
# mem_chunks.sh: resident memory of the engine at ctx 131072 for chunk 1024 / 2048 / 4096 (serve mode with the MTP sidecar, one warm-up forward, then QUIT).  Run through l32run.sh on m1002.
# /usr/bin/time -l prints "maximum resident set size" (bytes) and "peak memory footprint" (bytes).
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
CTX=${CTX:-131072}
for ch in 1024 2048 4096; do
  echo "== ctx $CTX chunk $ch"
  printf 'QUIT\n' | /usr/bin/time -l $B --model $M --ctx $CTX --chunk $ch --mtp $MT --spec mtp --spec-adaptive --serve 2>&1 >/dev/null | grep -E "rss|maximum resident|peak memory footprint|ERR|error"
done
