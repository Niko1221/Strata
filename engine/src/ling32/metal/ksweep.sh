#!/bin/bash
# ksweep.sh: MTP draft count K on two text types through the serve path (launcher settings: ctx 131072, chunk 4096, greedy): adaptive K (the default) and fixed K = 1, 2, 3.
#   chat / code set: golden prompts (code_1, code_4, chat_3, chat_1, prose_1, json_3, tool_1), 256 new tokens each, one prompt after the other in one process; the SET line is tokens / decode time over all of them
#   documents: the first 4,000 tokens of the project's docs (dec/ids_4000.txt), 128 new tokens
# Run on m1002 through l32run.sh.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
D=$S/dec
CC=$D/g_code_1.txt,$D/g_code_4.txt,$D/g_chat_3.txt,$D/g_chat_1.txt,$D/g_prose_1.txt,$D/g_json_3.txt,$D/g_tool_1.txt
for cfg in "adaptive" "--spec-k 1" "--spec-k 2" "--spec-k 3"; do
  if [ "$cfg" = adaptive ]; then kf=""; else kf="$cfg"; fi
  echo "==== K: $cfg  -- chat / code set, 256 tokens"
  python3 -I $S/serve_multi_v1.py $B 256 $CC --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-adaptive $kf 2>&1
  echo "==== K: $cfg  -- documents 4K, 128 tokens"
  python3 -I $S/serve_multi_v1.py $B 128 $D/ids_4000.txt --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-adaptive $kf 2>&1
done
