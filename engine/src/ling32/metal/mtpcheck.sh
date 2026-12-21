#!/bin/bash
# mtpcheck.sh: does the grouped matrix-unit path for the MTP layer's S2 / S3 experts (prefill chunks) change the draft quality?
#  1. acceptance: the same prompts (4K and 16K of project docs, plus the golden code / chat prompts) with a FIXED K = 2, three engines: the new binary (grouped, default), the new binary with --no-mtp-grouped (per-pair kernels),
#     and the binary before the change (ling32-metal.prev9).  Greedy, so the tokens are identical and only the drafts differ.
#  2. numerics: the MTP layer's output rows of the first prefill chunk of a 4K prompt, grouped vs per-pair (L32_MTP_DUMP), compared on the owner PC (cmp_mtp.py).
# Run through l32run.sh on m1002.
S=$HOME/strata-mac/ling32
B=$S/bin/ling32-metal
M=$S/models/Ling-3.2-Air-SQ-96.strata
MT=$S/models/Ling-3.2-Air-MTP.strata
D=$S/dec
F=$D/ids_4000.txt,$D/ids_16000.txt,$D/g_code_1.txt,$D/g_code_4.txt,$D/g_chat_3.txt,$D/g_prose_1.txt
for cfg in "new grouped|$B|" "new --no-mtp-grouped|$B|--no-mtp-grouped" "old binary (prev9)|$S/bin/ling32-metal.prev9|"; do
  name=${cfg%%|*}; rest=${cfg#*|}; bin=${rest%%|*}; fl=${rest#*|}
  echo "==== acceptance, K = 2 fixed: $name"
  python3 -I $S/serve_multi_v1.py $bin 128 $F --model $M --ctx 131072 --chunk 4096 --mtp $MT --spec mtp --spec-k 2 $fl 2>&1
done
echo "==== numerics: dump of the MTP layer output rows, first chunk of the 4K prompt"
for cfg in "grouped|" "pair|--no-mtp-grouped"; do
  nm=${cfg%%|*}; fl=${cfg#*|}
  L32_MTP_DUMP=$S/dec/mtpdump_$nm.bin python3 -I $S/serve_multi_v1.py $B 4 $D/ids_4000.txt --model $M --ctx 8192 --chunk 4096 --mtp $MT --spec mtp --spec-k 2 $fl 2>&1 | tail -1
  ls -l $S/dec/mtpdump_$nm.bin | awk '{print $5, $9}'
done
