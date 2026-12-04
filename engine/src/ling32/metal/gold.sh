#!/bin/bash
# gold.sh NAME ONLY_IDS "extra engine args": (Windows, Git Bash) runs the golden jobs on m1002 (jobs_all.jsonl, the ids in ONLY_IDS) into ~/strata-mac/ling32/out/NAME,
# copies the result back and prints golden_compare.py's table.  The model must be on m1002 (models/Ling-3.2-Air-SQ-96.strata).
NAME=$1
ONLY=$2
EXTRA=$3
S=/c/Users/AI-Server/AppData/Local/Temp/claude/9519414f725d5b3e/fefb43ba-7ffa-4412-b7ea-3e4d40b81f04/scratchpad
ssh m1002 "S=~/strata-mac/ling32; K=\$S/src/wt/engine/src/ling32/metal; rm -rf \$S/out/$NAME; NEED_GB=${NEED_GB:-90} \$S/l32run.sh gold-$NAME \$S/bin/${BIN:-ling32-metal} --model \$S/models/Ling-3.2-Air-SQ-96.strata ${KARGS---kernels \$K} --jobs \$S/jobs/jobs_all.jsonl --out \$S/out/$NAME --only $ONLY $EXTRA 2>&1 | grep -v prefault"
rm -rf "$S/out/$NAME"; mkdir -p "$S/out"
scp -q -r m1002:strata-mac/ling32/out/$NAME "$S/out/" && /c/Users/AI-Server/miniconda3/python.exe -I /c/w-ling32-metal/engine/tests/ling32/golden_compare.py compare /c/Users/AI-Server/Desktop/Strata/phaseA-tests/ling32/golden "$S/out/$NAME" --json "$S/out/$NAME.json" | grep -v missing
