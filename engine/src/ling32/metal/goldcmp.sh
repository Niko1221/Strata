#!/bin/bash
# goldcmp.sh NAME: (Windows, Git Bash) copies ~/strata-mac/ling32/out/NAME from m1002 and prints golden_compare.py's table (the second half of gold.sh, for detached golden runs).
NAME=$1
S=/c/Users/AI-Server/AppData/Local/Temp/claude/9519414f725d5b3e/fefb43ba-7ffa-4412-b7ea-3e4d40b81f04/scratchpad
rm -rf "$S/out/$NAME"; mkdir -p "$S/out"
scp -q -r m1002:strata-mac/ling32/out/$NAME "$S/out/" && /c/Users/AI-Server/miniconda3/python.exe -I /c/w-ling32-metal/engine/tests/ling32/golden_compare.py compare /c/Users/AI-Server/Desktop/Strata/phaseA-tests/ling32/golden "$S/out/$NAME" --json "$S/out/$NAME.json" | grep -v missing
