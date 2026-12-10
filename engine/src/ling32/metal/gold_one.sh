#!/bin/bash
# gold_one.sh NAME ONLY_IDS "ENV=VALUE ..." [engine args...]: (Windows, Git Bash) ONE golden series on m1002 as a detached job with a timeout (bg_run3.sh): environment variables for the engine, extra engine arguments; prints the golden_compare table.
#   ONLY_IDS: "short" = the 17 short prompts, or a comma list (long_4k_fp64, long_16k_fp64, ...).
NAME=$1; ONLY=$2; ENVS=$3; shift 3
SHORT=chat_1,chat_2,chat_3,code_1,code_2,code_3,code_4,json_1,json_2,json_3,prose_1,prose_2,prose_3,tool_1,tool_2,tool_3,x_html
[ "$ONLY" = short ] && ONLY=$SHORT
D=/c/w-ling32-metal/engine/src/ling32/metal
ssh m1002 "S=~/strata-mac/ling32; $ENVS TMO=\${TMO:-2400} bash \$S/bg_run3.sh $NAME bash \$S/goldrun.sh $NAME $ONLY $*" > /dev/null
until ssh -o ConnectTimeout=20 m1002 "grep -qE '^bg-done' ~/strata-mac/ling32/logs/bg-$NAME.log" 2>/dev/null; do sleep 15; done
ssh m1002 "tail -1 ~/strata-mac/ling32/logs/bg-$NAME.log"
bash $D/goldcmp.sh $NAME 2>&1 | grep -E "^ALL|^long_|^x_html|^code_1|^tool_1" | cut -c1-200
