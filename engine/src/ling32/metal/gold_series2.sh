#!/bin/bash
# gold_series.sh TAG [ENV=VALUE ...]: (Windows, Git Bash) runs three golden series on m1002 as DETACHED jobs with a timeout (bg_run3.sh), one after the other, with the given environment variables for the engine, and prints the golden_compare table of each:
#   short (17 prompts), long_4k_fp64, long_16k_fp64 (with the MTP sidecar, --spec mtp, ctx 16600, chunk 2048).
TAG=$1; shift
ENVS="$*"
SHORT=chat_1,chat_2,chat_3,code_1,code_2,code_3,code_4,json_1,json_2,json_3,prose_1,prose_2,prose_3,tool_1,tool_2,tool_3,x_html
MT=/Users/si-user/strata-mac/ling32/models/Ling-3.2-Air-MTP.strata
D=/c/w-ling32-metal/engine/src/ling32/metal
run() {   # name only extra...
  local name=$1 only=$2; shift 2
  ssh m1002 "S=~/strata-mac/ling32; $ENVS TMO=2400 bash \$S/bg_run3.sh $name bash \$S/goldrun.sh $name $only $*" > /dev/null
  until ssh -o ConnectTimeout=20 m1002 "grep -qE '^bg-done|^bg-timeout' ~/strata-mac/ling32/logs/bg-$name.log" 2>/dev/null; do sleep 15; done
  ssh m1002 "tail -2 ~/strata-mac/ling32/logs/bg-$name.log" | grep -E "bg-done|bg-timeout"
  bash $D/goldcmp.sh $name 2>&1 | grep -E "^ALL|^long_|^id " | cut -c1-200
}
if [ -z "$SKIP_SHORT" ]; then echo "== $TAG: short set"; run "${TAG}s" $SHORT; fi
echo "== $TAG: long_4k_fp64"; run "${TAG}l4" long_4k_fp64
echo "== $TAG: long_16k_fp64 + MTP"; run "${TAG}l16" long_16k_fp64 --mtp $MT --spec mtp --ctx 16600 --chunk 2048
