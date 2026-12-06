#!/bin/bash
# gold_bitcmp.sh ONLY_IDS ENV_A ENV_B [engine args...]: (Windows, Git Bash) runs the golden jobs ONLY_IDS on m1002 twice (detached, bg_run3.sh, timeout 1500 s each) with the environment ENV_A (jobs cbA) and ENV_B (jobs cbB), then prints
# the golden_compare table of each and whether the two output folders are byte-identical (cmp of every file).  For changes that must be bit-identical.
ONLY=$1; EA=$2; EB=$3; shift 3; EXTRA="$*"
D=/c/w-ling32-metal/engine/src/ling32/metal
run() {   # name env
  ssh m1002 "S=~/strata-mac/ling32; $2 TMO=1500 bash \$S/bg_run3.sh $1 bash \$S/goldrun.sh $1 $ONLY $EXTRA" > /dev/null
  until ssh -o ConnectTimeout=20 m1002 "grep -qE '^bg-done|^bg-timeout' ~/strata-mac/ling32/logs/bg-$1.log" 2>/dev/null; do sleep 15; done
  ssh m1002 "tail -2 ~/strata-mac/ling32/logs/bg-$1.log" | grep -E "bg-done|bg-timeout"
  bash $D/goldcmp.sh $1 2>&1 | grep -E "^ALL|^long_|^id " | cut -c1-200
}
echo "== A: $EA"; run cbA "$EA"
echo "== B: $EB"; run cbB "$EB"
ssh m1002 'S=~/strata-mac/ling32; n=0; d=0; for f in $(cd $S/out/cbA && find . -type f); do n=$((n+1)); cmp -s $S/out/cbA/$f $S/out/cbB/$f || { d=$((d+1)); echo "differs: $f"; }; done; echo "files $n, different $d"'
