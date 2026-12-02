#!/bin/bash
# cyc.sh [run args]: (Windows, Git Bash) sync the sources to m1002, build there, deploy the helper scripts, and run `l32run.sh` with the given command line on m1002.
#   cyc.sh                    build only
#   cyc.sh check              compile all kernels / pipelines (no model)
set -e
cd /c/w-ling32-metal
bash engine/src/ling32/metal/sync_mac.sh | tail -1
ssh m1002 'S=~/strata-mac/ling32; cp $S/src/wt/engine/src/ling32/metal/l32wd.sh $S/src/wt/engine/src/ling32/metal/l32run.sh $S/; chmod +x $S/*.sh; L=$HOME/strata-mac/locks; until mkdir $L/heavy.lock 2>/dev/null; do sleep 3; done; echo "l32-build $(date)" > $L/heavy.owner; nice bash $S/src/wt/engine/src/ling32/metal/build_mac.sh 2>&1 | grep -E "error|undefined|done" | head -30; rm -f $L/heavy.owner; rmdir $L/heavy.lock'
if [ "$1" = check ]; then
  ssh m1002 'S=~/strata-mac/ling32; $S/l32run.sh check $S/bin/ling32-metal --model x --check --kernels $S/src/wt/engine/src/ling32/metal 2>&1 | head -80'
fi
