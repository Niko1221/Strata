#!/bin/bash
# l32run.sh NAME COMMAND...: the m1002 run wrapper: checks the other user's server on port 8080 and the free memory, takes the GPU lock, runs.
#   NEED_GB (default 90): memory the run needs; with a Qwen server answering on 8080 the free memory must cover NEED_GB + 8 GB or the run is refused.
B=$HOME/strata-mac/ling32
export STRATA_METAL_KEEPALIVE_MS=0
name=$1; shift
code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8080/health)
free_gb=$(vm_stat | awk '/page size of/ {ps=$8} /Pages free/ {f=$3} /Pages inactive/ {i=$3} /Pages speculative/ {s=$3} /Pages purgeable/ {p=$3} END {printf "%.1f", (f+i+s+p)*ps/1e9}')
echo "l32run: port 8080 http=$code, available memory ${free_gb} GB, swap $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+M).*/\1/')"
if [ "$code" != "000" ]; then
  need=$(awk -v n="${NEED_GB:-90}" 'BEGIN{print n+8}')
  ok=$(awk -v f="$free_gb" -v n="$need" 'BEGIN{print (f>=n)?1:0}')
  if [ "$ok" != 1 ]; then echo "l32run: a server answers on 8080 and ${free_gb} GB are available, ${need} GB needed: NOT starting"; exit 9; fi
fi
if ! pgrep -u $(id -u) -f l32wd.sh > /dev/null; then (nohup $B/l32wd.sh > /dev/null 2>&1 < /dev/null &); sleep 1; fi
exec $HOME/strata-mac/locks/run_locked.sh "l32-$name" "$@"
