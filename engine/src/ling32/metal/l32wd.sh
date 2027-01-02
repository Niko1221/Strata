#!/bin/bash
# l32wd.sh: watchdog for OUR ling32-metal process on m1002.  Polls every 2 s; stops when logs/wd.stop exists.
#   kills (SIGTERM, then SIGKILL after 60 s) our engine when its footprint exceeds FP_LIMIT_GB (default 95, decimal GB) or when swap used grows
#   by more than SWAP_LIMIT_MB (default 4096) over the value at start.  The other user's Qwen server on port 8080 is only reported, never touched.
B=$HOME/strata-mac/ling32
LOG=$B/logs/wd.log
FP_LIMIT_GB=${FP_LIMIT_GB:-95}
SWAP_LIMIT_MB=${SWAP_LIMIT_MB:-4096}
swap_used_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
base_swap=$(swap_used_mb)
rm -f $B/logs/wd.stop
echo "$(date +%T) watchdog start, swap base ${base_swap} MB, footprint limit ${FP_LIMIT_GB} GB, swap limit +${SWAP_LIMIT_MB} MB" >> $LOG
n=0
while [ ! -f $B/logs/wd.stop ]; do
  pid=$(pgrep -u $(id -u) -x ling32-metal | head -1)
  sw=$(swap_used_mb)
  grow=$(awk -v a="$sw" -v b="$base_swap" 'BEGIN{printf "%d", a-b}')
  if [ -n "$pid" ]; then
    fp=$(footprint -p $pid 2>/dev/null | grep -i -m1 "Footprint:" | sed -E 's/.*Footprint: *([0-9.]+) *([KMG]B).*/\1 \2/')
    fpgb=$(echo "$fp" | awk '{v=$1; u=$2; if(u=="KB")v=v/1e6; else if(u=="MB")v=v/1e3; printf "%.1f", v}')
    rss=$(ps -o rss= -p $pid | awk '{printf "%.1f", $1/1048576}')
    n=$((n+1))
    if [ $((n % 15)) = 1 ]; then echo "$(date +%T) pid $pid footprint ${fp} (${fpgb} GB) rss ${rss} GiB swap +${grow} MB" >> $LOG; fi
    over=$(awk -v f="${fpgb:-0}" -v l="$FP_LIMIT_GB" 'BEGIN{print (f>l)?1:0}')
    if [ "$over" = 1 ] || [ "$grow" -gt "$SWAP_LIMIT_MB" ]; then
      echo "$(date +%T) KILL pid $pid: footprint ${fpgb} GB (limit ${FP_LIMIT_GB}), swap +${grow} MB (limit ${SWAP_LIMIT_MB})" >> $LOG
      kill -TERM $pid
      sleep 60
      kill -0 $pid 2>/dev/null && kill -KILL $pid
    fi
  fi
  sleep 2
done
echo "$(date +%T) watchdog stop" >> $LOG
