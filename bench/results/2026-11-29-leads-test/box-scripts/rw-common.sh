#!/bin/sh
# residency wrapper: log page-cache residency of the pack, optionally warm it first, then exec the real engine (same pid)
D=/home/dan/clone-of-d/pancake-box/leads-test
F=/home/dan/clone-of-d/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
REAL=$D/build-cons2/strata
mkdir -p $D/results/packres
TAG=$(date +%H%M%S)-$ARM-$$
LOG=$D/results/packres/$TAG.log
res() { fincore -b -n -o RES $F 2>/dev/null | tr -d ' '; }
mem() { awk '/MemAvailable/{a=$2}/^MemFree/{f=$2}/^Cached/{c=$2}END{printf "avail_kb=%d free_kb=%d cached_kb=%d",a,f,c}' /proc/meminfo; }
echo "$(date +%T) ARM=$ARM before: res_bytes=$(res) $(mem)" >> $LOG
if [ "$WARM" = 1 ]; then
  T0=$(date +%s); nice -n 10 ionice -c3 cat $F > /dev/null; T1=$(date +%s)
  echo "$(date +%T) warmed in $((T1-T0)) s: res_bytes=$(res) $(mem)" >> $LOG
fi
PID=$$
( while kill -0 $PID 2>/dev/null; do echo "$(date +%T) sample: res_bytes=$(res) $(mem)" >> $LOG; sleep 15; done ) > /dev/null 2>&1 &
exec $REAL "$@"
