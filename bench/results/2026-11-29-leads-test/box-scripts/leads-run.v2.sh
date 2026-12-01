#!/bin/sh
# leads-run.v1.sh - PC session's lead test of port/v0223-leads on the box (owner order 2026-11-28). Staged and resumable.
# Waits until the box is quiet for 5 min (same busy patterns as the EXL3 waiter), runs nice/ionice, stops for a PAUSE file.
#   pause : touch /home/dan/clone-of-d/pancake-box/leads-test/LEADS_PAUSE   (the running stage is killed, retried when the file is gone)
#   cancel: touch /home/dan/clone-of-d/pancake-box/leads-test/LEADS_CANCEL  (children killed, script exits)
# Stages are read from stages.txt (one line: name|quiet_min|command), finished ones are marked in state/NAME.done.
# It only ever signals its own children. Never edits the checkout of the port session or its builds.
R=/home/dan/clone-of-d/pancake-box/leads-test
S=$R/state; LOG=$R/run.log; STG=$R/stages.txt
mkdir -p "$S" "$R/tmp" "$R/out"
export TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
PAT="[s]trata --serve|[s]trata-|[f]orce_check|[q]uality_gate|[a]btest|[b]ench-|[c]test|[r]eplay_turns|[t]ask_gate|[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[s]erve/server.py|[n]ight_queue|[r]un-queue-us|[w]in-chain|[v]alu_rate|[w]mma_rate|[r]etained_replay|[r]ocprofv3|[h]ipflags-build|[k]res-t9|[c]hain[0-9a-zA-Z]*\.sh|[a]fter-gate|[s]moke\.py|[w]ait_free|[g]ate-attrib|[g]o-when-free|[b]uild\.sh|[e]xl3_kld_check|[e]xl3-run"
is_mine() { p=$1; [ -d "/proc/$p" ] || return 0; while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do [ "$p" = "$$" ] && return 0; [ -d "/proc/$p" ] || return 0; p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " "); [ -n "$p" ] || return 0; done; return 1; }
busy() { for p in $(pgrep -f "$PAT" 2>/dev/null); do is_mine "$p" || return 0; done; return 1; }
cancelled() { [ -e "$R/LEADS_CANCEL" ]; }
paused() { [ -e "$R/LEADS_PAUSE" ]; }
gate() { # block until quiet for $1 minutes and not paused
  q=0; need=${1:-5}
  while :; do
    cancelled && { log "CANCELLED"; exit 0; }
    if paused; then q=0; log "hb PAUSED"
    elif busy; then q=0
    else q=$((q+1)); fi
    [ $q -ge "$need" ] && return 0
    [ $((q % 5)) -eq 0 ] && log "hb waiting load=$(cut -d' ' -f1-3 /proc/loadavg) quiet=$q/$need busy=$(busy && echo 1 || echo 0)"
    sleep 60
  done
}
supervise() { # kill the child group when paused / others become busy; return 99 to retry
  setsid "$@" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 15
    if cancelled; then kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null; log "CANCELLED"; exit 0; fi
    if paused || busy; then
      log "INTERRUPT (pause=$(paused && echo 1 || echo 0) busy=$(busy && echo 1 || echo 0)): killing stage"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 20; kill -KILL -- "-$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 99
    fi
  done
  wait "$pid"; return $?
}
log "RUN-BEGIN pid $$ (waits for a quiet box, 5 min; pause file LEADS_PAUSE, cancel file LEADS_CANCEL)"
while :; do
  cancelled && { log "CANCELLED"; exit 0; }
  next=""
  while IFS='|' read -r nm qm cmd; do
    case "$nm" in ''|'#'*) continue;; esac
    [ -e "$S/$nm.done" ] && continue
    [ -e "$S/$nm.failed" ] && continue
    next="$nm|$qm|$cmd"; break
  done < "$STG"
  [ -z "$next" ] && { log "ALL_STAGES_DONE (waiting for new stages)"; sleep 120; continue; }
  nm=${next%%|*}; rest=${next#*|}; qm=${rest%%|*}; cmd=${rest#*|}
  gate "$qm"
  log "START $nm"
  supervise nice -n 10 ionice -c2 -n7 sh -c "$cmd" >> "$R/out/$nm.log" 2>&1
  rc=$?
  if [ $rc -eq 99 ]; then log "$nm interrupted, will retry"; continue; fi
  if [ $rc -eq 0 ]; then touch "$S/$nm.done"; log "END $nm rc=0"
  else touch "$S/$nm.failed"; log "FAIL $nm rc=$rc (see $R/out/$nm.log); next stages go on"; fi
done
