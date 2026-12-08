#!/bin/bash
# Start the Control's OWN server (serve/server.py --engine strata) of a source tree with an engine package and a UD / GSQ build, send real OpenAI-route chat requests, stop it, say what happened.
# usage: control_run.sh <label> <src tree> <engine package dir> <ud|gsq> <plain|mtp|dflash2|auto> <data name> <results dir> <port>
set -uo pipefail
LABEL=$1; SRC=$2; PKG=$3; KIND=$4; VARIANT=$5; DATA=$6; RES=$7; PORT=$8
CACHE="$HOME/strata-ci-cache"; PY="$CACHE/venv/bin/python"
OUT="$RES/control-$(echo "$LABEL" | tr -c 'A-Za-z0-9_-' '_')"; mkdir -p "$OUT"
export STRATA_SRC="$SRC" STRATA_CI_CACHE="$CACHE" STRATA_DATA_NAME="$DATA" ONEAPI_DEVICE_SELECTOR=level_zero:gpu
"$PY" "$(dirname "$0")/control_cfg.py" "$KIND" "$VARIANT" "$PKG" "$OUT/cfg.json" "$PORT" || { echo "RESULT FAIL [$LABEL] no config"; exit 1; }
HOMEBOX="$CACHE/home"; mkdir -p "$HOMEBOX"
env STRATA_HOME="$HOMEBOX" HOME="$HOMEBOX" XDG_DATA_HOME="$HOMEBOX" XDG_CONFIG_HOME="$HOMEBOX" XDG_CACHE_HOME="$HOMEBOX" PYTHONDONTWRITEBYTECODE=1 \
  "$PY" "$SRC/terminal/serve/server.py" --engine strata --config "$OUT/cfg.json" --port "$PORT" --host 127.0.0.1 --offline > "$OUT/server.log" 2>&1 &
SPID=$!
echo "server pid $SPID"
ok=0
for i in $(seq 1 150); do
  kill -0 $SPID 2>/dev/null || break
  code=$(curl -s -o "$OUT/models.json" -w '%{http_code}' --noproxy '*' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)
  h=$(curl -s --noproxy '*' "http://127.0.0.1:$PORT/health" 2>/dev/null | head -c 200)
  case "$h" in *'"status"'*ok*|*ready*) ok=1; break ;; esac
  [ "$code" = 200 ] && grep -q '"id"' "$OUT/models.json" 2>/dev/null && [ -n "$h" ] && { ok=1; break; }
  sleep 6
done
echo "server ready=$ok after about $((i*6)) s; health: $h"
model=$(grep -o '"id": *"[^"]*"' "$OUT/models.json" 2>/dev/null | head -1 | sed 's/.*: *"//; s/"$//')
n=0; answered=0
for q in "What is the capital of France? Answer in one short sentence." "Name three primary colors, comma separated."; do
  n=$((n+1))
  body=$(printf '{"model":"%s","messages":[{"role":"user","content":"%s"}],"max_tokens":48,"temperature":0}' "${model:-qwen4}" "$q")
  t0=$(date +%s.%N)
  curl -s --noproxy '*' --max-time 600 -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$PORT/v1/chat/completions" > "$OUT/chat$n.json" 2> "$OUT/chat$n.err"
  rc=$?; t1=$(date +%s.%N)
  txt=$(grep -o '"content": *"[^"]*"' "$OUT/chat$n.json" | head -1 | cut -c1-200)
  if [ $rc -eq 0 ] && [ -n "$txt" ]; then answered=$((answered+1)); fi
  echo "chat $n rc=$rc in $(echo "$t1 - $t0" | bc 2>/dev/null) s: $txt"
  kill -0 $SPID 2>/dev/null || { echo "server is gone after request $n"; break; }
done
kill -0 $SPID 2>/dev/null && { kill $SPID; wait $SPID 2>/dev/null; } || wait $SPID 2>/dev/null
echo "server exit status $?"
grep -i -E "engine|exit|crash|signal|SIGSEGV|died|drafting" "$OUT/server.log" | head -12 | cut -c1-220
tail -n 3 "$OUT/cfg.engine.log" 2>/dev/null | cut -c1-200
st=FAIL; [ "$answered" = 2 ] && st=PASS
echo "RESULT $st [$LABEL] Control server, $KIND $VARIANT: $answered of 2 chat requests answered (ready=$ok)"
sleep 3
