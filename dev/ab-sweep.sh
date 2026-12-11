#!/usr/bin/env bash
# One isolation window, several engine arms. Restores the qualified service and
# Hermes on exit (including on failure), so the machine is never left changed.
#
#   dev/ab-sweep.sh baseline fast
#   dev/ab-sweep.sh baseline fast frac85
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARMS=("${@:-baseline}")
PORT=${STRATA_PORT:-19184}
QUAL=xwing-strata-qwen4.service
HERMES=hermes-gateway.service
DEV_PID=
qual_active=0
hermes_active=0

restore() {
  echo "[sweep] restoring machine state"
  if [[ -n "$DEV_PID" ]] && kill -0 "$DEV_PID" 2>/dev/null; then
    kill "$DEV_PID" 2>/dev/null || true
    wait "$DEV_PID" 2>/dev/null || true
    DEV_PID=
  fi
  if [[ "$qual_active" == 1 ]]; then
    systemctl --user start "$QUAL" || echo "[sweep] WARNING: could not restore $QUAL"
    for _ in $(seq 1 60); do
      curl -fsS --max-time 3 http://127.0.0.1:1234/health >/dev/null 2>&1 && break
      sleep 1
    done
  fi
  if [[ "$hermes_active" == 1 ]]; then
    systemctl --user start "$HERMES" || echo "[sweep] WARNING: could not restore $HERMES"
  fi
}
trap restore EXIT

systemctl --user is-active --quiet "$HERMES" && hermes_active=1
systemctl --user is-active --quiet "$QUAL" && qual_active=1
echo "[sweep] pausing $HERMES and $QUAL"
[[ "$hermes_active" == 1 ]] && systemctl --user stop "$HERMES"
[[ "$qual_active" == 1 ]] && systemctl --user stop "$QUAL"

for arm in "${ARMS[@]}"; do
  fast=0
  extra=""
  case "$arm" in
    baseline) ;;
    fast) fast=1 ;;
    frac85) extra="--expert-frac 0.85" ;;
    kv8v4) extra="--kv k8v4" ;;
    fastkv) fast=1; extra="--kv k8v4" ;;
    nice0) export STRATA_ENGINE_NICE=0 ;;
    fastnice) fast=1; export STRATA_ENGINE_NICE=0 ;;
    parallel2) extra="--parallel 2" ;;
    *) echo "[sweep] unknown arm '$arm'"; exit 2 ;;
  esac
  echo "[sweep] arm '$arm': fast=$fast extra='$extra'"
  STRATA_ARM="$arm" STRATA_FAST="$fast" STRATA_EXTRA="$extra" "$REPO/dev/serve-dev.sh" > "$REPO/dev/ab-${arm}-engine.log" 2>&1 &
  DEV_PID=$!
  ready=0
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("loaded") else 1)' 2>/dev/null; then
      ready=1; break
    fi
    kill -0 "$DEV_PID" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    echo "[sweep] arm '$arm' did not load; last log lines:"
    tail -25 "$REPO/dev/ab-${arm}-engine.log"
    exit 1
  fi

  STRATA_URL="http://127.0.0.1:$PORT" \
  STRATA_OUT="$REPO/docs/bench-results/ab-$arm" \
  STRATA_RUNS="${STRATA_RUNS:-1}" STRATA_CLIENTS="${STRATA_CLIENTS:-4}" \
    "$REPO/dev/bench-live.sh" > "$REPO/dev/ab-${arm}-bench.log" 2>&1
  echo "[sweep] arm '$arm' done: $(grep -E '^  chat decode tok/s|^  4 clients total tok/s' "$REPO/dev/ab-${arm}-bench.log" | tr '\n' ' ')"
  kill "$DEV_PID" 2>/dev/null || true
  wait "$DEV_PID" 2>/dev/null || true
  DEV_PID=
  unset STRATA_ENGINE_NICE
  sleep 2
done
