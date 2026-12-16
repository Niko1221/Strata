#!/usr/bin/env bash
# Controlled engine A/B on xwing. One 30 GiB unified-memory pool means only one
# engine at a time: this safely swaps the qualified boot service for a dev
# engine, benchmarks it in isolation, then restores the original state.
#
#   STRATA_FAST=1 dev/ab-engine.sh fast           # gfx1151 opt-in switch set
#   STRATA_EXTRA="--expert-frac 0.85" dev/ab-engine.sh frac85
#   dev/ab-engine.sh baseline                     # same args, no new switches
#
# Optional: STRATA_RUNS (default 1), STRATA_CLIENTS (default 4), STRATA_LONG=1.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LABEL=${1:-arm}
PORT=${STRATA_PORT:-19184}
QUAL=xwing-strata-qwen4.service
HERMES=hermes-gateway.service
DEV_PID=
qual_active=0
hermes_active=0

cleanup() {
  echo "[ab] restoring machine state"
  if [[ -n "$DEV_PID" ]] && kill -0 "$DEV_PID" 2>/dev/null; then
    kill "$DEV_PID" 2>/dev/null || true
    wait "$DEV_PID" 2>/dev/null || true
  fi
  if [[ "$qual_active" == 1 ]]; then
    systemctl --user start "$QUAL" || echo "[ab] WARNING: could not restore $QUAL"
    for _ in $(seq 1 60); do
      curl -fsS --max-time 3 http://127.0.0.1:1234/health >/dev/null 2>&1 && break
      sleep 1
    done
  fi
  if [[ "$hermes_active" == 1 ]]; then
    systemctl --user start "$HERMES" || echo "[ab] WARNING: could not restore $HERMES"
  fi
}
trap cleanup EXIT

systemctl --user is-active --quiet "$HERMES" && hermes_active=1
systemctl --user is-active --quiet "$QUAL" && qual_active=1

echo "[ab] pausing $HERMES and $QUAL for arm '$LABEL'"
[[ "$hermes_active" == 1 ]] && systemctl --user stop "$HERMES"
[[ "$qual_active" == 1 ]] && systemctl --user stop "$QUAL"

"$REPO/dev/serve-dev.sh" > "$REPO/dev/ab-${LABEL}-engine.log" 2>&1 &
DEV_PID=$!
echo "[ab] dev engine pid $DEV_PID, waiting for port $PORT"
ready=0
for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("loaded") else 1)' 2>/dev/null; then
    ready=1; break
  fi
  kill -0 "$DEV_PID" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "[ab] dev engine did not become ready; last log lines:"
  tail -20 "$REPO/dev/ab-${LABEL}-engine.log"
  exit 1
fi

STRATA_URL="http://127.0.0.1:$PORT" "$REPO/dev/bench-live.sh" \
  --runs "${STRATA_RUNS:-1}" --clients "${STRATA_CLIENTS:-4}" \
  $([[ "${STRATA_LONG:-0}" == 1 ]] && echo --long) | tee "$REPO/dev/ab-${LABEL}-bench.log"
