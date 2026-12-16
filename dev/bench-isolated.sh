#!/usr/bin/env bash
# Clean benchmark against the already-loaded qualified engine.
# Hermes gateway is a constant background client of port 1234; a shared-server
# benchmark measures both workloads. This pauses it for the duration of the run
# and RESTORES it on exit, even if the benchmark fails.
#
#   dev/bench-isolated.sh                       # 1 run, 4 clients
#   dev/bench-isolated.sh --runs 3 --long
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UNIT=hermes-gateway.service
URL=${STRATA_URL:-http://127.0.0.1:1234}
was_active=0

restore() {
  if [[ "$was_active" == 1 ]]; then
    echo "[isolate] restoring $UNIT"
    systemctl --user start "$UNIT" || echo "[isolate] WARNING: could not restore $UNIT"
  fi
}
trap restore EXIT

if systemctl --user is-active --quiet "$UNIT"; then
  was_active=1
  echo "[isolate] pausing $UNIT for a clean measurement (auto-restore on exit)"
  systemctl --user stop "$UNIT"
fi

# Let requests already in flight finish so slots and the prompt cache settle.
for _ in $(seq 1 45); do
  running=$(curl -sS --max-time 3 "$URL/metrics" | python3 -c 'import json,sys; print(json.load(sys.stdin)["live"]["running"])' 2>/dev/null || echo 1)
  [[ "$running" == 0 ]] && break
  sleep 1
done
echo "[isolate] in-flight requests: $running"

"$REPO/dev/bench-live.sh" "$@"
