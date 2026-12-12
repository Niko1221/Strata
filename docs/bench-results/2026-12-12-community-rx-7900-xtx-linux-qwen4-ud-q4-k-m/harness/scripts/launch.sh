#!/usr/bin/env bash
# Start a run detached from SSH: survives the laptop sleeping or Wi-Fi dropping.
# usage: scripts/launch.sh <run-name> [extra bench.run args, e.g. --phases P03,P05 --rerun]
set -eu
cd "$(dirname "$0")/.."
name="${1:?run name}"; shift || true
mkdir -p results
if pgrep -f "bench.run --run-dir results/" >/dev/null; then echo "a run is already active:"; pgrep -fa bench.run; exit 1; fi
nohup setsid .venv/bin/python -m bench.run --run-dir "results/$name" "$@" > "results/$name.out" 2>&1 < /dev/null &
sleep 3
echo "started pid $(pgrep -f "bench.run --run-dir results/$name" | head -1); log: results/$name/run.log"
