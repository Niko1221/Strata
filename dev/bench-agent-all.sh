#!/usr/bin/env bash
# Run the full agent-level benchmaxing suite against both engines.
#
#   dev/bench-agent-all.sh                    # live qualified (port 1234) + dev 0.1.77 (port 19184)
#   STRATA_RUNS=3 dev/bench-agent-all.sh      # multi-run statistical confidence
#   STRATA_MAX_RETRIES=5 dev/bench-agent-all.sh   # retry fleet-pressure holds
#
# Stops the qualified service, launches the dev engine 0.1.77 abliterated model
# via dev/serve-fast.sh, runs the graph benchmark suite (no_context, fixed_context,
# adaptive) against both engines, then restores the qualified service.
#
# Fleet pressure on x1-370 may block fixed_context/adaptive modes on the dev
# engine (strata_resource_admission). Use STRATA_MAX_RETRIES to retry:
#
#   STRATA_MAX_RETRIES=5 dev/bench-agent-all.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_RUNS="${STRATA_RUNS:-1}"
STRATA_MAX_RETRIES="${STRATA_MAX_RETRIES:-0}"
QUALIFIED_PORT=1234
DEV_PORT=19184
QUALIFIED_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4.json"
DEV_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"

MODES="no_context fixed_context adaptive"
CASES="provider-resolution mcp-tooling gateway-session-routing delegation-routing model-selection negative-control provenance-cardinality"

SUMMARY_FILE="$REPO/dev/bench-agent-all-summary.txt"
: > "$SUMMARY_FILE"

echo "==> stop qualified service"
systemctl --user stop xwing-strata-qwen4.service || true
sleep 3

echo "==> launch dev engine 0.1.77 (abliterated Compact) via serve-fast.sh"
STRATA_FAST=1 STRATA_PORT="$DEV_PORT" STRATA_CONFIG="$DEV_CONFIG" \
  nohup "$REPO/dev/serve-dev.sh" > "$REPO/dev/serve-dev-agent-all.out" 2>&1 &
DEV_PID=$!
sleep 20

# Wait for dev engine to be ready
for i in $(seq 1 30); do
  if curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
    echo "   dev engine ready on port $DEV_PORT"
    break
  fi
  if ! kill -0 "$DEV_PID" 2>/dev/null; then
    echo "   dev engine process died; see $REPO/dev/serve-dev-agent-all.out"
    exit 1
  fi
  sleep 5
done
if ! curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
  echo "   dev engine did not become ready; see $REPO/dev/serve-dev-agent-all.out"
  exit 1
fi

run_suite() {
  local port="$1" outdir="$2" label="$3"
  local completed=0 held=0 total=0
  echo "==> $label ($port)"
  mkdir -p "$outdir"
  for mode in $MODES; do
    for case_id in $CASES; do
      total=$((total + 1))
      printf "   %-20s / %-30s ... " "$mode" "$case_id"
      out=$(STRATA_RUNS="$STRATA_RUNS" STRATA_MAX_RETRIES="$STRATA_MAX_RETRIES" \
        python3 "$REPO/terminal/tools/strata_graph_benchmark.py" \
          --dataset "$REPO/benchmarks/strata_graph_eval_v1.jsonl" \
          --case-id "$case_id" \
          --mode "$mode" \
          --output "$outdir/results_${mode}.jsonl" \
          --base-url "http://127.0.0.1:$port" \
          --enable-repository-context \
          --max-tokens 768 --timeout 120 2>&1) || true
      status=$(echo "$out" | python3 -c "import sys,json; d=json.load(sys.stdin.read()); r=d[-1] if isinstance(d,list) else d; print(r.get('result',{}).get('status','?'))" 2>/dev/null || echo "?")
      if [[ "$status" == "completed" ]]; then
        completed=$((completed + 1))
        echo "completed"
      else
        held=$((held + 1))
        echo "held ($status)"
      fi
      echo "   $label / $mode / $case_id = $status" >> "$SUMMARY_FILE"
    done
  done
  echo "   summary: $completed completed / $held held / $total total"
  echo "$label: completed=$completed held=$held total=$total" >> "$SUMMARY_FILE"
}

run_suite "$QUALIFIED_PORT" "$REPO/dev/agent-bench-live-1234-final" "live qualified 0.1.75.1"
run_suite "$DEV_PORT" "$REPO/dev/agent-bench-dev-0177-19184-final" "dev engine 0.1.77 abliterated"

echo "==> stop dev engine"
kill "$DEV_PID" 2>/dev/null || true
wait "$DEV_PID" 2>/dev/null || true

echo "==> restore qualified service"
systemctl --user start xwing-strata-qwen4.service || true
sleep 5

echo "==> done. Results in dev/agent-bench-live-1234-final/ and dev/agent-bench-dev-0177-19184-final/"
echo "==> per-case summary in $SUMMARY_FILE"
cat "$SUMMARY_FILE"
