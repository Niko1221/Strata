#!/usr/bin/env bash
# Quick agent benchmark against the dev engine 0.1.77 abliterated model only.
#
#   dev/bench-agent-quick.sh                          # 1 run per case/mode
#   STRATA_RUNS=3 dev/bench-agent-quick.sh            # statistical confidence
#   STRATA_MAX_RETRIES=5 dev/bench-agent-quick.sh     # retry fleet-pressure holds
#   STRATA_VALIDATE=1 dev/bench-agent-quick.sh        # dry-run: check configs only
#
# Assumes the dev engine is already serving on port 19184 (e.g. launched via
#   STRATA_FAST=1 dev/serve-fast.sh
# which defaults to the abliterated Compact model).
#
# Does NOT touch the qualified service or Hermes gateway — use it for fast
# iteration on the abliterated model while the live service keeps running.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_RUNS="${STRATA_RUNS:-1}"
STRATA_MAX_RETRIES="${STRATA_MAX_RETRIES:-0}"
STRATA_VALIDATE="${STRATA_VALIDATE:-0}"
DEV_PORT="${STRATA_PORT:-19184}"
DEV_MODEL="${STRATA_MODEL:-strata/qwen4-35b-a3b-compact-abliterated}"

MODES="${STRATA_MODES:-no_context fixed_context adaptive}"
CASES="${STRATA_CASES:-provider-resolution mcp-tooling gateway-session-routing delegation-routing model-selection negative-control provenance-cardinality}"

OUTDIR="${STRATA_OUT:-$REPO/dev/agent-bench-dev-0177-19184-quick}"
mkdir -p "$OUTDIR"

SUMMARY_FILE="$OUTDIR/bench-agent-quick-summary.txt"
: > "$SUMMARY_FILE"

# Abliterated model file (consolidated inference target for the dev engine).
ABLITERATED_MODEL_FILE="/media/scott/SSD_4TB/strata-bench/models/qwen4-35b-a3b-abliterated-strata/Qwen4-35B-A3B-Compact-abliterated.strata"

# --- helpers -----------------------------------------------------------------

report_model() {
  # Print the model ID reported by a Strata server on a given port, or "".
  curl -sS --max-time 3 "http://127.0.0.1:$1/v1/models" 2>/dev/null \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null || echo ""
}

extract_status() {
  # Parse the final result status from benchmark JSON output.
  python3 -c "
import sys,json
try:
    text=sys.stdin.read().strip()
    if not text:
        print('?'); sys.exit(0)
    d=json.loads(text)
    r=d[-1] if isinstance(d,list) else d
    print(r.get('result',{}).get('status','?'))
except Exception:
    print('?')
" 2>/dev/null || echo "?"
}

# --- validation (dry-run) ----------------------------------------------------

validate_config() {
  local errors=0
  echo "[validate] checking benchmax configuration"

  if [[ ! -f "$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json" ]]; then
    echo "  MISSING dev config: $REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"; errors=$((errors+1))
  else
    echo "  OK   dev config present"
  fi

  if [[ ! -f "$ABLITERATED_MODEL_FILE" ]]; then
    echo "  MISSING abliterated model file: $ABLITERATED_MODEL_FILE"; errors=$((errors+1))
  else
    echo "  OK   abliterated model file: $(basename "$ABLITERATED_MODEL_FILE")"
  fi

  if [[ ! -x /media/scott/data/strata-build-halo/strata-q4-lite ]]; then
    echo "  MISSING dev engine binary: /media/scott/data/strata-build-halo/strata-q4-lite"; errors=$((errors+1))
  else
    echo "  OK   dev engine binary present"
  fi

  if [[ ! -f "$REPO/benchmarks/strata_graph_eval_v1.jsonl" ]]; then
    echo "  MISSING benchmark dataset"; errors=$((errors+1))
  else
    echo "  OK   benchmark dataset present"
  fi

  if [[ ! -x "$REPO/terminal/tools/strata_graph_benchmark.py" ]]; then
    echo "  MISSING benchmark tool"; errors=$((errors+1))
  else
    echo "  OK   benchmark tool present"
  fi

  if [[ "$errors" -gt 0 ]]; then
    echo "[validate] $errors issue(s) found; fix before running benchmarks"
    return 1
  fi
  echo "[validate] all configuration checks passed"
  return 0
}

# --- entry -------------------------------------------------------------------

if [[ "$STRATA_VALIDATE" == 1 ]]; then
  validate_config || exit 1
  exit 0
fi

if ! curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
  echo "error: dev engine not reachable on port $DEV_PORT"
  echo "   launch it first: STRATA_FAST=1 dev/serve-fast.sh   (defaults to abliterated Compact on port 19184)"
  exit 1
fi

# Confirm the dev engine actually loaded the abliterated model.
reported=$(curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models 2>/dev/null \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null || echo "")
if [[ "$reported" != "$DEV_MODEL" ]]; then
  echo "error: dev engine reports model '$reported' but expected '$DEV_MODEL' (abliterated Compact)"
  echo "   Consolidation around the abliterated version requires the correct model loaded."
  echo "   Launch with: STRATA_FAST=1 STRATA_PORT=$DEV_PORT STRATA_CONFIG=dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json dev/serve-dev.sh"
  exit 1
fi
echo "   dev engine on port $DEV_PORT confirmed loaded: $DEV_MODEL"

SUMMARY_FILE="$OUTDIR/bench-agent-quick-summary.txt"
: > "$SUMMARY_FILE"

completed=0
held=0
total=0

for mode in $MODES; do
  for case_id in $CASES; do
    total=$((total + 1))
    # no_context must NOT enable repository context; fixed_context/adaptive MUST.
    CTX_FLAG=""
    if [[ "$mode" != "no_context" ]]; then
      CTX_FLAG="--enable-repository-context"
    fi
    printf "   %-20s / %-30s ... " "$mode" "$case_id"
    out=$(STRATA_RUNS="$STRATA_RUNS" STRATA_MAX_RETRIES="$STRATA_MAX_RETRIES" \
      python3 "$REPO/terminal/tools/strata_graph_benchmark.py" \
        --dataset "$REPO/benchmarks/strata_graph_eval_v1.jsonl" \
        --case-id "$case_id" \
        --mode "$mode" \
        --output "$OUTDIR/results_${mode}.jsonl" \
        --base-url "http://127.0.0.1:$DEV_PORT" \
        --model "$DEV_MODEL" \
        $CTX_FLAG \
        --max-tokens 768 --timeout 120 2>&1) || true
    status=$(echo "$out" | extract_status)
    if [[ "$status" == "completed" ]]; then
      completed=$((completed + 1))
      echo "completed"
    else
      held=$((held + 1))
      echo "held ($status)"
    fi
    echo "   dev-0.1.77-abliterated / $mode / $case_id = $status" >> "$SUMMARY_FILE"
  done
done

echo "   summary: $completed completed / $held held / $total total"
echo "dev-0.1.77-abliterated: completed=$completed held=$held total=$total" >> "$SUMMARY_FILE"
echo "==> done. Results in $OUTDIR/"
echo "==> per-case summary in $SUMMARY_FILE"
cat "$SUMMARY_FILE"
