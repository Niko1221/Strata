#!/usr/bin/env bash
# Run the full agent-level benchmaxing suite against both engines.
#
#   dev/bench-agent-all.sh                    # live qualified (port 1234) + dev 0.1.77 (port 19184)
#   STRATA_RUNS=3 dev/bench-agent-all.sh      # multi-run statistical confidence
#   STRATA_MAX_RETRIES=5 dev/bench-agent-all.sh   # retry fleet-pressure holds
#   STRATA_ISOLATE=0 dev/bench-agent-all.sh   # don't pause Hermes gateway
#   STRATA_VALIDATE=1 dev/bench-agent-all.sh  # dry-run: check configs only, don't run
#
# Consolidates inference around the abliterated Qwen4-35B-A3B-Compact model
# (SC117/Qwen4-35B-A3B-abliterated-Strata) for the dev engine.
#
# Order matters: the live qualified suite runs FIRST while port 1234 is up,
# then the qualified service is stopped and the dev engine 0.1.77 abliterated
# model is launched on port 19184. Hermes gateway is paused for clean
# measurements and restored on exit (trap).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_RUNS="${STRATA_RUNS:-1}"
STRATA_MAX_RETRIES="${STRATA_MAX_RETRIES:-0}"
STRATA_ISOLATE="${STRATA_ISOLATE:-1}"
STRATA_VALIDATE="${STRATA_VALIDATE:-0}"
QUALIFIED_PORT=1234
DEV_PORT=19184
QUALIFIED_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4.json"
DEV_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"
QUALIFIED_MODEL="strata/qwen4-35b-a3b-compact"
DEV_MODEL="strata/qwen4-35b-a3b-compact-abliterated"

MODES="no_context fixed_context adaptive"
CASES="provider-resolution mcp-tooling gateway-session-routing delegation-routing model-selection negative-control provenance-cardinality"

SUMMARY_FILE="$REPO/dev/bench-agent-all-summary.txt"
: > "$SUMMARY_FILE"

# Abliterated model file (consolidated inference target for the dev engine).
ABLITERATED_MODEL_FILE="/media/scott/SSD_4TB/strata-bench/models/qwen4-35b-a3b-abliterated-strata/Qwen4-35B-A3B-Compact-abliterated.strata"

STANDARD_MODEL_FILE="/home/scott/.local/state/xwing-strata-qwen4-20261207/Qwen4-35B-A3B-Compact.strata"

HERMES_UNIT="hermes-gateway.service"
hermes_was_active=0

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

  if [[ ! -f "$QUALIFIED_CONFIG" ]]; then
    echo "  MISSING qualified config: $QUALIFIED_CONFIG"; errors=$((errors+1))
  else
    echo "  OK   qualified config: $QUALIFIED_CONFIG"
  fi

  if [[ ! -f "$DEV_CONFIG" ]]; then
    echo "  MISSING dev config: $DEV_CONFIG"; errors=$((errors+1))
  else
    echo "  OK   dev config: $DEV_CONFIG"
  fi

  if [[ ! -f "$ABLITERATED_MODEL_FILE" ]]; then
    echo "  MISSING abliterated model file: $ABLITERATED_MODEL_FILE"; errors=$((errors+1))
  else
    echo "  OK   abliterated model file: $(basename "$ABLITERATED_MODEL_FILE")"
  fi

  if [[ -n "$STANDARD_MODEL_FILE" && ! -f "$STANDARD_MODEL_FILE" ]]; then
    echo "  MISSING standard model file: $STANDARD_MODEL_FILE"; errors=$((errors+1))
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

restore() {
  # Restore Hermes gateway if we paused it.
  if [[ "$hermes_was_active" == 1 ]]; then
    echo "[restore] starting $HERMES_UNIT"
    systemctl --user start "$HERMES_UNIT" 2>/dev/null || echo "[restore] WARNING: could not restore $HERMES_UNIT"
  fi
  # Stop any dev engine we launched.
  if [[ -n "${DEV_PID:-}" ]]; then
    kill "$DEV_PID" 2>/dev/null || true
    wait "$DEV_PID" 2>/dev/null || true
  fi
  # Restore the qualified service if we stopped it.
  if [[ "${QUALIFIED_WAS_ACTIVE:-0}" == 1 ]]; then
    echo "[restore] starting xwing-strata-qwen4.service"
    systemctl --user start xwing-strata-qwen4.service 2>/dev/null || echo "[restore] WARNING: could not restart qualified service"
    sleep 5
  fi
}
trap restore EXIT

# --- entry -------------------------------------------------------------------

if [[ "$STRATA_VALIDATE" == 1 ]]; then
  validate_config || exit 1
  exit 0
fi

# --- Phase 0: pause Hermes gateway for clean measurements --------------------
if [[ "$STRATA_ISOLATE" == 1 ]]; then
  if systemctl --user is-active --quiet "$HERMES_UNIT" 2>/dev/null; then
    hermes_was_active=1
    echo "[isolate] pausing $HERMES_UNIT for a clean measurement (auto-restore on exit)"
    systemctl --user stop "$HERMES_UNIT" 2>/dev/null || true
    # Let in-flight requests drain so batch slots settle.
    for _ in $(seq 1 45); do
      running=$(curl -sS --max-time 3 http://127.0.0.1:1234/metrics 2>/dev/null \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["live"]["running"])' 2>/dev/null || echo 1)
      [[ "$running" == 0 ]] && break
      sleep 1
    done
    echo "[isolate] in-flight requests: $running"
  fi
fi

# --- Phase 1: live qualified suite (port 1234 must be up) --------------------
if ! curl -sS --max-time 3 http://127.0.0.1:"$QUALIFIED_PORT"/v1/models > /dev/null 2>&1; then
  echo "error: qualified service not reachable on port $QUALIFIED_PORT; cannot run live suite"
  echo "   start it with: systemctl --user start xwing-strata-qwen4.service"
  exit 1
fi
live_model=$(report_model "$QUALIFIED_PORT")
if [[ "$live_model" != "$QUALIFIED_MODEL" ]]; then
  echo "error: qualified service reports model '$live_model' (expected $QUALIFIED_MODEL)"
  echo "   Cannot compare against live qualified service with wrong model loaded."
  exit 1
fi
echo "   live qualified service on port $QUALIFIED_PORT confirmed: $live_model"
QUALIFIED_WAS_ACTIVE=1

run_suite() {
  local port="$1" outdir="$2" label="$3" model="$4"
  local completed=0 held=0 total=0
  echo "==> $label ($port, model=$model)"
  mkdir -p "$outdir"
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
          --output "$outdir/results_${mode}.jsonl" \
          --base-url "http://127.0.0.1:$port" \
          --model "$model" \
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
      echo "   $label / $mode / $case_id = $status" >> "$SUMMARY_FILE"
    done
  done
  echo "   summary: $completed completed / $held held / $total total"
  echo "$label: completed=$completed held=$held total=$total" >> "$SUMMARY_FILE"
}

run_suite "$QUALIFIED_PORT" "$REPO/dev/agent-bench-live-1234-final" "live qualified 0.1.75.1" "$QUALIFIED_MODEL"

# --- Phase 2: stop qualified service, launch dev engine (abliterated) --------
echo "==> stop qualified service"
QUALIFIED_WAS_ACTIVE=0
systemctl --user stop xwing-strata-qwen4.service 2>/dev/null || true
sleep 3

# Pre-flight: verify the abliterated model file exists before launching.
if [[ ! -f "$ABLITERATED_MODEL_FILE" ]]; then
  echo "error: abliterated model file not found: $ABLITERATED_MODEL_FILE"
  echo "   Cannot consolidate inference around the abliterated version without it."
  exit 1
fi
echo "   abliterated model file present: $(basename "$ABLITERATED_MODEL_FILE")"

echo "==> launch dev engine 0.1.77 (abliterated Compact) via serve-fast.sh"
STRATA_FAST=1 STRATA_PORT="$DEV_PORT" STRATA_CONFIG="$DEV_CONFIG" \
  nohup "$REPO/dev/serve-dev.sh" > "$REPO/dev/serve-dev-agent-all.out" 2>&1 &
DEV_PID=$!
sleep 20

# Wait for dev engine to be ready AND confirm it loaded the abliterated model.
dev_ready=0
for i in $(seq 1 30); do
  if curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
    reported=$(curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models 2>/dev/null \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null || echo "")
    if [[ "$reported" == "$DEV_MODEL" ]]; then
      echo "   dev engine ready on port $DEV_PORT with model $DEV_MODEL"
      dev_ready=1
      break
    else
      echo "   dev engine up but reports model '$reported' (expected $DEV_MODEL); waiting..."
    fi
  fi
  if ! kill -0 "$DEV_PID" 2>/dev/null; then
    echo "   dev engine process died; see $REPO/dev/serve-dev-agent-all.out"
    exit 1
  fi
  sleep 5
done
if [[ "$dev_ready" != 1 ]]; then
  echo "   dev engine did not load the abliterated model on port $DEV_PORT; see $REPO/dev/serve-dev-agent-all.out"
  exit 1
fi

# --- Phase 3: dev engine suite (port 19184) ----------------------------------
run_suite "$DEV_PORT" "$REPO/dev/agent-bench-dev-0177-19184-final" "dev engine 0.1.77 abliterated" "$DEV_MODEL"

echo "==> done. Results in dev/agent-bench-live-1234-final/ and dev/agent-bench-dev-0177-19184-final/"
echo "==> per-case summary in $SUMMARY_FILE"
cat "$SUMMARY_FILE"
