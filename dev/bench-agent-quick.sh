#!/usr/bin/env bash
# Quick agent benchmark against the dev engine 0.1.77 abliterated model only.
#
#   dev/bench-agent-quick.sh                          # 1 run per case/mode
#   STRATA_RUNS=3 dev/bench-agent-quick.sh            # statistical confidence
#   STRATA_MAX_RETRIES=5 dev/bench-agent-quick.sh     # retry fleet-pressure holds
#   STRATA_VALIDATE=1 dev/bench-agent-quick.sh        # dry-run: check configs only
#   STRATA_LAUNCH=1 dev/bench-agent-quick.sh          # auto-launch dev engine if not running
#   STRATA_PLAN=1 dev/bench-agent-quick.sh            # show execution plan, don't run
#
# Consolidates inference around the abliterated Qwen4-35B-A3B-Compact model
# (SC117/Qwen4-35B-A3B-abliterated-Strata) for the dev engine.
#
# Does NOT touch the qualified service or Hermes gateway — use it for fast
# iteration on the abliterated model while the live service keeps running.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_RUNS="${STRATA_RUNS:-1}"
STRATA_MAX_RETRIES="${STRATA_MAX_RETRIES:-0}"
STRATA_VALIDATE="${STRATA_VALIDATE:-0}"
STRATA_LAUNCH="${STRATA_LAUNCH:-0}"
STRATA_PLAN="${STRATA_PLAN:-0}"
STRATA_POWER="${STRATA_POWER:-0}"
STRATA_AUTOTUNE="${STRATA_AUTOTUNE:-0}"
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
DEV_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"

# --- shared library ----------------------------------------------------------

source "$REPO/dev/bench-lib.sh"

# --- state -------------------------------------------------------------------

DEV_PID=""       # PID of dev engine we launched (if STRATA_LAUNCH=1)
DEV_LAUNCHED=0   # 1 if we started the dev engine

# --- cleanup -----------------------------------------------------------------

cleanup() {
  # Stop the dev engine if we launched it.
  if [[ "$DEV_LAUNCHED" == 1 && -n "$DEV_PID" ]]; then
    echo "[cleanup] stopping dev engine (PID $DEV_PID)"
    kill "$DEV_PID" 2>/dev/null || true
    wait "$DEV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# --- entry -------------------------------------------------------------------

if [[ "$STRATA_VALIDATE" == 1 ]]; then
  validate_config || exit 1
  exit 0
fi

if [[ "$STRATA_PLAN" == 1 ]]; then
  echo "[plan] execution plan (STRATA_RUNS=$STRATA_RUNS, STRATA_MAX_RETRIES=$STRATA_MAX_RETRIES)"
  echo "[plan] modes: $MODES"
  echo "[plan] cases: $CASES"
  echo "[plan] dev model: $DEV_MODEL (abliterated Compact)"
  echo "[plan] dev port: $DEV_PORT"
  total=0
  for mode in $MODES; do
    for case_id in $CASES; do
      total=$((total + 1))
      ctx="no"
      [[ "$mode" != "no_context" ]] && ctx="yes"
      echo "  $mode / $case_id (runs=$STRATA_RUNS, repository_context=$ctx)"
    done
  done
  echo "[plan] $total case-runs total"
  exit 0
fi

if [[ "$STRATA_POWER" == 1 ]]; then
  echo "[power] statistical power analysis (pilot data from $OUTDIR)"
  python3 "$REPO/dev/bench-agent-power.py" \
    --pilot "$OUTDIR/results_"*.jsonl \
    --effect-size 5.0 --alpha 0.05 --power 0.80 \
    --baseline-mean 38.0 --secs-per-run 60 \
    --cases 7 --modes 3 --engines 1 2>/dev/null || \
    echo "   (power analysis needs pilot data — run once with STRATA_RUNS=1 first)"
  exit 0
fi

if [[ "$STRATA_AUTOTUNE" == 1 ]]; then
  echo "[autotune] dev-engine-only auto-tune: pilot → power analysis → re-run with tuned STRATA_RUNS"
  AUTOTUNE_OUTDIR="$OUTDIR/autotune"
  mkdir -p "$AUTOTUNE_OUTDIR"
  # Pilot run with 2 runs per case/mode for variance estimation.
  STRATA_RUNS=2 \
  STRATA_MAX_RETRIES=0 \
  STRATA_OUT="$AUTOTUNE_OUTDIR/pilot" \
    "$REPO/dev/bench-agent-quick.sh" 2>/dev/null || \
    { echo "   autotune pilot run failed"; exit 1; }
  # Power analysis on pilot → recommended STRATA_RUNS.
  POWER_JSON="$AUTOTUNE_OUTDIR/pilot-power.json"
  python3 "$REPO/dev/bench-agent-power.py" \
    --pilot "$AUTOTUNE_OUTDIR/pilot/results_"*.jsonl \
    --effect-size 5.0 --alpha 0.05 --power 0.80 \
    --baseline-mean 38.0 --json > "$POWER_JSON" 2>/dev/null || \
    { echo "   power analysis failed; using STRATA_RUNS=3"; STRATA_RUNS=3; }
  if [[ -f "$POWER_JSON" ]]; then
    STRATA_RUNS=$(python3 -c "import json; d=json.load(open('$POWER_JSON')); print(d.get('n_per_group', 3))")
    echo "   recommended STRATA_RUNS=$STRATA_RUNS"
  fi
  if [[ "$STRATA_RUNS" -lt 1 ]]; then STRATA_RUNS=1; fi
  if [[ "$STRATA_RUNS" -gt 10 ]]; then STRATA_RUNS=10; fi
  echo "   re-running full dev-engine suite with STRATA_RUNS=$STRATA_RUNS"
  STRATA_RUNS="$STRATA_RUNS" \
  STRATA_MAX_RETRIES=0 \
    "$REPO/dev/bench-agent-quick.sh"
  exit $?
fi

# Auto-launch dev engine if not running and STRATA_LAUNCH=1.
if ! curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
  if [[ "$STRATA_LAUNCH" == 1 ]]; then
    echo "==> dev engine not reachable on port $DEV_PORT; launching via serve-fast.sh"
    STRATA_FAST=1 STRATA_PORT="$DEV_PORT" STRATA_CONFIG="$DEV_CONFIG" \
      nohup "$REPO/dev/serve-dev.sh" > "$REPO/dev/serve-dev-quick.out" 2>&1 &
    DEV_PID=$!
    DEV_LAUNCHED=1
    sleep 20
    dev_ready=0
    for i in $(seq 1 30); do
      if curl -sS --max-time 3 http://127.0.0.1:"$DEV_PORT"/v1/models > /dev/null 2>&1; then
        dev_ready=1
        break
      fi
      if ! kill -0 "$DEV_PID" 2>/dev/null; then
        echo "   dev engine process died; see $REPO/dev/serve-dev-quick.out"
        exit 1
      fi
      sleep 5
    done
    if [[ "$dev_ready" != 1 ]]; then
      echo "   dev engine did not become ready on port $DEV_PORT; see $REPO/dev/serve-dev-quick.out"
      exit 1
    fi
  else
    echo "error: dev engine not reachable on port $DEV_PORT"
    echo "   launch it first: STRATA_FAST=1 dev/serve-fast.sh   (defaults to abliterated Compact on port 19184)"
    echo "   or: STRATA_LAUNCH=1 dev/bench-agent-quick.sh   (auto-launch via serve-fast.sh)"
    exit 1
  fi
fi

# Confirm the dev engine actually loaded the abliterated model.
verify_dev_model "$DEV_PORT" "$DEV_MODEL"

completed=0
held=0
total=0

for mode in $MODES; do
  for case_id in $CASES; do
    total=$((total + 1))
    # Resume: skip cases only if ALL runs are already completed.
    if case_already_completed "$OUTDIR/results_${mode}.jsonl" "$case_id" "$mode" "$STRATA_RUNS"; then
      echo "skipped (all $STRATA_RUNS runs completed)"
      completed=$((completed + 1))
      echo "   dev-0.1.77-abliterated / $mode / $case_id = skipped (all runs completed)" >> "$SUMMARY_FILE"
      continue
    fi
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

# --- aggregate results -------------------------------------------------------
echo "==> generating aggregate comparison table"
python3 "$REPO/dev/bench-agent-summary.py" \
  "$OUTDIR/results_"*.jsonl 2>/dev/null || \
  echo "   (summary table could not be generated — results files may not exist yet)"

# --- trend tracking ------------------------------------------------------------
TREND_FILE="$REPO/dev/bench-agent-trend.jsonl"
echo "==> recording trend to $TREND_FILE"
record_trend_from_results "$TREND_FILE" \
  "$OUTDIR/results_"*.jsonl 2>/dev/null || \
  echo "   (trend could not be recorded — results files may not exist yet)"

# --- answer quality scoring ----------------------------------------------------
QUALITY_DATASET="$REPO/benchmarks/strata_graph_eval_v1.jsonl"
echo "==> scoring answer quality against rubrics ($QUALITY_DATASET)"
python3 "$REPO/dev/bench-agent-quality.py" \
  "$OUTDIR/results_"*.jsonl \
  --dataset "$QUALITY_DATASET" 2>/dev/null || \
  echo "   (quality scoring could not be run — results files may not exist yet)"

# --- case health / flakiness check --------------------------------------------
echo "==> checking case health (flakiness / variance)"
python3 "$REPO/dev/bench-agent-health.py" \
  --cv-threshold 15.0 --hold-threshold 25.0 \
  "$OUTDIR/results_"*.jsonl 2>/dev/null || \
  echo "   (health check could not be run — results files may not exist yet)"
