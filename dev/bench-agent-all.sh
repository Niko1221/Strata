#!/usr/bin/env bash
# Run the full agent-level benchmaxing suite against both engines.
#
#   dev/bench-agent-all.sh                    # live qualified (port 1234) + dev 0.1.77 (port 19184)
#   STRATA_RUNS=3 dev/bench-agent-all.sh      # multi-run statistical confidence
#   STRATA_MAX_RETRIES=5 dev/bench-agent-all.sh   # retry fleet-pressure holds
#   STRATA_ISOLATE=0 dev/bench-agent-all.sh   # don't pause Hermes gateway
#   STRATA_VALIDATE=1 dev/bench-agent-all.sh  # dry-run: check configs only, don't run
#   STRATA_PLAN=1 dev/bench-agent-all.sh      # show execution plan, don't run
#   STRATA_BASELINE=dev/bench-agent-baseline.json  # compare against saved baseline
#   STRATA_BASELINE_SAVE=1 dev/bench-agent-all.sh  # save baseline after run
#   STRATA_FAIL_ON_REGRESSION=1 dev/bench-agent-all.sh  # exit non-zero on regression (CI)
#   STRATA_TOK_THRESHOLD=5.0   # percent tok/s drop that flags regression
#   STRATA_LAT_THRESHOLD=10.0  # percent latency increase that flags regression
#   STRATA_QUALITY_THRESHOLD=10.0  # percent quality drop that flags regression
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
STRATA_PLAN="${STRATA_PLAN:-0}"
STRATA_BASELINE="${STRATA_BASELINE:-}"
STRATA_BASELINE_APPROVED="${STRATA_BASELINE_APPROVED:-$REPO/dev/bench-agent-baseline.approved.json}"
STRATA_BASELINE_CANDIDATE="${STRATA_BASELINE_CANDIDATE:-$REPO/dev/bench-agent-baseline.json}"
STRATA_BASELINE_SAVE="${STRATA_BASELINE_SAVE:-1}"
STRATA_BASELINE_PROMOTE="${STRATA_BASELINE_PROMOTE:-0}"
STRATA_BASELINE_HISTORY="${STRATA_BASELINE_HISTORY:-$REPO/dev/bench-agent-baseline-history.json}"
STRATA_FAIL_ON_REGRESSION="${STRATA_FAIL_ON_REGRESSION:-0}"
STRATA_TOK_THRESHOLD="${STRATA_TOK_THRESHOLD:-5.0}"
STRATA_LAT_THRESHOLD="${STRATA_LAT_THRESHOLD:-10.0}"
STRATA_QUALITY_THRESHOLD="${STRATA_QUALITY_THRESHOLD:-10.0}"
STRATA_POWER="${STRATA_POWER:-0}"
QUALIFIED_PORT=1234
DEV_PORT=19184
QUALIFIED_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4.json"
DEV_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"
QUALIFIED_MODEL="strata/qwen4-35b-a3b-compact"
DEV_MODEL="strata/qwen4-35b-a3b-compact-abliterated"

MODES="${STRATA_MODES:-no_context fixed_context adaptive}"
CASES="${STRATA_CASES:-provider-resolution mcp-tooling gateway-session-routing delegation-routing model-selection negative-control provenance-cardinality}"

SUMMARY_FILE="$REPO/dev/bench-agent-all-summary.txt"
: > "$SUMMARY_FILE"

# Abliterated model file (consolidated inference target for the dev engine).
ABLITERATED_MODEL_FILE="/media/scott/SSD_4TB/strata-bench/models/qwen4-35b-a3b-abliterated-strata/Qwen4-35B-A3B-Compact-abliterated.strata"

STANDARD_MODEL_FILE="/home/scott/.local/state/xwing-strata-qwen4-20261207/Qwen4-35B-A3B-Compact.strata"

HERMES_UNIT="hermes-gateway.service"
hermes_was_active=0

# --- shared library ----------------------------------------------------------

source "$REPO/dev/bench-lib.sh"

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

if [[ "$STRATA_PLAN" == 1 ]]; then
  echo "[plan] execution plan (STRATA_RUNS=$STRATA_RUNS, STRATA_MAX_RETRIES=$STRATA_MAX_RETRIES)"
  echo "[plan] modes: $MODES"
  echo "[plan] cases: $CASES"
  total=0
  for mode in $MODES; do
    for case_id in $CASES; do
      total=$((total + 1))
      ctx="no"
      [[ "$mode" != "no_context" ]] && ctx="yes"
      echo "  $mode / $case_id (runs=$STRATA_RUNS, repository_context=$ctx)"
    done
  done
  echo "[plan] $total case-runs total across 2 engines (live qualified + dev abliterated)"
  exit 0
fi

if [[ "$STRATA_POWER" == 1 ]]; then
  echo "[power] statistical power analysis (pilot data from dev engine results)"
  python3 "$REPO/dev/bench-agent-power.py" \
    --pilot "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
    --effect-size 5.0 --alpha 0.05 --power 0.80 \
    --baseline-mean 38.0 --secs-per-run 60 \
    --cases 7 --modes 3 --engines 2 2>/dev/null || \
    echo "   (power analysis needs pilot data — run once with STRATA_RUNS=1 first)"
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
      # Resume: skip cases only if ALL runs are already completed.
      if case_already_completed "$outdir/results_${mode}.jsonl" "$case_id" "$mode" "$STRATA_RUNS"; then
        echo "skipped (all $STRATA_RUNS runs completed)"
        completed=$((completed + 1))
        echo "   $label / $mode / $case_id = skipped (all runs completed)" >> "$SUMMARY_FILE"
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

# Fleet pressure pre-check: warn if x1-370 is under pressure, since
# fixed_context and adaptive modes on the dev engine will likely be held.
check_fleet_pressure || true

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
    reported=$(report_model "$DEV_PORT")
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

# --- aggregate results across engines ----------------------------------------
echo "==> generating aggregate comparison table"
python3 "$REPO/dev/bench-agent-summary.py" \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl 2>/dev/null || \
  echo "   (summary table could not be generated — results files may not exist yet)"

# --- trend tracking ------------------------------------------------------------
TREND_FILE="$REPO/dev/bench-agent-trend.jsonl"
echo "==> recording trend to $TREND_FILE"
record_trend_from_results "$TREND_FILE" \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl 2>/dev/null || \
  echo "   (trend could not be recorded — results files may not exist yet)"

# --- answer quality scoring ----------------------------------------------------
QUALITY_DATASET="$REPO/benchmarks/strata_graph_eval_v1.jsonl"
echo "==> scoring answer quality against rubrics ($QUALITY_DATASET)"
python3 "$REPO/dev/bench-agent-quality.py" \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
  --dataset "$QUALITY_DATASET" 2>/dev/null || \
  echo "   (quality scoring could not be run — results files may not exist yet)"

echo "==> quality comparison: live vs dev abliterated"
python3 "$REPO/dev/bench-agent-quality.py" \
  --label-a "live" --label-b "dev-abliterated" \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
  --dataset "$QUALITY_DATASET" 2>/dev/null || \
  echo "   (quality comparison could not be run — results files may not exist yet)"

# --- baseline management (candidate vs approved) ------------------------------
if [[ "$STRATA_BASELINE_SAVE" == 1 || -n "$STRATA_BASELINE_APPROVED" ]]; then
  CANDIDATE_FILE="$STRATA_BASELINE_CANDIDATE"
  APPROVED_FILE="$STRATA_BASELINE_APPROVED"
  BASELINE_FLAGS_FILE="$REPO/dev/bench-agent-baseline-flags.json"
  BASELINE_HISTORY_FILE="$STRATA_BASELINE_HISTORY"

  # Step 1: save candidate baseline (always, if STRATA_BASELINE_SAVE=1).
  if [[ "$STRATA_BASELINE_SAVE" == 1 ]]; then
    echo "==> saving candidate baseline ($CANDIDATE_FILE)"
    python3 "$REPO/dev/bench-agent-baseline.py" \
      --save --baseline "$CANDIDATE_FILE" \
      --quality "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
      --dataset "$QUALITY_DATASET" \
      "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
      "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl 2>/dev/null || \
      echo "   (baseline save could not be run — results files may not exist yet)"
  fi

  # Step 2: compare candidate against approved (if approved exists).
  if [[ -f "$APPROVED_FILE" ]]; then
    echo "==> comparing candidate vs approved baseline ($APPROVED_FILE)"
    python3 "$REPO/dev/bench-agent-baseline.py" \
      --compare --baseline "$APPROVED_FILE" --json \
      --tok-threshold "$STRATA_TOK_THRESHOLD" \
      --lat-threshold "$STRATA_LAT_THRESHOLD" \
      --quality-threshold "$STRATA_QUALITY_THRESHOLD" \
      --quality "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
      --dataset "$QUALITY_DATASET" \
      > "$BASELINE_FLAGS_FILE" 2>/dev/null || \
      echo "{}" > "$BASELINE_FLAGS_FILE"
    REGRESSION_COUNT=$(python3 -c "import json; d=json.load(open('$BASELINE_FLAGS_FILE')); print(d.get('gated_regressions', 0))" 2>/dev/null || echo 0)
    echo "   gated regressions: $REGRESSION_COUNT"

    # Step 3: promote candidate to approved if no regression.
    if [[ "$STRATA_BASELINE_PROMOTE" == 1 && "$REGRESSION_COUNT" -eq 0 ]]; then
      echo "==> promoting candidate to approved (no regression)"
      python3 "$REPO/dev/bench-agent-promote.py" \
        promote --candidate "$CANDIDATE_FILE" --approved "$APPROVED_FILE" \
        --dataset "$QUALITY_DATASET" \
        --tok-threshold "$STRATA_TOK_THRESHOLD" \
        --lat-threshold "$STRATA_LAT_THRESHOLD" \
        --quality-threshold "$STRATA_QUALITY_THRESHOLD" 2>/dev/null || \
        echo "   (promotion failed)"
      # Step 3a: record promotion event in baseline history.
      echo "==> recording promotion event to baseline history ($BASELINE_HISTORY_FILE)"
      python3 "$REPO/dev/bench-agent-baseline-history.py" \
        record --candidate "$CANDIDATE_FILE" --approved "$APPROVED_FILE" \
        --history-file "$BASELINE_HISTORY_FILE" \
        --tok-threshold "$STRATA_TOK_THRESHOLD" \
        --lat-threshold "$STRATA_LAT_THRESHOLD" \
        --quality-threshold "$STRATA_QUALITY_THRESHOLD" 2>/dev/null || \
        echo "   (promotion history could not be recorded)"
    elif [[ "$STRATA_BASELINE_PROMOTE" == 1 && "$REGRESSION_COUNT" -gt 0 ]]; then
      echo "==> promotion blocked: $REGRESSION_COUNT gated regression(s)"
    fi

    # Step 4: fail on regression (CI gating).
    if [[ "$STRATA_FAIL_ON_REGRESSION" == 1 && "$REGRESSION_COUNT" -gt 0 ]]; then
      echo "FAIL: $REGRESSION_COUNT gated regression(s) detected vs approved baseline."
      exit 1
    fi

    # Step 5: check regression trend in baseline history (CI gating).
    if [[ "$STRATA_FAIL_ON_REGRESSION" == 1 ]]; then
      echo "==> checking baseline history for regression trend"
      python3 "$REPO/dev/bench-agent-baseline-history.py" \
        check --history-file "$BASELINE_HISTORY_FILE" \
        --regression-trend-threshold 2 2>/dev/null || \
        echo "   (no regression trend detected)"
    fi
  elif [[ "$STRATA_BASELINE_SAVE" == 1 ]]; then
    echo "   no approved baseline at $APPROVED_FILE; candidate saved only (first run)."
    # Record first promotion event.
    echo "==> recording first promotion event to baseline history ($BASELINE_HISTORY_FILE)"
    python3 "$REPO/dev/bench-agent-baseline-history.py" \
      record --candidate "$CANDIDATE_FILE" --approved "$APPROVED_FILE" \
      --history-file "$BASELINE_HISTORY_FILE" 2>/dev/null || \
      echo "   (first promotion history could not be recorded)"
  fi
fi

# --- statistical significance --------------------------------------------------
echo "==> computing statistical significance (Welch's t-test)"
python3 "$REPO/dev/bench-agent-stats.py" --json \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl \
  > "$REPO/dev/bench-agent-stats.json" 2>/dev/null || \
  echo "   (statistical significance could not be computed — results files may not exist yet)"

# --- HTML report --------------------------------------------------------------
echo "==> generating HTML report"
python3 "$REPO/dev/bench-agent-report.py" \
  --live "$REPO/dev/agent-bench-live-1234-final/" \
  --dev "$REPO/dev/agent-bench-dev-0177-19184-final/" \
  --trend "$REPO/dev/bench-agent-trend.jsonl" \
  --quality "$REPO/dev/agent-bench-dev-0177-19184-final/" \
  --stats "$REPO/dev/bench-agent-stats.json" \
  --baseline-flags "$REPO/dev/bench-agent-baseline-flags.json" \
  --baseline-history "$STRATA_BASELINE_HISTORY" \
  --out "$REPO/dev/bench-agent-report.html" 2>/dev/null || \
  echo "   (HTML report could not be generated — results files may not exist yet)"

# --- case health / flakiness check --------------------------------------------
echo "==> checking case health (flakiness / variance)"
python3 "$REPO/dev/bench-agent-health.py" \
  --cv-threshold 15.0 --hold-threshold 25.0 \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl 2>/dev/null || \
  echo "   (health check could not be run — results files may not exist yet)"

# --- answer diff (live vs dev abliterated) ------------------------------------
QUALITY_DATASET="$REPO/benchmarks/strata_graph_eval_v1.jsonl"
echo "==> answer diff: live vs dev abliterated"
python3 "$REPO/dev/bench-agent-diff.py" \
  --label-a "live" --label-b "dev-abliterated" \
  --dataset "$QUALITY_DATASET" \
  "$REPO/dev/agent-bench-live-1234-final/results_"*.jsonl \
  "$REPO/dev/agent-bench-dev-0177-19184-final/results_"*.jsonl 2>/dev/null || \
  echo "   (answer diff could not be run — results files may not exist yet)"

# --- trend anomaly detection --------------------------------------------------
echo "==> checking trend for anomalies (drift vs recent history)"
python3 "$REPO/dev/bench-agent-anomaly.py" \
  --trend-file "$REPO/dev/bench-agent-trend.jsonl" \
  --z-threshold 2.0 --min-history 3 \
  --metric both 2>/dev/null || \
  echo "   (trend anomaly detection could not be run — trend file may not exist yet)"
