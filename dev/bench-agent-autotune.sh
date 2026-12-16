#!/usr/bin/env bash
# Auto-tune the agent benchmaxing run count and iterate to a stable result.
#
#   dev/bench-agent-autotune.sh                    # pilot(2 runs) → tune → full run
#   STRATA_RUNS=4 dev/bench-agent-autotune.sh      # use 4 as the target (skip tuning)
#   STRATA_EFFECT_SIZE=5.0 dev/bench-agent-autotune.sh   # detect 5% tok/s change
#   STRATA_POWER=0.80 dev/bench-agent-autotune.sh  # target 80% statistical power
#   STRATA_BASELINE=dev/bench-agent-baseline.json  # compare against baseline
#   STRATA_FAIL_ON_REGRESSION=1 dev/bench-agent-autotune.sh   # fail CI on regression
#
# Flow:
#   1. Pilot run (STRATA_PILOT_RUNS, default 2) on the dev engine only
#   2. Power analysis on pilot data → recommended STRATA_RUNS
#   3. Full both-engine suite (live + dev) with the tuned STRATA_RUNS
#   4. Baseline comparison (if STRATA_BASELINE set), stats, quality, HTML report
#
# This closes the "improve and iterate" loop: you no longer have to guess
# STRATA_RUNS. The harness measures variance from a pilot, computes the runs
# needed to detect your target effect size, then re-runs with that count.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_RUNS="${STRATA_RUNS:-}"
STRATA_PILOT_RUNS="${STRATA_PILOT_RUNS:-2}"
STRATA_EFFECT_SIZE="${STRATA_EFFECT_SIZE:-5.0}"
STRATA_ALPHA="${STRATA_ALPHA:-0.05}"
STRATA_POWER="${STRATA_POWER:-0.80}"
STRATA_BASELINE="${STRATA_BASELINE:-}"
STRATA_BASELINE_SAVE="${STRATA_BASELINE_SAVE:-1}"
STRATA_FAIL_ON_REGRESSION="${STRATA_FAIL_ON_REGRESSION:-0}"
STRATA_TOK_THRESHOLD="${STRATA_TOK_THRESHOLD:-5.0}"
STRATA_LAT_THRESHOLD="${STRATA_LAT_THRESHOLD:-10.0}"
STRATA_QUALITY_THRESHOLD="${STRATA_QUALITY_THRESHOLD:-10.0}"
STRATA_ISOLATE="${STRATA_ISOLATE:-1}"
STRATA_VALIDATE="${STRATA_VALIDATE:-0}"
STRATA_ITERATE="${STRATA_ITERATE:-0}"
STRATA_MAX_ITERATIONS="${STRATA_MAX_ITERATIONS:-3}"

DEV_PORT="${STRATA_PORT:-19184}"
QUALIFIED_PORT=1234
QUALIFIED_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4.json"
DEV_CONFIG="$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json"
QUALIFIED_MODEL="strata/qwen4-35b-a3b-compact"
DEV_MODEL="strata/qwen4-35b-a3b-compact-abliterated"

# Abliterated model file (consolidated inference target for the dev engine).
ABLITERATED_MODEL_FILE="/media/scott/SSD_4TB/strata-bench/models/qwen4-35b-a3b-abliterated-strata/Qwen4-35B-A3B-Compact-abliterated.strata"
STANDARD_MODEL_FILE="/home/scott/.local/state/xwing-strata-qwen4-20261207/Qwen4-35B-A3B-Compact.strata"

MODES="${STRATA_MODES:-no_context fixed_context adaptive}"
CASES="${STRATA_CASES:-provider-resolution mcp-tooling gateway-session-routing delegation-routing model-selection negative-control provenance-cardinality}"

QUALITY_DATASET="$REPO/benchmarks/strata_graph_eval_v1.jsonl"

# --- shared library ----------------------------------------------------------
source "$REPO/dev/bench-lib.sh"

# --- entry -------------------------------------------------------------------

if [[ "$STRATA_VALIDATE" == 1 ]]; then
  validate_config || exit 1
  exit 0
fi

echo "==> bench-agent-autotune: pilot=$STRATA_PILOT_RUNS runs, effect_size=$STRATA_EFFECT_SIZE%, power=$STRATA_POWER"

# --- Phase 0: validate -------------------------------------------------------
validate_config || exit 1

# --- Phase 1: pilot run on dev engine (quick, stats only) --------------------
PILOT_OUTDIR="$REPO/dev/agent-bench-dev-0177-19184-autotune-pilot"
mkdir -p "$PILOT_OUTDIR"
: > "$PILOT_OUTDIR/pilot-summary.txt"

echo "==> Phase 1: pilot dev-engine run ($STRATA_PILOT_RUNS run(s) per case/mode)"
for mode in $MODES; do
  for case_id in $CASES; do
    CTX_FLAG=""
    [[ "$mode" != "no_context" ]] && CTX_FLAG="--enable-repository-context"
    printf "   %-20s / %-30s ... " "$mode" "$case_id"
    out=$(STRATA_RUNS="$STRATA_PILOT_RUNS" STRATA_MAX_RETRIES=0 \
      python3 "$REPO/terminal/tools/strata_graph_benchmark.py" \
        --dataset "$QUALITY_DATASET" \
        --case-id "$case_id" \
        --mode "$mode" \
        --output "$PILOT_OUTDIR/results_${mode}.jsonl" \
        --base-url "http://127.0.0.1:$DEV_PORT" \
        --model "$DEV_MODEL" \
        $CTX_FLAG \
        --max-tokens 768 --timeout 120 2>&1) || true
    status=$(echo "$out" | extract_status)
    echo "$status"
    echo "   pilot / $mode / $case_id = $status" >> "$PILOT_OUTDIR/pilot-summary.txt"
  done
done

# --- Phase 2: power analysis on pilot → recommended STRATA_RUNS --------------
if [[ -z "$STRATA_RUNS" ]]; then
  echo "==> Phase 2: power analysis on pilot data"
  POWER_JSON="$PILOT_OUTDIR/pilot-power.json"
  python3 "$REPO/dev/bench-agent-power.py" \
    --pilot "$PILOT_OUTDIR/results_"*.jsonl \
    --effect-size "$STRATA_EFFECT_SIZE" \
    --alpha "$STRATA_ALPHA" --power "$STRATA_POWER" \
    --baseline-mean 38.0 \
    --json > "$POWER_JSON" 2>/dev/null || \
    { echo "   power analysis failed; using STRATA_RUNS=3"; STRATA_RUNS=3; }
  if [[ -f "$POWER_JSON" ]]; then
    STRATA_RUNS=$(python3 -c "import json; d=json.load(open('$POWER_JSON')); print(d.get('n_per_group', 3))")
    echo "   recommended STRATA_RUNS=$STRATA_RUNS (to detect $STRATA_EFFECT_SIZE% change at $STRATA_POWER power)"
  fi
else
  echo "==> Phase 2: using STRATA_RUNS=$STRATA_RUNS (from environment)"
fi

# Clamp to sane bounds.
if [[ "$STRATA_RUNS" -lt 1 ]]; then STRATA_RUNS=1; fi
if [[ "$STRATA_RUNS" -gt 10 ]]; then STRATA_RUNS=10; fi
echo "   final STRATA_RUNS=$STRATA_RUNS"

# --- Phase 3: full both-engine suite with tuned STRATA_RUNS ------------------
echo "==> Phase 3: full both-engine suite (STRATA_RUNS=$STRATA_RUNS)"
STRATA_RUNS="$STRATA_RUNS" \
STRATA_MAX_RETRIES=0 \
STRATA_ISOLATE="$STRATA_ISOLATE" \
STRATA_BASELINE="$STRATA_BASELINE" \
STRATA_BASELINE_SAVE="$STRATA_BASELINE_SAVE" \
STRATA_FAIL_ON_REGRESSION="$STRATA_FAIL_ON_REGRESSION" \
STRATA_TOK_THRESHOLD="$STRATA_TOK_THRESHOLD" \
STRATA_LAT_THRESHOLD="$STRATA_LAT_THRESHOLD" \
STRATA_QUALITY_THRESHOLD="$STRATA_QUALITY_THRESHOLD" \
  "$REPO/dev/bench-agent-all.sh"

AUTOTUNE_EXIT=$?

# --- Phase 4: feedback loop (iterate and adjust parameters) ------------------
if [[ "$STRATA_ITERATE" == 1 ]]; then
  echo "==> Phase 4: feedback loop (iterate up to $STRATA_MAX_ITERATIONS times)"
  ITERATION=0
  while [[ $ITERATION -lt $STRATA_MAX_ITERATIONS ]]; do
    ITERATION=$((ITERATION + 1))
    echo "   iteration $ITERATION/$STRATA_MAX_ITERATIONS"

    # Check if the result is improving or regressing vs approved baseline.
    BASELINE_FLAGS_FILE="$REPO/dev/bench-agent-baseline-flags.json"
    REGRESSION_COUNT=$(python3 -c "import json; d=json.load(open('$BASELINE_FLAGS_FILE')); print(d.get('gated_regressions', 0))" 2>/dev/null || echo 0)

    if [[ "$REGRESSION_COUNT" -gt 0 ]]; then
      echo "   regression detected: $REGRESSION_COUNT gated regression(s)"
      # Increase STRATA_RUNS to get more statistical confidence.
      NEW_RUNS=$((STRATA_RUNS + 2))
      if [[ "$NEW_RUNS" -gt 10 ]]; then NEW_RUNS=10; fi
      echo "   adjusting STRATA_RUNS=$NEW_RUNS (was $STRATA_RUNS)"
      STRATA_RUNS="$NEW_RUNS"
    else
      echo "   no regression: result within baseline thresholds"
      # Decrease STRATA_RUNS (we have enough data).
      NEW_RUNS=$((STRATA_RUNS - 1))
      if [[ "$NEW_RUNS" -lt 1 ]]; then NEW_RUNS=1; fi
      echo "   adjusting STRATA_RUNS=$NEW_RUNS (was $STRATA_RUNS)"
      STRATA_RUNS="$NEW_RUNS"
    fi

    # Re-run with adjusted STRATA_RUNS.
    echo "==> re-running full suite (STRATA_RUNS=$STRATA_RUNS)"
    STRATA_RUNS="$STRATA_RUNS" \
    STRATA_MAX_RETRIES=0 \
    STRATA_ISOLATE="$STRATA_ISOLATE" \
    STRATA_BASELINE="$STRATA_BASELINE" \
    STRATA_BASELINE_SAVE="$STRATA_BASELINE_SAVE" \
    STRATA_FAIL_ON_REGRESSION="$STRATA_FAIL_ON_REGRESSION" \
    STRATA_TOK_THRESHOLD="$STRATA_TOK_THRESHOLD" \
    STRATA_LAT_THRESHOLD="$STRATA_LAT_THRESHOLD" \
    STRATA_QUALITY_THRESHOLD="$STRATA_QUALITY_THRESHOLD" \
      "$REPO/dev/bench-agent-all.sh"

    # Check exit code from re-run.
    RERUN_EXIT=$?
    if [[ "$RERUN_EXIT" -ne 0 ]]; then
      echo "   re-run failed (exit=$RERUN_EXIT); stopping iteration"
      break
    fi
  done
fi

echo ""
echo "==> autotune complete. exit=$AUTOTUNE_EXIT"
echo "   pilot: $PILOT_OUTDIR/"
echo "   results: dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/"
echo "   report: dev/bench-agent-report.html"
exit "$AUTOTUNE_EXIT"
