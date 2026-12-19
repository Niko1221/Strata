#!/usr/bin/env bash
# Controlled A/B benchmark for Inkling-2-Mini GGUF on a single CUDA GPU.
# Runs exact (GPU copy-in) and fast (CPU cold experts) lanes with identical settings.
set -Eeuo pipefail

usage() {
  cat <<'USAGE'
Usage:
  bash terminal/tools/inkling_cuda_msi_sweep.sh BIN MODEL [OUT_DIR] [PROMPT] [GEN] [CTX] [THREADS]

Defaults:
  OUT_DIR  $HOME/inkling-gsq-rco-cuda-sweep-<UTC timestamp>
  PROMPT   8
  GEN      8
  CTX      256
  THREADS  8

This script is intentionally limited to the original Inkling-2-Mini-GSQ-RCO-IQ2_S
artifact. It does not modify the model or build. It runs two sequential benchmarks:
  STRATA_INK_EXACT=1  exact GPU copy-in for cold experts
  STRATA_INK_EXACT=0  CPU computation for cold experts
USAGE
}

if [[ $# -lt 2 || $# -gt 7 ]]; then usage >&2; exit 2; fi
BIN=$1
MODEL=$2
OUT_DIR=${3:-"$HOME/inkling-gsq-rco-cuda-sweep-$(date -u +%Y%m%dT%H%M%SZ)"}
PROMPT=${4:-8}
GEN=${5:-8}
CTX=${6:-256}
THREADS=${7:-8}
EXPECTED_SHA256=3a94bfe6e8f2741a438c0356fdc6a96ced55d453c3215e7b10a7bedcc470bd26

[[ -x "$BIN" ]] || { echo "ERROR: executable not found: $BIN" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "ERROR: model not found: $MODEL" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi is required" >&2; exit 2; }
for n in "$PROMPT" "$GEN" "$CTX" "$THREADS"; do
  [[ "$n" =~ ^[0-9]+$ ]] || { echo "ERROR: numeric arguments must be positive integers" >&2; exit 2; }
  (( n > 0 )) || { echo "ERROR: numeric arguments must be positive integers" >&2; exit 2; }
done
(( CTX >= PROMPT + GEN + 16 )) || { echo "ERROR: CTX must be at least PROMPT + GEN + 16" >&2; exit 2; }

ACTUAL_SHA256=$(sha256sum "$MODEL" | awk '{print $1}')
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "ERROR: model SHA-256 mismatch; refusing to benchmark a different artifact" >&2
  echo "expected=$EXPECTED_SHA256" >&2
  echo "actual=$ACTUAL_SHA256" >&2
  exit 3
fi

MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
MIN_MEM_KB=$((12 * 1024 * 1024))
if [[ -z "$MEM_KB" ]] || (( MEM_KB < MIN_MEM_KB )); then
  echo "ERROR: less than 12 GiB MemAvailable; refusing to start the two-lane sweep" >&2
  echo "The 11.86 GB host expert arena is not the full peak: trunk staging, temporary buffers, runtime and the OS also need RAM." >&2
  echo "MemAvailable=${MEM_KB:-unknown} kB; required=${MIN_MEM_KB} kB (override is deliberately not provided)" >&2
  exit 4
fi

mkdir -p "$OUT_DIR"
SUMMARY="$OUT_DIR/summary.txt"
{
  echo "utc=$(date -u +%FT%TZ)"
  echo "binary=$BIN"
  echo "model=$MODEL"
  echo "sha256=$ACTUAL_SHA256"
  echo "prompt=$PROMPT gen=$GEN ctx=$CTX threads=$THREADS"
  echo "MemAvailable_kB=$MEM_KB"
  "$BIN" --version
  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv
  free -h
} | tee "$SUMMARY"

run_lane() {
  local lane=$1
  local exact=$2
  local log="$OUT_DIR/$lane.log"
  echo
  echo "===== $lane (STRATA_INK_EXACT=$exact) =====" | tee "$log"
  set +e
  STRATA_INK_MANAGED_TRUNK=1 \
  STRATA_INK_EXACT="$exact" \
  STRATA_INK_THREADS="$THREADS" \
    "$BIN" --bench --native "$MODEL" --gpu 0 --kv fp16 \
      --ctx "$CTX" --prompt-len "$PROMPT" --gen "$GEN" \
      2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "EXIT=$rc" | tee -a "$log"
  nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv | tee -a "$log"
  return "$rc"
}

run_lane exact-gpu 1
run_lane cpu-cold 0

echo
echo "Sweep complete: $OUT_DIR"
echo "Compare the [bench] prefill/decode lines and the [InkHybrid] cold lane config lines."
