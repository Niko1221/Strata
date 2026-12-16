#!/usr/bin/env bash
# Benchmark the already-running qualified Strata server on xwing.
# Uses the patched fork's strata_bench.py, which discovers the strict-model id
# from /v1/models instead of sending the generic "strata" alias.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
URL=${STRATA_URL:-http://127.0.0.1:1234}
RUNS=${STRATA_RUNS:-1}
CLIENTS=${STRATA_CLIENTS:-4}
EXTRA=()
[[ "${STRATA_LONG:-0}" == 1 ]] && EXTRA+=(--long)
[[ -n "${STRATA_MODEL:-}" ]] && EXTRA+=(--model "$STRATA_MODEL")

OUT=${STRATA_OUT:-$REPO/docs/bench-results}
mkdir -p "$OUT"
exec python3 "$REPO/terminal/tools/strata_bench.py" \
  --url "$URL" --runs "$RUNS" --clients "$CLIENTS" \
  --out "$OUT" "${EXTRA[@]}" "$@"
