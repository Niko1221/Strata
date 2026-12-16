#!/usr/bin/env bash
# Start a development server from this fork on a separate port.
# IMPORTANT: xwing has one 30 GiB unified-memory pool. Two 35B engines do not
# fit. Stop the boot service first (see dev/README.md) before using this.
#
#   dev/serve-dev.sh                              # same settings as the qualified service
#   STRATA_FAST=1 dev/serve-dev.sh                # gfx1151 opt-in switches (changes bits)
#   STRATA_EXTRA="--expert-frac 0.85" dev/serve-dev.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# The staged 0.1.75.1 engine takes --parallel on gfx1151, but this Control
# build only enables it with the Strix Halo opt-in (it cannot see the binary as
# an installed component). Without it the server drops --parallel silently.
export STRATA_HALO_Q4=1
PORT=${STRATA_PORT:-19184}
BASE=${STRATA_CONFIG:-$REPO/dev/xwing-qwen4-compact-64k-4.json}
CFG=$BASE

if [[ "${STRATA_FAST:-0}" == 1 ]]; then
  # gfx1151 opt-in set from docs/STRIX_HALO.md. These round differently from
  # default numerics; A/B them with the benchmark before keeping them.
  export STRATA_PF_FUSED=1 STRATA_PF_GEMM=1 STRATA_HC_UPMIX=1
  export STRATA_PA_FAST=1 STRATA_HIP_WMMA=1 STRATA_SELECT_WMMA=1
  export STRATA_PF_SWITCH_MIN_T=4096 STRATA_PREFILL_STREAM_MIN=128
fi

# Engine flags live in the run config's "args" list, NOT on server.py's argv.
# Build a per-arm config when extra engine flags were requested.
if [[ -n "${STRATA_EXTRA:-}" ]]; then
  CFG="$REPO/dev/config-${STRATA_ARM:-arm}.json"
  python3 - "$BASE" "$CFG" "$STRATA_EXTRA" <<'PY'
import json, sys
base, out, extra = sys.argv[1:4]
d = json.load(open(base))
d["args"] = d.get("args", []) + extra.split()
d["log"] = out[:-5] + "-engine.log"
json.dump(d, open(out, "w"), indent=2)
PY
fi

exec python3 "$REPO/terminal/serve/server.py" --engine strata \
  --config "$CFG" --host 127.0.0.1 --port "$PORT" \
  --offline --no-api-key --max-queue 16 "$@"
