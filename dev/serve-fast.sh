#!/usr/bin/env bash
# Recommended benchmax configuration: the source-built dev engine 0.1.77
# (gfx1151, ROCm 7.14) + the gfx1151 opt-in switch set, running the abliterated
# Qwen4-35B-A3B-Compact model (SC117/Qwen4-35B-A3B-abliterated-Strata).
# Measured vs the qualified 0.1.75.1 engine on xwing: chat +11.7%, 4K prefill
# +27.8%, 16K prefill +30.9%, 4 clients +8.4%, agent decode +2.7% (no_context),
# adaptive +17.6%. Abliterated model generates ~7.5% more tokens (less refusal).
# Requires the qualified service to be stopped first (one 30 GiB memory pool):
#   systemctl --user stop xwing-strata-qwen4.service
#   STRATA_FAST=1 dev/serve-fast.sh   # dev engine 0.1.77 abliterated on port 19184
#   systemctl --user start xwing-strata-qwen4.service   # restore when done
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export STRATA_FAST=1
export STRATA_CONFIG="${STRATA_CONFIG:-$REPO/dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json}"
exec "$REPO/dev/serve-dev.sh" "$@"
