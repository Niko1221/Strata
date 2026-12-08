#!/usr/bin/env bash
# Recommended benchmax configuration: qualified model settings + the gfx1151
# opt-in switch set (measured +17-22% prefill, TTFT -14-18%, decode flat).
# Requires the qualified service to be stopped first (one 30 GiB memory pool).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export STRATA_FAST=1
exec "$REPO/dev/serve-dev.sh" "$@"
