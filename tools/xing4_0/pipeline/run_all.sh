#!/bin/bash
# The whole pipeline, one step per stage, stopping at the first failure.
#
#   ./run_all.sh                 # download -> quantize -> build -> serve -> bench
#   SKIP=10_download.py ./run_all.sh   # skip steps by script name (comma list)
#   ONLY=50_bench.py ./run_all.sh      # run just one step
set -euo pipefail
cd "$(dirname "$0")"
REPO="${REPO:-/work/Strata}"

if [ ! -d "$REPO" ] && [ -d "$(cd ../../.. && pwd)/engine" ]; then
  # running from a host checkout: default to the repo root paths that do exist
  REPO="$(cd ../../.. && pwd)"
fi
export REPO
echo "== pipeline root: $0  (repo: $REPO) =="

STEP_FUNCS=(
  "bash 00_preflight.sh"
  "python3 10_download.py"
  "bash 20_quantize.sh"
  "bash 30_build.sh"
  "bash 40_serve.sh"
  "python3 50_bench.py"
)

for sf in "${STEP_FUNCS[@]}"; do
  script=$(echo "$sf" | awk '{print $2}')
  case ",${SKIP:-}," in *",$script,"*) echo "== skip $script"; continue ;; esac
  if [ -n "${ONLY:-}" ] && [ "$ONLY" != "$script" ]; then continue; fi
  echo "== step: $sf"
  $sf
done
echo "== pipeline finished =="
