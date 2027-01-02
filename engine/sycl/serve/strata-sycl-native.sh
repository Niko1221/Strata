#!/usr/bin/env bash
# strata-sycl-native.sh: the SYCL engine as the `exe` for serve/server.py, run on the host's own oneAPI (no Docker).
# Made for integrated Arc GPUs (Arc 140T / 140V / B390) and host-native oneAPI installs.
#   STRATA_SYCL_BIN    the engine binary, relative to the repo or absolute (default: build-sycl/strata)
#   ONEAPI_ROOT        the oneAPI install         (default: /opt/intel/oneapi)
set -eo pipefail
here=$(cd "$(dirname "$0")/../../.." && pwd)             # the Strata repo root (engine/sycl/serve -> repo)
source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" >/dev/null 2>&1 || true
set -u
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:0}
export SYCL_CACHE_PERSISTENT=${SYCL_CACHE_PERSISTENT:-0}
export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
for kv in STRATA_VERIFY_DEVICE_PLAN=1 STRATA_VERIFY_NO_HOST=1 STRATA_STAGER_THREADS=12 STRATA_NO_MULTI_GR=1; do
    k=${kv%%=*}
    [ -n "${!k+x}" ] || export "$kv"
    case "${!k}" in 0|"") unset "$k" ;; esac
done
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
if [ -n "${STRATA_SYCL_BIN:-}" ]; then
    bin=$STRATA_SYCL_BIN
elif [ -x "$here/build-sycl/strata" ]; then
    bin=build-sycl/strata
elif [ -x "$here/engine/build-sycl/strata" ]; then
    bin=engine/build-sycl/strata
else
    bin=build-sycl/strata
fi
case "$bin" in /*) ;; *) bin=$here/$bin ;; esac
exec "$bin" "$@"
