#!/bin/sh
set -eu
cd -P -- "$(dirname -- "$0")"
export STRATA_BIND=127.0.0.1 STRATA_PACKAGED=1 STRATA_REAL_ENGINE=1
export STRATA_NATIVE_ONLY=1 STRATA_NO_ACQUIRE=1 STRATA_NO_BUNDLED_ENGINE=1
export STRATA_COMPONENTS_DIR="$PWD/components" STRATA_CONTROL_DIR="$PWD/control"
STRATA_APP_VERSION=$(cat control/VERSION)
export STRATA_APP_VERSION
exec ./node/node host/server/index.mjs --dist "$PWD/host/dist"
