#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/../libstrata_bpe.so}"
CXX="${CXX:-g++}"
ARCH_FLAGS="${STRATA_BPE_ARCH_FLAGS:-}"
# shellcheck disable=SC2086
exec "$CXX" -O3 $ARCH_FLAGS -std=c++20 -shared -fPIC -Wall -Wextra \
    -o "$OUT" "$HERE/strata_bpe.cpp"
