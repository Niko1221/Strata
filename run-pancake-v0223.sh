#!/bin/sh
# pancake-strata on upstream v0.2.23: serve Qwen3.8-Flash-Next IQ2_XS on the HIP build (RX 7900 XT, gfx1100).
#   ./run-pancake-v0223.sh [port|stock] [-n]
#   port (default)  configs/pancake/flashnext-iq2_xs-v0223-port-hip.json: stock plus our kept settings.  It holds lossy
#                   settings and has not passed a quality gate or a speed test yet (MOD_PLAN.md PRIORITY 1).
#   stock           configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json: plain v0.2.23's default (text only).
#   -n              write the config, print the command, start nothing.
# Build first:
#   cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
#         -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build-hip --target strata -j2
# Env: STRATA_DATA (default /home/dan/clone-of-d/Strata-data), PORT (8080), PANCAKE_PYTHON, NOCAP=1.
cd "$(dirname "$0")" || exit 1
REPO=$(pwd)
DATA=${STRATA_DATA:-/home/dan/clone-of-d/Strata-data}
VARIANT=port
DRY=0
for a in "$@"; do
  case "$a" in
    port|stock) VARIANT=$a ;;
    -n) DRY=1 ;;
    *) echo "usage: $0 [port|stock] [-n]" >&2; exit 2 ;;
  esac
done
PRESET="configs/pancake/flashnext-iq2_xs-v0223-$VARIANT-hip.json"
[ -f "$PRESET" ] || { echo "no preset $PRESET" >&2; exit 1; }
PY=${PANCAKE_PYTHON:-}
if [ -z "$PY" ]; then
  for p in "$REPO/terminal/.venv/bin/python" "$REPO/.venv/bin/python"; do
    [ -x "$p" ] && { PY=$p; break; }
  done
fi
PY=${PY:-python3}
CFG="$REPO/pancake-v0223-$VARIANT.json"
sed -e "s#<STRATA_DATA>#$DATA#g" -e "s#<REPO>#$REPO#g" "$PRESET" > "$CFG" || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
[ "$VARIANT" = stock ] && export STRATA_TUNED_FLAGS=0   # plain: the server adds no per-hardware tuned flags
if [ "$DRY" = 1 ]; then
  echo "config: $CFG"
  echo "would run: $PY $REPO/terminal/serve/server.py --engine strata --config $CFG --port ${PORT:-8080}"
  exit 0
fi
[ -x "$REPO/build-hip/strata" ] || { echo "no engine $REPO/build-hip/strata (the build command is at the top of $0)" >&2; exit 1; }
# Linux memory tuning for the 33 GiB expert arena (tools/pancake/os_tune.sh)
[ "$(cat /proc/sys/vm/compact_unevictable_allowed 2>/dev/null || echo 0)" = 1 ] &&
  echo "pancake: tip - run 'sudo tools/pancake/os_tune.sh install' once (background memory compaction; prevents the" \
       "engine being killed while it loads on a long-up PC). 'tools/pancake/os_tune.sh' shows the state." >&2
# NOCAP=1: the caller already caps memory (a systemd unit with MemoryMax; capped.sh's systemd-run --scope would move
# the engine out of the unit's cgroup, so stop / restart would no longer reach it)
if [ "${NOCAP:-0}" = 1 ]; then
  # wait until the RAM of a previous run is given back, as capped.sh does
  for _ in $(seq 120); do [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge "${WAIT_GIB:-48}" ] && break; sleep 5; done
  export STRATA_RAM_KEEP_GIB="${STRATA_RAM_KEEP_GIB:-12}"
  exec "$PY" "$REPO/terminal/serve/server.py" --engine strata --config "$CFG" --port "${PORT:-8080}"
fi
exec "$REPO/tools/pancake/capped.sh" "$PY" "$REPO/terminal/serve/server.py" --engine strata --config "$CFG" --port "${PORT:-8080}"
