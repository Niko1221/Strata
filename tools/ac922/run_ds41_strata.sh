#!/bin/bash
# DeepSeek-V4.1-Flash-1214 on ac922 (2x POWER9 + 6x V100-SXM2-16GB):
# current production setup, verified 2026-12-22.
#
# What this launcher pins:
#   - strata-dsv41 built from the NUMA-fixed source (node_map receives the real node id 8);
#   - DS4_STORE_GB=0 (RAM demand-store off; CPU-lane experts copied once to RAM);
#   - --dspark on, --max-context 524288, --cpu-threads 44, --mmap-experts off;
#   - --threads on (one host enqueue worker per GPU; +10% decode in the 256-token A/B);
#   - DS4_SMALL_GRAPHS=3 (2026-12-22: two stable attention-projection chunks per layer
#     captured/replayed as micro CUDA graphs; A/B +1.3-1.6%, eager-vs-replay check 0 diffs).
#   - DS4_Q6K_ROWS=1 (2026-12-23: Q6_K GEMV with two output rows per warp for wq_b,
#     wo_a slices, wq_a+wkv, shared w1/w3, Engram wkv, ncol<=4; same bits verified).
#   - DS4_ATTN_SPLIT=1 (2026-12-23: split-KV sparse attention for packed FP4 decode windows
#     T<=5; A/B +6.1% on top of Q6K rows2. NOTE: merge sums chunks in another order, so
#     last bits of float differ (~4e-7 vs double reference); NOT bit-identical to scalar path).
#     Tuned split geometry G=4,R=24,cap=40 (2026-12-23, A/B ~+1% vs R40).
#
# IMPORTANT: the top-level "threads" key in ds41.json is for the vision reader, not
# the main engine. "--threads", "on" must be in cfg["args"] (validate_config checks it).
#
# Run on ac922 as h922:
#   bash run_ds41_strata.sh start
#   bash run_ds41_strata.sh status
#   bash run_ds41_strata.sh smoke
#   bash run_ds41_strata.sh stop
#   bash run_ds41_strata.sh restart
#
# Paths can be overridden: DS41_SRC, STRATA_PYTHON, DS41_BASE, DS41_CONFIG,
# PORT, BIND_HOST, LAUNCH_LOG. The defaults are the live ac922 paths.
set -euo pipefail

DS41_SRC=${DS41_SRC:-$HOME/strata-dsv41-src}
STRATA_PYTHON=${STRATA_PYTHON:-$HOME/opt/python311/bin/python3}
DS41_BASE=${DS41_BASE:-$HOME/models/ds4-strata}
DS41_CONFIG=${DS41_CONFIG:-$DS41_BASE/ds41.json}
DS41_BIN=${DS41_BIN:-$DS41_SRC/build-dsv41/strata-dsv41}
PORT=${PORT:-8095}
BIND_HOST=${BIND_HOST:-0.0.0.0}
LAUNCH_LOG=${LAUNCH_LOG:-$DS41_BASE/server-launch.log}
EXPECTED_BIN_MD5=${EXPECTED_BIN_MD5:-ee45f43b735634a454bb381010839860}

SERVER_ARGS=(serve/server.py --engine strata --config "$DS41_CONFIG"
             --port "$PORT" --host "$BIND_HOST" --no-api-key --api-monitor)
BASE_URL="http://127.0.0.1:$PORT"

usage() {
    echo "usage: $0 start|stop|restart|status|smoke|config"
}

server_pid() {
    pgrep -f "^$STRATA_PYTHON ${SERVER_ARGS[*]}( |$)" | head -n1
}

engine_pid() {
    pgrep -f "^$DS41_BIN --serve --pack " | head -n1
}

is_loaded() {
    curl -fsS --max-time 3 "$BASE_URL/v1/status" 2>/dev/null |
        "$STRATA_PYTHON" -c 'import json,sys
try:
    ok = json.load(sys.stdin).get("loaded") is True
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)' 2>/dev/null
}

validate_config() {
    [ -f "$DS41_CONFIG" ] || { echo "config not found: $DS41_CONFIG" >&2; return 1; }
    [ -x "$STRATA_PYTHON" ] || { echo "python not found: $STRATA_PYTHON" >&2; return 1; }
    [ -f "$DS41_SRC/serve/server.py" ] || { echo "server.py not found under $DS41_SRC" >&2; return 1; }
    [ -x "$DS41_BIN" ] || { echo "engine binary not found: $DS41_BIN" >&2; return 1; }

    "$STRATA_PYTHON" - "$DS41_CONFIG" "$DS41_BIN" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
binary = sys.argv[2]
args = cfg.get("args", [])
env = cfg.get("env", {})

def value(flag):
    if flag not in args:
        return None
    i = args.index(flag)
    return args[i + 1] if i + 1 < len(args) else None

errors = []
if cfg.get("exe") != binary:
    errors.append(f"exe={cfg.get('exe')!r}, expected {binary!r}")
for flag, want in [
    ("--gpus", "0,1,2,3,4,5"),
    ("--dspark", "on"),
    ("--max-context", "524288"),
    ("--cpu-threads", "44"),
    ("--mmap-experts", "off"),
    ("--threads", "on"),
]:
    if value(flag) != want:
        errors.append(f"{flag}: got {value(flag)!r}, expected {want!r}")
if env.get("DS4_STORE_GB") != "0":
    errors.append("env DS4_STORE_GB must be '0'")
if any(k.startswith("DS4_PROF") for k in env):
    errors.append("profiling env DS4_PROF* must not be enabled in production")
if env.get("DS4_SMALL_GRAPHS") != "3":
    errors.append("env DS4_SMALL_GRAPHS must be '3' (both attention micro-graph regions)")
if any(k.startswith("DS4_SMALL_GRAPHS_") for k in env):
    errors.append("diagnostic env DS4_SMALL_GRAPHS_* must not be enabled in production")
if env.get("DS4_Q6K_ROWS") != "1":
    errors.append("env DS4_Q6K_ROWS must be '1' (multi-shape two-rows-per-warp Q6_K GEMV)")
if "DS4_Q6K_ROWS_CHECK" in env:
    errors.append("diagnostic env DS4_Q6K_ROWS_CHECK must not be enabled in production")
if env.get("DS4_ATTN_SPLIT") != "1":
    errors.append("env DS4_ATTN_SPLIT must be '1' (split-KV sparse attention; last-bit non-identical)")
if errors:
    print("config does not match the measured production configuration:", file=sys.stderr)
    for e in errors:
        print("  - " + e, file=sys.stderr)
    raise SystemExit(1)
print("config OK: NUMA-fixed binary + micro CUDA graphs + Q6K rows2 wq_b + split-KV attention, DS4_STORE_GB=0, --threads on, --dspark on")
PY

    local got
    got=$(md5sum "$DS41_BIN" | awk '{print $1}')
    if [ "$got" != "$EXPECTED_BIN_MD5" ]; then
        if [ "${ALLOW_BIN_MISMATCH:-0}" = "1" ]; then
            echo "warning: binary md5=$got, expected $EXPECTED_BIN_MD5 (allowed by ALLOW_BIN_MISMATCH=1)" >&2
        else
            echo "engine binary md5=$got, expected NUMA-fixed/measured $EXPECTED_BIN_MD5" >&2
            echo "use the matching binary or set ALLOW_BIN_MISMATCH=1 for a deliberate rebuild" >&2
            return 1
        fi
    fi
}

show_config() {
    echo "config=$DS41_CONFIG"
    echo "python=$STRATA_PYTHON"
    echo "source=$DS41_SRC"
    echo "binary=$DS41_BIN"
    echo "binary_md5=$(md5sum "$DS41_BIN" | awk '{print $1}')"
    echo "url=$BASE_URL"
    echo "launch_log=$LAUNCH_LOG"
    sed -n '1,200p' "$DS41_CONFIG"
}

cmd_status() {
    local sp ep
    sp=$(server_pid || true)
    ep=$(engine_pid || true)
    echo "server=$( [ -n "$sp" ] && echo "pid $sp" || echo down )"
    echo "engine=$( [ -n "$ep" ] && echo "pid $ep" || echo down )"
    if [ -n "$ep" ]; then
        echo "engine_cmd=$(tr '\0' ' ' < "/proc/$ep/cmdline")"
        echo "engine_env=$(tr '\0' '\n' < "/proc/$ep/environ" | grep -E '^(CUDA_DEVICE_ORDER|DS4_STORE_GB|DS4_PROF)' | tr '\n' ' ')"
        awk '{ c[$2]++ } END { for (k in c) if (k ~ /^bind:/) printf "%s=%d ", k, c[k]; print "" }' "/proc/$ep/numa_maps"
    fi
    if curl -fsS --max-time 3 "$BASE_URL/v1/status" 2>/dev/null |
        "$STRATA_PYTHON" -c 'import json,sys
try:
    x = json.load(sys.stdin)
    print("loaded=%s activity=%s" % (x.get("loaded"), x.get("activity")))
except Exception:
    raise SystemExit(1)' 2>/dev/null; then
        :
    else
        echo "api=unreachable"
    fi
}

cmd_start() {
    local sp pid
    if sp=$(server_pid) && [ -n "$sp" ]; then
        echo "already running: server pid $sp"
        cmd_status
        return 0
    fi
    if curl -fsS --max-time 2 "$BASE_URL/health" >/dev/null 2>&1; then
        echo "port $PORT already answers, but not from this launcher; refusing to start a duplicate" >&2
        return 1
    fi
    validate_config
    mkdir -p "$DS41_BASE"
    {
        echo
        echo "=== $(date -Is) starting strata-dsv41 on port $PORT ($DS41_CONFIG) ==="
    } >> "$LAUNCH_LOG"
    cd "$DS41_SRC"
    setsid nohup "$STRATA_PYTHON" "${SERVER_ARGS[@]}" >> "$LAUNCH_LOG" 2>&1 < /dev/null &
    pid=$!
    echo "starting server pid=$pid; model load takes ~5 minutes"
    for i in $(seq 1 600); do
        if is_loaded; then
            echo READY
            cmd_status
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "server exited before READY; last log lines:" >&2
            tail -20 "$LAUNCH_LOG" >&2
            return 1
        fi
        if [ $((i % 10)) -eq 1 ]; then
            echo "waiting $((i * 3))s ..."
        fi
        sleep 3
    done
    echo "TIMEOUT waiting for loaded=true; last log lines:" >&2
    tail -20 "$LAUNCH_LOG" >&2
    return 1
}

cmd_stop() {
    local sp ep
    sp=$(server_pid || true)
    ep=$(engine_pid || true)
    if [ -z "$sp" ] && [ -z "$ep" ]; then
        echo "already stopped"
        return 0
    fi
    if [ -n "$sp" ]; then
        kill -TERM "$sp"
        for i in $(seq 1 40); do
            kill -0 "$sp" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "$sp" 2>/dev/null; then
            echo "server did not exit after TERM, killing pid $sp" >&2
            kill -KILL "$sp" 2>/dev/null || true
        fi
    fi
    ep=$(engine_pid || true)
    if [ -n "$ep" ]; then
        echo "engine still present after server stop: pid $ep" >&2
        kill -TERM "$ep" 2>/dev/null || true
        for i in $(seq 1 20); do
            kill -0 "$ep" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "$ep" 2>/dev/null; then
            echo "killing engine pid $ep" >&2
            kill -KILL "$ep" 2>/dev/null || true
        fi
    fi
    echo stopped
}

cmd_smoke() {
    curl -fsS -m 180 "$BASE_URL/v1/chat/completions" \
        -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{"messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"max_tokens":32,"temperature":0,"stream":false,"chat_template_kwargs":{"thinking":false}}
JSON
    echo
}

case "${1:-status}" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop; cmd_start ;;
    status)  cmd_status ;;
    smoke)   cmd_smoke ;;
    config)  show_config ;;
    *)       usage; exit 2 ;;
esac
