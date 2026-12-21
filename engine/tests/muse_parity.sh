#!/bin/sh
# muse_parity.sh - greedy parity checks for the unified strata-glimmer engine.
#
#   MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
#   MUSE_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
#   MUSE_BIN=/path/to/engine/build ./muse_parity.sh
#
# Requires a POSIX shell and python3 (on Windows, run under Git Bash or WSL).
#
# Checks:
#   1) GLIMMER_KV_SPLIT=0 vs GLIMMER_KV_SPLIT=1 exact greedy parity across short,
#      1025, 2057 (crossing sw_win=2048), and 4105 (crossing the 4096-cell physical
#      ring selected at capacity=8192 and GLIMMER_PREFILL_CHUNK=256) prompts for
#      fp16, q8_0, q5_0, and q4_0.
#   2) fp16 vs q8_0 exact greedy parity at 1025 tokens.
set -eu
: "${MUSE_MODEL:?set MUSE_MODEL to the target GGUF}"
MUSE_BIN=${MUSE_BIN:-$(dirname "$0")/../build}
MUSE_CHUNK=${MUSE_CHUNK:-256}
EXE="$MUSE_BIN/strata-glimmer"
[ -x "$EXE.exe" ] && EXE="$EXE.exe"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

IDS_SHORT="2,100,200,300,400,500,600,700,800,900,1000"
python3 - "$TMP/ids_1025" "$TMP/ids_2057" "$TMP/ids_4105" <<'PY'
import sys
pat = ["100", "200", "300", "400", "500", "600", "700", "800"]
open(sys.argv[1], "w", encoding="utf-8").write("2," + ",".join(pat * 128))
open(sys.argv[2], "w", encoding="utf-8").write("2," + ",".join(pat * 257))
open(sys.argv[3], "w", encoding="utf-8").write("2," + ",".join(pat * 513))
PY
IDS_1025=$(cat "$TMP/ids_1025")
IDS_2057=$(cat "$TMP/ids_2057")
IDS_4105=$(cat "$TMP/ids_4105")

run_ids() {
    kv=$1
    split=$2
    ids=$3
    set -- "$EXE" --model "$MUSE_MODEL"
    if [ -n "${MUSE_DRAFT:-}" ]; then
        set -- "$@" --draft "$MUSE_DRAFT"
    fi
    set -- "$@" --gpus 1 --kv "$kv" --capacity 8192 --temp 0.0 --max-tokens 64 --ids "$ids"

    GLIMMER_PREFILL_CHUNK="$MUSE_CHUNK" GLIMMER_KV_SPLIT="$split" \
        "$@" >"$TMP/out" 2>"$TMP/err" || {
        rc=$?
        echo "strata-glimmer failed (exit $rc) for kv=$kv split=$split; stderr:" >&2
        tail -n 20 "$TMP/err" >&2
        return "$rc"
    }
    out=$(sed -n 's/^ids: //p' "$TMP/out")
    if [ -z "$out" ]; then
        echo "strata-glimmer produced no ids line for kv=$kv split=$split; stderr:" >&2
        tail -n 20 "$TMP/err" >&2
        return 1
    fi
    printf '%s\n' "$out" | grep -Eq '^[0-9]+( [0-9]+)*$' || {
        echo "strata-glimmer produced malformed ids line: $out" >&2
        return 1
    }
    printf '%s' "$out"
}

for kv in fp16 q8_0 q5_0 q4_0; do
    for name in short 1025 2057 4105; do
        case "$name" in
            short) ids="$IDS_SHORT" ;;
            1025)  ids="$IDS_1025" ;;
            2057)  ids="$IDS_2057" ;;
            4105)  ids="$IDS_4105" ;;
        esac
        a=$(run_ids "$kv" 0 "$ids")
        b=$(run_ids "$kv" 1 "$ids")
        [ "$a" = "$b" ] || { echo "MISMATCH split kv=$kv $name"; exit 1; }
        echo "ok split kv=$kv $name"
    done
done

a=$(run_ids fp16 1 "$IDS_1025")
b=$(run_ids q8_0 1 "$IDS_1025")
[ "$a" = "$b" ] || { echo "MISMATCH fp16 vs q8_0 1025"; exit 1; }
echo "ok fp16 vs q8_0 1025"
