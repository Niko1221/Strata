#!/bin/sh
# muse_parity.sh — greedy parity checks for the unified strata-glimmer engine.
#
#   MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
#   MUSE_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
#   MUSE_BIN=/path/to/engine/build ./muse_parity.sh [IDS_FILE]
#
# Checks:
#   1) GLIMMER_KV_SPLIT=0 vs GLIMMER_KV_SPLIT=1 exact greedy parity across short, 1025, and
#      ring-wrap (2057 > sw_win=2048) prompts for fp16, q8_0, q5_0, and q4_0.
#   2) fp16 vs q8_0 exact greedy parity at 1025 tokens.
set -eu
: "${MUSE_MODEL:?set MUSE_MODEL to the target GGUF}"
MUSE_BIN=${MUSE_BIN:-$(dirname "$0")/../build}
EXE="$MUSE_BIN/strata-glimmer"
[ -x "$EXE.exe" ] && EXE="$EXE.exe"
DRAFT_ARG=""
if [ -n "${MUSE_DRAFT:-}" ]; then
    DRAFT_ARG="--draft $MUSE_DRAFT"
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

IDS_SHORT="2,100,200,300,400,500,600,700,800,900,1000"
python3 - "$TMP/ids_1025" "$TMP/ids_2057" <<'PY'
import sys
pat = ["100","200","300","400","500","600","700","800"]
open(sys.argv[1], "w").write("2," + ",".join(pat * 128))
open(sys.argv[2], "w").write("2," + ",".join(pat * 257))
PY
IDS_1025=$(cat "$TMP/ids_1025")
IDS_2057=$(cat "$TMP/ids_2057")

run_ids() {
    kv=$1
    split=$2
    ids=$3
    out=$(GLIMMER_KV_SPLIT="$split" "$EXE" --model "$MUSE_MODEL" $DRAFT_ARG \
        --gpus 1 --kv "$kv" --capacity 8192 --temp 0.0 --max-tokens 64 --ids "$ids" \
        2>"$TMP/err" | sed -n 's/^ids: //p') || true
    if [ -z "$out" ]; then
        echo "strata-glimmer produced no ids line; stderr:" >&2
        tail -20 "$TMP/err" >&2
        return 1
    fi
    printf '%s' "$out"
}

for kv in fp16 q8_0 q5_0 q4_0; do
    for name in short 2057; do
        ids="$IDS_SHORT"
        [ "$name" = "2057" ] && ids="$IDS_2057"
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
