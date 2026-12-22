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
#   3) Optional MUSE_BASE_BIN=/path/to/baseline/build mode: exact bit-for-bit
#      greedy token regression parity (candidate == baseline) across kv=fp16
#      short and 1025, split=0 and split=1, draft off (and draft on when
#      MUSE_DRAFT is set), plus unified strata dispatch parity when $MUSE_BIN/strata exists.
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

first_diff_report() {
    python3 - "$1" "$2" <<'PY'
import sys
a = sys.argv[1].split()
b = sys.argv[2].split()
for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
        print(f"first_diff@{i}: a={x} b={y}")
        raise SystemExit(0)
if len(a) != len(b):
    print(f"first_diff@{min(len(a), len(b))}: len_a={len(a)} len_b={len(b)}")
PY
}

run_ids_with() {
    bin=$1
    use_draft=$2
    kv=$3
    split=$4
    ids=$5
    shift 5
    set -- "$bin" "$@" --model "$MUSE_MODEL"
    if [ "$use_draft" = "1" ] && [ -n "${MUSE_DRAFT:-}" ]; then
        set -- "$@" --draft "$MUSE_DRAFT"
    fi
    set -- "$@" --gpus 1 --kv "$kv" --capacity 8192 --temp 0.0 --max-tokens 64 --ids "$ids"

    GLIMMER_PREFILL_CHUNK="$MUSE_CHUNK" GLIMMER_KV_SPLIT="$split" \
        "$@" >"$TMP/out" 2>"$TMP/err" || {
        rc=$?
        echo "$bin failed (exit $rc) for kv=$kv split=$split draft=$use_draft; stderr:" >&2
        tail -n 20 "$TMP/err" >&2
        return "$rc"
    }
    out=$(tr -d '\r' <"$TMP/out" | sed -n 's/^ids: //p')
    if [ -z "$out" ]; then
        echo "$bin produced no non-empty ids line for kv=$kv split=$split draft=$use_draft; stderr:" >&2
        tail -n 20 "$TMP/err" >&2
        return 1
    fi
    line_count=$(printf '%s\n' "$out" | wc -l | tr -d ' ')
    if [ "$line_count" -ne 1 ]; then
        echo "$bin produced $line_count ids lines for kv=$kv split=$split draft=$use_draft" >&2
        return 1
    fi
    printf '%s\n' "$out" | grep -Eq '^[0-9]+( [0-9]+)*$' || {
        echo "$bin produced malformed ids line: $out" >&2
        return 1
    }
    printf '%s' "$out"
}

run_ids() {
    run_ids_with "$EXE" 1 "$1" "$2" "$3"
}

if [ -n "${MUSE_BASE_BIN:-}" ]; then
    BASE_EXE="$MUSE_BASE_BIN/strata-glimmer"
    [ -x "$BASE_EXE.exe" ] && BASE_EXE="$BASE_EXE.exe"
    [ -x "$BASE_EXE" ] || { echo "MUSE_BASE_BIN missing executable strata-glimmer: $BASE_EXE" >&2; exit 1; }
    draft_modes="0"
    [ -n "${MUSE_DRAFT:-}" ] && draft_modes="0 1"
    for dm in $draft_modes; do
        for name in short 1025; do
            case "$name" in
                short) ids="$IDS_SHORT" ;;
                1025)  ids="$IDS_1025" ;;
            esac
            for split in 0 1; do
                a=$(run_ids_with "$BASE_EXE" "$dm" fp16 "$split" "$ids")
                b=$(run_ids_with "$EXE" "$dm" fp16 "$split" "$ids")
                if [ "$a" != "$b" ]; then
                    echo "MISMATCH base-vs-cand kv=fp16 $name split=$split draft=$dm ($(first_diff_report "$a" "$b"))" >&2
                    exit 1
                fi
                echo "ok base-vs-cand kv=fp16 $name split=$split draft=$dm"
            done
        done
    done

    STRATA_EXE="$MUSE_BIN/strata"
    [ -x "$STRATA_EXE.exe" ] && STRATA_EXE="$STRATA_EXE.exe"
    if [ -x "$STRATA_EXE" ]; then
        dm=0
        [ -n "${MUSE_DRAFT:-}" ] && dm=1
        ref=$(run_ids_with "$EXE" "$dm" fp16 1 "$IDS_SHORT")
        got_flag=$(run_ids_with "$STRATA_EXE" "$dm" fp16 1 "$IDS_SHORT" --glimmer)
        if [ "$ref" != "$got_flag" ]; then
            echo "MISMATCH unified strata --glimmer kv=fp16 short split=1 ($(first_diff_report "$ref" "$got_flag"))" >&2
            exit 1
        fi
        echo "ok unified strata --glimmer kv=fp16 short split=1"
        got_auto=$(run_ids_with "$STRATA_EXE" "$dm" fp16 1 "$IDS_SHORT")
        if [ "$ref" != "$got_auto" ]; then
            echo "MISMATCH unified strata auto-detect kv=fp16 short split=1 ($(first_diff_report "$ref" "$got_auto"))" >&2
            exit 1
        fi
        echo "ok unified strata auto-detect kv=fp16 short split=1"
    fi
    exit 0
fi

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
        if [ "$a" != "$b" ]; then
            echo "MISMATCH split kv=$kv $name ($(first_diff_report "$a" "$b"))" >&2
            exit 1
        fi
        echo "ok split kv=$kv $name"
    done
done

a=$(run_ids fp16 1 "$IDS_1025")
b=$(run_ids q8_0 1 "$IDS_1025")
if [ "$a" != "$b" ]; then
    echo "MISMATCH fp16 vs q8_0 1025 ($(first_diff_report "$a" "$b"))" >&2
    exit 1
fi
echo "ok fp16 vs q8_0 1025"
