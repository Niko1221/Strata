#!/bin/sh
# muse_parity.sh - greedy parity of the Muse-Glimmer engines.
#
# Two suites, picked with MUSE_CASES (default: all five groups, the gate a release runs).
#
# strict chunk tiers - the src/museglimmer serve engine (strata-muse) against the exactness path
# (strata-muse-ref):
#
#   MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf \
#   MUSE_BIN=/path/to/build-muse-cuda ./muse_parity.sh [IDS_FILE]
#
# strata-muse-ref prefills one token at a time; the engine prefills in --chunk rows. Strict reference parity is
# meaningful at 1000 and 2048 here. At 2049 and 2100 a top-two near-tie can flip between the reference's GEMV and
# the engine's GEMM even on the preserved baseline, so those cases require identical engine output at chunk 1 and
# 256 instead: they test the one-row remainder and window boundary without claiming bitwise numerical equivalence.
# The tiered split and --kv q8 repeat the shortest strict-reference case.
#
# MUSE_KV passes a KV type to every engine call (e.g. MUSE_KV="--kv q8" on a card where the default FP16 KV does
# not fit); the reference has its own fixed layout. An engine that dies is reported with its stderr, never as an
# empty result.
#
# kvs - greedy parity checks for the unified strata-glimmer engine (src/glimmer):
#
#   MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
#   MUSE_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
#   MUSE_BIN=/path/to/engine/build ./muse_parity.sh
#
#   1) GLIMMER_KV_SPLIT=0 vs GLIMMER_KV_SPLIT=1 exact greedy parity across short,
#      1025, 2057 (crossing sw_win=2048), and 4105 (crossing the 4096-cell physical
#      ring selected at capacity=8192 and GLIMMER_PREFILL_CHUNK=256) prompts for
#      fp16, q8_0, q5_0, and q4_0.
#   2) fp16 vs q8_0 exact greedy parity at 1025 tokens.
#
# Requires a POSIX shell and python3 (on Windows, run under Git Bash or WSL).
set -eu
: "${MUSE_MODEL:?set MUSE_MODEL to the pack's GGUF}"
MUSE_BIN=${MUSE_BIN:-$(dirname "$0")/../../build-muse-cuda}
MUSE_KV=${MUSE_KV:-}
MUSE_CHUNK=${MUSE_CHUNK:-256}
# MUSE_CASES picks groups for iteration: "strict" (reference 1000/2048, the slow ones), "chunk" (2049/2100),
# "tiers" (--tier-hot 44 and --kv q8), "draft" (primary plain vs DFlash), and "kvs"
# (strata-glimmer KV-split and cross-KV). Default: all five.
MUSE_CASES=${MUSE_CASES:-strict chunk tiers draft kvs}
wants() { case " $MUSE_CASES " in *" $1 "*) return 0 ;; esac; return 1; }
IDS=${1:-}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if [ -z "$IDS" ]; then                                  # 2400 pseudo-random ids, a fixed seed
    python3 - "$TMP/ids" <<'PY'
import random, sys
random.seed(7)
with open(sys.argv[1], "w") as f:
    f.write(",".join(str(random.randrange(200000)) for _ in range(2400)))
PY
    IDS=$TMP/ids
fi

# ---- strict chunk tiers: strata-muse against the strata-muse-ref exactness path ----
# every run keeps its stderr and exit status. A present but empty `gen:` line is valid (EOS as the first draw).
run_gen() {
    bin=$1 label=$2
    shift 2
    if "$bin" --model "$MUSE_MODEL" "$@" >"$TMP/$label.out" 2>"$TMP/$label.err"; then
        :
    else
        rc=$?
        echo "$label exited $rc; its stderr:" >&2
        sed 's/^/  /' "$TMP/$label.err" | tail -n 20 >&2
        return "$rc"
    fi
    if ! grep -q '^gen:' "$TMP/$label.out"; then
        echo "$label wrote no gen line; its stderr:" >&2
        sed 's/^/  /' "$TMP/$label.err" | tail -n 20 >&2
        return 1
    fi
    sed -n 's/^gen://p' "$TMP/$label.out"
}
eng() { label=$1; shift; run_gen "$MUSE_BIN/strata-muse" "$label" "$@" $MUSE_KV; }
refgen() { label=$1; shift; run_gen "$MUSE_BIN/strata-muse-ref" "$label" "$@"; }
if wants strict; then
for n in 1000 2048; do
    cut -d, -f1-$n "$IDS" > "$TMP/p"
    ref=$(refgen "strict-ref-$n" --tokens "$(cat "$TMP/p")" --n 4 --ctx 4096)
    eng=$(eng "strict-$n" --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256)
    [ "$ref" = "$eng" ] || { echo "MISMATCH at $n tokens: ref [$ref] engine [$eng]"; exit 1; }
    echo "ok $n:$ref"
done
fi
if wants chunk; then
for n in 2049 2100; do
    cut -d, -f1-$n "$IDS" > "$TMP/p"
    eng=$(eng "chunk256-$n" --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256)
    eng1=$(eng "chunk1-$n" --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 1)
    [ "$eng" = "$eng1" ] || { echo "MISMATCH at $n tokens: chunk 256 [$eng] chunk 1 [$eng1]"; exit 1; }
    echo "ok $n chunk parity:$eng"
done
fi
if wants tiers; then
cut -d, -f1-1000 "$IDS" > "$TMP/p"
ref=$(refgen tier-ref --tokens "$(cat "$TMP/p")" --n 4 --ctx 4096)
eng=$(eng tier-hot44 --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256 --tier-hot 44)
[ "$ref" = "$eng" ] || { echo "MISMATCH --tier-hot 44: ref [$ref] engine [$eng]"; exit 1; }
echo "ok --tier-hot 44:$eng"
eng=$(eng tier-q8 --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256 --kv q8)
[ "$ref" = "$eng" ] || { echo "MISMATCH --kv q8: ref [$ref] engine [$eng]"; exit 1; }
echo "ok --kv q8:$eng"
fi
if wants draft; then
: "${MUSE_DRAFT:?set MUSE_DRAFT for the primary DFlash parity case}"
cut -d, -f1-1000 "$IDS" > "$TMP/p"
plain=$(eng draft-plain --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256)
drafted=$(eng draft-on --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256 --dflash "$MUSE_DRAFT" --draft-tokens 4)
accepted=$(sed -n 's/^dflash proposed=[0-9][0-9]* accepted=\([0-9][0-9]*\)$/\1/p' "$TMP/draft-on.out")
[ "$plain" = "$drafted" ] || { echo "MISMATCH DFlash: plain [$plain] drafted [$drafted]"; exit 1; }
[ -n "$accepted" ] && [ "$accepted" -gt 0 ] || { echo "DFlash made no accepted proposal: [${accepted:-missing}]"; exit 1; }
echo "ok draft:$drafted accepted=$accepted"
fi

# ---- kvs: unified strata-glimmer KV-split and cross-KV parity ----
if wants kvs; then
EXE="$MUSE_BIN/strata-glimmer"
[ -x "$EXE.exe" ] && EXE="$EXE.exe"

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
fi
