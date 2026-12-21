#!/bin/sh
# muse_parity.sh — greedy parity of the serve engine against the exactness path.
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
set -eu
: "${MUSE_MODEL:?set MUSE_MODEL to the pack's GGUF}"
MUSE_BIN=${MUSE_BIN:-$(dirname "$0")/../../build-muse-cuda}
MUSE_KV=${MUSE_KV:-}
# MUSE_CASES picks groups for iteration: "strict" (reference 1000/2048, the slow ones), "chunk" (2049/2100),
# "tiers" (--tier-hot 44 and --kv q8). Default: all three, the gate a release runs.
MUSE_CASES=${MUSE_CASES:-strict chunk tiers}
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
# every engine run keeps its stderr, so a dead engine is a named failure rather than an empty gen line
eng() {
    out=$("$MUSE_BIN/strata-muse" --model "$MUSE_MODEL" "$@" $MUSE_KV 2>"$TMP/err" | sed -n 's/^gen://p') || true
    if [ -z "$out" ]; then
        echo "the engine wrote no gen line; its stderr:" >&2
        sed 's/^/  /' "$TMP/err" | tail -20 >&2
        return 1
    fi
    printf '%s' "$out"
}
if wants strict; then
for n in 1000 2048; do
    cut -d, -f1-$n "$IDS" > "$TMP/p"
    ref=$("$MUSE_BIN/strata-muse-ref" --model "$MUSE_MODEL" --tokens "$(cat "$TMP/p")" --n 4 --ctx 4096 2>/dev/null | sed -n 's/^gen://p')
    eng=$(eng --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256)
    [ "$ref" = "$eng" ] || { echo "MISMATCH at $n tokens: ref [$ref] engine [$eng]"; exit 1; }
    echo "ok $n:$ref"
done
fi
if wants chunk; then
for n in 2049 2100; do
    cut -d, -f1-$n "$IDS" > "$TMP/p"
    eng=$(eng --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256)
    eng1=$(eng --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 1)
    [ "$eng" = "$eng1" ] || { echo "MISMATCH at $n tokens: chunk 256 [$eng] chunk 1 [$eng1]"; exit 1; }
    echo "ok $n chunk parity:$eng"
done
fi
if wants tiers; then
cut -d, -f1-1000 "$IDS" > "$TMP/p"
for extra in "--tier-hot 44" "--kv q8"; do
    ref=$("$MUSE_BIN/strata-muse-ref" --model "$MUSE_MODEL" --tokens "$(cat "$TMP/p")" --n 4 --ctx 4096 2>/dev/null | sed -n 's/^gen://p')
    eng=$(eng --ids-file "$TMP/p" --n 4 --ctx 4096 --chunk 256 $extra)
    [ "$ref" = "$eng" ] || { echo "MISMATCH $extra: ref [$ref] engine [$eng]"; exit 1; }
    echo "ok $extra:$eng"
done
fi
