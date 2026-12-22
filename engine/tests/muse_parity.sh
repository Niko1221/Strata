#!/bin/sh
# Compare the current Muse path (strata) to its exactness oracle, its own explicit
# dispatch, or an independently built baseline. Requires real model weights and GPU.
# MUSE_BASE_BIN=/path/to/42bb7534/build adds candidate-vs-baseline checks. A path to
# an executable is also accepted; it must implement the enhanced Muse CLI.
# Select groups with MUSE_CASES="strict chunk tiers draft dispatch baseline".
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
# Requires a POSIX shell and python3 (on Windows, run under Git Bash or WSL).
set -eu
: "${MUSE_MODEL:?set MUSE_MODEL to the pack's GGUF}"
MUSE_BIN=${MUSE_BIN:-$(dirname "$0")/../../build-muse-cuda}
MUSE_KV=${MUSE_KV:-}
MUSE_CHUNK=${MUSE_CHUNK:-256}
MUSE_CASES=${MUSE_CASES:-strict chunk tiers draft dispatch}
# The old "kvs" lane belonged to the retired, separate runtime. Fail explicitly
# rather than quietly skipping it or applying its GLIMMER_KV_SPLIT knobs to Muse.
for case_name in $MUSE_CASES; do
    case "$case_name" in
        strict|chunk|tiers|draft|dispatch|baseline) ;;
        *) echo "unknown MUSE_CASES entry: $case_name" >&2; exit 2 ;;
    esac
done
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

exe_path() {
    if [ -x "$1.exe" ]; then printf '%s\n' "$1.exe"
    elif [ -x "$1" ] && [ ! -d "$1" ]; then printf '%s\n' "$1"
    else echo "missing executable: $1" >&2; return 2
    fi
}
CANDIDATE=$(exe_path "$MUSE_BIN/strata")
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
    count=$(tr -d '\r' < "$TMP/$label.out" | awk '/^gen:/ { n++ } END { print n+0 }')
    if [ "$count" -ne 1 ]; then
        echo "$label wrote $count gen lines, expected exactly one; its stderr:" >&2
        sed 's/^/  /' "$TMP/$label.err" | tail -n 20 >&2
        return 1
    fi
    ids=$(tr -d '\r' < "$TMP/$label.out" | sed -n 's/^gen://p')
    case "$ids" in
        *[!0-9\ ]*) echo "$label wrote malformed token IDs" >&2; return 1 ;;
    esac
    printf '%s\n' "$ids"
}
eng() { label=$1; shift; run_gen "$CANDIDATE" "$label" "$@" $MUSE_KV; }
refgen() { label=$1; shift; run_gen "$(exe_path "$MUSE_BIN/strata-muse-ref")" "$label" "$@"; }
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

# Dispatch parity uses the same single implementation by explicit and automatic routing.
compare_ids() {
    if [ "$2" != "$3" ]; then
        python3 - "$1" "$2" "$3" <<'PYTHON'
import sys
label, a, b = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
left = a[i] if i < len(a) else "<end>"
right = b[i] if i < len(b) else "<end>"
print(f"MISMATCH {label}: first difference at index {i}: {left} vs {right}", file=sys.stderr)
PYTHON
        return 1
    fi
    printf 'ok %s\n' "$1"
}

if wants dispatch || wants baseline || [ -n "${MUSE_BASE_BIN:-}" ]; then
    BASELINE=
    if wants baseline || [ -n "${MUSE_BASE_BIN:-}" ]; then
        : "${MUSE_BASE_BIN:?set MUSE_BASE_BIN to the enhanced baseline build or its executable}"
        if [ -d "$MUSE_BASE_BIN" ]; then
            BASELINE=$(exe_path "$MUSE_BASE_BIN/strata-muse")
        else
            BASELINE=$(exe_path "$MUSE_BASE_BIN")
        fi
        [ ! "$BASELINE" -ef "$CANDIDATE" ] || { echo "baseline and candidate are the same file" >&2; exit 2; }
    fi
    python3 - "$IDS" "$TMP" <<'PYTHON'
from pathlib import Path
import sys
ids = Path(sys.argv[1]).read_text().replace(",", " ").split()
if not ids:
    raise SystemExit("prompt fixture has no token IDs")
for count in (11, 1025, 2057, 4105):
    Path(sys.argv[2], f"probe-{count}").write_text(",".join(ids[i % len(ids)] for i in range(count)))
PYTHON
    for len in 11 1025 2057 4105; do
        for kv in fp16 q8; do
            for draft in off on; do
                set -- --ids-file "$TMP/probe-$len" --n 16 --ctx 8192 --chunk "$MUSE_CHUNK" --kv "$kv"
                if [ "$draft" = on ]; then
                    [ -n "${MUSE_DRAFT:-}" ] || continue
                    set -- "$@" --dflash "$MUSE_DRAFT" --draft-tokens 4
                fi
                label="n=$len kv=$kv draft=$draft"
                auto=$(run_gen "$CANDIDATE" probe-auto "$@")
                if wants dispatch; then
                    explicit=$(run_gen "$CANDIDATE" probe-explicit --glimmer "$@")
                    compare_ids "explicit-vs-auto $label" "$explicit" "$auto"
                fi
                if [ -n "$BASELINE" ]; then
                    base=$(run_gen "$BASELINE" probe-base "$@")
                    compare_ids "baseline-vs-candidate $label" "$base" "$auto"
                fi
            done
        done
    done
fi
