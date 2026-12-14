#!/bin/bash
# Regression test for the draft layer's buffers being given back before process teardown (SYCL).
#
# `--spec 4` with a reply of a few hundred tokens used to end in `Segmentation fault (core dumped)` - exit 139 - after
# `decode`, `prefill` and `time to first token` had all printed.  `MtpDrafter::release()` hands back everything the
# destructor used to - the captures first, then the buffers, each pointer nulled as it goes so it is safe to call
# twice - and generate.cpp calls it, for the canonical drafter and for the batch slots' drafters, next to the buffers
# it already frees by hand before returning.
#
#   STRATA_BIN=build-sycl/strata MODEL_ARGS="--pack ... --native ... --ple-gguf ... --mtp ... \
#       --max-context 8192 --kv int8 --expert-cache auto --prefill auto --seed 1 ..." \
#       sycl/tools/test_mtp_teardown.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${STRATA_BIN:-}
[ -n "$BIN" ] && [ -x "$BIN" ] && [ -n "${MODEL_ARGS:-}" ] || { echo "usage: STRATA_BIN=<strata> MODEL_ARGS=\"...\" $0"; exit 2; }

ARMS=("--spec 4 --max-new 512" "--spec 4 --max-new 512" "--spec 4 --max-new 192" "--spec 3 --max-new 512")
FAILED=""
for arm in "${ARMS[@]}"; do
    OUT=$(mktemp)
    timeout "${TEARDOWN_TIMEOUT:-900}" "$BIN" $MODEL_ARGS $arm \
        --tokens-file "$HERE/data/prompt_deadlock_2744.tok" > "$OUT" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        FAILED="$FAILED  $arm -> exit $rc\n"
        grep -oE "terminate called[^\n]*|what\(\):  [^\n]*" "$OUT" | head -2 | sed 's/^/    /'
        tail -2 "$OUT" | sed 's/^/    /'
    fi
    rm -f "$OUT"
    sleep "${TEARDOWN_GAP:-4}"
done
if [ -n "$FAILED" ]; then
    printf 'FAIL: a run that finished generating did not exit cleanly:\n%b' "$FAILED"
    echo "the draft layer's buffers have to be given back while the device is still there"
    exit 1
fi
echo "PASS: ${#ARMS[@]} speculation arms generated their full reply and exited 0"
exit 0
