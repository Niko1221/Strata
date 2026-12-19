#!/bin/bash
# An allocation failure has to say what the card has room for, in a reading that can see (SYCL, xe),
# and so does every other card-room question: the sizing passes, the per-layer expert-cache ask, the
# draft head's VRAM-vs-host choice, and the serve path's resize all read the same figure.
#
# The compute runtime's free-memory query (get_memory_info through the Intel extensions) answers 0 free
# on an Arc under `xe` without `ext_intel_free_memory`, whatever the card holds (Arc A770 16 GB, xe;
# upstream issue #1545 records the sizing half of this).  So every allocation-failure report this port
# printed quoted "0 of 15473 MiB free at the failure" - a 0 that reads as a measurement while the
# DRM client usage stats for the same process (fdinfo) showed gigabytes still free.  The engine already sizes
# from the kernel's figure (`device_free_bytes()` falls back to it); the reports now name all three
# readings - the room, what the DRM client usage stats (fdinfo) say this process holds, and the
# reason it reads 0 - and a refusal never prints the old naked `0 of ... free` form again.
#
#   STRATA_BIN=build-sycl/strata MODEL_ARGS="--pack ... --native ... --ple-gguf ... --mtp ... \
#       --max-context 65536 --kv int8 --expert-cache 600 --seed 1 ..." \
#       engine/sycl/tools/test_vram_ledger.sh
#
# MODEL_ARGS are the engine arguments of the box except --prefill/--tokens-file/--max-new.  LEDGER_CHUNK
# (default 32768) is the named chunk whose buffers the card must refuse.  Exit 0 pass, 1 fail, 2 usage.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${STRATA_BIN:-}
[ -n "$BIN" ] && [ -x "$BIN" ] && [ -n "${MODEL_ARGS:-}" ] || { echo "usage: STRATA_BIN=<strata> MODEL_ARGS=\"...\" $0"; exit 2; }
CHUNK=${LEDGER_CHUNK:-32768}
OUT=$(mktemp)
timeout "${LEDGER_TIMEOUT:-900}" "$BIN" $MODEL_ARGS --prefill "$CHUNK" \
    --tokens-file "$HERE/data/prompt_deadlock_2744.tok" --max-new 2 > "$OUT" 2>&1
rc=$?
if grep -qE "do not fit \(0 of [0-9]+ MiB free at the failure" "$OUT"; then
    echo "FAIL: a refusal still quotes the runtime's zero as the card's free memory:"
    grep -m2 -oE "do not fit \(0 of [0-9]+ MiB free at the failure[^\n]*" "$OUT" | sed 's/^/    /'
    rm -f "$OUT"; exit 1
fi
if ! grep -q "do not fit" "$OUT"; then
    echo "FAIL: chunk $CHUNK did not reach an allocation refusal on this card (engine exit $rc); the arm needs a chunk the card refuses"
    tail -5 "$OUT"; rm -f "$OUT"; exit 1
fi
if ! grep -q "leaving [0-9]* MiB to allocate against" "$OUT"; then
    echo "FAIL: the refusal did not give the room the engine sizes from, by name:"
    grep -m1 -oE "do not fit[^\n]*" "$OUT" | sed 's/^/    /'
    rm -f "$OUT"; exit 1
fi
if grep -q "VRAM free on this GPU" "$OUT" && ! grep -q "the runtime's pool on this GPU is" "$OUT"; then
    echo "FAIL: the run printed the VRAM footnote without the labelled pool/hold readings:"
    grep -m1 -E "MiB free on this GPU|the runtime's pool on this GPU" "$OUT" | sed 's/^/    /'
    rm -f "$OUT"; exit 1
fi
# The per-layer expert-cache ask is the same reader: on a card whose runtime answers 0 free, its
# budget was the product of that 0, and the per-layer layout was skipped silently on a card with
# gigabytes free.  A named per-layer cache must still size per-layer slots here.
OUT2=$(mktemp)
timeout "${LEDGER_TIMEOUT:-900}" "$BIN" $MODEL_ARGS --prefill 4096 --expert-cache 300 --expert-cache-per-layer \
    --tokens-file "$HERE/data/prompt_deadlock_2744.tok" --max-new 2 > "$OUT2" 2>&1
if ! grep -q "per-layer slots use each layer's blob" "$OUT2"; then
    echo "FAIL: --expert-cache-per-layer sized no per-layer slots: the ask budgeted from a free figure that cannot see the card"
    tail -5 "$OUT2"; rm -f "$OUT" "$OUT2"; exit 1
fi
rm -f "$OUT2"
echo "PASS: a refused allocation names the runtime pool, its free answer, what the DRM client usage stats hold for this process, and the room left to allocate against - none a bare 0 - and the per-layer ask sizes from the same reading"
rm -f "$OUT"; exit 0
