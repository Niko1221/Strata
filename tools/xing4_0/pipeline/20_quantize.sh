#!/bin/bash
# Step 2: HF BF16 -> GGUF quantized (default IQ4_XS, ~15.6 GiB).
#
#   ./20_quantize.sh [iq4_xs|q6_k|q4_k]
#
# Uses terminal/tools/xing4_convert.py (row-shard + XING4_QUANT_WORKERS parallel).
# The tensor plan of an existing official GGUF can be compared first with --check.
# Idempotent: an existing finished .gguf (matching name) is kept.
set -euo pipefail

OUTTYPE="${1:-iq4_xs}"
REPO="${REPO:-/work/Strata}"
HF_DIR="${HF_DIR:-/data/xing4/pipeline/hf/Xing4.0-29B-A4B}"
OUT_DIR="${OUT_DIR:-/data/xing4/pipeline/gguf}"
WORKERS="${XING4_QUANT_WORKERS:-$(nproc)}"
GOLDEN="${GOLDEN:-/data/xing4/Xing4.0-29B-A4B-GGUF/Xing4.0-29B-A4B-Q4_K.gguf}"   # optional plan check
TOKENIZER_FROM="${TOKENIZER_FROM:-}"   # an existing xing4_0 GGUF to copy the tokenizer arrays from

[ -d "$HF_DIR" ] || { echo "[quantize] missing HF dir: $HF_DIR (run 10_download.py)" >&2; exit 2; }
mkdir -p "$OUT_DIR"

case "$OUTTYPE" in
  iq4_xs) OUT="$OUT_DIR/xing4_0-29b-iq4_xs.gguf" ;;
  q6_k)   OUT="$OUT_DIR/xing4_0-29b-q6_k.gguf" ;;
  q4_k)   OUT="$OUT_DIR/xing4_0-29b-q4_k.gguf" ;;
  *) echo "[quantize] unknown outtype: $OUTTYPE" >&2; exit 2 ;;
esac

if [ -s "$OUT" ]; then
  echo "[quantize] already exists: $OUT ($(du -h "$OUT" | cut -f1)), kept"
  exit 0
fi

# Cap the workers: each one holds a shard slice in memory; a 64-core box does not need 64.
[ "$WORKERS" -gt 16 ] && WORKERS=16

cd "$REPO"
EXTRA=()
[ -n "$TOKENIZER_FROM" ] && EXTRA+=(--tokenizer-from "$TOKENIZER_FROM")

# Check the tensor plan against the official GGUF FIRST (seconds); a mismatch fails before
# the 1-2 hour quantization spends anything. --check only reads the HF dir and the golden.
if [ -s "$GOLDEN" ]; then
  echo "[quantize] checking the tensor plan against: $GOLDEN"
  python3 terminal/tools/xing4_convert.py --model "$HF_DIR" --check "$GOLDEN" --outtype "$OUTTYPE"
fi

echo "[quantize] $HF_DIR -> $OUT (outtype $OUTTYPE, workers $WORKERS)"
XING4_QUANT_WORKERS="$WORKERS" python3 terminal/tools/xing4_convert.py \
  --model "$HF_DIR" --out "$OUT" --outtype "$OUTTYPE" "${EXTRA[@]}"

echo "[quantize] done: $OUT ($(du -h "$OUT" | cut -f1))"
