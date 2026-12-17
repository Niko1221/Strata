#!/usr/bin/env bash
# tests/q4lite/q4_vision_gate.sh - the picture reader of strata-q4-lite against strata-vision (the reader the GGUF build and the Mac use), image by image.
#
#   q4_vision_gate.sh <worktree> <Qwen4-35B-A3B-Vision.strata> <out dir> [gpu|cpu]
#
# Needs in <worktree>: build/strata-q4-lite (cmake -S engine/src/q4lite -B build), bv/bin/strata-vision and bv/own/strata-vision-own-compare (cmake -S terminal/tools/vision -B bv -DSTRATA_VISION_CUDA=ON
# [-DSTRATA_VISION_HIP=ON ...] and the two targets), terminal/bin/strata-prepare (its qwen4-vision-gguf command writes the mmproj) and a Python with Pillow (the test pictures).  Per picture it writes the reference
# embeddings (strata-vision on the mmproj converted from the same Vision.strata) and ours (strata-q4-lite --encode-image) and prints the comparison line of strata-vision-own-compare:
# global cosine, the smallest and the mean per-token cosine, max |a - b|.  The gate is global >= 0.999 and tokmean >= 0.999 for every picture (tokmin, the worst single token, is reported).
set -u
W="${1:?worktree}"; V="${2:?Vision.strata}"; OUT="${3:?out dir}"; DEV="${4:-gpu}"
ENG="$W/build/strata-q4-lite"; VIS="$W/bv/bin/strata-vision"; CMP="$W/bv/own/strata-vision-own-compare"
mkdir -p "$OUT/pics"
PY="${PYTHON:-python3}"
if [ ! -f "$OUT/mmproj.gguf" ]; then
  "$W/terminal/bin/strata-prepare" qwen4-vision-gguf --strata "$V" --out "$OUT/mmproj.gguf" ${MANIFEST:+--manifest "$MANIFEST"} || { echo "GATE-VISION convert failed"; exit 2; }
fi
if [ ! -f "$OUT/pics/made" ]; then
  "$PY" "$W/terminal/tools/vision/own/make_test_images.py" "$OUT/pics" > "$OUT/pics/made" || { echo "GATE-VISION make images failed"; exit 2; }
fi
REFFLAG=""; [ "$DEV" = "gpu" ] && [ -z "${REF_CPU:-}" ] && REFFLAG="--gpu"   # REF_CPU=1: the reference reader runs on the CPU (a box whose card has no strata-vision build)
fail=0; n=0
for img in "$OUT"/pics/*.png "$OUT"/pics/*.jpg "$OUT"/pics/*.bmp; do
  [ -f "$img" ] || continue
  stem="$(basename "$img")"; ext="${img##*.}"; stem="${stem%.*}_$ext"
  rm -f "$OUT/q4_$stem.sve"; [ -n "${REF_ONLY:-}" ] && rm -f "$OUT/ref_$stem.sve"
  # reference: the resident reader, one picture (the protocol: ENC <image> <output>); max tokens 1024 like the server's GPU default
  [ -f "$OUT/ref_$stem.sve" ] || printf 'ENC %s %s\nQUIT\n' "$img" "$OUT/ref_$stem.sve" | "$VIS" --mmproj "$OUT/mmproj.gguf" $REFFLAG --max-tokens 1024 > "$OUT/ref_$stem.log" 2>&1
  [ -n "${REF_ONLY:-}" ] && continue   # phase A (no card): the reference records only
  "$ENG" --vision "$V" --vision-device "$DEV" --encode-image "$img" --out "$OUT/q4_$stem.sve" > "$OUT/q4_$stem.log" 2>&1
  n=$((n+1))
  if [ ! -f "$OUT/ref_$stem.sve" ] || [ ! -f "$OUT/q4_$stem.sve" ]; then
    echo "GATE-VISION $stem.$ext: MISSING (ref $(tail -1 "$OUT/ref_$stem.log" | cut -c1-100) | ours $(tail -1 "$OUT/q4_$stem.log" | cut -c1-100))"; fail=$((fail+1)); continue
  fi
  line="$("$CMP" "$OUT/ref_$stem.sve" "$OUT/q4_$stem.sve" 2>&1 | tail -1)"
  echo "GATE-VISION $stem.$ext: $line"
  case "$line" in MISMATCH*) fail=$((fail+1)); continue;; esac
  g="$(echo "$line" | sed -n 's/.*global=\([0-9.]*\).*/\1/p')"; m="$(echo "$line" | sed -n 's/.*tokmean=\([0-9.]*\).*/\1/p')"
  "$PY" -I -c "import sys; sys.exit(0 if float('${g:-0}') >= 0.999 and float('${m:-0}') >= 0.999 else 1)" || { echo "GATE-VISION $stem.$ext: BELOW 0.999"; fail=$((fail+1)); }
done
echo "GATE-VISION pictures=$n failed=$fail device=$DEV"
[ "$fail" -eq 0 ] && [ "$n" -gt 0 ]
