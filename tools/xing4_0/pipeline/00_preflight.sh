#!/bin/bash
# Step 0: fail fast, before the 58 GiB download or the 1-2 h quantization.
#
#   ./00_preflight.sh              # everything
#   ./00_preflight.sh quick        # tools + deps only (no disk-space model check)
#
# Checks: the container/toolchain (cmake, ninja, nvcc), the python deps per step
# (modelscope/numpy/sentencepiece), GPU presence and arch, and disk headroom for
# the whole pipeline (~58 GiB HF + ~16 GiB GGUF + ~1 GiB build on the same mount).
set -uo pipefail

QUICK="${1:-}"
REPO="${REPO:-/work/Strata}"
PIPELINE_DIR="${PIPELINE_DIR:-/data/xing4/pipeline}"
HF_OUT="${HF_OUT:-$PIPELINE_DIR/hf}"
GGUF_OUT="${GGUF_OUT:-$PIPELINE_DIR/gguf}"

fail=0
ok()   { echo "  [ok]   $*"; }
miss() { echo "  [MISS] $*" >&2; fail=1; }

echo "== 00_preflight: tools =="
command -v cmake >/dev/null || PATH="/venv/bin:$PATH"; export PATH
for t in cmake ninja nvcc python3 curl; do
  command -v "$t" >/dev/null && ok "$t: $(command -v $t)" || miss "$t not on PATH"
done
[ -x /usr/local/cuda/bin/nvcc ] && ok "CUDA toolkit at /usr/local/cuda" || echo "  [note] /usr/local/cuda absent (nvcc may live elsewhere)"

echo "== 00_preflight: python deps =="
# The venv's site-packages can be read-only; this pipeline installs its extra deps to
# pydeps/ inside the pipeline dir (see README), picked up through PYTHONPATH.
PYDEPS="${PYDEPS:-$PIPELINE_DIR/pydeps}"
[ -d "$PYDEPS" ] && export PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
py() { python3 -c "$1" 2>/dev/null; }
py "import numpy"            && ok "numpy (quantize, bench)"    || miss "numpy: pip install numpy"
py "import sentencepiece"    && ok "sentencepiece (tokenizer)"  || miss "sentencepiece: pip install --target $PYDEPS sentencepiece"
py "from modelscope.hub.snapshot_download import snapshot_download" \
                             && ok "modelscope (download)"                  || miss "modelscope: pip install --target $PYDEPS modelscope (or --source hf + huggingface_hub)"

echo "== 00_preflight: repo =="
[ -d "$REPO/engine" ] && [ -f "$REPO/terminal/tools/xing4_convert.py" ] \
  && ok "repo checkout: $REPO" || miss "repo not found at $REPO (set REPO=)"

if [ "$QUICK" != "quick" ]; then
  echo "== 00_preflight: GPU =="
  if command -v nvidia-smi >/dev/null; then
    gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -n "$gpu" ] && ok "GPU: $gpu" || miss "nvidia-smi answered nothing"
    # The serving profile needs ~14.9 GiB (IQ4_XS, 56 slots, KV q8_0, 32K context).
    [ -n "${free_mib:-}" ] && [ "$free_mib" -ge 15000 ] \
      && ok "free VRAM ${free_mib} MiB (need ~15000)" \
      || echo "  [note] free VRAM ${free_mib:-?} MiB < 15000: another service may hold the card (stop it before 40_serve.sh)"
  else
    echo "  [note] nvidia-smi absent: build/quantize still work; serving needs a GPU"
  fi

  echo "== 00_preflight: disk =="
  ROOT_DIR=$(dirname "$HF_OUT")
  if [ -d "$ROOT_DIR" ]; then
    free_gib=$(df -BG --output=avail "$ROOT_DIR" 2>/dev/null | tail -1 | tr -dc '0-9')
    need=80   # 58 HF + ~16 GGUF + build + slack
    [ -n "${free_gib:-}" ] && [ "$free_gib" -ge "$need" ] \
      && ok "free ${free_gib} GiB on $ROOT_DIR (need ~$need)" \
      || miss "only ${free_gib:-?} GiB free on $ROOT_DIR (need ~$need for HF + GGUF)"
  else
    echo "  [note] $ROOT_DIR does not exist yet; create it (the container mounts /data)"
  fi
fi

if [ "$fail" = 0 ]; then echo "== 00_preflight: PASS =="; else echo "== 00_preflight: FAIL (fix the MISS lines) ==" >&2; exit 1; fi
