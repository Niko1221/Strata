#!/bin/bash
# Step 4: write the fast-GPU-sampling profile and serve the model (default 8096).
#
#   ./40_serve.sh                 # start (or restart) on 8096
#   PORT=9096 ./40_serve.sh       # another port
#   ./40_serve.sh stop            # stop this pipeline's service only
#
# The profile carries the 2026-12-22 validated speed env: 56-slot global expert pool,
# KV q8_0, live split, request pools, long-prompt pool lending and the GPU sampler
# (without it, a sampled request sorts the 131k vocabulary on one host core and
# decodes at half speed). The engine binary comes from 30_build.sh.
set -euo pipefail

PORT="${PORT:-8096}"
REPO="${REPO:-/work/Strata}"
BIN="${BIN:-/data/xing4/pipeline/bin/strata-xing4-sm75}"
GGUF="${GGUF:-/data/xing4/pipeline/gguf/xing4_0-29b-iq4_xs.gguf}"
PROFILE_DIR="${PROFILE_DIR:-/data/xing4/pipeline}"
LOG_BASE="${LOG_BASE:-/tmp/pipeline-xing4}"
EXE_BIN="${EXE_BIN:-/data/xing4/bin/strata-x874-gpusampler}"   # falls back to this when $BIN is absent
TOKENIZER_PACK="${TOKENIZER_PACK:-$PROFILE_DIR/pack/tokenizer}"

[ -s "$BIN" ] || BIN="$EXE_BIN"
[ -s "$GGUF" ] || { echo "[serve] missing GGUF: $GGUF (run 20_quantize.sh)" >&2; exit 2; }
[ -x "$BIN" ] || { echo "[serve] missing engine binary: $BIN (run 30_build.sh)" >&2; exit 2; }

# The tokenizer pack is pure Python too (strata_tokenizer.py): it unpacks vocab/scores/template
# from the quantized GGUF itself. Reused when present; the pack the repo's own profile uses
# (/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer) was made the same way.
PYDEPS="${PYDEPS:-$PROFILE_DIR/pydeps}"
[ -d "$PYDEPS" ] && export PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
if [ ! -s "$TOKENIZER_PACK/tokenizer.json" ]; then
  echo "[serve] building the tokenizer pack from: $GGUF"
  python3 "$REPO/terminal/tools/strata_tokenizer.py" --gguf "$GGUF" \
          --out "$(dirname "$TOKENIZER_PACK")" --check
fi
[ -s "$TOKENIZER_PACK/tokenizer.json" ] || { echo "[serve] tokenizer pack failed" >&2; exit 2; }

PROFILE="$PROFILE_DIR/strata-pipeline-xing4.json"
# The model id must follow the quant type: 50_bench.py and every client select by it.
case "$GGUF" in
  *iq4_xs*) MODEL_NAME="xing4-29b-a4b-iq4xs" ;;
  *q6_k*)   MODEL_NAME="xing4-29b-a4b-q6k" ;;
  *q4_k*)   MODEL_NAME="xing4-29b-a4b-q4k" ;;
  *)        MODEL_NAME="xing4-29b-a4b" ;;
esac

stop_pipeline() {
  # Match by the pipeline's own profile path and the engine's --native GGUF, never by the
  # binary name alone: another 8096 profile may share the same engine binary.
  local p
  for p in $(ps -eo pid,args | awk -v prof="$PROFILE" '$0 ~ "strata.py serve --profile "prof {print $1}'); do
    echo "[serve] stopping launcher pid=$p"; kill -TERM "$p" 2>/dev/null || true
  done
  for p in $(ps -eo pid,args | awk -v gguf="$GGUF" '$0 ~ "xing4[a-z0-9-]* --serve" && $0 ~ gguf {print $1}'); do
    echo "[serve] stopping engine pid=$p"; kill -TERM "$p" 2>/dev/null || true
  done
  for _ in $(seq 1 60); do
    curl -sS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "[serve] $PORT down"; return 0; }
    sleep 1
  done
  echo "[serve] WARN: $PORT still answering after stop" >&2
}

if [ "${1:-}" = "stop" ]; then stop_pipeline; exit 0; fi

cat > "$PROFILE" <<EOF
{
 "exe": "$BIN",
 "args": ["--native", "$GGUF", "--context", "32768", "--chunk", "64",
          "--expert-cache-slots", "56", "--spec", "0"],
 "cwd": "$REPO/terminal",
 "env": {
  "STRATA_XING4_TOKEN_EMBD_HOST": "1",
  "STRATA_XING4_CACHE_POLICY": "global",
  "STRATA_XING4_CACHE_PROFILE": "1",
  "STRATA_XING4_OVERLAP": "1",
  "STRATA_XING4_KV": "q8_0",
  "STRATA_XING4_IQ4XS_DECODE": "fast",
  "STRATA_XING4_ATTN_SPLIT_LIVE": "1",
  "STRATA_XING4_REQ_POOL": "1",
  "STRATA_XING4_LONG_PREFILL": "1",
  "STRATA_XING4_MOE_MMQ": "1",
  "STRATA_XING4_MOE_FUSED": "1",
  "STRATA_PF_FUSED": "1",
  "STRATA_PF_FUSED_SM75": "1",
  "STRATA_XING4_SHARED_FUSED": "1",
  "STRATA_XING4_ATTN_MMA_MIN_CC": "750",
  "STRATA_XING4_MLA_PRE": "1",
  "STRATA_XING4_MLA_PRE_MIN_TOK": "32",
  "STRATA_XING4_MLA_PRE_STRICT": "1",
  "STRATA_GGUF_PIN": "1",
  "STRATA_XING4_STAGE_PREFETCH": "1",
  "STRATA_XING4_GPU_SAMPLE": "1"
 },
 "tokenizer": "$TOKENIZER_PACK",
 "model_name": "$MODEL_NAME",
 "arch": "xing4_0",
 "log": "$LOG_BASE-engine.log",
 "lib_dirs": [],
 "port": $PORT,
 "reasoning_loop_recovery": "recover",
 "reasoning_budget_tokens": 2048,
 "max_queue": 4,
 "queue_timeout": 90,
 "engine_silence_s": 1800,
 "decode_silence_s": 180,
 "drafting": "off",
 "gpu": 0,
 "gpus_asked": true
}
EOF
echo "[serve] profile written: $PROFILE"

# Free the port if this profile's earlier run is still up (other 8096 profiles: stop them yourself).
if curl -sS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "[serve] port $PORT busy; stopping this pipeline's earlier run"
  stop_pipeline || true
fi

cd "$REPO"
setsid nohup ./terminal/bin/strata serve --profile "$PROFILE" --host 0.0.0.0 --port "$PORT" \
  --output jsonl >> "$LOG_BASE-launcher.log" 2>&1 < /dev/null &
LAUNCHER_PID=$!
echo "[serve] launcher pid=$LAUNCHER_PID"

for i in $(seq 1 300); do
  # The launcher exiting early (a bad profile, a missing file) must not wait out 300 s.
  if ! kill -0 "$LAUNCHER_PID" 2>/dev/null; then
    echo "[serve] launcher pid=$LAUNCHER_PID exited before ready; tail $LOG_BASE-launcher.log:" >&2
    tail -20 "$LOG_BASE-launcher.log" >&2
    exit 1
  fi
  # Ready must be THIS launcher's service: "model" matches the profile's name, so a stale
  # answer from whatever else holds the port is not mistaken for readiness.
  h=$(curl -sS -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  case "$h" in
    *'"loaded": true'*|*'"model_name": "'*)
      case "$h" in
        *"$MODEL_NAME"*)
          ip=$(hostname -I 2>/dev/null | awk '{print $1}')
          echo "[serve] ready after ~${i}s"
          echo "[serve] chat UI:   http://${ip:-<container-host>}:$PORT/"
          echo "[serve] OpenAI:    http://${ip:-<container-host>}:$PORT/v1/chat/completions  (model: $MODEL_NAME)"
          echo "[serve] logs: $LOG_BASE-launcher.log / $LOG_BASE-engine.log"
          exit 0 ;;
      esac
      ;;
  esac
  sleep 1
done
echo "[serve] not ready after 300s; tail $LOG_BASE-launcher.log:" >&2
tail -30 "$LOG_BASE-launcher.log" >&2
exit 1
