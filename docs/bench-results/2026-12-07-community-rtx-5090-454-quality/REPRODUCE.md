# Reproduce the RTX 5090 quality run

## Read the recorded results

Run these commands in Bash from the root of a Strata checkout containing this report. The first command-line summary uses only Python's standard library and the attached measurements.

```bash
REPO=$(git rev-parse --show-toplevel)
REPORT="$REPO/docs/bench-results/2026-12-07-community-rtx-5090-454-quality"
CORPUS="$REPO/docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality"
RUN=$(mktemp -d)
mkdir -p "$RUN/data"
python3 -B "$REPORT/summarize.py"
```

To regrade, supply the `tasks.jsonl` built by the original study, or rebuild it below. The first two inputs are public files. The original prep script also reads the MMLU-Pro test split from the Hugging Face datasets server. The measured SHA-256 is `c3f475be474ef820eb32e52fbf63a551fa7e51e62a9d2ca3cfb86e15166d991b` with CRLF and `139097dbaf60c8894279180764a332fa82fb54be37c807d8aa5a8e645a68cc10` with LF. The two versions have the same 454 JSON records in the same order. [Corpus and scoring rules](../2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality/README.md)

```bash
curl -fL https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz -o "$RUN/data/HumanEval.jsonl.gz"
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o "$RUN/data/gsm8k_test.jsonl"
python3 "$CORPUS/prep.py" "$RUN/data"
sha256sum "$RUN/data/tasks.jsonl"
python3 -B "$CORPUS/score.py" "$RUN/data/tasks.jsonl" \
  "A1=$REPORT/answers/A1.jsonl" "A2=$REPORT/answers/A2.jsonl" "A3=$REPORT/answers/A3.jsonl"
```

The three JSONL files contain each formal first answer as input to the upstream scorer. HumanEval retains the complete final text used to execute the problem tests. GSM8K retains the last numeric match used by the rubric, including its last-number fallback. MMLU-Pro retains the last matched choice. An empty field means there was no matching answer. The hash in `requests.csv` covers the full, original UTF-8 final text for all suites. Reasoning text stays out of the scoring files.

## Prepare the measured deployments

Use Python 3.12, a C++ compiler, CMake, Ninja, CUDA 13.0 and the Hugging Face `hf` CLI for these Linux commands. Strata was built with GCC 13.3 in the CUDA 13.0.2 Ubuntu 24.04 development image. The command builds the executable used in the report. The model conversion tools use the measured checkout's Terminal dependencies. [Build and model provenance](deployments.json)

```bash
export STRATA_SRC="$RUN/Strata-measured" STRATA_BUILD="$RUN/build" PREPARED="$RUN/prepared"
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_LIB="$CUDA_HOME/targets/x86_64-linux/lib" PATH="$CUDA_HOME/bin:$PATH"
export GGUF="$RUN/gguf/UD-Q4_K_XL" TOKENIZER="$RUN/tokenizer-source/tokenizer"
git worktree add --detach "$STRATA_SRC" 209be8e612f987e3f1ccb76f74e2dd16368106eb
python3 -m venv "$RUN/strata-env"
PY="$RUN/strata-env/bin/python"
"$PY" -m pip install -r "$STRATA_SRC/terminal/requirements.txt"
cmake -S "$STRATA_SRC/engine" -B "$STRATA_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_BUILD_HY4_FLASH=OFF
cmake --build "$STRATA_BUILD" --parallel 2 --target strata

hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include 'UD-Q4_K_XL/*.gguf' --local-dir "$RUN/gguf"
hf download strata-engine/Qwen4-35B-A3B-Strata --revision e41f3637798568c4e0f7844bf14c217bbbe0f69e \
  --include 'tokenizer/*' --local-dir "$RUN/tokenizer-source"
T="$STRATA_SRC/terminal/tools"
mkdir -p "$PREPARED" "$RUN/mtp-bf16"
"$PY" "$T/qwen4_split_gguf.py" --gguf "$GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --out "$PREPARED/trunk40.gguf"
"$PY" "$T/iq_pack.py" --gguf "$PREPARED/trunk40.gguf" --out "$PREPARED/pack-UD-Q4_K_XL" --compat-bf16
PYTHONPATH="$STRATA_SRC/terminal:$T" "$PY" - <<'PY'
import os
from pathlib import Path
from strata_control import qwen4_family
from strata_tokenizer import extract_hf
prepared = Path(os.environ["PREPARED"])
qwen4_family.write_uniform_profile(prepared / "expert-profile-40x256.bin")
extract_hf(os.environ["TOKENIZER"], prepared / "pack-UD-Q4_K_XL", pre="qwen35")
PY
"$PY" "$T/mtp_fetch.py" fetch --out "$RUN/mtp-bf16" \
  --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/
"$PY" "$T/mtp_pack.py" --src "$RUN/mtp-bf16" --experts q8_0 --out "$RUN/mtp-q8_0.gguf"
"$PY" "$T/mtp_rt.py" --gguf "$RUN/mtp-q8_0.gguf" --out "$PREPARED/mtp-rt"
```

A3 used vLLM 0.34.0, PyTorch 2.14.0+cu130 and the vendor checkpoint. Its ModelOpt metadata lists 193 NVFP4 and 208 FP8 module recipes. The commands below use a separate Python 3.12 environment. Keep its compilation caches between launches. [Installed vLLM package versions](config/vllm-packages.txt)

```bash
export NV_MODEL="$RUN/nvidia"
hf download nvidia/Qwen3.8-27B-NVFP4 --revision 482ca0f3832238542f8f5295dde86b5f22711d80 --local-dir "$NV_MODEL"
uv venv --python 3.12 "$RUN/vllm-env"
uv pip install --python "$RUN/vllm-env/bin/python" -r "$REPORT/config/vllm-packages.txt"
VV="$RUN/vllm-env/bin/vllm"
export MAX_JOBS=2 TORCHINDUCTOR_COMPILE_THREADS=2 TOKENIZERS_PARALLELISM=false
```

The first A3 pilot used a conda GCC 13.4 compiler with Ubuntu Python development headers. On that combination Triton needed the multiarch Python include directory exposed to the compiler. [Recorded failure](service-excerpts.txt)

```bash
mkdir -p "$RUN/py-include/x86_64-linux-gnu"
ln -s /usr/include/x86_64-linux-gnu/python3.12 "$RUN/py-include/x86_64-linux-gnu/python3.12"
export CPATH="$RUN/py-include${CPATH:+:$CPATH}"
```

## Replay the measured requests

The server and the measurement client used separate revisions. Set up the client once. The attached Python files are the versions used to record and score the stream journals. The diff connects the corpus runner and scorer to the streaming transport and exposes each SSE event's timestamp. Apply it in the separate client checkout. The server runs from the measured engine checkout above. [Original benchmark discussion](https://github.com/Niko1221/Strata/pull/8389) · [Collector sources](collector/)

```bash
CLIENT="$RUN/Strata-client"
BASE=4bc3f3ca67bcd492c9884b03675e7900c267cb2c
git fetch https://github.com/Niko1221/Strata.git "$BASE"
git worktree add --detach "$CLIENT" "$BASE"
git -C "$CLIENT" apply --unidiff-zero "$REPORT/collector/streaming.patch"
MEASURE="$CLIENT/docs/bench-results/2026-12-06-community-rtx-4070-qwen4-35b-a3b-ud-q4-k-xl/quality"
cp "$REPORT/collector/"*.py "$MEASURE/"
```

Start one service at a time. For A1 or A2, choose the arm and expand its recorded JSON into a fresh session directory. Only filesystem paths and the loopback port have been made portable. Each example backgrounds the server so that the client can run in the same shell.

```bash
ARM=A1
SESSION=$(mktemp -d "$RUN/session-$ARM-XXXXXX")
export ENGINE_LOG="$SESSION/engine.log" STRATA_DATA_DIR="$SESSION/strata-data" TOKENIZERS_PARALLELISM=false
"$PY" - "$REPORT/config/$ARM.json" "$SESSION/server.json" <<'PY'
import json, os, sys
from pathlib import Path
def expand(value):
    if isinstance(value, list):
        return [expand(item) for item in value]
    return os.path.expandvars(value) if isinstance(value, str) else value
source, dest = map(Path, sys.argv[1:])
cfg = {key: expand(value) for key, value in json.loads(source.read_text()).items()}
dest.write_text(json.dumps(cfg, indent=2))
PY
PYTHONPATH="$STRATA_SRC/terminal" "$PY" -m serve.server --engine strata \
  --config "$SESSION/server.json" --host 127.0.0.1 --port 8080 > "$SESSION/service.log" 2>&1 &
SERVER_PID=$!
```

For A3 use its own server command.

```bash
ARM=A3
SESSION=$(mktemp -d "$RUN/session-$ARM-XXXXXX")
"$VV" serve "$NV_MODEL" --served-model-name nvfp4-quality --reasoning-parser qwen3 \
  --max-model-len 32768 --max-num-seqs 1 --generation-config vllm \
  --host 127.0.0.1 --port 8080 > "$SESSION/service.log" 2>&1 &
SERVER_PID=$!
```

Run the client block once per fresh service after `/v1/models` responds. The two warmups use the same prompt. Set `PHASE=pilot` or `PHASE=latency` to select the first four tasks of each suite. The study ran one pilot and one full quality set per arm in A1, A2, A3 order (replicate 0). Latency replicates 1, 2 and 3 used A1/A2/A3, A2/A3/A1 and A3/A1/A2 respectively. Recreate `SESSION` and the service each time. The original runs had zero request retries.

```bash
PHASE=quality
REP=0
URL=http://127.0.0.1:8080
curl -fsS "$URL/v1/models"
"$PY" - "$REPORT/deployments.json" "$ARM" "$SESSION" <<'PY'
import json, sys
from pathlib import Path
manifest, arm, directory = sys.argv[1:]
folder = Path(directory)
record = json.loads(Path(manifest).read_text())["arms"][arm]
(folder / "request.json").write_text(json.dumps({"name": arm, "request": record["request"], "deployment": record}))
warm = "Add thirteen and five. End with ANSWER: followed by the number."
with (folder / "warmups.jsonl").open("w") as f:
    for name in ("first-request", "repeat-warm"):
        f.write(json.dumps({"id": name, "suite": "gsm8k", "prompt": warm, "meta": {"answer": "18"}}) + "\n")
PY
"$PY" "$MEASURE/run.py" "$SESSION/warmups.jsonl" "$SESSION/warm.jsonl" "$URL" STRATA_BENCH_KEY --stream \
  --config "$SESSION/request.json" --phase warmup --replicate "$REP"
"$PY" "$MEASURE/run.py" "$RUN/data/tasks.jsonl" "$SESSION/run.jsonl" "$URL" STRATA_BENCH_KEY --stream \
  --config "$SESSION/request.json" --phase "$PHASE" --replicate "$REP"
"$PY" "$MEASURE/score.py" --stream "$RUN/data/tasks.jsonl" "$SESSION/run.jsonl" --phase "$PHASE" \
  --replicate "$REP" --output "$SESSION/report.json" --csv "$SESSION/report.csv"
kill -TERM "$SERVER_PID"
wait "$SERVER_PID"
```

The original launcher started `resources.Monitor(session_directory, server_pid)` at process launch, sampled through warmups and inference, and stopped it at session shutdown. Its process-tree RSS and GPU samples use `psutil` and NVML or `nvidia-smi`. `/metrics` snapshots before and after measured requests supplied the Strata draft counters.

## Data fields

- `requests.csv` has one row per first attempt across the pilot, full quality set and latency rounds. `phase`, `replicate`, `arm` and `id` identify it. `config_id` is the recorded manifest hash, including original paths and observed settings. Portable path substitutions and corpus line endings can change that hash in a replay.
- `started_utc` and `ended_utc` are wall-clock timestamps. `ttft_client_s`, `first_answer_client_s` and `attempt_total_s` are seconds from client dispatch on a monotonic clock. `first_delta_kind` identifies reasoning or answer. `reasoning_len` counts Unicode characters. Token counts come from the deployment's tokenizer. `cached_prompt_tokens` comes from the usage record. The `engine_*_tokens` and `engine_draft_accepted` columns give freshly read, generated, offered and accepted token counts from Strata's timing record. Engine prefill/decode times are seconds. `decode_tps_engine` uses engine decode time. `effective_output_tps` uses total client time, including prefill.
- `finish` and `done` describe the stream ending. `status` records completion or truncation independently of `quality_status` and the upstream rubric's `correct`. Blank cells mean unavailable. The paired latency summary uses only completed matched requests and inclusive quartiles.
- `sessions.csv` records each launch, readiness, warmups, effective cache sizes, sampled peaks and draft counter changes after warmup. One launch failed before sending requests. `resources.csv.gz` holds the underlying device samples and process-tree RSS in bytes. GPU memory is in MiB. Under WSL per-process GPU memory was unavailable, and process-tree RSS can count shared mappings more than once. [Session data](sessions.csv) · [Resource samples](resources.csv.gz) · [Service excerpts](service-excerpts.txt)
