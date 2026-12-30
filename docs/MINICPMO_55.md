# MiniCPM-o 5.5 on Intel Arc

The optional **strata-minicpmo** engine reads text, still pictures and WAV clips and returns text.
This is a source build for a single Battlemage GPU. It was tested on an Arc Pro B70 with 32 GB of VRAM.
It does not change the engine selected by setup or Control.

## Get the model

Use the [OpenBMB MiniCPM-o 5.5 GGUF files](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/0a11a2961c86a48042241488f29f8116b7141e62).
The text model is Q4_K_M. The two F16 encoders are independent. Skip a file if you do not need that input.
Keep the subdirectories shown here so the command line can find the encoders.

```sh
export MODEL_DIR="$PWD/models/minicpmo55"
hf download openbmb/MiniCPM-o-5_5-gguf \
    MiniCPM-o-5_5-Q4_K_M.gguf \
    vision/MiniCPM-o-5_5-vision-F16.gguf \
    audio/MiniCPM-o-5_5-audio-F16.gguf \
    --revision 0a11a2961c86a48042241488f29f8116b7141e62 \
    --local-dir "$MODEL_DIR"
```

To use speculative decoding for text and images, also download the matching
[VL-only DSpark model](https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark/tree/efff87e91521f08351929323db606f89cfd15f85).
The audio encoder is independent of this companion.

```sh
hf download openbmb/MiniCPM-o-5_5-VL-only-DSpark model.safetensors \
    --revision efff87e91521f08351929323db606f89cfd15f85 \
    --local-dir "$MODEL_DIR/dspark"
export draft="$MODEL_DIR/dspark/model.safetensors"
```

## Build on Linux

Run from the source root with oneAPI, oneMKL, Level Zero, Ninja, and CMake on the path.
The tested compiler was icpx 2026.1.1. The grouped expert kernels use the
[Intel SYCL TLA headers](https://github.com/intel/sycl-tla/tree/87f6850680a580654b9ea2c80dbc01aeb36ad231).

The faster prompt path uses oneDNN Graph built with the same SYCL toolchain.
To build without this path, skip the oneDNN commands and omit `-Ddnnl_DIR=...` below.
The engine then uses oneMKL for prompt attention.

```sh
git clone https://github.com/uxlfoundation/oneDNN.git oneDNN
git -C oneDNN checkout 8b092fef54c694593f31626d756cd8f3340966c8
export DNNL_ROOT="$PWD/dnnl-local"
cmake -S oneDNN -B build-dnnl -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DONEDNN_GPU_RUNTIME=SYCL -DONEDNN_CPU_RUNTIME=NONE -DONEDNN_BUILD_GRAPH=ON \
    -DONEDNN_ENABLE_PRIMITIVE_GPU_ISA=XE2 -DONEDNN_ENABLE_WORKLOAD=INFERENCE \
    -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_DOC=OFF \
    -DONEDNN_WERROR=OFF -DCMAKE_INSTALL_PREFIX="$DNNL_ROOT"
cmake --build build-dnnl --parallel 8
cmake --install build-dnnl
export LD_LIBRARY_PATH="$DNNL_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Keep the same `LD_LIBRARY_PATH` when serving so the engine loads the tested oneDNN 3.15 library.

```sh
git clone https://github.com/intel/sycl-tla.git sycl-tla
git -C sycl-tla checkout 87f6850680a580654b9ea2c80dbc01aeb36ad231
cmake -S engine/sycl -B build-mco -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_SYCL_AOT=bmg-g31 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 \
    -DSTRATA_SYCL_PARITY=ON -DSTRATA_SYCL_NO_ONEMKL=OFF \
    -DSTRATA_SYCL_TLA_EXPERT_GU=ON -DSTRATA_SYCL_TLA_DIR="$PWD/sycl-tla" \
    -DSTRATA_SYCL_TLA_ATTN=OFF -Ddnnl_DIR="$DNNL_ROOT/lib/cmake/dnnl"
cmake --build build-mco --parallel 8 --target strata-minicpmo minicpmo_parity
ctest --test-dir build-mco -R '^minicpmo_parity$' --output-on-failure
```

The build reuses the 2,048-wide expert geometry. The new executable checks the MiniCPM-o 5.5
metadata and tensors, including both kinds of expert down projection, before serving.

## Run

Use a Python environment with the Terminal requirements. For sample rates other than 16 kHz, also install SciPy.

```sh
python3 -m pip install -r terminal/requirements.txt
exe="$PWD/build-mco/strata-minicpmo"
model="$MODEL_DIR/MiniCPM-o-5_5-Q4_K_M.gguf"
"$exe" --check --model "$model"
python3 terminal/tools/minicpmo.py --engine "$exe" --model "$model" \
    --prompt 'What is 17 times 23? Reply with just the number.'
python3 terminal/tools/minicpmo.py --engine "$exe" --model "$model" \
    --image terminal/tools/qwen35/pictures/code4217.png --prompt 'Transcribe this picture.'
python3 terminal/tools/minicpmo.py --engine "$exe" --model "$model" \
    --audio speech.wav --prompt 'Transcribe the recording.'
```

The CLI prepends images and audio in argument order. Text such as `<image>` in `--system` or
`--prompt` stays literal. Use `--max-slices 1` to send just an overview.
The default includes up to nine detail crops. Inputs can be JPEG, PNG, WebP or BMP. Audio must be integer
PCM WAV, 8 to 192 kHz and up to 30 seconds per clip. Use at least nine 10 ms frames.
For more than one independent question, repeat `--prompt`.

### Long prompts and speculative decoding

On a 32 GB B70, this example uses a larger workspace and up to six verification rows.
Omit `--dspark` and `--spec` to run the target alone.

```sh
python3 terminal/tools/minicpmo.py --engine "$exe" --model "$model" \
    --ctx 33792 --chunk 32768 --dspark "$draft" --spec 6 --n 128 \
    --prompt 'Write a Python function that merges two sorted lists.'
```

The draft uses the target embedding and features from five target layers.
Prompts of up to 8,192 tokens use a rolling draft history of that size. For longer prompts the
draft keeps the first 1,024 tokens, 16 evenly spaced blocks of 64 tokens from the middle and
the last 2,048 tokens. It preserves their original rotary positions. As generation proceeds,
the first 1,024 tokens stay in the draft cache and the remaining slots rotate.
The target always reads the complete prompt. How often the draft predicts the next token
correctly depends on the input.
It uses a low-bit copy of the output head to shortlist vocabulary entries, then rescores
them with the target head and the draft's transition scores. The target verifier always
scores the full vocabulary with the original GGUF weights. Every emitted token must
match the target's greedy choice at its position. On a mismatch the engine discards the
unaccepted rows and returns the target's choice. `--spec` accepts 2 through 8, counting the
anchor. The default with DSpark is 6. The engine can use fewer rows when confidence is low.
Both `--chunk` and `--ctx` must be at least 8 with DSpark. When a recent suffix repeats,
the engine can propose a continuation from the same request and verify it in the same way.

Audio requests use the target alone, even when an image is included. The next text or image
request can use DSpark again. Without `--dspark` no draft file or draft memory is needed.

## Chat Completions

Write a separate configuration. Include only the encoders the service should load.
To enable speculative decoding, add `--dspark "$draft"` to the configuration command.
Before writing the tokenizer or configuration, `--write-config` runs `--check` on the exact
engine arguments. This validates the supplied weights and DSpark row limits without a GPU.

```sh
config="$PWD/mco-config"
python3 terminal/tools/minicpmo.py --engine "$exe" --model "$model" \
    --vision-model "$MODEL_DIR/vision/MiniCPM-o-5_5-vision-F16.gguf" \
    --audio-model "$MODEL_DIR/audio/MiniCPM-o-5_5-audio-F16.gguf" \
    --ctx 33792 --write-config "$config"
(cd terminal && python3 -m serve.server --engine strata --config "$config/minicpmo.json" \
    --host 127.0.0.1 --port 8085 --no-api-key)
```

Run this example from the source root in another terminal. It attaches a picture and a recording to
one user message. Remove either attachment and change the question to use just one encoder.

```python
from base64 import b64encode
from pathlib import Path
import requests

def data(name):
    return b64encode(Path(name).read_bytes()).decode("ascii")

image = data("terminal/tools/qwen35/pictures/code4217.png")
audio = data("speech.wav")
parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
    {"type": "input_audio", "input_audio": {"format": "wav", "data": audio}},
    {"type": "text", "text": "Read the digits in the picture, then transcribe the recording."},
]
response = requests.post(
    "http://127.0.0.1:8085/v1/chat/completions",
    json={"model": "MiniCPM-o-5_5", "temperature": 0, "max_tokens": 128,
          "chat_template_kwargs": {"enable_thinking": False},
          "messages": [{"role": "user", "content": parts}]},
    timeout=120,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

The server takes inline data only. It accepts `stream: true` for text output. Run one greedy request at a
time. Use `temperature: 0`. The greedy path ignores `seed`, `top_k`, `top_p` and `min_p`.
Requests for sampling, non-neutral penalties, logit bias, multiple choices or log probabilities
return HTTP 400 before streaming begins.

Pass the same `messages` to `/tokenize` or `/v1/tokenize` to get the full prompt IDs and count,
including image and audio rows. The server writes a media file only for generation.
`/metrics` includes accepted and offered drafts, including suffix proposals. Audio requests
contribute zero to both counters.

Each request starts with fresh model state. This target has no cross-request prompt cache,
speech synthesis, video or full-duplex conversation.

## Context and memory

All 10,240 routed experts stay on the GPU. The default `--ctx 8192` includes both input and generated
tokens. Use `--ctx 33792` for 32,768 input tokens and up to 1,024 output tokens. Encoded media rows
also count toward the context. The performance tests cover up to 32K input.

With `--ctx 33792` and `--chunk 32768`, the text engine allocates 27,970 MiB on the
B70. DSpark adds 849 MiB. Allow space for the runtime, scratch buffers and any media encoders.
If the model does not fit, reduce the chunk size or load only the encoders you need.

`--chunk 4096` is the default. With TLA the engine can group up to 32,768 input rows for
the experts. Recurrent state updates and FP32 projections use 1,024-row panels. The FP16
projections with 512 and 2,048 output channels can group 2,048 and 8,192 rows respectively.
The other projections and partial panels use at most 1,024 rows. Use `--chunk 1024` to reduce the prefill workspace. Chunks smaller than 1,024
can change output tokens. Switching the attention implementation can also change rounding
and greedy replies. Compare speculative output against greedy output from the same build and
prompt configuration.
