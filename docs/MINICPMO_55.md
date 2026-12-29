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

## Build on Linux

Run from the source root with oneAPI, oneMKL, Level Zero, Ninja, and CMake on the path.
The tested compiler was icpx 2026.1.1. The grouped expert kernels use the
[Intel SYCL TLA headers](https://github.com/intel/sycl-tla/tree/87f6850680a580654b9ea2c80dbc01aeb36ad231).

```sh
git clone https://github.com/intel/sycl-tla.git sycl-tla
git -C sycl-tla checkout 87f6850680a580654b9ea2c80dbc01aeb36ad231
cmake -S engine/sycl -B build-mco -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_SYCL_AOT=bmg-g31 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 \
    -DSTRATA_SYCL_PARITY=ON -DSTRATA_SYCL_NO_ONEMKL=OFF \
    -DSTRATA_SYCL_TLA_EXPERT_GU=ON -DSTRATA_SYCL_TLA_DIR="$PWD/sycl-tla" \
    -DSTRATA_SYCL_TLA_ATTN=OFF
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

You can pass both `--image` and `--audio` in one request. Use `--max-slices 1` to send just an overview.
The default includes up to nine detail crops. Inputs can be JPEG, PNG, WebP or BMP. Audio must be integer
PCM WAV, 8 to 192 kHz and up to 30 seconds per clip. Use at least nine 10 ms frames.
For more than one independent question, repeat `--prompt`.

## Chat Completions

Write a separate configuration. Include only the encoders the service should load.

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
time. Each request starts with fresh model state. There is no draft model, prompt cache, speech synthesis,
video or full-duplex conversation in this target.

## Context and memory

All 10,240 routed experts stay on the GPU. The default `--ctx 8192` includes both input and generated
tokens. Use `--ctx 33792` for 32,768 input tokens and up to 1,024 output tokens. Encoded media rows
also count toward the context. The tested range ends at 32K input.

`--chunk 4096` is the default. The engine batches up to 4,096 input rows for the experts and
keeps dense projections and recurrent state updates in 1,024-row panels. A final partial panel
runs separately. Use `--chunk 1024` to reduce the prefill workspace. Chunks smaller than 1,024
can change output tokens.
