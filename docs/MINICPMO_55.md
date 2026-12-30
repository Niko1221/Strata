# MiniCPM-o 5.5 on Intel Arc

The optional **strata-minicpmo** engine reads text, still pictures and WAV clips.
For live input, open a [voice session](#try-a-voice-conversation) with an optional
camera, reference voice or client tools. You can interrupt an answer during playback.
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

Each chat request starts with fresh model state. The HTTP service does not synthesize speech.
Use a separate voice session for a conversation that stays open while you talk.

## Try a voice conversation

Use the same Q4_K_M model, audio encoder and executable as above. Stop the other model
process before loading a second copy on the card. The local WebSocket server handles one
connection at a time. It is separate from Control and the HTTP server.

Install the WebSocket client and server library in the Terminal environment. Download the
seven voice files for spoken replies. The executable runs the language model, the speech
decoder and the waveform generator. The built-in voice uses the bundled prompt cache.

```sh
python3 -m pip install websockets==15.0.1
hf download openbmb/MiniCPM-o-5_5-gguf \
    --include 'tts/*.gguf' 'token2wav-gguf/*.gguf' \
    --revision 0a11a2961c86a48042241488f29f8116b7141e62 \
    --local-dir "$MODEL_DIR"
python3 terminal/tools/minicpmo_realtime.py --engine "$exe" --model "$model" \
    --audio-model "$MODEL_DIR/audio/MiniCPM-o-5_5-audio-F16.gguf" \
    --vision-model "$MODEL_DIR/vision/MiniCPM-o-5_5-vision-F16.gguf" \
    --voice-dir "$MODEL_DIR" --ctx 33792 --chunk 256
```

For microphone input alone, omit `--vision-model`. For captions alone, omit `--voice-dir`
and the voice download. Use this smaller chunk size to leave room for the media encoders,
the speech worker and the three recurrent checkpoints.

Open `http://127.0.0.1:8086/` in Chromium. For a remote machine, forward the loopback port
over SSH. Use headphones. Choose the microphone, the microphone and camera, or a local
video clip with audio. With a camera, try showing a card, asking which number is on it,
then switching cards and asking again. **End session** releases the devices. **Clear text**
clears only the display.

For a prerecorded clip, include a few seconds of silence after the last question to
give the assistant time to answer. Playback sends complete one-second units. A final
partial unit stays unprocessed when the session ends. The page keeps a timestamped
picture near the middle of each audio second. It uses the frame timestamp for files and
the camera capture time aligned to the audio clock for live input. If the browser
cannot supply a frame from that second, the page stops and asks you to reconnect.

When the clip ends, the page stops accepting tool results. It still waits for
decisions on complete seconds already sent. A queued result stays pending until
the engine confirms it. If no complete second can carry the result, the page marks
it undelivered. The same applies to requests that arrive after the clip ends.
Include time for the lookup in your recording.

The page uses a 48 kHz audio context and sends 20 ms mono packets to the local server.
Its optional interrupt detector looks for a new voice onset after a pause. Background
speech or speaker echo can trigger it. Turn off **Interrupt when I speak** to use only
the button. After an interruption, the server keeps listening for speech and a short pause
before answering. This is an energy detector. It cannot infer whether a remark was a correction.

### Optional reference voice

Use a short PCM WAV you have permission to use. For this option only, install the two
reference encoders and their audio preprocessing dependencies. The encoders run locally
at session creation. Subsequent speech uses the same native worker as the built-in voice.

```sh
python3 -m pip install onnxruntime kaldi-native-fbank scipy
hf download openbmb/MiniCPM-o-5_5 \
    assets/token2wav_causal_vocoder/campplus.onnx \
    assets/token2wav_causal_vocoder/speech_tokenizer_v2_25hz.onnx \
    --revision b2edea784972888c43d42ce5c76d97ea5814d4b9 \
    --local-dir "$MODEL_DIR"
```

Select the WAV before starting a session. Include at least half a second of audible speech.
The voice encoder uses up to the first six seconds. Clear the file and reconnect for the
built-in voice.

## Connect a local client

The local endpoint implements one full-duplex session at a time.
Connect to `ws://127.0.0.1:8086/v1/realtime?model=minicpm-o5-5-realtime&mode=audio`
with subprotocol `map.realtime`. Use one JSON object per message.

1. Wait for `session.queue_done`, then send `{"type":"session.init","payload":{"fc_duplex":true,"generate_audio":true}}`.
   Set `generate_audio` to `false` for text replies. The built-in voice uses the published
   prompt cache. The target uses greedy decoding and the revised pad protocol. Send a reference
   WAV as base64 `tts_prompt_audio`. The server accepts `text` and `audio` entries in
   `system.segments`. With speech enabled, a system audio segment also supplies the voice
   reference unless you specify one explicitly.
   Read `session_id` and `generation_id` from `session.created`.
2. Send `{"type":"input.append","input":{"input_id":"u0","audio_base64":"..."}}` once per second.
   Each unit contains 16,000 mono samples, either raw little-endian float32 in [-1, 1] or PCM16 WAV.
   Alternatively, send `input.packet` with `input.packet_index` starting at zero and
   `input.audio_base64` holding 320 raw little-endian PCM16 samples. Keep sending during playback.
   A full queue rejects the next input before consuming it. The limit is two waiting units.
   For video, connect with `mode=omni` and set `input_mode` to `omni` at initialization.
   Send exactly one base64 image in `input.video_frames` with each complete second,
   or on its 50th packet. Use `{"frame_index":0,"timestamp_ms":500,"data":"..."}`
   for a picture captured 500 ms into the stream. Supply the actual frame time
   relative to the first audio sample. The server checks each supplied index and
   timestamp against the audio second. It also accepts a bare base64 string or a
   frame without timing metadata. In that case it can check the image count and
   format, but only the client can verify capture time. On an input error, resend
   the same unit or final packet with the right frame.
3. Each `response.unit.started` gets a zero-based `unit_index`. Read text steps and optional
   base64 float32 `audio` from `response.spoken.delta`. Play at `sample_rate` (24 kHz).
   Text can arrive before audio. When several units share one audio packet,
   `first_unit_index` identifies the earliest one. Send receipts for the packet's
   `unit_index`. The first chunk can be shorter than a second.
   The page buffers it to meet the next unit. `response.spoken.end` closes the spoken slot.
   `response.unit.committed` records a completed unit.
4. Send `playback.ack` after playback with `session_id`, `generation_id`, `unit_index`,
   `played_samples` (24 kHz samples in that unit) and `played_tokens` (text tokens in that unit).
   The server keeps up to eight recent speech receipts across context rolls.
   Acknowledging a newer unit retires earlier receipts. The server never estimates word
   boundaries from elapsed time. The page keeps completed units and drops unconfirmed text
   from a partially played unit. A client with an exact text boundary can report that prefix.
5. To interrupt, stop playback locally and send `response.cancel` with the same receipt fields.
   Discard queued output from the old generation. `response.discard` carries the new generation.
   `response.interrupted` reports the restored position. Until a shared packet finishes
   playing or the client confirms a text prefix, the server rolls back to the first
   unit still waiting for playback. Cancellation closes the spoken
   slot without marking unfinished words as a natural end to the answer. Already captured
   input remains in the session. Use the new generation for later receipts. End with
   `{"type":"session.close"}`. The close event reports any samples left in a partial unit.

After an interruption the server waits for at least two voiced 20 ms frames and
twelve consecutive quiet frames. It counts the last 100 ms of microphone input
even when those frames straddle two units. A manual interruption can come before
the correction. When the pause arrives and space permits, an input event tells the
model that the previous response was interrupted. The model can still resume an
earlier answer or stop early.

If speech synthesis fails, the server reports `speech_unavailable` and closes
the connection with code 1011. Reconnect to start a new voice session. The
server checks the speech worker before `session.created` and replaces a failed
worker independently of the language model.

At the context limit the engine replays the system prefix and recent whole units, up to
half the remaining context or 768 rows, whichever is smaller. Older wording can be lost.
The microphone encoder resets its position cache independently. The speech decoder keeps
the most recent half of its 4,096 rows when a single answer fills that cache.

### Client tools

A client can declare functions in `session.init.payload.tools`. Only the client can
run them. In the browser, open **Instructions and client tools** and paste the value
of `tools` (the array) into **Function definitions** before starting. Show a product
code and ask about its stock. When a query appears, check the arguments and type a
result. To try a correction, switch cards and speak while the first query is pending.
The browser does not connect to an inventory service.

The same definition in a WebSocket initialization payload looks like this.

```json
{
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_stock",
      "description": "Check stock for the product code in the camera image.",
      "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"]
      }
    }
  }]
}
```

Accumulate `response.tool_call.delta` after `response.tool_call.begin`. Act only on
`response.tool_call.done` containing a validated `call`. Keep sending audio while the
lookup runs. Return `{"type":"input.tool_result","tool_call_id":"tc_000001","content":"7"}`
with the ID the server issued. To stream a value, send `input.tool_result.delta` messages
with string fragments, then `input.tool_result.done`.

Each call lists `max_result_chars` (8,192) and `max_result_tokens`. The token budget
assumes the same video frame size. The event slot holds up to 1,024 tokens including
the ID and delimiters. A small context or a larger image can reduce that budget.
Track `tool_call_id` across two events in the same session, generation and input unit.

- `tool_result.pending` in `response.unit.started.tool_events` means the server
  selected the value for this unit. A result that fits on its own can wait for
  the next unit if other results used the space.
- `tool_result` in `response.decision.tool_events` confirms that the engine
  accepted the value. Match `session_id`, `generation_id`, `unit_index` and
  `tool_call_id`. A listen decision also confirms delivery. If the connection
  closes first, delivery is unconfirmed. Check before retrying and never run a tool
  again automatically.

The following statuses appear in `response.unit.started.tool_events`.

- `too_large` reports the encoded size and current token limit for a complete result.
  While input continues, the form reopens. Submit a shorter value with the same ID
  before the original deadline. A streamed retry starts at the first fragment.
- `timeout` closes the call. The model receives a timeout message if it fits.
  Otherwise the event includes `delivered: false`.

If fragments together exceed 8,192 characters, the server sends
`response.tool_result.rejected` and discards the rest of that submission through
`input.tool_result.done`. Send that marker before starting another stream on the
same ID. You can instead send a complete `input.tool_result` immediately, even if
you abandon the stream. Neither option extends the deadline.

The client should validate the arguments independently and apply its own access rules.
The server checks declared names, required fields, top-level types and enumerations.
It accepts one call per second and up to eight pending calls. Return the result
within 30 seconds. A late or duplicate result receives `response.tool_result.ignored`.
On `response.discard`, close the old generation's forms. Keep the IDs of
submitted results that have no matching decision. Compare each call's original
`unit_index` with the cut, even if several results shared one input unit.

- Before the cut, the engine can retain the result in history. Report delivery
  as unconfirmed and check before retrying.
- At or after the cut, the conversation drops the call and its result. This
  cannot undo an action the client already took.

If either unit index is missing, treat delivery as unconfirmed. The page keeps
these notices visible through further interruptions and disconnects.
If reconnection fails, the error appears alongside the IDs. Clear them only when
the current connection receives `session.created`. Ignore decisions from discarded
generations.
Replay never executes a tool.

### Repeated phrases

Set `suffix_draft` to `true` in the initialization payload or select **Verify repeated
phrases** in the page. The target can verify up to seven proposed tokens after one known
token. It uses separate histories for speech and tool arguments. Only verified speech
reaches the synthesizer. This uses no companion model. DSpark supports text and images
and is unavailable in duplex sessions.

To inspect the work in either mode, set `decode_stats` to `true`. The `decode` field of
`response.unit.committed` reports proposed and accepted tokens, rejected windows,
single-row steps and target time for each slot, plus speech synthesis time in microseconds.
The server still waits for each second of input. Short replies may have no repeated phrase.

Run `python3 terminal/tools/test_minicpmo_realtime.py` to check session handling without a GPU.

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
