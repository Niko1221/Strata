# Community benchmark on Apple M5 Ultra (Mac Studio, 96 GB)

Measured on 2026-12-05 by kod88vn. Qwen4-35B-A3B Ultra (the `.strata` tier) on Metal: the prompt speed of a source build of main at
`f60fcb314` with and without the matrix-unit expert path, the released Mac engine 0.1.74.1 on the live server, and the cost of Loop (2 steps).
Main limits: the 32K prompts of the first table are private text and are not included, one Mac, two requests per setting, speed only.
[docs/TEST_REQUESTS.md](../../TEST_REQUESTS.md) asks for reports from a Mac; this is one.

## Hardware and software

- Mac Studio (Mac17,15), Apple M5 Ultra, 36 cores (12 super and 24 performance), 96 GB unified memory; internal SSD (Apple Fabric).
- macOS 27.0.1 (26A434); Apple clang 21.0.0.
- Strata 0.2.28 (build 0.1.75.0), installed with `install.sh` from the 0.2.28 release.
- Released engine: `strata-q4-lite` 0.1.74.1, macos-arm64, metal. Its `BUILD.json` says
  `released 4b13772d7b0ac6873d93cef763019504d57fece5 + HC kernel fix + 40-block streaming / arena plan (bc0d3167c5ac8bd597b9b87c25805509e1a56bee)`.
  Its `metal/kernels` folder has 31 files and no `q4m_mm.metal`.
- Source build: main at `f60fcb314`, built from `engine/metal` with CMake (`CMAKE_BUILD_TYPE=Release`, `STRATA_GEOMETRY=q4_lite`, deployment target 15.0), target `strata`.
- Background workloads: not recorded. This Mac keeps a Strata server with the same model loaded (a keep-alive job), so during the
  private-engine runs a second copy of the model was most likely in memory, idle.

## Model and configuration

- Qwen4-35B-A3B Ultra as Strata downloaded and checked it: `Qwen4-35B-A3B-Ultra.strata` (28,078,309,376 bytes),
  `Qwen4-35B-A3B-PLE-Q4.gguf` (11,520,226,288 bytes), `Qwen4-35B-A3B-MTP.strata` (375,226,368 bytes), `Qwen4-35B-A3B-Vision.strata`.
  The Mac install under `models/qwen4-35b-a3b/metal/ultra/`: `Ultra.gguf` (5,238,800,384 bytes), `pack`, `profile.bin`, `mtp/rt`.
- Live server: context 262,144, pictures on the GPU, MTP sidecar on, thinking at its default, one request at a time.
- Private engine: the engine program with `--serve` and the arguments the server gives it (they are in `scripts/pbench.py`), `--max-context 40960`.

```text
strata launch --family qwen4-35b-a3b --model ultra --context 256k --vision gpu --tune skip --access local --port 8080 --no-tui \
  --set STRATA_METAL_PROMPT_CHUNK=4096                 # live server, Loop off
strata launch ... --loop on --set STRATA_METAL_PROMPT_CHUNK=1024    # live server, Loop on (the Loop file was put beside the model by hand, see below)
python3 scripts/pbench.py LABEL --engine build-metal/strata --pack ultra [--env STRATA_METAL_PROMPT_CHUNK=N] [--env Q4M_PF_MM=0] --slices A,B,C,D --join 2
```

## Method

- **Private engine, 32K prompts** (`scripts/pbench.py`): the script starts one engine per row, waits for `READY` and sends two requests
  `GEN 1 <token ids>`. Each request is 32,768 tokens made of two 16,384-token slices of text that this engine has not seen; the second
  request uses two other slices. One token is generated. The model load is not in the numbers; the first request of an engine includes
  building its prompt kernels. The slices are tokenized private text files and are not included, so these rows cannot be repeated exactly.
- **Private engine, short prompts**: eight prompts of 2,500 or 3,000 tokens cut from the same slices, 64 generated tokens,
  the same build with chunks of 1,024.
- **Live server** (`scripts/livecheck.py`): four requests over `/v1/chat/completions`, not streamed: a short question twice (the second
  with `enable_thinking` false; it still reused 29 of 33 tokens), then two prompts of 9,000 random word-and-number items (about 38,300
  tokens, new text each time) with at most 64 new tokens. The server was started fresh before each set.
- Every speed is the engine's own `strata serve: prompt ...` line; the lines are in `engine-log-excerpt.txt` with the home folder replaced by `~`.
  `results.json` holds the same numbers (fields: prompt tokens, milliseconds, tokens per second).

## Results

Private engine, source build of main at `f60fcb314`, fresh 32,768-token prompts, no reused tokens:

| Setting | Chunk | Request 1 (first after the load) | Request 2 |
| --- | ---: | --- | --- |
| `Q4M_PF_MM=0` (the pair kernels) | 1,024 | 1,398.1 tok/s (23,438 ms) | 1,403.8 tok/s (23,342 ms) |
| default (the experts on the matrix units) | 1,024 | 1,410.3 tok/s (23,235 ms) | 4,409.4 tok/s (7,431 ms) |
| default | 2,048 | 4,834.8 tok/s (6,778 ms) | 5,067.6 tok/s (6,466 ms) |
| default | 4,096 | 4,831.9 tok/s (6,782 ms) | 5,295.5 tok/s (6,188 ms) |
| default, a second engine start | 4,096 | 4,815.0 tok/s (6,805 ms) | 5,201.1 tok/s (6,300 ms) |

The 1,410.3 tok/s request came with a slow kernel build: its log says the prompt kernels were ready in 12,252 ms
(96 to 334 ms in the other runs). It was not repeated.

Private engine, the same build, chunks of 1,024, eight short prompts with 64 generated tokens each: prompts of 2,500 tokens read at
3,008 to 4,095 tok/s and prompts of 3,000 tokens at 4,122 and 4,198 tok/s; decode 123.3 to 162.6 tok/s (median 140.3), 221 of 327 drafts accepted.

Live server, released engine 0.1.74.1:

| Loop | Chunk | Prompt tokens (reused) | Prompt | Generated | Decode |
| --- | ---: | ---: | --- | ---: | --- |
| off | 4,096 | 33 (0) | 198.3 tok/s | 339 | 158.4 tok/s |
| off | 4,096 | 33 (29) | 260.0 tok/s | 238 | 160.5 tok/s |
| off | 4,096 | 38,332 (0) | 827.8 tok/s (46,306 ms; the log says the prompt kernels were ready in 11,240 ms just before it) | 13 | 142.0 tok/s |
| off | 4,096 | 38,293 (0) | 1,100.6 tok/s (34,792 ms) | 15 | 145.9 tok/s |
| on | set to 1,024 | 33 (0) | 161.5 tok/s | 276 | 103.0 tok/s |
| on | set to 1,024 | 33 (29) | 173.8 tok/s | 237 | 109.9 tok/s |
| on | set to 1,024 | 38,310 (0) | 274.7 tok/s (139,483 ms) | 12 | 83.8 tok/s |
| on | set to 1,024 | 38,343 (0) | 275.7 tok/s (139,090 ms) | 16 | 93.1 tok/s |

With Loop on the log has no `prompt kernels` line. Only the chunk setting 1,024 was measured with Loop on.

Not measured: time to first token, memory, the released engine with chunks of 1,024 under this script, the source build behind the live
server, Compact and Balanced, pictures.

## What did not work

1. **`strata launch --loop on` did not fetch the Loop file for a model that was already installed** (observed, Strata 0.2.28, macOS).
   Steps: Ultra installed and serving without Loop; then `strata launch --family qwen4-35b-a3b --model ultra ... --loop on --yes`.
   Expected: the Loop file (147 MB) is downloaded and the engine starts with it. Actual: the launch said the model "is already installed
   with these choices", downloaded nothing, and the engine started without `--loop-adapter`; no `Qwen4-35B-A3B-Loop.safetensors` was on the
   disk and nothing said that Loop was off.
   Workaround used: the file was downloaded by hand from `strata-engine/Qwen4-35B-A3B-Strata` (147,355,424 bytes, SHA-256 as pinned in
   `qwen4_family.FILES`) into `models/qwen4-35b-a3b/` with a link beside `metal/ultra/Ultra.gguf`; the next `--loop on` start carried
   `--loop-adapter ... --loop-passes 2 --loop-coda universal` and the log said `loop adapter ... T=2`.
   Suspected cause (unconfirmed static analysis of `terminal/strata_cli/launch/runner.py`): the installed-model path returns before setup
   runs because the comparison of the installed config with the choices does not look at Loop; the later search for the file looks only
   beside the `--native` file; and on macOS the list of options handed to setup has no `--loop`.
2. **Loop on reads prompts at about 275 tok/s on this Mac** (observed; possibly as designed). A 38K-token prompt took 139 s against 35 s
   without Loop on the same engine. If this is expected, a line about it where Loop is described would help.

## Correctness and limitations

No answer-quality check was run for this report. Two requests per setting and one Mac. The private-engine rows most likely shared the memory with an idle server (see above). The 32K prompts are private; `scripts/livecheck.py` makes its own prompts and can be repeated as it is.
`scripts/pbench.py` is the script that was run, with two folder names replaced by placeholders.
