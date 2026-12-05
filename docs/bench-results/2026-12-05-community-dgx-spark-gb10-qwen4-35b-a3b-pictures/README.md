# Community benchmark: NVIDIA DGX Spark (GB10, 128 GB), Qwen4-35B-A3B community Q4_K_M, pictures on the GPU reader

Six public sample photos, three runs each with thinking off and one with thinking on, asked through `/v1/chat/completions` on a Strata
server whose config has a `vision` section with `"gpu": true`. This folder holds the per-request data. The summary is in
[QWEN4_35B.md](../../QWEN4_35B.md#gpu-reader-on-a-dgx-spark-gb10-with-a-community-gguf).

## Setup

| | |
|---|---|
| Machine | NVIDIA DGX Spark (GB10, 128 GB unified memory) |
| System | Ubuntu 24.04.5 LTS, kernel 7.0.0-1019-nvidia, aarch64; NVIDIA driver 580.178.04; CUDA toolkit 13.0 (`nvcc` 13.0.88) |
| Engine | Strata engine 0.1.74 (`strata-q4-lite`, build `0.1.74-linux-aarch64-cuda-cuda13`) with Terminal 0.1.74.1: its Python `serve/server.py` and `strata-vision` |
| Model | Qwen4-35B-A3B community Q4_K_M GGUF ("Uncensored" build), trunk view and pack made with `qwen4_split_gguf.py` and `iq_pack.py --compat-bf16`; its own BF16 `mmproj`; MTP drafting on (`--spec 2`) |
| Service | 8 slots, 262,144-token context, `--kv int8 --spec 2 --ple-io mmap --conversation-cache-mib 4096 --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --vision`. The server also adds `--batch 8`, `--mtp`, `--spec-min-p 0.5` and `--conversation-cache-min-tokens 1024` (read from the process list of the same config after the runs) |
| Reader | `"gpu": true, "max_tokens": 1024, "threads": 8` |
| Client | `temperature` 0, streaming; thinking off with `chat_template_kwargs.enable_thinking=false`, thinking on with `reasoning_effort=high`; one request at a time |
| Model files | From the public community repository `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`. SHA-256, computed on the machine and equal to the checksums the repository lists on 2026-12-05: `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` (36,007,915,296 bytes) `15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05`; `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` (902,822,528 bytes) `b655d0bee61dd8c7832840d775fc184bf264d606412f1bf19967b5fd2416fead` |
| Pictures | public sample images shipped with scikit-image, scikit-learn and gradio's test files; not redistributed here |

## Questions and checks

An answer counts as correct when every group of keywords of its check matches the answer text (case-insensitive regular expressions; any
word of a group is enough). The checker script is not part of this folder; the exact questions, the raw answers and the verdicts (`ok`)
are in the JSON files.

| Photo | Question | Check: one word from each group |
|---|---|---|
| cat | What animal is in this picture? Answer with one short sentence. | cat, kitten, tabby |
| coffee | What drink is in the cup, and what lies on the saucer next to the cup? Answer briefly. | coffee, espresso / spoon |
| pagoda | What kind of building is shown, and is there a body of water in the picture? Answer briefly. | pagoda, tower, temple, palace, chinese, traditional / lake, water, river |
| flower | What kind of object is the main subject of this photo, and what is its dominant color? Answer briefly. | flower, dahlia, blossom, bloom / orange, peach, apricot, salmon, coral |
| cheetah | What animal is shown, and what is it doing? Answer briefly. | cheetah, leopard, big cat / run, sprint, race, speed, leap, dash, bound, gallop, chas |
| tower | What landmark is this, and what color is the sky? Answer briefly. | eiffel, tower / blue, dusk, twilight, teal, evening |

## Results (thinking off, three runs per photo)

| Photo | First answer (start) | Correct | First token, s | Decode, tok/s |
|---|---|---|---|---|
| cat | `cat` | 3/3 | 0.30-0.35 | not measured (2 tokens) |
| coffee | `Coffee. A spoon.` | 3/3 | 0.35-0.41 | 69.3-85.9 |
| pagoda | `It's a traditional Chinese pagoda ...` | 3/3 | 0.35-0.43 | 90.8-95.6 |
| flower | `The main subject is a dahlia flower ...` | 3/3 | 0.35-0.40 | 92.3-99.8 |
| cheetah | `A cheetah. It is running at high speed ...` | 3/3 | 0.31-0.37 | 76.5-79.7 |
| tower | `Eiffel Tower. Blue.` | 3/3 | 0.34-0.38 | 82.0-97.1 |

Thinking on, one run per photo: 6/6 correct, first token 0.30-0.34 s, decode 87.3-92.2 tok/s. MemAvailable stayed at or above 26 GiB during
the requests.

## Reader on the GPU or on the CPU

First token for a picture the server has not seen before: 0.30-0.43 s with `"gpu": true` (this folder), 1.6-2.2 s with `"gpu": false` on the
same machine and model. The same picture sent twice is read twice (about 0.3 s each time).

## Not run, not recorded, limits

- One machine, one community Q4_K_M model, small question sets; this is a check that pictures work and how fast the first token comes, not an accuracy benchmark.
- The per-request file of the `"gpu": false` run is not part of this folder; its 1.6-2.2 s range is a summary figure from the same test series.
- The runs were made with Terminal 0.1.74.1 and engine 0.1.74; they were not repeated on Terminal 0.2.27. The versions and checksums above were read from the machine afterwards, not recorded during the runs.
- The reader's trunk file and the MTP runtime pack were converted on the machine from community files; which MTP file was converted was not recorded, so no checksum is given for it, and the converted files are not hashed.
- The 20-question set quoted in QWEN4_35B.md (charts, a text screenshot, shapes, quadrants, two pictures in one message) used generated pictures; its per-request files are not part of this folder.
- Not run: other GPUs, the shipped UD-Q4_K_XL build, HIP and Metal readers, long documents.
- No picture cache: the same picture costs the same first-token time again.

## Files

- `pictures-thinking-off.json`: 18 requests (six photos, three runs), thinking off.
- `pictures-thinking-on.json`: 6 requests (six photos, one run), thinking on.
