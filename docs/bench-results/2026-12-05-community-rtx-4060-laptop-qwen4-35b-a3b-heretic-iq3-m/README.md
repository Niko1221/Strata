# Community benchmark on NVIDIA GeForce RTX 4060 Laptop GPU

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run. The server was a small OpenAI-compatible bridge over the engine's stdin protocol, so `cached_tokens` is always 0 and the agent cache line below is not meaningful (it measures the bridge, not the engine's conversation cache).

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GiB VRAM
- CPU: AMD Ryzen 7 7840H w/ Radeon 780M Graphics (8 cores, 16 threads); installed RAM: 31.3 GiB; storage: KINGBANK KP260 Pro SSD/NVMe; JMicron Tech Unspecified/USB; Realtek RTL9210 NVME SSD/USB; WD PC SN810 SDCPNRY-512G-1006 SSD/NVMe
- OS: Windows 11 (10.0.26200); GPU driver: 610.74; CUDA (driver supports up to): 13.3
- Strata: project 0.1.74.2; engine 0.1.74 (`strata-q4-lite`, the q4_lite shape binary of v0.2.26)
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=63.78, pcie=gen4 x8, pstate=P0, temp_c=69
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Qwen4-35B-A3B Heretic, `IQ3_M` community requant (qwen4exp, 40 trunk blocks, 168 IQ3_S + 205 Q4_K + 323 BF16 + 324 F32 tensors, 27.7 GB). Not a `.strata` tier: the trunk view and pack were made locally with `tools/qwen4_split_gguf.py` and `tools/iq_pack.py --compat-bf16`, and the PLE table stays in the source GGUF (`--ple-gguf`)
- Context: 131072 tokens, `--kv q4_0`; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 58 (55-63) | 0 | 100 (100-100) | 3 | not measured | 54.1 (51.6-55.4) | 0.56 (0.54-0.60) |
| 4K prompt, fresh | 4021 (4021-4021) | 0 (0-0) | 24 cap | 1 | 1605.1 (1605.1-1605.1) | not measured | 2.54 (2.54-2.54) |
| 16K prompt, fresh | 16059 (16059-16059) | 0 (0-0) | 24 cap | 1 | 1430.7 (1430.7-1430.7) | not measured | 11.36 (11.36-11.36) |
| agent session, follow-up turns | 16147 (16147-16147) at the last turn | see below | up to 64 | 1 | see below | 53.2 (42.2-60.3) | 2.92 (2.59-5.33) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 0.0 % (0.0-0.0); earlier-turn tokens read again per session: 37424 (37424-37424) (earlier turns that the cache did not hold; the 15685 (15685-15685) new tokens of the files are read once); first turn (nothing cached) first token: 1.73 s (1.73-1.73). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 171 | 0 | 171 | 102.635 | 1.728 | 41.386 |
| 1 | 5766 | 0 | 5766 | 1102.486 | 5.326 | 50.449 |
| 2 | 7361 | 0 | 7361 | 2674.005 | 2.836 | 42.216 |
| 3 | 10799 | 0 | 10799 | 3036.925 | 3.607 | 53.2 |
| 4 | 13036 | 0 | 13036 | 5169.734 | 2.591 | 57.102 |
| 5 | 16147 | 0 | 16147 | 5660.252 | 2.919 | 60.252 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 62 s.
