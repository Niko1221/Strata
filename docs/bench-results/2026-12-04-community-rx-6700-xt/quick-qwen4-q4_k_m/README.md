# Community benchmark on AMD Radeon RX 6700 XT (gfx1031)

> Corrections to the generated text: the GPU is an RX 6700 XT 12 GB (the tool printed "AMD Radeon"); the model is
> Qwen4-35B-A3B **Q4_K_M** (single-file GGUF converted with `qwen4_split_gguf.py` + `iq_pack.py`; the run config named it
> `qwen4-35b-a3b-ud-q4_k_xl` only so the server keeps `--vision`); the configuration is a hand-written run config, not
> setup's (see ../README.md).

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v3 @ 2.30GHz (36 cores, 72 threads); installed RAM: 188.8 GiB; storage: model files on a 1 TB NVMe SSD
- OS: Linux 6.18.29-Unraid; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.74, commit not a git checkout; engine 0.1.74
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 49.3 (48.9-49.8) | 0.67 (0.62-0.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1061.2 (1059.3-1076.6) | not measured | 3.82 (3.77-3.83) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1155.6 (1149.2-1156.7) | not measured | 13.94 (13.93-14.02) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1126.5 (1101.5-1131.0) | not measured | 28.51 (28.40-29.16) |
| agent session, follow-up turns | 15624 (15576-15633) at the last turn | see below | up to 64 | 3 | see below | 50.4 (46.1-53.3) | 3.55 (2.36-5.23) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14821 (14819-14822) new tokens of the files are read once); first turn (nothing cached) first token: 2.48 s (1.70-2.62). Corpus: `repo_docs` (bd4a903bb128) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 328.0 | 1.696 | 47.5 |
| 1 | 5688 | 559 | 5129 | 994.5 | 5.208 | 47.7 |
| 2 | 7216 | 5746 | 1470 | 619.8 | 2.413 | 47.9 |
| 3 | 10511 | 7279 | 3232 | 859.3 | 3.806 | 50.2 |
| 4 | 12643 | 10574 | 2069 | 753.7 | 2.788 | 50.4 |
| 5 | 15624 | 12698 | 2926 | 834.7 | 3.552 | 46.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 254 s.
