# Community benchmark on NVIDIA RTX A5000 Laptop GPU

Measured on 2026-12-10 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA RTX A5000 Laptop GPU, 16 GiB VRAM
- CPU: 11th Gen Intel(R) Core(TM) i9-11950H @ 2.60GHz (8 cores, 16 threads); installed RAM: 63.2 GiB; storage: Micron 2300 NVMe 1024GB SSD/NVMe
- OS: Windows 11 (10.0.26300); GPU driver: 596.71; CUDA (driver supports up to): 13.2
- Strata: project 0.1.78, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=74.35, pcie=gen4 x8, pstate=P0, temp_c=72
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 131072 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 95.5 (94.4-96.2) | 9.13 (2.42-34.91) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2098.9 (1672.9-2110.6) | not measured | 21.37 (6.98-93.96) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2381.8 (2366.7-2387.7) | not measured | 12.78 (11.65-13.20) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2407.8 (2346.8-2410.1) | not measured | 13.36 (13.35-13.70) |
| agent session, follow-up turns | 15618 (15594-15664) at the last turn | see below | up to 64 | 3 | see below | 95.0 (93.7-105.2) | 1.50 (0.87-8.86) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.4); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14822) new tokens of the files are read once); first turn (nothing cached) first token: 0.64 s (0.63-3.82). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1027.5 | 3.821 | 97.2 |
| 1 | 5699 | 570 | 5129 | 1883.3 | 8.862 | 94.6 |
| 2 | 7223 | 5753 | 1470 | 1746.7 | 0.893 | 93.8 |
| 3 | 10513 | 7282 | 3231 | 1963.3 | 1.683 | 93.7 |
| 4 | 12628 | 10560 | 2068 | 1848.2 | 1.164 | 95.2 |
| 5 | 15594 | 12668 | 2926 | 2000.4 | 1.496 | 97.6 |

Per-request data: `results.json`. Engine log lines from the measured server session (curated, user and host paths redacted): `engine-log-excerpt.txt`.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 459 s.

The server under test was already running (the suite connects to it over HTTP, model loading is not timed). The measured session started 2026-12-10 13:42:04 with `--expert-cache auto --prefill 4096 --vram-reserve-mib 1280 --kv k8v4 --vision --spec 2 --max-context 131072 --kv-resident 32768 --conversation-cache-min-free-mib 8192 --conversation-cache-mib 9472` (see `engine-log-excerpt.txt`); MTP `--spec 2` is active (suffix drafts accepted 40-67% on long turns in everyday use). The launcher's JSON config now says `--vram-reserve-mib 512`; it was edited after this session started, so the measured run used 1280. An earlier session the same day (13:31) used `--kv int8 --kv-resident 4096` with the same reserve and was not measured. The model is a third-party GSQ-RCO quantization (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ3_XXS), not an official Strata pack.

This is the community quick suite, not the standard protocol (`docs/BENCHMARK_PROTOCOL.md`). Speed only, no correctness checks; one machine, one engine version. Everyday use before the suite (same session) decodes at 95-131 tok/s and reads fresh prompts at 2,160-2,422 tok/s (7.5K-10.3K tokens), 2,207 tok/s for 125,842 fresh tokens of a 129,540-token prompt; laptop power limits were not captured (the card showed ~108 W during a request in `/v1/status`).

The model is also driven day-to-day through OpenCode as an agent harness (edit/shell/write tool calls). A same-day session with thinking on (budget 24,109 of 32,145 max tokens) ran an agent turn at 93-155 tok/s decode with 99.8-99.9% expert cache hits; prompts of up to ~38K tokens were served from the conversation cache in about 1 s. These numbers are from that OpenCode session, not from the suite above.
