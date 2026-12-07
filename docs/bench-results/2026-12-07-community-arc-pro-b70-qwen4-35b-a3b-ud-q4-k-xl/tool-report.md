# Community benchmark on Intel Arc Pro B70

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Intel Arc Pro B70, 32 GiB VRAM
- CPU: Intel(R) Core(TM) i5-14600K (14 cores, 20 threads); installed RAM: 61.5 GiB; storage: sda     WDC WDS100T1R0A-68A4W0 sata; sdb     WDC WDS100T1R0A-68A4W0 sata; nvme1n1 KINGSTON SKC3000S1024G nvme; nvme0n1 WD_BLACK SN7100 1TB    nvme
- OS: Linux 7.0.0-44-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project ?, commit not a git checkout; engine 0.1.74
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 117.1 (104.3-146.4) | 0.27 (0.26-0.29) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2848.4 (2847.4-2871.6) | not measured | 1.43 (1.42-1.43) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3157.7 (3149.7-3166.4) | not measured | 5.11 (5.09-5.12) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3165.5 (3154.3-3175.3) | not measured | 10.16 (10.13-10.19) |
| agent session, follow-up turns | 9013 (9013-9015) at the last turn | see below | up to 64 | 3 | see below | 223.2 (100.9-231.2) | 0.81 (0.73-0.87) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.3-70.8); earlier-turn tokens read again per session: 4 (0-138) (earlier turns that the cache did not hold; the 8197 (8196-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.52 s (0.49-0.55). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1084.4 | 0.52 | 101.3 |
| 1 | 2197 | 558 | 1639 | 2278.3 | 0.735 | 100.9 |
| 2 | 3901 | 2261 | 1640 | 2127.4 | 0.787 | 228.7 |
| 3 | 5605 | 3965 | 1640 | 2079.1 | 0.806 | 225.4 |
| 4 | 7309 | 5670 | 1639 | 2055.2 | 0.816 | 226.1 |
| 5 | 9013 | 7375 | 1638 | 2060.1 | 0.814 | 223.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 84 s.
