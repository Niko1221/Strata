# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-03 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel(R) Core(TM) i9-10900X CPU @ 3.70GHz (10 cores, 20 threads); installed RAM: 125.5 GiB; storage: sda     SAMSUNG MZ7KM960HAHP-000D6 sata; sdb     SD/MMC CRW                 usb; sr0     PLDS DVD+/-RW DU-8A5LH     sata; zram0; nvme0n1 TEAM TM8FP6001T            nvme
- OS: Linux 7.3.6-300.fc45.x86_64; GPU driver: 620.73.04; CUDA (driver supports up to): 13.5
- Strata: project 0.1.59.1, commit dbb2d168; engine 0.1.52
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=38.29, pcie=gen3 x8, pstate=P1, temp_c=45.91
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-unsloth-ud-iq4_xs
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 46.3 (36.9-49.4) | 0.72 (0.63-0.86) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 488.6 (488.4-488.9) | not measured | 8.26 (8.25-8.26) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1117.9 (1117.4-1124.0) | not measured | 14.40 (14.32-14.41) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1313.4 (1305.6-1317.5) | not measured | 24.45 (24.38-24.60) |
| agent session, follow-up turns | 13812 (13804-13841) at the last turn | see below | up to 64 | 3 | see below | 59.9 (49.1-74.5) | 8.04 (7.60-8.42) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.8 % (69.7-70.1); earlier-turn tokens read again per session: 144 (3-215) (earlier turns that the cache did not hold; the 12947 (12946-12950) new tokens of the files are read once); first turn (nothing cached) first token: 5.79 s (5.59-5.81).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 109.5 | 5.592 | 36.7 |
| 1 | 4057 | 634 | 3423 | 416.6 | 8.251 | 49.1 |
| 2 | 5590 | 4050 | 1540 | 199.7 | 7.742 | 49.8 |
| 3 | 8836 | 5583 | 3253 | 387.9 | 8.418 | 60.4 |
| 4 | 11068 | 8829 | 2239 | 276.4 | 8.134 | 58.9 |
| 5 | 13841 | 11131 | 2710 | 338.8 | 8.031 | 53.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 339 s.
