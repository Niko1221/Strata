# Community benchmark on AMD Radeon RX 9070 XT

Measured on 2026-12-30 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 XT, 16 GiB VRAM
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 32 GiB DDR5-6000 (2× 16 GB Patriot, measured with Win32_PhysicalMemory; the tool itself read 0); storage: WDC WD4003FZEX-00Z4SA0 HDD/SATA; Samsung SSD 9100 PRO 2TB SSD/NVMe
- OS: Windows 11 (10.0.26300); GPU driver: 32.0.32031.5009; CUDA (driver supports up to): not read
- Strata: project 0.1.90, commit not a git checkout; engine 0.1.98
- Background workloads: not recorded. The desktop app was closed and the server was started from the Terminal for this run.

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0
- Engine-reported serving settings at run time: KV cache `int8` (8,192 tokens resident), expert cache 8,053 MiB (4,956 of 10,240 experts in VRAM), conversation cache 1,792 MiB, arena 10,536 MiB, prefill cap 6,144, vision on, speculative decoding reported as `spec 2`, loop passes 2

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 104.9 (99.3-107.0) | 0.32 (0.30-0.41) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2651.9 (2637.1-2711.5) | not measured | 1.53 (1.51-1.54) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2974.9 (2931.8-2983.1) | not measured | 5.42 (5.40-5.50) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2961.7 (2961.3-2962.6) | not measured | 10.85 (10.84-10.85) |
| agent session, follow-up turns | 16589 (16589-16604) at the last turn | see below | up to 64 | 3 | see below | 105.9 (100.2-108.1) | 1.05 (0.64-2.95) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.1 % (71.1-71.1); earlier-turn tokens read again per session: 562 (562-586) (earlier turns that the cache did not hold; the 15811 (15811-15811) new tokens of the files are read once); first turn (nothing cached) first token: 0.40 s (0.35-0.40). Corpus: `repo_docs` (0d45321413c0) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1419.3 | 0.398 | 92.7 |
| 1 | 6678 | 0 | 6678 | 2354.8 | 2.881 | 100.2 |
| 2 | 8205 | 6735 | 1470 | 2222.9 | 0.677 | 105.0 |
| 3 | 11491 | 8260 | 3231 | 2327.3 | 1.405 | 106.2 |
| 4 | 13611 | 11543 | 2068 | 2638.1 | 0.801 | 105.7 |
| 5 | 16589 | 13663 | 2926 | 2660.7 | 1.14 | 105.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 102 s.
