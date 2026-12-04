# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: Intel(R) Core(TM) Ultra 5 245KF (14 cores, 14 threads); installed RAM: 62.5 GiB; storage: sda     CT500MX500SSD1             sata; nvme0n1 WD Blue SN5100 1TB         nvme; nvme2n1 Sandisk Optimus 5100 500GB nvme; nvme1n1 SAMSUNG MZALQ512HBLU-00BL2 nvme
- OS: Linux 7.0.0-38-generic; GPU driver: 595.99.02; CUDA (driver supports up to): 13.2
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=259.70, pcie=gen4 x16, pstate=P2, temp_c=57
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-old-UD-Q4_K_XL
- Context: 40960 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack pack --native Qwen4-35B-A3B-UD-Q4_K_XL-unfused.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-cache auto --prefill auto --max-context 40960 --spec-min-p 0.5 --mtp rt --expert-profile expert-profile-40x256.bin --spec 4
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 159.3 (156.8-201.7) | 0.24 (0.24-0.27) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3026.0 (3023.0-3042.7) | not measured | 1.35 (1.34-1.35) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3301.3 (3295.4-3321.0) | not measured | 4.89 (4.87-4.91) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3195.5 (3193.8-3216.7) | not measured | 10.09 (10.03-10.10) |
| agent session, follow-up turns | 14918 (14888-14933) at the last turn | see below | up to 64 | 3 | see below | 168.4 (144.0-184.8) | 1.02 (0.59-1.44) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14131 (14130-14132) new tokens of the files are read once); first turn (nothing cached) first token: 0.53 s (0.38-0.60). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1485.3 | 0.382 | 158.2 |
| 1 | 4999 | 559 | 4440 | 3138.5 | 1.435 | 173.1 |
| 2 | 6533 | 5062 | 1471 | 2548.1 | 0.602 | 161.4 |
| 3 | 9828 | 6596 | 3232 | 2838.6 | 1.165 | 157.0 |
| 4 | 11948 | 9880 | 2068 | 2789.3 | 0.771 | 174.8 |
| 5 | 14933 | 12007 | 2926 | 2927.8 | 1.028 | 176.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 81 s.
