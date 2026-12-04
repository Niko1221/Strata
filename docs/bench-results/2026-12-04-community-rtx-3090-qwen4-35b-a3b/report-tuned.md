# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: Intel(R) Core(TM) Ultra 5 245KF (14 cores, 14 threads); installed RAM: 62.5 GiB; storage: sda     CT500MX500SSD1             sata; nvme0n1 WD Blue SN5100 1TB         nvme; nvme2n1 Sandisk Optimus 5100 500GB nvme; nvme1n1 SAMSUNG MZALQ512HBLU-00BL2 nvme
- OS: Linux 7.0.0-38-generic; GPU driver: 595.99.02; CUDA (driver supports up to): 13.2
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=235.83, pcie=gen4 x16, pstate=P2, temp_c=59
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-tuned-UD-Q4_K_XL
- Context: 40960 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack pack --native Qwen4-35B-A3B-UD-Q4_K_XL-unfused.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-cache auto --prefill auto --max-context 40960 --spec-min-p 0.5 --mtp rt --expert-profile profile-traced.bin --spec 3 --kv int8 --vram-reserve-mib 512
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 179.6 (149.5-203.7) | 0.24 (0.23-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3541.5 (3533.8-3546.5) | not measured | 1.16 (1.15-1.16) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4104.3 (4104.2-4129.0) | not measured | 3.96 (3.94-3.96) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 4028.6 (3980.8-4029.0) | not measured | 8.03 (8.03-8.11) |
| agent session, follow-up turns | 14910 (14910-14915) at the last turn | see below | up to 64 | 3 | see below | 174.6 (159.2-183.2) | 0.83 (0.49-1.22) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.51 s (0.35-0.58). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1645.6 | 0.35 | 169.5 |
| 1 | 5000 | 560 | 4440 | 3760.2 | 1.216 | 174.5 |
| 2 | 6527 | 5057 | 1470 | 3090.8 | 0.498 | 175.3 |
| 3 | 9819 | 6588 | 3231 | 3446.4 | 0.961 | 159.2 |
| 4 | 11941 | 9873 | 2068 | 3390.2 | 0.64 | 179.4 |
| 5 | 14910 | 11984 | 2926 | 3598.6 | 0.835 | 172.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 69 s.
