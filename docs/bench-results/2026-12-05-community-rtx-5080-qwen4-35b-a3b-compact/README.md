# Community benchmark on NVIDIA GeForce RTX 5080

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

Two configurations of the same model on the same machine, differing only in the PLE (n-gram) table: the default **Q8_0** (21.76 GB) and **Q4 / IQ4_NL** (11.52 GB). Per-request data: `results-q8.json` and `results-q4.json`.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5080, 16 GiB VRAM
- CPU: Intel(R) Core(TM) Ultra 7 265K (8 cores, 8 threads); installed RAM: 35.2 GiB; storage: WSL2 virtual disk (ext4 on /dev/sdd, NVMe-backed)
- OS: Linux 6.18.58.1-microsoft-standard-WSL2; GPU driver: 610.88; CUDA (driver supports up to): 13.3
- Strata: 0.2.27 (Terminal 0.1.74.4); engine strata-q4-lite 0.1.74 (CUDA 13, sm_120)
- GPU detail (after the run, near idle): power_limit_w=360.00, power_draw_w=247.89, pcie=gen5 x16, pstate=P1, temp_c=67
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-compact (Strata Compact pack, 11.49 GB), MTP sidecar, 131,072-token context, `--kv int8`, one slot
- PLE table: Q8_0 (21.76 GB) in the first run, Q4 / IQ4_NL (11.52 GB) in the second; nothing else changed
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0
- Engine command lines (from the engine log):

```text
# Q8_0
strata-q4-lite --serve --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --max-ctx 131072 --kv int8 --mtp Qwen4-35B-A3B-MTP.strata --spec 2

# Q4
strata-q4-lite --serve --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --max-ctx 131072 --kv int8 --mtp Qwen4-35B-A3B-MTP.strata --spec 2
```

- Memory: 14.35 GiB VRAM used of 16.3 GiB in both runs (all 10,240 experts resident, 8.00 GiB; trunk 2.11 GiB; packed S8 copies 1.44 GiB; MTP 0.77 GiB); 35.2 GiB RAM, the PLE table read from the SSD.

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

### Side-by-side summary (medians)

| Test | Q8_0 PLE | Q4 PLE | Q4 vs Q8_0 |
| --- | ---: | ---: | ---: |
| short chat decode (tok/s) | 183.5 | **187.4** | +2.1% |
| 4K prompt (tok/s) | 2,160.4 | **2,249.7** | +4.1% |
| 16K prompt (tok/s) | **2,280.5** | 2,271.0 | -0.4% |
| 32K prompt (tok/s) | 2,140.1 | **2,234.8** | +4.4% |
| agent decode (tok/s) | 192.5 | **209.7** | +8.9% |
| chat first token (s) | 0.10 | 0.09 | — |
| agent cache hit | 71.3% | 71.3% | — |

### Q8_0 PLE (default)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 183.5 (158.4-246.9) | 0.10 (0.09-0.10) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2160.4 (2156.4-2237.3) | not measured | 1.87 (1.80-1.87) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2280.5 (2241.5-2335.7) | not measured | 7.07 (6.89-7.19) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2140.1 (2061.5-2296.2) | not measured | 15.03 (14.01-15.58) |
| agent session, follow-up turns | 15598 (15590-15616) at the last turn | see below | up to 64 | 3 | see below | 192.5 (161.3-225.8) | 1.55 (0.74-2.58) |

### Q4 PLE (IQ4_NL)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 187.4 (166.3-238.4) | 0.09 (0.09-0.10) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2249.7 (2247.3-2294.7) | not measured | 1.79 (1.76-1.79) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2271.0 (2245.8-2314.3) | not measured | 7.09 (6.95-7.17) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2234.8 (1963.2-2236.7) | not measured | 14.38 (14.37-16.37) |
| agent session, follow-up turns | 15594 (15578-15613) at the last turn | see below | up to 64 | 3 | see below | 209.7 (179.6-228.6) | 1.45 (0.71-2.53) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache, Q8_0 run)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.33 s (0.33-0.37). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1546.3 | 0.37 | 180.5 |
| 1 | 5694 | 565 | 5129 | 2003.7 | 2.569 | 214.1 |
| 2 | 7216 | 5746 | 1470 | 1997.3 | 0.743 | 177.5 |
| 3 | 10497 | 7266 | 3231 | 1953.6 | 1.662 | 190.2 |
| 4 | 12616 | 10548 | 2068 | 1787.5 | 1.166 | 192.5 |
| 5 | 15590 | 12664 | 2926 | 1898.5 | 1.551 | 195.9 |

The Q4 run has the same cache behaviour (71.3 % hit, 5 re-read tokens per session); its per-turn data is in `results-q4.json`.

## Correctness and limitations

Not measured: this is a speed suite. WSL2 (kernel 6.18.58.1-microsoft-standard-WSL2) with the GPU passed through; the server was reached over loopback. The model is the official Strata Compact pack (11.49 GB) with the MTP sidecar, downloaded by `strata launch`. The two runs differ only in the PLE table; the Q4 table trades a small amount of PLE precision (the model card's PLE KLD is about 6% higher) for less SSD traffic. Total time of each suite: about 110 s.
