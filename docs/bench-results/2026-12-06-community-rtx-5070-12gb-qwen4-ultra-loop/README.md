# [Benchmark] RTX 5070 12 GB: Qwen4-35B-A3B Ultra (third-party abliterated .strata, Loop on), 21 tok/s decode, 728 tok/s at 16K

> Reported by @SiNaPsEr0x in [issue #8382](https://github.com/Niko1221/Strata/issues/8382).

### What did you measure, or what went wrong

Speed suite of `tools/strata_bench.py` on one RTX 5070 12 GB (Windows 11, Ryzen 7 9700X, 126 GB RAM), Qwen4-35B-A3B Ultra with the third-party abliterated `.strata` from `SC117/Qwen4-35B-A3B-abliterated-Strata` (not a file Strata publishes; used as is), Loop adapter on, `--kv int8`, PLE Q8, 262144 tokens of context. Strata source checkout of `main` at 209be8e (2026-12-05), unmodified; engine `strata-q4-lite` 0.1.75.1.

Command: `python tools/strata_bench.py --runs 2` against the server already running (thinking off for the suite). Suite time 277 s, no failed requests.

Short version of the numbers (medians; ranges and per-turn data in the report below):

- chat decode 21.1 tok/s (15.3-24.4), first token 1.29 s
- 4K prompt 554.4 tok/s (419.1-689.7), first token 7.73 s
- 16K prompt 728.4 tok/s (723.8-732.9), first token 22.07 s
- agent session: decode 20.6 tok/s, first token per turn 6.4-22.5 s, conversation cache hit 71.3 %, prompt reading about 230 tok/s per turn
- server-reported expert placement: 2285 experts in VRAM, 7955 in pinned host memory (of 10,240)

Two things I could not explain: the agent turns read the prompt at about 230 tok/s while the fresh 16K prompt is read at about 728 tok/s on the same server, and the first short question decoded at 15.3 and 15.8 tok/s in both runs while the other two gave 20-24. This is one machine and two runs per test. I have not measured the Compact or Balanced packs, nor a run with thinking on (`--think`), so the second Loop pass is probably not in these numbers.

Full report (`README.md` of the results folder, as written by the tool, with the missing facts added):

---

# Community benchmark on NVIDIA GeForce RTX 5070

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070, 12 GiB VRAM
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads); installed RAM: 125.6 GiB; storage: Samsung SSD 990 EVO 1TB SSD/NVMe; Samsung SSD 990 PRO 2TB SSD/NVMe
- OS: Windows 11 (10.0.26300); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- Strata: project 0.1.75.2, source checkout of Niko1221/Strata `main` at commit 209be8e (2026-12-05), unmodified; engine `strata-q4-lite` 0.1.75.1 (windows-x86_64-cuda-cuda13), reported by the server as `strata-q4-lite-serve-0`
- The card also drives the display (Windows WDDM); GPU compute capability 12.0 (sm_120). Strata printed that the Blackwell build is "not run with this model yet" and that Ultra is larger than this PC's memory suits (its rule recommends Compact)
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=77.42, pcie=gen4 x16, pstate=P1, temp_c=52.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Qwen4-35B-A3B **Ultra, third-party abliterated** `.strata` (`SC117/Qwen4-35B-A3B-abliterated-Strata`, `Qwen4-35B-A3B-Ultra-abliterated.strata`, 28.08 GB). It is not one of the files Strata publishes; Strata used it as is. PLE `Qwen4-35B-A3B-PLE-Q8_0.gguf` (kept in RAM)
- Expert placement reported by the server (`engine_info` in `results.json`): tier B, 2285 experts in VRAM and 7955 in pinned host memory (of 10,240), `embed_host=1`
- Context: 262144 tokens; parallel slots: 1
- Settings (written by Strata's `setup.py` for this model): `--kv int8`, `--ple q8`, Loop adapter on (`--loop on`, 2 passes; the server reports `loop=1 loop_passes=2`), MTP off, pictures off, effort `high` by default. Strata set the VRAM reserve itself
- Suite: thinking off, temperature 0. Strata's log says that non-thinking requests (`enable_thinking=false`) run single-pass unless overridden (`loop_direct_t1`), so these numbers probably do not include the second Loop pass. I did not check this per request. A run with `--think` was not made

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 21.1 (15.3-24.4) | 1.29 (1.20-1.47) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 554.4 (419.1-689.7) | not measured | 7.73 (5.85-9.60) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 728.4 (723.8-732.9) | not measured | 22.07 (21.95-22.19) |
| agent session, follow-up turns | 15576 (15576-15576) at the last turn | see below | up to 64 | 2 | see below | 20.6 (19.1-21.9) | 12.57 (6.42-22.46) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 3.10 s (3.07-3.13). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 179.1 | 3.069 | 20.0 |
| 1 | 5688 | 559 | 5129 | 228.7 | 22.456 | 20.6 |
| 2 | 7210 | 5740 | 1470 | 226.1 | 6.524 | 20.5 |
| 3 | 10491 | 7260 | 3231 | 235.0 | 13.754 | 20.6 |
| 4 | 12610 | 10542 | 2068 | 236.4 | 8.779 | 21.9 |
| 5 | 15576 | 12650 | 2926 | 236.2 | 12.415 | 19.1 |

Per-request data: `results.json` (not attached; available on request). No engine log excerpt: the tool did not start the server.

## Observations from this run

- The first short question gave 15.3 and 15.8 tok/s in both runs; the other two gave 20.3-24.4 tok/s. The same prompts were used in both runs.
- The first 4K prompt was slower (419.1 tok/s) than the second (689.7 tok/s). Two runs are not enough to say why.
- Prompt reading in the agent session (about 230 tok/s per turn, 177-240) is lower than the fresh 16K prompt (about 728 tok/s) on the same server. I do not know the cause.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 277 s. This is one machine, one third-party abliterated file and two runs per test; the Compact and Balanced packs of the same repository were not measured.

### Reproduction status

Measured locally
