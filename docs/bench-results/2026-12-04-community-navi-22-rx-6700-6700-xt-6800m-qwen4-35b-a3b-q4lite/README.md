# Community benchmark on Navi 22 [Radeon RX 6700/6700 XT / 6800M]

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Navi 22 [Radeon RX 6700/6700 XT / 6800M], 12 GiB VRAM
- CPU: Intel(R) Core(TM) i9-10900 CPU @ 2.80GHz (10 cores, 20 threads); installed RAM: 62.6 GiB; storage: sr0     hp HLDS DVDRW GUD1N          sata; nvme0n1 Samsung SSD 970 EVO Plus 2TB nvme; nvme1n1 SAMSUNG MZVLB2T0HALB-000H1   nvme
- OS: Linux 6.8.0-149-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-q4lite
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 2.4 (1.3-17.0) | 8.72 (0.60-27.72) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 49.8 (38.8-60.8) | not measured | 85.10 (66.43-103.78) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 260.9 (142.3-379.6) | not measured | 77.67 (42.45-112.89) |
| agent session, follow-up turns | 14891 (14882-14900) at the last turn | see below | up to 64 | 2 | see below | 35.4 (4.2-40.5) | 10.94 (3.03-39.14) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.6 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 2.08 s (2.00-2.16). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 261.1 | 2.158 | 49.1 |
| 1 | 4999 | 559 | 4440 | 403.3 | 11.293 | 35.9 |
| 2 | 6524 | 5054 | 1470 | 494.4 | 3.031 | 35.5 |
| 3 | 9810 | 6579 | 3231 | 82.7 | 39.142 | 38.1 |
| 4 | 11931 | 9863 | 2068 | 284.2 | 7.329 | 40.5 |
| 5 | 14900 | 11974 | 2926 | 494.0 | 5.97 | 15.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 827 s.

## Notes (contributor)

- **Build**: `q4_lite` geometry (`-DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_ARCHITECTURES=gfx1031`) from the `qwen4exp` branch (`qwen4-35b-a3b` @ `ac85058`, PR #7774), engine 0.1.73, compiled on Ubuntu 22.04 against TheRock `7.13.0a20260515` wheels in a venv (`gfx103X-all`, no system ROCm). Two 22.04-only fixes were needed: cmake 4.x rejects the `hipcc` wrapper (`-DCMAKE_HIP_COMPILER=.../lib/llvm/bin/clang++`) and clang misselects the libstdc++ include dir when a stale `/usr/lib/gcc/x86_64-linux-gnu/12` exists (pin `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11` in HIP flags). q4_lite kernels compile clean for gfx1031 — this is believed to be the first q4_lite build on RDNA2.
- **Model**: Qwen4-35B-A3B Q4_K_M single-shard GGUF, `qwen4_split_gguf.py` trunk40 + `iq_pack.py --compat-bf16`, PLE table read from the original file; profile `make_profile.py --no-base --n-layer 40 --n-expert 256`.
- **Engine plan at start (12 GB card)**: 4,755 of 10,240 expert pairs resident (8.6 GiB), `--spec 2` lookup drafting (MTP unavailable on this path per QWEN4_35B.md §5), KV int8, prefill 2048, PLE direct-from-SSD.
- **Same box, same weights, llama.cpp** (HIP, b12973, `-ngl 999 --n-cpu-moe 33`, 32k): decode 23.4 t/s, 970-token prefill 371 t/s — llama.cpp is ~10× faster here, consistent with RDNA2 lacking WMMA, hipBLASLt shipping no gfx1030 kernels ("the plain kernels, no tuning table"), and MTP absent on the q4_lite path: the three pillars of Strata's speed are all hardware-gated. The rx6000 package did exactly what it documents (built, runs, first real-card report).
- A desktop-friendly profile (`--vram-reserve-mib 6144`) holds the engine at 6.5 GiB and the desktop at ~5 GiB free with no stutter; the run above used the default 512 reserve (11.4/12 GiB taken).
