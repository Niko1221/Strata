# Community benchmark on AMD Radeon 780M (gfx1103), 32 GB RAM

Measured on 2026-12-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon 780M Graphics (gfx1103, integrated), 512 MiB dedicated VRAM; GPU memory limit (GTT) 15.3 GiB, not raised
- CPU: AMD Ryzen 7 7840U w/ Radeon  780M Graphics (8 cores, 16 threads); installed RAM: 32 GB (30.7 GiB usable); storage: nvme0n1 WD_BLACK SN850X 1000GB nvme
- OS: Arch Linux, kernel 7.3.11-arch1-2, `amdgpu.cwsr_enable=0` not set; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.96, commit `464a7bde8`; engine 0.1.96. Built with `tools/docker/gfx1103-qwen4-gguf/Dockerfile` and `CMAKE_EXTRA=-DSTRATA_HIP_PP890_GFX1103=ON` (PP890 run-time switches not set)
- Power: laptop plugged in, "balanced" power profile
- Background workloads: not recorded

## Model and configuration

- Model and quantization: Unsloth Qwen4-35B-A3B `UD-IQ3_XXS` (GGUF)
- Context: 65536 tokens; parallel slots: 1
- Settings: `--kv int8`, MTP on (from the GGUF), `--ple-io direct`, `--mmap-experts`, pictures off; `STRATA_UMA_RESERVE_GIB=8`, `STRATA_IO_PREFETCH=0`; container limited to 25 GiB; thinking off for the suite; temperature 0
- Expert cache: 6,712 of 10,240 experts on the GPU (8,861 MiB)

## Method

Run by `python terminal/tools/strata_bench.py --url http://127.0.0.1:9942 --runs 3` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 25.6 (24.1-32.9) | 1.20 (1.08-1.27) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 458.7 (445.2-460.4) | not measured | 8.83 (8.79-9.10) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 458.4 (456.9-458.8) | not measured | 35.10 (35.07-35.22) |
| agent session, follow-up turns | 15881 (15881-15902) at the last turn | see below | up to 64 | 3 | see below | 26.8 (23.6-32.0) | 7.44 (4.51-13.11) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.2 % (71.2-71.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 15109 (15109-15110) new tokens of the files are read once); first turn (nothing cached) first token: 2.61 s (2.39-2.69). Corpus: `repo_docs` (96b98e484dba) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 234.4 | 2.389 | 30.7 |
| 1 | 5784 | 557 | 5227 | 400.7 | 13.112 | 25.4 |
| 2 | 7310 | 5840 | 1470 | 326.4 | 4.57 | 24.1 |
| 3 | 10594 | 7363 | 3231 | 399.5 | 8.156 | 23.6 |
| 4 | 12907 | 10647 | 2260 | 368.3 | 6.205 | 27.8 |
| 5 | 15881 | 12955 | 2926 | 394.3 | 7.491 | 25.9 |

Per-request data: [`results.json`](results.json). The server was already running, so there is no engine log excerpt.

## Correctness and limitations

Not measured: answer quality, long hours of use, and prompts over 16K tokens. This is a speed suite. All requests finished, and there were no GPU resets during the test. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 348 s.
