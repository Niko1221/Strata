# Community benchmark on N/A

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon VII 16 GB (Vega 20, gfx906, wave64), community ROCm 7.14 build of the engine (the tool's GPU detector does not read amdgpu, so it shows N/A); power cap 85 W
- CPU: Intel(R) Xeon(R) CPU E5-2690 v3 @ 2.60GHz (12 cores, 24 threads); installed RAM: 125.7 GiB; storage: sda     Netac SSD 1TB                            sata; sdb     Netac SSD 1TB                            sata; sdc     ST16000NM000J-2T                         sata; sdd     ST18000NM000J-2T                         sata; sde     ST16000NM000J-2T                         sata; sdf     KINGSTON SA400S3                         sata; zd0; nvme1n1 XPG GAMMIX S11 Pro                       nvme; nvme0n1 TS256GMTE110S                            nvme
- OS: Debian 13 userland, Proxmox kernel 7.0.14 (LXC container); GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-iq3_xxs
- Context: 32768 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 49.9 (46.5-53.3) | 0.55 (0.48-0.64) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 478.9 (473.0-479.4) | not measured | 8.42 (8.41-8.53) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 515.1 (514.8-515.8) | not measured | 31.21 (31.17-31.23) |
| agent session, follow-up turns | 14915 (14912-14940) at the last turn | see below | up to 64 | 3 | see below | 53.7 (47.4-64.3) | 7.56 (5.12-11.97) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14132) new tokens of the files are read once); first turn (nothing cached) first token: 3.51 s (3.42-3.58). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 160.5 | 3.425 | 48.4 |
| 1 | 4997 | 557 | 4440 | 372.2 | 11.967 | 47.4 |
| 2 | 6524 | 5054 | 1470 | 288.1 | 5.133 | 49.3 |
| 3 | 9819 | 6587 | 3232 | 404.4 | 8.026 | 51.8 |
| 4 | 11950 | 9882 | 2068 | 338.1 | 6.152 | 52.9 |
| 5 | 14940 | 12013 | 2927 | 389.2 | 7.559 | 53.7 |

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 299 s.

## How this build was made

- gfx906 is an opt-in source build (`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906`), see `docs/OLDER_GPUS.md`.
  On v0.2.25 two guards are needed before the tree builds (reported separately: inkling2's CUDA block and
  `peer_experts.cpp`'s P2P names).
- The server runs in an LXC container on the same machine; the model files live on the host's bulk storage.
- Pictures are served by `strata-vision` built from the same tree (`terminal/tools/vision`), on the CPU.

## Limitations

- Power is capped at 85 W on this card (`power1_cap`); bursts to 115 W were measured under load.
- The run reuses one warm server; model loading and file hashing are not included.
