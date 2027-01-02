# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: AMD Ryzen 5 9600X 6-Core Processor (6 cores, 12 threads); installed RAM: 62.2 GiB; storage: nvme0n1 AGAMMIXS70B-2T-CS nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 595.99.02; CUDA (driver supports up to): 13.2
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=272.22, pcie=gen4 x16, pstate=P2, temp_c=69
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b
- Context: 1048576 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 165.0 (159.9-183.5) | 0.21 (0.20-0.23) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3216.0 (821.9-3253.2) | not measured | 1.26 (1.25-4.91) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3729.8 (2024.3-3730.0) | not measured | 4.33 (4.33-7.95) |
| agent session, follow-up turns | 14906 (14904-14907) at the last turn | see below | up to 64 | 3 | see below | 161.9 (149.9-171.0) | 1.08 (0.56-6.14) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.39 s (0.39-1.31). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 429.3 | 1.306 | 173.2 |
| 1 | 4997 | 557 | 4440 | 743.1 | 6.142 | 166.6 |
| 2 | 6520 | 5050 | 1470 | 613.6 | 2.431 | 165.5 |
| 3 | 9814 | 6583 | 3231 | 938.6 | 3.478 | 156.9 |
| 4 | 11934 | 9866 | 2068 | 976.9 | 2.143 | 167.1 |
| 5 | 14906 | 11980 | 2926 | 1409.9 | 2.101 | 158.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 70 s.

## Notes from the submitter

- Engine built from PR #7774 (head `81934e15b`, v0.2.25 + 11 commits) on Ubuntu with the CUDA 13.5 toolkit: `cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite`. The server is the PR's `terminal/serve/server.py`, run with the Python environment of a 0.2.25 install (the PR's `strata_tokenizer.py` is needed for the `qwen4` pre-tokenizer).
- Model: Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL`, prepared with the recipe in `docs/QWEN4_35B.md` (`qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`, `mtp_qwen4_rt.py` on the published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`). The expert profile is uniform (40 x 256), from `make_profile.py --no-base --n-expert 256` with `N_LAYER` set to 40.
- Engine arguments for this report (`STRATA_NO_ARENA_THP=1`):

```text
strata --pack pack-q4kxl --native q4kxl-trunk40.gguf --native-dense-gguf q4kxl-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill auto --max-context 1048576 --kv int8 --kv-resident 20480 --spec 2 --vram-reserve-mib 512 --mtp mtp-rt
```

- Placement: 8,056 of 10,240 experts in VRAM (the MTP drafter takes 1.96 GB); decode expert-cache hit rate 99.2%. KV streaming pins 10.31 GiB of RAM at 1M. The PLE table (10.7 GiB) is held in RAM by the residency policy (not locked: RLIMIT_MEMLOCK was 0 in this shell).
- The first of the three runs started right after the server came up: the low ends of the prompt ranges (821.9 tok/s at 4K, 2,024 at 16K), the 4.91 s / 6.14 s first tokens and the run-1 agent prompt speeds come from that cold run.
- The same box with other quants and drafting settings (`strata_bench.py`, same suite, medians):

| Quant | Context | Drafting | Experts in VRAM | Chat decode | 4K / 16K prompt | Agent decode |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| UD-IQ4_XS | 256K | lookup only (`--spec 2`, no `--mtp`) | 10,240 | 155.8 | 3,647 / 4,667 | 147.1 |
| UD-IQ4_XS | 1M | MTP `--spec 4` | 10,063 | 141.4 | 3,510 / 4,621 | 149.0 |
| UD-IQ4_XS | 1M | MTP `--spec 2` | 10,063 | 179.6 | 3,500 / 4,589 | 173.7 |
| UD-Q4_K_M | 1M | MTP `--spec 2` | 8,490 | 174.8 | 3,289 / 3,765 | 165.9 |
| UD-Q4_K_XL (this report) | 1M | MTP `--spec 2` | 8,056 | 165.0 | 3,216 / 3,730 | 161.9 |

  On this card MTP at `--spec 2` beat `--spec 4` by +27% chat and +17% agent decode. Each bigger quant moves the least-used experts to RAM, so decode hits stay at 99%+ and decode drops only a few percent; long prompts touch the rare experts and drop more.
- Long context (UD-IQ4_XS, 1M, MTP `--spec 4`; a separate script, three passphrases at 10/50/90% depth, thinking off): 106,011 tokens 3/3 (prompt 3,952 tok/s); **900,047 tokens 3/3**, read in 374 s (2,409 tok/s), 98 tok/s decode at that depth, expert-cache hit 100%, RAM 37 of 62 GiB, no swap.
- Parallel slots (UD-Q4_K_XL, MTP `--spec 2`, `STRATA_PIPED_CONCURRENT=1`, 512-token decodes sent at the same moment). **`--max-context` is per slot in this build**: each slot pins its own K/V (2.58 GiB at 256K, 5.16 GiB at 512K, 10.31 GiB at 1M). On this 64 GB box, 4 x 1M wanted ~41 GiB pinned and pushed RAM into swap, and 2 x 1M (even with `--ple-io direct`) reached 58 of 62 GiB; both were stopped. With the expert arena (~20 GiB), the PLE table and the conversation cache, about 1.5M of total context is the limit here.

| Slots x context | RAM used | Aggregate tok/s at 1 / 2 / 3 / 4 streams (per stream) |
| --- | ---: | --- |
| 4 x 256K | 40 GB | 151.5 / 169.5 (88-92) / - / 226.2 (58-63) |
| 2 x 512K | 43 GB | 147.1 / 169.5 (88-92) |
| 3 x 512K | 47 GB | 147.1 / 166.7 (87-92) / 197.4 (68-72) |
| 2 x 768K | 50 GB | 147.0 / 165.4 (87-91) |

- One ~44K-token reader beside three decoding slots (4 x 256K): reader 3,696 -> 2,548 tok/s, writers 68-72 -> ~26 tok/s while the read lasts.
- Conversation parking: with the pack outside `<data>/packs` the server reports "no SSD tier: no data folder", so parked conversations stay in RAM up to the default cap. `--conversation-spill-dir DIR` turns the SSD tier on; with `--conversation-cache-mib 4096` the RAM part stays bounded, which matters on a 64 GB box.
- For reference only (a different runtime and benchmark script): llama.cpp master `59b7165` on the same box with the same UD-IQ4_XS at 256K (int8 cache, 12 of 40 layers' experts on the CPU, MTP depth 2) measured 112.6 tok/s chat decode and 2,500-2,700 tok/s prompt; 1M with MTP does not fit in 24 GB there.
- Speed only: output was checked on a few prompts and by the needle test above; no parity test against another runtime.
