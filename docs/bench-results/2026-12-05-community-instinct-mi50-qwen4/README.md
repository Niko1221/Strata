# Community benchmark on Radeon Instinct MI50 32GB

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Radeon Instinct MI50 32GB, 32 GiB VRAM
- CPU: AMD Ryzen 5 5600X 6-Core Processor (6 cores, 12 threads); installed RAM: 62.7 GiB; storage: sda     KINGSTON RBU-SNS8100S3256GD sata; sdb     INTEL HBRPEKNL0202AH        usb; zram0; nvme0n1 NXM-256 2242                nvme
- OS: Linux 7.3.6-11-omarchy; GPU driver: 7.3.6-11-omarchy; CUDA (driver supports up to): not read
- Strata: project 0.1.74.2, commit not a git checkout; engine 0.1.74.2
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q8_0
- Context: 131072 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 76.2 (46.4-87.9) | 0.47 (0.43-0.51) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 785.8 (761.2-788.5) | not measured | 5.14 (5.12-5.30) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 771.6 (771.2-773.1) | not measured | 20.84 (20.80-20.85) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 752.5 (749.3-753.2) | not measured | 42.63 (42.59-42.81) |
| agent session, follow-up turns | 15596 (15585-15604) at the last turn | see below | up to 64 | 3 | see below | 76.7 (64.2-83.4) | 4.26 (2.14-7.12) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 1.18 s (1.11-1.19). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 472.1 | 1.176 | 82.9 |
| 1 | 5688 | 559 | 5129 | 722.9 | 7.121 | 74.6 |
| 2 | 7208 | 5738 | 1470 | 596.1 | 2.489 | 78.0 |
| 3 | 10492 | 7261 | 3231 | 681.4 | 4.767 | 78.3 |
| 4 | 12611 | 10543 | 2068 | 608.9 | 3.422 | 76.7 |
| 5 | 15596 | 12670 | 2926 | 662.4 | 4.445 | 75.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 309 s.

## How this build was made

gfx906 has no ready-made engine in the 0.2.27/0.2.28 feed (`strata update --check` says: "Ask for the gfx1010 and
gfx906 build"), so this is a source build of Strata 0.2.27 (`f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0`) with the
four gfx906 guards from issues #7787/#7788 and the #8089 fp8-KV opt-out (companion PR): `-DSTRATA_HIP_GFX906=ON
-DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_NO_KV_FP8=ON`, target `strata` (engine 0.1.74.2),
plus `-DCMAKE_HIP_FLAGS="-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false"` and
`-DCMAKE_CXX_FLAGS="-march=native"` (measured +2.2 % decode in an interleaved A/B). System ROCm 10.2 no longer
ships gfx906 libraries, so the build and this run use the community image `mixa3607/rocm-gfx906:7.14-complete`.
The model is Unsloth's Q8_0 GGUF of Qwen4-35B-A3B converted to a 40-block trunk view plus a native-expert pack
(`tools/qwen4_split_gguf.py`, `tools/iq_pack.py --compat-bf16`), with the MTP drafter from
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (`tools/mtp_qwen4_rt.py`) and an English/code draft vocabulary
(`terminal/data/draft_vocab_en.bin` -> `mtp/rt/draft_vocab.bin`, 40,525 instead of 248,320 rows; +1-1.5 %), int8
KV, `--spec 2`, `--ple-row-cache 8388608`, `STRATA_QFUSE=1`, 128K window, one slot, a 140 W power cap (junction
70-85 C under load), and a Radeon RX 5700 XT as the display card hidden from the engine (`gpu: [1]`).

## Limitations

- gfx906 is a source-only build in Strata (docs/OLDER_GPUS.md); the maintainers have no gfx906 card.
- Q4_K_XL / Q8_0 experts take the CUDA-layout kernels on gfx906 (the mode-7 native path is IQ-only), so these
  quants do not get Strata's gfx906 expert fast path; an IQ4_XS pack measured only +2.7 % against Q4_K_XL.
- Decode is GPU-kernel-bound on this card: a decode window costs 24 ms, 18-19 ms of it GPU time
  (per-stage profile in the evidence), so the practical engine ceiling is ~80-85 tok/s - far below the
  157-180 tok/s bandwidth ceiling.
- 7,868 of the 10,240 expert slots are in VRAM at 128K; the rest runs from a pinned RAM arena (98-99 % cache hit).
