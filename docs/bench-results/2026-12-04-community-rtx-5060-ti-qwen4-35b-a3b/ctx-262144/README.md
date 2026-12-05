# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: 12th Gen Intel(R) Core(TM) i5-12400F (6 cores, 12 threads); installed RAM: 63.8 GiB; storage: CT1000MX500SSD1 SSD/SATA; CT500BX500SSD1 SSD/SATA; GIGABYTE GP-GSM2NE3512GNTD SSD/NVMe; E15-1TB-PHISON-SSD-B47R SSD/NVMe
- OS: Windows 11 (10.0.26200); GPU driver: 610.62; CUDA (driver supports up to): 13.3
- Strata: engine 0.1.73, built from source at PR #7774 head `ac85058ca` (the runner records no commit). Windows build with MSVC 14.44 (VS 2022 Build Tools), CUDA 13.0.88 and Ninja: the `cuda-compile` preset plus `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_HY4_FLASH=OFF`; served by the same tree's `terminal/serve` (`python -m serve.server --engine strata`)
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=126.46, pcie=gen4 x8, pstate=P1, temp_c=67
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b, Unsloth Dynamic UD-Q4_K_M (source repo `unsloth/Qwen4-35B-A3B-GGUF` on Hugging Face), split with `qwen4_split_gguf.py` and packed with `iq_pack.py --compat-bf16`; `--ple-gguf` points at shard 2; uniform expert profile (`make_profile.py --no-base --n-layer 40 --n-expert 256`); MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` converted with `mtp_qwen4_rt.py`
- Context: 262144 tokens; parallel slots: 1
- Settings: engine flags `--expert-cache auto --prefill auto --max-context 262144 --kv int8 --kv-resident 32768 --spec 4 --spec-min-p 0.5 --mtp <rt> --vram-reserve-mib 700` (full command line in the first line of `engine-log-excerpt.txt`); thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 93.5 (87.0-116.8) | 0.33 (0.31-0.36) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2249.2 (2248.6-2277.4) | not measured | 1.81 (1.78-1.81) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2770.3 (2768.0-2803.0) | not measured | 5.82 (5.75-5.83) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2803.5 (2800.8-2811.9) | not measured | 11.47 (11.43-11.48) |
| agent session, follow-up turns | 14927 (14908-14931) at the last turn | see below | up to 64 | 3 | see below | 114.5 (94.8-129.7) | 1.41 (0.93-1.84) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14131) new tokens of the files are read once); first turn (nothing cached) first token: 0.75 s (0.69-0.76). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 816.3 | 0.687 | 88.3 |
| 1 | 5009 | 569 | 4440 | 2438.0 | 1.844 | 94.8 |
| 2 | 6535 | 5065 | 1470 | 1622.5 | 0.925 | 106.2 |
| 3 | 9819 | 6588 | 3231 | 2096.7 | 1.571 | 108.2 |
| 4 | 11949 | 9881 | 2068 | 1874.7 | 1.124 | 114.9 |
| 5 | 14931 | 12005 | 2926 | 2135.6 | 1.393 | 118.8 |

Per-request data: `results.json`. Engine log lines from the start of the session that served this run: `engine-log-excerpt.txt` (the server was started before the runner; local paths shortened to `<data>`).

## Memory on a 16 GB card

From `engine-log-excerpt.txt`: `--expert-cache auto` keeps 4,216 of the 10,240 expert pairs (7.72 GiB) in VRAM. KV streaming keeps 32,768 of 262,144 cells per QSA layer in VRAM, with the K/V in 2.58 GiB of pinned RAM. The 131,072-token run on the same machine is in the [parent folder](../README.md).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 108 s.
