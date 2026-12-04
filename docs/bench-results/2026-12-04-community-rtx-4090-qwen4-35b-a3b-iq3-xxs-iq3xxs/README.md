# Community benchmark on NVIDIA GeForce RTX 4090

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4090, 24 GiB VRAM
- CPU: 12th Gen Intel(R) Core(TM) i9-12900KS (16 cores, 24 threads); installed RAM: 127.7 GiB; storage: CT1000T700SSD3 SSD/NVMe
- OS: Windows 11 (10.0.26100); GPU driver: 617.42; CUDA (driver supports up to): 13.4
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=450.00, power_draw_w=268.96, pcie=gen4 x16, pstate=P2, temp_c=59
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-iq3_xxs-IQ3XXS
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata.exe --pack pack-trunk40 --native qwen4-35b-a3b-iq3xxs-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-iq3xxs-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill 4096 --spec 4 --max-context 32768 --kv fp16 --vram-reserve-mib 700 --spec-min-p 0.5 --mtp rt
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 257.5 (233.4-311.0) | 0.14 (0.14-0.17) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 4806.3 (4757.4-4990.7) | not measured | 0.85 (0.83-0.86) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 5402.6 (5316.5-5580.7) | not measured | 3.00 (2.91-3.06) |
| agent session, follow-up turns | 14916 (14883-14918) at the last turn | see below | up to 64 | 3 | see below | 256.0 (238.5-307.7) | 0.83 (0.61-1.37) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14131) new tokens of the files are read once); first turn (nothing cached) first token: 0.58 s (0.53-0.60). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1042.2 | 0.532 | 219.8 |
| 1 | 4997 | 557 | 4440 | 3318.4 | 1.371 | 263.7 |
| 2 | 6521 | 5051 | 1470 | 2443.9 | 0.612 | 252.6 |
| 3 | 9804 | 6573 | 3231 | 3765.3 | 0.887 | 257.3 |
| 4 | 11928 | 9860 | 2068 | 2998.4 | 0.717 | 254.5 |
| 5 | 14918 | 11991 | 2927 | 3589.2 | 0.828 | 307.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 40 s.

## Notes from the submitter
- Engine built from PR #7774 (qwen4exp / q4_lite, head of the PR on top of main 781d7d55a) with -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89, CUDA 13.1, VS 2022 Build Tools.
- Model: Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS` GGUF, prepared with the recipe in `docs/QWEN4_35B.md` (`qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`, `mtp_qwen4_rt.py`). All 10,240 experts (13.2 GiB) are resident in VRAM.
- This run uses MTP (`--spec 4 --spec-min-p 0.5 --mtp <rt dir>`, `STRATA_MTP_STAGE0=1`). The same server without MTP (`--spec 2`, no `--mtp`) measured: short chat decode 204.8 tok/s (203.0-207.4), agent decode 202.1 tok/s, 4K prompt 4773 tok/s, 16K prompt 5416 tok/s.
- The expert profile is uniform (40 layers x 256 experts), not calibrated, because `make_profile.py` hard-codes 48 layers and the overrides were made by setting `N_LAYER=40`.
- Speed only: output was checked by eye on a few prompts, with no parity test against another runtime.
