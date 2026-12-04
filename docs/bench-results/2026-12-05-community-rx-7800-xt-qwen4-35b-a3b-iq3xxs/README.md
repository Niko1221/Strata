# Community benchmark on AMD  Radeon RX 7800 XT

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD  Radeon RX 7800 XT, 16 GiB VRAM
- CPU: 13th Gen Intel(R) Core(TM) i5-13600KF (14 cores, 20 threads); installed RAM: 31.8 GiB; storage: CF600 1TB SSD/NVMe; LIO-ORG LUN-9c1575fc-a3 Unspecified/iSCSI
- OS: Windows 11 (10.0.26300); GPU driver: 32.0.32029.2010; CUDA (driver supports up to): not read
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-iq3xxs
- Context: 262144 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 68.0 (64.2-70.7) | 0.38 (0.33-0.46) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1658.3 (1581.9-1672.1) | not measured | 2.45 (2.43-2.56) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2194.9 (2172.5-2203.7) | not measured | 7.34 (7.31-7.42) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2236.0 (2235.8-2239.7) | not measured | 14.39 (14.35-14.39) |
| agent session, follow-up turns | 14907 (14907-14907) at the last turn | see below | up to 64 | 3 | see below | 70.2 (64.7-92.8) | 2.40 (1.67-3.28) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.6 % (70.6-70.6); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 1.23 s (1.15-1.46). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 483.3 | 1.15 | 66.8 |
| 1 | 4997 | 557 | 4440 | 1363.1 | 3.282 | 65.6 |
| 2 | 6521 | 5051 | 1470 | 891.2 | 1.672 | 65.0 |
| 3 | 9804 | 6573 | 3231 | 1101.2 | 2.956 | 64.7 |
| 4 | 11925 | 9857 | 2068 | 1081.1 | 1.938 | 70.2 |
| 5 | 14907 | 11981 | 2926 | 1192.0 | 2.479 | 90.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 151 s.

## Notes from the submitter

- **Engine**: Strata PR #7774 (`qwen4exp` / `q4_lite`) built for **gfx1101** on Windows with `-DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON`, ROCm 10.2.0a20260930 from the TheRock wheels (hipBLASLt 1.5.0). `strata-device --list-devices` -> `AMD Radeon RX 7800 XT, arch gfx1101, 16.0 GiB, wave32`.
- **Model**: Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS`, prepared with the recipe in `docs/QWEN4_35B.md` (`qwen4_split_gguf.py` trunk view, `iq_pack.py --compat-bf16`). Context 262,144; `--kv int8 --prefill 8192 --vram-reserve-mib 512`.
- **No MTP**: on this build the published Q8_0 sidecar converted by `mtp_qwen4_rt.py` produces drafts that are never accepted (`draft_n=765, draft_n_accepted=0`, same at `--spec 2/4`, with `--plus-one-norms` and `--mtp-hnorm stream`). Reported as issue #7852. Without MTP this card measures 68.0 decode / 2236 at 32K.
- **PCIe matters more than anything else on this card.** The card first sat on a PCIe riser that trained at **x2**; moving it into the board's x16 slot changed the same build on the same model by:

| Test | PCIe gen4 x2 | PCIe gen4 x16 |
| --- | ---: | ---: |
| decode, 256-token generation | 59.7 tok/s | **72.1 tok/s** |
| 2K prompt | 887 tok/s | **1233 tok/s** |
| 8K prompt | 1665 tok/s | **2112 tok/s** |
| 251K prompt, cold | decode 40.9 | **51.5** |

  The x2 link also showed WHEA corrected PCIe errors in the Windows event log. If you benchmark a 16 GB card that streams experts over PCIe, check the link width first (`/metrics` -> `hardware.gpu_pcie_width`).
- **Not run**: output parity against another runtime (checked by eye), vision, `--parallel`, and any card other than one RX 7800 XT. The expert profile is the uniform 40 x 256 ranking, not calibrated.
