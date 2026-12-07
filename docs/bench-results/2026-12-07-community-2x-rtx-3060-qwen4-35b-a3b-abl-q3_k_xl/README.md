# Community benchmark on 2x NVIDIA GeForce RTX 3060: abliterated Qwen4-35B-A3B UD-Q3_K_XL

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: 2x NVIDIA GeForce RTX 3060, 12 GiB VRAM each, layer split (`auto`)
- CPU: 12th Gen Intel(R) Core(TM) i5-12400 (6 cores, 6 threads); installed RAM: 44.0 GiB
- OS: Linux 7.0.14-30-pve; GPU driver: 595.84; CUDA (driver supports up to): 13.2
- Strata v0.2.27; engine 0.1.74 (reported project version 0.1.74.2)
- PCIe: GPU 0 up to gen4, x16; GPU 1 up to gen3, x4. Power limit 170 W per card
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: abliterated Qwen4-35B-A3B (SC117), **UD-Q3_K_XL** GGUF. The file names and the server model name say `UD-IQ4_XS` only because the custom build links the files under the official names setup expects; `results.json` keeps those names unchanged
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
component:strata-q4-lite --pack qwen4-35b-a3b-custom-qwen4-abl-q3kxl --native trunk40-UD-IQ4_XS.gguf --native-dense-gguf trunk40-UD-IQ4_XS.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 3072 --vram-reserve-mib 512 --kv int8 --spec 2 --max-context 262144 --kv-resident 32768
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 107.1 (102.8-121.7) | 0.31 (0.30-0.34) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1526.2 (1015.6-1554.9) | not measured | 2.65 (2.60-3.98) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2384.1 (2380.7-2398.9) | not measured | 6.76 (6.72-6.77) |
| agent session, follow-up turns | 14904 (14901-14917) at the last turn | see below | up to 64 | 3 | see below | 101.8 (94.9-106.0) | 2.34 (1.37-4.55) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.90 s (0.81-1.53). Corpus: `repo_docs` (1a05a862756d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 359.8 | 1.534 | 113.9 |
| 1 | 4999 | 559 | 4440 | 978.8 | 4.555 | 97.7 |
| 2 | 6526 | 5056 | 1470 | 879.9 | 1.689 | 106.0 |
| 3 | 9817 | 6586 | 3231 | 1141.3 | 2.851 | 100.3 |
| 4 | 11936 | 9868 | 2068 | 1111.0 | 1.881 | 105.3 |
| 5 | 14917 | 11991 | 2926 | 1207.9 | 2.444 | 94.9 |

Per-request data: `results.json`.

## Extra: `STRATA_GU_NT512` A/B (issue #8462)

Measured on 2026-12-06 with a separate script, not with `strata_bench.py`: same machine and model, one engine process per arm, four prompts (story, code, explanation, list), 3 runs each, plus two 11.4k-token prompts for prefill.

| Arm | Decode tok/s, overall median | Prefill tok/s, prompt 1 / 2 |
| --- | ---: | ---: |
| 0.1.74 (run 1) | 114.5 | 2088 / 2120 |
| 0.1.75.1, NT512=0 | 112.2 | 2062 / 2216 |
| 0.1.75.1, NT512=1 | 111.7 | 2163 / 2222 |
| 0.1.74 (run 2) | 113.7 | 2125 / 2135 |

No measurable gain from `STRATA_GU_NT512=1` on sm_86 here. Per-run decode values are in issue #8462. That issue names the quantization `UD-IQ4_XS`; the files actually used were the `UD-Q3_K_XL` ones above.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 98 s.
