# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: Intel(R) Core(TM) i9-14900KF (24 cores, 32 threads); installed RAM: 63.8 GiB; storage: KINGSTON SNV3S2000G SSD/NVMe (the weights and the PLE shard), WD My Passport 25E2 USB HDD
- OS: Windows 11 (10.0.26200); GPU driver: 32.0.32029.2010; CUDA (driver supports up to): not read
- Strata: project 0.1.74.2, commit not a git checkout; engine 0.1.74.2, built from this tree for Windows with the HIP backend and `-DSTRATA_GEOMETRY=q4_lite`
- Related RDNA3 report on this card: [2026-12-06, 32 GB RAM, official 0.2.28 desktop package](../2026-12-06-community-rx-7900-xtx-32gb-ram-qwen4-ud-q4-k-xl/README.md) — a different quant (`UD-Q4_K_XL`) and a different install; the numbers here come from a source build with the converted MTP sidecar
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b, Unsloth UD-Q4_K_M (source repo `unsloth/Qwen4-35B-A3B-GGUF`), trunk-40 view from `tools/qwen4_split_gguf.py`, the PLE table read from the original shard 2
- Context: 131072 tokens; parallel slots: 1
- Settings: a hand-written config, shown below; thinking off for the suite; temperature 0

```text
strata --pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill 4096 --max-context 131072 --kv int8 --kv-resident 20480 --mtp mtp/rt --spec 4 --spec-min-p 0.5 --vram-reserve-mib 512
```

The MTP sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) was converted with `tools/mtp_qwen4_rt.py`; the expert profile with `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`.

## Method

Run by `python tools/strata_bench.py --long --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 117.0 (100.2-133.6) | 0.28 (0.25-0.33) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 3688.6 (3609.6-3767.6) | not measured | 1.11 (1.10-1.13) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 3941.3 (3906.1-3976.5) | not measured | 4.11 (4.08-4.14) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 2 | 3891.6 (3878.8-3904.3) | not measured | 8.28 (8.26-8.29) |
| agent session, follow-up turns | 15595 (15576-15614) at the last turn | see below | up to 64 | 2 | see below | 106.1 (95.6-123.7) | 0.98 (0.64-1.64) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14820 (14819-14821) new tokens of the files are read once); first turn (nothing cached) first token: 0.53 s (0.50-0.56). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1190.1 | 0.496 | 104.8 |
| 1 | 5698 | 569 | 5129 | 3172.5 | 1.639 | 95.6 |
| 2 | 7218 | 5748 | 1470 | 2293.6 | 0.67 | 103.1 |
| 3 | 10496 | 7265 | 3231 | 3448.6 | 0.976 | 104.8 |
| 4 | 12611 | 10543 | 2068 | 2554.7 | 0.83 | 104.0 |
| 5 | 15576 | 12650 | 2926 | 2745.1 | 1.11 | 104.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

### Long context (beyond the suite)

Three fresh prompts with a unique first token, so the conversation cache cannot help (client-side timings over HTTP, one request each; the server was configured with `--max-context 131072 --kv int8 --kv-resident 20480`):

| Prompt tokens | First token (s) | Implied prompt tok/s | Decode tok/s (32 new tokens) |
| ---: | ---: | ---: | ---: |
| 46,119 | 12.8 | ~3,610 | 115.7 |
| 98,094 | 26.0 | ~3,770 | 96.2 |
| 117,265 | 31.7 | ~3,700 | 82.2 |

Prompt ingestion stays near 3.6-3.8k tok/s to the edge of the configured 128K window; decode falls from 116 to 82 tok/s as the context grows.

### Correctness spot check (not the suite)

Run against the same running server, thinking on, the model card's sampling (temperature 1.0, top_p 0.95, top_k 20), with the server's 12,000-token thinking cap:

- GSM8K, 5-shot, 100 questions: **95.0%**
- GPQA-Diamond, 50 questions: **88.0%** (chemistry 84%, physics 95%, biology 83%)

Small samples; these are a spot check that the Q4_K_M file through the q4_lite path is behaving, not a benchmark claim.

## Correctness and limitations

The suite itself measures speed only. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 56 s.

## Standard protocol

The same server also ran the standard protocol (`strata bench run --url http://127.0.0.1:8080 --track custom`, 2026-12-06):
[2026-12-06-standard-rx-7900-xtx-qwen4-35b-a3b](../2026-12-06-standard-rx-7900-xtx-qwen4-35b-a3b/README.md).
Median of three: short decode 123.9 tok/s, 4K prompt 3,399.7 tok/s, 16K prompt 3,642.4 tok/s; 21 of 21 requests finished.
10 of the 12 sanity checks passed.  I2 and R4 answered correctly but wrapped the JSON in a ```json fence, which the
strict-single-JSON-value check rejects.
