# 2026-12-25 — long soak on 2x Tesla P40 (sm_61), Qwen3.8-Flash-Next IQ3_S, 131 072 context

`docs/TEST_REQUESTS.md` asks for "a long soak (an hour or more of back-to-back requests) on a split or resident setup". This is that run: 65 minutes 21 seconds of back-to-back requests on a layer-split pair of Tesla P40s, one request released as soon as the previous one finished. It was a separate run from the standard-protocol report [`2026-12-25-standard-2x-tesla-p40-2601c2f8`](2026-12-25-standard-2x-tesla-p40-2601c2f8/); the container was restarted before it, so the engine loaded its weights fresh.

Started 2026-12-25T23:22:47Z, last request finished 2026-12-26T00:28:08Z. **150 requests, 0 failures.**

## Machine and engine

- 2x Tesla P40 24 GB (22.5 GiB usable each, PCIe 3.0 x16), layer split `--gpu 0` and `--gpu 1`
- Intel Xeon E5-2697 v4 (14c/28t), 188 GiB RAM, Ubuntu 24.04.5 LTS, kernel 6.12.122+deb13-amd64
- driver 580.196.11, Docker image `ghcr.io/niko1221/strata:0.2.44-cuda12`, Strata 0.2.44, engine 0.1.94 (CUDA 12 release build `release-0.1.94-cuda12-12.9`, arch list includes sm_60 and sm_61)
- model: Qwen3.8-Flash-Next GSQ-RCO IQ3_S, `--max-context 131072`, `--kv int8`, `--kv-resident 32768`, `--ple-io ram`, `--prefill auto`, `--expert-cache auto`, MTP drafting `--spec 4 --spec-min-p 0.5`, vision on CPU, `PARALLEL=2`
- nothing else on the box used the GPUs; the model files sit on a 1 TiB spinning-disk zvol

## Method

`soak_p40.py` sends requests one at a time to the loopback server and records the engine's own `prompt_ms`/`predicted_ms` timings plus the usage block for every request:

- odd requests: the same short greedy probe (69 input tokens, cap 128, `temperature 0`)
- even requests: a fresh prompt of 1 000 synthetic records (19 072 input tokens each time, cap 512). Each long prompt uses a different block of records, so nothing is served from the prompt cache — `cached_tokens` was 0 on all 75 of them
- `nvidia-smi` sampled every 15 s on both cards in parallel (`gpu-samples.csv`), and the identical probe was also run once before the soak and once after it

## Result

| Stage | n | Decode tok/s (median, range) | Prefill tok/s (median, range) |
| --- | ---: | --- | --- |
| short probe (69 tokens in) | 75 | 37.18 (31.12 - 44.08) | 18.63 (15.52 - 67.91) |
| long request (19 072 tokens in) | 75 | 34.80 (30.76 - 41.07) | 564.51 (562.70 - 569.05) |

The short-prompt prefill figure is the fixed cost of a request spread over 69 tokens; read prompt speed from the long requests.

Per 10-minute bucket, medians:

| Minutes | short decode | long decode | long prefill | GPU 0 degC | GPU 0 W | GPU 1 degC | GPU 1 W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-10 | 39.19 (n=12) | 34.58 (n=11) | 565.15 | 46 | 143.5 | 43 | 127.6 |
| 10-20 | 36.25 (n=11) | 34.32 (n=11) | 564.62 | 46 | 118.4 | 45 | 146.8 |
| 20-30 | 37.31 (n=12) | 36.49 (n=12) | 564.10 | 47 | 138.5 | 45 | 140.4 |
| 30-40 | 36.41 (n=11) | 33.87 (n=11) | 564.48 | 47.5 | 143.6 | 45 | 139.7 |
| 40-50 | 36.88 (n=12) | 34.99 (n=12) | 564.18 | 47.5 | 139.8 | 45 | 139.3 |
| 50-60 | 37.18 (n=11) | 35.16 (n=11) | 564.44 | 48.5 | 130.7 | 45 | 133.4 |
| 60-70 | 35.49 (n=6) | 35.51 (n=7) | 564.52 | 48 | 129.7 | 45 | 140.4 |

Nothing slid during the hour: the 19k-token prefill median moves by 0.11% between the first and last bucket (565.15 → 564.52), and the decode medians stay inside the run-to-run spread of a single request (short 35.49-39.19, long 33.87-36.49).

## GPU trace

261 samples per card at a 15 s cadence, over the whole soak window.

| Card | Temperature median (min - max) | Power median (min - max) | VRAM used |
| --- | --- | --- | --- |
| P40 GPU 0 | 47 degC (29 - 53) | 133.5 W (52.2 - 246.7) | 22 111 - 22 345 MiB |
| P40 GPU 1 | 45 degC (27 - 48) | 140.5 W (51.9 - 239.1) | 22 227 - 22 381 MiB |

Peak temperature 53 degC on GPU 0 at 23:45:05Z, 48 degC on GPU 1. `nvidia-smi` reports the power limit as 200 W on both cards; the instantaneous `power.draw` readings go above that (246.7 W peak), which I cannot explain from these samples — the number is reported as measured. Utilisation sampled by the 15 s loop ranged from 0% (the idle gaps it happened to catch) to 100%.

## The before/after probe

The same greedy probe ran once immediately after the engine reported itself loaded and once at the end of the soak: 29.35 tok/s before, 39.27 tok/s after. The "before" figure is the engine's first request after loading, so my reading is that the gap is warm-up rather than a change during the run — the steady-state probe medians in the bucket table above (37.18 and 35.49) sit where the after-probe is, not where the before-probe is.

## Files

- `soak-requests.jsonl` — one JSON line per request: the raw usage and timings block, the derived tok/s, the GPU snapshot taken with that request. First line is the run metadata, last line the closing metadata and the after-probe.
- `gpu-samples.csv` — `nvidia-smi index, temperature.gpu, power.draw, power.limit, utilization.gpu, memory.used` every 15 s.
- `soak_p40.py` — the harness that produced the log.
- `engine-log-excerpt.txt` — the container's own log for the run, with the API-key lines removed.

## Limits

- One machine, one run, one quantization. No second pair, no unequal pair, no Windows.
- The soak used the server as this box runs it day to day (`PARALLEL=2`), not a dedicated single-slot engine.
- The model files are on a spinning disk. `--ple-io ram` keeps the PLE table in RAM from the start, so the prompt rates here are not drive-limited; the load time (about 2 minutes) is.
- Requests were issued from one client on loopback, strictly one at a time, so this measures sustained single-stream behaviour, not the concurrency stage of the protocol.

Prepared with a coding agent writing the harness on my own machine; I read every line of the log and the report before submitting. The raw log, the CSV and the script are the run's own output.
