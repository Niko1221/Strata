# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2027-01-02 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz (4 cores, 8 threads); installed RAM: 56.0 GiB; storage: GXF-R-2TB-2280 SSD/NVMe; Q200 EX. SSD/RAID
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- Strata: `v0.2.49` (`3a78c82f1`, engine `0.1.101`), local source build (`q4_lite`, CUDA `13.2.51`, `sm_120`, MSVC VS 2026)
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=71.19, pcie=gen3 x8, pstate=P1, temp_c=58.41
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4-k-xl-v0249
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata.exe --pack pack --native Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-trunk40.gguf --native-dense-gguf Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-trunk40.gguf --ple-gguf Qwen4-35B-A3B-ngram-BF16.gguf --mtp rt --expert-profile expert-profile-qwen4-35b-a3b.bin --expert-cache auto --spec 4 --spec-min-p 0.5 --rope-scaling yarn --rope-scale 4 --kv k8v4 --kv-resident 16384 --conversation-cache-mib 8192 --vram-reserve-mib 1280 --prefill auto:16384 --max-context 262144 --vram-elastic
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 98.6 (83.5-119.9) | 0.40 (0.37-0.44) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2484.5 (2346.1-2495.5) | not measured | 1.64 (1.64-1.75) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3396.5 (3392.7-3428.6) | not measured | 4.77 (4.73-4.79) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3626.3 (3618.4-3645.7) | not measured | 8.90 (8.86-8.93) |
| agent session, follow-up turns | 16548 (16538-16553) at the last turn | see below | up to 64 | 3 | see below | 128.9 (104.7-144.3) | 2.26 (1.49-3.44) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.9 % (45.0-68.9); earlier-turn tokens read again per session: 561 (560-13134) (earlier turns that the cache did not hold; the 15779 (15778-15779) new tokens of the files are read once); first turn (nothing cached) first token: 0.90 s (0.90-0.91). Corpus: `repo_docs` (efd209fe8424) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 626.1 | 0.895 | 89.3 |
| 1 | 5466 | 0 | 5466 | 1972.7 | 2.817 | 111.2 |
| 2 | 7000 | 5529 | 1471 | 975.8 | 1.606 | 104.7 |
| 3 | 10420 | 7050 | 3370 | 1373.7 | 2.554 | 128.9 |
| 4 | 13114 | 10471 | 2643 | 1398.3 | 1.939 | 132.3 |
| 5 | 16538 | 13149 | 3389 | 1529.8 | 2.262 | 110.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## 65-minute back-to-back soak test (`soak-results.json`)

Following `docs/TEST_REQUESTS.md`, a second fresh stock `v0.2.49` (`3a78c82f1`) server ran back-to-back `/v1/chat/completions` requests (`max_tokens=256`, `temperature=0`, thinking off, streaming) cycling through `short_chat`, `fresh_4k`, `agent_followup` (prefix reuse), and `fresh_12k` for ~65 minutes (`3,893.7 s` recorded up to checkpoint `#990`; request `#991` also returned HTTP 200 at `3,897.8 s` before a client-side `save_report()` keyword typo exited the harness script).

| Metric | Value |
| --- | ---: |
| Recorded requests (saved JSON) | 990 / 990 HTTP 200 (`0` failed, `0` OOMs, `0` crashes) |
| Total prompt tokens processed | 4,046,595 |
| Total completion tokens generated | 189,276 |
| Decode drift — 1st half (`n=495`) | median **95.0 tok/s** (38.0–139.7) |
| Decode drift — 2nd half (`n=495`) | median **96.3 tok/s** (57.3–144.7) (`+1.37%`, no degradation) |

### Soak throughput by category

| Category | Requests | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) | Total s median (range) |
| --- | ---: | --- | --- | --- | --- |
| `short_chat` | 248 | 85.85 (29.2–109.7) | 89.35 (38.0–119.7) | 0.51 (0.40–1.47) | 2.81 (2.06–6.15) |
| `fresh_4k` | 248 | 1768.85 (1486.4–1931.9) | 109.9 (76.3–144.7) | 1.92 (1.75–2.28) | 4.22 (3.03–5.35) |
| `agent_followup` | 247 | 1812.2 (128.1–2002.8) | 87.6 (48.5–122.0) | 1.90 (0.39–2.50) | 3.47 (1.61–5.19) |
| `fresh_12k` | 247 | 2748.2 (2418.9–3097.3) | 100.7 (57.3–131.0) | 3.60 (3.19–4.11) | 5.17 (3.91–7.77) |

### Thermal and memory telemetry (sampled every 60 s via `nvidia-smi` / PowerShell)

| Metric | Min | Median | Max |
| --- | ---: | ---: | ---: |
| GPU temperature (°C) | 44.57 | 59.6 | 70.05 |
| GPU power draw (W, limit 180 W) | 34.4 | 105.7 | 153.37 |
| SM clock (MHz) | 2302 | 2812 | 2835 |
| VRAM used (MiB) | 15380 | 15524 | 15699 |
| VRAM free (MiB) | 354 | 529 | 673 |
| `strata.exe` working set (MiB) | 20646.3 | 21218.4 | 27944.8 |
| `strata.exe` private bytes (MiB) | 41490.3 | 42439.1 | 42603.8 |

Per-request data and 60 s telemetry samples: `soak-results.json`.

## Correctness and limitations

Not measured: this is a speed and stability report (no quality/needle/coding-task correctness run). The soak script exited at `3,897.8 s` (after request `#991` returned HTTP 200) due to a client-side `t_end_wall=` keyword typo in `save_report()`, so `soak-results.json` preserves the clean periodic checkpoint at request `#990` (with empty `ended_utc`). The server itself completed all 991 requests without errors or restarts. Machine details come from the server, `nvidia-smi`, and the OS; background desktop load was not isolated. Note the GPU runs at **PCIe Gen3 x8** (~6.8 GB/s host->device measured by Strata). Total time of the `strata_bench.py --long` suite: 113 s.
