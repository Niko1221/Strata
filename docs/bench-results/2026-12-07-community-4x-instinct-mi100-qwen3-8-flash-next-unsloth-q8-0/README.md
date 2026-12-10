# Community benchmark on AMD Instinct MI100 + AMD Instinct MI100 + AMD Instinct MI100 + AMD Instinct MI100

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Instinct MI100 + AMD Instinct MI100 + AMD Instinct MI100 + AMD Instinct MI100, 128 GiB VRAM
- CPU: AMD Ryzen 9 9950X3D 16-Core Processor (16 cores, 32 threads); installed RAM: 123.5 GiB; storage: sda     BUP Slim BK            usb; sdb     ST1000LM024 HN-M101MBB usb; sdc     Flash Drive            usb; sdd     ST1000LM024 HN-M101MBB sata; sde     WDC WD60NDZW-11C8XS0   usb; sdf     ST1000LM024 HN-M101MBB sata; sdg     WDC WDS100T2B0A-00SM50 sata; sr0     Optical Drive          usb; nvme0n1 CT4000T700SSD3         nvme; nvme1n1 CT1000P3PSSD8          nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 6.19.14.31400000; ROCm: 7.14.1; engine built for gfx908
- Strata: project 0.1.75.2, commit not a git checkout; engine 0.1.75.2
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-unsloth-q8_0
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata --pack unsloth-q8_0 --native Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 262144 --kv int8 --kv-resident 32768 --resident-budget-gib 102 --vision --vram-reserve-mib 700
```

Environment of the config: `STRATA_ROUTE_TAIL_SKIP=0`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 59.7 (53.7-103.5) | 0.41 (0.38-0.47) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1372.7 (1341.0-1373.0) | not measured | 2.95 (2.95-3.02) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2204.4 (2199.6-2207.6) | not measured | 7.31 (7.30-7.33) |
| agent session, follow-up turns | 15698 (15694-15710) at the last turn | see below | up to 64 | 3 | see below | 52.4 (47.8-61.1) | 2.65 (1.61-4.09) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.5 % (71.5-71.5); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14831 (14831-14832) new tokens of the files are read once); first turn (nothing cached) first token: 1.00 s (0.94-1.00). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 663.2 | 0.943 | 30.9 |
| 1 | 5749 | 618 | 5131 | 1263.5 | 4.092 | 47.8 |
| 2 | 7276 | 5804 | 1472 | 888.9 | 1.683 | 56.8 |
| 3 | 10573 | 7339 | 3234 | 1123.0 | 2.909 | 50.3 |
| 4 | 12707 | 10636 | 2071 | 998.9 | 2.101 | 53.6 |
| 5 | 15694 | 12766 | 2928 | 1093.0 | 2.707 | 52.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`, `amd-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 116 s.
