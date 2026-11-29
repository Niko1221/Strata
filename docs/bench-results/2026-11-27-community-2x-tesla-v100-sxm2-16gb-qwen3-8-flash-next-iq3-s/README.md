# Community benchmark on Tesla V100-SXM2-16GB + Tesla V100-SXM2-16GB

Measured on 2026-11-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Tesla V100-SXM2-16GB + Tesla V100-SXM2-16GB, 32 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2699 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 125.7 GiB; storage: sda     SAMSUNG HD321KJ     sata; sdb     SAMSUNG HD502HJ     sata; zram0; nvme0n1 KINGSTON SNV3S4000G nvme
- OS: Linux 7.3.4-300.fc45.x86_64; GPU driver: 580.196.07; CUDA (driver supports up to): 13.0
- Strata: project 0.1.69, commit not a git checkout; engine 0.1.69
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=73.13, pcie=gen3 x16, pstate=P0, temp_c=58
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=95.37, pcie=gen3 x16, pstate=P0, temp_c=61
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-iq3_s
- Context: 160000 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp rt --max-context 160000 --kv int8 --ple-io ram --kv-resident 32768 --vision --conversation-cache-min-tokens 2048 --conversation-cache-mib 12000 --vram-reserve-mib 768
```

Environment of the config: `STRATA_SM70_TABLE=1`, `STRATA_Q8_GATHER_WIDE=0`, `STRATA_PF_WMMA=1`, `STRATA_PF_WMMA2=1`, `STRATA_GDN_REC_WARP=2`, `STRATA_ARGMAX_ROWS_SM70=1`, `STRATA_GR_NORM_FAST=1`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 34.8 (28.4-59.8) | 0.49 (0.35-1.15) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1013.8 (1013.4-1040.9) | not measured | 3.99 (3.89-4.00) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1956.1 (1811.5-1971.7) | not measured | 8.27 (8.19-10.73) |
| agent session, follow-up turns | 14906 (14906-14911) at the last turn | see below | up to 64 | 3 | see below | 37.3 (9.6-46.4) | 4.45 (3.72-5.26) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 % (70.9-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14033 (14033-14033) new tokens of the files are read once); first turn (nothing cached) first token: 2.99 s (2.65-3.18). Corpus: `repo_docs` (8ba45cf16bd6) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 233.6 | 2.648 | 37.7 |
| 1 | 4994 | 620 | 4374 | 991.1 | 4.499 | 37.5 |
| 2 | 6530 | 5057 | 1473 | 397.1 | 3.758 | 37.3 |
| 3 | 9827 | 6593 | 3234 | 732.9 | 4.463 | 38.9 |
| 4 | 11961 | 9890 | 2071 | 491.8 | 4.264 | 36.5 |
| 5 | 14906 | 12020 | 2886 | 634.7 | 4.598 | 32.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 189 s.
