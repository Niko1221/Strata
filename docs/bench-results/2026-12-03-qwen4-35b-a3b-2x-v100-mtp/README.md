# Community benchmark on Tesla V100-PCIE-16GB + Tesla V100-PCIE-16GB

Measured on 2026-12-03 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Tesla V100-PCIE-16GB + Tesla V100-PCIE-16GB, 32 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz (28 cores, 56 threads); installed RAM: 94.3 GiB; storage: nvme0n1 CT500P310SSD8 nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=46.85, pcie=gen3 x16, pstate=P0, temp_c=44
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=47.88, pcie=gen3 x16, pstate=P0, temp_c=45
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_m
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill 4096 --max-context 262144 --kv int8 --vram-reserve-mib 512 --spec 4 --kv-resident 20480 --conversation-cache-mib 2048 --mtp rt
```

Environment of the config: `CUDA_VISIBLE_DEVICES=1,2`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_NO_ARENA_THP=1`, `STRATA_MTP_STAGE0=1`

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 116.8 (106.0-148.2) | 0.23 (0.22-0.37) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 2442.7 (2375.6-2509.8) | not measured | 1.67 (1.63-1.71) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 3793.8 (3706.7-3881.0) | not measured | 4.27 (4.17-4.37) |
| agent session, follow-up turns | 14905 (14897-14913) at the last turn | see below | up to 64 | 2 | see below | 122.6 (104.1-135.7) | 1.32 (0.76-1.84) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.6-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 0.82 s (0.79-0.86). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 721.0 | 0.786 | 104.4 |
| 1 | 5009 | 569 | 4440 | 2456.8 | 1.84 | 121.3 |
| 2 | 6535 | 5065 | 1470 | 1918.6 | 0.791 | 124.9 |
| 3 | 9819 | 6588 | 3231 | 2292.6 | 1.438 | 104.1 |
| 4 | 11941 | 9873 | 2068 | 2054.0 | 1.033 | 123.9 |
| 5 | 14913 | 11987 | 2926 | 2267.9 | 1.319 | 106.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 41 s.
