# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: AMD Ryzen 7 7700X 8-Core Processor (8 cores, 16 threads); installed RAM: 93.4 GiB; storage: zram0; nvme0n1 Samsung SSD 980 PRO 2TB nvme; nvme1n1 EDILOCA EN870 2TB       nvme
- OS: Linux 7.2.15-76070215-generic; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0; engine built for CUDA 13.0
- Strata: project 0.1.72, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=274.05, pcie=gen4 x16, pstate=P2, temp_c=61
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_s
- Context: 524288 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (cuda backend); thinking on for the suite; temperature 0

```text
strata --pack pack --native Qwen4-35B-A3B-GSQ-RCO-IQ3_S-trunk.gguf --native-dense-gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_S-trunk.gguf --ple-gguf Qwen4-35B-A3B-ngram-BF16.gguf --expert-profile expert-profile.bin --expert-cache auto --ple-io ram --prefill 2048 --max-context 524288 --kv int8 --kv-resident 524288 --vram-reserve-mib 1024 --spec 2 --spec-min-p 0.5 --vision --control-vector-scaled qwen4-35b-cvec.gguf:1.0 --control-vector-layer-range 8 33 --cvec-mode project --conversation-spill-dir qwen4 --conversation-spill-mib 20480 --conversation-spill-persist
```

The config's `"drafting": "dflash2"` field resolved at startup to `--draft dflash2 --draft-conf 0.35` (engine log line: "drafting: DFlash2 alone"); no other flags were added or removed.

Environment of the config: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_NO_ARENA_THP=1`

## Method

Run by `python tools/strata_bench.py --long --think` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 56 (53-61) | 0 | 100 (100-100) | 9 | not measured | 265.4 (223.9-298.8) | 0.16 (0.16-0.18) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 5086.1 (5073.2-5115.8) | not measured | 0.80 (0.80-0.80) |
| 16K prompt, fresh | 16057 (16057-16057) | 0 (0-0) | 24 cap | 3 | 5618.5 (5550.7-5621.0) | not measured | 2.88 (2.87-2.91) |
| 32K prompt, fresh | 32048 (32048-32048) | 0 (0-0) | 24 cap | 3 | 5485.1 (5465.1-5541.2) | not measured | 5.87 (5.81-5.89) |
| agent session, follow-up turns | 14945 (14938-14951) at the last turn | see below | up to 64 | 3 | see below | 243.8 (203.2-265.3) | 0.70 (0.39-0.99) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.3 % (70.3-70.4); earlier-turn tokens read again per session: 258 (193-260) (earlier turns that the cache did not hold; the 14095 (14086-14099) new tokens of the files are read once); first turn (nothing cached) first token: 0.40 s (0.25-0.43). Corpus: `repo_docs` (cc35a7105042) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 545 | 0 | 545 | 2269.9 | 0.251 | 241.5 |
| 1 | 5019 | 541 | 4478 | 4603.2 | 0.989 | 243.8 |
| 2 | 6548 | 5015 | 1533 | 4075.0 | 0.399 | 262.6 |
| 3 | 9842 | 6611 | 3231 | 4493.1 | 0.734 | 229.1 |
| 4 | 11962 | 9838 | 2124 | 3862.5 | 0.565 | 241.1 |
| 5 | 14938 | 11958 | 2980 | 4314.5 | 0.706 | 224.8 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 51 s.
