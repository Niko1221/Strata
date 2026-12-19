# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-18 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30GHz (18 cores, 36 threads); installed RAM: 62.6 GiB; storage: sda     SanDisk SSD PLUS 2000GB    sata; sdb     TOSHIBA MQ02ABD100H        usb; sdc     SanDisk SSD PLUS 1000GB    usb; zram0; nvme0n1 SKHynix_HFS256GD9TNG-L3A0B nvme
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=154.31, pcie=gen3 x8, pstate=P1, temp_c=76
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
component:strata-q4-lite --pack qwen4-35b-a3b-gsq-rco-iq3_xxs --native trunk40-GSQ-RCO-IQ3_XXS.gguf --native-dense-gguf trunk40-GSQ-RCO-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 131072 --kv-resident 32768
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 161.4 (142.3-203.4) | 0.23 (0.22-0.25) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2775.3 (2773.9-2793.2) | not measured | 1.47 (1.46-1.47) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3258.1 (3243.0-3286.1) | not measured | 4.96 (4.92-4.99) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3249.7 (3238.6-3257.5) | not measured | 9.92 (9.89-9.95) |
| agent session, follow-up turns | 15628 (15593-15639) at the last turn | see below | up to 64 | 3 | see below | 166.5 (151.0-178.7) | 1.21 (0.75-2.17) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14820 (14819-14823) new tokens of the files are read once); first turn (nothing cached) first token: 0.69 s (0.60-0.77). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 938.8 | 0.598 | 168.7 |
| 1 | 5688 | 559 | 5129 | 2393.5 | 2.169 | 166.5 |
| 2 | 7214 | 5744 | 1470 | 1940.1 | 0.78 | 163.7 |
| 3 | 10508 | 7277 | 3231 | 2445.9 | 1.352 | 151.0 |
| 4 | 12627 | 10559 | 2068 | 2223.9 | 0.957 | 164.3 |
| 5 | 15593 | 12667 | 2926 | 2470.4 | 1.214 | 161.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 87 s.
