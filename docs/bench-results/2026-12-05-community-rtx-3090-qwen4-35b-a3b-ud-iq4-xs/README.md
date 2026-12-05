# Community benchmark on NVIDIA GeForce RTX 3090

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2666 v3 @ 2.90GHz (10 cores, 20 threads); installed RAM: 61.6 GiB; storage: sda     Micron_1100_MTFDDAK1T0TBN sata; nvme1n1 Fanxiang S790 2TB         nvme; nvme0n1 SSD 1TB                   nvme
- OS: Linux 7.0.0-31-generic; GPU driver: 580.178.04; CUDA (driver supports up to): 13.0
- Strata: project 0.1.74.2; engine source f73230dbd (main, v0.2.27), q4_lite geometry, CUDA sm_86 source build; engine 0.1.74.2
- GPU detail (after the run, near idle): power_limit_w=280.00, power_draw_w=273.09, pcie=gen3 x16, pstate=P2, temp_c=68
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Model provenance: unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS (shard 1 as the qwen4_split_gguf.py trunk view,
  shard 2 as --ple-gguf) packed with iq_pack.py --compat-bf16; MTP sidecar converted with mtp_qwen4_rt.py
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 183.3 (171.4-268.0) | 0.20 (0.19-0.22) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 2435.4 (1700.7-3170.1) | not measured | 1.83 (1.28-2.38) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 3334.8 (2867.0-3802.7) | not measured | 4.94 (4.25-5.63) |
| agent session, follow-up turns | 15587 (15577-15597) at the last turn | see below | up to 64 | 2 | see below | 196.1 (181.2-208.1) | 1.36 (0.52-3.20) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.66 s (0.58-0.73). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 756.7 | 0.734 | 189.0 |
| 1 | 5686 | 557 | 5129 | 1616.9 | 3.196 | 204.5 |
| 2 | 7211 | 5741 | 1470 | 1134.9 | 1.313 | 189.8 |
| 3 | 10505 | 7274 | 3231 | 1598.1 | 2.039 | 186.2 |
| 4 | 12627 | 10559 | 2068 | 1495.0 | 1.402 | 205.8 |
| 5 | 15597 | 12671 | 2926 | 1949.6 | 1.522 | 208.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 39 s.

## Follow-up: the same install at a 262,144-token context

After this run the context was raised to 262,144 and the suite ran once more (`--long`). Decode did not
regress (chat 181.7 tok/s, agent 200.1 tok/s, cache hit 71.3 %); prompts read 3 184.7 / 3 793.5 / 3 738.4 tok/s
at 4K / 16K / 32K (32K first token 8.6 s). The engine traded about 1,000 expert-cache slots for the larger KV
pool (10,148 -> 9,125 slots, 14.48 GiB), hit rate stayed ~100 % over the warm-up traffic; VRAM 23.6 GiB of 24.
