# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPUs and VRAM: **two cards, layer split** - NVIDIA GeForce RTX 4070 Ti 12 GiB (compute capability 8.9, sm_89) and NVIDIA GeForce RTX 2080 Ti 22 GiB (compute capability 7.5, sm_75, PCIe 3.0 x4). The engine places the layers itself (`--layer-split auto`); the harness above names only the first card.
- CPU: 13th Gen Intel(R) Core(TM) i7-13700K (16 cores, 24 threads); installed RAM: 62.6 GiB; storage: sda     ST4000VX016-3CV104        sata; nvme0n1 TOPMORE Gemini            nvme; nvme4n1 TOPMORE Gemini            nvme; nvme1n1 Samsung SSD 970 PRO 512GB nvme; nvme2n1 TOPMORE Libra             nvme; nvme3n1 Lexar 1TB SSD             nvme
- OS: Linux 6.12.111+deb13-amd64; GPU driver: 615.71.09; CUDA (driver supports up to): 13.4
- Strata: project 0.1.75.0, commit not a git checkout; engine 0.1.74
- GPU detail (after the run, near idle): power_limit_w=285.00, power_draw_w=38.51, pcie=gen4 x16, pstate=P2, temp_c=48
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q8_k_xl
- Context: 131072 tokens; parallel slots: 1
- Settings: `--layer-split auto` across both cards, `--kv int8`, `--kv-resident 32768`, `--expert-cache auto`, `--prefill 4096`, `--vram-reserve-mib 512`, MTP draft layer on (`--mtp mtp-rt --spec 3 --spec-min-p 0.5`, built at install by the BF16 route); thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 106.4 (96.5-113.0) | 0.33 (0.31-0.35) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 891.8 (891.8-892.7) | not measured | 4.52 (4.52-4.52) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1076.8 (1076.5-1078.0) | not measured | 14.93 (14.92-14.94) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1107.1 (1104.7-1107.3) | not measured | 28.98 (28.97-29.04) |
| agent session, follow-up turns | 15588 (15583-15607) at the last turn | see below | up to 64 | 3 | see below | 105.7 (99.0-116.4) | 3.31 (1.80-6.86) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 1.78 s (1.20-1.84). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 302.8 | 1.838 | 92.9 |
| 1 | 5688 | 559 | 5129 | 772.1 | 6.857 | 99.0 |
| 2 | 7213 | 5743 | 1470 | 735.0 | 2.034 | 101.3 |
| 3 | 10504 | 7273 | 3231 | 678.7 | 4.801 | 101.5 |
| 4 | 12622 | 10554 | 2068 | 715.6 | 2.916 | 110.7 |
| 5 | 15588 | 12662 | 2926 | 849.0 | 3.473 | 101.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 234 s.

## Notes from the submitter

- **A mixed-generation pair.** This PC has one Ada card and one Turing card (sm_89 + sm_75) with unequal VRAM
  (12 GiB and 22 GiB). `strata setup` warns that sm_75 is *built* for this model but not *run* with it yet; it ran
  here without a kernel failure. The engine's automatic split put the small, faster card first and the 22 GiB card
  last (the head and the draft layer), and every card loaded only its own layers' dense weights.
- **What is compared.** The same machine, the same settings and the same MTP draft layer were used for
  `UD-Q5_K_XL` and `UD-Q8_K_XL`; see the sibling report
  `2026-12-05-community-2x-4070ti-2080ti-qwen4-35b-a3b-ud-q5-k-xl/`.
  Q5_K_XL fits almost all of its expert pairs in the two cards (10,131 of 10,240 profiled pairs), while
  Q8_K_XL does not and reads the rest from RAM, which costs it most of its prompt throughput on the
  slower PCIe 3.0 x4 link.
- **`--pipeline-windows 2` was measured and is not in this report's numbers.** On this pair it lowered decode by
  about 14 % (chat 127.4 -> 108.9 tok/s, agent 128.5 -> 110.5 tok/s) and prompt throughput by 0.6 to 1.5 %. The
  engine said why at the start: on a two-stage split the draft layer has to sit on the first card and needs
  `--mtp-draft-vocab` (`draft_vocab.bin`), which this install does not carry.
- **Not tested:** answer correctness or KL (this is the speed suite only), pictures (installed with `--vision no`),
  several requests at once, contexts above 32,768 prompt tokens, and any needle/recall check.

