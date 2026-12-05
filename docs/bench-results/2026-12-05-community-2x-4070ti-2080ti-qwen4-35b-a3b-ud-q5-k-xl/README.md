# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPUs and VRAM: **two cards, layer split** - NVIDIA GeForce RTX 4070 Ti 12 GiB (compute capability 8.9, sm_89) and NVIDIA GeForce RTX 2080 Ti 22 GiB (compute capability 7.5, sm_75, PCIe 3.0 x4). The engine places the layers itself (`--layer-split auto`); the harness above names only the first card.
- CPU: 13th Gen Intel(R) Core(TM) i7-13700K (16 cores, 24 threads); installed RAM: 62.6 GiB; storage: sda     ST4000VX016-3CV104        sata; nvme0n1 TOPMORE Gemini            nvme; nvme4n1 TOPMORE Gemini            nvme; nvme1n1 Samsung SSD 970 PRO 512GB nvme; nvme2n1 TOPMORE Libra             nvme; nvme3n1 Lexar 1TB SSD             nvme
- OS: Linux 6.12.111+deb13-amd64; GPU driver: 615.71.09; CUDA (driver supports up to): 13.4
- Strata: project 0.1.75.0, commit not a git checkout; engine 0.1.74
- GPU detail (after the run, near idle): power_limit_w=285.00, power_draw_w=41.97, pcie=gen4 x16, pstate=P2, temp_c=50
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q5_k_xl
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 127.4 (112.7-156.1) | 0.28 (0.26-0.31) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2267.2 (2262.4-2276.8) | not measured | 1.79 (1.78-1.79) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2836.2 (2825.6-2852.1) | not measured | 5.68 (5.65-5.70) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2895.9 (2885.3-2900.0) | not measured | 11.10 (11.08-11.14) |
| agent session, follow-up turns | 15581 (15575-15594) at the last turn | see below | up to 64 | 3 | see below | 128.5 (109.7-141.7) | 1.43 (0.83-2.60) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.56 s (0.54-0.57). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1115.0 | 0.538 | 133.7 |
| 1 | 5688 | 559 | 5129 | 2252.3 | 2.595 | 127.5 |
| 2 | 7212 | 5742 | 1470 | 1772.8 | 0.88 | 128.5 |
| 3 | 10497 | 7266 | 3231 | 2115.2 | 1.585 | 128.8 |
| 4 | 12612 | 10544 | 2068 | 1934.3 | 1.103 | 127.9 |
| 5 | 15581 | 12655 | 2926 | 2078.6 | 1.437 | 128.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 99 s.

## Notes from the submitter

- **A mixed-generation pair.** This PC has one Ada card and one Turing card (sm_89 + sm_75) with unequal VRAM
  (12 GiB and 22 GiB). `strata setup` warns that sm_75 is *built* for this model but not *run* with it yet; it ran
  here without a kernel failure. The engine's automatic split put the small, faster card first and the 22 GiB card
  last (the head and the draft layer), and every card loaded only its own layers' dense weights.
- **What is compared.** The same machine, the same settings and the same MTP draft layer were used for
  `UD-Q5_K_XL` and `UD-Q8_K_XL`; see the sibling report
  `2026-12-05-community-2x-4070ti-2080ti-qwen4-35b-a3b-ud-q8-k-xl/`.
  Q5_K_XL fits almost all of its expert pairs in the two cards (10,131 of 10,240 profiled pairs), while
  Q8_K_XL does not and reads the rest from RAM, which costs it most of its prompt throughput on the
  slower PCIe 3.0 x4 link.
- **`--pipeline-windows 2` was measured and is not in this report's numbers.** On this pair it lowered decode by
  about 14 % (chat 127.4 -> 108.9 tok/s, agent 128.5 -> 110.5 tok/s) and prompt throughput by 0.6 to 1.5 %. The
  engine said why at the start: on a two-stage split the draft layer has to sit on the first card and needs
  `--mtp-draft-vocab` (`draft_vocab.bin`), which this install does not carry.
- **Not tested:** answer correctness or KL (this is the speed suite only), pictures (installed with `--vision no`),
  several requests at once, contexts above 32,768 prompt tokens, and any needle/recall check.

- **Draft-head subset, measured after the table above.** The engine also takes a token subset for the draft head
  (`<mtp>/draft_vocab.bin`, int32 ids; `tools/draft_vocab.py`). With the shipped `terminal/data/draft_vocab.bin`
  (106,299 of the model's 248,320 tokens: all Han, kana and hangul, plus the English and code rows it was built
  from) the head drops to 220.6 MiB and decode measured **132.8** tok/s on short chat and **139.6** tok/s on the
  agent session, against 127.4 and 128.5 in the table; prompt throughput is unchanged (2 264 / 2 832 tok/s at
  4K / 16K). Draft acceptance stayed in the same range (54 of 80 and 54 of 88 in two Chinese replies). The table
  above is the run without the subset, so it matches what a plain install produces.
