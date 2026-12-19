# 2x RTX 5070 Ti 16 GB, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, two replicas behind one port

Measured on 2026-12-10. One Strata engine per card (two replicas), one OpenAI port; requests go to the least busy
replica, a conversation back to its own. Strata 0.2.29, `q4_lite` engine 0.1.77, Windows 11. Same box, settings and
protocol as #8871 (UD-IQ4_XS); the quant changed, plus a conversation-cache cap (see Configuration).

## Results

**Standard benchmark** (`strata bench run`, standard-v1 + `--optional-concurrency`, track custom, 3 runs, a freshly
loaded engine before each run). Medians of the three runs' medians; tok/s. Last column: #8871's medians (UD-IQ4_XS).

| Measure | Run 1 | Run 2 | Run 3 | **Median** | UD-IQ4_XS #8871 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, short prompt | 300.8 | 302.4 | 304.3 | **302.4** | 263.9 |
| Decode, 4K prompt | 306.4 | 314.0 | 309.3 | **309.3** | 246.6 |
| Decode, 16K prompt | 309.3 | 281.3 | 281.9 | **281.9** | 246.2 |
| Prompt, 4K | 6,479.6 | 6,415.2 | 6,406.1 | **6,415** | 6,096 |
| Prompt, 16K | 7,406.5 | 7,293.2 | 7,348.9 | **7,349** | 7,485 |
| TTFT 16K (s) | 2.23 | 2.28 | 2.27 | **2.27** | 2.22 |
| Concurrency: 4 requests at once, aggregate per round | 535.0 / 535.0 / 598.5 | 537.3 / 593.1 / 636.4 | 548.5 / 569.8 / 570.0 | **569.8** | 471.5 |
| Sanity (official) | 9/12 | 11/12 | 10/12 | | 10 / 9 / 11 |

- Concurrency aggregate = protocol definition: total output tokens of the round / wall time from first dispatch to
  last end. Server capacity is 2 (one slot per replica), so the four requests run as two waves of two.
- Sanity: every miss (I2 in all runs, I3 once, R4 twice) is an empty answer: the model ended after a short think
  (finish "stop", no content). No wrong answer. Official scores are left as written.
- Why faster than UD-IQ4_XS: the IQ3_XXS experts are smaller, so each card's expert cache holds 9,068 of 10,240
  experts (89 %) against 6,159 (60 %) at the same VRAM reserve, and fewer experts come from RAM per token.
- RAM: the experts' RAM copy is 4.27 GiB per engine (UD-IQ4_XS 8.95 GiB). Lowest free RAM during the three runs
  (both engines loaded, 61.7 GiB usable): 22.4-23.5 GB (#8871's runs: 14.3-14.8 GB). CPU averaged 21-22 %.

**Seen in real agent work (not the standard suite).** Two Cline coding jobs at once (thinking on, effort xhigh), one
per replica, on the same setup the same day: 10:08-13:37 local, 2,303 requests, 5.49M output tokens, from the
server's per-request log. Both cards summed, tok/s; #8871's pairs by the same script for comparison:

| Measure | IQ3_XXS (3.5 h) | UD-IQ4_XS #8871, first pair (25 min) | UD-IQ4_XS #8871, later pair (17 min) |
| --- | ---: | ---: | ---: |
| **Peak, 10 s window** | **713.7** | 583.5 | 618.2 |
| Peak, 30 s window | 689.5 | 583.5 | 583.6 |
| **Peak, 60 s window** | **674.9** | 553.5 | 558.3 |
| Best single request (>= 1,000 tokens) | 477.4 | 361.8 | 404.0 |
| **Sustained while both cards generate** | **608.8** (110.4 min, 53 %) | 532.1 (11.3 min, 45 %) | 556.2 (5.4 min, 32 %) |
| All output / whole run (incl. prompt reads, tool calls) | 437.7 | 358.4 | 317.4 |

How: #8871's method and script. Each request's output (log line `done: N tokens ... (R tok/s)`) is spread evenly over
its decode time `[end - N/R, end]`, both replicas summed, window sliding in 0.1 s steps. Data and script:
[`real-agent-work/`](real-agent-work/) (`python peak.py requests.csv 12539`). The 3.5 h window gives more chances for
a high peak than #8871's shorter pairs; "while both cards generate" does not depend on window length.

## Hardware and software

- 2x NVIDIA GeForce RTX 5070 Ti 16 GB (sm_120), PCIe x8 / x8; the Windows desktop runs on the CPU's iGPU
- AMD Ryzen 9 9950X (16 cores), 64 GB DDR5 (61.7 GiB usable), Windows 11 (10.0.26300), driver 621.47
- Strata 0.2.29, `q4_lite` engine 0.1.77 (`windows-x86_64-cuda-cuda13`)
- Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ3_XXS (downloaded 10 Dec 2026, revision not recorded), loaded
  with Strata's own tools as trunk view (`qwen4_split_gguf.py`) + pack (`iq_pack.py --compat-bf16`), engram shard 2
  of `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL, uniform 40x256 expert profile
- MTP drafter: Qwen's updated MTP weights (Qwen rev e45bb952) built as Strata's MTP runtime, spec 4, latin draft-vocab
  subset (62,102 tokens). The repo's own blk.40 drafter was tried: ~10 % slower here (2.06 vs 2.44 tokens per step).

## Configuration

[`replicas-iq3xxs-config.json`](replicas-iq3xxs-config.json) (paths replaced by placeholders). Per replica:
`--expert-cache auto --resident-experts --expert-profile <uniform 40x256> --prefill auto --kv int8 --max-context
262144 --vram-reserve-mib 200 --prompt-cache-tail --prompt-cache-every 4096 --adapt-async 1 --kv-resident 20480
--ple-io mmap --conversation-cache-mib 3072`, pool cores split between the replicas (`2-14:2` / `16-28:2`, second
replica `--host-core last`), env `STRATA_EXCHANGE_ROTATE=1` `STRATA_ROUTE_TAIL_SKIP=0`, effort xhigh, thinking on,
sampling = the model card's (the client sends none). 9,068 expert slots on each card.

`--conversation-cache-mib 3072` is the one setting added since #8871: without it serve sizes the parked-conversation
cache from the box's RAM for each replica as if it were alone (11,008 MiB each here), and in long agent work the two
filled ~17 GB of RAM. The real-agent-work window above ran with that default; the standard runs ran with the cap.

See [NOTES.md](NOTES.md) for method details and limits.
