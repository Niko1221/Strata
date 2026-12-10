# 2x RTX 5070 Ti 16 GB, Qwen4-35B-A3B UD-IQ4_XS, two replicas behind one port

Measured on 2026-12-08. One Strata engine per card (two replicas), one OpenAI port; requests go to the least busy
replica, a conversation back to its own. Strata 0.2.29, `q4_lite` engine 0.1.77, Windows 11.

## Results

**Standard benchmark** (`strata bench run`, standard-v1 + `--optional-concurrency`, track custom, 3 runs, a freshly
loaded engine before each run). Medians of the three runs' medians; tok/s.

| Measure | Run 1 | Run 2 | Run 3 | **Median** |
| --- | ---: | ---: | ---: | ---: |
| Decode, short prompt | 263.9 | 249.4 | 265.8 | **263.9** |
| Decode, 4K prompt | 244.9 | 269.0 | 246.6 | **246.6** |
| Decode, 16K prompt | 268.6 | 246.0 | 246.2 | **246.2** |
| Prompt, 4K | 5,618.7 | 6,096.4 | 6,106.0 | **6,096** |
| Prompt, 16K | 6,941.7 | 7,485.2 | 7,509.2 | **7,485** |
| TTFT 16K (s) | 2.39 | 2.22 | 2.22 | **2.22** |
| Concurrency: 4 requests at once, aggregate per round | 471.5 / 468.1 / 502.2 | 447.4 / 466.4 / 485.4 | 450.4 / 518.1 / 516.0 | **471.5** |
| Sanity (official) | 10/12 | 9/12 | 11/12 | |

- Concurrency aggregate = protocol definition: total output tokens of the round / wall time from first dispatch to
  last end. Server capacity is 2 (one slot per replica), so the four requests run as two waves of two (~4.2 s rounds,
  512-token cap each, 0 failed). Per-request decode inside the burst: median 277-280 tok/s.
- Sanity: every miss (I2 in all runs, I3 and R4 in some) is the right JSON value inside a Markdown ```` ```json ````
  fence, which the strict check rejects. By content all three runs are 12/12. Official scores are left as written.

**Seen in real agent work (not the standard suite).** The suite caps answers at 512 tokens, which is short for two
cards: the second wave's prompt read sits inside each ~4 s round. So we also measured two coding agents (Cline, thinking
on, effort xhigh) working at the same time, one per replica, from the server's own per-request log. First pair: a
test task on both agents, 25 min 7 s. Later pair: two real project runs (code and review parts) the same night,
16 min 41 s from the moment both were running. Both cards summed, tok/s:

| Measure | First pair | Later pair |
| --- | ---: | ---: |
| **Peak, 10 s window** | 583.5 | **618.2** |
| Peak, 30 s window | 583.5 | 583.6 |
| **Peak, 60 s window** | **553.5** | **558.3** |
| Best single request (>= 1,000 tokens) | 361.8 | 404.0 |
| **Sustained while both cards generate** | **532.1** (11.3 min, 45 % of the run) | **556.2** (5.4 min, 32 %) |
| All output / whole run (incl. prompt reads, tool calls) | 358.4 | 317.4 |

How: each request's output (from the log line `done: N tokens ... (R tok/s)`, R = the engine's decode rate) is spread
evenly over its decode time `[end - N/R, end]`, both replicas summed, window sliding in 0.1 s steps. Data and script:
[`real-agent-pair/`](real-agent-pair/) (`python peak.py requests.csv 1506.7`) and
[`real-agent-pair-2/`](real-agent-pair-2/) (`python peak.py requests.csv 1000.5`). "While both cards generate" = the
summed decode rate over the 0.1 s steps in which both replicas were generating; the rest is prompt reads, tool calls
and one agent waiting on the other. Another pair on other projects the same evening (its first 14 min) gave 551.8
(60 s peak) and 537.8 (both generating), from the same log. A live view with finer time steps showed up to ~636 tok/s;
the even-spread method above smooths short bursts, so the table is the conservative figure.

**Strata's quick tool** (`tools/strata_bench.py --clients 2 --long`, thinking off, temperature 0), one run:
chat decode 248.7, prompt 4K / 16K / 32K 6,309 / 7,489 / 7,538, agent session decode 280.4 (cache hit 71.3 %),
2 clients at once 330.2 (128 tokens each, ~1 s rounds). Folder [`community-strata-bench-long/`](community-strata-bench-long/).

## Hardware and software

- 2x NVIDIA GeForce RTX 5070 Ti 16 GB (sm_120), PCIe x8 / x8; the Windows desktop runs on the CPU's iGPU
- AMD Ryzen 9 9950X (16 cores), 64 GB DDR5 (61.7 GiB usable), Windows 11 (10.0.26300), driver 621.47
- Strata 0.2.29 (source checkout 3f72fa282), `q4_lite` engine 0.1.77 (`windows-x86_64-cuda-cuda13`)
- Model: `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (downloaded 4 Dec 2026, before that repo's 7 Dec shard-1 re-upload;
  exact revision not recorded), loaded as Strata's trunk view + pack, engram shard 2 of UD-Q4_K_XL
- MTP drafter: Qwen's updated MTP weights (Qwen rev e45bb952) built as Strata's MTP runtime, spec 4, latin draft-vocab
  subset (62,102 tokens)

## Configuration

[`replicas-config.json`](replicas-config.json) (paths replaced by placeholders). Per replica: `--expert-cache auto
--resident-experts --expert-profile <own 40x256> --prefill auto --kv int8 --max-context 262144 --vram-reserve-mib 200
--prompt-cache-tail --prompt-cache-every 4096 --adapt-async 1 --kv-resident 20480 --ple-io mmap`, pool cores split
between the replicas (`2-14:2` / `16-28:2`, second replica `--host-core last`), env `STRATA_EXCHANGE_ROTATE=1`
`STRATA_ROUTE_TAIL_SKIP=0`, effort xhigh, thinking on. 6,159 / 6,024 expert slots on the two cards.

See [NOTES.md](NOTES.md) for method details and limits.
