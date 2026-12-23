# 2026-12-23: NVIDIA RTX 5060 Ti 16 GB (sm_120) — DeepSeek-V4.1-Flash-1214 **GSQ-RCO IQ1_S** on the dsv41 engine

**Hardware:** Ryzen 7 7700X, 32 GB DDR5, NVIDIA RTX 5060 Ti 16 GB (Blackwell, CUDA 13), internal NVMe
(PCIe 4). Windows 11. Driven over the LAN through llama-swap's peer proxy.

**Software:** Strata 0.2.40, Control **0.1.92**, DeepSeek engine **dsv41 0.1.91**, served through the
control's `serve/server.py` bridge.

**Model:** `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S`, the official **5-shard split GGUF** (223.5 GB),
plus the companions `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`, `dspark-…-MXFP4.gguf` and
`mmproj-…-Q8_0.gguf`. Context 131,072, **fp4 KV fully resident**.

## How the engine laid it out

- **945 of 15,360 experts in VRAM** (8.05 GB) on the tight-VRAM profile `BW_SMALL_16G_C1`
- **14,415 experts (92.1 GB) on the CPU lane**, 8 threads, read in place from the model files
- **RAM store 13.0 GB** (1,265 slots of 10.3 MB), 8 reader threads
- **Vision tower on CPU** (0 VRAM, 9,189 patches, 0.7 s), Engram 2 layers / 48 lookups
- **DSpark deliberately not loaded** by the engine: the routed experts (98 GB) far exceed the 15 GB the
  card holds, and its verify rounds read 3.3× a token's bytes for no gain

## Context-length ladder

2 repetitions per length, cache-proof prompts, temperature 0, `max_tokens` 400.
**14/14 HTTP 200** — including the 96K and 120K cells, which the Basalt pack on this box rejected outright
because it ran at 64K.

| Target tokens | Actual prompt tokens (median) | Prompt tok/s median [min–max] | Decode tok/s median [min–max] | TTFT s median |
|---:|---:|---|---|---:|
| 3,264 | 3,041 | 163.2 [123.3–203.2] | 6.6 [6.4–6.7] | 19.8 |
| 12,768 | 11,738 | 401.7 [398.7–404.7] | 12.1 [7.9–16.2] | 29.2 |
| 25,440 | 23,201 | 507.6 [503.6–511.7] | 8.2 [7.8–8.6] | 45.7 |
| 32,066 | 29,257 | 509.0 [502.0–516.0] | 8.2 [7.3–9.1] | 57.5 |
| 64,010 | 58,862 | 547.8 [546.9–548.6] | **17.0 [16.4–17.6]** | 107.5 |
| 96,019 | 88,687 | 557.4 [556.2–558.6] | 7.8 [7.4–8.2] | 159.1 |
| 119,978 | 111,063 | 551.5 [550.5–552.4] | 6.5 [6.3–6.7] | 201.4 |

**Averages: 462.6 tok/s prefill, 9.49 tok/s decode.** Below 60K: 425.9 prefill / 10.42 decode.

## Notes

- **Prefill is flat and fast above 25K** — 507–557 tok/s from 23K to 111K — because the chunked pass
  amortises the expert reads. The first request after load is cold: 36 tokens took 9.3 s (3.9 tok/s).
- **Decode is storage-bound and length-dependent.** It peaks at **17 tok/s around 59K**, then falls to
  7.8 at 89K and 6.5 at 111K. Both reps agree at each length, so the fall is a capacity wall: the 13 GB
  RAM store covers a ~59K working set but not an ~89K one. 32 GB of system RAM is the limit.
- **Versus the Basalt IQ1_M pack this box ran before** (156 → 466 tok/s prefill, 5.3–9.9 decode, 64K
  context): **+27.5% prefill, +24.5% decode**, and 128K instead of 64K. Same card, same RAM — the engine
  and the smaller pack together bought roughly a quarter more speed at every length.
- **Launch caveat, reproducible:** `strata launch --family deepseek41 --model gsq-rco-iq1_s` fails with
  `unknown option --prompt-cache-spread` — Control 0.1.92's CLI runner injects that flag, and the dsv41
  engine 0.1.91 does not accept it. Starting the same preset through `serve/server.py` works, because
  server.py strips the flag when the engine binary lacks it. Control 0.1.91 cannot be used as a fallback:
  it does not recognise the IQ1_S shards at all ("not a model size Strata knows").

Per-request JSON: `results.json`. Harness: `bench_context_sweep.py` (same folder).
