# 2026-12-22: NVIDIA RTX 5060 Ti 16 GB (sm_120) — NemoChonk Nano 95B-A7B, Strata **ncx** bridge, Compact v3.1 pack

**Hardware:** Ryzen 7 7700X, ~32 GB DDR5, NVIDIA RTX 5060 Ti 16 GB (Blackwell, CUDA), internal NVMe
(PCIe 4). Windows 11. Measured over the LAN through llama-swap's peer proxy.

**Software:** Strata `ncx` engine via its terminal serve bridge (`serve/server.py --engine strata`),
Control 0.1.90 line. Model: Mistral 5 **NemoChonk Nano 95B-A7B**, `.strata` **v3.1 Compact** pack,
131,072-token context, bf16 elastic KV, no vision, **drafting off** — ncx gates speculative decode at 40%
experts-in-VRAM and this card reaches 20%. Experts tier VRAM → RAM → NVMe.

## Context-length ladder

2 repetitions per length, cache-proof prompts, temperature 0, `max_tokens` 400.
**14/14 HTTP 200, no faults.**

| Target tokens | Actual prompt tokens (median) | Prompt tok/s median [min–max] | Decode tok/s median [min–max] | TTFT s median |
|---:|---:|---|---|---:|
| 3,264 | 3,040 | 1,598.2 [1,410.3–1,786.1] | 30.5 [28.3–32.8] | 1.9 |
| 12,768 | 11,746 | 1,837.4 [1,833.1–1,841.8] | 36.1 [35.0–37.3] | 6.4 |
| 25,440 | 23,235 | 1,774.8 [1,744.1–1,805.6] | 38.1 [38.0–38.2] | 13.1 |
| 32,066 | 29,345 | 1,710.8 [1,709.6–1,712.0] | 40.5 [40.2–40.9] | 17.2 |
| 64,010 | 58,848 | 1,787.5 [1,781.8–1,793.2] | 40.1 [39.7–40.5] | 32.9 |
| 96,019 | 88,822 | 1,787.1 [1,766.8–1,807.4] | 39.9 [39.2–40.5] | 49.7 |
| 119,978 | 111,010 | 1,735.8 [1,717.5–1,754.2] | 39.8 [38.7–40.9] | 64.0 |

## Notes

- Prefill is **flat at ~1,700–1,840 tok/s** from 12K to 111K — the tiered expert layout plus NVMe keep the
  read path steady instead of degrading with context.
- Decode holds **30–40.5 tok/s** and is highest at 30–60K; it is limited by the 95B-A7 expert traffic on a
  16 GB card, not by the context length.
- TTFT is the cost: 32.9 s at 59K and 64.0 s at 111K, so long-context work here is practical but not
  snappy; a 131K context is configured and this ladder reached 111K without failure.
- Drafting stays off by design — enabling it would need ~40% of the experts resident, which this card
  cannot reach (20%). No speculative-decode numbers are claimed.
- The 32 GB of RAM matters: an earlier attempt to keep qfn and this model resident at the same time
  thrashed memory, so llama-swap's swap (stopping the other engine first) is the only safe path.
- **These are stock settings.** `STRATA_ATTN_LANECELL` is an AMD attention-layout switch ("one-cell-per-thread
  attention scores") and is not a default; on the AMD card it is worth ~2× prefill when set to `0`, but it
  does not apply to this CUDA path, so nothing was tuned here.

Per-request JSON: `results.json`. Harness: `bench_context_sweep.py` (same folder).
