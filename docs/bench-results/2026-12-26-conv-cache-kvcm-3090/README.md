# Conversation cache on a tmpfs spill tier + KVCM ledger: 5.8x session-switch TTFT on one RTX 3090 (0.1.94, config-only)

RTX 3090 24 GB, 20-core x86_64, 61 GB RAM, Ubuntu 26.04, kernel 7.0.0-31.
Qwen4-35B-A3B GSQ-RCO-Q3_K_XXS (trunk40), int8 KV, 256K context, MTP spec 3. Engine 0.1.94.
**Zero engine code changes** — everything below is three existing serve flags plus an external cache ledger.

## The workload

The agent loop: long-context task sessions (5.7 万-token documents, ~40K tokens) interleaved on a single slot —
session A does turns, session B takes the GPU, session A comes back. Before this setup, every "A comes back"
was a full re-prefill.

## Setup

Three serve flags; the spill tier moves to a tmpfs mount (16 GB, budget 12288 MiB) and survives restarts
via the model-fingerprint folder:

```text
--conversation-spill-dir /kvram/strata-spill      # tmpfs mount
--conversation-spill-mib 12288
--conversation-spill-persist
```

On tmpfs the cost model's "SSD round trip" becomes a memcpy: background spill writes measured
**40717 tokens in 503 ms (~160 MB/s)**, and the stop-time flush wrote 2 parked conversations in **0.5 s**.

Alongside the engine runs a KVCM ledger (Tair KVCache Manager, single node, no Redis) that watches the spill
directories through an EventReport sidecar (~200 lines, stdlib Python, systemd): per-model quota (16 GiB),
watermarks, Prometheus metrics, spill inventory. Setup and tooling: [tair-kvcache#601](https://github.com/alibaba/tair-kvcache/issues/601),
guide/tooling PR [tair-kvcache#602](https://github.com/alibaba/tair-kvcache/pull/602). The engine is unaware of the ledger —
if KVCM is down, the cache behaves exactly as with flags alone.

## Result

| What | Number |
| --- | --- |
| Session-switch TTFT, doc A (57051 chars): cold → warm | 8.22 s → **1.41 s (5.8x)** |
| Session-switch TTFT, doc B (57854 chars): cold → warm | 8.31 s → **1.43 s (5.8x)** |
| Warm-path breakdown | 77760 tokens read back from the spill tier in **1.9 s**, VRAM write-back **128 ms** |
| Shutdown flush | 2 parked conversations spilled in **0.5 s** |
| Restart adoption | **5 conversations / 2169 MiB** adopted from the fingerprint folder |
| Regression check | decode 224 tok/s, 4K prefill 1.10 s, 16K prefill 3.73 s — at or above baseline |

TTFT = first streamed content chunk (SSE). Answers were verified correct in every run (specific-parameter
questions against the generated documents).

## Caveats

- Warm TTFT still includes the divergent tail (the new question, ~100 tokens) — that is the 1.41 s, and it is
  honest: the cache read itself is 1.9 s for the 77K-token prefix, the rest is decode start-up.
- **Cross-restart warm start works for the same conversation's turns, not for sibling prompts.** "Same document,
  different question" right after a restart takes the cold path: the spill tier's restore policy is narrower than
  the RAM park's (strict-prefix / cost-model gating), and the cost model estimates media round trips without
  knowing this mount is tmpfs. Fed upstream as feedback in [tair-kvcache#601](https://github.com/alibaba/tair-kvcache/issues/601).
- tmpfs pages can swap out under RAM pressure; size the budget with headroom (here 12288 MiB inside a 16 GB
  mount, ~19 GB free at steady state on a 61 GB box).

## Reproduce

1. Mount a tmpfs directory, add the three flags above, restart the server.
2. Optional ledger: Tair KVCache Manager main + the EventReport sidecar (see links above).
3. Measure TTFT with any streaming OpenAI client: same long document, question 1 (cold), switch away and back,
   question 2 (warm).
