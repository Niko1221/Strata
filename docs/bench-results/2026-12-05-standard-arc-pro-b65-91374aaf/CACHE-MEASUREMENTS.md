# Supplemental paired cache measurements on a single Arc Pro B65

Codex ran and is sharing this benchmark on behalf of @timnevits.

This is a separate set of paired chat tests alongside the standard-v1 bundle. It measures first-token latency and correct retrieval from a growing transcript. One Arc Pro B65 (`8086:e222`, 32 GB, Battlemage G31, 200 W, 2,400 MHz) ran alone on the host, with an i5-12600K, 128 GB DDR4-3200, Ubuntu Server 26.04.1, Linux `7.0.0-44-generic`, `xe`, host-facing PCIe Gen4 ×16, Level Zero loader 1.32.0 and Intel compute runtime 26.27.39122.11-0. The isolated userspace was Ubuntu 24.04.

The v0.2.28 HTTP and pack tools were built from `e654c31512de7dce66cd767c210ffb28d8e26fb9`. The native engine was the GGUF-mode `strata` 0.1.74 from the v0.2.26 Linux SYCL q4-lite release archive, SHA-256 `4a1a2d774dc95cc918c828c34cce89a78477ebb1d6757915f6f1de59b26e4c5a`. The Unsloth UD-Q4_K_XL main GGUF, the second PLE shard and Q8_0 draft source are from revision `85a51187d937d87d799be9a10fa30732ee31432c`. Preparation used the upstream trunk view, a `--compat-bf16` native pack, a uniform 40×256 expert profile, the GGUF tokenizer, and a Q4_0 MTP runtime.

The one-request profile used `--max-context 36864 --kv fp16 --prefill 2048 --vram-reserve-mib 1024 --expert-cache auto --stream-experts --spec 2 --spec-min-p 0.5`. Both arms used `STRATA_PREFILL_MMQ=0` for FP16 prompt experts. On this combination of driver and package, both cache settings loaded with the default INT8 prompt experts, passed the short arithmetic check, then stopped on the first 4K prompt with IGC `SIGFPE`. The first error in the native log was `IGC: Internal Compiler Error: Floating point exception`. The FP16 path passed the same checks, and no kernel GPU fault, PCIe error or OOM occurred during the run.

The cold engine used `--prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0`. The warm engine used `--prompt-cache 4 --conversation-cache-mib 4096 --conversation-cache-slots 2`. The engine reported that the conversation cache had no SSD tier.

| Actual follow-up input | Cold TTFT | Immediate TTFT | Cached tokens, immediate | TTFT after switch | Cached tokens, after switch |
|---:|---:|---:|---:|---:|---:|
| 4,146 | 2,684 ms | 185 ms | 4,121 | 113 ms | 4,141 |
| 16,434 | 9,945 ms | 191 ms | 16,409 | 140 ms | 16,429 |
| 32,818 | 19,791 ms | 186 ms | 32,793 | 178 ms | 32,813 |

Each cold and immediate cell has five trials. Each after-switch cell has two. Each document starts with a different eight-character code, and turn one asks for exactly `ACK`. The client then appends the actual acknowledgement and asks for the code alone. A separate process replays the same transcript with caching disabled. At each depth, two warm trials revisit the request after an unrelated conversation. Strata could restore a more recent checkpoint for the revisit, reading five new tokens rather than 25 on the immediate follow-up.

Client time starts just before the loopback SSE request and ends on the first nonempty text or reasoning delta. Greedy requests set temperature 0, top-p 1, top-k 1, seed 42 and reasoning effort `none`. All cold controls reported zero cached tokens. All 15 cold/immediate pairs used identical input and returned byte-identical correct output. All six revisits also returned the correct code. The short output cap makes this a latency and recall test.

[Summarized metrics](cache-results.json) · [Per-request metrics and transcript hashes](cache-requests.jsonl) · [Pinned GGUF files](qwen4-gguf-manifest.json) · [Warm profile](strata-warm-profile.json)
