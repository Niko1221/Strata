# Supplementary — long-context ~205k measurements

> **Supplementary — measured with a custom script (`bench200k_strata_v3.py`, included), not part of the
> standard-v1 suite.** These numbers come from a one-off script, not from `strata bench run`, and they are
> **not** comparable to the standard protocol results in [README.md](README.md). They exist to show how the
> same machine, model and build behave at a much longer context than the standard suite's 16K case.

## Context

Measured on the same rig and build as the standard run in [README.md](README.md):

- GPU: NVIDIA GeForce RTX 4060 Ti 16 GB; CPU: AMD Ryzen 7 7700X; RAM: 62.0 GiB
- Model: `qwen4-35b-a3b-ud-q4_k_xl`, quant `UD-Q4_K_XL` (`trunk40.gguf`)
- Strata 0.2.42 / engine 0.1.94, release build
- Sampling: temperature 1.0, top_p 0.95, top_k 20; thinking on (script defaults)
- Context limit 262,144 tokens; single slot; requests sent one at a time over loopback

## Method

Custom script [`bench200k_strata_v3.py`](bench200k_strata_v3.py) (included unmodified). It builds a filler corpus
from a small word list and sends three single streaming requests through the OpenAI-compatible endpoint:

- **A — speed:** a ~205k-token "read and answer OK" prompt, no cache hit (fresh prompt).
- **B — needle recall:** a clue to recover a secret code, with the needle (`ZULU-7741`) inserted at **50 %** of the
  haystack depth.
- **C — sustained decode at depth:** a ~205k-token prompt asking for a long document, capped at 700 output tokens.

Prompt and decode speeds are the engine's own `timings`; TTFT is the client's wall clock. The "cold" and "warm"
TTFT figures below come from the same prompt at different cache states across the session (see cache note).

## Results

| Case | Prompt tokens | Reused (cached) tokens | Prefill tok/s | Decode tok/s | TTFT s | Output tokens | Finish |
| --- | ---: | ---: | --- | --- | --- | ---: | --- |
| A — speed (~205k, fresh) | 204,833–204,865 | 0 | 2349–2583 | not measured | 79.3 (cold) | capped 512 | length |
| A' — same prompt, cached prefix | 204,833–204,865 | ~131,000 | 2349–2583 | not measured | 31.7 (warm) | capped 512 | length |
| B — needle @ 50 % depth | ~205,000 | 0 | not measured | not measured | not measured | — | stop |
| C — sustained decode at depth | ~205,000 | 0 | not measured | 65.4–75.0 | not measured | 700 (sustained) | stop |

Ranges are the observed min–max across this supplementary session; only one sustained-decode run (700 tokens) was
captured, so case C is a single measurement presented as a range over its own window, not a median of repetitions.

### Needle recall

**PASS.** The secret code `ZULU-7741`, placed at **50 %** of a ~205k-token haystack, was recovered correctly.

### MTP (multi-token prediction) acceptance

On the sustained-decode request at depth: **340 of 547 draft tokens accepted = 62.2 %**. MTP was functional.

### Memory

- Peak host RAM: **48.7 GB / 63.5 GB** (no swapping observed in the run).
- Peak VRAM: **15.5 GB** on the 16 GB card.
- **No OOM** at any point.

### Conversation cache

Verified: a follow-up on the same conversation reused **~128k tokens of KV**, dropping TTFT from **79 s (cold)
to 32 s (warm)**.

## Baseline: llama.cpp on the same machine (context only)

Measured with a stock llama.cpp build on the same machine, provided **only as context** and **not part of this
protocol or its scoring**. It is a different engine, binary and configuration, so treat the numbers as approximate.

| Metric | Strata (this supplementary run) | llama.cpp (baseline, same machine) |
| --- | --- | --- |
| Short-context decode | ~89.8 tok/s (standard suite) / 65.4–75.0 at depth | 60–66 tok/s |
| Decode at ~200k | 65.4–75.0 tok/s | 20–22 tok/s |
| Prefill at ~200k | 2349–2583 tok/s | 741–1160 tok/s |
| MTP | functional (62.2 % acceptance) | not functional |

The llama.cpp build was run the same day on the same GPU/host, but its exact commit, flags and quant are not
recorded here, so this row is indicative rather than a controlled A/B.

## Limitations

- **Not the standard protocol.** No frozen corpus, no `results.json`/`outputs.jsonl`, no twelve sanity checks, no
  warm-up, no repeated medians. Do not rank these against standard-v1 results.
- Single session, single run per case; case C is one 700-token window.
- The script's prompt corpus is synthetic filler, so prefill speed reflects prompt length, not text difficulty.
- Cache state differs between the cold and warm TTFT rows; other programs on the machine were not captured.
- The llama.cpp comparison is a same-day, same-machine observation with unrecorded build details.
- No model/quantization revision is pinned (same `null` limitations as the standard run).

## Script

Included next to this file as [`bench200k_strata_v3.py`](bench200k_strata_v3.py). Endpoint defaults to
`http://127.0.0.1:8082/v1/chat/completions`; adjust `URL` for your server.
