# CPU vision smoke — 2026-12-21

Captured at `2026-12-21T02:02:18Z` by **gdelaunay**.

## Setup

- **Model:** Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 32,768-token context, `int8` KV.
- **Strata:** Terminal 0.2.35, commit `727df1e9a0167e2ef84816f7f5ddc4d66e0dac92`; Qwen4 `q4_lite` engine 0.1.85, `windows-x86_64-hip-rdna2`.
- **Hardware:** AMD Radeon RX 6600 8 GB (gfx1032), Intel Core i7-10700K, 32 GB RAM, Windows 11.
- **Driver:** AMD `32.0.21045.35002`, read during this capture.
- **Launch:** [launch-command.txt](launch-command.txt), standard profile with `--vision cpu` and `STRATA_RDNA2_PERF=0`.
- **Expert memory:** file-backed mmap fallback for this launch, recorded in [engine.log](engine.log).

## Request

Prompt:

> Return only JSON `{"color":"red"}` if the image contains a red circle on a white background; otherwise name its color.

- **Image:** [smoke-circle.png](smoke-circle.png), generated 256×256 red circle on a white background; SHA-256 `2e7a93538cc635b6491d00acf9ed52634de65fc7591b55a963c5f19a06c46d8a`.
- **Sampling:** temperature 0, top_p 0.8, top_k 20, seed 1234, `reasoning_effort: none`, 256-token cap, streaming with usage.
- **Full payload:** [vision-request.json](vision-request.json), including the base64 image.

## Result

| Check | Captured result |
|---|---|
| Strict JSON | **Passed:** `{"color":"red"}` exactly |
| `finish_reason` | `stop` |
| Tokens | 114 prompt / 6 completion; 0 cached; 0 reasoning |
| Engine timings | 49.5 prompt tok/s / 36.7 decode tok/s |
| Client timing | TTFT 2.791 s / total 2.924 s |

This is one correctness smoke request, **not a throughput benchmark**.

## Evidence

- [vision-request.json](vision-request.json) — exact request sent.
- [vision-response.sse](vision-response.sse) — raw streaming response.
- [vision-receipt.json](vision-receipt.json) — verdict, usage, timings and artifact hashes.
- [vision-answer.txt](vision-answer.txt) — reconstructed response text.
- [metrics.json](metrics.json) — engine metrics and hardware. It also contains the launcher’s 23-token warm-up request; the captured vision request is the 114-token record, isolated by the SSE and receipt.
- [engine.log](engine.log) — full sanitized startup/request block; the 114-token timing line is at line 113.
- [capture_vision.py](capture_vision.py) — reproducible capture script.

**Limit:** one image, one run, CPU reader only. No GPU-reader, sustained-throughput, or general answer-quality claim.
