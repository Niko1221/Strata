# [Benchmark] Inkling-2-Mini SQ-10 on MSI / CUDA — first short API inference

> Community field report from the user's MSI experiment on 2026-11-22. This is a single short inference, not a standard benchmark run.

## Summary

Inkling-2-Mini SQ-10 loaded successfully through the Strata Inkling engine and served a request through the OpenAI-compatible API with CUDA enabled. The request completed at the API level, but the visible answer was only `La GPU`: generation stopped at the configured 96-token cap (`finish_reason=length`). This confirms the model/engine/API path started and generated tokens; it does **not** establish conversational quality or a complete answer.

## Hardware and software

- Host: MSI laptop running Linux (the contemporaneous run record does not preserve the exact GPU model; the user's MSI was later inventoried as an RTX 3050 Laptop with 4 GiB VRAM).
- Backend: NVIDIA CUDA 13.
- Strata terminal: 0.1.65.
- Inkling engine: `strata-inkling` 0.1.65.
- Model: `Inkling-2-Mini-SQ-10.strata`, family `inkling2_loop`.
- Context configured: 8,192 tokens.
- Expert memory settings: `vram-experts-gb=1.13`, `ram-experts-gb=7.47`.
- Drafting: DSpark enabled (`--draft dspark`).

## Observed result

| Measurement | Observed |
|---|---:|
| Prompt tokens | 26 |
| Generated tokens | 96 (cap reached) |
| Prompt throughput | 15.8 tok/s |
| Decode throughput | 8.3 tok/s |
| API finish reason | `length` |
| Visible answer | `La GPU` |

The engine log reported a successful model load, a 1.87 GB trunk, and the experts placed in host memory (0 in VRAM / 3,072 in the host tier). The request reached generation; the available record does not include a complete response or a controlled comparison with DSpark disabled.

## Interpretation

- **Passed:** model load; CUDA engine startup; OpenAI-compatible API request; token generation.
- **Incomplete:** the answer was cut by the 96-token output limit and did not provide a useful complete response.
- **Not established:** answer quality, stable multi-turn behavior, performance across repeated runs, DSpark speedup, or long-context performance.
- **Not run:** the proposed `--draft off` comparison. Do not interpret the single run as a DSpark benchmark.

The result is useful as a low-memory hardware bring-up observation, not as a performance claim against other GPUs. The exact prompt text and raw request payload were not retained in the available experiment record.

## Reproduction notes

Use the SQ-10 `.strata` pack with the matching `strata-inkling` 0.1.65 engine, CUDA backend, 8,192-token context, and the expert memory settings above. The original exact launch command and API payload are unavailable, so this is not a byte-for-byte reproduction recipe.

## Classification

- Report type: community quick measurement / bring-up.
- Repetitions: one.
- Standard protocol: not run.
- Quality validation: incomplete.
- No model weights, pack, or executable are included.
