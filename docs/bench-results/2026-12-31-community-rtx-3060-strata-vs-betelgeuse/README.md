# Community benchmark: RTX 3060 12 GB — Strata 0.1.99 vs Betelgeuse 0.10.1 on Qwen4-35B-A3B

Measured on 2026-12-31 on one Linux desktop (MSI, RTX 3060 12 GB + 15.1 GiB usable RAM).
This is a quick, non-standard comparison prompted by a user question ("which engine should I run on this
machine?"), **not** a `strata bench run` result. Both engines ran the same three synthetic prompt sizes
through their OpenAI-compatible `/v1/chat/completions` endpoint. Single runs, one machine, synthetic
filler text (unique nonce per request, no prompt cache reuse), `temperature=0`,
`reasoning_effort="none"`. The numbers below are the servers' own `timings` fields
(`prompt_per_second`, `predicted_per_second`) plus wall time.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060, 12,288 MiB VRAM, driver 580.196.07, compute capability 8.6.
- CPU: Intel Core i7-7700 (4C/8T, 3.60 GHz base). RAM: 15.1 GiB total, no extra RAM.
- Storage: ADATA SU630 SATA SSD on `/` for both models and engines. During an early trial the Betelgeuse
  model was on `/mnt/disk2` (ST1000DM010 HDD, rotational=1) where warm short decode was ~5 tok/s; it was
  moved to the SSD before the measurements reported here. Also tested in that early trial: 32 GB model read
  from the HDD made prefill much slower. Keep the model on an SSD.
- OS: Ubuntu Linux x86_64, kernel 7.0.0-48-generic.
- Strata: `strata launch` from the installed terminal; `strata-q4-lite` engine **0.1.99** (auto-updated
  from 0.1.94 when the launch ran), config from the existing launcher shortcut. Command:
  `strata launch --family qwen4-35b-a3b --model gsq-rco-iq3_xxs --context 128k --vision off --tune skip --access lan --port 8086 --mtp on --yes --no-tui`
  - Model: Qwen4-35B-A3B **GSQ-RCO IQ3_XXS** (`trunk40-GSQ-RCO-IQ3_XXS.gguf`, 15 GB, plus the
    `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` PLE shard, 21.76 GB) — the existing 3060 shortcut
    configuration.
  - Context: 131,072 tokens. `--mtp on`, `--tune skip`, `--expert-cache auto`, `--prefill 4096`,
    `--vram-reserve-mib 512`, `--kv int8` (from the saved launch config).
  - Loading: "Loading the model… 120 s", "The model is loaded and answering." at ~150 s total
    (includes the 0.1.94 → 0.1.99 engine update; not a clean cold-load measurement).
- Betelgeuse: **v0.10.1** Linux x86-64 CUDA 13 SM86 prebuilt, installed to `/mnt/disk2/moved/betelgeuse`.
  Command: `betelgeuse serve qwen4-35b-a3b --host 0.0.0.0 --port 8088 --context 16384`
  - Model: Qwen4-35B-A3B **UD-IQ4_XS** from `unsloth/Qwen4-35B-A3B-GGUF`
    (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` 20.5 GiB + `…00002-of-00002.gguf` 11.5 GiB) plus
    `Betelgeuse-AI/sagittarius-a/Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (212 MiB).
  - `betelgeuse serve` auto profile: expert cache 2560 MiB, threads 3, `-b 512 -ub 512`,
    `--prefill-min-tokens 4096 --prefill-ubatch 2048 --n-cpu-moe 25`, lazy mode on.
  - Context 16,384 tokens. Ready after ~48–60 s with warm page cache (a first cold load was ~105–135 s).
- Workload client: `bench_client.py` in this folder. Prompt sizes produced by the client:
  - `short`: 52 prompt tokens, generation cap 32 / 64 tokens.
  - `medium`: ~3,355 prompt tokens (repeated filler + nonce), generation cap 64 tokens.
  - `long`: ~13,720 prompt tokens (100 lines of filler + nonce, asked for the hidden code), cap 32 tokens.

## Results (Strata)

| Request | Cache state | Prompt tokens | Prompt ms | Prefill tok/s | Generated tokens | Generate ms | Decode tok/s | Draft accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short, cap 32 | cold | 52 | 474.0 | 109.7 | 7 | 103.7 | 67.5 | 3/6 |
| short, cap 64 | warm | 52 | 390.9 | 133.0 | 6 | 78.7 | 76.2 | 2/5 |
| medium, cap 64 | warm | 3,355 | 3,261.6 | 1,028.6 | 59 | 838.8 | 70.3 | 18/46 |
| long, cap 32 | warm | 13,720 | 22,895.8 | 599.2 | 13 | 115.8 | 112.3 | 9/15 |

The long request returned the exact hidden code (`GIZLI-KOD-…`).

## Results (Betelgeuse 0.10.1, `betelgeuse serve` auto profile)

| Request | Cache state | Prompt tokens | Prompt ms | Prefill tok/s | Generated tokens | Generate ms | Decode tok/s | Draft accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short, cap 32 | first request | 52 | 1,766.1 | 29.4 | 7 | 2,263.9 | 2.7 | 3/11 |
| short, cap 64 | warm, second request | 52 | 455.5 | 114.2 | 7 | 126.5 | 47.4 | 3/9 |
| medium, cap 64 | warm | 3,356 | 4,581.5 | 732.5 | 52 | 1,632.6 | 31.2 | 25/57 |
| long, cap 32 | fresh server, only request | 13,720 | — | **failed** | — | — | — | — |

Betelgeuse failed on the 13.7K-token prompt in every configuration tried:

- Context 16,384, fresh server, only request: connection closed after 15.5 s. Engine log:
  `get_logits_ith: invalid logits id 1429, reason: out of range [0, 512)` and
  `GGML_ASSERT(logits != nullptr) failed` (Betelgeuse common/sampling.cpp:189).
- Context 16,384 after the short + medium requests in the same server: the log first shows
  `init_batch: failed to prepare attention ubatches`, `failed to find a memory slot for batch of size 1434`
  and `failed to find free space in the KV cache` at prompt progress 12,288/13,720; then the same
  `get_logits_ith: invalid logits id 1429` assertion.
- Context 33,792: CUDA OOM on the first request
  (`ggml_backend_cuda_buffer_type_alloc_buffer: allocating 80.00 MiB on device 0: cudaMalloc failed: out of memory`,
  followed by `cublasGemmEx` failure).

## Notes and limits

- The two engines did **not** run the same quantization: Strata used GSQ-RCO IQ3_XXS (the existing
  3060 shortcut), Betelgeuse used its recommended UD-IQ4_XS (higher quality, larger file) plus its
  Sagittarius-A draft. A same-quant comparison was not run.
- The Strata run is the exact configuration the existing desktop shortcut uses; Betelgeuse was not
  run with its validated long-context BasinKV profile (`docs/betelgeuse-512k.md`) or its
  legacy 4096 MiB expert-cache profile. Its README claims 2,325 tok/s prefill @16K and 69–195 tok/s
  decode on the reference RTX 3060 + i5-12400 + 16 GB machine with those tuned profiles; this report
  only measures the default `betelgeuse serve` auto profile on this i7-7700 + 15.1 GiB machine.
- Single run per request, synthetic prompts rather than real documents, a warm page cache from earlier
  requests (except where stated), and no interleaved ABBA repeats. No quality benchmark was run; both
  models are Qwen4-35B-A3B variants with different quantization and the long-prompt result was checked
  only by the exact hidden-code answer.
- The Strata 150 s "ready" time includes the engine 0.1.94 → 0.1.99 update and file verification, and is
  not directly comparable to Betelgeuse's 48–60 s warm-cache loads.
