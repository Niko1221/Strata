# Community benchmark on Radeon RX 9070 XT (gfx1201) — Qwen3.8-Flash-Next Gyro-S TQ1_0

Measured on 2026-12-06 by **jaggard-a** (UTC 09:31:37 → 09:53:27) on the same Windows/ROCm desktop as
the companion Qwen4 report in this tree. This is a context-length sweep of one model and one
configuration. Main limitation: one machine, one engine session, synthetic filler prompts, and the
model streams experts from a SATA3 SSD — which is visible in the numbers and is not a GPU limit.

## Hardware and software

- GPU: AMD Radeon RX 9070 XT, 16 GB, gfx1201. CPU: Ryzen 7 9700X (8C/16T), **65 W ECO mode in UEFI**
  (~88 W PPT ceiling). RAM: 31.6 GB.
- Storage: **C: VisionTek GoDrive 240 GB SATA3 SSD** — the model GGUF, pack and MTP sidecar are read from
  this drive. The engine's own PCIe probe on this rig measured 54.9 GB/s host→device.
- OS: Windows 11 25H2, build 26200.9974. GPU driver 32.0.32029.2010 (2026-11-17).
- ROCm 10.2.0, hipBLASLt 100500 as bundled.
- Strata: engine **0.1.73** (`components\engine\0.1.73-windows-x86_64-hip-rx9070`, commit
  `5fc48465d8f7`, BUILD.json `archs [gfx1200, gfx1201]`), launched through the Control install under
  `%LOCALAPPDATA%\Programs\Strata\control`, served via the llama-swap v279 proxy on :8080.
- Background work: llama-swap proxy and its performance monitor only; no other GPU workload; no power
  limit set.

## Model and configuration

- Model: Qwen3.8-Flash-Next Gyro-S, **TQ1_0**. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` —
  58,487,015,808 bytes.
- Pack `packs\gyro-gyro-s`: `dense.bin` 1,538,035,200 bytes, `experts.bin` 25,794,969,600 bytes,
  `index.txt` 93,669 bytes, `conversions.json` 151,849 bytes, `hadamard.txt` 8,938 bytes.
- Expert profile: `%LOCALAPPDATA%\Programs\Strata\control\data\expert-profile.bin` — 196,632 bytes.
- MTP: `mtp\rt\dense.bin` 116,099,072 bytes, `mtp\rt\experts.bin` 707,788,800 bytes,
  `mtp\rt\draft_vocab.bin` 425,196 bytes.
- Configuration: `--max-context 131072`, KV int8, `--kv-resident 32768`, `--expert-cache auto`,
  `--prefill auto`, `--resident-experts`, `--pool-workers 7`, MTP spec decoding
  (`--spec 4 --spec-min-p 0.5`), vision on, `--vram-reserve-mib 1536`.
- Environment: `STRATA_RESIDENT_PIN=0`.

Exact engine command line, as logged at start:

```text
C:\Users\jfh\AppData\Local\Strata\components\engine\0.1.73-windows-x86_64-hip-rx9070\strata.exe
  --serve
  --pack C:\Users\jfh\Documents\Strata\packs\gyro-gyro-s
  --native C:\Users\jfh\Documents\Strata\models\gyro-Gyro-S\Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf
  --ple-gguf C:\Users\jfh\Documents\Strata\models\gyro-Gyro-S\Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf
  --expert-profile C:\Users\jfh\AppData\Local\Programs\Strata\control\data\expert-profile.bin
  --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5
  --mtp C:\Users\jfh\Documents\Strata\mtp\rt
  --max-context 131072 --kv int8 --resident-experts --kv-resident 32768 --vision
  --pool-workers 7 --vram-reserve-mib 1536
```

## Method

Script: `bench_context_sweep.py` in this folder, identical to the one used for the Qwen4 report.

- 7 target lengths (3,264 / 12,768 / 25,440 / 32,066 / 64,010 / 96,019 / 119,978 tokens) × 3
  repetitions = 21 sequential requests, 1 s apart.
- **Cache-proofing:** a unique 12-hex nonce prefixes every request; `cached_tokens` was 0 in all 21 runs.
- `temperature` 0, `max_tokens` 128. The model answered the instruction in 28–48 tokens depending on
  the prompt (it produced longer reasoning on this model than on Qwen4).
- Prompts are synthetic filler at 4.8 characters/token; the table reports the **actual** prompt tokens
  the server counted (4–7 % below the target).
- Timings are the engine's own `timings` object; **TTFT here is the server-reported prefill time**, not a
  client-side first-token timestamp. Client wall time is in `results.json`.
- `results.json` fields are documented in the Qwen4 report's README (same schema: `meta`, `summary`,
  `records`; rates in tokens/second, times in seconds or milliseconds as named).

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median |
|---|---:|---:|---:|---:|---|---|---:|
| 3,264 target | 3,166 | 0 | 28 | 3 | 658.6 (201.5–681.9) | 79.9 (63.0–84.1) | 4.8 |
| 12,768 target | 12,203 | 0 | 48 | 3 | 830.2 (769.2–955.4) | 91.1 (64.0–129.5) | 14.7 |
| 25,440 target | 24,512 | 0 | 30 | 3 | 965.1 (875.3–979.9) | 111.4 (111.1–119.4) | 25.2 |
| 32,066 target | 30,664 | 0 | 30 | 3 | 947.4 (942.9–963.8) | 132.8 (120.8–132.8) | 32.3 |
| 64,010 target | 62,030 | 0 | 36 | 3 | 873.0 (865.1–904.7) | 100.8 (78.7–130.0) | 70.9 |
| 96,019 target | 93,653 | 0 | 36 | 3 | 989.8 (989.1–991.6) | 108.8 (100.2–127.1) | 94.6 |
| 119,978 target | 117,195 | 0 | 36 | 3 | 981.3 (980.7–981.9) | 107.8 (102.4–111.1) | 119.4 |

Failures: none — 21/21 requests returned HTTP 200, no `0xC0000005`, no checkpoint-save failure.

Reading: prefill sits at ~830–990 tok/s above 12K and does not improve with length; decode is 80–133
tok/s; TTFT reaches ~119 s at 117K. The first 3K repetition is markedly cold (201.5 tok/s against
681.9 and 674.8 on the two warm repetitions) — that is the expert set streaming from the SATA3 SSD on
first touch, and it is why the 3K row has the widest range.

Engine-side counters from the same session, for context: `resident RAM: 16.00 GiB of experts in RAM`,
`27,061 blob reads from the file` during a ~30K-token request, and `KV streaming: 80.82% of 92,436
block reads hit VRAM`. The pack is 25.8 GB of experts with 16 GiB held in RAM, so the remainder is read
from the SSD during inference.

## Correctness and limitations

- Correctness: every run answered the instruction (`finish_reason` stop or length at the 128-token cap);
  no accuracy test beyond instruction-following was run.
- **Different engine build from the companion Qwen4 report:** this model ran engine **0.1.73**, the
  Qwen4 model ran **0.1.74**. Cross-model comparisons here are therefore across builds; within-model
  numbers are consistent (three repetitions each).
- **Storage-bound by design:** the model streams experts from a 240 GB SATA3 SSD. Prefill on this pack
  reflects SSD and RAM-tier behaviour as much as GPU capability; on faster storage the same GPU would
  likely prefill faster. This is the main caveat for anyone comparing these numbers to a machine with
  the pack on NVMe.
- **Decode figures follow a cache-proof prefill.** The engine logged 93–97 % expert-cache hit rates during
  these decodes, because each one immediately followed a prefill that had just loaded the experts that prompt
  routes to. A real multi-turn session moves across experts and evicts between turns, so its decode rate will
  be lower than this column — treat these as the pack's best case, not session throughput.
- Synthetic prompts only; one machine, one session; no thermal or clock normalisation.
- No GPU power/clock/temperature sampling during the run.
- `--vram-reserve-mib 1536` here is the model's own profile value and is fine for this pack; the Qwen4
  model on the same card fails at 1536 on long prompts (reported separately as an `[Engine]` issue).
