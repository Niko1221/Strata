# Community benchmark on Radeon RX 9070 XT (gfx1201) — Qwen4-35B-A3B UD-IQ3_XXS at `--vram-reserve-mib 1280`

Measured on 2026-12-06 by **jaggard-a** (UTC 11:20:07 → 11:29:34), on a single Windows/ROCm desktop.
This is a context-length sweep of one model and one configuration. The main limitations: one machine, one
engine session, synthetic filler prompts rather than real documents, and the reserve value used here is a
workaround for a crash reported separately (see Limitations).

## Hardware and software

- GPU: AMD Radeon RX 9070 XT, 16 GB, gfx1201. CPU: Ryzen 7 9700X (8C/16T), **65 W ECO mode in UEFI**
  (~88 W PPT ceiling) — the host was observed pinning that ceiling during prefill, so the host path is
  power-capped by design. RAM: 31.6 GB.
- Storage: **C: VisionTek GoDrive 240 GB SATA3 SSD** — the models, the pack, the PLE GGUF and the MTP
  sidecar are all read from this drive. The engine's own PCIe probe measured 54.9 GB/s host→device.
- OS: Windows 11 25H2, build 26200.9974. GPU driver 32.0.32029.2010 (2026-11-17).
- ROCm 10.2.0 and hipBLASLt 100500 as bundled with the engine build.
- Strata: engine `strata-q4-lite` **0.1.74** (`0.1.74-windows-x86_64-hip-rx9070`, commit
  `766fd0920035`), Control 0.1.74. Served through the llama-swap v279 proxy on :8080.
- Background work during the run: the llama-swap proxy and its performance monitor only; no other GPU
  workload. No power limit was set (card at stock).

## Model and configuration

- Model: Qwen4-35B-A3B, Unsloth UD-IQ3_XXS trunk plus a BF16 MTP sidecar. Exact files in
  `C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\`:
  - `trunk40-UD-IQ3_XXS.gguf` — 16,728,177,792 bytes, 1,021 tensors, 320 splits
  - `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` — 11,520,258,240 bytes, passed as `--ple-gguf`;
    the engine extracts a 273 MiB IQ4_NL token embedding from it into mapped host memory
  - `expert-profile-40x256.bin` — 81,944 bytes
  - `mmproj-BF16.gguf` — 902,822,144 bytes
  - `mtp-rt\dense.bin` — 69,106,688 bytes; `mtp-rt\experts.bin` — 855,638,016 bytes
  - pack `packs\qwen4-35b-a3b-ud-iq3_xxs`: `dense.bin` 809,652,736 bytes, `index.txt` 901 tensors
    (252 native), `conversions.json` 382 converted (80 exact / 302 rounded, max |err| 0.0155)
  Note: this model was assembled partly by hand rather than by the stock install scripts (the MTP sidecar
  was built manually), so the file set may not match a standard install. In particular the PLE source is
  a `UD-Q4_K_XL` GGUF rather than an INT4 build; whether that affects speed is not established here.
- Vision: `mmproj-BF16.gguf` 902,822,144 B, run on the CPU (qwen3vl_merger, 27 layers, width 1152,
  8 threads).
- Configuration: `--max-context 131072`, KV int8, `--kv-resident 32768`, `--expert-cache auto`,
  `--prefill 4096`, vision on, MTP spec decoding, `--vram-reserve-mib 1280`.
- Environment: `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HIPBLASLT_TABLE=off`, `STRATA_PREFILL_WARM=0`,
  `STRATA_MMQ_KQ=1`, **`STRATA_ATTN_LANECELL=0`**. The other gfx12 default switches are left at the vendor
  default (on); `STRATA_ATTN_LANECELL=0` is the one that matters for speed on this card — see "Where the
  speed comes from" below.

Exact engine command line, as logged by the engine at start:

```text
C:\Users\jfh\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.74-windows-x86_64-hip-rx9070\strata.exe
  --serve
  --pack C:\Users\jfh\Documents\Strata\packs\qwen4-35b-a3b-ud-iq3_xxs
  --native C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\trunk40-UD-IQ3_XXS.gguf
  --native-dense-gguf C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\trunk40-UD-IQ3_XXS.gguf
  --ple-gguf C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 1280 --kv int8 --vision
  --max-context 131072 --kv-resident 32768
  --mtp C:\Users\jfh\Documents\Strata\models\qwen4-35b-a3b\mtp-rt --spec 3 --spec-min-p 0.5
```

The profile JSON lists `--spec 2`; the front end adds the MTP arguments when the `mtp-rt` sidecar is
present, which is the command line above.

## Method

Script: `bench_context_sweep.py` in this folder. It sends one request per repetition to
`http://127.0.0.1:8080/v1/chat/completions` and records the raw response.

- 7 target lengths (3,264 / 12,768 / 25,440 / 32,066 / 64,010 / 96,019 / 119,978 tokens) × 3
  repetitions = 21 requests, sequential, 1 s apart.
- **Cache-proofing:** every request begins with a unique 12-hex nonce, so no prefix or conversation
  cache can reuse another request's tokens. `cached_tokens` was 0 in all 21 runs.
- `temperature` 0, `max_tokens` 128. The model answered the instruction ("reply with the single word:
  done") in 14 tokens every time, including its reasoning tokens.
- Prompts are synthetic filler (randomized word sequences) sized at 4.8 characters/token; the table
  reports the **actual** prompt tokens the server counted, which is 4–7 % below the target.
- Timings are the engine's own `timings` object: `prompt_ms` is the prompt read (prefill) and
  `predicted_ms` the decode. **TTFT here is the server-reported prefill time**, not a client-side
  first-token timestamp; client wall time is also in `results.json`. No GPU clock, power or temperature
  telemetry was sampled during the run.
- `results.json` fields: `meta` (run and rig description), `summary` (per-length median/min/max with
  run counts and failures) and `records` (one object per request: `http`, `wall_s`, `prompt_tokens`,
  `completion_tokens`, `reused_tokens`, `prompt_ms`, `prompt_tps`, `predicted_ms`, `predicted_tps`,
  `draft_n`, `draft_accepted`, `finish_reason`, `nonce`, `ts`). All rates are tokens/second and all
  times are seconds or milliseconds as named.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median |
|---|---:|---:|---:|---:|---|---|---:|
| 3,264 target | 3,115 | 0 | 14 | 3 | 1,271.3 (1,010.9–1,644.0) | 118.7 (112.6–134.4) | 2.5 |
| 12,768 target | 12,212 | 0 | 14 | 3 | 2,200.9 (1,762.3–2,245.5) | 146.0 (136.1–150.5) | 5.5 |
| 25,440 target | 24,530 | 0 | 14 | 3 | 2,259.9 (2,178.0–2,283.2) | 142.9 (140.1–153.0) | 10.9 |
| 32,066 target | 30,786 | 0 | 14 | 3 | 2,268.0 (2,260.8–2,285.2) | 141.8 (39.9–143.6) | 13.6 |
| 64,010 target | 62,232 | 0 | 14 | 3 | 2,243.6 (2,173.0–2,250.1) | 146.0 (142.9–146.8) | 27.7 |
| 96,019 target | 93,864 | 0 | 14 | 3 | 2,332.1 (2,327.1–2,353.6) | 142.9 (142.3–143.6) | 40.1 |
| 119,978 target | 117,207 | 0 | 14 | 3 | 2,324.7 (2,298.4–2,333.7) | 136.9 (136.5–137.9) | 50.4 |

Failures: none — 21/21 requests returned HTTP 200 with no engine error, no `0xC0000005` and no
checkpoint-save failure.

Reading: prefill is flat at ~2,200–2,330 tok/s from 12K to 117K; the 3K point is lower because its first
repetition follows the model load (cold expert cache). Decode is 136–146 tok/s with one outlier — a single
30K repetition took 351 ms for 14 tokens (39.9 tok/s) against ~99 ms for the others, a stall rather than a
trend. TTFT grows linearly to ~50 s at 117K.

## Where the speed comes from

The same model and prompts measured ~1,050 tok/s prefill with all gfx12 defaults on, and ~2,200–2,330
here. A 2×2 plus bisect isolated the cause: **`STRATA_ATTN_LANECELL=0` is sufficient** for the fast figure,
with the other eleven gfx12 switches left on. Specifically:

- `STRATA_MMQ_KQ` on vs off: 1,017 vs 1,018 tok/s at 12K — inert. The engine scopes its MMQ default to
  K-quant expert packs, and this pack's experts are IQ3_XXS, so the variable is never read.
- `STRATA_PREFILL_CPU_SHARE=0` with defaults on: 1,017 / 1,072 / 1,052 — unchanged, so the CPU prefill
  share is not the cause.
- Prompt-half switches (`GDN_*`, `CVEC_FUSE`) all off: still ~1,050 — innocent.
- AMD-Q load-ordering (`SMALL_UNR`, `GR_Q32_G`, `GR_Q8_PFS`) off: still ~1,050 — innocent.
- `ATTN_LANECELL` alone off, everything else default: 1,965 / 2,264 / 2,206 — the full speed, and decode
  rises from ~112 to ~140 tok/s as well.

So on this card the gfx12 default switch `ATTN_LANECELL` costs roughly half the prefill rate and a fifth of
decode — the opposite of the R9700 measurement it was enabled from.

## Correctness and limitations

- Correctness: every run returned the expected single word `done` (`finish_reason: stop`), 14 completion
  tokens including reasoning. No accuracy test beyond that instruction-following check was run.
- Synthetic prompts only: the filler is random word sequences, not documents. A real workload with
  repeated structure may prefill faster or slower.
- One machine, one engine session, three repetitions per length; no inter-run thermal or clock
  normalisation was applied.
- **Decode figures follow a cache-proof prefill.** The engine logged 98.8–99.6 % expert-cache hit rates
  during these decodes, because each one immediately followed a prefill that had just loaded the experts
  that prompt routes to. A real multi-turn session moves across experts and evicts between turns, so its
  decode rate will be lower than this column — treat these as the pack's best case, not session throughput.
- **The host is power-capped.** The 9700X runs a 65 W ECO profile (~88 W PPT) and was observed pinning that
  ceiling during prefill, so these are joint host+GPU numbers; a host with more CPU headroom could go higher.
- **The reserve is a workaround.** At `--vram-reserve-mib 1536` this model fails the first prompt of
  ~30K tokens or more after a load on this card while the CPU prefill share is armed
  (`STRATA_PREFILL_CPU_SHARE` unset or `auto` — the gfx12 default) with `checkpoint save: conversation
  snapshot running-state copy: unspecified launch failure` (HIP 719) or `0xC0000005` / a process exit.
  With `STRATA_PREFILL_CPU_SHARE=0` the same reserve serves 30K and 117K prompts, and 1280 serves
  everything tested with the share on. That crash is reported separately as an `[Engine]` issue; this
  report measures the working configuration.
- **Where the ~2× came from:** `STRATA_ATTN_LANECELL=0` (see the section above), not `STRATA_MMQ_KQ`. An
  earlier sweep of the same model at reserve 512 measured ~1,105–1,117 tok/s prefill; the bisect showed the
  MMQ variable is never read on an IQ3_XXS pack.
- Storage: models and packs are read from a 240 GB SATA3 SSD, which bounds cold-start and expert
  streaming; it does not appear to bound steady-state prefill for this model.
- No GPU power/clock/temperature sampling during the run, so power-limit effects are unknown.
