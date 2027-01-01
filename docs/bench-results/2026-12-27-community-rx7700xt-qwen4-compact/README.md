# Deployment performance: AMD Radeon RX 7700 XT 12 GB (gfx1101, Windows 10) — Qwen4-35B-A3B Compact and Qwen3.8-Flash-Next IQ3_XXS

> Reported by @the-solo-king. Observational report: numbers come from live serving logs
> of everyday requests and from one engine tuning run on this machine, collected 2026-12-27.
> These are not standard `strata bench run` results. All figures are measured on this
> machine only; they are not benchmarks of other setups.

Snapshot of the model deployments configured on this machine, collected 2026-12-27.
Two deployments are configured: the primary one — **Qwen4-35B-A3B (Compact)** — is the
model loaded and serving day-to-day work here; the **Qwen3.8-Flash-Next (IQ3_XXS)**
deployment is kept as a secondary, larger-context preset.

## Hardware (shared by both deployments)

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 7 5800X — 8 cores / 16 threads |
| GPU | AMD Radeon RX 7700 XT (RDNA3) — 12 GB graphics memory |
| System memory | 64 GB |
| OS | Windows 10 |
| GPU backend | HIP (ROCm 10.2.0 runtime) |

The 12 GB of graphics memory cannot hold either model alone, so Strata runs a two-tier
layout: hot experts, KV cache and draft heads stay in graphics memory, while the bulk of
expert weights live in system RAM and stream over PCIe as needed.

---

## Deployment 1 (primary): Qwen4-35B-A3B — Compact

The concept model is **Qwen4-35B**; this deployment runs its **Compact** variant under the
`q4_lite` engine shape (`qwen4exp_q4_lite` architecture), the model currently serving
interactive and coding work on this machine.

### Configuration

| Item | Value |
|---|---|
| Model | Qwen4-35B-A3B, Compact variant (Qwen4-35B concept model) |
| Engine | strata-q4-lite, engine 0.1.94-windows-x86_64-hip |
| Context | 262,144 tokens (auto-fitted per request) |
| KV cache | int8, grows on demand (`--kv-grow`) |
| Speculative decoding | MTP draft model, window 2 |
| Expert cache | auto, profile-guided (`profile.bin`), PLE I/O direct |
| Prefill chunk | 4,096 tokens |
| Graphics memory reserve | 1,536 MiB for the UI |
| Vision | enabled (mmproj Qwen4-35B-A3B-Vision, CPU, 1024 max tokens) |
| Model files on disk | Compact.gguf 3.34 GB + PLE-Q8_0 20.27 GB + MTP 0.35 GB + Vision 0.83 GB |

### Measured performance (live serving logs, 2026-12-27)

| Metric | Result |
|---|---|
| Decode (generation) | **60–74 tok/s**, ~68 tok/s average over 15 recent requests |
| Cold prefill (no cache reuse) | **~1,136 tok/s** (39,286 tokens read in 34.6 s) |
| Prompt-cache reuse | Typical session reuses >95% of prompt tokens; new tokens read at 150–900+ tok/s depending on batch |
| MTP draft acceptance | **~79%** of draft tokens accepted (4,197 / 5,313 across recent requests) |
| Expert cache hit rate | **84–91%** of decode lookups served from the graphics-memory tier |
| KV streaming | **94–97%** of KV block reads hit graphics memory |
| Engine memory footprint | ~8.6 GB working set while serving |
| Cold start (engine ready) | **~56 s** on the last start (17:49:35 → 17:50:31 local); 53–75 s across the other six loads that day |

### Notes

- Throughput stays in the 60–74 tok/s band across short and long (~115K-token) prompts;
  long contexts do not degrade decode speed noticeably because most prompt KV is reused.
- The high MTP acceptance rate (~79%) is the main reason effective speed exceeds the
  raw per-pass rate.
- Expert-cache hit rate drops to the mid-80s% right after a large context switch, then
  recovers to ~90% as the working set re-warms.

---

## Deployment 2 (secondary): Qwen3.8-Flash-Next — IQ3_XXS, 128K

### Configuration

| Item | Value |
|---|---|
| Model | Qwen3.8-Flash-Next-GSQ-RCO, IQ3_XXS (2 shards, 70.63 GB on disk) |
| Engine | strata-engine 0.1.55-windows-x86_64-hip-rdna3 (tuned build) |
| Preset | "IQ3_XXS 128K — Work" (active preset slot) |
| Context | 131,072 tokens |
| KV cache | int8, 32K tokens resident in graphics memory |
| Speculative decoding | window 4, min-p 0.5, with MTP draft model |
| Resident budget | 39 GiB experts in RAM + 13 GiB headroom |
| Vision | enabled (mmproj BF16, CPU) |

### Measured performance (engine tuning run, quick mode, ~787 s)

| Metric | Result |
|---|---|
| Decode (generation) | **23.8 tok/s** |
| Prompt processing (4K prompt) | **259.0 tok/s** |
| Peak engine memory (RSS) | ~45.8 GiB |
| Measurement noise between identical runs | 0.0% (reproducible) |

Tuning outcome: no tried setting (PCIe fraction, speculative min-p, aux CPUs,
speculative window, expert-cache rebalancing) was more than 3% faster than the
default configuration; the defaults were confirmed as the fastest of all arms.
The 256K-context variant measured a faster prompt ingest (359.8 tok/s) but was not
adopted as the active deployment.

---

## Reproduction notes

- Qwen4 deployment identity: engine 0.1.94-windows-x86_64-hip, native instance
  `qwen4-35b-a3b-compact`, port 18501, backend HIP.
- Qwen3.8 preset records model shard SHA-256 (sampled head/tail/mid):
  `9967b318b10f28d3c64fa1af1534f9ea824f12f7615659cc2b2a8d8dc31ba0dc`; tuned engine
  build ID `99866a47a2b8+rocm-win10.2.0a20260930`.
- All measurements are single-machine results and may not transfer to other hardware.

## Limitations

- Observational numbers taken from the engine's own serving logs of real, mixed
  requests (warm prompt caches, varying prompt lengths), not a controlled sweep with
  fresh prompts of fixed length; single runs rather than a median over fresh starts.
- No correctness checks (recall/needle, HumanEval, etc.) were run for this report.
- No power limits, storage type or background-load details were recorded.
