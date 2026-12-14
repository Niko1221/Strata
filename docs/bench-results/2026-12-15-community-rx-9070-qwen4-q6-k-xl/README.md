# Community benchmark on Radeon RX 9070 16 GB (gfx1201) — Qwen4-35B-A3B UD-Q6_K_XL

Measured 2026-12-13 to 2026-12-15. Reproduction status: **measured locally**.

This is a **custom A/B optimization study**, not a standard `strata bench run` result, contributed under the existing community guide. One machine; the main limitation is that only the two 2026-12-15 A/B tests retained per-run raw data, while the broader adopted/rejected optimization matrix is summarized in [OPTIMIZATION-NOTES.md](OPTIMIZATION-NOTES.md).

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 16 GB (gfx1201, non-XT); Radeon driver 32.0.32029.2010; PCIe host→device probe 28.4 GB/s. GPU power limit and clocks were not recorded.
- CPU and RAM: Ryzen 7 7700 (8C/16T); 32 GB DDR5-6000; NVMe; Windows 11.
- Strata 0.2.30 / Control package 0.1.79; engine `strata-q4-lite` 0.1.79, HIP; release install, Strata commit not recorded. Engine package `0.1.79-windows-x86_64-hip-rx9070`; ROCm/amdhip runtime version was not recorded.
- Background: model and background programs were cleaned and DWM was restarted before each cold start; an elevated process was used for memory pinning. This is not a normal desktop session.

## Model and configuration

- Model: Qwen4-35B-A3B abliterated UD-Q6_K_XL, SC117 GGUF ([model card](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)); revision not recorded. Shards `Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf` and `...-00002-of-00002.gguf`; prepared 40-layer trunk pack; the PLE/n-gram table comes from shard 2 and stays on the SSD (`--ple-io direct`).
- MTP draft head: chain-v5 from [zjj1993/Qwen4-35B-A3B-MTP-ChainTuned](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned), `strata-v5`; revision not recorded.
- Vision encoder: enabled (BF16 mmproj); not exercised in these tests.
- Context 131072; `--kv int8`; `--kv-resident 32768`; `--expert-cache auto` (3848 slots / 9.25 GiB VRAM); `--ram-experts-gb 18` (17,937–18,429 MiB observed); `--prefill auto:16384`; `--vram-reserve-mib 386`; `--max-context 131072`; `--vision`; learned expert profile saved every 5 minutes.
- MTP: chain-v5, `--mtp-hnorm stream`, `--spec 5`, server-pinned `--spec-min-p 0.5`. No separate calibration; no experimental speed projection. `STRATA_HIP_WMMA=1` and `STRATA_PIN_BY_NEED=1` were enabled; WMMA is not the Windows default in 0.1.79.
- Sampling for speed tests: server defaults `temperature 0.6`, `top_p 0.95`, `top_k 20`, `repetition_penalty 1.05`; thinking on, effort high; no fixed seed. Quality battery: `temperature 0`, `top_p 1.0`, `top_k 0`, thinking off.
- Full sanitized run configuration: [config-sanitized.json](config-sanitized.json).

The launch method was the control package's Python server directly, with `STRATA_NO_PRESET=1` so loader presets could not overwrite the frozen parameters:

```text
python serve/server.py --engine strata --config <frozen-config.json> --port 8080

env:
STRATA_NO_PRESET=1
STRATA_HIP_WMMA=1
STRATA_PIN_BY_NEED=1
```

The engine arguments in `<frozen-config.json>` are preserved with placeholder paths in [config-sanitized.json](config-sanitized.json). The engine also ran `--spec 5 --spec-min-p 0.5`, `--suffix-draft 4`, `--lookup-max-t 16 --lookup-sizes 4,8,12,16`, `--expert-profile-save <learned-profile.bin> --expert-profile-save-every 5`, and `--mtp <chain-v5-dir>`.

## Method

- Speed script: [scripts/bench.py](scripts/bench.py). The short case sends a Chinese explanation prompt, generates 400 tokens, and runs four repeats after one warm-up request. The long case sends a fresh synthetic report prompt with a random 8-hex report ID, then generates 256 tokens at ~32K or 400 tokens at ~70K; each cold start has two repeats. The prompt cache is active; long-prompt requests use fresh IDs.

```text
python scripts/bench.py -n 400 -r 4
python scripts/bench.py --long --sections 180 -n 256 -r 2
python scripts/bench.py --long --sections 395 -n 400 -r 2
python scripts/quality_v2.py run --out <quality.json>
```

- A/B protocol: two cold starts per arm, interleaved A1-B1-B2-A2, with a clean start before each run. Each test changed only the setting named. The suffix test order was suffix4 / suffix8 / suffix8 / suffix4; the KV test order was 32768 / 20480 / 20480 / 32768.
- Engine loading is excluded: every run started only after `/health` was ready. The short benchmark has a warm-up request; the expert cache is not cleared between requests. The long prompts are sent after the short cases in each cold start.
- Decode and prefill rates are the engine's own timings (`decode_tok_s`, `prompt_tokens / prompt_ms`). Client-side TTFT was not measured; the server's first-engine-token timing for the last repeat is in `results.json`. Engine logs are the source for prompt cache reuse where retained.
- Quality: the 41-item `quality_v2.py` battery (8 code-execution, 18 exact/constraint, 15 retrieval at 4K/16K/32K), greedy decoding. Baseline failures were `math-mod`, `math-work`, `instr-short`; baseline 38/41.
- Per-run raw data retained for the two 2026-12-15 A/B tests. The complete adopted/rejected optimization matrix, including earlier tests, is in [OPTIMIZATION-NOTES.md](OPTIMIZATION-NOTES.md); earlier per-run logs were not retained.

### Test cases

| Case | Prompt | Prompt tokens observed | Generated tokens | Measured repeats per cold start |
|---|---|---:|---:|---:|
| short | one Chinese prompt, repeated after a warm-up | 63 | 400 | 4 |
| 32K | fresh random-ID synthetic report | 32,162–32,165 | 256 | 2 |
| 70K | fresh random-ID synthetic report | 70,648–70,650 | 400 | 2 |

The short prompt shares 59 of its 63 tokens with the warm-up in the retained suffix engine log; the long prompts showed 0 reused tokens in that log. The KV test's engine request log was not retained.


## Results

### suffix-draft 4 vs 8 (2026-12-15)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
|---|---|---:|---:|---:|---|---|---|
| suffix-draft 4 — short | 63 | 59 (warm repeats) | 400 | 8 (2 cold starts × 4 repeats) | 1926.7 (1666.7–2019.2) | 102.6 (99.2–105.6) | not measured |
| suffix-draft 8 — short | 63 | 59 (warm repeats) | 400 | 8 (2 × 4) | 1926.7 (1636.4–2202.8) | 101.3 (98.7–109.7) | not measured |
| suffix-draft 4 — 32K | 32,162–32,164 | 0 | 256 | 4 (2 × 2) | 3101.4 (3041.3–3172.2) | 85.0 (81.8–92.6) | not measured |
| suffix-draft 8 — 32K | 32,163–32,165 | 0 | 256 | 4 (2 × 2) | 3058.7 (2960.4–3147.7) | 84.9 (77.0–89.0) | not measured |
| suffix-draft 4 — 70K | 70,649 | 0 | 400 | 4 (2 × 2) | 3240.2 (3215.2–3262.8) | 83.4 (81.8–89.3) | not measured |
| suffix-draft 8 — 70K | 70,648–70,650 | 0 | 400 | 4 (2 × 2) | 3177.8 (3130.3–3222.9) | 83.3 (79.4–86.1) | not measured |

Reading: suffix 8 showed no general decode gain; the copy-style tasks were slightly slower (below). The short-prompt prefill rate covers only 4 newly read tokens after the warm-up and is dominated by fixed overhead; the 32K and 70K prompt rates are the meaningful prefill measurements. The 8-run short sample has more variance than the long cases.

Copy-style tasks (2 cold starts each, one measurement per start; `temperature 0`, no thinking):

| Task | Prompt tokens | Generated tokens | suffix-draft 4 decode tok/s median (range) | suffix-draft 8 decode tok/s median (range) | Checks |
|---|---:|---:|---|---|---|
| C++ identifier rename | 1452 | 1383–1388 | 148.8 (147.7–149.9) | 141.65 (138.6–144.7) | valid |
| JSON integer rewrite | 204 | 160–165 | 134.9 (134.6–135.2) | 130.75 (128.7–132.8) | valid |
| Chinese formal rewrite | 163 | 122 | 85.1 (84.3–85.9) | 86.35 (85.9–86.8) | valid |

### kv-resident 20480 vs 32768 (2026-12-15)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
|---|---|---:|---:|---:|---|---|---|
| kv-resident 32768 — short | 63 | not recorded | 400 | 8 (2 cold starts × 4 repeats) | 1997.1 (1826.1–2121.2) | 100.7 (98.1–108.8) | not measured |
| kv-resident 20480 — short | 63 | not recorded | 400 | 8 (2 × 4) | 2000.1 (1810.3–2234.0) | 104.8 (98.4–106.9) | not measured |
| kv-resident 32768 — 32K | 32,163–32,164 | not recorded | 256 | 4 (2 × 2) | 3051.5 (2954.1–3126.7) | 87.55 (85.3–91.2) | not measured |
| kv-resident 20480 — 32K | 32,164–32,165 | not recorded | 256 | 4 (2 × 2) | 3137.0 (3070.0–3203.6) | 87.55 (82.4–92.3) | not measured |
| kv-resident 32768 — 70K | 70,649–70,650 | not recorded | 400 | 4 (2 × 2) | 3176.9 (3150.1–3206.5) | 86.0 (84.6–87.9) | not measured |
| kv-resident 20480 — 70K | 70,649 | not recorded | 400 | 4 (2 × 2) | 3262.3 (3256.3–3264.1) | 84.35 (83.3–85.5) | not measured |

Reading: lower KV residency added 52–57 expert slots (32768: 3850/3844; 20480: 3902/3901) but did not produce a reliable speedup. The short-decode arm was confounded by RAM: A1 had an arena of 17,937 MiB while the other three starts had 18,429 MiB (18.00 GiB); the equal-arena A2/B2 short medians were 103.8 vs 105.8. 70K decode was slightly lower with 20480. Keep 32768.

### Headline from the full optimization notes

The final configuration in [OPTIMIZATION-NOTES.md](OPTIMIZATION-NOTES.md) was measured in a separate single clean end-to-end summary run: short decode 105.1 tok/s (400 tokens), 16K/32K/96K prefill 2593.5 / 2948.9 / 3103.6 tok/s, 80K decode 84.9 tok/s, 3817 expert slots, 41-item quality 38/41. These summary numbers are not part of the per-run A/B tables above and their raw per-run records were not retained.

## Tuning summary

The full adopted and rejected matrix with numbers is in [OPTIMIZATION-NOTES.md](OPTIMIZATION-NOTES.md).

- Adopted: `STRATA_HIP_WMMA=1` (matrix-core prompt attention; 32K/96K prefill 2555/2806 tok/s vs 970/957 baseline, quality 38/41); `STRATA_PIN_BY_NEED=1`; `--prefill auto:16384`; `--lookup-max-t 16 --lookup-sizes 4,8,12,16`; chain-v5 MTP spec 5; `--suffix-draft 4`; `--vram-reserve-mib 386`; 18 GiB RAM experts with PLE direct. The 386 reserve was chosen after 192 showed instability under load; the 16384 prefill chunk still carries the engine's Windows HIP crash warning.
- Rejected (representative): suffix 8, kv-resident 20480/49152/65536, kv-grow, ram-experts 19, reserve 192, `--lookup-chain 4`, spec 3/4/6 on chain-v5, DFlash2 draft head, `--mtp-q4` variants, `--host-core sibling`, `--spec-min-p 0.35`, `--adapt-async 1`, `--prefill auto:32768`, and lookup/KV/LM prefetch and kernel-switch candidates. All are detailed in the notes.

## Correctness and limitations

- Quality: the 41-item battery produced **38/41** with fixed failures `math-mod`, `math-work`, and `instr-short`; adopted candidates that were tested showed no new failures. Per-item quality outputs were not retained, and the two 2026-12-15 A/B tests did not run the quality battery because neither had a speed gain.
- Not done: `--kv int8` vs `--kv fp16` quality A/B, vision quality, Q5 vs Q6 comparison, context above 128K (262144/524288), standard `strata bench run`, and a `--kv-resident` off comparison. Another RX 9070 16 GB report ([issue #9032](https://github.com/Niko1221/Strata/issues/9032), Linux/RADV, UD-IQ3_XXS) measured no KV residency as better at 96K; that combination was not retested here.
- Methodology limits: custom nonstandard A/B, one machine, clean background with DWM restart, no client TTFT, no GPU power/clock/temperature sampling, no full memory peak; speed sampling is temperature 0.6 with no seed and thinking on. Earlier experiments have summary numbers only. Model/custom-pack hashes were not recorded.
- Privacy and reproducibility: local paths are replaced with placeholders; the C++ source used for the copy-style rename task is private and not included, so that task's input cannot be reproduced from this folder; only its numeric results are included. Model weights and generated packs are not included.
- The engine reported no failed requests in the retained A/B runs; all copy-task validity checks passed. This does not establish correctness of the copy source transformation beyond those checks.

## Data files and fields

- [OPTIMIZATION-NOTES.md](OPTIMIZATION-NOTES.md): full adopted/rejected report and headline end-to-end results.
- [results.json](results.json): per-run raw data for the two 2026-12-15 A/B tests, plus metadata, quality summary, and limitations. `decode_tok_s_runs` and `prefill_tok_s_runs` are engine-reported samples; `prefill_tok_s` is `prompt_tokens / prompt_ms`; medians/ranges are computed over all samples for that arm and case; `reused_tokens` is 59 (short, after warm-up) or 0 (long) where the engine log was retained and null for the KV test; `headline_results` is a summary from the notes, not raw data. Units are tokens/s and seconds; prompt and output counts are tokens.
- [config-sanitized.json](config-sanitized.json): the frozen run configuration with paths replaced by placeholders.
- [engine-log-excerpt.txt](engine-log-excerpt.txt): sanitized A1 engine-log lines (warning, WMMA, cache slots, per-request metrics).
- [scripts/bench.py](scripts/bench.py): speed benchmark used for the short/long cases.
- [scripts/quality_v2.py](scripts/quality_v2.py): 41-item quality battery (greedy).
- [scripts/README.md](scripts/README.md): script notes and the omission of the copy-task script.
