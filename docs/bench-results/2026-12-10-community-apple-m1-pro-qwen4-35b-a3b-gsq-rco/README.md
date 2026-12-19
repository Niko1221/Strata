# Community benchmark: Apple M1 Pro 32 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS on Metal

Measured on 2026-12-10 with the standard suite (`strata bench run --suite standard-v1`) and the community suite
(`python terminal/tools/strata_bench.py --long`), on two engine builds of the same source base, same machine, same model
and the same run configuration:

- **A: `main` `7db50583b` + the GSQ Metal kernels**
  ([branch](https://github.com/ztepsa/Strata/tree/pr/metal-gsq-iq2-downs)): the IQ2_XXS / IQ2_XS / IQ2_S down expert
  kernels this model needs on Metal and nothing else. What a Mac gets once those kernels are in.
- **B: an M1-tuned branch rebased onto `7db50583b`** ([branch](https://github.com/ztepsa/Strata/tree/mac-qwen4-gsq),
  every change and measurement in its `docs/M1_TUNING.md`): M1 (Apple7) kernel tiles and defaults, faster attention and
  prompt kernels, a resident model on 32 GB.

Neither is a release. Both suites ran against a server that was already running; model loading is not timed.

## Hardware and software

- Apple MacBook Pro, M1 Pro (10-core CPU, 16-core GPU, MTLGPUFamilyApple7), 32 GB unified memory, internal SSD
- macOS 27.0.1; the Metal GPU working-set cap raised to 29,696 MiB (`sudo sysctl iogpu.wired_limit_mb=29696`)
- Strata Terminal 0.2.29 (`strata serve`, `strata bench`); the engine built from the source above (`engine/metal`,
  `STRATA_GEOMETRY=q4_lite`, Release, Apple clang). The results files record the Terminal's own commit (`c6957016d`,
  "release") as `strata_commit`: the engine that answered was the source build named here, not that commit.
- On AC power, Low Power Mode off; background workloads not recorded

## Model and configuration

- ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_XXS (revision `57c1c9fe6`), Strata's MTP draft layer
  `Qwen4-35B-A3B-MTP.strata`
- 65,536-token context, one slot, MTP with 2 drafts a step, `spec_min_p` 0.5 in the run config's sampling defaults,
  `STRATA_METAL_DRAFT_VOCAB` (the Latin-script draft vocabulary), `STRATA_METAL_PROMPT_CHUNK=4096`, the picture reader
  loaded (`strata-vision --gpu`, unsloth's `mmproj-F16.gguf`, ~1.15 GB): the same on both builds
- A streams the experts from the SSD (the current resident rule on 32 GB); B keeps the model resident

## Standard suite (standard-v1: thinking on, the model card's sampling)

| Case | A: prompt tok/s | A: decode tok/s | A: TTFT s | B: prompt tok/s | B: decode tok/s | B: TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short (~80 tokens) | n/a | 31.8 (31.5-31.9) | 1.01 (1.00-1.02) | n/a | 50.2 (49.4-50.8) | 0.82 (0.82-0.82) |
| prompt-4k | 300.6 (299.6-301.0) | 31.5 (30.8-31.6) | 13.56 (13.55-13.62) | 488.9 (487.9-489.2) | 46.2 (45.7-47.0) | 8.34 (8.34-8.36) |
| prompt-16k | 295.4 (291.7-295.5) | 30.2 (29.9-30.3) | 55.43 (55.41-56.13) | 503.9 (502.3-504.0) | 46.2 (46.0-47.0) | 32.50 (32.49-32.60) |

Medians (min-max), n = 3 each; every speed request reached the suite's 512-token cap (reasoning and answer). Required
phase: 533 s (A), 330 s (B). Full reports: `main-plus-gsq-pr/standard/`, `tuned-branch/standard/` (`results.json`,
`outputs.jsonl` with every request and answer).

**Sanity checks: A 10 of 12, B 9 of 12.** Every check marked failed has the right content in a form the strict check does
not accept: JSON inside a markdown code fence (I1 on B, I2 on both, R4 on B) or the value in bold (R3 on A). With the
suite's sampling (temperature 1.0) that formatting varies from run to run; one sample per check.

## Community suite (`strata_bench.py --long`: thinking off, temperature 0)

| Configuration | A: prompt tok/s | A: decode tok/s | A: TTFT s | B: prompt tok/s | B: decode tok/s | B: TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short chat (9 runs) | | 31.0 (28.6-34.2) | 1.14 (1.09-1.28) | | 48.3 (47.3-53.7) | 0.94 (0.90-1.05) |
| 4K prompt, fresh | 302.0 (288.8-302.6) | | 13.35 | 496.1 (441.2-496.8) | | 8.13 |
| 16K prompt, fresh | 296.8 (292.8-297.0) | | 54.16 | 509.4 (502.8-509.6) | | 31.56 |
| 32K prompt, fresh | 293.5 (291.0-294.4) | | 109.27 | 508.6 (497.5-509.5) | | 63.06 |
| agent session, follow-up turns | | 30.9 (28.3-32.8) | 10.43 (5.58-19.06) | | 47.8 (45.1-49.9) | 6.56 (3.72-12.12) |

Conversation cache hit over the agent session's follow-up turns: 71.4 % on both. Full reports: `*/community/`.

## Beside the suites

The same two builds with a longer test (an xbench-style speed test: two passes of three short prompts, then a cold
63.5K-token prompt and three decodes after it, then three codes hidden in a 63.6K-token prompt):

| | Short decode | Decode at 63K | Prefill, 63K cold | Needles |
| --- | ---: | ---: | ---: | --- |
| A | 30.9 tok/s | 30.3 tok/s | 267 tok/s | 3/3 |
| B | 48.0 tok/s | 45.9 tok/s | 484 tok/s | 3/3 |

B at 128K: 43.7 tok/s decode and 488 tok/s prefill at 112K; at 256K: 41.3 and 448 at 212K; needles 3/3 at each.

## Limitations

- One machine (M1 Pro). Other Apple7 parts (M1 Max / Ultra) and Apple8+ GPUs were not run; B's tuning is gated on Apple7.
- The picture reader was loaded but no picture was sent in these suites.
- A and B differ in more than kernels: B keeps the model resident where A streams its experts on this machine.
