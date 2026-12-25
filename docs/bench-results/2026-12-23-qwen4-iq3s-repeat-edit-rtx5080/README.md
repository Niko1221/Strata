# Qwen4 IQ3_S repeated edits with DFlash2 on one RTX 5080

In this custom ABBA test of 40 file rewrites, `--lookup-edit` saved **26.46 ms per reply**. All 40 files matched their references in all four launches.
Most of the gain came from renaming every handler in a file. The 15 fixed-length controls were slightly slower.

## Same-day comparison on 2026-12-23

- A ran Strata v0.2.40 at `715c2c3b1d19d4b87b1a930e20a3286d25765d11`. B ran `5a4cdfb872fb15f6247214f4eed93de04291608b` with `--lookup-edit`.
- Both source builds reported engine 0.1.92. Control 0.1.92, CUDA 13.4, MSVC 19.44, Ninja Release, `q4_lite`, `sm_120`.
- Windows 11 Pro build 26300, driver 621.47, Ryzen 9 9950X3D, 64 GiB RAM, NVMe SSD. GPU 0 was an RTX 5080 16 GB on PCIe 5.0 x8.
  The RTX 3060 was idle. All launches measured 28.9 GB/s host to device, 15 CPU workers and 7,359 expert cache slots.
- Qwen4-35B-A3B GSQ-RCO IQ3_S, Q8_0 PLE from the UD-Q6_K_XL second shard, DFlash2 Q4_0, no MTP fallback or vision.
  Each fresh server used the same expert profile, `--spec 6 --draft-conf 0.35 --prefill 4096` and int8 KV (32,768 resident, 131,072 limit).
- One client sent the same 69 English requests in order per launch. Temperature 0, seed 41, no checkpoint writes or cached prompt tokens.
  Prompts were 38 to 2,149 tokens. The edits used 303 to 368 input and 241 to 303 output tokens. This run did not test long prompts.

The original case list, including grading data, had SHA-256 `e7be99fceabd5e6ee6f018b3154c685aa08d1680bb2b061728a82323c639406f`.
The JSONL below contains only the API inputs. The local driver, expert profile and model assets are external to this report.

## Results

Wall time and rates are arithmetic means across requests. Wall time covers the local HTTP call through completion. Decode and prefill use the server's reported rates.
The first table excludes two warm-ups and separates model loading. Its last two columns count only repeated-edit proposals.

| Phase | Load s | Wall ms | Decode tok/s | Prefill tok/s | Edit wall ms | Edit decode tok/s | Edit prefill tok/s | Windows | Accepted / offered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 6.860 | 539.82 | 515.41 | 3524.96 | 593.96 | 608.46 | 2714.21 | 0 | 0 / 0 |
| B1 | 6.500 | 531.05 | 539.67 | 3535.09 | 566.55 | 642.12 | 2707.62 | 430 | 2133 / 2158 |
| B2 | 5.984 | 533.51 | 539.79 | 3555.18 | 566.28 | 644.34 | 2712.71 | 436 | 2166 / 2191 |
| A2 | 5.953 | 547.89 | 521.37 | 3555.61 | 591.78 | 610.16 | 2715.01 | 0 | 0 / 0 |

| Subset (per launch) | Wall ms A → B | Decode tok/s A → B | Prefill tok/s A → B |
|---|---:|---:|---:|
| All timed (67) | 543.86 → 532.28 (−2.13%) | 518.39 → 539.73 (+4.12%) | 3540.28 → 3545.14 (+0.14%) |
| All captured including warm-ups (69) | 535.05 → 524.15 (−2.04%) | 513.07 → 533.79 (+4.04%) | 3457.31 → 3461.33 (+0.12%) |
| Edits (40) | **592.87 → 566.41 (−4.46%)** | **609.31 → 643.23 (+5.57%)** | 2714.61 → 2710.16 (−0.16%) |
| ↳ Python routes (24) | 619.82 → 582.85 (−5.96%) | 603.80 → 646.90 (+7.14%) | 2793.52 → 2801.66 (+0.29%) |
| ↳ Other file formats (16) | 552.44 → 541.76 (−1.93%) | 617.57 → 637.72 (+3.26%) | 2596.24 → 2572.91 (−0.90%) |
| Fixed-length controls (15) | 485.34 → 487.25 (+0.39%) | 448.05 → 446.37 (−0.37%) | 3623.71 → 3631.27 (+0.21%) |
| Structured (6) | 413.23 → 460.75 (+11.50%) | 247.73 → 264.05 (+6.59%) | 6147.50 → 6171.43 (+0.39%) |
| Tools (6) | 494.02 → 488.79 (−1.06%) | 358.77 → 358.79 (+0.01%) | 6228.99 → 6270.03 (+0.66%) |

Across edits, B won 31 of 40 paired means. The median saving was 11.29 ms (range −13.10 to +148.96). The eight `clean_all` cases saved 12.30%.
Only 26 edits triggered the new path in each B run. All other requests recorded zero edit windows. Both arms generated 22,010 edit tokens.
Dividing by total edit wall time gives **464.06 → 485.73 tok/s**. The high decode rates reflect speculative verification of several tokens per pass.
B1 alone accepted 8,969 drafts across 11,005 edit tokens. At 960 GB/s nominal memory bandwidth, 643 tok/s allows about 1.49 GB per emitted token.
This is a theoretical bandwidth budget. The test did not measure memory traffic. These figures describe short, copy-heavy prompts on one GPU with two runs per arm. They cannot establish a general chat speedup.

## Checks and replay

All 276 requests completed. Each phase passed 61/67 post-warm-up checks (63/69 including warm-ups). The 40 edited replies were byte-identical.
Tool names and arguments matched in all six cases. The same six math and reasoning checks failed throughout. B generated 844 tokens on those failures
versus 623 for A. Text varied there and on nine free-form controls, including between baseline repeats. This excludes a claim of full parity.

[config.txt](config.txt) records the build and effective commands with local paths removed. Use local model assets and a fresh server for each phase.
Send [requests.jsonl](requests.jsonl) serially to `/v1/chat/completions`, adding the served model ID. Consume each stream fully. Tool calls are fixtures only.
[runs.csv](runs.csv) has one row per input in that order. The four column groups retain the individual HTTP wall times, engine rates, token counts,
stop reasons, pass flags and draft counts. `edit_*` comes from the engine log. The edit set is `clean_*` plus `holdout_*`.
For exact checks, strip trailing LF and compare the SHA-256 of the UTF-8 response to the reference. Prefix rows record the digest of the observed valid 128-token prefix.
Structured checks require the integer shown. Tool checks require a single `read` with the given path. Free responses check protocol health only.
