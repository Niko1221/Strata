# Client-side delta planning measured on a real chat-template revision

Measured 2026-12-26 on this machine (Ryzen 9 5950X, files on the NAS at
`/mnt/zfsserver/aaron/modeltesting/gemma4-chattemplate/`), against
`google/gemma-4-26B-A4B-it-GGUF` revisions `c462057f7ed6` (before) and
`c099eb48e663` (the "Added Gemma official chat template update" revision).
Both IQ2 quants of the pair are present on both sides and sha-verified against
`EXPECTED-SHA256.txt`.

## What changed between the two revisions

`gguf-llamp --compare` on both quants, identically:

| region | before | after | Δ |
|---|---|---|---|
| KV metadata | 15,782,328 B | 15,784,318 B | +1,990 |
| tensor-info table | 40,317 B | 40,317 B | 0 |
| payload region | 9,906,655,936 B (IQ2_XXS) | same | 0 |
| pad before data | 19 | 13 | −6 |
| tensor names | 658 | 658 | 0 |

- tensor-info identical (names + dims + dtype + offsets): **True** on both files;
  tensor payload sha256 identical (`c6428bdf…` IQ2_XXS, `38789b7c…` IQ2_M).
- The whole change is `tokenizer.chat_template` growing 16,977 → 18,967 B (+1,990),
  i.e. file growth +1,984 B.  This is exactly the class the no-manifest planner is
  for: metadata-only, weights untouched, file size moved.  It is not the gyro-M
  class (`gyro-m-patch-analysis.md`), where the size and table are identical and a
  client has no oracle — the planner refuses that one.

## Measurement

Harness: `/mnt/zfsserver/aaron/modeltesting/measure_gemma_plan.py <file> [--skip-published]`.
The "server" is the post file read strictly by byte range, so every fetched byte is a byte
that would really cross the wire; the assembled file is hashed and compared to the pin,
the same proof `setup.py` applies the patch with.

| | IQ2_XXS (9.92 GB) | IQ2_M (10.01 GB) |
|---|---|---|
| planned | 25.8 s | 25.7 s |
| fetched to apply | 96,032 B = **0.0010%** | 96,032 B = 0.0010% |
| header part of it | 96,032 B (all of it) | 96,032 B |
| copied from disk | 9,922,384,576 B | 10,014,659,264 B |
| probed | 8,701,888 B | 8,701,888 B |
| read while planning | 24,561,600 B | 24,561,600 B |
| **wire total** | **24,657,632 B = 0.2485%** | **24,657,632 B = 0.2462%** |
| vs a re-download | 402× less | 406× less |
| assembled sha256 | **MATCHES the pin** `52f98e6f…` | **MATCHES the pin** `3fe245f4…` |
| assembly time (NAS) | 204.4 s | 206.0 s |

Run structure of the plan (4 runs): copy the first 15,728,640 B of header from disk
(byte-identical prefix), fetch the two changed header spans 65,536 + 30,496 B, then copy
the whole payload shifted (src 15,822,688 → dst 15,824,672).  Nothing below the header is
fetched: the payload-wide shift check (`shift_ok: true`, 64 spread 16 KiB reads) proves
the weights are the same bytes moved down the file, so each tensor only needs one
confirming sample instead of four.

Comparison points:

- **Publisher-style format-2 manifest** (the same pair, built earlier with
  `delta_manifest.build_tensor_manifest`): fetched **15,824,672 B = 0.1595%**, 3 runs,
  built in 613.8 s — because it fetches the whole header region as one unit.  The client
  planner is **~165× cheaper** than that manifest path on this pair, and needs nothing
  published.
- **Re-download**: 9.92/10.01 GB.  The planner is ~400× cheaper end-to-end counting
  planning reads, ~10,300× counting only the apply-phase fetch.
- Wire cost is dominated by probing (24.6 MB) rather than patching (96 KB).  The probe
  reads are 16 KiB ranged GETs; against a real CDN at 1–2 ms each, wall time matters more
  than bytes, and the whole plan took 25.8 s against the NAS.

## What this proves about the design

- The header-block diff + shift check + one-sample-per-tensor probe costs a few tens of KB
  over the wire on a metadata-only revision and still assembles a file that hashes to the
  pin, so the whole-file sha256 remains the only trust anchor needed client-side.
- Refusals stay in force: identical table + identical header + identical size refuses even
  with `--force` (no client-side oracle — see `gyro-m-patch-analysis.md`), and a fetched
  amount over 75% of the target refuses as "download it whole".
- Unit coverage: `terminal/tools/test_setup_delta.py`, 37 tests, including the shift-check
  fixture pair and two end-to-end `download()` runs proving the default path
  (`STRATA_DELTA_LOCAL` unset) is byte-identical to the old behaviour.
