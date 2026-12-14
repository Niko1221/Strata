# RX 7900 XT: uncached Qwen4 Ultra first-token latency with MTP

This is a paired tuning run on one Linux Radeon, not a standard-v1 submission.
The model was loaded before timing. Cold means zero prompt-cache hits, not a
process startup measurement. First token may be reasoning; visible time is the
first answer text. Neither number includes loading the weights.

- Ubuntu 26.10, Linux 7.3.0-11, Ryzen AI 9 HX 470, roughly 60 GiB available to the OS.
- One Radeon RX 7900 XT 20 GB (gfx1100). Single request slot, 131,072 context,
  int8 KV, same Qwen4-35B-A3B-Ultra pack, Q4 PLE and MTP sidecar, speculation K=2. See [settings.json](settings.json) for the flag matrix.
- Greedy API streaming; high reasoning for the retrieval prompts. Each arm was a fresh
  process with the same initial usage profile. Three 5,016-token inputs and one
  36,037-token retrieval input per arm. The short decode rate is one 44-token
  prompt, not a throughput generalisation; two other small fixtures check parity.
- All times and parity comparisons below are based on the reruns in
  [measurements.json](measurements.json), not the earlier tuning sweep. Matching
  response hashes are evidence for these prompts only, not proof of bitwise
  kernel parity or model quality overall.

## Released engine

Strata 0.2.30 with released HIP q4-lite 0.1.79; no source changes. Trunk chunk
1,536, tile N=16, initial KV cells 8,192, eight usage swaps and RDNA23 exact
placement held fixed. Run order: unchanged released engine, two attention flags,
then add the selector flag, then unchanged release again.

- `wmma`: `STRATA_HIP_WMMA=1 STRATA_PA_FAST=1`.
- `wmma-simt`: the above plus `STRATA_SELECT_SIMT=2`.

| Arm | 5K first / visible (s, medians) | 36K first / visible (s) | Short decode tok/s | Text / reasoning / draft-count parity |
| --- | ---: | ---: | ---: | --- |
| `stock` | 4.514 / 4.942 | 26.953 / 27.374 | 117.1 | 7/7 · 7/7 · 7/7 |
| `wmma` | 4.022 / 4.440 | 22.562 / 22.968 | 124.4 | 7/7 · 6/7 · 6/7 |
| `wmma-simt` | 4.018 / 4.523 | 22.015 / 22.423 | 124.5 | 7/7 · 5/7 · 5/7 |
| `stock-repeat` | 4.522 / 4.970 | 26.683 / 27.098 | 123.5 | 7/7 · 7/7 · 7/7 |

## Experimental source build

All five arms used one frozen local engine based on release-stamp commit
`bda5304696718c4a7b19e081e5a43fb08d1f97ae`. This is **not** upstream main or
the released AMD binary. Comparing these rows to each other is valid;
comparing them to the released rows does not isolate a single change.

The controls use chunk 1,536 and unchanged MTP chunk handling. The exact-stack
arm adds two coalesced-writeback switches, F32 row batching, matrix-core prompt
attention, the alternate QSA selector, fused activation preparation, GDN and
MTP matmul switches. “Exact” is an arm label, not a guarantee; see the hashes.
The two larger-chunk arms use 3,072-token trunk chunks and 1,536-token MTP
chunks. The last also uses one int8 prefill slice instead of two. Two guard checks
aborted setup before a request could be measured (temporary binary name and the
missing cap on a renamed arm). Both were corrected. The released comparison ran
between the first two experimental arms and the last three.

| Arm | 5K first / visible (s, medians) | 36K first / visible (s) | Short decode tok/s | Text / reasoning / draft-count parity |
| --- | ---: | ---: | ---: | --- |
| `control-a` | 3.961 / 4.348 | 22.881 / 25.685 | 146.2 | 7/7 · 7/7 · 7/7 |
| `exact` | 3.610 / 4.025 | 19.439 / 19.811 | 147.5 | 7/7 · 7/7 · 6/7 |
| `chunk-only` | 3.025 / 3.645 | 17.219 / 17.655 | 143.3 | 7/7 · 6/7 · 6/7 |
| `chunk-ns1` | 2.838 / 3.352 | 15.790 / 16.225 | 144.6 | 6/7 · 2/7 · 3/7 |
| `control-b` | 3.978 / 4.365 | 23.648 / 24.027 | 147.8 | 7/7 · 7/7 · 7/7 |

## Reproduce the released comparison

Run the same released engine four times with the settings above, changing only
the listed flags. Use a loopback server and a local launch config. Run
`python3 fixture.py --config <local-launch-config.json> --label stock` again
for each arm, changing the label. The script keeps the authorization token
local. The attached SHA-256 values identify the binaries and usage seed from
this run; releasing code or changing defaults is not part of this PR.

Related: [#8376](https://github.com/Niko1221/Strata/pull/8376) measures a
different engine patch on integrated gfx1150 with the Compact model. This
result is a discrete gfx1100 Ultra data point. No default change is proposed.
Other GPUs, newer main, 128K prompt filling, and general answer quality were
not tested.
