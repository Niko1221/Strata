# Qwen4 Lite PLE experiments

This directory contains source code, protocols and recorded results for
three separate experiments. The evidence includes hardware models, PCI bus
addresses, software versions, hashes and a synthetic copy prompt in token
IDs. The GPU UUIDs in the pilot commands are placeholders. Model files,
sampled rows, generated fixtures and compiled programs are excluded.

## What the results cover

| Experiment | Input | Evidence and limits |
| --- | --- | --- |
| Model pilot | Qwen4 IQ3_S trunk and IQ4_NL n-gram table, one artificial copy task | [Pilot](evidence/pilot.json) records seven configurations and three aborted attempts. All completed passes report zero in the `files` and `file_mb` counters. These counters cannot establish physical SSD traffic or an SSD speedup. |
| IQ4_NL transfer | Synthetic quantized rows in mapped host memory | [Timings](evidence/timing.json) compare copying predecoded FP32 with copying IQ4_NL and decoding on the GPU. The timed region excludes disk reads, CPU gathering and model execution. |
| BF16 row codec | Synthetic edge cases and twelve ranges of an original BF16 table | [Sample report](evidence/bf16.json) and [export manifest](evidence/export.json) cover 12,288 sampled rows. They measure byte equality and storage. Full-table size, model quality and inference speed remain open. |

The IQ4_NL comparison uses the same quantized values in both arms. Decoding
those values exactly cannot recover the original BF16 weights. The separate
BF16 experiment starts with the original words.

## Repeat the CPU checks

Run from this directory in PowerShell with Python 3.12. These checks need
only the standard library and use no model, network or GPU.

```powershell
Push-Location codec
py -3.12 -B -X utf8 -m unittest discover -v
Pop-Location
Push-Location evidence
py -3.12 -B -X utf8 ../micro/analyze.py 5060ti.csv 3080.csv
Pop-Location
```

Compare the printed JSON with [timing.json](evidence/timing.json).
Run the analyzer from `evidence` so the recorded filenames also match.
The CSV hashes include their original CRLF line endings.

## Read or reproduce the measurements

### Model pilot and SSD limits

The [pilot record](evidence/pilot.json) lists the source revision, binary
hashes, arguments and environment for each run. Reproduction requires the
corresponding local build, pack, placement profile and model files. Replace
the file basenames and GPU placeholders with local values. The dual runs
used the RTX 5060 Ti first and the RTX 3080 second.

The 120 prompt IDs encode a request to copy four lines of city names.
After `READY`, send `GEN 64 ckpt=0` followed by a space and the comma-separated
`prompt_ids`. Repeat six times in one process, then send `QUIT`. Compare
the emitted IDs against the 64 `reference_ids`. Pass zero is the first
request. The medians use passes one through five. The first request does
not establish that the OS file cache was cold. This single copy task
cannot establish typical generation performance.

### Mapped-memory transfer

Follow the [timing protocol](micro/PROTOCOL.md) for a new run. The
[benchmark](micro/micro.cpp) requires the Q4 Lite headers and link inputs
of `ple_iq4nl_dequant_test`. Use a new output directory to preserve the
[RTX 5060 Ti](evidence/5060ti.csv) and [RTX 3080](evidence/3080.csv) records.

The analysis uses 30 paired observations per card and width. The 512 graph
replays in each arm contribute one elapsed time. Seven of eight comparisons
favored the smaller transfer at the protocol's Holm-adjusted 0.05 level.
Width one on the RTX 5060 Ti was inconclusive. This inference relies on
the protocol's order and carryover assumptions.

### BF16 conformance and offline export

Follow the [codec instructions](codec/README.md) for the synthetic fixture
and the [sampling procedure](codec/PLE_SAMPLING.md) for real weights.
Only the optional `--fetch` mode contacts the pinned public source.
The [GPU summaries](evidence/gpu.json) record test outcomes on both cards.
A `readonly` run can fall back to staging. Confirm the actual path from
the harness's `source=` line during a new run.

To reproduce the sample export, start in `codec` in an x64 Visual Studio
Developer PowerShell. Set `$samples` to the local directory containing the
pinned header and twelve raw ranges described in the sampling procedure.
Choose a new private output directory outside the checkout.

```powershell
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("ple-" + [guid]::NewGuid()))
$exe = Join-Path $work.FullName "ple_pack.exe"
$obj = Join-Path $work.FullName "ple_pack.obj"
cl /nologo /std:c++17 /EHsc /O2 ple_pack.cpp "/Fo$obj" "/Fe$exe"
py -3.12 -B build_table.py --exe $exe --samples $samples --out (Join-Path $work.FullName "table")
```

Compare the resulting `table/manifest.json` with
[export.json](evidence/export.json). The recorded sample occupies
2,186,323 payload bytes or 2,288,731 bytes with offsets and a decoding
table. The original sample occupies 3,145,728 bytes. The exporter checks
every sampled row against Python. Switching to `--gguf` processes the
entire pinned layout in two passes and compares only the sampled rows
against Python. Plan storage separately for that larger operation.
Keep all generated weight files private.
