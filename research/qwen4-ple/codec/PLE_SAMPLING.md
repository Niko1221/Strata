# Qwen4 BF16 PLE sample

Run `ple_sample.py` from this directory with Python 3.12. It prints JSON
without recording local paths. It uses the original BF16 n-gram shard in
[ISTA-DASLab's pinned revision](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram).
The IQ4_NL table in the usual GSQ installation has already lost precision.

## Inputs

Choose one of these commands. The first two work offline. Only `--fetch`
requests public HTTPS ranges. It keeps the samples in memory.

```powershell
py -3.12 -B ple_sample.py --gguf Qwen4-35B-A3B-ngram-BF16.gguf
py -3.12 -B ple_sample.py --samples .\sample
py -3.12 -B ple_sample.py --fetch
```

All modes verify the 192-byte GGUF header and twelve 262,144-byte ranges
against the same SHA-256 manifest in the script. The rest of the file is
untouched. The local sample directory must contain `header.gguf.part`
and the twelve `rows-<first>.bin` files named in the report. The 1,024
rows in each range straddle the midpoint of a twelfth of the table.

## Checks and sizes

Every decoded row must equal its 256 source bytes. The first pass fits
and checks all 12,288 rows. The second fits even sample indices and checks
odd ones. The held-out pass kept two of 6,144 rows raw because of unseen
exponents. Their code lengths are undefined, so `mean_bits` is null.

| All sampled rows | Bytes |
| --- | ---: |
| Original BF16 | 3,145,728 |
| Natural encoded payload | 2,186,323 |
| Payload with one uint64 offset array and one LUT | 2,288,731 |
| Projected payload with landmarks and one LUT | 2,203,091 |

The offset total models one table with 12,289 offsets at eight bytes each
and a 4,096-byte LUT. The landmark estimate uses one length byte per row
and one eight-byte offset per 256 rows. The harness implements only the
offset layout. Both totals exclude headers and conformance data. The
sample measures storage and byte equality. It cannot establish full-table
compression, inference speed or model quality.

## Optional local fixtures

```powershell
py -3.12 -B ple_sample.py --samples .\sample --fixtures .\local
py -3.12 -B ple_sample.py --samples .\sample --check-fixtures .\local
```

These options also work with `--gguf` and `--fetch`. The first writes
`f00.bin` through `f11.bin` for [the CUDA harness](README.md).
Each file contains original weights. Keep it local. The second checks
every byte of existing fixtures without writing. Neither option runs CUDA.

Each fixture stores 1,025 uint64 offsets (8,200 bytes), a LUT, code lengths,
expected rows, flags, query IDs and padding. The last row in each file is
forced raw to exercise that branch. This adds 938 bytes across the twelve
payloads, for 2,187,261 bytes. The CPU results above use natural encoding
throughout, with zero raw rows on the first pass.
