# BF16 PLE row conformance check

The unit tests and the 50-row fixture from `make_ple_fixture.py` use synthetic
data and need no model, network or service. The optional
[sampling procedure](PLE_SAMPLING.md) reads real BF16 weights. It can generate
twelve 1,024-row fixtures in the same `PLETST1` format. Both kinds include the
expected BF16 words, an exponent codebook and byte offsets. Keep real fixtures,
source ranges and packed weights outside the repository. No fixture binaries
are distributed here.

## CPU

Run these commands in this directory with Python 3.12 and its standard
library. The first command runs the CPU tests in memory. The next two
commands create a fresh synthetic fixture in the temporary directory
and compare it with a newly generated reference.

```powershell
py -3.12 -B -X utf8 -m unittest discover -v
$fixture = Join-Path $env:TEMP ("ple-mini-" + [guid]::NewGuid() + ".bin")
py -3.12 -B -X utf8 make_ple_fixture.py $fixture
py -3.12 -B -X utf8 make_ple_fixture.py $fixture --check
```

The 32,768-byte fixture SHA-256 is
`e48198e4ec19011fbb131ce745c5265d8af7bd41f21649ce4783c5830bbad0c8`.
The expected words come directly from the original BF16 bit patterns.
The generator checks their reconstruction with the Python decoder.

## CUDA

Use an x64 Visual Studio Developer PowerShell with CUDA 13 and nvcc on the
path. Keep the same `$fixture` variable from the CPU procedure.
The command builds native code for SM 86 and SM 120. Every run targets one
visible device. Supply the ordinal in the current CUDA visibility mask and
check the PCI identifier reported at startup. With exactly one device exposed
its ordinal is always 0.

```powershell
nvcc -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 ple_cuda_test.cu -o ple_cuda_test.exe
.\ple_cuda_test.exe $fixture 0
.\ple_cuda_test.exe $fixture 0 --staging
```

The first run tries to register a read-only file view. Only
`source=readonly-file-map` confirms that path. If registration is unsupported,
or when `--staging` is supplied, the test copies the fixture payload into
a mapped pinned buffer. The synthetic payload is 10,064 bytes. The harness
caps registration and staging at 256 KiB, and
rejects input files over 1 MiB. The harness requires mapped host memory for
either path.

The harness rebuilds the canonical LUT before using the GPU. It tests bulk,
indexed and single-row decoding, partial warps, repeated IDs, invalid offsets,
invalid prefixes, oversized code lengths and malformed records. A captured
kernel reads different selections at one fixed device address for A/B/A and
again after restoring the corrupted tables. Every case checks all words,
status flags, both guards and the unused output capacity. A passing run ends
with `PASS cases=13 rows=50 graph_replays=4 guarded_outputs=1` and exit code 0
for the synthetic fixture. A sampled fixture reports `rows=1024`. A PASS
line by itself does not identify which memory path was used.

## Row contract

Each input row contains 128 little-endian BF16 words. A span of exactly
256 bytes is raw. Shorter rows hold 128 sign/mantissa bytes, four little-endian
16-bit bit counts, then four adjacent bitstreams. Streams 1 and 3 are reversed
bit by bit. Only the last byte has zero padding. A table entry is the width
shifted left eight bits plus the exponent. Width zero denotes an invalid
prefix. The decoder consumes exactly 32 symbols in each stream.

The device API takes row offsets relative to the supplied payload and a
2,048-entry LUT. The caller owns all buffers and must keep them valid through
each graph replay. A null ID pointer requests consecutive rows.

| Error bit | Meaning |
| --- | --- |
| 1 | Row ID outside the table |
| 2 | Decreasing offset or end beyond payload |
| 4 | Length outside 152–256 bytes |
| 8 | Invalid stream width or payload length |
| 16 | Nonzero trailing padding |
| 32 | Invalid prefix, invalid width or truncated code |
| 64 | Unconsumed bits after 32 symbols |

A row with any error produces 128 zeros and the OR of its error flags.
Structural checks cannot detect every bit flip. The container supplies no
integrity checksum for individual rows. This check measures conformance on
a small fixture. It does not measure model quality or inference speed.
