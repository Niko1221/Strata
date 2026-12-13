# Reuse a Qwen4 placement across model loads

The [server](../../terminal/serve/server.py) can solve an integer
placement problem once, then pass the saved STRP ranking to the native
engine on later loads. This is opt-in. Diagnostics and lazy construction
do not start a solve. The [online solver](../../terminal/strata_control/qwen4_knapsack.py)
uses Python's standard library. The older [offline tool](../../tools/qwen4_placement.py)
still offers a time-limited SciPy estimate.

## Enable for a local Qwen4 Lite profile

Set `STRATA_QWEN4_PLACEMENT_CACHE` in the profile's engine environment
to an absolute, user-writable cache directory. Use a different location
from the GGUF and the learning output. Supply the usual `--native` GGUF,
`--pack` with native_experts.txt, a complete `--expert-profile`, a single
GPU and a positive, explicit `--expert-cache` budget. This path supports
40 trunk layers, 256 experts per layer, a complete STRP v1 file and
256-byte aligned expert sizes with no extra slot guard. Use
`--resident-budget-gib` to specify the RAM allowance for experts.
The launch hook leaves automatic GPU budgets and unsupported layouts
alone. Remove the cache setting to use the original startup path.

The transfer parameters `STRATA_QWEN4_FILE_MBPS` and
`STRATA_QWEN4_HOST_MBPS` default to 87 and 3,300. These are the rates
from the earlier placement example. They are inputs to a proxy score.
Use measured values for the relevant machine. Check effective capacity
in INFO after starting. A native allocation can be smaller if driver
memory is tight, and later adaptive changes can move experts again.

## What stays on disk

The [cache](../../terminal/strata_control/qwen4_placement_cache.py)
keeps a separate binary STRP, JSON receipt and OS lock file per key.
It serializes concurrent launches for the same key, writes each file by
atomic replacement and checks the profile digest before reuse. A hit
skips both the solver and the full ranking decode. No route prompt,
generated text, user credentials or GGUF bytes are saved in these files.

* The key covers the primary GGUF, numbered shards, optional PLE, layer
  descriptors, seed profile, effective GPU selection, budgets, context,
  KV settings, transfer parameters and algorithm version.
* Large files use resolved path, file metadata and bounded samples near
  the start, middle and end. This is a local cache hint. A deliberate
  edit outside the samples with all metadata preserved can escape it.
  A complete content audit still needs full hashes.
* On main after 0.11.18 the cache treats the file selected by
  `--ple-gguf` as one table. A table named `*-00002-of-00002.gguf`
  can be used without its original first shard. The primary model still
  needs all its numbered shards. Changing the table fingerprint requests
  a new solve. Check the table's origin, tokenizer and hash layout
  separately before using it with a different model.
* An explicit learning output stays separate. When the input and output
  are the same adaptive file, the first seed is frozen for that key.
  Replacing a separate static seed changes the key. To request a new
  solve with the latest adaptive data, use a fresh cache directory.
* A missing or corrupted result triggers a solve. Invalid inputs, a
  write failure or an exhausted solver limit leave the original launch
  arguments intact. An unverified approximation is never stored as an
  optimal placement. Only the child receives the substituted profile.
  Check stderr for `solved`, `hit`, `skipped` or `unavailable`.

## Score and limits

For zero-based rank i among n items with byte size wᵢ, let
pᵢ = (n − i) wᵢ. Let F and H be the file and host rates. A GPU item
contributes (F + H)pᵢ, a RAM item Hpᵢ, and a file item zero. A plan
assigns each item to exactly one tier within the two integer byte budgets.

The [Lean and Coq development](https://github.com/zapabob/photon-reset-certificates/tree/28912daaa76866a9f71d22939c29ed625a4384ce/extensions/placement)
proves attainment and the upper bound for the abstract 0/1 recurrence.
If a GPU maximizer's entire complement fits in RAM, this plan attains
the two-tier upper bound as well. The code can also use nested one-tier
maximizers. Hard coupled cases have a bounded two-dimensional search.
The current limits are four seconds, 65,536 states per table, 32 active
size classes and 256 items for the coupled search. Each cutoff abandons
the solve. The proof concerns the recurrence and the sufficient condition.
The optimized Python search is tested separately against enumeration.

## Local record

The Qwen4-35B GSQ-RCO IQ3_S trunk and IQ4_NL PLE from
[the paired run](residency.json) used the same original ranking.
The 6,435-unit manual budget is 8,698,060,800 bytes. The 5.5 GiB RAM
budget is 5,905,580,032 bytes.

| Planned tier | Experts | Bytes |
| --- | ---: | ---: |
| GPU | 6,944 | 8,698,019,840 |
| RAM | 3,296 | 4,421,763,072 |
| File | 0 | 0 |

The new STRP SHA-256 was
`2949681823045c2bdd5b67d8e714f8c9156f874f53b3bd1074c3623df1c3458b`.
The tested score changed from 221,707,278,246,273,024 for the original
prefix to 221,707,487,109,881,856. Those values describe this single
fixed ranking. File placement counts do not measure SSD reads.
Changing expert placement may change logits. See the separate
[KV and placement controls](RESIDENCY.md).

A second process using the installed Python runtime reached the native
spawn boundary twice with the same cached profile and the solver disabled.
This verifies reuse across starts. It does not measure inference speed.
Run the regression tests from the repository root with `terminal` on
the Python path.

```sh
python -m pytest terminal/tests/terminal/test_qwen4_knapsack.py terminal/tests/terminal/test_qwen4_placement_cache.py tools/test_qwen4_placement.py
```
