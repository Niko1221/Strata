# Qwen4 Lite INT8 page residency

The 40-layer trunk uses ten QSA layers. Keep the INT8 K and V codes and
every scale in mapped, pinned RAM. On a miss a complete selected page is
copied to a device slot before attention reads it. A write updates the
host and any mapped copy. The engine already implements this path.
The new pieces are a capacity check, profile transformation, preservation
proofs and paired measurements. They add no quantization step and keep
the model and the light-cone settings unchanged.

## Space and scope of the proof

One page is four cells × two KV heads × K and V × (256 INT8 codes + four
FP16 scales) = **4,224 bytes**. Ten layers with 32,768 pages each occupy
1,320 MiB. At 5,120 device slots per layer that payload occupies 206.25 MiB.
This saves **1,113.75 MiB (84.375%)** of GPU KV payload. The full 1,320 MiB
still exists on the host. The streamed maps add 1,024,640 bytes of arrays.
Both layouts have logical page tables. A dedicated one-layer prefill
staging pool needs another 132 MiB of payload. Alignment, other device
state, allocators and the driver affect the net measurement.

The [Lean and Coq extension](https://github.com/zapabob/photon-reset-certificates/tree/d6638f5be379941ddb202fafa29b1173cdad9a1f/extensions/kv-residency)
models a partial injection from logical pages to slots. It requires fresh
contents, completed transfers, in-bounds indices and no eviction of pages
needed by the current call. The ordered gather then equals a read of the
same host data, even on repeated IDs. The same deterministic attention and
downstream computation with identical other inputs give the same output.
These premises leave CUDA synchronization, rounding, expert routing and
slot selection as implementation obligations. Given a valid starting
table, the capacity theorem characterizes when a legal resolution exists.
Every address must be valid and the number of distinct requested pages
must fit the slots. A finite pigeonhole argument gives sufficiency. The
converse enumerates the requested owners of the resolved slots.

The QSA [width](../../engine/include/strata/kernels/qsa.hpp) is at most
2,051 cells per row here. Even unrelated IDs in two rows need at most
4,102 pages. The eight-row check additionally assumes at most 512 whole
pages and two fragments per row, giving at most 4,112 pages. See the
[block selector](../../engine/src/kernels/cuda/qsa_select.cu) and the
[window calculation](../../engine/src/core/verify.cpp). For three arbitrary
rows of 2,051 distinct singleton pages each, 5,120 slots are insufficient.
The [resolver](../../engine/src/kernels/cuda/kv_stream.cu) needs adequate
space for its miss array before it records overflow. A post-run counter
alone cannot justify an undersized pool.

Run `python -B -S qwen4_residency.py` for the two-row bound or append
`--rows 8 --blocked` for the conditional bound. `count_pages` checks
actual lists when supplied. These checks are offline. The engine does
not run a proof assistant on every request. `profile(cfg)` takes a
pre-verified local Qwen4 Lite bridge configuration and returns a copy.
Check the binary, geometry, eight-row window, free memory, placement
and launcher overrides before use. No public defaults change.

## Test protocol

Keep the GGUF, pack, context (131,072 cells), INT8 encoding, inputs,
placement file and GPU fixed. Use one process per arm. Full residency
(`--kv-resident 0`) precedes `--kv-resident 20480`. Set
`STRATA_KV_STAGE_OWN=1` in both. Compare the installed Windows engine on
an RTX 5060 Ti. The controlled pair requests 96 expert slots and disables
drafts. Examine the local automatic placement profile separately. Any
change in the actual number of slots is a possible confounder.

Before generation, record the median of three memory samples after READY.
Use per-process dedicated WDDM bytes if available. Also record the change
in free board memory and system RAM from the median of three pre-launch
samples. These include other programs. Report the differences descriptively.
One process per setting gives no independent replication of memory use.
Do not use three samples from one process as three trials.

Use the first two [questions](QWEN4.md) and a third fixed countdown prompt,
with limits of 1, 1 and 8 generated tokens. Check every first-step logit
(248,320 binary32 values), every emitted token ID and the finish reason.
Reject a claim of observed bit equality on any byte difference, missing
vector or nonfinite logit. Require INFO to confirm the settings, no overflow
and positive evidence of host reads. Record each counter separately.
Measure eviction with the separate native parity test. A configured context
limit alone does not exercise a full prompt.

The primary checks are deterministic identities. As a secondary diagnostic
for the two one-token questions, score the expected IDs 20 and 49 and
report the exact two-sided conditional McNemar test on discordances.
With zero discordances report p = 1 by convention. The fixed questions
give no population inference and this test cannot demonstrate equivalence.
The truncated countdown is a sequence comparison only. No throughput
claim or change of defaults follows from these probes.

## Controlled run on 13 December 2026

The original launch check for a large expert arena stopped before starting
the model because available RAM was below 16 GiB. Both measured arms used
the zero-arena SSD mode (`--resident-budget-gib 0`). This leaves the existing
7 GiB RAM setting in place. The external guard sampled minima of 11,106 MiB
free RAM and 44,383 MiB remaining commit across this pair. The CUDA engine
reported 102 effective expert slots in both processes.

![GPU payload, process memory and equality checks](residency-ja.png)

| Quantity in MiB | Full | Streamed |
| --- | ---: | ---: |
| Device KV payload, calculated | 1,320.00 | 206.25 |
| WDDM process dedicated memory, READY | 4,723.98 | 3,754.61 |
| Process working set, READY | 2,291.50 | 3,632.04 |
| Increase in board memory used since launch | 4,571 | 3,788 |
| Increase in system RAM used since launch | 737.48 | 2,389.46 |

The dedicated measurement is the median of three sums of Windows GPU
Process Memory dedicated bytes for this PID across adapters. Only the 5060 Ti
was visible to CUDA. A second adapter showed a small driver allocation.
The single-adapter estimator therefore returned no result. The sums are
provided in [the record](residency.json). The per-process decrease was
969.38 MiB. Free board memory fluctuated independently. The working set
increased by 1,340.53 MiB. These measurements describe READY, before GEN.

| Input | Input IDs | Output IDs compared | First-step logits | Block lookups | Inferred misses |
| --- | ---: | ---: | --- | ---: | ---: |
| Subtraction | 45 | 1 | byte equal | 2,760 | 120 |
| Repeat R | 41 | 1 | byte equal | 2,310 | 110 |
| Countdown | 46 | 8 | byte equal | 3,780 | 140 |

The log prints percentages to 0.01 percentage points and MiB to 0.1.
Intersecting both rounding intervals with integer counts of 4,224-byte
pages gives one miss count per snapshot. No overflow appeared. These
counters exclude staging and other transfers. The two scored questions
were both correct under each condition, with zero discordances (p = 1).
All ten emitted IDs and all finish reasons matched. The later seven
countdown logits were never dumped.

## When the expert cache takes the freed memory

A separate [placement control](placement-control.json) repeats those
inputs, settings and original placement file. Only the GPU expert budget
and KV residency changed. The reference process is shared by the three
comparisons. Each condition had one launch.

| KV | Expert request | Effective slots | Dedicated MiB | First vectors byte equal to reference |
| --- | ---: | ---: | ---: | ---: |
| Full | auto | 6,943 | 12,556.04 | reference |
| Streamed | auto | 7,681 | 12,532.67 | 0/3 |
| Streamed | 6,790 | 7,300 | 12,042.67 | 0/3 |
| Streamed | 6,435 | 6,943 | 11,586.66 | 3/3 |

Every generated ID and finish reason matched in these short probes.
The auto and 6,790 runs failed the strict placement and logit check.
The direct comparison with automatic placement freed only 23.37 MiB
for this process. With the original effective count restored, the
decrease was 969.38 MiB. Neither number is a peak allocation.

The automatic launch printed a preliminary estimate of 6,790 slots.
The manual setting is in units of the largest aligned expert blob.
With no extra guard, sum the 256-byte aligned expert sizes in placement
order. For a target prefix of length k, a budget in bytes must cover that
prefix and stay below the size of the next one. Check that the driver has
enough free room and inspect INFO. The following command calculates the
manual request for the original profile on this machine.

```sh
python -B -S qwen4_residency.py --expert-files PACK/native_experts.txt PROFILE --expert-slots 6943
```

The [first-load knapsack](PLACEMENT.md) can reorder the prefix. Its saved
plan for this same byte budget has 6,944 GPU items. The 6,943-slot results
above use the original ranking and cannot certify a change in placement.

## Independent eviction stress test

The unmodified [native test](../../engine/src/kernels/kv_stream_parity.cpp)
uses 40,000 synthetic cells, 4,828 slots per layer and one to eight queries
per batch. It forces replacement and checks the inverse map, overflow,
attention output and ring restoration. For each device and format,
306 batches passed, with zero mismatches, zero overflows and a matching
ring restore. Each comparison used the same GPU and format.

| Format | Lookups per GPU | RTX 3080 misses | RTX 5060 Ti misses |
| --- | ---: | ---: | ---: |
| INT8 | 670,886 | 68,207 | 68,197 |
| FP16 | 689,505 | 70,497 | 70,497 |
| Q4_0 | 708,186 | 71,546 | 71,558 |
| K8V4 | 699,321 | 70,672 | 70,705 |

The test was linked separately with MSVC 19.44 against the dual CUDA
13.5.37 K16 trial libraries, built from upstream
`68d642db54d4e41054f74ff09d9d173dbcaa446d` with the routed-expert
patches. No MoE routing or model generation runs in this test.
For a functional replay, build the `kv_stream_parity` target with tests
enabled, `STRATA_GEOMETRY=q4_lite`, `STRATA_WINDOW_MAX_T=8`,
`CMAKE_CUDA_ARCHITECTURES=86-real;120a-real`, then run once per visible
device. The recorded test binary SHA-256 is
`be419db0350841947c6ae029a83e7571f8f6d6920cc64fc80de42317b074f9ac`.

## Repeat the model comparison

Use Python 3.12 in this directory. The first command verifies the stored
summaries. The second prints the exact input messages for the native
stdin protocol. The third requires independently captured files.

```sh
python -B -S -X utf8 residency_capture.py
python -B -S -X utf8 residency_capture.py --requests
python -B -S -X utf8 residency_capture.py --capture /path/to/pair
python -B -S -X utf8 -m unittest discover
```

Use the installed Windows Q4 Lite build identified by SHA-256, the
[model and tokenizer inputs](QWEN4.md) and the arguments and environment
in `residency.json`. The large GGUF and dense files retained their
previously measured identities, sizes and modification times. The engine
and placement profile were rehashed. Supply paths for PACK, TRUNK, PLE
and a private duplicate of PROFILE. Use one visible GPU. Add
`--kv-resident 0` then `--kv-resident 20480`. For each condition create
an output directory named by the option value, set
`STRATA_DUMP_FIRST_LOGITS` to its absolute path followed by `/raw` and
save stdout as `stdout.log`. Use fresh processes. After READY send one
GEN line at a time, wait for DONE, then send QUIT after the last DONE.
Save each comma-separated input sequence as `0.ids`, `1.ids` or `2.ids`
beside `raw.0`, `raw.1` and `raw.2`. Retain stderr for the streaming
counters. The capture check compares all scores and token streams and
requires matching recorded digests. Other hardware or builds may differ.

Rebuild the figure using Manim Community 0.19.0, Noto Sans JP and
`python -B -X utf8 figure.py --residency fresh.png`. Both local renders
produced identical PNG bytes.
