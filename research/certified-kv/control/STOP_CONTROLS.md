# STOP and continuation after a token cap

**Strict parity failed.** All 27 pairs produced identical output sequences.
Two pairs had different first logit rows. Seven pairs disagreed on at least
one of four state fingerprints. An [independent CPU replay](audit_stop_controls.py)
recomputed every comparison in the [aggregate](stop-controls-summary.json).
This run leaves the [earlier failed pilot](README.md#stop-checkpoints-and-speculative-rows)
unchanged.

## What differed

Each cell counts matching pairs. The logit columns cover only the first
target row per request. The last column requires agreement on all four
fingerprints at the end of each request.

| Phase | Pairs | Full output | First winner | First row, bitwise | All four fingerprints |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial request and repeat | 9 | 9 | 9 | 9 | 9 |
| Two stop boundaries and first-boundary repeats | 9 | 9 | 9 | 9 | 4 |
| Alternate continuation | 3 | 3 | 3 | 3 | 3 |
| Two-token output cap | 3 | 3 | 3 | 3 | 3 |
| Continuation after the cap | 3 | 3 | 3 | 1 | 1 |
| **Total** | **27** | **27** | **27** | **25** | **20** |

At the boundaries, five pairs differed only in the PLE convolution
history. They reuse two cancelled requests. The first logit row precedes
the drop. The fingerprint samples the buffer after the drop. The
[server](../../../engine/src/program/generate.cpp) disables live reuse
when it drops a window. The next two probes used the saved checkpoint.
The history difference alone cannot establish a read from discarded
state. The four fingerprints omit inactive tails and other buffers.
Identical fingerprints cannot prove full state equality.

After the cap, both live continuations agreed with each other. Each
differed from the same fresh-prefill continuation at **all 248,320
coordinates** of the first target row. The GDN recurrent state, KV data
and completed pooled keys also differed. PLE agreed. This difference
occurred even in the process that never received STOP. The experiment
does not isolate a cause.

For two first rows let $e$ be their largest absolute coordinate difference.
If one row's top-two gap exceeds $2e$, the other row has the same unique
winner. Across the two unequal pairs the largest $e$ was 1.143534 and
the smallest gap was 12.120308, rounded for display. Both directions
passed the strict inequality on all 27 pairs using exact integer
comparisons. This check uses both observed rows. It cannot certify unseen
logits, the next decision or a future state restoration.

## Procedure

The [control protocol](stop_controls.py) used three sequential processes
with greedy decoding and suffix proposals. It fixed the speculative cost
table, disabled CPU prompt sharing, used GPU computation for missed
experts and enabled deterministic mode. All three used the same
four-stream residual mixing setting. Initial requests and repeats preceded
the interventions.

1. The STOP process dropped a deferred two-row window at each of two
   successive boundaries after emitting one token. Both drops were observed.
2. The matched process capped those requests at one token. Both processes
   used the same checkpoint for the boundary tests and branch.
3. The fresh process cleared reuse before each test. A longer request
   accepted one proposal in the same window where all three two-token
   caps accepted zero of one. Concatenating the capped output and the
   subsequent token reproduced that longer output in every process.

There were 28 requests, including six reset controls and one longer
request used for coverage. Seven common cases yield 21 cross-process
pairs. Two repeats within each process add six pairs. The table groups
each pair by its later case. These pairs reuse rows, share a synthetic
prefix and have fixed order. They provide deterministic checks with
no independent sample for a significance test, quality estimate or
reliability rate.

## Offline verification

The public files contain aggregate counts and extrema. Independent
verification of the original measurements requires the private capture.
The following commands use Python 3.12 and the standard library. Run them
here. The first runs synthetic tests without a capture.

~~~sh
python -I -B test_audit_stop_controls.py
python -I -B audit_stop_controls.py --results PRIVATE_DIR --verify stop-controls-summary.json
~~~

To generate a new summary, replace `--verify stop-controls-summary.json`
with `--output NEW_FILE`. The output path must be unused. The audit
checks completion, request metadata, row digests, outputs, fingerprints
and the saved comparisons. It imports no engine or original comparison
code. It decodes finite little-endian binary32 values with Python's
`struct`, converts their exact integer ratios to units of $2^{-149}$,
and counts signed-zero bit differences separately from numerical changes.

Exit **1** with an agreement message and **Strict parity FAIL** reproduces
this result. Exit **2** indicates an incomplete audit, inconsistent inputs
or an unavailable output. Exit **0** requires strict parity. Keep the
capture, its private report and all per-request records local.
