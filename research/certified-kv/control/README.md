# Qwen4 Lite selection, KV transfers and residual mixing

The [GPU records](cuda-results.json) cover synthetic inputs on a GeForce
RTX 5060 Ti and a GeForce RTX 3080 on Windows with CUDA 13.5. Each device
ran the same cases. Neither the measurements nor the proofs establish
an improvement in model quality.

## Paired language check

Run `python pair_language.py check --config FILE` here to validate the
[fixed setup](../../moe-routing/fixed/) and tokenizer. Under a resource
guard use `run --config FILE --exe FILE --results NEW_DIR` to compare
the same GSQ-RCO IQ3_S model and the same input IDs, first with
`STRATA_HP_RESIDUAL=0` and then with `1`. Both arms keep the same
causal selector, PHOTON settings, context, placement and greedy decoder.
There is no draft or prompt reuse. Keep the output directory private.
It includes local paths, device IDs, token IDs, logs and generated text.

The first twelve prompts reuse the [language rubric](../../qwen4-reply-language/).
Score digits, script and sentence form on ten questions and literal
copying on two. Apply two-sided exact McNemar tests with Holm adjustment
over these four outcomes. This is a separate exploratory comparison with
fixed order and synthetic questions. The test assumes exchangeable signs
for discordant pairs. The extra 2,307-token Japanese retrieval prompt
is descriptive only. These checks cannot identify a training defect.

In the [RTX 5060 Ti run](language-results.json), ten of twelve pairs
had identical emitted IDs. The other two changed Japanese wording.
Each arm scored 8/10 for digits, 10/10 for script, 10/10 for one
sentence and 2/2 for copying. No rubric outcome changed within a pair.
All four adjusted p-values were 1. Both arms retrieved the correct code.
The digit rubric checks the last decimal string, so a correct answer
written as 九 can fail it. The sample does not establish equivalence
or support a language benefit. The recorded binary predates the STOP
repair. These runs involved no cancellation or cache resumption.

## STOP, checkpoints and speculative rows

If a STOP drops a deferred window before commit, the QSA indexer
may already have touched the tail of the next page. The server now
invalidates live reuse in that case. A saved checkpoint may precede
the target prefix. The server then rereads the missing inputs.
The [CPU regression](../../../engine/tests/core/serve_stop_bound_test.cpp)
models the indexer tail, including consecutive stops.

Run `python stop_probe.py check --config FILE --exe FILE --sha256 HEX`
to verify inputs. Under a resource guard use `run` with the same flags
and `--results NEW_DIR`. The test requests a trace, issues STOP at
positions 2,051 and 2,052 with a two-row speculative window, and checks
for explicit drops. It compares restarted requests with independent
fresh requests, including all output IDs and the first vocabulary
logits. Later logit vectors are outside this diagnostic. An unobserved
drop cannot count as a pass.

**The first [device run](stop-results.json) failed the exact numeric
comparison.** On an RTX 5060 Ti with the Q4 Lite v0.11.18 executable,
the server reported both deferred drops at 2,051 and 2,052, each with
width two. The second request and the branch resumed at the 2,049
checkpoint. Continuation after the cap resumed at 2,052. All five ID
comparisons agreed. None of the five first-logit hashes agreed across
the two processes. The GDN, KV and pooled-key fingerprints differed
on the branch and continuation, while PLE matched.

The first row already differed before the first STOP, when both
processes started the same 2,051-token prompt without reuse. Within the
first process the capped replay and first request had equal first-row
hashes. The initial run retained hashes only. It can neither measure
the numeric error nor isolate the cause. Do not infer suffix leakage,
bitwise rollback or a verified margin from these observations.

The [formal supplement](https://github.com/zapabob/photon-reset-certificates/tree/7802636f18de3575f20f02e1f3e4045d4c736fcd/extensions/speculative)
states the clean-prefix and side-state assumptions separately. Its
noninterference theorem uses masked reads and append-only writes. A
mutable indexer needs its own restoration rule. A token-match test
cannot establish equality of all hidden state.

### Separating STOP from a change of execution path

The [second protocol](stop_controls.py) fixes GPU computation for missed
experts (`--pcie-frac 1`), disables CPU prompt sharing, sets deterministic
mode and fixes the speculative cost table. It compares three processes.
One sends STOP twice. One ends the same requests with a one-token cap
and reuses the same checkpoint. The third forces fresh prefill before
each test. Initial and repeated requests in each process check how much
the first logits differ before a STOP. A longer fresh continuation tests
whether the two-token cap clipped an otherwise accepted proposal.

With the same GSQ config and engine SHA-256, use a new private directory
for every attempt. Run the device test under the same resource guard.

```text
python stop_controls.py run --config FILE --exe FILE --sha256 HEX --results NEW_DIR
python stop_controls.py replay --results NEW_DIR
```

The replay reads the private binary32 rows without a GPU. It compares
all vocabulary entries of the first target row of each paired request.
It reports bit differences, numerical differences, maximum absolute
error and both top-two gaps. The strict gap test uses integer multiples
of $2^{-149}$. A gap greater than twice the observed maximum error
certifies that comparison retrospectively. A matching winner cannot
override unequal bits or a different committed-state fingerprint.
The comparisons reuse requests and are diagnostic, not independent
trials. They do not bound unobserved rows or provide a future error bound.

**The [three-process control run](STOP_CONTROLS.md) failed strict parity.**
All 27 output pairs matched. First logit rows matched bitwise in 25 pairs,
and all four state fingerprints agreed in 20. The two differing first rows
both involved live continuation versus fresh prefill after a cap. The
difference also appeared without STOP. See the [aggregate](stop-controls-summary.json)
for the phase and process comparisons.

## Does a longer draft help this copy prompt?

On one Windows RTX 3080 (SM 86), all six runs copied the same 64 IDs.
Adding history lookup to the MTP proposal reduced the number of rounds
from 31 to 23. Prefill plus decode took longer on this run. The chain
extends one learned drafter at a time. The PLE n-gram embeddings use
history and do not generate proposals.

| Window source | Rounds | Accepted / proposed | Of those, lookup | Prefill + decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| No proposals | 64 | 0 / 0 | – | 15,353.1 |
| Suffix | 21 | 46 / 53 | 46 / 53 | 15,562.4 |
| DFlash2 | 26 | 38 / 103 | – | 36,680.1 |
| DFlash2 + lookup | 25 | 39 / 109 | 7 / 9 | 16,808.6 |
| MTP | 31 | 33 / 43 | – | 24,107.6 |
| MTP + lookup | 23 | 43 / 54 | 21 / 21 | 29,190.1 |

Use the [recorded input, arguments, IDs and counters](draft-results.json)
in file order with the GSQ-RCO IQ3_S trunk and IQ4_NL PLE. The record
contains the sidecar and executable hashes. Write the input IDs to
`prompt.txt` as comma-separated decimal integers followed by one LF.
Use a fresh process per arm, a private copy of the same ranked
`placement.bin`, and the indicated local files for the path placeholders.
Verify the device name in the engine log. The raw CUDA ordinal on this
machine differed from the management tool's index. The timings exclude
startup. They include first-use graph overhead and concurrent CPU work.
The engine's acceptance counters can include candidates beyond the output
cap. Compare the actual IDs separately. There was one run per arm on
repetitive text. These data support a functional check only and were
excluded from the three-arm expert pilot.

## Which cells can be read?

For each query the causal selector returns ordered cell IDs below its
own visible length. The width is at most 2,051. During streamed prefill,
with `STRATA_HP_LIGHTCONE=1` (the default on the Q4 CUDA path), the
engine copies the union of the **old complete pages** named by these
IDs, once each per chunk. The selector sees index keys and can examine
the whole causal prefix. The union concerns KV payload, not index reads.
A page contains four cells. Two queries in a chunk may select different
cells on the same page. Transferring a page gives neither query permission
to read extra cells.

An append that starts partway through a page must first preserve the
older cells in that page for **each KV head**, even if a subsequent
query omits them. New cells still write back to the authoritative host
copy. Decode resolves missing selected pages into device slots. A resident
page can survive a call which did not use it. Thus this policy bounds
attention reads and the selected historical refill, without imposing
the same restriction on writes, snapshots or the contents of all VRAM.

Single-step decode uses the verifier's PHOTON scorer with
`STRATA_PHOTON_KV=1` and `STRATA_PHOTON_ROUTER_EPS=0`. It recomputes
bounds from live pooled keys. At 131,072 cells it needs 2,267,136 bytes.
The K gather area alone has 2,100,224 bytes. Adjacent K and V regions
provide 4,200,448 bytes before gather. If eligibility or workspace
checks fail, the ordinary scorer can visit all blocks. Both use the
same cell-weighted top-k. Prefill, tree and verification paths can
also use full scoring. A branch message alone cannot prove pruning.
The older static-key benchmark has room for 513 candidate blocks per
chunk, separately from its 512-entry temporal seed.

On each card 16,408 selected IDs matched the full scorer and the
independent expectations across eight rows. Five rows had skipped
scores, including a change of pooled keys at the same length. The
all-tie case checks tie ordering. The four page-boundary cases changed
6,336 expected boundary bytes and 67,584 expected bytes on complete
pages. Three real resolver calls recorded 1,027 misses and three
evictions. These byte counts describe buffer contents. They do not
measure bus traffic.

## Which trajectory is the reference?

The normal residual path keeps `STRATA_HP_RESIDUAL` unset or `0`.
With `STRATA_HP_RESIDUAL=1`, before each supported trunk FFN write,
the four 2,048-wide streams of one token mix with diagonal 1021/1024
and off-diagonal 1/1024. The learned gates and GGUF files are untouched.
Attention, the new FFN injection, steering and later layers can still
change the output. A token certificate must use a reference trajectory
with the **same** switch, unless it separately bounds this intervention.

In exact arithmetic the matrix preserves the sum and multiplies each
pairwise difference by 255/256. A common injection can grow without
bound. The [Lean and Coq statements](https://github.com/zapabob/photon-reset-certificates/tree/baa52f25fbd46be8525283d712188379c01f4069/extensions/residual-mix)
include this counterexample. Their locality lemma assumes that the
injection already respects the allowed dependencies. On each GPU the
disabled test changed zero of 40,960 elements. All enabled elements
matched the independent oracle for the selected inputs. General
floating-point rounding is outside the exact statements.

## Recheck

Run `python -I -B test_control.py` in this directory with a C++17
compiler on PATH. On Windows use a Visual Studio x64 developer prompt.
For GPU tests build the Q4 Lite CUDA target first. Compile the two
`.cu` tests separately with the same include paths, generated geometry,
CUDA architectures and compile definitions as `kv_stream.cu`, including
`STRATA_Q4_OPT=1`. In the engine link command replace the program object
with the corresponding test object and give each test a separate output.
Use an isolated build directory. Set the device index to match the local
order. The programs exit with a failure on any mismatch, including in
release builds.

```powershell
$env:STRATA_HP_LIGHTCONE = '1'
$env:STRATA_PHOTON_KV = '1'
$env:STRATA_PHOTON_ROUTER_EPS = '0'
foreach ($card in 0,1) {
    foreach ($mode in '0','1') {
        $env:STRATA_HP_RESIDUAL = $mode
        .\control_cuda.exe --device $card
        if ($LASTEXITCODE) { throw 'transfer or residual check failed' }
    }
    .\selection_cuda.exe --device $card
    if ($LASTEXITCODE) { throw 'selection check failed' }
}
```
