# Qwen4 Lite verify windows

The [Qwen4 Lite](QWEN4_35B.md) engine has two independent experimental
settings. Both default to off. Set either variable to exactly `1` in the
environment of the native process before starting it. Keep your usual model,
`--spec` and drafter arguments. To return to the defaults, unset the variables
and restart the process.

## Phase 1C · Prepare CUDA graphs

`STRATA_Q4_PRECAPTURE=1` asks the Q4 Lite CUDA build to record the eligible
verify and commit graphs before decoding. The server normally prepares each
stage before `READY` and checks again after prefill. If prefill borrows the
output head, preparation waits for its return. The CLI prepares after prefill.
Capture does not replay a token. It may use extra VRAM. Batch layouts,
pipelined windows, remote experts, bit-plane heads and loop adapters keep
the usual policy. When elastic KV growth can evict experts during a server
request, both switches stay inactive. The graph family and the fraction of
resident experts can change after preparation.

Check stderr for `linear=` and `status=ready`. A capture that runs out of
VRAM reports `status=fallback` and leaves first-use capture available.
`decode_instantiations` counts verifier graph instantiations during decode.
Check this value on each run, including after a change in context size.

## Phase 2 · Adapt the verify width

`STRATA_SPEC_ADAPT=1` applies to greedy, linear generation in the CLI and
serial `--serve`, including a two-GPU layer split. Batch, pipeline, sampled
or probabilistic proposals, tree decoding and forced diagnostic runs keep
their existing rules. An inactive controller prints its reason on stderr.

The controller starts each request with at most two rows. Width `T` includes
the anchor, so a width of four tests at most three draft tokens. The configured
width and the existing proposal and context limits still apply.

| Expert placement | Additional width ceiling |
| --- | --- |
| All experts resident | None |
| At least half resident, every offloaded stage measured at 12 GB/s or faster | 4 |
| Lower or unknown coverage, or a slow or unmeasured offload link | 2 |

The existing draft policy considers a configured suffix match against a
single anchor first. DFlash2 can skip a draft when the suffix wins. MTP
proposals require full expert residency on the card that holds MTP.
An explicit `--mtp` can still reserve memory during loading. Omit it for
a suffix-only run.

### What the controller can see

Feedback stays inside the causal light cone. After a successful commit, the
controller uses the accepted draft count `K` and at most the first mismatch.
The sample is `K / min(T - 1, K + 1)`. The controller never reads tentative
KV or QSA data. It leaves HP light-cone selection, token acceptance, STOP
handling and rollback in the verifier's existing paths. Prompt rows, dropped
windows and truncated endings do not train it.

The first sample seeds an integer moving average on a scale of 0 to 4096.
Each later sample has half the weight. Below 2048 the controller pauses
drafts for 8 committed anchors, then allows a one-draft probe. Repeated
failures extend the pause to 16, 32 and then 64 anchors. At 3072 or higher
the controller allows the full placement ceiling. Anchor-only rounds do
not lower the average.

On stderr, `resident`, `offload_MBps`, `max_T` and `mtp_allowed` describe
the placement decision. The summary reports `observations`, `ema_q12`,
`paused`, `probes` and `next_T`. Compare emitted token IDs and decode rates
against the same prompt and settings with both switches off.

## SSD-backed n-gram rows

Keep the original GGUF on SSD and use `--ple-io mmap`. For a compatible
40-layer Q4 Lite model, `STRATA_Q4_VERIFY_PLE_COMPACT=1` stages the 16
selected IQ4_NL rows for each verify input as 1,152 bytes and decodes them
on the GPU. Check stderr for `mapped IQ4_NL, 1152 bytes/token`. This third
switch is independent and defaults to off. The file remains read-only.
Windows can cache pages it reads. The transfer size describes the row
payload, not total PCIe traffic or disk reads.

The causal mask still applies at each position. Draft rows can use only
earlier draft tokens and the known context. The controller never learns
from tokens after the first mismatch. Keep light-cone selection, PHOTON KV
and residual mixing fixed when comparing arms. These controls do not
guarantee bit-identical logits across batched and serial kernels.

For long contexts, distinguish the final KV selection from the work used
to find it. PHOTON builds shared coarse summaries up to the last row in a
window. A boundary such as 5,119 to 5,120 cells can extend the last group
for an earlier query. Its cutoff uses complete groups for that query and
the final scan excludes later blocks. A shared upper bound can still
change which groups the intermediate scan visits. Equivalence of the
pruning decisions to an exhaustive search relies on conservative bounds.
The short tests do not establish this for every floating-point input.

## CPU check

From the repository root in a Visual Studio Developer Command Prompt, run

```bat
cl /nologo /std:c++17 /EHsc /O2 /Iengine\include engine\tests\spec\adaptive_window_test.cpp /Fo"%TEMP%\adaptive_window_test.obj" /Fe"%TEMP%\adaptive_window_test.exe"
"%TEMP%\adaptive_window_test.exe"
```

With `STRATA_BUILD_TESTS=ON`, the CTest name is `adaptive_window_test`.
This test covers the integer policy. Token parity, graph capture and speed
need separate model runs.
