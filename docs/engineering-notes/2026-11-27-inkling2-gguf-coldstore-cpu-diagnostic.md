# Inkling-2-Mini GGUF ColdStore: CPU adapter diagnostic

> Diagnostic note from 2026-11-27. This records source-level findings and a proposed boundary fix; no current-upstream build or runtime validation was completed.

## Scope

The investigation targeted Inkling-2-Mini GSQ-RCO GGUF handling in the CPU backend and whether the native `.strata` ColdStore physical-file-offset path could safely be reused for GGUF and safetensors.

## Observations

- The CPU backend's `read_expert_body()` path reads the exact `body_bytes` span exposed by the model reader's section-4 representation.
- For `GGUF_RAW`, the adapter uses a `GgufExpertHeader`; the expert payload begins after that header, and the down projection is addressed through `dn_offset`.
- Those adapter representations/offsets are not equivalent to physical file offsets in a native `.strata` artifact.
- The diagnostic found that a ColdStore descriptor derived from `model.rd.header().sections[4].file_offset` is meaningful only for native `.strata` layout. Applying it indiscriminately to GGUF or safetensors risks reading unrelated bytes rather than the adapter-produced expert body.
- The safe source boundary identified by the investigation was to gate the physical-offset ColdStore path on `model.is_native_strata()` and retain adapter-backed reads/preloading for non-native sources.

## Related upstream work

This finding is related to upstream [PR #7552](https://github.com/Niko1221/Strata/pull/7552), which introduces adapter-backed bounded cold-expert storage for eligible GGUF_RAW experts on the CUDA path. This note focuses on the CPU backend's source-layout boundary and is not a replacement for that implementation.

## Work performed and status

- A diagnostic branch was created and the CPU reader/adapter paths were inspected.
- A proposed native-only ColdStore gate and focused tests were developed in a historical branch based on upstream commit `8db8753d55850a1e36cf61db19faf8f08fa90f30`.
- The historical branch is stale relative to current upstream main.
- No current-main rebase, compile, test execution, or end-to-end inference validation was completed.

**Passed:** source-level path inspection and identification of the native-file-offset versus adapter-body distinction.

**Not run:** current-main compilation, unit-test execution, GGUF inference, safetensors inference, and runtime correctness/performance validation.

## Interpretation

This is a diagnostic hypothesis supported by source inspection, not a validated code fix. The proposed change should be rebased and tested against current main before any engine behavior change is merged. It is published separately from performance reports to avoid presenting it as a benchmark.
