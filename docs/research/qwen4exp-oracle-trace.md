# Qwen4Exp Oracle Trace

## Status

Draft implementation on a branch based on upstream main. The capture path and writer have been ported into the fork branch, including the per-invocation reset hook in `Verifier::run()` (added after review found the initial port had not wired it). This upstream-based port has not yet been compiled or tested.

## Goal

Add opt-in observability for Qwen4Exp native verifier execution. The trace records the verifier-side hidden activations and selected expert IDs needed by an external oracle-analysis workflow, without changing default inference behavior.

The proposed binary format is `Q4EXORC1` (version 1). The writer is enabled only when `STRATA_QWEN4_ORACLE_TRACE` is set.

## Experimental evidence

A real native-pack run was completed on an RTX 3050 Laptop (4 GiB, sm_86) with Qwen4-35B-A3B:

- 80 trace records across all 40 transformer blocks (2 records per block).
- Positions 49–50.
- Embedding width 2048, 256 experts, top-k 8.
- Trace size: 659,228 bytes.
- The trace inspector reported `valid: true`, zero invalid expert IDs, and zero non-finite feature values.

This validates the downstream native-verifier capture path. It does not claim that draft-token acceptance was exercised: the run reported zero accepted drafts.

## Proposed upstream implementation

- Add a dedicated Qwen4 Oracle Trace writer and keep it opt-in.
- Stage verifier rows inside `Verifier::run()`, after the ring/fence makes host buffers valid and before the expert-pool callback.
- Preserve global row offsets when verifier work is split into groups.
- Publish only rows accepted by the successful linear commit or tree commit; for tree commits, use the accepted path indices and retain each row's actual position.
- Restrict the initial implementation to Qwen4Exp and a single-stage verifier covering the full layer range.
- Do not instrument slot-row/batch, pipelined, multi-GPU, or layer-split paths in this initial change.
- Avoid additional GPU synchronization and keep the default execution path unchanged.

## Validation plan

1. Add CPU tests for the trace writer and Q4EXORC1 serialization.
2. Build and run the relevant upstream tests.
3. Review linear and tree commit publication, including retry/stall behavior and grouped verifier rows.
4. Run a compatible native Qwen4Exp smoke test when upstream integration is ready.

The implementation is now present in this branch. Build/test results and any fixes will be added after validation.