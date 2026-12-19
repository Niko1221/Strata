# Qwen4Exp Oracle Trace

## Status

Experimental upstream contribution based on `Niko1221/Strata:main`. The opt-in writer, verifier staging, accepted-row publication, and trace inspector are implemented in this branch.

## Goal

Add opt-in observability for Qwen4Exp native verifier execution. The trace records verifier-side hidden activations and selected expert IDs for rows accepted by the verifier, without changing default inference behavior.

The binary format is `Q4EXORC1` (version 1). The writer is enabled only when `STRATA_QWEN4_ORACLE_TRACE` is set.

## Implementation scope

- Capture verifier rows in `Verifier::run()`, after the layer ring/load fence and before the expert-pool callback.
- Preserve global row offsets when verifier work is split into groups.
- Retain each row's actual position, including tree depth, and publish only rows accepted by successful linear or tree commits.
- Restrict capture to Qwen4Exp and a single-stage verifier covering the full layer range.
- Exclude slot-row/batch, pipelined, multi-GPU, and layer-split paths.
- Avoid additional GPU synchronization; default behavior remains opt-in.
- The inspector supports both `Q4EXORC1` and the existing `HY4ORCL1` format.

## Validation

Validated on an MSI Thin 15 with an RTX 3050 Laptop (4 GiB, sm_86), against the branch implementation before the final redundant-reset cleanup:

- `cmake --preset cuda-compile` and `cmake --build --preset cuda-compile --parallel 2`: successful configure and link, 145/145 build steps.
- `cmake --preset cpu-check-native` and `cmake --build --preset cpu-check-native --parallel 2`: successful build, 587/587 build steps.
- `ctest --test-dir build/cpu-check-native --output-on-failure`: 246/246 passed; 10 tests were skipped by the preset/configuration.

The final cleanup only removes a redundant early staging reset; the remaining reset runs after verifier-window validation. The exact final head should receive an incremental rebuild before merge.

A separate real Qwen4Exp native-pack smoke test on the fork implementation produced 80 valid records across 40 blocks (two positions, 49–50; embedding width 2048; 256 experts; top-k 8; 659,228 bytes). The inspector reported zero invalid expert IDs and zero non-finite features. This is supporting experimental evidence for the capture design, not an upstream-port runtime test. The run did not exercise accepted speculative drafts.

## Not yet validated

- Runtime capture smoke test on this upstream branch.
- A dedicated CPU unit test for writer serialization.
- Tree-commit and accepted-draft runtime coverage on a compatible Qwen4Exp setup.
