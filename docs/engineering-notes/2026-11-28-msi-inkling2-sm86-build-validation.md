# MSI validation note: Inkling-2-Mini GSQ-RCO CUDA build on sm_86

> Build-only diagnostic from 2026-11-28. This is not an inference benchmark and does not establish that the GGUF model runs successfully.

## Environment

- Host: MSI Thin 15 B12UC, Linux.
- GPU: NVIDIA RTX 3050 Laptop, 4 GiB, compute capability 8.6 (sm_86).
- NVIDIA driver: 580.178.04; CUDA driver 13.0.
- Model under investigation: Inkling-2-Mini GSQ-RCO IQ2_S GGUF.
- Engine family: `inkling2_loop`.

## Findings

1. Invoking the general `strata` executable (terminal 0.1.69) with this `inkling2_loop` model returned exit code 2 and rejected the family before model/PLE loading or generation. This was an executable-selection error, not evidence of a CUDA or model failure: Inkling-2 uses the separate `strata-inkling` engine.
2. The dedicated `strata-inkling` target was then built from commit `5dde3a62a6a9a3b37b43f8383e95196e4b4867bb`, with CUDA enabled and target architecture sm_86.
3. The build completed all 27/27 steps, linked the CUDA target, and exited with code 0. Compiler warnings involving `fscanf` were observed.

## Validation status

**Passed**
- Dedicated Inkling CUDA target compiled and linked for sm_86.
- Build process exit code 0 (27/27 build steps).

**Not run**
- Loading the IQ2_S GGUF with the newly built binary.
- PLE loading, prompt prefill, token generation, or answer-quality checks.
- Performance measurements or repeated runs.

## Interpretation

This note records a successful build bring-up on a 4 GiB sm_86 laptop GPU. It must not be described as a successful model inference or a runtime compatibility result. The important operational distinction is to use the dedicated `strata-inkling` executable for `inkling2_loop`, not the general `strata` executable.

No model weights, GGUF, executable, or local build artifacts are included.
