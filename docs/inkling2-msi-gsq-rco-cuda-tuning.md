# Inkling-2-Mini GSQ-RCO: MSI CUDA tuning

> **Port status (2026-11-28):** The measurements below were collected on the earlier experimental branch, not on this upstream-main port. The current code port starts from upstream Strata commit `8db8753d55850a1e36cf61db19faf8f08fa90f30`. Re-run the guarded sweep and semantic generation test on the exact PR head before treating this port as validated. Historical MSI evidence is retained below and is not represented as a pass for the new revision.

## Historical predecessor-branch evidence (not current PR validation)

Target artifact: `Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf`

Expected SHA-256:

```text
3a94bfe6e8f2741a438c0356fdc6a96ced55d453c3215e7b10a7bedcc470bd26
```

On the predecessor experimental branch, the MSI RTX 3050 (sm_86) passed CUDA selfcheck and a 16-token CUDA benchmark with opt-in CPU-preferred Unified Memory. That historical run observed approximately 0.3 prompt tokens/s and 1.0 decode tokens/s, with 424 experts on the GPU and 2,648 in host RAM. These figures are retained as historical evidence only; they do not validate the current PR head.

## Opt-in behavior in the CUDA port

- `STRATA_INK_MANAGED_TRUNK=1` requests a CPU-preferred CUDA Unified Memory allocation for the trunk. It requires managed memory and concurrent managed access on the selected GPU. CPU-preferred is a placement hint, not a hard residency or VRAM cap: CUDA may migrate pages to the accessing GPU when a direct mapping cannot be established. `cudaMemAdviseSetAccessedBy` establishes a GPU mapping where possible; it does not pin the pages in host RAM.
- This port deliberately rejects the managed-trunk option with layer split or dual-GPU execution; those paths need separate multi-GPU placement and validation.
- With the variable unset, the existing `cudaMalloc` + host-to-device copy path remains unchanged.
- For cold experts, pageable host arenas select CPU compute automatically; pinned arenas retain the launch probe. `STRATA_INK_EXACT=1` forces GPU copy-in for comparison.

## Why the first benchmark is not an optimized baseline

The first run omitted `--ctx`. The engine therefore retained its large default context (about 31,744 effective tokens) and reserved substantial KV capacity even though the benchmark only used a 32-token prompt and generated 16 tokens. For short benchmark workloads, explicitly bound context to the workload. This does not change model weights or quantization.

The host expert arena was 11.86 GB while only 7.3 GB of RAM was available. The pinning policy correctly declined to pin the full arena and selected pageable RAM plus a pinned bounce ring. Consequently the exact cold-expert lane cannot use its pinned-arena CUDA Graph staging and falls back to eager transfer. Do not force `STRATA_INK_PIN_GB` high enough to pin the entire arena on a 14 GiB machine.

The initial short launch probe measured the CPU lane at 1,021.7 ms/token and the GPU copy-in lane at 839.7 ms/token, so it selected exact GPU copy-in. That probe did not predict end-to-end performance for the pageable-bounce workload. A subsequent controlled A/B on the same predecessor branch (ctx=256, prompt=8, gen=8, workers=8, KV FP16) measured:

| Lane | Prefill | Decode | Decode time |
|---|---:|---:|---:|
| GPU exact, pageable/bounce | 0.4 ppts | 0.3 tok/s | 29.24 s |
| CPU cold, pageable/bounce | 0.8 ppts | 1.1 tok/s | 7.51 s |
| Automatic CPU, pageable/bounce | 0.7 ppts | 0.9 tok/s | 9.31 s |

The controlled run showed CPU cold at about 3.7x the decode throughput of exact GPU copy-in for this specific pageable-bounce setup. The automatic run selected CPU and completed successfully. This is the evidence behind the pageable-arena heuristic; it does not establish that CPU wins for pinned arenas or other hardware. All these measurements are historical predecessor-branch evidence, not validation of the current PR head.

## Controlled MSI A/B sweep

Build `strata-inkling` from the CUDA branch, then run:

```bash
bash terminal/tools/inkling_cuda_msi_sweep.sh \
  "$HOME/strata-pr7449-cuda-validation-20261129/engine/build/cuda-compile/strata" \
  "$HOME/models/inkling-2-mini-gsq-rco/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
```

The script:

- verifies the exact original GGUF SHA-256 and refuses a different file;
- requires at least 12 GiB `MemAvailable` before starting either lane. The 11.86 GB host expert arena is not the full peak: trunk staging, temporary buffers, runtime and the OS also need RAM. There is deliberately no override for this guard; if the MSI cannot meet it, do not lower the threshold to force a run; redesign the host-expert storage path first;
- runs sequentially, never concurrently;
- compares `STRATA_INK_EXACT=1` (GPU copy-in) with `STRATA_INK_EXACT=0` (CPU cold experts);
- fixes prompt=8, generation=8, context=256, KV=FP16 and worker pool=8;
- records the binary version, GPU/RAM state, benchmark output and exit codes;
- does not modify the GGUF, install packages, change swap, or alter system settings.

Output is written to a timestamped directory under `$HOME`. The prompt tokens in `--bench` are synthetic deterministic IDs, so this sweep measures throughput only; it is not a semantic-quality test.

For a separate CPU worker-count comparison, rerun with a larger seventh argument (for example 4, 8 or 12) while retaining the same context and prompt/gen values. Compare only runs made with the same lane and workload.

## Interpretation

- Compare prefill and decode separately; they exercise different execution paths.
- Pageable host arenas automatically select CPU cold-expert compute; pinned arenas retain the launch probe. Use `STRATA_INK_EXACT=1` to force GPU copy-in for an A/B comparison.
- The `cold lane config` line reports whether the host arena is pinned or pageable+bounce, whether exact CUDA Graph staging is enabled or eager, and the worker count.
- Treat CPU-preferred Unified Memory as a migration policy hint, not proof that the full trunk remains outside VRAM. Check actual device-memory use during the run; CUDA documents that preferred location does not prevent migration when direct mapping is unavailable.
- A lower `--ctx` is a workload bound, not a model-context capability claim.
- Do not increase pinning limits on this MSI without fresh RAM-availability evidence.
