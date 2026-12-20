# The Muse-Glimmer tiered-execution protocol

Date: 2026-12-19 - the protocol of `engine/src/muse_glimmer` (the planner `placement.hpp`, the CUDA
integration `muse_glimmer_gpu.cu`, the runner `muse_glimmer_main.cpp`).

## What it is

Muse-Glimmer 1.5 30B is dense: every weight matrix is read once per token.  On a card smaller than
the file the runner spreads the matrices over the memory tiers and streams what is not resident,
so the model runs instead of failing to allocate.  The protocol is opt-in: without a placement
flag every matrix stays resident, exactly as before.

## The tier order

The planner (`plan_matrix_placement`) fills the tiers in this order; VRAM is unbounded by default
(everything resident is the default path).

| # | Tier | What it holds | How the forward reads it |
|---|------|---------------|--------------------------|
| 1 | VRAM (`Tier::kVram`) | the matrix as GGUF blocks (or F32) on the card | directly - no copy |
| 2 | pinned RAM (`Tier::kRamPinned`) | a DMA-reachable host copy | staged to VRAM per use |
| 3 | RAM (`Tier::kRam`) | a pageable host copy | staged to VRAM per use (slower copies) |
| 4 | NVMe spill (`Tier::kNvme`) | a range of a spill file, indexed by 64-bit offsets | read into a pinned buffer, then staged |
| 5 | CPU host compute | the conceptual last resort: the GEMV from the RAM copy on the CPU | **not a tier this round**: when no tier has room the plan reports `fits = false` and the runner refuses, rather than silently moving a matrix to host compute |

The order is the fill order for equal-sized matrices; within a tier the planner assigns byte
offsets.  The planner sorts the matrices largest first (first-fit decreasing), so the fast tiers
end with as few unusable holes as they can; equal sizes keep the layout table's order, which makes
the plan deterministic.

## Flags (the runner)

| Flag | Budget it fills |
|------|-----------------|
| `--vram-budget-mib N` | the weights' VRAM (default: the card's free memory minus the reserve) |
| `--reserve-mib N` | kept free beside the weights (default 1024 when a placement is asked for) |
| `--ram-budget-mib N` | host RAM for streamed matrices: a quarter pinned (at most 2 GiB), the rest pageable |
| `--nvme-dir DIR` | the overflow spill file, capped by the folder's free space |
| `--print-placement` | print the decision table and exit 0 without serving |

`--device/--gpus N` chooses the card; the placement flags are read by the CUDA backend only and the
CPU reference ignores them (it keeps the model in host memory).

## The cost model

`tier_ms_per_gib` prices one GiB of a tier in milliseconds, with the anchors of the NemoChonk
planner's cost model (measured assumptions, re-measurable in one place):

- VRAM: 0 (resident)
- pinned RAM: 1000 / 25 GB/s = 40 ms
- RAM: 40 x 1.5 = 60 ms (pageable copies are slower)
- NVMe: max(1000 / 6 GB/s, the PCIe copy) = 166.7 ms (the read overlaps the copy)

The plan's `ms_per_token` is the sum over the matrices of their tier's cost: the estimate of one
token when everything is streamed once.  It is a comparison figure, not a promise.

## The staging invariants

Two staging slots on the card, the copies on their own non-blocking stream, one tensor ahead of
the compute:

1. Every streamed matrix has one `ready` event; a prefetch copies it into its slot and records the
   event on the copy stream.
2. A slot has an occupant: the tensor whose bytes it holds, until that tensor is used and done.
   A prefetch takes only a free slot (no occupant); while both slots hold tensors not yet used, the
   prefetch is deferred, its cursor staying on that tensor.  This is the invariant the first
   version missed - the prefetch cursor can run ahead of the use cursor when the tensors in
   between are resident, and stealing a slot from an unconsumed tensor made the same request
   answer differently - and it is what the stage verification (below) proved.
3. Both edges of the hand-off are waited on by the host: the copy does not start before the
   kernel that read the slot's last contents finished, and the kernel does not start before the
   copy is done.  Event waits queued on the legacy default stream proved unreliable in practice.
   The copy still overlaps the previous kernel.
4. The NVMe tier reads the spill file into a pinned buffer per slot, and a slot's read buffer is
   reused only after its DMA-done event.
5. The prefetch order is the forward's use order (embedding, then each layer's q/k/v/gate/output,
   gate/up/down, then the output projection); `prefetch_next` walks it and skips resident tensors.
6. The two slots' size is the largest streamed matrix; it is taken out of the weights' VRAM budget
   by a fixpoint, so staging never eats the plan's memory.
7. The spill file is written once at load (the seek index is a 64-bit offset per matrix), read
   through one stream, and removed at the end.

Diagnostics: `STRATA_MUSE_GLIMMER_VERIFY_STAGE=1` reads every staged slot back and compares it with
its source (naming the tensor when the bytes differ), `STRATA_MUSE_GLIMMER_DUMP=<dir>` writes every
layer's hidden state (step and layer), and `STRATA_MUSE_GLIMMER_STAGE_SYNC=1` serializes the staging.

## The decision table

`placement_table` prints one row per tier - matrices, bytes, ms/GiB, modeled ms a token - then the
total.  Example, the synthetic 20 GB model (the published geometry's matrices at Q5_K's block size,
12 GiB VRAM / 2 GiB pinned / 16 GiB RAM / 100 GiB NVMe):

```
tier        matrices       bytes   ms/GiB   ms/token
VRAM            304   12.00 GiB     0.00       0.00
RAM pinned      115    2.00 GiB    40.00      80.00
RAM             312    3.83 GiB    60.00     230.10
NVMe              0         0 B   166.67       0.00
total                      17.83 GiB                310.10
```

## The exactness contract

Bit-exact (checked):

- the weights are the file's bytes in every tier - the spill index and the host copies are byte copies of the same GGUF blocks (a wrong offset or a stale buffer showed up as nondeterministic logits in the parity test, and the test is stable now);
- the same kernels compute a staged matrix and a resident one (`iq_mmvq` with the same q8_1 block), so the tier a matrix lands in changes only timing;
- the planner is deterministic: the same budgets give the same table;
- the F32 reference path on the GPU against the CPU reference: worst relative logit difference 2.74e-09 (RTX 5060 Ti, sm_120), 2.79e-09 (RTX 3080, sm_86).

Tolerance-bounded (by design, not by a bug):

- a quantized matrix's dot on the GPU uses **q8_1 activations** (8-bit) while the CPU reference dequantizes the weights fully and dots in float with double accumulation; the two are not the same arithmetic.  On the tiny Q8_0/Q5_K fixture the worst relative logit difference is 0.00303 on both cards, resident and tiered alike.
- an **F16** weight matrix (the MoE-4 expertifier writes its experts as F16) is re-quantized to **Q8_0** on load: `iq_mmvq` has no F16 kernel, and Q8_0 keeps an 8-bit mantissa per 32 values at half the bytes.  The CPU reference still reads the file's F16 exactly, so a GPU answer against it carries that extra quantization too - said in the runner's documentation, not hidden.
- On a real 52-layer model the difference compounds, so a greedy token can flip where the top two logits are near-tied; the CPU reference is the exactness check of the math, the CUDA path the one that runs the real file.  The divergence investigation of the Q4_K model (CPU vs CUDA first token) is recorded in `_docs/2026-12-19_muse-glimmer-engine_SubQ.md`.

## Limits

- One request at a time; no session reuse (the serve loop resets the KV per request).
- The staging is a reference implementation: one tensor ahead, one stream, no overlap across the attention/FFN boundaries beyond the order above.
- The real Q5_K_M file has not been run here (no complete download).
