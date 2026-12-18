# Strata engine architecture

This guide explains how Strata separates runtime policy, typed memory and operation contracts, backend providers, multi-request batch state, speculative decoding, and hybrid chunked prefill. It is for engine contributors working on new model families, GPU backends, or exact execution paths.

For a user-friendly overview of VRAM, RAM, and SSD placement, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md). For runtime flags, API details, and measured release numbers, see [DETAILS.md](DETAILS.md).

> **On this page:** [Scope and rollout status](#scope-and-rollout-status) · [Before vs after seams](#before-vs-after-architecture-and-seam-boundary) · [Policy and provider flow](#implemented-runtime-policy-and-backend-provider-flow) · [Prepared MoE dispatch](#prepare_moe-to-preparedmoeblock-kernel-dispatch-seam) · [Multi-model and multi-backend layering](#north-star-multi-model-and-multi-backend-layering) · [Shared vs private batch state](#shared-immutable-prefix-vs-private-per-request-state-and-batch-execution-planner) · [Speculative decode boundary](#speculative-decode-pipeline-and-cross-backend-hardware-boundary) · [Hybrid chunked prefill](#end-to-end-hybrid-chunked-prefill-execution-pipeline) · [Numerical contracts](#numerical-contracts-and-compatibility-rules) · [Where to read next](#where-to-read-next)

---

## Scope and rollout status

This architecture is being introduced incrementally on top of `v0.2.34` (base revision `eb6613fa6`, engine `0.1.84`) under scope agreement issue [#10176](https://github.com/Niko1221/Strata/issues/10176). Every stage keeps default engine behavior byte-identical until measured hardware results justify promoting a switch. This page makes no performance claims; hardware measurements live in benchmark reports ([COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md)) and in each pull request's before/after receipts.

| Stage | Status | What lands at this stage |
| --- | --- | --- |
| **Base (`eb6613fa6`)** | Shipped in `v0.2.34` | Legacy orchestrators (`generate.cpp`, `prefill.cpp`, `verify.cpp`, `mtp.cpp`) with direct `getenv()` reads and inline backend preprocessor guards across CUDA, HIP, SYCL, and Metal. |
| **PR 1 ([#10180](https://github.com/Niko1221/Strata/pull/10180))** | Draft PR open (byte-identical default) | Pure-C++17/20 portable seam headers (`execution/`, `memory/`, `operations/`, `scheduler/`, `program/runtime_config.hpp`, `spec/{linear_draft_plan,draft_ledger,draft_scores}.hpp`), header-only CUDA provider contracts (`src/backends/cuda/{startup,provider,dense,prepared_moe,paired_q8,schedule_scope}.hpp`), and GPU-free CPU CTest targets. |
| **Follow-up PRs 2 through 8 ([#10176](https://github.com/Niko1221/Strata/issues/10176))** | Planned / Draft stack (opt-in, default off) | Typed `memory::KvFormat` propagation (PR 2); `src/backends/cuda/runtime.hpp` (`DeviceProviders`) and opt-in `Bitwise exact (0-ULP)` wide dense/MoE decode kernels (PR 3); batch execution planner, direct-slot admission, and checkpoint CoW (PR 4); pooled CoW indexer, `DraftController`, `DraftAdapter`, and CPU span/resume proposers (PR 5); opt-in `Bitwise exact (0-ULP)` prefill, selector, and schedule wiring (PRs 6 and 7); settings registration and permanent architecture docs (PR 8). |
| **North-Star target** | Post-signoff architectural direction | `EngineBuilder`, family extraction under `models/<family>/` (starting with `models/qwen4/` after scope sign-off and once PRs 1 through 8 establish the `operations/` and `backends/` seams), non-CUDA backend providers (`src/backends/{hip,metal,sycl}/`), and prepared operation providers beyond MoE. |

---

## Before vs after architecture and seam boundary

On `eb6613fa6`, startup policy, memory-format checks, and backend guards are spread across large orchestrator files: `engine/src/` and `engine/include/` contain 2,834 lines calling `getenv(` (475 in `generate.cpp`, 163 in `prefill.cpp`, 92 in `verify.cpp`, 36 in `mtp.cpp`), and `engine/src/{core,prefill,program}/` contain 505 lines referencing `STRATA_USE_HIP`, `STRATA_GPU_METAL`, or `STRATA_USE_SYCL`.

### Before (`eb6613fa6`: coupled orchestrators, scattered env reads, inline backend `#ifdef`s)

```text
  CLI args + process env (2,834 getenv() lines; defaults mutate env mid-startup)
             |
             +-----------------------+------------------------+
             v                       v                        v
  +---------------------+  +--------------------+  +---------------------+
  |  generate.cpp       |  |  prefill.cpp       |  |  verify.cpp /       |
  |  (33.8K LOC)        |  |  (12.1K LOC)       |  |  mtp.cpp (13.1K)    |
  |  475 getenv()       |  |  163 getenv()      |  |  128 getenv()       |
  |  #ifdef HIP/METAL/  |  |  #ifdef HIP/METAL/ |  |  #ifdef HIP/METAL/  |
  |  SYCL + raw kv flags|  |  SYCL + inline ISA |  |  SYCL + graph rules |
  +----------+----------+  +---------+----------+  +----------+----------+
             |                       |                        |
             +-----------------------+------------------------+
                                     v
           CUDA / HIP / SYCL / Metal kernels (policy + launch intertwined;
           hard to unit-test eligibility, budgets, or drift contracts on CPU)
```

### After (PR 1 `#10180` seam foundation + incremental provider wiring in `#10176`)

PR 1 introduces the immutable startup snapshot, pure-C++ seam headers (zero GPU headers), and header-only CUDA provider contracts. Legacy orchestrators migrate call sites incrementally across follow-up PRs 2 through 7 rather than in a single rewrite.

```text
  Process env (snapshotted at startup) + CLI flags + DeviceLimits snapshot
                                     |
                                     v
  +----------------------------------------------------------------------+
  |  program/runtime_config.hpp  (immutable snapshot, fail-closed parse) |
  +----------------------------------+-----------------------------------+
                                     | resolve() + validate()
                                     v
  +----------------------------------------------------------------------+
  |  Backend-Neutral Pure-C++17/20 Seam Headers (0 GPU headers, CTest)   |
  |                                                                      |
  |  execution/   capabilities.hpp, numerical_contract.hpp,              |
  |               plan.hpp, runtime_policy.hpp                   [PR 1]  |
  |  memory/      kv_format.hpp (KvFormat: Int8/Fp16/Bf16),              |
  |               placement.hpp (Placement, PlacementPolicy)     [PR 1]  |
  |  operations/  moe_block.hpp (Geometry, SharedExpert,                 |
  |               MoEBlockDesc), prefill.hpp, prefill_schedule.hpp,      |
  |               prepared_prefill.hpp, selector.hpp             [PR 1]  |
  |  scheduler/   admission.hpp (WindowBudget, AdmissionPlan)    [PR 1]  |
  |  spec/        linear_draft_plan.hpp, draft_ledger.hpp,               |
  |               draft_scores.hpp                               [PR 1]  |
  |               draft_controller.hpp, draft_adapter.hpp        [PR 5]  |
  +-------------------+-------------------------------+------------------+
                      |                               |
          Tested directly in                          | Typed descriptors
          cmake-cpu / CTest                           | + immutable policy
          (zero GPU required)                         v
                                 +---------------------------------------+
                                 |  Backend Providers                    |
                                 |  src/backends/cuda/                   |
                                 |    startup.hpp   (freeze overrides)   |
                                 |    provider.hpp  (Device -> Profile,  |
                                 |                   Qualification,      |
                                 |                   prepare_routed/     |
                                 |                   gated/prefill)      |
                                 |    dense.hpp     (selector/GR plans)  |
                                 |    prepared_moe.hpp (WindowPlan,      |
                                 |                   BoundMoEBlock)      |
                                 |    paired_q8.hpp (W32 shape guard)    |
                                 |    schedule_scope.hpp (RAII scope)    |
                                 |    runtime.hpp (DeviceProviders)[PR3] |
                                 |  (North-Star: backends/{hip,sycl,     |
                                 |   metal}/)                            |
                                 +-------------------+-------------------+
                                                     |
                                                     v
                                   Backend kernels (execute pre-validated
                                   plans; zero policy getenv() in hot path)
```

---

## Implemented runtime policy and backend provider flow

Startup settings are snapshotted once into `RuntimeConfig`, resolved against hardware and model facts, and validated fail-closed through `RuntimePolicy::valid()` before allocating VRAM or choosing kernels.

- **PR 1 (`#10180`):** lands the policy, memory, scheduler, operation, and linear-draft contract types (`linear::Window`, `Totals`, `ScoreRow`), plus the prepared CUDA `MoEBlockDesc` contracts and explicit policy structs for `SelectorOp`, `PrefillOp`, and `PrefillSchedule`.
- **Follow-up PRs 2 through 7 (`#10176`):** wire orchestrator call sites into `RuntimeConfig`, `DeviceProviders`, `KvFormat`, `DraftController`, and the prepared CUDA launchers.

```text
  CLI settings      process environment       device and model facts
       |                     |                          |
       +-------> RuntimeConfig snapshot + resolve <-----+
                             |
                      RuntimePolicy::valid
                      reject unsafe combinations
                             |
           +-----------------+--------------------+
           |                 |                    |
       scheduler           memory                spec
       admission           placement             linear::Window / Totals [PR 1]
       row budget          KvFormat / layout     DraftController         [PR 5]
       prefix boundary     scratch / loans       proposals and tickets
                           startup uploads       committed history
           |                 |                    |
           +-----------------+--------------------+
                             |
                   verifier and prefill owners
              capabilities, budgets, numerical rules
                             |
           +-----------------+--------------------+
           |                 |                    |
       MoEBlockDesc       SelectorOp            PrefillOp / Schedule
       prepared CUDA      explicit policy       explicit policy
       provider           existing launchers    existing launchers
           |                 |                    |
           +-----------------+--------------------+
                             |
              target verification and state commit
                             |
                 output and per-source counts
```

---

## `prepare_moe()` to `PreparedMoEBlock` kernel dispatch seam

When policy checks are duplicated across the verifier and GPU kernel translation units, the kernel that executes can silently differ from the kernel the planner selected. A single closed `prepare_moe()` decision returns an immutable `PreparedMoEBlock` that carries the chosen kernel identity, workspace requirement, dependencies, qualification result, and dispatch reason straight to `begin()` and `finish()`.

- **PR 1 (`#10180`):** lands the pure-C++ `MoEBlockDesc` and CUDA `Provider` / `PreparedMoEBlock` contract headers with CPU unit tests (`moe_provider_test`).
- **Follow-up PRs 3 through 7 (`#10176`):** migrate CUDA hot-path launchers onto the prepared dispatch seam.

### Before (split-brain policy rechecks across layers)

```text
Provider chooses kernel
         |
         v
verify.cpp rechecks flags
         |
         v
iq_kernels.cu rechecks environment
         |
         v
Actual kernel differs from selection
```

### After (single closed `prepare_moe()` decision -> direct `begin()` / `finish()` execution)

```text
DeviceCapabilities --+
Compiled kernels ----+
ProviderPolicy ------+
MoEBlockDesc --------+---> prepare_moe()
NumericalContract ---+          |
ExecutionBudget -----+          v
                         PreparedMoEBlock
                          |-- KernelId
                          |-- Workspace
                          |-- Dependencies
                          |-- Qualification
                          +-- Dispatch reason
                                |
                        begin() / finish()
                                |
                                v
                         Selected kernels
```

---

## North-Star multi-model and multi-backend layering

This section shows the **North-Star target direction** tracked in [#10176](https://github.com/Niko1221/Strata/issues/10176). `EngineBuilder`, `models/<family>/` extraction, non-CUDA backend providers (`HIP`, `Metal`, `SYCL`), and prepared operation providers beyond MoE are **not** shipped in PR 1. They follow after scope sign-off and once PRs 1 through 8 establish the `operations/` and `backends/` seams.

```text
                             EngineBuilder
                                   |
                       +-----------+-----------+
                       |   Execution contract  |
                       |                       |
                       |  Target reference     |
                       |  Numerical precision  |
                       |  Acceptance policy    |
                       |  Evidence required    |
                       +-----------+-----------+
                                   |
                               Scheduler
                                   |
                     +-------------+-------------+
                  Drafter        Memory       Hardware
                  provider       policy      capabilities
                     |             |             |
                     +-------------+-------------+
                                   |
                             ExecutionPlan
                                   |
                        Model family (models/)
                                   |
         +-------------+-----------+-----------+-------------+
         |             |                       |             |
   models/qwen4/   models/nemochonk/      models/ling32/  models/...
   (layer graph,   (layer graph,          (layer graph,   (hy4,
    GDN+QSA+PLE,    GDP+DSA+3-stream,      block shapes,   inkling2,
    256x8 MoE,      512x10 MoE,            tensor map)     future)
    tensor map)     Tekken map)
         |             |                       |             |
         +-------------+-----------+-----------+-------------+
                                   |
                       Typed operation descriptors
              (MoEBlockDesc, KvFormat, PrefillSchedule, ...)
                                   |
                          Operation providers
                                   |
    +------------+------------+----+-------+------------+------------+
    |            |            |            |            |            |
   MoE      Projection   Recurrence   Attention     LM Head      (Norms/
(256x8,     (K-quant,    (GDN, GDP,   (QSA, DSA,    (logits,      RoPE)
 512x10)     MXFP4, FP8)  conv1d)      GQA/MQA)      sampling)
    |            |            |            |            |            |
    +------------+------------+----+-------+------------+------------+
                                   |
                           Backend provider
                                   |
                     +---------+---+----+---------+
                     |         |        |         |
                    CUDA      HIP     Metal      SYCL
                     |
             +-------+-------+
             |       |       |
         Portable  Family  Device
                     |
             +-------+-------+
             |       |       |
           SM80    SM90    SM120f
```

How the layers stay independent:

- `EngineBuilder` queries the selected `models/<family>/` for its static `ModelSpec` and state-byte layout when building `ExecutionPlan`.
- `models/<family>/` owns only the layer graph, model-specific shapes and tensor maps, and the typed descriptors emitted downward.
- Generalizing `GDN` to `Recurrence` (`GDN`, `GDP`, SSM, and conv1d) keeps `Operation providers` and `Backend provider` family-neutral.
- Extracting `models/qwen4/` is a mechanical post-signoff follow-up after PRs 1 through 8 establish the `operations/` and `backends/` seams.

### Conceptual target `engine/` directory layout (North-Star)

PR 1 creates the initial portable headers under `engine/include/strata/{execution,memory,operations,scheduler,program,spec}/` and the initial CUDA provider under `engine/src/backends/cuda/`. As additional models and backends plug in, the target decoupling layout converges toward:

```text
engine/
|-- execution/
|   |-- capabilities.hpp
|   |-- budget.hpp
|   |-- plan.hpp
|   +-- numerical_contract.hpp
|
|-- operations/
|   |-- attention.hpp
|   |-- routed_moe.hpp
|   |-- projection.hpp
|   |-- recurrence.hpp
|   |-- normalization.hpp
|   +-- quantization.hpp
|
|-- backends/
|   |-- cuda/
|   |   |-- provider.cpp
|   |   |-- common/
|   |   |-- ampere/
|   |   |-- ada/
|   |   |-- hopper/
|   |   |-- blackwell_10x/
|   |   +-- blackwell_12x/
|   |       |-- routed_moe.cu
|   |       |-- projection.cu
|   |       |-- attention.cu
|   |       |-- sm120/
|   |       +-- sm121/
|   |-- hip/
|   |-- metal/
|   +-- sycl/
|
+-- models/
    |-- qwen4/
    |-- nemochonk/
    +-- ling32/
```

---

## Shared immutable prefix vs private per-request state and batch execution planner

When multiple requests share a system prompt or agent prefix, separating immutable shared state from mutable per-request state lets the execution planner batch prefill, decode, and verification windows safely without copying shared KV pages, sparse-attention indexes, or base weights.

- **PR 1 (`#10180`):** defines `scheduler::WindowBudget` and `scheduler::AdmissionPlan`.
- **Follow-up PRs 4 and 5 (`#10176`):** land the opt-in batch window planner, direct-slot admission, zero-copy checkpoint CoW, pooled CoW QSA indexer pages, and prefix cascade.

```text
                 Incoming requests
                         |
              Request and prefix registry
                         |
           +-------------+-------------+
           |                           |
     Shared immutable state      Private state
     - Prefix KV pages           - Generated tokens
     - Attention indexes         - Recurrent state
     - Base weights              - Draft state
     - Prefix checkpoints        - Slot limits and cursor
           |                           |
           +-------------+-------------+
                         |
                Execution planner
                         |
        +----------------+----------------+
        |                |                |
     Prefill          Decode         Verification
        |                |                |
        +----------------+----------------+
                         |
              Shape-aware kernel dispatch
                         |
           Q4 / Q6 / Q8 / FP4 / I-quant
```

---

## Speculative decode pipeline and cross-backend hardware boundary

Speculative decoding separates untrusted token proposal from target verification. Draft providers (`MTP`, `DFlash2`, and CPU `Suffix / Resume` proposers) only propose candidate tokens. Target verification, acceptance policy, and state commit decide every emitted token so the target model remains the single authority for output correctness across `CUDA`, `HIP`, `Metal`, and `SYCL`.

- **PR 1 (`#10180`):** lands the backend-neutral linear draft window, ledger, and score comparison contracts (`linear_draft_plan.hpp`, `draft_ledger.hpp`, `draft_scores.hpp`).
- **Follow-up PR 5 (`#10176`):** lands `DraftController`, `DraftAdapter`, and opt-in CPU span/resume proposers behind the unified target verification seam.
- **North-Star target:** plugs `HIP`, `Metal`, and `SYCL` providers into the same hardware execution boundary.

```text
                Inference request
                        |
                   Scheduler <------ Hardware capabilities
                        |                     |
                 Draft provider               |
            +-----------+-----------+         |
            |           |           |         |
           MTP       DFlash2   Suffix/Resume  |
            |           |           |         |
            +-----------+-----------+         |
                        |                     |
                 Proposed tokens              |
                        |                     |
              Target verification <-----+     |
                        |               |     |
               Acceptance policy        |     |
                        |               |     |
                  State commit <--------+     |
                        |               |     |
                   Output               |     |
                                        |     |
          +-----------------------------+-----+--+
          |          Hardware execution          |
          +---------+---------+---------+--------+
          | NVIDIA  |   AMD   |  Apple  | Intel  |
          |  CUDA   |   HIP   |  Metal  | SYCL   |
          +---------+---------+---------+--------+
```

---

## End-to-end hybrid chunked prefill execution pipeline

Long prompts run in chunks of up to `T` tokens through the hybrid trunk (3:1 GDN linear-recurrence layers to QSA sparse-attention layers), committing persistent KV cache and recurrent state before the final prompt token enters target verification and the output head.

- **PR 1 (`#10180`):** defines the typed descriptors that attach to these stages (`memory::KvFormat`, `operations::SelectorOp`, `operations::MoEBlockDesc`, `operations::PrefillOp`, and `operations::PrefillSchedule`).
- **Follow-up PRs 2, 6, and 7 (`#10176`):** propagate `KvFormat` through KV readers/writers and wire opt-in `Bitwise exact (0-ULP)` prefill, selector, and stage-schedule improvements into the CUDA path.

```text
  INPUT: Prompt token IDs (split into chunks of up to T tokens)
    |
    v  Embed tokens -> multi-stream Hyper-Connection state X = [T x HC x H]
    |
    +============================================================================+
    |  FOR EACH CHUNK -> FOR EACH TRUNK LAYER (3:1 GDN / QSA hybrid pattern)     |
    |                                                                            |
    |  [1] GR READ (Hyper-Connection: mix residual streams -> [T x H])           |
    |                                                                            |
    |  [2] SEQUENCE MIXER                                                        |
    |      |-- GDN LAYERS (Linear recurrent memory)                              |
    |      |    - Dense QKV + gate projections                                   |
    |      |    - Short conv1d (Q/K prep + V conv)                               |
    |      |    - Chunked Tensor-Core recurrent scan -> updates persistent state |
    |      |    - Output norm -> dense out_proj                                  |
    |      |                                                                     |
    |      +-- QSA LAYERS (Sparse Attention; typed memory::KvFormat)             |
    |           - Dense Q, K, V, index_K projections                             |
    |           - RMSNorm + RoPE -> write persistent KV cache (Int8/Fp16/Bf16)   |
    |           - Sparse Selector (operations::SelectorOp): top-K past blocks    |
    |           - Sparse Attention -> gate -> dense attn_out                     |
    |                                                                            |
    |  [3] GR WRITE (scatter mixer output back into residual streams)            |
    |                                                                            |
    |  [4] GR READ -> MoE FEED-FORWARD BLOCK (operations::MoEBlockDesc)          |
    |      - Router top-K selection + Shared Expert projections                  |
    |      - Activation quant + expert bucketing                                 |
    |      - Routed experts (gate/up -> SwiGLU -> down)                          |
    |      - Rank-ordered FP32 combine + PLE n-gram table + GR WRITE             |
    +============================================================================+
    |
    v  Prompt state committed to persistent KV Cache + GDN recurrent state
    v  Final prompt token enters target verification graph -> Output Head -> First Token
```

---

## Numerical contracts and compatibility rules

Strata keeps exact execution strictly separated from reduced-precision paths in `execution::NumericalContract` so a bitwise request can never be downgraded silently:

| Contract label | Meaning | How it is verified |
| --- | --- | --- |
| **Bitwise exact (0-ULP)** | `execution::Quality::bitwise`. Default paths and exact opt-in kernels preserve identical floating-point results with zero ULP drift against the pinned reference. | `0-ULP logits (proved)` by algebraic/reduction equivalence or `0-ULP logits (observed)` across full-vocabulary rows on target hardware. |
| **Observable parity** | Identical greedy token streams or statistically equivalent sampled outputs when exact bit-for-bit identity is not required by the caller. | Aligned committed token and distribution checks against the pinned baseline. |
| **Reduced-precision prefill/decode** | `execution::Quality::bounded_drift`. An explicit opt-in **Performance-quality tradeoff** (such as lower-precision attention or prefill modes) that trades small numerical drift for lower latency or memory use. | Gated on explicit KL-divergence and long-context needle-recall bounds; never mixed silently into a bitwise-exact default path. |

Key engineering invariants across the seam rollout:

1. **Fail closed at startup:** Unknown, empty, or conflicting switch combinations are rejected during `RuntimeConfig` resolution before VRAM allocation.
2. **Byte-identical defaults:** Every new execution switch in PRs 1 through 8 is opt-in and off by default; default execution stays byte-identical to `v0.2.34` (`eb6613fa6`).
3. **GPU-free CPU unit tests:** Every header under `engine/include/strata/{execution,memory,operations,scheduler}/` is standard C++17/20 with zero CUDA, HIP, SYCL, or Metal includes, allowing policy validation, KV format rules, contract non-downgrade checks, and kernel eligibility matrices to run under `cmake-cpu` / CTest without a GPU.

---

## Where to read next

- [HOW_IT_WORKS.md](HOW_IT_WORKS.md): plain-language explanation of GPU/RAM/SSD tiers, speculation, and prompt chunking.
- [DETAILS.md](DETAILS.md): engine and server flags, memory modes, API usage, and measured release numbers.
- [paper/Strata-Paper.pdf](paper/Strata-Paper.pdf): full paper with system design and published measurements.
- [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md): how to measure and report hardware performance on your own machine.
- [CONTRIBUTING.md](../.github/CONTRIBUTING.md): scope agreement, multi-backend build rules, and validation requirements.
