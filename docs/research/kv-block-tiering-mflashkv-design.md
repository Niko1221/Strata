# Design proposal: portable KV-block tiering for Strata

**Status:** Research proposal; not implementation-ready and not a performance claim.
**Date:** 2026-12-09
**Related work:** MiniMax-AI/MFlashKV; Strata #2734 (LMCache); #7448 and #7552 (expert ColdStore).

## 1. Executive summary

Evaluate a separate, portable KV-block storage subsystem that can manage a running inference session's attention KV blocks across VRAM, host RAM and local SSD. The initial implementation should use ordinary OS-managed files and asynchronous host I/O. Accelerator-initiated NVMe/RDMA transport is a later optional backend, not a prerequisite.

This proposal borrows MFlashKV's useful scheduling ideas—page-aligned blocks, batched submission/completion, per-request status, overlap and prefetch—but does not propose vendoring its hardware-specific transport or target module.

## 2. Problem and scope

Long-context inference can exceed the memory budget available for resident KV. A tiered design may allow cold KV blocks to live outside VRAM while retaining bounded hot caches. This is different from:
- shared-prefix caching / cross-instance restore (the topic of #2734);
- expert-weight offload and ColdStore (#7448 / #7552);
- ordinary KV quantization, which changes representation/bytes but does not by itself provide a storage lifecycle.

### Goals
- Define stable logical identities for KV blocks independent of physical storage tier.
- Bound VRAM and host-RAM usage explicitly.
- Support asynchronous, batched movement between tiers.
- Preserve correctness under concurrency, cancellation, eviction, failures and session teardown.
- Keep CPU-only and non-RDMA systems fully supported.
- Make prefetch policy observable and independently switchable.

### Non-goals for the first milestone
- Replacing LMCache or implementing cross-process prefix sharing.
- Reusing expert descriptors or expert eviction policy.
- Requiring CUDA, GPUDirect Storage, DOCA, RoCE, RDMA or a special kernel module.
- Claiming that dense SSD-backed attention is performant without workload-specific measurements.
- Changing model formats or quantization.

## 3. Lessons from MFlashKV

MFlashKV demonstrates a GPU-driven block-I/O design for specific accelerator/network/storage configurations. Concepts worth evaluating in Strata:
- page-aligned fixed-size blocks;
- grouping requests by I/O queue/link;
- distinct submit and completion phases;
- per-request completion and error status;
- overlap of independent compute and storage I/O;
- bounded HBM cache and explicit replacement;
- lookahead based on future attention demand.

Constraints that prevent treating it as a drop-in backend:
- its CUDA path is designed around Hopper-class GPUs and a compatible RoCEv2/GPUNetIO stack, not arbitrary CUDA devices;
- it is not a generic CUDA-to-local-NVMe implementation;
- its target module takes exclusive ownership of an NVMe controller and is unsuitable as a default path for a system or mounted data disk;
- attention-selection/model integration is essential; blindly reading dense KV blocks from SSD can be slower than recomputation or other fallback strategies.

Reference: https://github.com/MiniMax-AI/MFlashKV

## 4. Proposed architecture

Keep KV storage independent from InkColdStore. Share only generic, format-neutral I/O utilities if a later refactor demonstrates that the contracts truly match.

### 4.1 KVBlockDirectory

Logical metadata for each block:
- session/request identity and generation;
- model/layer identity;
- token range or sequence positions;
- KV component (K/V), head/group metadata and layout;
- dtype/quantization and layout version;
- logical byte length and required alignment;
- current tier and storage handle/offset;
- validity, checksum/version and lifecycle state.

Directory entries must not expose raw pointers as durable identity. A generation/version prevents stale completions from publishing into a reused slot.

### 4.2 KVBlockCache

Owns bounded VRAM and host-RAM staging pools plus references to cold storage. Required invariants:
- an in-flight attention read pins its source block until the consumer completion event;
- a block cannot be evicted, overwritten or reused while pinned or in flight;
- concurrent readers see one committed generation;
- writes become visible only after complete I/O and validation;
- eviction is explicit and observable; LRU is a baseline hypothesis, not a fixed requirement.

### 4.3 KVBlockScheduler

Backend-neutral request state machine with batched submission and completion. Each request should expose at least Pending, Success, Cancelled, I/O error, Corrupt/Invalid and NotCompleted states. Errors must propagate to the owning request; no silent partial success.

Responsibilities: queueing, batching, back-pressure, deadlines, cancellation, completion dispatch, retry policy where safe, and metrics. It must not own attention semantics.

### 4.4 AsyncLocalNVMe

First backend: ordinary files on a normal mounted filesystem, using OS-managed storage. Start with a simple correct implementation; evaluate io_uring or platform-specific asynchronous APIs only after the interface and tests exist. No raw controller ownership, unmounting, swap manipulation or special target kernel module.

Storage writes should use a crash-aware commit protocol: write data, validate completion, then publish directory metadata/generation. Define recovery behavior for orphaned blocks and incomplete writes.

### 4.5 KVPrefetchPlanner

Consumes runtime/attention hints and schedules bounded speculative reads. It must track useful-prefetch ratio and wasted bytes. Prefetch can be disabled independently. The initial correctness path must work without prefetch.

### 4.6 Optional accelerator transport

Only after the portable backend is correct and measured, consider a capability-gated backend for hardware that can genuinely support GPU-initiated storage I/O. Unsupported devices must fall back cleanly without changing model semantics. This backend must not become a build or runtime dependency for CPU inference.

## 5. Data path and lifecycle

1. Attention requests a logical KV block by directory identity.
2. Cache lookup returns a pinned resident block or a miss.
3. On a miss, scheduler enqueues a storage read into a bounded staging buffer.
4. Completion validates status, generation, length and optional checksum.
5. The block is promoted into the target tier and pinned for the consumer.
6. Attention consumes the block; a completion event releases the pin.
7. Eviction may select only unpinned, non-in-flight blocks.

Cancellation and session teardown must drain or invalidate outstanding operations safely. Late completions must not resurrect blocks belonging to a destroyed/reused session.

## 6. Integration boundary

KV storage should integrate at the attention/KV access layer, not inside expert loading. It must preserve the existing fully-resident path as the reference and fallback.

Relationship to current PRs:
- #7448: retain its native `.strata` physical-offset correctness boundary. No KV changes should be mixed into it.
- #7552: retain its GGUF adapter-backed expert streaming scope. Do not route KV blocks through its expert descriptors, three-projection spans or expert ring.
- A future generic async-I/O abstraction may be shared only after both domains' lifetime, pinning, error and cancellation contracts are independently specified.

## 7. Implementation phases and acceptance gates

### P0 — contract
- Define block identity, layout/versioning, ownership, lifecycle, pinning and synchronization.
- Specify crash consistency, cancellation, timeout and error propagation.
- Document memory budgets and back-pressure.

Acceptance: written invariants and state-transition tests; no engine integration yet.

### P1 — portable file-backed storage
- Implement directory + file-backed block store.
- Test alignment, offset bounds, truncation, corruption, partial writes, restart and cleanup.

Acceptance: deterministic tests pass; no special hardware or privileged setup.

### P2 — bounded cache and scheduler
- Add bounded staging pools, in-flight pinning, batched async requests and per-request status.
- Test concurrent reads, cancellation, timeouts, teardown and late completions.

Acceptance: hard memory ceilings respected under stress; no use-after-free, stale-generation publish or silent request loss.

### P3 — attention integration
- Add opt-in integration behind a runtime capability/config switch.
- Compare against fully resident KV using deterministic prompts and fixed sampling.

Acceptance: exact greedy token parity (and/or agreed logit tolerance where deterministic kernels differ); no missing, duplicated or stale KV blocks; resident fallback remains unchanged.

### P4 — prefetch and policy tuning
- Add optional attention-informed lookahead.
- Measure useful-prefetch ratio, cache hit rate, SSD bytes/token, queue depth, tail latency, stalls and RAM/VRAM ceilings.

Acceptance: demonstrate improvement on a declared workload without regressions outside that workload; otherwise keep prefetch disabled.

### P5 — optional hardware transport
- Evaluate GPU-initiated I/O only on explicitly supported hardware/software stacks.
- Keep CPU/local-file path available and testable.

Acceptance: capability gating, clean fallback, correctness parity and reproducible hardware-specific benchmarks.

## 8. Required observability

Expose counters/timers for resident hits, tier misses, bytes read/written per tier, queue depth, batch size, I/O latency distribution, promotion/eviction counts, pinned bytes, in-flight blocks, useful/wasted prefetch, cancellation and errors. Benchmarks must report model, KV format, context, batch/concurrency, hardware, storage device/filesystem, memory limits and warm/cold state.

## 9. Risks and open design questions

- Dense attention may demand most KV blocks; SSD traffic can dominate. Is there a supported sparse/selected attention path that gives a useful prefetch signal?
- KV layout and quantization may vary by model/backend. What is the narrowest stable block ABI?
- Multi-request sharing requires reference counting and tenant/session isolation; defer it unless required by the first use case.
- Crash recovery and session persistence are separate requirements; decide whether the first version is ephemeral per-process storage.
- Page size should be benchmarked against actual KV layout and I/O stack; do not hard-code MFlashKV's 4 KiB choice without measurement.
- Compression/quantization should remain orthogonal to tiering.

## 10. Maintainer questions

1. Should local KV tiering be tracked as a new Engine proposal, separate from #2734's LMCache/shared-prefix-cache scope?
2. Is there an existing KV streaming/block-store abstraction this should extend?
3. Is a CPU-first, OS-managed file backend the preferred first milestone, with accelerator-initiated I/O deferred?
4. Which attention/KV access layer is the intended integration point, and what parity criterion should gate it?

## 11. Recommendation

Do not open an implementation PR yet. First obtain maintainer agreement on the separation and integration point. Keep #7448 and #7552 independent. If accepted, implement P0/P1 as a small, testable proposal before introducing attention changes.

## References

- MFlashKV: https://github.com/MiniMax-AI/MFlashKV
- Strata LMCache discussion: https://github.com/Niko1221/Strata/issues/2734
- Strata native/adapter ColdStore boundary: https://github.com/Niko1221/Strata/pull/7448
- Strata GGUF expert ColdStore proposal: https://github.com/Niko1221/Strata/pull/7552

## 12. Update after upstream PR #8512 (2026-12-09)

Upstream PR [#8512](https://github.com/Niko1221/Strata/pull/8512), *Persist conversation prefixes and stream NVMe cache restores*, now implements an adjacent but distinct capability. Its scope must be treated as existing work, not as an unimplemented feature.

The current #8512 design is a **conversation/prefix snapshot lifecycle**: persist reusable conversation state, validate a deployment-scoped snapshot, and restore it after restart. Its reported async path stages reads through a bounded set of 4 MiB slabs and uses Linux `io_uring` where available, with worker `pread` fallback. It explicitly credits MFlashKV as one source of inspiration.

This proposal remains narrower in its first milestone and different in its runtime abstraction:

- #8512 persists and restores conversation snapshots/prefixes across engine restarts.
- This proposal investigates a reusable **live KV-block tiering contract** for attention-time residency management: block identity, per-block pinning/lifetime, promotion/demotion, bounded staging, cancellation and generation-safe asynchronous completion while an inference session is active.
- #2734 remains the separate shared-prefix/cross-process cache discussion.
- #7448/#7552 remain expert-weight ColdStore work and must not be folded into KV ownership.

### Concrete gap surfaced by #8512 discussion

A user report on #8512 describes restore admission still requiring a host-RAM allocation sized for the complete snapshot (the reported failure requested about 8,970 MiB plus a 512 MiB floor while only 6,817–6,966 MiB was available). This is a field report, not a general benchmark, but it identifies a question that should be resolved before claiming that slab-staged I/O enables snapshots larger than available host RAM.

The discussion also includes 1M-context/V100 reports where existing spill/snapshot paths have memory-budget limits, and Windows persistence work is still being qualified separately. These are useful validation targets, not proof that #8512 is incorrect.

### Revised recommendation

Do not duplicate #8512's snapshot format, deployment manifest, conversation lifecycle, or current async restore pipeline. First ask maintainers whether an independent live KV-block residency interface is wanted, and whether it can reuse any tested low-level file-I/O utilities from #8512 without sharing its snapshot semantics.

Any future implementation should explicitly compare against #8512 and demonstrate a capability it does not provide: bounded per-block movement during an active attention workload, without requiring the full conversation snapshot to be materialized in host RAM. If the engine's intended design is instead to extend #8512 for this use case, this proposal should be closed in favor of that integration path.

## 13. Existing KV residency and SSD code audit (2026-12-09)

A source review of upstream `main` changes the implementation question: Strata already has a live QSA KV-residency path, and the Inkling CUDA tree contains a separate three-tier KV manager. Neither should be ignored or reimplemented without maintainer direction.

### 13.1 General QSA KV streaming: existing VRAM/pinned-RAM path

[`engine/include/strata/kernels/kv_stream.hpp`](https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/kv_stream.hpp) defines `KvHostPools`, `KvStreamMap`, `kv_stream_resolve` and grouped resolution. Its documented path keeps authoritative QSA K/V in device-mapped pinned host memory, with a bounded VRAM page pool and a logical-block-to-slot residency map. Missing selected blocks are claimed, a CLOCK victim is chosen, and a copy kernel stages the missing blocks before attention. The QSA reader continues to use the page table.

The active CUDA call path is visible in [`engine/src/core/layer.cpp`](https://github.com/Niko1221/Strata/blob/main/engine/src/core/layer.cpp) and [`engine/src/kernels/cuda/kv_stream.cu`](https://github.com/Niko1221/Strata/blob/main/engine/src/kernels/cuda/kv_stream.cu). This is the closest existing integration boundary for #8643: it already resolves selected QSA blocks from pinned host memory into VRAM. It is not, by itself, an NVMe-backed store; its authoritative host copy remains resident in pinned RAM.

### 13.2 Inkling-specific three-tier KV manager: present, integration unconfirmed

[`engine/src/inkling2/cuda/ink_elastic_kv_ssd.cuh`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_elastic_kv_ssd.cuh) contains an `InkElasticKvSsd` manager with a VRAM / mapped-host-RAM / NVMe partition, 2,048-token pages, bounded mapped staging buffers, per-page written state, a background read thread, and direct-I/O with buffered fallback. Its attention kernels and storage layout are specialized to Inkling-2's eight global visits and its `InkKvVisitDesc` representation; this is not a generic QSA block backend.

This is not merely an unreferenced prototype. The reviewed `main` revision includes the manager as an `InkRunner` member at [`ink_runner.cuh:3177`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L3177). During runner initialization, the `STRATA_INK_ELASTIC_1M` gate calls `elastic_kv.plan(...)` at [`ink_runner.cuh:3509`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L3509). The normal capacity-growth path delegates to `elastic_kv.ensure_cap(...)` at [`ink_runner.cuh:4306`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L4306). When the active position enters Tier 2, the attention dispatch calls `run_global_decode_attn_3tier(...)` at [`ink_runner.cuh:5900`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L5900) and [`ink_runner.cuh:6076`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L6076); the QKV write path also calls `write_tier2_kv_batch(...)` at [`ink_runner.cuh:5780`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/cuda/ink_runner.cuh#L5780). This confirms source-level integration into the Inkling CUDA runner, although it does not establish a successful runtime test on any particular hardware.

The implementation is specialized rather than generic: it stores each of Inkling-2's eight global visits in 2,048-token pages, writes active KV pages to a process-scoped temporary backing file, and reads them through bounded pinned staging buffers. On Linux it attempts `O_DIRECT` and falls back to buffered I/O when unsupported; on Windows it uses an unbuffered temporary file with a buffered fallback. Decode attention streams the active SSD pages through a split-K range-attention path, while prefill uses a double-buffered page reader. This is a real live-inference SSD tier, but it is not the selected sparse-QSA block path in `KvStreamMap`, does not establish a model-neutral backend, and does not provide durable conversation snapshots.

### 13.3 Keep expert ColdStore separate

[`engine/src/inkling2/ink_cold_store.hpp`](https://github.com/Niko1221/Strata/blob/main/engine/src/inkling2/ink_cold_store.hpp) is an expert-weight ColdStore: its descriptors and callbacks stream expert bodies/projections from model files. It is not the owner of attention KV blocks. Reusing its generic scheduler or direct-file utilities would require a separately reviewed lifetime, pinning, cancellation and completion contract; its expert descriptors and eviction policy must not become KV metadata.

### 13.4 Revised integration questions for #8664 / #8643

Before proposing a new directory, cache or scheduler, maintainers should clarify:

1. Is the intended general path an extension of `KvStreamMap` / `KvHostPools` for sparse QSA selections, with NVMe as a backing source and pinned RAM as bounded staging?
2. Is `InkElasticKvSsd` an active Inkling implementation, an unfinished prototype, or a candidate to finish independently? What parity and hardware evidence exists?
3. Should #8664 cover only the QSA selected-block path first, or a model-neutral KV tiering contract across different attention layouts?
4. Which pieces, if any, of the existing file-I/O scheduler can be shared without importing expert ColdStore semantics?

The proposal therefore no longer assumes that Strata needs a new `KVBlockDirectory` or a fresh VRAM/RAM cache. The existing QSA page table may already provide the logical-to-physical residency mapping for its supported path. Any NVMe extension should first demonstrate the smallest missing contract and preserve the resident and pinned-RAM paths as correctness fallbacks.

**Validation status:** source inspection and GitHub symbol search only. No build, test, runtime activation, SSD read/write, or hardware parity check was performed. The call-site finding above remains unconfirmed static analysis until checked by maintainers or a build/runtime trace.


## 13. QSA's current host-memory contract and the NVMe integration boundary

The current QSA streaming interface makes the integration constraint more precise than a generic “NVMe source behind `KvHostPools`” description:

- `KvHostPools` is explicitly an authoritative, device-mapped pinned-host copy in identity block layout. Its pointers are consumed by the CUDA streaming implementation, not abstract file handles.
- `kv_stream_resolve` selects misses and updates the VRAM residency map. The subsequent `copy_kernel` reads each missing block directly from the host pointers and writes the selected VRAM slot. The copy kernel dereferences the host address on the GPU; it does not submit storage I/O.
- The append path keeps this host copy authoritative, so the existing reader and residency-map contract can remain unchanged only if a requested block is already materialized in a valid host staging address before the GPU copy runs.

This means an NVMe tier cannot safely be implemented by replacing `KvHostPools` pointers with file-backed or pageable addresses. The missing boundary is a host-side asynchronous materialization stage:

1. Resolve selected logical block IDs and reserve bounded staging slots.
2. Submit OS-managed file reads into pinned/device-mapped staging buffers; track each request with a generation, block ID, byte range and completion state.
3. Do not publish a staging slot as readable until the full block read has completed and its generation still matches the request.
4. Enqueue the existing host-to-VRAM residency copy only for completed blocks; preserve the current page-table publication and reader ordering guarantees.
5. Release/recycle staging slots only after the consuming GPU work has completed. Cancellation, stale completions, short reads, I/O errors, queue saturation and request teardown must not expose partially initialized KV.

The precise integration design remains open. One option is to keep `KvHostPools` as the pinned staging boundary and introduce a host-side NVMe block provider before `kv_stream_resolve`/the copy launch. Another is to generalize the resolver into a two-stage asynchronous state machine that separates block selection, storage materialization and VRAM publication. The latter is a larger refactor and should not be assumed necessary before maintainers confirm the desired scope.

The source audit is static. It establishes the current pointer and kernel data flow, not NVMe runtime correctness, overlap, throughput, or support across CUDA/HIP/SYCL/Metal backends. Existing parity tests for `kv_stream_resolve` provide a useful correctness anchor, but new tests must cover the storage-materialization state machine and compare final attention outputs against the fully resident path.


## 14. Critical RAM-budget constraint: the current QSA host copy is full-size and authoritative

A further audit of `engine/src/core/layer.cpp` shows that the existing QSA pinned-host path is not a small staging cache. When `--kv-resident` is enabled, state initialization allocates a host buffer sized for every KV page in the layer (lines 931-953), maps it for device access, and lays out `KvHostPools` over the entire allocation. The source comments explicitly describe it as the authoritative K/V copy of every cell. Each append path mirrors newly generated K/V into that host copy (lines 1241-1261), and `qsa_kv_resolve` later resolves selected blocks before attention reads them.

Therefore, merely adding an NVMe read provider that fills a bounded pinned staging pool before the existing host-to-VRAM copy would improve storage-source flexibility but would **not** solve the principal RAM-capacity problem: the full-size pinned host KV allocation would remain resident. It could also duplicate data in RAM if staging is layered on top without changing ownership.

A genuine NVMe tier for memory-constrained sessions needs an explicit change to the authoritative-copy contract. The design must choose and validate one of these models:

1. **NVMe-authoritative + bounded pinned staging (the actual tiered design):** append newly produced KV blocks to a durable/session-scoped NVMe block store, retain only a bounded set of pinned host staging slots, and fetch selected blocks into those slots before the existing VRAM copy. This requires safe asynchronous write completion before a block is evicted from host memory, plus block metadata, recovery/error handling and session cleanup. The storage format must be scoped to active-session KV, not duplicated conversation snapshot semantics from #8512.
2. **Hybrid hot-host + NVMe backing:** retain a bounded or configurable hot subset in pinned RAM, write all blocks to NVMe, and use NVMe as the source for cold misses. This can reduce pinned RAM while retaining locality, but requires explicit coherence and eviction rules.
3. **NVMe spill only under pressure:** preserve the current full host copy by default and opt into moving selected cold blocks to NVMe when a RAM budget is reached. This is less invasive initially but only saves RAM after a real demotion from the authoritative host copy; the resolver must distinguish resident host blocks from NVMe-only blocks.

The first implementation should not be described as solving RAM pressure unless the full per-layer host allocation is actually reduced or made optional. A staging-only prototype is still useful for validating asynchronous I/O and lifetime rules, but it is an intermediate milestone, not the finished three-tier capacity feature.

This also affects the append path: today's CUDA append kernels can mirror KV directly into mapped host memory. NVMe-authoritative operation needs a bounded asynchronous write path for newly generated KV, with explicit back-pressure and ordering so no attention request can observe a block before its write/read lifecycle is valid. CUDA graph capture constraints must be respected: host-side file I/O cannot simply be inserted as an uncaptured side effect into the existing captured layer sequence.

All of the above is static source analysis, not a claim that the proposed state machine has been implemented or benchmarked.


## 15. CUDA Graph boundary: selected QSA block IDs are produced inside the captured graph

The call order in `engine/src/core/layer.cpp` makes the host-I/O boundary more restrictive than simply placing a file reader before `kv_stream_resolve`:

- QSA computes the indexer scores and selected block IDs on the GPU (`qsa_block_topk` or `topk_512_step`).
- Immediately afterwards, the same layer calls `qsa_kv_resolve(..., b.ids, ..., stream)`, which launches `kv_stream_resolve`'s resolve and copy kernels.
- The complete layer path is captured into a CUDA graph by `session_capture` in `engine/src/core/session.cpp`; the graph is then replayed for inference.

Therefore, the selected IDs needed for an NVMe read are normally produced inside the graph, while ordinary OS file I/O must run on the host outside the captured GPU graph. A design that assumes the CPU can inspect the just-produced IDs and complete a disk read between the selection and copy nodes of the existing graph is not implementable without changing that execution boundary. This is a key integration constraint, not merely an I/O implementation detail.

Viable designs to evaluate with #8643 include:

1. **Split graph at the selection boundary:** graph A computes selection IDs; a host-visible completion/readback boundary submits NVMe reads into bounded pinned staging; graph B performs residency publication/copy and attention. This is conceptually direct and preserves exact selected IDs, but introduces a synchronization/host round trip whose latency must be measured.
2. **Lookahead prefetch:** use #8643's earlier indexer/lookahead opportunity to predict or expose future block IDs early enough for an asynchronous host I/O worker. Keep the existing graph path as the hit/fallback route. The design must define what happens when lookahead is late or wrong; attention must never consume an incomplete block.
3. **Host-driven request queue with graph segmentation:** a graph segment publishes misses into a bounded mapped request queue and completes; the host worker services requests and signals readiness; a subsequent graph segment consumes only completed staging entries. This makes back-pressure and cancellation explicit, but also requires a split execution protocol.

The append/write direction has the symmetric ordering constraint. Current append kernels write the authoritative mapped host copy from within the captured graph. An NVMe writer must not read a block until the GPU append has completed. It needs a completion event or graph boundary, a stable staging/source lifetime, and bounded write-queue admission. A host worker must not race a still-running append kernel or a subsequent overwrite/reuse of the same block.

**Required invariants for any implementation:**

- A block is not advertised as NVMe-backed until its complete write has succeeded.
- A block is not advertised as host-staged until the complete read has succeeded and the request generation still matches.
- A VRAM page-table entry is not consumed by attention until its destination slot has been filled on the same correctly ordered stream.
- A staging slot is not reused until both its I/O operation and every GPU consumer have completed.
- Queue saturation applies back-pressure or a safe resident-RAM fallback; it never exposes partial data or silently overcommits pinned memory.
- Graph capture/replay must use stable addresses and explicit graph segmentation or a proven graph-compatible handoff; blocking file I/O is not inserted into a captured graph.

The existing `kv_stream_parity.cpp` compares streamed attention with the fully resident path for F16, INT8, Q4 and K8V4 formats, including map consistency and ring restore. That is a useful baseline, but it does not exercise host I/O, graph segmentation, stale completions, cancellation, short reads/writes, queue saturation or staging reuse. Those need dedicated deterministic tests before hardware benchmarks.

This section is based on static source inspection of `layer.cpp`, `session.cpp`, `kv_stream.cu`, `kv_q8.cu`, `kv_stream.hpp` and `kv_stream_parity.cpp`. No runtime behavior, synchronization cost, or performance improvement is claimed.


## 16. TileKV: separate KV read cost from KV placement

TileKV, “Rearchitecting the KV Cache for On-CPU LLM Serving” (arXiv:2612.12029, 2026-12-07), complements rather than replaces the MFlashKV-inspired tiering work. The two address different costs:

- **MFlashKV / this proposal:** where live KV blocks reside, how they move between VRAM, host RAM and NVMe, and how asynchronous I/O, prefetch, cancellation and back-pressure are coordinated.
- **TileKV:** how attention consumes KV once it is resident, including opportunities to reuse a KV-head read across the corresponding GQA query-head group and to improve CPU-side data movement.

This distinction matters because moving a block closer to the accelerator does not guarantee that attention reads it efficiently. Conversely, reducing repeated reads does not solve a capacity limit that requires eviction to NVMe.

### Proposed Strata evaluation order

1. Establish an attention-consumer baseline before changing placement. Count logical K/V elements and bytes actually consumed by a named kernel variant; identify the execution, layer, head group and logical block where possible.
2. Keep logical bytes, observed memory traffic, host/device transfer bytes and NVMe bytes as separate metrics. A host copy or cache allocation is not evidence of physical DRAM traffic.
3. Evaluate GQA shared-read reuse as an independent opt-in experiment. Require output/logit parity under the backend's established tolerance and compare identical inputs, masks, positions, dtype and kernel selection.
4. Only after the baseline is trustworthy, combine the measured access pattern with lookahead (#8643) and tiering/prefetch (#8664). A storage policy must not infer future demand from aggregate byte counters alone.

### Instrumentation boundary and status

The complementary caller-owned, per-execution instrumentation RFC is tracked in the contributor fork's [KV read baseline PR #4](https://github.com/robertosantosx2/Strata/pull/4). It identifies CPU attention-kernel hooks and a scoped per-worker metrics context, but remains documentation-only. No runtime counters, shared-read kernel, physical DRAM measurement or performance improvement is claimed here.

TileKV therefore adds a measurement and scheduling question to this proposal; it does not expand the initial NVMe milestone into a combined attention-kernel rewrite. Keep the first storage milestone focused on block identity, bounded staging, async completion/lifetime, cancellation and back-pressure.

Reference: https://arxiv.org/abs/2612.12029
