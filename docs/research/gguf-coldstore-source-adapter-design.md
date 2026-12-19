# GGUF ColdStore source adapter design

Status: research/design proposal; no runtime implementation or performance claim.

Base: upstream `Niko1221/Strata` main at `7db50583baa0cb355bcb156cd51651260c771546` (2026-12-11).

Related work:
- Upstream PR #7448: native `.strata` ColdStore source-aware gate.
- Upstream PR #7552: historical GGUF expert ColdStore CUDA attempt; do not rebase or merge it directly.
- Fork RFC #4 and upstream PR #9035 concern KV instrumentation/tiering and are separate from expert-weight streaming.

## 1. Current upstream seams verified

The current `engine/include/strata/core/ssd_stream_scheduler.hpp` defines:
- `ExpertProjSpan { file_idx, file_off, dst_off, bytes }`.
- `StreamExpertReq::make_three_proj(...)` for gate/up/down spans.
- `TwoPriorityExpertScheduler::ReadChunkFn(int file_idx, uint64_t file_off, uint8_t* dst, size_t len)`.

Therefore, three-projection scheduling is already represented in the shared scheduler. Do not duplicate it.

The current `engine/src/inkling2/ink_cold_store.hpp` defines `InkColdExpertDesc` around a single absolute `.strata` file offset, body length, down offset, and quantization codes. Its existing `open(...)` contract owns direct-file setup and the bounded cache/ring lifecycle. This is the native-file assumption that needs an adapter seam; it must remain intact for native artifacts.

The current `engine/src/inkling2/ink_gguf_loader.h` contains `GgufAdapter`, `LayerExpertMeta`, GGUF model ownership and tensor metadata. The loader already understands multiple GGUF layouts and some expert representations that require conversion/repacking. Any source descriptor must be derived from validated tensor metadata, not inferred from a fabricated Section 4 directory.

The CUDA runner owns `InkHybridEngine`, per-layer `InkExpertDev` tables and host expert metadata. The adapter must preserve the current tier and body-pointer conventions; do not copy tier numbers from the historical #7552 patch without checking current consumers.

## 2. Proposed abstraction

Introduce an internal source-reader contract for ColdStore rather than changing the meaning of native `.strata` offsets:

- A source instance identifies one opened backing source (native artifact or GGUF shard).
- A read operation accepts a source index, 64-bit source offset, destination pointer and byte count, and returns success/failure.
- The source owns/retains the lifetime of the underlying file or mapping until all queued reads have completed and workers have stopped.
- Native `.strata` continues to use its existing direct-file implementation.
- GGUF initially uses a bounded, validated adapter over the already-open GGUF shard mappings. It must not pretend those offsets are physical Section 4 offsets or silently route through native direct-file open.

The scheduler's existing `ReadChunkFn` is compatible with this direction. The adapter should be injected at the ColdStore boundary, not embedded in the generic scheduler.

## 3. GGUF expert descriptor

A GGUF expert descriptor should be immutable after validation and contain:

- shard/source index;
- three source spans for gate, up and down (each with 64-bit offset and byte length);
- three destination offsets in the canonical expert staging layout;
- total destination bytes;
- quantization/type identifiers and geometry needed by the consumer;
- representation flags indicating whether the bytes are directly consumable or require conversion/repacking.

Validation must reject:
- shard index outside the opened source set;
- offset + length overflow;
- spans outside the actual shard length;
- unsupported tensor rank/shape or non-integral quantization block geometry;
- overlapping or inconsistent destination ranges;
- total-size mismatch;
- unsupported fused gate/up layout unless an explicit validated split is available.

Do not assume the three projections share a shard or are contiguous. Empty or absent projections must be represented explicitly and handled by a tested contract, not treated as ready by accident.

## 4. Initial eligibility policy

First implementation should be deliberately narrow:

1. Admit only GGUF expert encodings whose stored bytes and layout are already accepted by the current CUDA consumer without repacking.
2. Keep NVFP4-to-SF4, fused/rewrite layouts requiring conversion, and other unsupported representations on the existing resident/RAM path.
3. Keep the native `.strata` ColdStore path unchanged.
4. Start with one GPU and no Layer-Split/EP2 integration.

Eligibility is a format/layout decision, not a blanket claim that all GGUF files or all quantization types are supported.

## 5. Lifetime, concurrency and cancellation

The source adapter must remain valid while any scheduler worker can call it. Shutdown order must be:

1. stop accepting new requests;
2. stop/join scheduler workers and complete/cancel in-flight requests;
3. only then release GGUF mappings, file handles or adapter-owned buffers.

Do not call `release_mapped_pages()` while asynchronous readers may still access those mappings. If mappings are retained for the session, document that their resident pages are not bounded by the pinned staging-ring budget.

A successful read must publish projection readiness only after the destination bytes are fully written. A failed or cancelled read must publish an error state and must never expose partially written data as ready. Slot reuse must remain protected by the scheduler's key/generation/cancellation contract.

## 6. Memory accounting and claims

Track these separately:
- pinned staging/ring allocation;
- ColdStore cache budget;
- GGUF virtual mapping size;
- process RSS / resident file-backed pages;
- OS page cache and any explicit copies.

A bounded pinned ring does not establish a bounded process RSS or a hard bound on file-backed resident pages. Do not claim “bounded RAM” for the GGUF adapter until measurements and an enforceable reclamation policy support that statement.

## 7. Test plan before runtime claims

Add focused tests for:
- descriptor construction from single-shard and split-shard GGUF metadata;
- exact source bounds, overflow and block-geometry rejection;
- gate/up/down byte-for-byte reads, including non-contiguous spans and mixed quantization types;
- cancellation, generation changes, slot reuse and worker shutdown lifetime;
- read errors and readiness publication;
- parity between resident GGUF loading and streamed expert bytes;
- native `.strata` ColdStore regression coverage (including the #7448 tests);
- accounting that distinguishes pinned bytes, mapping size and observed RSS.

Only after these tests should a GPU runtime parity test be considered. Performance measurements must be separate and must not be inferred from byte-parity tests.

## 8. Implementation sequence

1. Re-read current `InkHybridEngine`, `InkExpertDev`, host metadata and runner tier consumers at the exact implementation base.
2. Add the source-reader abstraction while preserving the native implementation and tests.
3. Add immutable GGUF descriptors and validation, without enabling GGUF ColdStore by default.
4. Add adapter read tests and lifetime/cancellation tests.
5. Wire only the narrow eligible GGUF formats into the current hybrid tier path.
6. Run CPU-only targeted tests and native regression tests; then plan GPU validation separately.
7. Publish a new implementation PR and cross-link #7448/#7552. Keep #7552 as historical reference until the new port proves parity.

## 9. Explicit non-goals

- No claim of O_DIRECT for mapped GGUF reads.
- No claim that pinned-ring capacity bounds total host RAM.
- No MTP, KV-tiering, EP2, Layer-Split or multi-GPU changes.
- No automatic conversion/repacking in the first phase.
- No change to native `.strata` on-disk format.
- No claim of runtime compatibility or performance until executed evidence exists.


## 10. Implementation-critical findings from the current upstream code audit

The source seam is real, but it is not yet wired through `InkColdStore`:

- `TwoPriorityExpertScheduler::ReadChunkFn` already receives `file_idx`, 64-bit offset, destination and length, and `StreamExpertReq::make_three_proj()` can describe three independent spans.
- The current `InkColdStore::open()` does **not** accept a source reader. Its `sched_.start()` callback explicitly ignores `file_idx` and calls `read_raw(off, dst, len)` against one owned file descriptor/handle. `InkColdExpertDesc` also still stores one `file_off`, one body length and one down offset. Therefore the scheduler API alone does not make GGUF streaming possible.
- The minimal integration seam is an alternate/injected read callback plus a descriptor/request path that preserves the existing native `.strata` open path. Native descriptors must continue to resolve to the existing direct-file reader; GGUF descriptors resolve through validated source IDs and offsets. Avoid changing the meaning of native `file_off`.

The current GGUF loader also needs metadata work before descriptors can be built safely:

- `GgufAdapter::tensor_ptr()` calls `GgufModel::find(name, &shard_index)` and returns `shard(shard_index).tensor_data(tensor)`, but `LayerExpertMeta` retains only raw pointers and per-expert strides. It does not retain source/shard identity, tensor file offset, or shard length. The descriptor builder must capture those from the actual shard/tensor metadata while it is available; pointer arithmetic alone is not a durable source contract.
- The loader currently materializes each native `GGUF_RAW` expert body by copying gate/up/down bytes into the canonical body layout, then calls `release_mapped_pages()` on the source ranges. A streamed path must branch before that eager copy/release behavior, retain the owning `GgufModel`/mappings for the full reader lifetime, and keep the resident path unchanged for ineligible formats.
- Fused gate/up tensors need an explicitly validated split into gate and up spans using their actual tensor geometry. A single fused span must not be silently treated as two independent projection payloads.

Scheduler behavior relevant to lifetime and correctness:

- Demand reads call the source callback once per non-empty projection span and publish each span's readiness after that callback returns. The demand path currently does not chunk a large span or inspect cancellation between spans; prefetch has chunk-boundary cancellation/preemption. The first adapter should keep demand reads bounded by validated expert/projection spans and must not advertise partial bytes as ready.
- `InkColdStore::close()` stops/joins the idle preloader and scheduler before closing its file handle and releasing the ring. This is a useful lifetime pattern: a GGUF source owner must likewise remain alive until scheduler workers have joined. The GGUF model/mappings must be released after, never before, that join.

These are integration gaps, not defects in the generic scheduler. The design should add the adapter at the `InkColdStore` boundary and preserve the existing native path and its tests.


## 11. Recommended first implementation boundary

Prefer one cache/scheduler implementation with a pluggable source reader over a second GGUF-specific cache. The existing scheduler already models source-indexed projection spans, while duplicating the LRU, slot pinning, prefetch promotion, readiness and generation logic would create two implementations of the same concurrency contract.

Keep the public native `open(strata_path, ...)` behavior as-is. Internally, let it construct the existing native reader and route through the same private initialization path as a new reader-backed entry point. The reader contract should own source-specific semantics:

- `read(source_id, offset, dst, bytes) -> bool` with validated source IDs and 64-bit bounds;
- native reader retains its current direct-I/O alignment, fallback and file-handle behavior;
- GGUF reader performs bounded copies from already-open shard mappings and makes no O_DIRECT claim;
- the scheduler callback captures shared ownership of the reader/source set, and `close()` joins workers before releasing that ownership.

The cache descriptor/request path must also become span-aware. A callback alone is insufficient because current `demand_begin()` and `prefetch_hint()` derive one aligned contiguous file range from `file_off/body_bytes/dn_off`. GGUF requests must instead enqueue the validated gate/up/down spans through `make_three_proj()`, preserving each source ID, source offset and destination offset. Native requests should continue using the existing contiguous split path.

This keeps one implementation of slot ownership and scheduler policy, but it does require a carefully isolated second request-construction path. Do not force GGUF mappings through native sector alignment or padded reads. The first implementation should keep prefetch disabled for GGUF until its split-span cancellation and accounting behavior has dedicated tests.


## 12. Concrete descriptor contract derived from the current GGUF reader

The current reader exposes enough information to build stable descriptors without retaining tensor pointers as the descriptor itself:

- `GgufModel::find(name, &shard_index)` returns both the tensor metadata and the owning shard index.
- `TensorInfo` contains `shape`, `type` and a shard-relative `offset`.
- `GgufFile` exposes `data_start()`, `file_size()` and `tensor_data()`.
- `GgufModel::in_bounds(tensor, shard_index)` checks the computed payload size against the shard's data region.
- The absolute byte offset for the source reader is therefore `shard.data_start() + tensor.offset`; it is not the virtual pointer value and not an offset into a hypothetical native Section 4.

A descriptor should contain a fixed three-entry projection array. Each entry should carry at least:

- source ID (an index into an immutable per-model shard/source table);
- absolute source byte offset;
- byte length;
- destination byte offset in the canonical expert body;
- quantization type and validated tensor geometry (or a stable reference to immutable validated metadata).

The enclosing expert descriptor should carry the expert key/layer/expert index, total canonical body bytes, canonical down offset, format/representation flags, and a descriptor-generation or model identity to prevent reuse across a reloaded model. Do not store raw mapped pointers in the descriptor. The source table owns the `GgufModel` and its shard mappings.

### Descriptor construction rules

For each projection tensor, construction must:

1. Resolve the tensor name through `find(name, &shard_index)` and reject missing tensors or an invalid shard index.
2. Require `in_bounds(tensor, shard_index)` and a nonzero `tensor_payload_bytes(tensor)`.
3. Validate the expected rank, dimensions, expert count and exact quantization type against the active Inkling model configuration; do not infer geometry from the pointer or stride alone.
4. Require the total payload to divide exactly by the physical expert count. Compute per-expert stride only after this check.
5. Compute `tensor.offset + expert_index * per_expert_stride` with checked multiplication/addition, then add `data_start()` with checked addition. Verify the resulting span remains inside that shard's file size.
6. Validate destination ranges with checked arithmetic: every non-empty destination span must lie within `body_bytes`, and the three destination ranges must not overlap unless a format explicitly defines an alias (the initial implementation should reject aliases).
7. Verify per-expert byte sizes are compatible with the quantization block geometry and exactly match the canonical body layout expected by the consumer. No padding, conversion or repacking is implicit in this reader.

### Fused gate/up and readiness semantics

The current loader has both separate gate/up tensors and a fused `ffn_gate_up_exps.weight` form. For separate tensors, spans 0 and 1 map to gate and up respectively, and span 2 maps to down. For a validated fused tensor, span 0 carries the complete fused gate+up payload, span 1 is an empty span, and span 2 carries down. This matches the scheduler's current three-slot readiness model: an empty span is completed successfully, so `wait_gate_up()` still waits for both readiness flags. The fused tensor's geometry and byte layout must be checked against the exact consumer expectation; do not split its bytes into two invented offsets.

The canonical destination offsets must match the current loader's 32-byte expert header and its computed `dn_offset`: gate starts after the header, separate up follows gate, and down starts at `dn_offset`. These offsets must be derived from the validated canonical body layout, not guessed from tensor ordering.

### Initial eligibility gate

The initial streaming path should accept only raw expert payloads whose quantization type and layout are already consumed directly by the current CUDA expert path, with exact byte parity to the resident loader. Keep NVFP4-to-SF4 conversion, any scale-dependent repacking, unsupported fused layouts, and any tensor needing transformation on the existing resident path. In particular, the loader's current `is_nvfp4_to_sf4` branch is a conversion path, not evidence that the source NVFP4 bytes can be streamed directly as SF4.

### Source-table and lifetime invariant

Assign source IDs by immutable shard-table position for the lifetime of one loaded model. The reader must reject negative/out-of-range IDs and check `offset <= file_size` and `bytes <= file_size - offset` before touching the mapping. A model reload creates a new source-table identity; requests/descriptors from the previous generation must be rejected or drained before the old model is destroyed. The reader's shared owner must outlive all scheduler callbacks, and shutdown order remains: stop new submissions, stop/join scheduler workers, then release the source table and mappings.


## 13. Prefer the existing shard `pread_at()` API over pointer-based reads on POSIX

A further reader audit found an existing capability that improves the proposed source adapter: `GgufFile::pread_at(offset, dst, bytes)` already performs bounds-checked reads against the owning shard. On POSIX it uses the shard's file descriptor with `pread()` (retrying `EINTR` and handling partial reads); its source comment explicitly describes this as reading into the owning pool without faulting the model mapping into RSS. On Windows it copies from the existing mapping.

Therefore the first GGUF source reader should call the owning shard's `pread_at()` with the descriptor's absolute file offset, rather than dereferencing `tensor_data()` pointers. This avoids introducing a new pointer-copy path on Linux and reuses the reader's existing file-bound checks and thread-safe positional-read semantics. It is still buffered `pread()`, not `O_DIRECT`, and does not prove a hard bound on total host RAM or OS page-cache residency.

This changes one implementation detail in Sections 11 and 12: retain the `GgufModel`/shard owners because `pread_at()` needs their open file handles (and Windows uses their mappings), but the POSIX hot path need not read by dereferencing mapped tensor pointers. The tensor metadata remains the authority for source offsets and payload bounds. Keep the existing mapped pointer path only as a documented platform fallback inherent in `GgufFile::pread_at()`, not as the primary POSIX design.


## 14. Canonical GGUF expert header must be synthesized before projection readiness

The streamed body is not just the concatenated tensor payloads. The current resident loader writes a 32-byte `GgufExpertHeader` at body offset 0 before copying the projection bytes. Its fields are:

- magic `0x47475546`;
- gate/up GGML type IDs;
- down GGML type ID;
- flags (currently zero for split gate rows followed by up rows);
- per-expert gate, up and down scales;
- reserved zero.

The CUDA consumer reads this header to select GGUF row decoders and apply the correct scales. A source-reader callback that only copies gate/up/down spans would leave the ring slot with an invalid header. The GGUF request path must initialize the header and any canonical padding for the selected expert before enqueueing the request, and only publish projection readiness after the header and the corresponding payload bytes are valid. Header construction should use the exact same metadata and scale values as the current resident `emit_expert` path; do not assume every scale is 1.0.

For fused gate/up, the resident loader copies the entire fused per-expert payload at body offset 32 and the CUDA kernel interprets it as the canonical gate rows followed by up rows. Preserve that exact byte sequence and validate its shape/stride against the expected `2 * inter` rows. The scheduler request uses a non-empty fused span 0 and an empty span 1; the empty span completes the second readiness flag, while span 0's completion gates the actual fused bytes. For separate gate/up, use two non-overlapping spans at the resident loader's exact destination offsets.

The CUDA GGUF header declares the supported type gate through `ink_gguf_has_gpu_kernel(type)`. Use that current consumer capability check (and any path-specific restrictions) as an eligibility filter rather than assuming every valid GGUF quant type is consumable. Keep types requiring conversion/repacking on the resident path. In particular, the resident loader's NVFP4-to-SF4 branch changes both payload representation and header/body layout; it cannot be streamed by copying the original NVFP4 payload bytes into a GGUF_RAW body.

Finally, the body padding and `dn_offset` must reproduce the resident loader's canonical calculations exactly (including 32-byte alignment). A parity test must compare the complete constructed body, including header, payloads, padding and down offset, against the bytes produced by the resident loader for the same layer/expert.


## 15. CUDA hybrid execution path and exact integration boundary

The current CUDA hybrid path changes the intended meaning of “GGUF ColdStore integration”: a tier-2 cold expert is **not** read straight from the ColdStore ring by a CUDA kernel on every decode visit.

The current path is:

1. `InkExpertDev` is a 16-byte device-side descriptor. Its documented tier contract is `0 = GPU VRAM`, `1 = pinned host`, and `2 = CPU hybrid (skip on GPU)`.
2. The CUDA router/tail logic identifies tier-2 experts as cold. CUDA MoE/prefill kernels skip entries with `tier > 1`; the cold-mask path specifically tests `tier == 2`. Preserve both conditions; do not introduce a new tier value or reinterpret tier 1.
3. For decode, `InkHybridEngine`'s mapped doorbell sends the routed expert IDs and activation to the host worker pool. The master thread calls `InkColdStore::demand_begin()` for entries whose `InkHostExpertMeta` has `cold_ssd == true` and `body == nullptr`.
4. The worker waits for gate/up readiness, evaluates gate/up on the CPU while the down projection read proceeds, waits for down, then completes the expert result. The host master unpins the cold slot after the worker jobs finish and before acknowledging the doorbell sequence. The CUDA graph consumes the returned activation/result through the existing doorbell protocol.
5. The dynamic promotion ring is a separate path: it can obtain a cold body with `demand_wait()`, copy it into a VRAM slot, and publish a tier-0 `InkExpertDev`. On eviction it restores a tier-2 descriptor. The promotion code holds cold slots pinned while the H2D copy is in flight and unpins them after the promotion batch.

This makes the narrow first integration point the **host expert source/body lifecycle**, not a new CUDA kernel or a direct SSD-to-GPU DMA path:

- Build GGUF descriptors and source reads into the existing ColdStore slot/body layout.
- Populate `InkHostExpertMeta` with the exact canonical body byte count, `dn_off`, GGUF raw format codes and `cold_ssd=true`, while leaving `body=nullptr` for SSD-only experts.
- Preserve the existing `InkHybridEngine` demand/wait/unpin and doorbell acknowledgement ordering. The source/model owner must outlive the worker pool and all pending ColdStore reads.
- Ensure promotion can request the same canonical body and keep its slot pinned until the asynchronous H2D copy completes. The promotion/eviction metadata must preserve the existing tier-2/tier-0 transitions and original host bookkeeping.
- Do not claim that a tier-2 expert is evaluated by the GPU directly from the ring. It is CPU-evaluated in the decode hybrid lane unless promoted into VRAM.

The first implementation should therefore target the single-token decode hybrid path and prove exact body parity plus doorbell/pinning lifetime. Do not silently include the multi-token prefill streamer: its separate ping-pong DMA path is designed for host-resident experts and CUDA kernels, and needs its own source-read, staging and parity design before GGUF ColdStore can participate. Likewise, do not assume the optional row-sharded verify path applies: its planner explicitly requires resident `hm.body` pointers and rejects cold-slot experts.

### Required integration tests from this execution path

- A tier-contract test that verifies cold GGUF experts remain tier 2 and are skipped by the GPU expert kernels, while promoted experts become tier 0 and are dispatched normally.
- A doorbell test that proves the source slot remains pinned from `demand_begin()` through gate/up evaluation, down completion, and worker completion, and is unpinned before the doorbell acknowledgement.
- A promotion test that holds the cold slot through H2D completion, then verifies tier-0 publication; eviction must restore tier 2 without stale source pointers.
- A negative test proving the row-sharded verify planner does not dereference `hm.body == nullptr` for cold experts; cold experts must continue through the demand/wait path or be explicitly unsupported for that mode.
- A prefill eligibility test that confirms GGUF ColdStore experts are not routed into the existing host-resident ping-pong streamer until a separate implementation exists.
- End-to-end parity of the complete canonical GGUF body and CPU hybrid output against the existing resident GGUF path, with no change to the native `.strata` path.


## 16. Critical loader-wiring audit: generic cold hooks are not GGUF activation

A second pass through the current upstream `engine/src/inkling2/cuda/ink_runner.cuh` establishes an important implementation boundary: the CUDA hybrid layer contains generic `cold_ssd` / `InkColdStore` handling, but the current GGUF expert-loading loop does not wire GGUF descriptors into that path.

### What the current GGUF runner actually does

- It computes `target_tier` (GPU, peer GPU, or host hybrid) and allocates `h_arena_base` for the host-tier body budget.
- It then calls `mf.read_expert_body(di, ...)` for the expert bodies. This also happens in the parallel repack branch, where raw bodies are read before GGUF-to-SF4 conversion or pass-through.
- For a host-tier expert, it copies the complete `layer_bodies[r]` into `h_arena_base + dst_off[di]` and fills `hybrid.host_meta[key].body`, `body_bytes`, `dn_off`, `gu_code`, `dn_code`, and `hybrid.orig_host_off[key]`.
- In this GGUF loading loop, the host metadata is therefore RAM-resident (`body != nullptr`); this loop does not construct GGUF source descriptors, set `cold_ssd`, or attach a GGUF-backed `hybrid.cold_store`.

The `InkHybridEngine` does contain generic consumers for cold metadata: the M=1 doorbell can call `demand_begin()` and evaluate from the returned slot, and the M>1 / SSD-only streaming path can demand-read cold bodies into the ping-pong staging buffers before H2D. Promotion can also demand a cold body and copy it to VRAM. These are reusable execution mechanisms, but their presence alone does not make the current GGUF loader SSD-backed.

### Correct first integration seam

The GGUF branch must be introduced **before** the `mf.read_expert_body()` / `layer_bodies` eager materialization stage, not after `host_meta` has already been populated. The loader must decide per expert whether it is:

- GPU resident (existing path);
- peer-GPU resident (existing EP2 path, where enabled);
- host-RAM resident (existing path); or
- GGUF ColdStore-backed, with no resident body pointer and a validated source descriptor.

For the fourth case, initialization must explicitly:

1. Construct and validate the source descriptor from the GGUF `TensorInfo` and shard table before any mapping is released or metadata context is lost.
2. Initialize/configure the shared `InkColdStore` source-reader path and keep the `GgufModel` / shard readers alive for the lifetime of every worker and in-flight request.
3. Set `InkHostExpertMeta.body = nullptr`, `cold_ssd = true`, and the canonical `body_bytes`, `dn_off`, `gu_code`, and `dn_code` that the host evaluator and ping-pong DMA path require.
4. Define the tier-2 descriptor bookkeeping and `orig_host_off` behavior for promotion/eviction without pretending a resident host-arena offset exists. GPU kernels must continue to skip tier 2.
5. Ensure the M=1 doorbell, M>1 ping-pong H2D path, promotion, copyback, eviction, and shutdown all pin/unpin and retain the source safely. The M>1 cold path is already present generically; it must be exercised with GGUF sources rather than excluded by assumption.
6. Reconcile mode gates: `ssd_only` changes dispatch and staging behavior, while `exact_prepare()` explicitly declines when `ssd_only` is true. Exact-lane behavior must be documented and tested rather than assumed to work with a GGUF cold source.

### Loader hazards to address before implementation

- The current `need_sf4_repack` branch reads every raw expert body before conversion. A ColdStore eligibility decision must be made before this read; experts requiring repack must remain on the existing resident path unless a separate streaming conversion design is implemented.
- The current host arena size and `dst_off` calculation assume host-tier bodies are materialized. Cold-backed entries must not consume this full-body RAM budget, but still need canonical body-size metadata and safe promotion staging.
- The current tier-2 initialization stores an arena-relative `body_off` in `InkExpertDev` and `orig_host_off`. For a cold-only body this offset is not a valid host body location. Promotion eviction and any descriptor restore must be redesigned around an explicit nonresident representation, not a fabricated offset.
- `InkHybridEngine::tier_round()` currently promotes only when `im.body` is non-null, whereas the separate periodic `step_promote()` path can demand a cold body. The adaptive tier path therefore needs either a cold-aware extension or an explicit initial exclusion for cold-backed experts.
- `exact_prepare()` requires the pinned host arena and returns early for `ssd_only`; cold GGUF must not accidentally enter the exact graph path that stages from `h_sec4_pinned`.

### Revised implementation order

1. Keep the existing resident GGUF path unchanged as the control path.
2. Add descriptor construction and eligibility decisions before eager body reads; initially accept only raw GGUF formats consumed directly by the current host evaluator / CUDA streamer.
3. Add source-reader initialization, ownership and shutdown ordering to the GGUF loader.
4. Wire only the static tier-2 cold path first, including M=1 doorbell and M>1 ping-pong staging, while explicitly disabling adaptive tier and exact graph for this first slice if their cold semantics are not implemented.
5. Add promotion/eviction and copyback only after source-slot pinning and tier-2 restoration are proven.
6. Keep repack-required formats, Layer-Split peer overflow, and any unsupported GGUF layouts on the resident path.

This finding supersedes any implication in Section 15 that the current GGUF loader already activates the generic CUDA ColdStore path. Section 15 describes the execution mechanisms available in `InkHybridEngine`; this section records the missing loader/source wiring in the current runner. No runtime change or test execution is claimed.


### `--ssd-experts` is not proof of CUDA GGUF disk residency

The CUDA backend passes `opts.ssd_experts` and `opts.ram_experts_gb` into `InkCudaModel::load_from_model_file()`. In the inspected GGUF/HF host-spill branch, however, if `safe_host_ram_cap()` is below the planned host bytes, the code emits a note that the soft RAM cap is exceeded and then still calls `hybrid.alloc_host_arena(uh)` for the full host-tier budget. The subsequent expert loop copies each complete `layer_bodies[r]` into that arena and stores a non-null `host_meta[key].body`.

Therefore, for this current GGUF/HF CUDA path, do not interpret `--ssd-experts` or a zero RAM cap as evidence that expert bodies are actually left on disk or that host RAM is bounded. The source-backed CPU path in `ink_cpu_backend.cpp` is a separate implementation and must not be conflated with CUDA GGUF loading. A future CUDA GGUF ColdStore implementation must change the residency planner and arena sizing as well as add the reader callback; merely toggling `cold_ssd` after the current allocation would not solve the memory problem.



## 17. Residency planner and host-arena split: exact GGUF CUDA insertion point

The current upstream audit of `engine/src/inkling2/cuda/ink_runner.cuh` (main at the implementation base) narrows the planner change to a specific sequence. The existing `target_tier` pass is already the correct place to choose VRAM/peer/host placement, but its tier-2 accounting currently assumes every host expert will have a materialized body.

### Existing planner behavior

- `safe_host_ram_cap(ram_experts_gb, ssd_experts)` returns zero for `ssd_experts == true` or `ram_experts_gb == 0.0` (unless the elastic override is active).
- The GGUF/HF placement pass assigns tier 0/1 when VRAM placement succeeds and tier 2 when it does not. In the one-GPU case, tier 2 contributes an aligned full body to `uh`; `n_host_experts` counts all tier-2 entries.
- The later host-arena allocation compares `ram_cap` with `uh`, but for non-native formats it only prints a soft-cap warning and still calls `hybrid.alloc_host_arena(uh)`.
- The `dst_off` pass then assigns every tier-2 expert an offset in that host arena.
- Finally, every layer is eagerly materialized by `mf.read_expert_body()`; the tier-2 upload branch copies the full body to the arena and records a non-null `host_meta[key].body` plus `orig_host_off[key]`.

This means `target_tier == 2` currently means “host-resident hybrid body”, not “disk-backed”. The planner must distinguish those two residency classes without changing the existing `InkExpertDev::tier == 2` execution contract.

### Minimal planner algorithm

For the first implementation, retain the current GPU placement decisions and add a separate per-expert residency classification after the existing target-tier decision:

1. Build/validate GGUF source descriptors for candidates before any call to `mf.read_expert_body()`. Eligibility must include: GGUF_RAW representation, no `need_sf4_repack`, supported `ink_gguf_has_gpu_kernel()` type IDs for the actual host/CUDA consumer path, validated fused/separate gate-up geometry, exact canonical body sizing, and all source spans in bounds.
2. Keep tier 0 and tier 1 unchanged. For tier 2, classify each entry as either host-RAM resident (existing behavior) or GGUF ColdStore-backed (eligible, and selected by the configured SSD/RAM policy). Ineligible entries remain on the existing resident/repack path; do not silently make unsupported formats cold.
3. Split the current `uh` total into at least `uh_ram` and `uh_cold`. Only `uh_ram` contributes to `hybrid.alloc_host_arena()`, pinned/pageable arena sizing, and host `dst_off`. Cold entries still contribute to canonical metadata, descriptor/cache sizing and maximum-body staging requirements, but not to a full-body host arena reservation.
4. Build host destination offsets only for tier-2 RAM-resident entries. Cold entries must not receive a fabricated arena offset. Keep a distinct residency flag/table (or a strongly typed enum) so the code cannot confuse “tier 2, RAM body” with “tier 2, cold source”.
5. In the layer loop, branch before both the parallel `raw_bodies` read and the ordinary `mf.read_expert_body()` call. For cold entries, synthesize the canonical 32-byte GGUF header and queue the validated projection spans; do not create a full `layer_bodies[r]` vector. The existing resident/repack logic remains the control path for all other entries.
6. Initialize cold `InkHostExpertMeta` with `body = nullptr`, `cold_ssd = true`, exact canonical `body_bytes`, `dn_off`, `gu_code` and `dn_code`. Keep the device descriptor at tier 2 so GPU expert kernels continue to skip it.
7. Make `orig_host_off` explicitly nonresident-aware. Promotion may demand the cold body and pin its slot through H2D; eviction must restore a tier-2 descriptor without treating `orig_host_off` as a valid host-arena address. Audit every promotion, copyback, eviction and fallback consumer before enabling this state.

The policy choice must be explicit: `ssd_experts`/zero RAM cap should select cold residency only for eligible GGUF entries after the source reader exists. Until then, preserve today's resident fallback or fail clearly; never silently exceed the requested RAM policy while claiming SSD residency.

### First implementation cut and exclusions

The smallest safe code slice is one GPU, static tier-2 residency, no EP2 and no Layer-Split. Keep adaptive `tier_mode` disabled for cold-backed entries because `tier_round()` currently assumes `im.body` is non-null for its ordinary promotion route. Keep exact graph disabled because `exact_prepare()` returns early under `ssd_only` and its staging table is built from resident pinned bodies. The initial validation target should be the M=1 decode doorbell path; enable the M>1 ping-pong path only after proving its separate source-read/staging/pinning contract with GGUF descriptors. Promotion/eviction should follow only after the static cold path passes parity and lifetime tests.

### API and ownership detail still required

The planner receives an `InkModelFile` abstraction (`mf`), while source descriptors belong to the GGUF adapter/model. Add a narrow, capability-checked metadata API on that abstraction (or a GGUF-specific accessor guarded by `is_gguf`) that can return a validated per-expert descriptor without materializing the body. It must not expose raw pointers as durable source identifiers. The GGUF adapter must retain the owning `GgufModel` and shard file handles until the ColdStore worker pool has stopped. The normal `read_expert_body()` API remains unchanged for resident experts.

### Evidence boundary

The audited source locations are the current upstream `ink_runner.cuh` planner and load loop (including `safe_host_ram_cap`, `target_tier`, `uh`, `alloc_host_arena`, `dst_off`, `mf.read_expert_body` and the tier-2 host metadata branch), plus `GgufAdapter::LayerExpertMeta` and `read_expert_body()` in `ink_gguf_loader.h`. This is a source-level design audit only. No runtime code, tests, MSI validation or performance result is claimed.



### Existing model-file API and option propagation

The current abstraction is `InkModelFile` in `engine/src/inkling2/ink_manifest.h`. It owns `std::unique_ptr<GgufAdapter> gguf_adapter` for GGUF input and already dispatches `expert_directory()`, `read_section1()` and `read_expert_body()` by `ModelSourceKind`. The least invasive metadata seam is therefore a GGUF-only descriptor/source accessor forwarded by `InkModelFile`, rather than having `ink_runner.cuh` reach into tensor names or duplicate the loader's layout logic.

The CUDA backend's `init(const InkModelFile& mf, const BackendOpts& opts, ...)` passes `opts.vram_experts_gb`, `opts.ram_experts_gb` and `opts.ssd_experts` unchanged into `InkCudaModel::load_from_model_file(mf, ...)`. The CLI/options plumbing is therefore already present; the missing behavior is in the GGUF residency planner and adapter contract, not in adding a new command-line flag.

Because `InkModelFile` currently owns the adapter through a `unique_ptr`, an asynchronous ColdStore callback must not capture an unowned raw adapter pointer and outlive its owner. Either make the source-reader state independently shared-owned by the ColdStore worker callbacks, or enforce and test that the `InkModelFile` remains alive until the hybrid worker pool and ColdStore scheduler have fully stopped. In either design, model reload/cleanup must drain the asynchronous readers before resetting `gguf_adapter`.



## 18. Existing hybrid consumers: cold-aware paths and explicit exclusions

A second source audit of `ink_hybrid.cuh` and the model's elastic/tiering consumers confirms that the hybrid engine already contains useful cold-source execution paths, but they are not interchangeable. The initial GGUF implementation must select a narrow supported subset rather than assuming every host-expert path accepts `body == nullptr`.

### Cold-aware execution paths already present

- **M=1 non-exact doorbell:** before dispatch, the master thread calls `demand_begin(key, layer, generation, slot)` for entries with `cold_ssd && !body`. The worker waits for gate/up, evaluates while down is pending, then waits for down. The master unpins the slot only after worker jobs have completed and before acknowledging the doorbell. This is the best first decode target.
- **M=2..16 SSD-only ping-pong:** the `M <= 16 || ssd_only` branch builds the active expert set, classifies off-GPU experts with `body != nullptr || cold_ssd`, plans cold waves, starts demand reads, waits for gate/up and down, stages the bodies to VRAM, and retains each pinned slot until its DMA event has completed. This is a separate supported route, conditional on the model actually entering `ssd_only`.
- **M>16 ping-pong:** the final branch uses the same `is_off_gpu` predicate and therefore recognizes cold entries. It shares the chunked prefill staging mechanism and its pin-until-DMA-complete discipline.

### Mixed-residency gap in ordinary M=2..16 mode

In the first `M <= 16 && !ssd_only` branch, `host_list` is populated only when `host_meta[key].body != nullptr`. A cold-only expert (`body == nullptr && cold_ssd`) is therefore not included in the ordinary host miss list, even though the broader `is_off_gpu` predicate recognizes it elsewhere. The later cold-wave logic is in the `M <= 16 || ssd_only` alternative, not in this branch.

Consequently, a future mixed RAM + GGUF-ColdStore configuration must not claim generic M=2..16 support by merely setting `cold_ssd`. Either route such configurations through the SSD-only wave path, or implement and test a deliberate mixed-residency scheduler that includes cold entries without breaking CPU/GPU miss sharing. The narrow initial scope should avoid this mode until that work is complete.

### Promotion and adaptive tiering

- `step_promote()` is cold-aware: it accepts `!body && cold_ssd`, obtains a ColdStore demand slot, copies the body to the promotion pool, and unpins after the promotion stream is synchronized.
- When a promoted cold expert is later evicted from the promotion slot, its demotion descriptor uses `orig_host_off[key]`. For a genuinely cold-only key this value is intentionally zero; correctness depends on tier-2 dispatch ignoring `body_off` and resolving the source through `host_meta.cold_ssd`/ColdStore. This needs a dedicated promote-then-demote test before enabling promotion for GGUF.
- `tier_round()` is not cold-aware: it explicitly skips entries whose `host_meta.body` is null. Do not enable the adaptive tier policy for cold-only GGUF entries in the first cut.
- `tier_shrink()`/elastic VMM paths use `orig_host_off` and resident host-body reload callbacks. The separate elastic eviction path copies from VRAM into a host arena and sets `cold_ssd=false`; its regrow path refuses entries without `host_meta.body`. These paths must remain disabled for cold-only GGUF until their state transitions are redesigned.
- The ordinary M=1 doorbell is explicitly gated by `!exact_mode`. The exact graph preparation path assumes resident/pinned bodies and has an `ssd_only` early-return. Exact mode is out of scope.

### Cleanup and asynchronous ownership

`InkHybridEngine::close()` stops and joins the master and worker threads before resetting `cold_store`, then releases pinned arenas and other resources. Preserve this order. The GGUF source-reader owner must remain valid until after those workers and the ColdStore scheduler have stopped; do not let the callback retain only a raw pointer to a temporary adapter or shard table.

### Supported first-cut matrix

| Execution mode | Existing cold-aware mechanism | First-cut decision |
|---|---|---|
| M=1, non-exact, static tier 2 | Doorbell demand + CPU evaluation | **Target first** |
| M=2..16, SSD-only | Cold waves + ping-pong DMA | Follow after M=1 parity |
| M=2..16, mixed RAM + cold, non-SSD-only | Ordinary host list omits cold-only entries | Exclude until redesigned |
| M>16 | Cold-aware ping-pong predicate | Later validation |
| Dynamic promotion | Cold-aware demand/copy; demotion relies on zero `orig_host_off` | Exclude until round-trip test |
| Adaptive `tier_round` | Skips `body == nullptr` | Exclude |
| Elastic VMM / regrow | Resident host-arena assumptions | Exclude |
| Exact graph | Resident/pinned assumptions; SSD-only early-return | Exclude |

This section is an implementation boundary, not a claim that the GGUF source adapter has been implemented. No runtime code or tests were changed or executed.


## 19. GGUF request construction, three-span slot layout and cancellation boundary

A focused audit of the current upstream `InkColdStore` and `TwoPriorityExpertScheduler` establishes that the scheduler's request type is already expressive enough for three GGUF projection spans, but the current ColdStore API is not wired to use that capability.

### What the current interfaces actually support

- `StreamExpertReq` contains three `ExpertProjSpan` entries. Each span carries its own `file_idx`, source `file_off`, destination `dst_off`, and byte count. `make_three_proj()` copies those spans and sets `n_spans = 3`; it does not validate their bounds, overlap, alignment, or destination layout.
- `TwoPriorityExpertScheduler::ReadChunkFn` already receives `file_idx`. This is the natural stable source selector for a GGUF shard index. The current `InkColdStore::open()` callback explicitly ignores that argument and calls `read_raw()` against one native file descriptor/handle.
- `run_demand()` processes the spans in array order. It reads span 0, publishes projection 0 readiness, then span 1 and publishes projection 1, then span 2 and publishes down readiness. Consequently, CPU gate/up work can overlap the down read once both first spans are ready, but the two gate/up reads themselves are currently serial on one scheduler worker.
- For a three-span request, a zero-byte span is still published ready. This permits fused gate+up to be represented as the complete fused payload in span 0 and an empty span 1, while preserving the existing `wait_gate_up()` contract.
- The scheduler's demand path does not split large spans into chunks and does not check cancellation between spans. The chunk-boundary cancellation/preemption logic exists in `run_prefetch()`, not `run_demand()`. Do not claim prompt cancellation or demand preemption between GGUF projections until that path is extended and tested.

### Proposed GGUF demand request

Keep the existing native `demand_begin()` and `make_contiguous_split()` behavior unchanged. Add a separate descriptor-driven GGUF request path which:

1. Acquires and pins a slot using the same LRU/slot-state machinery, but uses a zero head-pad layout and validates that the canonical body fits the slot stride.
2. Writes the synthesized 32-byte `GgufExpertHeader` into the slot before enqueueing the request. The header must contain the expert's actual type IDs and per-projection scales, not assumed defaults.
3. Builds the three source spans from validated GGUF tensor descriptors. For each tensor, the source offset is the shard's `data_start() + TensorInfo::offset`; `file_idx` is the stable shard index; `dst_off` is the exact canonical body offset expected by the existing GGUF_RAW consumer.
4. Calls `StreamExpertReq::make_three_proj()` and enqueues it as demand. The read callback dispatches `file_idx` to the corresponding live shard reader and performs a bounds-checked positional read (the existing `GgufFile::pread_at()` is the audited candidate).
5. Returns the slot base as the body pointer, with readiness observed through the existing `wait_gate_up()`, `wait_down()` and `wait_all()` APIs. On any failed span, the caller must treat the body as unusable, release the pin, and propagate the read error.

The descriptor validator, not `make_three_proj()`, must enforce: valid shard IDs; checked addition for absolute offsets and byte lengths; source ranges within each shard; destination ranges within `body_bytes`; non-overlapping destination ranges; expected tensor geometry and byte counts; and exact agreement with the resident loader's canonical offsets.

### Slot destination layout

The slot stores the same canonical GGUF_RAW body that the resident path currently emits:

- Bytes 0–31: synthesized GGUF expert header.
- Separate gate/up: gate payload at its canonical offset (normally 32), up payload immediately after the gate region at the exact resident-loader offset, and down payload at the canonical `dn_off`.
- Fused gate/up: the complete fused GU tensor is one source span targeting its canonical GU destination; span 1 has zero bytes and is therefore marked ready by the scheduler. Do not invent separate gate and up source ranges inside a fused tensor.
- Down: its independent tensor span targets the canonical `dn_off`, preserving any required gap/padding between GU and down.

All offsets and padding must match the resident `emit_expert()` result byte-for-byte. The descriptor must not infer the destination layout solely from source tensor order. Header and any required padding must be initialized before readiness is published; the source reads must never overwrite the header.

### Source-reader and lifetime contract

The callback's `file_idx` must resolve through an owned shard-reader table, not a temporary vector or raw pointer into an adapter that may be destroyed. The source-reader state and every shard handle must outlive all scheduler workers and in-flight reads. Shutdown must stop/join the scheduler before releasing that state. Validate source bounds both when constructing descriptors and at the read boundary so stale/corrupt descriptors fail closed.

The existing POSIX `pread_at()` path is positional buffered I/O; it is not evidence of `O_DIRECT`, bounded process RSS, or bounded OS page cache. The Windows implementation uses its mapping-copy path. Keep those memory and I/O claims separate from the bounded pinned ring.

### First implementation boundary

- Implement demand-only GGUF three-span requests first; leave GGUF speculative prefetch disabled. The prefetch binder and request construction currently assume one contiguous native-file range, even though the scheduler can iterate multiple spans.
- Preserve the native contiguous path byte-for-byte and keep its current `.strata` alignment/direct-I/O behavior.
- Add tests for separate and fused GU layouts, three different shard/source IDs, exact destination offsets, empty-span readiness, read failure in each projection, oversized spans, and shutdown while reads are in flight.
- Extend demand cancellation/chunking as a distinct scheduler change with dedicated tests; until then, cancellation may only be relied upon at the existing scheduler stop/join boundary, not between projections.

This section narrows the API design; it does not claim that GGUF source reading has been implemented. No runtime code, tests, MSI validation, or performance measurements were performed.


## 20. Slot reservation, readiness errors and stale-request safety

A final audit of the current slot lifecycle and hybrid consumers sharpens the implementation contract. Three distinct concerns must be handled separately: slot ownership, per-projection I/O failure, and request generation.

### Slot allocation and zero-head-pad layout

The current native demand path computes a sector-aligned file offset and stores a nonzero `head_pad` in the slot. It returns `pool + slot_base + head_pad`, and the contiguous scheduler request is built around the aligned file range. A GGUF request must not reuse that arithmetic.

Add a dedicated descriptor-driven demand allocator which:

1. Validates `body_bytes <= slot_stride_` with checked arithmetic before acquiring a slot.
2. Uses the existing LRU/pin/io_active ownership rules to reserve a slot, removes the evicted key from `where_`, sets the new key, sets `head_pad = 0`, increments the pin and in-flight I/O count, and resets the slot readiness state.
3. Returns the slot base (not a sector-adjusted pointer) as the canonical GGUF_RAW body address.
4. Initializes the entire canonical body region deterministically before enqueue: write the 32-byte header and zero any required padding/gaps. Projection spans may write only their validated destination intervals.
5. Enqueues `make_three_proj()` with the exact canonical body length and three independently validated spans. It must not pass a fabricated aligned file offset or invoke native `make_contiguous_split()`.

The existing slot stride is computed from `max_expert_bytes` plus alignment allowance and is normally larger than the logical body. The new path should rely only on the explicit `body_bytes <= slot_stride_` check, not on the native head-pad allowance as proof of capacity.

### What the current scheduler guarantees on failure

`SlotProjState` has three states per projection: pending, ready and error. `wait_gate_up()`, `wait_down()` and `wait_all()` correctly return false when any requested projection is in error. The demand worker currently processes every span in order, publishes each span's ready/error state, continues to later spans after an earlier failure, and invokes the completion callback with aggregate `all_ok`.

The ColdStore completion callback decrements `io_active`; on failure, it removes the failed key from the cache map and marks the slot key free. This happens after the scheduler has published projection states and completed the request. Pinned ownership prevents eviction while the consumer still holds the slot pointer.

### Consumer-side error propagation gap

The existing M=1 CPU cold-expert evaluation route waits for gate/up, then supplies a `void` down-wait callback to `eval_expert*_h()`. The GGUF_RAW evaluator calls that callback before consuming down bytes, but the callback discards the boolean returned by `InkColdStore::wait_down()`. Therefore a down-projection I/O error can be lost at the evaluator boundary; the evaluator may continue using a slot whose down bytes are not valid. The M>1 CUDA staging route does check both `wait_gate_up()` and `wait_down()` and skips staging when either fails, so the two consumers are not equivalent.

Before enabling GGUF ColdStore in the CPU route, change the wait contract to propagate failure (for example, a boolean-returning callback/result) and make the evaluator abort that expert's contribution deterministically if down is not ready. Do not silently substitute zero-filled or partially written bytes as valid weights. The gate/up failure path must likewise avoid invoking the evaluator on a partially initialized body. Add fault-injection tests for read failure independently in span 0, span 1 and span 2, verifying no partial expert output is accepted.

The scheduler currently continues later spans after an earlier span fails. That is acceptable only if the consumer treats the entire expert request as failed; it must not infer that a later READY flag makes the overall body usable. A future fail-fast policy may stop remaining spans, but should be a separately tested scheduler behavior.

### Generation and slot-reuse contract

The slot readiness state records `active_key`, but not a request generation. Demand requests carry `gen`, and prefetch staleness uses layer/generation metadata, yet the demand worker does not check cancellation or generation between spans. Through the current InkColdStore::demand_begin() wrapper, a second lookup of a key already present in where_ reuses and pins the same slot instead of enqueueing another demand; the slot's io_active counter prevents LRU reuse while the original request is executing, and the completion callback decrements it only after the worker finishes. This is a wrapper-level property, not a general scheduler guarantee: TwoPriorityExpertScheduler::enqueue_demand() resets the supplied slot readiness before inspecting inflight_, and its duplicate handling is designed around prefetch promotion rather than deduplicating an already-running demand. A direct duplicate scheduler submission can therefore reset readiness and enqueue another demand for the same key. Keep scheduler submission encapsulated, and add an explicit duplicate-demand regression test before exposing a GGUF request API.

For the first implementation:

- Do not permit a second independent request for the same key to replace an in-flight request or reset its slot state. Reuse/promotion must be explicit and must refer to the same slot and same immutable descriptor/model identity.
- Do not recycle a slot until its in-flight request has completed and its I/O ownership count has been released.
- Bind each descriptor to a model/source-set identity (or monotonically increasing model epoch) so stale descriptors cannot be submitted after model reload.
- Keep the existing scheduler worker join before destroying the source-reader table and shard handles.
- Treat `gen` as a scheduling/staleness token, not as a substitute for slot ownership or model identity.

A stronger scheduler API may later add a per-slot request epoch checked before every readiness publication and destination write. That is useful defense in depth, but it does not replace the immediate `io_active`/pin ownership rules and must be designed without weakening native `.strata` behavior.

### Required first-cut tests

- Slot returns base pointer with `head_pad == 0`; header, padding and all destination spans remain within `slot_stride_`.
- Oversized body and arithmetic overflow are rejected before mutating cache state.
- Same-key in-flight demand is deduplicated without resetting readiness or changing destination.
- Slot cannot be evicted/reused while `io_active > 0` or `pin > 0`.
- Failure injected separately in gate, up and down propagates to the top-level evaluator and yields no accepted partial expert output.
- A failed request releases I/O ownership, removes the cache mapping safely, and permits a later clean retry.
- Model epoch/source identity mismatch is rejected before enqueue.
- Shutdown joins all workers before releasing the shard-reader owner.

This is a source-level contract and risk finding only. It does not claim that these safeguards exist in the current implementation or that GGUF ColdStore is enabled. No runtime code, tests, MSI validation or performance measurements were performed.


## 21. Corrected duplicate-demand scope and evaluator error propagation

A final cross-check of the scheduler wrapper and the CPU GGUF_RAW evaluator identifies two important boundaries that must be explicit in the implementation plan.

### Duplicate demand: wrapper protection, not scheduler deduplication

There are two different APIs and they must not be conflated:

- The current public InkColdStore::demand_begin() first checks where_ under the ColdStore mutex. If the key is already mapped, it increments that slot's pin count, calls promote_to_demand() and returns the same slot pointer. It does not enqueue a second demand or reset the readiness flags. Combined with io_active, this protects the existing public wrapper path from reusing a slot while the original read is active.
- The lower-level TwoPriorityExpertScheduler::enqueue_demand() calls reset_for_load(req.key) before taking its queue mutex and checking inflight_. Its in-flight branch handles a prefetch by promoting it or cancelling it when the requested slot differs; it does not return early for an already-running demand. A second direct demand submission for the same key can therefore reset readiness and enqueue another request. The worker's inflight_ map is keyed by expert key, so concurrent duplicate demands can also overwrite/erase one another's metadata.

The GGUF API must not expose arbitrary scheduler submission. Keep slot lookup, reservation, and enqueue under one controlled ColdStore operation. If the implementation needs direct scheduler submission, first change the scheduler contract so duplicate demand is detected before any slot readiness mutation, and ensure the in-flight map can represent or reject the duplicate deterministically. Test both the public same-key reuse path and the scheduler's duplicate-submission rejection.

### Down-projection failure is currently not propagated to the GGUF_RAW evaluator

The current callback contract is void (*wait_down)(void*). The CPU GGUF_RAW evaluator invokes it immediately before consuming the down projection, but it cannot observe whether InkColdStore::wait_down(slot) returned false. Thus an I/O error in the down span can be lost at the evaluator boundary.

This is not merely a GGUF descriptor concern: it is an existing mismatch between the scheduler's boolean readiness/error result and the evaluator callback's void contract. Before enabling cold GGUF on the M=1 CPU-evaluation path:

1. Change the wait callback/result contract to carry success or failure.
2. Make the evaluator abort that expert's contribution when down readiness fails; do not continue with partially initialized or zero-filled bytes.
3. Propagate the failure to the dispatch/aggregation layer so the caller can reject or safely skip the expert deterministically.
4. Ensure the gate/up path also rejects the expert if either readiness flag reports an error.
5. Fault-inject read failures independently in gate, up and down, and assert that no partial expert output is accepted.

The current M>1 CUDA staging route checks the boolean results of both wait_gate_up() and wait_down() before staging. Do not assume that this protects the M=1 CPU evaluator; they are separate consumers with different error contracts.

### Required API and test boundary

- Keep the existing native .strata demand API and behavior unchanged while adding a descriptor-driven GGUF entry point.
- Keep the GGUF source-reader callback private to the ColdStore-owned reader state; do not let callers bypass slot ownership or submit duplicate scheduler demands.
- Add a boolean completion/error path from the CPU GGUF_RAW evaluator through its caller before selecting M=1 as the first enabled runtime path.
- Test: same-key concurrent demand_begin() shares one slot/read and preserves readiness; direct duplicate scheduler demand is rejected without resetting readiness; gate/up/down read failures all reach the top-level dispatch; and retry after a failed read obtains a clean slot state.
- Keep model epoch/source-set identity validation separate from scheduler gen, which is currently a prefetch staleness token rather than a slot ownership epoch.

This is a source-level correction and implementation requirement. It does not claim that these protections or evaluator changes have been implemented. No runtime code, tests, MSI validation or performance measurements were performed.


## 22. Audit of the current descriptor-builder implementation branch

The implementation branch now contains a metadata-only descriptor builder and a shard read adapter. A source-level review confirms several useful properties, and one eligibility boundary that must remain explicit.

### Confirmed in the branch

- `make_ink_cold_tensor_slice(const GgufModel&, const TensorInfo&, ...)` resolves the tensor again through `model.find(tensor.name, &shard_index)`, requires pointer identity with the supplied metadata object, checks `model.in_bounds()`, and obtains `data_start()` and `file_size()` from the owning shard. This prevents a caller from accidentally pairing a tensor with another shard's offsets.
- The builder derives per-expert bytes from `tensor_payload_bytes(tensor) / expected_experts`, requires the last shape dimension to equal the expected expert count, and compares each resulting stride against the loader's recorded `gu_stride`, `up_stride` and `dn_stride`.
- The GGUF_RAW descriptor builder checks the 32-byte header boundary, contiguous gate/up destination placement, canonical 32-byte down alignment, canonical tail alignment, source/destination bounds and overlap.
- The adapter's `read_cold_source_chunk()` validates the source ID and file range again at read time, then delegates to the owning shard's `pread_at()`. This is a useful second boundary check in addition to descriptor validation.
- The adapter remains metadata/read-only infrastructure: it is not called by the resident loader or CUDA runner, and it does not yet change runtime behavior.

### Consumer eligibility must be checked separately

The current CUDA consumer exposes `ink_gguf_has_gpu_kernel(type)` in `engine/src/inkling2/cuda/ink_moe_cuda.cuh`. Its accepted type IDs are 0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 18, 20, 23, 30, 39, 16, 17, 19, 21, 22 and 42.

The current `GgufAdapter::make_cold_source_desc()` verifies that source strides match the loader metadata, but it does not itself call that CUDA consumer gate. This is acceptable while the method is metadata-only and unused, but the eventual runner eligibility predicate must explicitly check both the gate/up type and down type with `ink_gguf_has_gpu_kernel()` before assigning an expert to the cold tier. Do not treat successful descriptor construction as proof that the active CUDA kernel can consume the encoded types.

The loader's `lm.gu_type` and `lm.dn_type` are sourced from the actual GGUF tensor metadata, so those are the values that the runtime gate must check. Keep NVFP4-to-SF4 repack excluded independently; the fact that a raw type has a kernel does not make a conversion-dependent representation directly streamable.

### Remaining test and integration gap

The current host-only `ink_cold_source_test` uses synthetic `TensorInfo` metadata. It tests arithmetic, bounds, separate/fused spans and canonical layout, but it does not open a real single-shard or split-shard GGUF fixture and call `GgufAdapter::make_cold_source_desc()`. Before connecting the descriptor to ColdStore, add at least one real fixture test that verifies the builder's model ownership, shard index, tensor lookup, exact source offsets and synthesized header against the resident loader's output.

No compilation, test execution, MSI validation, CI run or runtime/performance measurement was performed as part of this source review. The implementation branch remains unvalidated until those steps are actually run.


## 23. Isolated GGUF demand-store prototype

The implementation branch now adds `InkGgufColdStore` in `engine/src/inkling2/ink_gguf_cold_store.hpp` rather than modifying the native `InkColdStore::open()` path. This is an intentional isolation boundary: native `.strata` keeps its single-file, sector-aligned/O_DIRECT behavior; GGUF gets a separate source-ID-aware ring using the existing scheduler's three-projection demand request.

### Prototype contract

- `open()` accepts immutable `InkColdSourceDesc` values, per-source file sizes, the maximum expert body size, a hard ring budget, a reader count, and a `ReadChunkFn` callback.
- Every descriptor is validated against the source-size vector before the worker threads start. The callback still validates its own shard/range at read time.
- Slot stride is rounded to 64 bytes only. GGUF uses the adapter's buffered `pread_at()` path, so this class does not claim O_DIRECT alignment or page-cache exclusion.
- The slot count is derived from the caller's budget and is never raised above it. Opening fails if the budget cannot hold at least eight expert slots (Top-8 coexistence).
- On a miss, the canonical 32-byte GGUF expert header is copied into the slot before a `make_three_proj()` demand request is enqueued. The three spans retain their individual shard IDs and absolute offsets.
- Duplicate demand calls are coalesced by the wrapper's key-to-slot map before reaching `enqueue_demand()`; the scheduler's generic enqueue API is not exposed directly.
- Slot eviction skips pinned slots and slots with active I/O. Completion releases the I/O hold; failed reads remove the failed key from the cache. Readiness errors remain visible through `wait_gate_up()`, `wait_down()` and `wait_all()`.
- `close()` stops and joins the scheduler before releasing the ring or reader callback. The caller must keep the `GgufAdapter`/model alive until close has completed.
- The prototype intentionally exposes no prefetch API. This avoids the scheduler's current demand-span cancellation limitation in the initial GGUF path.

### Host-only coverage added

The existing `ink_cold_source_test` now also exercises the ring/scheduler boundary with synthetic two-shard byte arrays: three-span assembly, exact header copy, duplicate-demand coalescing, byte parity, injected read failure propagation and rejection of a budget below eight slots. Its CMake target explicitly links `Threads::Threads`.

### Explicitly not complete

This is an isolated infrastructure prototype, not runner integration. It is not yet constructed by `GgufAdapter` or `ink_runner.cuh`; no expert is yet assigned to a cold tier, and no CPU M=1 or CUDA ping-pong consumer uses it. The tests still do not open a real GGUF fixture or validate the actual adapter's shard lifetime and source offsets. No compilation, CTest, MSI, CI, GPU, parity or performance run has been performed for this prototype. Keep it off the runtime path until those validations and the consumer error-propagation changes are complete.


## 24. Adapter-owned store lifetime and stable expert keys

The implementation branch now connects the prototype to `GgufAdapter` at the ownership/API layer:

- `GgufAdapter` owns an `InkGgufColdStore` member declared after its `GgufModel`. C++ reverse member destruction therefore stops and joins the store's reader workers before destroying the model and its shards.
- `open_into()` explicitly resets any previous store before replacing the model, preventing a queued callback from retaining a pointer to a destroyed `GgufModel`.
- `open_cold_store()` gathers actual shard file sizes, builds descriptors using the adapter's own tensor metadata and expert scales, and installs a read callback against the stable `GgufModel` pointee.
- Descriptor vector indices preserve the existing linear key `layer * n_experts + expert`. NVFP4-to-SF4 conversion-dependent experts retain empty descriptor entries and stay on the resident/repack path; requesting such a key is rejected by the store.
- The adapter validates that layer expert counts agree and that the linear key range fits the store's `int` key contract.

This is still not runner activation. The adapter's open method currently builds descriptors for raw GGUF expert bodies without deciding whether a particular CUDA consumer supports both tensor type IDs. The runner must apply `ink_gguf_has_gpu_kernel(gu_type)` and `ink_gguf_has_gpu_kernel(dn_type)` before selecting a key for cold service. The new API also has not yet been compiled or exercised against a real GGUF fixture.


## 25. Real GGUF fixture coverage

The host-only test has progressed beyond synthetic metadata. It now writes a minimal GGUF v3 file with three Q4_K expert projection tensors, opens it through the real `GgufModel` parser, resolves each tensor's owning shard, and derives source slices through the model-aware overload. It then builds the canonical three-projection GGUF_RAW descriptor and streams the body through the real shard `pread_at()` implementation into `InkGgufColdStore`.

The fixture assertions cover:
- parser-derived `data_start` and absolute tensor offsets;
- 144-byte Q4_K per-expert slices and owning-model pointer identity;
- gate/up/down destination placement and 32-byte GGUF_RAW alignment;
- exact payload reconstruction, header preservation and zero-filled tail padding.

This is a single-shard fixture. It does not yet test the `GgufAdapter::make_cold_source_desc()` layer metadata/scales path or a real split-shard GGUF model. Those remain required before runner activation. No compiler, CTest, MSI or CI result is claimed.


## 26. CPU M=1 / verify read-failure propagation is a hard activation gate

A focused audit of the current `cuda/ink_hybrid.cuh` evaluator and dispatch paths found a correctness gap that must be closed before the GGUF store is connected:

- `host_eval::eval_gguf_raw_batch_h()` accepts `void (*wait_down)(void*)`. It invokes the callback after gate/up activation work, but cannot observe whether the down projection became ready.
- The existing native ColdStore callback used by `eval_verify_group()` and `eval_doorbell_job()` discards the boolean returned by `InkColdStore::wait_down()`. Reusing that callback shape for `InkGgufColdStore` would permit the evaluator to consume a partially filled down projection after an I/O failure.
- Gate/up readiness is checked by the dispatchers, but a failed wait currently results in a zero-filled expert output rather than a surfaced dispatch failure. A failed demand or down wait has the same risk of being treated as an ordinary zero contribution.
- The verify-group path (`eval_verify_group`) and M=1 mapped-doorbell path (`eval_doorbell_job`) are separate call sites. Fixing only one does not establish a safe CPU cold-read contract.

Required contract before enabling either CPU path:

1. Change the GGUF evaluator's down-wait callback to return `bool`; on false, it must not read down bytes or publish an expert result.
2. Make evaluator entry points return an explicit success/failure status (including gate/up and down readiness). Propagate that status through both verify-group and doorbell dispatch to the owning inference step/aggregation boundary.
3. Treat demand failure, gate/up failure, and down failure as inference errors, not as a valid zero-valued expert. Do not silently drop a routed expert's contribution.
4. Preserve output buffers from being consumed on failure: either abort the enclosing dispatch before aggregation or carry an explicit failed-step status that prevents aggregation/commit. Merely clearing one expert output is insufficient.
5. Add fault-injection coverage for each projection independently (gate, up, down), plus demand/slot failure, for both single-token M=1 and grouped verify execution. Assert that no partial result is committed.
6. Keep the existing native `InkColdStore` behavior unchanged while adding a distinct GGUF-store dispatch path; do not cast or alias the two store types.

This is a release gate, not a performance optimization. Until the evaluator/dispatch status contract and its fault tests exist, GGUF CPU M=1 and verify cold execution must remain disabled. The M>1 CUDA staging path must independently check both `wait_gate_up()` and `wait_down()` before H2D and must also propagate failure rather than staging incomplete bytes.

No runtime behavior was changed by this audit. No compile, CTest, MSI, GPU, parity or performance validation is claimed.


## 27. Dispatch-to-GPU aggregation boundary identified

The follow-up source trace identifies why evaluator booleans alone are not enough:

- In the M=1 mapped-doorbell path, `InkHybridEngine`'s master thread unconditionally publishes `h_bell->ack = seq` after worker completion. The current doorbell structure has no per-job failure result. The GPU-side waiter therefore sees completion, not whether a cold expert was evaluated successfully.
- In the M=2–16 verify path, the caller invokes `run_verify_groups()`, then unconditionally copies `h_v_y` and `h_v_p` to device memory and launches `k_ink_scatter_cpu_pairs`. A failed expert currently has no way to prevent this scatter/aggregation step.

Therefore the status contract must cross the actual CPU/GPU hand-off:

1. M=1 needs an explicit error/status field associated with the ring sequence (or an equivalent synchronized host-side status) that the GPU dispatch checks before consuming CPU outputs. A failed job must prevent the affected inference step from committing; ack alone must not imply successful evaluation.
2. Verify needs a status result from `run_verify_groups()` that the caller checks before the H2D copies and `k_ink_scatter_cpu_pairs` launch. A failed group must abort/reject the current verify step rather than scatter a zero or partially computed vector.
3. Status publication must be synchronized with output publication and tied to the same sequence/generation, so a stale failure cannot poison a later dispatch and a later success cannot hide an earlier failed group.

This narrows the implementation task to two concrete aggregation gates. Do not enable the GGUF store until both gates and their injected read-failure tests exist. No code or runtime behavior was changed by this source trace.


## 28. M=1 doorbell ABI has no failure channel

The current `InkMappedDoorbell` layout contains `ring` and `ack`, followed by job metadata and the `y[k]` result vectors; it has no status/error field. `k_ink_doorbell_wait_collect()` waits only until `bell->ack == seq`, then unconditionally multiplies and copies each `bell->y[k]` vector into `y_pair`. This confirms that changing the host evaluator to return `bool` is not sufficient by itself.

A safe M=1 implementation must version/extend the host-device handshake (or provide an equivalent sequence-scoped status buffer) and make `k_ink_doorbell_wait_collect()` avoid consuming CPU outputs when the matching sequence failed. The status must be published before the matching ack with system-scope ordering, and the graph's subsequent aggregation/commit path must observe the failure rather than treating an omitted CPU vector as a valid zero. Preserve the existing ABI/layout for configurations that do not enable GGUF cold reads; do not silently repurpose padding without checking alignment, ABI and graph capture assumptions.

No ABI or kernel change was made. This is a source-level finding only.


## 29. Sequence-scoped M=1 failure protocol and ABI constraints

The current doorbell layout is cache-line separated: `ring` and `ack` each occupy their own 64-byte region, followed by job metadata and the input/output vectors. The GPU ring kernel publishes one monotonically increasing sequence; the CPU master snapshots the jobs, workers compute the outputs, and the master publishes the matching acknowledgement. The GPU collect kernel waits only for that acknowledgement.

A safe failure extension must preserve the existing success path and make the result unambiguous for the exact sequence:

- Add an explicit protocol version and sequence-scoped status storage. Do not repurpose `pad0`, `pad1` or `pad2` until layout, alignment, all host/device offsets, and graph-capture compatibility have been audited. Prefer named fields with compile-time offset/size assertions.
- The host master initializes every active job status to a non-success sentinel for the newly observed sequence before dispatching workers. Each worker writes exactly one terminal status for its job after evaluator completion. The master waits for all workers, aggregates the statuses, publishes the completed status sequence with release/system ordering, then publishes `ack`.
- The GPU waiter must require both `ack == seq` and `status_seq == seq`. A stale status from a previous decode step must never be accepted. A failed job must not be copied into `y_pair`.
- A per-job status is useful for diagnostics, but the inference step needs an aggregate failure bit as well. If any routed cold expert fails, the current step is invalid; silently omitting that expert changes the MoE result and is not a valid recovery policy.
- The graph path therefore needs a device-visible step-error latch that survives through the relevant downstream graph nodes, plus a host-visible check at the next existing synchronization/response-commit boundary. The caller must reject the generated step before exposing its token/output. Merely writing zero or NaN into one `y_pair` slot is not a correctness contract.
- Reset the latch only when a new step generation is safely established. Tie it to the same sequence/generation as the doorbell so a late worker cannot set or clear the status of a later step.

The current ring kernel has a no-job fast path that writes `cur_seq = 0` and returns without ringing the CPU. That path must remain a successful no-op and must not inherit a stale failure bit. The status protocol must distinguish “no CPU jobs this step” from “CPU jobs completed with failure”.

Required compile-time checks include the offsets and alignment of `ring`, `ack`, status fields, job arrays, `x` and `y`, plus the total structure size. The CUDA graph must be recaptured/revalidated if the ABI or kernel arguments change.

## 30. Verify M=2–16 failure protocol

The grouped verify path has a simpler host-side gate than M=1, but it still must fail the whole verify step rather than scatter a partial result:

1. Change `eval_verify_group()` and `run_verify_groups()` to return an explicit status. Each group reports failure for demand acquisition, gate/up readiness, evaluator failure, or down readiness.
2. Worker threads must publish group status before incrementing their completion counter. The master combines all group results only after every worker has completed. Use an atomic failure latch or per-group result array with release/acquire ordering; do not rely on a plain shared `bool` written concurrently.
3. The caller checks the returned status before either `cudaMemcpyAsync(hyb.d_v_y...)` / `cudaMemcpyAsync(hyb.d_v_p...)` or `k_ink_scatter_cpu_pairs`. On failure, it must abort the current verify operation and propagate the failure to the enclosing inference step.
4. The row-sharded verify optimization currently requires resident SF4/MX8 bodies and is not the GGUF cold path. Keep it excluded from this first GGUF integration; do not add a second, partially implemented status protocol to that optimization.
5. The successful path must preserve the existing order and data layout of `h_v_y`, `h_v_p`, the H2D copies and scatter kernel.

For CPU evaluation, use a status-returning callback for the delayed down projection. A `false` result must return before any down bytes are consumed. The evaluator's output is not valid until both gate/up and down are ready and the full expert calculation completes. Prefer an explicit result type (for example, an enum distinguishing success, read failure and invalid metadata) over a boolean if it can be propagated without broad unrelated API churn.

## 31. First safe implementation order

The source audit supports this order; it deliberately avoids enabling the GGUF store prematurely:

1. Add a small, host-only status contract and tests for success, each projection failure, stale sequence rejection, no-job sequence, and concurrent group failure aggregation.
2. Convert the GGUF_RAW host evaluator and its single-/multi-token wrappers to return status; make the down-wait callback observable. Keep existing resident callers source-compatible or update every caller in one isolated change.
3. Add status aggregation to `eval_verify_group()` / `run_verify_groups()`; gate the H2D and scatter operations on success.
4. Add the M=1 sequence-scoped doorbell status fields and matching GPU collect behavior. Add explicit ABI assertions and ensure the enclosing inference step checks the device error latch before committing output.
5. Add fault injection at the source-reader boundary for gate, up and down independently, plus demand failure and retry. Exercise both M=1 and grouped verify.
6. Only after these pass, add the GGUF store as an optional consumer while keeping native `.strata` behavior unchanged. M>1 CUDA staging remains a separate path and must reject failed reads before H2D; it must not stage partial bodies.

This work is a correctness prerequisite, not a performance feature. No runtime source was changed in this document update. No build, CTest, CI, MSI, GPU or performance result is claimed.
