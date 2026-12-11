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
