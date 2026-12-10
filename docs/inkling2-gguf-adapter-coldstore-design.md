# Inkling 2 GGUF adapter-backed cold expert storage

Status: implementation design for the follow-up to the CUDA managed-memory work. This document is not evidence of runtime validation.

## Scope

Add a bounded cold-expert tier for GGUF-backed Inkling 2 models, initially limited to lossless `GGUF_RAW` expert bodies and the single-GPU CUDA path. The immediate target is the original Inkling 2 Mini GSQ-RCO IQ2_S GGUF. Multi-GPU/EP2/layer-split and NVFP4-repack paths remain on their existing implementations. The source GGUF must remain byte-for-byte unchanged.

Keep this work separate from the CUDA managed-trunk change and from the native `.strata` file-offset reader. Do not change RCO kernels, routing, prefill, decode, or model quantization.

## Existing architecture

- `InkModelFile` owns `GgufAdapter` through `std::unique_ptr<GgufAdapter>`.
- The main execution path constructs `InkModelFile mf` before the backend. In server mode it explicitly resets the backend before leaving the main scope. Normal scope destruction also destroys the backend before `mf`.
- `InkCudaModel::load_from_model_file(const ModelFileT& mf, ...)` receives a borrowed reference. A GGUF read callback may borrow this model only while the backend and its `InkColdStore` are alive.
- `InkColdStore::close()` stops the idle preloader and scheduler before releasing the ring and file handle. This shutdown ordering is part of the lifetime contract and must remain true.
- Existing GGUF expert loading materializes a complete expert into a temporary vector, then calls `release_mapped_pages()` on the copied source ranges. This is unsuitable for experts assigned to the cold tier because it defeats bounded startup residency.
- GGUF expert tensors are adapter-backed and may be fused gate/up or separate gate, up, and down tensors. Their virtual expert-directory offsets are not physical file offsets and must never be passed to the existing raw `.strata` reader.

## Proposed read path

1. Add an adapter-backed source mode to `InkColdStore` while preserving the existing native-file mode unchanged.
2. Describe each cold GGUF expert with:
   - the canonical GGUF expert header (32 bytes);
   - three scheduler spans: gate, up, and down;
   - source-region identifiers and byte offsets into the mapped GGUF tensor payloads;
   - canonical destination offsets, body size, down offset, and quantization metadata.
3. Reuse `StreamExpertReq::make_three_proj()` and `TwoPriorityExpertScheduler::ReadChunkFn`. The reader callback copies bounded chunks from the GGUF adapter's mapped tensor payloads into the ring slot. It must validate source-region bounds and never interpret GGUF virtual offsets as file offsets.
4. For fused gate/up tensors, split the expert's fused payload into gate and up source spans. For separate tensors, use their independent bases and strides. The destination body must match the existing `read_expert_body()` representation exactly.
5. Initialize the canonical header and zeroed padding before enqueueing the three spans. Gate and up readiness must be published independently from down readiness so the existing hybrid evaluator can overlap gate/up compute with down transfer.
6. Do not call `release_mapped_pages()` from the asynchronous cold-reader callback. The borrowed `InkModelFile`/adapter/mmap must outlive the scheduler; `InkColdStore::close()` must join all readers before the backend releases its borrowed model access.

## Residency and memory budget

- Enforce the host-expert RAM cap rather than logging it as a soft warning and allocating the full `uh` arena anyway.
- Preserve the existing GPU and peer-GPU placement decisions.
- With `--ssd-experts`, or when the permitted host arena reaches its RAM cap, place eligible GGUF_RAW experts in the adapter-backed cold tier. Do not silently allocate an unbounded host arena.
- If an expert cannot use the lossless raw-copy cold path (for example, it requires NVFP4 repacking) and does not fit the host cap, fail clearly; do not bypass the guard.
- The cold ring must satisfy `pool_bytes() <= budget_bytes`. If the budget cannot hold the operational minimum of 16 expert slots, reject initialization with a clear error instead of silently allocating 16 slots beyond budget. The adapter-backed reader uses a bounded pinned ring and never treats GGUF virtual offsets as physical file offsets.
- Keep NVFP4-to-SF4 repacking on the existing path until a separately tested streaming transform exists. Do not route transformed NVFP4 bodies through a raw-copy callback.

## Required tests

1. Byte-for-byte equivalence between the existing vector reader and the new direct-to-slot representation for synthetic fused and separate GGUF layouts.
2. Coverage for expert header scales, gate/up/down destination offsets, alignment, zero padding, and every supported GGUF_RAW quantization layout admitted by the new path.
3. Three-projection scheduler tests proving gate/up can become ready before down, with read errors propagated and no slot reuse while pinned or in-flight.
4. Callback bounds tests for invalid source-region IDs, offsets, and lengths.
5. Cold-ring budget tests for exact-fit, below-minimum, and over-budget cases; assert `pool_bytes() <= budget_bytes` on every successful open.
6. LRU eviction, demand promotion, prefetch cancellation, and close/join tests using an in-memory source callback.
7. CPU cold-expert inference tests and CUDA exact-path validation on the original GGUF, with the original file SHA-256 unchanged.

## Acceptance and rollout

- The existing native `.strata` ColdStore path and CPU cold-store behavior remain unchanged.
- The default GGUF path remains unchanged unless the explicit cold-expert option is enabled.
- No host-RAM safety guard is relaxed until bounded placement, tests, and MSI runtime evidence are complete.
- CI must pass before MSI validation. MSI validation is limited to the minimum build/test and model smoke commands needed to verify the hardware-dependent path.
