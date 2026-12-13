# PR #9539 route diagnostics

The diagnostics are disabled unless `STRATA_PR9539_DIAG=1` is present in the process environment.

When enabled, the process prints one aggregate line at exit:

- `zero_copy_combine_batches`: successful enqueue of the native hits combine after the mapped-host zero-copy branch was selected.
- `zero_copy_combine_tokens`: tokens covered by those successful combine submissions.
- `adaptive_fetch_admissions`: adaptive residency swaps selected by the expert dispatch planner.
- `dma_blobs_submitted`: expert blob uploads accepted by the shared DMA submission helper.
- `adaptive_dst2_blobs_submitted`: successful DMA submissions whose destination was a nonzero `dst2` cache-slot address rather than staging.

The counters are process-wide atomics. The disabled path returns before touching any counter. These are host-side route/submission counters: they do not prove asynchronous GPU completion, and they are not a performance benchmark. In particular, `adaptive_fetch_admissions` is a planner admission count; `adaptive_dst2_blobs_submitted` is the separate count of successful direct-destination DMA submissions.

For a real inference validation, run the same workload in separate processes with diagnostics disabled and enabled, and retain stderr with the workload logs. To prove zero-copy activation, require nonzero `zero_copy_combine_batches`; setting `STRATA_ZERO_COPY_COMBINE=1` alone is not evidence that the route was taken. To prove adaptive direct-to-slot transfer, require nonzero `adaptive_dst2_blobs_submitted`; setting `STRATA_ADAPT_FETCH_DMA=1` alone is not evidence that a transfer used `dst2`.

The diagnostics do not change route selection and do not synchronize CUDA streams.


## CUDA experimental fused-hits gate

On CUDA builds, `STRATA_FUSE_HITS` is an explicit opt-in (default OFF). Setting
`STRATA_FUSE_HITS=1` permits the verifier to fold the GPU-hit add into the native
MoE combine when the existing batch, kernel-support, profiling, and remote-execution
gates allow it. This is required before `STRATA_ZERO_COPY_COMBINE=1` can select the
mapped-host combine path on CUDA. It does not force that path: the mapped pointer,
alignment, batch width, and all other verifier gates must still pass. HIP retains its
existing gfx12 auto policy and environment override.

The CUDA opt-in is experimental. Validate output parity and inspect the route counters
on the target GPU before treating it as production-ready. Keep `STRATA_FUSE_HITS`
unset or set to `0` for the unchanged default behavior.
