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
