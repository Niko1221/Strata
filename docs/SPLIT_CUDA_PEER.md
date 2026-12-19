# Experimental CUDA peer transport for the split engine

This is the transport part of [scope #7224](https://github.com/Niko1221/Strata/issues/7224). It adds a source-built,
explicit-on SM75 path. The contributor validated its transport tests on two RTX 2080 Ti cards with 22 GiB each and
NVLink. Full-model throughput on this transport-only tree remains unmeasured. Memory-budget changes and SM75 compute
optimizations are separate work; the existing expert-fit and host-RAM checks still apply.

## Build and enable

On Linux with a CUDA toolkit that supports SM75:

```sh
export NVCC_APPEND_FLAGS=--split-compile=2
cmake -S engine -B build-peer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_SPLIT=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_SPLIT_ARCH=75 -DSTRATA_SPLIT_CARDS=2 \
  -DSTRATA_SPLIT_CUDA_PEER=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
cmake --build build-peer --target strata-split-2 split_cuda_peer_test -j4
```

The option defaults to off and requires Linux CUDA SM75 with exactly two cards. The standard packaging script keeps
its default no-peer build and `nm` check. Supply the explicit source-built executable in the run configuration.
SM75 is tried only with `--split-engine on`; Auto keeps its current selection rules. A missing executable or a model
that fails the existing memory/type checks retains the existing refusal/fallback behavior.

`FNX_PEER=1` requests peer exchange. Startup checks every directed pair: full kernel-store comparisons on both cards,
remote reads and bounded flag round trips. Any failed probe selects host exchange for the whole run. `FNX_PEER=0`
forces host exchange without probing; leaving it unset also keeps host exchange on CUDA. The selected route is logged.
Only kernel stores/reads are used; no peer-copy API is called. Decode keeps the existing reduce/gather kernels and
FP16/FP32 rounding, with their mailboxes in device memory. Peer access does not select a different sum algorithm.
The explicit `FNX_ONEHOP=2` experiment still changes FP16 rounding and can change model results.
The CUDA prompt peer ring always uses kernel sends and reads, including the ring gather. While that route is active,
`FNX_PF_DMA` and `FNX_PF_SEND` do not select copy-engine transfers between the cards.

## Optional NCCL for prompts

`FNX_PF_RCCL=1` requests NCCL after the peer probe succeeds. It is off by default on CUDA, even though the shared
configuration name follows the AMD path. `libnccl.so.2` is loaded at runtime; `FNX_RCCL_LIB` can name another library.
There is no link dependency. Startup creates the communicators and checks the actual two-card sum with fractional
inputs and the host ring's FP16 rounding on both cards. NCCL carries FP32 values between those rounding steps; this
keeps the original arithmetic instead of rounding both inputs or changing activation precision. A missing
library or failed self-test selects host exchange for prompts. With NCCL unrequested, `FNX_PF_PEER` controls the
existing kernel-based prompt peer route. The sampler and weight precision are unchanged.

NCCL 2.14 or later is required for nonblocking initialization and cancellation. Startup polls initialization,
submission and self-test completion with a 30-second deadline, and cancels the communicators before releasing
self-test buffers on failure. `FNX_PF_RING_SM=1` selects the host SM prompt ring, including short chunks; it takes
precedence over prompt peer and NCCL requests. Decode can still use the peer path.
An `NCCL_COMM_BLOCKING=1` override selects host exchange because it defeats the nonblocking deadline.
`FNX_PF_RCCL_F32=1` also selects host exchange on CUDA: changing the prompt arithmetic is outside this transport
option. The AMD setting is unchanged.

## Checks

With the peer build enabled, `ctest --test-dir build-peer -R '^split_cuda_peer_test$' --output-on-failure` exercises the
actual store/read/flag probe, explicit-host and failure policies, exact two-card CPU-reference sums, both mailbox sets,
FP16/FP32 modes, and graph capture with changed inputs and tags. Prompt tests exercise the production ring and
small-chunk kernels, both gather plans, both buffer sets, empty row partitions and FP16 rounding against a CPU
reference. It returns 77 without two SM75 devices; a failed peer
probe on that hardware fails the test. `split_cuda_peer_test --nccl` additionally tests the runtime-loaded library.

Tag rollover clears the decode peer mailboxes before tags are reused. Regression cases repeat a tag with different
inputs and delay one card, exercising both mailbox sets with direct launches and CUDA Graphs.

The default binary must still have no undefined peer API symbol. CUDA on/off builds, the existing split/CPU/Python
tests, independent transport checks, sanitizers and final-revision model measurements are separate validation gates.
Run `split_cuda_peer_test --sanitizer` under Compute Sanitizer with `CUDA_MODULE_LOADING=EAGER`. This keeps the
deliberate already-enabled API error test in ordinary CTest, outside the sanitizer's zero-API-error run.
The prompt tests use stream-memory waits;
loading an instrumented kernel after a wait can otherwise stall startup. This setting is for the test process.
The shared-source HIP build also remains required. Historical results from the complete Turing fork include memory,
compute and MTP changes and do not establish a throughput gain for this transport-only patch.
