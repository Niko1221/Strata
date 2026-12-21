# Muse CUDA 13.5 on two Windows GPUs

These are development measurements from 21 December 2026 (Japan time).
The resident measurements below use the 52-layer model. Later sections
identify each synthetic fixture and kernel measurement separately.

## Measured on this machine

Windows WDDM, driver 610.88. The RTX 3080 (10 GiB, SM 86) was CUDA 0 at
PCI 0000:04:00.0. The RTX 5060 Ti (16 GiB, SM 120) was CUDA 1 at
0000:01:00.0. The order in nvidia-smi was reversed. Use PCI identifiers
when selecting the cards. The build used MSVC, C++20 and nvcc 13.5.37
with native SM 86 and SM 120 code. The compile-time runtime header was
13050. Both runtime and driver API queries returned 13030. On Windows,
CUDA 13 uses the runtime provided by the driver. See the
[CUDA runtime version API](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-runtime-api/cuda_runtime_api/group__CUDART____VERSION.html).

### What the two GPUs do

The Windows Pseudo-SI layer planner preserves the selected order and
uses each card's own budget. There are two separate allocations and two
separate KV caches. Pseudo-P2P passes FP32 hidden states through two
reusable slots in page-locked host RAM. Cross-device events order the
copies and prevent premature slot reuse. The largest relay slot for
eight 6656-wide rows is 212,992 bytes. We measured both directions in the
[small transfer test](MUSE_MOE4.md).

The machine reported no CUDA peer access or native peer atomics in
either direction. Strict `--vram-only` therefore rejects this pairing.
There was no native SLI, NVLink or driver change. CUDA peer access must
be tested per direction. SLI graphics interop does not pool device memory.
See NVIDIA's [multi-GPU guide](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/03-advanced/multi-gpu-systems.html),
[SLI interop](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/graphics-interop.html)
and specifications for the [3080](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/)
and [5060 Ti](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/).

## Resident 30B on 21 December

The [raw timings, hashes and protocol inputs](muse-resident-20261221.json)
come from separate processes using the same recovered Q4_K files. Each
file passed a complete SHA-256 check before the runs. The native loader
used a 4 MiB transfer buffer, 1,536 MiB reserve per card and a 512 MiB
host weight budget. Both cards kept the assigned weights resident.
QSA and Julietta were off. All four experts ran on every token.

| Engine | File | Layers on 3080 + 5060 Ti | Prefill tok/s | Decode tok/s | Peak process MiB |
| --- | --- | --- | ---: | ---: | ---: |
| Installed unified | Dense | 20 + 32 | 18.57 | 14.46 | 1,664 |
| Installed unified | MoE-4 | 20 + 32 | 18.64 | 14.73 | 1,670 |
| CUDA candidate | Dense | 19 + 33 | 173.14 | 26.59 | 449 |
| CUDA candidate | MoE-4 | 19 + 33 | 174.21 | 26.70 | 454 |

The candidate used the Muse frontend built from `f3b0fb255` with existing
Strata libraries. Both device logs reported 8-row integer MMA. Pseudo-SI
selected the split. Pseudo-P2P relayed FP32 through two pinned slots.
The devices recorded 8 and 10 graphs and replayed 393 and 391 times.
The measured MoE change was 9.34× for prefill and 1.81× for decode
against the installed build. Placement changed along with the engine.
The small Dense versus MoE differences could be run-to-run variation.

For each process, the first request used the saved 159-token Japanese
arithmetic prompt. Both returned token 30 (2) and 200008 (end of turn).
The four subsequent requests repeated token IDs 15 and 198 for 512 input
tokens and requested 32 greedy tokens. The table uses the median of the
last three. The prompt score dump follows the prefill timer. Decode counts
31 subsequent steps. The generated sequences matched on all four runs.
The repeated input is a throughput control, not a language quality test.

Within each build, Dense and MoE-4 matched byte for byte over 202,048
scores at each of the five prompt ends. KL was zero on those rows.
There were two distinct inputs. The installed arithmetic logits also
matched the earlier [layer-by-layer run](MUSE_ORACLE.md). The candidate
had KL 3.54e-6 from that staged baseline. Relative to the independent
PyTorch arithmetic result, KL was 5.14e-6 for the installed path and
2.99e-6 for the candidate. All three selected 2. No claim of identical
scores across engine versions, whole-engine superiority over other
projects, or reliable memory hardware follows from these checks.

## Q8_0 CUDA validation

The [PTX ISA for CUDA 13.5](https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a)
defines the integer dot product of four signed byte pairs. The Muse kernel
uses two instructions per eight-value part. A Q8_0 weight block is 34
bytes. Two 16-bit reads form each packed word so an unaligned 32-bit
read is never required. Quantized activation blocks occupy 36 bytes.
The output reduction uses the original lane order and a double-precision
sum over four canonical expert IDs. This is the DP4A path. The Q4_K
prefill path separately uses integer matrix instructions on Tensor Cores.

`engine/tests/muse_glimmer/muse_q8_group_test.cu` compares the four
independent calls to `iq_mmvq` against direct, ranked and mixed
dispatch at widths 128 and 4,992. Compile for SM86 and SM120 and link
the same kernels used for inference. Use the [CUDA binary tools](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-binary-utilities/index.html)
to inspect the generated SASS with `cuobjdump --dump-sass` for each
architecture. Separate results for one kernel from end-to-end throughput.

## Synthetic tests

### Prefill and decode

The rates in this section were collected before the cross-GPU rotary
rounding change and the long-context attention changes described below.
A request used 97 input tokens and 16 output tokens. Each process
discarded the first request from timing and took the median of nine warm
requests. The table gives the median of two runs in opposite test order.
The server reported time to 0.1 ms. Prefill includes the final prompt
head. Decode counts the 15 subsequent steps. The test saved the final
prompt logits, then selected generated tokens on the GPU.
No QSA sidecar was loaded. All rows below used the pinned relay.
The two placements were 1 + 3 layers and 3 + 1 layers.

| First GPU | Model | Serial prefill | Batch 8 | Batch 8 + IMMA | Batch 8 + IMMA + graphs | Serial decode | Decode with graphs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 | Dense | 1309 | 8661 | 9219 | 19400 | 966 | 2055 |
| 3080 | MoE-4 | 1424 | 8158 | 9390 | 20478 | 1039 | 2070 |
| 5060 Ti | Dense | 1394 | 6178 | 8220 | 14478 | 941 | 2041 |
| 5060 Ti | MoE-4 | 1515 | 6140 | 8800 | 14268 | 1002 | 2014 |

All speeds are tokens per second on the **small fixture** (width 256,
vocabulary 256, FFN width 19968). They include neither loading nor
the first graph capture. The test ran 31 requests per configuration,
12 configurations per GPU order, twice, for 1,488 requests. It compared
the 256 prompt logits byte for byte and every generated token ID with
the serial Dense reference for that same GPU order. All comparisons
passed. Equal finite logits imply KL = 0 for those measured prompts.
The benchmark does not test a trained top-3 router or compare whole
engines. See also the separate [greedy sampler comparison](GREEDY_READBACK.md).

### Tensor Core arithmetic

The input remains Q4_K by Q8_1. For eight tokens the CUDA kernel maps
each pair of 8-byte integer dot products to the disjoint halves of a
16 by 8 by 16 integer MMA tile. Each half retains its own scale and
minimum correction. Accumulation and reduction use the scalar kernel's
FP32 order. Dense gate and up share one launch. MoE-4 still evaluates
all four compact experts. No weights are duplicated for these operations.

The [PTX ISA](https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html)
section 9.7.16.5.9 specifies the integer operand layout. cuobjdump
confirmed `IMMA.16816.S8.S8` in both kernel variants for both SMs.
SM 120 uses this supported instruction directly. No datacenter-only
instruction or FP4 conversion is assumed. See the
[Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).

The microbenchmark used 8 activation rows, 2 warmup rounds and 9
measured rounds of 24 launches per path in alternating order.
Numbers are median CUDA event times in microseconds. The inputs
were seeded synthetic blocks using actual Muse matrix widths.
Activation quantization and file I/O are outside these timings.

| GPU | Output rows × input width | MMVQ | Split MMVQ | IMMA vs split run | Speedup over split |
| --- | --- | ---: | ---: | ---: | ---: |
| 3080 | 2048 × 6656 | 75.435 | 53.333 | 29.227 | 1.82× |
| 3080 | 1024 × 19968 | 170.155 | 131.243 | 41.728 | 3.15× |
| 5060 Ti | 2048 × 6656 | 70.415 | 67.147 | 36.652 | 1.83× |
| 5060 Ti | 1024 × 19968 | 123.052 | 121.007 | 51.812 | 2.34× |

The split run used `STRATA_KQ_SPLIT=1`. All outputs matched bitwise
in each run, including odd block counts and the 39936 × 256 and
256 × 19968 synthetic matrices. Other shapes, partial batches and
unaligned pointers can fall back to the existing matvec kernels.

### Graphs, QSA and compatibility

The C++20 runner uses a non-owning [span](https://learn.microsoft.com/en-us/cpp/standard-library/span-class?view=msvc-170)
of non-final input IDs. A batch never consumes the last prompt token.
See [nvcc's C++ options](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-compiler-driver-nvcc/index.html)
and [CUDA C++ language support](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/cpp-language-support.html).
Causal attention uses each row's own position and sliding-window start.
The KV cache interleaves K and V by token. A private nonblocking stream
records the layer work. Replay uses the original stream. A device cursor
changes the position without rewriting every graph node. Cache growth
discards graphs before moving buffers. Model reads, P2P handoff and
host readback stay outside capture. See NVIDIA's
[graph capture restrictions](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/cuda-graphs.html).

QSA first prunes at zero-based position 2051. Before then only the 128
key projection rows are needed. The first 512 query projection rows
are skipped. The reference path consumes each query mask
before constructing the next one. The parallel path stores per-row masks. The standalone CUDA test matched
all 513 early page keys across eight starting widths, with 2,043
replays per GPU. Each GPU also matched 40 CPU masks including ties,
open pages and resets. The cone skipped 4,028 scores on the random
fixture and zero on ties. These were simulated projections. A 30B
QSA generation has not been validated with this build.

| Variable | Effect |
| --- | --- |
| `STRATA_MUSE_PREFILL_BATCH=1` | Scalar prefill, including scalar cache updates |
| `STRATA_MUSE_PREFILL_BATCH=2` through `8` | Limit a resident prompt batch. Eight is the default where eligible |
| `STRATA_MUSE_IMMA=0` | Use MMVQ for every quantized projection |
| `STRATA_MUSE_GRAPH=0` | Launch each layer directly |
| `STRATA_PSEUDO_P2P=0` | Use the pageable relay for ordinary Windows splits |
| `STRATA_PSEUDO_SI=0` | Use the previous layer split |
| `STRATA_HAKUA_EVOLVE=0` | Disable automatic batching and both Muse software multi-GPU choices |

Graphs and the new IMMA dispatch are limited to SM 86 and SM 120.
Host-streamed weights, general dynamic experts, the Julietta probe,
layer dumps and diagnostic scoring stay on the scalar path.

### Reproduce without model weights

Build the CUDA targets `muse_glimmer_test`, `strata-muse-glimmer`,
`muse_q4_batch_test`, `muse_index_test`, `muse_active_test`, `muse_qk_test`
and `muse_transfer_test`.
Use the current guarded engine. The Python commands assume the repository
root and a new output directory. Replace the paths with local build paths.

```powershell
& "$bin/muse_glimmer_test.exe"
& "$bin/muse_transfer_test.exe"
& "$bin/muse_active_test.exe"
& "$bin/muse_qk_test.exe"
& "$bin/muse_index_test.exe" 0
& "$bin/muse_index_test.exe" 1
& "$bin/muse_q4_batch_test.exe"
$env:STRATA_KQ_SPLIT = '1'
& "$bin/muse_q4_batch_test.exe"
Remove-Item Env:STRATA_KQ_SPLIT
python tools/evolution/muse_compact_fixture.py "$bin/muse_glimmer_test.exe" "$bin/strata-muse-glimmer.exe" fixture --host-fixture --layers 4
python tools/evolution/muse_small_compare.py "$bin/strata-muse-glimmer.exe" fixture compare --graphs --rounds 2
```

The scripts retain protocol transcripts and raw scores. Use a fresh
PowerShell process for the environment changes. Check placements in the
logs before comparing a different system.

### Long prompts and sparse attention

The batch that crosses position 2051 uses the reference path to finish
the first 513 pages and initialize the temporal bound. For subsequent
batches, all projected rows share one launch. Page updates still run
in causal order. Each query retains its own mask. A stable prefix count
emits the 512 selected page IDs in ascending position order. Attention
adds the incomplete page only through the current query position. The
last prefill layer can update keys alone when it does not need queries.

The 32-query, 2-key, width-128 CUDA path assigns independent dot products
to different warps. A parallel prefix maximum determines the exact
rescaling factors. Each output dimension accumulates values in the
original token order. Passing the width at runtime is intentional. In
the test, constant folding the reciprocal square root of 128 changed
the first score and 3,667 of 4,096 output floats. Using the runtime
operation restored all five recorded intermediates and all 4,096 floats
on both devices. [NVIDIA's floating-point guide](https://docs.nvidia.com/cuda/floating-point/index.html)
explains how compiler choices and evaluation order affect rounding.

In this build the split attention kernel starts at 64 available tokens
for one row or 256 for a batch. It uses at most 2,052 key slots per row.
Unbounded full attention retains the original kernel if its cache exceeds
that limit. The graph cache separates short inputs, parallel attention
and sparse QSA. It drops recordings before a referenced allocation moves.
`STRATA_MUSE_PARALLEL_ATTN=0` disables the split attention kernel.
`STRATA_MUSE_QSA_PARALLEL=0` retains the per-row reference after page
pruning begins.

The optional `muse_active_test` CUDA target needs no weights or files.
Each card checked 384 individual masks against the CPU reference and
the previous GPU ranks, normalized queries and keys. It also checked
128 masks in eight-row graph batches across a key-only gap. Cases include
ties, changing positions, resets, partial pages and the Lightcone bound
on and off. In a separate four-layer model with synthetic weights,
32 query heads and 2 KV heads of width 128, both individual cards and
the two-card split matched the reference logits across prompt lengths
273, 9, 65, 257 and 281, in that order.

**Combined QSA microbenchmark.** Each run starts with the same synthetic
FP32 activations, completed pages and cone state on each path. The
timed graph includes the 640 × 6,656 projection, key updates, query
normalization, bound, scores, 512-page selection, stable list creation
where used and attention through the gated output. It excludes the
transformer's Q/K/V projection, output matrix, FFN, sampling and transfers.
The reference performs one row at a time. CUDA events measure three
warmups and nine alternating samples per process. The figures below
are medians of three process medians in microseconds. Each sample
required byte-identical FP32 attention output. These are sublayer
measurements with a synthetic index. They cannot predict 30B tokens/s.

| GPU | Complete pages | Rows | Reference µs | Parallel µs | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3080 | 513 | 1 | 2810.880 | 208.896 | 13.46× |
| RTX 3080 | 1024 | 1 | 2919.424 | 205.824 | 14.18× |
| RTX 3080 | 4096 | 1 | 3590.144 | 222.208 | 16.16× |
| RTX 3080 | 513 | 8 | 22470.656 | 936.960 | 23.98× |
| RTX 3080 | 1024 | 8 | 23345.152 | 900.096 | 25.94× |
| RTX 3080 | 4096 | 8 | 28686.336 | 1065.984 | 26.91× |
| RTX 5060 Ti | 513 | 1 | 1505.760 | 144.640 | 10.41× |
| RTX 5060 Ti | 1024 | 1 | 1585.888 | 141.920 | 11.17× |
| RTX 5060 Ti | 4096 | 1 | 2088.672 | 151.104 | 13.82× |
| RTX 5060 Ti | 513 | 8 | 12036.544 | 804.192 | 14.97× |
| RTX 5060 Ti | 1024 | 8 | 12692.192 | 794.592 | 15.97× |
| RTX 5060 Ti | 4096 | 8 | 23591.137 | 1020.448 | 23.12× |

### Matching rotary positions on the two cards

Changing the split exposed a rounding difference in the interleaved
rotation. With the same 8 input tokens and the four-layer fixture, the
single-card hidden states agreed at position 0. At position 1, layer 0,
154 of 256 floats differed. A RoPE-only reproducer saw up to 9.54e-7
absolute difference between SM86 and SM120. An explicit round-to-nearest
multiply on each product prevents different choices of fused operations
on the two cards. See the [CUDA 13.5 single-precision intrinsics](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html).

Both the separate and fused implementations now use the same rounding.
The fused kernel uses one warp per query or key head. Its reduction tree
preserves the original order. All sliding layers reuse one phase table
per device and batch. Full-attention layers skip the rotation. Set
`STRATA_MUSE_FUSED_QK=0` to run separate kernels with corrected rounding.

The model-free `muse_qk_test` checks widths 4, 32, 64, 128 and 256,
1, 3 and 8 rows, full and sliding layers, key-only and combined heads,
and positions 0, 1, 2047 and 65535. Each GPU passed 720 byte comparisons
against the scalar kernels. All 60 cross-device comparisons at 2047
passed. In the table, one unit is a 32-query, 2-key, width-128 sliding
operation. The fused timing includes making the table every time.
CUDA events cover graphs of 64 repeats, 3 warmups and 9 alternating
samples. The figures are median microseconds per operation.

| GPU | Rows | Separate | Fused | Ratio |
| --- | ---: | ---: | ---: | ---: |
| RTX 3080 | 1 | 15.952 | 7.616 | 2.09× |
| RTX 3080 | 8 | 24.560 | 7.984 | 3.08× |
| RTX 5060 Ti | 1 | 9.923 | 4.833 | 2.05× |
| RTX 5060 Ti | 8 | 23.622 | 4.993 | 4.73× |

### Optional bandwidth-aware Pseudo-SI

On Windows CUDA, `STRATA_MUSE_ROOFLINE=1` asks Pseudo-SI for its
bandwidth-weighted cut using just the two selected cards. The estimate
uses memory clock and bus width, 760 and 448 GB/s here. These are
theoretical memory bandwidths. They do not measure PCIe transfer.
The cut must leave the input and output matrices, uneven layer sizes,
Julietta weights and applicable QSA projections within the respective
weight budgets. If no fully resident cut exists, the existing capacity
plan and tier admission still apply. Native peer access is requested
only once. This pair used the pinned FP32 relay in both orders.

The four-layer MoE fixture showed why the switch remains optional.
With 97 input tokens and 16 output tokens, using the same warm timing
method as above, changing 1+3 to 2+2 layers (3080 first) changed prefill
from 19,597 to 16,769 tokens/s. In reverse order, changing 3+1 to 2+2
changed it from 16,034 to 18,716 tokens/s. These numbers are specific
to the tiny fixture.

Run `python tools/evolution/muse_small_split.py ENGINE FIXTURE OUTPUT`
with a fresh output directory. The test checks 31 inputs for each
combination of Dense and all-active MoE-4, both split policies, both
device orders and two repeats. Before the fix, the worst observed prompt
KL divergence between splits was 8.57e-8 despite identical IDs. After the
fix all 496 requests had bitwise identical prompt scores and generation
IDs against their corresponding reference inputs. This establishes zero
KL for these recorded prompt rows only. It does not establish equality
to a previous executable, sparse expert routing or the 30B model.

### KV allocation for known prompts

Before recording a graph, Muse can allocate enough cache for the
known prompt, capped at the first 2,048 positions. It uses the same
power-of-two growth sizes as ordinary inference. When the full reserve
would be consumed or graphs are off, it grows on demand. Set
`STRATA_MUSE_KV_HINT=0` to turn off the hint.

Run the split comparison with `--compare-kv`. In 744 small-fixture
requests all prompt scores and token sequences matched, including the
incremental controls. For the 97-token first request followed by the
short cases, the two devices made six graph recordings in total,
down from twelve. With two process starts per condition the initial
prefill times in milliseconds were as follows. They include allocation
and graph creation. Model initialization precedes the timed section.

| Order | Model | Incremental | Hint |
| --- | --- | ---: | ---: |
| 3080 then 5060 Ti | Dense | 150.3 | 141.2 |
| 3080 then 5060 Ti | MoE-4 | 136.7 | 133.5 |
| 5060 Ti then 3080 | Dense | 139.3 | 132.7 |
| 5060 Ti then 3080 | MoE-4 | 134.4 | 136.8 |

The sample is too small to establish an overall latency improvement.

## DeepSeek V4.1 Flash 1214 handoff

In the Windows CUDA build use `strata.exe --dsv41 --p2p-si-info` or
`strata-dsv41.exe --p2p-si-info` to see the CUDA ordinals, PCI IDs,
display identities, hardware peer capabilities and the serial relay
policy. The Pseudo-SI estimates use 1,536 MiB of headroom on the
display GPU and 600 MiB on a secondary WDDM card. The engine's own
reserve and explicit GPU selection still apply. NVML display state
is matched by [PCI ID](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).
When unknown, the estimate keeps the larger WDDM reserve. Both
enumeration orders identified the 5060 Ti as the display GPU and the
3080 as the secondary GPU. The diagnostics also passed with both
software switches disabled.

The Windows CUDA 13 serial layer handoff can now submit the four
disjoint buffers for the residual, pre-state, indices and candidates
together. The two directions stay on their original streams, separated
by the original event. The [CUDA batch copy API](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-runtime-api/cuda_runtime_api/group__CUDART____MEMORY.html)
orders the batch in the stream. Individual copies may run in any
order, so no copy in a batch reads another's result. No BF16 rounding
is introduced. `STRATA_DSV41_BATCH_RELAY=0`, `STRATA_PSEUDO_P2P=0`
or `STRATA_HAKUA_EVOLVE=0` selects individual copies. The separate
parallel window path is unchanged.

The optional `ds4_relay_1214` target uses the production copy helper
with synthetic buffers. Wall times below include the destination
stream wait. Each direction used three warmup rounds and the median
of thirteen rounds of six calls with rotating order. Every round also
compared all bytes. The separate gather/scatter experiment was slower
in every case and stays in the test program.

| Direction | Total bytes | Four individual copies per side (µs) | One batch per side (µs) |
| --- | ---: | ---: | ---: |
| 3080 to 5060 Ti | 67,744 | 102.33 | 87.40 |
| 5060 Ti to 3080 | 67,744 | 119.68 | 94.22 |
| 3080 to 5060 Ti | 541,952 | 532.55 | 521.73 |
| 5060 Ti to 3080 | 541,952 | 551.65 | 542.33 |
| 3080 to 5060 Ti | 2,167,808 | 2012.18 | 1996.73 |
| 5060 Ti to 3080 | 2,167,808 | 2104.90 | 2096.00 |

The transfer test says nothing about the numerical effect of the
optional four-stream residual mixing. A nonzero mixing coefficient
can change logits. The DeepSeek indexer guard rejects non-finite
scores. Muse's page-bound optimization is a separate implementation.
No 1214 model pack was needed for the relay or diagnostic checks.
