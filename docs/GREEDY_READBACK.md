# Token selection and host transfers

Source review against e9bbb361f. CUDA checks below cover selected operations. Counts describe payloads for the token choice alone. Router traffic, staging, verification, telemetry and communication between devices are separate.

| Path | Finding and scope |
| --- | --- |
| Muse CUDA | Serve uses a four-byte GPU pick for plain greedy output. A prompt logit dump still reads the full first row. The 202,048 FP32 scores otherwise occupy 808,192 bytes. The CLI avoids the unused final step when no dump is requested. |
| Q38 | The regular generator and MTP target rows can use GPU picks without penalties or Japanese masking. The draft uses the raw maximum. Preserve full dumps and forced tokens. |
| NemoChonk reference CUDA | Serve skips the vocabulary head before the last prompt token. Greedy output needs one ID. The separate NC and NCX runners have their own selection paths. Check nc_engine.cu and ncx_serve.inc independently. |
| Ergo CUDA | Greedy CLI prints ID and score. Return both after the chunked projection. Set STRATA_ERGO_FULL_LOGITS=1 to compare with the full row. The CPU API is unchanged. |
| Qwen 3.6 | q36_engine.cu greedy() already reads one four-byte value. |
| Qwen MoE and MTP | core/verify.cpp has a device argmax route and full-row reads. Check core/mtp.cpp and speculative acceptance separately before narrowing transfers. |
| DeepSeek V4.1 | The 1214 sampler reduces 32 blocks per row on the tested cards in plain greedy mode. The distributed argmax_share_kernel has its own communication path. |
| HY4 Flash | Metal has argmax_row. The GGUF CUDA runner has gpu_pick.cuh and full-row output options. |
| Q4 Lite, Ling32, Inkling2 and split | Existing device selection in q4_engine.cu, ling32_layers.cu, ink_cuda_backend.cu and split/src/kernels.cu. No blanket replacement of verification. |
| Metal and SYCL | Metal sample.metal contains a two-pass maximum. SYCL verify.cpp has row selection. Backend execution remains untested. |
| Standalone dense library | Returns logits to its caller by contract. Preserve that API. |
| Spark | Build wrapper. Review the selected backend. |

## Local CUDA measurements

On Windows with CUDA 13.5, the Q38, NemoChonk and Ergo CUDA sources
compiled for SM86 and SM120. The standalone greedy_top1_test passed 117
checks on each GPU, including non-default streams, ties, selected scores,
NaNs and scratch bounds. These are kernel checks. Testing these three
engines with full weights is still pending.

The [DeepSeek V4.1 Flash 1214 vocabulary](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
has 129,280 entries. The small CUDA target ds4_greedy_1214 compares
sample_tokens with the previous scalar kernel on synthetic FP32 rows.
The two paths and a CPU scan agreed on 96 rows per GPU. Four extra
checks exercise bias, repeat penalty, misalignment and a different width.
Set STRATA_DSV41_SCALAR_GREEDY=1 before startup to disable vector reads.

| GPU | Rows | Previous (us) | sample_tokens (us) | Throughput ratio |
| --- | ---: | ---: | ---: | ---: |
| RTX 3080 | 1 | 33.290 | 15.718 | 2.12x |
| RTX 3080 | 6 | 29.179 | 14.802 | 1.97x |
| RTX 5060 Ti | 1 | 24.210 | 15.434 | 1.57x |
| RTX 5060 Ti | 6 | 23.700 | 14.203 | 1.67x |

Each time is the median of nine CUDA event measurements of 200 calls,
divided by 200. We discarded three warmups and rotated run order.
The input stayed on each device. Each GPU ran separately. These times
exclude model execution, tokenization, host transfers and startup.
They do not measure prefill, decode or performance against other engines.

## DeepSeek 1214 CUDA comparison

The revised GPU picker uses 16 bytes per row and one launch. It checks
alignment, width, penalties, bias and workspace capacity before selecting
the fast path. The engine reserves scratch on the head GPU for SM86 and
SM120. The device-side reduction needs CUDA 12.8 or newer at build time.
The complete model and sampler translation units compiled for both
architectures. The cross-engine test uses synthetic rows only.

The table reports microseconds per call for 129,280 FP32 scores per row.
Each cell shows ordinary launches followed by CUDA Graph replay. Graph
timing uses two replays of a 100-call graph, excluding graph construction.
All three implementations use the same stream, cached input, C++20,
CUDA 13.5 compiler, Windows WDDM driver 610.88 and runtime 13.3. We
used the warmup and median protocol above. All agreed with the CPU on
96 rows per GPU. These are individual runs. Windows launch cost varies.

| Device | Rows | Basalt | Maya | Strata |
| --- | ---: | ---: | ---: | ---: |
| RTX 3080 | 1 | 42.097 / 33.229 | 33.198 / 25.559 | 10.435 / 2.447 |
| RTX 3080 | 6 | 37.478 / 33.275 | 30.269 / 25.549 | 12.088 / 3.784 |
| RTX 5060 Ti | 1 | 11.540 / 3.176 | 24.258 / 18.322 | 10.677 / 2.058 |
| RTX 5060 Ti | 6 | 10.649 / 5.529 | 23.917 / 18.328 | 9.998 / 3.039 |

On the 5060 Ti, ordinary launches missed the 1.5x target against Basalt.
Graph replay measures only the repeated selection kernel. The regular
decoder does not capture this graph. No model-level speedup follows from
these results.

### Reproduce the comparison

Use clean external source checkouts. The test directly includes the
[Basalt greedy kernels](https://github.com/jesdga95/basalt/blob/9a0da14b3e626e33a656f3efc29ccb53519b315c/src/kernels/cuda/sampler_greedy.cuh)
and the [Maya sampler](https://github.com/mw00/project-maya/blob/dce6cdc8f0edbfd2caaf15b43bb9ac2ab5343f40/src/kernels/cuda/sampler.cu).
The adapter checks the same cluster support as Basalt. It selected one
block on SM86 and the eight-block cluster on SM120. The full source
trees and their weights are unnecessary. Keep the upstream licenses
with the external files.

Set BASALT and MAYA to those checkout directories. From the Strata root,
in a Visual Studio x64 developer prompt with the CUDA toolkit on PATH,
run the following commands in a separate build directory with SRC
pointing to the Strata root.

~~~bat
copy /b "%MAYA%\src\kernels\cuda\sampler.cu" maya_sampler.cu
nvcc -std=c++20 -O3 --extra-device-vectorization -Xptxas=-O3 -Xcompiler=/MD -Xcompiler=/utf-8 ^
  -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_120,code=sm_120 ^
  -I. -I"%BASALT%\include" -I"%BASALT%\src\kernels\cuda" -I"%MAYA%\include" ^
  -I"%SRC%\engine\include" -I"%SRC%\engine\dsv41\include" -I"%SRC%\engine\dsv41\src" ^
  "%SRC%\engine\dsv41\tests\compare_greedy_1214.cu" -o compare.exe
compare.exe
compare.exe graph
~~~

## Qwen3.8 finite check and token readback

On SM86 and SM120, a greedy request with 248,320 words now checks every
logit and picks the first maximum in one pass. A pinned transfer returns
the sticky error word and one to four IDs. Only the requested rows travel
to the CPU. The same stream also checks KV state separately on decode.
A sampled request reuses a separate head graph. Penalties, Japanese
orthography, forced tokens, conservative runs and dumps keep the previous
selection path. Set `STRATA_Q38_SEPARATE_PICK=1` before loading to compare.

Windows, CUDA 13.5, FP32 synthetic logits. Each GPU passed 224 ordinary
and graph cases including ties, mixed signed zeros, NaNs outside the
winning lane, infinities, errors from earlier layers and recovery after
reset. The table measures wall time from error reset to ID availability.
Both paths use pinned host output. The separate variant applies a
per-element finite check, then calls the original two-pass reduction once
per row. The combined version uses 64 blocks per row. The medians use
nine alternating samples of 30 calls after three warmups. No weights, KV
cost, projection or decoding loop enter these times.

| GPU | Rows | Separate µs | Combined µs | Ratio |
| --- | ---: | ---: | ---: | ---: |
| RTX 3080 | 1 | 83.963 | 41.287 | 2.03× |
| RTX 3080 | 4 | 214.127 | 43.687 | 4.90× |
| RTX 5060 Ti | 1 | 117.170 | 58.283 | 2.01× |
| RTX 5060 Ti | 4 | 313.537 | 66.950 | 4.68× |

Build the optional `q38_readout_test` target with Q38, CUDA 12.8 or
later, and tests enabled. Run it directly on a CUDA host.

### Comparison with YASAKANI

The external reference is [YASAKANI launch_argmax](https://github.com/yasakani-dev/yasakani/blob/8e993b122509308a73b38e8ad4ea565ff5b9a1ff/src/misc_kernels.cu#L253-L260).
The comparison uses a single FP32 input per vocabulary item, a nonuniform
multiplier for each item, no suppression and no XSM. Both implementations
multiply, write all scores and select IDs. The Strata test adapter adds
the multiplication and full output store to the shared reduction. Production
Q38 already has its logits and uses the finite check above. Only the
reduction is shared. This comparison does not measure a Muse implementation.

The table uses 64 blocks per Strata row and the lowest median among the
reference's one- and two-kernel variants. On SM120 the test also includes
both variants with [programmatic dependent launch](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
enabled. For each GPU, shape and launch mode, all input matrices stay
resident. One CUDA event interval covers 100 calls, either issued directly
or captured in one graph. The test rotates order, discards three warmups
and reports nine-sample medians. Each case checks every output float
bitwise against CPU multiplication and verifies every selected ID,
including a tied first row. These timings exclude host readback.

| GPU | Rows | Launch | YASAKANI µs | Strata µs | Ratio |
| --- | ---: | --- | ---: | ---: | ---: |
| RTX 3080 | 1 | Direct | 10.650 | 10.578 | 1.01× |
| RTX 3080 | 1 | Graph | 5.386 | 3.164 | 1.70× |
| RTX 3080 | 4 | Direct | 22.118 | 18.473 | 1.20× |
| RTX 3080 | 4 | Graph | 17.869 | 14.326 | 1.25× |
| RTX 5060 Ti | 1 | Direct | 10.739 | 9.907 | 1.08× |
| RTX 5060 Ti | 1 | Graph | 4.802 | 2.742 | 1.75× |
| RTX 5060 Ti | 4 | Direct | 24.176 | 14.743 | 1.64× |
| RTX 5060 Ti | 4 | Graph | 13.692 | 6.859 | 2.00× |

For the model-free comparison, point `YAS` at the external checkout's
`src` directory at commit `8e993b122509308a73b38e8ad4ea565ff5b9a1ff`.
Keep its Apache 2.0 license with the external source. From the Strata root
in a Windows developer command prompt, run

~~~bat
nvcc -O3 -std=c++20 -DNOMINMAX -Xcompiler=/MD -Xcompiler=/utf-8 ^
  -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_120,code=sm_120 ^
  -Iengine/include -I"%YAS%" engine/tests/compare_q38_readout.cu -o compare_q38.exe
compare_q38.exe
~~~

## Validation before rollout

Run the standalone CUDA test in engine/tests/greedy_top1_test.cu and the Muse tests on both GPUs. Compare the complete sequence of generated IDs with the full-logit baseline. Check ties, early stopping, cancellation, reset, Japanese masking, seeded sampling, penalties, MTP acceptance and dump bytes. Use a separate full-logit comparison to compute KL. ID equality alone cannot establish KL equality. Measure prefill and decode after warmup on identical prompts, weights, context and hardware. No cross-engine speed ranking has been established.
