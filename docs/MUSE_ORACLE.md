# Muse layer comparison

The CPU regression runs the same six token IDs (3 1 4 2 6 5) one at a time.
It compares the normalized embedding, every block output and the full logits.
The reference is [llama.cpp b13550](https://github.com/ggml-org/llama.cpp/blob/b13550/src/models/muse-glimmer.cpp).
[Basalt](https://github.com/jesdga95/basalt/blob/9a0da14b3e626e33a656f3efc29ccb53519b315c/src/models/museglimmer/model.cpp#L331-L354)
provided a second source check on rotation. We did not run a Basalt benchmark.

Normalize the embedding before adding residuals. Rotate adjacent Q/K coordinates
on sliding layers only. Use 1e-8 for the two post norms and scale logits before
softcapping. After the other corrections, rotating all layers still caused a jump
in the F32 Dense residual error from 2.38e-7 to 0.02078 at token index 1,
layer 3 (both zero based). The first token alone cannot test this rotation.

## Small CPU results

Windows x64, single CPU thread in llama.cpp, F32 KV, flash attention disabled.
Values are maximum absolute differences against the reference over six positions.

| Fixture | Strata | Residual | Logits | Same top token |
| --- | --- | ---: | ---: | ---: |
| F32, 52 layers | Dense | 3.49e-6 | 1.49e-7 | 6/6 |
| F32, 52 layers | MoE-4 | 3.58e-6 | 1.11e-7 | 6/6 |
| FFN Q4_K, 8 layers | Dense | 1.19e-6 | 1.79e-7 | 6/6 |
| FFN Q4_K, 8 layers | MoE-4 | 9.54e-7 | 2.24e-7 | 6/6 |

The Q4_K case uses four aligned FFN slices. The reference uses the F32
dequantization of those same weights from Python gguf. This isolates weight
layout from activation quantization. It does not exercise uneven padding.
Neither test establishes zero KL, 30B chat quality, CUDA accuracy or speed.

## Reproduce on Windows

Use a fresh directory and an x64 MSVC developer shell. Install NumPy and gguf.
Extract the CPU x64 DLLs from the official b13550 release under .\llama.
Use matching headers at commit 60623daf329e0ff7e0071527b31086a345944f6c.
Set SRC to the Strata checkout, LIBDIR to its built libraries and LLAMA to the
llama.cpp source checkout. Run in cmd.exe.

```bat
set PROBE=%SRC%\tools\evolution\muse_oracle
set PATH=%CD%\llama;%PATH%
cl /nologo /std:c++20 /EHsc /MD /utf-8 /I"%LLAMA%\include" /I"%LLAMA%\ggml\include" "%PROBE%\llama_trace.cpp"
cl /nologo /std:c++20 /EHsc /MD /utf-8 /I"%SRC%\engine\include" "%PROBE%\strata_trace.cpp" "%LIBDIR%\strata_core.lib" "%LIBDIR%\strata_quant.lib"
python "%PROBE%\run.py" results
```

The output directory must be new. Each fixture produces three binary traces,
per-position CSV errors and comparison.json. The comparator fails on wrong
length, empty rows, nonfinite data, a different top token or any absolute
error above 1e-4. These tolerances apply to the synthetic cases only.

## Local 30B Q4_K diagnostic

On Windows with CUDA 13.5, a diagnostic runner processed the same 159-token
Japanese arithmetic prompt in four-layer groups. The RTX 3080 (SM86) ran
layers 0 through 19 and the RTX 5060 Ti (SM120) ran 20 through 51.
The runner handed residuals through host files between groups. This is a
correctness test, not a resident two-GPU throughput measurement.

Dense and the all-active four-way split had byte-identical hidden states at all
8,268 positions across the 52 layers. The 202,048 final-position logits were
identical. The top token was 30 (2), with logit 18.54612. KL(Dense || MoE)
was zero at this position. No trained sparse route or QSA was used.

The comparison against independent PyTorch traces **failed** the 0.999
cosine floor at two positions. The minimum was 0.9988797 at zero-based layer
50, token index 120. The top token matched, with KL(PyTorch || Dense) of
5.14e-6. The maximum absolute logit difference was 0.19851. A separate CPU
replay of the first two input tokens through 52 layers matched top IDs 15
and 321 between Dense and MoE. Neither test generated a full conversation.

The diagnostic links cuda_slice.cu in place of the Muse CUDA library with
STRATA_HAVE_MUSE_GLIMMER_CUDA=1. Build cuda_trace.cpp with the same include
directories as the engine and link strata_kernels, strata_core, strata_pf_fp4,
strata_quant, cudart and cudadevrt. In the directory containing cuda_trace.exe
run the following twice, with a separate empty output path for each model.

```bat
python "%PROBE%\slices.py" model.gguf ids.txt new-output --devices 0 1 --cut 20 --reference reference-dir
```

The ID file is comma separated. The optional reference directory contains
ref0.npy through ref51.npy with shape [variants,159,6656] and oracle.npy with
shape [variants,202048]. Variant zero holds the corrected PyTorch outputs.
Diagnostic dumps contain prompt-derived data. Keep them private.

## Greedy selection latency

Compile greedy_bench.cu with CUDA 13.5, C++20, -O3 and native code for SM86
and SM120. CUDA events measured seven batches of 200 selections after one
warmup batch. The synthetic vector had 202,048 F32 values. Median times
in microseconds on this Windows PC were as follows.

| GPU | One block | Two passes | First-pass blocks |
| --- | ---: | ---: | ---: |
| RTX 3080 | 26.85 | 21.31 | 256 |
| RTX 5060 Ti | 22.77 | 17.72 | 128 |

All four launch configurations matched the sequential scan for 64 cases per
GPU, including ties, NaN and infinity. The C17 and C++20 header selects one
block for other architectures, small vocabularies or insufficient scratch.
This result excludes model evaluation and host transfer. It does not establish
a speed advantage over Basalt, Yasakani or any other inference engine.
