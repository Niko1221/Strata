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
