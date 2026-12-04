# Qwen3.6 on Intel Arc

With `STRATA_SYCL_QWEN35=ON`, one SYCL `strata` binary supports Qwen3.8-Flash-Next (`qwen4exp`) and
Qwen3.6-35B-A3B (`qwen35moe`). It selects the decoder from the GGUF header at startup. Each engine process
loads one model and can serve multiple sessions for that model.

## Build and check

From the repository root, use a [oneAPI environment](INTEL.md). The B580 build was tested with oneAPI 2026.2.
Set `STRATA_GGML_DIR` to the root of a local llama.cpp checkout if the vendored ggml dependency is unavailable.

```sh
cmake -S engine/sycl -B build-q36-sycl -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DSTRATA_SYCL_AOT=bmg-g21 -DSTRATA_SYCL_QWEN35=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=OFF -DSTRATA_SYCL_PARITY=ON \
  -DSTRATA_GGML_DIR=/path/to/llama.cpp \
  -DSTRATA_Q36_PARITY_GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
cmake --build build-q36-sycl --target strata strata-q36 \
  strata_q36_router_parity strata_q36_kernel_parity strata_q36_attention_values_parity \
  strata_q36_decode_legacy_parity strata_q36_addrms_parity strata_q36_expert_parity
build-q36-sycl/strata --families
# qwen4exp qwen35moe
ctest --test-dir build-q36-sycl -R '^strata_q36_' --output-on-failure
```

## Run a prepared model

This command starts the engine's serve protocol with the full Unsloth `UD-Q4_K_XL` GGUF and an 8192-token context.
See the [model guide](MODELS.md#qwen36-35b-a3b) for RAM planning.

```sh
build-q36-sycl/strata --native /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --max-context 8192 --prefill 128 --expert-vram 6 --expert-slots 64 \
  --cpu-threads 6 --mtp 2 --no-graph --serve
```

For HTTP, set the config's `exe` to the absolute path to this `strata` binary, `arch` to `qwen35moe`,
and `args` to the model arguments above without `--serve`. To reproduce the two-session MTP test, set `parallel` to
2 and add `--batch-mtp` to `args`. From `terminal/`, use the setup Python environment or install `requirements.txt`, then run:

```sh
python -m serve.server --engine strata --config /path/to/config.json --host 127.0.0.1
```

## Images

Build the CPU picture reader from the repository root:

```sh
cmake -S terminal/tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision
```

In the server config's `vision` block, set `exe` to the absolute path to `build-vision/bin/strata-vision`,
`model` to the same model GGUF, `mmproj` to the matching `mmproj-F16.gguf`, and `gpu` to `false`. The
server enables image input when the block is present. The reader encodes images on the CPU and passes the
embeddings to the SYCL engine.

## Tested setup and limits

The Linux Arc B580 12 GB test used hybrid CPU/GPU experts, two 8192-token session slots, MTP with two draft tokens,
and CPU vision. The engine disables GPU command graph capture for hybrid experts. The example includes `--no-graph`
to make that setting explicit.

Other Intel devices, quantizations, GPU vision, graph capture in all-GPU mode, and the default CPU quantization
backend still need validation for Qwen3.6.
