# BasinKV on Windows

BasinKV is an experimental local backend for compatible Qwen3.6-class MoE GGUFs. It uses a bounded GPU cache for full-attention history, restores selected blocks from an INT8 cache in system RAM and leaves the recurrent layers to llama.cpp. The Windows profile uses CUDA SM120a, a single parallel slot and an FP16 GPU cache. The 2K–128K context setting must also fit the model and the machine. The 2,048-token hot cache and the overall context setting measure different things. The host reserves RAM for the full allowed history.

## Install and select BasinKV

1. Download `BasinKV-0.1.1-windows-x64-sm120a.7z` from [Hakua 0.11.0](https://github.com/zapabob/Strata/releases/tag/v0.11.0). Compare its SHA-256 to the release list. Extract its `basinkv` folder into `%LOCALAPPDATA%\Strata\components\local-backends`, or into `local-backends` under your configured `STRATA_COMPONENTS_DIR`. Keep `runtime.json` alongside `llama-server.exe`.
2. In the desktop app, use **Use a local GGUF** and select the compatible model file. After checking the file, choose **Try with BasinKV**, then **Use this model**. The run screen selects BasinKV and FP16 K/V. For a previously imported model, you can select the same values in the run screen’s expert settings.
3. Leave GPU layers on **Automatic**, enable Flash Attention and set parallel slots to **1**. Select a context that fits the model and your available RAM, then load the model. Strata verifies the runtime package before launching it.
4. To return to your usual backend, set **llama-server backend** to **Automatic** and restore the cache precision for that backend before loading again.

The BasinKV package is separate from the CUDA engine and the Windows installer. Its verified source and payload are tied to this version of Hakua. The standard local backend remains the default. See the [release record](HAKUA_RELEASE.md) for what was exercised on Windows.

## Source and build

The integration uses [BasinKV `267036b8`](https://github.com/zapabob/basinkv/tree/267036b8d1c9a1f5ba5521027b339f34114b0c03/integrations/llamacpp) and [llama.cpp `ca123ba7`](https://github.com/ggml-org/llama.cpp/tree/ca123ba76311290ec6ab041dd2058fed8d9f03d2). Use BasinKV’s `apply_llamacpp_wiring.py` to check and apply its patch at those revisions. Build the `llama-server` target with MSVC, Ninja and CUDA 13.5. Enable `GGML_CUDA` and `GGML_CUDA_GRAPHS`, disable `GGML_NATIVE` and `GGML_CUDA_NCCL` and set `CMAKE_CUDA_ARCHITECTURES=120a-real`. If the installed toolkit keeps the CCCL headers in a nested include folder, pass that path to the CUDA compiler. A toolkit missing `nvml.h` can use the NVML SDK header from the CUDA 13.3 toolkit. Stage the resulting server with [`package_basinkv.py`](../tools/packaging/package_basinkv.py) and supply the CUDA and MSVC redistributable directories via `--search`. The staging command prints the manifest digest used by Hakua.

Source licenses and runtime notices are included in the companion archive.
