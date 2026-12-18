# Custom LLMs, Fine-Tuned Models, 3-Tier MoE + LoRA Splitting, and NPU Support

This guide documents the opt-in **Custom LLMs, Fine-Tuned Models, 3-Tier VRAM/RAM/SSD MoE + LoRA, and NPU execution** feature added on branch `feat/custom-llms`.

Every existing official model family (`qwen`, `qwen36`, `ornith`, `hy4-flash`, `inkling-2-mini`, `ling-3.2-air`, `qwen4-35b-a3b`) keeps its default path unchanged. All features documented here are **opt-in**.

> **On this page:** [Overview](#overview) · [Quick Start](#quick-start) · [Compute Devices](#compute-devices) · [3-Tier VRAM / RAM / SSD + LoRA Splitting](#3-tier-vram--ram--ssd--lora-splitting) · [NPU Execution](#npu-execution) · [LoRA Adapters & PEFT Conversion](#lora-adapters--peft-conversion) · [Managed `llama-server` Fallback](#managed-llama-server-fallback) · [Implementation Architecture](#implementation-architecture) · [Measured Results & Validation](#measured-results--validation) · [Limitations & Known Gaps](#limitations--known-gaps)

---

## Overview

Strata now supports running your own custom and fine-tuned models across three layers (`terminal/`, `engine/`, `app/host/`):

1. **3-Tier VRAM / RAM / SSD Splitting for Custom MoE + LoRA Models:** Automatically inspects any GGUF v3 MoE or dense model and attached LoRA adapters, splits routed experts across VRAM (Tier 1), RAM (Tier 2), and NVMe SSD (Tier 3 via `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`), and pins LoRA weights in Tier 1/Tier 2 so cold SSD-streamed experts never incur a second disk seek.
2. **NPU & Hybrid NPU Execution:** Runs dense fine-tuned LLMs directly on an NPU (Intel AI Boost, AMD Ryzen AI XDNA, Qualcomm Snapdragon X Hexagon, or Apple Neural Engine), or runs large MoE + LoRA models in **Hybrid NPU + 3-Tier RAM/SSD** mode (NPU handles prefill, dense trunk, attention, and dense LoRAs while RAM + NVMe SSD stream routed experts).
3. **Hugging Face Direct Launch & PEFT LoRA Auto-Conversion:** Pass `hf://owner/repo` directly to `strata launch --model-path` to download and serve automatically, and pass local PEFT LoRA folders (`adapter_config.json` + `adapter_model.safetensors`) or `hf://` LoRA repos directly to `--lora` with automatic pure-Python conversion to GGUF v3 LoRA (including stacked 3D MoE routed-expert LoRAs).
4. **Managed `llama-server` Fallback:** Supervises a local `llama-server` process for arbitrary exotic GGUF architectures outside Strata's native engines, with `--lora-scaled`, `--chat-template-file`, `--mmproj`, and Prometheus metrics.

---

## Quick Start

### 1. Preview a plan without downloading or changing anything (`--plan`)

```sh
# Local GGUF or OpenVINO folder on NPU
python terminal/strata.py launch --model-path /path/to/model --device npu --plan

# Directly from Hugging Face on Intel AI Boost NPU
python terminal/strata.py launch --model-path hf://OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov --device npu --plan

# Large MoE GGUF + PEFT or GGUF LoRA in Hybrid NPU + 3-tier RAM/SSD mode
python terminal/strata.py launch --model-path /path/to/moe-model.gguf --device npu-hybrid --lora /path/to/my-lora.gguf:0.85 --ssd-stream on --plan
```

### 2. Launch straight from Hugging Face on your NPU

```sh
python terminal/strata.py launch \
  --model-path hf://OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov \
  --device npu --port 8080
```

This downloads the model into `~/.strata/hf-models/` (cached for subsequent runs), loads it on your NPU through Strata's `NpuTokenEngine`, and starts **Strata's built-in HTTP server and web UI** at `http://127.0.0.1:8080`:

- **Web UI:** `http://127.0.0.1:8080`
- **OpenAI Chat Completions:** `POST http://127.0.0.1:8080/v1/chat/completions`
- **OpenAI Responses:** `POST http://127.0.0.1:8080/v1/responses`
- **Anthropic Messages:** `POST http://127.0.0.1:8080/v1/messages`

### 3. Run via a standalone Strata JSON run config

Save a config file (e.g. `strata-my-npu.json`):

```json
{
  "custom": true,
  "display_name": "Qwen2.5-Coder-1.5B (Intel AI Boost NPU)",
  "model_name": "qwen2.5-coder-1.5b-int4-cw-npu",
  "base_family": "custom-gguf",
  "base_model": "custom",
  "backend": "npu",
  "device_mode": "npu",
  "npu_provider": "openvino",
  "model_path": "C:\\path\\to\\qwen2.5-coder-1.5b-int4-cw-ov",
  "chat_template_file": "C:\\path\\to\\chat_template.jinja",
  "max_context": 4096,
  "host": "127.0.0.1",
  "port": 8080
}
```

Start Strata's server with it:

```sh
python terminal/serve/server.py --engine strata --config strata-my-npu.json --port 8080
```

---

## Compute Devices

Pass `--device` to `strata launch` or set `"device_mode"` in your run config (also editable at runtime via `POST /config` and in `app/host` Local Model Import):

| `--device` / `device_mode` | Compute & Memory Layout | Best For |
| --- | --- | --- |
| `auto` | Discrete GPU (3-tier VRAM/RAM/SSD), UMA pool, or CPU+SSD | Default for GGUF MoE & dense models |
| `gpu` | Tier 1 VRAM → Tier 2 RAM → Tier 3 NVMe SSD | NVIDIA / AMD / Intel discrete GPUs |
| `npu` | Standalone NPU (`openvino` / `ryzen_ai` / `qnn` / `coreml`) | Low-power dense & fine-tuned models on laptop/mini-PC NPUs |
| `npu-hybrid` | NPU (dense trunk + prefill + dense LoRAs) + Tier 2 RAM (routed-expert LoRAs + warm experts) + Tier 3 NVMe SSD (cold experts) | Large MoE + LoRA models on NPU-equipped systems (e.g., 16–32 GB RAM laptops) |
| `cpu` | Tier 2 RAM → Tier 3 NVMe SSD | CPU-only hosts |

Additional `strata launch` flags:

| Flag | Values | Purpose |
| --- | --- | --- |
| `--npu-provider` | `auto\|openvino\|ryzen_ai\|qnn\|coreml` | Choose NPU runtime provider (default: `auto` from `npu_probe`) |
| `--lora` | `PATH[:SCALE]` (repeatable) | Attach `.gguf` LoRA, local PEFT folder, or `hf://` LoRA repo (scale `0.0..4.0`, default `1.0`) |
| `--chat-template` | `FILE` | Override Jinja chat template |
| `--ssd-stream` | `auto\|on\|off` | Control Tier 3 NVMe SSD cold-expert streaming |

---

## 3-Tier VRAM / RAM / SSD + LoRA Splitting

`terminal/strata_control/custom_moe_fit.py` replaces static per-family `BUILDS` tables for custom models with **metadata-driven 3-tier planning**:

1. **Bounded GGUF Inspection (`gguf_preflight.inspect_moe_lora`):** Reads GGUF v3 headers and tensor directories without loading weights, separating:
   - `dense_bytes`: embeddings, norms, attention Q/K/V/O, routers, shared experts, `lm_head`
   - `expert_bytes`: routed expert tensors (`_exps`, `.experts.`)
   - `lora_dense_bytes` & `lora_expert_bytes`: dense vs routed-expert `.lora_a` / `.lora_b` tensors, plus `adapter.lora.alpha` and inferred rank `r`
2. **Tier Allocation (`place_custom_3tier`):**
   - **Tier 1 (VRAM or NPU shared pool):** dense trunk + KV cache + dense/attention LoRAs + hottest routed experts (and routed-expert LoRAs while budget permits).
   - **Tier 2 (System RAM):** remaining **routed-expert LoRAs pinned first** (so cold experts streamed from SSD never need a second random disk seek) + warm routed experts + bounded DMA ring.
   - **Tier 3 (NVMe SSD ColdStore):** remaining cold routed experts streamed via `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` (`engine/src/custom_moe/moe_cold_store.hpp`) using Strata's shared `moe_wave_plan.hpp` and `ssd_stream_scheduler.hpp`.
3. **Preview from Python:**
   ```sh
   python -c "import sys, json; sys.path.insert(0, 'terminal'); from strata_control import models; print(json.dumps(models.plan_custom_llm('/path/to/model.gguf', device_mode='npu-hybrid', ram_gib=15.4)['tier_plan'], indent=2))"
   ```

---

## NPU Execution

### Supported NPU Platforms (`npu_probe.py` & `targets.py`)

| Vendor / NPU | Detection Method (Zero-WMI) | OS Targets | Provider | Runtime Requirement |
| --- | --- | --- | --- | --- |
| **Intel Core Ultra** (Intel AI Boost) | Windows `ComputeAccelerator` PnP registry (`winreg`, `VEN_8086`); Linux `/sys/class/accel` (`0x8086`, `intel_vpu`) | `windows-x86_64`, `linux-x86_64` | `openvino` | `pip install openvino-genai` |
| **AMD Ryzen AI** (XDNA / XDNA 2) | Windows `winreg` (`VEN_1022`); Linux `/sys/class/accel` (`0x1022`, `amdxdna`) | `windows-x86_64`, `linux-x86_64` | `ryzen_ai` | `onnxruntime-genai` (VitisAI EP) or `lemonade-server` |
| **Qualcomm Snapdragon X** (Hexagon) | Windows `winreg` (`QCOM` / `VEN_17CB`) | `windows-arm64` | `qnn` | `onnxruntime-genai` + Qualcomm QNN HTP runtime |
| **Apple Silicon** (ANE) | `sysinfo.system() == "Darwin"` + `arm64` | `macos-arm64` | `coreml` | `pip install coremltools` |

> **Important (3-Stage NPU Readiness):** `npu_probe.provider_readiness()` and `detect_npus()` separate three distinct stages so missing packages or missing userspace drivers never report false-ready:
> - `hardware_detected`: OS/PCI/sysfs/registry detected NPU silicon (`/dev/accel/accel*`, Windows `ComputeAccelerator`, Apple arm64 ANE).
> - `genai_available`: required GenAI inference package is installed (e.g. `openvino_genai`, not base `openvino` alone).
> - `runtime_initializable`: the runtime initializes and exposes an NPU device (`"NPU"` / `"NPU.*"` in `openvino.Core().available_devices`). On Linux, if `/dev/accel/accel0` exists but Intel's Level Zero NPU userspace libraries (`intel-driver-compiler-npu` / `intel-level-zero-npu`) are missing, OpenVINO exposes only `["CPU"]` and Strata reports `reason: "missing_userspace_driver"` with remediation steps.
>
> **Important (Windows WMI Safety):** Following Strata's `#4975` / `#5185` rules, neither `terminal/strata_control/npu_probe.py` nor `app/host/server/hardware.mjs` calls WMI on Windows. Both read the `ComputeAccelerator` PnP registry class directly.
>
> **Important (Automatic Chat Template Discovery for NPU Models):** When launching an NPU model (`--model-path DIR --device npu`), Strata resolves the chat template in strict order without modifying `DIR`:
> 1. Explicit `--chat-template FILE` (`chat_template_file` in config)
> 2. `DIR/chat_template.jinja`
> 3. `DIR/tokenizer_config.json` (`"chat_template"`, loaded in memory)
> 4. Configured tokenizer directory `chat_template.jinja`
> 5. Global Strata fallback (`terminal/serve/chat_template.jinja`)
>
> **Important (Intel Meteor Lake `NPU37XX` Quantization):** Meteor Lake NPUs (such as Intel Core Ultra 7 165U) require **channel-wise INT4** OpenVINO IR models (`*-int4-cw-ov`, e.g. `OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov`, `OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov`, `OpenVINO/gemma-3-4b-it-int4-cw-ov`). Group-wise asymmetric `*-int4-ov` models fail `vpux-compiler` on `NPU37XX` with `Unsupported DequantizeOp configuration`.

---

## LoRA Adapters & PEFT Conversion

### Pure-Python PEFT Safetensors → GGUF v3 LoRA Converter

`terminal/tools/lora_gguf.py` converts Hugging Face PEFT LoRA directories (`adapter_config.json` + `adapter_model.safetensors`) into canonical GGUF v3 LoRA files using only Python's standard library (no PyTorch or llama.cpp checkout required). It supports both dense attention/MLP projections and **stacked 3D MoE routed-expert LoRAs** (`mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}` → `blk.{l}.ffn_{gate,up,down}_exps.weight.lora_{a,b}`).

```sh
# Manual conversion
python terminal/tools/lora_gguf.py --src /path/to/peft-lora-dir --out /path/to/my-lora.gguf

# Automatic conversion during launch (no manual step needed)
python terminal/strata.py launch --model-path /path/to/model.gguf --device npu-hybrid --lora /path/to/peft-lora-dir:0.85
```

### Managing LoRAs on Existing Custom Configs

```python
from strata_cli.launch import custom
custom.attach_lora("strata-custom-moe-custom-demo.json", "/path/to/lora.gguf:0.75")
custom.list_loras("strata-custom-moe-custom-demo.json")
custom.detach_lora("strata-custom-moe-custom-demo.json", "lora")
```

---

## Managed `llama-server` Fallback

For exotic GGUF architectures outside Strata's native engine paths, `terminal/serve/llama_backend.py` supervises a local `llama-server` process on loopback (`127.0.0.1:<ephemeral_port>`) with `--lora-scaled`, `--chat-template-file`, `--mmproj`, `-ngl`, `-c`, `-np`, and Prometheus `/metrics` parsing.

Binary lookup order (opt-in; never bundled into official Strata installers):
1. `cfg["llama_server_exe"]`
2. `STRATA_LLAMA_SERVER` environment variable
3. `<components>/llama-cpp/llama-server[.exe]`
4. System `PATH` (`shutil.which("llama-server")`)

---

## Implementation Architecture

| Layer | Files Added / Modified | Responsibility |
| --- | --- | --- |
| **Control & Fit** | `terminal/strata_control/gguf_preflight.py`, `custom_moe_fit.py`, `npu_probe.py`, `targets.py`, `custom_models.py`, `models.py`, `shape_engine.py` | Bounded GGUF MoE/LoRA inspection, 3-tier VRAM/RAM/SSD + NPU/Hybrid planner, zero-WMI NPU probe, `custom-moe`/`custom-gguf` families, `plan_lora_import()`, `plan_custom_llm()` |
| **Tools** | `terminal/tools/lora_gguf.py`, `terminal/tools/hf_import.py` | Pure-Python PEFT safetensors → GGUF v3 LoRA converter (dense + 3D MoE), `hf://` repo inspection & downloader |
| **Server & CLI** | `terminal/serve/npu_backend.py`, `terminal/serve/llama_backend.py`, `terminal/serve/server.py`, `terminal/serve/runconfig.py`, `terminal/strata_cli/launch/cmd.py`, `terminal/strata_cli/launch/custom.py` | Pluggable `NpuServerEngine` + `NpuTokenEngine` wired directly into Strata's real `server.py`, managed `llama-server` backend, editable config keys, `strata launch --device/--npu-provider/--lora/--chat-template/--ssd-stream` |
| **Native C++ Engine** | `engine/src/custom_moe/` (`moe_cold_store.hpp`, `lora_adapter.hpp/.cpp`, `npu_delegate.hpp`, `custom_moe_model.hpp/.cpp`, `custom_moe_main.cpp`, `CMakeLists.txt`, 3 CTest files), `engine/CMakeLists.txt` | Opt-in `strata-custom-moe` shape engine (`STRATA_BUILD_CUSTOM_MOE`), `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` `MoeColdStore`, multi-LoRA stack, dynamic `LoadLibrary`/`dlopen` `NpuDelegate` C ABI |
| **Desktop App & Host** | `app/host/server/hardware.mjs`, `app/host/server/local-models.mjs`, `app/host/src/lib/custom-models.ts`, `app/host/src/components/LocalModelImport.tsx` | Zero-WMI `detectNpu()`, universal GGUF v3 inspection, `custom-moe` display group, Compute Device & LoRA scale controls in import dialog |

---

## Measured Results & Validation

### Live Hardware Measurements
> **Measured on (Windows):** Windows 11 AMD64, Intel Core Ultra 7 165U, 15.4 GiB RAM, Intel(R) AI Boost NPU (`PCI\VEN_8086&DEV_7D1D`, `NPU37XX`), OpenVINO `2026.4.1`, `openvino_genai 2026.4.1.0`, branch `feat/custom-llms`.
>
> **Independent check (Linux):** Ubuntu 26.04, GCC 13 (`cpu-check` preset with `-DSTRATA_BUILD_CUSTOM_MOE=ON`), Intel Core Ultra 7 155H laptop (`/dev/accel/accel0`), Intel 1.39.1 Level Zero userspace libraries, OpenVINO `2026.5.1`, `openvino_genai 2026.5.1.0`: `strata-custom-moe` built and `lora_adapter_test`, `custom_moe_test`, and `npu_delegate_test` passed; FP16 matmul matched NumPy on `NPU.0`; `NpuServerEngine` loaded `OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov` (`fcf38bc9`, 512-token context) and streamed correct temperature-0 answers (backend wrapper exercised directly; HTTP adapter and throughput not measured on Linux).

| Test | Measured Result |
| --- | --- |
| Zero-WMI NPU detection (`npu_probe.py` & `hardware.mjs`) | Detected `Intel(R) AI Boost` (`openvino`, `runtime_ready: true`) |
| Real NPU silicon dense + rank-16 LoRA projection (512×512, 50 iters) | Compile `1,391.7 ms`, avg **`1.572 ms/call`**, `max_abs_err = 0.002695` vs FP32 NumPy reference |
| Live `strata launch --model-path hf://OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov --device npu` through Strata's real `server.py` | Downloaded 12 files from HF, compiled onto `NPU37XX`, answered `/v1/chat/completions` (`16.28 tok/s` decode measured on NPU; `5.68 s` end-to-end reply) |
| Live Hybrid NPU + 3-Tier RAM/SSD plan (24 GB MoE + 0.7 GB MoE LoRA on 15.4 GiB RAM) | Tier 1 NPU `3.037 GB`, Tier 2 RAM `7.535 GB` (658 warm experts + `0.6 GB` expert LoRA pinned), Tier 3 SSD `14.665 GB` (1,390 cold experts, `0.0 GB` LoRA spilled to SSD) |

### Automated Tests
- **Passed (70/70 Python tests + JS syntax checks):**
  - `terminal/tests/terminal/test_custom_moe_fit.py` — 5/5 passed
  - `terminal/tests/terminal/test_npu_probe.py` — 4/4 passed
  - `terminal/tests/terminal/test_hf_and_lora_tools.py` — 2/2 passed (including PEFT safetensors MoE LoRA → GGUF v3 conversion & preflight round-trip)
  - `terminal/tests/terminal/test_custom_models_0223.py` — 50/50 passed (zero regressions on official/custom model paths)
  - `terminal/serve/test_npu_backend.py` — 2/2 passed
  - `terminal/serve/test_llama_backend.py` — 3/3 passed
  - `terminal/serve/test_runconfig.py::Apply` — 4/4 passed
  - `node --check app/host/server/hardware.mjs` and `app/host/server/local-models.mjs` — passed
- **Not run locally (missing local toolchains/deps):**
  - C++ CMake/CTest builds (`cmake --preset cpu-check`, `lora_adapter_test`, `custom_moe_test`, `npu_delegate_test`, CUDA/HIP/Metal/SYCL builds) — no `cmake`, MSVC `cl`, `nvcc`, or `hipcc` installed on the test machine.
  - `app/host` `npm test` / `npm run build` — `app/host/node_modules` not installed on the test machine.
  - `terminal/serve/test_runconfig.py::Http` (`regex` not installed in system Python) and `test_custom_tui_0223.py` (`textual` not installed).
  - Non-Intel NPU hardware (AMD Ryzen AI XDNA, Qualcomm Snapdragon X QNN, Apple Silicon ANE) — unit-tested with mocks/sysfs fixtures, not yet benchmarked on physical hardware.

---

## Limitations & Known Gaps

1. **C++ Engine (`strata-custom-moe`):** `engine/src/custom_moe/` implements the 3-tier `MoeColdStore`, `LoraStack`, `CustomMoeRuntime`, `NpuDelegate` C ABI, and FP32 reference projection + CTest suite, but full quantized transformer decode loops (attention/RoPE/KV cache + CUDA/HIP/Metal/SYCL kernels) and vendor-specific `strata_npu_<provider>.dll/.so` plugin libraries are follow-up work and have not been compiled or GPU-benchmarked yet.
2. **NPU Model Formats:** Standalone NPU execution requires a model format supported by the chosen provider (OpenVINO IR `*-int4-cw-ov` for Intel Meteor Lake `NPU37XX`; ONNX GenAI for AMD XDNA / Qualcomm QNN; CoreML package for Apple ANE). Raw GGUF files are not auto-converted to OpenVINO IR/ONNX in-place yet.
3. **CoreML ANE Streaming:** `CoreMlAneProvider` in `terminal/serve/npu_backend.py` loads `MLModel` with `CPU_AND_NE` but requires a tokenizer-equipped CoreML LLM wrapper for token-by-token streaming.
4. **Windows `llama-server` Discovery:** `llama-server` is not bundled; users who want the fallback backend for exotic GGUF architectures must install `llama.cpp` on `PATH` or set `STRATA_LLAMA_SERVER`.
5. **Thinking-Model Parsing in `NpuTokenEngine`:** Custom NPU models default to non-thinking mode (`"thinking": false` in config, emitting `</think>` to Strata's parser so replies stream into `message.content`). Set `"thinking": true` in the run config for reasoning models that emit their own `<think>...</think>` blocks.
6. **Global `strata` PATH vs Source Checkout:** Running `strata launch --device npu` requires either running from this checkout (`python terminal/strata.py launch ...`) or reinstalling the terminal from `feat/custom-llms`.
