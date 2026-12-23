# MiniCPM5-15B-A2.5B (`strata-minicpm5`)

Standalone native **Strust** engine for OpenBMB `MiniCPM5-15B-A2.5B` (`minicpm5_moe`) supporting **AMD HIP `gfx1200` (Radeon RX 9060 XT, RDNA 4)** and a portable **CPU reference** backend.

## Features

- **GGUF Loader & Layout Validation** — POSIX `mmap` (`PROT_READ`, `MAP_PRIVATE`, instant ~43 ms load on 9–16 GB weights; `--no-mmap` fallback), reusing `strata/artifact/gguf_reader.hpp` and `strata/core/family_layout.hpp`.
- **Tokenizer & Chat Template** — Full GGUF GPT-2 BPE (130,560 vocab / 129,794 merges) & SentencePiece fallback, special-token handling, and ChatML framing (`<|im_start|>role\ncontent<|im_end|>\n`).
- **v1 Quantization Formats** — `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K` (covering `Q4_K_M` and `Q8_0` GGUFs).
- **Architecture Fidelity** — GQA attention with **O(1)-shared-memory online softmax** (no Q/K norm), **separate attention gate** (`attn_out *= sigmoid(attn_gate)`), leading dense SwiGLU FFN (`layer < n_dense_layers`), **SIGMOID/top-k MoE router** (unbiased weights, normalized, scale `3.66`, `exp_probs_b.bias`), and ungated shared expert.
- **Batched `hipBLASLt` Prefill, Wave32 WMMA FlashAttention-2, Split-K FlashDecoding & `M=1..8` Fused MoE Verify** — Chunked `hipBLASLt` WMMA prefill + RDNA4 Wave32 FP16 WMMA FlashAttention-2 (`3,361.7 tok/s` at 2048 tokens, `3,468.7 tok/s` at 512 warm), Split-K FlashDecoding (`117.2 tok/s` at 2048 context), fused `Q+K+V+Gate` & `SwiGLU` `M=2..8` verify, parallel `moe_group_m8`, and GPU-side greedy argmax (`mc5_hip_kernels.cuh`).
- **DSpark Block Speculative Drafter (`--draft`, `--draft-window`, `--draft-conf`)** — Loads `MiniCPM5-15B-A2.5B-DSpark.gguf` (`dflash` architecture, tapping target layers `[1, 7, 13, 19, 25]`, Markov rank-256 head + confidence head) with on-the-fly BF16→Q8_0 GPU upload (`862 MB → 506 MB` VRAM, ~2× faster draft) and 100% exact greedy parity (`EXACT_MATCH=True`).
- **Universal PEFT Safetensors & GGUF LoRA Adapter Support (`--lora PATH[:SCALE]`)** — Reusable `strata/core/lora_adapter.hpp` supporting PEFT (`adapter_config.json` + `adapter_model.safetensors`) and GGUF (`*.lora_a`/`*.lora_b`) across MiniCPM5, Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8, and NemoChonk (`cos = 0.99999991` HIP vs CPU).
- **Built-in HTTP+SSE Server & LAN Discovery** — Zero-dependency POSIX server exposing:
  - `GET /health`
  - `GET /v1/info` (host metadata for LAN discovery)
  - `GET /v1/models`
  - `GET /v1/telemetry` (Strata `schema_version: 1` contract + `gpu` VRAM/expert object)
  - `GET /v1/activity`
  - `POST /v1/chat/completions` (streaming SSE & non-streaming, streaming `<think>...</think>` / `[THINK]...[/THINK]` splitter into `reasoning_content` + `content`, `usage`, `timings`, full sampling parameters, client disconnect abort)
  - Optional `--api-key` Bearer token verification on `/v1/*`
  - **UDP LAN Discovery Beacon** (probe-response on port `45678` + periodic broadcast on `45679`; disable with `--no-discovery`)

## Build & Test

### AMD HIP `gfx1200` (RX 9060 XT)

```bash
cmake -S engine/src/minicpm5 -B /tmp/mc5-hip-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMC5_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1200
cmake --build /tmp/mc5-hip-build -j
/tmp/mc5-hip-build/minicpm5_unit_test
cp /tmp/mc5-hip-build/strata-minicpm5 engines/strata-minicpm5
```

### CPU-only Reference

```bash
cmake -S engine/src/minicpm5 -B /tmp/mc5-cpu-build -DCMAKE_BUILD_TYPE=Release -DMC5_ENABLE_HIP=OFF
cmake --build /tmp/mc5-cpu-build -j
ctest --test-dir /tmp/mc5-cpu-build --output-on-failure
```

## Run

```bash
# Download official GGUFs, DSpark drafter, or harness LoRA adapters (via Rust CLI)
./cli/target/release/strata downloads list
./cli/target/release/strata downloads get minicpm5-q4
./cli/target/release/strata downloads get minicpm5-dspark
./cli/target/release/strata downloads loras --family qwen4

# Serve with DSpark block drafter, optional PEFT/GGUF LoRA, and terminal QR pairing
./cli/target/release/strata serve \
  --model models/openbmb-minicpm5/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --draft models/openbmb-minicpm5/MiniCPM5-15B-A2.5B-DSpark.gguf \
  --draft-conf 0.5 --port 8080 --vram-reserve-mib 1792 --gpu-usage-limit 85 --qr
```

## Verified Silicon Results (AMD Radeon RX 9060 XT `gfx1200`, ROCm 7.2, Ryzen 9 7950X, 64 GB DDR5)

### Numerical & Unit Parity (`minicpm5_unit_test`)
- `Q4_K` & `Q6_K` HIP `gfx1200` vs CPU matvec: **`cos > 0.99999`**
- Full-VRAM HIP vs CPU forward pass: **`cos = 1.00000000`**, top-1 `36/36`
- Hybrid VRAM/CPU expert offload (2 GPU / 2 CPU) vs CPU: **`cos = 1.00000000`**, top-1 `36/36`
- Online-softmax long-context attention (`pos = 64`) vs CPU: **`cos = 1.00000000`**
- `mmap` + `--no-mmap`, ChatML framing, and `<think>`/`[THINK]` chunk-boundary splitter: **ALL PASSED**

### Real `openbmb/MiniCPM5-15B-A2.5B-GGUF` Benchmarks (WMMA FlashAttention-2 + Batched `hipBLASLt` + Split-K + Q8_0 DSpark)

| Quant | Workload | Experts GPU / Total | Before | After | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| `Q4_K_M` (9.12 GB) | Prefill (`--prompt-tokens 512`, warm) | `4320 / 4320` | `56.9 tok/s` | **`3,468.7 tok/s`** | **61.0×** |
| `Q4_K_M` (9.12 GB) | Prefill (`--prompt-tokens 2048`) | `4320 / 4320` | `~56.9 tok/s` | **`3,361.7 tok/s`** | **59.1×** |
| `Q4_K_M` (9.12 GB) | Decode @ 2048 ctx (`Split-K`) | `4320 / 4320` | `16.8 tok/s` | **`117.2 tok/s`** | **7.0×** |
| `Q4_K_M` (9.12 GB) | Decode @ short ctx (no draft) | `4320 / 4320` | `113.1 tok/s` | **`121.5 tok/s`** | **1.07×** |
| `Q4_K_M` + **DSpark** | JSON Schema (`--draft-conf 0.5`, exact) | `4320 / 4320` | `120.5 tok/s` | **`147.9 tok/s`** (`3.42 tok/step`) | **+22.7%** |
| `Q8_0` (15.97 GB) | Hybrid Prefill (`--prompt-tokens 512`) | `4153 / 4320` | `82.2 tok/s` | **`1,134.4 tok/s`** | **13.8×** |
| `Q8_0` + **DSpark** | Hybrid JSON (`--draft-conf 0.5`, exact) | `3994 / 4320` | `81.7 tok/s` | **`111.8 tok/s`** (`4.36 tok/step`) | **+36.8%** |
