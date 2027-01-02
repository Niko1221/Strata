# Run Hy4.1-Flash GGUF across CUDA, HIP, Metal, and SYCL

[简体中文](README.zh-CN.md) · [Apple Silicon (Metal)](README_MAC-Metal.md)

## Models (`AngelSlim/Hy4.1-flash-GGUF`)

Keep both GGUF shards in the same directory (Shard 2 is identical across all Hy4.1 quants and automatically deduplicated on disk to save 59 GiB per extra quant; legacy Hy4.0 Shard 2 files are rejected by full SHA-256 verification). Pass the directory or the first shard as `MODEL`.

| Model | GGUF files | Routed bank | Recommended hardware |
|---|---|---:|---|
| `IQ2_CH` | `Hy4.1-flash-IQ2_CH-00001-of-00002.gguf`, `Hy4.1-flash-IQ2_CH-00002-of-00002.gguf` | `41.44 GiB` | 12–24 GB VRAM + 64 GB RAM, Arc Pro B70, 64 GB unified rigs |
| `IQ2_AH` | `Hy4.1-flash-IQ2_AH-00001-of-00002.gguf`, `Hy4.1-flash-IQ2_AH-00002-of-00002.gguf` | `49.73 GiB` | 64–96 GB Macs, 24–32 GB VRAM + 80–128 GB RAM |
| `Q4_K_M` | `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf`, `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | `83.35 GiB` | 128 GB+ RAM / unified memory, 32–96 GB VRAM |

Companion assets (optional, auto-attached when present):
- **DFly2.1 Drafter:** `Hy4.1-flash-DFly2.1-Q8_0.gguf` (`907,787,200` B), `dfly-Q8_0.gguf`, or `dfly-BF16.gguf` (default ON with adaptive backoff, up to 7 lossless draft tokens/step)
- **SigLIP2 Vision:** `mmproj-Hy4.1-flash-bf16.gguf` (`971,849,088` B, CPU default with 0 VRAM on `< 22 GB` discrete GPUs, GPU on `>= 24 GB` / UMA, override with `--vision-mode cpu|gpu`)

### Local / Own-File Single-File Trunks (`GSQ-RCO` + `ngram.gguf`)

Strata also recognizes local single-file `hy_v4_flash` GGUF trunks (`2.25.gguf`, `2.75.gguf`, `3.0.gguf`, `3.5.gguf`, or any custom `hy_v4_flash` GGUF) paired with a separate Engram GGUF (`ngram.gguf` in `BF16`, `IQ4_NL`, `Q8_0`, `F16`, or verified Hy4.1 `F8_E4M3`). Put the trunk and `ngram.gguf` in the same folder (or pass `--engram /path/to/ngram.gguf`); Strata automatically validates the Engram table (rejecting legacy Hy4.0 Shard 2 files) and passes `--engram <path>` cleanly across **CUDA (`strata-hy4`), HIP (`strata-hy4`), SYCL (`strata-hy4-sycl`), and Metal (`strata-hy4`)**.

## Hardware and memory

Supported across **NVIDIA CUDA, AMD HIP, Apple Silicon Metal, and Intel Arc SYCL** (Windows, Linux, macOS).

With **30×512 SWA ring KV compaction**, 128K context requires only **`1.70 GiB` FP16** (or **`< 1.0 GiB` Q8_0**) instead of `5.91 GiB`, lifting Apple Silicon Metal's context limit to `128K–256K+`.

Use `--plan` on the target card to inspect the GPU expert pool and SWA KV budget. The 59.01 GiB FP8 E4M3 Engram table in Shard 2 streams asynchronously from NVMe/SSD on demand. Existing local Hy4.0 `.strata` packs remain discoverable and runnable read-only.

## Build

Run these commands from the checkout root. The RTX 4090D uses `CMAKE_CUDA_ARCHITECTURES=89`. For another GPU, use its compute capability or `native`.

```bash
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -G Ninja
cmake --build build --target strata --parallel 16

python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt -r terminal/requirements-monitor.txt
```

- The CUDA build uses the GGML sources shipped under `engine/third_party`. Keep `libstrata_kq.so` beside `strata` for K-quant prefill. Offline Python installation requires local wheels.
- `requirements-monitor.txt` installs Textual for the terminal screens. A headless HTTP service can use `requirements.txt` alone and launch with `--no-tui`.
- The CUDA build includes the GGUF vision projector reader. Pillow is in `requirements.txt`. Keep `libstrata_kq.so` beside `build/strata` for quantized prefill.

## Launch and query

The launcher selects the engine from the main model file. A hy4-flash GGUF uses `strata`. A native SQ `.strata` model uses `strata-hy4`. The steps below use GGUF.

With the build above, the launcher finds `build/strata` automatically. Set `MODEL` once in your shell to the model directory or first GGUF shard.

```bash
export MODEL=/path/to/Hy4-flash-Q4_K_M_MTP_Q8_0
./tools/hy4_flash/launch-hy4-flash.sh --plan
./tools/hy4_flash/launch-hy4-flash.sh
```

The first launch prepares `pack/` in the model directory. Set `PACK` to a writable directory if necessary. The launcher plans the expert pool, MTP depth, prefill chunk and CPU expert settings using the model and available hardware. The plan is an estimate; actual memory usage depends on the request.

When the service is ready, query its OpenAI-compatible endpoint from another terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-flash","messages":[{"role":"user","content":"What is two plus two?"}],"temperature":0,"reasoning_effort":"none","max_tokens":20}'
```

Add `--no-tui` for headless operation. Stop the default service with `.venv/bin/python terminal/strata.py launch --stop --preset hy4-flash`. If you set `PRESET` or `PORT`, use that preset when stopping or that port when calling the API.

### Speculative decoding

The launcher selects built-in MTP automatically when the model and available VRAM support it. To enable DFly, download the published [hy4-flash DFly Q8_0 drafter](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/hy4-flash_dfly_Q8_0.gguf) to a separate directory. Keep `MODEL` set to the main model, as in the launch example above.

```bash
./tools/hy4_flash/launch-hy4-flash.sh --dfly-model /path/to/drafts/hy4-flash_dfly_Q8_0.gguf
```

With a 16 GiB VRAM budget and a 33,024-token context limit, the Q8_0 DFly drafter needed about 1 GiB of the planned budget. The GPU pool for trunk experts was 4.90 GiB with DFly and 4.22 GiB when MTP was enabled with its draft experts in host RAM. With the full model, we measured each workload once using 4,096 input tokens and 512 generated tokens. DFly increased decode speed from 36.8 to 38.7 tok/s for prose and from 37.5 to 47.6 tok/s for code relative to the default with drafting off.

Passing `--dfly-model` selects DFly. The default is three draft tokens per verification window. Add `--draft-tokens 4` to try four or `--plan` to preview the settings.

## Launch options

| Option | Default | Meaning |
|---|---|---|
| `MODEL` | Required | Main model directory or first GGUF shard. |
| `STRATA_BIN` | Auto-detected | Optional path to the GGUF engine if you built it elsewhere or want to select a specific build. |
| `PACK` | `<model directory>/pack` | Prepared pack directory, created on first launch. |
| `GPU` / `PORT` / `PRESET` | `0` / `8080` / `hy4-flash` | GPU index, HTTP port and saved preset. |
| `CTX` | `196608` | Maximum context in tokens. |
| `EXPERT_VRAM` | Automatic | GPU trunk expert budget in GiB. See `--plan` for the selected context and drafter. |
| `MTP=on/off` or `--mtp on/off` | Automatic | Enable or disable built-in MTP. |
| `DRAFTING` or `--drafting` | `auto` | `auto`, `mtp`, `dfly` or `off`. |
| `DFLY_MODEL` or `--dfly-model PATH` | Unset | External Q8_0 / BF16 DFly GGUF (auto-discovered when `Hy4.1-flash-DFly2.1-Q8_0.gguf`, `dfly-Q8_0.gguf`, or `dfly-BF16.gguf` sits beside the model). |
| `--engram PATH` | Auto-discovered | Separate Hy4.1 Engram GGUF (e.g. `ngram.gguf` in BF16 or IQ4_NL) paired with a single-file trunk; passed to CUDA, HIP, SYCL, and Metal engines. |
| `DRAFT_TOKENS=N` or `--draft-tokens N` | MTP automatic, DFly `3` | MTP accepts 1–7, DFly 1–5. When MTP is enabled, the full model typically drafts three and Prune25 drafts one. |
| `KV` | `int8` | Latent KV precision, `int8` (Q8_0) or `fp16`. |
| `CPU_MISS_MAX` | `16` | Maximum cache misses computed on the CPU per layer. Zero disables CPU expert execution. |
| `--resident-experts` | Off | Split expert storage between VRAM and RAM. |
| `--vision on/off` | `off` | Accept `image_url` in chat requests. The main model decodes image requests. Text-only requests can use the selected drafter. |
| `STRATA_HY4_FLASH_VISION_SHARD` | Auto-detected with vision on | Select the mmproj GGUF if it is outside the model directory or there are multiple candidates. With a single `mmproj*.gguf` beside the main model, use `--vision on` alone. |
| `--set KEY=VAL` | Unset | Override a generated environment setting or advanced engine argument. |

### Engine settings

Use `--set KEY=VAL` to override the launcher's settings.

| Setting | Default | Meaning |
|---|---|---|
| `STRATA_HY4_FLASH_CPU_WORKERS` | `0` (auto) | CPU expert worker threads (`0` selects physical core count automatically). |
| `STRATA_HY4_FLASH_CPU_TIER` | best available | CPU expert row kernels: `scalar`, `avx2` or (default on CPUs with AVX-512 VNNI) the VNNI tier. All tiers give the same bits; this only caps the speed tier, for tests and diagnosis. |
| `STRATA_HY4_FLASH_PREFILL_CHUNK` | Hardware-dependent | Tokens per prefill chunk, for example `512`, `1024`, `2048`, `4096` or `auto`. |
| `STRATA_HY4_FLASH_PREFILL_BORROW` | Selected by the launcher | `1` allows prefill to borrow VRAM from the trunk expert pool. Use `0` to disable it. Split residency (`--resident-experts`) skips borrowing. |
| `STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR` | `1` | Process long prompts layer by layer. Can be disabled under a tight VRAM budget. |
| `STRATA_HY4_FLASH_PREFILL_GROUP_ROWS` | `1024` | Prefill row capacity per expert. For an `exceeds row capacity` error, try `2048`. |
| `STRATA_HY4_FLASH_MTP_HOST_EXPERTS` | Automatic | Place the MTP experts in host RAM under tight VRAM budgets, saving about 3.6 GiB on the full model. |
| `STRATA_HY4_FLASH_ENGRAM_IO` | `mmap` | Read Engram rows through the page cache or request `direct` for direct I/O. |

For supported single-GPU configurations with a full host copy, the launcher considers available VRAM, chunk size and the expert pool budget. With borrowing enabled, it can allocate the allowance for larger prefill chunks to the decode expert pool. When prefill needs workspace, the engine temporarily reduces the number of GPU expert slots. On return to decode it restores pool capacity and refills slots. KV cache, dense weights and the drafter retain their own budgets.

Append `--plan --output json` to your launch command and inspect `plan.hy4_flash_prefill.borrow` and `chunk`. Add `--set STRATA_HY4_FLASH_PREFILL_BORROW=0` to compare the budget with borrowing disabled. In the engine log, `HY4_FLASH_PREFILL_LOAN phase=prefill` and `phase=decode` record the actual loan and return. The `scratch` field is in bytes.
