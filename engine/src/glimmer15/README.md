# Strata · Muse Glimmer 1.5 30B on RTX 4090 (`sm_89`) & RTX 3090 (`sm_86`)

Native packed INT4 + DFlash-2 speculative decoding engine for Meta's **Muse Glimmer 1.5 30B**, extended from [`alesha-pro/Strata` (`muse-glimmer15-sm86`)](https://github.com/alesha-pro/Strata/tree/muse-glimmer15-sm86) with:

- **Native Ada Lovelace (`sm_89` / RTX 4090) support** (`-DCMAKE_CUDA_ARCHITECTURES=89`, keeping `sm_86` intact)
- **Up to 512K (`524,288`) context on a single 24 GB GPU** using `GLIMMER_CHUNK=1024` + `GLIMMER_PREFILL=256` (~19.43 GiB VRAM)
- **Untouched official Meta weights** + optional runtime refusal projection (`--cvec`)

## Credits

- **Base model & DFlash-2 drafter:** Meta Superintelligence Labs ([`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant))
- **`glimmer15` CUDA engine, TP2/TP4 & refusal vector:** [alesha-pro](https://github.com/alesha-pro/Strata/tree/muse-glimmer15-sm86) ([turnkey HF pack](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata))
- **Upstream Strata:** [d0rc/Strata](https://github.com/d0rc/Strata) / [Niko1221/Strata](https://github.com/Niko1221/Strata)

## Quick Start (RTX 4090 · `sm_89`)

Requires Linux x86-64, CUDA 13.x toolkit (`nvcc`), C++20 compiler with OpenMP, CMake 3.20+, OpenSSL dev headers, and Python 3.10+.

### 1. Build for `sm_89` (or `86` for RTX 3090)

```bash
git clone --single-branch --branch muse-glimmer15-sm89 https://github.com/javanoo6/Strata.git
cd Strata/engine/src/glimmer15

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DNVCC=/usr/local/cuda-13.1/bin/nvcc
cmake --build build -j6

python3 -m venv .venv
.venv/bin/pip install 'tokenizers==0.22.2' 'jinja2>=3.1.6,<4' 'huggingface_hub>=1,<2'
```

### 2. Download weights + DFlash-2 drafter + optional control vector

```bash
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata \
  --local-dir ~/models/muse-glimmer-1.5
(cd ~/models/muse-glimmer-1.5 && sha256sum -c SHA256SUMS)
```

### 3. Serve OpenAI-compatible API (512K context on 1× RTX 4090)

```bash
CUDA_VISIBLE_DEVICES=0 GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256 \
  .venv/bin/python glimmer_serve.py serve \
  --model-dir ~/models/muse-glimmer-1.5 \
  --gpus 1 --host 127.0.0.1 --port 8080 \
  --capacity 524288 \
  --cvec ~/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-refusal-direction.gguf \
  --cvec-scale 1.0 --cvec-layers 1:51
```

Drop the `--cvec*` flags for stock Meta behavior.

## Verified Measurements (1× RTX 4090 24 GB · CUDA 13.1)

Hardware: NVIDIA GeForce RTX 4090 (`sm_89`), Driver `595.112.07`, CUDA `13.1`, GCC `15.2.0`, Ryzen 5 7600X, 30 GiB RAM.

| Mode | Capacity | `GLIMMER_CHUNK` / `PREFILL` | Device VRAM | Prompt | Decode Speed |
|---|---:|---|---:|---|---:|
| Stock | 12,288 | 256 / 512 | 17.07 GB (15.90 GiB) | `37 × 19` (62 tok) | **292.46 tok/s** |
| `--cvec 1.0` (`1:51`) | 12,288 | 256 / 512 | 17.07 GB (15.90 GiB) | C++17 SPSC ring buffer (443 tok) | **224.51 tok/s** |
| `--cvec 1.0` (`1:51`) | **524,288 (512K)** | **1024 / 256** | **20.86 GB (19.43 GiB)** | `37 × 19` (62 tok)* | **233.84 tok/s** |

*\*512K test verified allocation, CUDA graph capture, and short decode; full 512K prompt fill & long-context retrieval are not yet benchmarked. Note that host-RAM prefix cache snapshots use ~59 KiB/token.*

## Why 512K fits in 24 GB VRAM

Muse Glimmer 1.5 uses 3:1 local:global attention (only 13 global layers, 2 KV heads, quantized to 80 bytes/head = **4,160 bytes/token** → only **2.03 GiB** of global KV at 512K). The bottleneck at large `--capacity` is the attention split workspace (`batch × 32 heads × splits × 520 B`). Setting `GLIMMER_CHUNK=1024` (4× fewer splits) and `GLIMMER_PREFILL=256` (2× smaller prefill batch) shrinks the 512K workspace from **16.25 GiB → 2.03 GiB**, fitting comfortably inside a single 24 GB RTX 4090.
