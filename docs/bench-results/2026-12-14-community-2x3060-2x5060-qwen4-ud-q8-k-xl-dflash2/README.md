# Community benchmark: 2x RTX 3060 12 GB + 2x RTX 5060 8 GB, Qwen4-35B-A3B UD-Q8_K_XL + BF16 PLE + 512K int8 KV + DFlash2 selq4

Custom long-context benchmark (not `standard-v1`) on stock `Niko1221/Strata` `v0.2.30` (`68d642db5`, engine `0.1.79`), comparing `DFlash2 selq4` (`--draft-tap block-input`), Dec-7 `MTP` (`iq4_nl`), and `--layer-split auto` vs fixed splits on a 4-GPU mixed-arch (`sm_86` + `sm_120`) dual-socket Xeon server.

## Hardware and software

- **GPUs (40 GiB total VRAM, PCIe Gen3):**
  - `CUDA0`: NVIDIA GeForce RTX 3060 12 GB (`sm_86`, display, x16, NUMA 0)
  - `CUDA1`: NVIDIA GeForce RTX 5060 8 GB (`sm_120`, x8, NUMA 0)
  - `CUDA2`: NVIDIA GeForce RTX 5060 8 GB (`sm_120`, x8, NUMA 1)
  - `CUDA3`: NVIDIA GeForce RTX 3060 12 GB (`sm_86`, x16, NUMA 1)
- **Driver:** `595.112.07` (see [nvidia-smi.txt](nvidia-smi.txt))
- **CPU / RAM:** 2x Intel Xeon E5-2680 v4 (`28 cores / 56 threads`, AVX2), `247.5 GiB` usable RAM, launched with `numactl --interleave=0,1`
- **Build:** stock `v0.2.30` (`68d642db5`), `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES="86-real;120-real" -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON`, CUDA `13.2.86`, GCC `13.4.0`
- **Model & drafter artifacts:**
  - Base weights: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q8_K_XL-00001-of-00002.gguf`, sliced byte-exact with `qwen4_split_gguf.py` (`1021` tensors, `320` splits) and packed with `iq_pack.py --compat-bf16`
  - PLE / n-gram table: `unsloth/Qwen4-35B-A3B-GGUF` `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (`40,960,917,696` B, SHA-256 `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f`), locked in RAM via `--ple-io ram`
  - DFlash2 drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` rev `e2d573467f835d61d460885e34eb2b0fdd52f187`, packed with `dflash2_pack.py --q4_0 --q4_0-selector` (`222,655,488` B, SHA-256 `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b`) with `--draft-tap block-input`
  - Dec-7 MTP drafter: `mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`, converted via `qwen4_mtp_rt.py --experts iq4_nl`
  - Vision: `mmproj-Qwen4-35B-A3B-BF16.gguf` via `strata-vision` (`terminal/tools/vision`, CUDA `86-real;120-real`)
  - Context / KV: `--max-context 524288 --kv int8` (full 512K KV resident in VRAM, no `--kv-resident`, no `--kv-grow`)
  - Draft vocab: `106,299` tokens (`0..248319`), thinking level `xhigh` (`"arch": "qwen4exp_q4_lite"`)

## Method

- Single-request live HTTP `/v1/chat/completions` against `terminal/serve/server.py` under `numactl --interleave=0,1`.
- Fixed `120,594`-token code-review prompt (23 source files), cold `T=0.0` (`seed=42`, `2,000` or `10,000` max tokens) followed by warm-prefix `T=1.0` (`top_p=0.95, top_k=20`, `seed=123`, `2,000` max tokens).
- One run per configuration; no `standard-v1` suite or multi-run medians.

## Results (120,594-token prompt, `UD-Q8_K_XL`, `BF16 PLE`, `512K int8 KV`)

| Configuration | Split | Chunk | Resident | 120.6k Prefill | Decode (`T=0.0`) | Decode (`T=1.0`, warm) | Drafts (`T=0.0`) | Cache Hit (`T=0.0` / `T=1.0`) | Free VRAM (`0/1/2/3` MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DFlash2 `selq4` (`spec 6`, `rsv 500`, `later 128`, `SM120=0`) | `10,20,30` | `4352` | `6,252` | `3,100.1 tok/s` (`38.90 s`) | `85.2 tok/s` (2k) | `79.2 tok/s` | `881/1314` (`67.0%`) | `95.6% / 96.7%` | `624/640/590/545` |
| Dec-7 MTP `iq4_nl` (`spec 4`, `rsv 500`, `later 128`, `SM120=0`) | `10,20,30` | `4352` | `5,956` | `3,167.7 tok/s` (`38.07 s`) | `77.2 tok/s` (2k) | `73.7 tok/s` | `928/1673` (`55.5%`) | `95.1% / 97.0%` | `629/662/662/727` |
| DFlash2 `selq4` (`spec 6`, `rsv 300`, `later 0`, `SM120=1`) | `10,20,30` | `5376` | `6,493` | `3,815.0 tok/s` (`31.61 s`) | `83.5 tok/s` (2k) | `76.0 tok/s` | `888/1367` (`65.0%`) | `95.7% / 96.9%` | `425/440/392/345` |
| DFlash2 `selq4` (`spec 8`, `rsv 300`, `later 0`, `SM120=1`) | `10,20,30` | `5376` | `6,493` | `3,703.7 tok/s` (`32.56 s`) | `81.8 tok/s` (2k) | `78.8 tok/s` | `868/1342` (`64.7%`) | `95.5% / 97.1%` | `421/438/390/341` |
| Dec-7 MTP `iq4_nl` (`spec 4`, `rsv 300`, `later 0`, `SM120=1`) | `auto` (`13,21,29`) | `8192` | `6,203` | `4,400.7 tok/s` (`27.40 s`) | `85.2 tok/s` (10k) | `72.5 tok/s` | `4799/8108` + `1603/2638` | `97.5% / 98.0%` | `435/462/462/527` |
| DFlash2 `selq4` (`spec 6`, `rsv 300`, `later 0`, `SM120=0`) | `auto` (`13,21,29`) | `8192` | `6,494` | `4,503.3 tok/s` (`26.78 s`) | `90.2 tok/s` (2k) | `79.5 tok/s` | `924/1429` (`64.7%`) | `97.5% / 98.6%` | `421/426/410/343` |
| DFlash2 `selq4` (`spec 8`, `rsv 300`, `later 0`, `SM120=1`) | `auto` (`13,21,29`) | `8192` | `6,494` | `4,523.5 tok/s` (`26.66 s`) | `88.5 tok/s` (2k) | `79.5 tok/s` | `927/1436` (`64.6%`) | `97.1% / 98.1%` | `417/424/408/339` |
| DFlash2 `selq4` (`spec 6`, `rsv 300`, `later 0`, `SM120=1`) | `auto` (`13,21,29`) | `8192` | `6,494` | `4,523.6 tok/s` (`26.66 s`) | `87.8 tok/s` (2k; `90.8` dec) | `83.4 tok/s` (`84.1` dec) | `874/1283` (`68.1%`) | `97.0% / 98.4%` | `421/426/410/343` |
| **DFlash2 `selq4` (`spec 6`, `rsv 300`, `later 0`, `SM120=1`)** | **`auto` (`13,21,29`)** | **`8192`** | **`6,494`** | **`4,523.4 tok/s` (`26.66 s`)** | **`91.4 tok/s` (10k)** | **`78.1 tok/s`** | **`6128/9688` (`63.3%`)** | **`97.9% / 98.3%`** | **`421/426/410/343`** |

### Key findings
- **`--layer-split auto` (`13,21,29`) beats fixed `10,20,30` decisively:** moving QSA layer 11 from the 8 GB RTX 5060 (`CUDA1`) onto the 12 GB RTX 3060 (`CUDA0`) leaves 2 QSA layers on each 8 GB RTX 5060 (`1,255 / 2,048` slots = `61.3%`), unlocking `--prefill auto: 8192` (`+708.6 tok/s` prefill). On equal `2,000`-token output length (`rsv 300`, `later 0`, `SM120=1`), decode improved `+4.3 tok/s` overall at `T=0.0` (`83.5 -> 87.8`, decode-only `85.9 -> 90.8`) and `+7.4 tok/s` overall at warm `T=1.0` (`76.0 -> 83.4`, decode-only `74.9 -> 84.1`). The separate 10k `auto` run (`91.4 tok/s` at `T=0.0`) is recorded as its own row.
- **DFlash2 `selq4` (`449 MiB` VRAM) beats Dec-7 MTP (`1,101 MiB` VRAM):** frees `652 MiB` on `CUDA3` (`+291` expert slots), giving `+122.7 tok/s` prefill, `+6.2 tok/s` decode at `T=0.0`, and `+5.6 tok/s` at `T=1.0`.
- **GPU vision verification (see [config.json](config.json)):** `strata-vision` loaded on the GPU (`1.5 s` load, `1.0 s` warmup at `1024` tokens, `951 MiB` resident VRAM) and answered a `128x128` red PNG correctly in `1.57 s` HTTP total. Because it stays resident on `CUDA0`, `--layer-split auto` shifts from `13,21,29` (`6,494` slots) to `12,20,28` (`6,119` slots), still keeping `chunk 8192` and `451 / 457 / 425 / 356 MiB` free.
- **Note on `--draft-tap`:** explicitly passed `--draft-tap block-input` for `RadixArk/Qwen4-35B-A3B-Dflash2` (motivating PR #8806's auto-detection).
- **Limits:** custom long-context benchmark (one run per arm, not `standard-v1`), no `--rope-scaling yarn` passed (GGUF metadata reports `262144`), and `--kv-grow` had no effect on this 4-GPU layer split.
