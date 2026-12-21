# Muse Glimmer 30B / 1.5-30B (`strata-glimmer`)

`strata-glimmer` is the unified CUDA engine for dense 52-layer Muse Glimmer GGUF packs
(`muse-glimmer`), with optional DFlash-2 speculative decoding, native CPU/RAM vision encoding
(`--mmproj`), sliding-window KV ring allocation, continuous batching, and dual-GPU layer splitting.

## Building

Enable `-DSTRATA_BUILD_GLIMMER=ON` with CUDA enabled (the older `-DSTRATA_BUILD_MUSE_GLIMMER=ON`
option is deprecated and emits a warning without enabling `strata-glimmer`):

```sh
cmake -S engine -B engine/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build --target strata-glimmer glimmer_unit_tests
```

Currently `strata-glimmer` is CUDA-only (`STRATA_ENABLE_CUDA=ON`, `STRATA_HIP_GFX906=OFF`).
The AMD RDNA2 helper modules from earlier HIP work remain staged under
`engine/src/glimmer/hip/` (see [Staged HIP helpers](#staged-hip-helpers) below).

## Running it

```sh
strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--gpus 1|2] [--capacity N] \
               [--kv fp16|q8_0|q5_0|q4_0] [--elastic 0|1] [--kv-init N] [--batch N] \
               [--split-layer N] [--mmproj PATH] [--mmproj-ram 0|1] \
               [--image-cache-mib N] [--image-cache-dir DIR] \
               [--image-cache-disk-mib N] [--image-cache-disk-days N] \
               [--ids 200000,1,...] [--max-tokens N] [--temp T] \
               [--serve | --serve-stdio]
strata-glimmer --export-tokenizer MODEL.gguf DIR
```

| flag | default | meaning |
|---|---|---|
| `--model PATH` | required | target Muse Glimmer GGUF pack |
| `--draft PATH` | unset | optional DFlash-2 draft GGUF pack |
| `--gpus 1\|2` | `1` | number of CUDA devices (1 or 2) |
| `--capacity N` (alias `--max-context`) | `4096` | KV context capacity (engine minimum `64`) |
| `--kv TYPE` | `fp16` | `fp16` (`f16`), `q8_0` (`q8`), `q5_0` (`q5`), or `q4_0` (`q4`); `fp32` is rejected |
| `--elastic 0\|1` | `0` | virtual-memory elastic KV mapping (`on`/`true` accepted); disabled when `--batch > 1` |
| `--kv-init N` | `4096` | initial mapped KV positions when `--elastic 1` (minimum `256`) |
| `--batch N` | `1` | continuous-batching slot count (clamped `1..64`; `BGEN` uses `fp16` or `q8_0` KV) |
| `--split-layer N` | `0` (auto) | manual layer split between GPU 0 and GPU 1 when `--gpus 2` |
| `--mmproj PATH` | unset | optional native CPU/RAM vision projector GGUF (`--mmproj-ram 0\|1` is accepted with parsed default `1`, currently ineffective) |
| `--image-cache-mib N` | `512` | in-memory image projection cache budget (MiB) |
| `--image-cache-dir DIR` | unset | optional on-disk image projection cache directory |
| `--image-cache-disk-mib N` | `2048` | on-disk image projection cache budget (MiB) |
| `--image-cache-disk-days N` | `30` | on-disk image projection cache retention (days) |
| `--ids CSV` | unset | comma-separated prompt token IDs for CLI one-shot runs |
| `--max-tokens N` | `128` | maximum tokens to generate in CLI one-shot runs |
| `--temp T` | `0` | sampling temperature for CLI one-shot runs |
| `--serve` | off | stdio line protocol driven by `terminal/serve/` |
| `--serve-stdio` | off | JSON-line stdio mode (`{"ready":true,"capacity":...,"batch":...}`) |
| `--export-tokenizer GGUF DIR` | n/a | write the pack's tokenizer metadata into `DIR` |

Supported GGUF weight types in `nc_dequant_supported` include `Q8_0`, `Q2_0`, `Q4_K`, `Q6_K`,
`Q5_K`, `Q3_K`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, **`IQ3_S`**, `IQ4_XS`, `IQ1_S`,
and `IQ1_M` (plus unquantized `F32`, `F16`, and `BF16` paths).

## Environment variables

| variable | default | effect |
|---|---|---|
| `GLIMMER_LOW_VRAM` | auto (`<= 17 GiB` total VRAM) | enables low-VRAM defaults (BF16 taps; explicit `GLIMMER_LOW_VRAM=1` sets chunk `256`, while automatic chunk sizing picks `256` <= 13 GiB and `512` for 13..17 GiB) |
| `GLIMMER_TAPS_BF16` | mirrors `GLIMMER_LOW_VRAM` | stores DFlash-2 tap buffers in BF16 instead of FP32 |
| `GLIMMER_SELECTOR_HOST` | auto (`<= 17 GiB` total or `<= 4 GiB` free) | maps selector weights from pinned host memory |
| `GLIMMER_PREFILL_CHUNK` | auto (`256` <= 13 GiB, `512` <= 17 GiB, else `1024`) | prefill chunk size, clamped to `256..8192` |
| `GLIMMER_NC_DEQ_MIB` | `64` (`48` in low-VRAM mode) | tiled-N dequant scratch budget in MiB (`0` allocates full `I * H * 2 B`) |
| `GLIMMER_DFLASH_TREE` | `0` | enables DFlash-2 tree verification (single GPU, `fp16` KV, block size 16, greedy or ZE) |
| `GLIMMER_KV_TC_SPLIT` | `1` | enables Tensor Core Split-KV attention when supported |
| `GLIMMER_KV_SPLIT` | `1` | enables Split-KV attention (32 query heads, 2 KV heads, head dim 128) |
| `GLIMMER_KV_SPLITS_T1` | `64` | split count override for `1-tok` decode |
| `GLIMMER_KV_SPLITS_T16` | unset (auto) | split count override for `16-tok` verification (explicit range `1..64`; explicit `0` clamps to `1`) |
| `GLIMMER_FUSE_S2_GATE` | `1` | fuses Split-KV stage-2 reduction with sigmoid output gate |
| `GLIMMER_FUSE_FFN_GU` | `1` | fuses FFN gate and up projections |
| `GLIMMER_VRAM_REPORT` | `0` | prints per-buffer VRAM allocation breakdown on load |
| `GLIMMER_SPLIT_LAYER` | `0` (auto) | env override for dual-GPU split layer |
| `GLIMMER_SPLIT_TARGET_FREE_MIB` | `0` | target free VRAM headroom on GPU 0 when auto-splitting |
| `GLIMMER_DRAFT_DEVICE` | auto | selects `tail` or `0` for dual-GPU draft placement |
| `STRATA_PEER_DIRECT_SIGNAL` | `0` | enables mapped host-memory direct signaling for dual-GPU residual handoff |
| `STRATA_GLIMMER_READ_WINDOWS` | `1` | maximum active-slot decode steps run between incomplete prefill chunks, clamped `0..64` (pending rename to `GLIMMER_READ_WINDOWS` and settings-register alignment) |

## Sliding-window KV ring and RoPE

The pack's `attention.sliding_window_pattern` marks 39 of 52 layers as windowed (`sw_win = 2048`)
and 13 layers as full attention. Only windowed layers apply RoPE to Q and K; full-attention layers
use normalized Q and K without rotation (NoPE).

For windowed layers, `compute_swa_ring_caps(max_ctx, sw_win, max_write_t)` chooses the smallest
power-of-two physical ring capacity `>= sw_win + max_write_t`. When that value reaches or exceeds
`max_ctx`, wrapping is disabled and storage is linear. For example, at `--capacity 8192` and
`GLIMMER_PREFILL_CHUNK=256`, `2048 + 256 = 2304` rounds up to a **4096-cell** physical ring.

## Serve protocol (`--serve`)

On startup, `--serve` optionally prints `INFO` capability lines followed by `READY`:

```text
INFO batch_slots=<N> slot_cache=1       # only when --batch > 1
INFO images=1 vision_reader=cpu         # only when --mmproj is set
READY <slot_cap> stop
```

Solo `GEN` responses may emit `RESUME <cached_tokens>` before `PP`/`T` lines:

```text
RESUME <cached_tokens>
PP <done> <total> <ms> <tok/s>
T <id>
DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <accepted> <offered> <cached>
```

Continuous-batching requests use `BGEN <slot> ...`, `BADM <slot> <active>`, `BT <slot> <id>`,
`BDONE <slot> <made> <finish> <ms>`, and `BSTOP <slot>`. Send `QUIT` to exit cleanly.

## Vision (`--mmproj`)

Pass `--mmproj PATH` to load the vision projector natively inside `strata-glimmer` (no external
`llama.cpp` or `mtmd` executable is required). In `--serve` mode, `strata-glimmer` advertises
`INFO images=1 vision_reader=cpu` and accepts base64-encoded still PNG, JPEG, or WebP images via
`terminal/serve/`.

## Tests

- Unit tests: run `glimmer_unit_tests` (registered with CTest when `-DSTRATA_BUILD_TESTS=ON`).
- Greedy Split-KV and KV-mode parity across short, `1025`, `2057`, and `4105` (ring-wrap) prompts:
  ```sh
  MUSE_MODEL=/path/to/model.gguf MUSE_DRAFT=/path/to/draft.gguf MUSE_BIN=engine/build \
    ./engine/tests/muse_parity.sh
  ```
- Tool-call and cache-rewind regression:
  ```sh
  MUSE_MODEL=/path/to/model.gguf MUSE_BIN=engine/build \
    python3 engine/tests/muse_tools.py
  ```
- RDNA2 streaming client probe: `engine/tests/muse_rdna2/client.py`.
- `engine/tests/muse_hip_greedy.py` is currently an unintegrated staged HIP harness awaiting
  rebase of external PR #60 onto `strata-glimmer`.

## Cleanroom and codebook tables

`engine/src/glimmer/nc_iq_tables.hpp` is a thin wrapper reusing Strata's generated, MIT-attributed
GGUF quant header [`engine/include/strata/quant/strata-quant-common.h`](../engine/include/strata/quant/strata-quant-common.h)
(licence text: [`engine/third_party/ggml/LICENSE`](../engine/third_party/ggml/LICENSE)).

## Staged HIP helpers

The following helper modules from earlier RDNA2 (`gfx1030`) work are staged under
`engine/src/glimmer/hip/` but are **not** yet wired into a buildable HIP `strata-glimmer` target:

- `muse_q4_hip.cuh`
- `muse_cpu.cpp` and `muse_cpu_q8.hpp`
- `nc_elastic_hip.hpp`
- [`LICENSE.gufo`](../engine/src/glimmer/hip/LICENSE.gufo) (MIT notice for Gufo DFlash reference)

Reference works credited in earlier drafts include LeoStehlik/skeptikal-strata and Francesco Moca's
Gufo extension. No model weights or external worker binaries are bundled.
