# Muse Glimmer 30B / 1.5-30B (`strata-glimmer`)

`strata-glimmer` is the unified CUDA and AMD HIP (`gfx1030` RDNA2) engine for dense 52-layer
Muse Glimmer GGUF packs (`muse-glimmer`), with optional DFlash-2 speculative decoding, native
CPU/RAM vision encoding (`--mmproj`), sliding-window KV ring allocation, and (on CUDA) continuous
batching and dual-GPU layer splitting.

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

For AMD HIP (RDNA2 `gfx1030`, single GPU, fixed KV `fp16`/`q8_0`/`q4_0`, `--batch 1`):

```sh
cmake -S engine -B engine/build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build-hip --target strata-glimmer \
  glimmer_plan_test muse_sampling_test muse_prefix_test muse_tier_test muse_protocol_test
# When -DSTRATA_MUSE_CPU_FFN=ON is set, also build glimmer_cpu_ffn_test.
ctest --test-dir engine/build-hip -R '^(glimmer_plan_test|muse_.*_test|glimmer_cpu_ffn_test)$' --output-on-failure
```

Add `-DSTRATA_MUSE_CPU_FFN=ON` on Linux x86-64 (requires AVX2/FMA/F16C, OpenMP, and no
`STRATA_ISA_FLOOR`) to build the optional CPU cold-FFN decode library and `glimmer_cpu_ffn_test`.
The hardened HIP integration has not yet been re-compiled or executed on `gfx1030` hardware
since the rebase onto `38714eb6f`. `STRATA_HIP_GFX906=ON` is excluded.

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
| `--split-layer N` | `0` (auto) | manual layer split between GPU 0 and GPU 1 when `--gpus 2` (CUDA only) |
| `--tier-hot N` | `-1` (all resident) | HIP only: number of resident FFN layers before streaming cold layers from pinned RAM |
| `--tier-slots N` | `4` | HIP only: prefetch scratch slots for cold FFN layers (`2..8`) |
| `--chunk N` | `128` | HIP only: prefill batch chunk size (`16..65535`) |
| `--draft-tokens N` | `4` | HIP only: DFlash-2 draft tokens proposed per round (`1..15`) |
| `--mmproj PATH` | unset | optional native CPU/RAM vision projector GGUF (`--mmproj-ram 0\|1` is accepted with parsed default `1`, currently ineffective) |
| `--image-cache-mib N` | `512` | CUDA only: in-memory image projection cache budget (MiB); ignored on HIP |
| `--image-cache-dir DIR` | unset | CUDA only: optional on-disk image projection cache directory; ignored on HIP |
| `--image-cache-disk-mib N` | `2048` | CUDA only: on-disk image projection cache budget (MiB); ignored on HIP |
| `--image-cache-disk-days N` | `30` | CUDA only: on-disk image projection cache retention (days); ignored on HIP |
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

On CUDA, for windowed layers, `compute_swa_ring_caps(max_ctx, sw_win, max_write_t)` chooses the smallest
power-of-two physical ring capacity `>= sw_win + max_write_t`. When that value reaches or exceeds
`max_ctx`, wrapping is disabled and storage is linear. For example, at `--capacity 8192` and
`GLIMMER_PREFILL_CHUNK=256`, `2048 + 256 = 2304` rounds up to a **4096-cell** physical ring.
On HIP, windowed layers allocate `min(ctx, swa + chunk - 1)` cells directly (no power-of-two rounding).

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
DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <accepted> <offered> <cached> 0 0 0 0 0.0 <fresh> 0
```

Continuous-batching requests use `BGEN <slot> ...`, `BADM <slot> <active>`, `BT <slot> <id>`,
`BDONE <slot> <made> <finish> <ms>`, and `BSTOP <slot>`. Send `QUIT` to exit cleanly.

## Vision (`--mmproj`)

Pass `--mmproj PATH` to load the vision projector natively inside `strata-glimmer` (no external
`llama.cpp` or `mtmd` executable is required). In `--serve` mode, `strata-glimmer` advertises
`INFO images=1 vision_reader=cpu` and accepts base64-encoded still PNG or JPEG images via
`terminal/serve/` (`glimmer_vision.cpp` builds `stb_image` with `STBI_ONLY_PNG` and
`STBI_ONLY_JPEG`; WebP is not decoded).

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
- Host C++ tests (registered with CTest when `-DSTRATA_BUILD_TESTS=ON`):
  `glimmer_plan_test` (`engine/tests/glimmer_plan_test.cpp`),
  `muse_sampling_test` (`engine/tests/muse_sampling.cpp`),
  `muse_prefix_test` (`engine/tests/muse_prefix.cpp`),
  `muse_tier_test` (`engine/tests/muse_tier.cpp`),
  `muse_protocol_test` (`engine/tests/muse_protocol.cpp`), and (on Linux x86-64 with
  `STRATA_MUSE_CPU_FFN=ON`) `glimmer_cpu_ffn_test` (`engine/tests/muse_cpu_ffn.cpp`).
- HIP serve greedy/speculative harness: `engine/tests/muse_hip_greedy.py` (tests draft lengths
  `1`, `4`, and `15` with `ignore_eos=1` and bounded deadlines).
- `gfx1030` fixed greedy reference regression: `engine/tests/muse_rdna2/greedy.py` and
  `engine/tests/muse_rdna2/greedy.json` (historical records in
  `docs/bench-results/glimmer-hip-gfx1030-128k/`).

## Cleanroom and codebook tables

`engine/src/glimmer/nc_iq_tables.hpp` is a thin wrapper reusing Strata's generated, MIT-attributed
GGUF quant header [`engine/include/strata/quant/strata-quant-common.h`](../engine/include/strata/quant/strata-quant-common.h)
(licence text: [`engine/third_party/ggml/LICENSE`](../engine/third_party/ggml/LICENSE)).

## HIP RDNA2 backend

The single-GPU AMD HIP backend lives under `engine/src/glimmer/hip/`:

- `glimmer_hip.cu`, `muse_impl.cuh`, `muse_dflash.cuh`, `muse_graph.cuh`
- `muse_sampling.hpp`, `muse_prefix.hpp`, `muse_tier.hpp`
- `muse_q4_hip.cuh`, `muse_cpu.cpp`, `muse_cpu_q8.hpp`
- [`LICENSE.gufo`](../engine/src/glimmer/hip/LICENSE.gufo) (MIT notice for Gufo DFlash reference)

HIP shares `glimmer_config.hpp`, `glimmer_protocol.hpp` (`emit_done16`), `glimmer_main.cpp`,
`glimmer_vision.cpp`, and `nc_iq_tables.hpp` (MIT-attributed IQ4_NL table from
`strata-quant-common.h`). The HIP RDNA2/3/4 path requires wave32 (`warpSize == 32`) and fails
cleanly at startup on wave64 GPUs. Current HIP limitations: single GPU only (`--gpus 1`),
`--batch 1`, fixed KV (`fp16`, `q8_0`, or `q4_0`; no `q5_0` or `--elastic 1`), and post-block
RMS norm / image-embedding ingest aligned with CUDA. Re-compilation and real-GPU validation on
`gfx1030` (including Golden-36 KLD/top-1) remain pending after this hardening pass.

Reference works credited in earlier drafts include LeoStehlik/skeptikal-strata and Francesco Moca's
Gufo extension. No model weights or external worker binaries are bundled.
