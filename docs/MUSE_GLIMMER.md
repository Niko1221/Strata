# Muse Glimmer 30B / 1.5-30B (`strata-glimmer`)

`strata-glimmer` is the unified CUDA and AMD HIP (`gfx1030` RDNA2) engine for dense 52-layer
Muse Glimmer GGUF packs (`muse-glimmer`), with optional DFlash-2 speculative decoding, native
CPU/RAM vision encoding (`--mmproj`), sliding-window KV ring allocation, and (on CUDA) continuous
batching and dual-GPU layer splitting.
`strata` (built with `-DSTRATA_BUILD_MUSE_GLIMMER=ON`) runs the same pack in-process through the
muse-glimmer engine: one binary serves it via `strata serve` and the generation flags below, and
`strata --families` lists `muse-glimmer`. `strata-muse` is that entry point built standalone and
`strata-muse-ref` is its exactness checker; neither is a second engine. The same `strata` binary
can also link the glimmer subtree, reached with `--glimmer` (`-DSTRATA_BUILD_GLIMMER=ON`); the
muse-glimmer engine stays the default (see One binary, two engines). The commands below name the
binary each flag table belongs to.

The whole model at IQ4_XS is 14.16 GiB, which on a 16 GiB card leaves barely a gibibyte for K / V.
Two things buy that headroom back without changing a single number in the forward:

- **`--tier-hot N`** keeps attention, embeddings and the FFNs of the first `N` layers in VRAM;
  the FFN tensors (`ffn_gate`, `ffn_up`, `ffn_down`) of layers `N` and past live in pinned host
  memory and stream over PCIe.
- **The sliding-window KV ring**: the pack's `attention.sliding_window_pattern` marks 39 of the 52
  layers as windowed (`swa` = 2048 cells). Those layers keep only their window; the 13 full
  layers stay linear. **Only the windowed layers apply RoPE to Q and K.** Full-attention layers
  use normalized Q and K without rotation (NoPE). For this pack those are layers 3, 7, ..., 51
  (zero-based). This applies both when processing the prompt and when decoding the reply.

## Building

`-DSTRATA_BUILD_GLIMMER=ON` builds `strata-glimmer` (the glimmer subtree, `engine/src/glimmer`).
On this tree the older `-DSTRATA_BUILD_MUSE_GLIMMER=ON` is not deprecated: it builds the
muse-glimmer engine (`strata-muse`, `strata-muse-ref`, `engine/src/museglimmer`), and
`STRATA_BUILD_GLIMMER` defaults to its value so one switch lights both.

```sh
cmake -S engine -B engine/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build --target strata-glimmer glimmer_unit_tests
```

`strata-glimmer` builds for CUDA (`STRATA_ENABLE_CUDA=ON`) or HIP (`STRATA_ENABLE_HIP=ON`,
`STRATA_HIP_GFX906=OFF`); the HIP sources under `engine/src/glimmer/hip/` are selected by the build
(see [Staged HIP helpers](#staged-hip-helpers) and the RDNA2 section below).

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
  glimmer_sampling_test glimmer_prefix_test glimmer_tier_test glimmer_protocol_test
# When -DSTRATA_MUSE_CPU_FFN=ON is set, also build glimmer_cpu_ffn_test.
ctest --test-dir engine/build-hip -R '^glimmer_' --output-on-failure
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

The muse-glimmer engine takes its own set of generation flags:

```sh
strata-muse --model MODEL.gguf [--max-context 8192] [--kv fp32|fp16|q8|q4] \
            [--tier-hot N|auto] [--tier-slots N] [--chunk 512] [--dflash DRAFT.gguf] [--draft-tokens N|auto] \
            (--serve | --tokens IDS | --ids-file FILE) [--n 64]
strata-muse --export-tokenizer MODEL.gguf DIR
```

| flag | meaning |
|---|---|
| `--max-context N` | KV positions the run allocates (at least 256) |
| `--kv TYPE` | `fp32`, `fp16` (default), `q8` (int8 + a scale per 32), `q4` |
| `--tier-hot N|auto` | FFNs of layers `N` and past stream from pinned host memory; `auto` calibrates the hot-layer split together with the drafter length at startup; negative keeps all resident |
| `--dflash PATH` | optional DFlash-2 drafter GGUF |
| `--draft-tokens N|auto` | drafter proposals per round (`1..15`, default 4); `auto` sweeps `2..7` and keeps the best |
| `--tier-slots N` | VRAM scratch blobs the tiered copies ring through (default 2, max 8; values below 2 are raised to 2) |
| `--chunk N` | rows of a batched prefill (1..`--max-context`); also the extra KV ring cells (see below) |
| `--serve` | the stdio line protocol serve drives |
| `--export-tokenizer GGUF DIR` | write the pack's tokenizer metadata into `DIR` as serve reads it; a `DIR` that already has `vocab.json` is left untouched |

Environment for the muse engine: `MUSE_IQ4_SPLIT=0` reads IQ4_XS in the GGUF row layout instead of
the row-split repack (parity check); `MUSE_DUMP=1` dumps per-layer activations; `MUSE_RAW` and
`MUSE_GBENCH` are the kernel benches. The 16 GiB HIP fit flags (`MUSE_HOST_EMBED`, `MUSE_INTERLEAVE`,
`MUSE_HIP_Q4`, `MUSE_CPU_FFN`, `MUSE_HIP_GRAPH`, `MUSE_PREFILL_DUTY`) are documented in the RDNA2
section below.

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

A windowed layer in the muse engine keeps `swa + chunk - 1` cells (at most `--max-context`), a
position lives at `p % ring`, and the attention kernel masks every row to `[pos + 1 - swa, pos]`
itself. The extra `chunk - 1` cells are what a batched prefill needs: the whole chunk is appended
before the rows attend, so the earliest row's window plus the chunk's own rows must all still be in
the ring. `--chunk 1` shrinks the ring to exactly the window. When a request rewinds to a common
prefix at position `p`, the earliest row needed is `max(0, p + 1 - swa)`. If that row was evicted,
the engine reprocesses the prompt from the start. Shortening the previous turn does not recover
older cache entries. Straight continuations can still reuse their prefix.

Context on the 16 GiB card is VRAM bound, not shared-memory bound: the attention kernel reads a
row in tiles of 4096 scores and runs an online (flash) softmax over them, so the shared-memory
footprint is one tile (16 KiB) no matter how long the row is. A row that fits one tile takes the
plain softmax in the same arithmetic order as before; longer rows rescale the running max and
denominator per tile. The online path was validated by rebuilding with a 128-position tile (64
tiles per row at ctx 8192) and getting the same greedy output. What limits context now is the
full-attention KV: 13 layers of fp16 K / V at 1 KiB per position, plus the 82 MiB of window cells.
Verified allocations and decodes: 65536 at `--tier-hot 48` (0.77 GiB free), 131072 at 44 (0.75
GiB), 262144 at 36 (0.71 GiB). The pack's nominal million tokens does not fit this card: the
full-layer KV alone is ~13.6 GiB even before weights.

## Streaming the cold FFNs

Each cold layer's three tensors are pinned once at load (`cudaHostAlloc`) and laid out back to
back in a per-layer blob; the copy lands in one of the `--tier-slots` VRAM scratch blobs. At the
head of layer `l`'s FFN the engine waits that layer's blob and issues the copy for the cold layer
`slots - 1` ahead on a second, non-blocking stream, so a layer's 213 MiB transfer runs under the
previous layer's GEMVs. The default of two slots prefetches one layer; values below two are raised
to two. Two events per slot order the copy stream against the compute stream. The bytes
copied are the quantized bytes themselves, so a tiered build is bit-identical to a resident one -
greedy output is the same at every split tested.

The cost is bandwidth, and the ceiling is the platform, not the kernel: a raw pinned host-to-device
copy of the same 213 MiB blob measures **7.4 GB/s** on the dell-u2 box (i9-11900, PCIe 4.0 x16),
i.e. ~28 ms per cold layer per token, of which the overlap can only hide the layer's compute
(~3 ms). The split curve follows from that.

Tiering is a capacity feature, not the recommended fast path when all 52 layers fit. The two-blob
pipeline overlaps the next cold layer's copy with the current layer's compute, but a cold layer's
213 MiB transfer still costs about 28 ms at the measured 7.4 GB/s host-link rate. The current
performance baseline is therefore the all-resident `--tier-hot 52` Q8 configuration below, not the
early naive-FP16 tiering numbers from the first implementation.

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

`PP`'s second field is the absolute prompt length, not the fresh tokens in this chunk. `DONE`'s
trailing three fields are the speculative and cache numbers: `<accepted>` and `<proposed>` (called
`offered` in the glimmer engine's output) count DFlash verification (both 0 without a drafter) and
`<reuse>` (`cached` in the glimmer engine) counts the prompt tokens taken from the cached previous
turn, measured independently of DFlash. The full record then pads reserved slots and ends with
`<fresh>` — the prompt tokens computed this turn, so `<cached> + <fresh>` equals the prompt
length — and a trailing 0. The finish word is `nonfinite` on the muse-glimmer engine
when a logits row was not finite: generation stops there and the cached history is dropped, so no
later turn can trust it. The Terminal integration parses these as its Muse dialect.

Continuous-batching requests use `BGEN <slot> ...`, `BADM <slot> <active>`, `BT <slot> <id>`,
`BDONE <slot> <made> <finish> <ms>`, and `BSTOP <slot>`. Send `QUIT` to exit cleanly.

## Vision (`--mmproj`)

Pass `--mmproj PATH` to load the vision projector natively inside `strata-glimmer` (no external
`llama.cpp` or `mtmd` executable is required). In `--serve` mode, `strata-glimmer` advertises
`INFO images=1 vision_reader=cpu` and accepts base64-encoded still PNG, JPEG, or WebP images via
`terminal/serve/`.

The Muse Glimmer 1.5 pack is text-only; images arrive through a separate `mmproj` GGUF, same as the
Qwen3.8 vision setup. The encoder in the tree is the community implementation from @cobra91:
`engine/src/glimmer/glimmer_vision.cpp` reads F32, BF16, Q8_0 and Q4_1 mmproj tensors, decodes the
picture with stb, and produces `[n_tokens, proj_dim]` rows.

`strata-muse` takes `--mmproj PATH --image PATH`; serve takes an `image_url` part, saves the picture,
and sends `img=<path>` on its GEN line. One picture per request. The rows enter `forward_batch` as a
float residual in place of token ids, so the projected tokens run the ordinary layer walk, taps
included. On the unfiltered pack the CLI reports `image tokens=1024 grid=32x32`, and the same prompt
generates different tokens with and without the image. Encoded rows are cached by image content hash,
so a repeated picture does not pay the encode twice.

### Boundary tokens

The model expects its boundary tokens around a picture's rows: 200080 before them and 200081 after
(`MUSE_IMAGE_START` / `MUSE_IMAGE_END` override). Without the pair, an OCR prompt whose answer is in
the picture reads "I can't see images" even though the projected rows are in place; with the pair the
same prompts answer correctly (4217 and 8036 are read back). Both the CLI `--image` path and serve's
`img=` path feed them. Reported by @dlaszlo on #10562.

### The projector on the card

A CUDA build runs the projector's matrix products on the card. Each weight matrix uploads once as
BF16, half its f32 footprint; activations convert per call and the bias is added after the product.
Everything else in the encoder stays on the host.

The first version handed the product to cuBLAS and cuBLASLt. Inside the serving process both returned
`CUBLAS_STATUS_NOT_SUPPORTED`, while standalone probes of the same calls passed on the same box. The
projector now uses its own tiled BF16 GEMM in `glimmer_vision.cpp`: 32x32 output tiles with the K
slices staged in shared memory.

Parity against the CPU reference is recorded and passed: the GPU projector's rows are token-identical to the CPU reference (`MUSE_VISION_CPU=0` vs `=1`, same image, same prompt, identical greedy stream), and the end-to-end encode dropped from ~18 min (all-host reference) to ~6 min. Capacity
is the other constraint: the reference mmproj is 3.6 GiB and its attention/FFN matrices upload, while
the IQ4_XS target at 131k leaves 0.2 GiB free (see above). Tiering target layers or a smaller target
pack is what makes room for it; the smaller pack is the only one that keeps decode speed (see the
GGUF section). The CPU path is unchanged and stays the reference.

### Where the port stands

Working: `--mmproj --image` on the CLI, `image_url` to `img=` on serve, the boundary pair, projected
rows in the forward, the content-hash cache, and the tiled GPU projector in CUDA builds.

Not done: the image is ingested at the head of the sequence, not at an in-prompt marker, so placement
is not yet a quality gate; multi-image requests; the drafter span now runs over
pictures and text alike (combined image + DFlash-2 validated end-to-end), but long-text draft
acceptance with images is still being characterized; the EXIF fast-orientation and CPU-reader ports from @yidinghan's
#10054 and @MarrasFederico's #9818; an HTTP vision confirmation on the deployed :8090 service.

## Exactness

`strata-muse-ref` prefills one token at a time using the **same** model implementation. It can
check batching, but agreement between the two Strata programs does not verify the architecture.
`engine/tests/muse_parity.sh` requires strict reference parity at 1000 and 2048 tokens. At 2049
and 2100 it instead requires identical engine output with chunk 1 and chunk 256: the reference's
per-token GEMV and the engine's batched GEMM can flip a top-two near-tie there even on the same
baseline, so exact reference equality is not a valid boundary assertion. `MUSE_KV="--kv q8"`
passes a KV type to every engine call when the default FP16 KV does not fit; an engine that dies
is reported with its stderr, never as an empty result. The exact performance binary passed both
strict-reference cases, both chunk-consistency cases, the tiered case and the Q8 case, as well as
the independent tool/rewind regression below. The parity matrix covers the window edge, one-row
remainders and chunk boundaries; ring wraparound at positions at or beyond `swa + chunk - 1` is
exercised only by the benchmark depths.

The pack's weight types must be among F32, F16, BF16, Q8_0, Q4_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
IQ2_XS, IQ4_XS and Q4_M.
Any other GGUF type (a mixed UD pack carries IQ3_S `ffn_down` tensors, for example) is refused at
load with the tensor's name and type instead of stopping the engine on its first reply.

Use the independent tool regression on the Muse-Glimmer-1.5-30B-Uncensored IQ4_XS pack, with
serve's Python environment and an idle GPU:

```sh
MUSE_MODEL=/path/to/model.gguf MUSE_BIN=build-muse-cuda python3 engine/tests/muse_tools.py
```

The test renders a one-tool prompt, checks the expected `list_directory(path="/tmp")` call
without running it, then exercises cache rewind on both sides of the eviction boundary.
On the original 679-token prompt llama.cpp `af0cdb0a1` (greedy, no penalties) emitted 72 tokens
through EOT. The q8 engine and fp32 reference matched all 72 after restricting RoPE to windowed
layers; rotating all layers diverged after 10 tokens and missed the call.

Muse's template emits `bos_token` itself, so serve supplies `<|begin_of_text|>` in the Jinja
environment. For plain functions, it uses plain names in the template's two example calls (639
tokens in the test). The original qualified examples elicited `Bash.Bash` and `Read.Read` even
in unconstrained llama.cpp. The flat examples elicited `Bash` and `Read` for the same inputs.
Namespace tools and dotted names retain the original examples. Neither the model files nor
caller content are rewritten, and the parser still checks calls against the declared names.

The Muse family also needs the function name on each tool result. During message conversion,
serve matches the result ID to the preceding assistant's call **before** dropping the private
IDs. Otherwise Muse rejects the next request with `tool message has no name and no matching
tool_call_id`. Missing or ambiguous IDs are never guessed.

## Speculative decoding and plain decode must share the projection kernels

The verifier forwards its anchor and draft rows through the batched GEMM path, while plain decode used the
one-row GEMV path. The two accumulate a projection differently in the last bits; across 52 layers that is
enough to flip a greedy near-tie, so `--dflash` changed the token stream even when they agreed for the first
few rows (a 2,050-token reproduction diverged at token 45). Plain decode now feeds its token through the same
one-row `forward_batch`, so both paths decide every token identically: the reproduction matches, a 639-token
tool prompt matches at draft lengths 2-7, and the natural prompt runs 53.5 s -> 30.1 s isolated at 64 tokens.
The cost is none beyond the kernels decode already ran.

## Drafter fit at long context

DFlash-2 runs on the CLI when the drafter fits; where it does not is recorded here with numbers.

At 131,072 positions on the 16 GiB card the resident target, q8 KV and workspace leave ~0.2 GiB
free. The official Q8 drafter is 2.9 GB and the Q4 drafter 1.56 GB, so neither fits; the loader now
reports the free figure it saw. Tiering target FFN layers to make room costs more than DFlash returns:
six layers tiered drops decode from 28.5 to 5.6 t/s, and the Q4 drafter still did not fit after that.

A Q2_K/Q3_K drafter (1.01 GB, quantized from the official BF16 pack with the reference converter fork -
not the runtime) does fit at
a 3k context. The engine loads it - Q2_K/Q3_K block readers verified bit-exact against
`strata::quant::dequant_row` on 512-value rows, and quantized selector codebooks are dequantized to
BF16 at load - but acceptance is 3/106 proposals and decode falls to 4.2 t/s against 28.9 plain at the
same context. The proposal quality does not survive the quantization.

The drafter work these measurements stand on is the community work merged in this branch: @cobra91's
DFlash-2 engine and kernels (`engine/src/glimmer`, the reference this engine was checked against) and
the selector lattice and verify structure carried there. The Q2/Q3 block formats follow the GGUF
layouts the shared quant library reads.

The vision/drafter VRAM triangle is recorded with numbers in `docs/SINGLE_ENGINE_FEATURES.md`:
with an IQ2_XS target + mmproj + `--dflash`, a Q8_0 drafter (2.78 GiB) OOMs the GPU projector
mid-request while Q4_K_M keeps 5.2 GiB free (`muse_impl.cuh`), and combined image + drafter
requests go from 0% to 30% acceptance (118/396) with a Q4_K_M drafter on a 10k budget.

## GGUF is the only input format

The engine reads the pack as GGUF and nothing else: metadata and tensors through `strata::GgufModel`,
weights used in their stored layout. No model code is generated per pack, and no format is converted
at load beyond the optional IQ4_XS row repack (a layout copy of the same bytes for the decode dots).

Weight types the runtime can execute today: F32, F16, BF16, Q8_0, Q4_0, Q2_K, Q3_K, Q4_K, Q5_K,
Q6_K, IQ2_XS, IQ4_XS, and Q4_M. Q2_K/Q3_K were added for small drafters and their block readers are
checked bit-for-bit against `strata::quant::dequant_row`. The Q4_0 half-block reader covers the
GGUF row layout directly. Q4_M (GGUF type id 44) is Muse Glimmer packed INT4 from #10497
(@javanoo6): the shared reader in `q4m_block.cuh` is host-tested bit-exact in
`engine/src/museglimmer/tests/q4m_deq_test.cpp`.

What that means for smaller packs: the engine can run any of those types, but there is no weight
quantizer in the tree yet. Producing a smaller target pack is a strata-native tool still to build:
`tools/gguf_writer.py` writes GGUF and `quantize_q4_0_ref` in `libstrata` encodes Q4_0, so a
dequant-to-f32 + Q4_0 requantizer is the first step (Q4_0 is in the runtime's type table now and
runs). Only the reference converter fork has Muse-aware K-quant encoding, and it is not part of
the runtime.

Why this matters on the reference card: the IQ4_XS target at 131k leaves 0.2 GiB free; a Q4_0 pack
(~4.5 bpw) frees several GiB, which is the only lever that both fits the GPU projector and keeps
decode speed (tiering target layers costs 28.5 -> 5.6 t/s, measured).

## Current Q8 measurements

Measurements use the stdio serve engine on an RTX 4080 SUPER, IQ4_XS, Q8 KV, `--tier-hot 52`,
`--chunk 256`, and a 131,072-position allocation. Each depth has a distinct cold synthetic prompt.
Decode uses 128 generated tokens from the same prompt after a one-token cache rewind; EOS is ignored
so every row has the same token count. These are engine timings, not a comparison with another runtime.

**The pre-optimization engine is not usable for this model.** A live serving run on the unoptimized binary spent 21 minutes prefilling a 49k-token prompt and had not produced its first token when it was cancelled; measured decode is 8.2 t/s at 32k and 5.1 t/s at 65k. The Q8 work below is required to make long-context Muse Glimmer usable, not optional tuning.

On the optimized engine a live serving run completed the same 49k-token prompt's prefill in 407 s (120.6 t/s) and decoded its 354-token reply at 12.0 t/s, matching the table below.

| prompt tokens | baseline cold prompt t/s | baseline decode t/s | decode-only candidate t/s | decode delta |
|---:|---:|---:|---:|---:|
| 16 | 85.65 | 28.98 | 29.35 | +1.3% |
| 1,024 | 128.11 | 23.01 | 26.21 | +13.9% |
| 4,096 | 81.15 | 17.70 | 22.76 | +28.6% |
| 8,192 | 69.26 | 15.19 | 21.01 | +38.3% |
| 16,384 | 57.19 | 11.83 | 18.21 | +53.9% |
| 32,768 | 43.67 | 8.23 | 14.39 | +74.8% |
| 65,536 | 30.00 | 5.10 | 10.15 | +99.0% |

The baseline column through 32,768 comes from the first complete baseline pass; the 65,536 baseline
comes from the resumed pass. The repeated baseline differed by at most about 0.3%, so the cold-prefix
deltas are reported against the matched first-pass baseline. The 4,096-token cached-prefix control
processed only its new 128-token suffix in 2.10 s. The decode-only candidate (an intermediate build
that called the warp kernel only from the decode path) has prompt processing within 0.1% of baseline
from 1,024 through 65,536 tokens. At 16 tokens it measures 85.06 t/s: +2.0% against the resumed
baseline of 83.42 and -0.7% against the first-pass 85.65. Its shallow synthetic output matches 45 of
128 baseline tokens after a near-tie. The combined candidate's 65,536 output matches 4 of 128 tokens
against the baseline; the decode-only candidate reproduced the baseline exactly at that depth. These
token counts are not bitwise-quality metrics. The independent tool regression and complete
exact-binary GPU matrix pass.

The combined prefill/activation-reuse candidate's matrix:

| case | baseline prompt t/s | combined prompt t/s | prompt delta | baseline decode t/s | combined decode t/s |
|---|---:|---:|---:|---:|---:|
| 1,024 cold | 128.11 | 163.99 | +28.0% | 23.01 | 26.40 |
| 4,096 cold | 81.15 | 154.80 | +90.8% | 17.70 | 22.90 |
| 8,192 cold | 69.26 | 149.99 | +116.6% | 15.19 | 21.14 |
| 16,384 cold | 57.19 | 142.89 | +149.9% | 11.83 | 18.32 |
| 32,768 cold | 43.67 | 130.78 | +199.5% | 8.23 | 14.49 |
| 65,536 cold | 30.00 | 111.90 | +273.0% | 5.10 | 10.20 |
| 4,224 cold cache control | 80.51 | 154.04 | +91.3% | 17.76 | 23.09 |
| 4,096 cached suffix | 61.09 | 132.49 | +116.9% | 17.76 | 23.09 |

The combined candidate's prefill accumulation order diverges earlier on synthetic prompts: 14/128 at
1,024 and 13/128 at 4,096 against decode-only, while all 128 match at 8,192, 16,384 and 32,768. Its
65,536-token output matches 4/128 against the baseline. The repeat's 4,096-token count is 20/128
against the repeat baseline, a different reference. The independent tool regression and exact-binary
parity matrix remain the quality gates. Both full matrices are complete. The repeated combined
candidate measured 164.02 / 154.83 / 150.02 / 142.91 / 130.81 / 111.85 prompt t/s at 1k / 4k / 8k /
16k / 32k / 65k and 26.41 / 22.89 / 21.14 / 18.35 / 14.48 / 10.20 decode t/s, within 0.2% of the
first pass. The 65k repeat processed its prompt in 585.9 s, compared with 2,187.4 s for the repeated
baseline.

Q8 attention and activation reuse: the Q8 fast path uses one warp per cached position for this
model's 128-wide heads. Each lane owns four adjacent values. A Q8 scale covers 32 values (eight
lanes) and is applied **before** the cross-lane dot-product reduction. Eight warps keep independent
online-softmax states, which are merged with log-sum-exp rescaling before the sigmoid output gate.
The same kernel handles batched prefill as a grid of `(head, query-row)` blocks; the previous tiled
kernel remains the fallback for other head widths. This changes accumulation order, so it is
mathematically equivalent rather than bitwise identical. Synthetic greedy prompts can diverge after
a near-tie even when the independent tool regression and window/chunk parity matrix pass.

Normalized activations are quantized once for projections that share them. Q/K/gate reuse one
activation in this IQ4_XS pack; its Q5_K V projection keeps the original float-input path. FFN
gate/up share another. Other tensor types retain the generic fallback.

Reproduce:

```sh
strata-muse --model MODEL.gguf --max-context 8192 --tier-hot 48 --tokens 200000 --n 16
```

The load line reports what stayed resident and what was tiered; the decode line reports the
generated-token count and t/s. In serve mode the same `--tier-hot` line applies.

## One binary, two engines

`strata` links the glimmer subtree as the static library `strata_glimmer`; `strata-glimmer` is a thin
main over the same objects, and `strata --glimmer` dispatches to the subtree's CLI. The default stays
the muse-glimmer engine, and no second copy of the implementation exists. The subtree merge carries
two reviewed fixes: an SWA ring clamp and the BF16 selector conversion (the Q4_0 selector codebooks
dequantize to BF16 at load), both answering @dlaszlo's SWA wraparound and Q4_0 selector-codebook
reproductions on #10460, reported before our fix commits. Both engines in that binary
carry the CUDA projector. On the IQ2_XS pack `strata --glimmer` and the default dispatch produced the
same eight greedy tokens. Flags (`STRATA_PREFILL_DENSE_I8_TC`, KV split, `--mmproj`) still select paths inside
the muse engine; retiring the duplicate waits on the remaining kernel ports.

## Tests

- Unit tests: run `glimmer_unit_tests` (registered with CTest when `-DSTRATA_BUILD_TESTS=ON`);
  `muse_unit_tests` beside it covers the muse engine's block readers, and the CPU host tests
  (`muse_prefix_test`, `muse_sampling_test`, `muse_tier_test`, `glimmer_prefix_test`) pin the
  prefix, sampling and tier headers.
- Greedy Split-KV and KV-mode parity across short, `1025`, `2057`, and `4105` (ring-wrap) prompts,
  plus the strict reference parity cases (see Exactness), selected with `MUSE_CASES`:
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
- HIP host C++ tests (registered with CTest when `STRATA_ENABLE_HIP=ON` and `STRATA_BUILD_TESTS=ON`):
  `engine/tests/muse_sampling.cpp`, `engine/tests/muse_prefix.cpp`, `engine/tests/muse_tier.cpp`,
  `engine/tests/muse_protocol.cpp`, and (with `STRATA_MUSE_CPU_FFN=ON`) `engine/tests/muse_cpu_ffn.cpp`.
- HIP serve greedy/speculative harness: `engine/tests/muse_hip_greedy.py` (tests draft lengths
  `1`, `4`, and `15` with `ignore_eos=1` and bounded deadlines; it sets `MUSE_HOST_EMBED=1` and
  `MUSE_HIP_Q4=1`).
- `gfx1030` fixed greedy reference regression: `engine/tests/muse_rdna2/greedy.py` and
  `engine/tests/muse_rdna2/greedy.json` (historical records in
  `docs/bench-results/glimmer-hip-gfx1030-128k/`).

## Cleanroom and codebook tables

`engine/src/glimmer/nc_iq_tables.hpp` is a thin wrapper reusing Strata's generated, MIT-attributed
GGUF quant header [`engine/include/strata/quant/strata-quant-common.h`](../engine/include/strata/quant/strata-quant-common.h)
(licence text: [`engine/third_party/ggml/LICENSE`](../engine/third_party/ggml/LICENSE)).

## HIP RDNA2 backend

The single-GPU AMD HIP backend (unified from the earlier RDNA2 (`gfx1030`) helper work) lives
under `engine/src/glimmer/hip/` and is selected by the build when `STRATA_ENABLE_HIP=ON`
(`hip/glimmer_hip.cu` is the HIP engine source; `muse_cpu.cpp` builds only with
`-DSTRATA_MUSE_CPU_FFN=ON`):

- `glimmer_hip.cu`, `muse_impl.cuh`, `muse_dflash.cuh`, `muse_graph.cuh`
- `muse_sampling.hpp`, `muse_prefix.hpp`, `muse_tier.hpp`
- `muse_q4_hip.cuh`, `muse_cpu.cpp`, `muse_cpu_q8.hpp`, `nc_elastic_hip.hpp`
- [`LICENSE.gufo`](../engine/src/glimmer/hip/LICENSE.gufo) (MIT notice for Gufo DFlash reference)

HIP shares `glimmer_config.hpp`, `glimmer_protocol.hpp` (`emit_done16`), `glimmer_main.cpp`,
`glimmer_vision.cpp`, and `nc_iq_tables.hpp` (MIT-attributed IQ4_NL table from
`strata-quant-common.h`). Current HIP limitations: single GPU only (`--gpus 1`), `--batch 1`,
fixed KV (`fp16`, `q8_0`, or `q4_0`; no `q5_0` or `--elastic 1`), and post-block RMS norm /
image-embedding ingest aligned with CUDA.

## Linux HIP build for 16 GiB RDNA2 cards

Ported from cobra91/Strata-DualGPU #55 by @aiordanescu ("[Engine] Run strata-muse on 16 GiB
RDNA2 cards with HIP"), adapted to this tree's HIP layer: the CUDA-shaped sources build under
hipcc through the `include/strata/hip_compat` shim, so no source forks and `CMAKE_HIP_ARCHITECTURES`
selects the chip (gfx1100/gfx1201 are the validated wave32 targets of `cmake/hip_backend.cmake`;
gfx1030 builds with a warning and is community-tested only). Set up ROCm per `docs/AMD_HIP.md`
and use an empty build directory.

```sh
cmake -S engine -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_BUILD_MUSE_GLIMMER=ON
cmake --build build-muse --target strata-muse strata-muse-ref -j 8
```

All of the 16 GiB fit measures are opt-in environment flags with the historical defaults when
unset. Machine-specific numbers (hot-layer counts, chunk sizes, contexts) stay flags and
per-run arguments, never constants.

* `MUSE_HOST_EMBED=1` maps the input embedding in host memory and fetches only the selected
  rows over PCIe. On the official 1.5 Q4_K pack this saves 756,467,712 device bytes.
  `output.weight` stays on the GPU. (On Windows CUDA the process also needs the runtime's
  mapped-host device flag; HIP's shim keeps its coherent-mapping behavior.)
* `MUSE_INTERLEAVE=1` spreads the cold layers chosen by `--tier-hot` across the model instead
  of keeping them as a contiguous tail, so the copy stream can move each FFN while resident
  layers run. Both prompt and decode use the same order; the number of hot layers is unchanged.
  Slot reuse follows the cold ordinal (`engine/src/museglimmer/muse_tier.hpp`), never the
  physical layer index.
* `MUSE_HIP_Q4=1` (HIP only) runs Q4_K projections through the wave32 signed integer dots of
  `engine/src/glimmer/hip/muse_q4_hip.cuh`, with Q8 activations shared across the projections
  that already quantize. This changes rounding compared with the generic floating-point
  projection and is NOT quality-gated. Groups of four rows share weights during speculative
  verification; larger prompts use a separate tiled kernel. Neither path requires WMMA.
* `MUSE_CPU_FFN=1` (build with `-DSTRATA_MUSE_CPU_FFN=ON`) runs the cold Q4_K FFNs on the CPU
  during ordinary single-token decode; only the activation and the result cross PCIe. Requires
  AVX2/FMA/F16C and OpenMP. Set `OMP_NUM_THREADS` to tune it. Batched prompt and speculative
  verification still stream the cold weights to the GPU. `MUSE_CPU_FFN_Q8=1` quantizes the
  temporary activations for an AVX2 integer dot and can change outputs; unset keeps the
  floating-point CPU path. The experiment is off unless the flag is set.
* `MUSE_HIP_GRAPH=1` (HIP only) captures the six kernels of each resident Q4_K FFN after one
  ordinary token. Copies, position-dependent attention, CPU work and batched prefill stay
  outside capture; unsupported weights, debug timing (`MUSE_BTIME`, `MUSE_DUMP`) and failed
  capture fall back to ordinary launches, and a replay error stops the engine rather than
  repeating partially executed work. Off by default.
* `MUSE_PREFILL_DUTY=N` (1..100) paces long prompts between chunks for thermally constrained
  machines: each chunk sleeps (100-N)/N of its own wall time, included in the reported prefill
  rates. Default 100 (no pacing). No clock or fan control is touched.

The 16 GiB gfx1030 profile of the author's [fork tests](https://github.com/aiordanescu/Strata/blob/5bf50acc8b5b287b209564daaa0383bc770ccc10/docs/bench-results/muse-rdna2-128k/README.md)
used 131072 positions, Q8 KV and 128-row chunks on Muse 1.5 Q4_K, 38 hot layers with four
draft proposals or 46 without the assistant. Those short tests ran a different revision:
allow VRAM for the desktop and adjust `--tier-hot` and `--draft-tokens` per workload.

For greedy regression checks run
`python3 engine/tests/muse_hip_greedy.py BIN MODEL DRAFT PROMPT_IDS --boundary`, which compares
plain and DFlash runs token for token including a partial final block (it sets `MUSE_HOST_EMBED=1`
and `MUSE_HIP_Q4=1`). `engine/tests/muse_rdna2/client.py` holds the bounded local serve probes
(code, prose, multi-turn, tools, still-image recall) used on an idle test server. Monitor
temperature and available VRAM throughout a run.

Credits: the HIP/RDNA2 enablement, host embedding, layer interleave, wave32 Q4_K kernels, CPU
FFN experiment and FFN graph capture come from @aiordanescu's #55 (itself built on
TheArchitectit's Muse stack and the HIP work in aiordanescu/Strata). The DFlash-2 algorithm
references include LeoStehlik/skeptikal-strata and Francesco Moca's MIT-licensed
[Gufo extension](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf);
see the notice in `engine/src/glimmer/hip/LICENSE.gufo`. The AVX2 Q4_K x Q8_K dot used by the
CPU FFN path is the tree's cleanroom rewrite in `engine/src/glimmer/hip/muse_cpu_q8.hpp`.
Not ported from #55: its separate GENI still-image reader (`muse_vision.cpp`) and server
selection by executable - this engine feeds pictures through `--mmproj` / `img=` with the
boundary tokens and span rules of the Vision section above, and a second image protocol would
fork that path. Reference works credited in earlier drafts include LeoStehlik/skeptikal-strata
and Francesco Moca's Gufo extension. No model files, model weights or external worker binaries
are included or bundled. Re-compilation and real-GPU validation on `gfx1030` (including
Golden-36 KLD/top-1) remain pending after this hardening pass.
