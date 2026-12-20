# Muse Glimmer 30B: host-RAM FFN tiering and the sliding-window KV ring

`strata-muse` (built with `-DSTRATA_BUILD_MUSE_GLIMMER=ON`, CUDA or HIP) runs the dense 52-layer Muse
Glimmer pack (`muse-glimmer`). The whole model at IQ4_XS is 14.16 GiB, which on a 16 GiB card
leaves barely a gibibyte for K / V. Two things buy that headroom back without changing a single
number in the forward:

- **`--tier-hot N`** keeps attention, embeddings and the FFNs of the first `N` layers in VRAM;
  the FFN tensors (`ffn_gate`, `ffn_up`, `ffn_down`) of layers `N` and past live in pinned host
  memory and stream over PCIe.
- **The sliding-window KV ring**: the pack's `attention.sliding_window_pattern` marks 39 of the 52
  layers as windowed (`swa` = 2048 cells). Those layers keep only their window; the 13 full
  layers stay linear. **Only the windowed layers apply RoPE to Q and K.** Full-attention layers
  use normalized Q and K without rotation (NoPE). For this pack those are layers 3, 7, …, 51
  (zero-based). This applies both when processing the prompt and when decoding the reply.

## Running it

```sh
strata-muse --model MODEL.gguf [--max-context 8192] [--kv fp32|fp16|q8|q4] \
            [--tier-hot N] [--tier-slots N] [--chunk 512] \
            (--serve | --tokens IDS | --ids-file FILE) [--n 64]
strata-muse --export-tokenizer MODEL.gguf DIR
```

| flag | meaning |
|---|---|
| `--max-context N` | KV positions the run allocates (at least 256) |
| `--kv TYPE` | `fp32`, `fp16` (default), `q8` (int8 + a scale per 32), `q4` |
| `--tier-hot N` | FFNs of layers `N` and past stream from pinned host memory; negative keeps all resident |
| `--tier-slots N` | VRAM scratch blobs the tiered copies ring through (default 2, max 8; values below 2 are raised to 2) |
| `--chunk N` | rows of a batched prefill (1..`--max-context`); also the extra KV ring cells (see below) |
| `--serve` | the stdio line protocol serve drives |
| `--export-tokenizer GGUF DIR` | write the pack's tokenizer metadata into `DIR` as serve reads it; a `DIR` that already has `vocab.json` is left untouched |

Environment: `MUSE_IQ4_SPLIT=0` reads IQ4_XS in the GGUF row layout instead of the row-split
repack (parity check); `MUSE_DUMP=1` dumps per-layer activations; `MUSE_RAW` and `MUSE_GBENCH`
are the kernel benches.

The serve protocol (the Terminal serve integration documents the client side):

    READY <ctx> stop
    PP <done> <total> <ms> <tok/s>      the prompt, chunk by chunk
    T <id> ...                          the tokens of a request
    DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 0

`PP`'s second field is the absolute prompt length, not the fresh tokens in this chunk. `DONE`
uses the short nine-field form; the Flash-Next/Qwen engine's longer record is not implied. The
Terminal integration parses these as its Muse dialect.

## Streaming the cold FFNs

Each cold layer's three tensors are pinned once at load (`cudaHostAlloc`) and laid out back to
back in a per-layer blob; the copy lands in one of the `--tier-slots` VRAM scratch blobs. At the
head of layer `l`'s FFN the engine waits that layer's blob and issues the copy for the cold layer
`slots - 1` ahead on a second, non-blocking stream, so a layer's 213 MiB transfer runs under the
previous layer's GEMVs. The default of two slots prefetches one layer; values below two are raised
to two. Two events per slot order the copy stream against the compute stream. The bytes
copied are the quantized bytes themselves, so a tiered build is bit-identical to a resident one —
greedy output is the same at every split tested.

The cost is bandwidth, and the ceiling is the platform, not the kernel: a raw pinned host-to-device
copy of the same 213 MiB blob measures **7.4 GB/s** on the dell-u2 box (i9-11900, PCIe 4.0 x16),
i.e. ~28 ms per cold layer per token, of which the overlap can only hide the layer's compute
(~3 ms). The split curve follows from that.

## Host-tiering performance note

Tiering is a capacity feature, not the recommended fast path when all 52 layers fit. The two-blob
pipeline overlaps the next cold layer's copy with the current layer's compute, but a cold layer's
213 MiB transfer still costs about 28 ms at the measured 7.4 GB/s host-link rate. The current
performance baseline is therefore the all-resident `--tier-hot 52` Q8 configuration below, not the
early naive-FP16 tiering numbers from the first implementation.

## Windowed layers: the ring and the batched prefill

A windowed layer keeps `swa + chunk - 1` cells (at most `--max-context`), a position lives at
`p % ring`, and the attention kernel masks every row to `[pos + 1 - swa, pos]` itself. The extra
`chunk - 1` cells are what a batched prefill needs: the whole chunk is appended before the rows
attend, so the earliest row's window plus the chunk's own rows must all still be in the ring.
`--chunk 1` shrinks the ring to exactly the window. When a request rewinds to a common prefix at
position `p`, the earliest row needed is `max(0, p + 1 - swa)`. If that row was evicted, the
engine reprocesses the prompt from the start. Shortening the previous turn does not recover
older cache entries. Straight continuations can still reuse their prefix.

## Context is now VRAM bound, not shared-memory bound

The attention kernel reads a row in tiles of 4096 scores and runs an online (flash) softmax over
them, so the shared-memory footprint is one tile (16 KiB) no matter how long the row is. A row
that fits one tile takes the plain softmax in the same arithmetic order as before; longer rows
rescale the running max and denominator per tile. The online path was validated by rebuilding
with a 128-position tile (64 tiles per row at ctx 8192) and getting the same greedy output.

What limits context now is the full-attention KV: 13 layers of fp16 K / V at 1 KiB per position,
plus the 82 MiB of window cells. Verified allocations and decodes: 65536 at `--tier-hot 48`
(0.77 GiB free), 131072 at 44 (0.75 GiB), 262144 at 36 (0.71 GiB). The pack's nominal million
tokens does not fit this card: the full-layer KV alone is ~13.6 GiB even before weights.

## Q8 attention and activation reuse

The Q8 fast path uses one warp per cached position for this model's 128-wide heads. Each lane owns
four adjacent values. A Q8 scale covers 32 values (eight lanes) and is applied **before** the
cross-lane dot-product reduction. Eight warps keep independent online-softmax states, which are
merged with log-sum-exp rescaling before the sigmoid output gate. The same kernel handles batched
prefill as a grid of `(head, query-row)` blocks; the previous tiled kernel remains the fallback for
other head widths. This changes accumulation order, so it is mathematically equivalent rather than
bitwise identical. Synthetic greedy prompts can diverge after a near-tie even when the independent
tool regression and window/chunk parity matrix pass.

Normalized activations are quantized once for projections that share them. Q/K/gate reuse one
activation in this IQ4_XS pack; its Q5_K V projection keeps the original float-input path. FFN
gate/up share another. Other tensor types retain the generic fallback.

## Reproduce

```sh
strata-muse --model MODEL.gguf --max-context 8192 --tier-hot 48 --tokens 200000 --n 16
```

The load line reports what stayed resident and what was tiered; the decode line reports the
generated-token count and t/s. In serve mode the same `--tier-hot` line applies.

## Exactness

`strata-muse-ref` prefills one token at a time using the **same** model implementation. It can
check batching, but agreement between the two Strata programs does not verify the architecture.
`engine/tests/muse_parity.sh` requires strict reference parity at 1000 and 2048 tokens. At 2049
and 2100 it instead requires identical engine output with chunk 1 and chunk 256: the reference's
per-token GEMV and the engine's batched GEMM can flip a top-two near-tie there even on the same
baseline, so exact reference equality is not a valid boundary assertion. `MUSE_KV="--kv q8"`
passes a KV type to every engine call when the default FP16 KV does not fit; an engine that dies
is reported with its stderr, never as an empty result. The exact performance
binary passed both strict-reference cases, both chunk-consistency cases, the tiered case and the
Q8 case, as well as the independent tool/rewind regression below. The parity matrix covers the
window edge, one-row remainders and chunk boundaries; ring wraparound at positions at or beyond
`swa + chunk - 1` is exercised only by the benchmark depths.

The pack's weight types must be among F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS.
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

## Current Q8 measurements

Measurements use the stdio serve engine on an RTX 4080 SUPER, IQ4_XS, Q8 KV, `--tier-hot 52`,
`--chunk 256`, and a 131,072-position allocation. Each depth has a distinct cold synthetic prompt.
Decode uses 128 generated tokens from the same prompt after a one-token cache rewind; EOS is ignored
so every row has the same token count. These are engine timings, not a comparison with another runtime.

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

## Experimental Linux HIP build for gfx1030

These flags apply to `strata-muse` on Linux. The separate CUDA
`strata-glimmer` target uses its own draft and image protocols.
The HIP port builds on TheArchitectit's Muse engine in
[#10415](https://github.com/Niko1221/Strata/pull/10415).

Set up [ROCm](AMD_HIP.md) and use an empty build directory.

```sh
cmake -S engine -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_BUILD_MUSE_GLIMMER=ON -DSTRATA_MUSE_CPU_FFN=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-muse --target strata-muse strata-muse-ref -j 8
```

The CPU experiment requires an AVX2/FMA/F16C host and OpenMP. Omit
`-DSTRATA_MUSE_CPU_FFN=ON` to remove that dependency. The strata-muse target is opt-in.

* `MUSE_HOST_EMBED=1` maps the input embedding on the host. On the official 1.5 Q4_K
  pack this saves 756,467,712 device bytes and transfers only the selected rows.
* `MUSE_HIP_Q4=1` uses wave32 signed integer dot products with Q8 activations.
  This changes rounding compared with the generic floating-point projection.
  Groups of four rows share weights during speculative decoding. Larger prompts
  use a separate tiled kernel. Neither path requires WMMA.
* `MUSE_CPU_FFN=1` runs cold Q4_K FFNs on the CPU during ordinary single-token
  decode. Set `OMP_NUM_THREADS` to tune it. Batched prompt and speculative
  verification still stream the cold weights to the GPU.
* `MUSE_INTERLEAVE=1` spreads the cold layers across the model. The copy
  stream can move each FFN while resident layers run. Both prompt and
  decode use the same order. The number of hot layers stays unchanged.
* `MUSE_CPU_FFN_Q8=1` with CPU FFNs quantizes temporary activations once
  per projection group for an AVX2 integer dot product. This can change
  outputs. Leave it unset for the original floating-point CPU path.
* `MUSE_PREFIX_CACHE=1` reports reuse and compares projected image bytes
  before sharing a prefix. Resend images each turn. With Q8,
  the server can keep two host snapshots of the sliding layers for long
  prompts, before wrap and at prompt end. It skips snapshots above 128
  MiB each. A miss beyond safe rewind falls back to a fresh prefill.
* `MUSE_HIP_GRAPH=1` captures the six kernels of each resident HIP Q4
  FFN after one ordinary token. Copies, position-dependent attention,
  CPU work and batched prefill stay outside capture. Unsupported weights,
  debug timing and failed capture use ordinary launches. A replay error
  stops the engine to avoid repeating partially executed work.
* `--dflash FILE --draft-tokens 4` loads the official Meta assistant on HIP.
  Use 1 to 15 proposals and a chunk of at least 16. Reserve space for the
  assistant by reducing `--tier-hot`. Keep the same flags for a paired plain run.
  The assistant processes a whole block even when only a few proposals are used.
  The target checks them in one causal batch and commits the matching prefix.
  It rolls back rejected positions without copying KV. By default, serve mode
  rebuilds each prompt with DFlash and speculates only at zero temperature.
* Set `MUSE_DFLASH_SAMPLE=1` with `--serve --dflash FILE` to verify greedy
  proposals at any temperature. The target draws each token with the usual
  seed, filters and reply penalties. The first mismatch becomes the next
  token. Later proposals consume no draws. This preserves sampling for the
  same logits, though batched arithmetic can change logits. Prefix reuse
  requires valid target and assistant windows. With MUSE_PREFIX_CACHE=1,
  a Q8 snapshot includes both rings and the assistant write positions.
  When neither live nor saved windows suffice, prefill starts over.
  Serve mode reports proposal, acceptance and reuse counts in timings with this
  flag. Compare IDs and wall time at matched settings. Low acceptance can
  make speculation slower. The CLI remains greedy.

DFlash algorithm references include LeoStehlik/skeptikal-strata tag
`skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151` and Francesco Moca's
[Gufo extension](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf).
See [Gufo's MIT notice](../engine/src/museglimmer/LICENSE.gufo).
The HIP code uses Strata's own projections and GGUF reader. No model files
or external worker binaries are included.

For greedy regression checks run
`python3 engine/tests/muse_hip_greedy.py BIN MODEL DRAFT PROMPT_IDS --boundary`.
`MUSE_PREFILL_DUTY=70` paces long prompts between chunks. The default is
100. Monitor temperature and available VRAM throughout a run.

For a 16 GiB gfx1030 card, the [fork tests](https://github.com/aiordanescu/Strata/blob/5bf50acc8b5b287b209564daaa0383bc770ccc10/docs/bench-results/muse-rdna2-128k/README.md)
used 131072 positions, Q8 KV and 128-row chunks on Muse 1.5 Q4_K.
They used 38 hot layers with four proposals, or 46 without the assistant.
Those short tests used a different revision. Allow room for the desktop
and adjust the hot layer count for your workload.

## Optional still images on HIP

The Muse 1.5 Q4_K target can read a picture with the matching
`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`. Keep the normal HIP engine build.
Build the separate CPU reader with llama.cpp at
`cd2112da81ab533ee19315bb1dc94c128f368a44`. Its mtmd API changes between
revisions. Set LLAMA to the absolute checkout path.

```sh
cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA/build" --target mtmd
g++ -O2 -std=c++17 engine/src/museglimmer/muse_vision.cpp \
  -I"$LLAMA/tools/mtmd" -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lmtmd -lllama -o muse-vision
```

Install Pillow in the server environment. Add this section to the Muse
server config, substituting the actual paths. Remove it to turn images off.

```json
{
  "vision": {
    "exe": "/path/to/muse-vision",
    "model": "/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "mmproj": "/path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    "threads": 8, "max_tokens": 512, "gpu": false
  }
}
```

Check for `image` in the model's `architecture.input_modalities`. Use an
OpenAI chat `image_url` part with a base64 data URL. Send up to four still
PNG, JPEG or WebP images per request, each at most 8 MiB, 16 million pixels
and 8192 pixels on either side. URLs, paths, animations and video are
unsupported. Resend pictures in conversation history.

The reader loads model metadata without allocating or mapping LLM weights.
It writes mtmd projection rows in SVE1 format. The server expands each
template patch to image start, one patch per row, then image end. Each
position counts toward context. GENI validates the Muse 1.5 marker IDs and
row counts, then copies projected rows before the same input RMS as text.
By default, image requests bypass KV prefix reuse and clear the prefix on exit. The
reader can still reuse an image's projection by its pixel hash.
