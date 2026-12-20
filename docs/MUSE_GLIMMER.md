# Muse Glimmer 30B: host-RAM FFN tiering and the sliding-window KV ring

`strata` (built with `-DSTRATA_BUILD_MUSE_GLIMMER=ON`, CUDA) runs the dense 52-layer Muse
Glimmer pack (`muse-glimmer`) in-process: one binary serves it through `strata serve`, the
generation flags below, and `strata --families` lists `muse-glimmer`. `strata-muse` is the same
entry point built standalone, and `strata-muse-ref` is the exactness checker; neither is a second
engine. The commands below work with `strata` or `strata-muse`. The whole model at IQ4_XS is 14.16 GiB, which on a 16 GiB card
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

## Measured split (ctx 8192, greedy, 16 tokens, RTX 4080 SUPER)

| `--tier-hot` | decode t/s | VRAM free after load | tiered / token |
|---|---|---|---|
| 52 (all resident) | 6.65 | 1.08 GiB | 0 |
| 48 | 4.94 | 1.48 GiB | 808 MiB |
| 44 | 3.26 | 2.27 GiB | 1.6 GiB |
| 40 | 2.44 | 3.07 GiB | 2.4 GiB |

Every row produced the same 16 tokens. The first serialized implementation (copy, then multiply,
no overlap) measured 3.77 / 2.63 / 2.02 t/s at 48 / 44 / 40; moving to the two-blob pipeline was
worth ~30%.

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
is reported with its stderr, never as an empty result.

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

## Speed status

These numbers are the exactness reference's naive path: one CUDA block per output row, no batched
rows, no graph capture. They are not a claim about the engine's final speed and should not be
compared against llama.cpp figures on this model yet.
