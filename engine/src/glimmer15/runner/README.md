# Glimmer runner

Build the standalone CMake project one level above this directory. Keep
`tp_probe` beside `glimmer_runner` for peer access detection. CUDA ordinals
refer to the devices visible to the process.

## Plan mode

Run `build/glimmer_runner MODEL_ROOT PLAN.txt`. Each non-comment line is
`topology mode precision wire max_tokens token_file`. Whitespace separates
the fields. The token file contains integer IDs as a flat JSON array or
whitespace-separated text. Example plans for each device count follow.

```text
1 graph a8 fp32 1024 input.json
2 graph mix bf16 1024 input.json
4 graph mix bf16 1024 input.json
```

For multi-GPU plans set `GLIMMER_DRAFT_TP=2`. The equivalent single-case
invocation is `build/glimmer_runner MODEL_ROOT 1 graph a8 fp32 1024 input.json`.
Use `serial` instead of `graph` for single-token target decoding. Plan mode
keeps its original minimum of two output tokens. In both modes the graph
captures one round per device and may be recaptured as the context grows.

## Resident mode

```sh
build/glimmer_runner MODEL_ROOT --serve-stdio --gpus 1 --capacity 12288
```

The runner first verifies and packs the weights, then emits a JSON ready
record. Send a single object per line on stdin. For example, the following
is a transport check with a beginning-of-text token. Use the Python
frontend for chat formatting.

```json
{"ids":[200000],"max_tokens":16}
```

Every response is a JSON line. A successful line includes the generated
`ids`, input length `n`, `setup_s`, `pp_s`, decode `seconds`, `rounds`,
`ms` per round, `tok_s`, and total `wall_s`. Decode timing excludes the
first token. Statistics exclude the initial weight load. Invalid input
returns an error object. An inference failure exits the process. Diagnostics
go to stderr. Send a line containing `QUIT` between requests or close stdin to release all ranks.

Use 1 to 16384 output tokens. Input length plus the output budget plus
16 speculative slots must fit the configured capacity. Use `--capacity`
or `--max-context` (32 to 524288, default 12288; set `GLIMMER_CHUNK=1024`
and `GLIMMER_PREFILL=256` above 65536 on 24 GB GPUs). Above 32768 the runner uses
the tiled global attention fallback and checks free VRAM on each device
before allocating the split workspace. If startup fails, choose a smaller
capacity. A single RTX 3090 ran a 36864-token input at capacity 65536.
This checks allocation and execution, not long-context answer quality.

On one rank with the default 512-row prefill and 256-token chunks, global KV
uses 4160 bytes per capacity slot (13 layers, two heads, K and V, 80 bytes
each). The attention workspace uses 8519680 bytes per split (512 rows, 32
heads, 520 bytes per partial), with `ceil(max(capacity, 2432) / 256)` splits.
At capacities up to 32768 the decoded K/V buffers also use 1024 bytes per slot.
The prompt ID buffer adds four bytes per slot. These figures exclude the
weights, fixed rings, other scratch, graphs and the optional image encoder.

Supply the full history for each request. The runner compares token IDs
with the previous prompt and restores the longest common prefix. At least
one input token always runs to recover next-token logits. Global target KV
stays in device memory. Local target and draft KV use different rings.
The runner copies completed prompt windows to host RAM before they wrap,
then restores the last 2048 rows ending at the match. It excludes speculative
and generated rows. Host storage grows in 2048-token pages up to the largest
prompt seen (about 59 KiB per token on one rank, 39.5 KiB per token per rank
with split attention). Use `"reuse":false` for a cold pass. The resulting
prompt still becomes the next cache entry. `cached_tokens` reports the actual
match used. `setup_s` includes restoration, `pp_s` includes new snapshots.

The following JSON fields are optional.

- `temperature` defaults to 0 (greedy DFlash-2). Positive values through
  2 switch to serial target decoding. The host samples from the complete
  soft-capped vocabulary across ranks. Filters are `top_k` (0 to vocabulary
  size), `min_p` (0 to 1), `top_p` (greater than 0 through 1), in that order.
  `seed` sets a per-request integer RNG seed.
- `stream:true` sends a `{"delta":[...]}` line after the first token and
  each decode round, followed by the normal final record with all IDs.
  With `feedback:true` the runner waits for a line containing `next` or
  `stop` after **every** delta. The HTTP frontend uses this only for stop
  strings. A client must drain the final record before the next request.
- For local parity tests, setting `GLIMMER_STDIO_LOGITS` to a writable file
  appends 202048 FP32 first-token scores per greedy request. Use a fresh
  file and disable this diagnostic for normal serving.

The [Python frontend](../glimmer_serve.py) renders tool definitions and
assistant/tool history with the installed chat template. The template
supports `low`, `medium`, `high` and `xhigh`. Recipient priming implements
`enable_thinking`. Self messages become `reasoning_content`, commentary and
user messages become `content`, and ATEM invocations become `tool_calls`.
The frontend accepts auto, none, required and named tool choices. It
serializes requests and can stream SSE deltas while the model runs. See
the [HTTP examples](../../../../README.md#local-openai-compatible-api).

## Image prefill

For HTTP use [image content arrays](../../../../README.md#images). The frontend
uses the native template, expands each patch marker between the image start and
end tokens, and runs the packed 50-layer vision tower, adapter, projection and
perception RMS norm on demand. The CPU path computes in FP32 with BF16-rounded
weights. The GPU path uses BF16. Both send normalized BF16 rows to the runner.

For a direct stdio client include `image_rows` from 1 to 8192. The prompt
must contain exactly that many patch IDs (200092). Wait for the runner's
`{"image_bytes":N}` line, then write exactly N bytes with no delimiter:
6656 little-endian BF16 values per row, in prompt order. Do not send binary
data on a validation error. Each rank scatters those rows before target
prefill. The prefix match compares the row bytes as well as token IDs.
The frontend also keeps one image batch in host memory; `prefix_cache: false`
disables KV reuse, not reuse of these independent image features.

## Optional projection

Both modes accept `--cvec FILE.gguf`, `--cvec-scale 1.0` and
`--cvec-layers 1:51`. Their environment equivalents are `GLIMMER_CVEC`,
`GLIMMER_CVEC_SCALE` and `GLIMMER_CVEC_LAYERS`. Explicit flags take
precedence. Settings stay fixed for the life of the process.

Use a little-endian GGUF v3 controlvector with 32-byte alignment and
51 contiguous F32 vectors of length 6656 named `direction.1` through
`direction.51`. The loader requires the architecture and layer count,
checks the optional model hint (`muse-glimmer`) and accepts string or
uint32 metadata. NCV1 files are unsupported.

The block index is zero-based. The inclusive range starts at index 1
(the second block). The host normalizes each direction once. For each
selected block the GPU computes `h -= scale * dot(h, v) * v` in FP32,
rounds to the BF16 residual format and recomputes the next normalized
input and quantization before the draft taps or final head. Each rank
uses the replicated residual after the existing sum. No extra transfer
is needed. With no vector or zero scale, no projection kernel is captured.
