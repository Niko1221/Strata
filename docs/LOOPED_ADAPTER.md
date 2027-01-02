# Looped Qwen3.8-Flash-Next Adapter (`--loop-adapter`)

Opt-in support for running **Looped `Qwen3.8-Flash-Next` (125B-A6B MoE + 51.2B PLE N-gram, `qwen4_exp`)** adapters directly inside Strata's RAM-offloaded CUDA engine.

When `--loop-adapter` is omitted, Strata runs the stock 48-layer forward path.

## CLI Options

- `--loop-adapter FILE`: path to the Looped adapter `.safetensors` checkpoint (reads optional sibling `.json` metadata for `core_start`, `core_end`, `coda_lora_layers`, `lora_alpha`, `t_max`, `mode`).
- `--loop-passes N`: number of recurrent passes `T` over the core layers `[core_start, core_end)` (default `2` when `--loop-adapter` is set; supports `2..8`).
- `--loop-cd-omega F`: optional ratio-preserving LoopCD-Hidden weight applied after the final recurrent pass (default `0.0`).
- `--loop-cd-thinking`: opt-in `<think>...</think>` gating for LoopCD-Hidden (`default_thinking=false, include_end_token=false` semantics). When omitted, `--loop-cd-omega` applies unconditionally to every token (legacy behavior). When enabled, LoopCD-Hidden is applied starting on `<think>` through the token before `</think>`, and leaves `</think>` and all non-thinking tokens bit-identical to `omega = 0.0`.
- `--loop-cd-think-ids START END`: token IDs for `<think>` and `</think>` used by `--loop-cd-thinking` (default `248068 248069` for `Qwen3.8-Flash-Next`; `serve/server.py` also auto-resolves them from the loaded tokenizer when not explicitly set).

## Per-Request Serving Controls (`--serve` / `serve/server.py`)

When serving mixed traffic with `--loop-adapter FILE --loop-passes N` (`N >= 2`), clients can control looped depth and LoopCD-Hidden per request on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (as top-level JSON fields, or via `extra_body` in OpenAI/Anthropic SDKs):

- `"loop_passes"`: `1` (exact stock 48-layer single-pass bypass: zero extra core passes, zero workspace/mixer/LoRA/LoopCD hooks) or `N` (the engine's loaded `--loop-passes`). Invalid values return HTTP `400`.
  - Why `{1, N}`: pass gates and LoRAs pre-fold `rem_idx = N - 1 - p` at adapter load time so weights are never duplicated in VRAM; `1` bypasses the adapter completely and `N` runs the loaded recurrent depth.
  - **Lazy `T=1` CUDA graph bank:** the engine captures the `T=1` bypass decode/commit CUDA graphs lazily on the first `loop_passes=1` request (`0 MiB` extra startup VRAM when unused; `+66 MiB` measured on RTX 3090 across all 6 verify window widths when first used). Works on single-GPU, non-cyclic multi-GPU, and cyclic multi-GPU `--layer-split`.
- `"loop_cd_omega"`: finite float overriding `--loop-cd-omega` for that request (`0.0` disables LoopCD-Hidden; ignored when `loop_passes=1`).
- `"loop_cd_thinking"`: boolean overriding `--loop-cd-thinking` for that request. Because `Verifier` reads a per-token device omega vector staged from pinned host memory before each graph launch, switching `loop_cd_omega`, `loop_cd_thinking`, or entering/exiting `<think>` spans requires **zero extra CUDA graph captures**.
- **Automatic direct-mode bypass (`--loop-direct-t1` / `"loop_direct_t1": true`):** optional server flag/config key on `serve/server.py`. When enabled on a server started with `--loop-passes N >= 2`, requests with thinking disabled (`chat_template_kwargs: {"enable_thinking": false}`, `reasoning_effort: "none"`, Responses `reasoning: {"effort": "none"}`, or Anthropic `thinking: {"type": "disabled"}`) automatically run at stock `loop_passes=1` unless the request explicitly sends `"loop_passes"`.
- **Conversation cache / KV isolation:** RAM conversation snapshots, retained KV reuse, SSD spill entries, and `SAVE`/`LOAD` session files are tagged with a `loop_key` encoding `(active_passes, cd_omega, cd_thinking, think_ids)`. A prefix evaluated at `T=1` is never reused for a `T=2` request (or across incompatible LoopCD settings), and vice versa.

Example (`/v1/chat/completions`):

```bash
# Fast stock T=1 direct answer on a server running --loop-adapter ... --loop-passes 2
curl http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-flash-next",
  "messages": [{"role": "user", "content": "What is 2+2?"}],
  "chat_template_kwargs": {"enable_thinking": false},
  "loop_passes": 1
}'

# Looped T=2 reasoning with <think>-only LoopCD-Hidden
curl http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-flash-next",
  "messages": [{"role": "user", "content": "Prove sqrt(2) is irrational."}],
  "loop_passes": 2,
  "loop_cd_omega": 0.5,
  "loop_cd_thinking": true
}'
```

The underlying engine stdin protocol exposes the same optional `GEN` keys (`loop_passes=N`, `loop_cd_omega=F`, `loop_cd_thinking=0|1`) and reports `loop_passes=N loop_cd_omega=F loop_cd_thinking=0|1` on the startup `INFO` line when `--loop-adapter` is loaded.

## Architecture & Memory

- **Zero weight duplication:** extra core passes (`p = 1 .. T-1` over layers `16..31`) reuse the exact same quantized dense weights, VRAM expert cache, and RAM-offloaded MoE experts as pass `0`.
- **Per-pass isolated state:** `SessionState` allocates distinct GDN recurrent/conv states (`+(T-1) * 12`) and QSA KV/indexer states (`+(T-1) * 4`) for extra core passes so recurrent refinement never aliases pass `0` memory.
- **Bit-exact FP32 recurrence & LoRA math:**
  - `HCWorkspaceEntry`: 4-stream grouped RMSNorm (`eps = 1e-6`), per-stream RMS-matched anchor interpolation, and pre-folded `(p_idx, rem_idx)` low-rank entry gate.
  - `HCCrossPassMixer`: per-step 4-stream grouped RMSNorm + low-rank cross-pass delta with pre-folded `gamma` and `delta_kappa`.
  - Pre-folded per-pass LoRAs on all core projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`) plus coda LoRAs on layers `32..39`.
  - Adapter VRAM footprint: `~268 MiB` FP32 for `T = 2`.
- **Both paths covered:** chunked prompt prefill (`Prefill`, cuBLAS-accelerated LoRA/Mixer/WorkspaceEntry GEMMs) and CUDA-graph decode (`Verifier`).
- **Cyclic multi-GPU splits:** with `--layer-split`, a cut may land anywhere, including inside the recurrent core `(core_start, core_end)`. The core's extra passes then hop between GPUs: each decode window and each prompt chunk visits the stages in turn, and only the stages that own core layers are visited again on each extra pass. The rows (plus the `m_prev` checkpoint the next pass needs) cross over pinned host memory. Every pass keeps its own isolated GDN/QSA state, so a GPU never reads another pass's memory. `--layer-split auto` knows the core layers cost `T` times a plain layer and places the cut to balance that, e.g. `K=25` on two equal RTX 3090s with `T=2`.
- **Full Strata stack compatibility:** works seamlessly with Strata's 8-channel resident RAM expert arena, `--ple-io ram|direct`, `--expert-cache auto`, `--kv int8`, `DFlash2` speculative drafting (`--draft dflash2 --spec 4`), and multi-GPU `--layer-split` (manual cuts and `auto`, with cuts inside or outside the core; measured on 2 GPUs).

## GDN value-head order

The adapters are trained on the Hugging Face checkpoint, where a GDN layer's 48 value heads are grouped by key head
(value head `v` reads key head `v / 3`). llama.cpp's converter (`_reorder_v_heads` in `conversion/qwen.py`) stores
them tiled in the GGUF: slot `t = r * 16 + k` holds HF head `k * 3 + r`, and Strata's GDN kernels pair value head `t`
with key head `t % 16` ([GDN_CONTRACT.md](GDN_CONTRACT.md)). The loader therefore permutes the GDN LoRAs the same way
when it uploads them: the rows of `qkv`'s V block, of `z`, `a` and `b`, and the input columns of `out`. The QSA, router
and shared-expert LoRAs are already in GGUF order. The load line reports `vheads=tiled`; `STRATA_LOOP_VHEAD_ORDER=asis`
keeps the checkpoint's order, for A/B checks only.

Before this, the LoRAs were uploaded unpermuted, so in every looped GDN layer 46 of the 48 value heads got another
head's adapter weights. `tools/loop_vhead_check.py --cache DIR` (numpy; fetches about 200 MB by HTTP range) shows
this on layer 16 for both published adapters: one GDN layer over 12 random tokens, against the HF math with the LoRA
as trained, has a relative error of 3e-15 with the permutation and 3.3e-2 without it. The LoRA's whole effect on that
layer's output is 3.2e-2.

## Example (Single GPU + RAM Expert Arena + DFlash2)

```bash
STRATA_HC_Q8=1 STRATA_ROUTE_TAIL_SKIP=0 STRATA_NO_LARGEPAGES=1 \
./strata \
  --pack /path/to/packs/ud-iq4_xs \
  --native /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
  --ple-gguf /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf \
  --expert-profile terminal/data/expert-profile.bin \
  --expert-cache auto \
  --prefill auto \
  --max-context 32768 \
  --kv int8 \
  --mtp /path/to/mtp/rt \
  --draft dflash2 \
  --draft-model /path/to/qwen3.8-flash-next-dflash2.q4_0-selq4.pack \
  --mtp-draft-vocab /path/to/draft_vocab.bin \
  --spec 4 \
  --draft-conf 0.5 \
  --gpu 0 \
  --loop-adapter /path/to/ckpt_final.safetensors \
  --loop-passes 2 \
  --tokens-file prompt_tokens.txt \
  --max-new 512
```

## Multi-GPU (cyclic layer split)

For multi-GPU OpenAI-compatible serving (`--serve` / `serve.server`), list the GPUs and let the split balance the recurrent core:

```bash
  --gpu 0,2 --layer-split auto
```

Any free GPUs can be listed (`--gpu 0,1`, `--gpu 0,2`, ...). With `--loop-adapter` active, `auto` weighs the core layers `[core_start, core_end)` by `T` and cuts where the per-decode-window time balances. On two equal cards that is near the middle of the core: `K=25` on two RTX 3090s with `T=2`. A manual `--layer-split K` is accepted too, including values inside the core. The itinerary is built for 3 and 4 GPUs as well, but only 2 GPUs have been measured. When free VRAM is short, `auto` first shares the layers by free memory and skips this search.

With `--loop-adapter`, `--batch` stops at start and `--pipeline-windows` is turned off, wherever the cut is. A cut inside the core also cannot be used with `--split-device 0` (stops at start with a message) or `STRATA_SPLIT_OVERLAP` (turned off).

Measured on 2× RTX 3090 (GPU 0 and 2), IQ4_XS + RAM expert arena + DFlash2, `--loop-passes 2`, a 17.3K-token prompt, 512 new tokens:

| Setup | Prompt (tok/s) | Decode (tok/s) |
|---|---|---|
| One GPU | 2125-2155 | 79-80 |
| `--layer-split 32` (core on one card, previous build) | 1936-1941 | 87-92 |
| `--layer-split 24` (cyclic) | 2089-2125 | 98-101 |
| `--layer-split auto` (picked `K=25`, cyclic) | 2128-2149 | 98-100 |

Decode gains about a quarter over one card. Prompt reading is at one card's speed: an earlier stage can start chunk c+1 while the last stage finishes chunk c, but the core's repeated visits on each GPU still make the stages mostly take turns.

On RAM-offloaded MoE, one large chunk per visit beats smaller chunks with more overlap: each visit streams its layers' missing experts once per chunk, and that streaming sets most of a chunk's cost. A deeper overlap of the two cards' visits was tried and kept the output byte for byte, but it read the 17.3K-token prompt at 1843-2069 tok/s against 2077-2149 tok/s for the default (2× RTX 3090, GPU 2 and 3, `--layer-split 24`, `T=2`, other jobs on the host), and 4352-token chunks fell to about 1500-1640 tok/s (GPU 0 and 2), so neither ships. Decode stays at 98-101 tok/s (the table above).

## Credits

- Recurrent core architecture inspired by [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- Looped Qwen3.8-Flash-Next checkpoint and initial CUDA engine integration by [`alesha-pro`](https://github.com/alesha-pro/Strata) ([`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)).
