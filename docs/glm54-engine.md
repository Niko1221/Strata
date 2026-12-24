# glm-loop (GLM-5.4) engine — design notes

Status: oracle implementation inside `strata-universal` (the universal GGUF runner); a dedicated
family script follows after this document's numbers are filled in.

## What runs

`strata-universal --model <GLM-5.4 GGUF shard 1> --gpus 0,1 [--serve]` loads the 5-shard
GSQ-RCO IQ1_M set (185.00 GB) mmap'd; attention, the DSA indexer, loop gates, shared experts
and the LM head live resident in VRAM (~11 GB across both cards), the 256 routed experts per
MoE block stream from the mmapped shards per token (VRAM/RAM hybrid).

Architecture (from `zai-org/GLM-5.4-BF16` config + the published GGUF metadata):

- 78 physical blocks; blocks 26..53 run twice (`loop.count=2`, `loop.start=26`, `loop.end=54`),
  the second pass with its own sliding-window KV cache (`attention.sliding_window = 128`).
  Visit order: `0..53, (54..81 = blocks 26..53 again), (82..105 = blocks 54..77)` — 106 visits.
- Loop gates: `beta_c = sigmoid(loop_gate_c · rms_norm(x, FLT_EPSILON) + b_c)` (a scalar per
  token; the gate weight enters only the dot — the rms_norm carries NO weight), applied after
  visits 53 and 81 as `x = cycle_input + (x − cycle_input) · beta_c`.
- Absorbed MLA per block: `Wq_a` (6144→2048) → RMSNorm → `Wq_b` (2048→64×256);
  `Wkv_a_mqa` (6144→512+64) → the 512 latent is RMSNormed, the 64 tail roped; K-only cache
  rows of 576 fp16. `Wk_b` (192×512 per head) absorbs `q_nope`; scores over the 576-dim
  absorbed dot, scale `1/sqrt(256)`.
- DSA lightning indexer (`attention.indexer.*`): 32 heads × 128; per-token rows are
  LayerNorm(w,b)+roped (first 64 channels, interleaved) and cached; scores
  `sum_h w_h · dot(q_h, k_p)` with `w = indexer_proj · x / sqrt(128·32)`, causal, top-k 2048
  (all positions when fewer). `full` layers compute; `shared` layers reuse the previous full
  layer's top-k; second-pass blocks reuse their own first-pass top-k and attend
  `topk ∪ window[pos−127..pos]` in one softmax over both banks. The upstream Hadamard
  rotation of q and k is skipped: it is orthogonal, so `dot(Hq, Hk) = dot(q, k)`.
- MoE (blocks 3..77): sigmoid router (`noaux_tc`), top-8, weights normalized and scaled by
  2.5, SiLU MLPs (2048 wide, 256 experts) + 1 shared expert (2048).
- Output: RMSNorm → `output.weight` (Q5_K).

Correctness: `engine/tests/glm54/gen_fixture.py` builds a structurally identical tiny model
(F32 tensors) plus a NumPy reference; the engine must reproduce the reference greedy tokens
exactly. Verified: `gen: 12 30 4 43 15 15` == expected `[12, 30, 4, 43, 15, 15]`.

## Research features (default ON)

- **Hakua mHC residual guard** (`STRATA_HP_RESIDUAL=0` to disable): the C¹ soft-clamp +
  non-finite sanitizer after every block; bit-identical for `|x| ≤ 32768` (verified parity).
- **Light-Cone v2.3 score guard** (`STRATA_HP_LIGHTCONE=0` to disable): non-finite DSA
  scores can never win top-k. The Cauchy–Schwarz cone pruning becomes active with the
  batched prefill path (it is a no-op for the one-query-per-call decode scan, which scores
  every candidate anyway).
- **n-gram (PLE / Engram) layer** (`--ngram-table FILE`, default-on auto-detect of a sibling
  `*engram*.gguf`): the published hash semantics (XOR mixing, `% vocab_size`, per-head
  offsets, EOS forward cut, `TOKEN_NULL`), rows read straight from any GGUF carrying
  `per_layer_token_embd.weight` (table-only sidecars, Unsloth's DS-1214 Engram tables,
  in-model Engram shards). Injected at every layer entry when `heads·head_dim == n_embd`;
  models with a narrower per-layer input (deepseek41: 48×256) need their own engine
  (`strata-dsv41 --engram ...`).

## Optimization plan (measured on RTX 3080 10 GB + RTX 5060 Ti 16 GB, CUDA 13.5)

Filled in as measured; no claim without a number.

| item | plan | measured |
|---|---|---|
| per-head q-absorb / v-proj gemvs | one batched kernel per layer (`gemv_sliced_f32`, grid = (rows, heads)) instead of 128 launches | parity kept |
| GGUF 4-D shapes | trailing-1 dims folded (load_tensor: rows = ne1, slices = ne2·ne3) — fixes per-head 3-D weights the GGUF writes as 4-D | fixed; parity kept |
| expert streaming | `PrefetchVirtualMemory` on each streamed slice before the H2D copy (mmap page-fault reads were ~4 KiB-granular and crawl) | before: ~25 s per block visit (≈45 min/token); after: **744B IQ1_M end-to-end in 24 s wall** for a 2-token prompt + 2 greedy tokens on RTX 3080 + 5060 Ti (≈5–7 s/token, startup upload included) |
| attention scores | fp16 tensor-core path (`mma.m16n8k16`) on sm_86/sm_120 | pending |
| DSA top-k | device-side top-k; drop the D2H+`partial_sort` round trip | pending |
| launch overhead | per-visit CUDA graphs (stream capture) | pending |
| KV dtype | fp16 latent+rope rows (576×2 B) — already minimal | — |
| second-pass window | ring cache (cap 128) — O(1) per token | — |

## DFlash2 drafting (GLM-5.4)

The drafter exists on the Hub: `Inferact/GLM-5.4-DFlash2` (2B params, BF16 safetensors,
vLLM speculators format, 7-token blocks, pooled acceptance 4.853 on their rig). Strata packs
it with the shared DF2P tooling:

    python tools/dflash2_pack_glm54.py model.safetensors config.json glm54-dflash2.pack

The pack (2.1 GB, Q8_0 matrices + BF16 selector codebooks) carries the drafter's geometry as
`cfg` lines: 5 layers, hidden 6144, 96/12 heads × 64, inter 12288, window 2048, rope 8e6,
block 8, conv group 16 / kernel 2, selector rank 256 / top-16, mask token 154856, vocab
154880, and the taps `82,88,94,100,106` — the loop-expanded visit indices of this engine
(78 physical blocks → 106 visits; tap 106 is the post-final-norm hidden state). The drafter
shares the target's output head (`tie_word_embeddings: false` but no lm_head in the pack).

The runner validates a pack with `--draft-info PACK` (index + tensor scan, no GPU work) and
accepts `--drafting dflash2 --draft-model PACK`; the drafter forward and the greedy
block-verify loop plug into the serve GEN path (batched block verification is what turns
DFlash2's acceptance into wall-clock speed, together with the prefill batcher above).

## Known upstream note

The published `SHA256SUMS` of `AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF` does not match the
published shards (verified: the local files are byte-identical to what the Hub serves today,
head+tail 1 MiB compared remotely). The files are what the repo serves; the checksum list is
stale upstream.
