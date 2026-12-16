# PHOTON v3 post-L2 prefill compression

PHOTON is an optional long-context **prefill** accelerator. It compresses the prompt
8x after Layer 2 so a long prompt reads through the stack in a fraction of the time,
at a small accuracy cost. It is a sidecar adapter path, not a retrain: the base model
weights are untouched and PHOTON can be turned on or off per launch.

It is inspired by *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and
Memory-Efficient Language Generation* and ported here from the nefon engine.

## The aux file: a `.hfp` adapter is required

PHOTON does nothing without its adapter binary. The `--photon` flag points at a
**`.hfp`** file (PHOTON v3 = magic `HFP5`, v2 = `HFP4`) that carries the distilled
chunker, the per-layer GDN jump-step gates, and the QSA skip-KV MLPs. The engine
loads it lazily on the first prompt that takes the PHOTON path (`photon_adapter_load_once`).

The adapter is **pre-distilled and downloaded, not generated in this repo**. For the
q4_lite geometry (Qwen4-35B-A3B) the matching file is:

```bash
# photon_qwen4_adapter_v3.hfp (~112 MiB, HFP5)
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
  --local-dir ./models/nefon-adapters
```

There is no Strata-side generator: producing a `.hfp` for a *different* model is a
nefon distillation step and is out of scope here. The loader validates the header
against the q4_lite shape constants and **throws on a wrong-model file** rather than
mis-shaping tensors silently (see `q4_photon_post_l2.cu::load`):

| header field | required value |
|---|---|
| `magic` / `version` | `HFP5`/2 (v3) or `HFP4`/1 (v2) |
| `hidden_size` | 2048 |
| `num_streams` | 4 |
| `compress_factor` | 8 |
| `chunk_gate_dim` | 256 |
| `chunk_refine_dim` | 512 |
| `skip_out_dim` | 1152 (512 dK + 512 dV + 128 dIdxK) |
| `skip_hidden_dim` | one of {1024, 1536, 2048} |
| `num_gdn_layers` | 30 (`kPhotonNumGdnLayers`) |
| `num_qsa_layers` | 10 (`kPhotonNumQsaLayers`) |

## Use

Pass `--photon <path.hfp>` at launch. The engine prints, at startup:

```
strata generate: PHOTON v3 post-L2 compression armed (<path>); prompts of at least 8192 tokens take it
```

In a run-config JSON, add it to `args`:

```json
"--photon", "/data/adapters/photon_qwen4_adapter_v3.hfp"
```

PHOTON is **single-GPU only** while armed: layer-major prefill and layer splits stay on
the stock path (`hand_in_ == nullptr && next_ == nullptr` is required at the gate in
`Prefill::run`). It composes with the normal drafter (MTP or dflash2) and KV settings.

### When it actually fires

The compression path is taken only when the **fresh** (non-cached) token count of a
prefill is at least `kPhotonPostL2MinPromptTokens` = **8192**
(`q4_photon_post_l2.hpp`). Below that the stock path is faster, so the gate is
deliberate. In serve mode the prefix cache means most agentic turns add only a small
delta and stay on stock; PHOTON pays off on the first large prefill and on long
one-shot prompts (summarization, RAG, big-file QA).

## How the prompt is laid out

`Prefill::photon_prefill` splits every eligible prompt:

```
[ 0 .. anchor )            exact, every layer        (front anchor, 512 tokens)
[ anchor .. n-1024 )       compressed 8x, per window (chunker C=8 + coarse GDN/QSA)
[ n-1024 .. n )            exact, every layer        (tail, >= 1024 tokens)
```

- **Front anchor** (`kFrontAnchor` = 512): the BOS / attention-sink tokens run at full
  1x before the compressed prefix. The anchor is skipped when fewer than 2048 exact
  tokens (`kAnchorMargin`) would follow it.
- **Windows**: each window is at most the init chunk size, rounded to a multiple of 8
  (the chunker's requirement). Per window: exact L0-L2 -> chunker (collapse the 4
  streams to `h_bar` + a coarse pool) -> coarse sweep over layers [3, n_layers) with
  the GDN/QSA substitutions.
- **Tail**: the last >= 1024 tokens run stock with the drafter taps intact, so decode
  continues from an exact state. The tail absorbs the 8-alignment remainder so no
  prompt token is skipped.

## Correctness notes (the two non-finite traps)

Both of these showed up as `the engine's logits became non-finite (#879)` and are worth
knowing before touching the coarse path:

1. **The coarse conv must apply the q/k L2 norm.** The stock `gdn_conv` folds the q/k
   L2 normalization into the conv; `photon_gdn_coarse_conv_kernel` does conv+SiLU only.
   The delta-rule recurrence consumes `k` un-normalized and is bounded only when
   `||k|| = 1` (`I - beta*k*k^T` is a projection for unit `k`). The chunk-averaged
   coarse `k` has `||k|| > 1`, so the first coarse GDN layer diverges. Fix: call
   `gdn_l2(m.hbuf, T, EPS, m.cs)` on the coarse hbuf right after the coarse conv,
   before the per-head `v_scale`.
2. **The front anchor must stay exact.** Compressing the BOS/sink tokens removes the
   sinks the first decode window's attention leans on, and that window goes
   non-finite. The exact `[0, anchor)` pass above is what prevents it.

After both, PHOTON output matches the stock path token-for-token on short prompts and
stays within the usual compression error on long ones.

## Speed

Measured on the q4_lite GSQ-IQ3_XXS pack, 1x V100-class card, cold prefill:

| fresh prompt | stock | PHOTON | |
|---|---|---|---|
| 2k | ~1750 | ~1790 | tie |
| 4k | ~2320 | ~1850 | stock wins |
| 9k | ~2850 | ~4000 | PHOTON wins |
| 32k | ~3050 | ~7065 | PHOTON wins (~2.3x) |

The crossover is around 6-8k tokens; that is why the gate is 8192. Do not lower it to
"help" short prompts - PHOTON is slower there because its fixed per-window overhead
(exact L0-L2, chunker, coarse sweep, the L2 norm) is not amortized.

A note on bogus benchmarks: a build with the coarse-conv NaN (before fix 1) reported
inflated prefill speeds because a non-finite residual collapses MoE routing onto a
handful of experts. If PHOTON ever looks dramatically faster than the table above,
check the engine log for `#879` first.

## PHOTON-DSA v2 (query-relevance exact-tile selection)

Ported from nefon v0.2.5. Plain PHOTON compresses the whole middle of the prompt, which
loses verbatim detail and tool-call schema in the compressed region. PHOTON-DSA keeps the
context the active query actually needs at full resolution, with zero adapter retraining.

It runs on the cold prefill. Given the prompt and the active query (the exact tail), it:

1. **Segments** the compressed range into structural turns (detected from the chat
   delimiters) or fixed ~24-tile blocks for unstructured documents.
2. **Scores** each segment against the query with IDF^2 unigram+bigram weights, boosting
   the closing 128 query tokens (Tail-of-Query Recency Salience, 6x).
3. **Selects** segments by submodular greedy weighted set cover until the exact-tile
   budget is spent, then runs those 48-token tiles full-resolution (stock, all layers)
   while the rest stay compressed. The coarse sweep already writes KV at exact positions,
   so exact and coarse runs interleave with a consistent layout.

It also grows the exact front anchor and tail (the "washout"): trailing tokens stay exact
to wash out GDN recurrent drift, leading tokens stay exact to preserve the system prompt
and tool schemas.

### Flags

| flag | default | meaning |
|---|---|---|
| `--photon-dsa` | off | enable the segment selection |
| `--photon-dsa-min-tail <tok>` | 1024 | trailing tokens kept exact (GDN washout) |
| `--photon-front-exact <tok>` | 512 | leading tokens kept exact (anchor) |
| `--photon-dsa-budget <tiles>` | 42 | max middle tiles upgraded to exact |
| `--photon-dsa-max-coh <n>` | 3 | coherent-segment stop (warm path) |

### `--prefill-profile` levels

Presets over the flags above (explicit flags override the preset). Only meaningful with
`--photon` armed; `default` / `lossless` leave DSA off (plain PHOTON).

| profile | min_tail | front_exact | budget | max_coh |
|---|---|---|---|---|
| `photon-dsa` (recommended) | 12288 | 8192 | 42 | 3 |
| `photon-dsa-fast` | 12288 | 8192 | 72 | 2 |

`/health` reports the active state under a `photon` field (enabled, adapter, profile, dsa,
min_tail, front_exact, budget, max_coh).

### Not ported (and why)

- **Warm-turn refresh** (`is_warm_turn`): needs nefon's LazyPHOTON + session-resume ring,
  which Strata's cold windowed PHOTON does not have. The selection algorithm keeps the warm
  path; the engine only drives the cold path.
- **QSA trust margin** (`--photon-comp-bias`): nefon discounts compressed-KV blocks in the
  QSA softmax. Strata's coarse sweep writes KV at exact consecutive positions (Skip-KV
  reconstruction), so there are no compressed-KV blocks to discount; it would need a
  decode-time exact/reconstructed KV mask plumbed through the QSA kernels.

## Files

- `engine/include/strata/kernels/q4_photon_post_l2.hpp` - format constants, gate threshold, weight structs.
- `engine/src/kernels/cuda/q4_photon_post_l2.cu` - `.hfp` loader, chunker, coarse conv/gates, skip-KV kernels.
- `engine/src/prefill/prefill.cpp` - `Prefill::photon_prefill` (the window layout) and the coarse substitutions in `run_impl`.
- `engine/src/program/generate.cpp` - `--photon` parsing and arming.
- `engine/include/strata/prefill/photon_dsa.hpp`, `engine/src/prefill/photon_dsa.cpp` - PHOTON-DSA v2 segment partitioner + set-cover selection (token-level, format-agnostic).

## References

This branch ports the nefon post-L2 prefill path into Strata. The work that made it
possible:

- **[0] catonooka/nefon** - <https://github.com/catonooka/nefon>. The source engine.
  PHOTON's `.hfp` adapter format, the C=8 post-L2 context chunker, the coarse GDN
  jump-step gates and the QSA skip-KV MLPs described above all come from here; the
  front-anchor / exact-tail prefix layout mirrors nefon's `photon_prefix_layout.hpp`.
- **[1] Strata PR #8511** - <https://github.com/Niko1221/Strata/pull/8511>.
  *[Engine] opt-in PHOTON-Hopfield Zero-Drop QSA residual for q4_lite (Qwen4)*
  (@akhtyamovpavel). The overlapping Strata-side PHOTON line: a Modern-Hopfield
  zero-drop QSA residual for the same q4_lite model, gated behind `STRATA_PHOTON`
  and `--qsa-photon`. It is a decode-side attention residual, not the prefill
  compression in this guide, but it established the `STRATA_PHOTON` opt-in gate and
  the q4_lite PHOTON groundwork this branch builds alongside.
- **[2] Strata PR #8510** - <https://github.com/Niko1221/Strata/pull/8510>.
  *[Engine] opt-in GQA-shared PHOTON-Hopfield KV and host offload for strata-q36*
  (@akhtyamovpavel). The sibling Hopfield PR for Qwen3.6: GQA-shared Hopfield KV with
  pinned-host offload, same `STRATA_PHOTON` gate and `--photon-*` flag family.

The three share the PHOTON name and the strictly-opt-in, zero-default-path-impact
design, but split into two mechanisms: **[0]** is the post-L2 *prefill* compression
(this guide); **[1]** and **[2]** are *decode-side* Hopfield KV/QSA residuals.
