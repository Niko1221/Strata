# ManifoldKV block-DC, sign-bit gate, exact tail and CS preconditioning in the Strata manifold port

Status: Phase 0 plan. Work tree `/home/jan/development/Strata-mf-head` (branch `mf-main`, base
`d2dbfc3c2`: official v0.2.28 plus ManifoldKV commits `66d0f09c7` and `d2dbfc3c2`). Production
`/home/jan/development/Strata` is read-only; every build, test and measurement in this plan runs in
the work tree or in `/home/jan/development/Strata-pr8855`.

Model under test: Qwen3.8-Flash-Next (UD IQ4_XS pack), 48 trunk layers of which 12 are QSA attention
layers (`n_layers / qsa_interval`), 2 KV heads, head_dim 256, n_rot 64, page_size 4 cells
(`engine/src/core/geometry.hpp`, `engine/include/strata/kernels/qsa.hpp:110-120`).

## 1. Goal and acceptance criteria

Add the ManifoldKV paper components the port is missing, in this order:

1. FP16 rotated block-DC mean with the 0-byte sign-bit gate (the paper's dominant accuracy component).
2. The exact recent-token tail (LAG = 64) and block-flush semantics.
3. Cauchy-Schwarz preconditioning (frozen Haar Q + per-channel d\*) only if 1 and 2 land cleanly.

Hard acceptance criteria:

- `manifold_4b` with DC+gate has KL below q4_0's on the same build and reference, at steady-state
  bytes <= q4_0's 576 B/cell including the DC mean. The tail is reported separately, never hidden in
  B/token.
- CPU-vs-CUDA parity passes for all manifold bit widths (2, 3, 4, 5).
- `manifold_5b` does not regress.

If the hard criterion is not met, report the measured table and the reason. Do not tune the metric.

Reference points to reproduce first on this head build (top-1024 yardstick, previous session):
q4_0 0.07282 (576 B/cell), manifold_4b 0.07533 (528 B/cell), manifold_5b 0.05558 (656 B/cell),
fp16 reference.

## 2. What the port has today

Verified by code reading in this tree:

- FWHT-256 rotation, orthonormal with 1/16 scale (`engine/include/strata/kernels/kv_q4.hpp`,
  `engine/src/kernels/cuda/kv_q4.cu:25,186`). q4_0 KV uses the same FWHT-256
  (`kv_q4.cu:1`: "Q4_0 KV with Walsh-Hadamard rotation"), so manifold and q4_0 share the rotation
  domain today; the manifold-vs-q4_0 delta is the Lloyd-Max codebook and the asymmetric scales, not
  the rotation. (Confirmed by the maintainer's finding in PR 21.)
- Gaussian Lloyd-Max codebooks for 2/3/4/5 bits and asymmetric per-token scales: Keys
  `s_t* = ||y||_2^2 / <c, y>`, Values OLS `<c, y>/||c||_2^2`
  (`engine/include/strata/kernels/kv_manifold.hpp`, `engine/src/kernels/cuda/kv_manifold.cu`).
- Four exact FP16 sinks for positions 0-3 (`kManifoldNumSinks = 4`), with a device mask.
- One block per 256-dim head: 2-byte FP16 scale + 2 pad + codes = 68/100/132/164 B per head per plane.
- Fused decode attention reads the blocks directly. Decode `KV_MODE` numbering
  (`qsa_decode_attn.cu:1205-1215`): 4 = manifold_4b, 5 = manifold_2b, 6 = manifold_3b,
  7 = manifold_5b. Prompt attention does not support manifold (`qsa_prompt_attn.cu:2492-2495`);
  prefill falls back to the decode batch loop (`prefill.cpp:5830-5834`).

Missing versus the paper: block-DC + gate, CS preconditioning, exact tail.

## 3. Method

Notation: one KV head, one plane (K or V), D = 256 = head_dim. `x_t` is the post-RoPE key or the value
of token t. `R` is the rotation applied before quantization.

### 3.1 Rotation domain

Rotated vectors `x~_t = x_t R`: `R = R_k` for keys and `R = Q` for values (paper, `main.tex:121`).
Phases 1-2 keep the existing FWHT-256 for both planes so that only the DC/gate changes; Phase 3
replaces it with the CS rotation. FWHT is orthonormal, so every dot product below is preserved.

### 3.2 Block-DC mean and sign-bit gate

Per 64-token sub-block b, per KV head, per plane:

```
I_b    = tokens of block b (block 0 excludes the exact sinks 0-3)
mu_b   = FP16( (1/|I_b|) * sum_{t in I_b} x~_t )            stored FP16, 256 values
g_t    = 1[ ||x~_t - mu_b||^2 < ||x~_t||^2 ]                 (gate, 1 bit per token)
       = 1[ 2 <x~_t, mu_b> > ||mu_b||^2 ]                     (same test, no sqrt)
y_t    = x~_t - g_t * mu_b                                    residual that is encoded
encode  y_t with the existing Lloyd-Max codebook and asymmetric scale s_t
decode  x^_t = s_t * q_t + g_t * mu_b
```

The gate is pointwise optimal: `||y_t||^2 = min(||x~_t - mu_b||^2, ||x~_t||^2)` (paper
`main.tex:126,219-226`; `lean/ManifoldKV.lean:501-517`).

Packing, 0 extra bytes: the FP16 scale's sign bit carries the gate.

```
write:  bits = (scale_bits & 0x7FFF) | (g << 15)
read:   g = bits >> 15;  d = f16_from_bits(bits & 0x7FFF)
guards: the optimal scale is made non-negative before packing (if s < 0, mirror the code
        q -> mirror(q) so that s*q is unchanged, since the codebook is symmetric), f16
        values are clamped to [0, 65504], and -0.0 is normalized to +0.0.
```

The paper packs the same way (`main.tex:128`: `int16` bitcast `(bits & 0x7FFF) | (g << 15)`,
guarding against `-0.0`; the reference code does `sc.abs().clamp(0, 65504)` first,
`scripts/bench_v2_flashinfer_cuda.py:303-306`).

Attention add-back:

- Keys: `<q, x^_t> = s_t <q, q_t> + g_t <q, mu_b>`. `<q, mu_b>` is per block and per query head; it is
  computed once per block and reused for every selected token of that block.
- Values: `sum_{j in b} p_j x^_j = sum_{j in b} p_j s_j q_j + (sum_{j in b} p_j g_j) mu_b`. The mean is
  added once per block after accumulating the gated attention mass, before the inverse rotation
  (paper Eq. `eq:had_decode`, `main.tex:241-245`).

Cost: one FP16 mean per block per head per plane, 512 B; amortized 8 B per token per head per plane.

### 3.3 Cauchy-Schwarz preconditioning (Phase 3)

```
d_c*   = clip( sqrt( gbar_k,c / gbar_q,c ), 0.25, 4.0 )
R_k    = diag(d*^-1) Q
R_q    = diag(d*)   Q
<q R_q, k R_k> = <q, k>   when d_c = d_c' for every RoPE pair (c, c')
```

- Q is the frozen Haar matrix: float64 QR of a fixed seeded Gaussian (seed `1337 + D`), with the
  diagonal signs of R made positive.
- `gbar_k,c`, `gbar_q,c` are the effective RMSNorm gains of `attn_k_norm` / `attn_q_norm`, not data
  statistics (paper `main.tex:102-108`). This model has both, 256 values per QSA layer
  (`blk.<qsa>.attn_{k,q}_norm.weight` in the pack index). For `c < n_rot = 64` the paper uses the
  RoPE-pair average `sqrt((g_c^2 + g_c'^2)/2)` with `c' = (c + n_rot/2) mod n_rot`; otherwise `|g_c|`.
- The clamp `[0.25, 4.0]` caps the condition number at 16x.
- Values keep `Q` (not `R_k`), and the attention output is unrotated with `Q^T` instead of the
  inverse FWHT.

Note: the dense Haar matvec is ~32x the FLOPs of FWHT-256 per vector (65,536 vs 2,048 mul-adds), so
this phase must be measured for decode speed as well as KL. The paper's ablation shows Haar vs
Sylvester Hadamard is only 1.06-1.19x on dense models and a tie at D=256 (`main.tex:341-359`), so a
negative result here is an acceptable outcome.

### 3.4 Exact recent tail and sinks

- `LAG = 64` exact recent tokens per sequence per layer, BF16, held in a ring with per-row position
  tags (`slot = pos % LAG`, `tag = pos`).
- Sinks 0-3 stay exact (existing FP16 buffers) and are excluded from block statistics.
- Block flush: a 64-token sub-block is quantized (DC + gate) and written to the pool when it
  completes; the tail keeps serving those positions exactly until they are 64 tokens old.
- Read rule: a KV cell is served from the exact tail when it is a committed cell within the last
  64 committed positions, otherwise from the pool + DC mean. The gate/mean are never applied twice.
  Draft (uncommitted) rows keep the pool path without the mean, because their block is not flushed.
- The tail is an accuracy override, not an inclusion rule: QSA selection is indexer top-k
  (ascending ids, at most `idx_top_k + idx_block - 1` = 2051 cells, `qsa.hpp:131-140`) and does not
  force-include sinks or recent cells (`qsa_select.cu`; the exact sink buffers are overrides for a
  selected cell, `qsa_decode_attn.cu:149-165`). Only the incomplete indexer block gets `+1e9`
  (`qsa.cu:283-291`). Below 2051 cells the selection is the identity, which is where the KL
  harness runs. The exact tail improves the cells that are selected; it does not change selection.
- Tail ownership: the tail holds committed rows only and is updated at commit. The verify window
  stages its T draft rows in a separate small window (tag = position); on commit rows `0..a` are
  copied into the tail, on reject the window is discarded and the tail is untouched. The tail is
  active-sequence state and is never serialized: on park/snapshot the partial block is flushed with
  its partial mean (the paper's `evict_meta` partial flush) and the per-sequence block origin is set
  to the saved length, so a restored sequence starts a fresh block.
- Speculative/MTP rows: only committed positions enter the tail and the block flush; the tree/chain
  commit guard in `verify.cpp` decides which rows become committed.
- The MTP drafter's ring KV is out of scope for DC/tail (it is restored from the host copy every
  round and its output is speculative only). Its blocks are written with gate = 0 and decode adds
  nothing, so the shared format stays compatible.

## 4. Byte accounting

At D = 256, B = 64, 2 KV heads, head_dim 256 (per cell = per token, K+V across both heads):

| KV mode        | B/head/plane | today B/cell | +DC mean | total  | vs q4_0 |
|----------------|-------------:|-------------:|---------:|-------:|--------:|
| manifold_2b    | 68           | 272          | +32      | 304    | -272    |
| manifold_3b    | 100          | 400          | +32      | 432    | -144    |
| manifold_4b    | 132          | 528          | +32      | 560    | -16     |
| manifold_5b    | 164          | 656          | +32      | 688    | +112    |
| q4_0           | 144          | 576          | 0        | 576    | 0       |

- DC mean: 256 values * 2 B = 512 B per block per head per plane = 8 B per token per head per plane
  = 32 B/cell at 2 heads and 2 planes. The gate is 0 bytes (FP16 sign bit).
- Tail, reported separately: 64 tokens * 2 heads * 256 dims * 2 planes * 2 B = 128 KiB per layer
  per sequence; 12 QSA layers = 1.5 MiB per sequence.
- Sinks (already present): 4 * 2 heads * 256 * 2 planes * 2 B = 8 KiB + 4 B mask per layer.

## 5. Storage design for the block mean

### 5.1 What the engine actually does (verified by code reading)

- KV lives in paged pools; each sequence has its own `QsaState` per QSA layer
  (`engine/src/core/session.cpp:119-142`), with its own page table
  (`engine/src/core/layer.hpp:236`). `page_size = 4` cells.
- **There is no physical page sharing between sequences.** Prefix reuse matches a parked
  conversation and copies the bytes into the target's own pool
  (`engine/src/core/conversation_snapshot.cpp:676-759`); the design states "No sharing or
  copy-on-write is needed because a parked image and its retained active buffers have one owner"
  (`engine/include/strata/core/conversation_buffer.hpp:31-36`).
- Three KV modes (`layer.hpp:240-243`): 0 resident (identity page table), 1 streamed (host copy
  authoritative, slots reassigned by CLOCK, `engine/src/kernels/cuda/kv_stream.cu:96-165`), 2 ring
  (`block % n_slots`, used by the MTP drafter).
- KV is never truncated on speculative rollback: a cell is positional state, written once for its
  position and read only by later positions; rejected rows are overwritten by the next round
  (`engine/src/program/generate.cpp:2595-2606`). Commit only advances the position.
- A conversation snapshot saves only the five KV buffers (`k, v, k_scale, v_scale, pooled`,
  `conversation_cache.hpp:83-99`, `conversation_file.cpp:709-712`), not the page table, sinks or
  step; the running-state checkpoint separately saves GDN state, PLE history, `idx_tail`, `idx_dead`,
  `idx_block_pos` (`conversation_state.cpp:422-470`).
- KV streaming moves whole pages by logical block between the host copy and VRAM slots
  (`kv_stream.cu:229-239`); side buffers are not part of that traffic (the manifold sinks are the
  precedent: separate device pointers, no host mirror).

### 5.2 Chosen design

**A per-sequence mean buffer indexed by logical 64-token block, resident in VRAM, saved explicitly
with the KV image. It is not streamed.**

Rationale: since pages are never shared across sequences, keying the mean by the block's last
physical page would add an indirection and a page-metadata lifecycle (COW, free, remap) with no
sharing benefit. A per-sequence buffer is correct for every lifecycle event by construction, and the
existing conversation-buffer copy semantics already give it one owner.

Layout, per QSA layer state:

```
mean[kv_head][plane][block][256] fp16,   block = 64-token sub-block of the sequence
bytes = ceil(max_cells / 64) * n_head_kv * 2 * 256 * 2
```

Memory cost (12 QSA layers, 2 KV heads, 2 planes):

| max context | per layer | 12 layers |
|-------------|----------:|----------:|
| 32K         | 1 MiB     | 12 MiB    |
| 262K        | 8 MiB     | 96 MiB    |
| 512K        | 16 MiB    | 192 MiB   |

This is 32 B per token per layer, about 5.7% of the 560 B/cell KV at 4 bits, and it is per sequence.
It can be mapped lazily through the existing `ElasticPool`/`VmmRange` machinery
(`engine/src/core/layer.cpp:641-735`) so only blocks actually used are backed. For the measurement
(one sequence, short contexts) the cost is negligible.

Lifecycle:

- Write: at block completion, from the exact tail, in the flush kernel. A block mean is final for
  the life of the sequence: committed blocks are never rolled back and rejected drafts never flush.
  A device-side per-block valid flag (`mf_valid`, written by the mean kernel, read by attention and
  gather through a pointer) carries validity across graph replays; the host cursor only drives the
  flush launches. A replayed stale flush must never overwrite an already-valid mean.
- Read: attention resolves block `cell / 64`, reads `mean[block]`; the mean for any committed cell
  outside the tail is always valid.
- Rollback/MTP: only uncommitted rows are discarded; they never wrote a mean. The buffer is
  untouched by rollback.
- Park/snapshot: the partial block is flushed, then the mean buffer is saved (new part in the
  conversation KV image, or the running-state checkpoint). The per-sequence block origin is saved
  in the running-state checkpoint. Restore resets the origin to the restored length and empties the
  tail. The sink-mask clear at `conversation_snapshot.cpp:573-574` is the precedent that side
  buffers need explicit handling; without saving the means, resumed sequences would silently decode
  old blocks without DC.
- Preemption/slot hand-back: same as park (save/restore copies, `generate.cpp:17487-17513`).
- Streamed mode: means stay in VRAM (bounded by the table above) while KV pages stream. If VRAM
  pressure later demands it, the fallback is to mirror the means in pinned host memory and resolve
  them with the page, but that is a measured follow-up, not part of this port.

## 6. Integration points

### 6.1 Kernel storage and quantization

`engine/include/strata/kernels/kv_manifold.hpp`, `engine/src/kernels/cuda/kv_manifold.cu`:

- Block structs keep their sizes (68/100/132/164 B); the mean is a separate buffer. The pad field
  stays 0; the gate lives in bit 15 of `d`.
- Host reference quantizer/dequantizer: add a DC variant that takes the mean and applies the gate
  before Lloyd-Max (the existing `quantize_block_manifold_*_host` at `kv_manifold.hpp:220-353`).
- `kv_append_manifold_steps` / `kv_append_manifold` / `kv_append_manifold_step`
  (`kv_manifold.cu:275-321`): write into the tail ring; flush completed blocks from the tail into
  the pool. New arguments: tail pointers, tag array, mean pool, block origin, committed length.
- `kv_gather_manifold_step` / `kv_gather_manifold_kernel` (`kv_manifold.cu:198-269,323-340`):
  unpack the gate and add the mean.
- Sink write stays as is (`manifold_store_sink_warp`, `kv_manifold.cu:126-137`).

### 6.2 Decode attention

`engine/src/kernels/cuda/qsa_decode_attn.cu`:

- `load8_mf2/mf3/mf4/mf5` (101-148) and `load_v1_mf*` (708-757): unpack
  `g = bits >> 15`, `d = bits & 0x7FFF`, add `g * mu[d]`.
- Sink overrides precede dequant (324-327, 356-360, 379-383, 423-450).
- KV_MODE dispatch stays 4-7 (`attn_kv_mode`, 1205-1215; launch sites 1280-1330, 1584-1616).
- Tail read override in the same loaders: committed cell in the last 64 -> read the tail row.
- Per-row committed length: `step` has `kStepPos`/`kStepNKv` (`qsa.hpp:160-166`) but attention reads
  only `kStepWidth` (`qsa_decode_attn.cu:274`) and `QsaAttnPools` carries no position
  (`qsa_decode_attn.hpp:24-43`). Pass a per-row committed length (new argument or pool field) so
  the tail override can tell committed from draft cells.
- `QsaAttnPools` (`qsa_decode_attn.hpp:34-37`) gains the mean pool, tail buffers, origin and
  committed length; filled by `qsa_attn_pools()` (`engine/src/core/layer.cpp:1056-1065`).

### 6.3 Prompt path

`engine/src/kernels/cuda/qsa_prompt_attn.cu` needs no manifold code: it refuses manifold
(2492-2495) and prefill uses `qsa_decode_attn_batch` (`engine/src/prefill/prefill.cpp:5830-5834`).
The batch attention path is where the tail/flush rows must work for chunks of arbitrary length.

### 6.4 Layer state and sizing

`engine/include/strata/core/layer.hpp`, `engine/src/core/layer.cpp`:

- `QsaState`: mean pool, tail K/V + tags, block origin, committed length, DC/tail enables
  (`layer.hpp:211-243`).
- `qsa_state_bytes` / sizing (`layer.cpp:777-778,805-925`), `qsa_state_init` (917-993),
  `qsa_state_zero` (1028-1032), `qsa_attn_pools` (1056-1065), `qsa_kv_resolve` (1072-1077),
  `qsa_layer` append/attention calls (1282-1366).
- The prefill staging pool (`take_stage`, `prefill.cpp:1782-1806`) has no manifold branch; it must
  be fixed or manifold + `--kv-resident` must be rejected before measurement (risk, section 9).

### 6.5 Sequence lifecycle

- `engine/src/core/verify.cpp`: record window, batch/per-row appends (2721-2787), commit
  (`h_commit_`, 5257-5266). This QSA verify path is a linear chain at `pos0..pos0+T-1`, there is no
  tree/ancestor mask (`verify.cpp:4184-4197`); the guard is that only committed rows enter the tail
  and flush blocks, and the window is discarded on reject.
- `engine/src/core/mtp.cpp`: drafter ring (1279-1298, 2444-2454) keeps gate = 0 and no mean; the
  main chain catch-up path (1902-1927) follows the same commit rule.
- `engine/src/core/conversation_snapshot.cpp`: mean buffer save/restore in the KV image
  (layout 42-108, save 429-548, restore 676-759), block origin in the running-state checkpoint
  (`conversation_state.cpp:422-478`), flush on park.
- `engine/src/kernels/cuda/kv_stream.cu`: no change if the means stay resident; document it
  (`runs_of`, 30-68).

### 6.6 Tests and CLI

- `engine/src/kernels/kv_manifold_parity.cpp` (`test_bits`, 59; attention check, 272; main, 366) and
  `engine/tests/clean_p2/kv_manifold_test.cpp`.
- CLI `--kv manifold_*` already exists (`engine/src/program/generate.cpp:5241`); add an ablation knob
  for DC and tail (default on) so each paper component can be measured separately.

## 7. Correctness plan

CPU reference (no engine changes, Phase 1):

- DC + gate quantize/dequantize for all bits: random blocks, blocks with outliers, all-zero
  vectors, constant vectors, a vector equal to the mean, vectors on both sides of the gate
  threshold.
- Gate packing: positive/negative/zero scales, `-0.0`, the mirror-code rule, and round-trip
  `bits -> (g, d)` for every 16-bit pattern that the encoder can produce.
- Mean round-trip: FP16 mean added back exactly in the decode formula.
- Dot-product preservation: `<q, x^>` equals the direct dequantized dot, and the mean term
  `<q, mu>` is added exactly once.
- CS (Phase 3): `R_k`, `R_q` dot preservation for RoPE pairs, `d_c = d_c'` enforcement.

CUDA parity (Phase 2-4):

- CUDA append/gather vs the CPU reference over random blocks with outliers and zero vectors, all
  bit widths (`kv_manifold_parity.cpp` extension).
- Attention parity: fused decode with DC/tail vs the fp16 exact path on short sequences; identical
  output when DC is disabled (regression).
- Tail semantics: flush at block completion, read override for the last 64, no double count.
- Rollback: rejected drafts do not flush and do not touch the tail; re-append overwrites; the
  mean is unchanged.
- Commit: chain and MTP rows; only committed rows flush; the accepted prefix is copied from the
  window into the tail.
- Snapshot/restore: save, restore a prefix, continue; the mean and block origin are consistent;
  a restore without saved means is a detected error, not silent.
- Multi-sequence: two sessions in one batch with different prefixes get independent means
  (per-sequence buffer).
- Streaming: `--kv-resident` with manifold, if it works at all after the staging fix; compare
  streamed vs resident output on the same tokens.

## 8. Measurement plan

Build: `cd /home/jan/development/Strata-mf-head && cmake --build build --target strata -j 10`
(retry with `-j 4` if GCC 16 ICEs on `engine/src/core/verify.cpp`).

One engine at a time (each run pins ~44 GiB). From `/home/jan/development/Strata-pr8855`:

```
QQ_KV=q4_0 /home/jan/development/Strata/terminal/.venv/bin/python quant_quality_kv.py run \
  --config qq-head.json --ids /home/jan/development/Strata/terminal/data/quant_quality/v1/set.ids.json \
  --out kvq/<new-name>_1024.tsv --gpu-experts 1500
/home/jan/development/Strata/terminal/.venv/bin/python quant_quality_kv.py compare \
  kvq/head_fp16_1024.tsv kvq/head_q4_0_1024.tsv kvq/<new-name>_1024.tsv
```

- First reproduce q4_0 (0.07282 at top-1024) on the current build.
- Then each arm, one change at a time: manifold_4b (existing), manifold_4b + DC + gate,
  manifold_4b + DC + gate + tail, manifold_5b + DC + gate.
- Report KL over the reference's top-1024, renormalized, and the captured reference mass
  (~0.994 previously). Never call it full-vocabulary KL.
- Do not overwrite existing TSVs. After each run: `pgrep -af 'build/strat[a]'` and kill leftovers.
- Append every result (command, TSV name, KL, bytes) to `kvq/manifold-dc-gate-log.md`.

## 9. Risks

- Performance in the decode inner loop: the mean is 512 B per cell against 132 B of 4-bit codes.
  Mitigate by computing `<q, mu_b>` once per (query head, block) and by adding the value mean once
  per block from the gated attention mass. Measure decode tok/s before/after.
- Extra mean load and FP16 sign-bit decode in the hottest kernel; gate branch per cell.
- Tail memory 1.5 MiB per sequence and a per-cell branch in the loaders.
- Block flush cost: 64-row rewrite at each block boundary; needs the ring rows in a contiguous
  staging buffer.
- Snapshot correctness: forgetting to save the means loses accuracy silently after a resume. Add a
  test that fails loudly.
- Prefill staging has no manifold branch (`take_stage`, `prefill.cpp:1803-1805`); `--kv manifold_*`
  with `--kv-resident` may already be broken. Verify and fix or reject before measuring.
- CS changes the rotation for Q/K (and V/output), a large kernel change with a dense matvec cost;
  it may be a KL win but a speed loss. Keep it last and measure.
- q4_0 is also FWHT-rotated, so the expected manifold gain comes from DC/gate (and codebook), not
  from a "better rotation".
- At long context the indexer may not select recent cells, so the exact tail helps only where it is
  selected; do not expect the paper's dense-attention tail effect.
- Graph capture: the KL harness reads prompts through verify windows captured once at pos0 = 0, so
  host-side flush decisions are baked and no new block flushes on replay. The device-side valid
  flag fixes the read side; the flush side needs either an inline (no-graph) measurement path or a
  fixed-grid device-driven flush. Measure with the inline knob first, then land the device flush.
- Our yardstick is top-1024 KL on a QSA hybrid, not the paper's full-vocabulary KL on dense models;
  only relative comparisons on the same reference are meaningful.
- Negative V scales: the mirror rule must be exact, or the gate bit corrupts the scale.
- MTP/drafter ring: leaving DC off there must not change its output; verify with the existing tests.

## 10. Phases

Each step is buildable and measurable:

0. This plan.
1. CPU reference with DC + gate (host quantizer/dequantizer, packing, mirror, -0.0) and unit tests.
   No engine changes.
2. CUDA append/gather with gate unpack and mean storage; block flush kernel; parity against the
   CPU reference for all bit widths.
3. Decode attention: add the mean when the gate bit is set; keep KV_MODE 4-7 dispatch; attention
   parity.
4. Exact 64-token tail + block flush wiring (layer state, verify commit guard, park/snapshot,
   prefill chunks); regression and snapshot tests.
5. Measure 4b DC, 4b DC+tail, 5b DC against q4_0; record in `kvq/manifold-dc-gate-log.md`.
6. CS preconditioning (Haar Q + d*) only if 1-5 are correct and measured.
