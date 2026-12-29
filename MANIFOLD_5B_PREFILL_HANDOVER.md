# Handover prompt: manifold_5b prefill collapse (522 tok/s vs ~2700)

For the agent working inside the Strata project (VS Code, themis).
Tree: `/home/jan/development/Strata-mf-rebase` (branch `mf-rebase-8855`);
mirror any fix into `/home/jan/development/Strata-mf-head` as with previous
ManifoldKV fixes. Production `/home/jan/development/Strata` and the daily
binary/config are off-limits; test via the production wrapper on port 18080
with configs in `/tmp` (`/tmp/mf-5b-solo.json` reproduces; probe
`/tmp/mf_wide.py longdec` = 42,663-token prompt + 220 generated tokens).

---

## Task

`--kv manifold_5b` large-prompt prefill runs at ~520 tok/s on the RTX 4090,
~5× slower than manifold_2b/3b (~2700 tok/s) and q4_0 (~2900), while decode
is normal (59–65 tok/s solo). Find the bottleneck in the 5-bit prefill path,
fix it, and verify — without regressing 2b/3b/4b decode/prefill or q4_0.

## Repro

Config `/tmp/mf-5b-solo.json` (daily IQ4_XS flag set,
`--kv manifold_5b --kv-cs on --kv-resident 32768 --max-context 524288
--rope-scaling yarn --rope-scale 2 --spec 4 --mtp ...`, single slot).
One 42,663-token prompt + 220 new tokens:

```
strata serve: prompt 42663 tokens = 0 reused + 42663 read in 81681 ms (522.3 tok/s), 220 generated in 4955 ms (44.4 tok/s)
```

Deterministic: 522.3 / 527.6 / 530.5 tok/s across three runs (plain, rerun,
`--kv-dc off`). Solo sweep at 42k for comparison (same probe/config shape):
q4_0 2907 tok/s, 2b 2711, 3b 2676, 4b 2039, 5b 522. Decode@42k is
44–53 tok/s for all widths. Check `uptime` before timing anything — an
unrelated AV1 encode sometimes saturates the CPU and poisons tok/s
(the reuse/prefill *ratios* above were measured on an idle machine).

## Already exonerated (measured, don't re-litigate)

- **IO**: the 5b request logged 0 file-blob reads, KV streaming 96.9% VRAM
  hits, prefill plan ~0 drive reads. Expert subsystem identical to fast widths.
- **DC flush/mean path**: `--kv-dc off` reruns at 530 tok/s — unchanged.
  (The per-block host flush loop in `mf_flush_blocks`,
  `engine/src/kernels/cuda/kv_manifold.cu`, was a suspect; it isn't it.)
- **CS preconditioning**: same code on the fast widths.
- **Decode path**: normal at all widths.

## Prime suspect (by elimination + code structure — confirm with a profile)

Manifold prompt attention cannot use the fused prompt kernel:
`qsa_prompt_attn.cu:3395` returns false for `manifold_bits != 0`, so prefill
attention runs `qsa_decode_attn_batch`. Its inner loop calls `load8_mf5`
(`engine/src/kernels/cuda/qsa_decode_attn.cu:183`) per
(query × selected cell × 8-dim group): 5 byte loads + 64-bit compose +
8× 64-bit variable shift/mask + codebook lookup. Contrast `load8_mf4`
(:136, nibble ops on single bytes) and `load8_mf3` (:169, 32-bit
compose/shifts). 64-bit shifts/masks are multi-instruction on consumer
Ada and pressure registers in the attention kernel. This is the only
prefill component whose cost scales with ctx × per-width unpack cost;
the ordering 2b≈3b > 4b (−30%, same fallback path, cheap unpack) ≫ 5b
matches. The same 64-bit pattern exists in the gather kernel's 5b branch
(`kv_manifold.cu`, `kv_gather_manifold_kernel`) — decode-side, less
critical, fix opportunistically.

## Reference implementation (hipfire, for the unpack technique)

A clone is at `/tmp/hipfire-beta` (warpfront/hipfire `beta`). Their
rotated-KV tiers (fwht2/3/4 + lloyd2/3/4 V) use dedicated tile-batched
flash-attention kernels (`kernels/src/attention_flash_fwht3_tile.hip`)
with all-32-bit unpacks — `(packed >> (i*3)) & 7` on a 32-bit word
(:88–94, :224–225). They have **no 5-bit KV mode** (`fwht5` was removed;
only a negative admission test remains), so there's no upstream 5-bit
unpack to copy — but their 32-bit discipline and the tile-batched
prompt-attention structure are the reference. Note their prefill tiles
for rotated tiers also bypass the fused WMMA path (q8-gated), i.e. a
dedicated prompt-attention kernel per tier is the accepted shape there.

## Work items

1. **Confirm with a profile** before optimizing: `nsys` (or the engine's
   existing `pf_step` marks in prefill) on the 42k repro — verify the
   time is in `qsa_decode_attn_batch`'s 5b instantiation
   (`load8_mf5` inlined), and check whether append/`manifold_store_warp`
   5b or the flush kernels show up at all. If the profile points
   elsewhere, follow it and update this handover's conclusion.
2. **32-bit funnel unpack in `load8_mf5`**: replace the u64 compose +
   per-element 64-bit shifts with two overlapping u32 loads from
   `blk->qs + g*5` (e.g. u32 at +0 and +1/+2) and 32-bit shifts, or
   `__byte_perm`-based extraction; elems 0–5 from the low word,
   elem 6 straddling, elem 7 from the high word. Mirror in the SYCL
   tree (`engine/sycl/src/kernels/cuda/qsa_decode_attn.cu` mirror —
   previous ManifoldKV fixes touched both trees; check whether the
   5b load8 exists there). Apply the same treatment to the gather
   kernel's 5b branch if trivially safe.
3. **Stretch (scope decision, not required)**: a fused prompt-attention
   kernel for manifold (the q4_0 path's `qsa_prompt_attn_batch` shape),
   which would also lift 4b's −30%. Only if (2) lands <2000 tok/s.
4. **Regression tests**: existing `kv_manifold_parity` covers gather
   bit-exactness for 5b — must stay green; add/extend a prefill
   smoke asserting 5b 42k-class prefill ≥2000 tok/s on an idle 4090
   (mark it machine-gated like other perf tests if the harness has
   no timing-assert convention).

## Acceptance criteria

- 5b 42,663-token prefill: ≥2000 tok/s (from 522), same output
  (greedy text unchanged vs pre-fix on a short prompt set).
- Decode unchanged: solo short-ctx 59–65 tok/s class, decode@42k
  ~44 tok/s class (within noise of pre-fix).
- 2b/3b/4b prefill/decode numbers unchanged (±5%); q4_0 untouched paths
  byte-identical in behavior.
- `kv_manifold_parity` + CPU manifold test pass; conversation/batch
  tests unaffected (`terminal/tools/batch_test.py` if present run it).
- Fix committed in mf-rebase (and mirrored per team convention);
  SYCL mirror compiled or explicitly noted as uncompiled with reason
  (no SYCL compiler on themis — same caveat as the staging fix).

## Context

ManifoldKV (DC+gate+tail[+CS]) quality/size: 5b KL 0.04225 @688 B/cell
(best), 4b 0.05173 @560, 3b 0.05861 @432, q4_0 0.07282 @576 (top-1024 KL).
5b is currently unusable for long prompts despite best KL — that's the
motivation. Two llama-swap profiles were installed 2026-12-09
(`strata-iq4xs-mf4b-2x512k`, `strata-iq4xs-mf3b-4x512k`); 5b is in neither,
so this is not on the critical path — correctness of the fix matters
more than speed of landing. Full measurement history:
`llm-intel-compare/docs/themis-flashnext-context-sessions-estimate.md`.
