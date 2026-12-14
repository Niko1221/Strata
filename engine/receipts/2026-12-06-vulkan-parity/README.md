# Vulkan backend parity + first matched benchmarks (Apple M1 Max / asahi Borealis)

Date: 2026-12-06. Host: jw16 (MacBook Pro M1 Max, Asahi Linux, Mesa 26.3.0-devel Borealis).
Model: Inkling-2-Mini-SQ-15.strata (13.36 GiB, SQ-15). Binary: strata-inkling, STRATA_ENABLE_VULKAN=ON.

## The parity bug (found + fixed)

`vkCmdDispatchIndirect` grids raced: the per-dispatch memory barrier only
synchronized COMPUTE_SHADER stage + SHADER_READ/WRITE access. The MoE
kernels (`ink_moe_gu_situ`, `ink_moe_dn`) read their dispatch counts from
`b_moe_meta` in the DRAW_INDIRECT stage — outside the barrier's scope —
so in the single-command-buffer graph they consumed stale/zero grids and
the MoE contribution silently vanished every visit. Per-dispatch
submit-and-wait (debug path) hid the race completely: trunk `cur` and
`h_norm` verified corr=1.0000 across all 48 visits, and logits verified
bit-equivalent against a numpy S6 decode of the raw unembed — all while
the production path was wrong.

Fix: `dstStageMask |= DRAW_INDIRECT`, `dstAccessMask |= INDIRECT_COMMAND_READ`.

## Verification

  $ ./strata-inkling --kld-eval /tmp/ref8.bin --native ~/.strata/Inkling-2-Mini-SQ-15.strata
  [kld-eval] n=7 | Mean KLD=0.001192 | Top-1=100.00% | PPL=84.573 | refPPL=88.501 | dNLL=-0.04539

  $ ./strata-inkling --dump-ref /tmp/vl3.bin ... --prompt-ids 1
  vk vs cpu logits: max|d|=0.1020  rms=0.0215  corr=1.0000  top-5 identical

## Matched benchmarks (plain decode, no drafter)

  $ ./strata-inkling --bench --native ~/.strata/Inkling-2-Mini-SQ-15.strata
  prompt=64  gen=32 | prefill=79.0 ppts  | decode=20.7 tps

  $ ./strata-inkling --bench --native ~/.strata/Inkling-2-Mini-SQ-15.strata --prompt-len 2048 --gen 64
  prompt=2048 gen=64 | prefill=42.3 ppts (48.4s) | decode=13.7 tps

vs references: RTX 5060 Ti CUDA 168.2 tps, DGX Spark GB10 122.9 tps
(same --bench harness). asahi port is unoptimized MVP kernels; MoE
expert path is the main cost.

## Caveats / environment

- `STRATA_VK_DEVICE=1` selects asahi (device 0 = Intel Arc Pro B60 on this box).
- Borealis lacks VK_EXT_external_memory_host: model weights load via
  staged alloc+copy (2s load), not zero-copy mmap. B60 supports the ext.
- jw16 rebooted several times during the session (GPU-hang suspicion).
- MTP K=2 (DSpark) not yet ported: ~20 dspark_* kernels still Metal-only.
- Earlier 37.6 tps bench was measured on the broken (racing) pipeline —
  MoE grids read as zero, skipping expert work. Not a regression.
