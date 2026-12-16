# Turing build notes (sm_75: Quadro RTX 6000 / RTX 2xxx)

These commits bring the homelab's Turing (sm_75) support to this fork: the
two q4_lite prefill patches from our private Strata builds (gitea
strata-local), applied onto upstream main. The same patches also live on
the `turing` branch, stacked on our 0.1.77.99 main build - there the
patched files are byte-identical to the patch bases, so they apply
cleanly; on this branch they were 3-way merged onto the 0.1.82 generation.

## What changed

### 1. kqd fused prefill for Qwen4 UD-Q4_K_XL (gitea source 73c4ef0)
- File: engine/src/prefill/moe_fused_iq.cu
- On sm_75 the fused expert path set up the K-quant gate/up and Q5_1/Q8_0
  downs but never d.kqd, so Qwen4 UD-Q4_K_XL's Q4_K/Q5_K gate-up with a
  Q5_K/Q6_K down fell back to the int8 dp4a kernels.
- Fix: set up the two 128-row (WW 2) down instances in the Turing branch and
  set d.kqd/occ_kqd5/6, gated by STRATA_PF_FUSED_KQD (as on sm_80+); let the
  kKqDownGeo condition take the pair on Turing when d.kqd is set; extend
  t75_pair_ok so experts_native's Turing missing-instance guard accepts the
  same pair instead of exit(1).
- Merge note: applied to the current upstream file cleanly - upstream
  already carries the sm_80+ kqd work; these commits add the sm_75 pieces.

### 2. GDN tensor-core path for sm_75 (gitea source 6deae40)
- Files: engine/src/prefill/gdn_tc.cuh (+223), engine/src/prefill/kernels.cu (+57),
  engine/tests/gdn_tc_sm75_check.cu (new, +292)
- Env gates: STRATA_GDN_TC=1, STRATA_GDN_TC75=1
- The sm_75 scan (gdn_tc_scan_sm75_kernel) runs every m16n8k16 as two
  m16n8k8 with a single-buffered 50 KiB shared-memory plan
  (kTcScanSmemSm75). It is a NEW path and ships OFF: STRATA_GDN_TC75=0 or
  unset falls through to the serial recurrence. Selected on raw compute
  capability 7.5 only (a device pass built for sm_75), never through
  STRATA_EMULATE_CC; the kernel body compiles only for __CUDA_ARCH__ == 750.
- Merge note: the patches were written against the 0.1.77-generation files;
  upstream main restructured gdn_tc.cuh/kernels.cu, so each file had one
  conflict hunk, resolved keep-both: upstream's compact NP=1 SMEM plan and
  ANY_SMS guard on one side, the sm_75 plan and sm_75 dispatch on the other.
  The committed diff is identical to the original patch (569 insertions,
  3 deletions across the three files).
- Original build: /root/build/strata-q077-gdn on 2026-12-12 (base 84b1e8307
  + qwen4-kqd r1 patch 9c1e3f71, written via OpenCode/DeepSeek).

## Measured (Quadro RTX 6000, Qwen4-35B-A3B UD-Q4_K_XL)

| metric        | stock Strata | this Turing build |
|---------------|--------------|-------------------|
| decode        | ~100 t/s     | ~115-125 t/s      |
| prefill 80k   | ~2000 t/s    | ~2600 t/s         |

~20-40% prefill increase on Turing 2xxx and Quadros; stock q4_lite measured
~18% slower prefill on Turing.

## Deployment / build notes
- Runs live as Strata component 0.1.79.1 on the two Quadro RTX 6000 Qwen4
  servers (:8081/:8082), outranking stock q4_lite 0.1.79.
- nvcc -arch=sm_75 for the Quadros (sm_89 for Huihui).
- sm_75 context: no BF16 MMA; 122 KB smem needs sm_80+. The gdn_chunk kkt
  invalid-argument issue on sm_75 has the env workaround STRATA_Q4_NO_CHUNK=1
  (or --chunk 32) in the 0.1.77 generation.

Original patch authorship: qwen4-kqd executor / Claude (CT102 builds); GDN
work via OpenCode/DeepSeek. Applied to the fork's main and documented by
Mk1, 2026-12-16.
