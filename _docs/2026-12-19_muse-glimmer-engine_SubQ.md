# Muse-Glimmer 1.5 30B: engine family support (layout, guard, CPU reference forward, tests, catalog)

Date: 2026-12-19 · Implemented by: SubQ (SubQ Savant 1.4) · Worktree: `.worktrees/hakua-0127-release` (branch `main-merge`)

## 概要 (Summary)

Muse-Glimmer 1.5 30B (AtomicChat's GGUF quant of meta-models/Muse-Glimmer-1.5-30B, GGUF
architecture `muse-glimmer`) is now a recognised Strata model family: the GGUF reader's
architecture guard checks its metadata, `core::geometry_from_gguf` reads its geometry, the layout
table names its published tensor set (verified against the real header's 731-tensor directory),
and a new CPU reference forward (`engine/src/muse_glimmer/forward.hpp`) implements the block
(attention with the 3 sliding : 1 full pattern, GQA 32/2 x 128, q/k RMSNorm, RoPE 500000, output
gate, sandwich post-norms, SwiGLU) and the head (softcap 20, logit scale).  The terminal catalog
lists the family as recognised but not servable yet.

## 背景・要求 (Background / request)

Owner request: add engine support for the Muse-Glimmer 1.5 30B GGUF family from verified
metadata (a Range-request header dump) and the real tensor directory.  The real model is ~21 GB
and H: had ~2 GB free, so a real-model run is not part of this round.

## 前提・判断 (Assumptions / decisions)

- The tensor names are the published IQ2_XXS header's.  Per layer: `attn_gate`, `attn_k`,
  `attn_k_norm`, `attn_norm`, `attn_output`, `attn_q`, `attn_q_norm`, `attn_v`, `ffn_down`,
  `ffn_gate`, `ffn_norm`, `ffn_up`, `post_attention_norm`, `post_ffw_norm`; global: `output`,
  `output_norm`, `token_embd` (3 + 52 x 14 = 731).
- The sliding-window pattern `[True, True, True, False]` x 13 is read with the existing interval
  rule: `qsa_interval = 4`, full attention on layers 3, 7, ..., 51 (`core::is_qsa_layer`).  The
  guard refuses a file whose explicit pattern disagrees.  `attention.sliding_window` is kept by
  the forward's own `Config`, not added to the shared `ModelGeometry`.
- Where the file does not pin a detail, the forward names the choice in its header comment and
  follows the engine's other GGUF paths: half-split RoPE (llama.cpp NORM style) over the whole
  head_dim, sigmoid output gate, post-norms on the sublayer OUTPUT before the residual add
  (Gemma-2 sandwich, the same reading as hy4flash's `post_attention_norm` / `post_ffw_norm`),
  SwiGLU `down(silu(gate) * up)`, `1/sqrt(head_dim)` softmax scale, and the head's
  `tanh(logits/20)*20` before `* logit_scale`.
- Shared headers get additive changes only (`model_family.hpp`, `gguf_reader.hpp`,
  `family_layout.hpp`); files owned by other agents were read, never edited.

## 変更対象ファイル (Files changed)

- `engine/include/strata/artifact/model_family.hpp`: `ModelFamily::MuseGlimmer` (enum, arch
  round trip `muse-glimmer`, title "Muse-Glimmer 1.5 30B", the honest "own module, not
  dispatched here" refusal).  `model_family_runs` is unchanged.
- `engine/include/strata/artifact/gguf_reader.hpp`: `check_architecture_muse_glimmer` (required
  keys, positive widths, key == value length, window within the context, and the 3 sliding : 1
  full pattern - booleans or integers) and one dispatch line in `check_architecture`.
- `engine/include/strata/core/family_layout.hpp`: the geometry branch (interval 4, FFN width,
  rms eps, dense MoE fields), the layer and global tables, the complete-table flag, and the
  trailing-1 (4-D) shape tolerance shared with NemoChonk.
- `engine/src/muse_glimmer/forward.hpp` (new): `Mat` / `WeightSource` / `Config`,
  `config_from_gguf`, `full_attention_layer`, `attends` (the window mask), and the `Model`
  decode forward.
- `engine/src/muse_glimmer/muse_glimmer_main.cpp` (new): the GGUF-backed runner (on-demand row
  dequant, greedy decode, `--dump-logits`).
- `engine/src/muse_glimmer/muse_glimmer_cli.cpp` (new): the `strata-muse-glimmer` executable.
- `engine/tests/muse_glimmer/muse_glimmer_test.cpp` (new): its own synthetic GGUF writer
  (boolean metadata arrays included), the published metadata, the layout checks, the mask, and
  the forward checks.
- `engine/CMakeLists.txt`: one appended block (`STRATA_BUILD_MUSE_GLIMMER`, the
  `strata_muse_glimmer` library, the `strata-muse-glimmer` executable, the `muse_glimmer_test`
  target); no existing line removed or reordered.
- `terminal/strata_control/muse_glimmer_family.py` (new): the family's catalog constants.
- `terminal/strata_control/models.py`: `MUSE_GLIMMER_ARCH`, `SUPPORTED_ARCHITECTURES`, and the
  `muse_glimmer_files` import preview.
- `terminal/setup.py`: `MUSE_GLIMMER_FAMILIES` and its wiring (choices, menu, refusal).
- `terminal/strata_cli/launch/catalog.py`, `terminal/tools/strata_mcp.py`: the family in the
  launch/catalog tables.
- `app/host/src/lib/native-catalog.ts`: the `muse-glimmer` display group.

## 実行コマンド (Commands run)

```
cmake -S engine -B H:\Strata\muse-glimmer-build -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
      -DCMAKE_CUDA_ARCHITECTURES="86;120" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON
      -DSTRATA_GEOMETRY=flash_next -DSTRATA_WERROR=OFF
ninja -C H:\Strata\muse-glimmer-build -j 5 muse_glimmer_test model_family_test strata-muse-glimmer
set MUSE_GLIMMER_GGUF_HEAD=C:\Users\downl\AppData\Local\Temp\opencode\muse-glimmer-iq2xxs-head.gguf && muse_glimmer_test
python -m pytest terminal/tests/terminal/test_launch.py terminal/tests/terminal/test_models.py
python -m pytest terminal/tests/terminal/test_model_scan.py test_models_explain.py test_model_folder_case.py test_qwen4_35b_family.py
python -m pytest terminal/tools/test_strata_mcp.py
node --test app/host/tests/languages-and-catalog.test.mjs
npx tsc --noEmit (app/host)
```

## テスト・検証結果 (Validation)

- `muse_glimmer_test`: 27 checks, ALL PASSED.  Includes: the published metadata parses (52
  layers, hidden 6656, 32/2 x 128, FFN 19968, interval 4, rms 1e-5, vocab 202048); the real
  header's 731 tensors match the table by name and shape; a complete tiny file passes, padded
  shapes pass, a wrong shape / missing tensor / unnamed tensor are refused; a missing pattern
  key and a wrong pattern are refused; the window mask; the forward runs (finite, deterministic,
  causal); window 2 vs 1000 and rope 500000 vs 10000 change the answer; the head against a hand
  computation; a missing forward tensor is refused by name.
- `model_family_test`, `gguf_reader_test`, `gguf_geometry_test`: ALL PASSED (the existing
  families are unchanged by the shared-header additions).
- `strata-muse-glimmer --model <tiny> --tokens 3,1,4 --n 3`: `gen: 6 6 7`, exit 0 (the runner
  reads a real file end to end).
- Terminal: `test_launch.py` + `test_models.py` 151 passed, 1 skipped (POSIX modes);
  `test_model_scan.py` + `test_models_explain.py` + `test_model_folder_case.py` +
  `test_qwen4_35b_family.py` 48 passed; `test_strata_mcp.py` 63 passed, 2 skipped, 7 failed -
  the same 7 tests fail on a pristine `git archive HEAD` copy in temp, so they are pre-existing
  on `main-merge` (the NemoChonk commit records 2 pre-existing failures in this area too).
- Host: 11 catalog tests pass; `tsc --noEmit` exit 0.

## 残留リスク (Residual risks / not verified)

- **The real 21 GB model was not run** (H: had ~2 GB free, the task said it is not expected this
  round).  The forward is a CPU reference, checked on a tiny synthetic model only; its answer
  quality on the real weights is unverified.
- The block details the header does not pin (RoPE pairing, gate activation, post-norm
  placement, softcap/scale order) are documented interpretations, tested as implemented, not
  against the reference model.
- `strata.exe`'s main entry (`engine/src/program/generate.cpp`, owned by another agent) does not
  dispatch to the family; the runner is the separate `strata-muse-glimmer` executable (its CUDA
  path included, selected by --device/--gpus).
- The terminal lists the family as unavailable (no serving path); `install_plan` refuses it with
  a plain ToolError rather than offering an install.
- The engine build configured with CUDA 13.5 / sm_86;120, but no CUDA source exists for this
  family, so no nvcc compile was exercised by this module.

## 次の推奨アクション (Next)

1. Wire `strata::muse_glimmer::run` into `generate.cpp`'s family dispatch (its owner).
2. Run the real IQ2_XXS file on a machine with ~24 GB free memory; compare a few logits with a
   llama.cpp-style reference to settle the interpretation points above.
3. Add quantized GEMV kernels (the real file's rows are dequantized on the host today).
4. Turn on the catalog entry (`available`) once a serving path is distributed.


## Follow-up (same day): the Muse-Glimmer CUDA forward

Owner follow-up: the CUDA 13.5 / C++20 implementation was missing.  Added, in this agent's own area only:

- `engine/src/muse_glimmer/muse_glimmer_gpu.cu` (new): the CUDA forward.  Kernels: `k_rms_norm`
  (line 68), `k_gemv` (80), `k_rope` (91, the same half-split formula as the CPU reference, the angle
  in double), `k_attention` (111, one warp a query head, GQA, online softmax, causal over
  [lo, pos] where lo is the window's first position on a sliding layer and 0 on a full one),
  `k_gate_sigmoid_mul` (152), `k_swiglu` (158), `k_add` (163), `k_head_finalize` (168, softcap 20 then
  logit_scale); `class CudaModel` (178), `cuda_devices` (401), `make_cuda_model` (424).
- `engine/src/muse_glimmer/muse_glimmer_cuda.hpp` (new): the CudaDevice list and the factory,
  under `STRATA_HAVE_MUSE_GLIMMER_CUDA`.
- `engine/src/muse_glimmer/forward.hpp`: the `Runner` interface (the CPU `Model` and the CUDA
  model share it).
- `engine/src/muse_glimmer/muse_glimmer_main.cpp`: `--device` / `--gpus` (the CUDA device, 0 first)
  and `--list-devices`; the CPU reference stays the default.
- `engine/tests/muse_glimmer/muse_glimmer_test.cpp`: per-card parity against the CPU reference
  (STRATA_MUSE_GLIMMER_DEVICE selects one card; the worst relative logit difference is printed per
  card) and a determinism check per card.
- `engine/CMakeLists.txt`: inside the family's own appended block, `strata_muse_glimmer_cuda`
  (`CUDA_STANDARD 20`, never in the HIP gfx906 configuration), linked to the runner and the test.
  Nothing of another agent's block was changed.

Validation, configured with `CMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe`,
`CMAKE_CUDA_ARCHITECTURES=86;120`, Ninja, `-j 5`, in `H:\Strata\muse-glimmer-build`:

- `muse_glimmer_test`: 32 checks, ALL PASSED (27 CPU + 5 CUDA).  Parity over 7 tokens on the tiny model:
  RTX 5060 Ti (device 0, sm_120) worst relative logit difference **2.74e-09**; RTX 3080 (device 1,
  sm_86) **2.79e-09**; each card deterministic.  With STRATA_MUSE_GLIMMER_DEVICE=1: 30 checks, only
  device 1, ALL PASSED.
- `strata-muse-glimmer --model <tiny> --tokens 3,1,4 --n 3` gives `gen: 6 6 7` on the CPU and on
  both `--device 0` and `--gpus 1`; `--list-devices` prints both cards (sm_120, sm_86).
- The .cu compiles for both sm_86 and sm_120 with nvcc 13.5 (warnings only: C4244 int64->int in the
  launch arguments, C4819 from CUDA's own headers).

Not verified: the real 21 GB model (a card-path weight is materialized as F32, so this CUDA path is for
smaller models until quantized kernels exist); no real-model logits were compared.


## Follow-up 2 (same day): quantized GEMV on the Muse-Glimmer CUDA path

Owner follow-up: a real quantized model must not be widened to F32 on the card.  The CUDA path now keeps a
weight matrix as its GGUF blocks when the file has a raw view and the engine's `iq_mmvq` takes the type:

- `engine/src/muse_glimmer/muse_glimmer_gpu.cu`: `GpuMat` (line 58, F32 values or raw blocks); `gemv`
  (364: the F32 `k_gemv` for F32 weights, else `quantize_q8_1_rows` at 369 then
  `strata::kernels::iq_mmvq` at 370); `upload_mat` (382) keeps the blocks and refuses an unsupported type by
  name; `upload_embedding` (412) keeps the table quantized for `iq_embed_rows` (271) when the type and width
  fit it.  The activation q8_1 buffer is the widest quantized row.
- `engine/src/muse_glimmer/forward.hpp`: `Mat` gained the optional raw view (`raw`, `raw_type`,
  `raw_row_bytes`); `engine/src/muse_glimmer/muse_glimmer_main.cpp` fills it from the GGUF.
- `engine/tests/muse_glimmer/muse_glimmer_test.cpp`: hand-written Q8_0 and Q5_K encoders, a 256-wide tiny
  fixture (Q8_0 attn_q / ffn_down / embedding, Q5_K ffn_gate / ffn_up / output, the rest F32), the file's
  layout check, and per-card parity of the GPU blocks against the CPU's dequantized reference;
  `--emit-model-q` writes it for the runner.
- `engine/CMakeLists.txt` (the family's own block): `strata_muse_glimmer_cuda` links `strata_kernels` and
  the GPU runtime; `muse_glimmer_test` links `strata_quant` (the CPU view of the blocks).

What `iq_mmvq` covers (STRATA_MMVQ_FMTS in iq_kernels.cu): IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL/XS,
Q2_0, Q2_K, Q3_K, Q4_K, **Q5_K**, Q5_1, Q5_0, Q4_0, Q4_1, **Q8_0**, MXFP4, NVFP4, the trellis types.  **BF16
(30), F16 (1) and Q6_K (14) are not covered** (embedding only in the engine): a matrix of those is refused
with a clear message and the CPU reference runs it.

Validation (same pinned build):

- `muse_glimmer_test`: **36 checks, ALL PASSED** (27 CPU, 5 CUDA F32, 4 quantized); 33 with
  STRATA_MUSE_GLIMMER_DEVICE=0.
- Quantized parity (Q8_0 / Q5_K, 5 tokens, against the CPU's dequantized reference): RTX 5060 Ti
  (device 0, sm_120) and RTX 3080 (device 1, sm_86) both **worst relative logit difference 0.00303**
  (tolerance 5e-2: the q8_1 activation is 8-bit; the F32 path stays at 2.7e-9).
- The runner on the quantized tiny file (`--emit-model-q`): `gen: 250 147` from the CPU and from
  `--device 0` and `--device 1`.

Not verified: the real Muse-Glimmer Q5_K_M (H:\Strata\models\muse-glimmer-q5km holds only a .cache, no
complete .gguf): no real-model run.  The blocks are materialized whole on the card, so a ~20 GB file still
does not fit a 16 GB card's weights alone; the quantized path removes the 4x F32 widening, not the size.


## Follow-up 3 (same day): tiered placement for the Muse-Glimmer runner

Owner follow-up: the real Q5_K_M (~20 GB) does not fit the 16 GB card even quantized, so the runner
needs tiered placement.  Opt-in; the default path is unchanged.

- `engine/src/muse_glimmer/placement.hpp` (new): the planner.  `Tier` (VRAM / RAM pinned / RAM / NVMe),
  `tier_ms_per_gib` (52) with the same bandwidth anchors as the NemoChonk cost model (PCIe 25 GB/s,
  NVMe 6 GB/s, pageable 1.5x), `TierBudget` (72), `plan_matrix_placement` (100: largest first, cheapest
  tier with room, deterministic), `placement_table` (143).
- `engine/src/muse_glimmer/muse_glimmer_gpu.cu`: `plan` (434, a fixpoint so the two staging slots come
  out of the weights' VRAM), `prefetch` (480), `use` (501), `done` (512), the NVMe spill file with a
  64-bit seek index (`spill_write` 565, `spill_read` 589), `make_tiered` (604: resident, a pinned /
  pageable host copy, or a spill range) and `gemv` (670: the F32 kernel or `iq_mmvq`).  Two staging
  slots, the copies on their own non-blocking stream one tensor ahead of the compute, double-buffered
  with events.  The embedding streams too (`iq_embed_rows`).
- `engine/src/muse_glimmer/muse_glimmer_main.cpp`: `--vram-budget-mib`, `--reserve-mib`,
  `--ram-budget-mib` (a quarter pinned, the rest pageable), `--nvme-dir`, `--print-placement` (the
  table, then exit 0 without serving).
- `engine/tests/muse_glimmer/muse_glimmer_test.cpp`: the planner checks (no budget = all resident,
  the tier fill order, the totals and price, determinism, the no-room plan), the 20 GB table, and a
  tiered parity run (VRAM 0, RAM 1 MiB, NVMe spill) per card.

A race was found and fixed on the way: the pinned read buffer was shared by both staging slots, so a
second NVMe prefetch could overwrite it under the first DMA (nondeterministic logits on the faster
card).  Each slot has its own read buffer and a DMA-done event now.

The decision table of the synthetic 20 GB model (the published geometry's matrices at Q5_K's block
size, 12 GiB VRAM / 2 GiB pinned / 16 GiB RAM / 100 GiB NVMe), printed by the test:

```
tier        matrices       bytes   ms/GiB   ms/token
VRAM            304   12.00 GiB     0.00       0.00
RAM pinned      115    2.00 GiB    40.00      80.00
RAM             312    3.83 GiB    60.00     230.10
NVMe              0         0 B   166.67       0.00
total                      17.83 GiB                310.10
```

Validation (same pinned build):

- `muse_glimmer_test`: **48 checks, ALL PASSED** (27 CPU, 5 CUDA F32, 4 quantized, 6 planner, 6 tiered).
- Tiered parity (VRAM 0, RAM 1 MiB, NVMe spill; Q8_0 / Q5_K fixture): RTX 5060 Ti (device 0, sm_120)
  and RTX 3080 (device 1, sm_86) both **worst relative logit difference 0.00303**, stable over repeated
  runs (the q8_1 activation's error, the same as the resident quantized path).
- `strata-muse-glimmer --print-placement ...` prints the table and exits 0 without serving.
- The runner on the quantized tiny file with the placement flags: `gen: 250 147` on the CPU and on
  both `--device 0` and `--device 1`.

Not verified: the real Muse-Glimmer Q5_K_M (H:\Strata\models\muse-glimmer-q5km holds only a .cache,
no complete .gguf): no real-model run.  The tiered path is exactness-checked on the tiny fixture only.


## Follow-up 4 (same day): serve mode, the tier protocol doc, and the Q4_K divergence

- `--serve` added to the Muse runner (`muse_glimmer_main.cpp`, the `Serve` struct): the same line
  protocol as the NemoChonk runner - `READY <ctx> stop`, `GEN <max_new> [key=value ...] <ids>` answered
  with `PP <done> <total> <ms> <tok/s>`, `T <id>` and a final `DONE ...` line, `STOP` cancels.  No Muse
  dialect exists in terminal/serve yet (checked read-only), so the engine side is what is implemented.
- The tiered-execution protocol is written down in
  `_docs/2026-12-19_muse-glimmer-tier-protocol_SubQ.md`.
- The Q4_K divergence (CPU `gen: 15 198 27 157938` against CUDA `gen: 19427 ...` from the owner's
  report): the checks so far, on `Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf` (14.61 GB, all 418
  matrices Q4_K, 313 F32 norms):
  * the CPU and GPU Q4_K dequantization is bit-identical (`--dequant-check`: worst relative
    difference exactly 0 on attn_q, attn_k, ffn_down, a layer-25 matrix and output);
  * the GPU's q8_1 activation + iq_mmvq against the CPU's exact dequant dot (`--dot-check`): worst
    relative difference 2.5e-4 .. 3.7e-4 on layer matrices, 3.1e-3 on output.weight - the arithmetic
    difference the documented tolerance covers, per matrix, 731 matrices a token;
  * the CPU logits after the prompt 3,1,4 have a top-2 gap of 0.0307 (0.8% relative) and #3 only
    0.0019 behind #2: a ~1% logits difference flips that order, so a greedy flip alone is not evidence
    of a bug.
  Awaiting: per-card determinism (device 0 twice) and the CPU/CUDA logits dumps of the same prompt.


## Follow-up 5 (same day): MoE support for the expertified Muse builds

Owner follow-up: the expertifier produces a MoE-4 Muse model, so the forward must run it.

- `engine/include/strata/core/family_layout.hpp`: the geometry branch keeps the expert fields when the
  file carries `expert_count` (top-k from `expert_used_count`, default 1; the expert width from
  `expert_feed_forward_length`, else `feed_forward_length`); the layer table names the router
  (`ffn_gate_inp.weight`) and the routed experts (`ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`); a
  new `optional_layer_tensors` names `exp_probs_b.bias`, which `check_gguf_layout` accepts present (shape
  checked) or absent.
- `engine/src/muse_glimmer/forward.hpp`: `Routing` / `route_token` (softmax over the router logits plus
  the bias, top-k, renormalized, stable ties by the lower expert id), shared by both backends; the MoE FFN
  combines each selected expert's SwiGLU in a **double accumulator**, so the exact 1/E-uniform case with
  identical experts is the dense path bit for bit.
- `engine/src/muse_glimmer/muse_glimmer_gpu.cu`: the router gemv, the host-side selection through
  `route_token`, gate/up held staged while every selected expert runs (each tensor once a token, the
  prefetch order's invariant), `gemv_rows` (a row range of one tensor through `k_gemv` or `iq_mmvq`), and
  the double combine on the card (`k_moe_combine` / `k_moe_finalize`).
- Tests: `route_token` (uniform 1/E, top-1, ties), MoE-4 dense equality (bit for bit), the MoE file's
  layout with and without the optional bias, CUDA MoE-4 parity (1.86e-09 on the RTX 5060 Ti, 1.63e-09 on
  the RTX 3080), and top-1 routing on a 2-expert fixture (the biased router's expert, bit for bit).

`muse_glimmer_test`: **57 checks, ALL PASSED** (the 48 before plus 9 MoE ones).


## Follow-up 6 (same day): the Q4_K divergence - a staging race, found and fixed

The report of a first-token flip between the CPU reference and the tiered CUDA path led to these checks
on `Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf` (14.61 GB, 418 Q4_K matrices, 313 F32 norms):

- Dequantization agreed bit for bit (the new `--dequant-check`: worst relative difference exactly 0).
- The arithmetic difference of the q8_1 activation path was measured (`--dot-check`): 2.5e-4 .. 3.7e-4
  a matrix, 3.1e-3 on `output.weight`.
- But three identical requests in one serve session gave three different tokens on device 0
  (39719, 177128, 165959) - nondeterminism, not just arithmetic. With `STRATA_MUSE_GLIMMER_STAGE_SYNC`
  (serialized staging) they agreed, and with everything resident they agreed AND matched the CPU's
  top token. The resident path was correct; the streaming path was not.

The cause, found with the new stage verification and the per-layer dump: `prefetch_next` could run
ahead of the use cursor when the tensors in between were resident, and `prefetch` picked its slot by
blind alternation - so a slot holding a prefetched-but-unused tensor was overwritten (the slot matched
its source right after the copy and ~95% of its bytes differed at use, spanning every streamed
attention matrix).

The fix (`engine/src/muse_glimmer/muse_glimmer_gpu.cu`): per-slot occupants. A slot is reused only
when its occupant has been used and done, and the prefetch is deferred (cursor unmoved) while both
slots hold unconsumed tensors. Both hand-off edges are host waits.

After the fix, three identical requests give `T 198` on the RTX 5060 Ti AND on the RTX 3080, and 198 is
the CPU reference's top token for the same prompt. The remaining CPU/CUDA spread is arithmetic and
symmetric: median |logit difference| 0.089 GPU-vs-CPU against 0.035 GPU-vs-GPU, top-1 the same on all
three, 8/10 of the top-10 shared - the q8_1 activation error and each architecture's kernel order
amplified by the model, not a data bug.

Diagnostics added and kept (documented in the tier protocol doc): `STRATA_MUSE_GLIMMER_VERIFY_STAGE`,
`STRATA_MUSE_GLIMMER_DUMP`, `STRATA_MUSE_GLIMMER_STAGE_SYNC`.


## Follow-up 7 (same day): slot exhaustion on the real MoE-4 model

The MoE-4 serve run hit `no staging slot for blk.26.attn_v.weight`: the occupant rule protected
prefetched tensors but could still starve a use. Reproduced in a model of the slot protocol (500 of
500 random resident/streamed patterns failed) and the cause is a cursor inversion: a prefetch is
deferred (both slots full), a later use prefetches its own tensor directly, and the cursor - still
on the older entry - later re-prefetches already-used tensors, filling both slots with stale work.

Fixed in `engine/src/muse_glimmer/muse_glimmer_gpu.cu`: every tensor carries its use-order index,
`prefetch_next` skips anything at or behind the last use (`use_seen_`), and if a use ever finds both
slots taken it cancels the farthest not-yet-used occupant (it prefetches again at its own use) - it
never cancels a tensor already used, and only reports the truly impossible state.  The same model
now fails 0 of 500 patterns.

Test hook `STRATA_MUSE_GLIMMER_TEST_OCCUPY=1` (the runner's diagnostic): both slots are made to look
occupied by not-yet-used tensors, so every streamed use takes the cancel path; the tiered fixture's
logits must not change.  `muse_glimmer_test`: **59 checks, ALL PASSED** (57 + the forced
slot-exhaustion check on both cards).
