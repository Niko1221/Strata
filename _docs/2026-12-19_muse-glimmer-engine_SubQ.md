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
- No GPU kernels for the family: `forward.hpp` is CPU-only.  `strata.exe`'s main entry
  (`engine/src/program/generate.cpp`, owned by another agent) does not dispatch to the family;
  the runner is the separate `strata-muse-glimmer` executable.
- The terminal lists the family as unavailable (no serving path); `install_plan` refuses it with
  a plain ToolError rather than offering an install.
- The engine build configured with CUDA 13.5 / sm_86;120, but no CUDA source exists for this
  family, so no nvcc compile was exercised by this module.

## 次の推奨アクション (Next)

1. Wire `strata::muse_glimmer::run` into `generate.cpp`'s family dispatch (its owner).
2. Run the real IQ2_XXS file on a machine with ~24 GB free memory; compare a few logits with a
   llama.cpp-style reference to settle the interpretation points above.
3. Add the CUDA kernels (attention with the window mask, quantized GEMV) on the family's path.
4. Turn on the catalog entry (`available`) once a serving path is distributed.
