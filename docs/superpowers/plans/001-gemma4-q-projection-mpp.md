# Gemma4 Q-Projection MPP Integration Plan

> **依據報告**：[001-gemma4-metal-validation.md](../../../reports/001-gemma4-metal-validation.md)

**Goal:** Route only eligible Gemma4 prompt Q projections through the existing Metal dense-MM kernels and improve canonical 512/512 parity without changing decode or other projections.

**Architecture:** The CLI marks each native prompt chunk according to the corresponding canonical oracle batch (512 tokens; dense-MM is selected only when that batch has more than 8 tokens). `Gemma4MetalEngine` uses `act_f16`, dtype-specific `dq_f16`, and `gemm_f16` for `attn_q` only. The existing 32-token chunking, Q norm/RoPE, K/V, attention, MoE, and decode GEMV remain unchanged.

**Tech Stack:** C++20, Metal / MetalPerformancePrimitives, existing `dense_mm.metal`, `check_gemma4.py`.

**Spec:** [Approved Q-only integration design and row-probe evidence](../../../reports/001-gemma4-metal-validation.md#numerical-acceptance)

## Global Constraints

- Canonical oracle remains `n_batch=512`, `n_ubatch=512`; acceptance limits are unchanged.
- Use dense-MM only for prompt chunks belonging to a canonical batch with more than 8 tokens; decode and batches of 8 or fewer continue using GEMV.
- Change only `attn_q`; do not broaden into K/V, other projections, or layer-major batching.
- Reuse bounded scratch; do not cache a second half-precision copy of all Q weights.
- If the full formal gate still fails outside the approved Q-only scope, record evidence and request a new design before expanding scope.

---

### Task 1: Carry the canonical prefill batch decision

**Files:**
- Modify: `engine/metal/src/gemma4/gemma4_metal.h`
- Modify: `engine/metal/src/gemma4/gemma4_metal.cpp`
- Modify: `engine/metal/src/gemma4/gemma4_metal_main.cpp`

**Interfaces:**
- `forward_chunk` and internal `fwd_gpu` gain `bool use_q_mm`.
- Both prompt loops compute the canonical group size `min(512, prompt.size() - (done / 512) * 512)` and set `use_q_mm = group_size > 8`.
- Both decode callsites pass `false`.

- [x] Updated the declaration, definition, and all callers; kept `n_tok` capped at 32.
- [x] Built `strata-gemma4-metal` and confirmed prompt/decode callsites compile.

### Task 2: Add the Q-only dense-MM dispatch

**Files:**
- Modify: `engine/metal/src/gemma4/gemma4_metal.cpp`

**Interfaces:**
- Add matching host argument structs for `DqArgs` and `GemmArgs` in `dense_mm.metal`.
- Add `lib_qmm`, `act_f16`, the `gemm_f16_64_64_4` pipeline, and a dtype-keyed `dq_f16` pipeline map.
- Add reusable half-activation scratch for `32 × 2816` and half-weight scratch sized for the largest Q tensor (`2816 × 8192`); write results into existing `b_q`.

- [x] Compiled the Q8_0 Q-MM library and initialized the `act_f16`, `gemm_f16_64_64_4`, and dtype-keyed `dq_f16` pipelines.
- [x] Routed `attn_q` through activation conversion, weight dequantization, and MPP GEMM only when `use_q_mm` is true; kept GEMV otherwise.
- [x] Added the Q scratch allocation to the Metal working-set guard; preserved query norm/RoPE and all other dispatches.
- [x] Built `strata-gemma4-metal`; `dense_mm_parity` reported ALL PASS on Apple M2 Max.

### Task 3: Validate the acceptance path and record results

**Files:**
- Update: `reports/001-gemma4-metal-validation.md`
- Update: `docs/GEMMA4.md`
- Update: `docs/bench-results/2026-11-28-gemma4-metal-status/README.md`
- Update the Obsidian mirror of the validation report.

- [ ] Run the canonical parity suite. Full dependency-corrected 512/512 run on 2026-11-29: 42/45 passed in 456s; n32, n2057, and `zh-tf13@53` failed. The run used frozen tokenizer/template assets symlinked from `check-formal512-scalefix/tokenizer`. See validation report and `qmm-integration-final` artifacts. Pre-change baseline: 42/45 with the same three failures; n2057 worsened under Q-MM. Acceptance remains incomplete.

```sh
uv run --python-preference only-managed --no-project --with numpy --with jinja2 --with-requirements terminal/requirements-gemma4.txt python engine/metal/tests/check_gemma4.py \
  --model /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/gemma-4-26B-A4B-it-UD-Q4_K_S.gguf \
  --engine engine/build-metal/strata-gemma4-metal \
  --oracle /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/gemma4-oracle \
  --artifacts /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final
```

- [x] Run the existing benchmark on the same corrected-scale build. 2026-11-29: all 20 runs passed; 0 failures and 0 missing stream-stat lines, elapsed 1,117.8 seconds. Artifacts: `/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final/`.

```sh
uv run --python-preference only-managed --no-project --with numpy python engine/metal/tests/check_gemma4.py \
  --model /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/gemma-4-26B-A4B-it-UD-Q4_K_S.gguf \
  --engine engine/build-metal/strata-gemma4-metal \
  --oracle /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/gemma4-oracle \
  --artifacts /Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-assets/qmm-integration-final \
  --bench
```

- [ ] Record full-gate and benchmark outcomes, preserve the Obsidian mirror, and leave the plan unchecked if any acceptance case remains failing.
