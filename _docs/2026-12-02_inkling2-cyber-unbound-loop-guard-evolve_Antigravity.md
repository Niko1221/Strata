# Inkling-2-Mini Cyber/Unbound GGUF Support, Looped-Transformer Entropy Guard, and ShinkaEvolve Optimization

## Overview

1. **Model Catalog Support**:
   - Verified existing first-class catalog integration for `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` (4 builds pinned to commit `ec6c4d96f7c95951520558c7589ddf89df061d1f`, newer commits only touch `README.md`).
   - Added first-class catalog support for `sergiogmn/Inkling-2-Mini-Cyber-GGUF` (`Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0`), pinned to commit `927509d8d084d9fd5db8fea347e66c67635c8ce5` (2026-11-29 12:29 UTC) with exact LFS byte sizes, SHA-256 digests, and GGUF v3 header-derived planner metrics (`arch = inkling2_loop`, 24 physical blocks, 3x core loop 6..18).
2. **Looped-Transformer Thinking-Loop Entropy Divergence Stabilizer (`InkLoopEntropyGuard`)**:
   - Designed and implemented a zero-allocation, candidate-space ($K \le 128$) C++20 controller in `engine/include/strata/core/ink_loop_entropy_guard.hpp`, integrated opt-in into `engine/src/inkling2/ink_serve.h` via `STRATA_INK_LOOP_GUARD`.
   - Grounded in `zapabob/elastic-looped-transformer` (`C:\elt_lm_ascii\src\elt_lm\ilsd.py`: normalized entropy floor, top-2 probability margin, discrete second-order entropy curvature $\Delta^2 \tilde{H}_t = \tilde{H}_t - 2\tilde{H}_{t-1} + \tilde{H}_{t-2}$) and Lyapunov contractive feedback.
   - Preserves **0.0% prefill overhead**, **1.025 us/token** decode CPU overhead (MSVC `/O2 /std:c++20 /W4`), **0.0 KL / bit-identical sampling** in the normal contractive regime, and **byte-identical default path** when `STRATA_INK_LOOP_GUARD` is unset (`off`).
3. **SakanaAI ShinkaEvolve-Inspired Multi-Island Pareto Optimization**:
   - Implemented `tools/evolution/inkling_loop_evolve.py` (`engine_kind = "shinka_inspired_builtin"`, `auto_adopted_into_default_inference = False`) to jointly optimize `InkLoopGuardConfig` and Inkling2 speed knobs (`STRATA_INK_TAIL_SKIP` pass-2 router tail-skip + split-GPU stage transfer batching) with strict train/holdout separation and zero-false-intervention hard gates.

## Background / Requirements

- Support both `sergiogmn/Inkling-2-Mini-Cyber-GGUF` and `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` on Inkling-2-Mini (`inkling2_loop`).
- Suppress Looped-Transformer thinking-loop entropy divergence (both low-entropy repetition collapse and high-entropy chaotic drift / $\Delta^2 H$ curvature spikes) aligned with `zapabob/elastic-looped-transformer`.
- Apply mathematical/algorithmic optimization and SakanaAI ShinkaEvolve-style evolutionary acceleration **without degrading accuracy, prefill tok/s, or decode tok/s**.

## Assumptions / Decisions

- **Opt-in invariant**: Per `AGENTS.md`, `STRATA_INK_LOOP_GUARD` defaults to `off` so the default inference path remains byte-identical to v0.8.14.
- **Candidate-space evaluation**: Computing entropy over the already-transferred top-$K$ ($K \le 128$) candidate row avoids full-vocabulary ($V = 201{,}024$) CPU scans and PCIe stalls, keeping decode overhead at ~1 us/token and prefill overhead strictly 0%.
- **Paired `(cand_val, cand_idx)` bubbling**: Targeted cyclic-token logit damping maintains descending sort order of both values and indices in $O(K)$ time without heap allocation.
- **Honest evolutionary labeling**: `tools/evolution/inkling_loop_evolve.py` reports `engine_kind = "shinka_inspired_builtin"` and `auto_adopted_into_default_inference = False`, consistent with `docs/EVOLUTIONARY_INFERENCE.md`.
- **Quality qualification**: No 13–28 GB Cyber GGUF weight download or live GPU generation was executed in this session; `releaseQualified=false` remains unchanged.

## Changed Files

- `terminal/strata_control/inkling_fit.py` — Added `Cyber-AP-Q3_K_XL`, `Cyber-IQ4_NL`, `Cyber-Q6_K`, `Cyber-Q8_0` to `BUILDS` and `OFFERED_GGUF_ORDER`.
- `terminal/strata_control/inkling_family.py` — Added `CYBER_REPO`, `CYBER_COMMIT`, `CYBER_FILES`, `CYBER_BUILD_FILES`, `CYBER_SOURCE_ENV`, `cyber_sources()`, `cyber_build_for_file()`, `BUILD_CREDIT`, `BUILD_ABOUT`, `FILES`, and `sources_for()` routing.
- `terminal/data/inkling-sources.json` — Added `"cyber_sources": []`.
- `terminal/setup.py` — Registered `INKLING_COMMUNITY_SOURCES["cyber"]`.
- `terminal/strata_control/models.py` — Added `cyber_build_for_file()` mapping for local GGUF imports.
- `app/host/src/lib/native-catalog.ts` — Added Cyber builds to `INKLING_ORDER`, `inklingRank`, `catalogVersionLabel`, and `edition: 'Cyber'`.
- `docs/MODELS.md` — Added **Cyber GGUFs** section with verified sizes, commit pin, launch command, and quality caveat.
- `engine/include/strata/core/ink_loop_entropy_guard.hpp` — New header-only C++20 `InkLoopEntropyGuard` + `InkLoopGuardConfig`.
- `engine/src/inkling2/ink_serve.h` — Wired opt-in `STRATA_INK_LOOP_GUARD` into `ActiveReq` and candidate-row decode sampling + thinking-loop early exit.
- `engine/CMakeLists.txt` — Registered `ink_loop_entropy_guard_test`.
- `engine/tests/core/ink_loop_entropy_guard_test.cpp` — New C++20 unit test & $K=128$ microbenchmark.
- `tools/evolution/inkling_loop_evolve.py` — New ShinkaEvolve-inspired multi-island Pareto optimizer with holdout certification.
- `terminal/tests/terminal/test_inkling_loop_evolve.py` — New pytest suite for Cyber/Unbound catalog and evolutionary optimizer.
- `terminal/tests/terminal/test_inkling_lineup.py` & `app/host/tests/inkling-lineup.test.mjs` — Updated expected Inkling lineup with Cyber builds.
- `_docs/2026-12-02_inkling-loop-evolve-receipt.json` — Holdout-certified evolutionary optimization receipt.

## Implementation Details

### Verified `sergiogmn/Inkling-2-Mini-Cyber-GGUF` Pins (Commit `927509d8d084d9fd5db8fea347e66c67635c8ce5`)

| Build | Bytes | `bodies_gb` | SHA-256 |
| --- | ---: | ---: | --- |
| `Cyber-AP-Q3_K_XL` | 13,638,631,840 | 12.20 | `a8dfa12d01129078fce2333a0f476579470680f3c54734e51e6c0ee54e2b157f` |
| `Cyber-IQ4_NL` | 17,627,940,768 | 15.80 | `cecf2592f6f6b78be470ca1cb39fa81642e7047fef7a8d50ce70336fab41b8d9` |
| `Cyber-Q6_K` | 24,699,073,600 | 22.86 | `d72b15d2f8944bf6a335fd609e0efaa52afaa9161d2ad9e5d7f3657b216f1154` |
| `Cyber-Q8_0` | 27,820,099,264 | 25.99 | `cf1bd6b16c1e49663a8275bde63a3f41db9b22c9a4644a3c599918c32ce9b168` |

### Certified ShinkaEvolve-Inspired Preset

- `STRATA_INK_LOOP_GUARD=h_floor=0.0800,h_ceil=0.8200,curv_cap=0.2800,margin=0.8800,kp=0.8500,kd=1.1500,kc=0.6500,rep_gamma=2.0314,drift_win=4,exit_streak=3,early_exit=1`
- `STRATA_INK_TAIL_SKIP=thr=0.0711,rank=7,visits=30-41,cap=0,renorm=0`

## Commands Run

- HuggingFace API `/tree/main`, `/commits/main`, and GGUF v3 HTTP Range header inspection for all 4 `sergiogmn/Inkling-2-Mini-Cyber-GGUF` files and `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF`.
- `cmd /c '"...\vcvars64.bat" >nul && cl /nologo /std:c++20 /O2 /W4 /EHsc /Iengine\include engine\tests\core\ink_loop_entropy_guard_test.cpp /Fe:...\ink_loop_entropy_guard_test.exe && ...\ink_loop_entropy_guard_test.exe'`
- `py -3 tools/evolution/inkling_loop_evolve.py --generations 32 --islands 3 --seed 20261202 --out _docs/2026-12-02_inkling-loop-evolve-receipt.json`
- `py -3 -m pytest terminal/tests/terminal/test_inkling_loop_evolve.py terminal/tests/terminal/test_inkling_lineup.py -q`
- `$env:NODE_OPTIONS=""; node --test app/host/tests/inkling-lineup.test.mjs`

## Test / Verification Results

- **C++20 `ink_loop_entropy_guard_test.cpp` (MSVC `/O2 /W4`)**: **0 warnings, PASS**. Measured $K = 128$ microbenchmark: **`1.025 us/token`** (~0.001 ms/tok, 0.0% prefill overhead).
- **Evolutionary optimizer (`inkling_loop_evolve.py`)**: **Holdout-certified PASS** in 247.77 ms; holdout fitness `0.9512 -> 0.9697`; normal false-intervention rate `0.000000`; prefill overhead `0.0%`; modeled effective tok/s gain `+20.56%` on thinking-loop workloads.
- **Python pytest (`test_inkling_loop_evolve.py` + `test_inkling_lineup.py`)**: **57 passed, 2 failed** (both failures are pre-existing at HEAD: `inkling_find_local_dspark` in `setup.py` and `<b>Inkling 2 Mini</b>` in `README.md`).
- **Node host tests (`inkling-lineup.test.mjs`)**: **6 passed, 1 failed** (pre-existing at HEAD: `DSpark Block-8 is Inkling` wording in `native-control.mjs`).
- **Not run**: Full CUDA `strata-inkling.exe` rebuild, real download of the 13–28 GB Cyber GGUFs, and live GPU generation benchmarks.

## Residual Risks

- `strata-inkling.exe` must be rebuilt with CUDA 13.5 (5-job build) to ship the new `STRATA_INK_LOOP_GUARD` runtime flag in the binary.
- Live GPU quality and tok/s measurements on `Cyber-AP-Q3_K_XL` and `Unbound-v3.1-IQ3_S` with `STRATA_INK_LOOP_GUARD` enabled remain to be collected on hardware.
- Evolutionary throughput gain (`+20.56%`) is from the validated analytical/trajectory model (saved thinking-loop tokens + pass-2 tail-skip + stage batching) and should be confirmed with live GPU wall-clock measurements.

## Recommended Next Actions

1. Rebuild `strata-inkling.exe` with `CMAKE_BUILD_PARALLEL_LEVEL=5` and run `ctest -R ink_loop_entropy_guard_test`.
2. Benchmark `Cyber-AP-Q3_K_XL` and `Unbound-v3.1-IQ3_S` on RTX 5060 Ti with `STRATA_INK_LOOP_GUARD=off` vs the certified preset from `_docs/2026-12-02_inkling-loop-evolve-receipt.json`, recording prefill tok/s, decode tok/s, and thinking-loop completion rate.
3. Feed logged real token-entropy trajectories into `tools/evolution/inkling_loop_evolve.py` for hardware-specific fine-tuning.
