# Hakua 0.8.15 Release Record (2026-12-02)

## Overview

Built, verified, overwrite-installed, and prepared for publication **Hakua / Strata 0.8.15** for Windows x64, including:

1. **Inkling-2-Mini Cyber & Unbound v3.1 GGUF Catalog**: All 4 `sergiogmn/Inkling-2-Mini-Cyber-GGUF` builds (commit `927509d8d084d9fd5db8fea347e66c67635c8ce5`) alongside all 4 `Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF` builds (commit `ec6c4d96f7c95951520558c7589ddf89df061d1f`), verified by byte size, SHA-256, and GGUF v3 HTTP Range header inspection.
2. **Looped-Transformer Thinking-Loop Entropy Guard (`STRATA_INK_LOOP_GUARD`) & Projective-Geometry Zero-Inner-Product Output Orthogonalizer (`STRATA_INK_OUTPUT_ORTHO`)**: Opt-in header-only C++20 controller (`engine/include/strata/core/ink_loop_entropy_guard.hpp`) wired into `strata-inkling` (`ink_serve.h`) and exposed in GUI **Settings → Serving** (`native-settings.mjs`, `native-serving-policy.mjs`).
   - Strict engineering notes:
     - Default is `guard=off / ortho=off` (byte-identical baseline; recommended default for general coding/math).
     - `auto` KL=0 applies strictly to non-intervened steps before any intervention occurs; once an intervention fires, subsequent context and distributions can diverge. False-trigger rate, JSON parse rate, and test pass rate on real workloads remain to be measured.
     - `ortho=mean` is shift-invariant in exact real arithmetic ($\text{softmax}(v - \mu\mathbf{1}) = \text{softmax}(v)$); floating-point bit-exact equivalence is not claimed without hardware verification.
     - Early loop exit improves time-to-valid-answer and wasted thinking tokens (distinct from raw decode tok/s). Measured guard CPU overhead at `K=128`: `1.025–1.309 µs/token` (MSVC `/std:c++20 /O2 /W4`, 0 warnings; ~0.0013–0.0017% at 13.34 tok/s; 0.0% prefill overhead).
3. **SakanaAI ShinkaEvolve-Inspired Optimizer**: `tools/evolution/inkling_loop_evolve.py` (`engine_kind = "shinka_inspired_builtin"`, `auto_adopted_into_default_inference = False`), holdout-certified receipt `_docs/2026-12-02_inkling-loop-evolve-receipt.json`.
4. **RustXNG v0.40.1 from GitLab (`sahenjp/rustxng-mirror`, tag `v0.40.1`, commit `86d190c3`)**: Compiled natively for Windows x64 (5 jobs, AGPL-3.0-or-later `LICENSE`, `NOTICE`, and `corresponding-source.tar.gz` bundled), SHA-256 verified (`f8efc3ef5343a9e66d6275da4cff70d4708c2eab35d8e99cf439e2aa48123b86`), 40 engines active on `--profile full`, and enabled for Strata's AI agent (`agentTools.search.provider = "rustxng"`).
5. **All 8 README Languages Rewritten**: `EN / JA / ZH-CN / DE / FR / ES / PT-BR / PL` updated with heartfelt respect and attribution to RustXNG (`sahenjp` / `RustXNG/RustXNG` & GitLab `sahenjp/rustxng-mirror`) and the v0.8.15 release visual (`_docs/2026-12-02_hakua-v0815-release-cute.jpg`).

## Build & Overwrite-Install Results (2026-12-02)

- **Native Inkling CUDA 13.5 (`strata-inkling.exe`, 5 jobs)**: Rebuilt for `sm_86`, `sm_120`, `sm_120a` and packaged as `strata-inkling-0.8.15-windows-x86_64-cuda-cuda13.tar.gz` (SHA-256 `5017c66d51806ab0137015a241777ddef2c7c316d522afc77c69bf72af172a68`).
- **Tauri NSIS Desktop Installer & Offline Bundle**: `verify-release.mjs` passed (`Hakua 0.8.15, engine 0.8.5, Control 0.6.4`, RustXNG v0.40.1 verified).
  - `Strata-0.8.15-windows-x64-setup.exe`: `126,946,977 bytes`, SHA-256 `c3d365fec80fb2c3d14478e93b652cb0a7a965caa48f266e5a2da068ccba58c3`
  - `Strata-0.8.15-windows-x64.tar.7z`: SHA-256 `ac24b1da617bd9aa8bcf6cbb51d066d5746bc6aa1478b207e389de7d7725faca`
- **Local Overwrite Install & Verification**:
  - `install-0815.ps1` + `verify-0815.ps1` exited 0 with `INSTALLED_VERIFICATION_OK`.
  - Installed `strata-desktop.exe` version `0.8.15`; installed `0.8.15-windows-x86_64-cuda-cuda13` Inkling component; installed `rustxng.exe` SHA-256 `f8efc3ef5343a9e66d6275da4cff70d4708c2eab35d8e99cf439e2aa48123b86`.
  - All 3 profile files (`app-settings.json`, `shell-prefs.json`, `state.json`) preserved byte-for-byte.
- **Verification Tests**:
  - C++20 `ink_loop_entropy_guard_test.cpp` (MSVC `/std:c++20 /O2 /W4`): 0 warnings, PASS (`1.025–1.309 µs/token`).
  - Host `native-serving-policy.test.mjs`: 30/30 PASS; `web-search-rustxng.test.mjs`: 3/3 PASS; `inkling-lineup.test.mjs`: 6/7 PASS (1 pre-existing HEAD failure).
  - Python `test_inkling_loop_evolve.py` + `test_inkling_lineup.py`: 57/59 PASS (2 pre-existing HEAD failures).
  - Playwright E2E GUI regression (`1280×800` & `960×700`, `Chat / Models / Settings / Serving`): `overflowX=0`, `clipped=0`, `page_errors=[]`, PASS.

## Residual Risks

- `releaseQualified=false` remains unchanged; live GPU generation benchmarks on Cyber/Unbound GGUFs and `off` vs `auto` same-seed comparisons remain to be run on hardware.
- Installer and components remain unsigned on Windows.
