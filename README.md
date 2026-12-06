# Hakua / Strata 0.11.8

Hakua is the **Windows-native CUDA edition** of [Strata](https://github.com/Niko1221/Strata): upstream's implementation, kept current, running on Windows without WSL or a container, and built for the NVIDIA cards this platform actually uses. One engine binary carries SASS for both GPU generations on this PC — Ampere (`sm_86`, RTX 3080) and Blackwell (`sm_120`, RTX 5060 Ti). On Blackwell it can use the hardware NVFP4/MXFP4 kernels; Ampere runs its own tuned kernels. Use supported local models for chat, file analysis and agent tasks. The desktop app and the Terminal share the model library, and you control when an agent reads your memory documents.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.8a) — [日本語](README.ja.md) — [中文](README.zh-CN.md) — [Deutsch](README.de.md) — [Francais](README.fr.md) — [Espanol](README.es.md) — [Portugues](README.pt-BR.md) — [Polski](README.pl.md)

## Qwen4-35B-A3B engine: the CUDA 13.5 q4_lite component (0.9.0)

**Qwen4-35B-A3B runs on this PC at 1,162 tok/s prefill and 173.9 tok/s decode.** The dedicated `strata-q4-lite` shape engine was rebuilt with CUDA 13.5 (V13.5.37) for both cards — `sm_86` + `sm_120` fatbin, Blackwell-native paths and cuBLASLt MXFP8 prefill — and overwrite-installed as the shape component `0.9.0-windows-x86_64-cuda-cuda13` (the previous binary is kept as `strata.exe.pre-cuda135.bak`). Measured on the two-GPU layer split with a 3,937-token prompt (`--layer-split 15 --trim-stage-weights --kv q4_0 --prefill 4096`): all 10,240 experts resident in the 26 GB of combined video memory, zero SSD reads, Qwen4-35B-A3B-Uncensored-Q4_K_M at **PP 1,162.4 tok/s / DEC 173.91 tok/s** (the mmap baseline on one card was 1.54 / 1.10 tok/s). The v2-AD-Q4_K_M pack measures PP 382.1 / DEC 61.11 tok/s, and a 131K-context configuration with `--kv-resident 20480` (KV streamed to RAM, 97.2% of the experts still resident) measures PP 821.1 / DEC 39.39 tok/s — 131K works, at roughly a third of the decode speed the 8K window reaches.

**Output-language control lives in the sampling kernel.** The engine gained `--logit-bias-file` / `STRATA_LOGIT_BIAS_FILE` (`engine/include/strata/core/logit_bias.hpp`, `engine/src/program/generate.cpp`): a float vector over the 248,320-token Qwen4 vocabulary is added once per sampling step in the GPU kernel (< 0.01 ms/tok). Three generated tables (`ja_code_friendly` / `ja_balanced` / `ja_strict`, in `H:\Strata\packs\lang-guard\`) suppress the Traditional Chinese and English tokens the model otherwise drifts into; swapping the file switches the strictness. The measured runs above were taken with the guard on — Traditional-Chinese/English leakage zero.

**Two more missing helpers ported.** The one-component-two-programs lookup (`engine_component.program_path`) was absent like `default_port` was, so the app could never confirm the q4-lite component's `strata-q4-lite` program; `qwen4_family.engine_has_program` now answers **True** for the installed component, and the Models panel no longer says "needs a newer engine" for Qwen4's own engine.

Release files for this engine component: [q4lite-0.9.0-windows-x86_64-cuda-cuda13-20261206](https://github.com/zapabob/Strata/releases/tag/q4lite-0.9.0-windows-x86_64-cuda-cuda13-20261206). Full record: `_docs/2026-12-06_Qwen4-35B-A3B_進化的最適化高速化_言語制御_GUI統合_Antigravity.md`.

## What changed in 0.11.8

**Two defects found in the running installed app are fixed.** Qwen4 had vanished from the Models family menu: this fork's Control catalog ids the family by its engine arch (`qwen4exp_q4_lite`), so the ported upstream grouping folded it into Qwen3.6-35B-A3B. The grouping now bridges the catalog family to upstream's display-group id, while the family id sent to `/api/native/plan` and `/api/native/operations` stays the catalog's own — an intermediate build sent the upstream id and was refused with `Family must be one of: ... (got 'qwen4-35b-a3b')`. Both fixes carry regression tests; the catalog suite passes 44/44. The desktop shell was rebuilt at 0.11.8 and overwrite-installed; the engine (0.1.75.0) and Control (0.8.0) are unchanged.

**Still open.** The Qwen4 panel's fit figures (memory plan, PLE table) are a per-size `qwen4` object the upstream Control catalog computes; this fork's Control serves Qwen4 as a feed family and does not attach that object yet, so the panel does not render in the live app and the family opens without its Effort/Loop/K/V rows. The context menu falls back to the library table. Porting the fit-row into this fork's Control is the next step.

## What changed in 0.11.7

**Qwen4-35B-A3B gets its own settings in the Models screen.** Its context menu, Effort, Loop (2 steps) and K/V format were ported from upstream v0.2.26; the upstream Qwen4 suite passes 20/20. The desktop shell was rebuilt at 0.11.7 and overwrite-installed. Engine sources and the ShinkaEvolve RoPE optimisation task were left byte-unchanged.

## What changed in 0.11.6

**Qwen4-35B-A3B is selectable in the app again.** The installed Host and Control predated Qwen4, so the catalog never carried the family; they were brought up to source parity. The Models family menu lists **Qwen4-35B-A3B (Uncensored)** with its quants — Q8_0, Q3_K_M, Q4_K_M, IQ4_XS, Q5_K_M, Q6_K, BF16 — on its own engine. Sizes that had also gone missing — Inkling-2-Mini's UD-IQ2_XXS and Hy4-Flash's Q4_K_M_MTP_Q8_0 — are back too. No weights are downloaded until you choose a size.

## What changed in 0.11.5

Three fixes to the desktop app, all about starting a model from files that are not in Strata's own folder.

**Inkling-2-Mini now starts from any folder you choose.** When your Inkling-2-Mini weights sit outside the model directory — on another drive, in a folder of your own — the app refused to start them: "Strata runs models on its own engine. Choose a verified llama-server adapter explicitly for this imported model." A `.gguf` file was pushed onto the PrismML llama-server instead of Strata's own `strata-inkling` engine. The same file started fine from the folder Strata manages, so where the file sits decided whether it ran at all. The app now asks Strata Control to read the file, names the family and the closest published build, and starts `strata-inkling` on the file exactly where it is. Nothing is copied and your folder is never written to. A custom build (a fine-tune, a merge, another maker's quantisation) keeps the name you gave it.

**A refused load says 409, not 500.** A load this machine cannot take — not enough free memory for the model — used to escape into the request handler's catch-all and answer **500 Internal Server Error**, so a clear, actionable message ("Close applications or disable memory mapping, then try again") looked like a broken server. It now answers **409 Conflict** with the engine's own words, like every other refusal of the same route.

**A saved llama-server adapter no longer decides which engine runs an Inkling-2-Mini.** Found by the live end-to-end run: the shape-engine branch sat inside the adapter guard, so a PC with PrismML saved never reached it. After the fix the live app started `strata-inkling --serve --native C:\Strata\models\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf` — on the file from outside the model directory.

**What this release does not change.** The memory guard's allowance itself is untouched: an 11.6 GB Inkling model still needs its stated staging allowance before it loads, and the guard refuses rather than starting something the machine cannot finish. The live Playwright end-to-end run against a real engine load has not been performed on this PC (the machine's memory guard refuses the available model), so the fix is covered by unit regressions only — 11 tests, including the route wiring that fails without the fix.

**Upstream intake.** The upstream release is tag `v0.2.28` at `ea6895db0`, 221 commits past the 0.2.27 already taken in (345 files, +36,943/−3,733). The Python one-way merge tool (`tools/oneway_upstream_merge.py`, base `781d7d55a`, upstream `v0.2.28`) processed **9,433 paths with 0 errors**: 197 upstream paths adopted, 555 three-way merges, 8,676 fork paths retained, 2 incorrect delete decisions rejected, and 3 binary test fixtures kept with the fork's bytes. The engine source version line moves `0.1.74.2` → `0.1.75.0` and 98 engine paths changed. 0.2.28's main themes are a Downloads panel with a background download service (queue, pause/resume/cancel, verifying), a "Use model files I have" picker, Qwen4 drafting on a Mac's Metal layer, engine-version gating of Qwen4 engine-head features, and HIP one-stream speculative rounds for `q4_lite`.

**Fork features are all still here.** BasinKV, the Ergo engine, Ling-3.2-Air, Hakua Memory 0.4.0, direct local-GGUF loading, Inkling-2-Mini, the `qwen4exp` / `q4_lite` shape work and its tokenizer rule, and the looped-transformer entropy guard. The fork's eleven loop-adapter optimisation kernels were kept (`loop_adapter.cu` and `loop_adapter.hpp` are fork-owned and never receive upstream bytes), with upstream's new functions merged into the shared kernel files alongside them. The main engine still serves both model families (`--families qwen4exp qwen35moe`) in all nine installed component folders.

**Three engines rebuilt and installed in place**, every one with `CMAKE_CUDA_ARCHITECTURES=86-real;120-real` so the same binary runs on both cards:

| Engine | Binary size | SHA-256 (first 12) | Cubins | Installed |
| --- | ---: | --- | --- | --- |
| Main (`flash_next`) | 78,328,832 B | `6986448006c0` | 56 `sm_86` + 60 `sm_120` | 9/9 component folders |
| Qwen4 (`q4_lite`) | 79,528,960 B | `8499a0cd575f` | 57 `sm_86` + 61 `sm_120` | 1/1 `q4_lite` folder |
| Inkling-2-Mini | 14,109,696 B | `6d573a627d2b` | 1 `sm_86` + 3 `sm_120` | 6/6 component folders |

Each installed binary was re-hashed from disk and its component manifest regenerated; the previous binary was kept as a `.bak`. On the real machine the main engine selects the RTX 5060 Ti as `sm_120 (Blackwell)` with 12 speed switches and the RTX 3080 as `sm_86 (Ampere)` with 17. The app, Control (0.8.0), profiles, models and settings were left alone.

**What the merge needed by hand.** The merge took upstream's bytes in two places where the fork had added lines, and both were restored before the engine would link: `strata_qwen35` gets `src/qwen35/expert_store.cpp` (the hybrid expert store) and its `bcrypt`/`crypt32` link again, and `strata_kernels` gets the `loop_adapter_stub.cpp` fallback for non-`q4_lite` builds. The fork's Ergo option and three fork test executables were restored in `engine/CMakeLists.txt`. The first link failed with 27 unresolved externals; after the restore the mixed build is `BUILD_OK_AFTER_1_ATTEMPTS`.

**Documentation checks after the merge:** the settings register (13 new `STRATA_*` switches), the release manifest and `tools/check --only docs` (7/7) are green. The host typecheck exits 0.

## Install or update on Windows

**What this release publishes is nothing to download.** 0.11.8 changes the desktop app's host files and Strata Control only — the parts the app already carries inside its own install folder — so keep the desktop installer you already ran; your profile, models and settings stay where they are. The last published engine archive is 0.11.5's `strata-engine-0.11.5-windows-x86_64-cuda-cuda13.tar.gz`, and the app's own update path still offers the engine component for your model and GPU, exactly as before.

1. Finish active requests and quit Strata from the system tray.
2. Check the archive's SHA-256 against the release's `SHA256SUMS.txt` before unpacking it.
3. Install the engine component for your model and GPU through the app's own update path, or unpack the archive into an engine component folder by hand. The [installation guide](docs/HAKUA_INSTALL.md) covers offline setup and engine files. Obtain model weights separately from their publishers.
4. The app and the Terminal report 0.11.8. The engine answers `strata 0.1.75.0`, which is upstream's engine version, not the product number. The [release record](docs/HAKUA_RELEASE.md) keeps the two apart on purpose.

## Trying Qwen4-35B-A3B (Uncensored) on the command line

A shape other than Flash-Next runs on its own engine component, which the update feed carries. From a source checkout you can build one yourself with `-DSTRATA_GEOMETRY=q4_lite`; the commands are in [QWEN4_35B.md](docs/QWEN4_35B.md).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

The published GGUFs carry `block_count = 41`: 40 trunk layers plus one in-file MTP block. The reader subtracts the draft block and the kernels run the trunk. The Terminal installs the unmodified GGUF through this path; it does not call the local split tool. A hand-made `trunk40.gguf` is refused by the engine: the tool drops `nextn_predict_layers`, and putting it back with `block_count = 40` only changes the refusal to a block-count mismatch (`39` vs `40`). Use the unmodified GGUF; supporting split trunks would need an engine change and a rebuild.

## Not verified, and not claimed

- **No chat turn on real weights** in this round. Engine builds, installs, docs and static checks are verified; model generation is not.
- **The Playwright E2E is red.** The last complete bounded run (`STRATA_TEST_CONCURRENCY=2`) finished in 1,089 s: **3,300 tests, 2,928 passed, 171 failed, 1 cancelled, 200 skipped**. Since then six failing host test files and the language catalogs were repaired, but the full suite has not been re-run to completion, so no lower failure count is claimed. The remaining failures are fork test debt (stale stubs and fixtures, untranslated fork strings in the English catalog), not a pass.
- **`py-tests`**: the shard runs are recorded in `_docs/2026-12-05_hakua-v0114-release_OpenCode.md` with their measured outcome; no green run is claimed here.
- `releaseQualified=false`. No app-level release gates were run and the installers and CUDA components remain unsigned.

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.
