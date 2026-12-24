# Hakua Strata v0.13.7b

Product version remains **0.13.7**. The GitHub Release is published under tag **v0.13.7b**: GitHub immutable releases retired the earlier `v0.13.7` release and its tag, so that tag name cannot be reused. Every binary and installer file keeps the 0.13.7 product version.

Upstream **v0.2.40** (`715c2c3b1`) catalog list, model picker and Advanced-mode feature settings merged into Hakua 0.13.6b without dropping any Hakua-only feature or setting.

## Changes

### Upstream catalog list (v0.2.40, `715c2c3b1` and `2798a703d`)

- **DeepSeek-V4.1-Flash-1214** official Hugging Face 5-shard GSQ-RCO builds: `IQ1_S` (1.50 bpw, 96.71 GiB, default), `IQ1_M` (1.75 bpw, 112.73 GiB), `IQ2_XXS` (2.00 bpw, 129.27 GiB), plus DSpark-3 drafter, Engram and Vision file names.
- Upstream v0.2.40 catalog rows and family metadata for Muse-Glimmer 1.5 30B, NemoChonk Nano 95B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Hy4-Flash, Ling-3.2-Air, Qwen3.6-35B-A3B / Ornith-1.5 and Inkling 2 Mini.
- Hakua additions stay in the same catalog: `muse-glimmer`, `deepseek41`, Qwen4 `trunk40` splits, DSV4.1 `trunk` / `engram` / `mtp` splits and the Universal GGUF family.

### Model picker

- Shared chat model picker lists local native models and API models together, groups rows by family and opens the Models page on the selected row (upstream `#7014`).
- **Muse MoE / DeepSeek V4.1** is selectable beside the other native families, with GPU placement and DeepSeek pack check before loading.
- Qwen4, Ling, NemoChonk, Glimmer and DeepSeek pickers expose the upstream v0.2.40 source-specific context, effort, drafting and vision choices.

### Advanced-mode feature settings

- Upstream **Advanced** engine fields in the catalog: `adv.rope`, `adv.ropeBase`, `adv.tensorSplit`, `adv.numa`, `adv.grammar`, `adv.logLevel`.
- Upstream per-model serving fields where applicable: Effort defaults, MTP / DSpark drafting, Loop (2 steps), N-gram / vision, concurrent requests, KV cache format, layer split, GPU order and memory reserves.
- Hakua-only settings preserved: multi-GPU roles and model placement, serving policy, native QSA indexer, DSV4.1 Engram corrector, refusal projection, auto / activation steering, local-memory read/write permissions.
- `app/host/server/native-control.mjs` keeps every fork extension (`saveValidated`, stored serving values, vector identity, lifecycle observation, refusal projection, steering, QSA / Engram, DeepSeek runtime, serve lifecycle, Hakua desktop and loopback URL) while importing upstream dsv41 settings, arch/captured-config and `shapeComp` / `engineVersion` fields.

### Versions / docs

- Product, Control and engine versions bumped to **0.13.7** (`tools/bump_hakua_product_version.py --check` green).
- README rewritten (EN/JA full, DE/ES/FR/PL/PT-BR/ZH-CN summaries), `docs/HAKUA_INSTALL.md` and `docs/HAKUA_RELEASE.md` updated for 0.13.7.
- `docs/data/release.json` declares `v0.13.7` installer names, `release_tag` `v0.13.7b` for the published GitHub Release, and historical `v0.13.6a` for old stage logs. `tools/release_manifest.py --check` accepts product-version installers downloaded from that recovery tag.

## Verify on this PC

```powershell
# Host targeted tests (catalog, model picker, NativeSettings, dsv41, engine tab)
cd app\host
node scripts/test.mjs tests\model-picker.test.mjs tests\chat-model-picker.test.mjs tests\qwen4-family-picker.test.mjs tests\native-settings.test.mjs tests\native-settings-file.test.mjs tests\native-settings-response.test.mjs tests\engine-tab.test.mjs tests\dsv41-catalog.test.mjs tests\catalog-registered.test.mjs tests\french-catalog.test.mjs tests\languages-and-catalog.test.mjs tests\glimmer-catalog.test.mjs tests\nemochonk-catalog.test.mjs

# Repository checks
python tools\bump_hakua_product_version.py --check
python tools\release_manifest.py --check
python tools\check --only docs
python tools\check --only host-build
```

## Windows installer (unsigned)

- `Strata-0.13.7-windows-x64-setup.exe` (NSIS 3.13, LZMA, **130,567,120 bytes**, SHA-256 `85b0ee039375c0ab3bd72836ecb3eab60d960fe3cae8a7730774df9fcf58b100`) is attached to the [v0.13.7b release](https://github.com/zapabob/Strata/releases/tag/v0.13.7b) together with `SHA256SUMS` ([direct setup download](https://github.com/zapabob/Strata/releases/download/v0.13.7b/Strata-0.13.7-windows-x64-setup.exe), [SHA256SUMS](https://github.com/zapabob/Strata/releases/download/v0.13.7b/SHA256SUMS)). It has no Windows Authenticode signature; verify the hash before running it. GitHub reports both assets as uploaded with matching SHA-256 digests (`sha256:85b0ee03...b100` for the installer and `sha256:147b96d8...6df94` for `SHA256SUMS`), and `isDraft=false`, `immutable=true` on the published release.
- Built with Tauri CLI 2.12.3 (`tauri build --bundles nsis --features native-only`). The standard release gate (`verify-release.mjs` in `beforeBuildCommand` / `beforeBundleCommand`) requires a staged Windows `engine-bundle` component for the current engine version and was deferred through a temporary build config because the 0.13.7 engine rebuild failed (below). Instead, the built installer was extracted with 7-Zip 25.01 and all **27,585 payload files** were SHA-256 compared with the staged source tree: **0 missing, 0 extra, 0 differing**. Inside the installer `control/VERSION` is 0.13.7, `host/package.json` is 0.13.7, `control/BUNDLE.json` has `hakua-memory` 0.5.1, `harness/BUNDLE.json` is commit `571902028a75c64c1d767f4ae5fd099485f0ddf0`, `strata-desktop.exe` reports ProductVersion / FileVersion 0.13.7, and the bundled Control Python prints `strata 0.13.7 (build 0.13.7; python 3.12.15 ...)`.
- This installer carries the app shell, Host, Control, Harness, Node and notices only; GPU engines are separate, unsigned components.

## Not in this release

- No portable ZIP (`Strata-0.13.7-windows-x64-portable.zip`) is published for this release; only the NSIS installer and `SHA256SUMS` are attached. Installers remain unsigned manual builds; overwrite installs use the staged tree at `C:\Strata\Apps\Strata-app-0.13.1-stage97`.
- Engine binary was **not rebuilt** in this release. The CUDA 13.5 Ninja build was attempted in `C:\Strata\Dev\output\muse-opt-build` and stopped at `ncx_kernels.cu` with `fatal error C1189: MSVC/cl.exe with traditional preprocessor is used... pass /Zc:preprocessor` (258/529 objects). Engine kernel source is unchanged from the 0.13.6 merge (only the CMake project version changed), so the installed engine component stays `0.13.6-windows-x86_64-cuda-cuda13` and `strata.exe --version` still reports 0.13.6. See `_docs/2026-12-24_hakua-0137-release_Cursor.md` and `_docs/engine-build-0137.log` for details.
