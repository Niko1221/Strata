# Hakua / Strata 0.11.3

Hakua is the **Windows-native CUDA edition** of [Strata](https://github.com/Niko1221/Strata): upstream's implementation, kept current, running on Windows without WSL or a container, and built for the NVIDIA cards this platform actually uses. One engine binary carries SASS for both GPU generations on this PC — Ampere (`sm_86`, RTX 3080) and Blackwell (`sm_120`, RTX 5060 Ti). On Blackwell it can use the hardware NVFP4/MXFP4 kernels; Ampere runs its own tuned kernels. Use supported local models for chat, file analysis and agent tasks. The desktop app and the Terminal share the model library, and you control when an agent reads your memory documents.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.3a) — [日本語](README.ja.md) — [中文](README.zh-CN.md) — [Deutsch](README.de.md) — [Francais](README.fr.md) — [Espanol](README.es.md) — [Portugues](README.pt-BR.md) — [Polski](README.pl.md)

## What changed in 0.11.3

This release takes in **official Strata 0.2.27** on top of 0.2.26, keeps every Hakua feature, and rebuilds all three Hakua engines for both GPUs.

**Upstream intake.** `upstream/main` was tag `v0.2.27` at `f73230dbd`, 17 commits past the 0.2.26 already taken in. The Python three-way merge tool (`tools/oneway_upstream_merge.py`) processed 9,086 paths with 0 errors: 33 upstream files adopted, 502 three-way merges, 8,546 fork files retained, 2 incorrect delete decisions rejected, and 3 binary test fixtures kept with the fork's bytes. Upstream 0.2.27's engine change is the version line `0.1.74` → `0.1.74.2`; no engine source file changed. Its user-facing fixes are in the install and setup paths: Qwen4 GGUF installs no longer stop when a draft-layer build is present, a personal Qwen4 GGUF directory takes its own shard 2 under its own names, UD-IQ4_XS / UD-IQ3_XXS install without the Q4_K_XL shard, `strata-q4-lite` reserves 1,536 MiB on a Windows display card, a missing image reader no longer blocks a Qwen3.6 / own-path / Hy4 / Inkling install, and the Terminal shows the new Qwen4/Ling names and Models rows.

**Fork features are all still here.** BasinKV, the Ergo engine, Ling-3.2-Air, Hakua Memory 0.4.0, direct local-GGUF loading, Inkling-2-Mini, the `qwen4exp` / `q4_lite` shape work and its tokenizer rule, and the looped-transformer entropy guard. The fork's eleven loop-adapter optimisation kernels were kept when the upstream API changed, with upstream's new functions added alongside them; the merged engine builds clean. The two Qwen3.8/Qwen3.6 families are served by the main engine (`--families qwen4exp qwen35moe` in all nine installed component folders).

**Three engines rebuilt and installed in place**, every one with `CMAKE_CUDA_ARCHITECTURES=86-real;120-real` so the same binary runs on both cards:

| Engine | `strata.exe` size | SHA-256 (first 12) | Cubins | Installed |
| --- | ---: | --- | --- | --- |
| Main (`flash_next`) | 85,761,536 B | `1bc7b01878b9` | 56 `sm_86` + 56 `sm_120` | 9/9 component folders |
| Qwen4 (`q4_lite`) | 86,620,160 B | `ab59b822b413` | 57 `sm_86` + 57 `sm_120` | 1/1 `q4_lite` folder |
| Inkling-2-Mini | 14,109,696 B | `1e93f8e39967` | 1 `sm_86` + 1 `sm_120` | 6/6 component folders |

Each installed binary was re-hashed from disk and its component manifest regenerated; the previous binary was kept as a `.bak`. The app, Control (0.8.0), profiles, models and settings were left alone.

**Documentation checks after the merge:** the settings register, the release manifest and `tools/check --only docs` (7/7) are green. Three broken local links in upstream's research reports were corrected. A stray llama.cpp tree copied by the merge apply was removed; the tracked root copy is intact.

## Install or update on Windows

**What this release publishes is an engine archive, not an app installer.** The asset is `strata-engine-0.11.3-windows-x86_64-cuda-cuda13.tar.gz`, holding the mixed 85,761,536-byte `strata.exe` (SHA-256 `1bc7b01878b9d5bb5d69e6aae02227b39e9873a41d1aa481aa6ad849714ef472`) and the six CUDA 13 / MSVC runtime libraries it loads — the same binary installed on this PC, with code for both GPUs. 0.11.3 changes the engine and the Terminal; no `Strata-0.11.3-windows-x64-setup.exe` was built, and the link above deliberately does not offer one. Keep the desktop installer you already ran; your profile, models and settings stay where they are.

1. Finish active requests and quit Strata from the system tray.
2. Check the archive's SHA-256 against the release's `SHA256SUMS.txt` before unpacking it.
3. Install the engine component for your model and GPU through the app's own update path, or unpack the archive into an engine component folder by hand. The [installation guide](docs/HAKUA_INSTALL.md) covers offline setup and engine files. Obtain model weights separately from their publishers.
4. The app and the Terminal report 0.11.3. The engine answers `strata 0.1.74.2`, which is upstream's engine version, not the product number. The [release record](docs/HAKUA_RELEASE.md) keeps the two apart on purpose.

## Trying Qwen4-35B-A3B (Uncensored) on the command line

A shape other than Flash-Next runs on its own engine component, which the update feed carries. From a source checkout you can build one yourself with `-DSTRATA_GEOMETRY=q4_lite`; the commands are in [QWEN4_35B.md](docs/QWEN4_35B.md).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

The published GGUFs carry `block_count = 41`: 40 trunk layers plus one in-file MTP block. The reader subtracts the draft block and the kernels run the trunk. The Terminal installs the unmodified GGUF through this path; it does not call the local split tool. A hand-made `trunk40.gguf` is refused by the engine: the tool drops `nextn_predict_layers`, and putting it back with `block_count = 40` only changes the refusal to a block-count mismatch (`39` vs `40`). Use the unmodified GGUF; supporting split trunks would need an engine change and a rebuild.

## Not verified, and not claimed

- **No chat turn on real weights** in this round. Engine builds, installs, docs and static checks are verified; model generation is not.
- **`py-tests` failed by timeout**, not by an assertion: the checker stopped the run at its 3,600-second limit with 0 steps passed. It is not reported as passing.
- **The Playwright E2E runs to completion but is red.** After fixing a leaked test host that hung the suite, the bounded full run (`STRATA_TEST_CONCURRENCY=2`) finished in 1,089 s: **3,300 tests, 2,928 passed, 171 failed, 1 cancelled, 200 skipped**. Representative failures are stale test stubs and fixtures (missing `stub:store` exports, `setDraft` absent from composer stubs, a missing untracked `data/experimental-speed-projection` directory), consistent with the fork files that were kept during the upstream intake. This is a regression finding, not a release-qualifying pass.
- The 51 both-sides-changed files from the 0.2.26 intake still hold the fork's bytes; upstream 0.2.27 changed no engine sources, so nothing new was lost. `prefill.cpp` and `generate.cpp` remain fork-owned by decision — a three-way was attempted and both results failed to build. The full list is in `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md` §9.
- `releaseQualified=false`. No app-level release gates were run and the installers and CUDA components remain unsigned.

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.
