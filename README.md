# Hakua / Strata 0.11.2

Hakua is the **Windows-native CUDA edition** of [Strata](https://github.com/Niko1221/Strata): upstream's base implementation, kept current, carried on Windows without WSL or a container, and built for the NVIDIA cards this platform actually runs on. The engine carries SASS for both generations this PC spans — Ampere (`sm_86`) and Blackwell (`sm_120`) — so the same binary runs the RTX 3080 and the RTX 5060 Ti, and on Blackwell it uses the hardware NVFP4/MXFP4 prompt and decode kernels that Ampere has no equivalent of. Use supported local models for chat, file analysis and agent tasks. The desktop app and Terminal share the model library, and you control when an agent reads your memory documents.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.2) (engine archive, no app installer — see below) — [日本語](README.ja.md) — [中文](README.zh-CN.md) — [Deutsch](README.de.md) — [Francais](README.fr.md) — [Espanol](README.es.md) — [Portugues](README.pt-BR.md) — [Polski](README.pl.md)

## What changed

This release folds in **official Strata 0.2.26** and keeps every Hakua feature. The fork's own behaviour is unchanged; what is new is what upstream shipped and what the fork now builds on top of it.

**Taken in from upstream 0.2.26** (upstream `main` at `067c61cde`, 438 commits past the previous merge base):

- **Engine 0.1.73 → 0.1.74**, and with it upstream's Qwen4-35B-A3B release work: the context menu to 1M, every Qwen4 quant pickable (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS), the MTP draft layer ready for the Qwen4 `.strata` builds on CUDA/HIP/Metal from 6 GB, the `strata-q4-lite` shape packages, and the `Q4_OPT` speed-ups behind `STRATA_Q4_OPT`.
- **`zstandard`** in the runtime requirements, which the Mac install of the Qwen4 tiers needs to read a `.strata` file's zstd manifest.
- The hardware work that came with the release: Intel B70 (Xe2) XMX/DPAS MoE and native MTP, AMD Strix Halo UMA cache and gfx1151 tuning, DGX Spark's aarch64 `strata-q4-lite` package, and `sm_60/61` Q4-OPT stand-in kernels.
- The security and correctness fixes in the delta, including the Pillow OpenJPEG heap-overflow pin and `__builtin_memcpy` under clang HIP.

**The engine was rebuilt for both cards and installed in place.** `strata.exe` is **85,761,536
bytes** at `1bc7b01878b9d5b…`, built with `CMAKE_CUDA_ARCHITECTURES=86-real;120-real` so it carries
SASS for **both** GPUs this machine has: the RTX 5060 Ti (Blackwell, `sm_120`) and the RTX 3080
(Ampere, `sm_86`). `cuobjdump --list-elf` counts **56 `sm_86` and 56 `sm_120` cubins**, where the
`sm_86`-only build has 56 and 0 — a Blackwell card had no native code at all before. It replaced
the binary in the **nine** installed engine component folders (`0.6.9` … `0.11.1`), each manifest
re-hashed from disk and each leaving a `.bak` of the previous binary; 9 of 9 verified. Only the
engine binary changed: the CUDA and MSVC runtime libraries are byte-identical to what 0.11.1
already placed (same CUDA 13.5.37 toolchain, same MSVC 14.44.35207), so they were not re-copied.
The app, Control and profiles are untouched. It answers `--version` → `strata 0.1.74`,
`--geometry` → `flash_next`, `--families` → `qwen4exp qwen35moe`, and reports 12 speed switches on
the Blackwell card and 17 on the Ampere one.

**Hakua's own features are all still here.** BasinKV, the Ergo engine, Ling-3.2-Air, Hakua Memory 0.4.0, direct local-GGUF loading, the `qwen4exp`/`q4_lite` shape work and its tokenizer rule, and the looped-transformer entropy guard.

## What was fixed on the way

Three defects this fork carried, each found by running the merge rather than trusting it:

| Problem | Evidence |
| --- | --- |
| The merge's first pass **deleted 185 tracked paths**, 142 of them fork-only `research/` work | restored from a pre-merge backup; every path tracked before is on disk now |
| **197 files the fork tracked as empty** that upstream carries with content | restored byte-exact; a test importing from a 0-byte module fails `cannot import name`, which was 33 of the collection errors |
| The build-foundation files took upstream wholesale and **dropped four things the fork needs** | the qwen35 expert sources, `bcrypt`/`crypt32`, the Ergo subdirectory and three fork test targets — all back |

`tools/check`'s `py-tests`: **55 collection errors and 7,749 tests before → 0 errors and 10,038 tests now.** `tools/release_manifest.py --check`: **103 problems → 0.**

## Not done, and not claimed

- **51 of 73 both-sides-changed files still hold the fork's bytes**, so upstream 0.2.26's edits to those are not integrated. The engine's `prefill.cpp` (53 conflict hunks) and `generate.cpp` (12) are open by decision: a real 3-way was attempted twice on each and both results failed to build — `prefill.cpp` because taking upstream dropped 131 fork-only lines and wrapping the fork's code in upstream's guards broke with an unmatched brace, `generate.cpp` because the fork deleted `Options::conversation_cache_swap_block_mib` and the merge reintroduced its use. The full list is in `_docs/2026-12-05_upstream-026-3way-merge_OpenCode.md` §9.
- **No chat turn on real weights.** Nothing has been run against a model since the intake.
- `py-tools` is red, identically before and after (138 collection errors, from this fork's own tool modules). No app-level gates were run.
- `releaseQualified=false`.

## Install or update on Windows

**What this release publishes is the engine, not an app installer.** 0.11.2 changes the engine and
the Terminal; the app-level release gates were not run, so no `Strata-0.11.2-windows-x64-setup.exe`
was built and the link above deliberately does not offer one. The installed desktop app stays on
the installer you already ran (0.11.1, or 0.11.0 if you skipped it) and keeps its profile, models
and settings. The published asset is
`strata-engine-0.11.2-windows-x86_64-cuda-cuda13.tar.gz` (448,405,690 bytes, SHA-256
`55f3817f4bb60d8fc9afccc3bb64236ed9b20009523df9c338595e65bb8a849e`, also listed in the release's
`SHA256SUMS.txt`), which holds `strata.exe` and the CUDA 13 / MSVC runtime libraries it needs.
That published `strata.exe` is **49,343,488 bytes and `sm_86` only**: it carries no Blackwell
SASS, so on an RTX 5060 Ti it has no native code. The engine installed on this PC is the mixed
85,761,536-byte build described above; the two differ, and the mixed one is not published.

1. Finish active requests and quit Strata from the system tray.
2. Check the archive's SHA-256 against the release's `SHA256SUMS.txt` before unpacking it.
3. Install the engine component for your model and GPU through the app's own update path, or
   unpack the archive into an engine component folder by hand. The [installation guide](docs/HAKUA_INSTALL.md)
   covers offline setup and engine files. Obtain model weights separately from their publishers.
4. The app and the Terminal report 0.11.2; the engine answers `strata 0.1.74`, which is upstream's
   engine version, not the product number. The [release record](docs/HAKUA_RELEASE.md) keeps the
   two apart on purpose.

## Trying Qwen4-35B-A3B (Uncensored) on the command line

A shape other than Flash-Next runs on its own engine component, which the update feed carries. From a source checkout you can build one yourself with `-DSTRATA_GEOMETRY=q4_lite`; the commands are in [QWEN4_35B.md](docs/QWEN4_35B.md).

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

The `block_count` in these GGUFs is 41: 40 trunk layers plus one in-file MTP block. The reader subtracts the draft block and the kernels run the trunk, so drafting is off.

Hakua builds on the work of the Strata, DeepSeek Harness and [RustXNG](https://github.com/RustXNG/RustXNG) contributors. The source is [MIT-licensed](LICENSE). Engine dependencies and model weights have their own terms.