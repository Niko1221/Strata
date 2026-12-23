# Hakua Strata v0.13.6

Unsigned Windows x64 integration candidate. Tag: **v0.13.6** on `zapabob/Strata`.

## Highlights

- **Upstream merge**: Niko1221/Strata **v0.2.40** (Control 0.1.92, engine 0.1.92 baseline) into Hakua **0.13.6**, keeping RustXNG 1.2.0, CPU TTS (speech.cpp + Irodori), OGG read-aloud, SafeConstellations, Qwen4/DSV41 splitters, and unified CUDA families.
- **Unified engine 0.13.6**: `strata.exe` links **deepseek41** via `strata_dsv41_run` (`29582706a`). CUDA 13.5 build for **sm_86** / **sm_120**. Package includes `strata-dsv41.exe`, `strata-muse-glimmer.exe`, `strata-glimmer.exe`.
- **GUI / Control**: Post-merge fixes (NativeInstance types, read-aloud Opus via ffmpeg), version **0.13.6** across app, Terminal, and engine component.

## Install (this PC)

- Desktop shortcut stage: `C:\Strata\Apps\Strata-app-0.13.1-stage97`
- Engine component: `%LOCALAPPDATA%\Strata\components\engine\0.13.6-windows-x86_64-cuda-cuda13` (run `package_engine.py --verify` after refresh)

## Assets

Installer assets in `docs/data/release.json` are **not yet qualified** (`windows_qualified: false`). Publish setup/portable only after `verify-release.mjs` and manual gate.

## Verify

```bat
strata.exe --version
strata.exe --families
python tools/check --only docs
python tools/check --only host-typecheck
```