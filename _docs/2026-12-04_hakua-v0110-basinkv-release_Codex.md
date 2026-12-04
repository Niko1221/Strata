# Hakua 0.11.0 Windows integration and release

## Source

Hakua's 0.11.0 branch incorporates the official Strata 0.2.25 commit `781d7d55abe30e99eb9394a8601f68536cf99f6c`. The recorded three-way merge is `ad364873c`. The release versions are app and Terminal 0.11.0, Control 0.8.0 and native CUDA engine 0.10.0. The original upstream merge and its regression evidence are recorded in the [integration report](2026-12-04_hakua-upstream-025_Codex.md).

The release was held to incorporate the BasinKV Windows companion with a separate llama.cpp backend. The reviewed source is BasinKV `267036b8d1c9a1f5ba5521027b339f34114b0c03` on llama.cpp `ca123ba76311290ec6ab041dd2058fed8d9f03d2`. The Windows profile accepts compatible Qwen3.6-class MoE GGUFs, one slot, FP16 device K/V and 2K–128K context. It selects a visible SM120a card and reserves system RAM for full-attention history. The supervisor requires the runtime to report active OasisKV before accepting it as ready.

Control bundles Hakua Memory 0.4.0 from source `386f35df09297b9cac2ede7f8adaf0a0384aa973`. The existing profile and per-turn read and summary-write permissions continue to govern the integration. The package probe checks the release's memory API and its bundled scope catalog.

## Verified during preparation

- The standard native CUDA package passed manifest, DLL dependency and notice checks. The Ling-3.2 Windows CUDA companion passed version and shape-package verification.
- The staged Control reported Terminal 0.11.0 with Control build 0.8.0. The Tauri executable reported product version 0.11.0.
- The focused Host suite passed 42 tests, including BasinKV launch settings, metadata accounting, source pins, GPU selection and the existing local runtime integrations.
- Production Playwright passed the real Host connection, settings and chat navigation, and the BasinKV GGUF import from an empty model library. The BasinKV route uses an isolated model-preview response. The Windows server is validated separately.

- An isolated profile created by the actual 0.3.5 wheel passed read-only recall, archived and superseded record filtering, and one consented summary write after upgrading to 0.4.0. Repeating the turn left the profile files byte-identical. The Playwright memory test covered independent consent controls and switching between managed and native chat.
- The Inkling component passed the Windows dependency and manifest checks. Its package version is 0.10.0 and the standalone runner reports its own version, 0.9.0.
- The Windows BasinKV build used CUDA 13.5 with the toolkit’s nested CCCL include directory and the NVML header from CUDA 13.3. The upstream wiring and standalone CUDA core compiled in the llama.cpp tree. The server link and runtime verification are tracked separately.

## Release status

The patched llama-server linked successfully and reported source ca123ba. The staged executable exposed the OasisKV launch flags on Windows with only System32 on PATH. The runtime manifest and each package member are bound to the SHA-256 approved by this release. The release uses an experimental BasinKV companion. Measurements of end-to-end generation throughput, output quality and 128K real-model inference were outside the qualification.
