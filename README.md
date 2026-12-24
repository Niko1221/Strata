# Hakua / Strata

[日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1) · [Release notes](_docs/RELEASE_NOTES_v0.14.1.md)

Hakua is a desktop app for running local AI models. Choose a model, chat with it, and watch memory use and generation speed. **Serving** lets other apps connect to a local OpenAI or Anthropic compatible endpoint.

## Install on Windows

1. Download `Strata-0.14.1-windows-x64-setup.exe` and `SHA256SUMS` from the release above. This manual build is unsigned.
2. In the download folder, run `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256` in PowerShell. Compare the entire hash with `SHA256SUMS` before opening the installer.
3. Open **Strata → Models**. Choose a compatible engine and model for your GPU. Engines and model weights are separate downloads. Check [model sizes](docs/MODELS.md) and [hardware limits](docs/AI_REFERENCE.md) first.

## Use the desktop app

- **Chat:** use **+ → Take a photo** to preview the camera. Capture a frame to attach a JPEG. Choose a vision-capable model for image questions.
- **Settings:** configure the app and model preferences. See [multi-GPU setup](docs/MULTI_GPU.md) for placement across cards.
- **Monitor:** check model state, memory and request history.
- **Serving:** keep the server on `127.0.0.1` for local use.

## Development

The experimental [GLM-5.4 tests](engine/tests/glm54/README.md) cover the native CUDA runner. DFlash2 pack inspection does not establish speculative decoding support. The desktop regression tests exercise navigation separately from model inference.

With Node 24.22.3 and Edge or Chromium installed, run these commands from `app/host`:

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

In another terminal in the same folder, run `node scripts/pw-real-e2e.mjs` against the live Host on port 8791. Set `STRATA_URL` for another local port.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Source setup](docs/SOURCE_INSTALL.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Upstream Strata](https://github.com/Niko1221/Strata) · [MIT license](LICENSE)

Model licenses apply separately.
