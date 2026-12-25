# Hakua / Strata

[日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

Run an AI model on your PC, ask questions in **Chat**, and watch memory use and generation speed in **Monitor**. Other apps can connect through the local OpenAI or Anthropic compatible API.

[Downloads](https://github.com/zapabob/Strata/releases) · [v0.14.1 preview notes](_docs/RELEASE_NOTES_v0.14.1.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Choose a Windows x64 package

The v0.14.1 desktop preview is unsigned. Back up chats and settings before updating. Check the [hardware requirements](docs/AI_REFERENCE.md) and [model sizes](docs/MODELS.md) first. The All-in-One ZIP bundles the Flash Next and Q4 Lite CUDA 13.5 engines for NVIDIA GPUs. Install the GPU driver separately. All packages require a separate model download.

| Package | How to start |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Extract everything to a short local path, close Strata and run `Start-Strata.cmd`. |
| `Strata-0.14.1-windows-x64-setup.exe` | Run the installer for your Windows account, then open Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Extract to a new folder and open `Strata\strata-desktop.exe`. |

Before opening a package, download `SHA256SUMS` from the same release. In PowerShell, run the matching command in your download folder and compare the entire **Hash** value with the entry for that filename.

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Ubuntu packages are not included in the v0.14.1 release; build them on Ubuntu 24.04 with `tools/release/build_ubuntu.py`. An Ubuntu All-in-One archive includes the browser UI, Node, Control and both CUDA 13.5 engines. Install a compatible NVIDIA driver and download the archive and `SHA256SUMS` from the same release. Run these commands in your download folder.

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

Open `http://127.0.0.1:8791` on this PC. Keep the terminal open while using Strata. Press Ctrl+C there to stop the server. Download the model separately.

## Start a conversation

1. For the standalone installer or portable ZIP, use **Settings → Update engine** to get the engine for your GPU. In all editions, select a compatible model in **Models**. Use **Settings** to adjust model preferences or [split work across GPUs](docs/MULTI_GPU.md).
2. In **Chat**, send a short prompt. For image questions, select a vision model and choose **+ → Take a photo**. Wait for the preview before pressing **Capture**. If the camera fails, try **Flip camera**. The photo attaches as a JPEG.
3. Check **Monitor** for memory use and request history. To connect another app, open **Serving** and copy the endpoint. Keep `127.0.0.1` for access from this PC only.

## Run the GUI regression tests

Use Node 24.22.3 and Edge or Chromium. From `app/host`, run the following in PowerShell.

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

Leave the host running. In another terminal in `app/host`, run `node scripts/pw-real-e2e.mjs`. Set `STRATA_URL` if the host uses a different address from `http://127.0.0.1:8791`.

Playwright checks Chat, Models, Settings, Monitor and Serving, plus Hakua chat and camera capture using a simulated video stream. Real GPU inference needs separate validation. See the [experimental GLM-5.4 CUDA tests](engine/tests/glm54/README.md). DFlash2 pack inspection alone cannot verify speculative decoding.

[Terminal](docs/TERMINAL_LAUNCH.md) · [Source setup](docs/SOURCE_INSTALL.md) · [Upstream Strata](https://github.com/Niko1221/Strata) · [MIT license](LICENSE)

Model licenses apply separately.
