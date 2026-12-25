# Hakua / Strata v0.14.1 — Windows x64 preview

The camera dialog now waits for the first video frame before enabling Capture. If the first camera fails, Flip camera clears the error and retries. A Playwright test checks the retry, JPEG dimensions and stream shutdown using a canvas stream.

The browser regression checks the visible Chat, Models, Settings, Monitor and Serving screens. It fails on a missing screen, an unsuccessful initial HTTP response or an uncaught page error. The English, Japanese and other README files cover installation and local use.

## Windows downloads

| File | How to start |
| --- | --- |
| `Strata-0.14.1-windows-x64-setup.exe` | Run the per-user installer, then open Strata. |
| `Strata-0.14.1-windows-x64-portable.zip` | Extract to a new folder and run `Strata\strata-desktop.exe`. |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | Extract everything to a short local path, close Strata and run `Start-Strata.cmd`. |
| `SHA256SUMS` | Compare each download with its own SHA-256 row before opening it. |

The installer and portable ZIP do not carry the engine: use **Settings → Update engine** to install the engine for the GPU. The All-in-One ZIP bundles the Flash Next and Q4 Lite CUDA 13.5 engines and requires Windows 10 or 11 with `tar.exe` and Windows PowerShell. On first start it verifies the bundled files and copies both engines and the runtime DLLs to `%LOCALAPPDATA%\Strata\AIO\`, then launches the app. Later starts reuse that copy.

These manual builds are unsigned. Back up settings and chats before updating. Install the NVIDIA driver and download model weights separately.

## Ubuntu 24.04

Ubuntu packages are not included in this release. They require a Linux build with `tools/release/build_ubuntu.py` and Ubuntu 24.04 test hardware; the candidate release manifest keeps their four asset names unqualified.

Direct OpenAI and Claude connections use the model's reported context window or a documented limit for recognized IDs. Plain chat can carry more than 40 messages when they fit.

The host uses Node 24.22.3. Engine release qualification is outstanding. The GUI checks use a simulated camera and cover chat and navigation.
