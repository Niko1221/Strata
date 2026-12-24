# Hakua / Strata v0.14.1 — Windows x64 GUI

The camera dialog now waits for the first video frame before enabling Capture. If the first camera fails, Flip camera clears the error and retries. A Playwright test checks the retry, JPEG dimensions and stream shutdown using a canvas stream.

The browser regression checks the visible Chat, Models, Settings, Monitor and Serving screens. It fails on a missing screen, an unsuccessful initial HTTP response or an uncaught page error. The English and Japanese README files cover installation and local use.

## Windows downloads

Choose the per-user installer or extract the portable ZIP to a new folder and run `strata-desktop.exe`. Check the download against `SHA256SUMS`. These manual builds are unsigned. Back up settings and chats before updating.

This is a desktop preview. The host uses Node 24.22.3. The Harness comes from the SHA-256-verified v0.13.7b installer. GPU engines and model weights are separate. The GUI checks do not validate model inference, physical cameras or DFlash2 decoding. The full engine release qualification is outstanding.
