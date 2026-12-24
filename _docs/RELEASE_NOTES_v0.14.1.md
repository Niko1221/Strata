# Hakua / Strata v0.14.1 — Windows x64 and Ubuntu x86_64 preview

The camera dialog now waits for the first video frame before enabling Capture. If the first camera fails, Flip camera clears the error and retries. A Playwright test checks the retry, JPEG dimensions and stream shutdown using a canvas stream.

The browser regression checks the visible Chat, Models, Settings, Monitor and Serving screens. It fails on a missing screen, an unsuccessful initial HTTP response or an uncaught page error. The English and Japanese README files cover installation and local use.

## Windows downloads

Choose the per-user installer or extract the portable ZIP to a new folder and run `strata-desktop.exe`. Check the download against `SHA256SUMS`. These manual builds are unsigned. Back up settings and chats before updating.

## All-in-One packages

The planned Windows and Ubuntu 24.04 packages include the Flash Next and Q4 Lite CUDA 13.5 engines. Extract the package and run `Start-Strata.cmd` on Windows or `./start-strata.sh` on Ubuntu. On Ubuntu, open `http://127.0.0.1:8791` in your browser. Install the NVIDIA driver and download model weights separately.

Direct OpenAI and Claude connections use the model's reported context window or a documented limit for recognized IDs. Plain chat can carry more than 40 messages when they fit.

The host uses Node 24.22.3. Engine release qualification is outstanding. The GUI checks use a simulated camera and cover chat and navigation.
