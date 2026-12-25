# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Polski](README.pl.md) · [Português (Brasil)](README.pt-BR.md) · [简体中文](README.zh-CN.md)

在本机运行 AI 模型，在 **Chat** 中提问，并在 **Monitor** 中查看内存占用和生成速度。其他应用可通过本机兼容 OpenAI 或 Anthropic 的 API 连接。

[下载](https://github.com/zapabob/Strata/releases) · [v0.14.1 预览版说明](_docs/RELEASE_NOTES_v0.14.1.md) · [故障排查](docs/TROUBLESHOOTING.md)

## 选择 Windows x64 安装包

v0.14.1 桌面预览版未签名。更新前请备份聊天记录和设置。请先查阅[硬件要求](docs/AI_REFERENCE.md)和[模型大小](docs/MODELS.md)。All-in-One ZIP 包含适用于 NVIDIA GPU 的 CUDA 13.5 引擎 Flash Next 与 Q4 Lite。GPU 驱动需单独安装。所有安装包都需要另行下载模型。

| 安装包 | 启动方式 |
| --- | --- |
| `Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip` | 全部解压到较短的本地路径，关闭 Strata 后运行 `Start-Strata.cmd`。 |
| `Strata-0.14.1-windows-x64-setup.exe` | 为当前 Windows 账户运行安装程序，然后打开 Strata。 |
| `Strata-0.14.1-windows-x64-portable.zip` | 解压到新文件夹，打开 `Strata\strata-desktop.exe`。 |

打开安装包前，请从同一版本下载 `SHA256SUMS`。在下载文件夹中打开 PowerShell，运行对应的命令，并将完整的 **Hash** 值与同名文件条目核对。

```powershell
Get-FileHash .\Strata-All-in-One-v0.14.1-windows-x64-cuda135.zip -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256
Get-FileHash .\Strata-0.14.1-windows-x64-portable.zip -Algorithm SHA256
```

## Ubuntu 24.04 x86_64

Ubuntu 安装包不包含在 v0.14.1 版本中；请在 Ubuntu 24.04 上使用 `tools/release/build_ubuntu.py` 构建。Ubuntu 的 All-in-One 压缩包包含浏览器界面、Node、Control 以及两个 CUDA 13.5 引擎。请安装兼容的 NVIDIA 驱动，并从同一版本下载压缩包和 `SHA256SUMS`。在下载文件夹中运行以下命令。

```sh
archive=Strata-All-in-One-v0.14.1-ubuntu-x86_64-cuda135.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
mkdir strata-0.14.1 &&
tar -xzf "$archive" -C strata-0.14.1 &&
./strata-0.14.1/start-strata.sh
```

在本机浏览器中打开 `http://127.0.0.1:8791`。使用 Strata 期间请保持终端开启，按 Ctrl+C 可停止服务器。模型需另行下载。

## 开始对话

1. 使用独立安装程序或便携版 ZIP 时，在 **Settings → Update engine** 中获取适合当前 GPU 的引擎。各版本都可在 **Models** 中选择兼容的模型。在 **Settings** 中调整模型偏好，或[将工作分配到多块 GPU](docs/MULTI_GPU.md)。
2. 在 **Chat** 中发送简短消息。询问图片时，请选择视觉模型并点击 **+ → Take a photo**。等待出现预览后再点击 **Capture**。如果摄像头失败，可尝试 **Flip camera**。照片以 JPEG 格式附加。
3. 在 **Monitor** 中查看内存占用和请求历史。如需连接其他应用，打开 **Serving** 并复制接口地址。仅限本机访问时请保留 `127.0.0.1`。

## 运行 GUI 回归测试

请使用 Node 24.22.3 以及 Edge 或 Chromium。在 `app/host` 目录中打开 PowerShell 并运行以下命令。

```powershell
npm ci
npm run typecheck
npm run build
node tests/browser/camera-capture.mjs
node tests/browser/hakua-nav-regression.mjs
npm run serve
```

保持主机运行。在另一个终端中进入 `app/host`，运行 `node scripts/pw-real-e2e.mjs`。如果主机地址不是 `http://127.0.0.1:8791`，请设置 `STRATA_URL`。

Playwright 会检查 Chat、Models、Settings、Monitor 和 Serving 界面，以及 Hakua 聊天和使用模拟视频流的摄像头拍照。真实 GPU 推理需另行验证。请参阅 [GLM-5.4 实验性 CUDA 测试](engine/tests/glm54/README.md)。仅检查 DFlash2 包无法验证推测解码。

[命令行](docs/TERMINAL_LAUNCH.md) · [从源码安装](docs/SOURCE_INSTALL.md) · [上游 Strata](https://github.com/Niko1221/Strata) · [MIT 许可证](LICENSE)

模型许可证另行适用。
