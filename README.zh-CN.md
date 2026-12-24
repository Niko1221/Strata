# Hakua / Strata

[English](README.md) · [日本語](README.ja.md) · [Windows x64 v0.14.1](https://github.com/zapabob/Strata/releases/tag/v0.14.1)

Hakua 可以在本机运行 AI 模型。打开 **Models** 选择模型和显卡，进入 **Monitor** 查看内存占用和请求记录。

## 在 Windows 上安装

1. 从上方发布页面下载安装程序或便携版 ZIP，同时下载 `SHA256SUMS`。此预览版未经数字签名。
2. 在下载目录中打开 PowerShell，执行 `Get-FileHash .\Strata-0.14.1-windows-x64-setup.exe -Algorithm SHA256`，将完整哈希值与 `SHA256SUMS` 中的对应条目核对。如果使用便携版，请替换为 ZIP 文件名。
3. 运行安装程序，或将 ZIP 解压到新文件夹并打开 `strata-desktop.exe`。模型权重需单独下载，建议先查阅[硬件要求](docs/AI_REFERENCE.md)。

## 开始使用

选择 **Chat → + → Take a photo** 拍照，照片会以 JPEG 格式添加到消息中。要针对图片提问，请选择支持视觉输入的模型。在 **Serving** 中可连接其他应用。仅在本机使用时，请保留地址 `127.0.0.1`。

浏览器回归测试覆盖五个界面。推理性能需要单独测试。GLM-5.4 与 DFlash2 支持仍处于实验阶段。

[模型列表](docs/MODELS.md) · [多显卡配置](docs/MULTI_GPU.md) · [命令行](docs/TERMINAL_LAUNCH.md) · [故障排查](docs/TROUBLESHOOTING.md) · [许可证](LICENSE)
