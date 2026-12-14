# Hakua / Strata 0.11.22

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> 本翻译为摘要。完整变更与基准数据请参阅[英文 README](README.md) 或 [日本語 README](README.ja.md)。

面向 Windows 的 Strata 分支，支持本地聊天、文件分析与代理任务，桌面应用与 Terminal 共享同一模型库。

## 0.11.22 核心更新

- **① HC 4 通道残差软限幅与非有限值防护（`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`）**：在 `STRATA_HP_RESIDUAL=1` 的双随机混合基础上，正常域（`|x| <= 32768`）保持逐比特一致；超阈值时在 FP16 上限前执行 C¹ 平滑软限幅（`< 60000`）并即时阻断 `NaN/±Inf`，同时支持 `STRATA_HP_RESIDUAL_MIX_NUM` 调节跨通道同步强度，缓解 4 残差漂移导致的混杂语感。
- **② 光锥 v2.3 连续 fail-open 检测与自动重置（`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`）**：纯设备端（零 D2H 同步、兼容 CUDA Graph）监控 `INFINITY` 上界发散，非有限查询即时重置，连续 2 步全量 fail-open 时自动重置 `d_has_prev_q` 与时间状态，使光锥在下一步干净重收敛。
- **③ GDN 递推状态严格 FP32 保持（`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`）**：主引擎与 Q4 引擎统一采用 IEEE 754 `expf(min(gate, 0))` 与非有限状态保护（`STRATA_GDN_STRICT_FP32=1` 默认开启），从根源抑制长上下文累积误差。
- **2-GPU Windows 原生伪 P2P/SI 与 sm_86 Blackwell 兼容层**：在 RTX 5060 Ti 16GB + RTX 3080 10GB（`--layer-split auto` + `--ple-io direct`，支持 BF16 n-gram 与 BF16 mmproj）上实现 **267.45 tok/s**（`dual_layer_suffix`，64/64 exact IDs 逐比特一致）。

## 安装与更新

结束进行中的请求，从托盘退出 Strata，并核对 SHA-256 校验值。

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.22) - [English](README.md) - [日本語](README.ja.md) - [安装指南](docs/HAKUA_INSTALL.md)
