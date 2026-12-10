# Qwen4-35B-A3B 在 Strix Halo（AMD Ryzen AI Max+ 395, gfx1151）Windows 上的适配说明

本文记录一套在 **AMD Ryzen AI Max+ 395** 迷你主机（AOOSTAR AI 395，Windows 11）上端到端开发和
验证过的 Qwen4-35B-A3B（Unsloth UD-Q4_K_XL）配置：前置条件、编译、模型准备、确切的运行参数、
128 GB UMA 下的内存行为、可复现的实测数据，以及实际踩过的坑。实测使用的是引擎 0.1.73
（基于 v0.2.25 的源码构建）；q4_lite 引擎和下文用到的 Qwen4 工具链自 v0.2.26 起已进入 main，
因此本文也可作为手工 GGUF 路径的完整示例。

安装包路径与 Qwen3.8-Flash-Next 的数据见 [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md)；
本文补充的是 Qwen4 的模型准备和 MTP 相关的实测。

## 硬件与系统

| | |
|---|---|
| SoC | AMD Ryzen AI Max+ 395（Strix Halo），16 核 32 线程 Zen 5 |
| 核显 | Radeon 8060S，40 CU RDNA 3.5，目标 `gfx1151`（`--serve` 日志里显示 `gfx1151 (Strix Halo)`） |
| 内存 | 128 GB LPDDR5X 统一内存；BIOS UMA 划分 **96 GB 给 GPU / 32 GB 给系统** |
| 系统 | Windows 11 |

96 GB 的 UMA 划分是整个模型能"住在显存里"的前提：Qwen4-35B-A3B 的全部 10240 个专家
（19.92 GiB）加上权重、输出头、MTP 草稿器和两路 256K int8 K/V 缓存，总计约 27 GiB，
加载完成后帧缓冲仍空闲约 68.7 GiB。

先在 BIOS 把 UMA 帧缓冲设为 96 GB（AOOSTAR 在 AMD CBS / GPU 配置菜单里）。划分太小下面的配置都跑不起来。

## 工具链

- ROCm/HIP **10.3.0a20261203**（Windows nightly 构建），本机通过 Python venv 使用
  （`tools/strata-rocm-venv`）。
- CMake + Ninja。链接阶段需要把 Windows SDK 的 `bin\x64` 加到 `PATH`
  （例如 `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64`）。
- 按本机 GPU 配置引擎：

  ```sh
  # 本机使用的构建目录为 build-hip-win
  cmake -S engine -B build-hip-win -G Ninja \
    -DSTRATA_GEOMETRY=q4_lite \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151
  ninja -C build-hip-win strata.exe
  ```

本文测得的引擎自报版本为 0.1.73（对应发布版 v0.2.25）；v0.2.26 起上游发布已直接内置
q4_lite 引擎和 Qwen4 工具链。

## 模型准备（Qwen4-35B-A3B UD-Q4_K_XL）

q4_lite 几何读取的是**拆开命名**的张量、且主干正好 40 层；而 Unsloth 的 GGUF 里保留了 4 个
融合张量和文件内的 MTP 块（`blk.40`）。本机验证通过的流水线：

1. **拆分**头分片：`terminal/tools/qwen4_split_gguf.py`。它重写分片 1（全部 40 层），把
   `attn_qkv_gate`、`ssm_beta_alpha`、`hc_attn_down_inject`、`hc_ffn_down_inject` 沿 ne1
   拆开，删掉 `blk.40`，并把 `block_count` 从 41 改成 40，使引擎的 `read_geometry` 得到
   q4_lite 的层数。分片 2（PLE 表）原样复制。
2. **打包**：用 terminal 的 intake / `iq_pack.py --compat-bf16` 处理拆分后的 GGUF
   （`--compat-bf16` 会把引擎按 BF16 读取的超连接、SSM 部分转成 BF16）。
3. **专家 profile**：`make_profile.py --no-base --n-layer 40 --n-expert 256`。
   `--n-layer 40` 是 q4_lite 的主干层数（默认值对应 48 层的 Flash-Next 几何）。
   40 × 256 = 10240 个排名槽位，正好等于专家缓存大小——缓存被完全填满，永不淘汰。
4. **MTP 草稿器运行时**：`terminal/tools/qwen4_mtp_rt.py` 从**原始**（未改写）分片 1 的
   `blk.40` 读取权重，生成草稿器需要的 `dense.bin` / `experts.bin`。

## 运行参数（已验证）

```sh
strata.exe --serve --pack <pack 目录> --native <分片1> --ple-gguf <分片2> \
  --expert-profile <profile.bin> --mtp <rt 目录> --mtp-hnorm stream \
  --expert-cache 10240 --mmap-experts --prefill auto \
  --spec 3 --spec-min-p 0.0 --max-context 262144 \
  --batch 2 --batch-mtp --conversation-cache-mib 4096 \
  --kv int8 --vram-reserve-mib 256
```

环境变量：

```sh
STRATA_UMA_REGISTER=1      # 96 GB 划分下 Windows 上必须开
STRATA_IGPU_PROMPT_SET=1   # gfx1151 矩阵核 prompt 集（prefill 快很多）
STRATA_STAGE_PIN=0
STRATA_MTP_FULL_HEAD=1     # 用完整 248,320 词表头做草稿（接受率更高）
```

这些参数**在 395 上**的必要性：

- **`STRATA_UMA_REGISTER=1` 不是可选项。** 96 GB 帧缓冲划分下，默认分配路径会被 Windows
  提交限制挡住，引擎启动即失败。UMA 注册是让全部专家常驻的唯一办法。
- **gfx1151 架构默认值**会自动打开"精确速度"内核、矩阵核 prompt 集、双槽并发路径、
  `STRATA_HC_Q8=1`（8-bit 超连接权重），以及 **`STRATA_HIP_FAST_DEC=1`**——这正是本机上
  MTP 草稿器的 BF16 超连接读取会走 `rdna_gr.cu`、超连接几何 bug 在这里最先暴露的原因。
  （`rdna_gr.cu` 现已从 `kCompiledGeometry` 推导 `N/HC/LR`，bug 在 main 中已修复；使用硬编码
  的 Flash-Next 维度时，本机会出现草稿全废、接受率约 4%。）
  （`STRATA_GFX1151_DEFAULTS=0` 可关闭整套默认；单个开关可用 `NAME=0` / `NAME=1` 覆盖。）
- **256K 是训练上下文上限。** 1M 需要 `--rope-scaling yarn --rope-scale 4`；引擎会警告
  262,144 以外位置已超出训练分布，且 YaRN 有质量代价。本机刻意停在 256K。
- **`--batch 2 --batch-mtp`**：两路并发、每路自带 MTP 草稿器（两个槽会话各 3.03 GiB，
  草稿器各 307 MiB，都从同一 96 GB 池里出）。
- **`--kv int8`**：两个 256K 上下文仍能放进预算（每 cell 约 1056 字节）；fp16 KV 大约翻倍。

## 128 GB UMA 下的内存行为

- 加载完成后——10240 个专家全部驻留、两个槽会话、两个草稿器——引擎报告
  **空闲显存约 68.7 GiB**（96 GiB 划分之内）。
- 观察到 Windows 提交上限为 95.6 GiB，剩余约 46.5 GiB 余量；页面文件最多还能扩 64 GiB。
- **页锁定内存的坑：** 同时跑第二个 GPU 服务（例如另一个 Strata 实例服务别的模型）会占住
  Windows 的 pinned-memory 配额，再启动就会报
  `mapped staging allocation failed [pinned-memory-exhausted]`。先停掉其它推理服务。
- 剩下的显存**不需要"填满"**：专家缓存已经是穷举式的（10240/10240 槽，无淘汰）。那 68 GiB
  是留给更多并发槽或更大缓存的余量，不是模型本身需要的。

## 本机实测

| 指标 | 结果 |
|---|---|
| 单请求 decode（400 token 稳态） | **75.8 tok/s**（无 MTP 为 53.4） |
| 草稿接受率，`--spec 3` | 64.7%（`--spec 2` 为 80.4%） |
| 双请求并发 | 各 45.2 tok/s，**聚合 90.3 tok/s** |
| 57,491 token 提示词 | prefill 1064.7 tok/s；针测试精确召回 |
| 102,891 token 提示词（复用 16K 前缀） | prefill 1024.8 tok/s；针测试精确召回 |

## 其它硬件的情况

`rdna_gr.cu` 从 `kCompiledGeometry` 推导 `N/HC/LR`，在任何构建上都正确。只有 BF16 超连接读取
走 RDNA 内核的路径才会出现症状（草稿全废、接受率约 4%）：gfx11/gfx12 且
`STRATA_HIP_FAST_DEC=1` 的构建（gfx1151 Windows 默认如此）。不启用该路径的构建中，
几何推导是 no-op。
