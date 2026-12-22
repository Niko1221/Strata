# Xing4.0-29B-A4B：编译、开发、部署与模型适配手册

- 日期：2026-12-19
- 适用仓库：`/home/emb/Strata`（以下命令默认在宿主机执行，标注 `strata-dev` 的在容器内执行）
- 适用模型：`XingChen-AGI/Xing4.0-29B-A4B` 官方 GGUF，当前常驻为 Q4_K 文件
- 目标硬件：NVIDIA Tesla T4 15 GiB（sm_75），64 核 Hygon，503 GiB RAM
- 配套文档：
  - [`XING4_STRATA_PORT_PLAN.md`](XING4_STRATA_PORT_PLAN.md)：可行性、架构与移植方案
  - [`XING4_CONTEXT_BENCH_2026-12-19.md`](XING4_CONTEXT_BENCH_2026-12-19.md)：上下文规模矩阵
  - [`XING4_IQ4XS_BENCH_2026-12-19.md`](XING4_IQ4XS_BENCH_2026-12-19.md)：IQ4_XS 量化实现、校验与三方同条件基准
  - [`XING4_50TOKS_CEILING_2026-12-21.md`](XING4_50TOKS_CEILING_2026-12-21.md)：57 槽速度档、scratch 修复与 Qwen4 对照
  - [`XING4_QWEN4_COMPARISON_2026-12-21.md`](XING4_QWEN4_COMPARISON_2026-12-21.md)：同机 Xing4 与 Qwen4 对比结论
  - [`XING4_MTP_SCRATCH_REGRESSION_2026-12-21.md`](XING4_MTP_SCRATCH_REGRESSION_2026-12-21.md)：乱码回归与 MTP 验证

> **2026-12-21 更新**：当前常驻已切到 IQ4_XS 57 槽速度档，上下文 32K、`--chunk 64 --spec 0`，
> 二进制 `/data/xing4/bin/strata-x874-fast57`，profile `terminal/strata-xing4-29b-a4b-iq4xs-fast57.json`
> （容器内 `/tmp/qprof-fast57.json`）。实测短问 45.7–46.8 tok/s、512-token 43.3–44.3 tok/s；
> 57 槽后专家池剩余 1,005 MiB，58 槽启动即 OOM。本文第 8、9 节保留的是 2026-12-19 的 Q4_K 基线，
> 最新数字与开关以 `XING4_50TOKS_CEILING_2026-12-21.md` 为准。

---

## 1. 目标与结论

本文把「从源码编译 Strata 的 Xing4 引擎 → 在开发容器里验证 → 用固定二进制部署 OpenAI 兼容服务 →
模型适配点与限制」收成一条可复现的路径。

结论：

1. **源码可编译**：`strata-dev` 容器内用 CUDA 12.8 / sm_75 构建通过，`ctest -R xing4` 为 **11/11 passed**。
2. **可部署**：固定二进制为 `/data/xing4/bin/strata-0.1.82-xing4`，通过
   `strata serve --profile ... --host 0.0.0.0 --port 8096` 常驻。
3. **外部可达**：容器内监听 `0.0.0.0:8096`，由 host-network 容器 `strata-portproxy` 映射到
   `10.2.106.146:8096`。
4. **当前配置**：32,768 上下文、51 专家槽/层、q8_0 KV、`--chunk 64 --spec 2`；模型 ID
   `xing4-29b-a4b-q6_k`，当前**未设置 API key**。
5. **模型适配已完成官方 GGUF 路径**：`general.architecture = xing4_0` 的家族识别、几何校验、前向、
   tokenizer 打包都已接通；**HF → GGUF 转换器（M4）仍未实现**，自训练/微调权重进入 Strata 前必须补。

> 生产容器 `strata` 当前是 `Exited (137)`，保持停止且未删除；构建与测试都在 `strata-dev` 内完成。

---

## 2. 环境与目录

### 2.1 宿主机

| 项 | 值 |
|---|---|
| GPU | Tesla T4，15,360 MiB，驱动 575.57.08 |
| 宿主机 `nvcc` | CUDA 10.1（过旧，不能编译本仓库 `.cu`） |
| 宿主机工具链 | 无 `ninja`；不要直接在宿主机编译 CUDA |
| 仓库 | `/home/emb/Strata` |
| 数据根 | `/data3/liyf/strata-docker/data` |

### 2.2 容器

| 容器 | 作用 | 当前状态 |
|---|---|---|
| `strata-dev` | 源码开发、编译、测试、当前 8096 服务 | `Up` |
| `strata` | 生产产物镜像（无编译器） | `Exited (137)`，**不要删除** |
| `strata-portproxy` | host-network 端口转发 | `Up` |

`strata-dev` 的挂载与参数由 `tools/docker/dev.sh` 管理：

```text
/home/emb/Strata                 -> /work/Strata
/data3/liyf/strata-docker/data   -> /data
--gpus all --ipc=host --shm-size=8g
HOME=/tmp, CUDAARCHS=75
```

容器内可见 `nvcc 12.8.93`、`g++ 11.4`、`cmake 4.4.3`、`ninja 1.13.2`、`Python 3.10.12`。

### 2.3 关键路径

| 用途 | 路径 |
|---|---|
| 当前模型（profile 使用） | `/data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf` |
| 模型实际文件 | `/data/xing4/Xing4.0-29B-A4B-Q4_K.gguf`（上面的路径是符号链接） |
| 备用 Q6_K | `/data/xing4/Xing4.0-29B-A4B-Q6_K.gguf` |
| 固定二进制 | `/data/xing4/bin/strata-0.1.82-xing4` |
| tokenizer pack | `/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer` |
| 运行 profile | `/work/Strata/terminal/strata-xing4-29b-a4b-q6_k.json` |
| 服务日志 | `/tmp/strata-xing4-8096.log` |
| 上下文测试脚本 | `/data/xing4/bench_context_matrix.py` |

> 文件名 `xing4_0-29b-q6_k.gguf` 是历史命名，**实际量化是 Q4_K**。不要为了“对齐名字”重命名或替换模型。

---

## 3. 开发容器初始化

```bash
cd /home/emb/Strata

tools/docker/dev.sh build     # 构建本地工具链镜像 strata-dev:local
tools/docker/dev.sh run       # 后台启动 strata-dev
tools/docker/dev.sh shell     # 进入容器，工作目录 /work/Strata
tools/docker/dev.sh exec nvcc --version
tools/docker/dev.sh status
```

可覆盖变量：

```bash
STRATA_DEV_IMAGE=... STRATA_DEV_NAME=... STRATA_DATA=... CUDA_IMAGE=... CUDAARCHS=75 \
  tools/docker/dev.sh run
```

只重进已有容器：

```bash
docker exec -it strata-dev bash
```

> `strata-dev` 是按 uid/gid 运行的开发环境，`HOME=/tmp`。不要用它替代生产容器 `strata`；
> 也不要删除 `strata` 容器或其中的产物。

---

## 4. 从源码编译 Xing4

### 4.1 配置

在 `strata-dev` 内执行（构建目录可换，本文固定为 `/tmp/xing4-cuda-build`）：

```bash
docker exec strata-dev bash -lc '
cmake -S /work/Strata/engine -B /tmp/xing4-cuda-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_BUILD_HY4_FLASH=ON \
  -DSTRATA_BUILD_XING4_0=ON
'
```

关键参数：

| 参数 | 值 | 说明 |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | 性能构建 |
| `CMAKE_CUDA_ARCHITECTURES` | `75-real` | T4 是 sm_75；不要用 preset 默认的 86/89 |
| `STRATA_BUILD_TESTS` | `ON` | 生成 `xing4_*_test` |
| `STRATA_BUILD_HY4_FLASH` | `ON` | 同仓库的参考/共存家族，构建它便于回归 |
| `STRATA_BUILD_XING4_0` | `ON` | 新增 Xing4 家族；仅在 NVIDIA CUDA 且非 HIP 分支可用 |

已验证的 `CMakeCache.txt` 关键项：

```text
CMAKE_BUILD_TYPE=Release
CMAKE_CUDA_ARCHITECTURES=75-real
CMAKE_GENERATOR=Ninja
STRATA_BUILD_TESTS=ON
STRATA_BUILD_HY4_FLASH=ON
STRATA_BUILD_XING4_0=ON
STRATA_BUILD_INKLING2=ON
STRATA_BUILD_HY4=OFF
STRATA_BUILD_LING32=OFF
STRATA_BUILD_SPLIT=OFF
```

### 4.2 构建

```bash
docker exec strata-dev bash -lc '
cmake --build /tmp/xing4-cuda-build -j 8
'
```

产物：

```text
/tmp/xing4-cuda-build/strata
/tmp/xing4-cuda-build/xing4_forward_smoke
```

### 4.3 测试

```bash
docker exec strata-dev bash -lc '
ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure
'
```

2026-12-19 实测结果：**11/11 passed，1.49 s**。

| 测试 | 覆盖 |
|---|---|
| `xing4_metadata_test` | GGUF 元数据/键解析 |
| `xing4_geometry_test` | 层数、MLA、MoE 几何 |
| `xing4_rope_test` | YaRN RoPE |
| `xing4_hc_test` | 超连接 |
| `xing4_router_test` | 路由与 top-k |
| `xing4_moe_test` | MoE 组合 |
| `xing4_mla_test` | MLA 前向 |
| `xing4_layer_test` | 单层前向 |
| `xing4_ihc_cuda_test` | mHC GPU 内核 |
| `xing4_moe_gpu_test` | MoE GPU 内核 |
| `xing4_layer_gpu_test` | 整层 GPU 前向 |

`xing4_forward_smoke` **不在 ctest 内**，需要真实 GGUF 手动跑：

```bash
docker exec strata-dev bash -lc '
/tmp/xing4-cuda-build/xing4_forward_smoke \
  /data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf 1 2 3
'
```

### 4.4 可选的仓库级检查

```bash
# 纯 host：家族识别、几何、导入逻辑，不需要 CUDA
python3 tools/check --only cmake-cpu

# CUDA 编译：显式指定 sm_75
STRATA_CHECK_CUDA_ARCHS=75-real python3 tools/check --only cuda-compile
```

### 4.5 固定二进制

编译产物不要直接拿来部署；先复制成带版本号的固定文件，再让 profile 指向它：

```bash
docker exec strata-dev bash -lc '
install -m 755 /tmp/xing4-cuda-build/strata /data/xing4/bin/strata-0.1.82-xing4
sha256sum /data/xing4/bin/strata-0.1.82-xing4
'
```

当前固定二进制 SHA256：

```text
da9c1a91a974fb4e7c67bd43fcc0fb4d77a801edc5a92d45168e4594c317f37b
```

> 重新编译后如需替换固定二进制，先停 8096 服务，再覆盖同一路径并核对 SHA；不要用 `cp` 覆盖正在执行的
> 二进制（会得到 `Text file busy`）。

---

## 5. 模型适配链路

### 5.1 家族识别

`engine/include/strata/artifact/model_family.hpp`

```text
"xing4_0" -> ModelFamily::Xing4_0
model_family_title() -> "Xing4.0-29B-A4B"
```

`engine/src/program/generate.cpp` 在 `family == ModelFamily::Xing4_0` 时调用
`strata::xing4_0::run()`；`--families` 也会列出 `xing4_0`。

### 5.2 GGUF 几何守卫

`engine/include/strata/artifact/gguf_reader.hpp` 的 `check_architecture_xing4_0()` 校验 Xing4 所有几何键，
`check_architecture_guards()` 按家族分派。关键元数据：

```text
general.architecture            = xing4_0
block_count                     = 41   (40 主干 + 1 MTP)
context_length                  = 262144
embedding_length                = 3584
feed_forward_length             = 9216
attention.head_count            = 32
attention.head_count_kv         = 1
attention.q_lora_rank           = 768
attention.kv_lora_rank          = 512
attention.key_length            = 576
attention.value_length          = 512
attention.key_length_mla        = 192
attention.value_length_mla      = 128
expert_count                    = 64
expert_used_count               = 4
expert_feed_forward_length      = 1024
expert_shared_count             = 1
expert_weights_scale            = 2.0
expert_weights_norm             = true
leading_dense_block_count       = 2
nextn_predict_layers            = 1
hyper_connection.count          = 4
hyper_connection.sinkhorn_iterations = 20
hyper_connection.epsilon        = 1e-6
rope.scaling                    = yarn / factor 64 / original_context 4096
                                  beta_fast 32 / beta_slow 1 / log_multiplier 0.1
```

### 5.3 构建接线

`engine/cmake/xing4_gguf.cmake`：

- 新增静态库 `strata_xing4_gguf`，链接到 `strata`。
- `STRATA_HAVE_XING4_0=1` 传播到 `strata_artifact` 与 `strata`。
- 主要源文件：

```text
engine/src/xing4_gguf/forward.cu
engine/src/xing4_gguf/ihc.cu
engine/src/xing4_gguf/mla_gpu.cu
engine/src/xing4_gguf/moe_gpu.cu
engine/src/xing4_gguf/layer_gpu.cu
engine/src/xing4_gguf/head_gpu.cu
engine/src/xing4_gguf/kv_cache.cu
engine/src/xing4_gguf/mat.cu
engine/src/xing4_gguf/mtp.cu
engine/src/xing4_gguf/prefill_moe.cu
engine/src/xing4_gguf/pgemm/*
engine/src/xing4_gguf/own/*
```

实现上与 `hy4flash_gguf` **独立**，不共用源文件；参考其 MLA + MoE + GGUF + 超连接骨架，但 Xing4 有独立的
mHC（Sinkhorn）、路由与 MTP 路径。

### 5.4 Tokenizer

- SentencePiece BPE（`model_type=2`），无 `merges.txt`，支持 byte fallback。
- 运行 pack：`/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer`。
- `strata serve` 能加载该 pack；但 `strata models inspect` 目前仍会报 `tokenizer/merges.txt` missing，
  这是 registry/inspect 的兼容性问题，**不要补假 merges 文件绕过**。

### 5.5 HF → GGUF 转换器（M4，未完成）

当前只验证了「官方 GGUF → Strata」路径。自训练、微调、裁剪权重要进入 Strata，必须补：

1. HF safetensors → GGUF 元数据与张量命名映射（`blk.N.*`、`ffn_*_exps`、`ffn_*_shexp`、`nextn.*`）。
2. tokenizer 打包（SentencePiece 模型 + 特殊 token，不生成假 merges）。
3. 以官方 GGUF 为 golden，做逐张量数值校验与 greedy 对齐。
4. 转换器落地前，**不要把「能跑官方 GGUF」表述成「任意 Xing4 权重都能跑」**。

---

## 6. 运行时配置与部署

### 6.1 Profile

`terminal/strata-xing4-29b-a4b-q6_k.json`（被 `.gitignore` 忽略，不要提交本地绝对路径）：

```json
{
  "exe": "/data/xing4/bin/strata-0.1.82-xing4",
  "args": [
    "--native",
    "/data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf",
    "--context", "32768",
    "--chunk", "64",
    "--expert-cache-slots", "51",
    "--spec", "2"
  ],
  "cwd": "/work/Strata/terminal",
  "env": {
    "STRATA_XING4_TOKEN_EMBD_HOST": "1",
    "STRATA_XING4_CACHE_POLICY": "global",
    "STRATA_XING4_CACHE_PROFILE": "1",
    "STRATA_XING4_OVERLAP": "1",
    "STRATA_XING4_KV": "q8_0"
  },
  "tokenizer": "/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer",
  "model_name": "xing4-29b-a4b-q6_k",
  "arch": "xing4_0",
  "log": "/work/Strata/terminal/strata-xing4-29b-a4b-q6_k.log",
  "port": 8096,
  "engine_silence_s": 1800,
  "drafting": "off",
  "gpu": 0
}
```

字段说明：

| 字段 | 作用 |
|---|---|
| `exe` | 固定引擎二进制 |
| `args` | 引擎参数；`--native` 后是 GGUF 路径 |
| `--context` | KV 容量（token） |
| `--chunk` | prefill 分块 |
| `--expert-cache-slots` | 每层专家缓存槽位；`0`/缺省为自动 |
| `--spec` | MTP 草稿数；`0` 关闭 |
| `env` | 引擎开关，见 §8 |
| `tokenizer` | SentencePiece pack |
| `model_name` | API 里的 `model` 字段 |
| `port` | 默认端口（可被 `--port` 覆盖） |
| `engine_silence_s` | serve 的引擎静默上限（秒）；长 prompt prefill 靠 PP 心跳刷新，1800 是兜底 |
| `drafting` | 当前 `off`，草稿由 `--spec` 在引擎内驱动 |

### 6.2 启动

```bash
docker exec strata-dev bash -lc '
cd /work/Strata
setsid nohup ./terminal/bin/strata serve \
  --profile terminal/strata-xing4-29b-a4b-q6_k.json \
  --host 0.0.0.0 --port 8096 --output jsonl \
  > /tmp/strata-xing4-8096.log 2>&1 < /dev/null &
'
```

要点：

- **必须** `--host 0.0.0.0`；默认是 `127.0.0.1`，容器外不可达。
- `--port 8096` 覆盖 profile 的端口。
- `--output jsonl` 输出生命周期事件，便于日志排查。
- 用 `setsid nohup ... &` 让进程脱离 `docker exec` 会话。

### 6.3 外部映射

```text
宿主机/外部 10.2.106.146:8096
  -> host-network 容器 strata-portproxy
  -> docker 网络 172.17.0.88:8096
  -> strata-dev 内 0.0.0.0:8096
```

确认：

```bash
docker inspect strata-portproxy --format '{{.HostConfig.NetworkMode}} {{.State.Status}}'
docker inspect strata-dev --format '{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}'

curl -sS http://127.0.0.1:8096/health
curl -sS http://10.2.106.146:8096/health
```

2026-12-19 实测：内外网均 `200`。

### 6.4 停止与恢复

只停 8096 服务、不删容器：

```bash
docker exec strata-dev bash -lc '
pkill -TERM -f "strata.py serve --profile terminal/strata-xing4-29b-a4b-q6_k.json" || true
'
```

进程名是 `strata.py serve`，不是 `strata serve`；匹配错会留下服务继续运行。轮询确认端口释放：

```bash
curl -sS -m 2 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8096/health || true
```

重新启动仍用 §6.2 的命令。**不要**为了停服务而 `docker stop strata-dev`，除非确实要下线整个开发环境；
生产容器 `strata` 保持停止且不删除。

### 6.5 长 prompt 的 PP 进度与静默上限

Xing4 引擎在 serve 模式下的 stdout 协议：

```text
READY <context>
PP <done> <total> <prompt_ms> <tok/s>   # 每个 prefill chunk 一行
T <id>                                  # 每个生成 token 一行
DONE ...                                # 请求结束
ERR <message>
```

`PP` 只在 serve 模式输出；一次性 CLI 不输出。serve 会把 `PP` 转成
`[strata] reading the prompt: ...` 进度行，并在 prefill 期间发送 SSE keep-alive（至少每 10 s 一次）。

profile 的 `engine_silence_s` 设为 `1800`：prefill 期间每个 chunk 的 `PP` 都会刷新静默计时；
1800 是兜底上限，不是预期耗时。长 prompt 客户端应使用流式请求，避免非流式读超时先于首 token 到期。

---

## 7. API 使用与验证

### 7.1 模型信息

```bash
curl -sS http://10.2.106.146:8096/v1/models
```

当前返回：

```json
{
  "object": "list",
  "data": [{
    "id": "xing4-29b-a4b-q6_k",
    "object": "model",
    "status": {"value": "loaded"},
    "max_model_len": 32768,
    "context_length": 32768,
    "max_context_length": 32768,
    "limit": {"context": 32768, "output": 32760}
  }]
}
```

### 7.2 Chat Completions

```bash
curl -sS http://10.2.106.146:8096/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "xing4-29b-a4b-q6_k",
    "messages": [{"role": "user", "content": "用一句话解释什么是 MoE。"}],
    "max_tokens": 64
  }'
```

当前**没有 API key**：

| 项 | 值 |
|---|---|
| Base URL | `http://10.2.106.146:8096` |
| API key | 无 |
| model | `xing4-29b-a4b-q6_k` |

如果要在 profile 里启用 key，加顶层字段：

```json
{ "api_key": "replace-me" }
```

重启后 `/v1/*` 需要 `Authorization: Bearer replace-me`（也支持 `x-api-key`）。暴露到不可信网络前必须加 key，
并同时检查 `allowed_hosts` / `cors_origins`。

### 7.3 Monitor

`strata monitor` 的默认地址是 `http://127.0.0.1:8095`，而本服务在 `8096`，所以必须显式传 `--url`：

```bash
docker exec strata-dev bash -lc '
./terminal/bin/strata monitor --url http://127.0.0.1:8096 --once
'
```

若报 `monitor component missing; install the optional terminal UI dependency`，说明缺少 `textual`/`rich`：

```bash
docker exec strata-dev bash -lc 'python3 -m pip install textual==8.2.8'
```

2026-12-19 实测 `--once` 能读到 `Model xing4-29b-a4b-q6_k READY`、T4 显存与功耗。

---

## 8. 性能与上下文矩阵

### 8.1 直接引擎

条件：55 槽、`--chunk 64`、197-token prompt、生成 128 token、`--spec 2`、overlap、global profile、
token embedding host；5 次热态。

```text
49.55 / 50.82 / 50.78 / 50.47 tok/s
中位 50.47 tok/s
```

16-token greedy 回归序列（2026-12-19 当前官方 Q4_K、4K/55/f16 复测）：

```text
5034 34 3758 124379 38000 124370 124901 38163 35 1750 56077 38000 124370 35 396 933
```

旧文档里的 `24 25 ...` 是更早模型/输入状态下的记录，不再适用于当前 `nat400-ids.txt` 与配置。

### 8.2 HTTP API

条件：16-token prompt、生成 128 token、连续 5 次。

```text
53.4 / 53.3 / 53.1 / 53.3 / 53.3 tok/s
中位 53.3 tok/s
```

16-token prompt 热态读取约 `1.34 s`。首个全新 prompt 的冷缓存曾见 `4.8 tok/s`，不计入稳态。

> API 的 `53.3` 与直接引擎的 `50.47` **条件不同**：前者 prompt 只有 16 token，后者 197 token；
> 不要把两者当成同一基准的回归对比。

### 8.3 上下文 / 槽位 / 吞吐

统一条件：Q4_K、T4 15 GiB、`STRATA_XING4_KV=q8_0`、`--chunk 64 --spec 2`、197-token prompt、
128 new tokens、3 次中位。

| context | q8 KV | 专家槽/层 | decode 中位 |
|---:|---:|---:|---:|
| 4,096 | 105 MiB | 55 | **49.97 tok/s** |
| 8,192 | 210 MiB | 54 | **47.92 tok/s** |
| 16,384 | 420 MiB | 53 | **45.92 tok/s** |
| 32,768 | 840 MiB | 51 | **43.59 tok/s** |
| 65,536 | 1,680 MiB | 48 | **39.29 tok/s** |
| 131,072 | 3,360 MiB | 40 | **29.06 tok/s** |
| 262,144 | 6,720 MiB | 25 | **14.85 tok/s** |

- 4K 的 q8 KV 与此前 f16 KV 的 `50.47` 基本一致，差异在机器漂移内。
- 64K 仍有约 39 tok/s；128K 只剩 40 槽；256K 只剩 25 槽，不建议常驻交互。
- 表中是「容量已分配、prompt 仍短」的 decode；真正把长上下文填满后，MLA 每 token 读取的 KV 更大，
  吞吐还会继续下降。
- 长上下文必须用 q8 KV：`STRATA_XING4_KV=q8_0`。
- 32K 常驻的**首次请求**会触发专家缓存冷加载：本次实测首个 32-token 请求约 83 s，随后同一 prompt
  稳定在 42–45 tok/s。冷启动不计入稳态吞吐。
- 2026-12-19 加入 PP 输出后，同条件复测 32K / 51 槽：`45.52 / 45.93 tok/s`，中位 `45.52 tok/s`，
  相对上表 `43.59` 没有下降。

### 8.4 长 prompt prefill 进度

条件：32K / 51 槽 / q8_0 KV / `--chunk 64 --spec 2`，T4 15 GiB；HTTP 流式请求，`max_tokens=1`。

| prompt tokens | 总耗时 | 唯一 PP 进度 | 结果 |
|---:|---:|---:|---|
| 4,216 | 302.8 s | 66 | 1 token，`length` |
| 17,297 | 2,013.4 s | 271 | 1 token，`length`，`cancel=False` |

- 4,216 token 的 prefill 平均约 `13.9 tok/s`；17,297 token 随上下文增长明显变慢，但 PP 持续刷新，
  没有触发 `engine_silence_s`，也没有 `said nothing` 或 `-9`。
- 17,297 token 的日志有 322 条进度行，其中 271 个唯一 `done` 值；多出的行是 serve 每 10 s 重复
  最后一次 PP 的心跳。
- 流式客户端在 2,013 s 内收到 345 次 SSE keep-alive/进度事件，连接未读超时；非流式客户端必须把
  读超时设到至少 2,100 s，否则会先于首 token 断开。
- 同期一笔真实的 15,916 token 请求也完成了 prefill（1,792 s，出 1 token），未出现静默误杀。

---

## 9. 运行时开关

| 开关 | 当前/默认 | 作用 |
|---|---|---|
| `STRATA_XING4_TOKEN_EMBD_HOST` | profile `1` | token embedding 使用 host pinned 内存 |
| `STRATA_XING4_CACHE_POLICY` | profile `global` | 全局专家池（否则按层） |
| `STRATA_XING4_CACHE_PROFILE` | profile `1` | 频次钉扎；`0` 关闭 |
| `STRATA_XING4_OVERLAP` | profile `1` | 路由回读与专家上传双流重叠 |
| `STRATA_XING4_KV` | 未设 → `f16` | `q8_0` / `f16` / `f32`；非法值回落 f16 并告警 |
| `STRATA_XING4_KV_F32` | 未设 | 旧开关；仅当 `STRATA_XING4_KV` 未设时生效 |
| `STRATA_XING4_PROFILE_ALLOC` | 缺省 `global` | `layer` 改为按层配额 |
| `STRATA_XING4_PROFILE_PIN` | 缺省 `actual_slots - 4` | 按层模式的钉扎数 |
| `STRATA_XING4_PROFILE_RESERVE` | 缺省 `0` | 全局模式预留不钉扎的槽 |
| `STRATA_XING4_PROFILE_INTERVAL` | 缺省 `4096` | 请求内 profile 刷新间隔（lookup 数） |
| `STRATA_XING4_SINKHORN_WARP` | 缺省 ON | `=0` 回退非 warp Sinkhorn |
| `STRATA_XING4_SINKHORN_SMALL` | 缺省 ON | `=0` 回退小尺寸路径 |
| `STRATA_XING4_VERIFY_HEADS` | 缺省 ON | verify 窗口逐头路径 |
| `STRATA_XING4_VERIFY_HEADS_MULTI` | 缺省 ON | verify 多头路径 |
| `STRATA_XING4_VERIFY_PIPE` | 缺省 OFF | opt-in verify 流水；需要 `OVERLAP=1` |
| `STRATA_XING4_ATTN_SPLIT` | 仅诊断 | `=4` 会改变 greedy token；`=12` OOM，不能作为默认 |
| `XING4_SPEC_STATS` | 仅基准 | MTP 统计输出，不要常驻 |
| `STRATA_XING4_EXPERT_SLOTS` | 被 `--expert-cache-slots` 覆盖 | 环境变量形式的槽位 |

调优原则：**新特性默认 opt-in；只有实测更快才改默认**。

---

## 10. 已知限制

1. **4K f16 的槽位上限是 55**。56 槽会报 `no room for 180 MiB of cache` 一类显存不足；55 是已验证上限。
2. **128K / 256K 必须用 q8 KV**，并显著降低槽位；256K 只有 25 槽，吞吐约 14.85 tok/s。
3. **`strata launch --model-path` 不接受自定义 Xing4 GGUF**：会报 `quantization not known`。用
   `strata serve --profile`。
4. **`strata runtime start` 要求已保存的 profile 名**；自定义 Xing4 profile 未注册，改用后台
   `strata serve`。
5. **`strata models inspect` 报 `tokenizer/merges.txt` missing**，但 `serve` 实际能加载 SentencePiece pack；
   这是 inspect/registry 的兼容性问题，不要补假文件。
6. **外部访问必须绑 `0.0.0.0`**，并确认 `strata-portproxy` 在运行；只绑 `127.0.0.1` 时外部会 disconnect。
7. **当前无 API key**：任何能访问 `10.2.106.146:8096` 的客户端都可调用；上不可信网络前必须加 key。
8. **monitor 默认端口是 8095**，本服务在 8096，必须 `--url`。
9. **T4 走 fp16 矩阵乘**，没有原生 bf16 加速；性能数字只对当前 T4 与 Q4_K 配置成立。
10. **MTP spec 只对 greedy 生效**；非 greedy 或剩余上下文不足时会回退单 token decode。
11. **HF → GGUF 转换器未实现**；当前只支持官方/同结构 GGUF。
12. **文件名与量化不一致**：`xing4_0-29b-q6_k.gguf` 实际是 Q4_K，不要按名字误判。
13. **长 prompt 的 TTFT 很长**：4,216 token 约 303 s，17,297 token 约 2,013 s。引擎在算，PP 会持续更新；
    长 prompt 客户端应使用流式请求，或把非流式读超时设到 2,100 s 以上。

---

## 11. 故障排查

### 11.1 加载 OOM / `no room for 180 MiB of cache`

- 先降 `--expert-cache-slots`（每次 1 槽），直到引擎 `READY`。
- 长上下文（≥64K）改用 `STRATA_XING4_KV=q8_0`，并同步降槽位。
- 确认 GPU 上没有其他 Xing4 进程占用显存。

### 11.2 8096 disconnect / 外部不可达

1. 容器内进程是否存活：

   ```bash
   docker exec strata-dev bash -lc 'ps -ef | grep "strata serve" | grep -v grep'
   ```

2. 日志尾部：

   ```bash
   docker exec strata-dev bash -lc 'tail -50 /tmp/strata-xing4-8096.log'
   ```

3. 容器内自测：

   ```bash
   docker exec strata-dev bash -lc 'curl -sS http://127.0.0.1:8096/health'
   ```

4. 外部自测：

   ```bash
   curl -sS http://10.2.106.146:8096/health
   ```

5. 若容器内 200、外部失败：检查启动是否带 `--host 0.0.0.0`，以及 `strata-portproxy` 是否 `Up`。

### 11.3 monitor 报组件缺失

```bash
docker exec strata-dev bash -lc 'python3 -m pip install textual==8.2.8'
```

并确认使用 `--url http://127.0.0.1:8096`。

### 11.4 `quantization not known`

不要用 `strata launch --model-path` 加载自定义 Xing4 GGUF；改用：

```bash
strata serve --profile terminal/strata-xing4-29b-a4b-q6_k.json --host 0.0.0.0 --port 8096
```

### 11.5 长 prompt 在约 645 s 被引擎已停止 (-9)

现象：17,249 token 请求在 `645.9 s` 被 serve 结束，日志为
`the engine said nothing for 645 s during the request; the server ended the engine.`，
随后引擎 `exit code -9`，但 GPU 一直是 100%。

根因：Xing4 的 prefill 原先不输出 `PP` 进度行。serve 的静默容忍是

```text
engine_silence_s + prompt_tokens / 50
```

默认 `engine_silence_s=300` 时，17,249 token 的容忍上限是 `300 + 17249/50 = 644.98 s`，
与 645.9 s 完全吻合。引擎在算，但 serve 看不到任何输出，于是误杀。

修复：

- 引擎每个 prefill chunk 输出 `PP <done> <total> <ms> <tok/s>`；
- serve 转成 `reading the prompt: ...` 并刷新静默计时；
- profile 设置 `engine_silence_s=1800` 作为长 prompt 兜底。

验证：4,216 token 请求约 303 s 完成，日志有 66 条 PP 进度；17,297 token 请求 2,013.4 s 完成，
有 271 个唯一 PP 进度，`cancel=False`，不再出现 `said nothing` 或 `-9`。长 prompt 客户端应使用流式请求。

### 11.6 输出异常 / 数值漂移

- 先用 16-token greedy 回归序列核对确定性。
- 检查是否误设 `STRATA_XING4_ATTN_SPLIT`、`VERIFY_PIPE` 等诊断开关。
- 对比同一 prompt 在 `hy4flash` 与 Xing4 上的 tokenizer 输出，确认没有加载错 pack。

---

## 12. 复现与回滚

### 12.1 最小复现

```bash
cd /home/emb/Strata

tools/docker/dev.sh run

docker exec strata-dev bash -lc '
cmake -S /work/Strata/engine -B /tmp/xing4-cuda-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_BUILD_HY4_FLASH=ON \
  -DSTRATA_BUILD_XING4_0=ON
cmake --build /tmp/xing4-cuda-build -j 8
ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure
install -m 755 /tmp/xing4-cuda-build/strata /data/xing4/bin/strata-0.1.82-xing4
'

docker exec strata-dev bash -lc '
cd /work/Strata
setsid nohup ./terminal/bin/strata serve \
  --profile terminal/strata-xing4-29b-a4b-q6_k.json \
  --host 0.0.0.0 --port 8096 --output jsonl \
  > /tmp/strata-xing4-8096.log 2>&1 < /dev/null &
'

curl -sS http://10.2.106.146:8096/health
curl -sS http://10.2.106.146:8096/v1/models
```

### 12.2 回滚到原配置

- 如需回滚到 4K：恢复 profile 的 `--context 4096`、`--expert-cache-slots 55`，且不设 `STRATA_XING4_KV`（f16）。
- 按 §6.4 停服务，再按 §6.2 启动。
- 若要回滚二进制，使用固定路径的前一版本副本；没有副本时重新编译并覆盖。
- 保留 `.bak`、`tools/xing4_0/` 与 `strata` 容器，不要删除。
- 回滚后重新检查：进程存在、端口监听、`/health` 200、`/v1/models` 为 `loaded`。

---

## 13. 参考文件与提交

### 源码

- `engine/CMakeLists.txt`
- `engine/cmake/xing4_gguf.cmake`
- `engine/include/strata/artifact/model_family.hpp`
- `engine/include/strata/artifact/gguf_reader.hpp`
- `engine/src/program/generate.cpp`
- `engine/src/xing4_gguf/`
- `tools/docker/dev.sh`
- `tools/docker/Dockerfile.dev`

### 文档

- `docs/XING4_STRATA_PORT_PLAN.md`
- `docs/XING4_CONTEXT_BENCH_2026-12-19.md`

### 提交

```text
b2c85dcc8 Xing4: pin the global expert pool by frequency and prefer the warp Sinkhorn
6ec08f0fd Xing4: record the 53 tok/s serve benchmark
041793b30 Xing4: measure the context and expert-slot tradeoff
2f9ba12e2 Xing4: archive the context-size benchmark process
```

### 运行产物

- `/data/xing4/bin/strata-0.1.82-xing4`
- `/data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf`
- `/data/xing4/nat400-ids.txt`
- `/data/xing4/bench_context_matrix.py`
- `/tmp/xing4-cuda-build/strata`
- `/tmp/strata-xing4-8096.log`
