# Xing4-29B-A4B 全流程：下载 → 量化 → 编译 → 服务 → 测试

一套在 `strata-dev` 容器 + Tesla T4 上跑通 Xing4.0-29B-A4B 的完整流水线脚本。
每一步独立、幂等、可单独重跑；结果都落在容器的 `/data/xing4/pipeline/` 下。

## 目录

| 脚本 | 作用 | 产物 |
|---|---|---|
| `00_preflight.sh` | 预检：工具链、Python 依赖、GPU/显存、磁盘余量，缺啥报啥 | PASS/FAIL |
| `10_download.py` | 从 ModelScope 下载 HF 源权重（24 个文件，约 58 GiB BF16） | `/data/xing4/pipeline/hf/Xing4.0-29B-A4B/` |
| `20_quantize.sh` | HF BF16 → GGUF IQ4_XS（可切 q6_k/q4_k） | `/data/xing4/pipeline/gguf/xing4_0-29b-iq4_xs.gguf` |
| `30_build.sh` | 编译 Strata 引擎（增量，sm_75） | `/data/xing4/pipeline/bin/strata-xing4` |
| `40_serve.sh` | 生成 profile + tokenizer pack 并启动服务 | `http://<容器IP>:8096`，日志 `/tmp/pipeline-*.log` |
| `50_bench.py` | 性能基准（decode 吞吐 / TTFT / ITL）+ 精度冒烟（贪心对答案） | stdout 表格 |

## 依赖与前提

```bash
# 容器（工具链已在 strata-dev 里）：
docker exec -it strata-dev bash

# 首选：先跑预检，它会告诉你缺什么（实测有效：当场抓出 sentencepiece/modelscope 未装、
# 显存被 8096 常驻服务占着、磁盘够不够）：
bash 00_preflight.sh

# Python 依赖（venv 的 site-packages 只读时，装进流水线目录，脚本会自动挂 PYTHONPATH）：
pip install --target /data/xing4/pipeline/pydeps modelscope sentencepiece numpy
# numpy 已在容器 venv 里；编译工具 cmake/ninja/nvcc 容器已装
```

## 一键全流程

```bash
cd /work/Strata/tools/xing4_0/pipeline
./run_all.sh          # 按 10→50 顺序跑；任何一步失败即停
```

## 分步执行

```bash
# 1. 下载（约 58 GiB；已存在且校验齐全则跳过）
python3 10_download.py --out /data/xing4/pipeline/hf

# 2. 量化（约 1-2 小时，XING4_QUANT_WORKERS 加速；二次运行直接复用）
./20_quantize.sh iq4_xs          # 或 q6_k

# 3. 编译（首次约 30-60 分钟，之后增量秒级）
./30_build.sh                    # 默认 sm_75；CUDAARCHS=80 ./30_build.sh 换卡

# 4. 启动服务（停旧 8096 → 写 profile → 拉起 → 探活）
./40_serve.sh                    # PORT=9096 ./40_serve.sh 换端口

# 5. 测试
python3 50_bench.py --base http://127.0.0.1:8096
```

## 各步骤要点

- **下载**：ModelScope 的 `XingChen-AGI/Xing4.0-29B-A4B`（国内快）；`--source hf` 可切
  HuggingFace（需要网络可达 `XingChen-AGI/Xing4.0-29B-A4B`）。下载完自动点数对账（24 文件 +
  config/tokenizer）。
- **量化（纯 Python，无需先编译 Strata）**：`terminal/tools/xing4_convert.py --outtype
  iq4_xs` —— 量化编码器是 `tools/xing4_quant.py` 里对 ggml 参考实现的逐字节一致的 numpy 移植，
  依赖只有 `numpy` 和 `sentencepiece`。row 分片 + 多进程；产物先 `--check` 与官方 GGUF 对张量
  计划，再落盘。IQ4_XS 约 15.6 GiB。
- **编译**：`/tmp/xing4-pipeline-build` 构建目录（复用增量）；产物拷到
  `/data/xing4/pipeline/bin/`。改引擎代码后只需重跑此步 + 重启服务。**编译只为运行（--serve），
  与量化无关**；量化产物本身任何已构建的引擎都能加载。
- **服务**：首次启动会自动从量化 GGUF 生成 tokenizer pack（`strata_tokenizer.py`，同样是
  纯 Python，输出 `tokenizer/{vocab,scores,token_type,tokenizer}.json` + chat_template）。
  profile 内置 2026-12-22 验证过的速度档 env（56 槽全局专家池、KV q8_0、live split、req
  pool、长 prompt 借池、`STRATA_XING4_GPU_SAMPLE=1`）。`stop` 子命令只停当前档位（按
  profile 与 GGUF 精确匹配，不误伤同二进制的其他档位）。GPU 采样说明：非 greedy 请求在设备上
  采样，否则 131k 词表的 host 排序会把 decode 拖到一半速度。
- **测试**：`50_bench.py` 分两块——
  - 性能：128/512-token decode 吞吐（greedy 与 sampled 各测）、短/长 prompt TTFT、流式 ITL
    p50/p99；
  - 精度：贪心固定 prompt 冒烟（数数序列逐 token 校验 + 算术 37*19=703，thinking 用例需
    给够 max_tokens，推理段先消耗），不通过报非零退出码。
  Tesla T4 + IQ4_XS 的参考值（2026-12-22 实测）：decode 47-49 tok/s（greedy）、
  46-49 tok/s（sampled，GPU 采样）、thinking 34-41 tok/s。

## 已知限制

- `10_download.py` 的断点续传依赖 modelscope 自身；重跑即可续。
- 量化步骤内存需求约 64 GiB（12 分片逐个处理，峰值单分片 + 输出缓冲）。
- 8096 若被别的档位占用，先 `docker exec strata-dev bash /data/xing4/svc8096.sh stop`；
  本流水线自己的实例用 `./40_serve.sh stop`（按 profile + GGUF 精确匹配，不动别的档位）。
- 8096 常驻服务与 `40_serve.sh` 同卡：启动前 GPU 需有 ~15 GiB 空闲显存（preflight 会提醒）。
  换端口起第二份前先停第一份——15 GiB 的 T4 只够一份。
