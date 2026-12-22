# Xing4-29B-A4B 与 Qwen4-35B-A3B 同机对比报告（2026-12-21）

本报告记录在同一台 Tesla T4（sm_75，15 GiB，70 W 上限）上，Strata 8096 服务分别常驻
Xing4-29B-A4B IQ4_XS 与 Qwen4-35B-A3B IQ4_XS 时的短问、512-token 与 4.3K prompt 实测对比。
两份模型都运行在 32K 上下文和各自的生产常驻 profile 下，测试脚本、端口、会话温度口径一致。

配套背景：[XING4_50TOKS_CEILING_2026-12-21.md](XING4_50TOKS_CEILING_2026-12-21.md) 记录了
Xing4 的 50 tok/s 上限核查；本报告把其中的 Qwen4 对照结论展开为独立文档。

## 1. 结论摘要

1. **短/中输出 Xing4 更快**：128-token 热态 Xing4 **45.7–46.8 tok/s**，Qwen4 **29.6–34.7 tok/s**，
   Xing4 高约 25–30%；512-token 热态 Xing4 **43.3–44.3 tok/s**，Qwen4 **32.1–38.0 tok/s**。
2. **4.3K 长 prompt 的 TTFT Qwen4 快约 30 倍**：Qwen4 **6.17–6.42 s**，Xing4 **186.02–186.27 s**。
   差异来自模型结构，而不是 Strata 运行时偏心（见 §5）。
3. **4.3K decode 两者同量级**：Xing4 **11.14–15.09 tok/s**，Qwen4 **12.17–22.56 tok/s**。
   长 prompt 后 Xing4 的 57 槽专家池会换入更多专家，后续 decode 随命中率波动。
4. **显存**：Xing4 加载后占用 **14,787–14,912 MiB**（空闲 26–126 MiB）；Qwen4 占用
   **14,323 MiB**（空闲 580–590 MiB）。Xing4 的余量更紧，58 槽专家池会启动即 OOM。
5. **50 tok/s 目标**：两者都没有稳定达到 50 tok/s。Xing4 峰值 46.8–47.1 tok/s（冷机短问），
   Qwen4 峰值约 38 tok/s。

## 2. 测试环境与口径

| 项 | 值 |
|---|---|
| 硬件 | NVIDIA Tesla T4 15 GiB，sm_75，70 W 上限；64 核 Hygon；503 GiB RAM |
| 容器 / 端口 | `strata-dev` 容器；`0.0.0.0:8096`（host 通过 `10.2.106.146:8096` 访问） |
| 上下文 | 32,768 tokens |
| 客户端脚本 | `/tmp/bench_cmp.py`（SSE 流式；`temperature=0`；`ignore_eos=True`；`enable_thinking=False`） |
| 短问 prompt | 约 19 tokens（文本相同，分词器不同导致 token 数略有差异） |
| 长问 prompt | 约 4.3K tokens（同一段中文文本；Xing4 分词 4,348–4,349，Qwen4 分词 4,056–4,057） |
| 统计口径 | decode tok/s = `(completion_tokens - 1) / (total - TTFT)`；ITL 由 SSE 首字后逐 chunk 时间戳计算 |

### 2.1 两个模型各自的常驻配置

这是**部署态对比**：两者都使用当前生产常驻 profile，而不是强行统一所有引擎开关。

| 项 | Xing4-29B-A4B | Qwen4-35B-A3B |
|---|---|---|
| 量化 / 文件 | IQ4_XS，`/data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf` | IQ4_XS，`/data/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf` |
| 二进制 | `/data/xing4/bin/strata-x874-fast57` | `component:strata-q4-lite`（`/data/components`） |
| 主要参数 | `--context 32768 --chunk 64 --expert-cache-slots 57 --spec 0` | `--prefill 4096 --vram-reserve-mib 512 --kv int8 --spec 2 --max-context 32768 --vision` |
| KV | `STRATA_XING4_KV=q8_0` | `--kv int8` |
| 专家缓存 | 57 槽全局池（2,166 槽位，12,082 MiB） | `--expert-cache auto`（40×256 profile） |
| 其他开关 | `TOKEN_EMBD_HOST=1`、`CACHE_POLICY=global`、`CACHE_PROFILE=1`、`OVERLAP=1`、`IQ4XS_DECODE=fast`、`ATTN_SPLIT_LIVE=1`、`REQ_POOL=1` | 默认常驻配置；`STRATA_COMPONENTS_DIR=/data/components` |

## 3. 结果总表

### 3.1 128-token 输出（热态，4 次）

| 指标 | Xing4-29B IQ4_XS（57 槽） | Qwen4-35B-A3B IQ4_XS |
|---|---:|---:|
| decode 4 次 | 45.74 / 46.72 / 46.79 / 46.01 tok/s | 29.56 / 33.14 / 31.71 / 34.67 tok/s |
| p50 ITL | 21.1–21.8 ms | 28.8–30.0 ms |
| mean ITL | 23.2–24.2 ms | 29.8–34.1 ms |
| 热态 TTFT | 0.164–0.180 s（首轮 1.303 s） | 0.587–0.765 s（首轮 0.961 s） |
| 冷首请求 | 26.52 tok/s（TTFT 2.373 s） | 18.76 tok/s（TTFT 3.430 s） |

### 3.2 512-token 请求（热态，3 次）

请求 `max_tokens=512`，但服务端均以 `stop` 提前结束；下表按实际完成 token 数计算 decode。

| 指标 | Xing4-29B IQ4_XS（57 槽） | Qwen4-35B-A3B IQ4_XS |
|---|---:|---:|
| 实际完成 tokens | 240 / 310 / 272 | 206 / 137 / 219 |
| decode | 44.33 / 43.30 / 43.59 tok/s | 32.13 / 37.96 / 37.66 tok/s |
| p50 ITL | 22.4 / 22.9 / 22.7 ms | 26.9 / 22.6 / 22.8 ms |
| mean ITL | 25.0 / 24.3 / 24.7 ms | 32.5 / 27.1 / 27.3 ms |

### 3.3 4.3K prompt（完整 prefill，两轮不同 nonce）

两轮首 token 前的内容都不同，确保不命中前缀缓存，测到真实完整 prefill。

| 指标 | Xing4-29B IQ4_XS（57 槽） | Qwen4-35B-A3B IQ4_XS |
|---|---:|---:|
| prompt tokens | 4,348 / 4,349 | 4,056 / 4,057 |
| TTFT | 186.274 s / 186.024 s | 6.417 s / 6.173 s |
| 总耗时（输出 64 token） | 191.928 s / 190.197 s | 11.593 s / 8.965 s |
| decode | 11.14 / 15.09 tok/s | 12.17 / 22.56 tok/s |
| p50 ITL | 76.8 / 65.3 ms | 86.6 / 40.1 ms |

## 4. 为什么短问 Xing4 快、长 prompt Qwen4 快

### 4.1 短问 decode：Xing4 的单 token 路径更轻

- Xing4：40 层 MLA 全注意力，每层 64 专家 top-4；当前配置把 IQ4_XS 专家解码、decode
  缓冲池、live split、请求缓冲池全部打开，57 槽全局专家池让短问的专家命中稳定。
- Qwen4：40 层中 30 层 GatedDeltaNet（线性注意力）+ 10 层 QSA 全注意力，GQA 为
  16 query heads / 2 KV heads；常驻 profile 开 `--spec 2`，单次请求还需要承担验证窗口的成本。
  本次实测其 p50 ITL 为 28.8–30.0 ms，而 Xing4 为 21.1–21.8 ms。
- 结论：**在 T4 上，Xing4 的 IQ4_XS decode 路径比 Qwen4 当前常驻 profile 快约 25–30%**；
  这得益于 Xing4 侧针对 sm_75 的专门优化。若要拆分 Qwen4 的逐层耗时，需要另做 stage profile，
  本报告未做。

### 4.2 长 prompt：结构差异是主因

- Qwen4：30 层线性注意力（GatedDeltaNet）+ 10 层 QSA 全注意力，4K prompt 有稀疏选择；
  其 prefill 用 `--prefill 4096` 一次性覆盖整个 prompt。
- Xing4：40/40 层 MLA 全注意力，32 heads，每个 query-key 对为 QK 576 + PV 512 MAC；
  按 4.3K 估算，注意力 MAC 约为 Qwen4 的 17 倍。T4（sm_75）上还要走标量 MLA，
  张量核 MLA 路径在 sm_75 没有实测收益。
- 此外 Xing4 当前是 `chunk 64 + 57 槽`：`full_path = nt * top_k > slots`，任何超过
  14 token 的 chunk 都会把 64 个专家按 chunk 重传，4.3K prompt 要经历约 68 个 chunk；
  这与 Qwen4 的 4096 prefill 形成数量级差异。
- 因此 186 s vs 6.2 s 是**模型结构 + 显存约束下 chunk 选择的共同结果**，不能直接归因于
  Strata 对两个模型“偏心”。

### 4.3 4.3K 后的 decode

- Xing4：长 prompt 触达更多专家，57 槽池需要换入换出；后续 decode 在 11.14–15.09 tok/s 间波动。
- Qwen4：auto 专家缓存 + 线性注意力，decode 在 12.17–22.56 tok/s 间波动。
- 两者都明显低于各自短问 decode，说明长上下文下 KV / 专家换入是共同瓶颈。

## 5. 显存与热状态

| 指标 | Xing4-29B IQ4_XS（57 槽） | Qwen4-35B-A3B IQ4_XS |
|---|---:|---:|
| 加载后显存 used / free | 14,787 / 126 MiB（空闲）；4.3K 后 14,887 / 26 MiB | 14,323 / 590 MiB（空闲） |
| 128-token 后温度 / SM | 70 °C / 1560 MHz | 未单独采样（512-token 后 76 °C / 1575 MHz） |
| 512-token 后温度 / SM / 功耗 | 74 °C / 1545 MHz / 65.19 W | 76 °C / 1575 MHz / 44.86 W |
| 4.3K 后温度 / SM / 功耗 | 74 °C / 1545 MHz / 64.43 W | 74 °C / 1575 MHz / 57.47 W |

- 持续压测时 T4 会从约 67 °C 升到 75 °C，SM 时钟从 1305 MHz 降到 1170–1260 MHz；
  Xing4 短问会从冷机的 48–49 tok/s 回落到 43–45 tok/s，这是长测后读数回落的主因。
- Xing4 的显存占用比 Qwen4 多约 560–590 MiB；57 槽专家池占用 12,082 MiB，
  58 槽（12,294 MiB，剩余 793 MiB）启动即 OOM（exit 6）。

## 6. 对 50 tok/s 目标的判断

- Xing4 当前热态短问 45.7–46.8 tok/s、峰值 46.8–47.1 tok/s，距离 50 tok/s 约 7%。
  剩余瓶颈是 attention（约 11.3 ms/token）与 IQ4_XS 专家解码（约 13–15 ms/token）两侧；
  继续调参数的收益已经很小，需要 MLA decode 融合内核或更高显存/更新架构。
- Qwen4 当前常驻 profile 的短问峰值约 38 tok/s，不在 50 tok/s 目标附近。
- 如果目标是“长 prompt 首 token 快”，Qwen4 的结构优势无法通过 Xing4 参数调优弥补；
  如果目标是“短问 decode 吞吐”，Xing4 明显更好，但两者都未达到稳定 50 tok/s。

## 7. 未测试项与限制

1. 两个模型使用各自常驻 profile（Xing4 `spec 0`、Qwen4 `spec 2` + vision），不是逐项对齐的
   纯内核 A/B；本报告比较的是“当前部署哪个更快”。
2. 同一段中文文本在两种 tokenizer 下 token 数为 4,348 vs 4,056，TTFT 与 decode 的 token
   计数口径不同；正文已分别标明。
3. 512-token 请求均由服务端提前 `stop`，实际输出 137–310 token；decode 已按实际完成数计算。
4. 本报告只覆盖 T4、32K、单请求；并发、128K/256K 上下文、sm_80+ 与输出质量均未测试。
5. Qwen4 的逐层 stage profile 未做，§4 中关于 Qwen4 内部耗时的解释属于基于结构的事实推断，
   不是逐层实测。

## 8. 复现命令

```bash
# 当前 Xing4 57 槽服务
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py xing4-29b-a4b-iq4xs xing4 128 4'
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py xing4-29b-a4b-iq4xs xing4 512 2'
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py xing4-29b-a4b-iq4xs xing4 64 1 long'

# 切 Qwen4 对照
docker exec strata-dev bash -lc 'export STRATA_COMPONENTS_DIR=/data/components; \
  /data/xing4/svc8096.sh stop; \
  /data/xing4/svc8096.sh start /tmp/strata-qwen4-35b-a3b-ud-iq4_xs-dev8080.json /tmp/qwen4-cmp.log'
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py qwen4-35b-a3b-ud-iq4_xs qwen4 128 4'
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py qwen4-35b-a3b-ud-iq4_xs qwen4 512 2'
docker exec strata-dev bash -lc 'python3 /tmp/bench_cmp.py qwen4-35b-a3b-ud-iq4_xs qwen4 64 1 long'

# 切回 Xing4 57 槽
docker exec strata-dev bash -lc '/data/xing4/svc8096.sh stop; \
  /data/xing4/svc8096.sh start /tmp/qprof-fast57.json /tmp/q-fast57-final-service.log'
```

## 9. 相关文档

- [XING4_50TOKS_CEILING_2026-12-21.md](XING4_50TOKS_CEILING_2026-12-21.md)：57 槽上限、scratch 修复与 50 tok/s 核查
- [XING4_BUILD_DEPLOY_ADAPT_2026-12-19.md](XING4_BUILD_DEPLOY_ADAPT_2026-12-19.md)：编译、开发、部署与模型适配
- [XING4_IQ4XS_DECODE_BENCH_2026-12-20.md](XING4_IQ4XS_DECODE_BENCH_2026-12-20.md)：IQ4_XS decode 优化与最终基准
- [XING4_MTP_SCRATCH_REGRESSION_2026-12-21.md](XING4_MTP_SCRATCH_REGRESSION_2026-12-21.md)：乱码回归修复与 MTP 验证
