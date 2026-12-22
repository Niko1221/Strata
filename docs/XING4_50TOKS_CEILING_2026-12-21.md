# Xing4-29B-A4B IQ4_XS：50 tok/s 上限核查（2026-12-21）

本报告记录在 Tesla T4（sm_75，70 W 上限）上，对 8096 常驻 IQ4_XS 服务能否稳定达到
50 tok/s 的核查。环境：32K 上下文、chunk 64、57 槽全局专家池、`--spec 0`、
`STRATA_XING4_REQ_POOL=1`、`STRATA_XING4_ATTN_SPLIT_LIVE=1`、`STRATA_XING4_KV=q8_0`。

结论先行：**靠现有内核和参数调优到不了 50 tok/s；57 槽速度档的稳定区间是
短问 45.7–46.8 tok/s、512-token 输出 43.3–44.3 tok/s，峰值 46.8 tok/s，
距离 50 tok/s 还差约 7%。** 瓶颈同时在 attention 与 IQ4_XS 专家解码两侧，
并且 T4 在持续负载下会降频（见 §2.5）。

## 1. 当前基线（57 槽，chunk 64，spec 0）

同一次会话、同一服务进程内的实测（热态，128 / 512 token）：

| 口径 | 结果 |
|---|---:|
| 128-token 输出，服务端 | 45.7 / 46.7 / 46.8 / 46.0 tok/s |
| 128-token，p50 ITL | 21.1–21.8 ms |
| 512-token 输出，服务端 | 44.3 / 43.3 / 43.6 tok/s |
| 512-token，p50 ITL | 22.4–22.9 ms |
| 短问 TTFT（热态） | 0.16–0.20 s |
| 4.3K prompt TTFT（连续两轮完整 prefill） | 186.27 s / 186.02 s |
| 4.3K decode（随专家命中波动） | 11.14 / 15.09 tok/s |

阶段拆分（`STRATA_XING4_STAGE_PROFILE=2`，每 token、40 层合计）：

```text
attention 11.3 ms   (pre 1.7, project 2.2, absorb 0.9, latent-attn 3.9, out+hc 1.9)
ffn       13–15 ms   (hc+norm 1.6, experts 11–13)
tail       0.3 ms
```

50 tok/s 需要 20.0 ms/token；当前 p50 21.1–22.9 ms，稳态均值 23–25 ms。差距约 7–12%，
瓶颈同时落在 attention 和 IQ4_XS 专家解码两侧。

### 1.1 57 槽是 16 GiB 卡上的实际上限

启动日志（`/tmp/strata-xing4-fast57.log`）记录了专家池分配后的剩余显存：

| 槽位 | 专家池 | 分配后剩余 | 结果 |
|---:|---:|---:|---|
| 53 | 11,234 MiB | 1,853 MiB | 可用；本报告 §1 之前的基线 |
| 57 | 12,082 MiB | 1,005 MiB | 可用；当前速度档；加载 KV 与 scratch 后空闲约 126 MiB |
| 58 | 12,294 MiB | 793 MiB | 启动失败：EngineDied（exit 6）；KV/scratch 尚未建立即 OOM |

57 槽每槽 5.6 MiB、38 个 routed 层共 2,166 个槽位。58 槽只多 212 MiB 专家池，但
已经挤掉了剩余可分配空间；因此“让 64 个专家全部常驻”在这张卡上不成立。

## 2. 已排除的路径

| 实验 | 结果 | 处置 |
|---|---|---|
| 56 槽（带 profiling） | 37.5–39.4 tok/s，无提升 | 未做无 profiling 对照，不采用 |
| 58 槽 | 分配后只剩 793 MiB，KV 尚未建即 OOM | 不可用 |
| sm_75 张量核 attention | 500-token 输出 40.0–42.1 tok/s，与标量持平 | 短问无收益 |
| TC + chunk 2176 | 4.3K prompt `embed_tokens: illegal memory access` | 不可用 |
| TC + chunk 64 | 4.3K prompt TTFT 115 s | 不可用 |
| gate/up 配对 8 streams（`IQ4XS_ROWS=4`） | 40.0 tok/s，低于基线 43.3 | 已回滚 |
| MTP D=1 | 接受率 56.8%，verify 62.3 ms/轮，端到端 ~27 tok/s | 不采用 |
| CUDA Graph（attention 半段，`STRATA_XING4_GRAPH=1`） | 同二进制 53 槽：eager 44.9/45.1，graph 43.9/44.0 tok/s | 无收益，保持 opt-in 关闭 |
| 57 槽 live split（`STRATA_XING4_ATTN_SPLIT_LIVE=1`） | 45.6→46.6、44.4→45.4 tok/s（两对 A/B 均 +1.0） | 保留开启 |
| 57 槽请求缓冲池（`STRATA_XING4_REQ_POOL=1`） | 45.6/45.4/45.0 → 47.0/47.1/46.4 tok/s | 保留开启 |

## 2.1 Q4_K 对照（同一引擎、53 槽、chunk 64、spec 0）

用现成的 `/data/xing4/Xing4.0-29B-A4B-Q4_K.gguf`（17 GB，SHA-256
`2eabe202...42cd01`）与 IQ4_XS 做同条件 A/B。两者 router 与 norm 张量字节一致，差别只在
权重量化类型。

| 指标 | IQ4_XS | Q4_K |
|---|---:|---:|
| 512-token 服务端 | 41.8 / 40.6 tok/s | 42.1 / 42.4 tok/s |
| 32-token 服务端 | 41.6 / 39.6 tok/s | 42.0 / 41.3 tok/s |
| p50 ITL | 21.7–23.9 ms | 21.7–23.0 ms |
| 冷首请求 TTFT | 3.3 s | 3.4 s |
| 专家缓存（53 槽） | 11,234 MiB | 11,895 MiB（+661） |

结论：**Q4_K 只高约 1–2%，在运行噪声内；没有达到 50，也不值得为速度切换。**
Q4_K 每槽多 0.3 MiB，53 槽就多吃 661 MiB，反而压缩了长 prompt 的 scratch 余量。
若要做质量对比，Q4_K 可能略优，但那是另一条评测线。

冷启动 caveat：空缓存下，`nt * top_k <= 53` 的短 prompt 走 `cache_fits` 路径，只装
53 个专家；首个 9-token 请求实测 IQ4_XS 8 token / 3.1 s（11.8 tok/s），Q4_K 更慢
（带 profiling 2.2 tok/s）。只有 `nt >= 14` 触发 full-path、或缓存被之前请求热身之后，
512-token 输出才回到 42 tok/s。不要把冷启动的 9-token 请求当作稳态吞吐。

## 2.2 本轮修复：chunk-64 scratch 51.5 → 31.4 MiB

`mla_attention_scratch_bytes` 原来只要 `kv_lora == 512 && n_head % 32 == 0` 就按
tensor-core MLA 路径预留 split 缓冲；T4（sm_75）实际运行标量 MLA，这部分预留全部浪费。
本轮新增 `mla_mma_device()` 判断设备能力，并把 scratch 计算接到同一判断上：

- chunk 64 的 layer scratch 从 **51.5 MiB 降到 31.4 MiB**（日志 `xing4 chunk 64 scratch`）；
- 4.3K prompt 第二次 prefill 原先报 `cannot allocate the 3 MiB stream state`，修复后分配成功；
  两轮跑完后仍剩 26 MiB；
- 连续两轮不同 nonce 的 4.3K 完整 prefill 均成功：TTFT 186.27 s / 186.02 s，
  decode 11.14 / 15.09 tok/s。

同一修复也把 stream-state 分配失败日志补上真实剩余显存与 CUDA 错误码，便于下次定位。

## 2.3 同容器、同轮 Qwen4-35B-A3B 对照（2026-12-21）

同一张 T4、同一个 8096 端口、同一套 `bench_cmp.py`（32K 上下文，`/tmp/bench_cmp.py`）。
两者先后启动，环境相同，中间仅切换 profile。完整对比结论与结构分析见
[XING4_QWEN4_COMPARISON_2026-12-21.md](XING4_QWEN4_COMPARISON_2026-12-21.md)：

| 指标 | Xing4-29B IQ4_XS（57 槽） | Qwen4-35B-A3B IQ4_XS |
|---|---:|---:|
| 128-token 热态 | 45.7–46.8 tok/s，p50 ITL 21.1–21.8 ms | 29.6–34.7 tok/s，p50 ITL 28.8–30.0 ms |
| 512-token 热态 | 43.3–44.3 tok/s，p50 ITL 22.4–22.9 ms | 32.1–38.0 tok/s，p50 ITL 22.6–26.9 ms |
| 4.3K prompt TTFT | 186.27 / 186.02 s | 6.42 / 6.17 s |
| 4.3K decode | 11.14 / 15.09 tok/s | 12.17 / 22.56 tok/s |
| 加载后显存 | 14,787 / 14,912 MiB（空闲 126 MiB） | 14,323 MiB（空闲 590 MiB） |
| 测试时 T4 温度 / SM 时钟 | 63→74 °C，1545–1560 MHz | 68→76 °C，1575 MHz |

结论与结构判断一致：**短问和中长输出 Xing4 更快（+25–30%）；4.3K 长 prompt 的 TTFT
Qwen4 快约 30 倍，decode 两者同量级。** Qwen4 的优势来自 30 层线性注意力 + 10 层
QSA，而 Xing4 40 层全部是 MLA 全注意力。

## 2.4 本轮已落地的实现

- `forward.cu` / `layer_gpu.cu` / `layer_gpu.hpp` / `mla_gpu.cu`：
  1. decode 缓冲池（`dec_pos` / `dec_kv_pos` / `dec_ids` / `dec_weights`），去掉每 token 的
     `cudaMalloc`/`cudaFree` 和 32K `kv_pos` 重传；
  2. `STRATA_XING4_GRAPH=1`：40 层 attention 半段 CUDA Graph，key 覆盖指针与参数，失败自动回退
     eager；默认关闭（实测无收益）；
  3. `STRATA_XING4_ATTN_SPLIT_LIVE=1`：decode split 按 live `n_kv` 计算，捕获图时禁用；
  4. scratch 按设备能力选择 MLA 路径（§2.2）；
  5. debug dump 文件名加 `_kv%05d` 后缀，避免不同上下文长度互相覆盖。
- `terminal/strata-xing4-29b-a4b-iq4xs-fast57.json`：57 槽速度档 profile，开启
  `TOKEN_EMBD_HOST`、`CACHE_POLICY=global`、`CACHE_PROFILE`、`OVERLAP`、`KV=q8_0`、
  `IQ4XS_DECODE=fast`、`ATTN_SPLIT_LIVE`、`REQ_POOL`。

## 2.5 T4 热降频

持续压测时 T4 从 67 °C 升到 75 °C，SM 时钟从 1305 MHz 降到 1170–1260 MHz；
同一服务随后短问速度从 48–49 tok/s 回落到 43–45 tok/s。这是长测后读数回落的主要
原因，不代表内核退化；冷机复测短问峰值可回到 46.8–47.1 tok/s。

## 3. 槽位与大 chunk 的硬取舍

prompt 的 `full_path = nt * top_k > slots`。57 槽时任何 `nt > 14` 的 chunk 都会把
全部 64 个专家逐 chunk 重传；而大 chunk 的 layer scratch 又放不下：

| 配置 | 结果 |
|---|---|
| 53 槽 + chunk 4352 | `cannot allocate the 2406 MiB layer scratch` |
| 53 槽 + chunk 2176 | `cannot allocate the 1203 MiB layer scratch` |
| 53 槽 + chunk 1024 | 层 scratch 已分配，随后 `cannot allocate the 56 MiB stream state` |
| 52 槽 + chunk 1024 | 可启动，但 4.3K prompt 约 27 ms/token（>100 s），仍走慢路径 |
| 40 槽 + chunk 4352 | 既有测量：4.3K TTFT 6.3 s，但 decode 约 30 tok/s |

即：**最大 decode 缓存和可接受的长 prompt TTFT 不能在同一 15 GiB 卡上同时满足**。

## 4. 为什么 qwen4-35B 看起来更快

不是 Strata 运行时偏心，而是模型结构不同：

- qwen4-35B-A3B：40 层中 30 层 GatedDeltaNet（线性注意力）+ 10 层 QSA 全注意力，
  GQA 为 16 query heads / 2 KV heads，4K prompt 还有稀疏选择。
- Xing4-29B-A4B：40/40 层 MLA 全注意力，32 heads，每个 query-key 对 QK 576 + PV 512 MAC。

按 4.3K 估算，Xing4 的注意力 MAC 约为 qwen4 的 17 倍。同等 T4 上 qwen4 的 4.2K
TTFT 5.1 s 主要来自结构优势，不能直接搬成 Xing4 的解码目标。

## 5. 真要冲 50 的结构性路径

1. **MLA decode 融合内核**：把 pre / project / absorb / latent-attn / out 五段合成更少的
   启动与访存，目标把 attention 从 11 ms 压到 8 ms 以下。
2. **换专家量化**：Q4_K 已实测，免 codebook 的收益被 6% 更大的权重抵消，速度持平；
   Q5_K 只会更大，按当前 T4 带宽不看好。除非换更小 bit 的量化并接受质量损失。
3. **投机解码**：只有在 verify 从 62.3 ms/轮降到 30 ms 量级、且接受率保持 55% 以上时
   才可能超过 50；当前实现不满足。
4. **硬件/显存**：更多 VRAM 让 64 专家常驻，或 sm_80+ 的 attention 路径，才是无结构
   风险的提速方式。

## 6. 当前常驻档位与切换

当前 8096 为“速度档”：

```text
/tmp/qprof-fast57.json      chunk 64,  57 slots, spec 0   # 当前常驻，短/中 prompt 最快 decode
/tmp/qprof-long40c4352.json chunk 4352, 40 slots, spec 0   # 长 prompt，TTFT 优先
```

切换命令（容器内）：

```bash
/data/xing4/svc8096.sh stop
/data/xing4/svc8096.sh start /tmp/qprof-long40c4352.json /tmp/q-long40.log
# 切回速度档
/data/xing4/svc8096.sh stop
/data/xing4/svc8096.sh start /tmp/qprof-fast57.json /tmp/q-fast57-final-service.log
```

同轮 Qwen4 对照的切换命令：

```bash
export STRATA_COMPONENTS_DIR=/data/components
/data/xing4/svc8096.sh stop
/data/xing4/svc8096.sh start /tmp/strata-qwen4-35b-a3b-ud-iq4_xs-dev8080.json /tmp/qwen4-cmp.log
```

## 7. 未测试项

- sm_80+（A100/4090 等）上的 tensor-core MLA 与 CUDA Graph：本机 T4 无法验证。
- 更大显存卡上的 64 槽常驻专家池：本机 15 GiB 已被 58 槽 OOM 封顶。
- 质量评测：本报告只覆盖吞吐、时延与稳定性；IQ4_XS vs Q4_K 的输出质量未做基准。
