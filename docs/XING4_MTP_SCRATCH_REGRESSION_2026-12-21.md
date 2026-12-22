# Xing4-29B-A4B：输出乱码回归修复与 MTP 验证（2026-12-21）

本文记录两件事：397305be8 引入的输出乱码回归的根因与修复，以及 NextN/MTP 草稿头修复后的
真实接受率和端到端收益。环境与前面的报告相同：Tesla T4（sm_75，15 GiB）、IQ4_XS、32K 上下文、
`chunk=4352`、40 槽全局专家池、`--spec 0`（除 MTP 专项）。

## 1. 结论

- **乱码根因**：397305be8 为省显存把 `l.proj` 别名到 `l.hc_scratch`，而投影的量化输入 `q8_cur`
  也放在 `hc_scratch` 开头。`mla_project` 写投影结果时覆盖了自己的输入，后续 matmul 读到脏数据，
  表现为语法通顺但内容随机的输出（Q4_K/IQ4_XS、spec0/1、sm75 MMA 开关均复现）。
- **修复**：`proj` 恢复独立分配；`hc_scratch` 仍与 FFN scratch 共用（两者确实不重叠）。同时增加
  运行期重叠守卫：一旦 `proj` 与 `q8_cur` 区域相交，`layer_forward` 直接返回失败而不是静默乱码。
- **测试缺口**：283f 起 `xing4_moe_gpu_test` / `xing4_layer_gpu_test` 链接缺 `strata_prefill`，
  实际处于 Not Run；补库后 `ctest -R xing4` 12/12 通过。
- **MTP**：GGUF 的 `blk.40.nextn.embed_tokens` / `nextn.shared_head_head` 与主模型权重**逐字节相同**，
  但优先加载 nextn 张量仍是正确修复。修复后 D=1 接受率 **46/81 = 56.8%**；每轮 draft 2.4 ms、
  verify 62.3 ms，端到端 27.4 tok/s，仍低于 spec0 的 29.6 tok/s，因此**默认保持 `--spec 0`**。

## 2. 回归定位（二分记录）

同一 profile、同一模型、同一短问：

| 二进制 / 提交 | 输出 |
|---|---|
| `strata-0.1.82-xing4-sm75-tc-fused`（12-20 07:15） | 正常 |
| 589e8f32e（prompt MoE MMQ） | 正常 |
| 3f848e61a（Q8 tile / kv_pos） | 正常 |
| 397305be8（MLA_PRE / stream reuse） | **乱码** |
| 干净 HEAD（无 MTP WIP） | **乱码** |

排除项：`ATTN_MMA_MIN_CC=800`、`IQ4_XS_DECODE=legacy`、`--spec 0`、最小 env、Q4_K 模型均仍乱码；
说明与 MMA、IQ4_XS fast decode、MTP、诊断开关无关。

## 3. 修复内容

1. `engine/src/xing4_gguf/layer_gpu.cu`
   - `l.hc_scratch = bytes(max(hc_bytes, ffn_bytes))`，只让 hc 与 FFN 共用；
   - `l.proj = bytes(proj_bytes)`，投影 scratch 独立；
   - 新增重叠守卫：`proj` 与 `q8_cur` 区间相交时拒绝该 shape。
2. `engine/cmake/xing4_gguf.cmake`
   - `xing4_moe_gpu_test` / `xing4_layer_gpu_test` 链接补 `strata_prefill`。
3. `engine/src/xing4_gguf/mtp.cu`
   - 优先加载 `blk.<trunk>.nextn.embed_tokens.weight` 与 `nextn.shared_head_head.weight`，
     缺失时回退到主模型 embedding/head；移除临时 value debug 打印。
4. `engine/src/xing4_gguf/forward.cu`
   - 启动日志区分 “nextn embedding and head” 与 “trunk embedding and head shared”。

## 4. 修复后基准（最终二进制，s49 加速开关，spec0）

| 指标 | 数值 |
|---|---|
| 短问 TTFT（稳态） | 0.26–0.45 s |
| 短问 decode | 26–30 tok/s（ITL p50 30–37 ms） |
| 4.3K prompt TTFT | 6.34–6.49 s |
| 4.3K decode | 20.6–26.6 tok/s（随专家池局部性命中波动） |

4.3K decode 的波动来自 40 槽专家池：长 prompt 会把更多专家换入，随后 decode 的命中率变化。
TTFT 与修复前 s49 的 6.58–6.83 s 持平或略好，说明布局修复没有牺牲 prefill 优化。

## 5. MTP 真实数据（D=1）

- 接受率：81 轮 46 接受 = **56.8%**；draft 2.4 ms/轮，verify 62.3 ms/轮。
- 端到端：27.4 tok/s，对比 spec0 29.6 tok/s，**慢约 8%**。
- 原因：T4 上 verify 窗口 2 token 仍需 62 ms（接近 2× 单 token decode 36 ms），
  draft 固定 2.4 ms；56.8% 接受率不足以覆盖窗口验证成本。D>1 时接受率还会随深度下降，
  预计更差。
- 结论：MTP 代码路径可用，但在 T4 + 当前 verify 内核下不划算；保留 `--spec 0`。
  若后续把 verify 的 2-token 批处理降到 <50 ms，或接受率提升到 >75%，再重新评估。

## 6. 复现命令

```bash
# 构建
docker exec strata-dev bash -lc 'cd /tmp/xing4-cuda-build && cmake --build . --target strata -j64'

# 启停
docker exec strata-dev bash -lc '/data/xing4/svc8096.sh stop; sleep 2; \
  /data/xing4/svc8096.sh start /tmp/qprof-final0.json /tmp/q-final0.log'

# 单测
docker exec strata-dev bash -lc 'cd /tmp/xing4-cuda-build && ctest -R xing4 --output-on-failure'

# 短问 / 4.3K ITL
docker exec strata-dev bash -lc 'python3 /tmp/bench_stream_itl.py NONCE; \
  python3 /tmp/bench_stream_itl.py NONCE long'
```

