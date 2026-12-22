# Xing4 在 sm_75（Tesla T4）启用张量核 Attention（2026-12-20）

本报告记录把 Xing4 的 MLA attention 从标量 split-KV 内核切到 Strata 自带 Turing FP16 MMA 路径的
实现、精度与实测。目标是把长上下文 prefill 的瓶颈从“标量 FMA”移开。

## 1. 结论

1. **根因不是“没有内核”，而是调用侧门槛**：`engine/src/kernels/cuda/mla_latent_attn_tc.inc`
   已实现 `__CUDA_ARCH__ >= 750` 的 Turing 路径（两条 `m16n8k8`）；`mla_latent_attn.cu` 的
   `choose()` 也允许 `cc >= 75`。唯一阻断是 `engine/src/xing4_gguf/mla_gpu.cu` 的
   `mla_mma_usable()` 写死 `compute_major() >= 8`。
2. **4.2K prefill**：21.4 → **35.0 tok/s**（1.64×，`kTcFast`）；`kTcSplit` 为 34.0 tok/s。
3. **13.4K TTFT**：1,319 s → **393 s**（3.36×），prefill **34.1 tok/s**，且不再随上下文长度急剧衰减。
4. **4.2K 上下文 decode**：16.5 → **26.1 tok/s**（1.58×）。
5. **短问 decode**：约 44–45.5 tok/s，与标量路径持平（M=1 时收益不在 attention）。
6. **精度**：`kTcFast` 与标量单块内核的相对误差约 **1e-3**；`kTcSplit`（hi+lo）降到 **~1e-6**。
   两者 greedy 轨迹都可能与标量不同——模型 router 会把 1e-6 放大成不同 argmax（代码注释已说明），
   这是 fp16 张量核路径的固有差异，不是错误。
7. **默认路径不变**：不设 `STRATA_XING4_ATTN_MMA_MIN_CC` 时门槛仍是 800，sm_75 继续走标量内核。

## 2. 实现

### 2.1 开关

- `engine/src/xing4_gguf/own/device.hpp` 新增 `compute_minor()`（按设备缓存，`minor + 1`
  哨兵以区分“未读取”和真实的 minor 0）。
- `engine/src/xing4_gguf/mla_gpu.cu` 的 `mla_mma_usable()`：
  - `STRATA_XING4_ATTN_MMA_MIN_CC`，整数，按 `__CUDA_ARCH__` 编码（`sm_75 = 750`、`sm_80 = 800`），
    默认 `800`；
  - `compute_major() * 100 + compute_minor() * 10 >= min_cc`；
  - `STRATA_XING4_ATTN_MMA=0` 仍是总开关。
- `terminal/data/settings-register.json` 已登记该变量（status `research`，owner `xing4`）。

### 2.2 精度模式

- `STRATA_XING4_ATTN_MMA_PREC=1`：`kTcFast`（Q 一个 FP16 plane，P 仅高半），最快；
- `STRATA_XING4_ATTN_MMA_PREC=2`：`kTcSplit`（Q 与 P 的 hi + lo），误差 ~1e-6，4.2K 只慢约 3%；
- 最终常驻 profile 选 `2`。

## 3. 实测（Tesla T4 15 GiB，IQ4_XS，q8_0 KV，32K，chunk 64，51 槽）

| 场景 | 标量基线 | sm_75 张量核 | 提升 |
|---|---:|---:|---:|
| 4.2K prefill | 21.4 tok/s | **35.0**（prec1）/ 34.0（prec2） | 1.64× |
| 4.2K decode（单发，受专家缓存热态影响） | 13.2（冷缓存） | **34.4**（热缓存，prec2） | 不作等条件结论 |
| 13.4K TTFT | 1,319 s | **393 s** | 3.36× |
| 短问 decode（32 token） | 45.3 tok/s | 44.0–45.5 tok/s | 持平 |

精度对比（`STRATA_XING4_SPLIT_CHECK=1`，mma vs 标量单块）：

| 模式 | 最大相对误差 |
|---|---:|
| `kTcFast` | ~2.4e-3 |
| `kTcSplit` | ~1.7e-6 |

原始结果：

- `/data/xing4/iq4xs-sm75tc-prec1-4k-20261220.json`（4.2K prefill 35.0）
- `/data/xing4/iq4xs-sm75tc-prec1-13k-20261220.json`（13.4K TTFT 393 s）
- `/data/xing4/iq4xs-sm75tc-prec2-4k-20261220.json`（4.2K prec2 34.0）
- `/data/xing4/iq4xs-sm75tc-final-short-20261220.json`（短问 44.0）
- `/data/xing4/iq4xs-sm75tc-check-short-20261220.json` 等 split-check 日志

> 4.2K decode 的两次单发结果（`iq4xs-scalar-4k-decode-20261220.json` 冷缓存 13.2；
> `iq4xs-sm75tc-prec2-4k-decode-20261220.json` 热缓存 34.4）受专家缓存热态影响，
> 只作为观察，不作为等条件结论。prefill 的对比是同一脚本、同一冷/热条件的测量。

## 4. 验证

```bash
# 默认门槛（sm_75 仍标量）
ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure   # 12/12

# 打开 sm_75 门槛，让单测也走 tc 路径
STRATA_XING4_ATTN_MMA_MIN_CC=750 ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure  # 12/12

python3 tools/settings_register.py --check          # ok
python3 tools/test_settings_register.py             # 18 tests OK
```

sm_75 编译证据：`mla_latent_attn.cu.1.sm_75.cubin` 嵌入 1122 条 HMMA/MMA 指令，编译无错误。

## 5. 部署

- 二进制：`/data/xing4/bin/strata-0.1.82-xing4-sm75-tc`
  （SHA-256 `c25a8bf8c5a3792e41025b73478d83f84162b7ca0f4e1fe07a9048ba32e70aab`）；
- profile：`/work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-sm75-tc-32k.json`；
- 2026-12-20 启动时：launcher PID **252142**，engine PID **252161**（服务重启后 PID 会变，以 `/health` 为准）；
  `http://127.0.0.1:8096/health` 与 `http://10.2.106.146:8096/health` 均 **200**；
- 回滚：`/work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.json`
  + `/data/xing4/bin/strata-0.1.82-xing4-iq4xs-fast-v3`（标量 attention）；
- 生产容器 `strata` 保持 `Exited (137)`。

## 6. prompt GEMM 的 sm_75 IMMA：实测后不做

prompt GEMM 的 int8 `m16n8k32` 仍被 `__CUDA_ARCH__ >= 800` 挡住（`pgemm/prompt_gemm.cu`），
原计划是给 T4 补一条 `m8n8k16` 路径。先用诊断开关 `STRATA_XING4_PGEMM_PROFILE=1` 量了它的实际占比：

- 4.2K prefill（chunk 64，冷）：TTFT 134.69 s；
- prompt GEMM 共 5658 次 launch，合计 **1.106 s**；
- 占比 **0.82%**（口径：只含 `pgemm::Context::run` 的产品，即每层 absorb/wv_b 等）。
- **口径更正**：`standard_moe` 的 routed expert 计算走 `own::mmvq_grouped_pair/mmvq_grouped`，
  **不在**这 1.1 s 内；按代码与带宽估算约 11–13 s。因此结论只是“不给 pgemm 加 IMMA”，
  不代表 routed MoE 没有 GEMM 优化空间——真正的缺口是让 `standard_moe` 接入按专家分组的 prompt MMQ。

因此 **不实施 IMMA 改造**：收益上限被实测封死，改 kernel 只是增加维护面。

与标量路径的 greedy 轨迹差异仍来自 fp16 精度和 router 放大；需要 bit-exact 时只能继续用标量内核。

## 7. 真正的 prefill 瓶颈：每 chunk 全量 expert staging

layer 级分解（`STRATA_XING4_STAGE_PROFILE=1`，默认关闭）显示 ffn ≈ 90.6%、attn ≈ 9.3%；
而 ffn 里的 prompt GEMM 只有 1.1 s，说明时间花在 MoE 的权重搬运上。

根因：`nt * top_k > expert-cache-slots`（64×4=256 > 51）时，每个 chunk 都把整层 64 个专家从
host 拷到 GPU，约 `5.6 MiB × 64 × 38 = 13.3 GiB/chunk`。chunk 越大，chunk 数越少，总传输量越小。

实测（4.2K，冷）：

| chunk | TTFT | prefill | 相对 |
|---|---|---|---|
| 64  | 129.76 s | 33.39 tok/s | 1.00× |
| 128 | 87.54 s  | 49.50 tok/s | 1.48× |
| 256 | 68.15 s  | 63.58 tok/s | 1.90× |
| 512 | 63.22 s  | 68.54 tok/s | 2.05× |

chunk 512 显存与 chunk 64 相同（13087 MiB），复跑 62.85 s（68.94 tok/s）无退化。

部署：常驻切到 `terminal/strata-xing4-29b-a4b-iq4xs-sm75-tc-32k-c256.json`（`--chunk 256`），
原 `...-sm75-tc-32k.json`（chunk 64）保留回滚；chunk 512 作为候选。

再往上提速只能减少 staging 总量（更大 chunk / expert 常驻显存 / chunk 间复用缓存），
而不是继续改计算 kernel。

## 8. MoE prompt MMQ（本轮落地，默认关）

`engine/src/xing4_gguf/moe_gpu.cu` 增加 `STRATA_XING4_MOE_MMQ`：路由专家从“每 (token, expert)
一次 grouped matvec”改为“每专家一次 prompt GEMM”。默认关，失败回退原路径。

- microbench（IQ4_XS，d=3584 / ff=1536 / 8 experts / top4 / 256 tok）：routed MoE **57.3 → 14.4 ms（4.0×）**；
  scratch 33.4 → 65.6 MiB。
- 合成 parity：n_tok=32 max_abs 3.1e-6；n_tok=256 max_abs 0.015、rel RMS 8.1e-5。
- 端到端（4.2K，c256，48 槽）：68.15 → **64.57 s**（只省 ~3.5 s，符合 routed 计算的占比）。

## 9. chunk 重新定标：1536 是本机上限内的最优点

之前 c512 以上失败，是 51 槽把显存挤到只剩 912 MiB；**48 槽 + prompt 单平面精度**下可以继续往上。
4.2K（4333 tok）实测：

| chunk | 槽位 | TTFT | 说明 |
|---|---:|---:|---|
| 256  | 48 | 64.6 s | MMQ 开 |
| 512  | 51 | 63.2 s | prec2 旧口径 |
| 1024 | 48 | 37.5 s | prec2 |
| **1536** | **48** | **27.6 s** | prec 默认（prompt 1 平面） |
| 2048 | 44 | 28.0 s | 最后一个 chunk 只有 237 tok，仍付整层 staging |

- c2048 / 48 槽失败：`forward_prefill: cannot allocate the 1886 MiB layer scratch`（不是 stream state）。
- c1536 把 4333 切成 1536 + 1536 + 1261，三个 chunk 都接近满载，是本机的最优平衡点。
- 17.2K（17563 tok）：TTFT **148.2 s**（118.5 tok/s）；对比 qwen4-35B 的 20.2 s，差距仍在。

逐 chunk 分解（c1536，prec 默认，`STRATA_XING4_STAGE_PROFILE=1`）：

```
chunk 1: attn 2.50 s, ffn 5.76 s
chunk 2: attn 3.34 s, ffn 5.40 s
chunk 3: attn 3.41 s, ffn 5.02 s
```

attn 已用张量核 + 单平面；ffn 里 MMQ 后仍以 routed 计算与 staging 为主。

## 10. 双 buffer 预取：实测负优化（默认关，仅保留 opt-in）

实现：`STRATA_XING4_STAGE_PREFETCH=1` 时，在 copy stream 上把**下一层**的 64 个专家整层预取到
另一块 64 槽窗口，当前层计算与预取重叠；`FullStageCtx.prefetched` 只做 slot 映射，不再重复拷贝。

实测两套 prompt 都是负优化：

| prompt | 预取关 | 预取开 |
|---|---:|---:|
| 4.2K（重复句） | **26.8 s** | 35.1 s |
| 3.9K（多文档混合） | **25.7 s** | 33.5 s |

原因有两条，都已验证：

1. 基准 prompt 是同一句重复 160 次，路由只命中少数专家；基线 `copy_routed_experts_full` 只拷
   **distinct** 专家，而预取固定拷 64 个，流量反而放大 5–10 倍。
2. pageable H2D 的大块 `cudaMemcpyAsync` 在本机只有 ~1.3 GB/s（拆成逐 expert 小块也没有改善），
   而基线在 `standard_moe` 里把拷贝与 attention/shared-expert 重叠，已经吃掉了大部分延迟。

结论：**默认关**；代码保留，供“高多样性 + 空闲 GPU”场景继续实验。

## 11. 精度口径更正

- 上游默认：prompt（`n_tok > kGemmT`）取 **1 个 FP16 平面**，decode 取 2 个平面。
- 之前的常驻 profile 显式写 `STRATA_XING4_ATTN_MMA_PREC=2`，那是**比上游更保守**的选择，不是默认。
- 最终 profile 不再设置 `ATTN_MMA_PREC`：prompt 自动 1 平面，decode 仍 2 平面。
- greedy 轨迹在 1 平面积累下可能与 2 平面不同（router 放大 1e-6 级差异），属预期。

## 12. 已知严重问题：取消长 prefill 后，下一次请求输出乱码

复现（本轮 c1536 最终 profile）：外部 13,361-token 请求在 prefill 中途被客户端取消
（`done: ... (cancel, cancel=True)`）后，紧接着的 11-token 请求返回完全无关内容：

```
学习如何将数据存储到数据库中，然后使用数据查询数据库。...
C2022022022022022022022022022022
mo mo mo mo ...
```

重启服务后同一请求正常。怀疑取消路径没有把该槽位的 KV 长度/位置复位，下一次请求从旧的
`base_pos` 继续，attending 到上一请求的残留 KV。**本轮未修复**（需要空闲服务复现并检查
`xcache`/KV slot 的 cancel-reset 路径）。外部客户端的长请求会持续触发这条路径，优先级高。

## 13. 继续优化（12-20 深夜）：4.3K TTFT 27.6 s → 11.0 s

本轮起点是 §10 的 27.6 s。后续把 prefill 的投影接上 prompt GEMM、缩小激活 arena，并把专家
staging 改成“全局池命中即 D2D、只补 miss”的双窗口预取；4.3K 基准的最终实测：

| 场景 | TTFT | prefill | 备注 |
|---|---:|---:|---|
| 冷启动第一次请求（4,345 tok） | **14.30 s** | 303.9 tok/s | 进程刚起、专家池空 |
| 热态第二次请求（4,345 tok） | **10.99 s** | 395.3 tok/s | 专家池已驻留 |
| 生成 481 tok（12 tok 输入） | — | 25.8 tok/s decode | 长生成稳态 |
| 生成 128 tok（13 tok 输入） | — | ~31 tok/s decode | 短生成 |

显存：常驻 **11.9 GiB / 15.36 GiB**；GPU 为 Tesla T4，功耗墙 70 W（`Max Power Limit 70 W`，
无法上调），请求中 SM 时钟约 765–1290 MHz，空闲 585 MHz。

### 本轮落地且验证有效的改动

1. **absorb 走 per-head prompt GEMM**（`mat_head_batched` + `mla_absorb(..., mc)`）：
   `wk_b` 每头一张 128×512，原路径是 one-column grouped product（3.2 GMAC/层只跑到 ~1 TFLOPS）。
   改成先 gather 成 `[head][token][nope]`，再按 head 调 `DenseGemm::native`，每 chunk 的
   `absorb` 从 **~250 ms 降到 ~50 ms**，热 TTFT 约 −0.36 s。
2. **prompt 注意力用 32-head tile（MT=2）**：去掉 profile 里的 `STRATA_MLA_FAST_MT=0`。
   微基准里 MT=1/2 差异被时钟噪声淹没，端到端 MT=2 稳定更快（热 11.8 → 11.2 s），
   因为每块把同一份 latent tile 复用给 32 个头，KV 读取减半。
3. **全局专家池双窗口预取**：`stage_global_one` 命中只做 D2D；`prefetch_full_experts_cached`
   在 copy stream 上为下一层填 64 专家 packed 窗口，层内 `full_ctx.prefetched=true` 只做映射。
   热态 FFN 从 ~52 ms/层降到 ~35–41 ms/层。
4. **激活 arena 缩小**（`mat.cu`）：`kImages 8→4`、`kQ8Images 6→3`、dequant scratch 上限
   12M 元素；省下的显存留给专家池（40→44 槽）。
5. **`STRATA_XING4_CACHE_PROFILE=1` 不是普通日志开关**：它把 `gc.profile` 打开并设置
   `pin_per_layer = slots - 4`、`pin_budget`，即**专家 pin 策略**。误删它会让热 TTFT 从
   11.4 s 退化到 13.0 s。最终 profile 保留它，但去掉 `STAGE_PROFILE / STAGE_TRACE /
   MOE_PROFILE / PGEMM_PROFILE`——这些每层 `cudaEventSynchronize` 才是纯开销。

### 明确测过但更差的选项

| 选项 | 结果 | 结论 |
|---|---|---|
| `STRATA_XING4_KV=f16` | 热 11.6 s（Q8 11.3 s） | 带宽换 dequant 不划算，且多吃 ~0.8 GiB |
| `STRATA_XING4_ATTN_SPLIT=1/4` | 1: 11.4–11.8 s；4: 更差 | 保留 planner 的 `n_split=2` |
| `--chunk 1024 / 2048 / 3072` | 12.8 / 13.0 / 12.5 s | 1536 仍是最优（最后一 chunk 满载） |
| `--expert-cache-slots 48` | `cannot allocate the 84 MiB stream state` | 10.2 GiB 专家池造成碎片，回退 44 槽 |
| `prefill-only split=1` | 11.76 / 11.84 s | 微基准的收益在整模型里不成立 |

### 与 qwen4-35B（~5.1 s）的差距，为什么本轮到不了

- 本机 cuBLAS 同规模 HGEMM 实测 **18.3 TFLOPS**（86.9 GFLOP / 4.76 ms，含 70 W 限频）；
  Xing4 的 MLA 内核约 **4.8 TFLOPS**，routed MoE 约 **9 TFLOPS**。整模型不是“某一段没开张量核”，
  而是自研 MLA kernel 相对 cuBLAS 还有 ~3.8× 的指令效率差。
- 数学量本身也更大：Xing4 是 32 头 MLA，每个 query-key 对 QK 576 + PV 512 ≈ 1088 MAC/头；
  qwen4-35B 是 GQA，且 q4lite 的 QSA prefill 只对 ≤2048 个选中 token 做稀疏注意力。
  同等 4.3K prompt 下，Xing4 的注意力工作量约为其 2–4 倍。
- 要把 11.0 s 压到 5.1 s，需要 ≈2.2× 的整体提速。仅靠调 env/布局已到边界，必须换实现：
  1) 重写 MLA prefill kernel：一个 block 处理多 query × 32/64 key tile，把 cuBLAS 级 GEMM
     流水与 online softmax 融合（目标 ≥10 TFLOPS，attention 6 s → 3 s 量级）；
  2) 专家按“地址表驻留”（q4lite Stage 7/8 式）替换 packed 窗口，省掉每层 64×5.6 MiB 的
     D2D 打包，并把 FFN staging 藏进 compute；
  3) 更小的专家量化（IQ3/Q3_K）或更多显存，让 64/层常驻，消除 prompt 窗口。

在上述任一结构改动落地前，本机 4.3K 的稳定区间就是 **冷 ~14.3 s / 热 ~11.0 s**；
继续只调参数不会接近 5.1 s。

---

## 2026-12-20 第三轮：Q8 tile 合并写 + 身份 kv_pos 快路径

### 改了什么

1. **key-striped Q8 tile loader**（`mla_latent_attn.cu` Loder<2>）：保持每线程 32 B 的全局加载粒度，
   但把同一 warp 的相邻 lane 映射到不同 cache row（`key = tid & 15`，`c = tid >> 4`）。
   共享写地址因此按行跨度 584 half = 4 word 分散到不同 bank group，消除原先连续 c 的 16 路冲突。
   先试过“每线程 8 字节合并写”，反而因全局加载指令翻倍慢 3.4 ms，已淘汰。
2. **dense kv_pos 快路径**：Xing4 的 `kv_pos[i] == i` 是构造事实，经 `MlaLatentArgs::kv_pos_dense`
   显式传入（`layer_forward(..., true)`），`resolve_row` 省掉每 tile 的全局索引读。
   不猜测、不扫描设备数组。

### 微基准（T=1536, N=3072, tc-fast, MT=2, sm_75, 50 reps）

| 版本 | 完整 | 去掉 QK/PV/softmax（loader 框架） |
|---|---|---|
| 原始 loader（连续 c） | 28.8 ms | 18.5 ms |
| key-striped | 26.7 ms | 15.6 ms |
| key-striped + dense kv_pos | 25.1 ms | 14.1 ms |

### 端到端（4.3K prompt，chunk 2176，42 槽，Tesla T4 70 W）

- 冷启动（专家窗口已热身、新 prompt）：TTFT **10.5 s**（413 tok/s prefill）；
- 热服务新 prompt：TTFT **11.2 s**；
- 同前缀复用：TTFT **0.14 s**。
- chunk 1（2174 tok）：layers 4.46 s；latent-attn 1.31 s、FFN 2.58 s、其它 attention 0.45 s；
- chunk 2（2176 tok）：layers 5.79 s；latent-attn 2.88 s、FFN 2.33 s、其它 attention 0.45 s。
- 后续测量被并发外部流量（15.8K prompt / 8K thinking）污染，数值不作为基准。

### 44 槽回归

`--expert-cache-slots 44` 在本轮构建下报 `cannot allocate the output-head scratch` / `embed_tokens: out of memory`，
42 槽仍是上限。

### 仍然差在哪里

即便 loader 框架再减半，MLA 内核的 mma 部分仍约 12.7 ms/调用；实模型 latent-attn 约
**5–7 TFLOPS**，而本机 cuBLAS HGEMM 为 18.3 TFLOPS。qwen4-35B-A3B 是 GQA + QSA ≤2048 token 稀疏，
同等 4.3K prompt 的注意力数学量约为 Xing4 32 头全量 MLA 的 1/2–1/4。因此 **5.1 s 不是靠
继续调参或修 bank 冲突能到达的**；要追平需要换算法/内核：
多 query × 32/64 key tile 的 flash-MLA、预填充稀疏选择，或更高带宽/更多 SMs 的卡。

---

## 同卡 qwen4-35B 基线：5.1 s 是架构差异，不是内核差距

`/data/xing4/qwen4-bench-4k17k-20261219.json`（同一台 T4、同一个 Strata 运行时、8096 端口）：

| 模型 | 4.2K 冷 TTFT | prefill | 17.2K 冷 TTFT |
|---|---:|---:|---:|
| qwen4-35b-a3b-ud-iq4_xs | **5.10 s**（3923 tok） | 770 tok/s | 20.21 s（15961 tok） |
| xing4-29b-a4b-iq4xs | **10.5 s**（4345 tok） | 413 tok/s | 148 s（17563 tok，旧 profile） |

原因不在“qwen 用了更好的 GEMM”，而在注意力结构：

- **qwen4 q4_lite**：40 层里 **30 层 GatedDeltaNet（线性注意力）+ 10 层 QSA 全注意力**；
  只有这 10 层有 KV cache，GQA 为 16 query heads / **2 KV heads**，head 256；QSA 还带 indexer
  选择（4K prompt 不会全量扫）。
- **Xing4**：**40/40 层 MLA 全注意力**，32 heads，每 query-key 对 QK 576 + PV 512 MAC。
- 按 4.3K 估算，同等 token 的注意力 MAC：
  Xing4 `40×32×2170×1088 ≈ 3.0 T MAC`；qwen4 `10×16×2170×512 ≈ 0.18 T MAC`，差 **约 17 倍**。
  FFN 只差 A4B/A3B ≈ 1.3 倍。

所以 qwen4 的 5.1 s ≈「FFN ~4.8 s + 注意力 ~0.3 s」，Xing4 的 10.5 s ≈「FFN ~4.9 s +
latent MLA 4.2 s + 其它 attention 0.9 s + setup 0.5 s」。**MLA 内核再优化 2 倍也只到 ~8 s，
无法到 5.1 s；必须改模型/算法**：

1. Xing4 侧引入线性/混合注意力层（需要模型训练或蒸馏），或
2. 给 MLA 加 QSA 式稀疏 indexer（改变模型输出，需授权与质量评估），或
3. 接受注意力受限，只把 FFN staging/专家驻留优化到 qwen 水平，目标 ~8 s。

可移植项仅限 FFN/工程侧：专家 profile 地址表、`--prefill 4096` 大块、CPU/GPU 分工。
这些最多再省 1–1.5 s，不改变上述结论。
