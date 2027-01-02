# RTX 2080 Ti / 20 系（Turing, sm_75）NemoChonk 速度优化说明（v0.2.48 / engine 0.1.100 移植版）

> 本文中文在前，English version follows below.

## 一、这份补丁做什么

针对 Strata 原生 `nemochonk` 引擎运行 **GSQ-RCO-IQ3_S** 系列 GGUF 模型时，在 **NVIDIA RTX 2080 Ti 及 GeForce 20 系（Turing, sm_75）** 上的速度优化。

- 基线：上游 `v0.2.48`（commit `0ad1f3d24`，engine 0.1.100）。本分支直接基于该提交，无 rebase 冲突。
- 改动范围：仅 `engine/src/nemochonk/` 下 **12 个文件，+1734 / −63 行**（另有本说明文档）；不引入第三方 Tensor 库，不改模型权重格式，输出数值语义不变（核心累加均为 fp32，新增项均经内核级数值校验）。
- 分支：`nemochonk-sm75-v248`（`yd19911106/Strata`）。
- 实测模型：`NemoChonk-Nano-95B-A7B-Heretic-GSQ-RCO-3.25.gguf`（GSQ-RCO-IQ3_S 系列；各层专家量化码型混合：IQ3_S / IQ3_XXS / IQ2_S / IQ2_XXS）。

## 二、优化思路

### 2.1 瓶颈判断

Turing（sm_75）没有 BF16 / FP8 / INT4 Tensor Core，但具备**原生 INT8 Tensor Core（IMMA，`mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`）与 `dp4a`**。原版 prefill 走的是「先把 IQ 量化权重反量化成 FP16 中间矩阵，再做 FP16 GEMM」的老路径：权重在显存和计算单元之间来回搬运，既吃带宽又吃指令发射，对 2080 Ti 这类带宽/算力都紧张的卡尤其不利。

核心思路因此是：**把「IQ 在线解码」和「INT8 矩阵乘」融合进同一个 kernel**——权重只在寄存器/共享内存里现场解码一次，直接喂给 sm_75 的 IMMA；同时在 prefill 的注意力路径与 decode 的跨卡派发路径上分别削减重复计算和 CPU 同步点。

### 2.2 主要改动

| # | 改动 | 文件 | 思路 |
|---|---|---|---|
| 1 | **TC75 IMMA 专家 prefill kernel** | `ncx/ncx_iq_experts.cuh`（+425 行） | 用 sm_75 原生 INT8 Tensor Core 做专家 GEMM，融合 IQ 在线解码（IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS），每个 work item 最多 64 个 token-expert pair，权重解码一次喂两级 IMMA；覆盖 w1/w2。`NCX_IQ_TC75=0` 回退 dp4a grouped 路径 |
| 2 | **DSA MQA prefill：split-KV + 稠密因果注意力** | `ncx/ncx_dsa_prefill.cuh`（+233 行）、`ncx/ncx_kernels.cu`、`ncx/ncx_main.cu` | split-KV（`NCX_MQA_SPLIT`，默认 2；16-slot 共享暂存）提高长上下文 SM 利用率；`kv_len ≤ NCX_MQA_DENSE_MAXKV`（默认 4096）时用 cuBLAS fp16 Tensor Core（fp32 累加）执行 `S=Q·Kᵀ → softmax+稀疏掩码 → O=P·V`，把 indexer top-k 散列成 0/1 掩码保持稀疏语义精确等价（`NCX_MQA_DENSE=1`，chunk `NCX_MQA_DENSE_CHUNK=64`）；剩余 token 走官方 `launch_mqa_prefill_whole_row` / `nc_mqa_attention` 兜底；`NCX_MQA_TC75` 控制是否允许官方 sm75 tc_w4 路径 |
| 3 | **sm_75 主干 IQ 解码，融合 BF16→FP16 向量化** | `ncx/ncx_iq_trunk.cuh`（+399/−24 行）、`ncx/ncx_oldtc.cuh`（+72/−5 行）、`ncx/ncx_iq_codec.cuh` | 主干（trunk）投影走 sm_75 融合 IQ 在线解码 + 向量化 BF16→FP16；GDP six-input GEMV 两行/warp 宽解码；`NCX_IQ_FULL`（默认 1）完整在线解码，`NCX_GDP_EXP`（默认开）GDP 递推代数展开，`NCX_IQ_FUSE`（默认 0）为实验融合开关 |
| 4 | **GDP prefill 递推 v2（fp16 scratch）** | `ncx/ncx_kernels.cu`（+311 行）、`ncx/ncx_kernels.hpp`、`ncx/ncx_main.cu` | `launch_gdp_rec2_prep/scan` 两段核：prep 按行做归一化/内积/decay，scan 用 16 lane/dv 行展开 Householder-3，scratch 用 fp16 使访存减半；`NCX_GDP_REC2=1`，`NCX_GDP_CHK=1` 时每层同时跑旧核并打印 `[gdp-chk] max/mean` 数值比对（仅调试） |
| 5 | **peer_pool 设备端 early 专家直发 / peer prefill 流水线** | `ncx/ncx_main.cu`、`ncx/ncx_peer.cu`（+37 行）、`ncx/ncx_peer.hpp` | 双卡 peer 模式复用常驻专家表（`pp.early` / `d_tab_all`）：peer 块先做 phase1，shared 块后做 phase3/phase2；`NCX_PEER_EARLY=1`、`NCX_PEER_EARLY_SPLIT`（短序列也拆分常驻专家提前发射）、`NCX_PEER_DIRECT` 强制直发 mailbox。输出按同一 top-k 权重合并，数值完全一致 |
| 6 | **BF16→FP16 向量化与 glue kernel 裁剪** | `nc_kernels.cu`（+124/−6 行） | 向量化 bf16→fp16 转换、精简中间切片 kernel |

另外 `ncx/ncx_kernels.cu/.hpp` 为主机端专家码表与 TC75/dense-MQA 启动函数支撑改动；`ncx/ncx_serve.inc` 增加由 `NCX_DHOST` 控制的剖析输出（默认关闭，不影响运行）。

### 2.3 为什么输出数值不变

所有改动只是用 sm_75 原生指令重新组织**同一份量化权重与激活**的乘加与累加顺序，保持 FP32 累加和路由/top-k 语义；peer early 直发仅改变任务发射时机，不改变合并公式。

- TC75 vs dp4a 数值对比（同一输入、同一权重，3 次 np=230 的层调用）：最大绝对差 `8.5e-6 ~ 1.9e-5`（fp32 舍入级），230/230 pairs 一致，无 NaN；
- 聊天输出验证："水的沸点"、"9.11 vs 9.9"、753-token 长文档检索隐藏数字（48213）全部正确；
- 旧版验证（4096×4096 SGEMM 全矩阵校验）：最大相对误差 `3.78e-6`、0 NaN，实测 0 条 Xid 报错。

### 2.4 移植备注（v0.2.47 → v0.2.48）

- 0.1.100 下模型的各层专家码型并不统一（实测 `up_exps` = IQ3_S×21 / IQ3_XXS×6 / IQ2_XXS×1，`down_exps` = IQ3_XXS×18 / IQ2_S×6 / IQ3_S×4）。TC75 由主机侧当前层码型（`g_iq_host_c1/c2`）选择模板 kernel，kernel 内对 `d.c1 != CODE` 的 work item 直接跳过。**所有 `launch_expert_pairs` 调用点（含 `ncx_peer.cu` 的 `PeerExperts::dispatch` / `dispatch_slice`，peer 设备线程）都必须先 `set_iq_host_codes(lc1_[slot], lc2_[slot])`**，且主机码型为 `thread_local`（引擎线程与 peer 线程互不覆盖）；否则 peer 设备会沿用上一层码型，TC75 全部被跳过、`sc.y` 残留上一次 dp4a 的输出，表现为模型答非所问。
- v0.2.47 版的 peer YBF16 回传（`NCX_PEER_YBF16`）与 serve prof 输出未移植（仅 p2p 路径/调试用途，当前 P2P 不可用，可跳过）。
- **TP=2 支持**：0.1.100 的 `run_layer_tp2` 用 `launch_expert_pairs()` 启动 EP-2 不相交专家时没有设置 host 侧层码型，导致 TP=2 下 TC75 被整条跳过（退回 dp4a）；已在其 FULL 分支的 launch 前从 `pack.experts[slot*NEXP]` 设置码型（两个 rank 线程各自 `thread_local`）。2× RTX 2080 Ti、TP=2 FULL EP-2、2918-token 探针：1592 tok/s（开 TC75）vs 1074 tok/s（`NCX_IQ_TC75=0`），+48%。本机实测 TP=2（无可用 P2P，走 pinned-host-bridge）prefill 1592 tok/s / decode ≈137 tok/s，不优于 peer-pool 模式的 2011 / ≈128（且 TP=2 FULL 需要把 ctx 降到 32K 并关闭 drafter 才能装下全部专家），因此默认仍推荐 peer-pool。
- **TP=2 + vision**：此前 TP=2 选择条件带 `vision_pack.empty()`（图像编码只在 rank 0 跑、`img_emb` 只在 rank 0）。现在显式 `--tp 2` 时允许带 `--vision`：`forward()` 在提交 rank 1 worker 前把 `img_emb / img_count / img_next / img_active` 镜像给 `tp_peer`，两个 rank 的 `embed_rows()` 对 `[IMG]` token 使用同一份图像嵌入；自动选择仍让 vision 走 peer（`vision_tp_ok = vision_pack.empty() || tp_arg == 2`，`--gpus 2` 的自动 peer 路由不变）。2×RTX 2080 Ti、TP=2 + 256K + vision(gpu 弹性) + dmtp5（dual-card POOL）：图像问答正确（白底红圆蓝方块）、65K token 长文检索 48213 正确、prefill ~1.4–1.7k tok/s、decode ~120–125 tok/s，TP2 无 vision 路径无回归。
- **TP=2 融合 dual bulk allreduce**：`T > 32` 时 `allreduce_f32_dual_to_bf16` 原来回退成两次独立的 bulk allreduce（mixer + routed，每次 stream sync + host barrier + copy + add + sync + barrier）。新增 `allreduce_f32_dual_bulk_to_bf16`，用第二套 landing 缓冲（`d_bulk_peer2_ / h_bulk2_`）把两个 partial 放进同一对 barrier 一起交换；每 MoE 层同步 bulk AR 从 3 次降到 2 次，`T <= 32` fast path 不变。2×RTX 2080 Ti、TP=2 + 256K POOL + vision + dmtp5、P2P-direct、160W、开草稿实测：2918 探针 1488→1520（+2.2%）、9.4K 1341→1367（+2.0%）、75K 1021→1056（+3.4%）、150K 803→827（+3.0%）；host-staged 下差异在 run-to-run 噪声内。

## 三、补丁用法

### 方式 A：直接使用本分支（推荐）

```bash
git clone --branch nemochonk-sm75-v248 https://github.com/yd19911106/Strata.git
cd Strata/engine/src/nemochonk
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target ncx -j8
ls -lh build/ncx
```

产物为 `build/ncx`。如果通过 Strata 的组件式引擎目录加载（本机为 `~/.local/share/strata/components/shapes/nemochonk/engine/0.1.96-linux-x86_64-cuda-cuda13/`，目录名随安装版本而定），将其复制为 `strata-nemochonk`，并同步更新同目录 `engine-component.json` 中该文件条目的 `sha256` 与 `bytes`（`local:true`，去掉 `signature`），然后重启服务：

```bash
systemctl restart strata-nemochonk-iq3s
```

### 方式 B：只打补丁，不切分支

```bash
git checkout 0ad1f3d24          # upstream v0.2.48 (engine 0.1.100)
git am /path/to/sm75-v248.patch # 或用 GitHub 的 .patch / .diff 链接
# 若只想应用改动、不生成提交：
git apply --check /path/to/sm75-v248.patch
git apply /path/to/sm75-v248.patch
```

### 方式 C：从本分支重新导出补丁

```bash
git format-patch -1 HEAD --stdout > sm75-v248.patch
```

### 硬件与环境建议（非必需前提）

- **原厂状态即可运行**：68 SM、原厂 Tensor 速率下本补丁即有主要收益。
- 建议功耗墙 **160–300 W** 按需选择；追求峰值性能可放宽功耗墙。
- 如额外在 UEFI 做 Tensor 速率解锁与 72 SM 开核，可在补丁基础上继续叠加，但**这两项硬件解锁不是补丁的前提**。

## 四、可调环境变量

以下均为可选，留空即为推荐默认值，无需为使用本补丁额外配置。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `NCX_MQA_SPLIT` | `2` | DSA MQA prefill 的 split-KV 份数；`0` 退回旧版可移植 kernel，`2` / `4` 为并行切分 |
| `NCX_MQA_DENSE` | `1` | DSA MQA prefill 稠密因果注意力（cuBLAS fp16 Tensor Core）；`0` 回退原 split 内核 |
| `NCX_MQA_DENSE_MAXKV` | `4096` | 启用稠密路径的最大 kv 长度 |
| `NCX_MQA_DENSE_CHUNK` | `64` | 稠密路径的 token 分块大小 |
| `NCX_MQA_TC75` | `1` | 是否允许官方 sm75 `tc_w4` MQA 路径；`0` 禁用 |
| `NCX_GDP_REC2` | `1` | GDP prefill 递推 v2（fp16 scratch）；`0` 回退原 `nc_gdp_recurrence` |
| `NCX_GDP_EXP` | `1` | GDP 递推代数展开；`0` 关闭 |
| `NCX_GDP_CHK` | 未设置 | 设为 `1` 时每个 GDP 层同时跑原核与新核并打印 `[gdp-chk] max/mean` 数值比对（仅调试） |
| `NCX_IQ_TC75` | `1` | 启用 sm_75 INT8 IMMA 专家 prefill kernel；置 `0` 关闭以做对照 |
| `NCX_IQ_TC75_DEC` | `0` | 实验项：在 decode 端尝试 TC75 路径（`1` = T=2..8，`2` = T=1..8） |
| `NCX_IQ_FULL` | `1` | 启用完整在线 IQ 解码路径；置 `0` 退回轻量路径 |
| `NCX_IQ_FUSE` | `0` | 实验项：额外融合开关 |
| `NCX_PEER_EARLY` | `1` | 启用 peer_pool 设备端 early 专家直发；置 `0` 关闭 |
| `NCX_PEER_EARLY_SPLIT` | `1` | 短序列（T≤8）也拆分常驻专家提前发射 |
| `NCX_PEER_DIRECT` | 跟随模式 | 在 pool 模式下强制走直发 mailbox 路径 |
| `NCX_DHOST` | 未设置 | 设置后输出每层主机侧耗时剖析（µs），用于性能诊断 |

## 五、实测数据

平台：2× RTX 2080 Ti 22G（sm_75，72 SM 开核 + Tensor 速率解锁，**160 W 功耗墙**，3 通道 DDR4-1600，MTP 投机解码开启），`NemoChonk-Nano-95B-A7B-Heretic-GSQ-RCO-3.25.gguf`，ctx 262144。Prefill 用 2918-token 探针（3 次取均值）。

| 配置 | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| 官方 0.1.100（无补丁） | 987 | ≈102 |
| **本分支 v0.2.48 补丁（默认开关）** | **2011**（2023 / 2001 / 2008） | **≈128**（400-token 请求 3.13 s，MTP `used=279 accepted=102`） |
| 本分支补丁但 `NCX_IQ_TC75=0`（对照） | 938 | — |
| 旧 v0.2.47 补丁版（engine 0.1.99） | 1975 | ≈108–142 |

收益拆解：prefill 相对官方 0.1.100 约 **2.04×**，其中 TC75（sm_75 INT8 IMMA 融合 IQ 解码）是大头（关掉后 2011 → 938）；其余来自 dense MQA prefill、split-KV、GDP rec2 与 peer early 流水线。旧 v0.2.47 的更高绝对数字（build38–40、300 W、200 W 档）来自不同功耗墙与当时硬件设置，不可直接与本表对比。

## 六、适用边界与许可

- 针对 **Turing sm_75 + GSQ-RCO-IQ3_S + 双卡 peer 路径** 调优；其他 GPU 架构或量化格式可编译但增益未验证。
- 基于上游 `0ad1f3d24`（v0.2.48 / engine 0.1.100）。上游 `main` 若已演进，请按补丁方式适配并重新测试。
- 许可为 MIT，分发时请保留 `LICENSE` 及 `notices/`、`terminal/engine/licenses/` 中的版权与第三方许可声明。

---

# English: RTX 2080 Ti / 20-series (Turing, sm_75) NemoChonk speed optimization (v0.2.48 / engine 0.1.100 port)

## 1. What this patch does

Speed optimizations for Strata's native `nemochonk` engine running **GSQ-RCO-IQ3_S** GGUF models on **NVIDIA RTX 2080 Ti and GeForce 20-series (Turing, sm_75)** GPUs.

- Base: upstream `v0.2.48` (commit `0ad1f3d24`, engine 0.1.100). This branch sits directly on that commit; no rebase conflicts.
- Scope: **12 files under `engine/src/nemochonk/`, +1734 / −63 lines** (plus this document). No third-party tensor library, no model format change; all reductions stay fp32 and changes are kernel-level numerically verified.
- Branch: `nemochonk-sm75-v248` (`yd19911106/Strata`).
- Validated with `NemoChonk-Nano-95B-A7B-Heretic-GSQ-RCO-3.25.gguf` (GSQ-RCO-IQ3_S family; per-layer expert codecs are mixed: IQ3_S / IQ3_XXS / IQ2_S / IQ2_XXS).

## 2. Design and rationale

### 2.1 Bottleneck

Turing (sm_75) has no BF16/FP8/INT4 Tensor Cores, but it does have **native INT8 Tensor Cores (IMMA, `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`) and `dp4a`**. The stock prefill path dequantizes packed IQ weights into an FP16 intermediate matrix and then runs an FP16 GEMM, shuttling weights between VRAM and compute repeatedly — expensive in both bandwidth and issue slots.

The central idea is to **fuse on-the-fly IQ decoding with INT8 matrix multiply in a single kernel**: each weight is decoded once in registers/shared memory and fed straight into sm_75 IMMA. Additional changes remove redundant work in the attention path and CPU synchronization points in the dual-GPU dispatch path.

### 2.2 Main changes

| # | Change | Files | Idea |
|---|---|---|---|
| 1 | **TC75 IMMA expert prefill kernel** | `ncx/ncx_iq_experts.cuh` (+425 lines) | Native sm_75 INT8 Tensor Core expert GEMM with on-the-fly IQ codec decoding (IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS); up to 64 token-expert pairs per work item, each weight decoded once and fed to two IMMA steps; covers both w1 and w2. `NCX_IQ_TC75=0` falls back to the dp4a grouped path |
| 2 | **DSA MQA prefill: split-KV + dense causal attention** | `ncx/ncx_dsa_prefill.cuh` (+233 lines), `ncx/ncx_kernels.cu`, `ncx/ncx_main.cu` | Split-KV parallelism (`NCX_MQA_SPLIT`, default 2; 16-slot shared staging) for higher SM utilization on long context; for `kv_len <= NCX_MQA_DENSE_MAXKV` (default 4096) runs `S=Q·Kᵀ -> softmax + sparse mask -> O=P·V` on cuBLAS fp16 Tensor Cores (fp32 accumulate), scattering indexer top-k ids into a 0/1 mask so sparse semantics stay exact (`NCX_MQA_DENSE=1`, chunk `NCX_MQA_DENSE_CHUNK=64`); remaining tokens fall back to upstream `launch_mqa_prefill_whole_row` / `nc_mqa_attention`; `NCX_MQA_TC75` gates the upstream sm75 `tc_w4` path |
| 3 | **sm_75 trunk IQ decoding + vectorized BF16→FP16** | `ncx/ncx_iq_trunk.cuh` (+399/−24), `ncx/ncx_oldtc.cuh` (+72/−5), `ncx/ncx_iq_codec.cuh` | Trunk projections use sm_75 fused on-the-fly IQ decoding with vectorized BF16→FP16; GDP six-input GEMV two rows per warp with wide decode; `NCX_IQ_FULL` (default 1) full online decode, `NCX_GDP_EXP` (default on) GDP recurrence algebra, `NCX_IQ_FUSE` (default 0) experimental fusion toggle |
| 4 | **GDP prefill recurrence v2 (fp16 scratch)** | `ncx/ncx_kernels.cu` (+311 lines), `ncx/ncx_kernels.hpp`, `ncx/ncx_main.cu` | Two kernels `launch_gdp_rec2_prep/scan`: prep normalizes rows and precomputes inner products/decay; scan uses 16 lanes per dv row with unrolled Householder-3; fp16 scratch halves scan traffic; `NCX_GDP_REC2=1`, `NCX_GDP_CHK=1` runs the old kernel alongside and prints `[gdp-chk] max/mean` (debug only) |
| 5 | **Device-side early expert dispatch for peer_pool / peer prefill pipeline** | `ncx/ncx_main.cu`, `ncx/ncx_peer.cu` (+37), `ncx/ncx_peer.hpp` | Reuses the resident-expert table (`pp.early` / `d_tab_all`): peer blocks run phase1 first, shared blocks run phase3/phase2 afterwards; `NCX_PEER_EARLY=1`, `NCX_PEER_EARLY_SPLIT` (also split resident experts for short sequences), `NCX_PEER_DIRECT` forces the direct mailbox path. Output still merges with the same top-k weights |
| 6 | **Vectorized BF16→FP16 and glue-kernel trimming** | `nc_kernels.cu` (+124/−6) | Vectorized bf16→fp16 conversion and trimmed intermediate-slice kernels |

Supporting edits live in `ncx/ncx_kernels.cu/.hpp` (host expert codec table, TC75 / dense-MQA launchers) and optional `NCX_DHOST`-gated profiling in `ncx/ncx_serve.inc` (off by default).

### 2.3 Numerical equivalence

Every kernel reorganizes the multiply-accumulate of the **same quantized weights and activations** with sm_75 native instructions, preserving FP32 accumulation and routing/top-k semantics. Early peer dispatch changes only launch timing, not the merge formula.

- TC75 vs dp4a on identical inputs (3 layer calls with np=230): max abs diff `8.5e-6 .. 1.9e-5` (fp32 rounding), 230/230 pairs match, no NaN;
- Chat checks ("boiling point of water", "9.11 vs 9.9", a 753-token document lookup for the hidden number 48213) all correct;
- Earlier check (full 4096×4096 SGEMM): max relative error `3.78e-6`, 0 NaN, 0 Xid errors in testing.

### 2.4 Porting notes (v0.2.47 → v0.2.48)

- Under 0.1.100 the model's expert codecs are not uniform across layers (measured `up_exps` = IQ3_S×21 / IQ3_XXS×6 / IQ2_XXS×1, `down_exps` = IQ3_XXS×18 / IQ2_S×6 / IQ3_S×4). TC75 picks its templated kernel from the host-side current-layer codec (`g_iq_host_c1/c2`) and skips work items whose `d.c1 != CODE`. **Every `launch_expert_pairs` call site — including `PeerExperts::dispatch` / `dispatch_slice` in `ncx_peer.cu`, which launch on the peer device thread — must call `set_iq_host_codes(lc1_[slot], lc2_[slot])` first**, and the host codec pair is `thread_local` so the engine thread and the peer thread cannot clobber each other. Otherwise the peer launch runs with the previous layer's codec, TC75 skips everything, `sc.y` keeps the stale dp4a output and the model answers nonsense.
- `NCX_PEER_YBF16` (peer bf16 writeback) and serve profiling output from the v0.2.47 patch are not ported (p2p-only / debug only; P2P is currently disabled on this rig).
- **TP=2**: `run_layer_tp2` launched the disjoint EP-2 experts via `launch_expert_pairs()` without setting the host-side layer codec, so TC75 was skipped on TP=2 (experts fell back to dp4a); the FULL branch now sets it from `pack.experts[slot*NEXP]` before the launches (per-thread, both rank threads). 2× RTX 2080 Ti, TP=2 FULL EP-2, 2918-token probe: 1592 tok/s with TC75 vs 1074 tok/s (`NCX_IQ_TC75=0`), +48%. On this rig TP=2 (no usable P2P, pinned-host-bridge) measured 1592 tok/s prefill / ≈137 tok/s decode vs 2011 / ≈128 for peer-pool (and TP=2 FULL only fits at ctx 32K without the drafter), so peer-pool stays the recommended default.
- **TP=2 + vision**: TP=2 selection was gated on `vision_pack.empty()` because the vision encoder runs on rank 0 and only rank 0 owned `img_emb`. An explicit `--tp 2` with `--vision` is now allowed: before submitting the rank 1 worker, `forward()` mirrors `img_emb / img_count / img_next / img_active` to `tp_peer`, so both ranks' `embed_rows()` substitute the same image rows for `[IMG]` tokens; auto selection still keeps vision on peer (`vision_tp_ok = vision_pack.empty() || tp_arg == 2`, and the `--gpus 2` auto-peer route is unchanged unless `--tp 2` is explicit). On 2× RTX 2080 Ti, TP=2 + 256K + vision (gpu elastic) + dmtp5 (dual-card POOL): image Q&A correct (white background, red circle, blue square), 65K-token needle retrieval (48213) correct, prefill ~1.4–1.7k tok/s, decode ~120–125 tok/s, no regression on TP=2 without vision.
- **Fused TP=2 dual bulk allreduce**: for `T > 32`, `allreduce_f32_dual_to_bf16` fell back to two sequential bulk allreduces (mixer + routed, each with stream sync + host barrier + copy + add + sync + barrier). `allreduce_f32_dual_bulk_to_bf16` ships both partials in one barrier pair using second landing buffers (`d_bulk_peer2_ / h_bulk2_`), cutting synchronous bulk allreduces per MoE layer from 3 to 2; the `T <= 32` fast path is unchanged. On 2× RTX 2080 Ti, TP=2 + 256K POOL + vision + dmtp5, P2P-direct, 160 W, draft on: 2918-token probe 1488→1520 (+2.2%), 9.4K 1341→1367 (+2.0%), 75K 1021→1056 (+3.4%), 150K 803→827 (+3.0%); on host-staged the delta is within run-to-run noise.

## 3. How to use the patch

### Option A: Use this branch directly (recommended)

```bash
git clone --branch nemochonk-sm75-v248 https://github.com/yd19911106/Strata.git
cd Strata/engine/src/nemochonk
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target ncx -j8
```

The binary is `build/ncx`. If Strata loads the engine via its component directory (on the test machine: `~/.local/share/strata/components/shapes/nemochonk/engine/0.1.96-linux-x86_64-cuda-cuda13/`, the directory name depends on your install), copy it as `strata-nemochonk`, update `sha256` and `bytes` for that entry in `engine-component.json` (`local:true`, drop `signature`), and restart the service:

```bash
systemctl restart strata-nemochonk-iq3s
```

### Option B: Apply only the patch

```bash
git checkout 0ad1f3d24          # upstream v0.2.48 (engine 0.1.100)
git am /path/to/sm75-v248.patch # or use the GitHub .patch / .diff link
# or apply without committing:
git apply --check /path/to/sm75-v248.patch
git apply /path/to/sm75-v248.patch
```

### Option C: Regenerate the patch from this branch

```bash
git format-patch -1 HEAD --stdout > sm75-v248.patch
```

### Hardware notes (optional, not prerequisites)

- Runs on stock hardware (68 SM, stock Tensor clocks) and still gets the main gain.
- Pick a 160–300 W power limit as you like; raise it for peak throughput.
- Optional UEFI Tensor-rate unlock and 72 SM unlock add further gains on top; neither is required by the patch.

## 4. Tunable environment variables

All optional; leaving them unset uses the recommended defaults.

| Variable | Default | Purpose |
|---|---|---|
| `NCX_MQA_SPLIT` | `2` | DSA MQA split-KV count; `0` = legacy portable kernel, `2` / `4` = split factors |
| `NCX_MQA_DENSE` | `1` | Dense causal DSA MQA prefill on cuBLAS fp16 Tensor Cores; `0` falls back to the split kernel |
| `NCX_MQA_DENSE_MAXKV` | `4096` | Max kv length using the dense path |
| `NCX_MQA_DENSE_CHUNK` | `64` | Token chunk size for the dense path |
| `NCX_MQA_TC75` | `1` | Whether the upstream sm75 `tc_w4` MQA path is allowed; `0` disables it |
| `NCX_GDP_REC2` | `1` | GDP prefill recurrence v2 (fp16 scratch); `0` falls back to the original `nc_gdp_recurrence` |
| `NCX_GDP_EXP` | `1` | GDP recurrence algebraic unrolling; `0` disables |
| `NCX_GDP_CHK` | unset | When `1`, runs old and new GDP kernels per layer and prints `[gdp-chk] max/mean` (debug only) |
| `NCX_IQ_TC75` | `1` | Enable sm_75 INT8 IMMA expert prefill kernel; `0` disables for A/B testing |
| `NCX_IQ_TC75_DEC` | `0` | Experimental: TC75 on the decode side (`1` = T=2..8, `2` = T=1..8) |
| `NCX_IQ_FULL` | `1` | Full on-the-fly IQ decode path; `0` = lightweight path |
| `NCX_IQ_FUSE` | `0` | Experimental extra fusion toggle |
| `NCX_PEER_EARLY` | `1` | Device-side early expert dispatch in peer_pool; `0` disables |
| `NCX_PEER_EARLY_SPLIT` | `1` | Also split resident experts for short sequences (T<=8) |
| `NCX_PEER_DIRECT` | mode default | Force direct mailbox path in pool mode |
| `NCX_DHOST` | unset | Print per-layer host-side timing breakdown (us) for profiling |

## 5. Measured results

Platform: 2× RTX 2080 Ti 22G (sm_75, 72 SM + Tensor-rate unlock, **160 W power limit**, 3-channel DDR4-1600, MTP speculative decoding on), `NemoChonk-Nano-95B-A7B-Heretic-GSQ-RCO-3.25.gguf`, ctx 262144. Prefill = 2918-token probe, mean of 3 runs.

| Configuration | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Stock 0.1.100 (no patch) | 987 | ≈102 |
| **This branch, v0.2.48 patch (defaults)** | **2011** (2023 / 2001 / 2008) | **≈128** (400-token request in 3.13 s, MTP `used=279 accepted=102`) |
| This branch with `NCX_IQ_TC75=0` (A/B) | 938 | — |
| Old v0.2.47 patch build (engine 0.1.99) | 1975 | ≈108–142 |

Breakdown: prefill is **≈2.04×** stock 0.1.100, and TC75 (sm_75 INT8 IMMA fused IQ decoding) is the bulk of it (turning it off drops 2011 → 938); the rest comes from dense MQA prefill, split-KV, GDP rec2 and the peer early pipeline. Higher absolute numbers from the old v0.2.47 builds (build38–40 at 300 W / 200 W) were measured at different power limits and are not directly comparable.

## 6. Scope and license

- Tuned for **Turing sm_75 + GSQ-RCO-IQ3_S + dual-GPU peer path**; other architectures or quant formats compile but are unverified.
- Based on upstream `0ad1f3d24` (v0.2.48 / engine 0.1.100). If upstream `main` has moved on, adapt the patch and re-test.
- MIT licensed; keep `LICENSE` and the copyright/third-party notices in `notices/` and `terminal/engine/licenses/` when redistributing.
