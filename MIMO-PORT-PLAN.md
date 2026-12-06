# MiMo-V2.6-Flash 移植规格书 (MIMO-PORT-PLAN, 2026-12-05)

> 目标: 让 Strata 引擎原生运行 `dealignai/MiMo-V2.6-Flash-RL-UNCENSORED` 的 IQ2 混合量化
> (93.8GB, 2.41BPW), 双 V100 多模态吞吐调优。模板 = `src/dsv41/` (GGUF 直读 lane, 30,688 行)。
> 配套: [GLM-PORT-STATUS.md](GLM-PORT-STATUS.md) (ops 模式) / [GLM-PORT-LESSONS.md](GLM-PORT-LESSONS.md) (工程教训)。

## 1. 目标模型架构解码 (config.json 实测)

| 项 | 值 | Strata 引擎现状 |
|---|---|---|
| arch (GGUF) | `mimo2` (MiMoV2ForCausalLM) | ❌ 需新增家族模块 `src/mimo2/` |
| 层数 | 48 主层 + 3 MTP (blk.48-50) | MTP: 主图不含 (与 glm_mtp 同类, 先跳过) |
| 注意力 | 每第 5 层全注意力 (8 个), 其余 40 层 SWA-128 | ⚠️ 需新 SWA 路径 (glm_window.cu/qsa.cu 可参照) |
| 注意力细节 | fused_qkv (12288=64×192 q + 4×192 kv), GQA 16:1, partial RoPE (0.334), SWA sink bias=true, value_scale=0.707, attention_chunk_size=128 | ⚠️ 逐项实现 (无现成) |
| MoE | **256 路由专家 × top-8**, moe_intermediate=2048, bf16 router, norm_topk_prob, 无共享专家 | ✅ **与 DeepSeek-V4.1 同构 (256×top8)** — ds4 专家路径近乎直迁 |
| 词表/头 | 152576, eos=151645 | tokenizer 沿用 GGUF |
| 上下文 | 1M (rope_theta 1e7, partial RoPE) | 1M×2 有 GLM 先例 |
| 权重 (我们的量化) | mxfp4 (blk.7) / IQ2_XXS (gate/up) / IQ2_XS (down) / IQ2_S·IQ3_S (敏感层) / Q6_K (blk.47,48-50,blk.0) / Q8_0 (attn_output, token_embd) | ✅ IQ2/XS/S+IQ3_S CUDA 内核已在 ds4_iq.cu; Q6_K/Q8_0 CPU 去量化已在 dequant.hpp; **MXFP4 缺** → 加载侧转 BF16 (格式极简) |

## 2. 复用资产清单 (实测在库)

| 资产 | 位置 | 复用方式 |
|---|---|---|
| GGUF 直读 (BF16+MXFP4+IQ) | `src/dsv41/ds4_gguf.cu` (1773 行, project-maya v1.1.17 移植) | mimo2 权重加载的地基 |
| IQ2_XXS/XS/S + IQ3_S CUDA 内核 | `src/dsv41/ds4_iq.cu` (1776 行, B=66/74/82/110 + iq grids) | 直接 include |
| MXFP4 设备专家 | `ds4_gguf.cu` 主路径已含 | 直接复用 |
| MoE 路由 (256×top8, bf16 router) | `ds4_experts_rule.hpp` + 专家 GEMM 路径 | 结构同构, 改超参 |
| 滑窗/注意力参照 | `glm_port/src/core/glm_window.cu`, `src/glm_port/src/kernels/cuda/qsa.cu` | SWA 语义参照 |
| 打包/加载器契约 | `src/glm_port/src/core/weights.cpp` (pack index.txt + 四池 bin) 或 ds4 GGUF 直读 | 二选一: **GGUF 直读 (ds4 式) 免 Pack 程序** ✓ |
| serve 家族分支 | `serve/server.py` set_family (glm 分支先例 + LESSONS #3 键名坑) | 新 mimo 分支 |
| 停止契约 | 引擎默认集 (glm_main.cpp 模式): eos=151645 从 GGUF 键取 | 不硬编码 |
| CPU dequant | `include/strata/artifact/dequant.hpp` (Q8_0/Q6_K/Q2_0) | 补 MXFP4 (~20 行) |

## 3. 工作分解 (WBS)

- **W1 权重加载里程碑 (今夜)**: `src/mimo2/` 骨架 — GGUF 头解析 → 508 张量清单 → 类型分派表 → mxfp4→BF16 加载转换 → 设备驻留规划 (2×32GB: 注意力+blk.0-9,30-47 专家 GPU / 其余 CPU, 沿用 -ot 分层思路)
- **W2 注意力图**: fused_qkv 拆分 → GQA → partial RoPE (0.334 × 头维度前段) → SWA-128 (40 层, sink bias) / full (8 层, sink bias=false) → value_scale 0.707 → output
- **W3 MoE 图**: router bf16 → top-8 (norm_topk_prob) → 256 专家 GEMM (复用 ds4 专家路径) → 加权聚合
- **W4 解码/预填双路**: prefill (chunk 128 对齐 attention_chunk_size) + decode (SWA 窗口状态)
- **W5 server 集成**: server.py mimo 分支 (special_ids 按家族取键 — LESSONS #3) + chat_template_kwargs (enable_thinking) + 工具调用 (MiMo chat template 待查 chat_template.jinja)
- **W6 多模态**: mmproj-MiMo (RL 版 Q8_0, 视觉塔与 UNCENSORED 逐位同) — mtmd 路径按 GLM 先例
- **W7 调优**: -fa / -b/-ub / --parallel / KV 量化 / offload 分层扫描 → 吞吐阶梯表 (GLM runbook 格式)
- **W8 验收**: dealignai 声称项复测 — HarmBench-320 四级判卷 (OFF 99.69% / ON 90.94% 参照) + MMLU (−0.14pp 参照) + 视觉合成图 (CODE 7482) + 多轮数学链 ([2961,987,31.42,351.36]) + 多轮连贯性

## 4. 风险与对策

- R1 partial RoPE + sink bias 是本引擎未见的组合 → 先在微型对拍 (HuggingFace modeling_mimo_v2.py 作教师, 逐层 logits 对比)
- R2 SWA-128 的 KV 窗口管理与 1M 上下文交互 → GLM 1M×2 的窗口池先例
- R3 mxfp4 加载转换的数值保真 → dequant 自检 (Q2_0 的 STRUCTURAL INVARIANT 模式, dequant.cpp 先例)
- R4 256 专家 CPU/GPU 分层 → glm_multi.cu / remote_experts.cpp 先例
- R5 V100 (sm_70): ds4 内核原生编入 sm70 ✓ (构建已验); IQ3_S 在 sm70 无 MMQ 路径的 fallback 已在 llama.cpp 侧验证

## 5. 里程碑

- M1 (今夜): W1 权重加载 — GGUF → 张量清单 → 设备布局规划 → 加载自检
- M2: W2+W3 图实现, 微型对拍
- M3: 端到端 decode 出 token
- M4: server 集成 + opencode connect 双 PASS
- M5: 多模态 + 调优阶梯 + 验收套件全绿
- M6: 文档 (EN+CN) + fork 推送 (github.com/zhuxm-ai/Strata)

## 6. 里程碑记录

### M2/W2+W3 图实现 + 微型对拍 (2026-12-06, 绿)

**交付物** (`src/mimo2/`):
- `mimo2_graph.hpp/.cpp` — 图语义层 + CPU 参考实现: fused qkv 行段拆分 (q 64×192 | k kv×192 | v kv×128,
  索引数学零拷贝) → GQA → partial RoPE (前 64 维半对旋转, 全注意力 1e7 / SWA 1e4 双基) → SWA-128 窗口
  (ring 状态, 槽 = pos % window) + sink 列 softmax (SWA 层) → value×0.707 (入缓存前, HF 逐位同序) → o_proj;
  MoE: sigmoid → noaux_tc 选择 (score+bias 的 top-8, n_group=1) → norm_topk_prob (bare score / (Σ+1e-20))
  → 专家 silu MLP 加权聚合; 预填按 chunk 分批 (默认 128), 解码单 token, 同一 KV 状态; MTP 块跳过。
- `mimo2_kernels.cuh/.cu` — 设备核 (sm_70 编译验证, GPU 恢复后由 dev_test 跑): partial rope / GQA 窗口
  注意力 (含 sink, ring 与全量两种 KV 读法) / sigmoid noaux_tc 路由。专家 GEMM 走 ds4_iq (tg/td 逐角色)。
- `mimo2_parity.py` — 教师: 微型 MiMo (5 主层 [full+dense, SWA+MoE ×3, full+MoE] + 1 MTP 跳过块,
  D=64, 8 头, d_k 48/d_v 32, rope 16, window 16, 16 专家 top-8, 全部 mimo 特有解剖按真实比例缩小),
  写 mimo2 GGUF (F32 与 BF16 两种 lane, 元数据键与张量命名同 93.8GB 源), HF remote-code CPU 前向
  (transformers 5.3.0 经 PYTHONPATH 遮蔽) 出参考 logits + 逐层 hidden (预填 32 + 逐 token 解码 8 步)。
- `mimo2_graph_test.cpp` — 对拍闸门 (逐层 + 全 logits + argmax)。
- `mimo2_load_test.cpp` 增补: 真实文件的 GraphCfg 读入门 (39 SWA sink / 47 MoE / freq 1e7·1e4)。

**对拍结果** (容差纪律: F32 绝对 atol, BF16 以相对规模计 — 见 test 内注释):
- F32 (纯数学闸门): 逐层 worst |Δ| ≤ 2.9e-6 (atol 1e-2), 预填 32×512 logits worst 1.5e-6,
  解码 8 步 worst 1.2e-6, argmax 40/40 全合。
- BF16 (舍入链, `--bf16`): 逐层 worst ≤ 1.6% of scale (bar 2%), 解码 0.7%, argmax 教师选择全落在
  引擎 top-2 (可判位 32/32; 位置 19 教师自身 top-2 gap=0 平手)。残差已定性: 稀疏 (0.5%→11% 逐层复利)、
  绝对主导 (GEMM 噪声底 = 输入 ULP × 权重), 是不同累加顺序下的 bf16 边界翻转, 非语义错误 —
  F32 闸门 3e-6 证明语义全对。
- chunk 透明性: chunk 7 / 16 / 64 三档同 PASS (分块纯实现细节)。

**编译**: STRATA_BUILD_MIMO2=ON + STRATA_ENABLE_CUDA=ON (sm_70-real, STRATA_EXPERIMENTAL_SM60) 全绿:
strata_mimo2_impl / mimo2_load_test / mimo2_graph_test / strata_mimo2_cuda / mimo2_dev_test
(无卡环境 SKIP, 设备验证待 GPU 恢复)。W1 闸门在 93.8GB IQ2_Mix 真实文件复验 PASS (0 失败)。

**W1 增补** (同提交): Geometry 补 `rope_freq_base` / `rope_freq_base_swa` (真实文件键
`mimo2.rope.freq_base[_swa]`, 源模型 1e7/1e4 分层基 — 引擎此前未见); `expert_gating_func` 键按
llama.cpp 整数枚举读 (2=sigmoid), 兼容字符串形式。

**未决 (移交 W4 设备路径)**: ① 真实文件的 KV 双精度问题不存在——设备路径 KV 落 BF16/F16 时
partial-rope 后的 K 与 ×0.707 后的 V 的舍入需与 CPU 参考对拍 (dev_test 扩展); ② 专家 blob 打包
(ffn_*_exps 三张量 → ds4_iq 的 plan/tr 布局) 在加载侧, 属 W4; ③ MTP 跳过已验证, glm_mtp 式后续
处理 (draft 路径) 未做; ④ HF 侧 sinks 只在 SWA 层 + MTP 的拓扑已从真实文件证实, 设备核按
"sinks 张量存在即加列" 通用处理。
