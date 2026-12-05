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
