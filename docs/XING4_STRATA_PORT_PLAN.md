# Xing4.0-29B-A4B 在 Strata 上的可行性分析与移植方案

- 分析对象仓库：`/home/emb/Strata`，commit `51c71e19b`（`main`）
- 模型：`XingChen-AGI/Xing4.0-29B-A4B`（Hugging Face safetensors）+ `XingChen-AGI/Xing4.0-29B-A4B-GGUF`（官方 GGUF）
- 目标硬件：本机 NVIDIA Tesla T4（sm_75, 15GB）+ 503GB 内存；另有 3× 华为 Atlas（310P 系）
- 结论时间：2026-12-16

---

## 0. 摘要（TL;DR）

1. **当前版 Strata 不能直接跑该模型**：Strata 只加载 GGUF，且引擎有硬编码家族白名单，`Xing4_0ForCausalLM` / `xing4_0` 不在其中。
2. **但移植成本远低于「从零写引擎」**：`engine/src/hy4flash_gguf/` 已经实现了 MLA + MoE + GGUF + 超连接骨架，且读取的 `hc_attn_*` / `hc_ffn_*` 张量名与官方 Xing4 GGUF 完全一致。
3. **前期直接用官方 GGUF 打通**：`general.architecture = xing4_0`，张量命名符合 Strata 的 `blk.N.*` 约定，先不写转换器即可验证引擎；**后期必须补 HF→GGUF 转换器（M4）**，否则自训练/微调权重无法进入 Strata。
4. **T4 不是死路**：Strata CUDA 构建默认支持 sm_75，矩阵乘走 fp16（非 bf16）。
5. **真正的工作量在前向适配与数值对齐**：纯 MLA、标准 DeepSeek MoE、Sinkhorn mHC、MTP、serve/launch 集成。估计 **M0 1–3 天，M1 1–3 周，M2 3–7 天，M3 视情况**。

> 2026-12-18 实机更新：上面的第 1 条描述的是 2026-12-16 的上游基线。当前工作分支已经在 T4 上完成
> `xing4_0` 引擎、`strata launch`、OpenAI 兼容 serve 和自然中文长 prompt 验证；最终常驻的是 Q4_K，
> 详见 §7 的 `2026-12-18 长 prompt 修复与 Q4_K / Q6_K 对照`。

---

## 1. 目标与范围

目标：让 **Strata 引擎**（不是 vLLM / llama.cpp）加载并运行 `Xing4.0-29B-A4B`，对外提供 OpenAI 兼容 API。

范围：
- 引擎层：新增模型家族 `xing4_0`，实现前向与 KV cache。
- 服务层：`strata launch` / `serve` 的模型识别、参数、推理/工具解析。
- 不在本次范围：训练、微调、多卡张量并行（mHC 原生不支持 pipeline 并行）。

---

## 2. 模型架构解析

数据来源：模型自带 `config.json`、`modeling_xing4_0.py`、safetensors index、官方 GGUF 头。

### 2.1 核心配置（`config.json`）

| 字段 | 值 | 说明 |
|---|---|---|
| `architectures` | `Xing4_0ForCausalLM` | 架构名 |
| `model_type` | `xing4_0` | HF model_type |
| `num_hidden_layers` | 40 | 主干层数 |
| `hidden_size` | 3584 | |
| `num_attention_heads` | 32 | |
| `num_key_value_heads` | 32 | |
| `q_lora_rank` | 768 | MLA query 低秩 |
| `kv_lora_rank` | 512 | MLA KV 低秩 |
| `qk_nope_head_dim` | 128 | |
| `qk_rope_head_dim` | 64 | |
| `v_head_dim` | 128 | |
| `intermediate_size` | 9216 | dense MLP |
| `first_k_dense_replace` | 2 | 前 2 层为 dense |
| `n_routed_experts` | 64 | 路由专家数 |
| `num_experts_per_tok` | 4 | top-4 |
| `moe_intermediate_size` | 1024 | 专家 FFN 宽度 |
| `n_shared_experts` | 1 | 共享专家 |
| `scoring_func` | `sigmoid` | 路由打分 |
| `topk_method` | `noaux_tc` | |
| `routed_scaling_factor` | 2.0 | |
| `num_nextn_predict_layers` | 1 | MTP |
| `max_position_embeddings` | 262144 | 256K |
| `rope_scaling.type` | `yarn` | factor 64 |
| `hc_mult` | 4 | 超连接残差流数量 |
| `hc_sinkhorn_iters` | 20 | Sinkhorn 迭代 |
| `hc_eps` | 1e-6 | |
| `dtype` | `bfloat16` | |

### 2.2 注意力：标准 DeepSeek MLA

张量（每层）：
- `self_attn.q_a_proj.weight` / `q_a_layernorm.weight` / `q_b_proj.weight`
- `self_attn.kv_a_proj_with_mqa.weight` / `kv_a_layernorm.weight` / `kv_b_proj.weight`
- `self_attn.o_proj.weight`

前向（`modeling_xing4_0.py:333`）：
- `q = q_b_proj(norm(q_a_proj(h)))`
- `kv = kv_a_proj_with_mqa(h)` → split 成 `kv_lora (512)` + `k_rope (64)`
- `k_pass = kv_b_proj(norm(kv_lora))` → split 成 `k_nope (128)` + `v (128)`
- `k_rope` 广播到所有头；RoPE 用 yarn。
- 与 DeepSeek-V3 系列 MLA 基本一致。

### 2.3 MoE：标准 DeepSeek MoE

每层（`layer_idx >= first_k_dense_replace`）：
- 路由：`mlp.gate.weight` + `mlp.gate.e_score_correction_bias`
- 专家：`mlp.experts.<0..63>.{gate,up,down}_proj.weight`（GGUF 中合并为 `ffn_*_exps`）
- 共享专家：`mlp.shared_experts.{gate,up,down}_proj.weight`（GGUF `ffn_*_shexp`）
- 路由：sigmoid + noaux_tc，top-4，`routed_scaling_factor=2.0`，`norm_topk_prob=true`

前 2 层为 dense MLP：`mlp.{gate,up,down}_proj.weight`。

### 2.4 mHC：自定义多流超连接（核心差异点）

`modeling_xing4_0.py:451` `Xing4_0HyperConnection`：
- 输入：`hidden_streams` 形状 `[B, T, hc_mult=4, hidden]`
- 权重：`hc_fn`（`(2+hc)*hc` 行）、`hc_base`、`hc_scale`
- 计算：
  - `flat = RMSNorm(flatten(streams))`
  - `[pre_w, post_w, comb_w] = flat @ hc_fn^T`，加 `hc_base`、乘 `hc_scale`
  - `pre = sigmoid(...)`，`post = 2*sigmoid(...)`
  - `comb` = 对 `hc×hc` logits 做 clamp → exp → **Sinkhorn 20 次**（行/列归一化）
  - `collapsed = sum_k pre_k * stream_k`
- 残差更新（`DecoderLayer.forward:486`）：
  - `new_streams_k = post_k * sublayer_out + sum_j comb[k,j] * old_streams_j`
- 每个 DecoderLayer 有 `attn_hc` 与 `ffn_hc` 两套。

这是 DeepSeek 没有的部分，也是移植的关键新内核。

### 2.5 MTP

`num_nextn_predict_layers=1`，GGUF 里 `blk.40.nextn.*`（`eh_proj`、`enorm`、`hnorm`、`shared_head_*`）。

---

## 3. Strata 引擎现状

### 3.1 加载格式与家族白名单

- 引擎只读 GGUF（`GgufModel`/`GgufFile`）。
- 家族白名单（`engine/include/strata/artifact/model_family.hpp:24`）：
  - `qwen4exp`、`qwen35moe`、`hy_v4_flash`、`inkling2*`、`bailing_moe_v3`
- 当前构建只放行 `Qwen4Exp`（`model_family.hpp:71`）。
- 未知架构 → `model_family.hpp:76`：`"this is not a model family Strata knows"`。
- 闸门：`engine/include/strata/artifact/gguf_reader.hpp:1069` `check_engine_architecture`。
- 运行时实测（safetensors 目录）：
  `strata models import --plan /data/Xing4.0-29B-A4B`
  → `strata: no GGUF files found at the model import path (or in the folders inside it)`

`strata serve` 只接自家引擎（`--engine strata|mock`），没有外部 vLLM/transformers 后端。

### 3.2 最接近的引擎：`hy4flash_gguf`

- 规模约 7.7 万行，已实现：
  - GGUF 读取、分片、权重预算加载（`take(...)`）
  - MLA（`geometry.cpp:100-110` 读 `attention.q_lora_rank/kv_lora_rank/key_length_mla/value_length_mla/key_length`）
  - MoE（`geometry.cpp:84-92` 读 `expert_*`）
  - 超连接：`geometry.cpp:77-79` 读 `hyper_connection.count/epsilon/magnitude`
  - 超连接张量：`forward.cu:4696-4709` 读 `hc_attn_fn/scale/base`；`forward.cu:5137-5139` 读 `hc_ffn_*`
  - 超连接内核：`ihc.cu`（`hc_gates/hc_reduce/hc_post`）
  - MTP、KV cache、sampler、serve 循环
- 差异：
  - `hy4flash` 有 `indexer.*`、`attn_sinks`、`attn_gate`、`sliding_window`、Engram、DFly2、vision；Xing4 没有。
  - `hy4flash` 是 LatentMoE（需要 `expert_latent_length`）；Xing4 是标准 MoE（`moe_intermediate_size=1024`）。
  - `hy4flash` 的 comb 归一化用 `hyper_connection.magnitude`；Xing4 用 **Sinkhorn**（`hyper_connection.sinkhorn_iterations=20`），`ihc.cu` 目前没有 sinkhorn。

### 3.3 构建与硬件

- CUDA 构建默认包含 **sm_75**（`engine/cmake/backends/cuda.cmake:17`），并有 `sm75_series_test`。
- 矩阵乘走 **fp16**（`engine/src/hy4flash_gguf/mat.cu:38` `__half`），不依赖 bf16。
- 家族用编译开关控制，例如 `STRATA_BUILD_HY4_FLASH`（`engine/CMakeLists.txt:837`）。

---

## 4. 官方 GGUF 事实（实测）

通过 HTTP Range 读取 `xing4_0-29b-q6_k.gguf` 头部解析（另抽检 IQ4_NL / IQ4_XS / Q5_0 / Q8_0）：

- GGUF v3，977 个张量；元数据 60–61 个（q6_k 全文件实测 61）。
- `general.architecture = xing4_0`
- 关键元数据：
  - `xing4_0.block_count = 41`（40 主干 + 1 MTP）
  - `xing4_0.context_length = 262144`
  - `xing4_0.embedding_length = 3584`
  - `xing4_0.feed_forward_length = 9216`
  - `xing4_0.attention.head_count = 32`
  - `xing4_0.attention.head_count_kv = 1`
  - `xing4_0.attention.q_lora_rank = 768`
  - `xing4_0.attention.kv_lora_rank = 512`
  - `xing4_0.attention.key_length = 576`
  - `xing4_0.attention.value_length = 512`
  - `xing4_0.attention.key_length_mla = 192`
  - `xing4_0.attention.value_length_mla = 128`
  - `xing4_0.expert_count = 64`
  - `xing4_0.expert_used_count = 4`
  - `xing4_0.expert_feed_forward_length = 1024`
  - `xing4_0.expert_shared_count = 1`
  - `xing4_0.expert_weights_scale = 2.0`
  - `xing4_0.expert_weights_norm = true`
  - `xing4_0.leading_dense_block_count = 2`
  - `xing4_0.nextn_predict_layers = 1`
  - `xing4_0.hyper_connection.count = 4`
  - `xing4_0.hyper_connection.sinkhorn_iterations = 20`
  - `xing4_0.hyper_connection.epsilon = 1e-6`
  - `xing4_0.rope.scaling.type = yarn`
  - `xing4_0.rope.scaling.factor = 64`
  - `xing4_0.rope.scaling.original_context_length = 4096`
  - `xing4_0.rope.scaling.yarn_beta_fast = 32`
  - `xing4_0.rope.scaling.yarn_beta_slow = 1`
  - `xing4_0.rope.scaling.yarn_log_multiplier = 0.1`

张量命名（977 个，按层折叠后的唯一名）：
```
blk.N.attn_q_a.weight
blk.N.attn_q_a_norm.weight
blk.N.attn_q_b.weight
blk.N.attn_kv_a_mqa.weight
blk.N.attn_kv_a_norm.weight
blk.N.attn_k_b.weight
blk.N.attn_v_b.weight
blk.N.attn_output.weight
blk.N.attn_norm.weight
blk.N.ffn_norm.weight
blk.N.ffn_gate_inp.weight
blk.N.exp_probs_b.bias
blk.N.ffn_gate_exps.weight
blk.N.ffn_up_exps.weight
blk.N.ffn_down_exps.weight
blk.N.ffn_gate_shexp.weight
blk.N.ffn_up_shexp.weight
blk.N.ffn_down_shexp.weight
blk.N.ffn_gate.weight   (dense, 2 layers)
blk.N.ffn_up.weight     (dense, 2 layers)
blk.N.ffn_down.weight   (dense, 2 layers)
blk.N.hc_attn_fn.weight
blk.N.hc_attn_base.weight
blk.N.hc_attn_scale.weight
blk.N.hc_ffn_fn.weight
blk.N.hc_ffn_base.weight
blk.N.hc_ffn_scale.weight
blk.40.nextn.eh_proj.weight
blk.40.nextn.enorm.weight
blk.40.nextn.hnorm.weight
blk.40.nextn.embed_tokens.weight
blk.40.nextn.shared_head_head.weight
blk.40.nextn.shared_head_norm.weight
token_embd.weight
output.weight
output_norm.weight
```

量化档位（ModelScope `Xing4.0-29B-A4B-GGUF`；主导张量类型为头解析实测）：

| 量化 | 大小 | 主导张量类型 | CUDA 引擎 |
|---|---:|---|---|
| iq2_M-slim | 11.8 GB | 未解析 | 待验证 |
| iq3_xxs | 14.0 GB | 未解析 | 待验证 |
| iq4_xs | 18.3 GB | IQ4_XS 438 / IQ4_NL 40 / … | ❌ IQ4_XS/IQ4_NL 不支持 |
| iq4_nl | 19.2 GB | IQ4_NL 243 / BF16 327 / F32 406 | ❌ |
| q5_0 | 20.4 GB | Q5_0 475 / F32 397 / F16 80（953 张量，缺 blk.40） | ❌ |
| q6_k | 26.9 GB | Q6_K 439 / F32 406 / F16 80 / Q8_0 40 / BF16 12（977 张量） | ✅ |
| q8_0 | 34.2 GB | Q8_0 479 / F32 406 / F16 80 / BF16 12 | ✅ 但过大 |

依据：`engine/include/strata/hy4flash_gguf/own_decode.hpp:35-40`（mmvq 只认 Q8_0/Q4_K/Q6_K）、`engine/src/hy4flash_gguf/own/decode_mv.cu:531`、`engine/src/hy4flash_gguf/pgemm/dense_gemm.cu:150-151`（dense 另含 F32/F16/BF16）。IQ4_NL / IQ4_XS / Q5_0 都不在列。

**结论：M1 的 golden 只能是 `q6_k`**（26.87GB；experts 22.54GB、head/embed/MTP 2.70GB、attention 1.04GB、dense+shared 0.56GB、hc 0.03GB）。T4 15GB 必须走专家流式（`--expert-vram`）。IQ2/IQ3 档尚未解析；若其主类型是 Q2_K/Q3_K，也不在 mmvq 白名单，需要补内核或改选 Q4_K。

**本地文件（2026-12-17）**：`/data3/liyf/strata-docker/data/Xing4.0-29B-A4B-GGUF/xing4_0-29b-q6_k.gguf`（容器内 `/data/Xing4.0-29B-A4B-GGUF/`），26,876,812,000 B，SHA256 `e70632141b7cce3360471c83eb4d250ff6d3764f4e23a88db8cc930af52f6bba`，与 ModelScope 文件表一致；`strata-gguf … --check` 对全文件输出 `architecture guard: PASS`（version 3 / 977 tensors / 0 out of range）。HF 权重在 `/data/Xing4.0-29B-A4B`（62.43 GB safetensors）。


---

## 5. 可行性判定

### 5.1 各后端

| 后端 | 本机能否跑 | 说明 |
|---|---|---|
| Strata（现状） | ❌ | 格式 + 架构双阻断 |
| Strata（移植后） | ✅ 可行 | 复用 hy4flash_gguf，工作量在 M1 |
| vLLM（官方插件） | ❌（T4） | 要求 bf16 GPU + 无 pipeline 并行；T4 sm_75 无 bf16 |
| vLLM-Ascend | ❌ | 要求 Ascend 910B2 ×2；本机是 310P 系 Atlas |
| llama.cpp（官方定制分支） | ✅ | 需官方 GGUF + `xing4_0-port` 分支，支持 CPU/部分 GPU 卸载 |
| transformers 远程代码 | ⚠️ | CPU bf16 可跑，慢；需 transformers 5.x |

### 5.2 硬件

- T4：sm_75，fp16 可用，bf16 不可用。Strata 的 fp16 路径适配。
- 15GB 显存 vs **q6_k 26.9GB 权重（其中 experts 22.5GB）** → 必须专家流式/部分常驻；IQ4_NL 19.2GB 虽小，但引擎不支持该量化类型。
- 503GB 内存 + 64 核：纯 CPU 或大量卸载可行。
- Atlas 310P：不满足 vLLM-Ascend 的 910B2 要求；Strata 无 Ascend 后端。

---

## 6. 移植方案

### 6.1 复用清单

| 能力 | 位置 |
|---|---|
| GGUF 读取/校验 | `engine/include/strata/artifact/gguf_reader.hpp`、`engine/src/hy4flash_gguf/geometry.cpp` |
| 权重预算与流式加载 | `hy4flash_gguf/forward.cu` 的 `take(...)` |
| MLA 投影加载 | `forward.cu:4696-4709` |
| MoE 专家加载/计算 | `forward.cu`、`prefill_moe.cu`、`cpu_experts.cpp` |
| 超连接 pre/post 内核 | `hy4flash_gguf/ihc.cu` |
| KV cache / sampler / MTP | `kv_cache.cu`、`sampler.cpp`、`mtp.cu` |
| serve 引擎循环 | `terminal/serve/server.py` |
| sm_75 / fp16 | `cmake/backends/cuda.cmake:17`、`mat.cu:38` |

### 6.2 改造清单

| # | 改动 | 文件 |
|---|---|---|
| 1 | 家族枚举 + arch 映射 | `engine/include/strata/artifact/model_family.hpp:15,24,71` |
| 2 | 架构守卫 | `engine/include/strata/artifact/gguf_reader.hpp:1069` |
| 3 | 几何读取（`xing4_0.*` 前缀） | 新增 `xing4_gguf/geometry.cpp`（参考 `hy4flash_gguf/geometry.cpp`） |
| 4 | 纯 MLA 前向（去 indexer/sinks/gate/sliding） | `xing4_gguf/attention.cu` |
| 5 | 标准 DeepSeek MoE（替换 LatentMoE） | `xing4_gguf/prefill_moe.cu` / `forward.cu` |
| 6 | Sinkhorn mHC 内核（20 次） | `xing4_gguf/ihc.cu`（改 `ihc.cu` 的 comb 归一化） |
| 7 | dispatch | `engine/src/program/generate.cpp:4156-4171` |
| 8 | 构建开关 | `engine/CMakeLists.txt:837` 旁加 `STRATA_BUILD_XING4_0` |
| 9 | serve/launch | 仿 `terminal/serve/hy4_kind.py` 加 `xing4_kind.py`、dialect、runconfig |
| 10 | reasoning/tool parser | 仿 `qwen4_dialect.py` |

### 6.3 GGUF 转换补全（后期，M4）

> 前期先用官方 `Xing4.0-29B-A4B-GGUF` 打通引擎；转换器与引擎实现正交，等张量映射在官方 GGUF 上验证通过后再补，避免一开始就同时调「转换 + 前向」两套误差。

目标：把任意 Hugging Face safetensors（含自训练 / 微调 / 裁剪权重）转成 Strata 可读的 `xing4_0` GGUF。

**落地状态（2026-12-17）**

- 转换器落在 `terminal/tools/xing4_convert.py`（配套 `xing4_quant.py`、`test_xing4_convert.py`、`test_xing4_quant.py`），不修改 vendored `strata-gguf-py`；写盘复用它的 `GGUFWriter`，tokenizer 读 `tokenizer.model` 或 `--tokenizer-from` 官方 GGUF。
- 映射审计：对官方 `xing4_0-29b-q6_k.gguf` 逐张量核对，**977/977 名称+形状一致，0 missing / 0 extra / 0 shape mismatch**；tokenizer 131072 pieces 的 tokens/scores/types 全一致；官方 61 个元数据键中的 57 个 `xing4_0.*` / `general.*` 全部存在且值一致。
- 量化补全：gguf-py 只有 Q6_K/Q4_K 的**反**量化，没有正量化。`xing4_quant.py` 逐条移植 `quantize_row_q6_K_ref` / `quantize_row_q4_K_ref`（含 `make_qx_quants` / `make_qkx2_quants`），与 `ggml-quants.c` 的 C 参考**逐字节一致**（7 类数据 × 2000 blocks，0 字节差异；单测用固定 SHA-256 锁住）。float32 的求和顺序、`nearest_int` 舍入、int→float 提升均按 C 的语义处理。
- 与官方 GGUF 不是逐字节相同（官方疑似用了 imatrix 或不同量化版本），但两边到 HF 原始权重的相对误差相当、我们略低：`blk.0.attn_q_a` 1.775e-2 vs 1.776e-2、`blk.0.attn_output` 1.783e-2 vs 1.838e-2、`blk.0.ffn_down` 1.788e-2 vs 1.875e-2；cos ≥ 0.99984。说明张量方向/拆分映射正确，差异来自量化参数而非映射。
- 拆分/堆叠专项：官方 `blk.0.attn_v_b` 反量化到 HF 构造数组 rel 1.8816e-2、cos 0.99982337；官方 `blk.2.ffn_gate_exps` rel 1.7689e-2、cos 0.99984362，64 个专家逐个 rel 0.01740–0.01849 —— kv_b 按 head 拆 K/V 与专家按 0 轴堆叠的方向正确。
- 端到端：`--layers 2 --outtype q6_k` 真实写盘完成，`0.92 GiB / 41 tensors`（18 Q6_K、17 F32、4 F16、2 Q8_0）。`GGUFFile` 回读：41/41 名称+形状一致、无越界、元数据/tokenizer/chat_template 与官方一致、Q6_K 解码有限。`strata models import --plan` 对该**故意不完整**的测试文件报 `missing_or_unexpected_expert_quantization`（文件中没有专家张量），符合预期；真实全量文件含 Q6_K 专家张量。

实现位置：
- 实际落地：`terminal/tools/xing4_convert.py`（独立工具；vendored `strata-gguf-py` 保持冻结，只复用其 writer/reader）。
- 若后续要并入 `strata launch` 的自动转换链，再在 `engine/third_party/strata-gguf-py/converter/conversion/xing4.py` 注册；当前不需要，避免动冻结的第三方树。
- tokenizer 用仓库自带的 SentencePiece 处理（`tokenizer.model`），或 `--tokenizer-from` 直接复制官方 GGUF 的数组。

**张量映射（HF → GGUF）**

| HF 张量 | GGUF 张量 | 备注 |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | |
| `lm_head.weight` | `output.weight` | `tie_word_embeddings=false` |
| `model.norm.weight` | `output_norm.weight` | |
| `model.layers.N.input_layernorm.weight` | `blk.N.attn_norm.weight` | |
| `model.layers.N.post_attention_layernorm.weight` | `blk.N.ffn_norm.weight` | |
| `...self_attn.q_a_proj.weight` | `blk.N.attn_q_a.weight` | |
| `...self_attn.q_a_layernorm.weight` | `blk.N.attn_q_a_norm.weight` | |
| `...self_attn.q_b_proj.weight` | `blk.N.attn_q_b.weight` | |
| `...self_attn.kv_a_proj_with_mqa.weight` | `blk.N.attn_kv_a_mqa.weight` | |
| `...self_attn.kv_a_layernorm.weight` | `blk.N.attn_kv_a_norm.weight` | |
| `...self_attn.kv_b_proj.weight` | `blk.N.attn_k_b.weight` + `blk.N.attn_v_b.weight` | 按 `[heads, nope+v, 512]` reshape 后拆成 K/V；拆分顺序已用官方 GGUF 数值验证 |
| `...self_attn.o_proj.weight` | `blk.N.attn_output.weight` | |
| `...mlp.gate.weight` | `blk.N.ffn_gate_inp.weight` | 路由 |
| `...mlp.gate.e_score_correction_bias` | `blk.N.exp_probs_b.bias` | noaux_tc 偏置 |
| `...mlp.experts.{i}.gate_proj.weight` | `blk.N.ffn_gate_exps.weight` | 64 个专家堆叠为 3D |
| `...mlp.experts.{i}.up_proj.weight` | `blk.N.ffn_up_exps.weight` | 同上 |
| `...mlp.experts.{i}.down_proj.weight` | `blk.N.ffn_down_exps.weight` | 同上 |
| `...mlp.shared_experts.gate_proj.weight` | `blk.N.ffn_gate_shexp.weight` | |
| `...mlp.shared_experts.up_proj.weight` | `blk.N.ffn_up_shexp.weight` | |
| `...mlp.shared_experts.down_proj.weight` | `blk.N.ffn_down_shexp.weight` | |
| `...mlp.{gate,up,down}_proj.weight`（`N < first_k_dense_replace`） | `blk.N.ffn_{gate,up,down}.weight` | dense 前 2 层 |
| `...attn_hc.hc_fn / hc_base / hc_scale` | `blk.N.hc_attn_fn / hc_attn_base / hc_attn_scale.weight` | mHC |
| `...ffn_hc.hc_fn / hc_base / hc_scale` | `blk.N.hc_ffn_fn / hc_ffn_base / hc_ffn_scale.weight` | mHC |
| `eh_proj.weight` | `blk.40.nextn.eh_proj.weight` | MTP |
| `enorm.weight` / `hnorm.weight` | `blk.40.nextn.enorm.weight` / `blk.40.nextn.hnorm.weight` | MTP |
| `shared_head.head.weight` / `shared_head.norm.weight` | `blk.40.nextn.shared_head_head.weight` / `blk.40.nextn.shared_head_norm.weight` | MTP |
| `token_embd`（MTP 的 embed） | `blk.40.nextn.embed_tokens.weight` | 若与主 embed 共享需去重 |

**元数据映射（`config.json` → GGUF KV）**

| GGUF KV | 来源 |
|---|---|
| `general.architecture` | 固定 `"xing4_0"` |
| `xing4_0.block_count` | `num_hidden_layers` |
| `xing4_0.context_length` | `max_position_embeddings` |
| `xing4_0.embedding_length` | `hidden_size` |
| `xing4_0.feed_forward_length` | `intermediate_size` |
| `xing4_0.attention.head_count` | `num_attention_heads` |
| `xing4_0.attention.head_count_kv` | 固定 `1`（MLA 单 latent） |
| `xing4_0.attention.q_lora_rank` / `kv_lora_rank` | 同名字段 |
| `xing4_0.attention.key_length` | `kv_lora_rank + qk_rope_head_dim` = 576 |
| `xing4_0.attention.value_length` | `kv_lora_rank` = 512 |
| `xing4_0.attention.key_length_mla` | `qk_nope_head_dim + qk_rope_head_dim` = 192 |
| `xing4_0.attention.value_length_mla` | `v_head_dim` = 128 |
| `xing4_0.attention.layer_norm_rms_epsilon` | `rms_norm_eps` |
| `xing4_0.expert_count` / `expert_used_count` | `n_routed_experts` / `num_experts_per_tok` |
| `xing4_0.expert_feed_forward_length` | `moe_intermediate_size` |
| `xing4_0.expert_shared_count` | `n_shared_experts` |
| `xing4_0.expert_gating_func` | sigmoid → `2` |
| `xing4_0.expert_weights_scale` | `routed_scaling_factor` |
| `xing4_0.expert_weights_norm` | `norm_topk_prob` |
| `xing4_0.leading_dense_block_count` | `first_k_dense_replace` |
| `xing4_0.nextn_predict_layers` | `num_nextn_predict_layers` |
| `xing4_0.rope.dimension_count` | `qk_rope_head_dim` |
| `xing4_0.rope.freq_base` | `rope_theta` |
| `xing4_0.rope.scaling.*` | `rope_scaling`（yarn / factor / original_context_length / beta_fast / beta_slow / mscale） |
| `xing4_0.hyper_connection.count` | `hc_mult` |
| `xing4_0.hyper_connection.sinkhorn_iterations` | `hc_sinkhorn_iters` |
| `xing4_0.hyper_connection.epsilon` | `hc_eps` |
| `xing4_0.vocab_size` | `vocab_size` |

**tokenizer**
- `tokenizer.model` 为 SentencePiece（protobuf），`tokenizer_class = Xing4_0Tokenizer`。
- 输出 `tokenizer.ggml.model = "llama"`，以及 `tokens/scores/token_type`、`bos/eos_token_id`、`tokenizer.chat_template`（来自 `chat_template.jinja`）。

**量化**
- 转换器先产出 F16/BF16 GGUF，再量化到引擎支持的类型：**Q6_K / Q4_K / Q8_0**（mmvq）；dense GEMM 另支持 F32/F16/BF16。
- **不要选 IQ4_NL / IQ4_XS / Q5_0**：主引擎的 mmvq 白名单里没有它们（`own_decode.hpp:35-40`、`decode_mv.cu:531`）。
- 官方 GGUF 的 `q6_k`（26.9GB）作为张量名/形状/golden 参考；量化后按类型抽样比对。

**验收**
1. 生成的 GGUF 张量名/形状/dtype 与官方 GGUF 逐项一致（977 个张量）。
2. 元数据逐键一致。
3. 同一小 prompt，Strata 输出与 HF `modeling_xing4_0.py` 在容差内一致。
4. 至少覆盖：dense 层、MoE 层、mHC、MTP、tokenizer。

### 6.4 M1 逐函数改造清单（以 `hy4flash_gguf` 为基座）

#### 6.4.0 目录与命名空间
- 复制 `engine/src/hy4flash_gguf/` → `engine/src/xing4_gguf/`，命名空间 `strata::hy4_flash` → `strata::xing4_0`。
- 复制 `engine/include/strata/hy4flash_gguf/` → `engine/include/strata/xing4_gguf/`。
- 复制 `engine/cmake/hy4_flash_gguf.cmake` → `engine/cmake/xing4_gguf.cmake`，改 target 与宏（`STRATA_HAVE_XING4_0` / `STRATA_XING4_0_RUNS`）。

#### 6.4.0b 独立化：Xing4 不依赖 `hy4flash_gguf`（2026-12-18）

- 原则：以模型命名的模块只能被该模型使用；共享必须发生在中立命名的文件里。Xing4 因此**不 include、不链接任何 `strata/hy4flash_gguf` 头或 `strata_hy4_flash*` 库**。
- `engine/src/xing4_gguf/` 现自带所需的全部实现副本（命名空间 `strata::xing4_0`）：
  - `mla_gpu.cu`（`mla_project` / `mla_absorb` / `mla_attention` / `rope_norm` / `gather_slice` / `mat_f32`）、`mat.cu`、`pgemm/*`、`prefill_moe.cu`（分组 prompt GEMM）；
  - `own/`（RMSNorm、sigmoid router top-k、decode matvec/quantiser、SwiGLU 数学）、`kv_cache.cu`、`sampler.cpp`、`head.cu`（仅 token embedding）。
- `engine/include/strata/xing4_gguf/` 同样自带 `geometry/mat/own/own_decode/kv_cache/sampler/attention/vision/prefill_moe` 头；`geometry.hpp` 不再 `using hy4_flash::Geometry`，结构体整体归 Xing4。
- CMake：Xing4 的构建规则在独立文件 `engine/cmake/xing4_gguf.cmake`（开关 `STRATA_BUILD_XING4_0`，默认跟随 `STRATA_BUILD_HY4_FLASH` 以保持现有打包行为）；`strata_xing4_gguf` 只链接 `strata_kernels` + `CUDA::cudart/cublas`；xing4 测试也只链接该库。
- `engine/{include/strata,src,tests}/hy4flash_gguf/` 已还原到上游 HEAD（唯一保留：`decode_test.cu` 对 nvcc 12.8 的 braced-init-list 推导兼容修复）。
- 代价：约 5k 行实现副本；收益：Hy4 与 Xing4 的数值路径互不影响，任何一方改动不会静默改到另一方。

#### 6.4.1 删除 / 旁路（Xing4 没有的模块）

| 模块 | 文件 / 函数 | 处理 |
|---|---|---|
| Engram | `engram.cpp`、`engram_io.cpp`、`engram_layer.cu` | 不编译/不调用；`Geometry.engram_* = 0` |
| DFly2 drafter | `dfly.cu`、`dfly_loop.cpp`、`dfly_policy.cpp` | 旁路；用 Xing4 自带 MTP 或先 `--draft off` |
| Indexer | `indexer.cu`；`forward.cu:4713-4720`；`LayerSpec.has_indexer` | 删除；`has_indexer=false` |
| Sliding window | `window_kernels.inc`、`window_supply.inc`；`LayerSpec.attention` | 全部 full attention；`sliding_window=0` |
| Vision | `vision_gguf.cu` | 删除 |
| attn_sinks / attn_gate | `forward.cu:4707-4708`，`mla_attention(... sinks ...)` | Xing4 GGUF 无此张量；传 `nullptr` / 去掉参数 |
| LatentMoE | `attention.cu:latent_moe`、`prefill_moe.cu:latent_moe_experts_mmq`、`Geometry.expert_dim` | 改为标准 MoE（见 6.4.5） |

#### 6.4.2 几何：`xing4_gguf/geometry.{hpp,cpp}`（2026-12-17 已完成）

- 新增 `engine/include/strata/xing4_gguf/geometry.hpp` + `engine/src/xing4_gguf/geometry.cpp`；`Geometry`/`LayerSpec` 为 Xing4 自有副本（2026-12-18 起不再复用 hy4 结构体）。
- 共享结构体扩了三处（只加字段/枚举值，hy4 路径默认值不变）：
  - `Attention::Full`（无窗口、无 indexer；hy4 从不设置它）。
  - `int32_t sinkhorn_iters`（读 `hyper_connection.sinkhorn_iterations`）。
  - `double rope_factor/rope_orig_ctx/rope_beta_fast/rope_beta_slow/rope_log_multiplier`（读 `rope.scaling.*`）。
- `read_geometry` 先跑 `check_architecture_xing4_0`，再读 `xing4_0.*`；标量 `attention.head_count` 展开成 41 个 `LayerSpec`：全部 `Attention::Full`、`has_indexer=false`、`engram_table=-1`；`b < leading_dense_block_count` 为 dense（`expert_ordinal=-1`），其余（含 MTP）依次 `expert_ordinal=0..38`。
- **`expert_dim = 0` 是 Xing4 的标准 MoE 标记**：专家直接读写 hidden，没有 latent 投影/clamp/post-FFN norm。复制过来的前向必须按它分支，不能把 0 传给 `latent_moe`。
- `hc_magnitude` 固定 **2.0**（GGUF 没有该键；HF 的 `post = 2*sigmoid`）。
- `max_context > 0` 时夹到请求值，否则取文件 `context_length`。
- `describe()` 输出 5 行（blocks/widths/attention/experts/mHC），已用官方 q6_k 头实测：
  `40 trunk + 1 draft; all full attention; 2 dense FFN of 9216 / 64 x top-4, 39 ordinals / Sinkhorn 20 rounds / context 262144`。
- 测试：`engine/tests/xing4_gguf/geometry_test.cpp`（28 项；`ctest -R xing4_geometry_test` 通过）。

#### 6.4.3 超连接 mHC：`ihc.cu`

现有函数：`hc_scratch_bytes:143`、`hc_flat_rms:149`、`hc_gates:158`、`hc_reduce:172`、`hc_post:181`、`hc_pre:191`。

| 函数 | 处理 |
|---|---|
| `hc_flat_rms:149` | 保留（4 路 stream 展平后 RMSNorm） |
| `hc_gates:158` | 核对 Xing4 的 `pre=sigmoid(...)`、`post=2*sigmoid(...)`；hy4 的 `magnitude` 改为固定 2（或读 `hc_scale`） |
| `hc_reduce:172` | 保留：`collapsed = sum_k pre_k * stream_k` |
| `hc_post:181` | **改**：`new_k = post_k * y + sum_j comb[k,j] * residual_j`，comb 由新内核产生 |
| `hc_pre:191` | 增加 `sinkhorn_iters` 参数；调用新 `hc_comb_sinkhorn` |
| **新增** `hc_comb_sinkhorn` | `comb_logits = comb_w * comb_scale + comb_b` → clamp(`mhc_h_res_clamp_min/max`) → `exp(logit-max)` → 20 次「行归一化 + 列归一化」→ comb |

> **复核补充（公式要按 HF 写死）**
> - `gates` 现在是 `pre = sigmoid + hc_eps`、`post = sigmoid * magnitude + hc_eps`（`ihc.cu:46-51`）；HF 是 `pre = sigmoid`、`post = 2*sigmoid`，**两边都没有 eps**（`modeling_xing4_0.py:473-474`）。`hyper_connection.epsilon` 只用于 Sinkhorn 的分母。
> - Xing4 GGUF **没有** `hyper_connection.magnitude`；`geometry.cpp:79` 缺省给 0，会把 `post` 整体乘成 0。Xing4 分支必须固定 2.0（不要读该键）。
> - `post_streams` 现在是 `residual + y*post`（`ihc.cu:110-128`），缺 comb 混合；新内核 `new[k] = post[k]*y + Σ_j comb[k][j]*residual[j]`，comb 的 `k` 是目标流、`j` 是来源流（HF `torch.matmul(comb, hidden_states)`，`modeling_xing4_0.py:525-527` 与 `:532-534`）。
> - comb logits 已经由 `hc_pre` 算进 `mixes` 的第 `2*hc .. 2*hc+hc*hc-1` 列（`n_out = 2*hc + hc*hc`，`forward.cu:5142`），Sinkhorn 直接消费，不需要再算一遍。
> - Sinkhorn 精确顺序：`clamp(-30,30)` → 减行最大 → `exp` → 20 次（先**行**归一化 `/(rowsum+hc_eps)`，再**列**归一化 `/(colsum+hc_eps)`）；eps 只加在分母。

`forward.cu` 调用点：attention 半 `hc_pre:4809` / `hc_post:5097`；FFN 半 `hc_pre:5142` / `hc_post:5432`。张量 `hc_attn_fn/base/scale`（`forward.cu:4696-4698`）与 `hc_ffn_fn/base/scale`（`forward.cu:5137-5139`）保留。

#### 6.4.4 注意力 MLA：`attention.cu` + `forward.cu`

| 函数 | 处理 |
|---|---|
| `mla_project:349` | 张量映射：`attn_q_a/q_a_norm/q_b/kv_a_mqa/kv_a_norm/k_b/v_b`；官方 GGUF 已把 `kv_b_proj` 拆成 `k_b`/`v_b`，直接用 |
| `mla_absorb:487` | 吸收 `attn_k_b` / `attn_v_b`；确认 `qk_head_dim=192`、`v_head_dim=128` |
| `mla_attention:1779` | 去掉 `sinks`；`mk` 选路保留；确认 full attention（无 sliding/indexer） |
| `rope_norm:188` / `rope_norm_head_tail:220` | 相邻对布局已与 HF interleave 一致（`attention.cu:139-146`），不用改；但**没有任何 scaling**（`theta_scale=powf(base,-2/n_rot)`，`attention.cu:208/234`）。配置解析已落地（2026-12-17）：`xing4_gguf/rope.{hpp,cpp}` 的 `make_rope_scaling()` 把 GGUF 的 `type=yarn、factor=64、orig_ctx=4096、beta_fast=32、beta_slow=1、freq_base=1e4` 解成 `RopeScaling`，并在启动期校验 `rope.scaling.yarn_log_multiplier == 0.1`（HF 的 `yarn_get_mscale` 也硬编码 0.1）；`rope_norm` 真正消费它仍是 M1 待办。 |

**mscale 只能应用一次（关键数值细节，2026-12-17 实机修正）**

- HF 的净效果：cos/sin **不乘** magnitude（`attention_factor = yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim) = 1.0`，已在本机 transformers 5.20.2 上实测返回 `1.0`），attention scale = `qk_head_dim^-0.5 × mscale_all_dim² = ×2.005`。
- llama.cpp 的净效果：`attn_factor = 1.416` 折进 cos/sin，kq_scale 不再乘。
- **两条路并不等价**：前者把 2.005 乘在完整 q·k 上，后者只乘在 rotary 子空间。T4 冒烟首轮按 llama.cpp 走时 logits 与 HF cosine ≈ -0.39；改成 HF 语义后 cosine 0.9886（chunk）/0.9975（cache）。因此 Xing4 选 **HF 语义**（验收 golden 是 HF）。
- 落地：`RopeScaling::mscale_in_rope=false`（`xing4_gguf/rope.cpp`）让 cos/sin 只做角度 ramp、不乘 magnitude；`forward.cu` 把 `mscale(factor)²/sqrt(qk_head_dim)` 写进 `LayerGpuShape.kq_scale`。`rope_scaled_angle(..., apply_magnitude)` 保留默认 true，hy4flash 行为不变。**绝不能两边都乘**（logits 会 ×4）。
- `RopeScaling.orig_ctx` 默认 262144（`rope_scaling.hpp:63`），Xing4 必须设 4096；且它必须在 CUDA graph capture 前 `rope_scaling_set()`（`rope_scaling.hpp:33-38`）。
| `forward.cu:4922` `mla_project` | 保留 |
| `forward.cu:5020/5028/5036/5053` `mla_attention` | 保留，sinks 传 `nullptr` |
| `forward.cu:4713-4720` indexer 加载 | 删除 |
| `forward.cu:4707-4708` `attn_sinks/attn_gate` | 删除 |

#### 6.4.5 MoE：标准 DeepSeek（替换 LatentMoE）

| 位置 | 处理 |
|---|---|
| `Geometry` | `n_experts=64`、`top_k=4`、`expert_ff=1024`、`n_shared_experts=1`、`gating_func=2`、`routed_scale=2.0`、`routed_scale_normalized=true`、`expert_dim=0` |
| `attention.cu:latent_moe:2564` | 改为 `standard_moe`：路由 `ffn_gate_inp` + `exp_probs_b.bias`，sigmoid + noaux_tc，top-4，scaling；专家 `ffn_{gate,up,down}_exps` 逐专家 SwiGLU；共享 `ffn_{gate,up,down}_shexp` |
| `prefill_moe.cu:latent_moe_experts_mmq:471` | 改为标准专家 MMQ（不再走 latent 投影） |
| `prefill_moe.cu:grouped_product_mmq:700` | 保留（按专家分组 GEMM） |
| `forward.cu:5415` `latent_moe(...)` | 改为 `standard_moe(...)`，`expert_dim` 传 0 |
| dense 前 2 层 | `ffn_gate/up/down`（`forward.cu` 现有 dense 路径保留） |

> `latent_moe` 不能靠“把 `expert_dim` 传成 `n_embd`”直接复用：
> - 它要求 `routed_down/routed_up/post_norm` 非空（`attention.cu:2577-2578`），Xing4 三者都没有；
> - 它要求 `expert_dim > 0`、`swiglu_clamp > 0`（`attention.cu:2582-2584`），而 Xing4 专家直接吃 hidden、无 clamp；
> - async 路径只支持 `n_tok==1 && k==16`（`attention.cu:2573`），Xing4 是 top-4；
> - 可复用 `prefill_moe.cu` 的“按专家分组 MMQ + 权重槽位”机制（`latent_moe_experts_mmq:471`），把 latent 投影换成 `n_embd → n_embd` 的恒等，输入/输出都按 `n_embd` 传。

#### 6.4.6 MTP

- `mtp.cu`：Xing4 `blk.40.nextn.*`（`eh_proj/enorm/hnorm/shared_head_*`）。
- `forward.cu` 的 `hidden_out` / MTP 路径：核对张量名；**先关闭 MTP** 做正确性，再启用。
- `forward.hpp` 的 `ForwardOptions.hidden_out` 可复用。

#### 6.4.7 引擎入口与调度

| 位置 | 处理 |
|---|---|
| `engine.cpp:run:563` / `run_impl:574` | 参数解析、`forward_prefill` 调用（`233/408/871/902/981`） |
| `generate.cpp:4156-4171` | M0 已加识别期退出（“recognised … no Xing4 forward path yet”）；M1 改为 `return strata::xing4_0::run(argc, argv);` |
| `model_family.hpp:15/24/71` | 已完成（2026-12-17）：`ModelFamily::Xing4_0`、arch/title、拒绝文案；`model_family_runs` 仍只放行 Qwen4Exp（前向未落地前不能声称能跑） |
| `gguf_reader.hpp:1069` | 已完成（2026-12-17）：`check_architecture_xing4_0`，覆盖 MLA 宽度恒等式、MoE、mHC、YaRN 键 |

#### 6.4.8 KV cache / 采样 / 服务

- `kv_cache.cu`：MLA KV 布局 `kv_lora(512) + rope(64) = 576`/token；Xing4 一致，保留。
- `sampler.cpp` / `head.cu`：`output_head` 强制要求 `output_hc_fn/base/scale` 非空（`head.cu:85-87`、`forward.cu:3885/5515-5517`），Xing4 顶层只有 `output.weight`/`output_norm.weight`/`token_embd.weight`。HF 末层是 `hidden_states.mean(dim=2)`（`modeling_xing4_0.py:633`）→ 新增 mean reduce 分支（`pre_k = 1/hc`），再走 `output_norm` + LM head。
- tokenizer：见 §6.5-D；**SPM 加载路径已落地（2026-12-17）**：`serve` 按 `tokenizer.json.model == "spm"` 读
  `scores.json` 并构造 `SentencePieceTokenizer`（`server.py:10123-10152`），byte-level BPE 分支保持原样。
- `serve.cpp`：保留；M2 再做 `xing4_kind.py`。

#### 6.4.9 构建

- `engine/cmake/xing4_gguf.cmake`：复制并改 target/宏。
- `engine/CMakeLists.txt:837` 旁加 `option(STRATA_BUILD_XING4_0 ...)`，并 `include(cmake/xing4_gguf.cmake)`。
- 首轮：`cmake --preset cuda-compile -DSTRATA_BUILD_XING4_0=ON -DCMAKE_CUDA_ARCHITECTURES=75`。

#### 6.4.10 数值对齐（验收顺序）

1. **单层/短序列**：用 `ForwardOptions.teacher_state` 钩子把 HF 每层输出注入，逐 block 比较。
2. **注意力**：比较 `mla_project` 后的 q/k/v 与 attention 输出。
3. **mHC**：比较 `pre/post/comb` 三个量（comb 必须逐元素对齐 Sinkhorn）。
4. **MoE**：比较路由 top-k 与权重（`exp_probs_b.bias` 不能漏）。
5. **整模型**：单 prompt greedy logits；再测 1K/8K/32K 上下文。
6. **MTP**：最后启用，比较 draft/verify。

---

### 6.5 复核补充：仍未评估到位的细节（2026-12-16）

以下按「会直接卡住 M1」「数值正确性」「M2 服务层」「tokenizer / 转换器 / 资源」分组；每条都带可回看的源码位置。

#### A. 会直接卡住 M1

1. **几何守卫认不出 Xing4**。`check_architecture_hy4_flash` 要求 `hy_v4_flash.expert_latent_length`、`hy_v4_flash.attention.sliding_window`、per-block 数组 `attention.head_count/sliding_window_pattern/indexer.types`，以及全部 `ple.*`（`engine/include/strata/artifact/gguf_reader.hpp:781-836`）。Xing4 只有标量 `xing4_0.attention.head_count=32`，没有 sliding/indexer/ple。→ **已解决（2026-12-17）**：`check_architecture_xing4_0` 单独校验；`xing4_0::read_geometry` 合成 41 个 `LayerSpec`（全 `Attention::Full`），新增 `Attention::Full` 代替“把 window 设成上下文”的临时办法。
2. **没有标准 MoE**。引擎只有 `latent_moe`（`attention.cu:2564`），它不是“把 `expert_dim` 设成 `n_embd` 就能复用”的形态（三条硬约束见 §6.4.5）。必须新增 `standard_moe`：输入/输出都是 `n_embd`，专家 `ffn_{gate,up,down}_exps`，共享 `_shexp`，无 `post_ffw_norm`。
3. **router 固定 top-16**。`kTopK=16` 是编译期常量，`chosen[kTopK]` 在共享内存开 16 个槽，`router_sigmoid_supported` 直接拒绝 `k != 16`（`own/router.cu:14,30,77,87,96`）。Xing4 是 top-4 → 参数化 K（运行时 k + 固定上限 16）。bias/scale 逻辑本身是对的：`prob=sigmoid(logit)`、`rank=prob+bias`、权重取 `prob`、`sum` 归一化、乘 `routed_scaling_factor`（`router.cu:40-42,75-80`）。→ **已改（2026-12-17）**：`router.cu` 的选中数 k 改为 kernel 实参、`chosen[16]` 是上限，`router_sigmoid_supported` 接受 `1..16`；`xing4_gguf/router.{hpp,cpp}` 提供 host 参考，`xing4_router_test` 13 项钉住 top-4 的 ids/非 bias 权重/tie/scale/拒绝 17。**注意：本机 nvcc 10.1 不认工程的 C++17 嵌套 namespace，router.cu 只做了人工核读，未编译**；CUDA 12 容器里仍需跑一次 `strata-gguf`/CUDA 目标。
4. **注意力半的三个必填张量缺失**：`attn_gate.weight`、`post_attention_norm.weight`（`forward.cu:4708-4710`）；`mla_output` 对 `w_gate`、`post_norm` 都是“非空否则抛”（`attention.cu:1841-1842`）。Xing4 无 → 参数改可选：无 gate 就不乘 sigmoid，无 post_norm 就跳过 `rms_norm_weighted_wide`。
5. **FFN 半的 `post_ffw_norm.weight` 缺失**：`forward.cu:5141,5167` 与 `LatentMoeWeights.post_norm`（`attention.cu:2578`）都要求它。Xing4 无 → dense 与 MoE 都不做 post-FFN norm。
6. **输出头缺 `output_hc_*`**：`output_head` 要求 `hc_fn/hc_scale/hc_base` 非空（`head.cu:85-87`），调用点直接 `take("output_hc_*")`（`forward.cu:5515-5517`）。Xing4 顶层只有 `output.weight/output_norm.weight/token_embd.weight`；HF 末层是 4 路 mean（`modeling_xing4_0.py:633`）。→ 新增 mean reduce。
7. **mHC 的 comb 完全没实现**：见 §6.4.3 的复核补充。`gates` 的 eps/magnitude、`post_streams` 的 comb、Sinkhorn 内核三处都要改；且 `hc_magnitude` 在 Xing4 GGUF 里不存在（`geometry.cpp:79` 给 0）会让 post 恒 0。→ **参考实现已落地（2026-12-17）**：`xing4_gguf/hc.{hpp,cpp}` 的 `hc_gates`（pre/post 都**不加 eps**，post=2*sigmoid）、`sinkhorn_comb`（clamp -30/30 → 行 max → exp → 20 轮先按行后按列、eps 只在分母）、`hc_post_streams`（`post[k]*y + Σ_j comb[k][j]*residual[j]`）；`xing4_hc_test` 9 项与 HF 公式对齐。`Geometry` 新增 `hc_clamp_min/max=-30/30`。剩余：CUDA 内核按这三个函数改写（`ihc.cu`）。
8. **SentencePiece tokenizer 加载不了**：见 D-1。

#### B. 数值正确性

9. **YaRN 没接，且 mscale 有“乘两次”的坑**。→ **已解决并实机验证（2026-12-17 第五轮）**：`xing4_gguf/rope.{hpp,cpp}` 产出 `RopeScaling{type=YaRN, ext_factor=1, attn_factor=1, mscale_in_rope=false}`；cos/sin 只含角度 ramp，`forward.cu` 把 `mscale(factor)²` 乘进 `kq_scale`（HF 语义）。`xing4_rope_test` 34 项钉住 corr window 10..23、mscale=1.4158883、magnitude-off == 纯角度、magnitude-on == ×mscale。改前 cosine ≈ -0.39，改后 0.9886/0.9975（chunk/cache）。

   **HF 容器复核发现（2026-12-17）**：HF 的 `inv_freq` 是 **float32**；`pos=4096, pair=5`（angle≈971）时，HF cos 与“double inv_freq”golden 差 **4.6e-5**。Strata 的 table 路径用 double（`rope.cu:50-61`），`rope_norm` 用 `powf` 且是 `__powf(theta_scale, j)` 的重复幂（`attention.cu:196`）。M1 接线时必须**统一 prefill / decode 的 inv_freq 精度**：建议 Xing4 跟 HF/llama.cpp 走 float32，或在长位置验收里明确 1e-4 容差。复核脚本见 `engine/tests/xing4_gguf/verify_hf_reference.py`。
10. **RoPE scaling 是进程常量**，必须在 CUDA graph capture 前设置（`engine/include/strata/kernels/rope_scaling.hpp:33-38`）；`RopeScaling.orig_ctx` 默认 262144，Xing4 要设 4096。→ `make_rope_scaling()` 已显式写 4096；M1 接线时在 `session_init` 之前 `rope_scaling_set()`。
11. **router 归一化分母**：HF 是 `sum + 1e-20`（`modeling_xing4_0.py:159`），engine 是 `fmax(sum, 6.1e-5)`（`router.cu:76`）。正常 4 个 sigmoid 之和远大于 6.1e-5，数值等价，但验收时记录。
12. **mHC 的 flatten/norm 细节待逐层核对**：HF 先对 4 路展平做 unweighted RMSNorm（`modeling_xing4_0.py:469`），再 `hc_fn`；`collapsed = Σ pre_k * 原始 stream`（不是 norm 后的）。engine 的 `hc_pre` 是否严格如此、comb 的 matmul 方向是否 `[k][j]`，要用 1 层 teacher forcing 对照（`ForwardOptions.teacher_state`）。

#### C. M2 服务层

13. **工具调用语法不同**：模板是 `<tool_call>{name}<param_key>k</param_key><param_value>v</param_value>…</tool_call>`（`chat_template.jinja`），serve 的解析器认 `<function=…><parameter=…>`。需要 `xing4_dialect` 双向翻译（参考 `terminal/serve/hy4_dialect.py`），并在 `terminal/serve/toolformat.py` 家族表里加 `xing4`。
14. **模板 kwargs 只有 `enable_thinking`**；assistant 开头是 `<_bot> thinking\n` 或 `<_bot></think>`，reasoning 用 `</think>` 切，工具结果 `<tool_response>…</tool_response>`，首个 `<_observation>`。`terminal/serve/server.py:5970-5975` 的分派要加一支；家族前缀表 `server.py:5029-5034` 也要加。
15. **tokenizer 细节**：`tokenizer.model` 的 NormalizerSpec 是 `identity`、`remove_extra_whitespaces=false`、`add_dummy_prefix` 默认 true、TrainerSpec `byte_fallback=true`；GGUF `add_bos_token=false`。所以首个 token 就是 `<_system>`，不要加 BOS；未知字节走 `<0xXX>` byte fallback。
16. **MTP 可以合法跳过**：HF 自己 `_keys_to_ignore_on_load_unexpected = [r"model\.layers\.40.*"]`（`modeling_xing4_0.py:557`），且 blk.40 没有 hc 张量（24 个张量，是非 mHC 块）。M1 先 `--draft off` 与参考一致。

#### D. tokenizer / 转换器 / 资源

17. **tokenizer 现状**：`strata_tokenizer.from_gguf` 强制 `tokenizer.ggml.merges`（`terminal/tools/strata_tokenizer.py:278-296`），`pre_tokenizer_kind("default")` 返回 `None`，`Tokenizer.__init__:186` 抛 `UnknownPreTokenizer`。→ **已解决（2026-12-17）**：新增 `SentencePieceTokenizer`，实现 SentencePiece **BPE**（`tokenizer.model` 的 `model_type=2`，不是 unigram）：pieces + scores + token types，按 piece score 合并、USER_DEFINED 先冻结、`<0xXX>` byte fallback；`from_gguf` 在 `tokenizer.ggml.model == "llama"` 时分流；`extract()` 输出 `vocab.json/scores.json/token_type.json/tokenizer.json`（无 `merges.txt`），serve 按 `model == "spm"` 加载。控制 token 仍只在 `parse_special` 时匹配；decode 每个普通片段丢一次 dummy `▁`，流式 `Detokenizer` 同样处理。对拍：sentencepiece 参考实现 3000 随机串 + 长串 + byte fallback，encode/decode **0 差异**；HF `apply_chat_template` 4 组（含 tools）token ids **完全一致**。
18. **kv_b 拆分方向**：HF `kv_b_proj.weight` 是 `[out,in]=[6144,512]`（每 head 192 = 128 nope + 128 v）；GGUF 存 `k_b [128,512,32]`、`v_b [512,128,32]`。形状代数上是 `k_b[h]=W[h*192:h*192+128].T`、`v_b[h]=W[h*192+128:(h+1)*192].T`；**2026-12-17 已用官方 GGUF 数值验证**（`xing4_convert --check` 977/977，且 `attn_v_b` 抽样到 HF 的相对误差与官方同量级）。
19. **M4 可复用现成 converter**：`dots3.py` 已处理 `ffn_gate_inp/exp_probs_b`（`engine/third_party/strata-gguf-py/converter/conversion/dots3.py:319`），`deepseek.py` 已处理 MLA `kv_b_proj → k_b/v_b`（`deepseek.py:434-436`），`internlm.py` 已读 SPM `add_dummy_prefix`（`internlm.py:41`）。
20. **构建 gate**：hy4flash 是 opt-in（`engine/CMakeLists.txt:837-839`），`model_family_runs` 只放行 `Qwen4Exp`（`engine/include/strata/artifact/model_family.hpp:71`）。新家族必须同时加 `-DSTRATA_BUILD_XING4_0=ON` 与 `model_family_runs` 分支，否则运行时报 “needs a build made with …”。
21. **T4 预算按 chunk 缩放**：prefill chunk 默认 512（`forward.cu:198-204`），4 路状态缓冲是 `hidden×hc×chunk`，不是按上下文；KV 才按上下文（q8 latent + f16 rope ≈ 672B/token/layer → 256K 约 6.6GiB）。M3 应先压 chunk、开 KV q8，再谈专家槽位。

---

## 7. 分阶段计划

### M0 — 识别与守卫（2026-12-17 已完成）
- ✅ `ModelFamily::Xing4_0` + `model_family_from_arch("xing4_0")` + title/拒绝文案。
- ✅ `check_architecture_xing4_0`：必填 `xing4_0.*`、MLA 宽度恒等式、MoE/mHC/YaRN 范围检查。
- ✅ `xing4_gguf/geometry.{hpp,cpp}`：标量 head_count → 41 个 `LayerSpec`，dense/MoE/MTP 归位，YaRN 与 `expert_dim=0` 标记进结构体。
- ✅ `generate.cpp` 识别期退出（“已识别、前向未实现”）。
- ✅ 测试：`xing4_metadata_test`（58 项）+ `xing4_geometry_test`（28 项）；官方 q6_k 头实测守卫 PASS、`describe()` 输出正确。
- ✅ `terminal/strata_control/model_scan.py` 的 `KNOWN_ARCHS` 收入 `xing4_0`（文件按内容识别为模型，不再归 other）。
- 未做（留给 M1/M2）：`STRATA_BUILD_XING4_0` / `model_family_runs` / `--families` 仍不放行；`strata models import --plan` 仍会以 tokenizer 不完整拒绝（SPM 无 merges）。
- 刻意未改 `terminal/tools/qwen4_intake.py`：它的 `FAMILY_ARCH` 直接选 `geometry_qwen4/qwen35` 与对应布局检查，Xing4 没有那套 layout；在 M2 单独写 xing4 导入检查前把 `xing4_0` 塞进去只会得到假 blocker。
- 验收命令：`cmake --build <build> --target xing4_metadata_test && ctest --test-dir <build> -R xing4_metadata_test`。

### M1 — 前向核心（1–3 周）
- ✅ **第一步（2026-12-17）YaRN 配置层**：`xing4_gguf/rope.{hpp,cpp}` 的 `make_rope_scaling()` 把 `xing4_0.rope.scaling.*` 解成 `RopeScaling`；`xing4_rope_test` 30 项（字段/窗口/mscale/固定 cos·sin/HF 等价/拒绝非法值）全过。尚未接到 `rope_norm`。
- ✅ **第二步（2026-12-17）mHC host 参考**：`xing4_gguf/hc.{hpp,cpp}` 的 gates / Sinkhorn / comb 残差更新；`xing4_hc_test` 9 项（无 eps、2*sigmoid、clamp、20 轮行列序、列和=1、comb 混合方向）。剩余：`ihc.cu` 的 CUDA 版本与 `forward.cu` 接线。
- ✅ **第三步（2026-12-17）router top-k 参数化**：`own/router.cu` 的 k 改为运行时（共享内存上限 16），`router_sigmoid_supported` 接受 `1..16`；`xing4_gguf/router.{hpp,cpp}` + `xing4_router_test` 13 项（top-4 选择/无 bias 权重/tie/scale 0/k 边界）。**router.cu 已编译**：CUDA 12.8 开发容器（sm_75）中通过（§8.2），宿主机 CUDA 10.1 无法解析工程的 C++17 namespace，不能替代。
- ✅ **容器内 HF 复核（2026-12-17）**：strata 容器（Ubuntu 22.04，无编译器）里用隔离包目录 `/data/xing4-verify-pkgs`（torch 2.14.1+cpu、transformers 5.20.2、numpy）直接跑真实 `modeling_xing4_0.py` 的 `RotaryEmbedding` / `HyperConnection` / `TopkRouter`，`verify_hf_reference.py` **22/22 通过**（2026-12-17 晚扩到 **27/27**，加入 standard MoE 与 MLA）；同时把 5 个 host 测试二进制放进容器运行，**139 项 0 失败**。
- ✅ **第四步（2026-12-17）standard MoE host 参考**：`xing4_gguf/moe.{hpp,cpp}` 实现「路由专家 SwiGLU 加权和 + 共享专家读原始残差」，无 latent 投影 / post-FFN norm / swiglu clamp；`xing4_moe_test` 9 项（解析用例 + 真实 `Xing4_0MoE` golden）。
- ✅ **第五步（2026-12-17）MLA host 参考**：`xing4_gguf/mla.{hpp,cpp}` 实现 q/kv LoRA、交错误 rope（`qk_rope` 尾段）、因果 softmax（192 宽 q/k、128 宽 v）与 o_proj；`xing4_mla_test` 7 项（真实 `Xing4_0Attention` golden + 因果性 + 非法形状），并核对真实 attention scale `192^-0.5 * mscale^2 = 0.144679626`。剩余：与 `mla_project`/`mla_attention` 的 CUDA 接线（去掉 indexer/window/sinks）。
- `verify_hf_reference.py` 现为 **27/27**（rope / mHC / router / MoE / MLA / attention scale）。
- 下一步：`rope_norm` 消费 YaRN、`standard_moe` 的 CUDA 版本（`attention.cu` / `prefill_moe.cu`）、mHC 的 CUDA 接线。
- 实现纯 MLA、标准 MoE、Sinkhorn mHC、MTP。
- **逐函数改造清单见 §6.4**。
- 逐层对齐 HF `modeling_xing4_0.py`：小 prompt 的 logits/中间激活。
- 验收：单卡 greedy 生成结果与 HF 参考一致（容差内）。

#### 2026-12-17 第二轮（CUDA 组件 + 模型级 forward）

- ✅ **mHC CUDA**：`xing4_gguf/ihc.cu` 的 Sinkhorn comb（clamp → 行 max → exp → 20 轮先行后列，eps 只在分母）与
  pre/post 流更新落地；`xing4_ihc_cuda_test` 15/15 通过（pre/post/comb/collapsed/post_streams 三组 case）。
  nvcc 的已知怪癖：`kernel<<<...>>>(` 后若换行到第一个参数，CUDA 12 前端会把 `cudaStream_t` 和第一个指针
  对调报错；第一个参数必须留在同一行（已在 `ihc.cu` 固化）。
- ✅ **YaRN 接入 rope**：`hy4_flash_rope_test` 全过（含 Xing4 YaRN 两例，hy4 默认路径无回归）。
- ✅ **standard MoE CUDA**：`xing4_gguf/moe_gpu.cu` 复用 `mmvq_grouped_pair`，修复了 group 索引按
  (token, expert) 读激活时的越界/错行——新增 `q8_xr` 复制行内核，grouped 调用改读复制后的量化行。
  新测试 `xing4_moe_gpu_test`（Q8_0 专家 + F32 router）与复刻 rule-E 激活量化的 host 参考最大差 ~2e-6。
- ✅ **整层 CUDA + KV cache**：`xing4_gguf/layer_gpu.cu` 把本层投影出的 KV **先写进 cache 再读回**——
  新增 `kv_cache_append_rows()` raw API（`kv_cache.cu/hpp`），append 起点取 `positions[0]`，`kv_pos` 仍是
  整段槽位表；`kv_cmpr`/`k_pe` 同时为空表示无 cache。新测试 `xing4_layer_gpu_test` 覆盖 dense/MoE ×
  chunk/cache 四条路径，worst 0.014–0.033（容差 `3.5e-2 * max(1, max|ref|)`），并保留了 MLA 子链
  （project / absorb / attention）对照。
- ✅ **模型级 forward**：新增 `include/strata/xing4_gguf/forward.hpp` + `src/xing4_gguf/forward.cu`。
  权重按 GGUF 原始量化类型上传（不反量化）；非专家权重常驻，routed experts 用一个按最宽 MoE 层定尺寸的
  arena 逐层换入（T4 15GB 下可跑 q6_k；M3 再换成有界专家缓存）。入口完成：embedding 广播成 4 路 mHC →
  40 个 trunk block 逐层 `layer_forward` → 顶层 `mean(hc)` → `output_norm` → LM head。
  `include/strata/xing4_gguf/head_gpu.hpp` + `src/xing4_gguf/head_gpu.cu` 是这条没有 `output_hc_*` 的
  Xing4 head（hy4 的 `output_head()` 要求三个张量非空，不能复用）。
- ✅ **真实 GGUF 冒烟工具**：`engine/tests/xing4_gguf/forward_smoke.cu`（目标 `xing4_forward_smoke`，
  不注册 ctest）。同一组 token 先跑整块、再逐 token 走 KV cache，比较最后一行 logits 与 argmax；它同时验证
  chunk 自投影路径与 cache append/read 路径。
- ✅ **可复用 `Model` + 引擎入口（2026-12-17 第三轮）**：`xing4_gguf/forward.{hpp,cu}` 新增
  `Model::load()` / `Model::forward()`，非专家权重、专家 arena 与 CUDA stream 只加载一次
  （`forward_prefill` 保留为一趟式包装，冒烟改为复用同一个 `Model`）。新增
  `xing4_gguf/run.cpp`：CLI 的 `--tokens/--tokens-file/--max-new` 与 `--serve` 的
  `READY/GEN/T/DONE` 行协议；prompt 按 `--chunk`（默认 512）分块 prefill，之后逐 token 走 KV cache，
  采样复用 `hy4_flash::Sampler`（temperature / top-k / top-p / seed / ignore_eos）。`generate.cpp`
  在 `STRATA_HAVE_XING4_0` 下直接分派到 `xing4_0::run`；`strata` 目标已链接
  `strata_xing4_gguf`（含 `run.cpp`）。
- ✅ **验证**：`ctest -R xing4` **11/11**；`python3 tools/check --only cmake-cpu` **225 passed / 0 failed /
  5 skipped**（3m39s）；`STRATA_CHECK_CUDA_ARCHS=75-real python3 tools/check --only cuda-compile` **passed**
  （11m03s，0 failed）。
- ✅ **HF CPU 参考 logits 已生成（2026-12-17 第四轮）**：`/data/xing4/hf-ref-logits.npz` 保存同一 prompt 的
  `input_ids` 与末位 logits（131072 维）。prompt 走官方 chat template（`用一句话介绍北京。`）：ids
  `[6, 4, 14141, 15852, 3626, 2603, 124395, 5, 9, 124361, 35]`，渲染为
  `<_system><_user>用一句话介绍北京。<_bot>thinking\n`；bf16 CPU forward 首跑 341s、页缓存热后 118s，
  加载无 missing/unexpected 权重，`q_a_proj` 与 safetensors 数值 max|diff|=0。
  - 交叉验证模型本身会说话：同一模型 greedy 16 token 输出 `1.  **分析请求：**\n    *   **主题：**`（中文推理列表格式）。
  - 记录一个导出事实：checkpoint 的 `lm_head.weight` 与 `token_embd` **未 tie**（cos≈0.03）；官方 GGUF 的
    `output.weight` 即由它转换而来，因此对齐必须用 file head，不能用 embedding 当 tied head（tied 头只会复制输入词）。
- ✅ **冒烟工具可落 logits**：`engine/tests/xing4_gguf/forward_smoke.cu` 新增 `XING4_SMOKE_LOGITS=path`，
  把整块 prefill 的末位 logits 以 raw little-endian float32 写出，供与上面的 npz 逐维比较
  （`/tmp/compare_logits.py`：cosine / rel-L2 / argmax / top-10 重合）。
- ⏳ **T4 实机未跑**：当前 T4 被一个已运行 6 天多的 `strata --serve`（pid 822291，Qwen4-35B-A3B，
  14.3/15.0 GiB）占用。必须先由用户确认停掉该服务，才能运行 `xing4_forward_smoke`；不得擅自杀进程。
- **下一步**：T4 冒烟（chunk vs cache + logits dump）→ 与 `hf-ref-logits.npz` 对齐 → MTP（`blk.40.nextn.*`）
  → `generate.cpp` 的 `xing4_0::run` 入口与 serve 适配。

#### 2026-12-17 第五轮（T4 实机冒烟 + 两处根因修复）

- **F16 每层 `hc_attn_fn` / `hc_ffn_fn`**：官方 GGUF 是 F16 `[14336, 24]`，`mat_apply`/`mmvq` 只认 F32/BF16/量化。`xing4_gguf/forward.cu` 加载时把这两张张量扩成 F32（每层 2×688 KiB），首轮 `unsupported weight type 1` 消除。
- **根因 1：专家 arena 指针错位（影响所有 MoE 层）**。`stage_experts()` 先把 gate 拷到 arena，再 `p += gate` 并 `w.expert_gate = p`——结果 gate 指针指到 up 区、up 指针指到 down 区、down 正确。gate/up 投影因此完全错（逐 pair 与 HF cosine ≈ 0），且把 down 当 n_in=3584 解码会读出 arena 末尾之外，**这也解释了 chunk 路径三次运行 argmax 各不相同的不确定性**。修复：每个指针在拷贝前指向自己的块。修复后引擎逐 pair 专家输出与 HF 一致（GGUF 主机解算 vs HF cos 0.9998）。
- **根因 2：YaRN mscale 语义**（见 §6.4.4）：改前 logits vs HF cos ≈ -0.39，改后 0.9886（chunk）/0.9975（cache）。
- **T4 实机结果（官方 `xing4_0-29b-q6_k.gguf`，11-token chat prompt）**：
  - 落盘 logits 对 HF：chunk `cos 0.988643 / top10 9/10`，cache `cos 0.997460 / top10 10/10`，两者 argmax 都是 **25**（HF 也是 25）。
  - 端到端 greedy 16 token：`strata generate --model … --tokens 6,4,… --max-new 16 --temperature 0` 输出
    `1.  **分析请求：**\n    *   **主题：**`，与 HF CPU bf16 greedy **逐字节相同**；`DONE 16 11 4996.0 53395.3`（prompt 11 token / prefill 4.996 s / 生成 53.4 s，T4 专家流式，约 3.3 tok/s）。
  - 冒烟工具自带的 `chunk vs cache` 严格阈值（`worst < 2e-3·max|logit|`）仍未过：no-cache chunk worst 3.24、chunk-直写 KV cache 2.03（max|logit|≈30，cos(chunk,cache)=0.9885）。逐层对比显示误差从 L00 的 0.9996 平滑累积到 L20 的 0.98，没有单点结构性错误；cache 路径同期是 0.998–0.9999。判断为 n_tok>1 批量内核（chunk attention / 批量 hc、MoE）与 n_tok=1 解码内核的数值路径差异，**不是正确性阻断**（端到端输出与 HF 全同）；M3 再决定是否给 prefill 强制高精度路径。
- **调试钩子（保留，供 MTP 等后续对齐）**：`XING4_SMOKE_LOGITS[_CACHED]`、`XING4_SMOKE_CHUNK_CACHE`、`XING4_DEBUG_STATE=<dir>`（逐层 hc streams）、`XING4_DEBUG_LAYER=<dir>`（attn_in/out、ffn_in/out 按层+token 数落盘）、`XING4_DEBUG_MOE=<dir>`（路由 ids/权重、gate/up/parts/shared）。
- 回归：`ctest -R xing4` 11/11；`xing4_rope_test` 34 项。
- 全量转换完成（见 M4）：`/data/xing4/Xing4.0-29B-A4B-Q6_K.gguf` 23.93 GiB / 977 张量，元数据与 tokenizer 与官方逐项一致，`models import --plan` 判 plausible。

### M2 — serve/launch 集成（3–7 天）
- ✅ **SentencePiece tokenizer（2026-12-17 完成，M2 硬阻塞解除）**：
  - `terminal/tools/strata_tokenizer.py` 新增 `SentencePieceTokenizer`（score 合并 / USER_DEFINED 冻结 /
    byte fallback / dummy `▁` decode）；`from_gguf` 按 `model == "llama"` 分流；`extract()` 写 SPM pack；
    `terminal/serve/server_parts/core.py` 的流式 `Detokenizer` 按片段丢 dummy 空格。
  - 验证：`python3 -m unittest tools.test_strata_tokenizer` 21 项通过（3 项按环境跳过）；真实 GGUF
    `--check` round-trip 16/16；sentencepiece oracle 3000 随机串 encode/decode 0 差异；HF chat template
    （4 组，含 tools）token ids 完全一致。`add_bos_token` 按 `tokenizer_config.json` 为 **false**。
- ✅ **最小 serve 接线（2026-12-17）**：`Service.set_family("xing4")` 把 stop ids 设为 tokenizer 的
  `eos`（`<_end>`=2），不再等 Qwen 的 `<|im_end|>`；serve 的 tokenizer 加载分支已能读 SPM pack。
  引擎侧 `--serve` 已支持 `GEN/T/DONE`（无前缀复用、无 MTP、无中途 STOP、无 batch）。
- ✅ **导入 / 家族表 / launch 接线（2026-12-17）**：
  - `strata_control/xing4_family.py`：官方 Q6_K 文件固定大小与 SHA-256（26,876,812,000 B，
    `e7063214…6bba`）、来源开关（`data/xing4-sources.json` / `STRATA_XING4_SOURCE` / `STRATA_XING4_SHOW`）、
    `engine_has_xing4()`（按二进制里的编译标记判断，不启动 CUDA）。
  - `strata_control/models.py::plan_import()`：`xing4_0` 架构白名单；SentencePiece（`tokenizer.ggml.model=llama`，
    无 merges）单独校验；官方文件给出 `xing4-29b-a4b / Q6_K` 候选，非 Q6_K 专家量化由既有
    `missing_or_unexpected_expert_quantization` 拒绝。
  - `strata_control/custom_models.py`、`model_scan.py`、`strata_mcp.py`（family 行、size 行、install_plan）、
    `strata_cli/launch/{catalog,runner,settings}.py`：家族可见性、4K 默认上下文、`Drafting: off`、
    `--parallel` 上限 1、`--context` 引擎参数、`strata launch --plan` 可解析。
  - `setup.py`：`XING4_FAMILIES` + `install_xing4_29b()`（NVIDIA-only 拒绝、官方文件校验、
    `tools/strata_tokenizer.py` 写 SPM pack、写 run config：`--native … --context … --chunk 256`）。
  - 实测：`models import --plan` → `plausible`；`strata launch --plan` → context 4096 / vision off /
    Drafting off；MCP `model_table` 出现该家族；stub 引擎跑通 `install_xing4_29b()`，config 与 tokenizer pack 正确。
  - 新用例：`terminal/tools/test_xing4_family.py`（8）、`terminal/tests/terminal/test_xing4_launch.py`（5）。
- 剩余（M2）：
  - `data/xing4-sources.json` 的发布开关仍是关闭状态：菜单默认不展示，需 `--family` 或
    `STRATA_XING4_SHOW=1`；是否公开提供下载待 T4 冒烟与 HF 对齐通过后再定。
  - run config 的 `--chunk` 还没有 setup 选项（固定 `DEFAULT_CHUNK=256`，可用 `STRATA_XING4_CHUNK` 覆盖）。
  - `NativeHead/NativeDense`、SYCL 构建仍会按 `model_family_runs()` 拒绝（Xing4 只在 CUDA 构建内部分派）。
- 验收：`strata launch` 能选到该模型（`--plan` 已通过）；OpenAI API 在 T4 上走通（2026-12-18，见下节 `2026-12-18 M2 实机部署与 T4 性能`）。

### 2026-12-18 M2 实机部署与 T4 性能（serve 走通）

**部署路径（源码构建，不走 release 下载）**

1. tokenizer pack（SentencePiece，无 merges）：
   `python3 terminal/tools/strata_tokenizer.py --gguf /data/Xing4.0-29B-A4B-GGUF/xing4_0-29b-q6_k.gguf --out /data/xing4/xing4-0-pack --check`
   → `.../tokenizer/{vocab.json,scores.json,token_type.json,tokenizer.json,chat_template.jinja}`（round trip 16/16）。
2. run config（`/data/xing4/run-xing4.json`）：`exe` 指向本地构建、`arch: xing4_0`、`args: ["--native", <gguf>, "--context", "4096", "--chunk", "512"]`、
   `tokenizer` 指向上面的 pack、`parallel: 1`、`drafting: "off"`、`log` 指到引擎日志。
3. 启动：`cd terminal && python3 -m serve.server --engine strata --config /data/xing4/run-xing4.json --port 8096`。
   `/health` 返回 `family: xing4`、`loaded: true`；`/v1/chat/completions` 的流式末块带 `usage`。
4. 注意：`/completion` 是 hy4-flash 专用（xing4 回 404），基准要用 `/v1/chat/completions`。

实测：页面缓存已热时，进程到 `READY` 约 **5 s**（27 GB 权重按需读取），显存 3.42 GiB；解码中 3.59 GiB；引擎宿主 RSS 23.3 GiB。

**serve 首次请求触发的越界（已修）**

现象：首个请求出 3 个 token 后引擎报 `cannot upload blk.N.ffn_gate_exps.weight: an illegal memory access was encountered`，
之后 CUDA 上下文已坏，后续请求一律 `kv_cache_init: no room for 180 MiB of cache`（N 会漂移：blk.3 / blk.23）。

定位：`compute-sanitizer --tool memcheck` 指向 `mla_attend_split_k<__half,64>` 的非法全局写（`mla_gpu.cu:875/787`，越界约 119 KB）。

根因：`layer_gpu.cu::layout_of()` 用**实时长度** `s.n_kv` 调 `mla_attention_scratch_bytes`，而 `mla_attention()` 选 split 数时用的是
**预留 stride** `kv_stride`（`--context`）。serve 的 reserve（4096）远大于 prompt（10 token）时，sizer 得出 `split=1`（不预留 `part/pmd`），
launch 却用 `split=2..64`，把 split 缓冲写到 scratch 之外；破坏区域落在后续 scratch，直到下一次专家上传才以 illegal access 暴露。

修复：`layout_of()` 改为按 `s.kv_stride` 定大小（与 launch 同源）。回归用例在 `xing4_layer_gpu_test`：
① 断言 `kv_stride=256` 的 scratch 必须大于实时长度（旧代码 10224 == 10224 FAIL，修复后 18704 > 10224）；
② cache 路径按 `kv_stride=256` 跑一遍。`memcheck` 复跑 **0 errors**；`--context` 16/128/1024/4096 同一请求全部 `DONE`。

**性能（Tesla T4 15 GiB，驱动 575.57.08，容器内 nvcc 12.8.93，Q6_K）**

| 用例 | prompt token | 新 token | TTFT / prefill | 解码 |
|---|---|---|---|---|
| 短问句 | 10 | 16 | 7.18 s | 0.30 tok/s（3.3 s/token） |
| 短问句 | 10 | 32 | 7.20 s（总 112.96 s） | 0.29 tok/s（3.41 s/token） |
| 中文填充 | 285 | 8 | 9.63 s（29.6 tok/s，含固定开销） | 0.33 tok/s |
| 中文填充 | 985 | 8 | 23.64 s（41.7 tok/s） | 0.33 tok/s |

- 预填的**边际**吞吐约 **50 tok/s**（285→985 token 段），但每个请求有约 7 s 固定开销（39 个 MoE 层各换入一次专家）。
- 解码瓶颈是专家流式：22.5 GB 的 routed experts 每 token 逐层经 PCIe 换入，直接 CLI 的 `DONE` 也是 53.3 s / 16 token（3.33 s/token），
  与 serve 一致；不是 serve 层开销。
- 同一张卡上，生产 Qwen4-35B-A3B（UD-IQ4_XS，常驻显存）在本机日志里是 ~48 tok/s —— 差距来自 15 GiB 放不下 22.5 GB 专家，
  不是 GPU 本身。M3 的方向仍是专家驻留/缓存命中、chunk 收敛与 MTP。

**M3 专家选择搬运与逐层缓存（2026-12-18，已落地）**

原路径在每个 MoE 层、每个 token 都把 64 个专家整块换入；Q6_K 一层约 576 MiB，39 层约 22.5 GB/token。
新路径在 `router_sigmoid` 之后只读回 `n_tok * top_k` 个 expert id，再按 distinct id 搬运 gate/up/down：

- decode（`n_tok * top_k` 不超过槽数）走每层 **32 个专家的 LRU 缓存**；命中只改 slot 映射，不过 PCIe。
- prefill 可能一次选中超过缓存槽数的 distinct 专家，改走共享的 **64-slot 全量 arena（identity 映射）**，
  保证 grouped launch 前所有选中的专家都仍然有效；长 prompt 数值回归发现，单次 forward 超过槽数时 LRU 会覆盖
  本次调用仍在使用的槽，这一路径就是为此拆出的。
- 内核仍按 `arena + slot * stride` 寻址，分组 launch 与算术没有变；`moe_gpu_test` 新增一项“专家放入置换槽后结果不变”的核验。

实测（同一 T4 / Q6_K / `--context 4096 --chunk 512`）：

| 用例 | prompt token | 新 token | TTFT / prefill | 解码 |
|---|---|---|---|---|
| 短问句（冷缓存，bench3） | 10 | 32 | 2.22 s | 8.60 tok/s（116 ms/token） |
| 短问句（热缓存） | 10 | 16 | 1.49 s | 14.23 tok/s |
| 中文填充 | 285 | 8 | 4.81 s（59.3 tok/s） | 10.38 tok/s |
| 中文填充 | 985 | 8 | 16.46 s（59.8 tok/s） | 17.93 tok/s |

- 显存：空闲 **13.91 GiB / 15.36 GiB**（resident weights + 32-slot 逐层缓存 + 576 MiB prefill 全量 arena）。
- 混合基准里 decode 缓存命中 **10,507 / 14,288（73.5%）**；这是逐层 LRU 的实际命中，不是按随机 top-4 估算。
- 数值回归用优化前提交 `c63aef9e9` 单独构建基线，比较同一 prompt 的 greedy token ids：
  6-token prompt / 16 新 token，`prompt_ms 4,693.8 → 1,520.8`、`gen_ms 52,498.0 → 1,826.1`；
  981-token prompt / 8 新 token，`prompt_ms 20,266.4 → 15,862.6`、`gen_ms 24,522.7 → 1,545.1`；两组 token ids 均逐项相同。
- 相对原路径，短问句解码 0.29–0.30 tok/s → 8.6–14.2 tok/s；长 prompt 解码 0.33 tok/s → 10.3–18.5 tok/s。

#### 2026-12-18 长 prompt 修复与 Q4_K / Q6_K 对照

这一轮找到并修掉两个互相独立的根因。只修其中一个时，短 prompt 可能仍然正常，长 prompt 会继续给出全零或乱码。

**根因 A：MLA scratch 把 hyper-connection 流数当成了注意力头数**

`layer_gpu.cu::layout_of()` 里 `absorbed` 和 `kqv` 两块 scratch 按 `s.hc`（4 路超连接流）分配，但下游内核按
`s.n_head`（32 个注意力头）寻址。于是 32 头的写入越过 4 头大小的缓冲，覆盖相邻的 attention latent / Q8 区域。

- 修复：`engine/src/xing4_gguf/layer_gpu.cu:96,103` 改为按 `n_head` 计算 `absorbed` / `kqv`。
- 守卫：`layer_gpu.cu:146-150` 在入口重新计算两块的真实需求，与下一块 scratch 的起点比较；布局不满足就拒绝执行。
- 回归：`engine/tests/xing4_gguf/layer_gpu_test.cu:826-832` 新增 `n_head=8`、`hc=4` 的 `wide` 形状；旧布局会在这里暴露。

**根因 B：T4 上的 128×128 prompt-GEMM tile 启动失败被静默吞掉**

`pgemm/prompt_gemm.cu::pick_cfg()` 在 `rows > 192` 时选 128×128 tile。T4 是 sm_75，动态共享内存上限 64 KiB，
`cudaFuncSetAttribute` 无法为这个 tile opt in，`launch_cfg()` 返回 false。原 `Context::run()` 返回 `void`，调用方
继续读未写入的目标，表现就是 chunk 197 的 `absorbed`、`attn_kqv`、`attn_out` 全零。

- 修复：`Context::run()` 改为返回 `bool`（`pgemm/prompt_gemm.cu:671-703`）；128×128 不能启动时依次回退到
  64×64、64×32（`prompt_gemm.cu:565-571`）。
- 调用方：dense MMQ 失败后回退 dequant + cuBLAS（`mat.cu:475-479`）；grouped MMQ 失败后返回 false，让 MoE
  走 per-token 路径（`prefill_moe.cu:594,743`），不再把“未启动”当作成功。
- 回归：`engine/tests/xing4_gguf/layer_gpu_test.cu:752-804` 用 197-token grouped MMQ 检查启动和数值；
  与反量化权重的参考结果 `worst 0.022367, max |ref| 4.691403`，在阈值内。

**验证结果**

- `ctest -R xing4`：**11/11 passed**（含 `xing4_layer_gpu_test`）。
- 197-token 自然中文文档 prompt：chunk 1 / 197 / 256 的 16 个 greedy token 完全一致：
  `99484,28,124385,24,124385,4643,124393,5034,34,3758,124379,6985,124901,38163,35,1750`。
- 自然中文语义：`nat400`（197 token）与 `nat2400`（1256 token）都返回连贯摘要，没有乱码、重复句或空输出。
- 注意：`/data/xing4/long-ids.txt`、`b981.txt`、156-token `natural-ids.txt` 是合成/重复 token，只能测确定性，
  不能用来判断量化质量；质量对照请用 `nat400-ids.txt` / `nat2400-ids.txt`。

**性能（Tesla T4 15 GiB，同脚本、热态中位数，`bench_compare.py ... 3`）**

| 权重 | 用例 | prompt token | TTFT | prefill | decode |
|---|---|---|---:|---:|---:|
| Q4_K | 短问句 | 11 | 1.11 s | 10.0 tok/s | **16.60 tok/s** |
| Q4_K | 中文填充 | 604 | 9.56 s | **63.2 tok/s** | **17.21 tok/s** |
| Q6_K | 短问句 | 11 | 1.68 s | 6.6 tok/s | 11.17 tok/s |
| Q6_K | 中文填充 | 604 | 15.45 s | 39.1 tok/s | 11.33 tok/s |

- Q4_K 显存 **9,683 MiB / 15,360 MiB**；日志 `/data/xing4/bench-q4k-pgemm.log`。
- Q6_K 首次长 prompt 仍有约 57.19 s 的冷专家换入；上表用的是随后两次热态结果。日志 `/data/xing4/bench-q6k-pgemm.log`。
- 相对 Q6_K，Q4_K 在长 prompt 上 decode **+51.9%**（17.21 / 11.33）、prefill **+61.6%**（63.2 / 39.1），
  且显存更低。最终选择 Q4_K 常驻。

#### 2026-12-18 M3 调优：全局专家池、profile 钉扎、MTP 与 copy stream 重叠

这一轮把 decode 从 17 tok/s 推到 **35.9 tok/s（热态中位）**，但仍未达到 50 tok/s。所有新路径都可开关，
默认行为保持原逐层 LRU。

**推荐配置（`strata-dev`，Tesla T4 15 GiB，Q4_K）**

```bash
STRATA_XING4_CACHE_POLICY=global \
STRATA_XING4_CACHE_PROFILE=1 \
STRATA_XING4_OVERLAP=1 \
./strata --serve --native /data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf \
  --context 4096 --chunk 256 --expert-cache-slots 50 --spec 2 --greedy
```

197-token 自然中文 prompt / 128 new token，7 次热态重复：

| 指标 | 实测 |
|---|---:|
| decode 中位数 | **35.91 tok/s** |
| 稳定后单次范围 | 35.85–36.04 tok/s |
| prompt prefill | 约 3.43 s |
| 专家缓存命中 | **95.2%**（158,462 hit / 7,978 miss） |
| 稳态缺失 | 8.9 miss/token，约 52.5 MiB/token |
| 显存 | 缓存 11,221 MiB，剩余 807 MiB |
| 长生成采样显存 / 宿主 RSS | 14,341 MiB / 17.2 GiB |
| GPU 频率 / 功耗 | 1590 MHz / 62 W |
| MTP 接受率 | 72.1%（75/104），draft 约 4.3 ms/round，verify 约 63 ms/round |

**开关与含义**

- `STRATA_XING4_CACHE_POLICY=global`：38 个 routed layer 共用 1900 个槽（50/layer 平均），
  key=`(layer, expert)`；显存预算不变，热层可借冷层的槽。
- `STRATA_XING4_CACHE_PROFILE=1`：按上一请求的逐层访问频次钉扎热点专家；默认
  `STRATA_XING4_PROFILE_PIN = slots - 4`（本配置 46/layer），至少保留 4 个动态槽/层。
  启动前 2048 次 lookup 不钉扎，避免短 warm-up 学错 profile。
- `STRATA_XING4_OVERLAP=1`：路由 D2H 与专家 H2D 走独立 non-blocking stream + event；
  shared expert 的 matvec 留在主 stream，与 copy engine 并行；grouped 专家 kernel 前等 copy 完成。
  同一 prompt 的 16-token greedy 输出与串行路径逐项相同。
- `--spec 2` / `STRATA_XING4_SPEC=2`：MTP draft（`blk.40.nextn.*`，427 MiB）投机 2 token，
  trunk 一次 verify；greedy 下与无投机路径逐 token 一致。
- `XING4_EXPERT_CACHE_STATS=1`、`XING4_SPEC_STATS=1`、`XING4_ROUTE_TRACE=<path>` 分别输出缓存、
  投机和逐层路由 trace。

**A/B 与上限（同一 T4、同一脚本）**

| 配置 | decode 中位 | 说明 |
|---|---:|---|
| 48 槽逐层 LRU，无 spec（旧路径） | 约 25–27 tok/s | 命中约 88.9% |
| 48 槽全局池，无 profile，spec 0 | 26.86 tok/s | 全局池约 +3% |
| 48 槽全局 + profile，spec 0 | 30.56 tok/s | profile 提升命中 |
| 48 槽全局 + profile，spec 1 | 32.14 tok/s | 接受率约 83% |
| 50 槽全局 + profile，spec 2，串行搬运 | 35.44 tok/s | 7 次中位 |
| 50 槽全局 + profile，spec 2，`OVERLAP=1` | **35.91 tok/s** | 7 次中位，重叠约 +1.3% |
| 52 槽，chunk 128，spec 2 | 37.34 tok/s（单次） | chunk 256 会 OOM，不能作默认 |

**为什么还没到 50 tok/s**

1. **PCIe H2D 是硬上限 6.52 GB/s。** 实测 1/2/4/8 条 copy stream 都是 6.5 GB/s；把 16.5 GiB
   GGUF 映射注册成 pinned 后仍是 6.5 GB/s，因此 pinned 方案已回退。95.2% 命中下每 token 仍有
  约 52.5 MiB 缺失，理论搬运下限约 8.1 ms。
2. **计算已经是大头。** 无 profiler 时 35.9 tok/s ≈ 27.9 ms/token；其中约 8 ms 是专家 H2D，
   其余约 20 ms 是 kernel/间隙。nvprof 拆解（稳态窗口）显示注意力 matvec 约 47%、Sinkhorn 约 11%、
   MLA attention 约 9%、MoE grouped 约 20%。
3. **层内依赖使完整重叠不可行。** 第 L 层 grouped kernel 必须等本层专家落地；可重叠的只有同层
   shared expert（已做）。要到 50 tok/s（20 ms/token），需要把 8 ms 搬运几乎全部隐藏，同时把
   kernel 再降 10% 左右。

**下一步候选（按收益/风险排序）**

- verify 窗口内按 token 流水：3 个 verify token 的专家按 token 分批搬运/计算，用 token t 的
  grouped 计算覆盖 token t+1 的 H2D；预计可隐藏一部分 verify 搬运。
- 非钉扎专家的下一层预取：只填空闲/最旧动态槽，必须可开关，命中率无提升就关闭。
- 注意力 matvec 内核优化（当前整 token 约 2.7 GB 权重读取，理论上限约 8.4 ms；实测计算约 20 ms）。
- 更低比特专家或全专家驻留需要改量化/权重，超出本任务约束，不在本轮做。

**最终运行状态（2026-12-18）**

- 调优基准通过 CLI `--serve` 直接跑，不依赖常驻服务；本轮结束时 `strata-dev` 内没有常驻引擎监听 8096。
- 生产容器 `strata` 仍为 stopped 且保留未删；本服务和验证全部在 `strata-dev` 中。
- 对外 model id 保持 `xing4-29b-a4b-q6_k`（与 `strata launch` 家族命名兼容），实际 `--model-path` 指向
  `/data/xing4/q4k-official-name`，其文件名是兼容用的 `xing4_0-29b-q6_k.gguf` 软链，内容是 Q4_K。

#### 2026-12-19 verify 窗口流水、容量与 spec 复核

在 2026-12-18 的 50 槽全局池 + profile + MTP + copy stream 基础上，继续验证了 verify 窗口的按 token
流水化，并复核了槽位、spec 深度和 pinned 源。结论：**50 tok/s 仍未达到**；本轮唯一新增的有效代码是
默认关闭的 `STRATA_XING4_VERIFY_PIPE`，其余实验均无稳定收益或已回退。

**verify 窗口流水（新增，默认关闭）**

- 开关：`STRATA_XING4_VERIFY_PIPE=1`，依赖 `STRATA_XING4_OVERLAP=1`；仅在 `n_tok=2..4` 的 verify
  窗口启用，debug dump 存在时自动回退整窗路径。
- 做法：routed expert 按 token 切片 stage；token t 的 grouped gate/up、swiglu、down、combine 在 main
  stream 上执行，token t+1 的 H2D 在 copy stream 上并行；每 token 一个事件，保护集累计此前 token 仍在
  读取的槽，避免 uploader 提前复用。shared expert 仍整窗计算。
- 数值：16-token greedy、`spec=2`，`VERIFY_PIPE=0/1` 的 token 序列逐项相同；`ctest -R xing4` 11/11。
- 性能（197-token prompt，128 new tokens，热态）：

  | 配置 | decode 中位 | 备注 |
  |---|---:|---|
  | `VERIFY_PIPE=0`，5 次 | 35.95 | 同一轮对照 |
  | `VERIFY_PIPE=1`，5 次 | 36.40 | 同一轮 +0.45 tok/s |
  | `VERIFY_PIPE=0`，复跑 5 次 | 34.96 | 机器漂移约 1 tok/s |
  | `VERIFY_PIPE=1`，复跑 5 次 | 35.14 | 同一轮 +0.18 tok/s |
  | `VERIFY_PIPE=0`，512 new tokens，3 次 | 34.56 | 长生成 |
  | `VERIFY_PIPE=1`，512 new tokens，3 次 | 34.36 | 长生成反而 -0.20 tok/s |

  结论：短基准的 +0.2–0.45 tok/s 在机器漂移范围内；512-token 长生成没有收益，甚至略低。因此该开关
  保持**默认关闭**，仅作为可回滚的实验路径保留，不作为推荐配置。

**槽位与 spec**

- 52 槽（chunk 128，pin 48）：命中率 95.6%（50 槽约 95.2%），5 次中位 36.42 tok/s，与 50 槽 36.40
  持平；53 槽 OOM（chunk 128）。多占 448 MiB 没有换来吞吐，**继续用 50 槽**。
- spec=3（4-token verify 窗口）：接受率 55.1%，3 次中位 30.34 tok/s，明显低于 spec=2 的 36.4。
  继续用 `--spec 2`。

**pinned 专家源（已回退）**

- 只读 mmap 不能直接 `cudaHostRegister`（`invalid argument`）；先 `mprotect(PROT_READ|PROT_WRITE)`
  后可注册 14,364 MiB / 114 段，加载约 +9 s。
- 128-token、5 次中位 35.78 tok/s，低于未 pinned 的 36.40；pageable 拷贝本身在独立 CUDA 微基准中
  可与计算重叠，pinned 未解决本模型的瓶颈。该实验代码已移除，不保留开关。

**profiler 与瓶颈（2026-12-19 nvprof 稳态窗口）**

- kernel 合计约 **23.1 ms/token**；实际生成约 27.5 ms/token，差值约 4.4 ms/token 是未完全隐藏的搬运/
  间隙。profiler 下的 H2D 时间被逐次调用开销放大，不能直接当作有效搬运时间。
- kernel 占比：routed MoE gate/up 20.7%、routed MoE down 15.0%、Sinkhorn 10.9%、其余为注意力投影、
  MLA、RMSNorm、swiglu/quant/combine 等小 kernel。
- 25 槽热态诊断：13.73 tok/s；相对 50 槽的额外 miss 约 269 MiB/token，多出的 ~45 ms/token 与
  6.5 GB/s H2D 全额暴露吻合，说明 cache miss 仍主要落在关键路径上。

**到 50 tok/s 还差什么**

- 当前 27.5 ms/token；50 tok/s 需要 20 ms/token。即使把 4.4 ms 搬运/间隙全部隐藏，kernel 仍需从
  23.1 ms 降到 20 ms 左右。
- 下一个高收益方向不是继续调专家池，而是**减少小 kernel 数量/融合**：注意力投影与 mHC 产生大量
  3–10 µs 级 launch；Sinkhorn 已在 2026-12-19 做 hc=4 寄存器特化（见下），剩余占比约一半。
- 本轮结束时 `strata` 仍 stopped 且保留；`strata-dev` 内无常驻服务，基准全部通过 CLI `--serve` 直跑。

**Sinkhorn hc=4 寄存器特化（2026-12-19，已落地）**

- 通用 `hc_comb_sinkhorn_kernel` 每线程声明 `float c[256]`，即使 hc=4 只用 16 个，`cuobjdump` 显示
  `STACK:1024`；新 `hc_comb_sinkhorn_small_kernel<4>` 用 `float c[16]`，`STACK:0`、`REG:44`。
- 数学顺序与通用 kernel 完全一致：clamp → 行最大值 → `expf` → 行归一化 → 列归一化，同样的 eps 和
  输出布局；`ctest -R xing4` **11/11**，16-token greedy `SMALL=0/1` token 序列逐项相同。
- 开关 `STRATA_XING4_SINKHORN_SMALL`，默认 ON；`=0` 回退通用 kernel。既有
  `STRATA_XING4_SINKHORN_WARP=1` 仍优先，行为未改。
- kernel p50 **58.8 → 25.6 µs**（-56%）。端到端 ABBA 对照（5 次，两个顺序）：
  `36.24 vs 36.63` 与 `34.91 vs 36.86`；剔除冷启动后约 **35.6 → 36.75 tok/s（+3%）**，
  实现者 10 次合并中位为 `35.32 → 37.14`。方向稳定，幅度受机器漂移影响。

**MLA verify 窗口 k_b/v_b 批量投影（2026-12-19，已落地，默认 ON）**

- 问题：verify 窗口（`n_tok=2..4`）每层每头各发一次 `k_b`（Q8_0）和 `v_b`（Q4_K）投影；32 头 × 39 层
  × 每步，3–10 µs 级小 kernel 数量大。原 `verify_heads()` 只批量处理 Q8_0 的 `k_b`，`v_b` 仍是 per-head。
- 做法：`verify_heads_product()` 扩到 Q4_K，`k_b` 与 `v_b` 都按 (head, token) 批量成一次 launch。
  `STRATA_XING4_VERIFY_HEADS` 默认 ON，`=0` 回退旧 per-head 循环；`STRATA_XING4_VERIFY_HEADS_MULTI`
  默认 ON 保留 multidispatch。
- launch 回退证据（16-token nvprof，`=0` vs 默认）：Q8_0 NC=4 `11584 → 362`，Q4_K NC=4
  `13405 → 2183`；两个差值都是 `11,222 = 9 forwards × 39 层 × 32 头`，与 per-head 到批量一一对应。
- 数值：16-token greedy 默认 vs `=0` token 序列逐项一致
  （`24 25 124385 25 29 124361 24 33 124406 24 24 35 35 631 5265 124510`）；`ctest -R xing4` **11/11**。
- 性能：ABBA 5 次 × 两个顺序，off 中位 `37.64 / 36.38`，on `41.63 / 40.11`；两侧均胜
  `+10.6% / +10.2%`，平均 `40.87 vs 37.01 tok/s（+10.4%）`。实现者干净对照 `36.66 → 40.17（+9.6%）`。
- 结论：这是本轮最大的单点收益；默认 ON 的依据同样是“实测更快才改默认”。

### M3 — T4 调优（视情况）
- **q6_k 26.9GB（experts 22.5GB）** vs 15GB 显存：专家流式（`--expert-vram`）、KV q8、prefill chunk 收敛（默认 512，`forward.cu:198-204`）。
- 验收：T4 上稳定出 token；记录 tok/s 与显存占用。

### M4 — GGUF 转换器（后期，3–7 天）
- [x] 张量/元数据/tokenizer 映射（`terminal/tools/xing4_convert.py`），对官方 GGUF 977/977 审计通过。
- [x] Q6_K / Q4_K 编码器（`terminal/tools/xing4_quant.py`），与 ggml C 参考逐字节一致。
- [x] 全量转换 + 回读 / 引擎冒烟（2026-12-17 15:34 UTC 完成）；F16/BF16 与大文件分片仍走既有 `GGUFWriter` 路径。
  - 2026-12-17 11:37 起在 `strata-dev-init` 后台跑全量 Q6_K：
    `xing4_convert.py --model /data/Xing4.0-29B-A4B --out /data/xing4/Xing4.0-29B-A4B-Q6_K.gguf
     --outtype q6_k --name "Xing4.0 29B A4B 1013" --version 1013 --tokenizer-from <official GGUF>`。
    `--name/--version` 与官方元数据对齐（官方 `general.name=Xing4.0 29B A4B 1013`、`version=1013`）。
    日志 `/data/xing4/convert-full.log`；产物约 24 GiB。实测 spool 增速约 5.7 GiB/h（14.3 GiB / 2.5 h，2026-12-17 22:08 CST），
    预计 4–5 小时完成（约 23:45 CST）。
  - 编码器并行是 opt-in：`XING4_QUANT_WORKERS=N` 时按 block 行分片、fork 子进程只读继承父进程数组，
    单测与 2 层整文件 SHA-256 均证明与串行字节一致；336 MB 专家形状张量实测 8 并发 34.0s→9.2s（3.7x），
    但忙机上会因内存带宽/页表竞争变慢，故默认仍为 1（串行）。
    完成后跑 `/tmp/verify_full.py`（977 计划 vs 产物、越界、元数据/tokenizer、Q6_K 解码）与
    `strata models import --plan <out>`。
    **结果（15:34–15:35 UTC）**：23.93 GiB / 977 张量；`missing 0 / extra 0 / shape mismatch 0`；
    类型分布 Q6_K 450 / F32 406 / F16 80 / Q8_0 41；47 个元数据键与 tokenizer（tokens/scores/type/model/chat_template）全一致；
    `models import --plan` → `plausible`，`No files changed`。日志 `/data/xing4/verify-full.log`。
- 验收：与官方 GGUF 张量/元数据逐项一致；自训练权重可转换后直接 `strata launch`。

---

## 8. 构建与验证环境

### 8.1 宿主机现状

- 64 核 Hygon、503 GiB RAM；`/data3` 7.3 TiB；GPU **Tesla T4（sm_75，15 GiB）**；驱动 575.57.08（对外 CUDA 12.9）。
- 宿主机 `/usr/bin/nvcc` 是 **CUDA 10.1（2019）**：不认工程使用的 C++17 嵌套 namespace（`namespace a::b::c`），**不能**在本机编译 `.cu`；纯 host 的 `xing4_*_test` 走 g++，不受影响。宿主机也没有 ninja。
- 运行时容器 `strata` 是产物镜像：无 `nvcc`/g++/cmake/ninja，`strata` 0.2.29（engine 0.1.78）；它只能做运行与数值复核，不能构建本仓库的新代码。**不要改动它**（用户可能正在用）。

### 8.2 开发容器（`strata-dev`，2026-12-17 落地并验证）

`tools/docker/Dockerfile.dev` 定义工具链镜像，`tools/docker/dev.sh` 负责 build/run/shell/exec/status/stop/rm；容器名 `strata-dev`，与运行容器隔离。

完整的「编译 → 测试 → 固定二进制 → profile 部署 → API 验证 → 故障排查」流程见
[`docs/XING4_BUILD_DEPLOY_ADAPT_2026-12-19.md`](XING4_BUILD_DEPLOY_ADAPT_2026-12-19.md)。

```bash
tools/docker/dev.sh build     # 一次：装编译器 + cmake/ninja + pytest，不含 strata wheel
tools/docker/dev.sh run       # 后台启动，挂 $ROOT -> /work/Strata、$STRATA_DATA -> /data
tools/docker/dev.sh shell     # 进容器，工作目录 /work/Strata
tools/docker/dev.sh exec nvcc --version
tools/docker/dev.sh status | stop | rm
```

- 基镜像：本机已缓存 `swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`；本机 docker.io 直连不可用（`docker manifest inspect nvidia/cuda:12.9.2-devel-ubuntu24.04` 超时）。`dev.sh` 默认按「本机已有 → `nvidia/cuda:12.9.2-devel-ubuntu24.04`」的顺序自动选基镜像，可用 `CUDA_IMAGE=...` 覆盖；镜像默认 tag `strata-dev:local`。
- 容器内实测：`nvcc 12.8.93`、`g++ 11.4`、`cmake 4.4.3`、`ninja 1.13.2`、`Python 3.10.12`、`pytest 9.2.0`；`--gpus all` 下 `nvidia-smi` 可见 T4 `sm_75`。以 uid/gid 1000 运行，`HOME=/tmp`，`CUDAARCHS=75`。
- 2026-12-17 补装 `textual==8.2.8`（带 `rich`）后，`tools/check --only py-tests` 能跑完整 TUI 套件；`tools/docker/Dockerfile.dev` 已把该 pin 加入镜像。`snapshot` 仍需要 Node >= 24.12，镜像未装，会显示 `not run`（不是失败）。
- `py-tests` 最后 1 项 `terminal/tests/split/test_split_engine.py` 的 collection 失败是镜像 Python 3.10 不认 PEP 701（f-string 内嵌同类引号；该文件最后改动 2026-11-22，非本轮改动）。用宿主 `python3.13 -m unittest tests.split.test_split_engine` 实跑 **57/57 OK**，确认属环境版本限制，不是代码回归；开发镜像后续可升到 3.12+。
- 已验证：
  - `python3 tools/check --only cmake-cpu` → **225 passed / 0 failed / 5 skipped（3m39s，2026-12-17 第二轮）**，含 8 个 host `xing4_*_test`。
  - `STRATA_CHECK_CUDA_ARCHS=75-real python3 tools/check --only cuda-compile` → **passed（11m03s；加 `head_gpu.cu`/`forward.cu` 后再跑 11m31s，均 0 failed，2026-12-17）**；`engine/src/hy4flash_gguf/own/router.cu` 与 `xing4_gguf/head_gpu.cu`、`xing4_gguf/forward.cu` 在该构建中编译通过（CUDA 12.8，sm_75）。
  - `ctest -R xing4` → **11/11 passed**（8 host + `xing4_ihc_cuda_test`、`xing4_moe_gpu_test`、`xing4_layer_gpu_test`）。
  - `python3 -m unittest tools.test_strata_tokenizer` → **21 项通过（3 skipped）**，含新增的 4 个 SentencePiece 用例（score 合并 / byte fallback / 控制 token / GGUF+pack 分流）。
- 本次修掉的 nvcc 兼容问题：nvcc 前端不接受 `for (const auto& e : {std::pair<...>{...}, ...})` 这种 braced-init-list 作为 range；`gguf_reader.hpp` 的 Xing4 守卫里两处改成具名数组后通过（同一错误会让 `q36_engine.cu` 整个 TU 失败）。
- 数值复核仍用 `strata` 容器里的隔离包目录 `/data/xing4-verify-pkgs`（torch 2.14.1+cpu / transformers 5.20.2 / numpy；**不碰 `/opt/strata`**）：`verify_hf_reference.py` 22/22；host 构建的 5 个 `xing4_*_test` 在容器内 139 项 0 失败；`strata-gguf /tmp/xing4-q6k-head.bin --check` → `architecture guard: PASS`。

### 8.3 推荐的构建/验证顺序

```bash
# 1) 家族、几何、导入逻辑（不依赖 CUDA）
python3 tools/check --only cmake-cpu

# 2) CUDA 编译（T4 用 75-real；preset 默认 86/89）
STRATA_CHECK_CUDA_ARCHS=75-real python3 tools/check --only cuda-compile

# 3) M1 前向落地后：greedy 与 HF 对齐；参考用 HF modeling_xing4_0.py（CPU，bf16/float32）
```

> `tools/check` 的 scratch 目录结束时删除。需要保留构建产物做交互调试时，直接 `cmake --preset cuda-compile -DCMAKE_CUDA_ARCHITECTURES=75-real`（产物在 `engine/build/cuda-compile`）。

---

## 9. 风险与注意事项

1. **mHC 数值对齐**：Sinkhorn 的 clamp/eps/迭代顺序必须与 HF 完全一致，否则长上下文会漂移。
2. **MoE 路由**：`noaux_tc` + `e_score_correction_bias` + `routed_scaling_factor` 的细节，需与 HF 对齐。
3. **RoPE yarn**：Strata 已有 YaRN 数学（`engine/include/strata/kernels/rope_scaling.hpp`），但 hy4flash 的 `rope_norm` 没接；且 mscale **只能应用一次**（HF: cos/sin×attention_factor + kq×mscale_all_dim²，attention_factor = mscale/mscale_all_dim；llama.cpp: 只折进 cos/sin）。Xing4 两者都为 1.0，净效果是 kq×1.416²。
4. **T4 显存**：q6_k 26.9GB > 15GB（experts 22.5GB），必须专家流式；KV 在 256K 上下文约 6.6GiB（q8_0 latent + f16 rope）。
5. **MTP 可选**：可先关闭 MTP 做正确性验证，再启用。
6. **协议/模板/tokenizer**：Xing4 的 `<tool_call><param_key>` 语法、`</think>` reasoning 切分、SentencePiece unigram（无 merges）都要在 `terminal/serve` 单独适配，详见 §6.5-C/D。
7. **不要用原生 llama.cpp 加载官方 GGUF**：它需要作者的 `xing4_0-port` 分支；Strata 侧则按本文方案实现。

---

## 10. 附录：复现命令

```bash
# 1) 查看容器挂载
docker inspect strata --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'

# 2) 确认 safetensors 模型被 Strata 拒绝
docker exec strata sh -c 'strata models import --plan /data/Xing4.0-29B-A4B'
# -> strata: no GGUF files found ...

# 3) 读取官方 GGUF 头部（Range）
curl -sS -L -r 0-67108863 \
  "https://www.modelscope.cn/api/v1/models/XingChen-AGI/Xing4.0-29B-A4B-GGUF/repo?Revision=master&FilePath=xing4_0-29b-IQ4_NL.gguf" \
  -o /tmp/xing4head.bin

# 4) Strata 关键源码位置
#    engine/include/strata/artifact/model_family.hpp:24,71
#    engine/include/strata/artifact/gguf_reader.hpp:1069
#    engine/src/program/generate.cpp:4156-4171
#    engine/src/hy4flash_gguf/geometry.cpp:77-110
#    engine/src/hy4flash_gguf/forward.cu:4696-4709, 5137-5139
#    engine/src/hy4flash_gguf/ihc.cu
#    engine/cmake/backends/cuda.cmake:17
```

---

## 11. 2026-12-19 token embedding host-pinned 与 prompt staging 借用（已落地）

- **token embedding 映射到 pinned host**：`token_embd.weight` 为 264 MiB，decode 每步只读一行、prompt 每个
  token 读一行，PCIe 延迟不在关键路径；改为 `cudaHostAllocMapped` + `cudaHostGetDevicePointer`，把这块
  显存让给 routed-expert 池。开关 `STRATA_XING4_TOKEN_EMBD_HOST=1`（默认 OFF，映射失败回退普通 upload）。
  50 槽空闲显存 `807 → 1059 MiB`，16-token greedy token 序列逐项一致，`ctest -R xing4` 11/11。
- **prompt full-expert staging 借用全局池**：prompt 需要全专家驻留时，原来另分配约 566–570 MiB 的
  `expert_full_arena`；global 池下改为借用池的前 `n_expert` 个槽，prefill 结束后清理这批槽的元数据
  （`release_global_staging()`），pinned 热 key 在下一次查找时按正常路径重新入池。50 槽空闲显存再
  `1059 → 1437 MiB`，token 逐项一致，11/11。仅 global 池路径生效，析构时防双 free。
- **槽位上限（上述两项之后）**：55 槽 / chunk 64 命中 96.8%，128-token 热态中位 `45.86 tok/s`
  （稳态 `45.78–46.20`），显存余量 313 MiB；53 槽 / chunk 128 命中 95.7%，中位约 `43.7–44.2`；
  56 槽报 `kv_cache_init: no room for 180 MiB`，57 槽 OOM；54 槽仅差约 4 MiB 仍失败。
- **Q4_K 16-byte 向量 load 实验已回退**：`STRATA_XING4_Q4_VEC` 在 55 槽 ABBA 下 off `45.85/43.44`、
  on `45.62/44.79`，无稳定收益，恢复 HEAD 实现。
- 注意：staging 借用会在每次 prefill 后作废前 `n_expert` 个槽的缓存元数据，这是有意的显存换容量取舍。

---

## 12. 2026-12-19 全局频次钉扎与 warp Sinkhorn（已落地）

- **全局频次钉扎**：`STRATA_XING4_CACHE_PROFILE=1` 时，默认按全体 `(routed layer, expert)` 的频次统一排序，
  把池中 `total_slots - reserve` 个槽钉给最热的 key；`STRATA_XING4_PROFILE_ALLOC=layer` 可回退旧的每层配额。
  `STRATA_XING4_PROFILE_RESERVE` 默认 **0**（原 64），即不再给动态 LRU 留固定余量；需要给长尾留槽时再显式调大。
- **重钉扎时机**：每个请求开始时强制按已有频次重钉扎；请求内每 `STRATA_XING4_PROFILE_INTERVAL` 次 lookup
  （默认 4096）刷新一次。少于 2048 次 lookup 的短预热请求不会冻结一组偶然专家。
- **warp Sinkhorn**：`STRATA_XING4_SINKHORN_WARP` 默认改为 ON（warp 核优先），`=0` 回退 small 核；
  数学顺序不变，16-token greedy token 序列逐项一致。
- **ABBA 实测**（55 槽、chunk 64、128-token、`overlap=1`、`token_embd_host=1`）：
  - 全局钉扎 vs 每层钉扎（reserve 64）：`46.80/45.54` vs `46.32/43.49 tok/s`，命中率 97.0% vs 96.7%。
  - reserve 0 vs 64（5 次 ABBA）：`49.28/47.52` vs `46.55/44.71 tok/s`，命中 97.4% vs 97.0%
    （126226 hits / 3430 misses）。
  - warp vs small Sinkhorn（5 次 ABBA）：`47.01/46.28` vs `44.64/44.71 tok/s`。
  - 新默认（global + warp）vs 旧默认（layer + small、reserve 64）：`47.44/45.24` vs `43.02/42.22 tok/s`。
- **默认配置 5 次基准**：冷启动首轮 `33.02`，其后 `49.55 / 50.82 / 50.78 / 50.47 tok/s`，中位 **50.47 tok/s**；
  55 槽共 2090 个全局槽，加载后显存余量 313 MiB。冷启动首轮含 prompt staging，不纳入稳态中位。
- **注意**：`STRATA_XING4_ATTN_SPLIT=4` 可到约 `47.6/47.2 tok/s`，但会改变 16-token greedy 序列
  （位置 13 起出现 `124406`），因此不能作为默认；`ATTN_SPLIT=12` 会因 83 MiB layer scratch OOM。
- 验证：`ctest -R xing4` **11/11**；16-token greedy 序列与基线逐项一致
  （`24 25 124385 25 29 124361 24 33 124406 24 24 35 35 631 5265 124510`）。
- **serve/API 实机（2026-12-19）**：运行配置已改为 `/data/xing4/bin/strata-0.1.82-xing4`，
  `--context 4096 --chunk 64 --expert-cache-slots 55 --spec 2`，env 为
  `STRATA_XING4_TOKEN_EMBD_HOST=1`、`STRATA_XING4_CACHE_POLICY=global`、
  `STRATA_XING4_CACHE_PROFILE=1`、`STRATA_XING4_OVERLAP=1`；`strata serve` 绑定 `0.0.0.0:8096`，
  host-network 转发容器 `strata-portproxy` 将 `10.2.106.146:8096` 转到 `172.17.0.88:8096`。
- OpenAI 兼容接口实测：模型 ID `xing4-29b-a4b-q6_k`，无 API key；16-token prompt 热态读取约
  `1.34 s`（约 12 tok/s），128-token 生成连续 5 次为 `53.4 / 53.3 / 53.1 / 53.3 / 53.3 tok/s`，
  中位 **53.3 tok/s**。首个全新 prompt 会走冷缓存，曾见 `4.8 tok/s`，不计入稳态。

---

## 13. 2026-12-19 上下文规模 / 专家槽位 / 吞吐矩阵

完整测试过程、原始命令与复现脚本见
[`docs/XING4_CONTEXT_BENCH_2026-12-19.md`](XING4_CONTEXT_BENCH_2026-12-19.md)。

统一条件：Q4_K 模型、Tesla T4 15 GiB、`STRATA_XING4_KV=q8_0`、`--chunk 64 --spec 2`、
全局专家池 + 频次钉扎；请求为 197-token prompt、生成 128 token，表中为 3 次中位（首轮冷启动不计入
稳态判断）。`q8_0` 的 KV 行是 `512 + 16` 字节 latent 加 `64 × 2` 字节 rope，即 672 B/token/layer。

| context | q8 KV | expert slots/layer | decode 中位 | 热态样本 |
|---:|---:|---:|---:|---:|
| 4,096 | 105 MiB | 55 | **49.97 tok/s** | 49.97 / 50.20 |
| 8,192 | 210 MiB | 54 | **47.92 tok/s** | 47.92 / 48.90 |
| 16,384 | 420 MiB | 53 | **45.92 tok/s** | 45.92 / 46.29 |
| 32,768 | 840 MiB | 51 | **43.59 tok/s** | 43.59 / 44.32 |
| 65,536 | 1,680 MiB | 48 | **39.29 tok/s** | 39.29 / 39.64 |
| 131,072 | 3,360 MiB | 40 | **29.06 tok/s** | 29.06 / 30.01 |
| 262,144 | 6,720 MiB | 25 | **14.85 tok/s** | 14.85 / 15.36 |

- 4K 下 q8 与现有 f16 KV 的 `50.47 tok/s` 基本一致（差异在机器漂移内）；长 context 必须用 q8 才能装下。
- 槽位是加载时自动向下试出的最大值；128K 只剩 40 槽、256K 只剩 25 槽，吞吐已明显低于交互式使用区间。
- 表中是“上下文容量已分配、prompt 仍较短”的 decode；真正把 64K/128K/256K KV 填满后，MLA 每 token
  需要读取的 KV 更大，吞吐还会继续下降。实时服务已切到 **32K / 51 槽 / q8_0 KV**；4K 仍是短上下文
  吞吐最高的配置。

---

## 14. 结论

- **上游基线（2026-12-16）**：原版 Strata 不能直接跑 `Xing4.0-29B-A4B`。
- **当前分支（2026-12-18）**：已在 T4 上用 `strata launch` 跑通 Q4_K / Q6_K，OpenAI 与 Anthropic 兼容 API
  可用，自然中文长 prompt 与贪心确定性回归通过；最终常驻 Q4_K。
- **可行性**：通过新增 `xing4_0` 家族、以 `hy4flash_gguf` 的 MLA+MoE+GGUF+超连接骨架为参考但保持独立实现、
  直接使用官方 GGUF，可以在 Strata 上实现。
- **工程量**：核心在 M1 前向适配与数值对齐，预计总周期数周；M0 可立即启动并验证识别/导入链路。
- **T4**：Strata 的 sm_75 + fp16 路径可用；显存需卸载策略。
- **GGUF 策略分两段**：前期直接用官方 `Xing4.0-29B-A4B-GGUF` 打通引擎（M0–M3）；M4 补 HF→GGUF 转换器，覆盖自训练/微调/裁剪权重。转换器以官方 GGUF 为 golden 参考做逐张量校验。
