# Xing4-29B-A4B IQ4_XS：实现、校验与同条件基准（2026-12-19）

本报告记录给 Strata 的 `xing4_0` 路径新增 **IQ4_XS** 量化支持的实现，以及在 Tesla T4 15 GiB 上
对 Xing4-29B-A4B IQ4_XS、既有 Xing4 Q4_K、Qwen4-35B-A3B UD-IQ4_XS 三者的同脚本对照结果。

## 1. 结论

1. **IQ4_XS 已可生成、可加载、可服务**。从 HF BF16 源权重直接量化，产出 977 个张量、
   450 个 `IQ4_XS`、15.56 GiB 的 GGUF；张量名/形状/tokenizer 全部校验通过。
2. **IQ4_XS 的 prefill 与 Q4_K 打平**：4.2K prompt 两者都是 `23.2 tok/s`；17.2K prompt 都是
   `9.2 tok/s`。这说明新增的 IQ4_XS prompt GEMM 已达到与成熟 Q4_K 路径相同的水平，prefill 的
   瓶颈不在量化格式，而在 Xing4 的 MLA 注意力内核。
3. **短上下文 decode：IQ4_XS 比 Q4_K 慢约 1.8 倍**（34.3 vs 63.4 tok/s）。IQ4_XS 的 decode 内核对
   每个 4-bit 值做 codebook 查表（`__byte_perm` + 比较/选择），比 Q4_K 的直接 nibble 点积多出明显开销。
4. **与 Qwen4-35B-A3B UD-IQ4_XS 相比，Xing4 IQ4_XS 的差距主要在 prefill**：
   - 4.2K：Qwen4 `778.5 tok/s`，Xing4 `23.2 tok/s`，约 **34×**；
   - 17.2K：Qwen4 `791.5 tok/s`，Xing4 `9.2 tok/s`，约 **86×**；
   - 短问热态 decode：Qwen4 `51.0 tok/s`，Xing4 `34.3 tok/s`，约 **1.5×**；
   - 17.2K decode：Qwen4 `49.0 tok/s`，Xing4 `5.6 tok/s`，约 **8.7×**（生成内容不同，见 §6 的边界）。
5. **根因已定位**：Xing4 的 MLA 张量核路径要求 `compute capability >= 8.0`；T4 是 `sm_75`，只能走
   scalar split-KV 内核（`mla_gpu.cu` 的 `mla_mma_usable`）。Qwen4 的常规路径在 sm_75 上可用 FP16 张量核（引擎日志显示
   `warmed the BF16 and FP16 GEMM libraries`），并用 `--prefill 4096` 一次处理更大的 batch，因此 prefill 快两个数量级。
6. **chunk 扫描**：4.2K prompt 下 `chunk 64 -> 256` 把 prefill 从 `23.2` 提到 `30.7 tok/s`（+32%）；
   `chunk 512` 与 256 相同；`chunk 1024` 需要把专家槽从 51 降到 48，只有 `31.8 tok/s`（+37%），
   收益很小且牺牲缓存命中，不建议作为默认。`chunk 1024+` 在 51 槽下会因显存不足失败。
7. **要到 50 tok/s**：短上下文 decode 有希望（Q4_K 已 63 tok/s），需要优化 IQ4_XS decode 查表；
   17.2K 长上下文下 50 tok/s 不能靠量化或 chunk 解决，必须先有 sm_75 可用的 MLA prefill/decode 张量核内核。

> 生产容器 `strata` 仍为 `Exited (137)`，未启动、未删除。测试结束后 8096 已恢复为原来的
> Xing4 Q4_K 常驻服务。

## 2. 测试环境

| 项 | 值 |
|---|---|
| GPU | Tesla T4，15,360 MiB，驱动 575.57.08 |
| 开发容器 | `strata-dev`，CUDA 12.8.1，`nvcc 12.8.93` |
| 模型 | Xing4.0-29B-A4B：40 层、64 experts、top-4、hidden 3584、MLA `kv_lora_rank=512`、`qk_rope_head_dim=64`、原生 262144 上下文 |
| 上下文 / KV | 32,768，`STRATA_XING4_KV=q8_0` |
| 采样 | `--spec 2 --greedy`，prefill `--chunk 64`（除 chunk 扫描外） |
| 专家缓存 | 全局池、频次钉扎，51 槽/层（除特别说明外） |
| 服务 | `0.0.0.0:8096`，host 侧 `10.2.106.146:8096` |

## 3. 实现（M0 / M1 / M2）

### M0：量化器与转换器

- `terminal/tools/xing4_quant.py`
  - 新增 `quantize_iq4_xs()`：输入 `(n, 256)` FP32，输出 `(n, 136)` 字节；
  - 布局：`d` fp16 + `scales_h` u16 + `scales_l[4]` + `qs[128]`；32 值一个子块，6-bit scale；
  - codebook 使用 ggml 的 `kvalues_iq4nl` 16 值表；
  - 与 vendored ggml C 参考逐字节一致（测试向量 SHA-256 `45a17a2e207bbcf30831377a3a90c31c285c12165cc51b19e7680dc3756d6388`）。
- `terminal/tools/xing4_convert.py`
  - `OUTTYPES` 增加 `iq4_xs`；类型映射 `MOSTLY_IQ4_XS`（file type 30）；
  - 量化分支接入 `quantize_tensor` 的 row 分片与 `XING4_QUANT_WORKERS` 并行框架；
  - 帮助文本与 `--outtype` 校验更新。

### M1：decode / dense GEMM

- 新增 `engine/src/xing4_gguf/own/iq4_xs.cuh`：codebook、packed lookup。
- `own_decode.hpp`、`own/decode_mv.cu`：新增 `row_iq4_xs`，136 B/256 值，6-bit scale，dp4a。
- `own/decode_misc.cu`：IQ4_XS 反量化。
- `pgemm/dense_gemm.cu/.hpp`：IQ4_XS dequant -> cuBLAS fallback。
- `forward.cu`、`prefill_moe.cu`：日志与错误文案。

### M2：专用 IQ4_XS prompt GEMM

- `pgemm/prompt_gemm.cu/.hpp`：IQ4_XS 专用 prompt GEMM（块几何、codebook、factors、dispatch）。
- 与 decode 的 mmvq 路径分开，避免把激活图的 q/d/s 分段误当 pgemm 输入。

### 测试

- 新增 `engine/tests/xing4_gguf/iq4_xs_test.cu`，覆盖：
  `mmvq_weight_bytes`、own/dense dequant、mmvq、grouped mmvq、pair mmvq、prompt GEMM。
- `ctest --test-dir /tmp/xing4-cuda-build -R xing4`：**12/12 passed**。
- `python -m unittest test_xing4_quant test_xing4_convert`：**20 tests OK**。
- xing4 / 量化 / inspect 相关 Python 测试 37 项全绿。
- 已知既有失败（与本次改动无关，环境相关）：`test_mtp_fetch` 2 项（父进程退出）、
  `test_strata_bench` 1 项（用户名脱敏）。未计入本次“通过”。

## 4. 产物与校验

### 4.1 GGUF

| 项 | 值 |
|---|---|
| 路径 | `/data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf` |
| 大小 | 16,704,572,896 B（15.56 GiB） |
| SHA-256 | `d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956` |
| 张量 | 977：`F32` 406、`IQ4_XS` 450、`Q8_0` 41、`F16` 80 |
| 元数据 | `general.architecture=xing4_0`、`general.file_type=30`、tokenizer 131072 |
| 校验 | missing 0、extra 0、shape mismatch 0 |

量化命令：

```bash
cd /work/Strata/terminal
XING4_QUANT_WORKERS=32 /venv/bin/python tools/xing4_convert.py \
  --model /data/Xing4.0-29B-A4B \
  --out /data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf \
  --outtype iq4_xs \
  --tokenizer-from /data/xing4/Xing4.0-29B-A4B-Q6_K.gguf
```

### 4.2 固定二进制

| 项 | 值 |
|---|---|
| 路径 | `/data/xing4/bin/strata-0.1.82-xing4-iq4xs` |
| 大小 | 94,981,632 B |
| SHA-256 | `2bbdec34412d214e23cc909c898dc5d00a90d752e3c73d296a039ccb341c3ace` |

原 `/data/xing4/bin/strata-0.1.82-xing4`（Q4_K 基线）未覆盖。

### 4.3 前向 smoke 的说明

`/tmp/xing4-cuda-build/xing4_forward_smoke` 在 IQ4_XS 上输出：

```text
tokens 3; logits 131072
chunk vs cache worst 0.928192 (max |logit| 11.88); argmax 72059 vs 72059
FAILED
```

同一工具在既有 Q4_K 上也 `FAILED`（worst 0.364106，argmax 相同）。这是已知问题：
`docs/XING4_STRATA_PORT_PLAN.md` §668-680 已记录严格阈值 `worst < 2e-3·max|logit|` 从未通过，
原因是 n_tok>1 的批量内核与 n_tok=1 的 decode 内核数值路径不同；逐层误差平滑累积，没有单点结构错误，
端到端输出与 HF 一致。**本次没有把该 smoke 记为通过**，也没有把它当作 IQ4_XS 的新回归。

## 5. 基准方法与结果

### 5.1 方法

- 同一个 HTTP 脚本 `/data/xing4/bench_iq4xs.py`，三个模型使用完全相同的文本：
  - 短问：`用一句话说明什么是MoE。`，生成 32 token，预热 1 次后连续 3 次；
  - 4.2K：中文 filler × 300（9,300 字符），生成 64 token，2 次；
  - 17.2K：中文 filler × 1226（38,006 字符），生成 64 token，1 次。
- TTFT = 首个 content/reasoning delta 的时间；prefill tok/s = `prompt_tokens / TTFT`；
  decode tok/s = `(completion_tokens - 1) / (total - TTFT)`。
- 三个引擎各自在同一个 8096 端口、同一张 T4 上启动；Qwen4 的 profile 只把 `cwd` 改为 `/work/Strata`
  并设置 `STRATA_COMPONENTS_DIR=/data/components`，其余参数（`--prefill 4096`、`--kv int8`、`--spec 2`）
  保持原样。

> 第一次运行曾用 filler × 140 / × 573，实际只有 1,965 / 8,027 token，与 Qwen4 基线的 4.2K/17.2K token
> 规模不一致；该组数据只作校准，未用于本报告结论。

### 5.2 主表（同一脚本、同一文本）

| 引擎 | prompt tokens | TTFT | prefill | decode | 生成 |
|---|---:|---:|---:|---:|---:|
| **Xing4 IQ4_XS** 短问 | 11 | 0.15–0.16 s | — | **34.3 tok/s** | 32 |
| **Xing4 Q4_K** 短问 | 11 | 0.15 s | — | **63.4 tok/s**（热态两次 64.86 / 63.40） | 32 |
| **Qwen4 UD-IQ4_XS** 短问 | 30 | 0.09–0.14 s | — | **51.0 tok/s** | 32 |
| **Xing4 IQ4_XS** 4.2K | 4,205 | **181.0 s** | **23.2 tok/s** | 17.6 tok/s | 16（stop） |
| **Xing4 Q4_K** 4.2K | 4,205 | **181.2 s** | **23.2 tok/s** | 12.9 tok/s | 64 |
| **Qwen4 UD-IQ4_XS** 4.2K | 3,923 | **5.10 s** | **778.5 tok/s** | 43.1–48.6 tok/s | 18 / 64 |
| **Xing4 IQ4_XS** 17.2K | 17,169 | **1,859.6 s** | **9.2 tok/s** | 5.6 tok/s | 16（stop） |
| **Xing4 Q4_K** 17.2K | 17,169 | **1,856.2 s** | **9.2 tok/s** | 3.3 tok/s | 64 |
| **Qwen4 UD-IQ4_XS** 17.2K | 15,961 | **20.17 s** | **791.5 tok/s** | **49.0 tok/s** | 64 |

要点：

- **Xing4 IQ4_XS 与 Q4_K 的 prefill 完全相同**（4.2K 23.2 vs 23.2；17.2K 9.2 vs 9.2）。
- **短问热态 decode 的差距是真实的内核差距**：IQ4_XS 34.3 vs Q4_K 63.4，约 1.85×。
- 4.2K / 17.2K 的 decode 数值受生成内容影响：Xing4 IQ4_XS 生成 16 token 后停止（重复 filler），
  Q4_K 生成了 64 token 的多样化回答，专家缓存命中率不同；这两行的 decode 不应单独拿来排名。
- Qwen4 的第二次 4.2K 命中前缀缓存（TTFT 0.10 s），表中冷 prefill 取第一次 5.10 s / 778.5 tok/s；
  17.2K 引擎日志确认 `0 reused + 15961 read`，是冷跑。

### 5.3 chunk 扫描（Xing4 IQ4_XS，4.2K，max_tokens=1）

| chunk | 专家槽 | TTFT | prefill | 备注 |
|---:|---:|---:|---:|---|
| 64 | 51 | 181.0 s | 23.2 tok/s | 常驻配置 |
| 256 | 51 | 137.0 s | 30.7 tok/s | +32% |
| 512 | 51 | 137.0 s | 30.7 tok/s | 与 256 相同 |
| 1024 | 48 | 132.2 s | 31.8 tok/s | +37%，但少 3 个专家槽 |
| 1024 | 51 | — | — | OOM：`cannot allocate the 56 MiB stream state` |
| 2048 | 51 | — | — | OOM：`cannot allocate the 1664 MiB layer scratch` |
| 4096 | 51 | — | — | OOM：`cannot allocate the 2815 MiB layer scratch` |

结论：`chunk 256` 是当前 51 槽配置下的性价比拐点；再大需要牺牲专家槽，收益只有几个百分点。

## 6. 为什么 Qwen4 快、Xing4 慢

1. **注意力内核的硬件门槛**：Xing4 的 MLA 张量核路径在 `mla_mma_usable()` 里要求
   `compute_major >= 8`（Ampere 及以上）且 KV 为 FP16。T4 是 `sm_75`，因此日志打印
   `xing4_0 attention: the scalar split-KV kernel`，prefill 和长上下文 decode 都走标量内核。
2. **Qwen4 的路径不同**：Qwen4-35B-A3B 使用常规 GQA/GEMM，引擎日志显示它启动了 BF16/FP16 GEMM 库；
   T4 支持 FP16 张量核，其 profile 还用 `--prefill 4096` 一次处理更大的 batch。两者不是同一类内核，
   不能只用“模型大小”解释。
3. **量化不是 prefill 瓶颈**：IQ4_XS 与 Q4_K 的 prefill 完全相同，说明 GEMM 侧已经打平；
   把 Q4_K 换成 IQ4_XS 不会让 prefill 变快或变慢。
4. **IQ4_XS decode 的额外开销**：`iq4_xs::lookup()` 对每 4 个值做 `__byte_perm` + `__vcmpgeu4` +
   选择，32 个值要做 8 次查表；Q4_K 是直接 nibble 点积。短上下文下这就是 34 vs 63 tok/s 的主要来源。
5. **长上下文 decode 的叠加成本**：17.2K 时每个 token 要读 17K × 672 B × 40 层的 KV，scalar MLA
   内核的访存/规约效率低，Qwen4 的 49 tok/s 与 Xing4 的 5.6 tok/s 差距被进一步放大。

## 7. 未实测 / 边界

- **没有**在 sm_80+（A100/H100 等）上验证 IQ4_XS；tensor-core MLA 路径未覆盖。
- **没有**做同一 token 流的受控 decode 对比；两个量化生成的文本不同，长上下文 decode 数值只能作趋势。
- **没有**做并发/多请求吞吐；本报告全部是单请求。
- **没有**测 64K/128K 上下文下的 IQ4_XS；32K 是本次唯一配置。
- **没有**把 `chunk 256` 设为默认；它只是实测选项，默认路径保持 `chunk 64`。
- smoke 的严格阈值仍未通过（既有问题），见 §4.3；本报告不把它算作通过项。
- Qwen4 的 `4.2K` 是 3,923 token（同一文本），Xing4 是 4,205 token；两者文本相同、tokenizer 不同，
  报告同时给出实际 token 数。

## 8. 复现命令

```bash
# 1) 量化（容器内）
cd /work/Strata/terminal
XING4_QUANT_WORKERS=32 /venv/bin/python tools/xing4_convert.py \
  --model /data/Xing4.0-29B-A4B \
  --out /data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf \
  --outtype iq4_xs \
  --tokenizer-from /data/xing4/Xing4.0-29B-A4B-Q6_K.gguf

# 2) 校验
python3 /data/xing4/verify_iq4xs_gguf.py \
  /data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf \
  /data/xing4/Xing4.0-29B-A4B-Q6_K.gguf

# 3) 启动 IQ4_XS
/data/xing4/svc8096.sh start \
  /work/Strata/terminal/strata-xing4-29b-a4b-iq4xs.json \
  /tmp/strata-xing4-iq4xs-8096.log

# 4) 同脚本基准
cd /data/xing4
python3 bench_iq4xs.py http://127.0.0.1:8096 xing4-29b-a4b-iq4xs 2 \
  /data/xing4/iq4xs-bench-4k17k-20261219.json

# 5) 恢复 Q4_K 常驻
/data/xing4/svc8096.sh stop
/data/xing4/svc8096.sh start \
  /work/Strata/terminal/strata-xing4-29b-a4b-q6_k.json \
  /tmp/strata-xing4-q4k-bench.log
```

原始结果：

- `/data/xing4/iq4xs-bench-4k17k-20261219.json` / `.log`
- `/data/xing4/q4k-bench-4k17k-20261219.json` / `.log`
- `/data/xing4/qwen4-bench-4k17k-20261219.json` / `.log`
- `/data/xing4/iq4xs-chunk-sweep-20261219.log`
- `/data/xing4/iq4xs-bench-20261219.json`（校准用，token 数不足，未用于结论）

## 9. 下一步建议

1. **sm_75 MLA prefill 内核**：这是把 4.2K/17.2K prefill 从 23/9 tok/s 拉到 Qwen4 量级的唯一路径；
   chunk 调参最多 +37%。
2. **IQ4_XS decode 微优化**：把 `lookup` 换成共享内存 256 项表或更少的 `prmt` 序列，目标是把短问
   decode 从 34 拉到 50+ tok/s。
3. **受控 decode 基准**：用同一 token 流（或引擎内 teacher-forcing）比较 Q4_K / IQ4_XS，消除
   “生成文本不同 -> 专家缓存命中率不同”的干扰。
4. **sm_80+ 验证**：在 A100/H100 上确认 tensor-core MLA 路径与 IQ4_XS 的兼容性和数值。
