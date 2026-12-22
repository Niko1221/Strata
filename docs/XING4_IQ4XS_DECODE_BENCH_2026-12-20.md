# Xing4-29B-A4B IQ4_XS decode 优化与最终基准（2026-12-20）

本报告续接 [XING4_IQ4XS_BENCH_2026-12-19.md](XING4_IQ4XS_BENCH_2026-12-19.md)，记录在 Tesla T4
（sm_75，15 GiB）上把 IQ4_XS 短上下文 decode 从 34.3 tok/s 提升到约 47 tok/s 的实现、淘汰路径与最终产物。

## 1. 结论

1. **短上下文 decode 提升约 38%**：34.3 → **46.1–46.5 tok/s**（32 new tokens，5 次热态中位数）；
   128 max-token 请求实际 EOS 于 33 tokens，**47.5–47.7 tok/s**。
2. **未达到 50 tok/s 目标**。剩余瓶颈是 sm_75 上 IQ4_XS codebook 查表 + 逐 stream DP4A 的指令吞吐，
   继续在寄存器/展开上挤压收益已很小；如实保留最佳候选，不伪造达标。
3. **数值正确性保持**：`lookup_fast` 通过 65,536 输入穷举等价测试；16/32-token greedy 输出与旧基线一致；
   `ctest -R xing4` 12/12、Python 量化/转换单测 20/20 通过。
4. **长上下文 prefill 不回退**：4.2K prompt prefill **21.4 tok/s**（与 12-19 报告 23.2 同量级，
   本次为 HTTP chunked prefill 实测），输出正常。
5. **最终候选**：`spec=1 + ROWS=auto + DECODE=fast`，二进制
   `/data/xing4/bin/strata-0.1.82-xing4-iq4xs-fast-v3`（SHA-256
   `c3baf0d3290a8ddcb195fad59a90c321a6559cd23a5599b30e8438bd6e968db1`）。

## 2. 最终配置与访问

自包含 profile：`/work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.json`
（`/terminal/strata-*.json` 在 `.gitignore` 中，故此处内联复现）：

```json
{
  "exe": "/data/xing4/bin/strata-0.1.82-xing4-iq4xs-fast-v3",
  "args": ["--native", "/data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf",
           "--context", "32768", "--chunk", "64",
           "--expert-cache-slots", "51", "--spec", "1"],
  "cwd": "/work/Strata/terminal",
  "env": {
    "STRATA_XING4_TOKEN_EMBD_HOST": "1",
    "STRATA_XING4_CACHE_POLICY": "global",
    "STRATA_XING4_CACHE_PROFILE": "1",
    "STRATA_XING4_OVERLAP": "1",
    "STRATA_XING4_KV": "q8_0",
    "STRATA_XING4_IQ4XS_DECODE": "fast"
  },
  "tokenizer": "/work/Strata/packs/xing4-29b-a4b-q6_k/tokenizer",
  "model_name": "xing4-29b-a4b-iq4xs",
  "arch": "xing4_0",
  "log": "/work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.log",
  "lib_dirs": [], "port": 8096, "engine_silence_s": 1800,
  "drafting": "off", "gpu": 0, "gpus_asked": true
}
```

启动：

```bash
docker exec strata-dev bash -lc '/data/xing4/svc8096.sh start \
  /work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.json \
  /work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.log'
```

访问：`http://127.0.0.1:8096` / `http://10.2.106.146:8096`（绑定 `0.0.0.0`），
`model=xing4-29b-a4b-iq4xs`，API key 与基线一致（`sk-strata-...`）。

## 3. 优化实现

### 3.1 `lookup_fast`（`engine/src/xing4_gguf/own/iq4_xs.cuh`）

- 输入打包后的 4 个 nibble 索引，用 `__byte_perm` 查 16 值 codebook，避免逐值分支比较；
- 新增 `lookup_lut` 共享表候选（保留，不做默认）；
- 65,536 组输入与旧 `lookup()` 逐字节等价（测试 `lookup_equivalence_kernel`）。

### 3.2 `uint2` header/raw 向量载入

- 每个 IQ4_XS block 的 header（`d` + `scales_h`）与 `qs` 用 `uint2` 一次载入；
- 直跑约 +1%（42.76 tok/s），保留。

### 3.3 逐 stream decode + DP4A（`decode_mv.cu`）

- `row_iq4_xs` 改为先读 activation，再对每个 32 值子块（stream）独立 decode 成 4×uint8，
  立即 DP4A 累加，避免把整行 256 值展开到寄存器；
- fast NC=1 R=4 路径寄存器 **111 → 85**，消除 spill；
- spec=2 下 42.76 → **43.75 tok/s**。

### 3.4 spec 选择

- `spec=1`（无投机）显著优于 `spec=2`：47.67 vs 43.75（128 max-token 口径），全部候选最终固定 `--spec 1`；
- `spec=3` 明显变慢，淘汰。

## 4. 候选/淘汰矩阵（32 new tokens，5 次热态中位数）

| 候选 | decode tok/s | 处置 |
|---|---:|---|
| 基线 IQ4_XS（legacy lookup） | 34.3 | 基线 |
| fast lookup + uint2（v2） | 42.76 | 保留 |
| v3：stream decode + DP4A（spec2） | 43.75 | 保留 |
| v3 + ROWS=2（spec2） | 43.32 | 淘汰 |
| v3 + 53 槽（spec2） | 42.88 | 淘汰 |
| v3 + `DECODE=lut`（spec2） | 略慢 | 淘汰 |
| v3 + `spec=3` | 明显变慢 | 淘汰 |
| v3 + `unroll 2` | 慢约 18% | 淘汰（寄存器 67 但产生 48B stack） |
| v3 + 双 DP4A 累加链 | 无稳定收益 | 淘汰 |
| selector `(idx \| idx>>4) & mask` | 穷举测试失败 | 淘汰 |
| **v3 + spec1 + auto** | **46.48** | **最终候选** |
| v3 + spec1 + ROWS=2 | 45.99 | 淘汰 |
| v3 + spec1 + `ATTN_SPLIT=4` | 46.12 且 token 改变 | 淘汰 |
| v3 + spec1 + auto（128 max-token，EOS@33） | 47.67 | 最终候选口径 |
| v3 + spec1 + ROWS=2（128 max-token） | 47.50 | 淘汰 |
| 最终 profile 冒烟（3 次） | 45.63 | 验证通过 |

`ATTN_SPLIT=2/3` token 相同但无收益；32K、55 槽配 `KV=q4_0` 或 `--kv-resident 20480`
均会卡死（进程已终止，GPU 已清理），不作为候选。

## 5. 验证

```bash
# CUDA 单测
ctest --test-dir /tmp/xing4-cuda-build -R xing4 --output-on-failure   # 12/12 passed

# Python 量化/转换
cd /work/Strata/terminal/tools &&
/venv/bin/python3 -m pytest -q test_xing4_quant.py test_xing4_convert.py  # 20 passed

# 短 bench
python3 /data/xing4/bench_short.py http://127.0.0.1:8096 xing4-29b-a4b-iq4xs 5 OUT.json 32
python3 /data/xing4/bench_short.py http://127.0.0.1:8096 xing4-29b-a4b-iq4xs 5 OUT.json 128
```

4.2K prefill 回归（HTTP，4,333 prompt tokens）：TTFT 202–203 s，prefill **21.4 tok/s**，
decode（4.2K 上下文）约 **16.5 tok/s**，输出「混合专家模型通过门控网络」正常。

## 6. 为什么还是到不了 50 tok/s

- T4 为 sm_75，Xing4 MLA 张量核路径要求 sm_80+，只能走 scalar split-KV；
- IQ4_XS 每个 4-bit 值需要 16 项 codebook 查表，decode 指令数天然高于 Q4_K 的直接 nibble 点积；
- 本轮已把查表/累加结构压到 85 个寄存器、无 spill，剩余空间主要受 T4 的 INT 吞吐与 LSU 限制；
- 进一步提速需要 sm_80+ 硬件或新的 sm_75 专用 MLA/IQ4_XS 内核（例如把查表搬进常量缓存/共享表并做
  2–4 行复用），不在本次“保持数值一致 + 可回滚”的范围内。

## 7. 服务状态与产物

- 基准结束后先恢复过 Q4_K；随后按用户要求，已于同日把 8096 切换为 IQ4_XS 常驻：
  profile `/work/Strata/terminal/strata-xing4-29b-a4b-iq4xs-fast-v3-32k.json`，二进制
  `/data/xing4/bin/strata-0.1.82-xing4-iq4xs-fast-v3`；
  - launcher PID **250399**，engine PID **250418**；
  - `http://127.0.0.1:8096/health` 与 `http://10.2.106.146:8096/health` 均 **200**；
  - 切换后热态实测（32 token，5 次）：median **45.31 tok/s**，TTFT 0.157 s。
- 生产容器 `strata` 保持 `Exited (137)`，未启动、未删除。
- 新增/保留产物（未覆盖旧文件）：
  - `/data/xing4/bin/strata-0.1.82-xing4-iq4xs-fast-v3`
  - `/data/xing4/iq4xs/xing4_0-29b-iq4_xs.gguf`（SHA-256
    `d1f76f1a6f05f4e124b924bb328201c7131717726408b6421a8cc00a05927956`）
  - `/data/xing4/iq4xs-short-fast-v3-spec1-20261220.json`（46.48）
  - `/data/xing4/iq4xs-short-fast-v3-spec1-128-20261220.json`（47.67）
  - `/data/xing4/iq4xs-short-fast-v3-spec1-rows2-20261220.json`（45.99）
  - `/data/xing4/iq4xs-short-fast-v3-spec1-rows2-128-20261220.json`（47.50）
  - `/data/xing4/iq4xs-final-32k-smoke-20261220.json`（45.63）
