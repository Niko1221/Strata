# Xing4-29B-A4B prefill TTFT 优化（2026-12-20，续）

本报告续接 [XING4_IQ4XS_DECODE_BENCH_2026-12-20.md](XING4_IQ4XS_DECODE_BENCH_2026-12-20.md) 与
[XING4_SM75_TENSOR_CORE_2026-12-20.md](XING4_SM75_TENSOR_CORE_2026-12-20.md)，只讨论**长 prompt 的首 token
时间（TTFT）**：4,351 token 的同一段中文提示，Tesla T4（sm_75，15 GiB），IQ4_XS，40 槽全局专家池，
chunk 4352，32K 上下文。

## 1. 结论

| 配置 | 冷启动首请求 | 稳态 fresh 请求 |
|---|---|---|
| 本轮起点（`s40`，预取开） | 8.5–9.0 s | 6.97–7.43 s |
| + 复用 streams 缓冲（`s44`） | 8.7–9.2 s | 7.16–7.45 s |
| + **关闭下一层专家预取**（`s49`，当前） | 6.7–6.8 s（含首次分配） | **6.58–6.83 s** |

- 每请求的 `chunk setup` 从 **1,039 ms 降到 17–19 ms**（省 ~1.0 s）：两个 hc stream 缓冲各 237 MiB，
  `cudaMalloc` 本身就要 1,011 ms。
- 预取策略在本轮改动后**开始亏本**：每层等预取完成的停顿约 35 ms（40 层共 ~1.4 s），
  而省下的上传时间已不足以覆盖，关掉后整体快 ~0.5 s 且方差更小。
- 相对 Qwen4-35B-A3B 的 5.10 s（3,923 token）：按 token 折算，同提示的等效基线约 5.7 s；
  当前 6.6–6.8 s，仍有约 0.9–1.1 s 差距，未达到持平。差距位置见 §4。

## 2. 改动

1. `STRATA_XING4_REQ_POOL=1`（默认关，profile 显式开）：把 `streams_a/streams_b` 两个缓冲留在
   `Impl` 里按需增长复用，不再每请求 `cudaMalloc` + `cudaFree`。峰值显存不变，空闲常驻 +474 MiB。
2. `STRATA_XING4_MOE_DIRECT_IDS=1`（默认关）：预取窗口 `slot_base == 0` 时，arena 已按专家 id 排好，
   router 写出的 ids 就是 arena 槽位；跳过每层 host ids 回读、staging 回调和 slots 回传。
   单测正确，但本轮实测 TTFT 无可见收益（原路径已被 overlap 掩盖），保留为可选路径。
3. 修复 `standard_moe` 性能计时对未 record 事件调用 `cudaEventElapsedTime` 留下的
   `cudaErrorInvalidResourceHandle`（新增 `shared_rec/stage*_rec/staged_rec/routed_rec/comb_rec` 守卫）。
4. `layer_gpu.cu` 的 fine profile 增加 `ffn fine`：hc+norm 与 experts 分开计量，并给出 experts 的 host 时间。

## 3. 诊断过程（可复现）

- `XING4_CHUNK_TIME=1` 的 `alloc streams (237 MiB): 1011.2 ms` 直接定位了每请求 1 s 的 setup；
  同一行的 `alloc prefetch window: 0.3 ms` 说明第二个预取窗口的 malloc 不是问题。
- 预取 A/B（同二进制、同 nonce、重启清 KV）：
  - 预取开：9.07 / 7.43 / 7.27 / 7.18 / 7.16 s
  - 预取关：6.66 / 6.58 / 6.64 / 6.67 / 6.78 s
- 关预取后 `xing4 chunk 4351 layers`（7,005 ms）与 `layer stage` 之和（attn 1,683 + ffn 5,193 + tail 118）
  基本相等；预取开时墙钟比阶段之和大 ~1.37 s，正是每层等预取的部分。

### 测量坑（已修正，勿再踩）

bench 客户端用 `requests.iter_lines(decode_unicode=True)` 解析 SSE 会得到
`JSONDecodeError: Unterminated string`：响应没有 charset 时 requests 按 ISO-8859-1 解码，
中文 UTF-8 的续字节 `0x85` 变成 `U+0085`，而 `str.splitlines()` 把 `U+0085` 当换行，JSON 被从中间切断。
服务端并没有写坏数据。正确做法：按字节 `b"\n"` 切分后再 `json.loads`（`/tmp/bench4k_nonce.py` 已改）。

## 4. 剩余差距（未解决）

4,351 token、40 层，当前每层约 167 ms：

| 阶段 | 每层 | 说明 |
|---|---|---|
| attention | 41.8 ms | pre 9.4 / project 4.8 / latent-attn 18.5 / out+hc 5.5 |
| ffn | 129.2 ms | hc+norm 9.0，experts 120.2 |
| tail | 2.9 ms | |

`experts`（120.2 ms/层）内，`standard_moe` 自己的事件只覆盖约 82 ms/层（route ~12、routed ~34、
combine ~11，关预取后 routed 变慢是因为专家上传落在调用内）。调用点两侧再放一对事件，测到的仍是
82 ms/层；但 `sfine[6] → sfine[7]` 始终多出 ~38 ms/层，而这两个事件之间的 host 时间实测只有
0.1 ms（期间只有两个空转的 debug 钩子）。这一段在本轮未能解释，作为未决项记录，不再据它做优化决策。

## 5. 验证

- `cmake --build . --target strata` 通过；`ctest -R xing4` **12/12 passed**。
- 服务：`/data/xing4/svc8096.sh start terminal/strata-xing4-29b-a4b-iq4xs-sm75-mlapre-c4352-s49.json`
  （绑定 `0.0.0.0:8096`，`/health` 200，常驻显存 14,405 MiB / 15,360 MiB）。
- 未做：本轮没有跑 MLA_PRE 开/关的 logits 对照，也没有跑 `tools/check` 全量门禁（其他 backend 的
  工具链不在本机）；这两项仍是待办。

## 6. 当前 profile 关键环境变量

```
STRATA_XING4_CACHE_PROFILE=1     # 同时决定 pin 策略，不能关
STRATA_XING4_STAGE_PREFETCH=0    # 本轮结论：长 prompt 下关闭更快
STRATA_XING4_REQ_POOL=1          # streams 缓冲复用
STRATA_XING4_MOE_DIRECT_IDS=1    # 预取 identity 时跳过 host 回传（无 TTFT 收益，保留）
STRATA_XING4_STAGE_PROFILE=2     # 计时 profiler，生产可关
STRATA_XING4_MOE_PROFILE=1       # 计时 profiler，生产可关
```

## 7. 长 prompt 借用专家池（2026-12-21）

前面的 40 槽配置把整张卡的多数显存留给了长 prompt，短问只能跑到 28 token/s 左右。要让短问保持
56 槽的 decode 速度，就不能常驻 64 个专家的 prompt arena 和 1.7 GiB 的 chunk scratch。这一轮把
两者改成**按请求借用**，验证在 Tesla T4（sm_75，15 GiB）、IQ4_XS、32K 上下文下的效果。

### 7.1 做法

- `STRATA_XING4_LONG_PREFILL=1`（默认关）：当本次 prompt 的待处理 token 数大于当前 chunk 时，先释放
  全局专家池，按剩余显存自动选 chunk（默认上限 `STRATA_XING4_LONG_PREFILL_MAX=8192`），为 prompt
  分配独立的 64 专家 arena；prefill 结束后释放临时缓冲并恢复全局专家池，再进入 decode。
- 与 `STRATA_XING4_STAGE_CACHE=1` 同时开启时，`begin_prefill` 直接返回 false，借用不生效；两者互斥。
- `MOE_FUSED` 在借用模式下使用 packed 布局（64 专家约 357 MiB），并允许双窗口预取，让下一层的
  专家上传与当前层计算重叠；两个窗口都从 base 0 开始，兼容 fused identity 路径。
- 恢复池时逐槽回补（从请求的槽数往下试，而不是每次减 4），因此碎片只会损失最少的槽位。
- `DenseGemm` 在空闲显存不足 64 MiB 时不再调用 `cublasCreate`，避免短请求在 57 槽附近把 cuBLAS
  句柄路径置为失败状态，进而拖垮后续长 prompt 的 GEMM 初始化。

注意：服务进程里如果先跑过短请求，`cublasCreate` 在 57 槽下可能因为只剩约 1 MiB 显存而失败；
现在这条路径会直接回退到 matvec，不再污染后续长 prompt。

### 7.2 实测

同一台 T4、IQ4_XS、32K 上下文，服务端口 8096，`--chunk 64 --expert-cache-slots 56 --spec 0`：

| 场景 | 结果 |
|---|---|
| 4.3K prompt（4348 token），首次请求 | TTFT **7.17 s** |
| 4.3K prompt（4349 token），重复请求 | TTFT **7.13–7.27 s** |
| 16.8K prompt（16808 token），多 chunk | TTFT **32.62 s** |
| 优化前（同服务，57 槽，chunk 64） | TTFT **约 186 s** |
| 旧长 prompt 专用配置（40 槽，chunk 4352，s49） | TTFT 6.58–6.83 s，短问 decode 约 28 token/s |
| 长 prompt 后短问（warm） | decode **43.1 token/s**，ITL p50 **21.9–22.7 ms** |
| 长 prompt 同请求 decode（前 64 token，池刚恢复为空） | 25–27 token/s |

长 prompt 借用期间日志会打印：

```
xing4_0 long prefill: lent the 11870 MiB expert pool (56 slots/layer), chunk 64 -> 4344 for 4344 tokens (fused prompt kernels)
xing4_0 long prefill: restored 56 slots/layer (11870 MiB pool, 12021 MiB free before the pool)
```

恢复后立即空闲的显存约 **151 MiB**（12021 MiB 可用 - 11870 MiB 池）；短问把 `REQ_POOL` 的
streams 缓冲常驻后，`nvidia-smi` 显示空闲约 56 MiB。57 槽在恢复时还差约 61 MiB 连续显存，因此
生产 profile 选 56 槽：短问 decode 与 57 槽只差约 0.3–0.5 token/s，但可以稳定恢复，不会因为
恢复失败掉到更低的槽数。

### 7.3 未解决

- 恢复后全局池是空的，长 prompt 本身的 64 个 decode token 会先冷启动，只有 25–27 token/s；
  后续短问 warm 后恢复到约 43 token/s。
- 4.3K prompt 的层计算约 6.0–6.2 s，setup 约 18 ms；距离 Qwen4-35B 的同提示约 5.1 s 仍有约 1 s 差距。
- 16.8K prompt 用了 3 个 8192 chunk，TTFT 约 32.6 s；如继续增大 `LONG_PREFILL_MAX`，需要重新核对
  scratch 与显存余量。

## 8. thinking budget 的 hold（2026-12-21）

### 8.1 问题

服务端在 thinking budget 用完后会结束当前 pass、注入 wrap-up，再把原 prompt 加已生成 token 和 wrap-up
送入下一 pass。此前 xing4 引擎只接受生成开始前的 `STOP`，生成过程中不读 stdin；服务端在 budget 处
`gen.close()` 后，引擎仍会静默生成到本轮 `max_new`，这些 token 被服务端丢弃，然后下一 pass 还可能因
前缀不匹配而重新 prefill。

14,352 token 的实测日志：211 s 时 thinking 到达 6,144，278 s 才继续输出 wrap-up；中间约 67 s 只增加了
26 个 token。按 33 token/s 计算，正好对应首轮 8,192 上限中剩余的约 2,048 个被丢弃 token。

### 8.2 改动

- xing4 `--serve` 的 `READY` 现在通告 `hold`（`READY <context> hold`）。
- `GEN` 支持 `hold=N:ID`：生成到 N 个 reasoning token 时以 `finish=hold` 结束；若先见到 `ID`
  （`</think>`），则正常继续回答。
- 结束位置在把最后一个 token 喂回 KV 之前，和 `length` 相同；下一 pass 的 prompt 是原 prompt 加
  `hold=N` 个 token 和 wrap-up，因此可复用 `prompt + N - 1` 的前缀。
- 有 hold 时关闭 MTP/draft 路径（当前生产 profile 本来就是 `--spec 0`）。
- 部署 profile `terminal/strata-xing4-29b-a4b-iq4xs-fast56-lend.json` 增加
  `"reasoning_loop_recovery": "recover"`。

### 8.3 实测（Tesla T4，sm_75，IQ4_XS，32K context，8096）

| prompt | budget | max_tokens | TTFT / prompt_ms | 总耗时 | engine_generated / output |
|---|---:|---:|---:|---:|---:|
| 45 | 32 | 128 | 2.39 s | 5.07 s | 106 / 128（32 + 74，wrap 22） |
| 6,325 | 512 | 2,048 | 11.50 s | 64.34 s | 2,026 / 2,048（512 + 1,514，wrap 22） |
| 14,275 | 512 | 2,048 | 17.60 s | 78.24 s | 2,026 / 2,048（512 + 1,514，wrap 22） |

`engine_generated` 小于 `output_tokens` 的差值正好是服务端注入的 wrap-up token；首 pass 没有生成
`max_tokens - budget` 的尾部。14,275 token 的例子如果仍按旧行为，首 pass 会先生成 2,048 个 token 再丢弃
其中 1,536 个，并在下一 pass 重新读取更长的前缀；本次没有发生。

`reasoning_loop_recovery: "recover"` 已随 profile 生效；`serve/test_reasoning_loop_recovery.py` 18/18、
`serve/test_thinking_hold.py` 18/18、`ctest -R xing4` 12/12 通过。服务端重复检测只在每 512 token 检查一次，
覆盖率阈值 0.25；本次用来触发重复的 prompt 没有形成足够覆盖，实际请求未触发 recovery，但恢复路径已由
上述单测覆盖。`ctest` 的 4 个 GPU 用例需要先停 8096：服务常驻约 14.7 GiB 时它们会因显存不足而失败。

### 8.4 仍未解决

- 引擎仍不支持通用 mid-request `STOP`；hold 只覆盖 thinking budget 这一条路径。
- hold 期间关闭 MTP，prefill 后同一请求的 decode 仍是冷专家池（约 25–27 token/s），随后 warm 后回到约
  40–43 token/s。
- 14K prompt 的 17.6 s prefill 已是当前 T4 的线性水平；本轮没有改变长 prompt 的 prefill 吞吐。
