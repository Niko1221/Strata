# Xing4-29B-A4B 上下文规模与吞吐测试报告（2026-12-19）

本报告记录在 Tesla T4 15 GiB 上，Strata 的 Xing4-29B-A4B Q4_K 引擎在不同上下文容量下的
KV 显存、可用专家槽位和 decode 吞吐。测试目的是回答：从模型原生 256K 到常用的 4K，分别需要
牺牲多少专家缓存，速度会下降多少。

## 1. 结论

| context | q8 KV | 可用专家槽/层 | decode 中位 | 热态后两次 |
|---:|---:|---:|---:|---:|
| 4,096 | 105 MiB | 55 | **49.97 tok/s** | 49.97 / 50.20 |
| 8,192 | 210 MiB | 54 | **47.92 tok/s** | 47.92 / 48.90 |
| 16,384 | 420 MiB | 53 | **45.92 tok/s** | 45.92 / 46.29 |
| 32,768 | 840 MiB | 51 | **43.59 tok/s** | 43.59 / 44.32 |
| 65,536 | 1,680 MiB | 48 | **39.29 tok/s** | 39.29 / 39.64 |
| 131,072 | 3,360 MiB | 40 | **29.06 tok/s** | 29.06 / 30.01 |
| 262,144 | 6,720 MiB | 25 | **14.85 tok/s** | 14.85 / 15.36 |

- 4K 下 q8 KV 与此前 f16 KV 的 `50.47 tok/s` 基本一致，差异在机器漂移内。
- 从 32K 开始，专家槽位和吞吐下降变明显；64K 仍有约 `39 tok/s`。
- 128K 可以运行，但只剩 40 槽，适合长上下文、非高并发场景。
- 256K 可以加载，但只剩 25 槽，`14.85 tok/s`，不建议作为常驻交互配置。
- 表中是“上下文容量已经分配、prompt 仍然较短”的 decode。真正把长上下文填满后，MLA 每个 token
  需要读取更多 KV，吞吐还会继续下降。

## 2. 测试环境

- 宿主机 GPU：Tesla T4，15,360 MiB，驱动 575.57.08。
- 开发容器：`strata-dev`，CUDA 12.8.1，`nvcc 12.8.93`。
- 引擎：`/data/xing4/bin/strata-0.1.82-xing4`，由 `/tmp/xing4-cuda-build/strata` 固定复制而来。
- 模型：`/data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf`（官方文件名为 q6_k，实际量化 Q4_K）。
- 模型配置：40 层、64 experts、top-4、hidden 3584、`kv_lora_rank=512`、`qk_rope_head_dim=64`，
  原生 `max_position_embeddings=262144`。
- KV 格式：`STRATA_XING4_KV=q8_0`。
- 专家缓存：全局池、频次钉扎，`STRATA_XING4_CACHE_PROFILE=1`、`STRATA_XING4_OVERLAP=1`、
  `STRATA_XING4_TOKEN_EMBD_HOST=1`。
- 采样：`--spec 2 --greedy`；prefill `--chunk 64`。

### KV 计算公式

Xing4 使用 MLA latent KV：每个位置每层保存 512 个 latent 值，q8_0 行大小为
`512 + 16 = 528` 字节；rope key 为 `64 × 2 = 128` 字节。合计

```text
672 B/token/layer × 40 layers × context
```

对应本报告的 KV 容量：

```text
4K   = 105 MiB
8K   = 210 MiB
16K  = 420 MiB
32K  = 840 MiB
64K  = 1,680 MiB
128K = 3,360 MiB
256K = 6,720 MiB
```

## 3. 测试方法

1. 先停止 `8096` 上的常驻 `strata serve`，确保 GPU 上没有其他 Xing4 进程。
2. 每个 context 从一个可用的槽位猜测值开始；若加载阶段报 OOM/KV 空间不足，脚本每次将
   `--expert-cache-slots` 减 1，直到引擎进入 `READY`。
3. 引擎就绪后先用 16-token prompt 预热 4 个 token，消除首次 CUDA/缓存初始化影响。
4. 正式测量 3 次：输入 197-token 自然文本，生成 128 token，记录引擎 `DONE` 行的
   `prompt_ms` 和 `gen_ms`。
5. decode 吞吐按 `(produced - 1) / (gen_ms / 1000)` 计算，取 3 次中位；表中另列后两次热态值。
6. 测试完成后恢复原来的 4K / 55 槽 / f16 KV 服务配置。

> 本次只测“容量分配”对 decode 的影响，没有把每个 context 真正填满。长上下文填满后的额外
> attention 读取成本不在下表中。

## 4. 执行命令

测试脚本保存在 `/data/xing4/bench_context_matrix.py`，完整源码见附录 A。矩阵执行命令：

```bash
docker exec strata-dev bash -lc '
cd /data/xing4
set +e
for spec in "4096 55" "8192 54" "16384 54" "32768 53" "65536 49" "131072 42" "262144 27"; do
  set -- $spec
  python3 bench_context_matrix.py \
    --context "$1" --slots "$2" --min-slots 20 --reps 3 --max-new 128
  echo "---- context=$1 done ----"
done
'
```

实际自动下调结果：

| context | 起始尝试 | 最终可用槽位 | 备注 |
|---:|---:|---:|---|
| 4,096 | 55 | 55 | 56 槽加载后仅余约 89 MiB，q8 KV 需要 105 MiB |
| 8,192 | 54 | 54 | 54 槽可加载 |
| 16,384 | 54 | 53 | 54 槽加载失败，降至 53 |
| 32,768 | 53 | 51 | 53/52 均加载失败，降至 51 |
| 65,536 | 49 | 48 | 49 槽加载失败，降至 48 |
| 131,072 | 42 | 40 | 42/41 加载失败，降至 40 |
| 262,144 | 27 | 25 | 27/26 加载失败，降至 25 |

## 5. 结果解读

### 5.1 容量换槽位

在 15 GiB T4 上，非专家权重、MTP、scratch 和运行时开销基本固定。每增加一档 context，KV 会挤压
全局专家池；压力大约从 32K 开始明显：

- 4K→32K：55→51 槽，仍保持 `43.59 tok/s`。
- 32K→64K：51→48 槽，跌到 `39.29 tok/s`。
- 64K→128K：48→40 槽，跌到 `29.06 tok/s`。
- 128K→256K：40→25 槽，跌到 `14.85 tok/s`。

### 5.2 推荐配置

| 场景 | 建议 context | 专家槽 | 预期稳态 |
|---|---:|---:|---:|
| 低延迟对话 / 工具调用 | 4K–16K | 53–55 | 46–50 tok/s |
| 中等长文 | 32K | 51 | 约 44 tok/s |
| 长文摘要 / 代码库阅读 | 64K | 48 | 约 39 tok/s |
| 超长上下文、低速可接受 | 128K | 40 | 约 29 tok/s |
| 极限容量验证 | 256K | 25 | 约 15 tok/s |

生产常驻仍建议 4K / 55 槽；128K 和 256K 应作为独立的长上下文 profile，按请求切换，而不是
让所有请求承担最低槽位。

## 6. 复现与恢复

### 6.1 单独跑一档

```bash
docker exec strata-dev bash -lc '
cd /data/xing4
python3 bench_context_matrix.py \
  --context 65536 --slots 49 --min-slots 20 --reps 3 --max-new 128
'
```

### 6.2 恢复 4K 常驻服务

```bash
docker exec strata-dev bash -lc '
cd /work/Strata
setsid nohup ./terminal/bin/strata serve \
  --profile terminal/strata-xing4-29b-a4b-q6_k.json \
  --host 0.0.0.0 --port 8096 --output jsonl \
  > /tmp/strata-xing4-8096.log 2>&1 < /dev/null &
'
```

健康检查：

```bash
curl -sS http://10.2.106.146:8096/health
```

## 附录 A：`bench_context_matrix.py`

```python
#!/usr/bin/env python3
"""Measure Xing4 decode throughput at one context size, shrinking the expert pool until it fits."""

import argparse
import json
import os
import select
import statistics
import subprocess
import time


EXE = "/data/xing4/bin/strata-0.1.82-xing4"
MODEL = "/data/xing4/q4k-official-name/xing4_0-29b-q6_k.gguf"
IDS = open("/data/xing4/nat400-ids.txt", encoding="utf-8").read().strip()


def read_line(proc, timeout):
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    if not ready:
        return None
    return proc.stdout.readline()


def attempt(context, slots, reps, max_new):
    cmd = [
        EXE, "--serve", "--native", MODEL,
        "--context", str(context), "--chunk", "64",
        "--expert-cache-slots", str(slots),
        "--spec", "2", "--greedy",
    ]
    env = dict(os.environ)
    env.update({
        "XING4_SPEC_STATS": "1",
        "STRATA_XING4_TOKEN_EMBD_HOST": "1",
        "STRATA_XING4_CACHE_POLICY": "global",
        "STRATA_XING4_CACHE_PROFILE": "1",
        "STRATA_XING4_OVERLAP": "1",
        "STRATA_XING4_KV": "q8_0",
    })
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
    line = read_line(proc, 180)
    if line is None or not line.startswith("READY"):
        proc.kill()
        return {"ok": False, "error": proc.stderr.read()[-4000:], "slots": slots}

    def gen(n, ids):
        proc.stdin.write(f"GEN {n} ignore_eos=1 {ids}\n")
        proc.stdin.flush()
        while True:
            out = read_line(proc, 900)
            if out is None:
                raise RuntimeError("engine generation timed out")
            out = out.strip()
            if out.startswith("DONE "):
                f = out.split()
                return int(f[1]), int(f[2]), float(f[3]), float(f[4]), f[5]
            if out.startswith("ERR "):
                raise RuntimeError(out)

    short = ",".join(IDS.split(",")[:16])
    try:
        gen(4, short)
        rows = []
        for _ in range(reps):
            produced, prompt_tokens, prompt_ms, gen_ms, finish = gen(max_new, IDS)
            decode = (produced - 1) / (gen_ms / 1000.0) if produced > 1 and gen_ms > 0 else 0.0
            rows.append((decode, prompt_tokens, prompt_ms, gen_ms, produced, finish))
    except Exception as exc:
        proc.kill()
        return {"ok": False, "error": str(exc) + "\n" + proc.stderr.read()[-4000:], "slots": slots}

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    err = proc.stderr.read()
    cache = next((x.strip() for x in err.splitlines() if "expert cache:" in x), "")
    return {
        "ok": True,
        "slots": slots,
        "median_tok_s": statistics.median(r[0] for r in rows),
        "warm_tok_s": [round(r[0], 2) for r in rows],
        "prompt_tokens": [r[1] for r in rows],
        "prompt_ms": [round(r[2], 1) for r in rows],
        "gen_ms": [round(r[3], 1) for r in rows],
        "cache": cache,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--slots", type=int, required=True)
    ap.add_argument("--min-slots", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=128)
    a = ap.parse_args()

    for slots in range(a.slots, a.min_slots - 1, -1):
        print(f"TRY context={a.context} slots={slots}", flush=True)
        result = attempt(a.context, slots, a.reps, a.max_new)
        if result["ok"]:
            result["context"] = a.context
            print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
            return 0
        print("FAIL context=%d slots=%d: %s" % (a.context, slots, result["error"][-600:]), flush=True)
        lower = result["error"].lower()
        if not any(k in lower for k in ("no room", "out of memory", "cannot allocate", "allocation")):
            break
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```
