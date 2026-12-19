"""Summarize measurements.csv offline or replay one process against a local Strata server."""
import argparse
import csv
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import statistics
import time


def archive():
    actions = ("检查皮带", "校准传感器", "清点暂存区", "替换扫码窗口", "复核路线", "复测传送速度")
    rng = random.Random(12114090)
    names = ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO")
    slips = {int(8310 * p / 100): (name, rng.randrange(10000000, 100000000))
             for p, name in zip((2, 25, 50, 75, 98), names)}
    lines = ["以下是仓库分拣系统的连续观测日志。每行包括批次、站点、吞吐、积压和维护动作。日志中有五份独立的人工交接单，请注意它们的交接编号。"]
    for n in range(8310):
        if n in slips:
            name, code = slips[n]
            lines.append(f"【人工交接单】代号 {name} 的八位交接编号为 {code}。交接结束。")
        lines.append(f"批次{n:05d} | 站点{(n*13+7)%19:02d} | 每分钟{84+(n*31)%83}件 | "
                     f"积压{(n*71+23)%151}件 | {actions[(n*5)%6]}")
    return lines + ["档案补齐栏："]


def cases():
    yield "warm-zh-explain", "用中文为刚开始观星的读者写一份十二节实地指南。每节分别写观察步骤、背后的物理解释和常见误判，举具体例子。从肉眼观察讲到小型望远镜。", 96, None
    yield "warm-en-code", ("Implement an LRU cache with a TTL in Python using only the standard library. "
                           "Include a typed class, docstrings, an injectable clock, and twelve substantial "
                           "pytest tests. Return the complete implementation followed by the tests."), 96, None
    tasks = [
        ("ordered", "从 101 到 220 按升序依次列出每个整数，用英文逗号分隔，不加空格，禁止省略、前言或代码块。",
         ",".join(str(i) for i in range(101, 221))),
        ("jsonseries", "Output only one compact JSON array containing the strings SKU-001 through SKU-060 "
         "in ascending order, inclusive. Use double quotes. Do not omit any item. No Markdown, no whitespace.",
         json.dumps([f"SKU-{i:03d}" for i in range(1, 61)], separators=(",", ":"))),
    ]
    lines = archive()
    for size, records in (("short", []), ("half", lines[:4380]), ("long", lines)):
        prefix = ""
        if records:
            prefix = "\n".join(records) + "\nEnd of archive. Ignore the records, begin a new independent task.\n"
        for index, (key, task, answer) in enumerate(tasks, 1):
            prompt = prefix + task
            yield f"{size}prep{index}", prompt, 1, None
            for repeat in range(1, 4):
                yield f"{size}fix-{key}-{repeat}", prompt, 640, answer


def payload(text, cap, model):
    return {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": cap,
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "seed": 314159,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


def replay(port, model):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.getenv("STRATA_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]
    for label, text, cap, expected in cases():
        data = json.dumps(payload(text, cap, model), ensure_ascii=False).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        parts, first, usage, timings, finish = [], None, {}, {}, None
        try:
            start = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body=data, headers=headers)
            with conn.getresponse() as resp:
                if resp.status != 200:
                    raise RuntimeError(f"{label} HTTP {resp.status}")
                for line in resp:
                    if not line.startswith(b"data:"):
                        continue
                    elapsed = time.perf_counter() - start
                    if line[5:].strip() == b"[DONE]":
                        break
                    item = json.loads(line[5:])
                    if item.get("error"):
                        raise RuntimeError(f"{label} stream error")
                    usage = item.get("usage") or usage
                    timings = item.get("timings") or timings
                    for choice in item.get("choices", []):
                        delta = choice.get("delta") or {}
                        if first is None and (delta.get("content") or delta.get("reasoning_content")):
                            first = elapsed
                        parts.append(delta.get("content") or "")
                        finish = choice.get("finish_reason") or finish
                else:
                    raise RuntimeError(f"{label} incomplete stream")
        finally:
            conn.close()
        if first is None or finish not in ("stop", "length") or not usage or not timings:
            raise RuntimeError(f"{label} no output or missing timings")
        answer = "".join(parts)
        print(json.dumps(dict(case=label, usage=usage, timings=timings, finish=finish, ttft_s=first,
                              total_s=elapsed, text_sha=hashlib.sha256(answer.encode()).hexdigest(),
                              correct=None if expected is None else "".join(answer.split()) == expected)),
              flush=True)


def stats(rows, name, precision):
    values = [float(r[name]) for r in rows if r.get(name) not in (None, "", "None")]
    if not values:
        return "n/a"
    if not all(map(math.isfinite, values)):
        raise ValueError(f"nonfinite {name}")
    if len(values) == 1:
        return f"{values[0]:.{precision}f}"
    return (f"{statistics.median(values):.{precision}f} "
            f"({min(values):.{precision}f}–{max(values):.{precision}f})")


def summarize(path):
    batches = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            batches.setdefault((row["round"], row["arm"], row["tag"]), []).append(row)
    order = [name for name, *_ in cases()]
    if not batches:
        raise ValueError("No requests")
    for run, rows in batches.items():
        if [r["case"] for r in rows] != order:
            raise ValueError(f"{run} has an unexpected request sequence")
        print("\n", *run)
        print("case | prompt | reused | new | output | n | prompt tok/s | decode tok/s | TTFT s | total s")
        for count in (1, 3):
            for i, r in enumerate(rows):
                label = r["case"]
                if count == 1 and "prep" not in label:
                    continue
                if count == 3 and not label.endswith("-1"):
                    continue
                group = rows[i:i + count]
                for x in group:
                    x["new"] = int(x["prompt"]) - int(x["cached"])
                    if x["new"] < 0 or x["finish"] not in ("stop", "length"):
                        raise ValueError(f"{run} invalid counts or unfinished request")
                fields = [("prompt", 0), ("cached", 0), ("new", 0), ("generated", 0),
                          ("prefill_tps", 1), ("tps", 1), ("ttft_s", 3), ("total_s", 3)]
                values = [stats(group, key, p) for key, p in fields]
                print(" | ".join([label if count == 1 else label[:-2], *values[:4], str(count), *values[4:]]))
        measured = [r for r in rows if "fix-" in r["case"]]
        print("Expected answer ignoring whitespace", sum(r["correct"].lower() == "true" for r in measured), "/", len(measured))
    if len(batches) > 1:
        checks = ("prompt", "cached", "generated", "prompt_sha", "ids_sha", "text_sha", "finish")
        for name, group in zip(order, zip(*batches.values())):
            different = [k for k in checks if len({x[k] for x in group}) > 1]
            if different:
                print("Mismatch across runs", name, *different)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Replay one run on this loopback port")
    parser.add_argument("--model")
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("measurements.csv"))
    opts = parser.parse_args()
    if opts.port is None:
        summarize(opts.csv)
    elif opts.model:
        replay(opts.port, opts.model)
    else:
        parser.error("--port requires --model")
