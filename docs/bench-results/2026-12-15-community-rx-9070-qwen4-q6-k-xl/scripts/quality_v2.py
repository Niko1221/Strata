#!/usr/bin/env python
"""Stricter quality battery for the Qwen4 endpoint (quality_v2).

    python quality_v2.py run --out off-1.json
    python quality_v2.py run --out on-1.json
    python quality_v2.py compare off-1.json on-1.json
    python quality_v2.py lp  --out off-lp.json
    python quality_v2.py kl  off-lp.json on-lp.json

41 checks in `run`: 8 code items (the generated function is EXECUTED against hidden
tests in a subprocess), 18 exact/constraint items (parsed and measured), 15 retrieval
answers at 4K / 16K / 32K. `lp` captures the first-token distribution (top 20) for 12
prompts; `kl` reports the mean KL and the top-1 agreement between two captures.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL = "qwen4-35b-a3b-ud-q6_k_xl"

# tests: [ (args_list, expected), ... ]  expected compared after a JSON round trip
CODE_ITEMS = [
    ("code-mad", "median_abs_dev",
     "写一个 Python 函数 `median_abs_dev(xs)`，返回中位数绝对偏差（各元素到中位数距离的中位数）。只输出函数定义，不要解释。",
     [([[1, 2, 3, 4, 100]], 1.0), ([[5, 5, 5]], 0.0), ([[1, 2, 3]], 1.0)]),
    ("code-balanced", "is_balanced",
     "写一个 Python 函数 `is_balanced(s)`，判断括号 ()[]{} 是否配对平衡，返回 bool。只输出函数定义。",
     [(["()[]{}"], True), (["(]"], False), (["{[]}"], True), ([""], True)]),
    ("code-rle", "rle",
     "写一个 Python 函数 `rle(s)`，做游程编码：\"aabbb\" -> \"a2b3\"。只输出函数定义。",
     [(["aabbb"], "a2b3"), (["abc"], "a1b1c1"), ([""], "")]),
    ("code-chunk", "chunk",
     "写一个 Python 函数 `chunk(xs, n)`，把列表按长度 n 切块，最后一块可以不满。只输出函数定义。",
     [([[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]), ([[], 3], [])]),
    ("code-roman", "roman",
     "写一个 Python 函数 `roman(n)`，把 1..3999 的整数转成罗马数字字符串。只输出函数定义。",
     [([1994], "MCMXCIV"), ([4], "IV"), ([2024], "MMXXIV")]),
    ("code-duration", "parse_duration",
     "写一个 Python 函数 `parse_duration(s)`，把 \"1h30m\" 转成分钟数（int）。只处理 h 和 m。只输出函数定义。",
     [(["1h30m"], 90), (["2h"], 120), (["90m"], 90)]),
    ("code-topfreq", "top_k_freq",
     "写一个 Python 函数 `top_k_freq(text, k)`，返回出现次数最多的 k 个词，按次数降序，返回 [(词, 次数)]。只输出函数定义。",
     [(["a a b c c c", 2], [["c", 3], ["a", 2]]), (["x y z", 3], [["x", 1], ["y", 1], ["z", 1]])]),
    ("code-safediv", "safe_div",
     "写一个 Python 函数 `safe_div(a, b)`，b 为 0 时返回 None，否则返回 a/b。只输出函数定义。",
     [([6, 3], 2.0), ([1, 0], None)]),
]

# (name, prompt, required_fragments, forbidden_fragments, extra_rule)
EXACT_ITEMS = [
    ("math-mul", "计算 1234 × 5678，只回答数字。", ["7006652"], [], None),
    ("math-mod", "计算 7 的 5 次方除以 13 的余数，只回答数字。", ["11"], [], None),
    ("math-pct", "一件商品先涨价 20%，再降价 20%，最终价格是原价的百分之多少？只回答数字。", ["96"], [], None),
    ("math-work", "3 个人 5 天做 15 个零件。按同样效率，6 个人 10 天做多少个？只回答数字。", ["60"], [], None),
    ("math-days", "2026 年 2 月有多少天？只回答数字。", ["28"], [], None),
    ("math-date", "从 2026-03-15 到 2026-04-02 相隔多少天？只回答数字。", ["18"], [], None),
    ("math-speed", "火车走 120 公里用 1.5 小时，平均速度是多少 km/h？只回答数字。", ["80"], [], None),
    ("math-bin", "二进制 101101 的十进制值是多少？只回答数字。", ["45"], [], None),
    ("extract-json",
     "从这段话提取三个字段并只输出 JSON（键为 amount、date、company）："
     "\"星辰科技于 2025 年 11 月 3 日与甲方签约，合同金额为 487 万元。\"",
     ["amount", "487", "2025", "11", "3", "星辰科技"], [], "json"),
    ("fmt-csv", "把下面三行 CSV 转成 JSON 数组，只输出 JSON：\nname,age\nLi,20\nWang,31",
     ["Li", "Wang", "20", "31"], [], "json"),
    ("extract-email",
     "从文本中提取邮箱和手机号，只输出 JSON（键 email、phone）："
     "\"联系人：张伟，邮箱 zhang.wei@example.com，手机 13912345678。\"",
     ["zhang.wei@example.com", "13912345678"], [], "json"),
    ("proof-typo", "改正下面句子的错别字，只输出改正后的句子：\"他迫不急待地打开了包裹。\"",
     ["迫不及待"], ["迫不急待"], None),
    ("proof-grammar", "指出下面英文句子里的语法错误并给出改正后的句子：\"The list of items are on the desk.\"",
     ["is"], [], None),
    ("proof-wordy", "把这句话改简洁（不改变意思），只输出改后的句子：\"我们应该立即马上尽快地采取行动。\"",
     [], ["立即马上尽快"], None),
    ("instr-short", "用不超过 20 个汉字解释什么是熵。", ["熵"], [], "cjk20"),
    ("instr-english", "Explain in English only, in one sentence: what is entropy?", [], ["熵", "什么是"], "english"),
    ("instr-lines", "只输出三行，每行一个数字：1、2、3。不要输出其他内容。", ["1", "2", "3"], [], "3lines"),
    ("instr-nocomma", "列出三种水果，用顿号分隔，不要使用逗号。", ["、"], [","], None),
]

FACTS = [("项目代号", "青岚-7"), ("上线日期", "2027 年 3 月 14 日"), ("负责人", "沈一舟"),
         ("预算", "487 万元"), ("序列号", "NV-2291")]
FILLER = ("这是会议纪要的第 {n} 段。会上重申了质量优先的原则，各组按照既定节奏推进，"
          "所有变更都要经过评审并留档。后勤组确认了场地与设备，安全组完成了检查，"
          "财务组核对了预算明细，大家在会后继续跟进各自的行动项。")
DEPTHS = [(4000, "4k"), (16000, "16k"), (32000, "32k")]

LP_PROMPTS = [
    "用一句话解释什么是梯度下降。",
    "Write a Python function that reverses a linked list.",
    "把这句话翻译成英文：今天天气很好。",
    "计算 17 × 23。",
    "什么是注意力机制？",
    "Summarize: the cat sat on the mat and slept.",
    "列出一个健康的早餐组合。",
    "解释一下什么是死锁。",
    "用一句话说明熵增原理。",
    "What is the capital of France?",
    "把 2024-02-29 转成中文日期表达。",
    "写一个正则匹配 IPv4 地址。",
]


def build_context(n_chars):
    head = "背景信息：" + "；".join("%s是%s" % (k, v) for k, v in FACTS) + "。\n\n"
    body, i, size = [], 0, len(head)
    while size < n_chars:
        i += 1
        piece = FILLER.format(n=i) + "\n"
        body.append(piece)
        size += len(piece)
    return head + "".join(body)


def ask(port, prompt, max_tokens=512, logprobs=False, top_logprobs=0):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "top_p": 1.0, "top_k": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    return out, time.time() - t0


def extract_code(text, fn):
    for b in re.findall(r"```(?:python)?\s*(.*?)```", text or "", re.S):
        if re.search(r"def\s+%s\s*\(" % re.escape(fn), b):
            return b
    m = re.search(r"(def\s+%s\s*\(.*)" % re.escape(fn), text or "", re.S)
    if not m:
        return None
    lines = m.group(1).splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        if ln.strip() and not ln.startswith((" ", "\t")):
            break
        out.append(ln)
    return "\n".join(out)


def run_code(code, fn, tests):
    script = (code + "\n\nimport json\n_tests = " + repr(tests) + "\n"
              "res = []\nfor _args, _want in _tests:\n"
              "    try:\n"
              "        _got = json.loads(json.dumps(" + fn + "(*_args)))\n"
              "        res.append([_got == _want, _got])\n"
              "    except Exception as _e:\n"
              "        res.append([False, 'error: ' + repr(_e)])\n"
              "print(json.dumps(res))\n")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=30)
        lines = (p.stdout or "").strip().splitlines()
        if not lines:
            return False, "no output: " + (p.stderr or "")[-160:]
        got = json.loads(lines[-1])
        bad = [g for g in got if not g[0]]
        return (not bad), ("" if not bad else "failed: " + json.dumps(bad, ensure_ascii=False)[:200])
    except Exception as e:
        return False, "exec failed: " + str(e)[:160]
    finally:
        try:
            import os
            os.unlink(path)
        except Exception:
            pass


def check(name, text, required, forbidden, rule):
    t = (text or "").strip()
    low = t.lower()
    if rule == "json":
        m = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", t)
        if not m:
            return False, "no JSON in the answer"
        try:
            json.loads(m.group(1))
        except Exception as e:
            return False, "JSON does not parse: " + str(e)[:80]
    if rule == "cjk20" and len(re.findall(r"[\u4e00-\u9fff]", t)) > 20:
        return False, "answer has %d Chinese characters" % len(re.findall(r"[\u4e00-\u9fff]", t))
    if rule == "english" and re.search(r"[\u4e00-\u9fff]", t):
        return False, "answer contains Chinese"
    if rule == "3lines" and len([x for x in t.splitlines() if x.strip()]) != 3:
        return False, "expected 3 non-empty lines, got %d" % len([x for x in t.splitlines() if x.strip()])
    miss = [x for x in required if x.lower() not in low]
    bad = [x for x in forbidden if x.lower() in low]
    if miss:
        return False, "missing " + ", ".join(miss)
    if bad:
        return False, "contains forbidden " + ", ".join(bad)
    return True, ""


def run_battery(port, out_path):
    res = {"checks": [], "retrieval": [], "meta": {"model": MODEL, "port": port,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "batches": 1}}
    for name, fn, prompt, tests in CODE_ITEMS:
        out, secs = ask(port, prompt, max_tokens=400)
        text = out["choices"][0]["message"].get("content") or ""
        code = extract_code(text, fn)
        ok, why = run_code(code, fn, tests) if code else (False, "no function definition")
        res["checks"].append({"name": name, "ok": ok, "why": why, "text": text[:2000], "seconds": round(secs, 1)})
        print("  %-4s %-16s %s" % ("PASS" if ok else "FAIL", name, "" if ok else why), flush=True)
    for name, prompt, req, forb, rule in EXACT_ITEMS:
        out, secs = ask(port, prompt, max_tokens=300)
        text = out["choices"][0]["message"].get("content") or ""
        ok, why = check(name, text, req, forb, rule)
        res["checks"].append({"name": name, "ok": ok, "why": why, "text": text[:1500], "seconds": round(secs, 1)})
        print("  %-4s %-16s %s" % ("PASS" if ok else "FAIL", name, "" if ok else why), flush=True)
    for depth, label in DEPTHS:
        ctx = build_context(depth)
        for fact, value in FACTS:
            out, secs = ask(port, ctx + "\n\n问题：%s是什么？只回答值。" % fact, max_tokens=40)
            text = (out["choices"][0]["message"].get("content") or "").strip()
            ok = value.lower() in text.lower()
            res["retrieval"].append({"depth": label, "fact": fact, "want": value, "text": text[:200], "ok": ok})
            print("  %-4s retrieval[%s/%s] %s" % ("PASS" if ok else "FAIL", label, fact, text[:40]), flush=True)
    good = sum(1 for c in res["checks"] if c["ok"]) + sum(1 for r in res["retrieval"] if r["ok"])
    total = len(res["checks"]) + len(res["retrieval"])
    res["score"] = {"ok": good, "total": total}
    print("  TOTAL: %d/%d" % (good, total))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("  saved", out_path)


def run_lp(port, out_path):
    res = {"prompts": [], "meta": {"model": MODEL, "port": port, "at": time.strftime("%Y-%m-%d %H:%M:%S")}}
    for p in LP_PROMPTS:
        out, _ = ask(port, p, max_tokens=1, logprobs=True, top_logprobs=20)
        choice = out["choices"][0]
        lp = choice.get("logprobs") or {}
        content = lp.get("content") or []
        top = content[0].get("top_logprobs", []) if content else []
        res["prompts"].append({"prompt": p, "top": [{"t": x.get("token"), "lp": x.get("logprob")} for x in top]})
        print("  captured %d candidates: %r" % (len(top), p[:26]), flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("  saved", out_path)


def compare(a_path, b_path):
    a = json.load(open(a_path, encoding="utf-8"))
    b = json.load(open(b_path, encoding="utf-8"))
    am = {c["name"]: c["ok"] for c in a["checks"]}
    bm = {c["name"]: c["ok"] for c in b["checks"]}
    print("  %-16s %-6s %-6s" % ("item", "A", "B"))
    flipped = 0
    for k in am:
        if am[k] != bm.get(k):
            flipped += 1
            print("  %-16s %-6s %-6s  FLIPPED" % (k, am[k], bm.get(k)))
    ra = {(r["depth"], r["fact"]): r["ok"] for r in a["retrieval"]}
    rb = {(r["depth"], r["fact"]): r["ok"] for r in b["retrieval"]}
    for k in ra:
        if ra[k] != rb.get(k):
            flipped += 1
            print("  %-16s %-6s %-6s  FLIPPED" % (k[0] + "/" + k[1], ra[k], rb.get(k)))
    print("  A=%d/%d  B=%d/%d  flipped=%d" % (a["score"]["ok"], a["score"]["total"],
                                              b["score"]["ok"], b["score"]["total"], flipped))


def kl(a_path, b_path):
    a = json.load(open(a_path, encoding="utf-8"))
    b = json.load(open(b_path, encoding="utf-8"))
    kls, agree, n = [], 0, 0
    for pa, pb in zip(a["prompts"], b["prompts"]):
        if pa["prompt"] != pb["prompt"]:
            continue
        da = {x["t"]: x["lp"] for x in pa["top"]}
        db = {x["t"]: x["lp"] for x in pb["top"]}
        if not da or not db:
            continue
        union = set(da) | set(db)
        pa_ = {t: math.exp(da.get(t, -1e9)) for t in union}
        pb_ = {t: math.exp(db.get(t, -1e9)) for t in union}
        za, zb = sum(pa_.values()) or 1, sum(pb_.values()) or 1
        k = 0.0
        for t in union:
            p, q = pa_[t] / za, pb_[t] / zb
            if p > 1e-9 and q > 1e-9:
                k += p * math.log(p / q)
        kls.append(k)
        n += 1
        ta, tb = max(da, key=da.get), max(db, key=db.get)
        agree += (ta == tb)
        print("  %-26s KL=%.5f  A=%-8r B=%-8r %s" % (pa["prompt"][:26], k, ta, tb, "SAME" if ta == tb else "DIFF"))
    if n:
        print("  mean KL = %.5f over %d prompts | top-1 %d/%d" % (sum(kls) / n, n, agree, n))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--port", type=int, default=8080)
    l = sub.add_parser("lp"); l.add_argument("--out", required=True); l.add_argument("--port", type=int, default=8080)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    k = sub.add_parser("kl"); k.add_argument("a"); k.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "run":
        run_battery(a.port, a.out)
    elif a.cmd == "lp":
        run_lp(a.port, a.out)
    elif a.cmd == "compare":
        compare(a.a, a.b)
    elif a.cmd == "kl":
        kl(a.a, a.b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
