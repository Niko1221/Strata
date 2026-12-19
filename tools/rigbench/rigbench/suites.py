"""The test suites. Each takes a Client and a settings dict, logs as it goes and returns plain JSON data."""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

WORDS = ("river engine copper lantern orchard signal winter harbor quiet marble garden falcon ledger canyon velvet "
         "archive meadow compass thunder pepper station violet granite feather mirror circuit glacier saddle "
         "basket ribbon summit lattice ember tidal pocket willow beacon timber prism cobalt meadowlark hollow "
         "orbit thistle anchor parcel jasmine furnace drizzle vessel quartz hamlet cinder tundra").split()


def nonce() -> str:
    """A unique first line, so that no prefix cache can serve the prompt from an earlier request."""
    return f"[run {uuid.uuid4().hex[:12]}]\n"


def prose(n_chars: int, seed: int) -> str:
    """Varied pseudo-text (not a repeated block, which n-gram drafting would predict too well)."""
    rng = random.Random(seed)
    out, size = [], 0
    while size < n_chars:
        s = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 18))).capitalize() + ". "
        out.append(s)
        size += len(s)
    return "".join(out)[:n_chars]


def pct(values, q):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 4)


def med(values):
    v = [x for x in values if x is not None]
    return round(statistics.median(v), 3) if v else None


class Sizer:
    """Turns a token target into characters, learning the chars-per-token ratio from the server's usage counts."""

    def __init__(self):
        self.ratio = 4.0

    def chars(self, tokens: int) -> int:
        return max(64, int(tokens * self.ratio))

    def learn(self, n_chars: int, prompt_tokens):
        if prompt_tokens and prompt_tokens > 200:
            self.ratio = 0.5 * self.ratio + 0.5 * (n_chars / prompt_tokens)


def slim(r: dict) -> dict:
    keep = ("ok", "ttft", "total", "prompt_tokens", "completion_tokens", "cached_tokens", "decode_tps", "prefill_tps",
            "finish_reason", "error")
    return {k: r.get(k) for k in keep}


# ---------------------------------------------------------------------------------------------------- speed
def speed(client, s: dict, log) -> dict:
    lengths = s.get("prompt_lengths") or [512, 2048, 8192, 16384, 32768]
    gen, reps, limit = s.get("gen_tokens", 256), s.get("repeats", 3), s.get("max_context")
    sizer, rows = Sizer(), []
    log("speed: warm-up request")
    client.chat([{"role": "user", "content": nonce() + "Say hello in five words."}], max_tokens=16)
    for target in lengths:
        if limit and target + gen > limit:
            log(f"speed: skip {target} tokens (server context {limit})")
            continue
        for rep in range(reps):
            text = prose(sizer.chars(target), seed=target * 10 + rep)
            prompt = nonce() + text + "\n\nWrite a long, detailed story that uses as many of the words above as you can."
            r = client.chat([{"role": "user", "content": prompt}], max_tokens=gen, temperature=0.0)
            sizer.learn(len(prompt), r.get("prompt_tokens"))
            row = {"target": target, "rep": rep, **slim(r)}
            rows.append(row)
            log(f"speed: {target:>6} tok  rep {rep + 1}/{reps}  "
                + (f"TTFT {r['ttft']:.2f} s  prefill {r.get('prefill_tps') or 0:,.0f} tok/s  "
                   f"decode {r.get('decode_tps') or 0:.1f} tok/s" if r["ok"] and r["ttft"] else f"FAILED {r['error']}"))
            if not r["ok"]:
                break
    summary = []
    for target in sorted({r["target"] for r in rows}):
        g = [r for r in rows if r["target"] == target and r["ok"]]
        if not g:
            continue
        summary.append({"target": target, "prompt_tokens": med([r["prompt_tokens"] for r in g]),
                        "ttft_s": med([r["ttft"] for r in g]), "prefill_tps": med([r.get("prefill_tps") for r in g]),
                        "decode_tps": med([r.get("decode_tps") for r in g]),
                        "completion_tokens": med([r["completion_tokens"] for r in g]), "n": len(g)})
    return {"settings": {"prompt_lengths": lengths, "gen_tokens": gen, "repeats": reps}, "requests": rows,
            "summary": summary}


# ---------------------------------------------------------------------------------------------------- concurrency
def concurrency(client, s: dict, log) -> dict:
    levels = s.get("levels") or [1, 2, 4, 8]
    prompt_tokens, gen = s.get("prompt_tokens", 1024), s.get("gen_tokens", 256)
    sizer = Sizer()
    rows, summary = [], []
    for n in levels:
        results = [None] * n
        barrier = threading.Barrier(n)

        def work(i):
            prompt = nonce() + prose(sizer.chars(prompt_tokens), seed=n * 100 + i) + "\n\nContinue this as a long story."
            barrier.wait()
            results[i] = client.chat([{"role": "user", "content": prompt}], max_tokens=gen, temperature=0.0)

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(n)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        ok = [r for r in results if r and r["ok"]]
        toks = sum(r["completion_tokens"] or 0 for r in ok)
        for i, r in enumerate(results):
            rows.append({"concurrency": n, "slot": i, **slim(r or {"ok": False, "error": "no result"})})
        row = {"concurrency": n, "ok": len(ok), "failed": n - len(ok), "wall_s": round(wall, 2),
               "aggregate_tps": round(toks / wall, 1) if wall else None,
               "per_request_tps": med([r.get("decode_tps") for r in ok]),
               "ttft_p50": pct([r["ttft"] for r in ok], 0.5), "ttft_p95": pct([r["ttft"] for r in ok], 0.95)}
        summary.append(row)
        log(f"concurrency: {n:>3} parallel  {row['aggregate_tps']} tok/s total  "
            f"{row['per_request_tps']} tok/s each  TTFT p95 {row['ttft_p95']} s  failed {row['failed']}")
    return {"settings": {"levels": levels, "prompt_tokens": prompt_tokens, "gen_tokens": gen},
            "requests": rows, "summary": summary}


# ---------------------------------------------------------------------------------------------------- needle
def needle(client, s: dict, log) -> dict:
    lengths = s.get("lengths") or [4096, 16384, 32768]
    depths = s.get("depths") or [0.1, 0.5, 0.9]
    limit, sizer, rows = s.get("max_context"), Sizer(), []
    for target in lengths:
        if limit and target + 64 > limit:
            log(f"needle: skip {target} tokens (server context {limit})")
            continue
        for depth in depths:
            code = str(random.Random(target * 7 + int(depth * 100)).randint(100000, 999999))
            hay = prose(sizer.chars(target), seed=target + int(depth * 1000))
            cut = hay.rfind(". ", 0, int(len(hay) * depth)) + 2
            text = hay[:cut] + f"The secret passcode for the vault is {code}. " + hay[cut:]
            prompt = (nonce() + text + "\n\nWhat is the secret passcode for the vault? "
                      "Answer with the six-digit number only.")
            r = client.chat([{"role": "user", "content": prompt}], max_tokens=s.get("max_tokens", 2048))
            sizer.learn(len(prompt), r.get("prompt_tokens"))
            passed = r["ok"] and code in r["content"]
            rows.append({"target": target, "depth": depth, "passed": passed, "answer": r["content"][-80:], **slim(r)})
            log(f"needle: {target:>6} tok at {int(depth * 100):>2}%  {'PASS' if passed else 'FAIL'}")
    return {"settings": {"lengths": lengths, "depths": depths}, "requests": rows,
            "score": {"passed": sum(r["passed"] for r in rows), "total": len(rows)}}


# ---------------------------------------------------------------------------------------------------- capability
def last_number(text: str):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("**", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    for end in range(len(text), start, -1):
        try:
            return json.loads(text[start:end])
        except ValueError:
            continue
    return None


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return max(blocks, key=len) if blocks else text


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city", "unit"]}}}
CALC = {"type": "function", "function": {
    "name": "calculator", "description": "Evaluate an arithmetic expression exactly.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Current local time in a time zone.",
    "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}}


def _tool(r, name):
    for c in r["tool_calls"]:
        if c["name"] == name:
            try:
                return json.loads(c["arguments"] or "{}")
            except ValueError:
                return None
    return None


def _words(t):
    return re.findall(r"[A-Za-z0-9']+", t)


def capability_tasks() -> list[dict]:
    day = dt.date(2024, 2, 29).strftime("%A")
    t = [
        # math: answers are computed here, not typed in
        {"id": "math-1", "cat": "math", "prompt": "A shop sells pens at 3 for $2. How many dollars do 45 pens cost? "
         "End with the number only.", "check": lambda r: last_number(r["content"]) == 45 / 3 * 2},
        {"id": "math-2", "cat": "math", "prompt": "What is 17 * 23 + 144 / 12? End with the number only.",
         "check": lambda r: last_number(r["content"]) == 17 * 23 + 144 / 12},
        {"id": "math-3", "cat": "math", "prompt": "A train leaves at 09:40 and arrives at 13:05 the same day. "
         "How many minutes is the trip? End with the number only.", "check": lambda r: last_number(r["content"]) == 205},
        {"id": "math-4", "cat": "math", "prompt": "What is the sum of all integers from 1 to 250 that are divisible "
         "by 7? End with the number only.",
         "check": lambda r: last_number(r["content"]) == sum(i for i in range(1, 251) if i % 7 == 0)},
        # reasoning
        {"id": "logic-1", "cat": "reasoning", "prompt": "How many times does the letter r appear in the word "
         "'strawberry'? End with the number only.", "check": lambda r: last_number(r["content"]) == 3},
        {"id": "logic-2", "cat": "reasoning", "prompt": "What day of the week was 29 February 2024? "
         "Answer with the day name only.", "check": lambda r: day.lower() in r["content"].lower()[-40:]},
        {"id": "logic-3", "cat": "reasoning", "prompt": "Anna is taller than Ben. Ben is taller than Cleo. "
         "Dev is shorter than Cleo. Who is the second shortest? Answer with the name only.",
         "check": lambda r: "cleo" in r["content"].lower()[-30:]},
        # instruction following
        {"id": "if-bullets", "cat": "instructions", "prompt": "List three fruits. Reply with exactly three lines, "
         "each starting with '- ', and nothing else.",
         "check": lambda r: [l for l in r["content"].strip().splitlines() if l.strip()] and
         len([l for l in r["content"].strip().splitlines() if l.strip()]) == 3 and
         all(l.startswith("- ") for l in r["content"].strip().splitlines() if l.strip())},
        {"id": "if-upper", "cat": "instructions", "prompt": "Describe the sea in one sentence written entirely in "
         "capital letters.", "check": lambda r: r["content"].strip() and r["content"] == r["content"].upper()
         and any(c.isalpha() for c in r["content"])},
        {"id": "if-count", "cat": "instructions", "prompt": "Write a sentence about computers that has exactly "
         "twelve words. Reply with the sentence only.", "check": lambda r: len(_words(r["content"])) == 12},
        {"id": "if-noe", "cat": "instructions", "prompt": "Write a sentence of at least eight words about a cat "
         "without using the letter 'e' anywhere. Reply with the sentence only.",
         "check": lambda r: len(_words(r["content"])) >= 8 and "e" not in r["content"].lower()},
        # structured output
        {"id": "json-1", "cat": "json", "prompt": "Return only a JSON object with keys name (string), age (integer) "
         "and tags (array of strings) for: Maria is 34 and likes chess and hiking.",
         "check": lambda r: isinstance(extract_json(r["content"]), dict) and extract_json(r["content"]).get("age") == 34
         and extract_json(r["content"]).get("name", "").lower().startswith("maria")
         and isinstance(extract_json(r["content"]).get("tags"), list)},
        {"id": "json-2", "cat": "json", "prompt": "Return only a JSON array of the first five prime numbers.",
         "check": lambda r: extract_json(r["content"]) == [2, 3, 5, 7, 11]},
        {"id": "json-schema", "cat": "json", "prompt": "Give the capital of France as JSON.",
         "extra": {"response_format": {"type": "json_schema", "json_schema": {"name": "capital", "strict": True,
                   "schema": {"type": "object", "properties": {"capital": {"type": "string"}},
                              "required": ["capital"], "additionalProperties": False}}}},
         "check": lambda r: isinstance(extract_json(r["content"]), dict)
         and str(extract_json(r["content"]).get("capital", "")).lower() == "paris"},
        # tool calling
        {"id": "tool-call", "cat": "tools", "prompt": "What is the weather in Paris right now, in celsius?",
         "tools": [WEATHER], "check": lambda r: (_tool(r, "get_weather") or {}).get("city", "").lower().startswith("paris")
         and (_tool(r, "get_weather") or {}).get("unit") == "celsius"},
        {"id": "tool-select", "cat": "tools", "prompt": "Use a tool to compute 98765 * 4321 exactly.",
         "tools": [WEATHER, TIME, CALC], "check": lambda r: _tool(r, "calculator") is not None},
        {"id": "tool-none", "cat": "tools", "prompt": "What is the capital of Japan? Answer in one word.",
         "tools": [WEATHER, TIME], "check": lambda r: not r["tool_calls"] and "tokyo" in r["content"].lower()},
        {"id": "tool-result", "cat": "tools", "tools": [WEATHER], "messages": [
            {"role": "user", "content": "What is the weather in Oslo in celsius?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": "Oslo", "unit": "celsius"})}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"temperature": -7, "sky": "snow"})}],
         "check": lambda r: "-7" in r["content"] or "−7" in r["content"] or "minus 7" in r["content"].lower()},
    ]
    code = [
        ("code-palindrome", "Write a Python function is_palindrome(s) that returns True when s reads the same "
         "forwards and backwards, ignoring case, spaces and punctuation.",
         "assert is_palindrome('A man, a plan, a canal: Panama')\nassert not is_palindrome('hello')\n"
         "assert is_palindrome('')\nassert is_palindrome('No lemon, no melon')"),
        ("code-intervals", "Write a Python function merge(intervals) that merges overlapping [start, end] intervals "
         "and returns them sorted by start.",
         "assert merge([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge([[1,4],[4,5]]) == [[1,5]]\n"
         "assert merge([]) == []\nassert merge([[5,7],[1,2]]) == [[1,2],[5,7]]"),
        ("code-roman", "Write a Python function to_roman(n) that converts an integer from 1 to 3999 to a Roman numeral.",
         "assert to_roman(1994) == 'MCMXCIV'\nassert to_roman(3999) == 'MMMCMXCIX'\nassert to_roman(4) == 'IV'\n"
         "assert to_roman(58) == 'LVIII'"),
    ]
    for cid, prompt, tests in code:
        t.append({"id": cid, "cat": "code", "prompt": prompt + " Reply with one Python code block only.",
                  "tests": tests})
    return t


def python_exe() -> str | None:
    """A Python to run model code in. Inside the desktop app that is the system's Python, not the app."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    import shutil
    for name in ("python3", "python", "py"):
        found = shutil.which(name)
        if found:
            return found
    return None


def run_code(code: str, tests: str, timeout: float = 10) -> tuple[bool, str]:
    """Runs model-written code in a separate, isolated Python process in an empty folder with a time limit."""
    exe = python_exe()
    if not exe:
        return False, "no Python found on this computer to run the code"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "solution_test.py"
        f.write_text(code + "\n\n" + tests + "\nprint('ALL PASSED')\n", encoding="utf-8")
        try:
            p = subprocess.run([exe, "-I", "-S", str(f)], cwd=d, capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timed out"
        return "ALL PASSED" in p.stdout, (p.stderr or p.stdout)[-300:]


def capability(client, s: dict, log) -> dict:
    rows = []
    max_tokens = s.get("max_tokens", 4096)
    allow_code = s.get("allow_code_exec", False)
    for task in capability_tasks():
        if task["cat"] == "code" and not allow_code:
            rows.append({"id": task["id"], "cat": "code", "passed": None, "note": "skipped: code execution is off"})
            continue
        msgs = task.get("messages") or [{"role": "user", "content": task["prompt"]}]
        r = client.chat(msgs, max_tokens=max_tokens, temperature=0.0, tools=task.get("tools"), extra=task.get("extra"))
        note = ""
        if not r["ok"]:
            passed, note = False, r["error"]
        elif task["cat"] == "code":
            passed, note = run_code(extract_code(r["content"]), task["tests"])
        else:
            try:
                passed = bool(task["check"](r))
            except Exception as e:  # noqa: BLE001
                passed, note = False, f"grader: {e}"
        rows.append({"id": task["id"], "cat": task["cat"], "passed": passed, "note": note[:300],
                     "answer": r["content"][-400:], "tool_calls": r["tool_calls"],
                     "reasoning_chars": len(r["reasoning"]), **slim(r)})
        log(f"capability: {task['id']:<16} {'PASS' if passed else 'FAIL'}  {note[:80]}")
    cats = {}
    for r in rows:
        if r["passed"] is None:
            continue
        c = cats.setdefault(r["cat"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += bool(r["passed"])
    graded = [r for r in rows if r["passed"] is not None]
    return {"settings": {"max_tokens": max_tokens, "code_exec": allow_code}, "results": rows, "categories": cats,
            "score": {"passed": sum(bool(r["passed"]) for r in graded), "total": len(graded)}}


# ---------------------------------------------------------------------------------------------------- Strata standard
def strata_standard(remote, port: int, s: dict, log) -> dict:
    """Runs Strata's own standard benchmark (docs/BENCHMARK_PROTOCOL.md) on the server and copies results.json back."""
    run_id = time.strftime("%Y%m%d-%H%M%S")
    folder = f"$HOME/rigbench-standard/{run_id}"
    cmd = f"mkdir -p {folder} && cd {folder} && {s.get('strata', 'strata')} bench run --url http://127.0.0.1:{port}"
    if s.get("track_notes"):
        cmd += " --track-notes " + json.dumps(s["track_notes"])
    log("standard: running `strata bench run` on the server (about 2 to 4 minutes on a fast card)")
    rc, out, err = remote.run(cmd, timeout=s.get("timeout", 3600))
    result = {"exit_code": rc, "log_tail": (out + err)[-3000:]}
    rc2, found, _ = remote.run(f"find {folder} -name results.json | head -1", timeout=30)
    path = found.strip()
    if path:
        rc3, body, _ = remote.run(f"cat {path}", timeout=60)
        try:
            result["results"] = json.loads(body)
        except ValueError:
            result["error"] = "results.json did not parse"
    else:
        result["error"] = "no results.json was written; see log_tail"
    log("standard: " + ("done" if "results" in result else result["error"]))
    return result
