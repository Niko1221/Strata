"""Per-question scoring shared by the original and streaming reports."""
import math
import pathlib
import re
import subprocess
import sys


def code_of(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def check_humaneval(t, text, tmp):
    m = t["meta"]
    prog = m["prompt"] + "\n    pass\n\n" + code_of(text) + "\n\n" + m["test"] + f"\ncheck({m['entry_point']})\n"
    f = pathlib.Path(tmp) / "prog.py"
    f.write_text(prog, encoding="utf-8")
    try:
        return subprocess.run([sys.executable, "-I", str(f)], cwd=tmp, capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def final(text, pat):
    m = re.findall(r"ANSWER:\s*\**\s*" + pat, text, re.I)
    return m[-1] if m else None


def check(t, r, tmp):
    text = r.get("content") or ""
    if t["suite"] == "humaneval":
        return check_humaneval(t, text, tmp)
    if t["suite"] == "gsm8k":
        a = final(text, r"\$?(-?[\d,]*\.?\d+)")
        if a is None:
            nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
            a = nums[-1] if nums else None
        try:
            return a is not None and abs(float(a.replace(",", "").rstrip(".")) - float(t["meta"]["answer"])) < 1e-6
        except ValueError:
            return False
    a = final(text, r"\(?([A-J])\b")
    return a is not None and a.upper() == t["meta"]["answer"]


def binom_two_sided(k, n):  # exact McNemar on discordant pairs
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
