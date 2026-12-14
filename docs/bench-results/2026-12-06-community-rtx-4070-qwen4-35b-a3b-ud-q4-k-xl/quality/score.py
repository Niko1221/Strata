"""Score result files against data/tasks.jsonl and compare them pairwise.
usage: score.py TASKS NAME=RESULTS.jsonl [NAME=RESULTS.jsonl ...]
HumanEval answers are run (python -I, 10 s timeout) in a temp directory."""
import json, math, re, subprocess, sys, tempfile, pathlib
from collections import defaultdict

tasks = {t["id"]: t for t in map(json.loads, open(sys.argv[1], encoding="utf-8"))}
runs = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    runs[name] = {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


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


ok = {}
with tempfile.TemporaryDirectory() as tmp:
    for name, rs in runs.items():
        ok[name] = {i: check(tasks[i], r, tmp) for i, r in rs.items()}

suites = ["humaneval", "gsm8k", "mmlupro"]
names = list(runs)
common = set(tasks)
for n in names:
    common &= set(runs[n])
print(f"questions answered by every run: {len(common)} / {len(tasks)}\n")

print(f"{'suite':12}" + "".join(f"{n:>22}" for n in names))
for s in suites + ["ALL"]:
    ids = [i for i in common if s == "ALL" or tasks[i]["suite"] == s]
    if not ids:
        continue
    print(f"{s:12}" + "".join(f"{sum(ok[n][i] for i in ids):>12}/{len(ids):<4}{100*sum(ok[n][i] for i in ids)/len(ids):5.1f}%"
                               for n in names))

print("\nMMLU-Pro per category:")
cats = defaultdict(list)
for i in common:
    if tasks[i]["suite"] == "mmlupro":
        cats[tasks[i]["meta"]["category"]].append(i)
for c in sorted(cats):
    print(f"  {c:18}" + "".join(f"{sum(ok[n][i] for i in cats[c]):>6}/{len(cats[c])}" for n in names))

print("\nCost per answer (mean): completion tokens / seconds / tok/s (total tokens / total time) / truncated (finish=length) / errors")
for n in names:
    rs = [runs[n][i] for i in common]
    toks = [((r.get("usage") or {}).get("completion_tokens") or 0) for r in rs]
    secs = sum(r['seconds'] for r in rs)
    print(f"  {n:20} {sum(toks)/len(toks):7.0f} tok  {secs/len(rs):6.1f} s  {sum(toks)/secs:6.1f} tok/s  "
          f"{sum(r.get('finish') == 'length' for r in rs)} trunc  {sum(bool(r.get('error')) for r in rs)} err")

if len(names) == 2:
    a, b = names
    print(f"\nPaired ({a} vs {b}):")
    for s in suites + ["ALL"]:
        ids = [i for i in common if s == "ALL" or tasks[i]["suite"] == s]
        oa = [i for i in ids if ok[a][i] and not ok[b][i]]
        ob = [i for i in ids if ok[b][i] and not ok[a][i]]
        print(f"  {s:10} only {a}: {len(oa):3}  only {b}: {len(ob):3}  McNemar p = {binom_two_sided(len(oa), len(oa)+len(ob)):.3f}")
        if s != "ALL":
            print(f"             only {a}: {sorted(oa)}\n             only {b}: {sorted(ob)}")
