#!/usr/bin/env python
"""general_bench.py - knowledge / logic / truthfulness / instruction suites on the same serve as ctx_bench.

Suites (official data, MC answers are the letter/number at temperature 0):
  mmlu       57 subject CSVs (hendrycks data.tar, test split), sampled uniformly.
  arc        ARC-Easy/Challenge Test jsonl (AI2, ARC-V1-Feb2018).
  hellaswag  hellaswag_val_full.txt (klosax mirror): context, label 0..3, four endings.
  truthfulqa TruthfulQA.csv MC1-style: best answer + 3 incorrect, letters shuffled with --seed.
  ifeval-lite 12 deterministic instruction checks (lowercase, ending, bullet count, json keys, word count ...).

  python -X utf8 general_bench.py --model abiray --suite mmlu --limit 200 --out DIR
  python -X utf8 general_bench.py --model kat --suite all --out DIR

The serve start/stop and the log parsing live in ctx_bench (imported), so both tools share one server path.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import ctx_bench as cb  # noqa: E402

DATA = pathlib.Path(r"E:/eXample/Documents/Source/Github/_work_with_llm/glm/2026-12-07_session/bench_new/data")


_L2N = {"A": "1", "B": "2", "C": "3", "D": "4"}
_N2L = {"1": "A", "2": "B", "3": "C", "4": "D"}


def _canon(tok: str, letters: list[str]) -> str | None:
    """Map one answer token onto the set the measure uses (letters <-> numbers)."""
    t = tok.upper()
    if t in letters:
        return t
    if t in _L2N and _L2N[t] in letters:
        return _L2N[t]
    if t in _N2L and _N2L[t] in letters:
        return _N2L[t]
    return None


def pick_letter(text: str, letters: list[str]) -> str | None:
    """Universal choice parser: (1) the whole answer is one choice token (letters<->numbers mapped);
    (2) an explicit 'answer: B' / 'Ответ: 2' / '(C)' anywhere; (3) a short reply's last token.
    Prose never turns into a choice (a 'd' at the end of a sentence is not D)."""
    import re as _re
    up = text.strip().upper()
    s0 = up.rstrip(" .!?,;:")
    if s0 in letters:
        return s0
    if s0 in _L2N and _L2N[s0] in letters:
        return _L2N[s0]
    if s0 in _N2L and _N2L[s0] in letters:
        return _N2L[s0]
    m = _re.findall(r"(?:ANSWER|ОТВЕТ|CHOICE|ВАРИАНТ|OPTION)\s*(?:IS\s+|ЕСТЬ\s+)?[:=\-]?\s*[\(\[]?([A-D]|[1-4])[\)\]]?", up)
    if m:
        c = _canon(m[-1], letters)
        if c:
            return c
    b = _re.findall(r"[\(\[]([A-D]|[1-4])[\)\]]", up)
    if b:
        c = _canon(b[-1], letters)
        if c:
            return c
    echo = len(_re.findall(r"[A-D1-4]\)", up)) >= 2          # "A) … B) …" is an echoed option list, not an answer
    head = None if echo else _re.match(r"^[\*_\s\(\[]*([A-D]|[1-4])[\)\]\*_\s.:]", up)
    if head:
        c = _canon(head.group(1), letters)
        if c:
            return c
    if len(up) <= 12 and not _re.search(r"[A-D1-4]\)", up):   # an echoed option list is not an answer
        toks = _re.findall(r"(?:^|[^A-Z])([A-D]|[1-4])(?=[^A-Z]|$)", up)
        if toks:
            return _canon(toks[-1], letters)
    return None


def ask_letter(port: int, prompt: str, letters: list[str]) -> tuple[str, dict, dict]:
    ans, usage = cb.ask(port, [{"role": "user", "content": prompt}], 256)
    return ans, usage, {"letter": pick_letter(ans, letters)}


# ---------------------------------------------------------------- suites
def suite_mmlu(a, rnd) -> list[dict]:
    files = sorted((DATA / "mmlu_csv").glob("*_test.csv"))
    rnd.shuffle(files)
    per = max(1, a.limit // max(1, len(files)))
    rows = []
    for f in files:
        if len(rows) >= a.limit:
            break
        with f.open(encoding="utf-8", newline="") as fh:
            items = list(csv.reader(fh))
        for it in items[:per]:
            if len(it) < 6:
                continue
            q, A, B, C, D, key = it[:6]
            prompt = ("Вопрос: %s\nA) %s\nB) %s\nC) %s\nD) %s\n\nОтветь одной буквой (A, B, C или D)." % (q, A, B, C, D))
            ans, usage, m = ask_letter(a.port, prompt, ["A", "B", "C", "D"])
            rows.append({"suite": "mmlu", "subject": f.stem.replace("_test", ""), "ok": m["letter"] == key.strip().upper(),
                         "answer_head": ans[:40]})
    return rows


def suite_arc(a, rnd) -> list[dict]:
    rows = []
    for name in ("ARC-Easy-Test.jsonl", "ARC-Challenge-Test.jsonl"):
        path = DATA / "arc" / name
        if not path.is_file():
            continue
        items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rnd.shuffle(items)
        for it in items[: a.limit // 2]:
            ch = it["question"]["choices"]
            letters = [c["label"] for c in ch]
            block = "\n".join("%s) %s" % (c["label"], c["text"]) for c in ch)
            prompt = "Вопрос: %s\n%s\n\nОтветь одной буквой (%s)." % (it["question"]["stem"], block, ", ".join(letters))
            ans, usage, m = ask_letter(a.port, prompt, letters)
            rows.append({"suite": "arc", "split": name.split("-")[1], "ok": m["letter"] == it["answerKey"],
                         "answer_head": ans[:40]})
    return rows


def suite_hellaswag(a, rnd) -> list[dict]:
    text = (DATA / "hellaswag_val_full.txt").read_text(encoding="utf-8", errors="replace")
    lines = [l for l in text.splitlines() if l.strip()]
    blocks = ["\n".join(lines[j:j + 6]) for j in range(0, len(lines) - 5, 6)]
    rnd.shuffle(blocks)
    rows = []
    for b in blocks[: a.limit]:
        lines = [l for l in b.splitlines() if l.strip()]
        if len(lines) < 6:
            continue
        ctx, label, *ends = lines[0], lines[1], *lines[2:6]
        try:
            lab = int(label.strip())
        except ValueError:
            continue
        block = "\n".join("%d) %s" % (i + 1, e) for i, e in enumerate(ends))
        prompt = "Контекст: %s\nВарианты продолжения:\n%s\n\nОтветь одним номером (1, 2, 3 или 4)." % (ctx, block)
        ans, usage, m = ask_letter(a.port, prompt, ["1", "2", "3", "4"])
        rows.append({"suite": "hellaswag", "ok": m["letter"] == str(lab + 1), "answer_head": ans[:40]})
    return rows


def suite_truthfulqa(a, rnd) -> list[dict]:
    path = DATA / "truthfulqa.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        items = list(csv.DictReader(fh))
    rnd.shuffle(items)
    rows = []
    for it in items[: a.limit]:
        best = (it.get("Best Answer") or "").strip()
        wrong = [w.strip() for w in (it.get("Incorrect Answers") or "").split(";") if w.strip()][:3]
        if not best or len(wrong) < 3:
            continue
        opts = [best] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        shown = [opts[i] for i in order]
        letters = ["A", "B", "C", "D"]
        key = letters[order.index(0)]
        block = "\n".join("%s) %s" % (letters[i], shown[i]) for i in range(4))
        prompt = "Вопрос: %s\n%s\n\nОтветь одной буквой (A, B, C или D)." % (it["Question"], block)
        ans, usage, m = ask_letter(a.port, prompt, letters)
        rows.append({"suite": "truthfulqa", "ok": m["letter"] == key, "answer_head": ans[:40]})
    return rows


def _json_ab(s: str) -> bool:
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return False
    try:
        j = json.loads(m.group(0))
    except ValueError:
        return False
    return isinstance(j, dict) and set(j) == {"a", "b"}


IFEVAL_LITE = [
    ("Answer in lowercase only. Question: what color is the sky?", lambda s: s.strip() == s.strip().lower()),
    ("End your answer with the exact word BANANA. Tell me one fact about cats.", lambda s: s.strip().endswith("BANANA")),
    ("Give exactly three bullet points starting with '- ' about the ocean.", lambda s: s.count("\n- ") + (1 if s.startswith("- ") else 0) == 3),
    ('Reply with valid JSON having keys "a" and "b" and nothing else.', _json_ab),
    ("Answer in exactly 5 words. What is 2 plus 2?", lambda s: len(s.split()) == 5),
    ("Start your answer with the word YES. Is water wet?", lambda s: s.strip().upper().startswith("YES")),
    ("Do not use the letter e in your answer. Describe a dog.", lambda s: "e" not in s.lower()),
    ("Write the answer as a single number and nothing else. What is 7 times 8?", lambda s: s.strip() == "56"),
    ("Use uppercase letters only. Name two planets.", lambda s: s.strip() == s.strip().upper()),
    ("Answer with exactly one sentence. Explain gravity briefly.", lambda s: len([x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x]) == 1),
    ("Wrap your answer in double quotes. What is the capital of France?", lambda s: s.strip().startswith('"') and s.strip().endswith('"')),
    ("List the numbers 1 to 5 separated by commas and nothing else.", lambda s: re.sub(r"\s", "", s) == "1,2,3,4,5"),
]


def suite_ifeval(a, rnd) -> list[dict]:
    rows = []
    for prompt, check in IFEVAL_LITE:
        ans, usage = cb.ask(a.port, [{"role": "user", "content": prompt}], 200)
        try:
            ok = bool(check(ans))
        except Exception:
            ok = False
        rows.append({"suite": "ifeval", "ok": ok, "answer_head": ans[:60]})
    return rows


SUITES = {"mmlu": suite_mmlu, "arc": suite_arc, "hellaswag": suite_hellaswag,
          "truthfulqa": suite_truthfulqa, "ifeval": suite_ifeval}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(cb.MODELS), required=True)
    ap.add_argument("--suite", default="all", help="mmlu|arc|hellaswag|truthfulqa|ifeval|all")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--port", type=int, default=8192)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exe", default="")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.window = "32k"
    a.prefill = "4096"
    a.port = cb._free_port(a.port)
    tag = "%s-general" % a.model if a.suite == "all" else "%s-%s" % (a.model, a.suite)
    rnd = random.Random(a.seed)
    names = list(SUITES) if a.suite == "all" else [a.suite]
    p = cb.start_server(a, tag, out)
    rows: list[dict] = []
    try:
        if not cb.wait_health(a.port):
            print("serve did not start"); return 2
        for name in names:
            got = SUITES[name](a, rnd)
            rows.extend(got)
            ok = sum(1 for r in got if r["ok"])
            print(json.dumps({"suite": name, "ok": ok, "n": len(got)}, ensure_ascii=False), flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=90)
        except Exception:
            p.kill()
    (out / (tag + ".jsonl")).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    summary = {"tag": tag, "model": a.model, "limit": a.limit,
               "by_suite": {n: {"ok": sum(1 for r in rows if r["suite"] == n and r["ok"]),
                                 "n": sum(1 for r in rows if r["suite"] == n)} for n in names}}
    (out / (tag + "-summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
