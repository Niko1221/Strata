#!/usr/bin/env python
"""ctx_bench.py - the one bench for context windows (32k / 160k / 200k) on the Strata serve.

Suites:
  full   - ONE request whose prompt fills the window (~90 % of ctx) with real corpus text, needle in the middle.
  needle - the corpus + a needle at the middle and at the end, one question (hit_full / hit_number).
  agent  - 5..10 turns of agent work: the first prompt (55 % of ctx; --base-frac 0.9 for a full-load agent run since
           tool_results grow the context on top) carries a needle, every tool_result is a
           real text slice carrying its own mini-needle; each turn asks for the code it saw.

Everything is real data: the prompt is built from the repository's own markdown corpus (engine/docs, README),
never from generated filler. Metrics come from the engine's own line
("prompt N tokens = X reused + Y read in ms (pp tok/s), G generated in ms (tg tok/s)") plus usage from the API.

  python -X utf8 ctx_bench.py --model abiray --window 200k --suite agent --steps 5 --out DIR
  python -X utf8 ctx_bench.py --model huihui --window 160k --suite needle --out DIR
  python -X utf8 ctx_bench.py --selftest

Models: abiray, heretic (qwen4exp_q4_lite), kat, huihui (qwen35moe). --exe overrides the engine binary.
Outputs: <tag>.jsonl (per request), <tag>-summary.json, <tag>-serve.log, <tag>-engine.log.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

CUDA = pathlib.Path(r"F:/CUDA/cuda-13.3/bin")
ROOT = pathlib.Path(r"C:/Projects/Strata-3060Ti/engine")
TERMINAL = ROOT / "terminal"

MODELS = {
    "abiray": {"engine": "qwen4", "pack": r"D:/Strata/packs/qwen4-abiray-iq4",
               "trunk": r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
               "ple": r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf", "arch": "qwen4exp_q4_lite"},
    "heretic": {"engine": "qwen4", "pack": r"D:/Strata/packs/qwen4-heretic-iq4",
                "trunk": r"C:/qwen4/trunk-heretic-iq4.gguf",
                "ple": r"D:/Strata/models/mondk/Qwen4-35B-A3B-Heretic-IQ4_XS.gguf", "arch": "qwen4exp_q4_lite"},
    "kat": {"engine": "q36", "native": r"D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
            "arch": "qwen35moe", "super_chunk": "4"},
    "huihui": {"engine": "q36", "native": r"D:/Strata/models/Huihui/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated.i1-IQ4_XS.gguf",
               "arch": "qwen35moe", "super_chunk": "8"},
}
QWEN4_EXE = r"G:/tmp/build-q4lite-merge028/strata.exe"
Q36_EXE = r"G:/tmp/build-f73230/strata-q36.exe"
Q36_TOKENIZER = r"D:/Strata/packs/qwen36-iq4xs/tokenizer"
QWEN4_TOKENIZER = r"C:/Projects/Strata-3060Ti/tmp/qt4-tokenizer"
CORPUS_DIRS = [ROOT / "docs", ROOT / "README.md", ROOT / "LOCAL.ru.md", ROOT / "LOCAL.en.md"]
CHARS_PER_TOKEN = 2.6

WINDOWS = {"32k": 32768, "160k": 163840, "200k": 204800}

NEEDLE_WORDS = ["северный", "янтарный", "тихий", "медный", "стеклянный", "крылатый", "солнечный", "каменный"]
LINE = re.compile(r"prompt\s+(\d+)\s+tokens.*?read in\s+\d+\s*ms\s*\(([\d.]+)\s*tok/s\).*?(\d+)\s+generated in\s+\d+\s*ms\s*\(([\d.]+)\s*tok/s\)")


# ---------------------------------------------------------------- corpus / needle
def load_corpus(target_chars: int, seed: int = 7) -> str:
    """Real markdown of this repository, concatenated until target_chars (file headers kept as anchors)."""
    files: list[pathlib.Path] = []
    for d in CORPUS_DIRS:
        if d.is_file():
            files.append(d)
        elif d.is_dir():
            files.extend(sorted(d.rglob("*.md")))
    files = [f for f in files if f.stat().st_size > 2000]
    rnd = random.Random(seed)
    rnd.shuffle(files)
    out: list[str] = []
    size = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        head = "\n\n=== FILE %s ===\n" % f.relative_to(ROOT).as_posix()
        out.append(head)
        out.append(text)
        size += len(head) + len(text)
        if size >= target_chars + 20000:
            break
    body = "".join(out)
    return body[: target_chars + 20000]


def make_needle(rnd: random.Random) -> dict:
    code = " ".join(rnd.choice(NEEDLE_WORDS) for _ in range(3))
    num = rnd.randint(10000, 99999)
    text = ("\n\n[РЕГИСТР ЗАДАЧИ] Код задачи: %s. Номер в реестре: %d. Запомни этот код и номер.\n\n"
            % (code, num))
    return {"code": code, "number": num, "text": text}


def insert_at(text: str, insert: str, frac: float) -> str:
    pos = int(len(text) * frac)
    cut = text.rfind("\n", 0, pos)
    pos = cut if cut > 0 else pos
    return text[:pos] + insert + text[pos:]


def needle_question(n: dict) -> str:
    return ("Из текста выше: какой код задачи в реестре и какой номер в реестре? "
            "Ответь ровно: КОД | НОМЕР. Ожидаемый формат: три слова и число.")


def hit(answer: str, n: dict) -> dict:
    low = answer.lower().replace("ё", "е")
    return {"hit_full": n["code"].lower().replace("ё", "е") in low and str(n["number"]) in answer,
            "hit_number": str(n["number"]) in answer}


# ---------------------------------------------------------------- server
def _free_port(start: int) -> int:
    for port in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


def wait_health(port: int, secs: int = 1800) -> bool:
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def start_server(a, tag: str, out: pathlib.Path) -> subprocess.Popen:
    m = MODELS[a.model]
    log = (out / (tag + "-engine.log")).resolve()
    if m["engine"] == "qwen4":
        exe = a.exe or QWEN4_EXE
        kv = "fp16" if a.window == "32k" else "q4_0"
        args = ["--pack", m["pack"], "--native", m["trunk"], "--native-dense-gguf", m["trunk"], "--ple-gguf", m["ple"],
                "--expert-profile", r"C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin", "--expert-cache", "auto",
                "--spec", "2", "--prefill", os.environ.get("CTX_PREFILL", a.prefill), "--ple-io", "direct", "--max-context", str(WINDOWS[a.window]),
                "--kv", kv]
        if a.window != "32k":
            args += ["--vram-reserve-mib", "512"]
        cfg = {"exe": exe, "cwd": str(pathlib.Path(exe).parent), "args": args, "tokenizer": QWEN4_TOKENIZER,
               "model_name": tag, "arch": m["arch"], "lib_dirs": [str(pathlib.Path(exe).parent), str(CUDA)],
               "log": str(log), "port": a.port, "lazy_load": False, "min_free_vram_mib": 0}
    else:
        exe = a.exe or Q36_EXE
        args = ["--native", m["native"], "--max-context", str(WINDOWS[a.window]), "--chunk", "128", "--batch", "1",
                "--prefill", "2048", "--mtp", "0", "--draft-vocab", "8192", "--kv-type", "q4_0",
                "--vram-reserve-mib", "512", "--att-mb", "256"] + (["--super-chunk", os.environ["CTX_SUPER_CHUNK"]] if os.environ.get("CTX_SUPER_CHUNK") else [])
        if a.window != "32k":
            args += ["--no-graph"]
        cfg = {"exe": exe, "cwd": str(pathlib.Path(exe).parent), "args": args, "tokenizer": Q36_TOKENIZER,
               "model_name": tag, "arch": m["arch"], "lib_dirs": [str(pathlib.Path(exe).parent), str(CUDA)],
               "log": str(log), "port": a.port, "lazy_load": False, "min_free_vram_mib": 0,
               "env": {"STRATA_Q36_CKPT_N": str(getattr(a, "ckpt_n", 0))} if getattr(a, "ckpt_n", 0) > 0 else {}}
    cfgp = pathlib.Path(tempfile.gettempdir()) / ("ctxbench-%d.json" % a.port)
    cfgp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {**os.environ, "PATH": str(CUDA) + os.pathsep + os.environ.get("PATH", "")}
    env.update({str(k): str(v) for k, v in (cfg.get("env") or {}).items()})   # the q36 path reads its env from the process too
    return subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(cfgp),
                             "--port", str(a.port)], cwd=str(TERMINAL), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ask(port: int, messages: list, gen: int, timeout: int = 3600) -> tuple[str, dict]:
    body = {"messages": messages, "max_tokens": gen, "temperature": 0, "thinking": False,
            "stop": ["<|im_end|>", "<|im_start|>"]}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:600].decode("utf-8", "replace")))
    _m = ((j.get("choices") or [{}])[0].get("message") or {})
    text = (_m.get("content") or _m.get("reasoning_content") or "")
    return text, (j.get("usage") or {})


def engine_lines(log: pathlib.Path) -> list[tuple[float, float, int, int]]:
    if not log.is_file():
        return []
    rows = []
    for m in LINE.finditer(log.read_text(encoding="utf-8", errors="replace")):
        rows.append((float(m.group(2)), float(m.group(4)), int(m.group(1)), int(m.group(3))))
    return rows


# ---------------------------------------------------------------- suites
def suite_full(a, corpus: str, rnd: random.Random) -> list[dict]:
    n = make_needle(rnd)
    prompt = insert_at(corpus, n["text"], 0.5) + "\n\n" + needle_question(n)
    t0 = time.time()
    for _try in range(4):
        try:
            ans, usage = ask(a.port, [{"role": "user", "content": prompt}], a.gen)
            break
        except RuntimeError as _e:
            if "leaves no room" not in str(_e) or _try == 3:
                raise
            corpus = corpus[: int(len(corpus) * 0.85)]   # tokenizer ratio varies: shrink and retry
            prompt = insert_at(corpus, n["text"], 0.5) + chr(10)+chr(10) + needle_question(n)
    h = hit(ans, n)
    return [{"suite": "full", "window": a.window, "needle": n["code"], "number": n["number"],
             "latency_s": round(time.time() - t0, 1), "completion_tokens": usage.get("completion_tokens"),
             "answer_head": ans[:120], **h}]


def suite_needle(a, corpus: str, rnd: random.Random) -> list[dict]:
    rows = []
    for frac in (getattr(a, "needle_fracs", None) or (0.5, 0.75, 0.93, 0.98)):
        label = "%d%%" % round(frac * 100)
        n = make_needle(rnd)
        prompt = insert_at(corpus, n["text"], frac) + "\n\n" + needle_question(n)
        t0 = time.time()
        ans, usage = ask(a.port, [{"role": "user", "content": prompt}], 256)
        rows.append({"suite": "needle", "window": a.window, "position": label, "needle": n["code"],
                     "number": n["number"], "latency_s": round(time.time() - t0, 1),
                     "completion_tokens": usage.get("completion_tokens"), "answer_head": ans[:120], **hit(ans, n)})
        _p = (pathlib.Path(a.out or ".") / (a.tag + ".jsonl")) if getattr(a, "tag", "") else None
        if _p is not None:
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(chr(10).join(json.dumps(r, ensure_ascii=False) for r in rows) + chr(10), encoding="utf-8")
    return rows


def suite_agent(a, corpus: str, rnd: random.Random) -> list[dict]:
    base_n = make_needle(rnd)
    base = insert_at(corpus, base_n["text"], 0.6)
    task = ("Ты — инженерный агент. Выше — документы репозитория. Задачи пойдут по шагам, каждый шаг несёт результат "
            "инструмента. Отвечай кратко. Начни с ответа на вопрос.")
    messages = [{"role": "system", "content": task},
                {"role": "user", "content": base + "\n\n" + needle_question(base_n)}]
    rows = []
    prev_prompt = 0
    for turn in range(a.steps):
        need = base_n if turn == 0 else make_needle(rnd)
        t0 = time.time()
        ans, usage = ask(a.port, messages, a.gen)
        pt = int(usage.get("prompt_tokens") or 0)
        rows.append({"suite": "agent", "window": a.window, "turn": turn, "prompt_tokens": pt,
                     "new_prompt_tokens": pt - prev_prompt,
                     "cached_tokens": int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0),
                     "completion_tokens": usage.get("completion_tokens"),
                     "latency_s": round(time.time() - t0, 1), "answer_head": ans[:100],
                     "needle": need["code"], "number": need["number"], **hit(ans, need)})
        prev_prompt = pt
        messages.append({"role": "assistant", "content": ans})
        if turn + 1 < a.steps:
            n = make_needle(rnd)
            slice_start = rnd.randrange(0, max(1, len(corpus) - 8000))
            piece = corpus[slice_start:slice_start + int(2500 * CHARS_PER_TOKEN)]
            tool = ("<tool_result name=\"read_file\" id=\"t%d\">\n%s\n%s</tool_result>\n\n"
                    % (turn + 1, piece, n["text"]))
            messages.append({"role": "user", "content": tool + needle_question(n)})
    return rows


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--window", choices=sorted(WINDOWS), default="32k")
    ap.add_argument("--suite", choices=("full", "needle", "agent"), default="full")
    ap.add_argument("--steps", type=int, default=5, help="agent turns (5..10)")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--prompt-tokens", type=int, default=0, help="override the corpus target (tokens)")
    ap.add_argument("--base-frac", type=float, default=0.0,
                    help="agent suite: share of the window the base prompt fills (default 0.55; 0.9 = full-load agent)")
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--exe", default="")
    ap.add_argument("--prefill", default="4096")
    ap.add_argument("--ckpt-n", type=int, default=8, help="q36 GDN checkpoint ring depth (0 = off); needs a build with the R2 port")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--needle-fracs", default="", help="comma list of needle positions, e.g. 0.5,0.75,0.93,0.98")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.needle_fracs:
        a.needle_fracs = tuple(float(x) for x in a.needle_fracs.split(",") if x.strip())
    if a.selftest:
        corpus = load_corpus(30000)
        assert "=== FILE " in corpus and len(corpus) > 30000
        rnd = random.Random(1)
        n = make_needle(rnd)
        text = insert_at(corpus, n["text"], 0.5)
        assert n["code"] in text and str(n["number"]) in text
        assert hit("КОД: %s, номер %d" % (n["code"], n["number"]), n)["hit_full"]
        assert not hit("не знаю", n)["hit_full"]
        fake = "strata serve: prompt 12345 tokens = 0 reused + 12345 read in 10000 ms (1234.5 tok/s), 256 generated in 4000 ms (64.0 tok/s), drafts accepted 1 of 2"
        m = LINE.search(fake)
        assert m and m.group(2) == "1234.5" and m.group(4) == "64.0"
        print("selftest ok: corpus %d chars, needle=%s/%d, log parse ok" % (len(corpus), n["code"], n["number"]))
        return 0

    if not a.model:
        ap.error("--model is required outside --selftest")
    assert 5 <= a.steps <= 10, "--steps must be 5..10"
    out = pathlib.Path(a.out or (ROOT / "tmp" / "ctx-bench"))
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or ("%s-%s-%s" % (a.model, a.window, a.suite))
    a.port = _free_port(a.port)
    rnd = random.Random(a.seed)
    ctx = WINDOWS[a.window]
    frac = a.base_frac if a.base_frac > 0 else (0.55 if a.suite == "agent" else 0.9)
    target_tokens = a.prompt_tokens or min(int(ctx * frac), ctx - a.gen - 6144)
    corpus = load_corpus(int(target_tokens * CHARS_PER_TOKEN), seed=a.seed)

    p = start_server(a, tag, out)
    rows: list[dict] = []
    try:
        if not wait_health(a.port):
            print("serve did not start (see %s-engine.log)" % tag)
            return 2
        t0 = time.time()
        rows = {"full": suite_full, "needle": suite_needle, "agent": suite_agent}[a.suite](a, corpus, rnd)
        wall = round(time.time() - t0, 1)
    finally:
        p.terminate()
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
        time.sleep(2)

    lines = engine_lines(out / (tag + "-engine.log"))
    for i, row in enumerate(rows):
        if i < len(lines):
            row.update({"pp_tok_s": lines[i][0], "tg_tok_s": lines[i][1], "engine_prompt_tokens": lines[i][2],
                        "engine_completion_tokens": lines[i][3]})
    (out / (tag + ".jsonl")).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                        encoding="utf-8")
    pp = [r["pp_tok_s"] for r in rows if r.get("pp_tok_s")]
    tg = [r["tg_tok_s"] for r in rows if r.get("tg_tok_s")]
    summary = {"tag": tag, "model": a.model, "window": a.window, "suite": a.suite, "steps": a.steps,
               "corpus_chars": len(corpus), "wall_s": wall,
               "pp_median": round(sorted(pp)[len(pp) // 2], 1) if pp else None,
               "tg_median": round(sorted(tg)[len(tg) // 2], 1) if tg else None,
               "hits": sum(1 for r in rows if r.get("hit_full")), "requests": len(rows)}
    (out / (tag + "-summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
