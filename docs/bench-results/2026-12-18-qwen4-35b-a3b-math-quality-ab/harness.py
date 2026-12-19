#!/usr/bin/env python3
"""Math-answer A/B across installed q4_lite engines (for issue #10127).

Runs the prompts of prompts.json with temperature 0 against the engines that
`strata components use` can switch to (family shape:q4_lite), in two modes:

  default        the run config as it is;
  deterministic  a copy of the config with "env": {"STRATA_DETERMINISTIC": "1"}
                 (docs/DETERMINISTIC.md: fixed expert placement and verify
                 window sizes, so the same prompt gives the same answer).

A fresh `serve/server.py --engine strata --config <cfg> --port <port>` is
started for every (engine, mode) session. The request cap also caps thinking:
Strata closes the thinking phase at max_tokens - max(512, max_tokens/4) and
keeps the rest for the answer (serve/server.py, answer_room), so keep
--max-tokens large (default 49152). With max_tokens 12288 the budget is 9216
tokens; the chip-counting prompt needs about 16,600 reasoning tokens to reach
the right answer, and the truncation produced a wrong "002" on both 0.1.77
and 0.1.83 (see README.md "Thinking budget").

Standard library only. Run it with the Terminal's Python from the repository
root (or pass --terminal / --config):

    terminal/.venv/bin/python docs/bench-results/2026-12-18-qwen4-35b-a3b-math-quality-ab/harness.py \
        --config terminal/strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json \
        --engines 0.1.83 0.1.77 --out /tmp/quality-ab

It writes <out>/results.json with every request (answer, expected, correct,
token counts, finish_reason, answer tail). It switches the installed engine
(`strata components use <v> --family shape:q4_lite`); the last engine used is
left active and the server is stopped at the end of each session.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS = Path(__file__).with_name("prompts.json")
FAMILY = "shape:q4_lite"


def log(out_dir: Path, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(out_dir / "harness.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def find_terminal(start: Path) -> Path:
    """The Terminal folder: the nearest ancestor that holds strata.py and serve/server.py."""
    p = Path(start).resolve()
    for _ in range(8):
        for cand in (p / "terminal", p, p.parent):
            if (cand / "strata.py").is_file() and (cand / "serve" / "server.py").is_file():
                return cand
        p = p.parent
    raise SystemExit("pass --terminal PATH (the folder with strata.py and serve/server.py)")


def terminal_python(terminal: Path) -> str:
    venv = terminal / ".venv" / "bin" / "python"
    if venv.is_file():
        return str(venv)
    win = terminal / ".venv" / "Scripts" / "python.exe"
    return str(win) if win.is_file() else sys.executable


def http_json(base: str, path: str, body: dict | None = None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def wait_ready(base: str, proc, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if http_json(base, "/health", timeout=3).get("loaded") is True:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def server_stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def engine_use(terminal: Path, py: str, version: str, out_dir: Path) -> None:
    r = subprocess.run([py, "strata.py", "components", "use", version, "--family", FAMILY],
                       cwd=str(terminal), capture_output=True, text=True, timeout=300)
    out = (r.stdout + r.stderr).strip()
    last = out.splitlines()[-1] if out else ""
    log(out_dir, f"components use {version}: rc={r.returncode} :: {last}")
    if r.returncode != 0:
        raise SystemExit(f"components use {version} failed: {out}")


def grade(item: dict, content: str):
    """The final answer of an item: its last 3-digit number (P1) or its last ANSWER: line."""
    text = content or ""
    if item.get("kind") == "three_digits":
        m = re.findall(r"\b(\d{3})\b", text)
        got = int(m[-1]) if m else None
    else:
        m = re.findall(r"ANSWER\s*[:=]?\s*\*{0,2}\s*\$?\s*(-?\d+)", text, re.I)
        if not m:
            m = re.findall(r"(-?\d+)(?!.*-?\d)", text, re.S)
        got = int(m[-1]) if m else None
    return got, (got == item.get("expected"))


def ask(base: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    t0 = time.time()
    r = http_json(base, "/v1/chat/completions", body, timeout=timeout)
    ch = r["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    usage = r.get("usage") or {}
    return {"content": content, "finish_reason": ch.get("finish_reason"), "usage": usage,
            "seconds": round(time.time() - t0, 1)}


def _save(out_dir: Path, results: dict) -> None:
    tmp = out_dir / "results.json.tmp"
    tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_dir / "results.json")


def run_session(args, terminal: Path, py: str, cfg: Path, engine: str, mode: str, plan, prompts, results, out_dir: Path):
    base = f"http://127.0.0.1:{args.port}"
    logf = open(out_dir / f"server-{engine}-{mode}.log", "w", encoding="utf-8")
    proc = subprocess.Popen([py, "serve/server.py", "--engine", "strata", "--config", str(cfg), "--port", str(args.port)],
                            cwd=str(terminal), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    ok = wait_ready(base, proc, args.ready_timeout)
    sess = {"engine": engine, "mode": mode, "max_tokens": args.max_tokens, "ready": ok,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "requests": []}
    results["sessions"].append(sess)
    log(out_dir, f"server {engine} {mode}: ready={ok} pid={proc.pid}")
    if not ok:
        server_stop(proc)
        return
    by_id = {p["id"]: p for p in prompts}
    try:
        for pid, rep in plan:
            item = by_id[pid]
            try:
                a = ask(base, item["prompt"], args.max_tokens, args.timeout)
            except Exception as exc:                      # one failed request does not end the run
                log(out_dir, f"{engine} {mode} {pid} rep{rep}: ERROR {exc}")
                sess["requests"].append({"id": pid, "rep": rep, "error": str(exc)})
                _save(out_dir, results)
                continue
            got, correct = grade(item, a["content"])
            u = a["usage"]
            row = {"id": pid, "rep": rep, "expected": item.get("expected"), "answer": got, "correct": correct,
                   "finish_reason": a["finish_reason"], "seconds": a["seconds"],
                   "completion_tokens": u.get("completion_tokens"),
                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "tail": a["content"][-200:].replace("\n", " ")}
            sess["requests"].append(row)
            _save(out_dir, results)
            log(out_dir, f"{engine} {mode} {pid} rep{rep}: answer={got} expected={item.get('expected')} "
                         f"correct={correct} finish={a['finish_reason']} {a['seconds']}s "
                         f"completion={row['completion_tokens']} reasoning={row['reasoning_tokens']}")
    finally:
        server_stop(proc)
        sess["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")


def plan_for(prompts, mode: str) -> list:
    """Every prompt once (rep 1), then the first prompt repeated: 3 runs in default mode, 2 deterministic."""
    plan = [(p["id"], 1) for p in prompts]
    first = prompts[0]["id"]
    plan.append((first, 2))
    if mode == "default":
        plan.append((first, 3))
    return plan



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Math-answer A/B across installed q4_lite engines (issue #10127).")
    ap.add_argument("--config", required=True, help="the model's run config (strata-*.json)")
    ap.add_argument("--engines", nargs="+", required=True, help="engine versions to compare, e.g. 0.1.83 0.1.77")
    ap.add_argument("--modes", nargs="+", default=["default", "deterministic"], choices=("default", "deterministic"))
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="prompts.json (id, prompt, expected, kind)")
    ap.add_argument("--max-tokens", type=int, default=49152,
                    help="request cap; thinking budget = cap - max(512, cap/4) (default 49152 -> 36864)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per request")
    ap.add_argument("--ready-timeout", type=float, default=900.0, help="seconds to wait for model load")
    ap.add_argument("--terminal", default=None, help="Terminal folder (default: nearest ancestor with strata.py)")
    ap.add_argument("--out", required=True, help="output folder (results.json, harness.log, server-*.log)")
    a = ap.parse_args(argv)

    terminal = Path(a.terminal).resolve() if a.terminal else find_terminal(Path.cwd())
    py = terminal_python(terminal)
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
    cfg_default = Path(a.config).resolve()
    cfg_det = out_dir / (cfg_default.stem + "-deterministic.json")
    cfg = json.loads(cfg_default.read_text(encoding="utf-8-sig"))
    cfg["env"] = {**(cfg.get("env") or {}), "STRATA_DETERMINISTIC": "1"}
    cfg_det.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    results = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": str(cfg_default),
               "prompts": [{k: v for k, v in p.items() if k != "prompt"} for p in prompts], "sessions": []}
    _save(out_dir, results)
    log(out_dir, f"engines={a.engines} modes={a.modes} max_tokens={a.max_tokens} terminal={terminal}")
    for engine in a.engines:
        for mode in a.modes:
            engine_use(terminal, py, engine, out_dir)
            run_session(a, terminal, py, cfg_det if mode == "deterministic" else cfg_default,
                        engine, mode, plan_for(prompts, mode), prompts, results, out_dir)
    results["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save(out_dir, results)
    log(out_dir, "DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

