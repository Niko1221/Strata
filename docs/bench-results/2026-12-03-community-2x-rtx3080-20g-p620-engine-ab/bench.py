#!/usr/bin/env python3
"""Strata engine A/B benchmark harness (component version comparison).

One invocation = one model x one engine version x one spec mode. It
  * takes an exclusive flock on ~/strata-bench/lock (one GPU job at a time),
  * stops the panel's own engines to free RAM/VRAM,
  * starts serve/server.py from the matching Control with the engine pinned,
  * waits for /health loaded:true,
  * runs the prefill / decode cases (repeat, median),
  * stops the server, restores everything, appends rows to results/.

Usage:
  python3 bench.py --model qwen4 --version old --spec on  --reps 2
  python3 bench.py --model hy4   --version new --spec off --cases decode,prefill_32k

Cases: prefill_2k, prefill_32k, prefill_120k, decode, decode_long32k
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request

HOME = pathlib.Path.home()
ROOT = HOME / "strata-bench"
COMP = HOME / ".local/share/strata/components"
PANEL = HOME / "strata-panel"
PANEL_URL = "http://127.0.0.1:2372"

CTRL = {
    "old": COMP / "control/0.1.70",
    "new": COMP / "control/0.1.72",
}
PY = {k: v / "python/bin/python3.12" for k, v in CTRL.items()}

# model key -> how to run it
MODELS = {
    "qwen4": {
        "label": "Qwen3.8-Flash-Next UD-Q4_K_XL (2x3080)",
        "kind": "qwen",
        "config": PANEL / "configs/qwen-q4-2369.json",
        "engine": {
            "old": COMP / "engine/0.1.69-linux-x86_64-cuda-cuda13/strata",
            "new": COMP / "engine/0.1.72-linux-x86_64-cuda-cuda13/strata",
        },
    },
    "qwen6": {
        "label": "Qwen3.8-Flash-Next UD-Q6_K_XL (2x3080)",
        "kind": "qwen",
        "config": PANEL / "configs/qwen-q6-2376.json",
        "engine": {
            "old": COMP / "engine/0.1.69-linux-x86_64-cuda-cuda13/strata",
            "new": COMP / "engine/0.1.72-linux-x86_64-cuda-cuda13/strata",
        },
    },
    "inkling": {
        "label": "Inkling-2-Mini SQ-20 (RTX 3080)",
        "kind": "shape",
        "shape": "inkling2",
        "config": PANEL / "configs/inkling-sq20-8093.json",
        "versions": {"old": "0.1.70", "new": "0.1.72"},
    },
    "hy4": {
        "label": "Hy4-Flash SQ-96 (2x3080)",
        "kind": "shape",
        "shape": "hy4",
        "config": PANEL / "configs/hy4-sq96-8091.json",
        "versions": {"old": "0.1.64", "new": "0.1.67"},
    },
}

CASES = {
    # name: (prompt target tokens, max_new tokens)
    "prefill_2k": (2000, 1),
    "prefill_32k": (32000, 1),
    "prefill_120k": (120000, 1),
    "decode": (200, 256),
    "decode_long32k": (32000, 128),
}

SEED = (
    "混合专家模型（MoE）在推理时由路由器为每个 token 选择少数专家，"
    "专家权重通常常驻显存或通过专家缓存按需换入。缓存命中率直接决定解码速度，"
    "而预填充阶段更受限于注意力计算与显存带宽。长上下文场景下 KV 缓存占用线性增长，"
    "需要靠量化、分页或流式读回来控制显存压力。投机解码用一小层草稿模型连续猜若干 token，"
    "再由主模型一次校验，接受率越高端到端加速越明显。\n"
    "A mixture-of-experts model routes each token to a few experts. Expert weights either "
    "stay resident in VRAM or stream through a bounded cache; the hit rate drives decode "
    "throughput while prefill is bound by attention maths and memory bandwidth. Long contexts "
    "grow the key/value cache linearly, so quantisation, paging or streaming are used to keep "
    "VRAM in budget. Speculative decoding drafts several tokens with a small head and verifies "
    "them in one pass; the acceptance rate decides the real speed-up.\n"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def panel_action(eid: str, action: str) -> None:
    try:
        http_json(f"{PANEL_URL}/api/action", {"id": eid, "action": action}, timeout=90)
    except Exception:
        pass


def port_open(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_port_closed(port: int, timeout: float = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not port_open(port):
            return True
        time.sleep(1)
    return not port_open(port)


def stop_panel_engines() -> None:
    for eid in ("qwen", "qwen6", "inkling", "hy4", "clover", "jev"):
        panel_action(eid, "stop")
    for port in (2369, 2376, 8093, 8091):
        wait_port_closed(port, timeout=60)


# ----------------------------------------------------------------- shape pinning
def shape_engine_root(shape: str) -> pathlib.Path:
    return COMP / "shapes" / shape / "engine"


def shape_installed(shape: str) -> list[pathlib.Path]:
    root = shape_engine_root(shape)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def pin_shape(shape: str, version: str) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Hide every other version package; returns the renames to undo."""
    moved = []
    for pkg in shape_installed(shape):
        if pkg.name.startswith(version + "-"):
            continue
        # leading dot: engine_component.scan() skips dot directories, and the version it
        # trusts comes from the package manifest, not the folder name
        dst = pkg.with_name("." + pkg.name + ".benching")
        if dst.exists():
            raise SystemExit(f"refusing: {dst} already exists (a previous run did not restore)")
        pkg.rename(dst)
        moved.append((pkg, dst))
    return moved


def unpin_shape(moved: list[tuple[pathlib.Path, pathlib.Path]]) -> None:
    for src, dst in reversed(moved):
        if dst.exists() and not src.exists():
            dst.rename(src)


# ----------------------------------------------------------------- config build
def drop_flag(args: list[str], flag: str) -> list[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 1
            # a value follows unless the next token is another flag
            if i < len(args) and not str(args[i]).startswith("--"):
                i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def build_config(model: dict, version: str, spec: str, port: int, run_dir: pathlib.Path,
                 overrides: list[str] | None = None, drops: list[str] | None = None) -> pathlib.Path:
    cfg = json.loads(pathlib.Path(model["config"]).read_text())
    args = [str(a) for a in cfg.get("args", [])]
    # vision off: it only costs VRAM, never touches text timings
    args = drop_flag(args, "--vision")
    cfg.pop("vision", None)
    if spec == "off":
        for flag in ("--spec", "--spec-min-p", "--mtp", "--mtp-hnorm", "--mtp-safe"):
            args = drop_flag(args, flag)
    for flag in (drops or []):
        args = drop_flag(args, flag)
    for pair in (overrides or []):
        key, _, val = pair.partition("=")
        args = drop_flag(args, key)
        if val != "":
            args = args + [key, val]
    cfg["args"] = args
    cfg["cwd"] = str(CTRL[version])
    cfg["port"] = port
    cfg["host"] = "127.0.0.1"
    cfg["log"] = str(run_dir / f"engine-{model['kind']}-{version}-{spec}.log")
    cfg["open_browser"] = False
    if model["kind"] == "qwen":
        cfg["exe"] = str(model["engine"][version])
    path = run_dir / f"run-{version}-{spec}-{port}.json"
    path.write_text(json.dumps(cfg, indent=1))
    return path


# ----------------------------------------------------------------- prompt build
def build_prompt(target_tokens: int) -> str:
    # ~3.2 chars per token for this mixed zh/en seed; the real count is read back
    chars = int(target_tokens * 3.2)
    reps = max(1, chars // len(SEED))
    return SEED * reps


# ----------------------------------------------------------------- server
class Server:
    def __init__(self, cfg_path: pathlib.Path, version: str, port: int, run_dir: pathlib.Path, extra_env=None):
        self.cfg, self.version, self.port = cfg_path, version, port
        self.extra_env = extra_env or {}
        self.log_path = run_dir / f"serve-{version}-{port}.log"
        self.proc = None
        self.logfh = None

    def start(self, timeout: float = 900) -> None:
        self.logfh = open(self.log_path, "w", encoding="utf-8")
        env = os.environ.copy()
        try:
            env.update(json.loads(self.cfg.read_text()).get("env") or {})
        except Exception:
            pass
        env.setdefault("STRATA_ARENA_RAM_WAIT_S", "600")
        env.update(self.extra_env)
        cmd = [str(PY[self.version]), "serve/server.py", "--engine", "strata",
               "--config", str(self.cfg), "--port", str(self.port), "--host", "127.0.0.1"]
        self.proc = subprocess.Popen(cmd, cwd=str(CTRL[self.version]), stdout=self.logfh,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, env=env)
        t0 = time.time()
        next_note = 0
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early (rc={self.proc.returncode}):\n{self._tail()}")
            try:
                health = http_json(f"http://127.0.0.1:{self.port}/health", timeout=3)
                if health.get("loaded") is True:
                    log(f"ready in {time.time() - t0:.0f}s  (ctx {health.get('max_context')})")
                    return
            except Exception:
                pass
            if time.time() - t0 > next_note:
                log(f"loading… {time.time() - t0:.0f}s")
                next_note += 60
            time.sleep(2)
        raise RuntimeError(f"not ready after {timeout}s:\n{self._tail()}")

    def _tail(self, n: int = 40) -> str:
        try:
            lines = self.log_path.read_text(errors="ignore").splitlines()
            return "\n".join(lines[-n:])
        except Exception:
            return "(no log)"

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(90):
                if self.proc.poll() is not None:
                    break
                time.sleep(1)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=30)
        if self.logfh:
            self.logfh.close()
        wait_port_closed(self.port, timeout=60)


# ----------------------------------------------------------------- measuring
def chat(port: int, prompt: str, max_tokens: int, model_name: str, timeout: float = 1800) -> tuple[dict, float]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": False,
    }
    t0 = time.time()
    d = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=timeout)
    return d, time.time() - t0


def run_cases(model: dict, version: str, spec: str, port: int, case_names: list[str], reps: int,
              run_dir: pathlib.Path, tag: str) -> list[dict]:
    rows = []
    prompt_cache: dict[int, str] = {}
    model_id = json.loads(pathlib.Path(model["config"]).read_text()).get("model_name")
    for name in case_names:
        target, max_new = CASES[name]
        base_prompt = prompt_cache.setdefault(target, build_prompt(target))
        for rep in range(reps):
            prompt = f"[bench {uuid.uuid4().hex}]\n" + base_prompt
            try:
                d, wall = chat(port, prompt, max_new, model_id)
                t = d.get("timings") or {}
                row = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "tag": tag, "model": model["label"], "model_key": None,
                    "version": version, "spec": spec, "case": name, "rep": rep,
                    "prompt_n": t.get("prompt_n"),
                    "prompt_ms": t.get("prompt_ms"),
                    "prefill_tps": round(t.get("prompt_per_second") or 0, 1),
                    "predicted_n": t.get("predicted_n"),
                    "predicted_ms": t.get("predicted_ms"),
                    "decode_tps": round(t.get("predicted_per_second") or 0, 1),
                    "draft_n": t.get("draft_n"),
                    "draft_acc": t.get("draft_n_accepted"),
                    "wall_s": round(wall, 2),
                    "usage": d.get("usage"),
                    "answer": ((d.get("choices") or [{}])[0].get("message", {}) or {}).get("content", "")[:200],
                }
            except Exception as exc:  # noqa: BLE001
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, "version": version,
                       "spec": spec, "case": name, "rep": rep, "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            log(f"{name}[{rep}] prompt_n={row.get('prompt_n')} prefill={row.get('prefill_tps')} tok/s "
                f"decode={row.get('decode_tps')} tok/s draft={row.get('draft_acc')}/{row.get('draft_n')} "
                f"wall={row.get('wall_s')}s {row.get('error', '')}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--version", required=True, choices=["old", "new"])
    ap.add_argument("--spec", default="on", choices=["on", "off"])
    ap.add_argument("--cases", default="prefill_2k,prefill_32k,decode,decode_long32k")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--port", type=int, default=2451)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-stop-panel", action="store_true")
    ap.add_argument("--keep-running", action="store_true")
    ap.add_argument("--lock-timeout", type=int, default=2400)
    ap.add_argument("--set", action="append", default=[], metavar="FLAG=VALUE",
                    help="override an engine arg, e.g. --set --spec=6 (repeatable)")
    ap.add_argument("--drop", action="append", default=[], metavar="FLAG",
                    help="remove an engine arg, e.g. --drop --pipeline-windows (repeatable)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment for the server, e.g. --env STRATA_MTP_STAGE0=1")
    a = ap.parse_args()

    model = MODELS[a.model]
    case_names = [c.strip() for c in a.cases.split(",") if c.strip()]
    for c in case_names:
        if c not in CASES:
            return print(f"unknown case {c}; known: {sorted(CASES)}") or 2

    ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "logs" / f"{a.model}-{a.version}-spec{a.spec}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.model}-{a.version}-spec{a.spec}"

    lock_fh = open(ROOT / "lock", "w")
    log("waiting for the GPU lock…")
    acquired, t0 = False, time.time()
    while time.time() - t0 < a.lock_timeout:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            break
        except BlockingIOError:
            time.sleep(10)
    if not acquired:
        return print(f"gave up waiting for the lock after {a.lock_timeout}s") or 3
    log(f"lock held; run_dir={run_dir}")
    moved: list[tuple[pathlib.Path, pathlib.Path]] = []
    srv = None
    try:
        if not a.no_stop_panel:
            log("stopping panel engines…")
            stop_panel_engines()
        if model["kind"] == "shape":
            log(f"pinning {model['shape']} engine to {model['versions'][a.version]}")
            moved = pin_shape(model["shape"], model["versions"][a.version])
        cfg_path = build_config(model, a.version, a.spec, a.port, run_dir, a.set, a.drop)
        extra_env = dict(pair.split("=", 1) for pair in a.env)
        if extra_env:
            log(f"extra env: {extra_env}")
        srv = Server(cfg_path, a.version, a.port, run_dir, extra_env)
        srv.start()
        # one warm-up turn: the first request after load pays CUDA-graph capture and
        # first-touch costs that would otherwise land on prefill_2k
        try:
            mid = json.loads(pathlib.Path(model["config"]).read_text()).get("model_name")
            chat(a.port, "warm-up: say ok", 8, mid, timeout=600)
            log("warm-up done")
        except Exception as exc:  # noqa: BLE001
            log(f"warm-up failed (continuing): {type(exc).__name__}: {exc}")
        rows = run_cases(model, a.version, a.spec, a.port, case_names, a.reps, run_dir, tag)
        for r in rows:
            r["model_key"] = a.model
            r["engine"] = (model["versions"][a.version] if model["kind"] == "shape"
                           else model["engine"][a.version].parent.name)
        out = ROOT / "results" / f"{tag}.jsonl"
        with open(out, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"wrote {out}")
        summary = {}
        for r in rows:
            if "error" in r:
                continue
            summary.setdefault(r["case"], {"prefill": [], "decode": []})
            summary[r["case"]]["prefill"].append(r["prefill_tps"])
            summary[r["case"]]["decode"].append(r["decode_tps"])
        for case, v in summary.items():
            log(f"MEDIAN {case}: prefill {statistics.median(v['prefill']):.1f} tok/s, "
                f"decode {statistics.median(v['decode']):.1f} tok/s")
    finally:
        if srv and not a.keep_running:
            srv.stop()
        unpin_shape(moved)
        if a.keep_running and srv:
            log(f"kept running on port {a.port} (stop it yourself)")
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
        lock_fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
