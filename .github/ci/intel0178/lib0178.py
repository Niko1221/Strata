"""Shared helpers of the Intel Linux check: the engine's --serve line protocol client, prompts from the repo's docs, results lines.  No secrets are read or printed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def env_paths():
    repo = Path(os.environ["STRATA_SRC"]).resolve()
    cache = Path(os.environ["STRATA_CI_CACHE"]).resolve()
    res = Path(os.environ["STRATA_RESULTS"]).resolve()
    pkg = Path(os.environ["STRATA_PKG"]).resolve()
    res.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo / "terminal"))
    sys.path.insert(1, str(repo / "terminal" / "tools"))
    return repo, cache, res, pkg


def record(res: Path, name: str, status: str, **data) -> None:
    """One result line (JSON) in results.jsonl and one readable line on stdout."""
    row = {"name": name, "status": status, "t": time.strftime("%H:%M:%S"), **data}
    with open(res / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    short = {k: v for k, v in data.items() if not isinstance(v, (list, dict))}
    print(f"RESULT {status} {name} {json.dumps(short, sort_keys=True)}", flush=True)


class Engine:
    """`<exe> --serve ...`: GEN <max_new> [key=value ...] id,id,...  ->  [RESUME n] [PP ...] [IMG ...] T <id> ... DONE <generated> <prompt tokens> <prompt ms> <decode ms> <finish> <accepted> <offered> <reused> ..."""

    def __init__(self, exe: str, args: list[str], env_extra: dict | None = None, log: Path | None = None, ready_timeout: int = 900, cwd: str | None = None):
        self.cmd = [str(exe), *[str(a) for a in args]]
        env = dict(os.environ)
        env.update({"ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"})
        env.update(env_extra or {})
        self.log_path = log
        self.killed = None
        self.err = open(log, "wb") if log else subprocess.DEVNULL
        self.t_start = time.time()
        variant = os.environ.get("CI_ENGINE_VARIANT", "")          # diagnosis only: how the engine is started
        kw = {}
        if "cleanenv" in variant:
            env = {k: v for k, v in env.items() if k in ("PATH", "HOME", "LANG", "USER", "ONEAPI_DEVICE_SELECTOR") or k in (env_extra or {})}
        if "session" in variant:
            kw["start_new_session"] = True
        if "nofdclose" in variant:
            kw["close_fds"] = False
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, env=env, cwd=cwd, **kw)
        self._sleep_after_ready = 100 if "sleep" in variant else 0
        self.info = ""
        self.ready_s = None
        deadline = time.time() + ready_timeout
        self._dog = threading.Timer(ready_timeout, self._kill, args=("not READY in %d s" % ready_timeout,))       # a silent hang ends the child (our own process), not the job
        self._dog.daemon = True
        self._dog.start()
        for line in self.p.stdout:
            line = line.rstrip("\n")
            if line.startswith("INFO "):
                self.info = line
            if line.startswith("READY"):
                self.ready_s = time.time() - self.t_start
                self._dog.cancel()
                if self._sleep_after_ready:
                    time.sleep(self._sleep_after_ready)
                break
            if line.startswith("ERR"):
                self.close()
                raise RuntimeError("engine said " + line)
            if time.time() > deadline:
                self.close()
                raise RuntimeError("engine not ready in time")
        else:
            rc = self.p.wait()
            raise RuntimeError(f"engine exited before READY (rc={rc}); see {log}")

    def stderr_tail(self, n: int = 8) -> str:
        try:
            lines = Path(self.log_path).read_text(errors="replace").splitlines()[-n:] if self.log_path else []
        except OSError:
            lines = []
        return " | ".join(l.strip()[:160] for l in lines)

    def _kill(self, why: str) -> None:
        self.killed = why
        try:
            if self.p.poll() is None:
                self.p.kill()
        except Exception:  # noqa: BLE001
            pass

    def gen(self, ids: list[int], max_new: int, keys: str = "temperature=0", stop_after: int | None = None, timeout: int = 900) -> dict:
        line = f"GEN {max_new} {keys} {','.join(map(str, ids))}\n".replace("  ", " ")
        t0 = time.time()
        dog = threading.Timer(timeout, self._kill, args=("request over %d s" % timeout,))
        dog.daemon = True
        dog.start()
        self.p.stdin.write(line)
        self.p.stdin.flush()
        out = {"tokens": [], "resume": 0, "img": [], "pp": None, "done": None}
        sent_stop = False
        for ln in self.p.stdout:
            ln = ln.rstrip("\n")
            if ln.startswith("T "):
                out["tokens"].append(int(ln.split()[1]))
                if stop_after is not None and not sent_stop and len(out["tokens"]) >= stop_after:
                    self.p.stdin.write("STOP\n")
                    self.p.stdin.flush()
                    sent_stop = True
            elif ln.startswith("RESUME "):
                out["resume"] = int(ln.split()[1])
            elif ln.startswith("IMG "):
                out["img"].append(ln)
            elif ln.startswith("PP "):
                out["pp"] = ln
            elif ln.startswith("ERR"):
                out["err"] = ln
                break
            elif ln.startswith("DONE "):
                f = ln.split()
                d = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]), "finish": f[5]}
                if len(f) > 7:
                    d["accepted"], d["offered"] = int(f[6]), int(f[7])
                d["reused"] = int(f[8]) if len(f) > 8 else 0
                d["raw"] = ln
                read = max(1, d["prompt_tokens"] - d["reused"])
                d["prefill_tps"] = round(read / max(d["prompt_ms"], 1e-6) * 1000.0, 1) if d["prompt_ms"] > 0 else None
                d["decode_tps"] = round(max(d["generated"] - 1, 0) / max(d["decode_ms"], 1e-6) * 1000.0, 2) if d["decode_ms"] > 0 else None
                out["done"] = d
                break
            if time.time() - t0 > timeout:
                out["err"] = "timeout"
                break
        dog.cancel()
        if getattr(self, "killed", None) and "err" not in out and out["done"] is None:
            out["err"] = "killed: " + self.killed
        if "err" not in out and out["done"] is None:                # the engine closed its output without a DONE line: it ended; say how
            try:
                rc = self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                rc = None
            out["err"] = f"engine ended without DONE, exit code {rc}; stderr tail: " + self.stderr_tail()
        out["wall_s"] = round(time.time() - t0, 2)
        return out

    def close(self) -> int | None:
        rc = None
        try:
            if self.p.poll() is None:
                try:
                    self.p.stdin.write("QUIT\n")
                    self.p.stdin.flush()
                    self.p.stdin.close()
                except Exception:
                    pass
                try:
                    rc = self.p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.p.terminate()          # our own child only
                    try:
                        rc = self.p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        self.p.kill()
                        rc = self.p.wait()
            else:
                rc = self.p.returncode
        finally:
            if self.log_path and hasattr(self.err, "close"):
                self.err.close()
        return rc


def tokenizer(model_folder: Path):
    from strata_control import qwen4_family as F
    import strata_tokenizer as T
    return T.Tokenizer.from_hf(model_folder / "tokenizer" / "tokenizer.json", pre=F.TOKENIZER_PRE)


def doc_prompt(tok, repo: Path, n_tokens: int, question: str = "Summarize the text above in two sentences.", skip: int = 0) -> list[int]:
    """A prompt of n_tokens tokens: the repo's docs (the same text for every arm), cut to size, then a chat-formatted question."""
    head = tok.encode("<|im_start|>user\n", parse_special=True)
    tail = tok.encode("\n\n" + question + "<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
    text = ""
    for p in sorted((repo / "docs").glob("*.md")):
        try:
            text += p.read_text(encoding="utf-8", errors="replace") + "\n\n"
        except OSError:
            continue
        if len(text) > n_tokens * 8:
            break
    body = tok.encode(text)[skip:]
    keep = max(1, n_tokens - len(head) - len(tail))
    return head + body[:keep] + tail


def first_diff(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def gpu_facts() -> dict:
    """What the card says (sycl-ls and the kernel's i915/xe hang counters are not read here: only the engine's own INFO and sycl-ls)."""
    try:
        out = subprocess.run(["sycl-ls"], capture_output=True, text=True, timeout=60, env={**os.environ, "ONEAPI_DEVICE_SELECTOR": ""}).stdout
    except Exception as e:  # noqa: BLE001
        out = f"sycl-ls failed: {e}"
    return {"sycl_ls": [l for l in out.splitlines() if "level_zero" in l or "gpu" in l.lower()][:4]}
