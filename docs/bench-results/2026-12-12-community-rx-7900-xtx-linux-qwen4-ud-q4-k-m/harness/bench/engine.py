"""Start / stop a Strata server (serve/server.py + the strata engine) from a variant of the production config.

The production file /etc/strata/qwen4-35b-a3b.json is only ever READ. Every variant is written to
<run>/configs/<name>.json and started on 127.0.0.1:<ENGINE_PORT> with --no-api-key (loopback only).
"""
from __future__ import annotations

import copy
import json
import os
import re
import signal
import subprocess
import sys
import time

from . import common
from .client import Client

LOG_PATTERNS = {
    "expert_cache_hit_pct": re.compile(r"expert cache ([\d.]+)% hit"),
    "done_tok_s": re.compile(r"done: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)"),
    "kv": re.compile(r"\[kv\][^\n]*|kv[_ ]cache[^\n]*", re.I),
    "hipblaslt": re.compile(r"hipBLASLt[^\n]*", re.I),
    "warning": re.compile(r"^.*\b(WARN|WARNING|warning)\b.*$", re.M),
    "error": re.compile(r"^.*\b(ERROR|error|Traceback|REFUSED|refused|fault|abort)\b.*$", re.M),
    "batch_slots": re.compile(r"batch_slots=(\d+)"),
}


def load_prod_config() -> dict:
    if common.MOCK and not common.PROD_CONFIG.exists():
        return {"exe": "mock", "cwd": ".", "tokenizer": "mock",
                "args": ["--pack", "pack-trunk40", "--max-context", "262144", "--kv", "int8", "--mtp", "mtp-rt-blk40",
                         "--spec", "3", "--spec-min-p", "0.5", "--prefill", "4096", "--expert-cache", "auto",
                         "--vram-reserve-mib", "1024"],
                "vision": {"exe": "mock", "gpu": False}}
    return json.loads(common.PROD_CONFIG.read_text())


def _flag_index(args: list, flag: str) -> int:
    try:
        return args.index(flag)
    except ValueError:
        return -1


def get_arg(args: list, flag: str):
    i = _flag_index(args, flag)
    if i < 0:
        return None
    if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
        return args[i + 1]
    return True


def variant(base: dict, set_args: dict | None = None, remove: list | None = None, add_flags: list | None = None,
            env: dict | None = None, vision: bool | None = None, extra: dict | None = None) -> dict:
    """A copy of `base` with engine args changed.

    set_args  {"--kv": "fp16"}     replace the value, or append flag+value when absent
    remove    ["--mtp", "--spec"]  drop the flag and its value (if it has one)
    add_flags ["--resident-experts"] append value-less flags
    env       extra environment for the server/engine
    vision    False drops the "vision" section
    extra     other top-level keys (e.g. {"parallel": 2})
    """
    cfg = copy.deepcopy(base)
    args = [str(a) for a in cfg.get("args", [])]
    for flag in remove or []:
        i = _flag_index(args, flag)
        if i >= 0:
            has_val = i + 1 < len(args) and not args[i + 1].startswith("--")
            del args[i:i + (2 if has_val else 1)]
    for flag, val in (set_args or {}).items():
        i = _flag_index(args, flag)
        if i >= 0:
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                args[i + 1] = str(val)
            else:
                args.insert(i + 1, str(val))
        else:
            args += [flag, str(val)]
    for flag in add_flags or []:
        if flag not in args:
            args.append(flag)
    cfg["args"] = args
    if env:
        cfg["env"] = {**cfg.get("env", {}), **{k: str(v) for k, v in env.items()}}
    if vision is False:
        cfg.pop("vision", None)
    if extra:
        cfg.update(extra)
    return cfg


class Engine:
    """One Strata server process (and its engine child) owned by the harness."""

    def __init__(self, run: common.Run, name: str, cfg: dict, port: int | None = None, server_args: list | None = None,
                 api_key: str | None = None):
        self.run = run
        self.name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        self.cfg = cfg
        self.port = port or common.ENGINE_PORT
        self.server_args = server_args or []
        self.api_key = api_key
        self.proc: subprocess.Popen | None = None
        self.cfg_path = run.dir / "configs" / f"{self.name}.json"
        ts = int(time.time())
        self.log_path = run.dir / "logs" / f"{self.name}.{ts}.log"
        # serve/server.py sends the engine's own stderr (kv choice, hipBLASLt table line, warnings, crashes) to
        # /dev/null unless the config has a "log" path, so every variant gets one in the run folder.
        self.engine_log_path = run.dir / "logs" / f"{self.name}.{ts}.engine.log"
        if not common.MOCK:
            self.cfg = dict(cfg, log=str(self.engine_log_path))
        self._log_offset = 0
        self._elog_offset = 0
        self.start_info: dict = {}
        self.client = Client(self.port, api_key=api_key)

    # ---- lifecycle ------------------------------------------------------------------------------------------
    def start(self, timeout: float = 900, expect_fail: bool = False) -> dict:
        if getattr(self, "_started_once", False):     # a restart of the same engine: new log files, never truncate the old ones
            ts = int(time.time())
            self.log_path = self.run.dir / "logs" / f"{self.name}.{ts}.log"
            self.engine_log_path = self.run.dir / "logs" / f"{self.name}.{ts}.engine.log"
            if not common.MOCK:
                self.cfg = dict(self.cfg, log=str(self.engine_log_path))
            self._log_offset = self._elog_offset = 0
        self._started_once = True
        self.cfg_path.write_text(json.dumps(self.cfg, indent=1))
        env = {**os.environ, "STRATA_ENGINE_NICE": "0", **{k: str(v) for k, v in self.cfg.get("env", {}).items()}}
        if common.MOCK:
            cmd = [sys.executable, "-m", "bench.mockserver", "--config", str(self.cfg_path), "--port", str(self.port)]
            cwd = str(common.ROOT)
        else:
            cmd = [str(common.STRATA_PY), "serve/server.py", "--engine", "strata", "--config", str(self.cfg_path),
                   "--host", "127.0.0.1", "--port", str(self.port)]
            cmd += ["--api-key", self.api_key] if self.api_key else ["--no-api-key"]
            cwd = str(common.STRATA_TERMINAL)
        cmd += self.server_args
        self.run.log(f"engine start [{self.name}] args={self.cfg.get('args')} env={self.cfg.get('env', {})} extra={self.server_args}")
        t0 = time.time()
        logf = open(self.log_path, "w")
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        self.proc = proc
        if self.run.sampler:
            self.run.sampler.track(proc.pid)
        health, ready, err = None, False, None
        while time.time() - t0 < timeout:
            if proc.poll() is not None:
                err = f"server exited rc={proc.returncode}"
                break
            st, body, _ = self.client.get("/health", timeout=5)
            if st == 200 and isinstance(body, dict) and body.get("loaded", True) and body.get("status") == "ok":
                health, ready = body, True
                break
            time.sleep(0.5)
        else:
            err = f"not ready after {timeout}s"
        load_s = time.time() - t0
        tel = self.run.sampler.window(t0, time.time()) if self.run.sampler else {}
        snap = self.run.sampler.snapshot() if self.run.sampler else {}
        log_txt = self.read_log()
        self.start_info = {"engine": self.name, "ready": ready, "load_s": round(load_s, 2), "error": err,
                           "health": health, "pid": proc.pid, "cfg_args": self.cfg.get("args"),
                           "cfg_env": self.cfg.get("env", {}), "server_args": self.server_args,
                           "vram_after_load_gb": snap.get("gpu_vram_used_gb"), "ram_after_load_gb": snap.get("ram_used_gb"),
                           "eng_locked_gb": snap.get("eng_locked_gb"), "eng_rss_gb": snap.get("eng_rss_gb"),
                           "log_parsed": parse_log(log_txt), "log_tail": log_txt[-6000:], "telemetry": tel,
                           "log_path": str(self.log_path.relative_to(self.run.dir)),
                           "engine_log_path": str(self.engine_log_path.relative_to(self.run.dir))}
        self.run.record("engine_start", **self.start_info)
        if not ready and not expect_fail:
            self.run.log(f"engine [{self.name}] FAILED to start: {err}\n{log_txt[-3000:]}")
            self.stop()
            raise RuntimeError(f"engine {self.name} failed to start: {err}")
        self.run.log(f"engine {'ready' if ready else 'NOT ready (' + str(err) + ')'} [{self.name}] in {load_s:.1f}s "
                     f"vram={snap.get('gpu_vram_used_gb')}")
        return self.start_info

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace: float = 90) -> dict:
        if not self.proc:
            return {}
        t0 = time.time()
        rc, how = None, "sigterm"
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                how = "sigkill"
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = self.proc.wait(timeout=30)
        else:
            rc, how = self.proc.returncode, "already-exited"
        kill_strays()
        released = wait_vram_released(60)
        info = {"engine": self.name, "stop_s": round(time.time() - t0, 2), "how": how, "rc": rc,
                "vram_after_stop_gb": released}
        self.run.record("engine_stop", **info)
        if self.run.sampler:
            self.run.sampler.track(None)
        self.proc = None
        return info

    def kill_hard(self) -> None:
        """SIGKILL only the engine child (the failure test), leaving the Python server running."""
        if not self.proc:
            return
        sh = common.sh(f"pgrep -P {self.proc.pid}")
        for pid in sh.stdout.split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # ---- logs -----------------------------------------------------------------------------------------------
    @staticmethod
    def _read(path) -> str:
        try:
            return path.read_text(errors="replace")
        except OSError:
            return ""

    def read_log(self) -> str:
        """Server log, then the engine's own log."""
        return self._read(self.log_path) + "\n" + self._read(self.engine_log_path)

    def new_log(self) -> str:
        srv, eng = self._read(self.log_path), self._read(self.engine_log_path)
        new = srv[self._log_offset:] + "\n" + eng[self._elog_offset:]
        self._log_offset, self._elog_offset = len(srv), len(eng)
        return new


def parse_log(txt: str) -> dict:
    out: dict = {}
    m = LOG_PATTERNS["expert_cache_hit_pct"].findall(txt)
    if m:
        out["expert_cache_hit_pct"] = [float(x) for x in m][-20:]
    m = LOG_PATTERNS["done_tok_s"].findall(txt)
    if m:
        out["engine_done"] = [{"tokens": int(a), "tok_s": float(b)} for a, b in m][-20:]
    for key in ("kv", "hipblaslt"):
        m = LOG_PATTERNS[key].findall(txt)
        if m:
            out[key] = list(dict.fromkeys(m))[:10]
    m = LOG_PATTERNS["batch_slots"].findall(txt)
    if m:
        out["batch_slots"] = int(m[-1])
    out["warnings"] = [ln[:300] for ln in txt.splitlines() if re.search(r"\bWARN", ln, re.I)][:30]
    out["errors"] = [ln[:300] for ln in txt.splitlines()
                     if re.search(r"\b(ERROR|Traceback|REFUSED|refused|fault|abort|exception)\b", ln, re.I)][:30]
    out["strata_lines"] = [ln[:300] for ln in txt.splitlines() if ln.startswith("[strata]")][-40:]
    return out


def kill_strays() -> list:
    """Kill harness-started Strata processes that survived (never production ones: those run under llama-swap,
    which run.py stops before the run)."""
    if common.MOCK:
        common.sh("pkill -f 'bench.mockserver'")
        return []
    # bracketed letters: the pattern must not match the pgrep shell's own command line (it did: a phantom "stray")
    found = common.sh("pgrep -fa 'serve/server[.]py --engine strata|/opt/strata/bin/[s]trata|strata-[i]nkling --serve'").stdout
    killed = []
    for line in found.splitlines():
        pid = line.split()[0]
        if "--port " + str(common.ENGINE_PORT) in line or "/opt/strata/bin/" in line:
            common.sh(f"kill -9 {pid}")
            killed.append(line[:120])
    return killed


def vram_used_gb() -> float | None:
    from .telemetry import GPU
    g = GPU()
    return g.sample().get("gpu_vram_used_gb") if g.present else None


def wait_vram_released(timeout: float = 60, below_gb: float = 1.5) -> float | None:
    if common.MOCK:   # dry runs never touch the GPU (production may legitimately hold it): nothing to wait for
        return None
    t0 = time.time()
    v = vram_used_gb()
    while v is not None and v > below_gb and time.time() - t0 < timeout:
        time.sleep(1)
        v = vram_used_gb()
    return v
