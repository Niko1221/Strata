"""One load of a model, from the files to a serving endpoint, and what the logs say about it while it loads.

    prepare(): the model's tokenizer folder (its own files, the chat template), the plan, the run config
    start():   the server in the background (supervisor.py)
    Progress:  the stage of a load read from the server's and the engines' log lines (the server binds its port only once
               the model is in memory, so the log is the only voice of a load)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from stradata import discovery, engine as E, hardware as H, planner as P, runconfig, supervisor, tokenizer as T
from stradata import paths

#: (pattern, stage, share of the load done, words) in the order a load prints them
STAGES = [
    (re.compile(r"^\[strata\] .*replicas on the cards"), "replicas", 0.03, "starting one engine per card"),
    (re.compile(r"^model \S+ tier \S+ format"), "header", 0.08, "reading the model's header"),
    (re.compile(r"^vision: "), "vision", 0.10, "picture reader set up"),
    (re.compile(r"^expert directory: ok"), "directory", 0.14, "expert directory checked"),
    (re.compile(r"^PLE table \S+: \d+ rows"), "ple_open", 0.18, "PLE table opened"),
    (re.compile(r"mixers state arena"), "state", 0.24, "context memory set up"),
    (re.compile(r"^experts: \d+ in VRAM"), "experts", 0.70, "experts placed on the card and in RAM"),
    (re.compile(r"^PLE table: "), "ple", 0.82, "PLE table placed"),
    (re.compile(r"^MTP"), "mtp", 0.88, "draft layer loaded"),
    (re.compile(r"^ready: http"), "ready", 1.0, "serving"),
]
ERROR = re.compile(r"(error|failed|cannot|unknown option|out of memory|hipErrorOutOfMemory|Traceback|did not start|SystemExit)", re.I)
EXPERTS = re.compile(r"^experts: (\d+) in VRAM \(([\d.]+) GiB\), (\d+) in pinned host memory \(([\d.]+) GiB\)")


@dataclass
class Progress:
    started_at: float = field(default_factory=time.time)
    stage: str = "starting"
    words: str = "starting the server"
    share: float = 0.0
    per_engine: dict = field(default_factory=dict)       # log name -> share
    experts: dict = field(default_factory=dict)          # log name -> (in VRAM, GiB, in RAM, GiB)
    errors: list = field(default_factory=list)
    ready: bool = False
    failed: bool = False

    def feed(self, source: str, line: str) -> None:
        text = line.strip()
        if not text:
            return
        for pattern, stage, share, words in STAGES:
            if pattern.search(text):
                if stage == "ready":
                    self.ready = True
                    self.share, self.stage, self.words = 1.0, stage, words
                    return
                if share >= self.per_engine.get(source, 0.0):
                    self.per_engine[source] = share
                    engines = [v for k, v in self.per_engine.items() if k != "server"] or [share]
                    done = min(engines)
                    if done >= self.share:
                        self.share, self.stage, self.words = done, stage, words
                break
        m = EXPERTS.search(text)
        if m:
            self.experts[source] = (int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4)))
        if ERROR.search(text) and not text.startswith(("[strata] saved tuning", "[strata] WARNING")) and "0 errors" not in text:
            self.errors.append(text[:300])
            self.errors = self.errors[-8:]

    @property
    def elapsed(self) -> float:
        return time.time() - self.started_at


@dataclass
class Prepared:
    model: discovery.ModelSet
    plan: P.Plan
    config: dict
    config_path: object
    tokenizer_dir: object


def prepare(ms: discovery.ModelSet, hw: H.Hardware, eng: E.EngineInfo, s: dict) -> Prepared:
    """Everything a start needs, written to disk; ValueError with the reasons when the plan cannot start."""
    pl = P.plan(ms, hw, eng, s)
    if not pl.ok:
        raise ValueError("; ".join(pl.errors))
    files = T.with_shipped_qwen4(ms.tokenizer) if ms.family == discovery.QWEN4 else dict(ms.tokenizer)
    tok = T.prepare(ms.id, files)
    log = paths.ensure(paths.logs_dir()) / "engine.log"
    cfg = runconfig.build(pl, s, tokenizer_dir=tok, log=log)
    path = runconfig.write(cfg)
    return Prepared(model=ms, plan=pl, config=cfg, config_path=path, tokenizer_dir=tok)


def port_free(host: str, port: int) -> bool:
    import socket
    family = socket.AF_INET6 if ":" in (host or "") else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:                                            # as the server binds: a port in TIME_WAIT after a stop is free
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host or "0.0.0.0", int(port)))
            return True
        except OSError:
            return False


def start(prep: Prepared) -> dict:
    host, port = prep.config.get("host") or "0.0.0.0", int(prep.config.get("port") or 8080)
    if not port_free(host, port):
        raise RuntimeError(f"port {port} is already in use by another program (another server, or LM Studio?). "
                           "Stop it, or choose another port in Settings, Endpoint")
    return supervisor.start(prep.config_path, prep.config, model_id=prep.model.id, model_name=prep.model.name, plan_summary=prep.plan.headline())


def engine_logs(state: dict) -> list:
    """The engine log files of a running start (one per replica)."""
    from pathlib import Path
    base = Path(state.get("engine_log") or "")
    n = int(state.get("replicas") or 1)
    if n > 1:
        return [base.with_name(f"{base.stem}.r{i}{base.suffix}") for i in range(n)]
    return [base]
