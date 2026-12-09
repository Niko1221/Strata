"""Settings file: one JSON file that lists the machines (profiles) and the servers each can run."""
from __future__ import annotations

import json
import os
from pathlib import Path

HOME = Path(os.environ.get("RIGBENCH_HOME") or Path.home() / "RigBench")
CONFIG = HOME / "config.json"

EXAMPLE = {
    "default_profile": "gpu-server",
    "runs_dir": str(HOME / "runs"),
    "profiles": {
        "gpu-server": {
            "description": "Ubuntu Server, 2x RTX 5070 Ti 16 GB (x8/x8), Ryzen 5 9600X, 64 GB DDR5-6000",
            "ssh": {"host": "gpu-server", "user": None, "port": 22, "identity": None, "options": []},
            "api_key_env": None,
            "servers": {
                "strata": {
                    "engine": "strata",
                    "port": 8080,
                    "start": "strata launch --family qwen --model q2_0 --gpu 0,1 --yes --no-tui",
                    "stop": "strata launch --stop",
                    "ready_timeout": 1800,
                },
                "vllm-tp2": {
                    "engine": "vllm",
                    "port": 8000,
                    "start": "vllm serve MODEL_ID --tensor-parallel-size 2 --port 8000 --max-model-len 32768",
                    "stop": "pkill -f 'vllm serve'",
                    "ready_timeout": 1800,
                },
                "running": {"engine": "other", "port": 8080, "start": None, "stop": None},
            },
        },
        "this-computer": {
            "description": "A server on this computer (no SSH)",
            "ssh": None,
            "servers": {"local": {"engine": "other", "port": 8080, "start": None, "stop": None}},
        },
    },
}


def load(path: Path | None = None) -> dict:
    p = Path(path or CONFIG)
    if not p.exists():
        return json.loads(json.dumps(EXAMPLE))
    return json.loads(p.read_text(encoding="utf-8"))


def save(cfg: dict, path: Path | None = None) -> Path:
    p = Path(path or CONFIG)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def runs_dir(cfg: dict) -> Path:
    d = Path(os.path.expanduser(cfg.get("runs_dir") or HOME / "runs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def profile(cfg: dict, name: str | None) -> tuple[str, dict]:
    name = name or cfg.get("default_profile") or next(iter(cfg.get("profiles", {})), None)
    if not name or name not in cfg.get("profiles", {}):
        raise SystemExit(f"no profile named {name!r} in the settings file ({CONFIG})")
    return name, cfg["profiles"][name]


def server(prof: dict, name: str | None) -> tuple[str, dict]:
    servers = prof.get("servers") or {}
    name = name or next(iter(servers), None)
    if not name or name not in servers:
        raise SystemExit(f"no server named {name!r}; this profile has: {', '.join(servers) or 'none'}")
    return name, servers[name]
