"""A plan written as Strata's run config: the JSON file serve/server.py reads (`--config`).

The keys are the ones Strata's own setup writes for a Qwen4 `.strata` tier (strata_control/qwen4_family.py), so the
server runs the model exactly as it would run an installed one: "arch" qwen4exp_q4_lite, the engine reference
component:strata-q4-lite/strata-q4-lite, "model_name" qwen4-35b-a3b-<tier> (the tier decides the engine's Loop coda and
the draft layer's settings), the draft layer under "qwen4_mtp", the thinking effort under "effort".  The model's own
name is listed as an alias, so a client may ask for "Qwen4-35B-A3B-Ultra-abliterated" or "qwen4-35b-a3b-ultra".
"""
from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path

from stradata import paths
from stradata.planner import Plan

ARCH = "qwen4exp_q4_lite"


def model_name(plan: Plan) -> str:
    tier = (plan.model.tier or "Ultra").lower()
    return f"qwen4-35b-a3b-{tier}"


def aliases(plan: Plan, alias_setting: str = "") -> list:
    out = []
    for name in (alias_setting.strip(), plan.model.name, plan.model.id):
        if name and name not in out and name != model_name(plan):
            out.append(name[:128])
    return out


def allowed_hosts(extra: str = "") -> list:
    host = socket.gethostname()
    names = [host, f"{host}.local", f"{host}.lan"] + [x.strip() for x in str(extra or "").split(",") if x.strip()]
    out = []
    for n in names:
        n = n.lower()
        if n and re.match(r"^[a-z0-9.-]+$", n) and n not in out:
            out.append(n)
    return out


def build(plan: Plan, s: dict, *, tokenizer_dir: Path, log: Path) -> dict:
    """The run config for `plan` with the effective settings `s`."""
    ms = plan.model
    cfg = {
        "exe": plan.exe,
        "args": list(plan.args),
        "cwd": str(paths.TERMINAL_ROOT),
        "tokenizer": str(tokenizer_dir),
        "model_name": model_name(plan),
        "aliases": aliases(plan, s.get("model_alias") or ""),
        "arch": ARCH,
        "backend": plan.backend,
        "log": str(log),
        "host": s.get("host") or "0.0.0.0",
        "port": int(s.get("port") or 8080),
        "allowed_hosts": allowed_hosts(s.get("allowed_hosts") or ""),
        "drafting": "off",
        "effort": plan.effort,
        "thinking": "off" if plan.effort == "off" else "on",
        "ui_thinking_written": "off" if plan.effort == "off" else "on",
        "open_browser": False,
        "stradata": {"model_id": ms.id, "model_path": str(ms.main.path), "mode": plan.mode, "cards": plan.cards},
    }
    key = s.get("api_key") or ""
    cfg["api_key"] = key if key else "none"
    if plan.mode == "replicas" and len(plan.cards) > 1:
        cfg["gpu"] = list(plan.cards)
        cfg["replicas"] = [{"gpus": [c], "args": plan.replica_args.get(c, [])} for c in plan.cards]
        cfg["replica_cpus"] = False                  # a request alone on its card may use every core
    elif plan.cards:
        cfg["gpu"] = [plan.cards[0]]
    cfg["gpus_asked"] = True
    if plan.mtp and ms.mtp is not None:
        cfg["qwen4_mtp"] = str(ms.mtp.path)
        cfg["qwen4_mtp_mode"] = "on"
    if plan.loop and ms.loop is not None:
        cfg["qwen4_loop"] = str(ms.loop.path)
        cfg["loop_direct_t1"] = True
    if plan.sampling:
        cfg["sampling"] = dict(plan.sampling)
    idle = int(s.get("idle_unload_min") or 0)
    if idle > 0:
        cfg["idle_unload_s"] = idle * 60
    if plan.env:
        cfg["env"] = dict(plan.env)
    return cfg


def write(cfg: dict, name: str = "current") -> Path:
    d = paths.ensure(paths.run_dir())
    path = d / f"strata-stradata-{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    return path
