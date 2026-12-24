"""Install tiers for Qwen4-35B-A3B on a Radeon gfx1100: `setup.py --install-tier exact|balanced|max|none`.

A tier is a few engine switches written into the run config, so what it does is visible there.  It is off unless asked
for, any other model, card or backend is left as it is, and a value the person set is kept.  The config remembers the
tier ("install_tier"), so a later setup run applies it again; `none` removes it."""
from __future__ import annotations

from pathlib import Path

KEY = "install_tier"
TIERS = ("exact", "balanced", "max")
ARCH = "gfx1100"
TABLE = "gfx1100-hipblaslt-100500-q4.txt"     # tools/hip: the prefill GEMM solutions tuned for Qwen4's shapes
TABLE_HIPBLASLT = 100500
TABLE_ENV = "STRATA_HIPBLASLT_TUNING"
PREFILL = "8192"

_EXACT = {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2"}
# may change an answer's bytes
_BALANCED = {**_EXACT, "STRATA_PF_HCDOWN": "1", "STRATA_HIP_QUEUE_PRIME": "nn", "STRATA_EXP_MODE": "8",
             "STRATA_VERIFY_QDEDUP": "1", "STRATA_GR_Q8_DOWN_MODE": "1", "STRATA_GR_Q8_PFS": "0",
             "STRATA_QFUSE_HC_LOCAL": "0"}
ENV = {"exact": _EXACT, "balanced": _BALANCED, "max": {**_BALANCED, "STRATA_GDN_CHUNKED": "1"}}


def applies(cfg: dict, arch: str | None) -> bool:
    return (str(cfg.get("model_name") or "").startswith("qwen4-35b-a3b-") and cfg.get("backend") == "hip"
            and arch == ARCH and not cfg.get("layer_split"))


def _setup_table(path) -> bool:
    """Is this value absent, or one of the tables setup itself writes (tools/hip/<arch>-hipblaslt-<version>.txt)?"""
    if not path:
        return True
    p = Path(path)
    return p.parent.name == "hip" and p.parent.parent.name == "tools" and "-hipblaslt-" in p.name


def apply(cfg: dict, asked: str | None, arch: str | None, table: str | None, person_args=()) -> str | None:
    """Put the tier into `cfg` (in place).  `asked`: this run's --install-tier, None for the one the config remembers.
    `table`: the tuned table's path when the installed hipBLASLt can read it.  `person_args`: engine options the person
    set, which win.  Returns a line to print, or None when there is nothing to say."""
    old = cfg.pop(KEY, None)
    old = old if isinstance(old, dict) else {}
    env = dict(cfg.get("env") or {})
    for name, value in (old.get("env") or {}).items():      # what an earlier tier wrote, unless changed since
        if env.get(name) == value:
            del env[name]
    tier = asked or old.get("tier")
    if tier not in TIERS or not applies(cfg, arch):
        if env or "env" in cfg:
            cfg["env"] = env
        if asked in TIERS:
            return f"--install-tier {asked}: only for Qwen4-35B-A3B on one Radeon gfx1100; nothing changed"
        return None
    wrote = {}
    for name, value in ENV[tier].items():
        if name not in env:
            env[name] = wrote[name] = value
    if table and _setup_table(env.get(TABLE_ENV)):          # setup's own choice is replaced, a person's file is kept
        env[TABLE_ENV] = wrote[TABLE_ENV] = str(table)
    args = list(cfg.get("args") or [])
    if "--prefill" in args and "--prefill" not in person_args:
        args[args.index("--prefill") + 1] = PREFILL
    cfg["env"], cfg["args"] = env, args
    cfg[KEY] = {"tier": tier, "env": wrote}
    return f"install tier {tier}: {len(wrote)} engine settings and --prefill {PREFILL} written to the run config"
