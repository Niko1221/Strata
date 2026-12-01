"""The engine log never had a limit: every start appended to it for as long as the install lived (MOD_PLAN.md "Product health 2026-12-01",
defect fix, LEADS.md Part Z).  Before an engine start, a log of at least STRATA_LOG_ROTATE_MIB MiB (default 512, 0 = never rotate) is
renamed to `<log>.1` (one older copy is kept, the one before it is replaced) and the start writes a fresh file.  Only at a start: the engine
holds its log open for its whole life.  Nothing is rotated while a follower thread reads the log by offset (the caller says so)."""
from __future__ import annotations

import os

DEFAULT_MIB = 512


def limit_bytes(env: dict | None = None) -> int:
    raw = (env if env is not None else os.environ).get("STRATA_LOG_ROTATE_MIB")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_MIB * 1024 * 1024
    try:
        return max(0, int(float(str(raw).strip()) * 1024 * 1024))
    except ValueError:
        return DEFAULT_MIB * 1024 * 1024


def rotate_if_large(path, env: dict | None = None, followed: bool = False, say=None) -> bool:
    """True when the log was renamed.  Never raises: a log that cannot be renamed (open elsewhere on Windows) stays as it is."""
    limit = limit_bytes(env)
    if not path or limit <= 0 or followed:
        return False
    try:
        size = os.path.getsize(path)
        if size < limit:
            return False
        old = os.fspath(path) + ".1"
        os.replace(path, old)
    except OSError:
        return False
    if say:
        say(f"[strata] log {path} was {size // (1024 * 1024)} MiB (limit {limit // (1024 * 1024)} MiB, STRATA_LOG_ROTATE_MIB): kept as {old}")
    return True
