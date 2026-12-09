"""pytest plugin of tools/release/app_mode_install_gate.py.

Whenever a test replaces `setup.run` (the install step runner of terminal/setup.py) with a fake, the fake is wrapped so that every argv it receives is also passed through the ORIGINAL
`setup.run()` with CONTROL true (the desktop app's install mode) and subprocess stubbed.  A refusal (acquisition.AcquisitionRefused: "the desktop app's installer only runs its bundled
preparation tools") is recorded; the test itself runs on as it was.  At the end of the session the refusals are written as JSON to the file named by STRATA_GUARD_AUDIT_OUT.
Run:  python -m pytest -p app_guard_plugin <test files>   (cwd terminal/, tools/release on PYTHONPATH)."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import unittest.mock as mock
from pathlib import Path

VIOLATIONS: dict = {}
_orig_enter = mock._patch.__enter__
_state = {"setup": None, "orig_run": None, "calls": 0}


def _shown(cmd) -> str:
    return " ".join(Path(c).name if (os.sep in c or "/" in c) else c for c in cmd[:3])


def _guard(cmd, where) -> None:
    S, orig = _state["setup"], _state["orig_run"]
    if S is None or orig is None:
        return
    argv = [str(c) for c in cmd]
    _state["calls"] += 1
    saved = S.CONTROL
    try:
        S.CONTROL = True
        with mock.patch.object(S.subprocess, "run", return_value=subprocess.CompletedProcess(argv, 0)):
            orig(argv, quiet=True)
    except BaseException as e:  # noqa: BLE001 - the audit records every kind of refusal
        VIOLATIONS.setdefault((type(e).__name__, _shown(argv)), set()).add(where)
    finally:
        S.CONTROL = saved


def _enter(self):
    new = _orig_enter(self)
    try:
        if getattr(self, "attribute", None) == "run":
            target = getattr(self, "target", None)
            if target is not None and getattr(target, "__name__", "") == "setup" and hasattr(target, "CONTROL"):
                current = getattr(target, "run", None)
                if callable(current) and not getattr(current, "_audited", False) and current is not _state["orig_run"]:
                    fake = current

                    def audited(cmd, *a, **k):
                        _guard(cmd, os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0])
                        return fake(cmd, *a, **k)
                    audited._audited = True
                    setattr(target, "run", audited)
    except Exception:  # noqa: BLE001 - the audit never changes a test
        pass
    return new


def pytest_configure(config):
    try:
        S = importlib.import_module("setup")
        _state["setup"], _state["orig_run"] = S, S.run
    except Exception as e:  # noqa: BLE001
        print("app_guard_plugin: cannot import setup:", e, file=sys.stderr)
    mock._patch.__enter__ = _enter


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("STRATA_GUARD_AUDIT_OUT")
    if not out:
        return
    rows = [{"error": k[0], "argv": k[1], "tests": sorted(v)[:5], "count": len(v)} for k, v in sorted(VIOLATIONS.items())]
    Path(out).write_text(json.dumps({"checked_argv": _state["calls"], "refused": rows}, indent=1), encoding="utf-8")
