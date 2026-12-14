"""The Terminal's Rust programs (terminal/crates) that the Python code calls, under one versioned contract.

* **Required, in one place.** The program is ``<folder>/strata-<name>`` (``.exe`` on Windows). The folder is ``STRATA_NATIVE_HELPER_DIR``
  when it is set, else the Terminal's own ``bin`` folder. Every Terminal archive carries the programs there
  (tools/packaging/package_terminal.py); a source checkout builds one into it with
  ``cargo install --locked --root terminal --path terminal/crates/strata-<name>``. Nothing else is searched, and there is no second
  implementation in Python: a program that is missing or breaks the contract is an error.
* **Versioned protocol.** It is called as ``strata-<name> --strata-protocol 1 <command> <args...>`` and answers with exactly one JSON
  object on stdout: ``{"protocol": 1, "ok": true, "result": {...}}`` or ``{"protocol": 1, "ok": false, "error": {"code": N, "message":
  "..."}}``.
* **Bounded.** A wall-clock timeout (the child is killed), at most ``MAX_OUTPUT`` bytes of output, a strict JSON parser (duplicate keys,
  NaN / Infinity and trailing data are refused), then the caller's schema check of ``result``.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Callable

PROTOCOL = 1
DIR_ENV = "STRATA_NATIVE_HELPER_DIR"
MAX_OUTPUT = 64 << 20
DEFAULT_TIMEOUT = 120.0


class HelperError(Exception):
    """A helper gave no answer to trust (missing, timeout, broken contract), or refused the input (its own `ok: false`)."""

    def __init__(self, message: str, code: int = 5):
        super().__init__(message)
        self.message = message
        self.code = code


def folder(environ=None) -> Path:
    """Where the programs are: STRATA_NATIVE_HELPER_DIR, else the Terminal's bin folder."""
    env = os.environ if environ is None else environ
    chosen = str(env.get(DIR_ENV, "")).strip()
    return Path(chosen) if chosen else Path(__file__).resolve().parents[1] / "bin"


def program(name: str, environ=None) -> Path:
    """Where the helper `name` is."""
    return folder(environ) / (f"strata-{name}.exe" if os.name == "nt" else f"strata-{name}")


def launcher(environ=None) -> Path:
    """Where `strata` itself is: it runs the server client commands (status, monitor, logs, connection, config) without Python."""
    return folder(environ) / ("strata.exe" if os.name == "nt" else "strata")


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_constants(name):
    raise ValueError(f"{name} is not JSON")


def parse(text: str) -> dict:
    """One JSON object, strictly: no duplicate keys, no NaN / Infinity, nothing after it."""
    value = json.loads(text, object_pairs_hook=_strict_object, parse_constant=_no_constants)
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value


def call(name: str, command: str, args: list[str], *, validate: Callable[[object], bool], timeout: float | None = None,
         environ=None, env: dict[str, str] | None = None) -> dict:
    """Run one helper command under the contract and return its validated `result`; HelperError otherwise. `env` adds variables
    to the helper's environment (a credential goes there, never on its command line)."""
    exe = program(name, environ)
    try:
        regular = stat.S_ISREG(exe.stat().st_mode)
    except OSError:
        regular = False
    if not regular:
        raise HelperError(f"{exe} is missing. Reinstall Strata; in a source checkout, build it: "
                          f"cargo install --locked --root terminal --path terminal/crates/strata-{name}")
    argv = [str(exe), "--strata-protocol", str(PROTOCOL), command, *map(str, args)]
    try:
        done = subprocess.run(argv, capture_output=True, timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              env=None if env is None else {**os.environ, **env})
    except subprocess.TimeoutExpired:
        raise HelperError(f"{exe.name} did not answer in time") from None
    except OSError as exc:
        raise HelperError(f"{exe.name} could not be started: {exc}") from None
    broken = HelperError(f"{exe.name} gave an answer that does not follow its protocol (exit {done.returncode})")
    if len(done.stdout) > MAX_OUTPUT:
        raise broken
    try:
        answer = parse(done.stdout.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise broken from None
    if answer.get("protocol") != PROTOCOL or type(answer.get("ok")) is not bool:
        raise broken
    if answer["ok"]:
        if done.returncode != 0 or set(answer) != {"protocol", "ok", "result"} or not validate(answer["result"]):
            raise broken
        return answer["result"]
    error = answer.get("error")
    if set(answer) != {"protocol", "ok", "error"} or not isinstance(error, dict) or type(error.get("code")) is not int or \
            not isinstance(error.get("message"), str) or not 1 <= error["code"] <= 255 or len(error["message"]) > 1000:
        raise broken
    raise HelperError(error["message"], error["code"])
