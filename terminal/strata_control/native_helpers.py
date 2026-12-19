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
* **Long commands** (a download, the SHA-256 of tens of GB) run through ``stream``: no time limit; before the answer (at most
  ``MAX_OUTPUT`` bytes) they send events, one line ``{"protocol": 1, "event": {...}}`` each (at most ``MAX_LINE`` bytes); their input
  stays open, and closing it asks them to stop: they end cleanly and answer the refusal ``STOPPED``.
* **Many small questions** (the fit figures, asked hundreds of times for one screen) go through a ``Session``: one process,
  ``strata-<name> --strata-protocol 1 session``, kept for this Python process; each question is one line ``{"command": "...", "args":
  ...}`` on its input and each answer one line of the same object as above, under the same bounds.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import stat
import subprocess
import threading
from pathlib import Path
from typing import Callable

PROTOCOL = 1
DIR_ENV = "STRATA_NATIVE_HELPER_DIR"
MAX_OUTPUT = 64 << 20
MAX_LINE = 1 << 20
DEFAULT_TIMEOUT = 120.0
STOPPED = 130
BIN = Path(__file__).resolve().parents[1] / "bin"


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
    return Path(chosen) if chosen else BIN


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


def _checked(name: str, environ) -> Path:
    exe = program(name, environ)
    try:
        regular = stat.S_ISREG(exe.stat().st_mode)
    except OSError:
        regular = False
    if not regular:
        raise HelperError(f"{exe} is missing. Reinstall Strata; in a source checkout, build it: "
                          f"cargo install --locked --root terminal --path terminal/crates/strata-{name}")
    return exe


def _result(exe: Path, answer: dict, returncode: int, validate: Callable[[object], bool]) -> object:
    """The validated `result` of a helper's answer; HelperError for its refusal or a broken answer."""
    broken = HelperError(f"{exe.name} gave an answer that does not follow its protocol (exit {returncode})")
    if answer.get("protocol") != PROTOCOL or type(answer.get("ok")) is not bool:
        raise broken
    if answer["ok"]:
        if returncode != 0 or set(answer) != {"protocol", "ok", "result"} or not validate(answer["result"]):
            raise broken
        return answer["result"]
    error = answer.get("error")
    if set(answer) != {"protocol", "ok", "error"} or not isinstance(error, dict) or type(error.get("code")) is not int or \
            not isinstance(error.get("message"), str) or not 1 <= error["code"] <= 255 or len(error["message"]) > 1000:
        raise broken
    raise HelperError(error["message"], error["code"])


def call(name: str, command: str, args: list[str], *, validate: Callable[[object], bool], timeout: float | None = None,
         environ=None, env: dict[str, str] | None = None) -> dict:
    """Run one helper command under the contract and return its validated `result`; HelperError otherwise. `env` adds variables
    to the helper's environment (a credential goes there, never on its command line)."""
    exe = _checked(name, environ)
    argv = [str(exe), "--strata-protocol", str(PROTOCOL), command, *map(str, args)]
    try:
        done = subprocess.run(argv, capture_output=True, timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              env=None if env is None else {**os.environ, **env})
    except subprocess.TimeoutExpired:
        raise HelperError(f"{exe.name} did not answer in time") from None
    except OSError as exc:
        raise HelperError(f"{exe.name} could not be started: {exc}") from None
    try:
        if len(done.stdout) > MAX_OUTPUT:
            raise ValueError("too long")
        answer = parse(done.stdout.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise HelperError(f"{exe.name} gave an answer that does not follow its protocol (exit {done.returncode})") from None
    return _result(exe, answer, done.returncode, validate)


def stream(name: str, command: str, args: list[str], *, validate: Callable[[object], bool],
           validate_event: Callable[[object], bool], on_event: Callable[[dict], None], stop: Callable[[], bool] | None = None,
           environ=None) -> object:
    """Run a long helper command (no time limit) and return its validated `result`; HelperError otherwise. Each event it sends first goes
    to `on_event` once `validate_event` accepts it. It runs in its own process group, so Ctrl+C reaches this process only: that closes the
    command's input, it ends cleanly, and KeyboardInterrupt goes on (a second Ctrl+C stops it at once). `stop`, asked after every event:
    once it says so, the input is closed the same way and the command's answer is the refusal STOPPED."""
    exe = _checked(name, environ)
    argv = [str(exe), "--strata-protocol", str(PROTOCOL), command, *map(str, args)]
    own_group = {} if os.name == "nt" else {"start_new_session": True}
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **own_group)
    except OSError as exc:
        raise HelperError(f"{exe.name} could not be started: {exc}") from None
    answer, interrupted = None, False
    try:
        while True:
            try:
                line = proc.stdout.readline(MAX_OUTPUT + 1)
                if not line:
                    break
                if len(line) > MAX_OUTPUT or answer is not None:
                    raise ValueError("too long, or more after the answer")
                value = parse(line.decode("utf-8"))
                if set(value) == {"protocol", "event"} and value["protocol"] == PROTOCOL:
                    if len(line) > MAX_LINE or not validate_event(value["event"]):
                        raise ValueError("too long, or not one of its events")
                    on_event(value["event"])
                    if stop is not None and not proc.stdin.closed and stop():
                        proc.stdin.close()
                else:
                    answer = value
            except KeyboardInterrupt:
                if interrupted:
                    raise
                interrupted = True
                proc.stdin.close()
        proc.wait()
    except (UnicodeError, ValueError):
        proc.kill()
        proc.wait()
        raise HelperError(f"{exe.name} gave an answer that does not follow its protocol") from None
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        proc.stdout.close()
        if not proc.stdin.closed:
            proc.stdin.close()
    if interrupted:
        raise KeyboardInterrupt
    if answer is None:
        raise HelperError(f"{exe.name} gave an answer that does not follow its protocol (exit {proc.returncode})")
    return _result(exe, answer, proc.returncode, validate)


class Session:
    """One helper process that answers many small questions in turn, so a caller that asks hundreds of them does not start a program for
    each. Started at the first question and kept for this process (a forked child starts its own); one question at a time; bounded like
    `call` (the time of each answer and its size); a process that died, gave no answer in time or a line that is not one JSON object is
    started again at the next question."""

    def __init__(self, name: str, environ=None):
        self._name, self._environ = name, environ
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._answers: queue.SimpleQueue | None = None
        self._exe = program(name, environ)
        self._owner = 0

    def _start(self) -> None:
        exe = _checked(self._name, self._environ)
        own_group = {} if os.name == "nt" else {"start_new_session": True}
        try:
            proc = subprocess.Popen([str(exe), "--strata-protocol", str(PROTOCOL), "session"], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **own_group)
        except OSError as exc:
            raise HelperError(f"{exe.name} could not be started: {exc}") from None
        answers: queue.SimpleQueue = queue.SimpleQueue()

        def read() -> None:
            for line in iter(lambda: proc.stdout.readline(MAX_OUTPUT + 1), b""):
                answers.put(line)
            answers.put(None)

        threading.Thread(target=read, name=f"{exe.name} session", daemon=True).start()
        self._proc, self._answers, self._exe, self._owner = proc, answers, exe, os.getpid()

    def close(self) -> None:
        """Ends the process: its input closes, it finishes the question it is on and stops."""
        proc, self._proc = self._proc, None
        if proc is None or self._owner != os.getpid():
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()

    def _send(self, line: bytes, timeout: float | None) -> tuple[bytes | None, bool]:
        """The answer line to `line` (None: the process ended first) and whether the process was started for it."""
        started = self._proc is None or self._owner != os.getpid() or self._proc.poll() is not None
        if started:
            self._start()
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            answer = self._answers.get(timeout=DEFAULT_TIMEOUT if timeout is None else timeout)
        except queue.Empty:
            self._proc.kill()
            self.close()
            raise HelperError(f"{self._exe.name} did not answer in time") from None
        except (OSError, ValueError):
            answer = None
        if answer is None:
            self.close()
        return answer, started

    def ask(self, command: str, args: object, *, validate: Callable[[object], bool], timeout: float | None = None) -> object:
        """The validated `result` of one question; HelperError otherwise (the helper's refusal keeps its message and code). A process that
        ended since the last question is started again and asked once more."""
        line = (json.dumps({"command": command, "args": args}, allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            answer, started = self._send(line, timeout)
            if answer is None and not started:
                answer, _ = self._send(line, timeout)
            try:
                if answer is None or len(answer) > MAX_OUTPUT:
                    raise ValueError("no answer, or too long")
                value = parse(answer.decode("utf-8"))
            except (UnicodeError, ValueError):
                self.close()
                raise HelperError(f"{self._exe.name} gave an answer that does not follow its protocol") from None
            return _result(self._exe, value, 0, validate)


_SESSIONS: dict[Path, Session] = {}
_SESSIONS_LOCK = threading.Lock()


def session(name: str, environ=None) -> Session:
    """The session of the helper `name` for this process (one per program file: STRATA_NATIVE_HELPER_DIR may point elsewhere later)."""
    exe = program(name, environ)
    with _SESSIONS_LOCK:
        found = _SESSIONS.get(exe)
        if found is None:
            found = _SESSIONS[exe] = Session(name, environ)
        return found


@atexit.register
def _close_sessions() -> None:
    for found in list(_SESSIONS.values()):
        found.close()
