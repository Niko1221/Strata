"""Downloads and the checks of what they bring, by the Rust program strata-fetch (terminal/crates/strata-fetch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from strata_control import native_helpers

IO_ERROR = 74
OUTCOMES = {"done", "no-ranges", "changed", "disk", "stalled", "incomplete", "too-slow"}


class Stopped(Exception):
    """A call's `stop` said so: it ended cleanly (a download keeps its finished pieces for the next call)."""


def _stream(command: str, args: list, validate: Callable[[object], bool], validate_event: Callable[[object], bool],
            on_event: Callable[[dict], None], stop: Callable[[], bool] | None) -> object:
    """A long strata-fetch command: its refusals as Python errors (OSError for a file that cannot be read or written, Stopped once
    `stop` said so)."""
    try:
        return native_helpers.stream("fetch", command, args, validate=validate, validate_event=validate_event, on_event=on_event,
                                     stop=stop)
    except native_helpers.HelperError as exc:
        if exc.code == native_helpers.STOPPED and stop is not None and stop():
            raise Stopped() from None
        if exc.code == IO_ERROR:
            raise OSError(exc.message) from None
        raise


def _valid_hash(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"sha256", "size"} and type(value["sha256"]) is str and \
        len(value["sha256"]) == 64 and type(value["size"]) is int and value["size"] >= 0


def _valid_read(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"read"} and type(value["read"]) is int and value["read"] >= 0


def sha256(path: Path | str, progress: Callable[[int], None] | None = None, stop: Callable[[], bool] | None = None) -> tuple[str, int]:
    """The SHA-256 of the file at `path` (lowercase hex) and the bytes read; `progress(read)` after every 16 MiB, and Stopped once `stop`
    (asked then) says so. OSError when the file cannot be read; native_helpers.HelperError when strata-fetch is missing or broken. Ctrl+C
    stops the reading."""
    found = _stream("hash", [path], _valid_hash, _valid_read,
                    lambda event: progress(event["read"]) if progress is not None else None, stop)
    return found["sha256"], found["size"]


def sha256_hex(path: Path | str) -> str:
    """The SHA-256 of the file at `path` in lowercase hex: `sha256` without the size."""
    return sha256(path)[0]


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_event(value: object) -> bool:
    return isinstance(value, dict) and len(value) == 1 and (_count(value.get("have")) or type(value.get("retrying")) is str)


def _valid_ended(value: object) -> bool:
    if not isinstance(value, dict) or value.get("outcome") not in OUTCOMES or not _count(value.get("have")):
        return False
    extra = {"disk": "reason", "too-slow": "pace"}.get(value["outcome"])
    if set(value) != {"outcome", "have"} | ({extra} if extra else set()):
        return False
    return extra is None or (type(value["reason"]) is str if extra == "reason" else type(value["pace"]) in (int, float))


def _valid_repair(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    outcome = value.get("outcome")
    if outcome == "compared":
        return set(value) == {"outcome", "damaged", "pieces"} and _count(value["damaged"]) and _count(value["pieces"])
    if outcome == "failed":
        return set(value) == {"outcome", "reason"} and type(value["reason"]) is str
    return value == {"outcome": "unavailable"}


def _job(command: str, job: dict, validate: Callable[[object], bool], progress, retrying, stop) -> dict:
    def on_event(event: dict) -> None:
        if "have" in event:
            if progress is not None:
                progress(event["have"])
        elif retrying is not None:
            retrying(event["retrying"])
    return _stream(command, [json.dumps(job)], validate, _valid_event, on_event, stop)


def download(url: str, part: Path | str, total: int, connections: int, tuning: dict, *, mirrors=(), switch_below: float | None = None,
             progress: Callable[[int], None] | None = None, retrying: Callable[[str], None] | None = None,
             stop: Callable[[], bool] | None = None) -> dict:
    """Fill `part` (`total` bytes of `url`) over ranged connections; `{"outcome", "have"}` (and "reason" for "disk", "pace" for
    "too-slow"). `tuning`: setup's piece size, tries and waits. `progress(have)` every quarter second, `retrying(why)` before a failed
    round is run again; Stopped once `stop` says so. OSError when the .part cannot be opened."""
    job = {"url": url, "path": str(part), "total": total, "connections": connections, "mirrors": list(mirrors),
           "switch_below": switch_below, "tuning": tuning}
    return _job("get", job, _valid_ended, progress, retrying, stop)


def single(url: str, part: Path | str, total: int, tuning: dict, *, mirrors=(), progress: Callable[[int], None] | None = None,
           retrying: Callable[[str], None] | None = None, stop: Callable[[], bool] | None = None) -> dict:
    """Fill `part` from `url` in one stream resumed from its size (`total` 0: not known); `{"outcome", "have"}`, the outcome "done",
    "incomplete" (its tries ran out) or "stalled"."""
    job = {"url": url, "path": str(part), "total": total, "connections": 1, "mirrors": list(mirrors), "switch_below": None,
           "tuning": tuning}
    return _job("single", job, _valid_ended, progress, retrying, stop)


def repair(url: str, path: Path | str, total: int, connections: int, tuning: dict, *, progress: Callable[[int], None] | None = None,
           stop: Callable[[], bool] | None = None) -> dict:
    """Compare the finished file at `path` with the server piece by piece and write again the blocks that differ: `{"outcome":
    "compared", "damaged", "pieces"}`, `{"outcome": "unavailable"}` (no ranges, or another file there) or `{"outcome": "failed",
    "reason"}`."""
    job = {"url": url, "path": str(path), "total": total, "connections": connections, "mirrors": [], "switch_below": None,
           "tuning": tuning}
    return _job("repair", job, _valid_repair, progress, None, stop)


def range_total(url: str, tuning: dict) -> int:
    """The length of the file at `url` from a one-byte ranged GET; 0 when the server does not say."""
    found = native_helpers.call("fetch", "range-total", [url, json.dumps(tuning)],
                                validate=lambda value: isinstance(value, dict) and set(value) == {"total"} and _count(value["total"]))
    return found["total"]
