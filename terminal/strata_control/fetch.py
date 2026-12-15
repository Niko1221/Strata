"""Downloads and the checks of what they bring, by the Rust program strata-fetch (terminal/crates/strata-fetch)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from strata_control import native_helpers

IO_ERROR = 74


def _valid_hash(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"sha256", "size"} and type(value["sha256"]) is str and \
        len(value["sha256"]) == 64 and type(value["size"]) is int and value["size"] >= 0


def _valid_read(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"read"} and type(value["read"]) is int and value["read"] >= 0


def sha256(path: Path | str, progress: Callable[[int], None] | None = None) -> tuple[str, int]:
    """The SHA-256 of the file at `path` (lowercase hex) and the bytes read; `progress(read)` after every 16 MiB. OSError when the file
    cannot be read; native_helpers.HelperError when strata-fetch is missing or broken. Ctrl+C stops the reading."""
    try:
        found = native_helpers.stream("fetch", "hash", [path], validate=_valid_hash, validate_event=_valid_read,
                                      on_event=lambda event: progress(event["read"]) if progress is not None else None)
    except native_helpers.HelperError as exc:
        if exc.code == IO_ERROR:
            raise OSError(exc.message) from None
        raise
    return found["sha256"], found["size"]
