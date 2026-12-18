"""The requests the Python code of the install, update and launch path makes to the network, by the Rust program strata-fetch
(terminal/crates/strata-fetch), under the network rule of strata-net (terminal/crates/strata-net/src/rule.rs): downloads, small documents,
speed tests, and the SHA-256 checks of what they bring.

The rule: each try waits a bounded time for its answer (12 s, then 30 s on the one retry); a clear failure (no such host, a refused
connection, a refused certificate, an HTTP error other than 408, 429 and 5xx) ends a request at once; a host given up after both tries is
not asked again in this run for 10 minutes (``GIVEN_UP`` carries them from one call to the next); a host that refused the connection is
noted for 6 hours and an automatic read of it fails at once; a read that gets no byte for 60 s ends its connection and a download ends
after 5 minutes without a new byte; a line names a host that has not answered after 5 s. The words people read are in
data/net_words.json (the Rust programs read the same file).
"""

from __future__ import annotations

import base64
import email.message
import http
import json
import re
import time
from pathlib import Path
from typing import Callable, Iterable

from strata_control import native_helpers, tls

IO_ERROR = 74
OUTCOMES = {"done", "no-ranges", "changed", "disk", "stalled", "incomplete", "too-slow"}
STREAM_OUTCOMES = {"done", "disk", "stalled", "incomplete", "unreachable", "status", "certificate", "oversized", "unopenable"}
GONE = ("no_answer", "offline", "again")
SMALL_LIMIT = 8 << 20

#: The network rule's times that differ from its own (strata-net's Times: tries, gap, stall, give_up, wait_after, wait_every,
#: host_memory, refused_note), sent with every request; tests make them short.
RULE: dict = {}

#: The hosts given up in this run (host and port -> time.monotonic() then): a later request to one fails at once, as in one process.
GIVEN_UP: dict[str, float] = {}

#: The rule's words (data/net_words.json). {host} is a host name, {seconds} a whole number, {what} what was being fetched.
WORDS = json.loads((Path(__file__).resolve().parents[1] / "data" / "net_words.json").read_text(encoding="utf-8"))

#: The waiting line as setup prints it ("  Waiting for github.com to answer (15 s so far) ..."), for the progress readers
WAITING_RE = re.compile(r"^\s*Waiting for (?P<host>\S+) to answer \((?P<seconds>\d+) s so far\)")


class Stopped(Exception):
    """A call's `stop` said so: it ended cleanly (a download keeps its finished pieces for the next call)."""


class NetFailure(OSError):
    """A host could not be reached under the rule: `kind` is 'no_answer', 'offline' or 'again' (given up earlier in this run). `seconds` is
    how long the request waited. str() is the plain headline with `what` = "the download"."""

    def __init__(self, host: str, kind: str, seconds: float = 0.0, reason: str = ""):
        self.host, self.kind, self.seconds, self.reason = host, kind, seconds, reason
        super().__init__(self.headline("the download"))

    def headline(self, what: str) -> str:
        return WORDS[self.kind].format(host=self.host, what=what, seconds=max(1, int(round(self.seconds))))

    def next_step(self) -> str:
        return WORDS["next"].format(host=self.host)

    def detail(self) -> str:
        """The raw reason, for a log or a Details line only."""
        return self.reason


def status_words(code: int) -> str:
    """An HTTP error as urllib says it: "HTTP Error 404: Not Found"."""
    try:
        reason = http.HTTPStatus(code).phrase
    except ValueError:
        reason = ""
    return f"HTTP Error {code}: {reason}"


class HttpError(OSError):
    """The server answered with an HTTP error (after the rule's one retry of 408, 429 and 5xx)."""

    def __init__(self, url: str, code: int, headers: email.message.Message):
        self.url, self.code, self.headers = url, code, headers
        super().__init__(status_words(code))


class Answer:
    """A request's answer: its status, the address that answered (after redirects), its headers and its body."""

    def __init__(self, status: int, url: str, headers: email.message.Message, body: bytes):
        self.status, self.url, self.headers, self.body = status, url, headers, body


def what_words(label: str | None) -> str:
    """What a download is, in the words of a failure message: setup's internal labels become plain words."""
    low = (label or "").lower()
    if not label:
        return "the model files"
    if "vision" in low or "picture" in low or "mmproj" in low:
        return "the picture reader"
    if "llama.cpp" in low:
        return "the tools that prepare models"
    if low.startswith(("the ", "a ")):
        return label
    if "engine" in low:
        return "the " + label
    return label


def stalled_words(what: str, ended: dict, total: int) -> tuple[str, str]:
    """The sentence and the next step for a download that got no new byte for the rule's time (a "stalled" outcome)."""
    percent = int(100 * ended["have"] // total) if total else 0
    minutes = max(1, int(ended["give_up"] // 60))
    return WORDS["stalled"].format(minutes=minutes, what=what, percent=percent), WORDS["stalled_next"]


def why(ended: dict) -> str:
    """Plain words for how a one-stream download ended without its file: an HTTP error, more bytes than the file has, a source or a
    `.part` that cannot be opened or written, an answer that ended early."""
    outcome = ended["outcome"]
    if outcome == "status":
        return status_words(ended["status"])
    if outcome == "oversized":
        return "the server sent more bytes than the file has"
    if outcome in ("disk", "unopenable"):
        return ended["reason"]
    return f"the server stopped sending it after {ended['have']:,} bytes"


def failure(ended: dict) -> NetFailure:
    """The NetFailure of an "unreachable" outcome."""
    gone = ended["failure"]
    return NetFailure(gone["host"], gone["kind"], gone["seconds"], gone["detail"])


def _ages() -> dict[str, float]:
    now = time.monotonic()
    return {key: max(0.0, now - at) for key, at in GIVEN_UP.items()}


def _remember(given_up: dict) -> None:
    now = time.monotonic()
    GIVEN_UP.clear()
    GIVEN_UP.update({key: now - ago for key, ago in given_up.items()})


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


def _number(value: object) -> bool:
    return type(value) in (int, float) and value >= 0


def _text(value: object) -> bool:
    return type(value) is str


def _ages_valid(value: object) -> bool:
    return isinstance(value, dict) and all(_text(key) and _number(ago) for key, ago in value.items())


def _valid_event(value: object) -> bool:
    return isinstance(value, dict) and len(value) == 1 and (_count(value.get("have")) or _text(value.get("retrying")) or
                                                            _text(value.get("waiting")))


def _valid_waiting(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"waiting"} and _text(value["waiting"])


def _valid_failure(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"kind", "host", "seconds", "detail"} and value["kind"] in GONE and \
        _text(value["host"]) and _number(value["seconds"]) and _text(value["detail"])


#: the fields each outcome adds to {"outcome", "have"}, and their checks
_FIELDS = {
    "disk": {"reason": _text, "room": lambda room: room in (None, "full", "quota", "read_only")},
    "stalled": {"give_up": _number},
    "too-slow": {"pace": _number},
    "unreachable": {"failure": _valid_failure},
    "status": {"status": lambda status: type(status) is int and 100 <= status <= 999},
    "unopenable": {"reason": _text},
}


def _valid_outcome(value: object, outcomes: set, extra: set) -> bool:
    if not isinstance(value, dict) or value.get("outcome") not in outcomes or not _count(value.get("have")):
        return False
    fields = _FIELDS.get(value["outcome"], {})
    return set(value) == {"outcome", "have"} | set(fields) | extra and all(check(value[key]) for key, check in fields.items())


def _valid_ended(value: object) -> bool:
    return _valid_outcome(value, OUTCOMES, set())


def _valid_streamed(value: object) -> bool:
    return _valid_outcome(value, STREAM_OUTCOMES, {"given_up"}) and _ages_valid(value["given_up"])


def _valid_repair(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    outcome = value.get("outcome")
    if outcome == "compared":
        return set(value) == {"outcome", "damaged", "pieces"} and _count(value["damaged"]) and _count(value["pieces"])
    if outcome == "failed":
        return set(value) == {"outcome", "reason"} and _text(value["reason"])
    return value == {"outcome": "unavailable"}


def _valid_answer(value: object) -> bool:
    if not isinstance(value, dict) or not _ages_valid(value.get("given_up")):
        return False
    if "failure" in value:
        return set(value) == {"failure", "host", "seconds", "detail", "given_up"} and \
            value["failure"] in (*GONE, "certificate", "other") and _text(value["host"]) and _number(value["seconds"]) and \
            _text(value["detail"])
    headers = value.get("headers")
    return set(value) == {"status", "url", "headers", "body", "given_up"} and type(value["status"]) is int and \
        _text(value["url"]) and _text(value["body"]) and isinstance(headers, list) and \
        all(isinstance(pair, list) and len(pair) == 2 and all(map(_text, pair)) for pair in headers)


def _job(command: str, job: dict, validate: Callable[[object], bool], progress, retrying, stop, waiting=None) -> dict:
    def on_event(event: dict) -> None:
        if "have" in event:
            if progress is not None:
                progress(event["have"])
        elif "waiting" in event:
            if waiting is not None:
                waiting(event["waiting"])
        elif retrying is not None:
            retrying(event["retrying"])
    return _stream(command, [json.dumps(job)], validate, _valid_event, on_event, stop)


def download(url: str, part: Path | str, total: int, connections: int, tuning: dict, *, mirrors=(), switch_below: float | None = None,
             progress: Callable[[int], None] | None = None, retrying: Callable[[str], None] | None = None,
             stop: Callable[[], bool] | None = None) -> dict:
    """Fill `part` (`total` bytes of `url`) over ranged connections; `{"outcome", "have"}` (and "reason" and "room" for "disk", "give_up"
    for "stalled", "pace" for "too-slow"). `tuning`: setup's piece size, tries and waits. `progress(have)` every quarter second,
    `retrying(why)` before a failed round is run again; Stopped once `stop` says so. OSError when the .part cannot be opened."""
    job = {"url": url, "path": str(part), "total": total, "connections": connections, "mirrors": list(mirrors),
           "switch_below": switch_below, "tuning": tuning, "times": RULE}
    return _job("get", job, _valid_ended, progress, retrying, stop)


def single(url: str, part: Path | str, total: int, *, user_agent: str, mirrors=(), progress: Callable[[int], None] | None = None,
           retrying: Callable[[str], None] | None = None, waiting: Callable[[str], None] | None = None,
           stop: Callable[[], bool] | None = None) -> dict:
    """Fill `part` from `url` (an http(s) address, or the path of a file) in one stream resumed from its size, under the network rule
    (`total` 0: not known). `{"outcome", "have"}` with the outcome "done"; "stalled" (no new byte for the rule's time: "give_up");
    "incomplete" (an answer ended early with no new byte); "unreachable" (the first request's host: "failure", see `failure`);
    "status" (an HTTP error: "status"; a 416 to a resumed request empties the .part); "certificate"; "oversized" (more bytes than
    `total`); "unopenable" (a source file: "reason"); "disk" (the .part cannot be written: "reason", and "room": "full", "quota" or
    "read_only" when its drive has no room). `progress(have)`, `retrying(why)` after a broken try, `waiting(line)` while a server has
    not answered; Stopped once `stop` says so."""
    job = {"url": url, "path": str(part), "total": total, "mirrors": list(mirrors), "user_agent": user_agent, "given_up": _ages(),
           "times": RULE}
    ended = _job("single", job, _valid_streamed, progress, retrying, stop, waiting)
    _remember(ended.pop("given_up"))
    return ended


def repair(url: str, path: Path | str, total: int, connections: int, tuning: dict, *, progress: Callable[[int], None] | None = None,
           stop: Callable[[], bool] | None = None) -> dict:
    """Compare the finished file at `path` with the server piece by piece and write again the blocks that differ: `{"outcome":
    "compared", "damaged", "pieces"}`, `{"outcome": "unavailable"}` (no ranges, or another file there) or `{"outcome": "failed",
    "reason"}`."""
    job = {"url": url, "path": str(path), "total": total, "connections": connections, "mirrors": [], "switch_below": None,
           "tuning": tuning, "times": RULE}
    return _job("repair", job, _valid_repair, progress, None, stop)


def range_total(url: str) -> int:
    """The length of the file at `url` from a one-byte ranged GET; 0 when the server does not say."""
    found = native_helpers.call("fetch", "range-total", [url, json.dumps(RULE)],
                                validate=lambda value: isinstance(value, dict) and set(value) == {"total"} and _count(value["total"]))
    return found["total"]


def request(url: str, *, head: bool = False, headers: Iterable[tuple[str, str]] = (), limit: int = SMALL_LIMIT,
            tries: Iterable[float] | None = None, check_memory: bool = True, automatic: bool = False, https_only: bool = False,
            say: Callable[[str], None] | None = None) -> Answer:
    """One request under the network rule: `tries` replaces the rule's limit of each try (12 s, then 30 s; shorter ones read the memory
    of hosts given up but never write it), `check_memory` False asks a host given up earlier in this run again, `automatic` (a read
    nobody asked for by name) fails at once for a host in the note of refused hosts, `https_only` refuses a redirect away from https,
    `say(line)` gets the lines naming a host that has not answered yet. Hugging Face's token goes with a request to Hugging Face.
    The answer keeps at most `limit` bytes of the body and one more (a longer body says so by its length). Raises NetFailure, HttpError,
    tls.CertificateProblem, or OSError with the reason of anything else."""
    job = {"url": url, "head": head, "headers": [list(pair) for pair in headers], "limit": limit,
           "tries": None if tries is None else [float(seconds) for seconds in tries], "check_memory": check_memory,
           "automatic": automatic, "https_only": https_only, "given_up": _ages(), "times": RULE}
    found = _stream("read", [json.dumps(job)], _valid_answer, _valid_waiting,
                    lambda event: say(event["waiting"]) if say is not None else None, None)
    _remember(found["given_up"])
    if "failure" in found:
        kind = found["failure"]
        if kind in GONE:
            raise NetFailure(found["host"], kind, found["seconds"], found["detail"])
        if kind == "certificate":
            raise tls.CertificateProblem(tls.host_of(url))
        raise OSError(found["detail"])
    message = email.message.Message()
    for name, value in found["headers"]:
        message[name] = value
    if not 200 <= found["status"] < 300:
        raise HttpError(found["url"], found["status"], message)
    return Answer(found["status"], found["url"], message, base64.b64decode(found["body"]))


def measure(url: str, size: int | None, *, connections: int, per: int, cap: float, warm: int, timeout: float = 12.0) -> float | None:
    """Bytes per second the source gives for `url`: `connections` ranges of `per` bytes read side by side from places spread over the file,
    stopped after `cap` seconds, each range's first `warm` bytes not timed. None when nothing came (no answer, an error, no ranges)."""
    job = {"url": url, "size": size or 0, "connections": connections, "per": per, "cap": cap, "timeout": timeout, "warm": warm,
           "times": RULE}
    found = native_helpers.call("fetch", "measure", [json.dumps(job)], timeout=cap + timeout + 30,
                                validate=lambda value: isinstance(value, dict) and set(value) == {"rate"} and
                                (value["rate"] is None or _number(value["rate"])))
    return found["rate"]
