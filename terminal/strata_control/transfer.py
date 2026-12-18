"""Fetching update files: small documents, and large archives with resume and progress.

This is the update path's way to the network (strata-fetch, under the network rule: strata_control/fetch.py). It is reached
from `strata update` / `strata components update` and the app's explicit "Update" step, never from a start or a serve:
``require_acquisition`` is called by the caller before anything here runs, and it refuses under ``STRATA_NO_ACQUIRE``.

A *source* is where the feed lives: an ``https://`` URL (or ``http://`` to a loopback address, which is how a local test
feed is served), a ``file://`` URL, or a plain folder / file path. Everything the feed points at is resolved against it
by `resolve_ref`, which refuses a reference that leaves the source.
"""

from __future__ import annotations

import ipaddress
import os
import shutil
import threading
import email.utils
import datetime as _dt
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from strata_control import fetch
from strata_control import tls

PARALLEL_MIN_BYTES = 256 << 20    # from this size a file of a server that answers ranges comes over several connections (the same bar as setup.DL_MIN_PARALLEL); smaller ones are one stream


# The sentence for a .part file that cannot be written because its drive is full, over quota or read-only (owner 11-11: plain words, which
# folder, how much more, that the part is kept). The error's own words stay at the end in brackets, as before, for a report.
# Owner-approved wording (11-11, par\OWNER-WORDING-1111.md): no word changes without a new approval.
NO_ROOM_WORDS = {
    "full": "The drive that holds {folder} is full, so {what} stopped downloading after {got} of {size}. It needs about {need} more there{free}. "
            "Free up space on that drive, then try again; {kept}.",
    "free": " ({free} is free now)",
    "quota": "Your storage quota on the drive that holds {folder} is used up, so {what} stopped downloading after {got} of {size}. It needs about "
             "{need} more there. Delete files you no longer need, or ask whoever looks after this computer for a larger quota, then try again; "
             "{kept}.",
    "read_only": "The drive that holds {folder} can only be read right now, not written, so {what} could not be saved there. Restart the computer "
                 "and try again; if the drive stays read-only, check it for errors. {kept_cap}.",
    "kept": "the part already downloaded is kept and the next try continues from there",
    "none_kept": "nothing was saved yet",
}


def _size_words(n: int) -> str:
    """Bytes for a person: "1.9 GB", "412 MB"; "1 MB" for any non-zero amount below it, "0 MB" for none."""
    if n <= 0:
        return "0 MB"
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6))} MB"


def no_room_words(room: str | None, reason: str, partial: Path, got: int, size: int, what: str, location: str = "") -> str | None:
    """The plain sentence for a full / over-quota / read-only destination (`room`: "full", "quota" or "read_only", as strata-fetch names it),
    ending with the error's own words; None for any other. `what` names the file ("the engine 0.1.59 (cuda)"); the generic "the download"
    becomes "the file <name>". The free space is read once, here, and left out when it cannot be read."""
    if room not in ("full", "quota", "read_only"):
        return None
    folder = str(Path(partial).parent)
    if not what or what == "the download":
        name = urllib.parse.urlparse(location).path.rsplit("/", 1)[-1] if location else ""
        what = f"the file {name}" if name else "the download"
    free = ""
    if room == "full":
        try:
            free = NO_ROOM_WORDS["free"].format(free=_size_words(shutil.disk_usage(folder).free))
        except (OSError, ValueError):
            free = ""
    kept = NO_ROOM_WORDS["kept" if got > 0 else "none_kept"]
    said = NO_ROOM_WORDS[room].format(folder=folder, what=what, got=_size_words(got), size=_size_words(size),
                                      need=_size_words(max(0, size - got)), free=free, kept=kept, kept_cap=kept[:1].upper() + kept[1:])
    return f"{said}\n({reason})"                          # on a line of its own: a terminal never breaks it in two


ENV_ALLOW_HTTP = "STRATA_UPDATE_ALLOW_HTTP"


class TransferError(RuntimeError):
    """Something could not be fetched. `resumable` says whether a partial file was kept for the next attempt."""

    def __init__(self, message: str, *, resumable: bool = False):
        super().__init__(message)
        self.resumable = resumable


class ChecksumMismatch(TransferError):
    """The bytes arrived but are not the bytes the signed feed names. The partial file was deleted."""


class Unreachable(TransferError):
    """The server did not answer, or this computer could not connect (the network rule, strata_control/fetch.py). `failure` is the NetFailure;
    str() is its plain sentence."""

    def __init__(self, failure: fetch.NetFailure, what: str = "the download", resumable: bool = False):
        super().__init__(failure.headline(what) + " " + failure.next_step(), resumable=resumable)
        self.failure, self.what = failure, what


class Interrupted(TransferError):
    """A download over several connections broke off; the pieces that are whole are kept and the next try continues."""


class Cancelled(TransferError):
    """The caller asked to stop. The partial file is kept."""

    def __init__(self, message: str = "cancelled"):
        super().__init__(message, resumable=True)


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def kind_of(source: str) -> str:
    """"http", "https", "file" or "path"."""
    parsed = urllib.parse.urlparse(source)
    if len(parsed.scheme) == 1:                     # a Windows drive letter
        return "path"
    if parsed.scheme in ("http", "https", "file"):
        return parsed.scheme
    if parsed.scheme:
        raise TransferError(f"the update source scheme {parsed.scheme!r} is not supported (https, a loopback http, file or a folder)")
    return "path"


def check_url_policy(url: str, environ=None) -> None:
    environ = os.environ if environ is None else environ
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http":
        if _is_loopback(parsed.hostname or "") or environ.get(ENV_ALLOW_HTTP) == "1":
            return
        raise TransferError(f"{url} is plain http; updates are fetched over https (a loopback address is the only exception)")
    raise TransferError(f"{url} is not an https address")


def _local_path(source: str) -> Path:
    if source.startswith("file:"):
        parsed = urllib.parse.urlparse(source)
        path = urllib.request.url2pathname(parsed.path)
        if os.name == "nt" and path.startswith(("/", "\\")) and len(path) > 2 and path[2] == ":":
            path = path[1:]
        return Path(path)
    return Path(source)


def base_of(source: str) -> str:
    """The folder / URL prefix that references in the feed are relative to."""
    kind = kind_of(source)
    if kind in ("http", "https"):
        return source.rsplit("/", 1)[0] + "/"
    path = _local_path(source)
    return str(path.parent if path.suffix else path)


def resolve_ref(base: str, ref: str, environ=None) -> str:
    """The absolute location a feed reference points at. A relative reference stays inside the base; an absolute one must
    pass the URL policy (https, or a loopback http) and, for a local base, may not be a remote address at all."""
    if not isinstance(ref, str) or not ref or "\0" in ref or "\\" in ref:
        raise TransferError(f"the feed contains an unusable file reference {ref!r}")
    parsed = urllib.parse.urlparse(ref)
    kind = kind_of(base)
    if parsed.scheme:
        if kind in ("path", "file"):
            raise TransferError(f"the local feed refers to a remote address ({ref}); a local feed may only name files inside its own folder")
        check_url_policy(ref, environ)
        return ref
    if ref.startswith("/") or ".." in ref.split("/"):
        raise TransferError(f"the feed reference {ref!r} leaves the feed's own location")
    if kind in ("http", "https"):
        return urllib.parse.urljoin(base if base.endswith("/") else base + "/", ref)
    root = _local_path(base).resolve()
    target = (root / ref).resolve()
    if root != target and root not in target.parents:
        raise TransferError(f"the feed reference {ref!r} leaves the feed's own folder")
    return str(target)


def _https_only(location: str) -> bool:
    """Whether every redirect of a request to `location` must stay on https: an https address, unless STRATA_UPDATE_ALLOW_HTTP=1."""
    return urllib.parse.urlparse(location).scheme == "https" and os.environ.get(ENV_ALLOW_HTTP) != "1"


_USER_AGENT = "strata-updater/1"
_SERVER_DATE: list = []


def server_date():
    """The time the update server named in the `Date` header of its last answer (a timezone-aware datetime), or None. It lets a feed that
    looks expired be told from a PC whose clock is wrong."""
    return _SERVER_DATE[-1] if _SERVER_DATE else None


def _remember_date(headers) -> None:
    try:
        parsed = email.utils.parsedate_to_datetime(headers.get("Date") or "")
        if parsed is not None:
            _SERVER_DATE[:] = [parsed if parsed.tzinfo else parsed.replace(tzinfo=_dt.timezone.utc)]
    except (TypeError, ValueError):
        pass


FIRST_TRY_SECONDS = 12.0


def read_small(location: str, *, limit: int = fetch.SMALL_LIMIT, timeout: float = 30, say=None, automatic: bool = False) -> bytes:
    """A small document (the feed, its signature). Larger than `limit` is refused, not truncated.
    A web address is read under the network rule (strata_control/fetch.py): about one request in 25 to github.com hung for the whole timeout
    on a PC whose next 24 answered in half a second (measured on a 3060 PC: the first-run card said "offline" a moment before the install's own
    read worked), so the first try waits at most 12 s and the one retry the full `timeout`. `automatic`: a read nobody asked for by name (a host
    that refused the connection within the last hours fails at once); `say`: the line naming a host that has not answered yet."""
    kind = kind_of(location)
    _SERVER_DATE.clear()                                 # only the answer of this read counts
    try:
        if kind in ("http", "https"):
            check_url_policy(location)
            try:
                answer = fetch.request(location, headers=(("User-Agent", _USER_AGENT), ("Cache-Control", "no-cache")), limit=limit,
                                       tries=(min(timeout, FIRST_TRY_SECONDS), timeout), automatic=automatic,
                                       https_only=_https_only(location), say=say)
            except fetch.NetFailure as failure:
                raise Unreachable(failure, "the update feed") from None
            _remember_date(answer.headers)
            data = answer.body
        else:
            path = _local_path(location)
            if path.stat().st_size > limit:
                raise TransferError(f"{location} is larger than {limit} bytes")
            data = path.read_bytes()
    except TransferError:
        raise
    except fetch.HttpError as exc:
        raise TransferError(f"the update server answered {exc.code} for {location}") from None
    except tls.CertificateProblem:
        raise TransferError(tls.explain(tls.host_of(location))) from None
    except OSError as exc:
        raise TransferError(f"could not read {location} ({type(exc).__name__}: {exc})") from None
    if len(data) > limit:
        raise TransferError(f"{location} is larger than {limit} bytes")
    return data


_PARALLEL_LOCK = threading.Lock()


def _setup_module():
    """setup.py, which holds the parallel ranged downloader the model files use (W1-16: the engine and Control packages use the same one, not a second copy).  None when it cannot be imported here."""
    import sys
    module = sys.modules.get("setup")
    if module is None:
        try:
            import importlib
            module = importlib.import_module("setup")
        except Exception:                                  # noqa: BLE001 - not importable here: one stream, as before
            return None
    return module if hasattr(module, "parallel_download") and hasattr(module, "DownloadCancelled") else None


def _drop_pieces(partial: Path) -> None:
    for side in (".chunks", ".src"):
        partial.with_name(partial.name + side).unlink(missing_ok=True)


def _parallel(location: str, partial: Path, size: int, progress, cancel, what: str) -> bool:
    """Fill `partial` over several ranged connections with setup's own downloader (finished pieces are kept in <partial>.chunks, so a stopped download continues).  True: the file is whole.
    False: not done and `partial` is left for the one-stream path (a server that does not do ranges, setup.py cannot be imported, STRATA_DL_CONNECTIONS=1).  Raises Cancelled, or a resumable
    TransferError with setup's own words.  Only a fresh download or one that was started this way comes here: a one-stream .part is continued as one stream."""
    if size < PARALLEL_MIN_BYTES or kind_of(location) not in ("http", "https"):
        return False
    pieces = partial.with_name(partial.name + ".chunks")
    if partial.exists() and not pieces.exists():
        return False                                       # a one-stream .part (an earlier version, or a server without ranges): continued as it is
    try:
        check_url_policy(location)
    except TransferError:
        return False                                       # the one-stream path says why
    setup = _setup_module()
    if setup is None:
        return False
    conns = setup.dl_connections()
    if conns <= 1:
        return False
    try:
        with _PARALLEL_LOCK:
            whole = setup.parallel_download(location, partial, size, what, conns, partial.name, (), None, progress=progress, cancel=cancel, quiet=True)
    except setup.DownloadCancelled:
        raise Cancelled() from None
    except setup.DownloadFailed as exc:
        raise Interrupted(f"{exc}", resumable=True) from None
    except OSError as exc:
        raise Interrupted(f"the download of {location} was interrupted ({type(exc).__name__}: {exc}); the pieces that are whole are kept and the next try continues", resumable=True) from None
    if not whole:                                          # no ranges: nothing was written; a part that was started this way cannot go on as one stream
        if pieces.exists():
            partial.unlink(missing_ok=True)
            _drop_pieces(partial)
        return False
    _drop_pieces(partial)
    return True


def download(location: str, partial: Path, *, size: int, sha256: str,
             progress: Callable[[int, int], None] | None = None,
             cancel: threading.Event | None = None, what: str | None = None,
             say: Callable[[str], None] | None = None) -> Path:
    """Fetch `location` into `partial` (resuming what is there) and return it once it has exactly `size` bytes and the
    SHA-256 `sha256`. An interrupted transfer keeps the partial file (`TransferError.resumable`); a complete file with the
    wrong hash is deleted, because resuming cannot repair it.

    One stream is strata-fetch's, under the network rule (strata_control/fetch.py): a server that does not answer the first request fails in
    about 44 s (`Unreachable`, with `say` given a line naming the host after 5 s); once bytes have come, a dropped or stalled connection (no
    byte for 60 s) is resumed from the byte it reached, again and again while bytes keep coming, and the download stops only after 5 minutes
    in a row without a new byte. There is no total time cap. `what` names the file in the messages ("the engine 0.1.59")."""
    partial = Path(partial)
    partial.parent.mkdir(parents=True, exist_ok=True)
    have = partial.stat().st_size if partial.exists() else 0
    if have > size:
        partial.unlink()
        have = 0
    if have < size and _parallel(location, partial, size, progress, cancel, what or "the download"):
        have = size
    elif have < size:
        _stream(location, partial, size, progress, cancel, what or "the download", say)
    elif progress:
        progress(size, size)
    final = partial.stat().st_size
    if final != size:
        raise TransferError(f"{location} delivered {final} of {size} bytes; the partial file is kept and the next try resumes it",
                            resumable=True)
    if fetch.sha256_hex(partial) != sha256.lower():
        partial.unlink(missing_ok=True)
        _drop_pieces(partial)
        raise ChecksumMismatch(f"{location} does not match the SHA-256 in the signed feed; the download was deleted")
    _drop_pieces(partial)
    return partial


def _stream(location: str, partial: Path, size: int, progress, cancel, what: str, say) -> None:
    """Fill `partial` in one stream (strata-fetch, resumed from its size); raises TransferError with the words for how it ended, unless the
    file is whole or its answer ended early (the size check of `download` says so)."""
    if kind_of(location) in ("http", "https"):
        check_url_policy(location)
        source = location
    else:
        source = str(_local_path(location))
    try:
        ended = fetch.single(source, partial, size, user_agent=_USER_AGENT, progress=None if progress is None else lambda done: progress(done, size),
                             waiting=say, stop=None if cancel is None else cancel.is_set)
    except fetch.Stopped:
        raise Cancelled() from None
    outcome, got = ended["outcome"], ended["have"]
    if outcome == "unreachable":
        raise Unreachable(fetch.failure(ended), what, resumable=True)
    if outcome == "status" and ended["status"] == 416:
        partial.unlink(missing_ok=True)
        _drop_pieces(partial)
        raise TransferError(f"the server could not resume {location}; the partial file was removed, try again")
    if outcome == "status":
        raise TransferError(f"the update server answered {ended['status']} for {location}")
    if outcome == "certificate":
        raise TransferError(tls.explain(tls.host_of(location)), resumable=True)
    if outcome == "oversized":
        raise TransferError("the server sent more bytes than the feed says; the download was stopped")
    if outcome == "stalled":
        raise TransferError(" ".join(fetch.stalled_words(what, ended, size)), resumable=True)
    if outcome in ("disk", "unopenable"):
        said = (f"the download of {location} was interrupted after {got} of {size} bytes ({ended['reason']}); the partial file is kept "
                "and the next try resumes it")
        raise TransferError(no_room_words(ended.get("room"), ended["reason"], partial, got, size, what, location) or said, resumable=True)
