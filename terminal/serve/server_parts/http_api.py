"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the HTTP part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import hmac
import json
import math
import os
import re
import errno
import socket
import socketserver
import stat
import sys
try:
    import fcntl
except ImportError:
    fcntl = None
from http.server import ThreadingHTTPServer
from pathlib import Path
from strata_control import engine_component
from strata_control import reader_room
from strata_control import hipblaslt_tuning

from serve import nemochonk_kind
from serve.server_parts.base import LOOPBACK_NAMES


class BadBody(Exception):
    """A request body that cannot be read (a malformed or oversized chunked body): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def anthropic_error_type(code: int, current) -> str:
    """error.type on /v1/messages, by the status rows of platform.claude.com/docs/en/api/errors.  502 and 503 have no
    row and keep their type: a 503 must not read as overloaded_error, which Claude Code treats as an overload."""
    known = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 409: "conflict_error",
             413: "request_too_large", 429: "rate_limit_error", 500: "api_error"}.get(code)
    return known or ("invalid_request_error" if code < 500 else current or "api_error")


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: a burst of 30-40 clients at once got "connection reset by peer" on the
    # first ones (measured on 4 x R9700, also with one request at a time); the requests wait in the server, not the kernel
    # (STRATA_HTTP_BACKLOG overrides it)
    request_queue_size = max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))

    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)

    def server_bind(self):
        # http.server's own server_bind also asks socket.getfqdn(host) for a server_name nothing here reads; on a Mac whose reverse lookup
        # stalls (GitHub's macOS runner: 35 s on the first lookup of every new process) each start waited that long before it listened
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)

    def server_close(self):
        # the hardware sampler serve() started for this server stops with it (test isolation: every Service a test
        # started used to leave its sampler running, 21 of them after test_responses, which slowed test_parallel's timing)
        tel = getattr(getattr(self, "svc", None), "telemetry", None)
        if tel is not None and hasattr(tel, "close"):
            tel.close()
        super().server_close()


def parse_uds_mode(value) -> int:
    """Parse an octal Unix socket mode (e.g. '0600', '660', or int 0o600); defaults to 0o600."""
    if value is None or value == "":
        return 0o600
    if isinstance(value, bool):
        raise ValueError("uds_mode must be an octal permission mode like 0600 or 0660")
    if isinstance(value, int):
        mode = value
    elif isinstance(value, str):
        raw = value.strip()
        if raw.lower().startswith("0o"):
            raw = raw[2:]
        if not raw or any(ch not in "01234567" for ch in raw):
            raise ValueError(f"invalid --uds-mode {value!r}: expected octal digits like 0600 or 0660")
        mode = int(raw, 8)
    else:
        raise ValueError(f"invalid --uds-mode {value!r}: expected octal digits like 0600 or 0660")
    if not (0 <= mode <= 0o777):
        raise ValueError(f"invalid --uds-mode {value!r}: mode must be between 0000 and 0777")
    return mode


def validate_uds_path(uds_path: str | os.PathLike) -> Path:
    """Validate a POSIX Unix domain socket path; requires an absolute filesystem path."""
    if UnixServer is None:
        raise OSError(errno.EAFNOSUPPORT if hasattr(errno, "EAFNOSUPPORT") else errno.ENOSYS,
                      "Unix domain sockets are not supported on this platform")
    raw = os.fspath(uds_path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--uds path must not be empty")
    if "\x00" in raw:
        raise ValueError("--uds path must not contain NUL bytes")
    if not os.path.isabs(raw):
        raise ValueError(f"--uds requires an absolute filesystem path, got {raw!r}")
    return Path(raw)


def uds_lock_path(uds_path: str | os.PathLike) -> Path:
    """Return the sibling lockfile path used to serialize startup and cleanup for `uds_path`."""
    p = validate_uds_path(uds_path)
    return p.parent / f".{p.name}.lock"


def _probe_uds_lock_held(lock_path: Path) -> bool:
    """Return True if another listener currently holds an exclusive flock on `lock_path`."""
    if fcntl is None:
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    finally:
        os.close(fd)


def _acquire_uds_lock(lock_path: Path, uds_path: Path) -> tuple[int, tuple[int, int]]:
    """Acquire an exclusive, non-blocking, inode-verified flock on `lock_path`."""
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(8):
        fd = os.open(lock_path, flags, 0o600)
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as e:
                    raise OSError(errno.EADDRINUSE, f"Unix domain socket is already in use: {uds_path}") from e
            st_fd = os.fstat(fd)
            try:
                st_path = os.lstat(lock_path)
            except FileNotFoundError:
                os.close(fd)
                continue
            if st_fd.st_dev == st_path.st_dev and st_fd.st_ino == st_path.st_ino:
                return fd, (st_fd.st_dev, st_fd.st_ino)
            os.close(fd)
        except BaseException:
            os.close(fd)
            raise
    raise OSError(errno.EADDRINUSE, f"Unix domain socket is already in use: {uds_path}")


def _check_uds_socket_entry(p: Path) -> Path:
    """Verify that socket path `p` is free or stale (not a file, symlink, directory, or live listener)."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        parent = p.parent
        if parent.exists() and not parent.is_dir():
            raise OSError(errno.ENOTDIR, f"parent of --uds path is not a directory: {parent}")
        return p
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        raise OSError(errno.EEXIST, f"refusing to replace non-socket path: {p}")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.5)
        probe.connect(str(p))
    except OSError as e:
        if e.errno in (errno.ECONNREFUSED, errno.ENOENT):
            return p
        raise OSError(e.errno or errno.EACCES, f"cannot verify existing Unix socket {p}: {e}") from e
    else:
        raise OSError(errno.EADDRINUSE, f"Unix domain socket is already in use: {p}")
    finally:
        probe.close()


def check_uds_path_available(uds_path: str | os.PathLike) -> Path:
    """Verify that `uds_path` can safely be bound without clobbering a live listener, regular file, or symlink."""
    p = validate_uds_path(uds_path)
    if _probe_uds_lock_held(uds_lock_path(p)):
        raise OSError(errno.EADDRINUSE, f"Unix domain socket is already in use: {p}")
    return _check_uds_socket_entry(p)


if hasattr(socket, "AF_UNIX") and hasattr(socketserver, "UnixStreamServer"):
    class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        """Threaded HTTP server bound to a local POSIX Unix domain socket (--uds)."""

        daemon_threads = True
        request_queue_size = Server.request_queue_size

        def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True, *, mode: int = 0o600):
            self._uds_mode = parse_uds_mode(mode)
            self._bound_inode: tuple[int, int] | None = None
            self._lock_fd: int | None = None
            self._lock_inode: tuple[int, int] | None = None
            self._lock_path: Path | None = None
            uds_path = validate_uds_path(server_address)
            super().__init__(str(uds_path), RequestHandlerClass, bind_and_activate)

        def _release_uds_lock(self) -> None:
            fd = self._lock_fd
            lock_inode = self._lock_inode
            lock_path = self._lock_path
            self._lock_fd = None
            self._lock_inode = None
            self._lock_path = None
            if fd is None:
                return
            try:
                if lock_path is not None and lock_inode is not None:
                    try:
                        st = os.lstat(lock_path)
                        if (st.st_dev, st.st_ino) == lock_inode:
                            os.unlink(lock_path)
                    except OSError:
                        pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

        def server_bind(self):
            p = validate_uds_path(self.server_address)
            parent = p.parent
            if parent.exists() and not parent.is_dir():
                raise OSError(errno.ENOTDIR, f"parent of --uds path is not a directory: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            lock_path = uds_lock_path(p)
            fd, lock_inode = _acquire_uds_lock(lock_path, p)
            self._lock_fd = fd
            self._lock_inode = lock_inode
            self._lock_path = lock_path
            try:
                _check_uds_socket_entry(p)
                try:
                    st = os.lstat(p)
                except FileNotFoundError:
                    st = None
                if st is not None:
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
                        raise OSError(errno.EEXIST, f"refusing to replace non-socket path: {p}")
                    p.unlink()
                super().server_bind()
                try:
                    os.chmod(p, self._uds_mode)
                    bound_st = os.lstat(p)
                    self._bound_inode = (bound_st.st_dev, bound_st.st_ino)
                except OSError:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                    raise
            except BaseException:
                self._release_uds_lock()
                raise
            self.server_name = "localhost"
            self.server_port = 0

        def handle_error(self, request, client_address):
            if not isinstance(sys.exc_info()[1], ConnectionError):
                super().handle_error(request, client_address)

        def server_close(self):
            tel = getattr(getattr(self, "svc", None), "telemetry", None)
            if tel is not None and hasattr(tel, "close"):
                tel.close()
            path = self.server_address
            owned = self._bound_inode
            self._bound_inode = None
            try:
                super().server_close()
                if owned is not None:
                    try:
                        st = os.lstat(path)
                        if stat.S_ISSOCK(st.st_mode) and (st.st_dev, st.st_ino) == owned:
                            os.unlink(path)
                    except OSError:
                        pass
            finally:
                self._release_uds_lock()
else:
    UnixServer = None


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[strata] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def warn_budget_over_ram(args) -> str | None:
    """#1080: an explicit `--resident-budget-gib N` bigger than the RAM this PC has free (or than its total beside
    ~6 GB for everything else) pushes experts into swap or the file tier: decode that is "dead slow" until the number is
    removed.  A warning at start, never a refusal (recommend, never force).  -> the sentence printed, or None."""
    try:
        budget = float(args[list(args).index("--resident-budget-gib") + 1])
    except (ValueError, IndexError):
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, free = vm.total / 2**30, vm.available / 2**30
    except Exception:  # noqa: BLE001 - psutil is optional here
        return None
    if budget <= free and budget <= total - 6:
        return None
    msg = (f"WARNING: the RAM budget for experts is {budget:g} GiB (--resident-budget-gib), but this PC has "
           f"{free:.0f} GiB free of {total:.0f} GiB: what does not fit goes to swap or is read from disk, which can make "
           "decoding very slow. Lower it (setup sizes it for this PC) or remove the argument to let the engine choose.")
    print("[strata] " + msg, flush=True)
    return msg


DESKTOP_FREE_MIB = 2048          # #560 #516: below this, an AMD card that also drives a Linux desktop can run out


DESKTOP_RESERVE_MIB = 3072       # what kept KDE/Wayland alive beside a full expert cache in both reports


def linux_desktop(env=None) -> bool:
    """A graphical session on Linux (Wayland or X): its compositor, browser and apps take VRAM after the model has."""
    env = os.environ if env is None else env
    return os.name != "nt" and sys.platform != "darwin" and bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


def desktop_vram_note(backend, vram_free_mib, args: list, desktop: bool) -> str:
    """#560 #516: on Linux, when the desktop needs VRAM the AMD card does not have, amdgpu moves GPU memory (the expert
    cache, ~24 GB) to system RAM, which the experts already fill - the OOM killer then ends the compositor.  The
    default reserve (700 MiB) is sized for a card without a desktop.  A recommendation, nothing changes: "" when it
    does not apply."""
    if backend != "hip" or not desktop or not isinstance(vram_free_mib, int) or vram_free_mib >= DESKTOP_FREE_MIB:
        return ""
    try:
        reserve = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args else 700
    except (ValueError, IndexError):
        reserve = 700
    if reserve >= DESKTOP_RESERVE_MIB:
        return ""
    return (f"[strata] note: {vram_free_mib} MiB of VRAM free with the model loaded. If this AMD card also drives your "
            "desktop and the desktop or apps crash after the start (the driver moves the expert cache to RAM and "
            "the OOM killer ends the session), keep more VRAM free: ./setup.sh --vram-reserve-mib "
            f"{DESKTOP_RESERVE_MIB} (remembered; the expert cache gets "
            f"{(DESKTOP_RESERVE_MIB - reserve) / 1024:.1f} GB less, a few % of speed)")


def host_name(value) -> str:
    """The name in a Host header (or an origin's host[:port]): "Example.com:8080" -> "example.com",
    "[::1]:8095" -> "::1"; "" when it is malformed."""
    v = (value or "").strip().lower()
    if v.startswith("["):
        name, sep, rest = v[1:].partition("]")
        return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
    if v.count(":") == 1:
        v, port = v.split(":")
        if not port.isdigit():
            return ""
    elif ":" in v:                                       # a bare IPv6 address (a config entry)
        return v
    v = v.rstrip(".")
    return v if v and all(c.isalnum() or c in "-._" for c in v) else ""


def _is_ip(name: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _name_in(name: str, names) -> bool:
    """`name` is one of `names`, or below an entry that starts with a dot (".example.com")."""
    return name in names or any(n.startswith(".") and (name.endswith(n) or name == n[1:]) for n in names)


def allowed_hosts_of(value, env: str = "") -> list[str]:
    """The config's allowed_hosts (a name or a list) plus $STRATA_ALLOWED_HOSTS (comma-separated): host names, "*" or
    ".example.com" (it and every name below it).  A scheme, port or path is dropped ("https://a.example.com:8443/"
    -> "a.example.com"); a wrong entry stops the start (ValueError)."""
    items = [] if value in (None, "") else [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError("allowed_hosts: expected a host name or a list of them")
    out = []
    for raw in items + [x for x in env.split(",") if x.strip()]:
        x = raw.strip().lower()
        if x == "*":
            out.append(x)
            continue
        x = x.split("://", 1)[-1].split("/", 1)[0]
        dot = x.startswith(".")
        name = host_name(x[1:] if dot else x)
        if not name:
            raise ValueError(f"allowed_hosts: {raw!r} is not a host name like strata.example.com")
        out.append("." + name if dot else name)
    return list(dict.fromkeys(out))


def host_allowed(host, names, any_host=False) -> bool:
    """DNS rebinding: a web page of another site whose name its DNS points at 127.0.0.1 reaches this server as the
    same origin, so the browser lets it read every answer.  Its requests carry that site's name in Host, so only
    the names this server answers to pass.  An IP address passes (a page served from an IP is that IP's own page;
    rebinding needs a name), as does "*.localhost" (browsers never ask DNS for it) and a request without a Host
    header (HTTP/1.0 clients; browsers always send one)."""
    if any_host or not (host or "").strip():
        return True
    name = host_name(host)
    return bool(name) and (_is_ip(name) or name == "localhost" or name.endswith(".localhost")
                           or _name_in(name, names))


def key_list(value) -> list[str]:
    """#1344: the keys a server accepts.  --api-key / STRATA_API_KEY / "api_key" take llama.cpp's form, several keys
    separated by commas ("k1,k2"; spaces around each are dropped), or a list in the config ("api_key": ["k1", "k2"],
    the way to give a key that contains a comma).  A list is taken as it is."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def explicit_no_key(value) -> bool:
    """The owner chose to serve without a key: "api_key": "none" in the config, STRATA_API_KEY=none or --api-key none
    (or --no-api-key, handled by the caller).  Never a key called "none"."""
    return isinstance(value, str) and value.strip().lower() == "none"


def open_server_warning(port, public=False, tools=False) -> str:
    """The one plain warning for a server on the network with no API key (recommend, never force)."""
    msg = f"no API key: anyone who can reach port {port} can use the model" + (" and its tools" if tools else "") + "."
    if tools:
        msg += " The tools can read and change files on this computer."
    if public:
        msg += " This address is on the public internet, so anyone who finds it can use it."
    return msg + " Add an API key to keep others out."


def api_key_of(value):
    """The key as a client can send it (#725).  An HTTP header loses the spaces and line ends around its value, so a
    key kept with them (a config file or an environment file with CRLF line ends, a quoted " key ") matched no
    request: every client got 401 with the right key.  A value that is only such characters raises ValueError, it
    never means "no key" (#213).  #1344: a config list of keys returns the list (each key stripped, none empty); a
    string stays a string (its commas separate keys, see key_list)."""
    if isinstance(value, (list, tuple)):
        keys = [str(k).strip() for k in value]
        if not keys or any(not k for k in keys):
            raise ValueError("an API key was given but it is empty")
        return keys
    key = "" if value is None else str(value)
    if key and not key_list(key):
        raise ValueError("an API key was given but it is empty")
    return key.strip()


def key_matches(given: str, key) -> bool:
    """given: a header's value as http.server read it, each byte one character.  A key with characters outside ASCII
    arrives as UTF-8 from most clients and as Latin-1 from some; the right key passes in both forms (#725: the
    bytes were re-encoded before, so a UTF-8 key never matched).  Constant-time (#213).  #1344: `key` may name several
    keys (see key_list); the given one must match any, and every key is compared whatever the outcome."""
    raw = given.encode("latin-1", "replace")
    ok = False
    for k in key_list(key):
        ok |= hmac.compare_digest(raw, k.encode())
        try:
            ok |= hmac.compare_digest(raw, k.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    return ok


def matched_key(given: str, key):
    """The configured key a request's header presents, or None.  The same comparison as key_matches (both header
    byte-forms, #725; every key compared whatever the outcome, #213), but it answers WHICH key passed: #5004's
    per-key limits ("api_keys") need the key's identity, not only its right to be here.  A hit on several keys
    (the same key written twice) keeps the first - a policy is looked up by the key string either way."""
    raw = given.encode("latin-1", "replace")
    hit = None
    for k in key_list(key):
        ok = hmac.compare_digest(raw, k.encode())
        try:
            ok |= hmac.compare_digest(raw, k.encode("latin-1"))
        except UnicodeEncodeError:
            pass
        if ok and hit is None:
            hit = k
    return hit


_BEARER_RE = re.compile(r"^\s*bearer[\t ]+(.+?)\s*$", re.IGNORECASE)


def bearer_or_api_keys(headers) -> list[str]:
    """#12171: candidate API keys presented on a request's Authorization (Bearer) and/or x-api-key headers.
    Inspects every Authorization header (RFC 7230 allows multiple) tolerating leading/multiple horizontal spaces
    around the Bearer scheme, then every x-api-key header (stripped), preserving order and deduping."""
    if headers is None:
        return []
    get_all = getattr(headers, "get_all", None)
    auth_vals = (get_all("Authorization") or []) if callable(get_all) else [headers.get("Authorization", "")]
    api_vals = (get_all("x-api-key") or []) if callable(get_all) else [headers.get("x-api-key", "")]
    out: list[str] = []
    for raw in auth_vals:
        if not isinstance(raw, str):
            continue
        m = _BEARER_RE.match(raw)
        if m:
            tok = m.group(1).strip()
            if tok and tok not in out:
                out.append(tok)
        if "," in raw:
            for part in raw.split(","):
                m2 = _BEARER_RE.match(part)
                if m2:
                    tok = m2.group(1).strip()
                    if tok and tok not in out:
                        out.append(tok)
    for raw in api_vals:
        if not isinstance(raw, str):
            continue
        tok = raw.strip()
        if tok and tok not in out:
            out.append(tok)
    return out


def origin_allowed(origin: str, host, names, origins=()) -> bool:
    """A browser page's Origin that may use the model without an API key: this server's own page (the Origin is the
    request's own Host), a page on one of the names this server answers to (any port), or an origin the config lists
    (trusted_origins, cors_origins).  Unlike the Host check no IP passes on trust: a page served from any other IP is
    another site.  "null" (a sandboxed frame, a file:// page) does not pass: any site can send it.  An origin of another
    scheme (chrome-extension://, moz-extension://, an Electron app's app://) does: no web site can send one."""
    origin = (origin or "").strip().rstrip("/")
    if origin in origins or "*" in origins:             # cors_origins ["*"]: the config lets every page in
        return True
    scheme, sep, rest = origin.lower().partition("://")
    if not sep or not scheme:
        return False
    if scheme not in ("http", "https"):
        return True
    if host and rest == host.strip().lower():
        return True
    name = host_name(rest)
    return bool(name) and (name in LOOPBACK_NAMES or name.endswith(".localhost") or _name_in(name, names))


def origins_of(value, key: str, wildcard: bool) -> list[str]:
    """#321: a config's origin list ("https://chat.example.com" or a list of them) - scheme://host[:port], no path;
    "*" only where `wildcard` allows it.  A wrong entry stops the start rather than opening less or more than meant."""
    if value is None or value == "" or value == []:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise SystemExit(f"[strata] {key}: expected an origin or a list of origins")
    out = []
    for x in items:
        x = x.strip().rstrip("/")
        if x == "*" and wildcard:
            out.append(x)
            continue
        scheme, sep, rest = x.partition("://")
        if scheme not in ("http", "https") or not sep or not rest or "/" in rest or "*" in rest:
            raise SystemExit(f"[strata] {key}: {x!r} is not an origin like https://chat.example.com"
                             + ("" if wildcard else " (no wildcards here)"))
        out.append(x)
    return out


SHARED_KEYS = ("reasoning_effort", "reasoning_budget_tokens", "temperature", "top_p", "top_k", "seed", "max_tokens",
               "preserve_thinking", "preserve_reasoning", "experimental_speed_projection")


def shared_preserve(shared: dict) -> bool | None:
    """The preserve-reasoning default in the shared Chat settings, or None when they say nothing about it.

    `preserve_reasoning` wins over `preserve_thinking` (Qwen's), the same order the fixed Qwen
    templates use.  Read by `Service.with_shared`, which fills it into a request that does not name one itself."""
    if not isinstance(shared, dict):
        return None
    for key in ("preserve_reasoning", "preserve_thinking"):
        if key in shared:
            return bool(shared[key])
    return None


def load_shared_settings(path, warn=print, *, hy4: bool = False, qwen4: bool = False,
                         ling32: bool = False, nemochonk: bool = False, muse: bool = False,
                         dsv41: bool = False) -> dict:
    """The Chat settings kept next to a config between starts, read so that one bad key cannot erase the others.

    The strict reader below belongs to POST /settings, where a client is there to be told which key is wrong and can
    fix it.  At start-up nobody is there: the old code called the same strict reader and caught its ValueError with
    `svc.shared = {}`, so a single unknown key - a typo, a key from a newer version, or a setting the server does not
    know - discarded every OTHER setting in the file, `reasoning_effort` included, without a word in the log (#4933).

    So the two failures are told apart here: a file that cannot be read, or is not a JSON object, is still ignored as
    a whole (nothing in it can be trusted); a file that IS an object keeps every key the server understands, and each
    key it does not is named on one line and skipped."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}                   # no file yet: the normal case on a first start, nothing to report
    except (OSError, ValueError) as e:
        warn(f"[strata] the Chat settings in {path} are ignored ({e}); other apps use their own settings")
        return {}
    if not isinstance(doc, dict):
        warn(f"[strata] the Chat settings in {path} are ignored (a JSON object was expected, found "
             f"{type(doc).__name__}); other apps use their own settings")
        return {}
    out = {}
    for key, value in doc.items():
        try:
            out.update(clean_shared_defaults({key: value}, hy4=hy4, qwen4=qwen4, ling32=ling32,
                                             nemochonk=nemochonk, muse=muse, dsv41=dsv41))
        except ValueError as e:
            warn(f"[strata] one Chat setting in {path} is skipped ({e}); the others still apply")
    return out


def clean_shared_defaults(d, hy4: bool = False, qwen4: bool = False, ling32: bool = False, nemochonk: bool = False,
                          muse: bool = False, dsv41: bool = False) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if dsv41 and isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 100:
                out[key] = value
                continue
            if value is False or (isinstance(value, str) and value.strip().lower() in ("off", "false", "disabled")):
                value = "none"                                  # Off in the words a config or a client writes (the run-config check of the app accepts off): the one word the server keeps is none
            elif (hy4 or nemochonk or dsv41) and value == "xhigh":
                value = "max"
            elif hy4 and value == "no_think":
                value = "none"
            elif (qwen4 or muse) and value == "max":
                value = "xhigh"                                 # (the app's check accepts max for Qwen4/Muse; the request side maps it the same way)
            elif muse and str(value).strip().lower() in ("8", "32", "256", "512", "maximum"):
                value = {"8": "low", "32": "medium", "256": "high", "512": "xhigh", "maximum": "xhigh"}[str(value).strip().lower()]
            if value not in ("none", "low", "medium", "high") + (("max",) if hy4 or ling32 or nemochonk or dsv41 else ()) + (("xhigh",) if qwen4 or muse else ()):    # Hy4/DSV4.1 templates also have max (so does Ling/NemoChonk); Qwen4 and Muse have xhigh
                raise ValueError("reasoning_effort: none, off, low, medium, high or max" if hy4 or ling32 or nemochonk or dsv41
                                 else "reasoning_effort: none, off, low, medium, high or xhigh" if qwen4 or muse
                                 else "reasoning_effort: none, off, low, medium or high")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":                 # #123: 0 means no budget, so 0 is allowed here
            if not number or value != int(value) or value < 0:
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        elif key in ("preserve_thinking", "preserve_reasoning"):
            # Whether the chat template keeps the reasoning of the EARLIER turns in the prompt (the current turn's
            # is always kept - that is the tool-call loop the model is in).  A default here, for clients that do
            # not send the kwarg themselves; a request's own value wins (with_shared only fills a gap).
            if not isinstance(value, bool):
                raise ValueError(f"{key}: true or false")
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    return out


def split_joined_args(cfg: dict) -> None:
    """#2267: an engine option written as ONE element of the config's "args" - "--ple-io mmap" or "--ple-io=mmap" - reaches
    the engine as a single argument ("unknown argument: --ple-io mmap"; the usual form is two elements, "--ple-io",
    "mmap").  Recommend, never force: such an element is split into the flag and its value, and said at startup.  Only an
    element that starts with a flag name (--letters-digits-dashes) followed by a space or "=" is touched, and never one
    that sits in the value place of the flag before it."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, changed = [], []
    for a in args:
        m = re.match(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$", a) if isinstance(a, str) else None
        prev = out[-1] if out else None
        in_value_place = isinstance(prev, str) and re.match(r"^--[A-Za-z0-9][A-Za-z0-9-]*$", prev) is not None
        if m is None or in_value_place:
            out.append(a)
            continue
        out += [m.group(1), m.group(2).strip()]
        changed.append(a)
    if changed:
        cfg["args"] = out
        print("[strata] the config's args hold " + ", ".join(repr(c) for c in changed) + " as one element each: split into the "
              'flag and its value (write them as two elements, e.g. "--ple-io", "mmap")', flush=True)


def read_config(path) -> dict:
    """The run config's JSON.  A mistake in it (a missing comma between two args, a trailing comma) is said with its
    place in the file instead of a traceback (#2267: editing "args" by hand is where it happens)."""
    return parse_config_text(Path(path).read_text(encoding="utf-8-sig"), path)   # Notepad adds a BOM


def parse_config_text(text: str, path) -> dict:
    """read_config on text already read (the owner-launched server hashes the bytes it parses, launch attestation)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"[strata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. Check the commas "
                         'between the entries of "args" (each option and each value is its own quoted entry, e.g. '
                         '"--ple-io", "mmap",) and that no entry is followed by a comma at the end of a list.') from None


def lift_reasoning_effort_arg(cfg: dict) -> None:
    """#1641: "--reasoning-effort high" in a config's "args" is meant for the thinking level, which is not an engine
    option (the engine stopped at the unknown flag).  It is the config's "reasoning_effort" (none, low, medium or high:
    the level for requests that name none), so the flag is taken out of the engine's arguments and becomes that key
    unless the config already has one; said at startup."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, value, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a == "--reasoning-effort" and i + 1 < len(args):
            value, i = args[i + 1], i + 2
        elif isinstance(a, str) and a.startswith("--reasoning-effort="):
            value, i = a.partition("=")[2], i + 1
        else:
            out.append(a)
            i += 1
    if value is None:
        return
    cfg["args"] = out
    if cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = value
    print("[strata] '--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking "
          "level is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
          f"{cfg['reasoning_effort']!r}", flush=True)


# #1819: llama.cpp clients call the repetition penalty and its window repeat_penalty / repeat_last_n; they are the
# same settings as repetition_penalty / penalty_last_n (the /props answer already reports them under those names)
SAMPLING_ALIASES = {"repeat_penalty": "repetition_penalty", "repeat_last_n": "penalty_last_n"}


def apply_saved_tuning(cfg: dict, *, say=None) -> dict:
    """The run config with the active saved tuning for its choices put on top (strata_control/presets.py), with no measurement.
    Every start path runs this (the Terminal, `runtime start`, the app's load, a restart of the app, an unload and a load), so the
    tuning is applied every time and never re-measured. A tune's own worker sets STRATA_NO_PRESET so that it measures the
    configuration it was given. Never fails a start: a store that cannot be read means the configuration as it is."""
    if os.environ.get("STRATA_NO_PRESET"):
        return cfg
    say = say or (lambda line: print(line, flush=True))
    try:
        from strata_control import presets as _presets
        out, applied = _presets.overlay(cfg)
        if applied.get("applied"):
            changes = {**(applied.get("args") or {}), **(applied.get("env") or {})}
            note = applied.get("notice") or ""
            say(f"[strata] saved tuning '{applied['preset']['name']}' applied: "
                f"{' '.join(f'{k} {v}' for k, v in changes.items()) or 'the standard settings (nothing to change)'}"
                f"{'; ' + note if note and 'identical' not in note else ''}")
            for warning in applied.get("warnings") or []:   # #3844: outside the range the tuner tries, kept
                say(f"[strata] warning: {warning}")
            if applied.get("state") == "soft":
                say("[strata] this PC or engine changed since it was saved (" + "; ".join(applied["reasons"]) +
                    "): a short re-check is available (strata presets recheck)")
        elif applied.get("why_not"):
            say(f"[strata] saved tuning '{applied['preset']['name']}' {applied['why_not']}; re-tune with strata tune auto")
        return out
    except Exception as e:  # noqa: BLE001
        say(f"[strata] saved tuning could not be read ({type(e).__name__}); starting with the configuration as it is")
        return cfg


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty (also written repeat_penalty), frequency_penalty, penalty_last_n (also
    repeat_last_n), seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    block = dict(cfg.get("sampling") or {})
    for alias, canon in SAMPLING_ALIASES.items():      # #1819: llama.cpp's names for the same two fields
        if block.get(alias) is not None:
            if block.get(canon) is not None:
                raise SystemExit(f"[strata] config sampling: both {alias!r} and {canon!r} are set; they are the same "
                                 f"setting, keep one")
            block[canon] = block.pop(alias)
    for key, value in block.items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[strata] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[strata] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[strata] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[strata] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[strata] config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[strata] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "strata_tune":           # a saved tuning's per-request settings (strata_control/presets.py)
            if not isinstance(value, dict):
                raise SystemExit(f"[strata] config sampling.strata_tune={value!r}: expected an object")
            out[key] = {k: v for k, v in value.items() if k in ("pcie_frac", "spec_min_p", "aux_cpus")}
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[strata] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        elif key == "loop_passes":
            if not number or not math.isfinite(float(value)) or value != int(value) or int(value) < 1:
                raise SystemExit(f"[strata] config sampling.loop_passes={value!r}: expected an integer >= 1")
            out[key] = int(value)
        elif key == "loop_cd_omega":
            if not number or not math.isfinite(float(value)):
                raise SystemExit(f"[strata] config sampling.loop_cd_omega={value!r}: expected a finite number")
            out[key] = float(value)
        elif key == "loop_cd_thinking":
            if not isinstance(value, bool):
                raise SystemExit(f"[strata] config sampling.loop_cd_thinking={value!r}: expected true or false")
            out[key] = value
        else:
            print(f"[strata] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    # #12672: NemoChonk's model card forbids repetition/frequency/presence penalties and refuses them with HTTP 400.
    # Strip any legacy/global penalty defaults from the run config so readiness probes and default requests succeed;
    # explicit per-request penalties are still refused by nemochonk_kind.refuse().
    if nemochonk_kind.is_nemochonk(cfg):
        for refused in ("repetition_penalty", "frequency_penalty", "presence_penalty"):
            if refused in out:
                dropped = out.pop(refused)
                print(f"[strata] config sampling.{refused}={dropped!r}: not supported by NemoChonk-Nano-95B-A7B, ignored", flush=True)
    return out


SPLIT_KEYS = ("split_fallback", "split_engine_note")


def check_request_sampling(req) -> None:
    """A request's sampling field of the wrong JSON type ("temperature": "0.7", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 is clamped, a seed <= 0 is unset), and an absent or null field is not checked."""
    if isinstance(req, dict):      # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
            req["repetition_penalty"] = req["repeat_penalty"]
        rl = req.get("repeat_last_n")
        if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
            req["penalty_last_n"] = rl      # 0 and -1 (off / the whole context) keep the engine's default window
    for key, integer in (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                         ("penalty_last_n", True), ("seed", True), ("loop_passes", True), ("loop_cd_omega", False)):
        value = (req or {}).get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                num = float(value)
                num = int(num) if integer and num == int(num) else (num if not integer else None)
                if integer and num is None:
                    raise ValueError
                if not integer and re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}") from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
        if not integer and not math.isfinite(float(value)):
            raise ValueError(f"{key}: a finite number")
        if key == "loop_passes" and value < 1:
            raise ValueError("loop_passes: an integer >= 1")
    lct = (req or {}).get("loop_cd_thinking")
    if lct is not None and not isinstance(lct, bool):
        raise ValueError("loop_cd_thinking: true or false")


# the API's model name per model family (the GGUF architecture, "arch" in the config) when the config names none
FAMILY_MODEL_NAMES = {"qwen4exp": "qwen3.8-flash-next", "qwen35moe": "qwen3.6-35b-a3b", "hy4-flash": "hy4-flash", "hy_v4_flash": "hy4-flash", "qwen4exp_q4_lite": "qwen4-35b-a3b", "nemochonk": "nemochonk-nano-95b-a7b", "muse-glimmer": "muse-glimmer", "deepseek41": "deepseek-v4.1-flash-1214"}


# The sampling each model card recommends ("Best Practices"), used when neither the request, the Chat settings nor the
# run config's `sampling` block says otherwise.  Greedy is only for a request or config that asks for temperature 0.
# min_p 0, repetition_penalty 1 and presence_penalty 0 are the engine's own "off", so they are not listed.
MODEL_CARD_SAMPLING = {
    # Qwen3.8-Flash-Next (and Gyro, the same base model)
    "qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # Qwen3.6-35B-A3B: the general-task sets (the card's precise-coding set is temperature 0.6, presence_penalty 0)
    "qwen35moe": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
                  "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # Hy4-Flash / Hy4.1-Flash: official model-card & generation_config.json defaults (temperature=0.9, top_p=1.0, top_k=-1)
    "hy4flash": {"thinking": {"temperature": 0.9, "top_p": 1.0},
                 "instruct": {"temperature": 0.9, "top_p": 1.0}},
    "hy4-flash": {"thinking": {"temperature": 0.9, "top_p": 1.0, "top_k": -1},
                  "instruct": {"temperature": 0.9, "top_p": 1.0, "top_k": -1}},
    "hy_v4_flash": {"thinking": {"temperature": 0.9, "top_p": 1.0, "top_k": -1},
                    "instruct": {"temperature": 0.9, "top_p": 1.0, "top_k": -1}},
    # Ling-3.2-Air: the sampling of the engine's run mode (tools/ling32_tokenizer.py SAMPLING_DEFAULTS, P1-RESULTS.md): temperature 0.6, top_p 0.95, top_k 20, both thinking states
    "ling32": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
               "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
}
# NemoChonk-Nano-95B-A7B: the model card's own contract (generation_config.json: temperature 1.0, top_p 1.0, min_p 0.005; repetition penalty STRICTLY off: it crushes the structural tokens), the same
# in every reasoning effort.  top_p 1.0 is the engine's own "off".  (strata_control/nemochonk_family.py SAMPLING_DEFAULTS)
MODEL_CARD_SAMPLING["nemochonk"] = {"thinking": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "instruct": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}}
# Qwen4-35B-A3B (arch qwen4exp_q4_lite; serve/qwen4_dialect.py SAMPLING_THINKING / SAMPLING_NON_THINKING): thinking 1.0 / 0.95 / 20, non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5
MODEL_CARD_SAMPLING["qwen4exp_q4_lite"] = {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                                           "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}
# Inkling-2-Mini (#7092): the model card's own sampling is the generation_config.json of thinkingmachines/Inkling-2-Mini (read 2026-11-25):
# {"do_sample": true, "temperature": 1.0}.  The README names no other sampling value (no top_p, top_k, min_p or penalty), so only the temperature is set here and the
# engine keeps its own top_k 64 / top_p 1.0.  Before, a request that named nothing got the engine's temperature 0 (greedy), which can loop.
MODEL_CARD_SAMPLING.update({arch: {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}}
                            for arch in ("inkling2_loop", "inkling2", "inkling2_loop_text")})
# Meta Muse-Glimmer 1.5 30B (strata_control/glimmer_family.py SAMPLING_DEFAULTS): temperature 1.0, top_p 0.95, top_k 64.
MODEL_CARD_SAMPLING["muse-glimmer"] = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
}
# DeepSeek-V4.1-Flash-1214 (strata_control/dsv41_family.py SAMPLING_DEFAULTS): official temperature 1.0, top_p 1.0.
MODEL_CARD_SAMPLING["deepseek41"] = {
    "thinking": {"temperature": 1.0, "top_p": 1.0},
    "instruct": {"temperature": 1.0, "top_p": 1.0},
}


# The card's penalties: a greedy request must not get them (see model_card_sampling)
CARD_PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty")
SAMPLING_PARAM_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
)


def request_asks_sampling(*layers) -> bool:
    """True when any layer explicitly specifies any sampling or penalty parameter."""
    for layer in layers:
        if isinstance(layer, dict):
            for k in SAMPLING_PARAM_KEYS:
                if layer.get(k) is not None:
                    return True
    return False


# #3354: the families whose engine drafts only for a strictly greedy request, so the model card's sampling (Qwen3.6's presence_penalty 1.5)
# switches the MTP drafts off ("drafts accepted 0 of 0").  Flash-Next (qwen4exp: Qwen3.8, Gyro) and Hy4-Flash verify the drafts of sampled
# requests, so for them the card stays the default of a request that names no sampling (#7070: Gyro-S solved far fewer tasks when it ran greedy).
GREEDY_FOR_DRAFTS = frozenset({"qwen35moe"})


def mtp_greedy_default(arch, has_mtp, *layers) -> bool:
    """True when a request that names no sampling should run greedy instead of with the model card's sampling: the engine has an MTP
    drafter, its family drafts only greedy requests (GREEDY_FOR_DRAFTS), and no layer (request, Chat settings, config block) names any."""
    return bool(has_mtp) and arch in GREEDY_FOR_DRAFTS and not request_asks_sampling(*layers)


def model_card_sampling(arch, thinking, greedy=False) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family).
    `greedy` (temperature 0 asked for, see asks_greedy): without the card's penalties, so a greedy request stays greedy.
    A penalty makes the engine sample from its logits: the answer is no longer the greedy one, and the MTP drafts
    (greedy requests only) never run - with Qwen3.6's presence_penalty 1.5, 0 drafts on every temperature-0 request."""
    sets = MODEL_CARD_SAMPLING.get(arch) if arch else None
    card = dict(sets["thinking" if thinking else "instruct"]) if sets else {}
    if greedy:
        for k in CARD_PENALTIES:
            card.pop(k, None)
    return card


def asks_greedy(*layers) -> bool:
    """True when greedy is asked for: the first of `layers` (highest precedence first - the request, the shared Chat
    settings, the config's `sampling` block) that sets a temperature sets 0."""
    for layer in layers:
        t = (layer or {}).get("temperature")
        if t is not None:
            return isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0
    return False


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name ("arch": qwen4exp, qwen35moe), else Flash-Next's."""
    return cfg.get("model_name") or FAMILY_MODEL_NAMES.get(cfg.get("arch") or "qwen4exp", "qwen3.8-flash-next")


def _reader_in_component_engine_dir(path_str: str) -> bool:
    """True when `path_str` points inside any Strata component engine package folder
    (`.../components/engine/<ver>/...`, `.../components/shapes/<shape>/engine/<ver>/...`, or a
    component folder holding `engine-component.json`)."""
    try:
        p = Path(path_str)
        if (p.parent / engine_component.MANIFEST).is_file():
            return True
        if p.parent.parent.name.lower() != "engine":
            return False
        return any(anc.name.lower() == "components" for anc in p.parents)
    except (OSError, ValueError):
        return False


def with_current_reader(cfg: dict, package: Path) -> dict:
    """The picture reader (vision "exe", "cpu_exe") may be a component reference (`component:<id>/<reader>`) or an
    absolute path inside an engine package folder whose name carries an engine version: after an engine update or
    rollback (#4658, #12278), resolve it dynamically to the active `package` folder instead of launching a stale or
    broken version's reader."""
    vision = cfg.get("vision")
    if not isinstance(vision, dict):
        return cfg
    package = Path(package)
    pkg_norm = os.path.normcase(os.path.normpath(str(package)))
    pkg_parent_norm = os.path.normcase(os.path.normpath(str(package.parent)))
    fixed = dict(vision)
    for key in ("exe", "cpu_exe"):
        old = fixed.get(key)
        if not isinstance(old, str) or not old:
            continue
        if engine_component.is_reference(old):
            program = engine_component.reference_program(old)
            if program:
                suffix = ".exe" if os.name == "nt" else ""
                for cand_name in dict.fromkeys((program + suffix, program + ".exe", program)):
                    cand = package / cand_name
                    if cand.is_file():
                        fixed[key] = str(cand)
                        break
            continue
        if os.path.isabs(old):
            base = old.replace("\\", "/").rsplit("/", 1)[-1]
            new = package / base
            gone = not os.path.exists(old)
            old_parent = Path(old).parent
            old_parent_norm = os.path.normcase(os.path.normpath(str(old_parent)))
            old_gp_norm = os.path.normcase(os.path.normpath(str(old_parent.parent)))
            # #4658 / #12278: the old (or rolled-back-from) engine folder is kept beside the active package, so the
            # stale reader still exists on disk; remap any reader belonging to a sibling or other component engine
            # folder to the active package's reader, while leaving a user's own custom reader folder untouched.
            sibling_component = old_gp_norm == pkg_parent_norm and (
                package.parent.name.lower() == "engine"
                or (old_parent / engine_component.MANIFEST).is_file()
                or (package / engine_component.MANIFEST).is_file()
            )
            other_engine = (
                not gone
                and old_parent_norm != pkg_norm
                and (sibling_component or _reader_in_component_engine_dir(old))
            )
            if (gone or other_engine) and new.is_file():
                print(f"[strata] the picture reader {old} " + ("is not there any more" if gone else "belongs to another engine version")
                      + f"; using {new} from the engine package in use", flush=True)
                fixed[key] = str(new)
    if fixed == vision:
        return cfg
    return {**cfg, "vision": fixed}


READER_NEEDS_MIB = reader_room.READER_NEEDS_MIB     # what the GPU picture reader takes from the card (1,342 MiB measured on an RTX A6000 and an R9700)


#: Owner rule 2026-11-01: the picture reader lives in RAM, not VRAM.  On an NVIDIA card with one GPU the GPU reader is started by the first
#: picture and stopped after vision.elastic_idle_s, inside a reserve of VISION_RESERVE_MIB; a start that finds no room is read by the CPU reader.
#: Measured on an RTX A6000 as a 24 GB card (Qwen3.8-Flash-Next IQ3_S, 5 interleaved pairs): the same 20,623 expert slots and the same text speed as
#: the reader on the card, 1.3 GB less VRAM in use between pictures.  The expert cache that gives its room (vram_elastic) held 8.5% more slots
#: and was 2.2% slower in text (4 pairs of 5) in that first measurement; 11-11 it is the default (VISION_NO_RESERVE_BY_DEFAULT): on an RTX
#: PRO 5000 held to a 32 GB card (IQ3_S streamed, 5 rotated rounds) its text was level with the processor reader (2K / 8K / 20K 0.998 /
#: 0.997 / 0.998) and 2.9% faster than the room held back at 2K (12,719 against 12,022 slots), level when the model fits.
VISION_ON_DEMAND_BY_DEFAULT = True


VISION_RESERVE_MIB = 2048


_ON_DEMAND_NOT_WITH = ("--kv-grow", "--batch", "--slots", "--peer-device", "--expert-cache-device1", "--expert-cache-device2",
                       "--expert-cache-device3")


#: The engine flags that switch the picture reader on (a bare `--vision`, or `--vision <file>` of a .strata build) and the two that tune it.
_VISION_FLAGS_WITH_VALUE = ("--vision-device", "--vision-max-pixels", "--mmproj")


def _say_line(line: str) -> None:
    print(line, flush=True)


def strip_vision_flags(args) -> list:
    """`args` without --vision (and its file, when it has one) and without --vision-device / --vision-max-pixels / --mmproj (and their values)."""
    out, items, i = [], [str(a) for a in args or []], 0
    while i < len(items):
        item = items[i]
        nxt = items[i + 1] if i + 1 < len(items) else None
        if item == "--vision":
            i += 2 if nxt is not None and not nxt.startswith("--") else 1
        elif item in _VISION_FLAGS_WITH_VALUE:
            i += 2 if nxt is not None else 1
        elif any(item.startswith(f + "=") for f in _VISION_FLAGS_WITH_VALUE):
            i += 1
        else:
            out.append(item)
            i += 1
    return out


def vision_policy(cfg: dict, say=None) -> dict:
    """The Models page's Read pictures box is the person's word (GitHub #5266: a run config with "ui_vision_enabled": false still carried --vision and a "vision" section, so every start, and an engine
    update's test start, started the picture reader).  With the box off the engine starts WITHOUT --vision and without a reader whatever the args and the section say; the section stays in the file for when
    the box is ticked again.  A config without the key (or with it true) is untouched."""
    if cfg.get("ui_vision_enabled") is not False:
        return cfg
    args = list(cfg.get("args") or [])
    has_flag = "--vision" in args or any(
        str(a) in _VISION_FLAGS_WITH_VALUE or any(str(a).startswith(f + "=") for f in _VISION_FLAGS_WITH_VALUE)
        for a in args
    )
    if not cfg.get("vision") and not has_flag:
        return cfg
    out = {k: v for k, v in cfg.items() if k != "vision"}
    out["args"] = strip_vision_flags(args)
    (say or _say_line)("[strata] images: Read pictures is off for this model: no picture reader is started")
    return out


def text_only_after_reader_failure(cfg: dict, error, say=None) -> dict:
    """The picture reader did not start (GPU, then CPU: it crashed, its file is gone, the card refused it): the engine never stops for that.  The config without the reader and without --vision, and one plain line."""
    why = " ".join(str(error).split())[:240]
    out = {k: v for k, v in cfg.items() if k != "vision"}
    out["args"] = strip_vision_flags(list(cfg.get("args") or []))
    line = (f"[strata] images: the picture reader did not start ({why}); the model starts without it and answers text only. "
            "Turn Read pictures off in the Models page to stop this message")
    (say or _say_line)(line)
    return out


def with_component_engine(cfg: dict) -> dict:
    """A component run config gets the engine package for this PC: the path in `exe`, the backend if unset, and
    the package's own folder first on the library path (the GPU runtime libraries ship beside the binary)."""
    if not engine_component.is_reference(cfg.get("exe")):
        exe = cfg.get("exe")
        if isinstance(exe, str) and exe and os.path.isabs(exe) and isinstance(cfg.get("vision"), dict):          # an absolute engine path: its own package's reader, never an older engine's (#5266)
            return with_current_reader(cfg, Path(exe).parent)
        return cfg
    orig_ref = cfg["exe"]
    cfg = dict(cfg)
    cfg["_component_exe_ref"] = orig_ref
    cfg["exe"], backend = _component_exe_and_backend(orig_ref, cfg)
    if not cfg.get("backend") and backend:
        cfg["backend"] = backend
    cfg["lib_dirs"] = [*engine_component.package_lib_dirs(Path(cfg["exe"]).parent), *(cfg.get("lib_dirs") or [])]
    cfg = with_current_reader(cfg, Path(cfg["exe"]).parent)
    if cfg.get("backend") == "hip":     # AMD: the package's own hipBLASLt tuning table for this card, when its hipBLASLt version matches
        cfg = hipblaslt_tuning.apply(cfg, Path(cfg["exe"]).parent, say=lambda line: print(line, flush=True))
    return cfg


def _history_call_names(req) -> list:
    """The tool names a request's own conversation called, in order, on any of the three routes: Chat Completions (an assistant
    message's tool_calls), Anthropic (an assistant message's tool_use blocks) and Responses (function_call / custom_tool_call
    input items, a namespace in front as `namespace.name`).  #6120: a name every call of which the client REFUSED (its result says the tool does not
    exist: `AI_NoSuchToolError: Model tried to call unavailable tool 'edit'`) is not a tool the client has and is left out."""
    names = []
    calls = []          # (name, call id)
    results = {}        # call id -> the text of its result
    for message in req.get("messages") or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            results[message.get("tool_call_id")] = _result_text(message.get("content"))
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                results[block.get("tool_use_id")] = _result_text(block.get("content"))
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            calls.append(((call.get("function") or {}).get("name") if isinstance(call, dict) else None,
                          call.get("id") if isinstance(call, dict) else None))
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append((block.get("name"), block.get("id")))
    items = req.get("input")
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("type") in ("function_call_output", "custom_tool_call_output"):
            results[item.get("call_id")] = _result_text(item.get("output"))
        if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call"):
            name = item.get("name")
            if isinstance(name, str) and name and isinstance(item.get("namespace"), str) and item["namespace"]:
                name = f"{item['namespace']}.{name}"
            calls.append((name, item.get("call_id")))
    kept = {}
    for name, call_id in calls:
        refused = call_id is not None and call_id in results and _refusal(results[call_id])
        kept[name] = kept.get(name, False) or not refused
    for name, _ in calls:
        if kept.get(name) and name not in names:
            names.append(name)
    return names


def _result_text(content) -> str:
    """The text of a tool result in any of the routes' shapes (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


_REFUSAL = re.compile(r"NoSuchTool|rejected before execution|unavailable tool|unknown tool|no such tool|tool '?[\w.:-]+'? (?:does not exist|is not available|not found)",
                      re.IGNORECASE)


def _refusal(text: str) -> bool:
    """#6120: a tool result in which the client says the tool called does not exist (so the call never ran)."""
    return bool(_REFUSAL.search(text or ""))


def with_history_tools(tools, req) -> list:
    """#4663: an agent's tool set changes between turns (deferred tools, MCP servers, a compacted history), and the model calls a tool it used
    earlier in this conversation that this turn's `tools` no longer lists.  That call came back as raw text with finish_reason "stop", and the
    client took it for prose and stopped.  A name the conversation's own assistant turns called is a tool the client has, so it counts as
    declared (the call comes back as a tool call; the client says what it does with it) - on Chat Completions, Anthropic and Responses.
    Nothing is added when the request declared no tools at all, or for a name that is already declared."""
    if not tools or not isinstance(req, dict):
        return tools
    try:
        have = {t.get("name") for t in tools if isinstance(t, dict)}
        extra = []
        for name in _history_call_names(req):
            if isinstance(name, str) and name and name not in have:
                have.add(name)
                extra.append({"name": name, "parameters": {"type": "object", "properties": {}}})
        return [*tools, *extra] if extra else tools
    except Exception:
        return tools


def _component_exe(reference: str, cfg: dict) -> str:
    try:
        exe = engine_component.expand(reference, cfg)
    except engine_component.EngineMissing as e:
        print(f"[strata] {e}", file=sys.stderr, flush=True)
        raise SystemExit(e.exit_code) from None
    if isinstance(cfg, dict) and cfg.get("arch") == "hy4-flash":
        try:
            from strata_control import hy4_flash
            sib = hy4_flash.gguf_sibling_of(exe)
            if sib is not None:
                return str(sib)
        except Exception:  # noqa: BLE001
            pass
    return exe


def _component_exe_and_backend(reference: str, cfg: dict) -> tuple[str, str | None]:
    """The engine a run config names as "component:strata-engine". No engine for this PC is a clear notice and exit 5;
    the server never goes looking on the internet for one (strata_control/engine_component.py)."""
    try:
        exe, backend = engine_component.expand_with_backend(reference, cfg)
    except engine_component.EngineMissing as e:
        print(f"[strata] {e}", file=sys.stderr, flush=True)
        raise SystemExit(e.exit_code) from None
    # #12158: In dual-binary CUDA `strata-hy4` shape packages (`strata-hy4` for legacy SQ `.strata` packs +
    # `strata-hy4-gguf` for Hy4.1-Flash GGUF), route `arch="hy4-flash"` GGUF configs transparently to the
    # `strata-hy4-gguf` sibling while legacy `.strata` configs keep `strata-hy4`.
    if isinstance(cfg, dict) and cfg.get("arch") == "hy4-flash":
        try:
            from strata_control import hy4_flash
            sib = hy4_flash.gguf_sibling_of(exe)
            if sib is not None:
                return str(sib), backend
        except Exception:  # noqa: BLE001
            pass
    return exe, backend


def undeclared_tool_calls_setting(cfg: dict) -> str:
    """#4622: the config's "undeclared_tool_calls": "text" (the default, when the config does not name it) keeps a well-formed call of a tool the request
    did not declare as the text the model wrote, with strata_rejected_tool_calls beside it; "call" returns it as a tool call, for a client that has
    its own policy for unknown names (it answers the model with the tool names it has).  Anything else stops the start."""
    mode = cfg.get("undeclared_tool_calls")
    if mode is None:                                  # the environment names it too (STRATA_UNDECLARED_TOOL_CALLS); the config wins
        mode = os.environ.get("STRATA_UNDECLARED_TOOL_CALLS") or "text"
    if mode not in ("text", "call"):
        raise SystemExit(f"[strata] config \"undeclared_tool_calls\" must be \"text\" or \"call\", not {mode!r}")
    return mode


def tool_call_recovery_setting(cfg: dict) -> bool:
    """The config's "tool_call_recovery" (see OutputParser's recover): ON when the config does not name it (since 0.2.8; 0.2.7 and before: off),
    "tool_call_recovery": false turns it off. Anything but true or false stops the start."""
    recovery = cfg.get("tool_call_recovery", True)
    if not isinstance(recovery, bool):
        raise SystemExit(f"[strata] config \"tool_call_recovery\" must be true or false, not {recovery!r}")
    return recovery


#: #5787: the switch that turns the server's own crash reporter off.
FAULTHANDLER_OFF = "STRATA_NO_FAULTHANDLER"


def arm_faulthandler(env: dict | None = None) -> bool:
    """#5787: arm CPython's faulthandler for this process, on its own output, and say whether it armed.

    The reports of the serve process dying natively (`0xC0000005` / `0xC0000409` on Windows, SIGSEGV / SIGBUS on Linux
    and Mac) all have the same shape: the host log carries an exit code, the crash guard restarts the server in about
    two minutes, and nothing names the Python line.  #5787's ten restarts in three days needed the reporter to set
    `PYTHONFAULTHANDLER=1` in his own launcher, plus the private `python312.pdb` from the package, to read anything.
    Armed here, in the server, every launcher (the app, the Terminal, a source start) leaves the stack of the dying
    thread, and of the request workers beside it, in the log a person can already send.

    It writes nothing while the process runs.  `STRATA_NO_FAULTHANDLER=1` turns it off.  A faulthandler that cannot arm
    (no module, a closed output) is answered with False and never stops a start.  The process still dies by the same
    signal with the same exit code, so the crash guard, the app's restart and the OS's own dump are unchanged.
    """
    target = os.environ if env is None else env
    if target.get(FAULTHANDLER_OFF) == "1":
        return False
    try:
        import faulthandler
        faulthandler.enable(all_threads=True)         # the request workers' stacks are what names a shared cause
        return True
    except Exception:                                  # noqa: BLE001 - arming a crash reporter never breaks a start
        return False
