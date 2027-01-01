"""serve/caller.py - lightweight caller attribution for /metrics and the Monitor's Recent requests table.

Identifies the entry point and conversation thread behind each inference request using only signals
Strata already receives — no client-side plugins required:

  1. Local OS process lookup (loopback TCP port -> PID -> process name / parent / script),
     using ctypes iphlpapi.GetExtendedTcpTable on Windows and psutil as a cross-platform fallback.
     Any permission or platform error degrades silently.
  2. HTTP headers and dialect (/v1/chat/completions, /v1/messages, /v1/responses, User-Agent,
     same-origin Strata Web UI, standard X-Title / X-Client-Name / X-Session-Id headers).
     Caller labels and session IDs are observability hints, not authenticated identities.
  3. Privacy-safe conversation thread clustering (#xxxxxx): prefers native session identifiers
     (Anthropic metadata.user_id, OpenAI prompt_cache_key / user, X-Session-Id), otherwise hashes
     the leading system + first user message prefix with a per-process random-salted keyed blake2b.
  4. Default fields: client, kind, thread, thread_source, transport, ip, dialect, shape, plus
     optional label, ua, and (for loopback requests) pid, proc, parent, script.
  5. Optional opt-in detail (`detail=True`, off by default): adds workspace directory basename (cwd)
     and short in-memory topic / latest-message hints (topic, hint). Raw command lines are never
     stored or exposed.
"""
from __future__ import annotations

import ctypes
import hashlib
import ipaddress
import os
import re
import socket
import struct
import sys
import threading
import time
from urllib.parse import unquote

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover - optional when psutil is absent
    _psutil = None

_LOOPBACK = frozenset(("127.0.0.1", "::1"))
_THREAD_SALT = os.urandom(16)

_PROC_CACHE_LOCK = threading.Lock()
_PROC_CACHE: dict[int, tuple[float, bool, dict]] = {}
_PROC_CACHE_TTL_S = 5.0
_PROC_CACHE_MAX = 256

_NET_CONN_LOCK = threading.Lock()
_NET_CONN_CACHE: dict[tuple[str, int, int], int] = {}
_NET_CONN_CACHE_TS = 0.0
_NET_CONN_ERR_TS = 0.0
_NET_CONN_CACHE_TTL_S = 1.0

_WIN_TCP_LOCK = threading.Lock()
_WIN_TCP_CACHE: dict[bool, tuple[dict[tuple[str, int, int], int], float, float]] = {
    False: ({}, 0.0, 0.0),
    True: ({}, 0.0, 0.0),
}
_WIN_TCP_CACHE_TTL_S = 0.5

_LINUX_TCP_LOCK = threading.Lock()
_LINUX_TCP_CACHE: dict[tuple[str, int, int], tuple[float, int | None]] = {}
_LINUX_TCP_CACHE_TTL_S = 1.0
_LINUX_TCP_CACHE_MAX = 256

_WIN_APIS_LOCK = threading.Lock()
_WIN_APIS: tuple | None = None

_TEXT_FETCH_CAP = 262144
_CLEAN_SAMPLE_CAP = 65536
_META_BUDGET_CHARS = 131072

# Ordered (substring_lower, display_name, kind) rules for User-Agent / explicit hints.
_UA_RULES: tuple[tuple[str, str, str], ...] = (
    ("deepseek-harness", "DSH", "agent"),
    ("claude-cli", "Claude", "cli"),
    ("claude-code", "Claude", "cli"),
    ("codex_cli", "Codex", "cli"),
    ("codex-cli", "Codex", "cli"),
    ("zcode", "Z Code", "agent"),
    ("z-code", "Z Code", "agent"),
    ("antigravity", "Antigravity", "agent"),
    ("kimi-code", "Kimi", "cli"),
    ("opencode", "OpenCode", "cli"),
    ("aider", "Aider", "cli"),
    ("cherry studio", "Cherry", "client"),
    ("cherrystudio", "Cherry", "client"),
    ("cline", "Cline", "agent"),
    ("roo-code", "Roo", "agent"),
    ("continue", "Continue", "agent"),
    ("openwebui", "OpenWebUI", "client"),
    ("open-webui", "OpenWebUI", "client"),
    ("cursor", "Cursor", "agent"),
    ("windsurf", "Windsurf", "agent"),
    ("curl/", "curl", "script"),
    ("powershell", "PowerShell", "script"),
)

# Command-line / parent-process signatures when User-Agent is generic (node, undici, openai-python, etc.).
_PROC_RULES: tuple[tuple[str, str, str], ...] = (
    ("@deepseek-ai/dsh", "DSH", "agent"),
    ("@deepseek-ai\\dsh", "DSH", "agent"),
    ("dsh-profile", "DSH", "agent"),
    ("zcode", "Z Code", "agent"),
    (".zcode", "Z Code", "agent"),
    ("claude.exe", "Claude", "cli"),
    ("@anthropic-ai/claude-code", "Claude", "cli"),
    ("claude-code", "Claude", "cli"),
    ("codex", "Codex", "cli"),
    ("antigravity", "Antigravity", "agent"),
    ("agy.exe", "Antigravity", "agent"),
    ("kimi-code", "Kimi", "cli"),
    ("opencode", "OpenCode", "cli"),
    ("cherrystudio", "Cherry", "client"),
    ("cherry studio", "Cherry", "client"),
)

_WS_RE = re.compile(r"\s+")
_CWD_HINT_RE = re.compile(
    r"(?:working directory|workspace(?: root| path)?|current directory|command working directory|cwd)\s*[:=]\s*[`\"']?([^\r\n`\"'<>|]{2,180})",
    re.I,
)
_INSTR_FROM_RE = re.compile(r"Instructions from:\s*([^\r\n]{2,220})", re.I)
_PATCH_PATH_RE = re.compile(r"(?:--patch|--cwd|-C)\s+[\"\']?([A-Za-z]:\\[^\s\"\']+|/[^\s\"\']+)", re.I)
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
_INJECTED_TAG_RE = re.compile(
    r"<(system-reminder|environment_details|environment_context|time_context|user_information|"
    r"ADDITIONAL_METADATA|SYSTEM_MESSAGE|local-command-stdout|command-name|command-message|"
    r"command-args)\b[^<>]*>.*?(?:</\1>|\Z)",
    re.S | re.I,
)
_INJECTED_LINE_PREFIXES = (
    "time sampled while preparing turn ",
    "elapsed since the preceding ",
    "browser time zone",
    "current runtime context:",
    "the following workspace instructions",
    "this complete workspace instruction baseline",
    "workspace instructions were omitted",
)
_GENERIC_DIRS = frozenset((
    ".dsh", ".claude", ".codex", ".zcode", ".gemini", "user-global",
    "users", "administrator", "home", "desktop", "appdata", "roaming",
    "_tools", "tools", "run", "scripts", "bin", "lib", "src", "config",
))


def _header(headers, name: str, *, decode_pct: bool = False) -> str:
    if headers is None:
        return ""
    try:
        v = headers.get(name)
    except Exception:
        v = None
    if not v:
        return ""
    s = str(v).strip()
    if decode_pct and "%" in s:
        try:
            s = unquote(s)
        except Exception:
            pass
    return s


def _normalize_ip(ip: str | None) -> str:
    if not ip:
        return ""
    s = str(ip).strip()
    if s.startswith("::ffff:"):
        return s[7:]
    return s


def _is_loopback(ip: str) -> bool:
    if not ip:
        return False
    if ip in _LOOPBACK:
        return True
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def _short_hash(*parts: str) -> str:
    h = hashlib.blake2b(key=_THREAD_SALT, digest_size=3)
    for part in parts:
        h.update(part.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return "#" + h.hexdigest()


def _compact_text(text: str, limit: int) -> str:
    s = _WS_RE.sub(" ", text).strip()
    if len(s) <= limit:
        return s
    return s[: max(1, limit - 1)].rstrip() + "…"


# ------------------------------------------------------------------ local TCP -> PID lookup
def _get_win_apis():
    """Lazily load private WinDLL instances with explicit 64-bit-safe argtypes/restype."""
    global _WIN_APIS
    if _WIN_APIS is not None:
        return _WIN_APIS
    with _WIN_APIS_LOCK:
        if _WIN_APIS is not None:
            return _WIN_APIS
        from ctypes import wintypes
        iphlpapi = ctypes.WinDLL("iphlpapi")
        iphlpapi.GetExtendedTcpTable.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.BOOL,
            wintypes.ULONG,
            wintypes.DWORD,
            wintypes.ULONG,
        ]
        iphlpapi.GetExtendedTcpTable.restype = wintypes.DWORD

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        _WIN_APIS = (iphlpapi, kernel32, wintypes)
        return _WIN_APIS


def _win_pid_for_loopback_port(client_ip: str, client_port: int, server_port: int) -> int | None:
    """Resolve the owning PID of a loopback TCP client socket on Windows via iphlpapi.GetExtendedTcpTable."""
    if sys.platform != "win32" or not client_port:
        return None
    ip_norm = _normalize_ip(client_ip)
    is_v6 = ":" in ip_norm
    key = (ip_norm, int(client_port), int(server_port or 0))
    now = time.monotonic()
    with _WIN_TCP_LOCK:
        cached_tbl, cached_ts, err_ts = _WIN_TCP_CACHE[is_v6]
        if err_ts > 0.0 and (now - err_ts) < _WIN_TCP_CACHE_TTL_S:
            return None
        if cached_ts > 0.0 and (now - cached_ts) < _WIN_TCP_CACHE_TTL_S:
            hit = cached_tbl.get(key)
            if hit is not None:
                return hit

        table: dict[tuple[str, int, int], int] = {}
        try:
            iphlpapi, _, wintypes = _get_win_apis()
            tcp_table_owner_pid_all = 5
            af = socket.AF_INET6 if is_v6 else socket.AF_INET

            size = wintypes.DWORD(0)
            iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False, af, tcp_table_owner_pid_all, 0)
            if size.value:
                buf = ctypes.create_string_buffer(size.value)
                res = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, af, tcp_table_owner_pid_all, 0)
                if res == 0:
                    count = struct.unpack_from("<I", buf, 0)[0]
                    if not is_v6:
                        # MIB_TCPROW_OWNER_PID: 6 x DWORD (24 bytes)
                        offset = 4
                        for _ in range(count):
                            if offset + 24 > len(buf):
                                break
                            state, laddr, lport, _raddr, rport, pid = struct.unpack_from("<6I", buf, offset)
                            offset += 24
                            if pid and state in (5, 8):  # ESTABLISHED or CLOSE_WAIT
                                lip = socket.inet_ntoa(struct.pack("<I", laddr))
                                if _is_loopback(lip):
                                    lp = socket.ntohs(lport & 0xFFFF)
                                    rp = socket.ntohs(rport & 0xFFFF)
                                    table[(lip, lp, rp)] = int(pid)
                                    table[(lip, lp, 0)] = int(pid)
                    else:
                        # MIB_TCP6ROW_OWNER_PID: 56 bytes per entry
                        offset = 4
                        for _ in range(count):
                            if offset + 56 > len(buf):
                                break
                            laddr_b = buf.raw[offset : offset + 16]
                            lport = struct.unpack_from("<I", buf, offset + 20)[0]
                            rport = struct.unpack_from("<I", buf, offset + 44)[0]
                            state, pid = struct.unpack_from("<2I", buf, offset + 48)
                            offset += 56
                            if pid and state in (5, 8):
                                lip = _normalize_ip(socket.inet_ntop(socket.AF_INET6, laddr_b))
                                if _is_loopback(lip):
                                    lp = socket.ntohs(lport & 0xFFFF)
                                    rp = socket.ntohs(rport & 0xFFFF)
                                    table[(lip, lp, rp)] = int(pid)
                                    table[(lip, lp, 0)] = int(pid)
        except Exception:
            _WIN_TCP_CACHE[is_v6] = ({}, 0.0, time.monotonic())
            return None

        _WIN_TCP_CACHE[is_v6] = (table, time.monotonic(), 0.0)
        return table.get(key)


def _psutil_pid_for_loopback_port(client_ip: str, client_port: int, server_port: int) -> int | None:
    global _NET_CONN_CACHE, _NET_CONN_CACHE_TS, _NET_CONN_ERR_TS
    if _psutil is None or not client_port:
        return None
    ip_norm = _normalize_ip(client_ip)
    key = (ip_norm, int(client_port), int(server_port or 0))
    now = time.monotonic()

    # Single-flight under _NET_CONN_LOCK avoids concurrent full-table scans when the cache expires.
    with _NET_CONN_LOCK:
        if _NET_CONN_ERR_TS > 0.0 and (now - _NET_CONN_ERR_TS) < _NET_CONN_CACHE_TTL_S:
            return None
        if _NET_CONN_CACHE_TS > 0.0 and (now - _NET_CONN_CACHE_TS) < _NET_CONN_CACHE_TTL_S:
            hit = _NET_CONN_CACHE.get(key)
            if hit is not None:
                return hit

        table: dict[tuple[str, int, int], int] = {}
        try:
            for conn in _psutil.net_connections(kind="tcp"):
                if not conn.pid or not conn.laddr:
                    continue
                lip = _normalize_ip(getattr(conn.laddr, "ip", ""))
                if not _is_loopback(lip):
                    continue
                rport = int(conn.raddr.port) if conn.raddr else 0
                pid = int(conn.pid)
                table[(lip, int(conn.laddr.port), rport)] = pid
                table[(lip, int(conn.laddr.port), 0)] = pid
        except Exception:
            _NET_CONN_CACHE = {}
            _NET_CONN_CACHE_TS = 0.0
            _NET_CONN_ERR_TS = time.monotonic()
            return None

        _NET_CONN_CACHE = table
        _NET_CONN_CACHE_TS = time.monotonic()
        _NET_CONN_ERR_TS = 0.0
        return table.get(key)


def _parse_proc_net_tcp_inode(lines, client_ip: str, client_port: int, server_port: int, *, is_v6: bool = False) -> str | None:
    """Find the socket inode in Linux `/proc/net/tcp` or `/proc/net/tcp6` matching a loopback client socket.
    Reads only matching rows — avoids `psutil.net_connections()` scanning every process socket (~70 ms, #12820)."""
    want_lport = f"{int(client_port):04X}"
    want_rport = f"{int(server_port):04X}" if server_port else None
    try:
        want_ip = ipaddress.ip_address(client_ip)
    except ValueError:
        return None
    if not is_v6:
        b = want_ip.packed
        # Linux /proc/net/tcp encodes IPv4 as host-order 32-bit hex (little-endian on x86/arm64).
        want_hex = f"{struct.unpack('<I', b)[0]:08X}" if sys.byteorder == "little" else f"{struct.unpack('>I', b)[0]:08X}"
        want_addrs = (want_hex,)
    else:
        b = want_ip.packed
        if sys.byteorder == "little":
            words = struct.unpack("<4I", b)
        else:
            words = struct.unpack(">4I", b)
        want_hex = "".join(f"{w:08X}" for w in words)
        # Dual-stack IPv6 sockets may also match ::ffff:127.0.0.1 if passed mapped
        want_addrs = (want_hex,)
    fallback_inode = None
    for idx, line in enumerate(lines):
        if idx == 0:
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        # state 01=ESTABLISHED, 08=CLOSE_WAIT
        if parts[3] not in ("01", "08"):
            continue
        laddr, sep, lport = parts[1].partition(":")
        if not sep or lport.upper() != want_lport:
            continue
        if laddr.upper() not in want_addrs:
            continue
        inode = parts[9]
        if not inode or inode == "0":
            continue
        if want_rport:
            _, rsep, rport = parts[2].partition(":")
            if rsep and rport.upper() == want_rport:
                return inode
            if fallback_inode is None:
                fallback_inode = inode
        else:
            return inode
    return fallback_inode


def _linux_pid_for_inode(inode: str, *, proc_root: str = "/proc") -> int | None:
    """Resolve a single Linux socket inode (`socket:[<inode>]`) to its owning PID, stopping on first match."""
    target = f"socket:[{inode}]"
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        fd_dir = os.path.join(proc_root, name, "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(os.path.join(fd_dir, fd)) == target:
                    return int(name)
            except OSError:
                continue
    return None


def _linux_pid_for_loopback_port(client_ip: str, client_port: int, server_port: int, *, proc_root: str = "/proc") -> int | None:
    """Fast targeted Linux loopback socket -> PID resolver using `/proc/net/tcp{,6}` + `/proc/<pid>/fd` (<1 ms, #12820)."""
    if not client_port:
        return None
    ip_norm = _normalize_ip(client_ip)
    is_v6 = ":" in ip_norm
    key = (ip_norm, int(client_port), int(server_port or 0))
    now = time.monotonic()
    with _LINUX_TCP_LOCK:
        hit = _LINUX_TCP_CACHE.get(key)
        if hit is not None and (now - hit[0]) < _LINUX_TCP_CACHE_TTL_S:
            return hit[1]
    tcp_path = os.path.join(proc_root, "net", "tcp6" if is_v6 else "tcp")
    try:
        with open(tcp_path, encoding="ascii", errors="ignore") as fh:
            inode = _parse_proc_net_tcp_inode(fh, ip_norm, client_port, server_port, is_v6=is_v6)
    except OSError:
        return None
    pid = _linux_pid_for_inode(inode, proc_root=proc_root) if inode else None
    with _LINUX_TCP_LOCK:
        if len(_LINUX_TCP_CACHE) >= _LINUX_TCP_CACHE_MAX:
            _LINUX_TCP_CACHE.clear()
        _LINUX_TCP_CACHE[key] = (time.monotonic(), pid)
    return pid


def _lookup_local_pid(client_ip: str, client_port: int, server_port: int) -> int | None:
    if sys.platform == "win32":
        pid = _win_pid_for_loopback_port(client_ip, client_port, server_port)
        if pid is not None:
            return pid
    elif sys.platform.startswith("linux"):
        return _linux_pid_for_loopback_port(client_ip, client_port, server_port)
    return _psutil_pid_for_loopback_port(client_ip, client_port, server_port)


def _win_image_name(pid: int) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        _, kernel32, wintypes = _get_win_apis()
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            buf = ctypes.create_unicode_buffer(1024)
            sz = wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(sz)):
                return buf.value
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None
    return None


def _extract_script_name(args: list[str]) -> str | None:
    for arg in args[1:8]:
        s = str(arg).strip()
        if not s or s.startswith("-"):
            continue
        low = s.lower()
        if low.endswith((".py", ".ps1", ".js", ".mjs", ".cjs", ".ts", ".sh")):
            return os.path.basename(s)
    return None


def _match_proc_rules(haystack: str) -> tuple[str, str] | None:
    low = haystack.lower()
    for needle, label, kind in _PROC_RULES:
        if needle in low:
            return label, kind
    return None


def _inspect_pid(pid: int, *, detail: bool = False) -> dict | None:
    now = time.monotonic()
    with _PROC_CACHE_LOCK:
        cached = _PROC_CACHE.get(pid)
        if cached is not None:
            ts, has_detail, cached_info = cached
            if (now - ts) < _PROC_CACHE_TTL_S and (not detail or has_detail):
                return dict(cached_info)
            if (now - ts) >= _PROC_CACHE_TTL_S:
                _PROC_CACHE.pop(pid, None)

    info: dict = {"pid": pid}
    transient_exe = ""
    transient_cmdline = ""
    transient_ancestors = ""

    if _psutil is not None:
        try:
            proc = _psutil.Process(pid)
            info["name"] = proc.name()
            try:
                transient_exe = proc.exe() or ""
            except Exception:
                pass
            try:
                args = proc.cmdline()
                if args:
                    transient_cmdline = " ".join(str(a) for a in args[:10])
                    script = _extract_script_name(args)
                    if script:
                        info["script"] = script
            except Exception:
                pass
            if detail:
                try:
                    cwd = proc.cwd()
                    if cwd:
                        info["cwd"] = os.path.basename(cwd.rstrip("\\/")) or cwd
                except Exception:
                    pass
                if "cwd" not in info and transient_cmdline:
                    m = _PATCH_PATH_RE.search(transient_cmdline)
                    if m:
                        wname = _workspace_name_from_path(m.group(1))
                        if wname:
                            info["cwd"] = wname
            # Walk up to 3 ancestors to catch GUI/terminal parents (e.g. ZCode.exe -> node.exe).
            parents: list[str] = []
            cur = proc
            for _ in range(3):
                try:
                    par = cur.parent()
                except Exception:
                    par = None
                if par is None or par.pid == cur.pid:
                    break
                try:
                    pname = par.name()
                    parents.append(f"{pname} ({par.pid})")
                except Exception:
                    break
                cur = par
            if parents:
                info["parent"] = " ← ".join(parents[:2])
                transient_ancestors = " ".join(parents)
        except Exception:
            pass

    if "name" not in info:
        img = _win_image_name(pid)
        if img:
            transient_exe = img
            info["name"] = os.path.basename(img)
        else:
            return None

    # Match process signatures transiently; raw command lines and full paths are never cached or exposed.
    matched = _match_proc_rules(" ".join((info.get("name", ""), transient_exe, transient_cmdline, transient_ancestors)))
    if matched:
        info["matched_client"], info["matched_kind"] = matched

    with _PROC_CACHE_LOCK:
        # Actively evict expired entries so stale PIDs are not retained indefinitely.
        expired = [k for k, (ts, _, _) in _PROC_CACHE.items() if (now - ts) >= _PROC_CACHE_TTL_S]
        for k in expired:
            _PROC_CACHE.pop(k, None)
        if len(_PROC_CACHE) >= _PROC_CACHE_MAX:
            _PROC_CACHE.clear()
        _PROC_CACHE[pid] = (now, bool(detail), dict(info))
    return info


# ------------------------------------------------------------------ request payload extraction
def _text_of_content(content, max_chars: int = _TEXT_FETCH_CAP) -> str:
    if isinstance(content, str):
        return content[:max_chars] if len(content) > max_chars else content
    if isinstance(content, list):
        parts: list[str] = []
        total = 0
        for item in content:
            if total >= max_chars:
                break
            if isinstance(item, str):
                chunk = item[: max_chars - total]
                parts.append(chunk)
                total += len(chunk) + 1
            elif isinstance(item, dict):
                t = item.get("text") or item.get("input_text")
                if isinstance(t, str) and item.get("type") not in ("tool_result", "tool_use"):
                    chunk = t[: max_chars - total]
                    parts.append(chunk)
                    total += len(chunk) + 1
        return " ".join(parts)
    return ""


def _strip_leading_injected_block(raw: str) -> str:
    """Fast O(N) strip of a leading <system-reminder>...</system-reminder> larger than _CLEAN_SAMPLE_CAP."""
    s = raw.lstrip()
    low = s[:32].lower()
    for tag in ("system-reminder", "environment_details", "environment_context"):
        if low.startswith(f"<{tag}"):
            end_tag = f"</{tag}>"
            idx = s.lower().find(end_tag, 0, 262144)
            if idx != -1:
                return s[idx + len(end_tag):]
            break
    return raw


def _clean_user_text(raw: str) -> str:
    """Strip harness-injected reminders / timestamps so topic & hint reflect actual user text."""
    if not raw:
        return ""
    if len(raw) > _CLEAN_SAMPLE_CAP and "<" in raw[:64]:
        raw = _strip_leading_injected_block(raw)
    sample = raw[:_CLEAN_SAMPLE_CAP]
    if "<USER_REQUEST>" in sample:
        m = _USER_REQUEST_RE.search(sample)
        if m:
            sample = m.group(1)
    cleaned = _INJECTED_TAG_RE.sub(" ", sample) if "<" in sample else sample
    kept: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if any(low.startswith(p) for p in _INJECTED_LINE_PREFIXES):
            continue
        kept.append(s)
        if len(kept) >= 8:
            break
    return _WS_RE.sub(" ", " ".join(kept)).strip()


def _has_image_part(content) -> bool:
    return isinstance(content, list) and any(
        isinstance(x, dict) and x.get("type") in ("image", "image_url", "input_image")
        for x in content[:32]
    )


def _extract_prompt_signals(path: str, req: dict, *, detail: bool = False) -> tuple[str, str, str, str | None, str]:
    """Return (system_prefix, first_user_prefix, latest_user_text, cwd_hint, shape_summary)."""
    if not isinstance(req, dict):
        return "", "", "", None, ""
    sys_parts: list[str] = []
    first_user = ""
    latest_user = ""
    raw_first_user = ""
    has_image = False
    cwd_explicit: str | None = None
    proj_hit: str | None = None
    meta_budget = _META_BUDGET_CHARS if detail else 0

    def _scan_cwd_meta(txt: str) -> None:
        nonlocal cwd_explicit, proj_hit, meta_budget
        if not detail or meta_budget <= 0 or not txt or cwd_explicit is not None:
            return
        scan = txt[: min(len(txt), meta_budget, _CLEAN_SAMPLE_CAP)]
        meta_budget -= len(scan)
        if any(k in scan for k in ("Working directory", "working directory", "Workspace", "workspace", "cwd", "CWD")):
            for m in _CWD_HINT_RE.finditer(scan):
                name = _workspace_name_from_path(m.group(1))
                if name:
                    cwd_explicit = name
                    return
        if "Instructions from:" in scan or "instructions from:" in scan:
            for m in _INSTR_FROM_RE.finditer(scan):
                raw = m.group(1).strip()
                low = raw.lower()
                if any(skip in low for skip in ("/.dsh/", "\\.dsh\\", "/.claude/", "\\.claude\\", "user-global")):
                    continue
                name = _workspace_name_from_path(raw)
                if name:
                    proj_hit = name

    def _record_user(txt: str, *, want_latest: bool) -> None:
        nonlocal first_user, latest_user, raw_first_user
        if not txt or not txt.strip():
            return
        _scan_cwd_meta(txt)
        if not raw_first_user:
            raw_first_user = txt[:512]
        if first_user and not want_latest:
            return
        cleaned = _clean_user_text(txt)
        if not cleaned:
            return
        if not first_user:
            first_user = cleaned[:512]
        if want_latest:
            latest_user = cleaned[:512]

    def _iter_bounded(items: list) -> list[tuple[int, object, bool]]:
        """Inspect leading items (up to first user message, capped at 16) plus tail 4 turns."""
        n = len(items)
        if n <= 8:
            return [(i, items[i], True) for i in range(n)]
        # Advance head_end past leading system/developer/tool items until at least one user item is covered.
        head_end = 4
        max_head = min(16, n - 4)
        has_head_user = any(
            isinstance(items[i], str) or (isinstance(items[i], dict) and items[i].get("role") == "user")
            for i in range(head_end)
        )
        while not has_head_user and head_end < max_head:
            item = items[head_end]
            head_end += 1
            if isinstance(item, str) or (isinstance(item, dict) and item.get("role") == "user"):
                has_head_user = True
        tail_start = max(head_end, n - 4)
        chosen: list[tuple[int, object, bool]] = [(i, items[i], False) for i in range(head_end)]
        chosen.extend((i, items[i], True) for i in range(tail_start, n))
        return chosen

    if path == "/v1/responses":
        instr = req.get("instructions")
        if isinstance(instr, str):
            sys_parts.append(instr[:512])
            _scan_cwd_meta(instr)
        inp = req.get("input")
        if isinstance(inp, str):
            _record_user(inp, want_latest=detail)
        elif isinstance(inp, list):
            for _, msg, in_tail in _iter_bounded(inp):
                if isinstance(msg, str):
                    _record_user(msg, want_latest=detail and in_tail)
                elif isinstance(msg, dict):
                    role = str(msg.get("role") or "")
                    content = msg.get("content")
                    if not has_image and _has_image_part(content):
                        has_image = True
                    if role in ("system", "developer"):
                        if len(sys_parts) < 2:
                            txt = _text_of_content(content)
                            if txt:
                                sys_parts.append(txt[:512])
                                _scan_cwd_meta(txt)
                    elif role == "user":
                        if not first_user or (detail and in_tail):
                            txt = _text_of_content(content)
                            if txt:
                                _record_user(txt, want_latest=detail and in_tail)
    else:
        top_sys = req.get("system")
        if top_sys:
            stxt = _text_of_content(top_sys)
            sys_parts.append(stxt[:512])
            _scan_cwd_meta(stxt)
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for _, msg, in_tail in _iter_bounded(msgs):
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "")
                content = msg.get("content")
                if not has_image and _has_image_part(content):
                    has_image = True
                if role in ("system", "developer"):
                    if len(sys_parts) < 2:
                        txt = _text_of_content(content)
                        if txt:
                            sys_parts.append(txt[:512])
                            _scan_cwd_meta(txt)
                elif role == "user":
                    if not first_user or (detail and in_tail):
                        txt = _text_of_content(content)
                        if txt:
                            _record_user(txt, want_latest=detail and in_tail)

    if not first_user and raw_first_user:
        first_user = raw_first_user

    tools = req.get("tools")
    n_tools = len(tools) if isinstance(tools, list) else 0
    shape_bits: list[str] = []
    if n_tools:
        shape_bits.append(f"{n_tools} tools")
    if has_image:
        shape_bits.append("vision")
    shape_bits.append("stream" if req.get("stream") else "non-stream")
    max_tok = req.get("max_completion_tokens") or req.get("max_tokens") or req.get("max_output_tokens")
    if isinstance(max_tok, int) and 0 < max_tok <= 1024:
        shape_bits.append(f"max={max_tok}")
    cwd_hint = cwd_explicit or proj_hit
    return "\n".join(sys_parts)[:512], first_user, latest_user, cwd_hint, " · ".join(shape_bits)


def _extract_native_session(headers, req: dict) -> tuple[str | None, str | None]:
    for hname in ("X-Strata-Session", "X-Session-Id", "X-Conversation-Id"):
        val = _header(headers, hname, decode_pct=(hname == "X-Strata-Session"))
        if val:
            return val, "header"
    if not isinstance(req, dict):
        return None, None
    meta = req.get("metadata")
    if isinstance(meta, dict):
        for k in ("session_id", "conversation_id", "user_id"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), f"metadata.{k}"
    for k in ("prompt_cache_key", "previous_response_id", "user"):
        v = req.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip(), k
    return None, None


def _workspace_name_from_path(raw_path: str) -> str | None:
    if not raw_path:
        return None
    cleaned = raw_path.strip().strip("\"'`").rstrip("\\/")
    if not cleaned:
        return None
    parts = [p for p in re.split(r"[\\/]+", cleaned) if p and not p.endswith(":")]
    if not parts:
        return None
    # Drop filename if the last segment looks like a file (e.g. AGENTS.md, config.yml).
    if "." in parts[-1] and not parts[-1].startswith("."):
        parts = parts[:-1]
    for seg in reversed(parts):
        if seg.lower() not in _GENERIC_DIRS and len(seg) <= 48:
            return seg
    return None


def _resolve_client_name(headers, is_own_page: bool, is_local: bool, proc: dict | None, path: str) -> tuple[str, str, str | None]:
    """Return (client_display_name, kind, explicit_label)."""
    explicit_app = _header(headers, "X-Strata-App", decode_pct=True) or _header(headers, "X-Client-Name", decode_pct=True)
    explicit_title = _header(headers, "X-Strata-Title", decode_pct=True) or _header(headers, "X-Title", decode_pct=True)
    ua = _header(headers, "User-Agent")
    ua_low = ua.lower()

    if explicit_app:
        return _compact_text(explicit_app, 36), "client", _compact_text(explicit_title, 48) if explicit_title else None

    if is_own_page and not any(k in ua_low for k in ("deepseek-harness", "claude-cli", "codex", "python", "curl")):
        return "Web UI", "strata-web", _compact_text(explicit_title, 48) if explicit_title else None

    if explicit_title:
        # OpenRouter-style clients (Cherry Studio, Cline, Roo Code, etc.) send X-Title as app name.
        title_clean = _compact_text(explicit_title, 36)
        if not any(k in ua_low for k in ("deepseek-harness", "claude-cli", "codex")):
            return title_clean, "client", None

    # Anthropic CLI marker header
    if _header(headers, "x-app").lower() == "cli" and ("anthropic" in ua_low or path == "/v1/messages"):
        return "Claude", "cli", _compact_text(explicit_title, 48) if explicit_title else None

    for needle, label, kind in _UA_RULES:
        if needle in ua_low:
            return label, kind, _compact_text(explicit_title, 48) if explicit_title else None

    # Inspect local process classification & parent chain when UA is generic (node, python-httpx, etc.)
    if proc:
        if proc.get("matched_client"):
            return str(proc["matched_client"]), str(proc.get("matched_kind") or "client"), (
                _compact_text(explicit_title, 48) if explicit_title else None
            )
        matched = _match_proc_rules(" ".join(str(proc.get(k) or "") for k in ("name", "parent")))
        if matched:
            return matched[0], matched[1], _compact_text(explicit_title, 48) if explicit_title else None
        pname = str(proc.get("name") or "")
        plow = pname.lower()
        script = proc.get("script")
        if plow.startswith("python"):
            return (f"Python ({script})" if script else "Python"), "script", None
        if plow in ("node.exe", "node"):
            return (f"Node ({script})" if script else "Node"), "script", None
        if plow in ("pwsh.exe", "powershell.exe", "pwsh"):
            return (f"PowerShell ({script})" if script else "PowerShell"), "script", None
        if plow in ("curl.exe", "curl"):
            return "curl", "script", None
        if pname:
            return os.path.splitext(pname)[0], "client", None

    # Fallback: clean first product token from User-Agent
    if ua:
        token = ua.split()[0]
        if token.lower().startswith("mozilla/"):
            return ("Browser" if is_local else "LAN Browser"), "browser", None
        return _compact_text(token.split("/", 1)[0], 28), "client", None

    return ("Local client" if is_local else "LAN client"), ("client" if is_local else "lan"), None


def identify_caller(
    headers,
    client_address,
    server_port: int,
    path: str,
    req: dict,
    *,
    detail: bool = False,
    proc_lookup: bool = False,
) -> dict:
    """Build a compact, JSON-serializable caller attribution dict for one inference request.

    OS process lookup (`proc_lookup`) is strictly opt-in and OFF by default (G-33, #12820) so normal
    local requests pay zero process-table overhead and never inspect host PIDs unless enabled."""
    raw_ip = client_address[0] if isinstance(client_address, (tuple, list)) and len(client_address) >= 1 else ""
    client_port = int(client_address[1]) if isinstance(client_address, (tuple, list)) and len(client_address) >= 2 else 0
    ip = _normalize_ip(raw_ip)
    is_local = _is_loopback(ip)

    origin = _header(headers, "Origin").rstrip("/")
    host = _header(headers, "Host")
    is_own_page = bool(origin) and bool(host) and origin.split("://", 1)[-1].lower() == host.lower()

    proc = None
    if proc_lookup and is_local and not is_own_page and client_port:
        pid = _lookup_local_pid(ip, client_port, server_port)
        if pid is not None:
            proc = _inspect_pid(pid, detail=detail)

    client_name, kind, explicit_label = _resolve_client_name(headers, is_own_page, is_local, proc, path)
    sys_prefix, first_user, latest_user, cwd_hint, shape = _extract_prompt_signals(path, req, detail=detail)
    native_sid, sid_src = _extract_native_session(headers, req)
    if native_sid:
        thread = _short_hash(client_name, native_sid)
        thread_source = sid_src or "session"
    elif is_own_page:
        thread = _short_hash("strata-web", first_user or sys_prefix)
        thread_source = "strata-web"
    else:
        thread = _short_hash(client_name, sys_prefix, first_user)
        thread_source = "prefix-hash"

    transport = "strata-web" if is_own_page else ("local" if is_local else "lan")
    ua = _compact_text(_header(headers, "User-Agent"), 72)

    out: dict = {
        "client": client_name,
        "kind": kind,
        "thread": thread,
        "thread_source": thread_source,
        "transport": transport,
        "ip": ip or None,
        "dialect": path,
        "shape": shape or None,
    }
    if explicit_label:
        out["label"] = explicit_label
    if ua:
        out["ua"] = ua
    if proc:
        out["pid"] = proc.get("pid")
        out["proc"] = proc.get("name")
        if proc.get("parent"):
            out["parent"] = proc["parent"]
        if proc.get("script"):
            out["script"] = proc["script"]

    if detail:
        cwd = (proc.get("cwd") if proc else None) or cwd_hint
        ws_hdr = _header(headers, "X-Strata-Workspace", decode_pct=True)
        if ws_hdr:
            ws_parts = [p for p in re.split(r"[\\/]+", ws_hdr.strip().rstrip("\\/")) if p and not p.endswith(":")]
            cwd = ws_parts[-1] if ws_parts else ws_hdr
        if cwd:
            out["cwd"] = _compact_text(cwd, 48)
        topic_src = first_user or latest_user
        if topic_src:
            out["topic"] = _compact_text(topic_src, 48)
        hint_src = latest_user or first_user
        if hint_src:
            out["hint"] = _compact_text(hint_src, 48)

    return out
