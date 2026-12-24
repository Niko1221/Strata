#!/usr/bin/env python3
"""tools/strata_mcp.py - an MCP server that lets an AI assistant install, start, check and stop Strata.

    claude mcp add strata -- python /path/to/Strata/tools/strata_mcp.py

Add it to Claude Code, Claude Desktop, Cursor, VS Code, Codex ... (docs/MCP_SERVER.md has every client's snippet) and
ask your AI "install Strata for this PC", "start Strata", "is Strata running?".  It speaks MCP (JSON-RPC 2.0, one
message per line) over stdin/stdout, uses the Python standard library only (it runs before setup made .venv; Python
3.10 or newer), and offers a fixed set of tools: strata_status, strata_models, strata_install, strata_start,
strata_stop, strata_logs, strata_benchmark, strata_connect_info.

Safety: no tool takes a shell command or a free path.  Every argument is checked against setup.py's own choices
(models, families, contexts ...); the only path argument (install's data_dir) must be the Strata data folder, a folder
inside the Strata folder, or a new folder named Strata* outside the system folders.  Setup and the model run as
background processes this server starts itself; it keeps their process id and start time in .strata-mcp/ and only
ever stops a process it started (a Strata started elsewhere, e.g. from its own window, is only asked over its API to
unload the model).

Not to be confused with serve/mcp.py: that is Strata's MCP *client* (the model calling your tools from the chat page).
This file is an MCP *server* for the AI assistant you already use.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import glob
import hashlib
import importlib.machinery
import importlib.util
import itertools
import json
import os
import platform
import re
import shutil
import stat
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

PROTOCOL = "2025-06-18"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")   # the revisions this server answers in
VERSION = "0.1.0"
WIN = os.name == "nt"
_INSTALL_SEQ = itertools.count(1)
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
# The desktop app runs this under Strata Control's Python (STRATA_CONTROL_INSTALL=1): the install runs on that Python, makes no
# .venv and installs no package (setup.py's own CONTROL mode).
CONTROL = os.environ.get("STRATA_CONTROL_INSTALL") == "1"
DEFAULT_PORT = 8080
STATE_DIR = ".strata-mcp"                             # in the Strata folder (git-ignored)

# What setup.py offers, used only when setup.py cannot be imported (the numbers are setup's MODELS / FAMILIES /
# CONTEXTS; tools/test_strata_mcp.py checks they still match).
FALLBACK_MODELS = {
    "Q2_0": {"about": "2-bit, the fastest", "download_gb": 66.4, "ram_gb": 48, "arena_gb": 34.0, "families": ("qwen",)},
    "IQ2_XS": {"about": "2-bit i-quant, a little better quality, close in speed", "download_gb": 68.0, "ram_gb": 48,
               "arena_gb": 35.5},
    "IQ3_XXS": {"about": "3-bit i-quant, better quality, slower (more CPU work per token)", "download_gb": 75.8,
                "ram_gb": 60, "arena_gb": 42.9},
    "IQ3_S": {"about": "3.5-bit i-quant, the best quality (matches the full model), the slowest; needs a 64 GB PC "
                       "with little else running", "download_gb": 83.6, "ram_gb": 62, "arena_gb": 50.3},
    "IQ1_M": {"about": "the Coder's only size: half the experts, stored like IQ3_S (3.5 bits)", "download_gb": 58.4,
              "ram_gb": 32, "arena_gb": 23.4, "families": ("coder",)},
    "UD-IQ4_XS": {"about": "~4-bit i-quant (Unsloth Dynamic), between IQ3_S and UD-Q4_K_XL in quality; on a PC with "
                           "less than ~80 GB of RAM part of its experts are read from the SSD",
                  "download_gb": 93.7, "ram_gb": 48, "arena_gb": 59.5, "families": ("unsloth",), "budget": True,
                  "vision": True},
    "UD-Q4_K_XL": {"about": "4-bit (Unsloth Dynamic): K-quant experts, between UD-IQ4_XS and UD-Q5_K_XL in quality",
                   "download_gb": 111.3, "ram_gb": 48, "arena_gb": 77.0, "families": ("unsloth",), "budget": True,
                   "vision": True},                       # #967: images allowed (setup warns: untested with this file)
    "UD-Q5_K_XL": {"about": "5-bit (Unsloth Dynamic): Q5_K experts with Q8_0 downs, close to Q8_0 in quality",
                   "download_gb": 158.3, "ram_gb": 108, "arena_gb": 98.4, "families": ("unsloth",), "budget": True,
                   "vision": True},
    "UD-Q6_K_XL": {"about": "6-bit (Unsloth Dynamic): Q6_K experts with Q8_0 downs",
                   "download_gb": 169.2, "ram_gb": 118, "arena_gb": 109.2, "families": ("unsloth",), "budget": True,
                   "vision": True},
    "Q8_0": {"about": "8-bit, the reference quality (every expert Q8_0); for a 192 GB PC",
             "download_gb": 188.2, "ram_gb": 136, "arena_gb": 128.3, "families": ("unsloth",), "budget": True,
             "vision": True},
    # round 0214: Unsloth's v3.1 sets (setup.py MODELS; the about lines come with the wording commit)
    "UD-IQ1_M": {"about": "~1-bit (Unsloth Dynamic v3.1), the smallest download", "download_gb": 68.0, "ram_gb": 48, "arena_gb": 34.8, "families": ("unsloth",), "budget": True,
               "vision": True},
    "UD-Q2_0": {"about": "2-bit (Unsloth Dynamic v3.1)", "download_gb": 70.5, "ram_gb": 48, "arena_gb": 37.4, "families": ("unsloth",), "budget": True,
              "vision": True},
    "UD-IQ2_XS": {"about": "2-bit i-quant (Unsloth Dynamic v3.1)", "download_gb": 75.8, "ram_gb": 48, "arena_gb": 42.3, "families": ("unsloth",), "budget": True,
                "vision": True},
    "UD-Q2_K_XL": {"about": "2-bit (Unsloth Dynamic v3.1) with some 3-bit experts", "download_gb": 79.6, "ram_gb": 48, "arena_gb": 46.0, "families": ("unsloth",), "budget": True,
                 "vision": True},
    "UD-IQ3_XXS": {"about": "3-bit i-quant (Unsloth Dynamic v3.1)", "download_gb": 83.6, "ram_gb": 48, "arena_gb": 50.3, "families": ("unsloth",), "budget": True,
                 "vision": True},
    "UD-Q3_K_XL": {"about": "3-bit (Unsloth Dynamic v3.1) with some 4-bit experts", "download_gb": 89.5, "ram_gb": 48, "arena_gb": 56.2, "families": ("unsloth",), "budget": True,
                 "vision": True},
    "UD-IQ4_XS-v31": {"about": "~4-bit i-quant (Unsloth Dynamic v3.1), a newer file than UD-IQ4_XS with other tensor types", "download_gb": 93.7, "ram_gb": 48, "arena_gb": 60.4, "families": ("unsloth",), "budget": True,
                      "vision": True},
    "Gyro-S": {"about": "the smallest option, for PCs with little memory (27.6 GB of VRAM + RAM together); lower quality "
                        "than the 2-3-bit sizes, and the 2-bit Q2_0 decodes faster",
               "engine": (0, 1, 45, 1),
               "download_gb": 58.5, "ram_gb": 27.6, "arena_gb": 25.8, "families": ("gyro",), "mem_total": True,
               "vision": True},
    "Gyro-M": {"about": "about IQ3_XXS quality with about 20% less GPU memory (35 GB of VRAM + RAM together); decodes "
                        "about 16-21% slower than Q2_0 on 12 GB cards",
               "engine": (0, 1, 45, 1),
               "download_gb": 92.0, "ram_gb": 35.0, "arena_gb": 32.1, "families": ("gyro",), "mem_total": True,
               "vision": True},
    "NVFP4": {"about": "4-bit NVFP4 experts, GPTQ (sergqwer's strata-nvfp4 pack); RTX 50 has FP4 tensor cores, other "
                       "NVIDIA cards run it at 8-bit precision", "download_gb": 128.0, "ram_gb": 80, "arena_gb": 68.0,
              "families": ("nvfp4",), "vision": True},
    "NVFP4-NVIDIA": {"about": "NVIDIA's own NVFP4 checkpoint (plain rounding), converted by sergqwer; the same size "
                              "and speed as NVFP4", "download_gb": 128.0, "ram_gb": 80, "arena_gb": 68.0,
                     "families": ("nvfp4",), "vision": True},
    "NVFP4-QAD": {"about": "NVIDIA's FP4, trained for FP4 - slightly faster on short prompts; a 102 GB download "
                           "that this PC turns into a Strata pack once; it reads pictures",
                  "download_gb": 102.2, "ram_gb": 80, "arena_gb": 68.0, "families": ("nvfp4",), "vision": True},
}
FALLBACK_FAMILIES = {
    "qwen": {"title": "Qwen3.8-Flash-Next", "about": "the original model", "tag": ""},
    "swift": {"title": "Swift 1.5", "about": "thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its "
                                             "authors' numbers)", "tag": "swift-"},
    "coder": {"title": "Qwen3.8-Flash-Next Coder", "about": "half the experts (code, tools, images kept): needs ~32 GB "
                                                            "of RAM, faster; weaker outside coding", "tag": "coder-"},
    "unsloth": {"title": "Qwen3.8-Flash-Next (Unsloth)", "about": "UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_XS-v31, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL or Q8_0 "
                                                                  "(68 to 188 GB downloads): every expert in RAM from "
                                                                  "~50 GB (UD-IQ1_M) to ~136 GB (Q8_0) of RAM, else "
                                                                  "part of them read from the SSD",
                "tag": "unsloth-", "vision": True},
    "gyro": {"title": "Qwen3.8-Flash-Next (Gyro)", "about": "Gyro-S (27.6 GB of memory) and Gyro-M (35 GB): the smallest "
                                                              "sizes, for PCs with little memory; 58 and 92 GB "
                                                              "downloads (the files include the n-gram table)",
             "tag": "gyro-"},
    "nvfp4": {"title": "Qwen3.8-Flash-Next (NVFP4)", "about": "4-bit NVFP4 experts, NVIDIA cards; a 128 GB download, "
                                                              "~80 GB of RAM to keep every expert in RAM",
              "tag": "nvfp4-"},
    # Own-path and local-import families must validate in the desktop Control process when setup.py did not load.
    "deepseek41": {"title": "DeepSeek-V4.1-Flash", "about": "GSQ-RCO and splitter-split GGUF sets", "tag": "deepseek-v4.1-flash-", "multi_file": True},
    "glimmer": {"title": "Meta Muse-Glimmer 1.5 30B", "about": "strata-glimmer and strata-muse-glimmer native GGUF", "tag": "glimmer-", "own_path": True, "vision": True},
    "muse-glimmer": {"title": "Muse-Glimmer 1.5 30B (native)", "about": "MoE-4 and native Muse-Glimmer GGUF", "tag": "muse-glimmer-", "own_path": True},
    "universal": {"title": "Strata Universal Native GGUF", "about": "strata-universal: supported standard architectures and quant mixes", "tag": "universal-", "own_path": True, "universal": True},
    "hy4-flash": {"title": "HY-4 Flash", "tag": "hy4-flash-", "own_path": True},
    "inkling-2-mini": {"title": "Inkling-2-Mini", "tag": "inkling-2-mini-", "own_path": True, "vision": True},
    "ling-3.2-air": {"title": "Ling-3.2-Air", "tag": "ling-3.2-air-", "own_path": True},
    "nemochonk": {"title": "NemoChonk-Nano-95B-A7B", "tag": "nemochonk-", "own_path": True},
    "qwen4-35b-a3b": {"title": "Qwen4-35B-A3B", "tag": "qwen4-35b-a3b-", "own_path": True, "vision": True},
    "qwen4exp_q4_lite": {"title": "Qwen4-35B-A3B", "tag": "qwen4-35b-a3b-", "own_path": True, "vision": True},
}
OWN_PATH_ENGINE = (0, 1, 45)   # the first engine that runs Qwen3.6-35B-A3B with pictures and parallel requests (setup.py MIN_ENGINE note)
MEMORY_TIERS = ((62.0, "qwen", "IQ3_S"), (46.0, "qwen", "IQ3_XXS"), (38.0, "swift", "IQ2_XS"))   # as setup.py's: RAM + VRAM floors of the owner's 64 / 48 / 40 GB tiers
# #3425 (owner's rule, same as setup.py's TIER_SYSTEM_RESERVE_GB): the floors count RAM + VRAM less the 5 GB Windows and the system keep
TIER_SYSTEM_RESERVE_GB = 5.0
GYRO_ROOM_GB = 4.0     # recommend() suggests a Gyro size only when VRAM + RAM exceed its memory figure by this much
FALLBACK_CONTEXTS = [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288]
BENCH_PROMPT = ("Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle. "
                "Plain prose, no title.")

if WIN:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _QUERY, _TERMINATE, _SYNCHRONIZE, _STILL_ACTIVE = 0x1000, 0x0001, 0x00100000, 259

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_BREAKAWAY_FROM_JOB = 0x200, 0x08000000, 0x01000000


def ready_pack_dir(target: Path, md: dict) -> Path | None:
    """The repository folder used by setup.ready_where for a ready-made model pack."""
    repo = md.get("repo")
    return target / "models" / repo.replace("/", "--") if repo else None


def log(msg: str) -> None:
    """Diagnostics go to stderr: stdout carries only the protocol."""
    try:
        sys.stderr.write(f"[strata-mcp] {msg}\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


# ------------------------------------------------------------------------------------------------ processes
def proc_identity(pid) -> str | None:
    """A token for a RUNNING process: its start time (so a reused process id is never mistaken for ours), or None
    when no such process runs."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if WIN:
        h = _k32.OpenProcess(_QUERY, False, pid)
        if not h:
            return None
        try:
            code = wintypes.DWORD()
            if not _k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
                return None
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            if not _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            return f"win:{(c.dwHighDateTime << 32) | c.dwLowDateTime}"
        finally:
            _k32.CloseHandle(h)
    stat = Path(f"/proc/{pid}/stat")
    if _has_proc():
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            return None
        if fields[0] in ("Z", "X"):                     # a zombie has ended
            return None
        return f"linux:{fields[19]}"                    # field 22 of stat: the start time in clock ticks
    state = _ps_state(pid)                              # elsewhere (macOS: no /proc): ps says whether it runs; a zombie (an ended child
    if state is not None:                               # not reaped yet) answers kill(pid, 0) but has ended (lane 8, a Mac install that "ran" for ever)
        return "pid" if state and not state.startswith("Z") else None
    try:                                                # no ps either: alive, without a start time
        os.kill(pid, 0)
        return "pid"
    except OSError:
        return None


def _has_proc() -> bool:
    return Path("/proc/self/stat").exists()


def _ps_state(pid: int) -> str | None:
    """The process state letter(s) ps reports for the process ("S", "R+", "Z" ...), "" when no such process runs, None when ps cannot be asked."""
    try:
        done = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    out = done.stdout.strip()
    if done.returncode != 0 and not out:
        return ""                                       # ps: no such process
    return out


def proc_alive(pid, ident) -> bool:
    return bool(ident) and proc_identity(pid) == ident


def proc_terminate(pid, ident) -> bool:
    """Ask a process WE started to end (POSIX: SIGTERM, the server's clean path; Windows: TerminateProcess).  Never
    touches a process whose start time differs from the one recorded."""
    if not proc_alive(pid, ident):
        return False
    if WIN:
        h = _k32.OpenProcess(_TERMINATE | _QUERY, False, int(pid))
        if not h:
            return False
        try:
            return bool(_k32.TerminateProcess(h, 1))
        finally:
            _k32.CloseHandle(h)
    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except OSError:
        return False


def _writable_retry(func, path) -> bool:
    """Clear a read-only mark on this one path (Windows refuses to delete a read-only file or an empty read-only folder with
    WinError 5, #4089) and try once more. Only called for paths inside a model's planned removal. True when it is gone."""
    try:
        os.chmod(path, os.stat(path).st_mode | stat.S_IWRITE)
        func(path)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _rmtree_ignore_missing(func, path, exc_info):
    """shutil.rmtree error hook: a file that vanished while its folder was being removed is already gone; a read-only file or
    folder gets its mark cleared and one more try (#4089)."""
    exc = exc_info[1] if isinstance(exc_info, tuple) else exc_info
    if isinstance(exc, FileNotFoundError):
        return
    if isinstance(exc, PermissionError) and func in (os.unlink, os.remove, os.rmdir) and _writable_retry(func, path):
        return
    raise exc


def proc_children_map() -> dict:
    """Windows: {parent pid: [child pids]} of every running process (a Toolhelp snapshot); {} elsewhere or when it fails."""
    if not WIN:
        return {}
    snap = _k32.CreateToolhelp32Snapshot(0x2, 0)                  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return {}
    kids: dict = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            kids.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
            ok = _k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return kids


def proc_tree_snapshot(pid) -> list:
    """Every process below `pid` as [(pid, identity)], taken NOW: once a middle process of the tree ends, taskkill /T can no longer reach
    what it started (#3257: a cancelled install left tools/mtp_fetch.py writing).  Windows only; [] elsewhere (a process group does that)."""
    kids = proc_children_map()
    out, seen, todo = [], {int(pid)}, [int(pid)]
    while todo:
        for child in kids.get(todo.pop(), []):
            if child in seen:
                continue
            seen.add(child)
            ident = proc_identity(child)
            if ident:
                out.append((child, ident))
                todo.append(child)
    return out


def kill_snapshot(procs) -> None:
    """End what a proc_tree_snapshot() listed and still runs (the same process: its start time still matches)."""
    for pid, ident in reversed(list(procs)):
        if proc_alive(pid, ident):
            proc_terminate(pid, ident)


def proc_kill_tree(pid, ident) -> bool:
    """End a process WE started together with the processes it started (setup's pip / cmake, the engine)."""
    if not proc_alive(pid, ident):
        return False
    if WIN:
        tree = proc_tree_snapshot(pid)                  # before taskkill: it walks parent ids, and a break in the chain hides the rest
        r = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True,
                           creationflags=CREATE_NO_WINDOW)
        kill_snapshot(tree)
        return r.returncode == 0 or not proc_alive(pid, ident)
    try:
        os.killpg(int(pid), signal.SIGKILL)             # started as a session leader: its group is its own
        return True
    except OSError:
        try:
            os.kill(int(pid), signal.SIGKILL)
            return True
        except OSError:
            return False


def end_group_leftovers(pgid) -> None:
    """POSIX: after the server WE started (a session leader) is gone, end what is left of its process group - an
    engine it started but could not close (e.g. stopped while loading, before its own SIGTERM handler existed).
    While any member lives, the group id cannot belong to anybody else."""
    if WIN or not pgid:
        return
    for sig, wait in ((signal.SIGTERM, 20.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(int(pgid), sig)
        except OSError:
            return                                      # no such group left
        end = time.time() + wait
        while time.time() < end:
            try:
                os.killpg(int(pgid), 0)
            except OSError:
                return
            time.sleep(0.25)


def wait_gone(pid, ident, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not proc_alive(pid, ident):
            return True
        time.sleep(0.25)
    return not proc_alive(pid, ident)


def spawn_detached(cmd: list, cwd: Path, log_path: Path, env: dict | None = None) -> subprocess.Popen:
    """Start a background process whose output goes to log_path.  It keeps running when the AI client (and this
    server) ends: its own process group / session, no console window on Windows."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as logf:
        kw = dict(cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                  env=env, close_fds=True)
        if WIN:
            flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
            try:                                        # out of the AI client's job, if it lets us
                return subprocess.Popen(cmd, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **kw)
            except OSError:
                return subprocess.Popen(cmd, creationflags=flags, **kw)
        return subprocess.Popen(cmd, start_new_session=True, **kw)


def run_quiet(cmd, timeout=30) -> str:
    """A command's stdout ('' when it is missing or fails), without a console window flashing up on Windows."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                              creationflags=CREATE_NO_WINDOW if WIN else 0).stdout or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def read_tail(path: Path, lines: int, max_bytes: int = 512 * 1024) -> list[str]:
    """The last lines of a log; a progress line rewritten with \\r counts as its last version."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for raw in data.split("\n"):
        part = [p for p in raw.split("\r") if p.strip()]
        if part:
            out.append(part[-1].rstrip())
    return out[-lines:]


def dir_size_gb(path: Path, limit_files: int = 20000) -> float:
    total, n = 0, 0
    for base, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.stat(os.path.join(base, f)).st_size
            except OSError:
                pass
            n += 1
            if n >= limit_files:
                return round(total / 1e9, 1)
    return round(total / 1e9, 1)


# ------------------------------------------------------------------------------------------------ HTTP
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # localhost: never through a proxy


def http_json(url: str, method="GET", body=None, api_key=None, timeout=3.0):
    """(status, JSON or None); status 0 when nothing answers."""
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except (OSError, ValueError):
        return 0, None
    try:
        return status, json.loads(raw or b"null")
    except ValueError:
        return status, None


def port_accepts(port: int, host="127.0.0.1", timeout=0.4) -> bool:
    """True when something is listening on the port. A connect to a listening loopback port completes at once, whatever the program behind it
    is doing; a port nobody listens on takes about two seconds on Windows to say no (the whole HTTP timeout), so the status check asks this
    first and only then spends its longer timeouts (A9, 0.2.16 retest: 2.0 s of the app's first read was one closed port)."""
    import socket
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def port_free(port: int, host="127.0.0.1") -> bool:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------ validation
class ToolError(Exception):
    """A clear message for the AI (and its user): the tool result is an error, the server goes on."""


def check_schema(schema: dict, args) -> dict:
    """The tools' JSON schemas, enforced: object, known properties only, types, enums, ranges, patterns."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    props = schema.get("properties", {})
    for k in args:
        if k not in props:
            raise ToolError(f"unknown argument {k!r}; this tool takes: {', '.join(props) or 'no arguments'}")
    for k in schema.get("required", []):
        if k not in args:
            raise ToolError(f"missing argument {k!r}")
    for k, v in args.items():
        p = props[k]
        t = p.get("type")
        if t == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            if isinstance(v, float) and v.is_integer():
                v = args[k] = int(v)
            elif isinstance(v, str) and re.fullmatch(r"\d{1,7}", v.strip()):
                v = args[k] = int(v.strip())              # some clients send numbers as strings
            else:
                raise ToolError(f"{k} must be a whole number")
        if t == "boolean" and not isinstance(v, bool):
            if v in ("true", "false"):
                v = args[k] = v == "true"
            else:
                raise ToolError(f"{k} must be true or false")
        if t == "string":
            if not isinstance(v, str):
                raise ToolError(f"{k} must be a string")
            if len(v) > p.get("maxLength", 300) or "\x00" in v or "\n" in v or "\r" in v:
                raise ToolError(f"{k} is too long or contains control characters")
            if "pattern" in p and not re.fullmatch(p["pattern"], v):
                raise ToolError(f"{k}={v!r} is not valid ({p.get('description', p['pattern'])})")
        if "enum" in p and v not in p["enum"]:
            raise ToolError(f"{k} must be one of: {', '.join(map(str, p['enum']))} (got {v!r})")
        if t == "integer":
            if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
                raise ToolError(f"{k} must be between {p.get('minimum')} and {p.get('maximum')} (got {v})")
    return args


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def norm(p) -> Path:
    """A path to compare: absolute, links and Windows' short names (AI-SER~1) resolved, case folded on Windows."""
    return Path(os.path.normcase(os.path.realpath(os.path.abspath(str(p)))))


def mounted_drive(n: Path) -> bool:
    """A drive the desktop mounted for the person: /run/media/<user>/<drive>/..., inside /run but not system state."""
    return not WIN and is_inside(n, norm("/run/media")) and n != norm("/run/media")


def system_folders() -> list[Path]:
    if WIN:
        env = [os.environ.get(k) for k in ("SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramData",
                                            "ProgramW6432")]
        return [norm(p) for p in env if p]
    return [norm(p) for p in ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/proc", "/run", "/sbin",
                              "/sys", "/usr", "/var", "/snap")]


# ------------------------------------------------------------------------------------------------ Strata
def _intel_route_here(md: dict | None = None, model: str | None = None, family: str | None = None) -> bool:
    """Can the Intel route of this model family run on this PC (strata_control/intel_app.py route_here: Linux, or the family's Windows switch)?  Never raises."""
    try:
        from strata_control import intel_app
        return bool(intel_app.route_here(intel_app.family_kind(md), model=model, family=family))
    except Exception:                                           # noqa: BLE001
        return True


# Catalog constructs fresh Strata objects. Share the compiled code of this checkout's
# setup.py only. Its globals, environment-dependent tables and feed remain per instance.
_SETUP_CODE = None
_SETUP_CODE_LOCK = threading.RLock()


def _exec_setup(spec, module):
    global _SETUP_CODE
    loader = spec.loader
    path = str(DEFAULT_ROOT / "setup.py")
    if (type(loader) is not importlib.machinery.SourceFileLoader or
            spec.origin != path or loader.path != path or str(Path(path).resolve()) != path):
        # An explicit source tree or a custom loader keeps its normal import behavior.
        loader.exec_module(module)
        return

    # Read once. The bytes we compare are the bytes compiled, even for a same-size
    # edit with restored timestamps. Never retain a module, a loader or the source.
    source = loader.get_data(path)
    key = (path, hashlib.sha256(source).digest())
    with _SETUP_CODE_LOCK:
        entry = _SETUP_CODE
        if entry is None or entry[0] != key:
            code = loader.source_to_code(source, path)
            _SETUP_CODE = (key, code)
        else:
            code = entry[1]
    # As in SourceFileLoader.exec_module, execute in the new module's namespace.
    # The caller still handles stdout, import failures and post-import setup.
    exec(code, module.__dict__)


class Strata:
    """One Strata folder: what is installed there, the PC, and the processes this server started."""

    def __init__(self, root: Path | str = DEFAULT_ROOT, src: Path | str | None = None):
        self.root = Path(root).resolve()
        # where setup.py, tools/ and serve/ are (the app: inside Strata Control); `root` is where the installs live
        self.src = Path(src).resolve() if src else self.root
        self.state_dir = self.root / STATE_DIR
        self.lock = threading.Lock()                    # install / start / stop one at a time
        self.children: list[subprocess.Popen] = []      # reaped now and then (no zombies on POSIX)
        self._setup = None
        self._setup_tried = False
        self._hw_cache = None
        self._hw_lock = threading.Lock()                # hardware(): one background refresh at a time (#7183)
        self._hw_refreshing = False
        self._hw_thread: threading.Thread | None = None
        # tests: the interpreter that runs setup / the server. The app's Control runs the installer on its own Python.
        self.python_override: str | None = sys.executable if CONTROL else None
        self.health_timeout = 2.0

    # ---- setup.py's own tables and logic
    def setup_module(self):
        """setup.py imported as a module (its tables and its pure checks), or None.  Its command runner is replaced
        by one without console windows; nothing of its install path runs."""
        if not self._setup_tried:
            self._setup_tried = True
            try:
                if str(self.src) not in sys.path:
                    sys.path.insert(0, str(self.src))   # setup.py imports strata_control
                spec = importlib.util.spec_from_file_location("strata_setup_for_mcp", self.src / "setup.py")
                mod = importlib.util.module_from_spec(spec)
                real = sys.stdout
                sys.stdout = sys.stderr                 # nothing it prints may reach the protocol stream
                try:
                    _exec_setup(spec, mod)
                finally:
                    sys.stdout = real
                if all(hasattr(mod, a) for a in ("MODELS", "FAMILIES", "CONTEXTS")):
                    mod.out = lambda cmd: run_quiet(cmd, 60)
                    self._setup = mod
                    if hasattr(mod, "feed_models_setup"):
                        try:                            # the signed feed's models (the last verified list; nothing is fetched here), after the built-in ones
                            mod.feed_models_setup(fetch=False)
                        except Exception as e:          # noqa: BLE001
                            log(f"the feed's model list was not added: {e}")
            except (Exception, SystemExit) as e:        # noqa: BLE001 - any failure: the built-in tables
                log(f"setup.py could not be imported ({e}); using the built-in model table")
        return self._setup

    def tables(self):
        s = self.setup_module()
        if s is not None:
            return (dict(s.MODELS), {**s.FAMILIES, **self.own_families()}, list(s.CONTEXTS), "setup.py")
        extra_fam, extra_mod = install_catalog_extras(self)
        return ({**FALLBACK_MODELS, **extra_mod}, {**FALLBACK_FAMILIES, **extra_fam}, FALLBACK_CONTEXTS, "built-in table (setup.py not importable)")

    def install_tool_tables(self):
        """Model/family lists for strata_install JSON schema and install_plan (includes local-import ids setup may omit)."""
        models, families, contexts, src = self.tables()
        extra_fam, extra_mod = install_catalog_extras(self)
        return ({**models, **extra_mod}, {**families, **extra_fam}, contexts, src)

    def own_families(self) -> dict:
        """setup.py's OWN_PATH_FAMILIES (Qwen3.6-35B-A3B): families with an engine path of their own.  They are not in FAMILIES
        (whose entries are Flash-Next files with packs), so the model list used to leave them out and the app's Qwen3.6 page
        showed no versions at all.  Each is returned as a family entry (title, about, tag, license) of this server's table."""
        s = self.setup_module()
        out = {}
        for f, d in (getattr(s, "OWN_PATH_FAMILIES", None) or {}).items():
            out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"),
                      "vision": bool(d.get("vision", True)), "own_path": True, **({"feed": True} if d.get("feed") else {})}
        for f, d in (getattr(s, "MULTI_FILE_FAMILIES", None) or {}).items():     # DeepSeek-V4.1-Flash: nine shards, its own engine
            out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"),
                      "vision": bool(d.get("vision", False)), "own_path": True, "multi_file": True}
        if self.hy4_visible() or self.hy4_gguf_visible():   # Tencent Hy4-Flash (setup.py HY4_FAMILIES): the `.strata` builds (listed once there is a source or the files are here) and AngelSlim's GGUF builds (on an NVIDIA computer)
            for f, d in (getattr(s, "HY4_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": True, "own_path": True, "hy4": True}
        if self.inkling_visible():                      # Thinking Machines Inkling-2-Mini (setup.py INKLING_FAMILIES): its own engine program (strata-inkling)
            for f, d in (getattr(s, "INKLING_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": True, "own_path": True, "inkling": True}
        if self.ling32_visible():                       # inclusionAI Ling-3.2-Air (setup.py LING32_FAMILIES): its own engine program (strata-ling32); no picture reader yet
            for f, d in (getattr(s, "LING32_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": bool(d.get("vision", True)), "own_path": True, "ling32": True}
        nemo = getattr(s, "NEMOCHONK_FAMILIES", None) or {}
        if nemo:                                       # NemoChonk-Nano-95B-A7B: available when an engine carrying it is here (or it is released), else listed with its reason
            from strata_control import nemochonk_family
            nemo_ok, nemo_line = nemochonk_family.availability(Path(self.src) / "engine")
            for f, d in nemo.items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"),
                          "vision": False, "own_path": True, "nemochonk": True,
                          **({"available": True, "availability_note": nemo_line} if nemo_ok else
                             {"available": False, "unavailable_reason": d.get("unavailable_reason") or nemochonk_family.UNAVAILABLE_REASON})}
        for f, d in (getattr(s, "MUSE_GLIMMER_FAMILIES", None) or {}).items():   # Muse-Glimmer 1.5 30B: listed with its reason until a serving path is distributed
            out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"),
                      "vision": False, "own_path": True, "muse_glimmer": True,
                      "available": False, "unavailable_reason": d.get("unavailable_reason")}
        if self.qwen4_visible():                        # Qwen Qwen4-35B-A3B (setup.py QWEN4_FAMILIES): the engine of the shape q4_lite (strata-q4-lite); unreleased until data/qwen4-sources.json says so
            for f, d in (getattr(s, "QWEN4_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": bool(d.get("vision", True)), "own_path": True, "qwen4": True}
        if self.glimmer_visible():                      # Meta Muse-Glimmer 1.5 30B (setup.py GLIMMER_FAMILIES): its own engine program (strata-glimmer); unreleased until data/glimmer-sources.json says so
            for f, d in (getattr(s, "GLIMMER_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": bool(d.get("vision", True)), "own_path": True, "glimmer": True}
        if self.dsv41_visible():                        # DeepSeek-V4.1-Flash-1214 (setup.py DSV41_FAMILIES): its own engine program (strata-dsv41), direct GGUF + Engram + DSpark-3 + Vision
            for f, d in (getattr(s, "DSV41_FAMILIES", None) or {}).items():
                out[f] = {"title": d["title"], "about": d.get("about"), "tag": d["tag"], "license": d.get("license"), "vision": bool(d.get("vision", True)), "own_path": True, "dsv41": True}
        return out

    def dsv41_visible(self) -> bool:
        """Is DeepSeek-V4.1-Flash-1214 in the model list: released (data/dsv41-sources.json), STRATA_DSV41_SHOW=1, STRATA_DSV41_SOURCE, or local files in models/deepseek41."""
        try:
            from strata_control import dsv41_family
            return dsv41_family.shown(folder=self.data_dir() / "models" / dsv41_family.FAMILY)
        except Exception:                               # noqa: BLE001
            return False

    def glimmer_visible(self) -> bool:
        """Is Meta Muse-Glimmer 1.5 30B in the model list: released (data/glimmer-sources.json), STRATA_GLIMMER_SHOW=1, STRATA_GLIMMER_SOURCE, or local files in models/glimmer."""
        try:
            from strata_control import glimmer_family
            return glimmer_family.shown(folder=self.data_dir() / "models" / glimmer_family.FAMILY)
        except Exception:                               # noqa: BLE001
            return False

    def qwen4_visible(self) -> bool:
        """Is Qwen4-35B-A3B in the model list: released (strata_control/qwen4_family.py, data/qwen4-sources.json), a source set by hand, STRATA_QWEN4_SHOW=1, or its files are already in the
        data folder's models folder.  Unreleased with none of those, it is not listed."""
        try:
            from strata_control import qwen4_family
            return qwen4_family.offered(self.data_dir() / "models" / qwen4_family.FAMILY)
        except Exception:                               # noqa: BLE001 - the list never fails on this
            return False

    def nemochonk_visible(self) -> bool:
        """Is NemoChonk-Nano-95B-A7B in the model list: released (strata_control/nemochonk_family.py, data/nemochonk-sources.json), a source set by hand, STRATA_NEMOCHONK_SHOW=1, or its files are
        already in the data folder's models folder.  Unreleased with none of those, it is not listed."""
        try:
            from strata_control import nemochonk_family
            return nemochonk_family.shown(folder=self.data_dir() / "models" / nemochonk_family.FAMILY)
        except Exception:                               # noqa: BLE001 - the list never fails on this
            return False

    def ling32_visible(self) -> bool:
        """Is Ling-3.2-Air in the model list: a download source is configured (strata_control/ling32_family.py: empty by default, the model is not published), or its files are
        already in the data folder's models folder (or STRATA_LING32_SHOW=1, for the tests)."""
        try:
            from strata_control import ling32_family
            if os.environ.get("STRATA_LING32_SHOW") == "1" or ling32_family.released() or ling32_family.sources():
                return True
            return bool(ling32_family.local_files(self.data_dir() / "models" / ling32_family.FAMILY))
        except Exception:                               # noqa: BLE001 - the list never fails on this
            return False

    def hy4_visible(self) -> bool:
        """Is Hy4-Flash in the model list: a download source is configured (strata_control/hy4_family.py), or its files are already in the data folder's models folder
        (or STRATA_HY4_SHOW=1, for the tests).  The owner decides where the public files are published; until then nothing is offered to download."""
        try:
            from strata_control import hy4_family
            if os.environ.get("STRATA_HY4_SHOW") == "1" or hy4_family.sources():
                return True
            return any(hy4_family.local_files(base / hy4_family.FAMILY) for base in self._candidate_models_dirs())
        except Exception:                               # noqa: BLE001 - the list never fails on this
            return False

    def hy4_gguf_visible(self, hw: dict | None = None) -> bool:
        """Are AngelSlim's Hy4-Flash GGUF builds offered on this computer: its engine family is NVIDIA CUDA (the Hy4 GGUF engine is built into the CUDA engines only).
        With `hw` (the model table's hardware report) its engine_vendor decides; without, the engine choice's own probe."""
        try:
            if os.environ.get("STRATA_HY4_GGUF_SHOW") == "1":
                return True
            if hw is not None:                              # the report of the computer the table is made for, never the machine this runs on
                if hw.get("engine_vendor"):
                    return str(hw["engine_vendor"]).lower() == "nvidia"
                return any(str(g.get("vendor") or "").lower() == "nvidia" for g in (hw.get("gpus") or [])) and not hw.get("mac")
            from strata_control import hy4_gguf
            return hy4_gguf.runs_here()
        except Exception:                               # noqa: BLE001 - the list never fails on this
            return False

    def inkling_visible(self) -> bool:
        try:
            from strata_control import inkling_family
            if os.environ.get("STRATA_INKLING_SHOW") == "1" or inkling_family.sources():
                return True
            return any(inkling_family.local_files(base / inkling_family.FAMILY) for base in self._candidate_models_dirs())
        except Exception:                               # noqa: BLE001
            return False

    def own_size_names(self) -> list:
        """The size names of the families that have an engine path of their own (Qwen3.6, DeepSeek-V4.1-Flash, Hy4-Flash, Inkling-2-Mini, Muse-Glimmer): the install tool accepts them as `model`."""
        s = self.setup_module()
        names = []
        for table in ("OWN_PATH_FAMILIES", "MULTI_FILE_FAMILIES", "HY4_FAMILIES", "INKLING_FAMILIES", "LING32_FAMILIES", "NEMOCHONK_FAMILIES", "QWEN4_FAMILIES", "MUSE_GLIMMER_FAMILIES", "GLIMMER_FAMILIES"):
            for fam in (getattr(s, table, None) or {}).values():
                names.extend(n for n in fam.get("models", {}) if n not in names)
        return names

    def multi_family(self, family) -> dict | None:
        """setup.py's MULTI_FILE_FAMILIES entry (DeepSeek-V4.1-Flash), else None."""
        return (getattr(self.setup_module(), "MULTI_FILE_FAMILIES", None) or {}).get(family)

    def hy4_fit_row(self, build, ram, usable, vision: bool = True) -> dict | None:
        """Where Hy4-Flash `build`'s experts go on this PC (hy4_fit.place) and whether it is the recommended build; None when the RAM is not known."""
        if ram is None:
            return None
        from strata_control import hy4_fit, hy4_gguf
        if hy4_gguf.is_build(build):                    # a GGUF build: the RAM it wants against this PC's, in the author's words (the engine places the experts itself)
            fit = hy4_gguf.fit_words(build, float(ram))
            vrams = sorted((float(g.get("vram_gb") or 0) for g in usable), reverse=True)
            return {"gguf": True, "mode": "near_resident_ssd" if fit["level"] == "tight" else "ram_vram_zero_ssd", "fit": fit, "ram_need_gb": hy4_gguf.ram_need_gb(build),
                    "recommended": hy4_gguf.recommend(float(ram)) == build, "unified": False, "context": hy4_gguf.DEFAULT_CONTEXT, "vram_gb": vrams[0] if vrams else 0.0}
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma")), None)
        extra_vram_gib = 0.0
        if uni:
            vram_gib, ram_gib, unified = None, float(uni["unified_gb"]), True
        elif uma:
            vram_gib, ram_gib, unified = None, float(uma.get("vram_gb") or ram) / hy4_fit.GIB_TO_GB, True
        else:
            vrams = sorted((float(g["vram_gb"]) for g in usable), reverse=True)
            vram_gib, ram_gib, unified = (vrams[0] if vrams else 0.0), float(ram), False
            extra_vram_gib = sum(vrams[1:])
        placed = hy4_fit.place(build, vram_gib, ram_gib, unified, None, vision, extra_vram_gib=extra_vram_gib)
        return {"placement": placed, "mode": hy4_fit.mode(placed["ssd_gb"]), "recommended": hy4_fit.recommend(vram_gib, ram_gib, unified, None, vision, extra_vram_gib=extra_vram_gib)["build"] == build,
                "unified": unified, "engram_gb": hy4_fit.ENGRAM_GB, "context": hy4_fit.DEFAULT_CONTEXT, "kv_gb": round(hy4_fit.kv_extra_gb(), 2)}

    def inkling_fit_row(self, build, ram, usable, vision: bool = True) -> dict | None:
        """Where Inkling-2-Mini `build` sits on this PC (inkling_fit.place) and whether it is auto-recommended."""
        if ram is None:
            return None
        from strata_control import inkling_fit
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma") or g.get("unified") or inkling_fit.is_big_uma_arch(g.get("arch"), g.get("name"))), None)
        igpu_dev = next((g for g in usable if inkling_fit.is_igpu_arch(g.get("arch")) or (
            g.get("integrated") and not g.get("uma") and not g.get("unified") and not inkling_fit.is_big_uma_arch(g.get("arch"), g.get("name"))
        )), None)
        arch = str((igpu_dev or uma or uni or (usable[0] if usable else {})).get("arch") or "").lower() or None
        igpu = bool(igpu_dev)
        if uni:
            vram_gib, ram_gib, unified = None, float(uni["unified_gb"]), True
        elif uma:
            v = float(uma.get("vram_gb") or 0.0)
            vram_gib, ram_gib, unified = None, (float(ram) if v <= 0.0 else max(float(ram), v / inkling_fit.GIB_TO_GB)), True
        elif igpu:
            vram_gib, ram_gib, unified = None, float(ram), True
        else:
            vram_gib, ram_gib, unified = max((float(g["vram_gb"]) for g in usable), default=0.0), float(ram), False
        rec = inkling_fit.recommend(vram_gib, ram_gib, unified, None, vision, igpu=igpu, arch=arch)
        placed = inkling_fit.place(build, vram_gib, ram_gib, rec["unified"], None, vision)
        return {"placement": placed, "mode": inkling_fit.mode(placed), "recommended": rec["build"] == build,
                "unified": rec["unified"], "context": inkling_fit.default_context(build, vram_gib, ram_gib, rec["unified"])["context"], "kv_gb": inkling_fit.kv_cache_gb(),
                "parallel_choices": list(inkling_fit.PARALLEL_CHOICES)}

    def ling32_fit_row(self, build, ram, usable, ctx: int | None = None, vision: bool = True) -> dict | None:
        """The memory tier Ling-3.2-Air gets on this PC (strata_control/ling32_fit.py, the engine's planner): tier A / B / C, where the experts go, the speed class and the
        warnings; None when the RAM is not known.  `mode` is "cross_tier_ssd" when part of the experts is read from the SSD (tier C), the word the other families use."""
        if ram is None:
            return None
        from strata_control import ling32_fit
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma")), None)
        if uni:
            vram_gib, ram_gib, unified = None, float(uni["unified_gb"]), True
        elif uma:
            vram_gib, ram_gib, unified = None, float(uma.get("vram_gb") or ram) / ling32_fit.GIB_TO_GB, True
        else:
            vram_gib, ram_gib, unified = max((float(g["vram_gb"]) for g in usable), default=0.0), float(ram), False
        vendor = str(next((g.get("vendor") for g in usable if g.get("vendor")), "") or "").lower()
        backend = {"amd": "hip", "intel": "sycl", "apple": "metal"}.get(vendor, "cuda")          # the chunk and the words of the card's engine (an Intel card: the SYCL engine, pictures read on the processor in the plan)
        adv = ling32_fit.advise(vram_gib, ram_gib, unified=unified, ctx=ctx, vision=vision, vision_device="cpu" if backend == "sycl" else "auto", backend=backend)
        p = adv["plan"]
        return {"tier": adv["tier"], "placement": {"vram_gb": p["vram_gb"], "ram_gb": p["ram_gb"], "ssd_gb": p["ssd_gb"]}, "mode": "cross_tier_ssd" if p["mode"] == "C" else "ram_vram_zero_ssd",
                "speed": adv["speed"], "recommended": True, "unified": unified, "context": p["ctx"], "warnings": adv["warnings"], "feasible": bool(p["ok"]), "vision": p["vision"],
                **self.ling32_platform(usable, vram_gib, ram_gib, unified)}

    @staticmethod
    def ling32_platform(usable, vram_gib, ram_gib, unified: bool) -> dict:
        """What is different about Ling-3.2-Air on this PC's make of card, as codes the app writes its own (translated) sentences for: the engine backend (`cuda`, `hip`, `metal`, `sycl`), whether the engine of that
        backend exists, and `notes` (intel_no_engine, amd_compiled / amd_unsupported, mac_memory, old_nvidia, mtp_off_small_card, no_card), and whether the MTP draft layer is on by default here (ling32_fit.mtp_wanted).
        No speed figure is in any of it: the numbers of the planner's own speed class are for the Terminal's tables."""
        from strata_control import ling32_family, ling32_fit
        cards = [g for g in (usable or []) if g.get("usable", True)]
        card = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        vendor = str((card or {}).get("vendor") or "").lower()
        notes: list[dict] = []
        backend = {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda")
        engine_exists = backend in ling32_family.BACKENDS or (backend == "sycl" and bool(getattr(ling32_family, "SYCL_ENGINE_SHIPPED", False)))      # Intel lights up when the family says its engine ships
        if backend == "sycl":
            if not engine_exists:                                  # the note follows the same test as engine_exists (a shipped Intel engine has no "no engine yet")
                notes.append({"code": "intel_no_engine"})
        elif backend == "hip":
            level, _words = ling32_family.hip_support((card or {}).get("arch"))
            if level != "tested":
                notes.append({"code": "amd_" + level, "card": str((card or {}).get("arch") or "")})
        elif backend == "metal":
            notes.append({"code": "mac_memory", "ram_gb": round(float(ram_gib or 0.0)), "below": bool(ling32_family.metal_ram_below_advice(ram_gib)), "advice": ling32_family.metal_ram_advice()})
        else:
            import re
            old = [str(c.get("name") or "") for c in cards if str(c.get("vendor") or "nvidia").lower() in ("nvidia", "cuda")
                   and (m := re.search(r"(\d)\.?(\d)\b", str(c.get("arch") or c.get("cc") or "").replace("sm_", ""))) and 60 <= int(m.group(1)) * 10 + int(m.group(2)) < 75]
            if old:
                notes.append({"code": "old_nvidia", "cards": old})
        if not cards:
            notes.append({"code": "no_card"})
        if backend != "metal" and ling32_fit.mtp_small_card(vram_gib, unified):
            notes.append({"code": "mtp_off_small_card"})
        # engine_exists: Intel lights up when the family says its engine ships (SYCL_ENGINE_SHIPPED)
        return {"backend": backend, "engine_exists": engine_exists, "notes": notes, "mtp_default": ling32_fit.mtp_wanted(None, default_on=ling32_family.DEFAULT_MTP, vram_gib=vram_gib, unified=unified),
                "mac": backend == "metal", "mac_advice": ling32_family.metal_ram_advice() if backend == "metal" else None}

    def nemochonk_feed(self):
        """The signed feed that is loaded (the cached, verified one), None when there is none: the owner rule "no engine row for this computer in the feed = no offer" reads it."""
        try:
            from strata_control import feed_models
            return feed_models.cached_feed()
        except Exception:                               # noqa: BLE001 - no feed is no answer
            return None

    def nemochonk_fit_row(self, build, ram, usable, ctx: int | None = None, vision: bool = True, ram_available_gib: float | None = None) -> dict | None:
        """Where NemoChonk-Nano-95B-A7B `build`'s experts go on this PC (strata_control/nemochonk_fit.py, the engine's own arithmetic): tier A / B / C (video memory / RAM / SSD), the placement in GiB,
        the words, the warnings, and whether this build is the one recommended here; None when the RAM is not known.  `mode` is "cross_tier_ssd" when part of the experts is read from the SSD (tier C), the
        word the other families use.  No speed figure: the measured speeds are the release notes'."""
        if ram is None:
            return None
        from strata_control import nemochonk_fit, nemochonk_family
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma")), None)
        cards: list = []
        mac = False
        if uni:
            ram_gib, unified, mac = float(uni["unified_gb"]), True, True
        elif uma:
            ram_gib, unified = float(uma.get("vram_gb") or ram) / 1.073741824, True
        else:
            ram_gib, unified = float(ram), False
            cards = [float(g["vram_gb"]) for g in usable if g.get("vram_gb")]
        vendor = str(next((g.get("vendor") for g in usable if g.get("vendor")), "") or "").lower()
        backend = {"amd": "hip", "intel": "sycl", "apple": "metal"}.get(vendor, "cuda")
        vendor0 = str(next((g.get("vendor") for g in usable if g.get("vendor")), "") or "").lower()
        metal = vendor0 == "apple" or mac
        kw = dict(unified=unified, mac=mac, vision=False if metal else vision, ram_available_gib=ram_available_gib)
        p = nemochonk_fit.plan(build, cards, ram_gib, ctx=ctx or nemochonk_family.DEFAULT_CONTEXT, backend=backend, **kw)
        rec = nemochonk_fit.recommend_gsqrco(cards, ram_gib, **kw) if nemochonk_family.gsqrco_released() else nemochonk_fit.recommend(cards, ram_gib, **kw)
        return {"tier": p["tier_mode"], "tier_word": p["tier"], "placement": {"vram_gb": p["vram_use_gib"], "ram_gb": p["ram_use_gib"], "ssd_gb": p["ssd_gib"]}, "mode": "cross_tier_ssd" if p["tier_mode"] == "C" else "ram_vram_zero_ssd",
                "words": p["words"], "recommended": build == rec, "unified": unified, "context": p["ctx"], "warnings": p["warnings"], "feasible": bool(p["fits"]), "need_more_gb": p["need_more_gib"], "vision": bool(vision) and not metal,
                "vision_words": p["vision_words"], "vision_device": p["vision_device"], "vision_ram_gib": p["vision_ram_gib"], "drafting_words": (nemochonk_family.METAL_DRAFTING_WORDS if p["dmtp5"] else nemochonk_family.METAL_NO_DRAFTING_WORDS) if metal else None,
                "dmtp5": p["dmtp5"], "kv": p["kv"], "elastic": p["elastic"], "resident_pct": p["resident_pct"], "backend": backend, "mac": backend == "metal", "no_card": not cards and not unified, "cards": len(p["cards"]),
                "shipped": nemochonk_family.engine_offered(backend, self.nemochonk_feed()), "backend_words": nemochonk_family.not_offered_words(backend, self.nemochonk_feed())}

    def nemochonk_size(self, family, model) -> dict | None:
        """One build of NemoChonk-Nano-95B-A7B as a model-table row: the download is the pack, the Vision shard and the DMTP5 shard (both on by default) and the tokenizer folder; the footprint is the pack."""
        d = (getattr(self.setup_module(), "NEMOCHONK_FAMILIES", None) or {}).get(family)
        if not d or model not in d["models"]:
            return None
        from strata_control import nemochonk_family, nemochonk_fit
        if model not in nemochonk_family.ALL_BUILDS:
            return self._nemochonk_local_size(family, model)
        tok = sum(nemochonk_family.TOKENIZER_FILES[n][0] for n in nemochonk_family.TOKENIZER_NEEDED)
        foot = round(nemochonk_fit.memory_gb(model), 1)
        return {"about": d["models"][model]["about"], "download_gb": round((sum((nemochonk_family.size_of(n) or 0) for n in nemochonk_family.files_of(model, True)) + tok) / 1e9, 1),
                "ram_gb": d["models"][model]["ram_gb"], "arena_gb": round(nemochonk_fit.experts_gib(model) * 1.073741824, 1), "vision": True, "engine": None, "families": (family,),
                "context_fit": None, "nemochonk": True, "footprint_gb": foot, "credit": nemochonk_family.BUILD_CREDIT.get(model),
                **({"format": "gguf"} if nemochonk_family.is_gsqrco_build(model) else {})}

    def glimmer_fit_row(self, build, ram, usable, ctx: int | None = None, vision: bool = True, kv: str | None = None) -> dict | None:
        """Where Meta Muse-Glimmer 1.5 30B `build` fits on this PC (strata_control/glimmer_fit.py)."""
        if ram is None:
            return None
        from strata_control import glimmer_family, glimmer_fit
        cards = [g for g in (usable or []) if g.get("usable", True)]
        uni = next((g for g in cards if g.get("unified_gb")), None)
        uma = next((g for g in cards if g.get("uma")), None)
        if uni:
            vram_gb, ram_gib, is_uma = float(uni["unified_gb"]), float(uni["unified_gb"]), True
            n_gpus = 1
        elif uma:
            vram_gb, ram_gib, is_uma = float(uma.get("vram_gb") or ram), float(ram), True
            n_gpus = 1
        else:
            vrams = sorted((float(g.get("vram_gb") or 0.0) for g in cards if g.get("vram_gb")), reverse=True)
            vram_gb, ram_gib, is_uma = (vrams[0] if vrams else 0.0), float(ram), False
            n_gpus = 2 if len(vrams) >= 2 else 1
        best = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        vendor = str((best or {}).get("vendor") or "").lower()
        backend = {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda")
        sm_major = 12
        arch = str((best or {}).get("arch") or (best or {}).get("cc") or "").replace("sm_", "")
        if arch:
            m = re.search(r"(\d+)", arch)
            if m:
                n = int(m.group(1))
                sm_major = n // 10 if n >= 50 else n
        return glimmer_fit.fit_row(
            build, vram_gb, ram_gib,
            context=int(ctx or glimmer_family.DEFAULT_CONTEXT),
            is_uma=is_uma, sm_major=sm_major, gpus=n_gpus,
            vision=bool(vision), kv=kv, backend=backend, feed=self.nemochonk_feed(),
        )

    def glimmer_size(self, family, model) -> dict | None:
        """One build of Meta Muse-Glimmer 1.5 30B as a model-table row."""
        d = (getattr(self.setup_module(), "GLIMMER_FAMILIES", None) or {}).get(family)
        known = {**d["models"], **d.get("legacy_models", {})} if d else {}
        if model not in known:
            return None
        from strata_control import glimmer_family, glimmer_fit
        dl_bytes = sum((glimmer_family.size_of(n) or 0) for n in glimmer_family.files_of(model, vision=True, dflash=True))
        foot = glimmer_fit.memory_gb(model)
        return {"about": known[model]["about"], "download_gb": round(dl_bytes / 1e9, 1), "ram_gb": known[model]["ram_gb"],
                "arena_gb": foot, "vision": True, "engine": None, "families": (family,), "context_fit": None,
                "glimmer": True, "footprint_gb": foot, "format": "gguf", "offered": model in d["models"],
                "credit": glimmer_family.BUILD_CREDIT.get(model)}

    def dsv41_fit_row(self, build, ram, usable, ctx: int | None = None, vision: bool = True) -> dict | None:
        """Where DeepSeek-V4.1-Flash-1214 `build` fits on this PC (strata_control/dsv41_fit.py)."""
        if ram is None:
            return None
        from strata_control import dsv41_family, dsv41_fit
        cards = [g for g in (usable or []) if g.get("usable", True)]
        uni = next((g for g in cards if g.get("unified_gb")), None)
        uma = next((g for g in cards if g.get("uma")), None)
        if uni:
            vram_gb, ram_gib, is_uma, n_gpus = float(uni["unified_gb"]), float(uni["unified_gb"]), True, 1
        elif uma:
            vram_gb, ram_gib, is_uma, n_gpus = float(uma.get("vram_gb") or ram), float(ram), True, 1
        else:
            vrams = sorted((float(g.get("vram_gb") or 0.0) for g in cards if g.get("vram_gb")), reverse=True)
            vram_gb, ram_gib, is_uma = (vrams[0] if vrams else 0.0), float(ram), False
            n_gpus = max(1, len(vrams))
        best = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        vendor = str((best or {}).get("vendor") or "").lower()
        backend = {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda")
        return dsv41_fit.fit_row(
            build, vram_gb, ram_gib,
            context=int(ctx or dsv41_family.DEFAULT_CONTEXT),
            is_uma=is_uma, gpus=n_gpus, vision=bool(vision), backend=backend, feed=self.nemochonk_feed(),
        )

    def dsv41_size(self, family, model) -> dict | None:
        """One build of DeepSeek-V4.1-Flash-1214 as a model-table row."""
        d = (getattr(self.setup_module(), "DSV41_FAMILIES", None) or {}).get(family)
        known = d["models"] if d else {}
        if model not in known:
            return None
        from strata_control import dsv41_family, dsv41_fit
        dl_bytes = sum((dsv41_family.size_of(n) or 0) for n in dsv41_family.files_of(model, vision=True, dspark=True, engram="iq4_nl"))
        foot = dsv41_fit.memory_gb(model)
        return {"about": known[model]["about"], "download_gb": round(dl_bytes / 1e9, 1), "ram_gb": known[model]["ram_gb"],
                "arena_gb": foot, "vision": True, "engine": None, "families": (family,), "context_fit": None,
                "dsv41": True, "footprint_gb": foot, "format": "gguf", "offered": True,
                "credit": dsv41_family.BUILD_CREDIT.get(model)}

    def ling32_size(self, family, model) -> dict | None:
        """The one build of Ling-3.2-Air as a model-table row: the download is the file and the Vision shard (pictures are on by default); the footprint is the experts + trunk."""
        d = (getattr(self.setup_module(), "LING32_FAMILIES", None) or {}).get(family)
        if not d or model not in d["models"]:
            return None
        from strata_control import ling32_family, ling32_fit
        foot = round((ling32_fit.rank_table().total + ling32_fit.TRUNK_BYTES) / 1e9, 1)
        return {"about": d["models"][model]["about"], "download_gb": round(sum((ling32_family.size_of(n) or 0) for n in ling32_family.files_of(vision=ling32_family.DEFAULT_VISION)) / 1e9, 1),
                "ram_gb": d["models"][model]["ram_gb"], "arena_gb": round(ling32_fit.rank_table().total / 1e9, 1), "vision": ling32_family.DEFAULT_VISION, "engine": None, "families": (family,),
                "context_fit": None, "ling32": True, "footprint_gb": foot}

    @staticmethod
    def qwen4_program_row(build, backend=None) -> dict:
        """{"engine_has_program": bool} on the size row of a Qwen4 .strata build: does the installed q4_lite engine hold what the tier runs on?  AMD: the `strata-q4-lite` program in the folder; NVIDIA and Intel Arc (one
        engine, owner 2026-12-14): the capability word `strata_on_main` of the main route (qwen4_family.tier_engine_ready).  False makes the app say "needs a newer engine" and offer the update
        (app/host/server/engine-version.mjs markEngine).  Nothing for the GGUF build and a Mac, and nothing when no engine is installed yet (the install fetches it)."""
        try:
            from strata_control import qwen4_family
            if backend is None and sys.platform == "darwin":                                              # no fit row (RAM unknown) on a Mac: still the Mac's engine, not cuda's
                backend = "metal"
            if build in qwen4_family.BUILDS:
                has = qwen4_family.tier_engine_ready(build, backend)
                if has is not None:
                    return {"engine_has_program": has}
        except Exception:                               # noqa: BLE001 - the catalog never fails on this
            pass
        return {}

    def qwen4_pc(self, ram, usable) -> dict:
        """The PC as the install sees it (setup.install_qwen4): the card's memory (None for one shared pool), the RAM, whether the pool is unified, the main card's name and the engine backend."""
        from strata_control import qwen4_fit
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma")), None)
        cards = [g for g in (usable or []) if g.get("usable", True)]
        card = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        if uni:
            vram_gib, ram_gib, unified = None, float(uni["unified_gb"]), True
        elif uma:
            vram_gib, ram_gib, unified = None, float(uma.get("vram_gb") or ram) / qwen4_fit.GIB_TO_GB, True
        else:
            vram_gib, ram_gib, unified = max((float(g["vram_gb"]) for g in usable), default=0.0), float(ram), False
        vendor = str((card or {}).get("vendor") or "").lower()
        return {"vram_gib": vram_gib, "ram_gib": ram_gib, "unified": unified, "card_name": (card or {}).get("name"), "backend": {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda")}

    @staticmethod
    def _card_room(cards) -> float:
        from strata_control import fit_label
        return fit_label.card_room_gb(cards)

    @staticmethod
    def _qwen4_verdict(q4: dict, footprint_gb: float, ram, card_room_gb) -> str:
        """The Qwen4 row's "fits" / "may run slower": "fits" when the build sits in the card and the pool (the memory plan's resident / unified) or, like every other family, when its files are no bigger than the RAM and the
        card together (strata_control/fit_label.py): an MoE whose experts the engine tiers card -> RAM is "fits" while the two hold it (a UD-Q6_K_XL on a 32 GB card with 31 GB of RAM), "may run slower" only past that."""
        from strata_control import fit_label
        if q4["mode"] in ("resident", "unified"):
            return fit_label.FITS
        return fit_label.label(footprint_gb, ram, card_room_gb)

    def qwen4_tier_names(self, build, ram, usable, *, vision=True, mtp_mode="auto", loop=False, ple=None) -> list | None:
        """The files the install of a .strata tier fetches on THIS PC, in download order (qwen4_fit.strata_install_names: the build, the PLE table the RAM picks, the sidecar, the picture reader, Loop); None for a UD
        GGUF build (its files are the shards and the picture file: expected_files) or when the PC is not known."""
        if ram is None or not usable:
            return None
        from strata_control import qwen4_family, qwen4_fit
        if qwen4_family.is_gguf_build(build):
            return None
        pc = self.qwen4_pc(ram, usable)
        return qwen4_fit.strata_install_names(build, backend=pc["backend"], vram_gib=pc["vram_gib"], ram_gib=pc["ram_gib"], unified=pc["unified"], ctx=qwen4_family.DEFAULT_CONTEXT, ple=ple,
                                              vision=vision, mtp_mode=mtp_mode, loop=loop, card_name=pc["card_name"])

    def qwen4_models_base(self, target) -> "Path | None":
        """The models folder the install of Qwen4-35B-A3B must use instead of <target>/models, or None when <target>/models is the one.  The Models page says "Model files on disk" for files
        in <models folder>/qwen4-35b-a3b, where the models folder is the one the app was told (STRATA_MODELS_DIR, the folder chosen in Settings: `_candidate_models_dirs`); setup writes
        <data>/models/qwen4-35b-a3b, so with a models folder that is not <data>/models the "Set up" fetched the whole model again into <models folder>/models/... (QA0234, QA-WIN-NV: 38 GB twice).
        The folder that already holds the family's files wins; <target>/models first when it has them too."""
        from strata_control import qwen4_family
        own = {norm(Path(target) / "models"), norm(Path(target) / "Models")}
        if any(qwen4_family.local_files(Path(target) / sub / qwen4_family.FAMILY) for sub in ("models", "Models")):
            return None
        for base in self._candidate_models_dirs():
            if norm(base) in own:
                continue
            if qwen4_family.local_files(Path(base) / qwen4_family.FAMILY):
                return Path(base)
        return None

    def qwen4_download_gb(self, build, ram, usable, default_gb, *, vision=True, mtp_mode="auto", loop=False, ple=None, data_dir=None, models_dir=None) -> float:
        """The GB the install of `build` fetches on THIS PC, minus what is already in the models folder: the list is qwen4_fit.strata_install_names for a .strata build (the PLE table the rule picks, the files the engine
        takes) and the shards, the picture reader and the drafter's tensors for a UD GGUF build.  The catalog label, the fit row and the install plan all say this figure.  `default_gb` when the PC is not known."""
        if ram is None or not usable:
            return default_gb
        from strata_control import qwen4_family, qwen4_fit
        pc = self.qwen4_pc(ram, usable)
        models_dir = models_dir or self.qwen4_models_base(Path(data_dir or self.data_dir()))        # the label, the plan and setup all look in the one folder that holds the files
        folder = (Path(models_dir) if models_dir else Path(data_dir or self.data_dir()) / "models") / qwen4_family.FAMILY
        if qwen4_family.is_gguf_build(build):
            gfiles = qwen4_family.gguf_files(build)
            S = self.setup_module()
            left = sum(S.qwen4_gguf_bytes(r, build) for r in ("shard1", qwen4_family.gguf_ple_role(build, ple), "mmproj") if not (folder / gfiles[r][0].rsplit("/", 1)[-1]).is_file())
            mtp = str(mtp_mode).lower() != "off" and not (str(mtp_mode).lower() == "auto" and not qwen4_fit.mtp_auto_on(None if pc["unified"] else pc["vram_gib"], pc["unified"], build, pc["card_name"]))
            if mtp and not (folder / qwen4_family.gguf_mtp_rt_name(build) / "dense.bin").is_file():
                left += qwen4_fit.gguf_mtp_fetch_bytes(build)
            return round((left + (qwen4_fit.LOOP_BYTES if loop and qwen4_family.loop_ready(build, pc["backend"]) else 0)) / 1e9, 1)
        names = qwen4_fit.strata_install_names(build, backend=pc["backend"], vram_gib=pc["vram_gib"], ram_gib=pc["ram_gib"], unified=pc["unified"], ctx=qwen4_family.DEFAULT_CONTEXT, ple=ple,
                                               vision=vision, mtp_mode=mtp_mode, loop=loop, card_name=pc["card_name"])
        have = qwen4_family.local_files(folder)
        return round(sum(qwen4_family.size_of(n) / 1e9 for n in names if n not in have), 1)

    def qwen4_fit_row(self, build, ram, usable, ctx: int | None = None, vision: bool = True, loop: bool = False, kv: str | None = None) -> dict | None:
        """Where Qwen4-35B-A3B `build` lives on this PC (strata_control/qwen4_fit.py): whole on the card, card + RAM, one memory pool, or too little memory; which PLE table (Q4 / Q8) the rule picks,
        whether `build` is the recommended one, and the engine-pick row of the card (how far the model was run on it).  None when the RAM is not known."""
        if ram is None:
            return None
        from strata_control import qwen4_fit
        uni = next((g for g in usable if g.get("unified_gb")), None)
        uma = next((g for g in usable if g.get("uma")), None)
        if uni:
            vram_gib, ram_gib, unified = None, float(uni["unified_gb"]), True
        elif uma:
            vram_gib, ram_gib, unified = None, float(uma.get("vram_gb") or ram) / qwen4_fit.GIB_TO_GB, True
        else:
            vram_gib, ram_gib, unified = max((float(g["vram_gb"]) for g in usable), default=0.0), float(ram), False
        cards = [g for g in (usable or []) if g.get("usable", True)]
        card = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        vendor = str((card or {}).get("vendor") or "").lower()
        backend = {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda")
        arch = (card or {}).get("arch") or (card or {}).get("cc")
        if backend == "cuda" and arch is not None:
            import re
            m = re.search(r"(\d+)\.?(\d)?\b", str(arch).replace("sm_", ""))
            arch = (int(m.group(1)) * 10 + int(m.group(2) or 0) if m and m.group(2) is not None else int(m.group(1))) if m else None
        from strata_control import qwen4_family
        kv_eff = qwen4_family.kv_word(kv, build, backend)[0]            # the K/V format this row is worked out with: the person's word, else the build's default
        kv_want = kv_eff
        kv_eff, kv_stepped = qwen4_fit.kv_step_down(build, ctx, vram_gib, ram_gib, kv=kv_eff, chosen=bool(kv), ready=qwen4_family.kv_choices(build, backend), unified=unified, mtp=True,
                                                    loop=loop and qwen4_family.loop_ready(build, backend))      # nobody named one: stepped down int8 -> k8v4 -> q4_0 while the context does not fit
        if qwen4_family.is_gguf_build(build):
            adv = self.setup_module().qwen4_gguf_advise(vram_gib, ram_gib, unified=unified, ctx=ctx, vision=vision, loop=loop and qwen4_family.loop_ready(build, backend), kv=kv_eff, build=build)
        else:
            adv = qwen4_fit.advise(vram_gib, ram_gib, unified=unified, ctx=ctx, build=build, vision=vision, loop=loop and qwen4_family.loop_ready(build, backend), backend=backend, kv=kv_eff)
        pick = qwen4_fit.engine_pick(backend, arch)
        return {"build": adv["build"], "ple": adv["ple"], "mode": adv["mode"], "mode_words": adv["mode_words"], "recommended": (build == qwen4_family.GGUF_BUILD) if backend == "sycl" else adv["recommended"]["build"] == build,       # Intel Arc: UD-Q4_K_XL is the recommendation, the tiers an option
                "recommended_build": qwen4_family.GGUF_BUILD if backend == "sycl" else adv["recommended"]["build"], "unified": unified, "context": int(ctx or qwen4_fit.DEFAULT_CONTEXT), "warnings": adv["warnings"], "feasible": True,
                "placement": {"vram_gb": adv["vram_need_gib"], "ram_gb": adv["ram_need_gib"]}, "download_gb": self.qwen4_download_gb(build, ram, usable, adv["download_gb"], vision=vision, loop=loop and qwen4_family.loop_ready(build, backend)), "files": adv["files"],
                "backend": backend, "engine_exists": bool(pick.get("supported")), "engine": {"key": pick.get("key"), "level": pick.get("level"), "cuda": pick.get("cuda"), "words": pick.get("words")},
                # the app's panel (app/host/src/lib/native.ts NativeSize.qwen4): the same facts in its own words
                "expert_slots": qwen4_fit.gguf_expert_slots(None if unified else vram_gib) if qwen4_family.is_gguf_build(build) else None, "expert_slots_total": qwen4_fit.GGUF_EXPERT_SLOTS_TOTAL if qwen4_family.is_gguf_build(build) else None, "quant_hint": qwen4_family.gguf_hint(build, backend) if qwen4_family.is_gguf_build(build) else None,
                "strata_floor_gib": qwen4_fit.strata_floor(build, backend), "update_hint": qwen4_family.tier_update_hint(build, backend, None if unified else vram_gib, ctx), "kv": kv_eff, "kv_stepped": kv_stepped, "kv_note": qwen4_fit.kv_step_note(build, kv_want, kv_eff, ctx) if kv_stepped else None, "kv_choices": qwen4_family.kv_choices(build, backend), "kv_default": qwen4_family.kv_word(None, build, backend)[0], "kv_words": {k: qwen4_family.KV_WORDS[k] for k in qwen4_family.kv_choices(build, backend)},
                "mtp_default": qwen4_fit.mtp_auto_on(None if unified else vram_gib, unified, build, (card or {}).get("name"), backend), "mtp_available": qwen4_family.mtp_ready(build, backend),
                "dflash2_ready": qwen4_family.dflash2_ready(build, backend, self._qwen4_df2_archs(backend, arch)),
                # 0.2.33: the one line the Drafting menu shows beside a disabled DFlash2 entry (None where it can be chosen)
                "dflash2_note": qwen4_family.dflash2_reason(build, backend, self._qwen4_df2_archs(backend, arch)),
                # where it can be chosen but was measured slower than the MTP on this class of card (Pascal): one line beside the entry
                "dflash2_hint": qwen4_family.dflash2_hint(build, backend, self._qwen4_df2_archs(backend, arch)),
                # the tier runs on the main `strata` here (every tier on CUDA / HIP / SYCL since 0.2.34): the app turns the Read pictures box on for an AMD tier only then
                "main_route": bool(qwen4_family.uses_main_converter(build, backend)) if build in qwen4_family.BUILDS else False,
                "recommended_ple": adv["recommended"]["ple"], "vram_need_gib": adv["vram_need_gib"], "ram_need_gib": adv["ram_need_gib"], "loop_available": qwen4_family.loop_ready(build, backend),
                "contexts": qwen4_fit.contexts_for(build),      # this build's own context menu (UD GGUF: 8K to 1M, .strata: 8K to 512K): the app's table shows this one for Qwen4, not the global list
                # the word table choice (the kquants builds, GSQ-RCO-IQ3_S; [] elsewhere): each table's size and, for the full-precision one, the ONE line when this PC streams it from the drive
                # plus what choosing it changes on the card (qwen4_ple_figures: the same plan as setup and the TUI): the RAM it adds where it is held in RAM, the download it adds unless it is on the disk
                "ple_options": [{"id": w["id"], "label": w["label"], "kind": w["kind"], "gb": round(w["bytes"] / 1e9, 1),
                                 "note": None if w["id"] == "default" else qwen4_fit.ple_stream_note(build, w["id"], vram_gib, ram_gib, unified=unified, mac=backend == "metal", ctx=ctx, kv=kv_eff),
                                 **self.qwen4_ple_figures(build, w, adv, vram_gib, ram_gib, unified=unified, ctx=ctx, vision=vision, loop=loop, kv=kv_eff, backend=backend)}
                                for w in (qwen4_family.ple_choice_words(build) if qwen4_family.is_gguf_build(build) else [])],
                "ple_hint": qwen4_family.PLE_CHOICE_HINT if qwen4_family.ple_choice_words(build) else None,
                # parallel requests (the .strata builds on strata-q4-lite; READY-TO-FILL: parallel_ready stays False until Q4-CORE's batching is merged)
                "parallel_ready": qwen4_family.parallel_offered(build, backend),
                # a Mac (STRATA_KQP_METAL's engine, offered only then): the menu stops at what its memory holds with this build at this context (qwen4_family.metal_parallel_choices)
                "parallel_choices": qwen4_family.metal_parallel_choices(build, ram_gib, ctx, kv_eff) if backend == "metal" and qwen4_family.parallel_offered(build, backend) else list(qwen4_family.PARALLEL_CHOICES),
                "parallel_max": qwen4_family.metal_parallel_cap(build, ram_gib, ctx, kv_eff) if backend == "metal" and qwen4_family.parallel_offered(build, backend) else qwen4_family.PARALLEL_MAX,
                "parallel_default": qwen4_family.parallel_for(build, None if unified else vram_gib, ctx, loop, backend=backend),
                "notes": [*self._qwen4_notes(cards, backend, pick), *([qwen4_family.INTEL_TIER_NOTE] if qwen4_family.sycl_tier(build, backend) else [])]}

    @staticmethod
    def _qwen4_df2_archs(backend, arch) -> list | None:
        """The card architecture the DFlash2 gate reads (drafting.qwen4_arch_ok): sm_NN on NVIDIA, the gfx name on AMD (its per-class gate, 0.2.33), None elsewhere or unknown."""
        if not arch:
            return None
        if backend == "cuda":
            return [f"sm_{arch}"]
        if backend == "hip":
            return [str(arch).split(":")[0].lower()]
        return None

    @staticmethod
    def _qwen4_notes(cards, backend, pick) -> list:
        """The panel's note codes for a card: no_card, old_nvidia (Pascal / Volta: the CUDA 12 engine with plain kernels), amd_compiled (built for it, not run yet), amd_unsupported."""
        if not cards:
            return [{"code": "no_card"}]
        level, name = pick.get("level"), cards[0].get("name") if cards else None
        if backend == "cuda" and level == "experimental":
            return [{"code": "old_nvidia", "card": name}]
        if backend == "hip":
            if not pick.get("supported"):
                return [{"code": "amd_unsupported", "card": name}]
            if level != "tested":
                return [{"code": "amd_compiled", "card": name}]
        return []

    def note_qwen4_backend(self, hw) -> None:
        """Remember the engine backend of THIS PC's main card for the Qwen4 size rows (qwen4_size): only an Intel Arc PC changes them (be4 "sycl"); a Mac has its own table, every other PC keeps the default."""
        try:
            self._q4_row_backend = None if (hw or {}).get("mac") else self.qwen4_backend(self.engine_gpus(hw))
        except Exception:                                # noqa: BLE001 - the rows work without it
            self._q4_row_backend = None

    @staticmethod
    def qwen4_backend(usable) -> str:
        """The engine backend of the main card of this PC ("cuda" when it cannot be told): what decides which Qwen4 builds the packages can run (qwen4_family.offered_builds)."""
        cards = [g for g in (usable or []) if g.get("usable", True)]
        card = max(cards, key=lambda g: float(g.get("vram_gb") or g.get("unified_gb") or 0.0), default=None)
        return {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(str((card or {}).get("vendor") or "").lower(), "cuda")

    def qwen4_ple_figures(self, build, word: dict, adv: dict, vram_gib, ram_gib, *, unified=False, ctx=None, vision=True, loop=False, kv=None, backend=None) -> dict:
        """What choosing word table `word` changes on the Models card, from the plan setup and the TUI use (setup.qwen4_gguf_advise with ple=...): `ram_extra_gb` = the RAM it adds over the build's own
        table where this PC holds it in RAM (0 where the plan reads it from the disk, and on a Mac, whose engine always does), `download_extra_gb` = what the download changes by: setup fetches the chosen
        table INSTEAD of the build's own (install_qwen4_gguf's roles, qwen4_gguf_download_gb), so it is the chosen table's size minus the build's own, each counted only when it is not in a models
        folder yet (negative when the chosen one is there and the build's own is not).  The build's own table: both 0."""
        if word["id"] == "default":
            return {"ram_extra_gb": 0.0, "download_extra_gb": 0.0}
        from strata_control import qwen4_family, qwen4_fit
        try:
            chosen = self.setup_module().qwen4_gguf_advise(vram_gib, ram_gib, unified=unified, ctx=ctx, vision=vision, loop=loop and qwen4_family.loop_ready(build, backend), kv=kv, build=build,
                                                           ple=word["id"], mac=backend == "metal")
            extra_ram = max(0.0, (float(chosen["ram_need_gib"]) - float(adv["ram_need_gib"])) * qwen4_fit.GIB_TO_GB)
        except Exception:                                                     # noqa: BLE001 - no figure: the card keeps the build's own
            extra_ram = 0.0
        have = qwen4_family.ple_have_in(build, [Path(b) / qwen4_family.FAMILY for b in self._candidate_models_dirs()])
        delta = qwen4_family.ple_download_extra_bytes(build, word["id"], have)              # THE figure (the TUI and setup use the same function)
        return {"ram_extra_gb": round(extra_ram, 1), "download_extra_gb": round(delta / 1e9, 1)}

    def qwen4_size(self, family, model) -> dict | None:
        """One build of Qwen4-35B-A3B as a model-table row: the download is the build, its Q4 PLE table, the Loop file and the Vision shard and MTP sidecar (both on by default)."""
        d = (getattr(self.setup_module(), "QWEN4_FAMILIES", None) or {}).get(family)
        if not d or model not in d["models"]:
            return None
        from strata_control import qwen4_family, qwen4_fit
        if qwen4_family.is_gguf_build(model):           # Unsloth's GGUF builds (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS): two shards (the second holds the PLE table), the picture reader and the drafter; a file with no pin is an estimate
            S = self.setup_module()
            return {"about": qwen4_family.build_about(model, "metal") if sys.platform == "darwin" else d["models"][model]["about"], "download_gb": round(S.qwen4_gguf_download_gb(qwen4_family.DEFAULT_VISION, qwen4_family.DEFAULT_MTP, build=model), 1), "ram_gb": d["models"][model]["ram_gb"],
                    "arena_gb": round(qwen4_fit.gguf_trunk_bytes(model) / 1e9, 1), "vision": qwen4_family.DEFAULT_VISION, "engine": None, "families": (family,), "context_fit": None, "qwen4": True,
                    "footprint_gb": round((qwen4_fit.gguf_trunk_bytes(model) + qwen4_fit.gguf_ple_bytes(model)) / 1e9, 1), "format": "gguf", "label": qwen4_family.gguf_title(model)}
        be4 = "metal" if sys.platform == "darwin" else (getattr(self, "_q4_row_backend", None) if getattr(self, "_q4_row_backend", None) in ("sycl", "hip") else None)         # the engine this computer runs: a Mac reads pictures and runs the draft layer on every tier, the standalone host does not yet; an Intel Arc PC's rows are judged on the SYCL engine (strata-q4-lite reads pictures itself, with `--vision <file>`: asking the CUDA default said "not available for this model yet" on a PC with no engine installed)
        vis4, mtp4 = qwen4_family.DEFAULT_VISION and qwen4_family.vision_ready(model, be4), qwen4_family.DEFAULT_MTP and qwen4_family.mtp_ready(model, be4)      # a .strata build: no Vision shard or MTP sidecar where the engine takes none
        names = qwen4_family.files_of(model, vision=vis4, mtp=mtp4, ple=qwen4_family.DEFAULT_PLE)
        foot = round(qwen4_fit.vram_need_gib(model) * qwen4_fit.GIB_TO_GB + qwen4_fit.PLE_BYTES["Q4"] / 1e9, 1)
        return {"about": d["models"][model]["about"], "download_gb": round(sum((qwen4_family.size_of(n) or 0) for n in names) / 1e9, 1), "ram_gb": d["models"][model]["ram_gb"],
                "arena_gb": round(qwen4_fit.BUILD_BYTES[model] / 1e9, 1), "vision": vis4, "engine": None, "families": (family,), "context_fit": None, "qwen4": True,
                "footprint_gb": foot}

    def hy4_size(self, family, model) -> dict | None:
        """One build of Hy4-Flash as a model-table row: the download is the build plus the Engram shard every build shares; the memory figures are the author's (hy4_fit)."""
        d = (getattr(self.setup_module(), "HY4_FAMILIES", None) or {}).get(family)
        if not d or model not in d["models"]:
            return None
        from strata_control import hy4_fit, hy4_gguf
        if hy4_gguf.is_build(model):                    # AngelSlim's GGUF build: the two shards and the picture reader; the first shard is what sits in RAM and VRAM
            return {"about": d["models"][model]["about"], "download_gb": hy4_gguf.download_gb(model), "ram_gb": hy4_gguf.ram_need_gb(model),
                    "arena_gb": hy4_gguf.model_gb(model), "vision": True, "engine": None, "families": (family,), "context_fit": None, "hy4": True, "gguf": True,
                    "format": "gguf", "gpu_vendor": "nvidia", "label": hy4_gguf.BUILDS[model]["label"],
                    "footprint_gb": float(hy4_gguf.ram_need_gb(model)), "engram_gb": round(hy4_gguf.size_of(hy4_gguf.shard_names(model)[1]) / 1e9, 1)}
        b = hy4_fit.BUILDS[model]
        return {"about": d["models"][model]["about"], "download_gb": round(b["file_gb"] + hy4_fit.ENGRAM_GB + hy4_fit.VISION_GB, 1), "ram_gb": d["models"][model]["ram_gb"],
                "arena_gb": b["bodies_gb"], "vision": True, "engine": None, "families": (family,), "context_fit": None, "hy4": True,
                "footprint_gb": b["footprint_gb"], "engram_gb": hy4_fit.ENGRAM_GB}

    def inkling_old_file(self, tag: str, model: str) -> bool:
        """The installed run config of Inkling-2-Mini `model` runs a file an older Strata wrote and a newer one exists (SQ-20: the 0.2.22 file, SQv2-20 is out)."""
        try:
            from strata_control import inkling_family
            cfg = next((c for c in self.configs() if c.stem == f"strata-{tag}"), None)
            args = [str(a) for a in (json.loads(cfg.read_text(encoding="utf-8-sig")).get("args") or [])] if cfg is not None else []
            arg = lambda k: args[args.index(k) + 1] if k in args[:-1] else None      # noqa: E731
            return inkling_family.has_newer_file(model, arg("--native"), arg("--vision"))
        except Exception:                                # noqa: BLE001 - the list never fails on this
            return False

    def qwen4_old_file(self, tag: str) -> bool:
        """The installed run config of Qwen4-35B-A3B `tag` (Compact or Balanced) runs the earlier .strata v2 file and the v3 file is out (qwen4_update.update_for_config): the list says "Update available"; v2 keeps running."""
        try:
            cfg = next((c for c in self.configs() if c.stem == f"strata-{tag}"), None)
            return cfg is not None and self.tier_update_of(self.read_config(cfg)) is not None
        except Exception:                                # noqa: BLE001 - the list never fails on this
            return False

    def inkling_size(self, family, model) -> dict | None:
        d = (getattr(self.setup_module(), "INKLING_FAMILIES", None) or {}).get(family)
        known = {**d["models"], **d.get("legacy_models", {})} if d else {}
        if model not in known:
            return None
        from strata_control import inkling_family, inkling_fit
        b = inkling_fit.BUILDS[model]
        dl_bytes = sum((inkling_family.size_of(n) or 0) for n in inkling_family.files_of(model, vision=True, drafter=True))      # the model, the Vision shard and the DFlash 2 file
        return {"about": known[model]["about"], "download_gb": round(dl_bytes / 1e9, 1), "ram_gb": known[model]["ram_gb"],
                "arena_gb": b["bodies_gb"], "vision": True, "engine": None, "families": (family,), "context_fit": None, "inkling": True,
                "footprint_gb": b["footprint_gb"], "format": b.get("format", "strata"),
                # 0.2.23 lineup: only d["models"] are offered; a legacy quant is listed only because it is installed ("no longer offered", never recommended, never downloaded)
                "offered": model in d["models"], "credit": known[model].get("credit")}

    def _nemochonk_local_size(self, family, model) -> dict | None:
        """NemoChonk-Nano-95B-A7B on a local engine build: the person's own GGUF (nothing is downloaded), its size as the memory
        estimate - the engine reads it where it is and pages it.  None when the family or the size is not known."""
        d = (getattr(self.setup_module(), "NEMOCHONK_FAMILIES", None) or {}).get(family)
        if not d or model not in (d.get("models") or {}):
            return None
        from strata_control import nemochonk_family
        file = nemochonk_family.local_model(self.data_dir() / "models")
        gb = round(file.stat().st_size / 1e9, 1) if file is not None else 0.0
        return {"about": d["models"][model]["about"], "download_gb": gb, "ram_gb": gb or 8.0, "arena_gb": 0.0,
                "mem_total": False, "vision": False, "engine": None, "families": (family,), "local_only": True,
                "nemochonk": True, "footprint_gb": gb, "file": str(file) if file is not None else None}

    def own_size(self, family, model) -> dict | None:
        """One size of an own-path family as a model-table row for install_plan / model_table (None: not an own-path size).
        The download is the GGUF; the picture reader (mmproj, ~0.9 GB) is counted by the plan when pictures are on."""
        big = self.multi_family(family)
        if big and model in big["models"]:
            # nine shards; the memory the weights need is VRAM + RAM together WITHOUT the n-gram table (it stays on the SSD)
            gb = sum(big["sha256"][n][0] for n in [*big["models"][model]["shards"], *big["models"][model].get("shared", [])]) / 1e9
            return {"about": big["models"][model]["about"], "download_gb": round(gb, 1), "ram_gb": big["models"][model]["ram_gb"],
                    "arena_gb": round(float(big["models"][model]["ram_gb"]) - 17.0, 1), "mem_total": True, "vision": bool(big.get("vision", True)),
                    "engine": None, "families": (family,), "multi_file": True,
                    **({"local_only": True} if big["models"][model].get("local_only") else {})}
        d = (getattr(self.setup_module(), "OWN_PATH_FAMILIES", None) or {}).get(family)
        if not d and family in (getattr(self.setup_module(), "HY4_FAMILIES", None) or {}):
            return self.hy4_size(family, model)
        if not d and family in (getattr(self.setup_module(), "INKLING_FAMILIES", None) or {}):
            return self.inkling_size(family, model)
        if not d and family in (getattr(self.setup_module(), "LING32_FAMILIES", None) or {}):
            return self.ling32_size(family, model)
        if not d and family in (getattr(self.setup_module(), "NEMOCHONK_FAMILIES", None) or {}):
            return self.nemochonk_size(family, model)
        if not d and family in (getattr(self.setup_module(), "QWEN4_FAMILIES", None) or {}):
            return self.qwen4_size(family, model)
        if not d and family in (getattr(self.setup_module(), "GLIMMER_FAMILIES", None) or {}):
            return self.glimmer_size(family, model)
        if not d and family in (getattr(self.setup_module(), "DSV41_FAMILIES", None) or {}):
            return self.dsv41_size(family, model)
        if not d or model not in d["models"]:
            return None
        size_gb = d["sha256"][d["file"].format(q=model)][0] / 1e9
        return {"about": d["models"][model]["about"], "download_gb": round(size_gb, 1), "ram_gb": d["models"][model]["ram_gb"],
                # the routed experts are ~93% of the file (setup.own_path_parallel_fits_all); the dense part and buffers ~1 GB more
                "arena_gb": round(size_gb * 0.93, 1), "vision": bool(d.get("vision", True)),
                "engine": OWN_PATH_ENGINE, "families": (family,), "context_fit": self.own_context_fit(d, model)}

    @staticmethod
    def own_context_fit(fam: dict, model) -> dict | None:
        """Which context fits a card for this own-path size (#5715): strata_control/own_path_fit.py's inputs, the figures the app's estimate uses."""
        try:
            from strata_control import own_path_fit
            return own_path_fit.inputs(fam.get("name"), model)
        except ImportError:
            return None

    def _native_family_builds(self, family: str) -> list[str] | None:
        """When setup.py did not load, list builds from strata_control family modules."""
        if self.setup_module() is not None:
            return None
        try:
            from strata_control import dsv41_family, glimmer_family, hy4_family, inkling_family, ling32_family, nemochonk_family, qwen4_family, muse_glimmer_family, universal_family
            for module in (dsv41_family, glimmer_family, hy4_family, inkling_family, ling32_family, nemochonk_family, qwen4_family, muse_glimmer_family, universal_family):
                if family == module.FAMILY:
                    builds = getattr(module, "ALL_BUILDS", None) or getattr(module, "BUILDS", ()) or ()
                    return list(builds) or ["LOCAL"]
        except Exception:                               # noqa: BLE001
            pass
        return None

    def sizes_of(self, models, family) -> list:
        """The family's sizes as setup lists them: an experimental one last (never the default)."""
        s = self.setup_module()
        feed_fam = (getattr(s, "FAMILIES", None) or {}).get(family) if s else None
        if feed_fam and feed_fam.get("feed"):
            raw = feed_fam.get("models") or {}
            return list(raw) if isinstance(raw, dict) else list(raw)
        own = ((getattr(self.setup_module(), "OWN_PATH_FAMILIES", None) or {}).get(family)
               or self.multi_family(family)
               or (getattr(self.setup_module(), "HY4_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "INKLING_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "LING32_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "NEMOCHONK_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "QWEN4_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "GLIMMER_FAMILIES", None) or {}).get(family)
               or (getattr(self.setup_module(), "DSV41_FAMILIES", None) or {}).get(family))
        if own:
            raw = own["models"]
            out = list(raw) if isinstance(raw, (list, tuple)) else list(raw)
            if own.get("legacy_models"):                # Inkling-2-Mini: a quant that is no longer offered stays in the list while it is installed (never deleted, never recommended)
                have = {c.stem[len("strata-"):] for c in self.configs()}
                out += [m for m in own["legacy_models"] if (own.get("tag", "") + m).lower() in have]
            return out
        native = self._native_family_builds(family)
        if native is not None:
            return native
        return sorted((m for m in models if family in models[m].get("families", ("qwen", "swift"))),
                      key=lambda m: bool(models[m].get("experimental")))

    # ---- paths
    def settings_path(self) -> Path:
        if os.environ.get("STRATA_SETTINGS_FILE"):
            return Path(os.environ["STRATA_SETTINGS_FILE"])
        if WIN:
            return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "settings.json"
        return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"

    def data_dir(self) -> Path:
        try:
            s = json.loads(self.settings_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
        d = s.get("data_dir") if isinstance(s, dict) else None
        if not d:
            d = (os.environ.get("STRATA_DATA_DIR") or "").strip() or None
        return Path(d) if d else self.root.parent / "Strata-data"

    def _candidate_models_dirs(self) -> list[Path]:
        """Folders that hold per-family or per-model subdirs (<data_dir>/models, <data_dir>/Models, STRATA_MODELS_DIR)."""
        out: list[Path] = []
        seen: set[str] = set()

        def add(p: Path | None) -> None:
            if p is None:
                return
            try:
                key = os.path.normcase(os.path.abspath(str(p)))
            except OSError:
                return
            if key not in seen:
                seen.add(key)
                out.append(p)

        env_models = (os.environ.get("STRATA_MODELS_DIR") or "").strip()
        if env_models:
            add(Path(env_models))
            add(Path(env_models) / "models")        # the app hands the models folder to setup as the data folder: setup then writes <models folder>/models/<family> (QA0234 QA34-WIN-01, the reverse case)
            add(Path(env_models) / "Models")
        data = self.data_dir()
        add(data / "models")
        add(data / "Models")
        if data.name.lower() == "models":
            add(data)
        return out

    def _local_build_found(self, S, family: str, model: str, d: dict, fd: dict, bases=None) -> "tuple[Path | None, float | None]":
        """(files_on_disk, remaining_download_gb) when a build's primary file(s) already sit in the models folder without a run config yet."""
        if d.get("inkling"):
            from strata_control import inkling_family
            for base in (bases if bases is not None else self._candidate_models_dirs()):
                folder = base / inkling_family.FAMILY
                if not folder.is_dir():
                    continue
                found = inkling_family.model_file_in(folder, model)
                if found is None:
                    continue
                try:
                    size = found.stat().st_size
                except OSError:
                    continue
                pins = inkling_family.pins_for(found.name)
                if not pins or not any(size == p[0] for p in pins) or found.with_name(found.name + ".part").exists():
                    continue
                have_all = inkling_family.local_files(folder, build=model)
                has_vision = any(v in have_all for v in inkling_family.VISION_FILES)
                has_dflash2 = inkling_family.dflash2_sidecar(found) is not None
                rem_bytes = 0
                if not has_vision:
                    rem_bytes += inkling_family.size_of(inkling_family.VISION_FILE) or 0
                if not has_dflash2:
                    rem_bytes += inkling_family.size_of(inkling_family.DFLASH2_FILE) or 0
                return base, round(rem_bytes / 1e9, 1)
            return None, None
        if d.get("hy4") and d.get("gguf"):               # AngelSlim's GGUF build: both shards in <models>/hy4-flash
            from strata_control import hy4_gguf
            for base in (bases if bases is not None else self._candidate_models_dirs()):
                folder = base / hy4_gguf.FAMILY
                if not folder.is_dir():
                    continue
                have = hy4_gguf.local_files(folder, model)
                if hy4_gguf.first_shard_name(model) in have:
                    rem = sum((hy4_gguf.size_of(n) or 0) for n in hy4_gguf.files_of(model, True) if n not in have)
                    return base, round(rem / 1e9, 1)
            return None, None
        if d.get("hy4"):
            from strata_control import hy4_family
            for base in (bases if bases is not None else self._candidate_models_dirs()):
                folder = base / hy4_family.FAMILY
                if not folder.is_dir():
                    continue
                have = hy4_family.local_files(folder)
                if hy4_family.build_file(model) in have:
                    rem = sum((hy4_family.size_of(n) or 0) for n in hy4_family.files_of(model, True) if n not in have)
                    return base, round(rem / 1e9, 1)
            return None, None
        for base in (bases if bases is not None else self._candidate_models_dirs()):
            if not base.is_dir():
                continue
            no_vis = files_here(S, family, model, base, vision=False)
            if no_vis and no_vis.get("complete"):
                with_vis = files_here(S, family, model, base, vision=True, backend=getattr(self, "_q4_row_backend", None))
                return base, (with_vis.get("left_gb") if with_vis else 0.0)
        return None, None

    def _local_build_status(self, S, family: str, model: str, d: dict, fd: dict) -> tuple[bool, float | None]:
        """(files_on_disk, remaining_download_gb): see _local_build_found."""
        base, rem = self._local_build_found(S, family, model, d, fd)
        return base is not None, rem

    def models_base(self, S, family: str, model: str, d: dict, fd: dict, target) -> "Path | None":
        """See models_base_found."""
        return self.models_base_found(S, family, model, d, fd, target)[0]

    def models_base_found(self, S, family: str, model: str, d: dict, fd: dict, target) -> "tuple[Path | None, float | None]":
        """The models folder an install of this build must use instead of <target>/models, or None when <target>/models is the one: the folder that already holds the build's files when it is not
        <target>/models (or Models). The Models page finds files in the models folder the app was told (STRATA_MODELS_DIR, a folder chosen in Settings: `_candidate_models_dirs`), while setup writes
        <data>/models/<family>: a card that said "Model files on disk" then fetched the whole model again into <models folder>/models/... (QA0234, QA-WIN-NV; every family, 0.2.33 too).
        The ONE rule for Qwen4, Flash-Next and the other GGUF sizes, Hy4-Flash, Ling and Inkling: setup takes the folder as --models-dir."""
        own = {norm(Path(target) / "models"), norm(Path(target) / "Models")}
        here, _rem = self._local_build_found(S, family, model, d, fd, bases=[Path(target) / "models", Path(target) / "Models"])      # is it already in <target>/models?
        if here is not None:
            return None, None
        base, rem = self._local_build_found(S, family, model, d, fd)
        return (Path(base), rem) if base is not None and norm(base) not in own else (None, None)

    def allowed_roots(self) -> list[Path]:
        return [norm(self.root), norm(self.data_dir())]

    def allowed(self, p) -> bool:
        p = norm(p)
        return any(is_inside(p, r) for r in self.allowed_roots())

    def venv_python(self) -> Path:
        return self.root / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")

    def run_python(self) -> str:
        return self.python_override or str(self.venv_python())

    def state(self, name: str) -> dict:
        try:
            d = json.loads((self.state_dir / f"{name}.json").read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_state(self, name: str, d: dict | None) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        f = self.state_dir / f"{name}.json"
        if d is None:
            f.unlink(missing_ok=True)
        else:
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
            os.replace(tmp, f)

    def reap(self):
        self.children = [p for p in self.children if p.poll() is None]

    # ---- what is installed
    def configs(self) -> list[Path]:
        return sorted((p for p in self.root.glob("strata-*.json") if not p.name.endswith(".shared-settings.json")),
                      key=lambda p: p.stat().st_mtime, reverse=True)   # #346: the Chat settings file is no config

    @staticmethod
    def read_config(path: Path) -> dict:
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
            return cfg if isinstance(cfg, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def engine_here(reference: str, cfg: dict) -> bool:
        """A run config's engine named as a component ("component:strata-engine", what every install of the app and `strata launch` writes): is that
        engine installed? It is not a path on disk, so it was always counted missing, and the app listed "the engine program" beside any file that
        really was missing. Looked up without the SHA-256 check of a start (strata_control.engine_component.expand, full=False)."""
        try:
            from strata_control import engine_component as ec
            return bool(ec.expand(reference, cfg, full=False))
        except Exception:                               # noqa: BLE001 - no engine, an unknown component, a damaged folder: missing
            return False

    @staticmethod
    def context_arg(cfg: dict, val) -> str | None:
        """The context word of a run config by the ONE table of strata_control.models.context_flags (the Qwen4 .strata
        tiers spell it --max-ctx; the page compares it with its own choice, and a context it cannot read made every Load
        model of an installed tier run the setup again).  An older strata_control without the table: the flags this
        reader always knew."""
        try:
            from strata_control import models as control_models
            flags = control_models.context_flags(cfg.get("arch"))
        except Exception:                               # noqa: BLE001
            flags = ("--context",) if cfg.get("arch") == "hy4-flash" else ("--ctx",) if cfg.get("arch") in ("ling32", "qwen4exp_q4_lite") else ("--ctx", "--max-context") if cfg.get("arch") == "nemochonk" else ()
        for flag in flags:
            word = val(flag)
            if word is not None:
                return word
        return None

    def describe_config(self, path: Path, usage: dict | None = None) -> dict:
        cfg = self.read_config(path)
        a = cfg.get("args") if isinstance(cfg.get("args"), list) else []

        def val(k):
            return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
        tag = path.stem[len("strata-"):]
        missing = [p for p in [cfg.get("exe"), *[x for x in a if isinstance(x, str) and x.lower().endswith((".gguf", ".strata"))]]
                   if not p or not (self.engine_here(p, cfg) if str(p).startswith("component:") else Path(p).exists())]
        # a model in parts is whole only with every part.  Not the file of --ple-gguf: Qwen4-35B-A3B's UD-IQ4_XS and UD-IQ3_XXS installs name Unsloth's shared PLE table
        # (...-UD-Q4_K_XL-00002-of-00002.gguf) there, and its "part 1" belongs to the Q4_K_XL quant that may never be installed
        ple_files = {a[i + 1] for i, x in enumerate(a[:-1]) if x == "--ple-gguf"}
        gaps = shard_gaps([x for x in a if isinstance(x, str) and x.endswith(".gguf") and x not in ple_files])
        missing += gaps
        script = self.root / f"run-{tag}.{'bat' if WIN else 'sh'}"
        vis = cfg.get("vision")
        hy4_flash_shard = val("--vision-shard") if cfg.get("arch") == "hy4-flash" else None
        if hy4_flash_shard and not Path(hy4_flash_shard).is_file():
            missing.append(hy4_flash_shard)
        own_usage = (usage or self.disk_usage())["models"].get(tag) or {"gb": 0.0, "bytes": 0, "shared_bytes": 0}
        plan = self.removal_plan(path)
        return {"model": tag, "config": path.name, "model_name": cfg.get("model_name"),
                "context": (lambda c: int(c) if str(c or "").isdigit() else None)(val("--max-context") or self.context_arg(cfg, val)),
                "kv": val("--kv") or (cfg.get("kv") if cfg.get("arch") == "hy4-flash" else None), "images": ("gpu" if vis.get("gpu") else "cpu") if isinstance(vis, dict)
                else ("gpu" if hy4_flash_shard else "on" if val("--vision") else "off"),
                "port": cfg.get("port", self.default_port()), "host": cfg.get("host", "127.0.0.1"),
                "gpu": cfg.get("gpu"), "gpu_roles": cfg.get("gpu_roles"), "api_key_set": bool(cfg.get("api_key")),
                "low_ram": "--resident-experts" in a or "--mmap-experts" in a,
                "start_script": script.name if script.exists() else None,
                "ready": not missing and bool(cfg), "missing_files": missing[:3], "parts_missing": len(gaps),
                "settings_epoch": self.settings_epoch(cfg),      # planned by an older Strata? `refresh`: preparing again re-plans it without touching what the person set
                "disk_gb": own_usage["gb"], "disk_bytes": own_usage["bytes"],
                "shared_bytes": own_usage["shared_bytes"],
                # what Delete would remove (files in Strata's own folders that no other model uses); the person's own GGUF folders stay
                "removable_gb": plan["gb"], "kept_files": len(plan["keep"]),
                "update": self.tier_update_of(cfg),      # Qwen4-35B-A3B Compact / Balanced still the v2 file: {from, to, old_bytes, new_bytes, ...}; the v3 file is offered, the v2 one stays valid and runs
                "move": self.route_move_of(cfg),         # a Qwen4 .strata config that runs on strata-q4-lite and that the route rule now sends to the main engine: {build, minutes, ok, reason, note, ...}; the app's first Load runs the move
                "last_used": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime)),
                **self.custom_fields(cfg)}

    @staticmethod
    def route_move_of(cfg: dict) -> dict | None:
        """strata_control/qwen4_move.of_config for the run config, without the paths: whether the model needs the one-time move to the main engine, whether the disk and the picture reader allow it now (`ok`), and the plain
        sentence for the Models page when they do not (`note`).  None for every other model."""
        try:
            from strata_control import qwen4_move
            info = qwen4_move.of_config(cfg)
            return None if info is None else {k: info[k] for k in ("build", "minutes", "pictures", "need_gb", "free_gb", "ok", "reason", "note", "converted", "pictures_dropped")}
        except Exception:                               # noqa: BLE001 - an older strata_control without the module: nothing to move
            return None

    @staticmethod
    def tier_update_of(cfg: dict) -> dict | None:
        try:
            from strata_control import qwen4_update
            return qwen4_update.update_for_config(cfg)
        except Exception:                               # noqa: BLE001 - an older strata_control without the module: no update to offer
            return None

    @staticmethod
    def settings_epoch(cfg: dict) -> dict:
        try:
            from strata_control import state_epoch
            return state_epoch.status(cfg)
        except Exception:                               # noqa: BLE001 - an older strata_control without the module: nothing to say
            return {"stale": False, "refresh": False, "why": None}

    @staticmethod
    def custom_fields(cfg: dict) -> dict:
        """A custom build's row says so (custom, display_name, base_family, base_model, custom_bytes, display_family, badge); an official model's row has none of these keys."""
        try:
            from strata_control import custom_models
            return custom_models.summary_fields(cfg)
        except Exception:                               # noqa: BLE001 - an older strata_control without the module: no custom rows
            return {}

    # ---- what a model owns on disk (Delete, and the per-model disk usage in Storage)
    FILE_FLAGS = ("--native", "--ple-gguf", "--embd-gguf", "--native-dense-gguf", "--model", "--vision", "--loop-adapter", "--loop-file", "--dmtp5", "--tokenizer")      # (a .strata build names its model with --model, its picture reader after --vision, its Loop file after --loop-adapter / --loop-file; a bare --vision names nothing)
    DIR_FLAGS = ("--pack", "--mtp")
    CONFIG_PATH_KEYS = ("qwen4_mtp", "qwen4_loop", "ling32_mtp", "nemochonk_dmtp5", "nemochonk_vision")      # a file or folder a run config names in a key of its own (the draft layer and the Loop of a Qwen4 build, Ling's draft layer): part of the model's files too

    def model_paths(self, cfg: dict) -> tuple[list, list]:
        """(the GGUF files, the folders) a run config names: --native/--ple-gguf/... and --pack/--mtp, plus any other .gguf."""
        a = [x for x in (cfg.get("args") or []) if isinstance(x, str)]
        files = [Path(a[i + 1]) for i, x in enumerate(a[:-1]) if x in self.FILE_FLAGS and not a[i + 1].startswith("--")]
        files += [Path(x) for x in a if x.lower().endswith(".gguf")]
        dirs = [Path(a[i + 1]) for i, x in enumerate(a[:-1]) if x in self.DIR_FLAGS and not a[i + 1].startswith("--")]      # a Hy4-Flash GGUF's --mtp is a switch, not a folder
        for key in self.CONFIG_PATH_KEYS:                    # Delete took only the PLE file of a Qwen4 .strata build: the model, the draft layer, the Loop file and the picture reader are named elsewhere
            value = cfg.get(key)
            if isinstance(value, str) and value:
                (dirs if Path(value).is_dir() else files).append(Path(value))
        vision = cfg.get("vision")
        mm = vision.get("mmproj") if isinstance(vision, dict) else None
        if isinstance(mm, str) and mm.lower().endswith(".gguf") and cfg.get("arch") == "qwen4exp_q4_lite":
            files.append(Path(mm))                           # (a Qwen4 GGUF build's picture file; another installed model that names it keeps it: removal_plan's `shared`)
        for f in list(files):                           # a Qwen4 GGUF build's trunk view is made from its first shard, which no argument names (the PLE argument names shard 2, which for UD-Q8_K_XL is the UD-Q6_K_XL file): Delete took the view and left that shard (40 GB for UD-Q8_K_XL) behind
            m = TRUNK_VIEW_NAME.match(f.name)
            if m and cfg.get("arch") == "qwen4exp_q4_lite":
                try:
                    from strata_control import qwen4_family
                    files.append(f.parent / qwen4_family.gguf_files(m.group(1) or qwen4_family.GGUF_BUILD)["shard1"][0].rsplit("/", 1)[-1])
                except (ImportError, KeyError, ValueError):
                    pass
        seen, once = set(), []
        for f in files:                                 # one file named by several flags is still one file
            if norm(f) not in seen:
                seen.add(norm(f))
                once.append(f)
        seen_d, once_d = set(), []
        for d in dirs:
            if norm(d) not in seen_d:
                seen_d.add(norm(d))
                once_d.append(d)
        return once, once_d

    def shards_of(self, cfg: dict, files: list) -> list:
        """A Qwen4 GGUF build names its files itself (model_paths: the trunk view, its own first shard, the PLE shard), so the other parts of a shard are not taken
        along: UD-Q8_K_XL's PLE argument is the UD-Q6_K_XL shard 2, and its sibling (the whole UD-Q6_K_XL first shard) is not a file of the UD-Q8_K_XL build."""
        return list(files) if cfg.get("arch") == "qwen4exp_q4_lite" else self.with_shards(files)

    @staticmethod
    def with_shards(files: list) -> list:
        """The files plus the other parts of every multi-part GGUF among them (name-00001-of-00004.gguf: the config names only the
        first), so deleting a model takes all its parts and never leaves 100 GB behind (#3716)."""
        out, seen = [], set()
        for f in files:
            names = [Path(f)]
            m = SHARD_NAME.match(str(f))
            if m:
                names += [Path(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)]
            for n in names:
                key = norm(n)
                if key not in seen:
                    seen.add(key)
                    out.append(n)
        return out

    @staticmethod
    def tree_bytes(path: Path) -> int:
        if path.is_file():
            try:
                return path.stat().st_size
            except OSError:
                return 0
        total = 0
        for base, _d, names in os.walk(path):
            for n in names:
                try:
                    total += os.stat(os.path.join(base, n)).st_size
                except OSError:
                    pass
        return total

    @staticmethod
    def file_key(path: Path):
        """What makes two names the same file on disk: device + inode (hard links), else the resolved path."""
        try:
            st = os.stat(path)
            if st.st_ino:
                return ("ino", st.st_dev, st.st_ino), st.st_size
            return ("path", str(norm(path))), st.st_size
        except OSError:
            return None, 0

    def used_files(self, cfg: dict) -> dict:
        """Every file a model really uses, from its run config: all parts of a multi-part GGUF (the config names the first), the
        picture reader, the packs and the draft layer folders.  {file identity: bytes}, wherever they live (the Strata folders or the
        person's own)."""
        files, dirs = self.model_paths(cfg)
        paths = list(files)
        vis = cfg.get("vision")
        if isinstance(vis, dict) and isinstance(vis.get("mmproj"), str):
            paths.append(Path(vis["mmproj"]))
        for f in list(paths):                           # the other parts of a multi-part file
            m = SHARD_NAME.match(str(f))
            if m:
                paths += [Path(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)]
        for d in dirs:
            for base, _sub, names in os.walk(d):
                paths += [Path(base) / n for n in names]
        out = {}
        for p in paths:
            if p.is_file():
                key, size = self.file_key(p)
                if key is not None:
                    out[key] = size
        return out

    def disk_usage(self) -> dict:
        """What the installed models take on disk, from the real files: each model's own files, the files shared between models
        (the picture reader, the draft layer) counted ONCE, and the total.  A model's own figure leaves out the shared files and
        every other model's; rows plus 'shared' add up to the total."""
        per = {c.stem[len("strata-"):]: self.used_files(self.read_config(c)) for c in self.configs()}
        owners: dict = {}
        for files in per.values():
            for k in files:
                owners[k] = owners.get(k, 0) + 1
        models, shared = {}, {}
        for tag, files in per.items():
            own = sum(b for k, b in files.items() if owners[k] == 1)
            models[tag] = {"bytes": own, "gb": round(own / 1e9, 2), "files": len(files),
                           "shared_bytes": sum(b for k, b in files.items() if owners[k] > 1)}
            shared.update({k: b for k, b in files.items() if owners[k] > 1})
        shared_bytes = sum(shared.values())
        total = sum(m["bytes"] for m in models.values()) + shared_bytes
        return {"models": models, "shared_bytes": shared_bytes, "shared_gb": round(shared_bytes / 1e9, 2),
                "total_bytes": total, "total_gb": round(total / 1e9, 2)}

    @staticmethod
    def made_by_strata(p: Path, is_dir: bool) -> bool:
        """A download or pack Strata wrote itself, even in a models folder the person picked or the app chose: a finished GGUF has its
        .done mark beside it, a prepared pack has its conversion record. The person's own GGUF files have neither (#3716)."""
        try:
            if is_dir:
                return any((p / n).is_file() for n in ("conversions.json", "experts.bin.src.json"))
            return p.with_name(p.name + ".done").is_file()
        except OSError:
            return False

    def prepared_by_strata(self, p: Path) -> bool:
        """A file an install made (the model view for the engine, the expert table): it lies in Strata's own `prepared/<build>` folder (models/<family>/prepared/<quant>/)."""
        try:
            return p.parent.parent.name == "prepared" and self.allowed(p)
        except (OSError, ValueError):
            return False

    def removal_plan(self, config: Path) -> dict:
        """What deleting this model removes and what it keeps. A file or folder another installed model's config still names
        (the shared MTP draft, a shared PLE shard) is kept; so is anything outside Strata's own folders."""
        from strata_control import provenance
        cfg = self.read_config(config)
        files, dirs = self.model_paths(cfg)
        files = self.shards_of(cfg, files)
        used_files, used_dirs = set(), set()
        for other in self.configs():
            if norm(other) == norm(config):
                continue
            other_cfg = self.read_config(other)
            f, d = self.model_paths(other_cfg)
            f = self.shards_of(other_cfg, f)
            used_files |= {norm(x) for x in f}
            used_dirs |= {norm(x) for x in d}
        remove, keep = [], []
        custom = isinstance(cfg, dict) and cfg.get("custom") is True       # a custom build: the person's own model files (a fine-tune, a merge, another quantization)

        def shared(p: Path, is_dir: bool) -> bool:
            n = norm(p)
            if n in used_files or n in used_dirs or any(is_inside(u, n) for u in used_files | used_dirs) and is_dir:
                return True
            return any(is_inside(n, u) for u in used_dirs)

        for p, is_dir in [(x, False) for x in files] + [(x, True) for x in dirs]:
            if not p.exists():
                continue
            if custom and (not is_dir or not self.made_by_strata(p, True)):
                # a custom build is removed from Strata's list, never from the disk: its model files (and the Engram / picture files an official install may share) stay
                keep.append({"path": str(p), "reason": "your own model file: it stays where it is"})
            elif not is_dir and provenance.is_user(p):
                keep.append({"path": str(p), "reason": provenance.why_kept(p)})        # the person pointed Strata at it: never deleted, wherever it lies
            elif not self.allowed(p) and not self.made_by_strata(p, is_dir):
                keep.append({"path": str(p), "reason": "outside Strata's folders"})
            elif shared(p, is_dir):
                keep.append({"path": str(p), "reason": "another installed model still uses it"})
            elif not is_dir and not (provenance.why_deletable(p, finish_mark=self.made_by_strata(p, False)) or self.prepared_by_strata(p)):
                keep.append({"path": str(p), "reason": provenance.why_kept(p)})        # only files Strata downloaded (or made) are deleted
            else:
                why = "prepared by Strata" if is_dir else (provenance.why_deletable(p, finish_mark=self.made_by_strata(p, False)) or "prepared by Strata")
                remove.append({"path": str(p), "kind": "folder" if is_dir else "file", "bytes": self.tree_bytes(p), "why": why})
                if not is_dir:
                    for extra in (p.with_name(p.name + ".done"), p.with_name(p.name + ".part"),
                                  p.with_name(p.name + ".part.chunks")):
                        if extra.exists():
                            remove.append({"path": str(extra), "kind": "file", "bytes": self.tree_bytes(extra), "why": "Strata's own bookkeeping for that file"})
        tag = config.stem[len("strata-"):]
        for extra in (config, config.with_name(config.name + ".bak"), config.with_name(f"strata-{tag}.log"),
                      self.root / f"run-{tag}.bat", self.root / f"run-{tag}.sh"):
            if extra.exists():
                remove.append({"path": str(extra), "kind": "file", "bytes": self.tree_bytes(extra), "why": "this model's settings"})
        total = sum(x["bytes"] for x in remove)
        return {"model": tag, "remove": remove, "keep": keep, "bytes": total, "gb": round(total / 1e9, 2)}

    def find_config(self, model: str | None) -> Path:
        have = self.configs()
        if not have:
            raise ToolError("no model is installed in " + str(self.root) + " yet: install one first (strata_install)")
        if not model:
            return have[0]                              # the most recently used, as setup starts it
        m = model.strip().lower()
        exact = [c for c in have if c.stem[len("strata-"):] == m]
        if exact:
            return exact[0]
        by_name = [c for c in have if str(self.read_config(c).get("model_name", "")).lower() == m]
        if by_name:
            return by_name[0]
        ends = [c for c in have if c.stem.endswith("-" + m)]
        if len(ends) == 1:
            return ends[0]
        raise ToolError(f"no installed model {model!r}; installed: " +
                        ", ".join(c.stem[len("strata-"):] for c in have))

    def engine_info(self) -> dict:
        for d in ("engine",):
            try:
                meta = json.loads((self.root / d / "BUILD.json").read_text())
                return {"folder": d, "version": meta.get("version"), "source": meta.get("source"),
                        "backend": meta.get("backend")}
            except (OSError, ValueError):
                continue
        return {"folder": None, "version": None}

    def installed(self) -> dict:
        data = self.data_dir()
        items = {}
        for sub in ("models", "packs"):
            for base in dict.fromkeys([data, self.root]):
                d = base / sub
                if d.is_dir():
                    for c in sorted(d.iterdir()):
                        if c.is_dir():
                            ggufs = list(c.glob("*.gguf"))
                            entry = {"folder": str(c), "size_gb": dir_size_gb(c)}
                            if sub == "models":
                                entry["complete"] = bool(ggufs) and all(
                                    g.with_name(g.name + ".done").exists() for g in ggufs)
                                entry["downloading"] = bool(list(c.glob("*.part")))
                            items.setdefault(sub, []).append(entry)
        mtp = data / "mtp" / "rt" / "experts.bin"
        usage = self.disk_usage()
        return {"strata_folder": str(self.root), "data_folder": str(data), "data_folder_exists": data.is_dir(),
                "python_env": self.venv_python().exists(), "engine": self.engine_info(),
                "models": [self.describe_config(c, usage) for c in self.configs()],
                "usage": usage,
                "downloads": items.get("models", []), "prepared": items.get("packs", []),
                "draft_layer": mtp.exists()}

    # ---- the PC
    HW_TTL_S = 600

    def hardware(self, fresh=False, stale_ok=False) -> dict:
        """The PC, read at most once per HW_TTL_S.  stale_ok (a long-lived screen, `strata launch`): an answer older than that is returned AT ONCE
        and a background thread reads the PC again for the next call, so no key press ever waits for the read (#7183: the first value-changing
        key after ten idle minutes froze the Terminal for 12 s on Windows).  The first read has nothing to return and is waited for; fresh=True
        always reads now."""
        cached = self._hw_cache
        if cached and not fresh and time.time() - cached[0] < self.HW_TTL_S:
            hw = dict(cached[1])
        elif cached and not fresh and stale_ok:
            self._refresh_hardware_later()
            hw = dict(cached[1])
        else:
            hw = self._hardware()
            self._hw_cache = (time.time(), hw)
            hw = dict(hw)
        hw["disk_free_gb"] = self.disk_free(self.data_dir())
        return hw

    def _refresh_hardware_later(self) -> threading.Thread | None:
        """One background re-read of the PC (never two at once); the result replaces the cache.  A read that fails keeps the old answer."""
        with self._hw_lock:
            if self._hw_refreshing:
                return None
            self._hw_refreshing = True

        def work():
            try:
                self._hw_cache = (time.time(), self._hardware())
            except Exception:                           # noqa: BLE001 - the answer from before stays
                pass
            finally:
                self._hw_refreshing = False
        t = threading.Thread(target=work, name="strata-hardware-refresh", daemon=True)
        self._hw_thread = t
        t.start()
        return t

    @staticmethod
    def disk_free(p: Path) -> float | None:
        p = Path(p)
        while not p.exists() and p.parent != p:
            p = p.parent
        try:
            return round(shutil.disk_usage(p).free / 1e9, 1)
        except OSError:
            return None

    def _hardware(self) -> dict:
        """One read of this PC.  On Windows the display adapters are read ONCE for the whole read (setup.win_video_scope) instead of by four
        PowerShell starts, one for each consumer (#7183: 12 s on a Ryzen 7 5700X + R9700, mostly PowerShell start-up)."""
        S = self.setup_module()
        scope = getattr(S, "win_video_scope", None) if (S is not None and WIN) else None
        if scope is None:
            return self._hardware_read(S)
        with scope():
            try:
                _HW_VIDEO.rows = S.win_video_rows()
            except Exception:                           # noqa: BLE001 - each consumer then asks for itself, as before
                _HW_VIDEO.rows = None
            try:
                return self._hardware_read(S)
            finally:
                _HW_VIDEO.rows = None

    def _hardware_read(self, S) -> dict:
        hw = {"os": f"{platform.system()} {platform.release()}", "os_version": platform.version(),
              "machine": platform.machine(), "python": platform.python_version()}
        if not WIN and Path("/proc/version").exists():
            try:
                hw["wsl"] = "microsoft" in Path("/proc/version").read_text().lower()
            except OSError:
                pass
        try:
            hw["ram_gb"] = round(S.ram_gb(), 1) if S else round(own_ram_gb(), 1)
        except Exception:                               # noqa: BLE001
            hw["ram_gb"] = round(own_ram_gb(), 1)
        try:
            avail = S.ram_free_gb() if (S and hasattr(S, "ram_free_gb")) else None
            if avail is None:
                from strata_control import split_engine
                _tot, avail = split_engine.ram_gib()
            if avail and float(avail) > 0:
                hw["ram_available_gb"] = round(float(avail), 1)
        except Exception:                               # noqa: BLE001
            pass
        if S and WIN:
            try:
                hw["page_file_gb"] = round(S.page_file_gb(), 1)
            except Exception:                           # noqa: BLE001
                pass
        try:
            if S:
                name, avx2, avx512 = S.cpu_info()
            else:
                name, avx2, avx512 = platform.processor() or "unknown CPU", None, None
            hw["cpu"] = {"name": name, "cores": physical_cores(), "threads": os.cpu_count(), "avx2": avx2, "avx512": avx512}
        except Exception:                               # noqa: BLE001
            hw["cpu"] = {"name": platform.processor(), "cores": physical_cores(), "threads": os.cpu_count()}
        if sys.platform == "darwin":                    # a Mac: one pool of unified memory, the Metal engine (strata_control/mac_fit.py)
            return self._mac_hardware(hw)
        nv = []
        try:
            nv = S.gpus() if S else own_nvidia_gpus()
        except Exception:                               # noqa: BLE001
            nv = own_nvidia_gpus()
        for g in nv:
            g["vendor"] = "nvidia"
            g["vram_gb"] = round(g["vram_gb"], 1)
            try:
                g["problem"] = S.gpu_problem(g) if S else (None if int(g["arch"]) >= 75 else "older than RTX 20")
            except Exception:                           # noqa: BLE001
                g["problem"] = None
            g["usable"] = g["problem"] is None
        amd = []
        try:                                            # Linux: the kernel's KFD topology; Windows: the display adapters' PCI ids + registry (setup.amd_gpus_win)
            amd = S.amd_gpus() if S else []
            for g in amd:
                g["vendor"] = "amd"
                g["vram_gb"] = round(g["vram_gb"], 1)
                g["problem"] = S.amd_problem(g)
                g["usable"] = g["problem"] is None
        except Exception:                               # noqa: BLE001
            amd = []
        if not WIN and not amd and shutil.which("rocm-smi"):
            amd = rocm_smi_gpus()
        if not WIN and not amd:                         # no setup module, no rocm-smi (ROCm from a Python venv): the kernel's own list
            amd = kfd_gpus()
        # A PC whose only NVIDIA cards are Pascal / Volta (two GTX 1080s) and that has no AMD card Strata can use: setup runs them with the
        # CUDA 12 engine (old_gpus_opt_in), so the app must not call it "no supported graphics card" and start both cards Off (#3655).
        # A PC with a newer card keeps recommending that one; naming an old card is still the opt-in.
        try:
            if S and nv and S.old_gpus_opt_in(nv, (), None, any(g.get("usable") for g in amd)):
                for g in nv:
                    if S.sm60_card(g["arch"]) and g.get("problem") and "older than the RTX 20" in str(g["problem"]):
                        g["problem"], g["usable"], g["engine_variant"] = None, True, "cuda12"
        except Exception:                               # noqa: BLE001 - the hardware page never breaks over this
            pass
        if any(g.get("usable") for g in nv):
            for g in amd:                             # a Ryzen's integrated graphics beside an NVIDIA card: the engine runs on the NVIDIA card
                if g.get("uma") and g.get("usable"):
                    g["usable"], g["problem"] = False, "integrated graphics: Strata uses the NVIDIA card in this computer"
        try:                                            # does the card drive a display?  (the app keeps less VRAM free on one that does not, #3215)
            mark_display(nv + amd, nvidia_display_active() if nv else {}, windows_desktop_adapters() if WIN and amd else [])
        except Exception:                               # noqa: BLE001 - unknown stays unknown: the app then keeps its safety default
            pass
        try:                                            # the reserve setup writes for this chip when a run config names none (strata_control/setup_config.py UMA_WIN_RESERVE_MIB, G16):
            # the app's Load uses it on a one-card run whose config has no reserve of setup's, so the app and `strata launch` start the same engine line (QAGUI-STRIX 11-09).
            # The same condition as setup_config.config_for: Windows, the HIP engine (an AMD card), unified memory, gfx1151 exactly (gfx_arch_is: "gfx1151" or "gfx1151:...").
            if WIN and amd:
                if str(self.src) not in sys.path:
                    sys.path.insert(0, str(self.src))
                from strata_control import setup_config
                for g in amd:
                    arch = str(g.get("arch") or "")
                    if g.get("uma") and (arch == "gfx1151" or arch.startswith("gfx1151:")):
                        g["setup_reserve_mib"] = setup_config.UMA_WIN_RESERVE_MIB
        except Exception:                               # noqa: BLE001 - an older Control folder: no field, the app keeps its own floor
            pass
        arc = []
        if True:                                        # an Intel Arc (the SYCL engine; Linux, and Windows since Ling on Intel ships): only a PC with no usable NVIDIA or AMD card gets one (strata_control/intel_app.py cards_to_add decides the platform)
            try:
                if str(self.src) not in sys.path:
                    sys.path.insert(0, str(self.src))
                from strata_control import intel_app
                arc = intel_app.cards_to_add(nv, amd)
            except Exception:                           # noqa: BLE001 - an older Control folder without it: the report is what it was
                arc = []
        hw["gpus"] = nv + amd + arc
        for g in hw["gpus"]:                            # each make numbers its cards from 0 (the engine drives one make): a stable id tells two cards apart
            g.setdefault("id", f"{g.get('vendor') or 'gpu'}:{g.get('index')}")
        try:                                            # how fast each card is (SMs x clock): the app and the Terminal pick the Main card by it
            from strata_control import gpu_roles
            gpu_roles.add_speeds(hw["gpus"])
        except Exception:                               # noqa: BLE001 - unknown speed: the card with the most memory is Main
            pass
        self._engine_code(hw)
        self._engine_vendor(hw)
        if WIN:
            hw["display_adapters"] = windows_video_controllers()
        hw["nvidia_smi"] = bool(shutil.which("nvidia-smi"))
        return hw

    @staticmethod
    def _engine_code(hw: dict) -> None:
        """An AMD card the installed engine package has no code for is not one Strata can run on (the engine would stop on it, #3203): flag it
        unusable with the plain reason, so the card lists and "Automatic" leave it out.  Only a package that lists its archs speaks here."""
        amd = [g for g in hw.get("gpus", []) if g.get("vendor") == "amd" and g.get("arch")]
        if not amd:
            return
        try:
            from strata_control import engine_component as ec
            rep = ec.status()
            eng = rep.get("engine") or {}
            built = [a for a in eng.get("archs") or [] if str(a).startswith("gfx")]
            if not rep.get("usable") or eng.get("backend") != "hip" or not built:
                return
        except Exception:                               # noqa: BLE001 - never break the hardware page over this
            return
        for g in amd:
            if g["arch"] not in built and g.get("usable") is not False:
                g["usable"] = False
                g["problem"] = (ec.no_package_note([g["arch"]]) or f"this Strata engine has no code for {g['arch']} (it is built for {', '.join(built)})")

    @staticmethod
    def _engine_vendor(hw: dict) -> None:
        """One engine drives the cards of ONE make (CUDA: NVIDIA, HIP: AMD, ...): note which one for this PC (the installed engine's, else the one
        setup fetches first) and, when the other make has the bigger card, the one plain line that says so. The model list below only counts
        the cards this engine can drive; a model is never split across makes (strata_control/gpu_fit.py)."""
        try:
            from strata_control import gpu_fit
            backend = None
            try:
                from strata_control import engine_component as ec
                rep = ec.status()
                backend = (rep.get("engine") or {}).get("backend") if rep.get("usable") else None
            except Exception:                           # noqa: BLE001
                backend = None
            vendor = gpu_fit.pick_vendor(hw.get("gpus", []), backend)
            hw["engine_vendor"] = vendor
            note = gpu_fit.other_vendor_note(hw.get("gpus", []), vendor)
            if note:
                hw["gpu_note"] = note
        except Exception:                               # noqa: BLE001 - never break the hardware page over this
            pass

    @staticmethod
    def engine_gpus(hw: dict | None) -> list:
        """The usable cards the engine of this PC drives (all usable cards when the make is not known)."""
        hw = hw or {}
        vendor = hw.get("engine_vendor")
        return [g for g in hw.get("gpus", []) if g.get("usable") and (not vendor or not g.get("vendor") or g.get("vendor") == vendor)]

    # ---- a Mac (Apple Silicon): unified memory, the Metal engine.  The rules are strata_control/mac_fit.py's (the same module
    # metal/setup_mac.py uses), so the app, the Terminal and a Mac that builds the engine itself judge a model the same way.
    def mac(self):
        """strata_control/mac_fit.py, or None when this Strata folder does not carry it."""
        try:
            if str(self.src) not in sys.path:
                sys.path.insert(0, str(self.src))
            from strata_control import mac_fit
            return mac_fit
        except Exception as e:                          # noqa: BLE001
            log(f"strata_control/mac_fit.py could not be imported ({e})")
            return None

    def _mac_hardware(self, hw: dict) -> dict:
        mf = self.mac()
        info = mf.mac_info() if mf else {"chip": platform.processor() or "Apple silicon", "ram_gb": hw.get("ram_gb") or 0.0,
                                         "macos": platform.mac_ver()[0], "arm64": platform.machine() == "arm64", "clt": "x"}
        problems = mf.mac_problems(info, need_compiler=False) if mf else []
        ram = round(float(info.get("ram_gb") or hw.get("ram_gb") or 0.0), 1)
        hw["ram_gb"] = ram
        hw["cpu"] = {"name": info["chip"], "cores": os.cpu_count(), "avx2": None, "avx512": None}
        # The graphics memory IS the RAM here: vram_gb stays 0 so nothing is counted twice (the pages that fit RAM + VRAM add them up).
        hw["gpus"] = [{"index": 0, "name": info["chip"], "vendor": "apple", "vram_gb": 0.0, "unified_gb": ram, "arch": "apple-gpu",
                       "problem": problems[0] if problems else None, "usable": not problems}]
        hw["mac"] = {"chip": info["chip"], "macos": info.get("macos"), "unified_gb": ram}
        hw["nvidia_smi"] = False
        return hw

    def _mac_sizes(self, models: dict, family: str = "qwen") -> list:
        """The sizes the app offers on a Mac: the GSQ-RCO files of the Qwen family (two shards, no repack), agentionai's Gyro files (one
        file, no repack) and, since round 0214, Unsloth's sets (many shards: setup.py's Mac install repacks them with
        metal/tools/metal_repack.py, as the Terminal's setup does); a set the Metal engine cannot run yet is left out (mac_fit.MAC_MODELS "missing")."""
        mf = self.mac()
        return [m for m in mf.app_sizes(family) if m in models] if mf else []

    def _mac_verdict(self, model: str, ram: float) -> str:
        mf = self.mac()
        from strata_control import fit_label
        if ram < mf.MIN_STREAM_RAM_GB:
            return fit_label.SLOWER                          # too little memory for the Metal engine's streaming: the same two words, said not refused
        return fit_label.SLOWER if mf.streams(model, ram) else fit_label.FITS          # the Mac's own count of what stays in memory (strata_control/mac_fit.py)

    def _mac_recommend(self, hw: dict, models: dict, families: dict) -> dict:
        mf = self.mac()
        ram = float(hw.get("ram_gb") or 0)
        usable = [g for g in hw.get("gpus", []) if g.get("usable")]
        if not mf or not usable:
            why = (hw.get("gpus") or [{}])[0].get("problem") or "this Mac cannot run the Metal engine"
            return {"family": None, "model": None, "why": why}
        if ram < mf.MIN_STREAM_RAM_GB:
            return {"family": None, "model": None,
                    "why": f"{ram:.0f} GB of unified memory: Strata needs {mf.MIN_STREAM_RAM_GB:.0f} GB or more on a Mac (32 GB or more is what it was tested on)"}
        model, notes = mf.recommend_model(ram)
        notes = [n for n in notes if "UD-Q4_K_XL" not in n]          # the app does not offer the Unsloth files yet
        if model not in self._mac_sizes(models):
            model = "Q2_0"
        if mf.streams(model, ram):
            speed = mf.STREAM_MEASURED.get(model)
            why = (f"{ram:.0f} GB of unified memory: no size fits whole, so {model}'s experts are read from the SSD as it answers"
                   + (f" ({speed} measured on a 32 GB Mac mini)" if speed else ""))
        else:
            why = f"{ram:.0f} GB of unified memory: {model} stays in memory (the best size that does)"
        ctx = mf.recommend_context(ram)
        return {"family": "qwen", "model": model, "title": families["qwen"]["title"] + " " + model, "context": ctx,
                "backend": "metal", "gpu": {k: usable[0].get(k) for k in ("index", "name", "vram_gb")},
                "download_gb": models[model]["download_gb"], "why": why, "notes": notes,
                "setup_command": f"./setup.sh --setup --yes --family qwen --model {model} --context {ctx}"}

    def _mac_model_table(self, hw: dict) -> list:
        models, families, _ctx, _src = self.tables()
        from strata_control import fit_label
        ram = float(hw.get("ram_gb") or 0)
        have = {c.stem[len("strata-"):] for c in self.configs()}
        out = []
        S = self.setup_module()
        for family in (self.mac().all_families() if self.mac() else ("qwen", "gyro")):      # Qwen, Unsloth's sets, then Gyro: never the default
            fd = families.get(family)
            if fd is None:
                continue
            sizes = []
            for m in self._mac_sizes(models, family):
                d = models[m]
                tag = (fd.get("tag", "") + m).lower()
                on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, family, m, d, fd)
                sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"], "experimental": False,
                              "images": d.get("vision", fd.get("vision", True)) is not False,   # the Mac engine carries the picture reader (Metal)
                              "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                              "memory_gb": round(float(d.get("arena_gb") or d["ram_gb"]) + 1.0, 1),
                              "fit_gb": fit_label.files_gb(family, m, d),
                              **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                              "on_this_pc": self._mac_verdict(m, ram) if ram else None, "installed": tag in have, "id": tag})
            if sizes:
                out.append({"family": family, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                            "images": any(x["images"] for x in sizes), "sizes": sizes})
        ds = self._mac_deepseek(hw, have)                # DeepSeek-V4.1-Flash on the Mac (0.2.7.1): after Qwen, never the default
        if ds is not None:
            out.append(ds)
        strata_builds, gguf_builds = self.hy4_visible(), self.hy4_gguf_visible(hw)
        if strata_builds or gguf_builds:
            usable = self.engine_gpus(hw) or ([{"unified_gb": ram}] if ram else [])
            for f, fd in (getattr(S, "HY4_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    from strata_control import hy4_gguf
                    is_gguf = hy4_gguf.is_build(m)
                    tag = (fd.get("tag", "") + m).lower()
                    if (is_gguf and not gguf_builds and tag not in have) or (not is_gguf and not strata_builds):
                        continue                        # the GGUF builds: only on an NVIDIA computer (or while installed); the `.strata` builds: only with a source or files here
                    d = self.hy4_size(f, m)
                    if not d:
                        continue
                    hy4 = self.hy4_fit_row(m, ram if ram else None, usable)
                    verdict = None if hy4 is None else ("may run slower" if hy4["mode"] in ("cross_tier_ssd", "near_resident_ssd") and is_gguf else "may run slower" if hy4["mode"] == "cross_tier_ssd" else "fits")
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"hy4": hy4} if hy4 else {}),
                                  **({"format": "gguf", "gpu_vendor": "nvidia", "label": hy4_gguf.BUILDS[m]["label"]} if is_gguf else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": verdict, "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        if self.nemochonk_visible():                    # Mistral 5 NemoChonk-Nano-95B-A7B on a Mac: one memory pool (strata_control/nemochonk_fit.py), the Metal engine
            usable = self.engine_gpus(hw) or ([{"vendor": "apple", "unified_gb": ram, "usable": True, "arch": "apple-gpu"}] if ram else [])
            for f, fd in (getattr(S, "NEMOCHONK_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.nemochonk_size(f, m)
                    if not d:
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    nemo = self.nemochonk_fit_row(m, ram if ram else None, usable, ram_available_gib=hw.get("ram_available_gb"))
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"offered": False, "offered_note": nemo["backend_words"]} if (nemo and not nemo.get("shipped", True)) else {}),
                                  **({"nemochonk": nemo} if nemo else {}),
                                  **({"credit": d["credit"]} if d.get("credit") else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": False,                   # the frozen Mac engine reads no pictures (nemochonk_family.METAL_NO_PICTURES_WORDS)
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": None if nemo is None else ("may run slower" if nemo["mode"] == "cross_tier_ssd" else "fits"), "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": False, "sizes": sizes})
        if self.inkling_visible():
            usable = self.engine_gpus(hw) or ([{"unified_gb": ram}] if ram else [])
            for f, fd in (getattr(S, "INKLING_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.inkling_size(f, m)
                    if not d:
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    ink = self.inkling_fit_row(m, ram if ram else None, usable)
                    verdict = None if ink is None else ("may run slower" if ink["mode"] == "cross_tier_ssd" else "fits")
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"inkling": ink} if ink else {}),
                                  **({"format": d["format"]} if d.get("format") else {}),
                                  **({"offered": False} if d.get("offered") is False else {}),
                                  **({"credit": d["credit"]} if d.get("credit") else {}),
                                  **({"update_available": True} if tag in have and self.inkling_old_file(tag, m) else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": verdict, "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        if self.ling32_visible():                       # inclusionAI Ling-3.2-Air on a Mac: the Metal engine keeps the whole model in memory (no tiers), pictures read on the processor (Metal engine, CPU encoder)
            usable = self.engine_gpus(hw) or ([{"vendor": "apple", "unified_gb": ram, "usable": True, "arch": "apple-gpu"}] if ram else [])
            for f, fd in (getattr(S, "LING32_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.ling32_size(f, m)
                    if not d:
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    ling = self.ling32_fit_row(m, ram if ram else None, usable)
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"ling32": ling} if ling else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": None if ling is None else "fits", "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        if self.qwen4_visible():                        # Qwen Qwen4-35B-A3B on a Mac: one memory pool for the build and the PLE table
            usable = self.engine_gpus(hw) or ([{"vendor": "apple", "unified_gb": ram, "usable": True, "arch": "apple-gpu"}] if ram else [])
            for f, fd in (getattr(S, "QWEN4_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.qwen4_size(f, m)
                    if not d:
                        continue
                    from strata_control import qwen4_family as _q4f
                    if _q4f.gsq_hidden(m, "metal"):                    # ISTA-DASLab's GSQ-RCO builds: the Metal engine has no kernels for their expert types
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    q4 = self.qwen4_fit_row(m, ram if ram else None, usable)
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": self.qwen4_download_gb(m, ram if ram else None, usable, d["download_gb"]),
                                  **({"qwen4": q4} if q4 else {}), **self.qwen4_program_row(m, (q4 or {}).get("backend")),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": None if q4 is None else self._qwen4_verdict(q4, d["footprint_gb"], ram, self._card_room(usable)), "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        if self.glimmer_visible():
            usable = self.engine_gpus(hw) or ([{"vendor": "apple", "unified_gb": ram, "usable": True, "arch": "apple-gpu"}] if ram else [])
            for f, fd in (getattr(S, "GLIMMER_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.glimmer_size(f, m)
                    if not d:
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    glim = self.glimmer_fit_row(m, ram if ram else None, usable)
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"offered": False, "offered_note": glim["backend_words"]} if (glim and not glim.get("shipped", True)) else {}),
                                  **({"glimmer": glim} if glim else {}),
                                  **({"format": "gguf"} if d.get("format") else {}),
                                  **({"credit": d["credit"]} if d.get("credit") else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": None if glim is None else ("may run slower" if glim["mode"] == "hybrid_cpu_ffn" or not glim["feasible"] else "fits"),
                                  "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        if self.dsv41_visible():
            usable = self.engine_gpus(hw) or ([{"vendor": "apple", "unified_gb": ram, "usable": True, "arch": "apple-gpu"}] if ram else [])
            for f, fd in (getattr(S, "DSV41_FAMILIES", None) or {}).items():
                sizes = []
                for m in self.sizes_of(models, f):
                    d = self.dsv41_size(f, m)
                    if not d:
                        continue
                    tag = (fd.get("tag", "") + m).lower()
                    ds = self.dsv41_fit_row(m, ram if ram else None, usable)
                    on_disk, rem_gb = (False, None) if tag in have else self._local_build_status(S, f, m, d, fd)
                    sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"],
                                  **({"offered": False, "offered_note": ds["backend_words"]} if (ds and not ds.get("shipped", True)) else {}),
                                  **({"dsv41": ds} if ds else {}),
                                  **({"format": "gguf"} if d.get("format") else {}),
                                  **({"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {}),
                                  "experimental": False, "images": True,
                                  "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": False,
                                  "memory_gb": d["footprint_gb"], "fit_gb": d["footprint_gb"],
                                  "on_this_pc": None if ds is None else ("may run slower" if ds["mode"] == "ssd_spill" or not ds["feasible"] else "fits"),
                                  "installed": tag in have, "id": tag, "gpu_options": None})
                if sizes:
                    out.append({"family": f, "title": fd["title"], "about": fd.get("about"), "experimental": False,
                                "images": True, "sizes": sizes})
        return self._feed_rows(out, S)

    def dsv41_engine_exe(self) -> Path | None:
        """The installed strata-dsv41 (STRATA_DSV41_EXE, else the newest package in the engine-dsv41 folders of this install), None when there is none; only looked at, never started."""
        from strata_control import dsv41_engine
        own = (os.environ.get("STRATA_DSV41_EXE") or "").strip()
        if own:
            return Path(own) if Path(own).is_file() else None
        roots = [self.root, self.src]
        try:
            S = self.setup_module()
            roots += [Path(S.ROOT), Path(S.home())]
        except Exception:                                    # noqa: BLE001 - the roots above are enough
            pass
        for r in roots:
            found = dsv41_engine.find(Path(r) / dsv41_engine.DIR)
            if found is not None:
                return found
        return None

    def mac_deepseek_pictures(self) -> bool:
        """DeepSeek reads pictures on a Mac when the installed engine has the Metal picture tower, or when no engine is installed yet (the first start fetches the newest and setup
        looks again); False for an engine without it."""
        from strata_control import dsv41_engine
        return dsv41_engine.mac_vision_state(self.dsv41_engine_exe()) != "no"

    def _mac_deepseek(self, hw: dict, have: set) -> dict | None:
        """DeepSeek-V4.1-Flash for a Mac: the official sets that were run on one (strata_control/dsv41_fit.MAC_SET_PACK), with the Mac fit words.
        None when setup.py has no DeepSeek family (an older Terminal)."""
        big = self.multi_family("deepseek41")
        if not big:
            return None
        from strata_control import dsv41_fit
        mf, ram = self.mac(), float(hw.get("ram_gb") or 0)
        mac_pics = self.mac_deepseek_pictures()
        sizes = []
        for m in big["models"]:
            if m not in dsv41_fit.MAC_SET_PACK:
                continue
            d = self.own_size("deepseek41", m)
            if d is None:
                continue
            tag = (big.get("tag", "") + m).lower()
            sizes.append({"model": m, "about": d["about"], "download_gb": d["download_gb"], "experimental": False,
                          "images": mac_pics, "images_reader": "gpu" if mac_pics else "none",       # the engine's own picture tower, when the installed engine has it (dsv41_engine.MARK_MAC_VISION): docs/DEEPSEEK_MAC.md
                          "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"), "mem_total": True, "multi_file": True,
                          "disk_gb": self.dsv41_disk_gb(d), "engine_min": None,
                          "memory_gb": round(float(d["ram_gb"]), 1), "fit_gb": self.dsv41_files_gb(hw, m, d),
                          "on_this_pc": ("may run slower" if ram and ram < mf.MIN_STREAM_RAM_GB
                                         else self.dsv41_words(hw, m, installed=tag in have)),
                          "installed": tag in have, "id": tag, "gpu_options": None})
        if not sizes:
            return None
        return {"family": "deepseek41", "title": big["title"], "about": big.get("about"), "experimental": False,
                "images": False, "sizes": sizes}

    def recommend(self, hw: dict) -> dict:
        """setup.py's own rules: the size it preselects (IQ3_XXS from 60 GB of RAM, else the first, Q2_0), the
        Coder below the full model's RAM (setup's RAM table), the low-RAM mode when the GPU makes up for the RAM, and
        the context it preselects for the card's VRAM (32K under 14 GB, 64K under 20 GB, else 128K)."""
        models, families, _ctx, _src = self.tables()
        if hw.get("mac"):
            return self._mac_recommend(hw, models, families)
        S = self.setup_module()
        usable = self.engine_gpus(hw)
        ram = hw.get("ram_gb") or 0
        if not usable:
            why = ("no NVIDIA RTX 20-series-or-newer GPU found (nvidia-smi did not list one)"
                   + ("; the AMD graphics in this PC is not a card Strata supports (an RX 7000 or 9000 series card, or a Ryzen AI Max, is needed)" if WIN and any(
                       "amd" in str(a.get("name", "")).lower() or "radeon" in str(a.get("name", "")).lower()
                       for a in hw.get("display_adapters", [])) else ""))
            return {"family": None, "model": None, "why": why}
        best = max(usable, key=lambda g: (round(g["vram_gb"]), -g.get("index", 0)))
        vram = best["vram_gb"]
        backend = "hip" if best.get("vendor") == "amd" else "sycl" if best.get("vendor") == "intel" else "cuda"

        def low_fits(m):
            try:
                return S.low_ram_fits(m, ram, vram) if S else ram - 6 + max(0.0, vram - 5 - 1.0) >= models[m]["arena_gb"]
            except Exception:                           # noqa: BLE001
                return False
        notes = []
        # 0.2.0, the owner's memory tiers (README "The other sizes"; setup.py MEMORY_TIERS holds the same floors): RAM + VRAM
        # together.  An APU's shared memory is the RAM itself, so only its BIOS carve-out counts as VRAM.
        tvram = float(best.get("dedicated_gb", 0.0)) if best.get("uma") else float(vram)
        tier = next(((f, n) for lo, f, n in MEMORY_TIERS if ram + tvram - TIER_SYSTEM_RESERVE_GB >= lo), None)
        if tier and tier[1] in models and tier[0] in families:
            fam, model = tier
            total = f"{ram:.0f} GB of RAM + {tvram:.0f} GB of VRAM = {ram + tvram:.0f} GB, {TIER_SYSTEM_RESERVE_GB:.0f} GB of it kept for Windows and the system"
            if model == "IQ2_XS":
                why = (f"{total}, the 40 GB tier: Swift 1.5's IQ2_XS (thinks for a shorter time)"
                       + ("; Gyro-M (35 GB) is the other choice there, close to IQ3_XXS in quality but 16-21% slower at "
                          "writing answers than Q2_0" if "Gyro-M" in models and best.get("vendor") in ("nvidia", "amd", "intel") else ""))
            elif model == "IQ3_XXS":
                why = f"{total}, the 48 GB tier: IQ3_XXS (better quality, slower)"
            else:
                why = (f"{total}, the 64 GB tier: IQ3_S (matches the full model, the slowest); Swift 1.5's IQ3_S is an "
                       "equal choice")
        elif ram >= 60:
            fam, model, why = "qwen", "IQ3_XXS", f"{ram:.0f} GB of RAM: setup's own pick from 60 GB (better quality)"
        elif ram >= models["Q2_0"]["ram_gb"] - 4:
            fam, model, why = "qwen", "Q2_0", f"{ram:.0f} GB of RAM: the full model's fastest size fits"
        elif ram >= models["IQ1_M"]["ram_gb"] - 4:
            fam, model, why = "coder", "IQ1_M", (f"{ram:.0f} GB of RAM: the full model needs ~48 GB; the Coder "
                                                 "(half the experts, best for code) needs ~32 GB")
        elif low_fits("IQ1_M"):
            fam, model, why = "coder", "IQ1_M", (f"{ram:.0f} GB of RAM is below the Coder's 32 GB, but the GPU's "
                                                 f"{vram:.0f} GB make up for it (setup's low-RAM mode: slower)")
        elif "Gyro-S" in models and ram + vram >= models["Gyro-S"]["ram_gb"] + GYRO_ROOM_GB:
            # Gyro (agentionai): only where the sizes above do not fit.  Their memory figure (Gyro-S 27.6 GB, Gyro-M 35 GB)
            # is VRAM + RAM together and the system needs room beside it, so GYRO_ROOM_GB more is asked for here.
            # Gyro-M when this PC has that much, else Gyro-S.
            model = "Gyro-M" if ram + vram >= models["Gyro-M"]["ram_gb"] + GYRO_ROOM_GB else "Gyro-S"
            fam, why = "gyro", (f"{ram:.0f} GB of RAM is below the Coder's 32 GB, but RAM + VRAM = {ram + vram:.0f} GB "
                                f"holds {model} ({models[model]['ram_gb']} GB of memory in total; the quality is lower "
                                "than the 2-3-bit sizes, and it needs the whole download on a fast SSD)")
        elif self.inkling_visible() and ram >= 8:
            from strata_control import inkling_family, inkling_fit
            rec_ink = inkling_fit.recommend(vram, ram)
            b = rec_ink["build"]
            dl_gb = round(sum((inkling_family.size_of(n) or 0) for n in inkling_family.files_of(b, vision=True, drafter=True)) / 1e9, 1)
            why = (f"{ram:.0f} GB of RAM + {vram:.0f} GB of VRAM: Inkling-2-Mini {b} ({inkling_fit.BUILDS[b]['footprint_gb']:.1f} GB) "
                   f"runs cleanly on 4+ GB GPUs with routed experts in RAM")
            ctx_ink = inkling_fit.default_context(b, vram, ram, False)["context"]      # 128K, or the largest size that fits (a named context is refused when it does not)
            cmd = (("START-HERE.bat --setup" if WIN else "./setup.sh --setup") +
                   f" --yes --family {inkling_family.FAMILY} --model {b} --context {ctx_ink}" +
                   (f" --backend {backend}" if backend in ("hip", "sycl") else ""))
            return {"family": inkling_family.FAMILY, "model": b, "title": f"{inkling_family.TITLE} {b}",
                    "context": ctx_ink, "backend": backend,
                    "gpu": {k: best.get(k) for k in ("index", "name", "vram_gb")},
                    "download_gb": dl_gb, "why": why, "notes": notes, "setup_command": cmd}
        else:
            return {"family": None, "model": None, "why": f"{ram:.0f} GB of RAM: Strata needs 32 GB or more "
                                                          "(the smallest model, the Coder, keeps ~23 GB of experts in "
                                                          "RAM)"}
        ctx = 131072                                       # 128K on every card (owner, 2026-11-01)
        # #3425: the tiers count RAM + VRAM together, but the desktop keeps about 10 GB of the RAM and the card keeps ~6 GB for
        # its dense weights, so a PC at the floor of its tier reads part of the experts from the SSD at every answer.  Said
        # plainly beside the pick (the same arithmetic as the app's "This computer" card); the pick itself stays the owner's tier.
        arena = float(models[model].get("arena_gb") or 0)
        spill = arena - max(0.0, tvram - 6.0) - max(0.0, ram - 10.0)
        if arena and spill >= 4.0:
            notes.append(f"about {spill:.0f} GB of {model} would be read from the SSD while answering (this PC's RAM leaves about 10 GB "
                         "for the system and the card holds the rest): expect a few tokens per second on a SATA or USB drive, more "
                         "on a fast NVMe. A smaller size fits better; it is a recommendation, every size stays a choice")
        if vram < 11:
            notes.append("less than 12 GB of VRAM: it runs, but slowly (most experts stay on the CPU)")
        if hw.get("cpu", {}).get("avx2") is False:      # #623: a warning, not a stop (setup compiles for it)
            notes.append("this CPU has no AVX2: EXPERIMENTAL and slow - setup compiles the engine on this PC for the "
                         "older CPU (10-20 minutes), and the CPU's share of the experts runs a few times slower")
        if backend == "hip":
            notes.append("AMD (experimental): pictures are on; the reader runs on the CPU under 24 GB of VRAM and on the GPU from 24 GB")
        if backend == "sycl":
            from strata_control import intel_app
            if not intel_app.can_download(fam, model, families.get(fam)):          # Ling, Inkling and the gated Qwen packs download; the rest stay on "use your own files"
                notes.append(intel_app.NO_DOWNLOAD)
        cmd = (("START-HERE.bat --setup" if WIN else "./setup.sh --setup") +
               f" --yes --family {fam} --model {model} --context {ctx}" + (f" --backend {backend}" if backend in ("hip", "sycl") else ""))
        return {"family": fam, "model": model, "title": families[fam]["title"] + " " + model, "context": ctx,
                "backend": backend, "gpu": {k: best.get(k) for k in ("index", "name", "vram_gb")},
                "download_gb": models[model]["download_gb"], "why": why, "notes": notes, "setup_command": cmd}

    def model_table(self, hw: dict | None) -> list:
        if (hw or {}).get("mac"):
            return self._mac_model_table(hw)
        models, families, _ctx, _src = self.tables()
        S = self.setup_module()
        self.note_qwen4_backend(hw)
        ram = (hw or {}).get("ram_gb")
        usable = self.engine_gpus(hw)
        vram = max((g["vram_gb"] for g in usable), default=0.0)
        from strata_control import fit_label
        card_room = fit_label.card_room_gb(usable)
        have = {c.stem[len("strata-"):] for c in self.configs()}
        q4_offered = None                                # Qwen4: the builds this PC's engine package can run (the .strata tiers where it holds their program: `strata` on cuda / sycl / metal, `strata-q4-lite` on hip); None = all
        if ram is not None and usable:
            try:
                from strata_control import qwen4_family
                q4_offered = qwen4_family.offered_builds(self.qwen4_backend(usable), ram_gb=ram)
            except Exception:                            # noqa: BLE001 - the catalog never fails on this
                q4_offered = None
        out = []
        for f, fd in sorted(families.items(), key=lambda kv: bool(kv[1].get("feed"))):      # the signed feed's models after the built-in ones (False sorts first, the order is kept)
            sizes = []
            if fd.get("nemochonk") and fd.get("available") is False:   # nothing is offered while no engine runs it
                all_sizes = []
            else:
                all_sizes = self.sizes_of(models, f)
            if q4_offered is not None and f == "qwen4-35b-a3b":          # the engine package's own order (Intel Arc: the UD builds first, the tiers after as options: qwen4_family.offered_builds)
                all_sizes = [m for m in q4_offered if m in all_sizes] + [m for m in all_sizes if m not in q4_offered]
            for m in all_sizes:
                if f == "deepseek41" and self.dsv41_not_here(m):      # the Unsloth 1-bit sets on a DGX Spark: not offered until a Spark run passes
                    continue
                if q4_offered is not None and f == "qwen4-35b-a3b" and m not in q4_offered:
                    continue
                own = self.own_size(f, m)
                d = own or models[m]
                tag = (fd.get("tag", "") + m).lower()
                if own and own.get("hy4"):              # Hy4-Flash: the GGUF builds only on an NVIDIA computer (or while installed), the `.strata` builds only with a source or files here
                    if (own.get("gguf") and not self.hy4_gguf_visible(hw) and tag not in have) or (not own.get("gguf") and not self.hy4_visible()):
                        continue
                # the model's files without the lookup table's file (download size minus the table) against the card's memory plus the RAM: "fits" or "may run slower"
                # (strata_control/fit_label.py, the owner's one rule); DeepSeek's own words keep the one thing that is not about memory: the free disk
                memory_gb = round(float(d["ram_gb"]) if d.get("mem_total") else float(d.get("arena_gb") or d["ram_gb"]) + 1.0, 1)      # the placement estimate (experts + dense)
                multi = bool(own and own.get("multi_file"))
                fit_gb = self.dsv41_files_gb(hw, m, d) if multi else fit_label.files_gb(f, m, d)          # what the label and the Terminal's "Needs" column use
                verdict = None
                if ram is not None:
                    if multi:                               # DeepSeek-V4.1-Flash: strata_control/dsv41_fit.py (every card, the Engram table on the SSD)
                        verdict = self.dsv41_words(hw, m, installed=tag in have)
                    else:
                        verdict = fit_label.label(fit_gb, ram, card_room)
                hy4 = None
                ink = None
                ling = None
                nemo = None
                q4 = None
                glim = None
                if d.get("dsv41"):                            # DeepSeek-V4.1-Flash-1214 (strata_control/dsv41_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    ds_row = self.dsv41_fit_row(m, ram, usable)
                    verdict = None if ds_row is None else ("may run slower" if ds_row["mode"] == "ssd_spill" or not ds_row["feasible"] else "fits")
                elif d.get("glimmer"):                          # Meta Muse-Glimmer 1.5 30B (strata_control/glimmer_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    glim = self.glimmer_fit_row(m, ram, usable)
                    verdict = None if glim is None else ("may run slower" if glim["mode"] == "hybrid_cpu_ffn" or not glim["feasible"] else "fits")
                elif d.get("nemochonk"):                      # Mistral 5 NemoChonk-Nano-95B-A7B: the engine's own placement arithmetic (strata_control/nemochonk_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    nemo = self.nemochonk_fit_row(m, ram, usable, ram_available_gib=hw.get("ram_available_gb"))
                    memory_gb = fit_gb = round(sum(((nemo or {}).get("placement") or {}).values()), 2) if nemo else d.get("footprint_gb", 0.0)
                    verdict = None if nemo is None else ("may run slower" if nemo["mode"] == "cross_tier_ssd" or not nemo["feasible"] else "fits")
                elif d.get("qwen4"):                            # Qwen Qwen4-35B-A3B: the build rule and the engine-pick table (strata_control/qwen4_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    q4 = self.qwen4_fit_row(m, ram, usable)
                    verdict = None if q4 is None else self._qwen4_verdict(q4, d["footprint_gb"], ram, card_room)
                elif d.get("ling32"):                           # inclusionAI Ling-3.2-Air: the engine's memory-tier planner (strata_control/ling32_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    ling = self.ling32_fit_row(m, ram, usable)       # pictures on, the default
                    verdict = None if ling is None else ("may run slower" if ling["mode"] == "cross_tier_ssd" else "fits")
                elif d.get("hy4"):                              # Tencent Hy4-Flash: the author's rank-cut rule (strata_control/hy4_fit.py), not the weights-against-RAM rule; the Engram shard is read from the SSD
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    hy4 = self.hy4_fit_row(m, ram, usable)
                    verdict = None if hy4 is None else ("may run slower" if hy4["mode"] == "cross_tier_ssd" or (hy4.get("gguf") and hy4["fit"]["level"] == "tight") else "fits")
                elif d.get("inkling"):                        # Thinking Machines Inkling-2-Mini (strata_control/inkling_fit.py)
                    memory_gb, fit_gb = d["footprint_gb"], d["footprint_gb"]
                    ink = self.inkling_fit_row(m, ram, usable)
                    verdict = None if ink is None else ("may run slower" if ink["mode"] == "cross_tier_ssd" else "fits")
                intel_blocked = any(g.get("vendor") == "intel" for g in usable) and not d.get("nemochonk") and not d.get("glimmer") and not _intel_route_here(d, m, f)       # (NemoChonk / Glimmer say their own sentence, below)
                nemo_blocked = bool(nemo and not nemo.get("shipped", True))          # THE switch (nemochonk_family.SHIPPED_BACKENDS): no NemoChonk engine for this backend in this release
                glim_blocked = bool(glim and not glim.get("shipped", True))
                sizes.append({"model": m, "about": d["about"], "download_gb": self.qwen4_download_gb(m, ram, usable, d["download_gb"]) if d.get("qwen4") else d["download_gb"],
                              **({"offered": False, "offered_note": nemo["backend_words"]} if nemo_blocked else {}),
                              **({"offered": False, "offered_note": glim["backend_words"]} if glim_blocked else {}),
                              **({"offered": False, "offered_note": "No Intel Arc engine for Windows yet for this model: it runs on Linux; Ling-3.2-Air, Inkling-2-Mini and the Qwen3.8-Flash-Next Coder IQ1_M, IQ2_XS and IQ3_S sizes run on an Arc card on Windows."} if intel_blocked else {}),
                              **({"hy4": hy4} if hy4 else {}),
                              **({"inkling": ink} if ink else {}),
                              **({"ling32": ling} if ling else {}),
                              **({"nemochonk": nemo} if nemo else {}),
                              **({"glimmer": glim} if glim else {}),
                              **({"qwen4": q4} if q4 else {}), **self.qwen4_program_row(m, (q4 or {}).get("backend")),
                              **({"format": d["format"]} if d.get("format") else {}),
                              **({"gpu_vendor": d["gpu_vendor"], "label": d["label"]} if d.get("gpu_vendor") else {}),
                              **({"offered": False} if d.get("offered") is False else {}),
                              **({"credit": d["credit"]} if d.get("credit") else {}),
                              **({"update_available": True} if (d.get("inkling") and tag in have and self.inkling_old_file(tag, m)) or (d.get("qwen4") and tag in have and self.qwen4_old_file(tag)) else {}),
                              **((lambda on_disk, rem_gb: {"files_on_disk": True, "remaining_download_gb": rem_gb} if on_disk else {})(*((False, None) if tag in have else self._local_build_status(S, f, m, d, fd)))),
                              "experimental": bool(d.get("experimental")),
                              "images": d.get("vision", fd.get("vision", True)) is not False,
                              # which picture reader "pictures on" gets on this PC (strata_control/vision_reader.py, the one rule: the CPU reader
                              # under 24 GB of graphics memory, the GPU reader from 24 GB; the person can switch it per model)
                              "images_reader": self.images_reader(vram),
                              "ram_needed_gb": d["ram_gb"], "experts_gb": d.get("arena_gb"),
                              # RAM + VRAM the weights need together, WITHOUT the n-gram table (that stays on the SSD): Gyro states it
                              # (mem_total), for the rest the experts plus ~1 GB for the dense part (Swift IQ2_XS: 35.5 + 1 = 36.5)
                              "mem_total": bool(d.get("mem_total")), "multi_file": bool(own and own.get("multi_file")),
                              **({"local_only": True} if d.get("local_only") else {}),
                              # DeepSeek only: the free disk the set needs, from the set itself (the download: model files, n-gram table, drafter and
                              # metadata, plus the pack folder and room to work, strata_control/dsv41_fit.DISK_HEADROOM_GB): 2.00 and 2.25 differ
                              "disk_gb": self.dsv41_disk_gb(d) if own and own.get("multi_file") else None,
                              # the first engine that reads this size's files (setup.py "engine"); the app says "needs a newer engine"
                              # with the update step when the installed one is older. None: any engine that setup accepts.
                              "engine_min": ".".join(map(str, d["engine"])) if d.get("engine") else None,
                              "memory_gb": memory_gb, "fit_gb": fit_gb,
                              # Qwen3.6: the conversation memory per token and what the card holds before it (strata_control/own_path_fit.py,
                              # #5715): the app's context estimate and its warning use these; absent for every other model
                              **({"context_fit": d["context_fit"]} if d.get("context_fit") else {}),
                              "on_this_pc": verdict, "installed": tag in have, "id": tag,
                              # DeepSeek only: does the engine's `--experts auto` give 5 here? (strata_control/dsv41_fit.py rdna4_faster: one RDNA4 card, or
                              # several holding half of the experts); the app's Speed label says so. None: the app's own rules (16 GiB, integrated) decide.
                              "rdna4_faster": self.dsv41_rdna4_faster(hw, m) if own and own.get("multi_file") else None,
                              # which graphics cards to use for it (strata_control/gpu_fit.py, the one rule app / Terminal / setup share):
                              # only with two or more cards that count; "recommended" names the pre-selected option
                              "gpu_options": (self.dsv41_options(hw, m) if own and own.get("multi_file")
                                              else None if own else self.gpu_options(d, ram, hw))})   # Qwen3.6 runs on one card so far
            if not sizes and fd.get("hy4"):             # Hy4-Flash with no build offered on this computer (no source or files for the `.strata` builds, no NVIDIA card for the GGUF ones): no group
                continue
            row = {"family": f, "title": fd["title"], "about": fd.get("about"),
                   "experimental": bool(fd.get("experimental")),
                   "images": any(x["images"] for x in sizes) if sizes else fd.get("vision", True) is not False,
                   "sizes": sizes}
            if fd.get("available") is False:            # a family this build lists but does not run (NemoChonk): the app shows the reason
                row["available"], row["unavailable_reason"] = False, fd.get("unavailable_reason") or ""
            elif fd.get("available") is True:            # a local engine build is here: said plainly, no reason
                row["available"] = True
            out.append(row)
        return self._feed_rows(out, S)

    def _feed_rows(self, out: list, S) -> list:
        """The signed feed's models in a model table: their family rows carry `feed: true`; a model this engine does not run has `available: false` and the reason
        (`sizes` empty when it is not offered, kept when the owner's rule allows the install: feed_models.UNAVAILABLE_POLICY)."""
        unavailable = (getattr(S, "FEED_UNAVAILABLE", None) or {}) if S else {}
        for row in out:
            if (getattr(S, "FEED_MODELS", None) or {}).get(row["family"]):
                row["feed"] = True
                if row["family"] in unavailable:
                    row["available"], row["unavailable_reason"] = False, unavailable[row["family"]]["reason"]
        for fid, u in unavailable.items():
            if not any(r["family"] == fid for r in out):
                out.append({"family": fid, "title": u["title"], "about": u["reason"], "experimental": False, "images": False, "sizes": [], "feed": True,
                            "available": False, "unavailable_reason": u["reason"]})
        return out

    @staticmethod
    def dsv41_not_on_mac() -> tuple:
        """The DeepSeek sets the Metal engine cannot run yet (IQ1_S experts): strata_control/dsv41_fit.MAC_NOT_YET."""
        from strata_control import dsv41_fit
        return dsv41_fit.MAC_NOT_YET

    @staticmethod
    def dsv41_not_here(model: str) -> str | None:
        """The plain line when this computer (a Mac, a DGX Spark) is not offered `model`, else None: strata_control/dsv41_fit.not_here."""
        from strata_control import dsv41_fit
        return dsv41_fit.not_here(model)

    @staticmethod
    def dsv41_not_on_mac_line() -> str:
        from strata_control import dsv41_fit
        return dsv41_fit.MAC_NOT_YET_LINE

    @staticmethod
    def dsv41_disk_gb(d: dict) -> float:
        """The free disk a DeepSeek set needs: its whole download plus the pack and room to work (the card text says "about")."""
        from strata_control import dsv41_fit
        return round(float(d["download_gb"]) + dsv41_fit.DISK_HEADROOM_GB, 1)

    def dsv41_plan(self, hw, disk_free=None, only=None, model=None) -> dict:
        """strata_control/dsv41_fit.plan for this computer; `only`: the card numbers a launch names (else every card that counts)."""
        from strata_control import dsv41_fit
        cards = list((hw or {}).get("gpus", []))
        if only:
            cards = [c for c in cards if int(c.get("index", -1)) in {int(i) for i in only}]
        return dsv41_fit.plan(cards, (hw or {}).get("ram_gb"), disk_free, vendor=(hw or {}).get("engine_vendor"), model=model, named=bool(only))

    def dsv41_words(self, hw, model=None, installed: bool = False) -> str:
        """The catalog's `on_this_pc` text for DeepSeek-V4.1-Flash, with the disk it needs (download and preparation) beside the memory: a set that
        fits in memory but not on the disk is "tight", never refused (strata_cli/launch/catalog.verdict reads its first words)."""
        words = self._dsv41_memory_words(hw, model)
        free = (hw or {}).get("disk_free_gb")
        if installed or free is None or words.startswith("does not fit"):
            return words
        pl = self.dsv41_plan(hw, free, model=model)
        from strata_control import dsv41_fit
        left = self.dsv41_left_gb(model, pl["download_gb"])                   # only what still has to be downloaded (files already here count as done)
        need = left + dsv41_fit.DISK_HEADROOM_GB                             # + the pack (MBs) and room to work
        if left > 0.05 and free < need:
            return (f"tight: it needs about {need:.0f} GB of free disk space (the rest of the download and its preparation) and this computer has "
                    f"{free:.0f} GB free; free some space or choose another drive when you install it ({words})")
        return words

    def dsv41_left_gb(self, model, default: float) -> float:
        """GB of this DeepSeek set's files still to be downloaded: the files already in Strata's models folder (the right size; the first release's
        names count too) are done, so the disk check asks only for the rest.  Files the person keeps elsewhere (--model-path) are handled by the plan.
        `default`: what to answer when the tables cannot be read (the whole download)."""
        S = self.setup_module()
        try:
            fam = S.MULTI_FILE_FAMILIES["deepseek41"]
            md = fam["models"][model]
            models = self.data_dir() / "models"
            folder, shared = models / (fam["tag"] + model), models / (fam["tag"] + "shared")
            left = 0
            for where, names in ((folder, md["shards"]), (shared, md.get("shared", []))):
                for n in names:
                    for cand in (n, getattr(S, "DSV41_LEGACY_NAMES", {}).get(n)):
                        if cand and (where / cand).is_file() and (where / cand).stat().st_size == S.DSV41_ALL_FILES[cand][0]:
                            break
                    else:
                        left += S.DSV41_ALL_FILES[n][0]
            return left / 1e9
        except Exception:                                    # noqa: BLE001 - a hint for the menu: when unsure, count the whole download
            return default

    def dsv41_files_gb(self, hw, model, d=None) -> float:
        """DeepSeek-V4.1-Flash's size for the fit label: the set's download minus its Engram file (the plan knows both; the catalog's `download_gb` when it cannot say)."""
        try:
            pl = self.dsv41_plan(hw, model=model)
            return round(float(pl["download_gb"]) - float(pl["engram_gb"]), 1)
        except Exception:                                  # noqa: BLE001 - a figure for the list: never break the model list
            return round(float((d or {}).get("download_gb") or 0.0), 1)

    def _dsv41_memory_words(self, hw, model=None) -> str:
        """The memory part of DeepSeek-V4.1-Flash's `on_this_pc`: "fits" or "may run slower" (strata_control/fit_label.py: the set's files without its Engram table
        against every card's memory plus the RAM; a Mac or a chip that shares the RAM: the plan's own count of what is read from the SSD).  No card gets the same two
        words.  The plan's lines say the rest."""
        from strata_control import fit_label
        pl = self.dsv41_plan(hw, model=model)
        v = pl["verdict"]
        if v == "unknown" or pl.get("ram_gb") is None:
            return "not checked (this computer's memory could not be read)"
        if pl.get("mac"):                       # an Apple Silicon Mac: one pool of unified memory, the rest of the experts streams from the SSD
            return fit_label.FITS if pl["mac_verdict"] == "fits" else fit_label.SLOWER
        if pl.get("uma"):                       # Ryzen AI Max (Strix Halo, Windows): the graphics memory is the RAM, counted once
            return fit_label.FITS if float(pl.get("streamed_gb") or 0.0) <= 0.0 else fit_label.SLOWER
        size = float(pl["download_gb"]) - float(pl["engram_gb"])
        return fit_label.label(size, pl["ram_gb"], sum(float(c.get("vram_gb") or 0.0) for c in pl["cards"]))

    @staticmethod
    def dsv41_rdna4_faster(hw, model) -> bool | None:
        from strata_control import dsv41_fit
        try:
            return dsv41_fit.rdna4_faster(list((hw or {}).get("gpus", [])), model, (hw or {}).get("engine_vendor"))
        except Exception:                                  # noqa: BLE001 - a convenience for the label: never break the model list
            return None

    def dsv41_options(self, hw, model=None) -> dict | None:
        """gpu_fit-shaped card choices for DeepSeek-V4.1-Flash: every card (recommended: the model is bigger than any one card), or the
        largest alone; each with the placement words."""
        from strata_control import dsv41_fit
        try:
            return dsv41_fit.options(list((hw or {}).get("gpus", [])), (hw or {}).get("ram_gb"), (hw or {}).get("engine_vendor"), model=model)
        except Exception:                                  # noqa: BLE001 - the choice is a convenience: never break the model list
            return None

    @staticmethod
    def images_reader(vram) -> str:
        try:
            from strata_control import vision_reader
            return vision_reader.default_mode(vram) if vram else "cpu"
        except Exception:                                  # noqa: BLE001
            return "cpu"

    @staticmethod
    def gpu_options(d: dict, ram, hw) -> dict | None:
        try:
            from strata_control import gpu_fit
            mem = float(d["ram_gb"]) if d.get("mem_total") else float(d.get("arena_gb") or d["ram_gb"]) + 1.0
            res = gpu_fit.options(round(mem, 1), ram, (hw or {}).get("gpus", []), (hw or {}).get("engine_vendor"))
            if len(res["options"]) >= 2:
                return res
            # one card the engine can drive: no choice to offer, but a bigger card of the other make is still worth one plain line
            return {"options": [], "recommended": None, "other_vendor_note": res.get("other_vendor_note")} if res.get("other_vendor_note") else None
        except Exception:                                  # noqa: BLE001 - the choice is a convenience: never break the model list
            return None

    # ---- the running server
    @staticmethod
    def configured_default_port() -> int | None:
        """Preferred default model server port from STRATA_MODEL_PORT (1..65535), or None when unset/invalid (#6475)."""
        raw = (os.environ.get("STRATA_MODEL_PORT") or "").strip()
        if raw.isdigit():
            p = int(raw)
            if 1 <= p <= 65535:
                return p
        return None

    @staticmethod
    def default_port() -> int:
        """Default model server port: STRATA_MODEL_PORT when set, else DEFAULT_PORT (8080).

        describe_config names this for every config that records no port of its own; missing it made
        strata_status - the app's only hardware read - crash with AttributeError, so the app showed
        "no compatible graphics card" and every GPU fit degraded to a CPU-only plan (found live on the
        owner's RTX 5060 Ti + RTX 3080, where NVFP4 said "0 GB of graphics memory, 39 GB of RAM")."""
        return Strata.configured_default_port() or DEFAULT_PORT

    def ports(self, port: int | None) -> list[int]:
        if port:
            return [port]
        ps = [self.state("server").get("port")] + [self.describe_config(c)["port"] for c in self.configs()]
        return list(dict.fromkeys(int(p) for p in [*ps, DEFAULT_PORT] if isinstance(p, int)))

    def api_key_for(self, port: int) -> str | None:
        """The key a config of this folder set for that port (used for our own requests; never shown)."""
        def real(cfg):                                   # "api_key": "none" = served without a key on purpose
            k = cfg.get("api_key")
            return k if k and str(k).strip().lower() != "none" else None
        for c in self.configs():
            cfg = self.read_config(c)
            if real(cfg) and int(cfg.get("port", DEFAULT_PORT)) == port:
                return cfg["api_key"]
        for c in self.configs():
            if real(self.read_config(c)):
                return self.read_config(c)["api_key"]
        return None

    def probe_many(self, ports: list[int], deep=True) -> list:
        """probe() of each port, in the order given, all at once: every port nobody listens on costs its own wait, and a person with several
        prepared models has several ports (A9)."""
        if len(ports) < 2:
            return [self.probe(p, deep) for p in ports]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(8, len(ports))) as pool:
            return list(pool.map(lambda p: self.probe(p, deep), ports))

    def probe(self, port: int, deep=True) -> dict | None:
        """What answers on 127.0.0.1:port: a Strata server's facts, {"other": True} for something else, None for
        nothing."""
        base = f"http://127.0.0.1:{port}"
        if not port_accepts(port):
            return None
        st, health = http_json(base + "/health", timeout=self.health_timeout)
        if st == 0:
            return None
        if st != 200 or not isinstance(health, dict) or health.get("service") != "strata":
            return {"port": port, "other": True, "note": "something else answers on this port (not a Strata server)"}
        info = {"port": port, "url": base, "model": health.get("model"), "context": health.get("max_context"),
                "images": health.get("images"), "loaded": health.get("loaded"),
                "api_key_required": bool(health.get("api_key"))}
        if not deep:
            return info
        key = self.api_key_for(port)
        st, v1 = http_json(base + "/v1/status", api_key=key, timeout=self.health_timeout)
        if st == 200 and isinstance(v1, dict):
            info["engine_version"] = v1.get("engine")
            info["uptime_s"] = v1.get("uptime_s")
            info["requests_served"] = (v1.get("activity") or {}).get("requests")
            m = v1.get("machine") or {}
            if m.get("gpu"):
                info["gpu"] = m["gpu"]
            if m.get("ram"):
                info["ram"] = m["ram"]
            if v1.get("last_timings"):
                lt = v1["last_timings"]
                info["last_request"] = {k: lt.get(k) for k in ("prompt_n", "prompt_per_second", "predicted_n",
                                                               "predicted_per_second") if k in lt}
        elif st == 401:
            info["note"] = "the server wants an API key this folder's configs do not have"
        st, s = http_json(base + "/status", api_key=key, timeout=self.health_timeout)
        if st == 200 and isinstance(s, dict):
            info["busy"] = bool(s.get("busy"))
            info["activity"] = {k: s.get(k) for k in ("phase", "generated", "tokens_per_s", "queued", "elapsed_s")
                                if s.get(k) is not None}
        if "gpu" not in info:                           # older servers: the Monitor's numbers
            st, met = http_json(base + "/metrics", api_key=key, timeout=self.health_timeout)
            if st == 200 and isinstance(met, dict):
                hwn = met.get("hardware") or {}
                if hwn.get("gpu_mem_total"):
                    info["gpu"] = {"used_mib": round(hwn.get("gpu_mem_used", 0) / 2**20),
                                   "total_mib": round(hwn["gpu_mem_total"] / 2**20)}
                if hwn.get("ram_total"):
                    info["ram"] = {"used_gib": round(hwn.get("ram_used", 0) / 2**30, 1),
                                   "total_gib": round(hwn["ram_total"] / 2**30, 1)}
                info["engine_version"] = (met.get("engine") or {}).get("version")
        return info

    def tracked_server(self) -> dict | None:
        """The server this MCP server started, while it still runs (else its record is cleared)."""
        s = self.state("server")
        if not s:
            return None
        if proc_alive(s.get("pid"), s.get("ident")):
            return s
        return {**s, "ended": True}

    # ---- install job
    def install_job(self) -> dict | None:
        self.reap()  # Reap completed owned children before the non-/proc liveness probe.
        j = self.state("install")
        if not j:
            return None
        res = self.state("install-result")
        # A finished install has an authoritative result even if the OS has since reused its PID.
        completed = res.get("job") == j.get("job") and "exit_code" in res
        running = not completed and proc_alive(j.get("pid"), j.get("ident"))
        log_path = Path(j.get("log", ""))
        tail = read_tail(log_path, 1500) if log_path.name else []   # a step's heading must stay inside it: the pack tools print hundreds of lines
        prog = install_progress(tail)
        prog = combined_progress(prog, j)
        out = {"running": running, "started": j.get("started"), "model": j.get("model"), "family": j.get("family"),
               "log": str(log_path), **prog, **({"run_id": j["run_id"]} if j.get("run_id") else {})}
        if not running:
            if completed:
                out["exit_code"] = res["exit_code"]
                out["finished"] = res.get("ended")
                out["result"] = "installed" if res["exit_code"] == 0 else "failed"
            elif self.state("install-stopped").get("job") == j.get("job"):
                out["result"] = "stopped"                       # Stop was pressed: what came in is kept and the next start continues
            else:
                out["result"] = "ended unexpectedly (no exit code recorded)"
        else:
            out["result"] = "running"
        out["last_lines"] = tail[-12:]
        return out


SHARD_NAME = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
TRUNK_VIEW_NAME = re.compile(r"^trunk40(?:-((?:UD|GSQ-RCO)-[A-Za-z0-9_]+))?\.gguf$")      # qwen4_family.gguf_trunk_view: trunk40.gguf (the default build) or trunk40-<build>.gguf
DEFAULT_MMPROJ_BYTES = 907_543_008          # the Flash-Next picture reader (mmproj BF16), when a family does not pin its size


def shard_gaps(ggufs) -> list:
    """The parts of a multi-part GGUF (name-00001-of-00004.gguf) that are not there whole: a missing part, or one still being
    downloaded (<part>.part).  A config that names only the first part used to look finished with one part of four on disk."""
    gaps = []
    for g in ggufs:
        m = SHARD_NAME.match(str(g))
        if not m:
            continue
        for i in range(1, int(m.group(3)) + 1):
            sib = Path(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf")
            if not sib.is_file() or sib.with_name(sib.name + ".part").exists():
                gaps.append(str(sib))
    return gaps


def expected_files(S, family: str, model: str, models_dir: Path, vision: bool, names=None, ple=None, backend=None) -> list:
    """The files setup fetches for one install, with the sizes it can know before the download starts:
    [{path, bytes|None, role}] where role is "model" (the shards or the pack's files) or "vision" (the picture reader).
    `backend`: the engine backend of this PC's card (Qwen4Strata.qwen4_backend); a Qwen4 .strata tier lists its Vision shard only where that backend's engine reads pictures for it
    (qwen4_family.vision_ready: an AMD tier on strata-q4-lite only with an engine that has it).  None = this machine's default (Metal on a Mac, else as on NVIDIA).
    Empty when the setup module cannot say (the caller then falls back to the folder scan)."""
    out = []
    try:
        big = (getattr(S, "MULTI_FILE_FAMILIES", None) or {}).get(family)
        if big:                                         # DeepSeek-V4.1-Flash: its nine shards in the model's folder
            folder = Path(models_dir) / (big["tag"] + model)
            shared = Path(models_dir) / (big["tag"] + "shared")        # the Engram, the drafter and the metadata shard of the official sets
            return ([{"path": str(folder / n), "bytes": big["sha256"][n][0], "role": "model"} for n in big["models"][model]["shards"]]
                    + [{"path": str(shared / n), "bytes": big["sha256"][n][0], "role": "model"} for n in big["models"][model].get("shared", [])])
        if family in (getattr(S, "HY4_FAMILIES", None) or {}):          # Hy4-Flash: the build and the Engram shard every build shares, in one folder
            from strata_control import hy4_family, hy4_gguf
            folder = Path(models_dir) / hy4_family.FAMILY
            if hy4_gguf.is_build(model):                                # AngelSlim's GGUF build: two shards and the picture reader
                for name in hy4_gguf.files_of(model, bool(vision)):
                    out.append({"path": str(folder / name), "bytes": hy4_gguf.size_of(name), "role": "vision" if name == hy4_gguf.VISION_FILE else "model"})
                return out
            for name in hy4_family.files_of(model, bool(vision)):
                out.append({"path": str(folder / name), "bytes": hy4_family.size_of(name), "role": "model"})
            return out
        if family in (getattr(S, "NEMOCHONK_FAMILIES", None) or {}):    # NemoChonk-Nano-95B-A7B: the pack, the Vision shard when wanted and the DMTP5 shard (never required: a start without it runs plain)
            from strata_control import nemochonk_family
            folder = Path(models_dir) / nemochonk_family.FAMILY
            for name in nemochonk_family.files_of(model, vision=bool(vision), dmtp5=False):
                out.append({"path": str(folder / name), "bytes": nemochonk_family.size_of(name), "role": "vision" if name == nemochonk_family.VISION_FILE else "model"})
            return out
        if family in (getattr(S, "GLIMMER_FAMILIES", None) or {}):      # Meta Muse-Glimmer 1.5 30B: target GGUF + optional mmproj (DFlash-2 is optional)
            from strata_control import glimmer_family
            folder = Path(models_dir) / glimmer_family.FAMILY
            for name in glimmer_family.files_of(model, vision=bool(vision), dflash=False):
                out.append({"path": str(folder / name), "bytes": glimmer_family.size_of(name), "role": "vision" if name == glimmer_family.MMPROJ_FILE else "model"})
            return out
        if family in (getattr(S, "DSV41_FAMILIES", None) or {}):        # DeepSeek-V4.1-Flash-1214: all 5 model shards + Engram IQ4_NL + DSpark-3 + optional mmproj
            from strata_control import dsv41_family
            folder = Path(models_dir) / dsv41_family.FAMILY
            for name in dsv41_family.files_of(model, vision=bool(vision), dspark=True, engram="iq4_nl"):
                out.append({"path": str(folder / name), "bytes": dsv41_family.size_of(name), "role": "vision" if name == dsv41_family.MMPROJ_FILE else "model"})
            return out
        if family in (getattr(S, "LING32_FAMILIES", None) or {}):       # Ling-3.2-Air: the one file in one folder (the Vision shard only when wanted)
            from strata_control import ling32_family
            folder = Path(models_dir) / ling32_family.FAMILY
            for name in ling32_family.files_of(vision=bool(vision), mtp=False):      # the MTP sidecar is not a file every install must have (tier B / C and `--mtp off` leave it out): not checked here
                out.append({"path": str(folder / name), "bytes": ling32_family.size_of(name), "role": "vision" if name == ling32_family.VISION_FILE else "model"})
            return out
        if family in (getattr(S, "QWEN4_FAMILIES", None) or {}):       # Qwen4-35B-A3B: the build, a PLE table (Q4 by default: the Q8_0 one is the RAM-rich choice, found beside the build when it is there) and the Loop file in one folder
            from strata_control import qwen4_family
            folder = Path(models_dir) / qwen4_family.FAMILY
            if qwen4_family.is_gguf_build(model):                                   # the fourth build: the two shards and the picture reader (a size that is not pinned yet is None)
                for role in ("shard1", qwen4_family.gguf_ple_role(model, ple), "mmproj"):      # the picture file always comes with the model (owner, 0.2.28): the box decides use, not the download; the PLE table is the chosen one
                    fname, size, _sha = qwen4_family.gguf_files(model)[role]
                    out.append({"path": str(folder / fname.rsplit("/", 1)[-1]), "bytes": size, "role": "vision" if role == "mmproj" else "model"})
                return out
            if names:                                                               # the plan's own list: the PLE table this PC's RAM picks, the sidecar, the picture reader (the same names the download figure sums)
                for name in names:
                    out.append({"path": str(folder / name), "bytes": qwen4_family.size_in(folder, name), "role": "vision" if name == qwen4_family.VISION_FILE else "model"})
                return out
            ple = "Q8" if (folder / qwen4_family.PLE_FILES["Q8"]).is_file() and not (folder / qwen4_family.PLE_FILES["Q4"]).is_file() else qwen4_family.DEFAULT_PLE
            be = backend or ("metal" if sys.platform == "darwin" else None)
            for name in qwen4_family.files_of(model, vision=bool(vision) and qwen4_family.vision_ready(model, be), mtp=False, ple=ple):      # the MTP sidecar is optional (`--mtp off` leaves it out): not checked here
                role = "vision" if name == qwen4_family.VISION_FILE else ("ple" if name == qwen4_family.PLE_FILES[ple] else "model")
                out.append({"path": str(folder / name), "bytes": qwen4_family.size_in(folder, name), "role": role})
            return out
        if family in (getattr(S, "INKLING_FAMILIES", None) or {}):      # Inkling-2-Mini: the build + optional Vision shard + the DFlash 2 file (the one drafter) in one folder
            from strata_control import inkling_family
            folder = Path(models_dir) / inkling_family.FAMILY
            for name in inkling_family.files_of(model, bool(vision), drafter=True):
                role = "vision" if name == inkling_family.VISION_FILE else ("drafter" if name == inkling_family.DFLASH2_FILE else "model")
                out.append({"path": str(folder / name), "bytes": inkling_family.size_of(name), "role": role})
            return out
        own = (getattr(S, "OWN_PATH_FAMILIES", None) or {}).get(family)
        if own:                                         # Qwen3.6: the GGUF and the picture reader in the model's folder
            folder = Path(models_dir) / (own["tag"] + model)
            name = own["file"].format(q=model)
            out.append({"path": str(folder / name), "bytes": own["sha256"][name][0], "role": "model"})
            if vision:
                out.append({"path": str(folder / own["mmproj"]), "bytes": own["sha256"][own["mmproj"]][0], "role": "vision"})
            return out
        fam, d = S.FAMILIES[family], S.MODELS[model]
        if d.get("repo"):                               # NVFP4: a ready-made pack, many files with pinned sizes
            for f in S.ready_needed(model, Path(models_dir)):
                out.append({"path": str(S.ready_where(Path(models_dir), f)), "bytes": f[4], "role": "model"})
        else:
            folder = Path(models_dir) / (fam.get("tag", "") + model)
            for i in range(1, S.model_shards(fam, model) + 1):
                out.append({"path": str(folder / S.model_file(fam, model, i)), "bytes": None, "role": "model"})
        if vision:                                      # beside the model folders, not inside them (setup step 5)
            size = (fam.get("mmproj_sha256") or (None,))[0] or DEFAULT_MMPROJ_BYTES
            out.append({"path": str(Path(models_dir) / fam.get("mmproj", S.MMPROJ)), "bytes": size, "role": "vision"})
    except Exception:                                   # noqa: BLE001 - progress is a convenience: never break the install
        return []
    return out


def files_here(S, family: str, model: str, models_dir: Path, vision: bool, backend=None) -> dict | None:
    """What of an install's files is already on this computer, from the pinned sizes setup checks them against (setup.fam_pin; the picture reader's pin):
    {"complete": every file is there whole (no .part, the pinned size), "left_gb": what is still to download, "total_gb"}.  "complete" is the cheap size check;
    setup still hashes the files before it counts them (the check the app calls "checking files").  None when the files or their sizes cannot be named."""
    files = expected_files(S, family, model, models_dir, vision, backend=backend)
    if not files:
        return None
    fam = getattr(S, "FAMILIES", {}).get(family) or {}
    total = have = 0
    for f in files:
        path = Path(f["path"])
        size = f.get("bytes")
        if size is None:
            try:
                size = S.fam_pin(fam, path)[0]
            except Exception:                           # noqa: BLE001 - an unpinned file: its size is not known, so "complete" cannot be said
                return None
        total += size
        try:
            if path.is_file() and path.stat().st_size == size and not path.with_name(path.name + ".part").exists():
                have += size
        except OSError:
            pass
    return {"complete": have == total, "left_gb": round(max(0, total - have) / 1e9, 1), "total_gb": round(total / 1e9, 1)}


def _ledger_bytes(part: Path) -> int | None:
    """The bytes a resumable download's piece ledger (<name>.part.chunks: {"total", "chunk", "done": [[from, to), ...]}) says are in, or None
    when there is no readable ledger.  The file length runs ahead of this: the pieces are written out of order."""
    try:
        data = json.loads(part.with_name(part.name + ".chunks").read_text(encoding="utf-8"))
        chunk, total = int(data["chunk"]), int(data["total"])
        return sum(max(0, min(int(b) * chunk, total) - int(a) * chunk) for a, b in data["done"])
    except (OSError, ValueError, TypeError, KeyError):
        return None


def split_file_bytes(p: Path) -> int:
    """What a file that is fetched as parts (`<name>.part-NN`, each joined into `<name>.joining` and removed: setup.ling32_fetch_parts) has on
    disk so far: the joined bytes plus the part in flight (by its piece ledger when there is one).  0 when nothing of it is there.  The final
    `<name>` only exists after the last part, so a model over 42 GiB showed "0.0 of 87.7 GB" for the whole download (#7804)."""
    have = 0
    try:
        joining = p.with_name(p.name + ".joining")
        if joining.is_file():
            have += joining.stat().st_size
        for q in p.parent.glob(glob.escape(p.name) + ".part-*"):
            tail = q.name[len(p.name) + len(".part-"):]
            num, _, rest = tail.partition(".")
            if not num.isdigit() or rest not in ("", "part"):   # .done, .chunks, .src marks are not data
                continue
            size = q.stat().st_size
            if rest == "part":
                got = _ledger_bytes(q)
                size = size if got is None else min(size, got)
            have += size
    except OSError:
        pass
    return have


def files_progress(prog: dict, job: dict, files: list) -> dict:
    """One honest download figure for a model in parts: every part counted (finished, partial, waiting), the picture reader as a part
    of its own, and a part list the screen can name ("part 2 of 4").  The finished state needs EVERY part: a first shard that is whole
    does not make the model downloaded."""
    log = prog.get("download") or {}
    cur_gb = float(log.get("total_gb") or 0)
    rows = []
    for f in files:
        p = Path(f["path"])
        part = p.with_name(p.name + ".part")
        pieces = False                                   # fetched as parts (.part-NN / .joining): the log's figure is for one part only
        try:
            if part.is_file():
                state, have = "downloading", part.stat().st_size
            elif p.is_file():
                state, have = "done", p.stat().st_size
            else:
                state, have = "waiting", 0
                got = split_file_bytes(p)
                if got:
                    state, have, pieces = "downloading", got, True
        except OSError:
            state, have = "waiting", 0
        total = f.get("bytes") or (have if state == "done" else 0)
        named = p.name in str(log.get("file", "")) or (f.get("role") == "vision" and str(log.get("file", "")).startswith("vision encoder"))
        if state == "downloading" and cur_gb and named and not pieces:   # the log line names this file (setup calls the picture reader "vision encoder")
            # The .part file is as long as the furthest byte written, which the parallel pieces push to the full size well before the
            # download is done: the pieces setup counts are the truth.
            have = min(have, int(float(log.get("done_gb") or 0) * 1e9)) if have else have
            if not total:
                total = int(cur_gb * 1e9)
        rows.append({"role": f.get("role", "model"), "state": state, "have": have, "total": max(total, have)})
    plan_total = float(job.get("total_gb") or 0) * 1e9
    parts = []
    for role, name in (("model", "Model files"), ("vision", "Picture reader")):
        mine = [r for r in rows if r["role"] == role]
        if not mine:
            continue
        have = sum(r["have"] for r in mine)
        known = sum(r["total"] for r in mine)
        total = known if all(r["total"] for r in mine) else max(plan_total if role == "model" else 0, known, have)
        k = sum(1 for r in mine if r["state"] == "done")
        state = "done" if k == len(mine) else "downloading" if any(r["state"] == "downloading" for r in mine) or k else "waiting"
        parts.append({"kind": role, "name": name, "state": state, "done_gb": round(min(have, total) / 1e9, 3),
                      "total_gb": round(total / 1e9, 3), "files_done": k, "files_total": len(mine)})
    total_gb = sum(x["total_gb"] for x in parts)
    done_gb = min(sum(x["done_gb"] for x in parts), total_gb)
    active = next((x for x in parts if x["state"] != "done"), parts[-1] if parts else None)
    if active and active["state"] == "waiting" and any(x["state"] == "done" for x in parts):
        active = dict(active, state="downloading")
    prog["download"] = {"file": "picture reader" if active and active["kind"] == "vision" else "model files",
                        "done_gb": round(done_gb, 3), "total_gb": round(total_gb, 3),
                        "remaining_gb": round(max(0.0, total_gb - done_gb), 3),
                        # 100 only when every file is whole (DL99: the bar stopped at 99% with everything in)
                        "percent": (100 if all(x["state"] == "done" for x in parts) else min(99, int(100 * done_gb / total_gb))) if total_gb else 0}
    prog["parts"] = parts
    return prog


def draft_progress(prog: dict, job: dict, dl: dict) -> dict:
    """Setup step 6 downloads the ~5 GB of MTP tensors (tools/mtp_fetch.py prints `MTP draft layer: 1.2 / 5.0 GB (24%)`).  The figure
    the app shows is the whole job's: the model files (done by now) plus this part, so the bar does not fall back to 0 (#3257)."""
    done_gb, total_gb = float(dl.get("done_gb") or 0), float(dl.get("total_gb") or 0)
    parts = []
    if job.get("files"):
        base = files_progress({}, job, job["files"])
        parts = [dict(p, state="done", done_gb=p["total_gb"]) for p in base.get("parts", []) if p.get("state") == "done"]
    parts.append({"kind": "draft", "name": "Draft layer", "state": "done" if int(dl.get("percent") or 0) >= 100 else "downloading",
                  "done_gb": round(done_gb, 3), "total_gb": round(total_gb, 3)})
    total = sum(p["total_gb"] for p in parts)
    done = min(sum(p["done_gb"] for p in parts), total)
    prog["parts"] = parts
    prog["download"] = {"file": "Draft layer", "done_gb": round(done, 3), "total_gb": round(total, 3),
                        "remaining_gb": round(max(0.0, total - done), 3),
                        "percent": min(99, int(100 * done / total)) if total else 0}
    return prog


def combined_progress(prog: dict, job: dict) -> dict:
    """One total for the whole model: the bytes of all its files (finished, partial and the one in flight, read from the
    model's folder) over the download size, instead of each file's own 0-100% (a two-file model went 70 GB -> 0 -> up
    again). Only while the download step runs; later steps are not a download."""
    folder, total = job.get("folder"), job.get("total_gb")
    step = str(prog.get("step") or "")
    dl = prog.get("download") or {}
    if step.startswith("6/") and str(dl.get("file", "")).startswith("MTP draft layer"):
        return draft_progress(prog, job, dl)
    if step.startswith("5/") and str(dl.get("file", "")).startswith("checking "):
        # setup is hashing files that are all on disk: the figure is the check's own (not a download at "99%")
        if job.get("files"):
            prog = files_progress(prog, job, job["files"])
        prog["download"] = {"file": "checking files", "done_gb": dl["done_gb"], "total_gb": dl["total_gb"],
                            "remaining_gb": round(max(0.0, dl["total_gb"] - dl["done_gb"]), 3), "percent": int(dl["percent"])}
        return prog
    if job.get("files") and step.startswith("5/"):      # the install knows its files: count each of them
        return files_progress(prog, job, job["files"])
    if job.get("files") and step.startswith(("6/", "7/")):
        # after the download: no download figure (setup prepares the files), but the parts stay, all whole, so the app's one bar is complete
        # (DL99: they were dropped and the app counted the engine's part alone, "99% · 0.7 / 0.7 GB")
        prog = files_progress(prog, job, job["files"])
        prog.pop("download", None)
        return prog
    if not folder or not total or not step.startswith("5/"):
        prog.pop("download", None)
        return prog
    done = 0
    try:
        for entry in os.scandir(folder):
            if entry.is_file() and (entry.name.endswith(".gguf") or entry.name.endswith(".part")):
                done += entry.stat().st_size
    except OSError:
        pass
    if not done:                                        # nothing on disk yet: the log's own line is all there is
        return prog
    done_gb = min(done / 1e9, float(total))
    prog["download"] = {"file": "model files", "done_gb": round(done_gb, 3), "total_gb": float(total),
                        "remaining_gb": round(max(0.0, float(total) - done_gb), 3),
                        "percent": min(99, int(100 * done_gb / float(total))) if total else 0}
    # The parts of the whole job, for a progress bar that sums them (the job that fetches the engine adds its own part):
    # {kind, name, done_gb, total_gb, state}
    prog["parts"] = [{"kind": "model", "name": "Model files", "done_gb": prog["download"]["done_gb"],
                      "total_gb": float(total), "state": "downloading"}]
    return prog


def install_progress(lines: list[str]) -> dict:
    """setup's progress from its output: the step, a download's percentage, a failure."""
    step, title, dl, err, packing = None, None, None, None, None
    for i, line in enumerate(lines):
        m = re.search(r"=== Step (\d+): (.+?) ===", line)
        if m:
            step, title, err, dl = int(m.group(1)), m.group(2), None, None      # a download figure belongs to its own step
            packing = None
        m = re.match(r"\[pack-progress\] (\d+)/(\d+) layers (\d+)/(\d+) bytes$", line.strip())
        if m:
            done, total, written, size = map(int, m.groups())
            if 0 <= done <= total and total > 0 and 0 <= written <= size and size > 0:
                packing = {"layers_done": done, "layers_total": total, "bytes_done": written, "bytes_total": size,
                           "percent": min(100, int(100 * written / size))}
        m = re.match(r"\s*(\S.*?): +([\d.]+) / ([\d.]+) GB \((\d+)%\)", line)
        if m:
            dl = {"file": m.group(1), "done_gb": float(m.group(2)), "total_gb": float(m.group(3)),
                  "percent": int(m.group(4))}
        if line.strip().startswith("[X]"):
            err = line.strip()[3:].strip()
            if i + 1 < len(lines) and lines[i + 1].startswith("       "):
                err += " - " + lines[i + 1].strip()
    out = {"step": f"{step}/7: {title}" if step else None}
    if dl:
        out["download"] = dl
    if err:
        out["error"] = err
    words = progress_words_for(step, lines, dl)
    if words:
        out["label"], out["phase"] = words
    if packing and out.get("phase") == "pack":
        out["packing"] = packing
    return out


def physical_cores() -> int | None:
    """The CPU's physical cores (os.cpu_count() counts logical threads: 16 on an 8-core SMT chip, and the app's Work profile took
    80% of that for --pool-workers, more than the cores, #3417).  Falls back to the thread count when the machine cannot say."""
    try:
        from strata_control import tune_machine
        n = tune_machine.cpu().get("physical")
        if isinstance(n, int) and n > 0:
            return n
    except Exception:                                   # noqa: BLE001 - a hardware report must never fail on this
        pass
    return os.cpu_count()


def progress_words_for(step, lines, download):
    """(the plain sentence, its phase) for what setup is doing now (strata_control/progress_words.py, the words the Terminal uses too);
    None when this Strata folder does not carry the module."""
    try:
        from strata_control import progress_words
    except ImportError:
        return None
    w = progress_words.describe(step, lines, download)
    return w.label, w.phase


def own_ram_gb() -> float:
    if WIN:
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        *((n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev"))]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.tp / 2**30
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) * 1024 / 2**30
    except OSError:
        pass
    return 0.0


def own_nvidia_gpus() -> list:
    s = run_quiet(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version",
                   "--format=csv,noheader,nounits"])
    found = []
    for line in s.strip().splitlines():
        try:
            idx, name, mem, cc, drv = [x.strip() for x in line.split(",")]
            try:
                mem_gb = float(mem) / 1024.0
            except ValueError:
                if platform.machine().lower() not in ("aarch64", "arm64"):
                    raise            # as before on x86: a card whose memory nvidia-smi does not report is not listed
                # a DGX Spark (GB10): one memory for the CPU and the GPU, memory.total is [N/A]; counted as setup.py's gpus() counts it
                # (the RAM less the OS's 6 GB, none of it room beside the RAM)
                shared = max(0.0, own_ram_gb() - 6)
                found.append({"index": int(idx), "name": name, "vram_gb": shared, "arch": cc.replace(".", ""), "driver": drv,
                              "uma": True, "dedicated_gb": 0.0, "shared_gb": shared})
                continue
            found.append({"index": int(idx), "name": name, "vram_gb": mem_gb,
                          "arch": cc.replace(".", ""), "driver": drv})
        except ValueError:
            continue
    return found


def nvidia_display_active() -> dict:
    """{GPU index: True when a display is attached to the card} from nvidia-smi (display_active Enabled); {} when it says nothing."""
    found = {}
    for line in run_quiet(["nvidia-smi", "--query-gpu=index,display_active", "--format=csv,noheader"]).strip().splitlines():
        idx, _, state = line.partition(",")
        if idx.strip().isdigit() and state.strip().lower() in ("enabled", "disabled"):
            found[int(idx)] = state.strip().lower() == "enabled"
    return found


_HW_VIDEO = threading.local()


def _hardware_video_rows():
    """The display adapters of the hardware read in progress on this thread (setup.win_video_rows, read once: #7183), or None outside one."""
    return getattr(_HW_VIDEO, "rows", None)


def windows_desktop_adapters() -> list:
    """The PNPDeviceIDs of the Windows display adapters that have a desktop resolution (a monitor is attached to them)."""
    rows = _hardware_video_rows()
    if rows is not None:
        return [r["pnp"] for r in rows if r.get("pnp") and int(r.get("res") or 0) > 0]
    out = []
    for line in run_quiet(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                           "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.CurrentHorizontalResolution }"]
                          ).splitlines():
        pnp, _, res = line.strip().rpartition("|")
        if pnp and res.strip().isdigit() and int(res) > 0:
            out.append(pnp)
    return out


def mark_display(gpus: list, nvidia_active: dict, desktop_pnp: list) -> None:
    """Sets g["drives_display"] (True / False) on the cards that can be told, from nvidia-smi (NVIDIA) and the Windows adapters that have a desktop
    resolution (AMD and Intel, matched by PCI device id; two cards of one model are not told apart: left unknown).  A card left without the key is
    unknown, and the app treats an unknown card as one that drives a display."""
    desk = [str(p).upper() for p in desktop_pnp]
    for g in gpus:
        if g.get("vendor") == "nvidia" and g.get("index") in nvidia_active:
            g["drives_display"] = nvidia_active[g["index"]]
        elif g.get("vendor") == "amd" and isinstance(g.get("pci_id"), int) and desktop_pnp is not None and desktop_pnp:
            tag = f"DEV_{g['pci_id']:04X}"
            twins = [x for x in gpus if x.get("vendor") == "amd" and x.get("pci_id") == g["pci_id"]]
            if len(twins) == 1:
                g["drives_display"] = any(tag in p and "VEN_1002" in p for p in desk)


def windows_video_controllers() -> list:
    rows = _hardware_video_rows()
    if rows is not None:
        return [{"name": r.get("name"), "driver": r.get("driver")} for r in rows if r.get("name")]
    s = run_quiet(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                   "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"])
    try:
        d = json.loads(s) if s.strip() else []
    except ValueError:
        return []
    d = [d] if isinstance(d, dict) else d
    return [{"name": x.get("Name"), "driver": x.get("DriverVersion")} for x in d if isinstance(x, dict)]


KFD_SUPPORTED = ("gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1030", "gfx1031", "gfx1151")


def kfd_gpus(sysfs: str = "/sys") -> list:
    """AMD cards from the kernel's KFD topology and the amdgpu driver's files, with no ROCm tool and no setup module: a PC that has only the
    driver plus the engine's own runtime has no rocm-smi, amd-smi or rocminfo, and the cards were then not counted at all (a 4-card PC ran on one).
    Numbered as HIP numbers them (the GPU nodes in order, CPU nodes skipped)."""
    base = Path(sysfs) / "class/kfd/kfd/topology/nodes"
    out = []
    try:
        nodes = sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    except OSError:
        return out
    for node in nodes:
        try:
            props = dict(line.partition(" ")[::2] for line in (node / "properties").read_text().splitlines())
            ver, simd = int(props.get("gfx_target_version") or 0), int(props.get("simd_count") or 0)
        except (OSError, ValueError):
            continue
        if ver == 0 or simd == 0:
            continue
        arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
        dev = Path(sysfs) / f"class/drm/renderD{props.get('drm_render_minor', '').strip()}/device"
        try:
            vram = int((dev / "mem_info_vram_total").read_text()) / 2 ** 30
        except (OSError, ValueError):
            vram = 0.0
        try:
            name = (dev / "product_name").read_text().strip() or f"AMD Radeon ({arch})"
        except OSError:
            name = f"AMD Radeon ({arch})"
        ok = arch in KFD_SUPPORTED
        out.append({"index": len(out), "name": name, "vram_gb": round(vram, 1), "arch": arch, "driver": "amdgpu", "vendor": "amd",
                    "usable": ok, "problem": None if ok else f"not supported - Strata's AMD backend does not list {arch}"})
    return out


def rocm_smi_gpus() -> list:
    s = run_quiet(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    try:
        d = json.loads(s)
    except ValueError:
        return []
    out = []
    for i, (card, v) in enumerate(sorted(d.items())):
        if not isinstance(v, dict) or not card.lower().startswith("card"):
            continue
        total = next((v[k] for k in v if "total" in k.lower() and "vram" in k.lower()), 0)
        try:
            vram = int(total) / 2**30
        except (TypeError, ValueError):
            vram = 0.0
        out.append({"index": i, "name": v.get("Card Series") or v.get("Card SKU") or card, "vram_gb": round(vram, 1),
                    "vendor": "amd", "usable": None, "problem": "listed by rocm-smi (setup checks the card itself)"})
    return out


# ------------------------------------------------------------------------------------------------ the tools
GPUS_PATTERN = r"all|\d{1,2}(,\d{1,2}){1,7}"
MODEL_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"


def _install_extra_model(family: str, *, multi_file: bool = False) -> dict:
    """Minimal MODELS row so fallbacks do not break model_table (ram_gb, families, …)."""
    return {"families": (family,), "format": "gguf", "ram_gb": 48.0, "download_gb": 0.0, "arena_gb": 40.0, "about": "",
            **({"multi_file": True} if multi_file else {})}


def install_catalog_extras(strata: "Strata") -> tuple[dict, dict]:
    """Families and model ids strata_install must accept when setup.py's tables are missing or incomplete (local GGUF scan paths)."""
    fam: dict[str, dict] = {}
    mod: dict[str, dict] = {}
    try:
        from strata_control import dsv41_family, hy4_family, inkling_family, ling32_family, nemochonk_family, qwen4_family, glimmer_family, muse_glimmer_family, universal_family
        for module in (dsv41_family, hy4_family, inkling_family, ling32_family, nemochonk_family, qwen4_family, glimmer_family, muse_glimmer_family, universal_family):
            fid = module.FAMILY
            fam[fid] = {"title": module.TITLE, "about": getattr(module, "ABOUT", ""), "tag": getattr(module, "TAG", ""), "own_path": True}
            builds = getattr(module, "ALL_BUILDS", None) or getattr(module, "BUILDS", ()) or ()
            multi = fid == dsv41_family.FAMILY
            for b in builds:
                mod.setdefault(str(b), _install_extra_model(fid, multi_file=multi))
        mod.setdefault(universal_family.infer_local_build(None), _install_extra_model(universal_family.FAMILY))
    except Exception:                              # noqa: BLE001 - optional modules; extras stay partial
        pass
    mod.setdefault("IQ2_XXS-1214", _install_extra_model("deepseek41", multi_file=True))
    try:
        from strata_control import qwen4_35b
        fam.setdefault(qwen4_35b.FAMILY, {"title": "Qwen4-35B-A3B", "tag": "", "own_path": True})
    except Exception:                              # noqa: BLE001
        pass
    for f, d in strata.own_families().items():
        fam.setdefault(f, d)
    for name in strata.own_size_names():
        mod.setdefault(name, _install_extra_model("qwen36"))
    return fam, mod


def tool_defs(models: dict, families: dict, contexts: list) -> list:
    port = {"type": "integer", "minimum": 1024, "maximum": 65535,
            "description": "the server's port (default: the installed model's port, usually 8080)"}
    installed_model = {"type": "string", "pattern": MODEL_ID_PATTERN, "maxLength": 128,
                       "description": "an installed model's id as strata_status lists it (e.g. 'q2_0', "
                                      "'coder-iq1_m', 'swift-iq3_xxs'); default: the most recently used one"}
    ro = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}
    return [
        {"name": "strata_status", "title": "Strata status",
         "description": "Is Strata (the local AI model server) running, and what is installed? Reports the running "
                        "server (model, engine version, context, busy or idle, VRAM/RAM in use), the installed models "
                        "and data folder, an install in progress, this PC's hardware (OS, CPU, RAM, GPUs, free disk) "
                        "and the model size setup recommends for this PC. Read-only; call it first.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "port": port,
             "hardware": {"type": "boolean", "description": "include the hardware check and the recommendation "
                                                            "(default true; takes a second or two)"}}},
         "annotations": ro},
        {"name": "strata_models", "title": "Strata models",
         "description": "The models and sizes Strata's setup offers (families: qwen = Qwen3.8-Flash-Next, swift = "
                        "Swift 1.5, coder = the Coder, unsloth = Unsloth's ~4-bit), with download size, RAM needed, "
                        "whether each fits this PC, which are installed, the context lengths, and the recommendation. "
                        "Read-only.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
         "annotations": ro},
        {"name": "strata_scan", "title": "Scan my model files",
         "description": "Say what the model files in a folder (or one .gguf / .strata file) the user already has are: the model build(s), the role of each file "
                        "(model, per-layer embeddings (PLE), draft layer, picture reader), whether each is the published file (verified by size, optionally SHA-256), what is "
                        "missing with its size and source, and the folder a download of the missing files would go to. Found by content, not by name. "
                        "Read-only: nothing is moved, renamed, written or repaired. Use the result's `use` as gguf_dir of strata_install to run the files where they are.",
         "inputSchema": {"type": "object", "additionalProperties": False, "required": ["path"], "properties": {
             "path": {"type": "string", "maxLength": 520, "description": "an absolute folder with model files, or one .gguf / .strata file"},
             "verify": {"type": "string", "enum": ["none", "size", "sha"], "description": "size (default) matches the exact size; sha also checks the SHA-256 (reads every file)"},
             "dest": {"type": "string", "maxLength": 520, "description": "where missing files would be downloaded (default: the folder the files are in)"},
             "pictures": {"type": "boolean", "description": "count the picture reader as missing (default true)"},
             "draft": {"type": "boolean", "description": "count the draft layer as missing (default true)"},
             "loop": {"type": "boolean", "description": "count the Loop adapter as missing (default false)"}}},
         "annotations": ro},
        {"name": "strata_remove", "title": "Delete an installed model",
         "description": "Delete an installed model's own files (its model GGUFs, its pack folder, its run config) and nothing "
                        "another installed model still uses (a shared MTP draft or PLE file). Without confirm=true it only "
                        "returns the plan (what would be removed and how big, what is kept). Stop the model first.",
         "inputSchema": {"type": "object", "additionalProperties": False, "required": ["model"],
                         "properties": {"model": installed_model, "confirm": {"type": "boolean"}}},
         "annotations": {"readOnlyHint": False, "destructiveHint": True}},
        {"name": "strata_reset_model", "title": "Reset an installed model's settings",
         "description": "Put one installed model back to Strata's current defaults: its run config (with every option an older version or the person added: engine options, "
                        "environment entries, Expert settings, captured app numbers), its tuning presets and its saved tuning go; model files, prepared packs, draft layers, "
                        "picture readers and engines stay. A copy of the old run config is kept beside it. Without confirm=true it only returns what would go. "
                        "Afterwards prepare the model again (strata_install): it reuses the files on disk. Stop the model first.",
         "inputSchema": {"type": "object", "additionalProperties": False, "required": ["model"],
                         "properties": {"model": installed_model, "confirm": {"type": "boolean"}}},
         "annotations": {"readOnlyHint": False, "destructiveHint": True}},
        {"name": "strata_install", "title": "Install Strata",
         "description": "Install a Strata model on this PC by running Strata's setup non-interactively in the "
                        "background (Python packages, the engine, a 58-111 GB model download, preparation, start "
                        "script). Without confirm=true it only returns the plan (what would be downloaded, disk "
                        "space): show it to the user and call again with confirm=true once they agree. Returns at "
                        "once; call it again (no arguments needed) to see the progress, or with cancel=true to stop "
                        "it (it resumes later). Defaults: the recommended model and context for this PC, pictures on where the model can read them. "
                        "After it finishes, start the model with strata_start.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "family": {"type": "string", "enum": list(families),
                        "description": "qwen = Qwen3.8-Flash-Next (the original), swift = Swift 1.5 (thinks "
                                       "shorter), coder = the Coder (half the experts, ~32 GB RAM, for code), "
                                       "unsloth = Unsloth's 1- to 8-bit files (UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, "
                                       "UD-Q6_K_XL, Q8_0): every expert in RAM where they fit, else part of them read "
                                       "from the SSD"},
             "model": {"type": "string", "enum": list(models),
                       "description": "the size (quantization): see strata_models"},
             "context": {"type": "integer", "minimum": 1024, "maximum": 2097152, "examples": contexts,
                         "description": "context length in tokens (more needs more VRAM). Any whole number works, "
                                        "for example one typed into a model's run config by hand; the usual sizes are "
                                        f"{', '.join(str(c) for c in contexts)}"},
             "vision": {"type": "string", "enum": ["no", "yes", "gpu", "cpu"],
                        "description": "let the model read images (~0.9 GB more download). Default yes where the model can "
                                       "read them (not on a Mac): yes = the best reader for this card (the CPU "
                                       "under 24 GB of VRAM, the GPU from 24 GB, any make), gpu / cpu = that "
                                       "reader, no = text only"},
             "kv": {"type": "string", "enum": ["int8", "q4_0", "k8v4", "fp16", "fp8", "k8v8", "bf16", "q8_0", "auto", "q5_0", "q4_1", "nvfp4"],       # setup.py's --kv choices
                    "description": "KV cache precision above 8K context (default int8)"},
             "gpu": {"type": "integer", "minimum": 0, "maximum": 63,
                     "description": "one GPU, as nvidia-smi numbers them (default: the one with the most VRAM)"},
             "gpus": {"type": "string", "pattern": GPUS_PATTERN, "maxLength": 40,
                      "description": "several GPUs sharing the model: '0,2' or 'all' (experimental)"},
             "backend": {"type": "string", "enum": ["auto", "cuda", "hip", "sycl"],
                         "description": "auto (default), cuda = NVIDIA, hip = AMD on Linux (experimental), sycl = Intel Arc on Linux "
                                        "(experimental; the model's files must already be on this computer: gguf_dir)"},
             "low_ram": {"type": "string", "enum": ["auto", "on", "off", "resident", "mmap"],
                         "description": "setup's low-RAM mode (default auto)"},
             "port": {**port, "description": "the port the model will listen on (default 8080)"},
             "data_dir": {"type": "string", "maxLength": 260,
                          "description": "where the model files go (default: the Strata-data folder next to the "
                                         "Strata folder). Only the current data folder, a folder inside the Strata "
                                         "folder, or a new absolute path whose last folder is named Strata... "
                                         "(e.g. D:\\Strata-data) outside system folders"},
             "drafter": {"type": "string", "enum": ["mtp", "dflash2"],
                         "description": "which drafter this model will use: dflash2 downloads only DFlash2's drafter (a separate step), not the MTP draft layer's ~5 GB; "
                                        "mtp (the default) downloads the draft layer"},
             "mtp": {"type": "string", "enum": ["on", "off"],
                     "description": "off = Drafting Off: the MTP draft layer (~5 GB) is not downloaded and the model starts without it (setup --mtp off)"},
             "tier": {"type": "string", "enum": ["auto", "A", "B", "C"],
                      "description": "Ling-3.2-Air only: the memory tier (A = all in video memory, B = video memory + RAM, C = video memory + RAM + SSD); auto (default) = what this computer holds"},
             "ple": {"type": "string", "enum": ["q4", "q8", "default", "bf16"],
                     "description": "Qwen4-35B-A3B only: the PLE table to download and use. Compact / Balanced / Ultra: q4 = 11.5 GB, the default; q8 = 21.8 GB, when the RAM holds it; omitted = what this "
                                    "computer holds. The kquants builds and GSQ-RCO-IQ3_S: default = their own table (Q8_0, 21.8 GB), bf16 = the full-precision table (41.0 GB); omitted = the saved choice, else default"},
             "loop": {"type": "string", "enum": ["on", "off"],
                      "description": "Qwen4-35B-A3B only: Loop (2 steps) thinks each word twice; slower (about 40% fewer words per second while writing), a little closer to the original model; off by default (its small file is downloaded only when on)"},
             "effort": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh"],
                        "description": "Reasoning effort level (Qwen4-35B-A3B, NemoChonk, Muse-Glimmer 1.5)"},
             "custom_label": {"type": "string", "maxLength": 80,
                              "description": "with gguf_dir (one .gguf or .strata file): your own model files (a fine-tune, a merge, another maker's quantization) of a model "
                                             "Strata runs, under a name of your choice; they get their own settings file and the official install of that model is left alone"},
             "gguf_dir": {"type": "string", "maxLength": 260,
                          "description": "a folder that already holds this model's GGUF files under their original names: setup "
                                         "checks them (size and SHA-256) and does not download them again"},
             "gguf_files": {"type": "object", "additionalProperties": {"type": "string", "maxLength": 520},
                            "description": "with gguf_dir (Qwen4 GGUF builds): files of the user's under names of their own, by role {shard1, shard2, mmproj, mtp: absolute path}, "
                                           "as strata_scan found them by content; used where they are"},
             "progress_only": {"type": "boolean",
                               "description": "only report the install job's progress: with no install job the answer says so (no plan is made); for a program that polls, never for a first call"},
             "prepared_beside": {"type": "boolean",
                                 "description": "with gguf_dir: write the prepared files (the model view for the engine, the expert table, the draft layer's runtime) next to the user's "
                                                "files; default false: they go to one folder of Strata's own and the user's folder is not written to"},
             "confirm": {"type": "boolean", "description": "true = really start the install (after the user agreed "
                                                           "to the plan and the download size)"},
             "cancel": {"type": "boolean", "description": "true = stop the install in progress"}}},
         "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                         "openWorldHint": True}},
        {"name": "strata_start", "title": "Start Strata",
         "description": "Start an installed Strata model in the background (as its start script does, without "
                        "opening a browser) and wait until it answers. Loading takes 1-3 minutes and the PC can be "
                        "slow meanwhile; if it is not ready within wait_seconds this returns 'loading' - check again "
                        "with strata_status. The model keeps running until strata_stop.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "model": installed_model, "port": port,
             "gpu": {"type": "integer", "minimum": 0, "maximum": 63,
                     "description": "run on this GPU for this start (as nvidia-smi numbers them)"},
             "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 600,
                              "description": "how long to wait for it to be ready (default 50: some AI apps end "
                                             "a tool call after 60 s)"}}},
         "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                         "openWorldHint": False}},
        {"name": "strata_stop", "title": "Stop Strata",
         "description": "Stop the Strata model: the engine is unloaded through the server's own API (it frees its "
                        "VRAM and RAM itself), then the server this tool started is ended. A Strata started "
                        "elsewhere (e.g. its own window) is only unloaded - close its window to end it. Refuses while "
                        "a request is running unless force=true.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "port": port,
             "force": {"type": "boolean", "description": "stop even while a request is running"}}},
         "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True,
                         "openWorldHint": False}},
        {"name": "strata_logs", "title": "Strata logs",
         "description": "The last lines of a Strata log: 'server' (the model server this tool started: loading, "
                        "requests, errors), 'engine' (the engine's own log for a model), 'setup' (the install). "
                        "Default: the setup log while an install runs, else the server log. Read-only.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "source": {"type": "string", "enum": ["server", "engine", "setup"]},
             "model": installed_model,
             "lines": {"type": "integer", "minimum": 1, "maximum": 500, "description": "default 80"}}},
         "annotations": ro},
        {"name": "strata_benchmark", "title": "Strata speed test",
         "description": "A short fixed request (greedy, thinking off) through the running Strata server; reports "
                        "the output speed (tokens/s) and prompt speed. Takes 10-60 s. Refuses while the model is "
                        "busy.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
             "port": port,
             "max_tokens": {"type": "integer", "minimum": 16, "maximum": 512, "description": "default 200"}}},
         "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}},
        {"name": "strata_connect_info", "title": "Connect to Strata",
         "description": "How to point other apps at the local Strata server: the OpenAI and Anthropic base URLs, "
                        "the model id, whether an API key is needed, and ready-to-paste settings for Claude Code, "
                        "Codex CLI, the OpenAI SDK, curl, Cursor/Continue/Open WebUI. Read-only.",
         "inputSchema": {"type": "object", "additionalProperties": False, "properties": {"port": port}},
         "annotations": ro},
    ]


class Tools:
    def __init__(self, strata: Strata):
        self.s = strata

    def defs(self) -> list:
        models, families, contexts = self.s.install_tool_tables()[:3]
        return tool_defs(models, families, contexts)

    def call(self, name: str, args) -> dict:
        defs = {d["name"]: d for d in self.defs()}
        if name not in defs:
            raise KeyError(name)
        args = check_schema(defs[name]["inputSchema"], args)
        return getattr(self, name)(**args)

    # ---- strata_scan (strata_control/model_scan.py: read only)
    def strata_scan(self, path, verify="size", dest=None, pictures=True, draft=True, loop=False) -> dict:
        from strata_control import model_scan
        p = Path(os.path.expandvars(path)).expanduser()
        if not p.is_absolute() or ".." in p.parts:
            raise ToolError("path must be an absolute folder or .gguf / .strata file")
        result = model_scan.scan(p, verify=verify, dest=dest, wants={"vision": bool(pictures), "mtp": bool(draft), "loop": bool(loop)})
        if not result.get("ok"):
            raise ToolError(" ".join(result.get("problems") or ["nothing to scan"]))
        found = ", ".join(b["title"] for b in result["builds"]) or "no model Strata knows"
        return {"summary": f"{found}; your files are not changed.", "scan": result}

    # ---- strata_status
    def strata_status(self, port=None, hardware=True) -> dict:
        s = self.s
        s.reap()
        servers = [info for info in s.probe_many(s.ports(port)) if info is not None]
        tracked = s.tracked_server()
        out = {}
        running = [x for x in servers if not x.get("other")]
        if tracked and not tracked.get("ended"):
            mine = next((x for x in running if x["port"] == tracked["port"]), None)
            if mine:
                mine["started_by"] = f"this MCP server (pid {tracked['pid']})"
            else:
                out["loading"] = {"model": tracked.get("model"), "port": tracked["port"], "pid": tracked["pid"],
                                  "since": tracked.get("started"),
                                  "last_log_line": (read_tail(Path(tracked.get("log", "")), 1) or [None])[-1]}
        elif tracked and tracked.get("ended"):
            out["last_start"] = {"model": tracked.get("model"), "ended": True,
                                 "last_log_lines": read_tail(Path(tracked.get("log", "")), 6)}
        for x in running:
            x.setdefault("started_by", "outside this MCP server (its own window, a start script or a service)")
        out["running"] = running
        others = [x for x in servers if x.get("other")]
        if others:
            out["ports_used_by_other_programs"] = others
        if running:
            r = running[0]
            summary = (f"Strata is running on port {r['port']}: {r.get('model')}"
                       + (", busy" if r.get("busy") else ", idle")
                       + ("" if r.get("loaded", True) else " (model unloaded; the next request loads it)"))
        elif "loading" in out:
            summary = f"Strata is loading {out['loading']['model']} (port {out['loading']['port']})"
        else:
            summary = "Strata is not running"
        inst = s.installed()
        job = s.install_job()
        if job:
            out["install"] = job
            if job["running"]:
                summary += f"; an install is running ({job.get('step') or 'starting'})"
        if not inst["models"]:
            summary += "; no model is installed yet"
        else:
            summary += "; installed: " + ", ".join(m["model"] for m in inst["models"])
        out["installed"] = inst
        if hardware:
            hw = s.hardware()
            out["hardware"] = hw
            out["recommendation"] = s.recommend(hw)
        return {"summary": summary, **out}

    # ---- strata_models
    def strata_models(self) -> dict:
        s = self.s
        hw = s.hardware()
        _m, _f, contexts, src = s.tables()
        rec = s.recommend(hw)
        return {"summary": "Model families and sizes setup offers" + (
                    f"; recommended for this PC: {rec['title']}, {rec['context'] // 1024}K context"
                    if rec.get("model") else f"; no model fits this PC: {rec['why']}"),
                "families": s.model_table(hw), "contexts": contexts,
                "context_note": "longer contexts need more VRAM (fewer experts fit on the GPU); past 262144 setup adds "
                                "rope scaling (experimental)",
                "recommendation": rec, "source": src,
                "this_pc": {"ram_gb": hw.get("ram_gb"),
                            "gpus": [{k: g.get(k) for k in ("index", "name", "vram_gb", "usable", "vendor")}
                                     for g in hw.get("gpus", [])],
                            **({"engine_vendor": hw["engine_vendor"]} if hw.get("engine_vendor") else {}),
                            **({"gpu_note": hw["gpu_note"]} if hw.get("gpu_note") else {})}}

    # ---- strata_reset_model
    def strata_reset_model(self, model=None, confirm=False) -> dict:
        """The model back to Strata's current defaults (strata_control/model_reset.py): the run config and what an older version or the person added to it go, the files stay."""
        from strata_control import model_reset, paths, presets, profiles
        s = self.s
        config = s.find_config(model)
        setup_module = s.setup_module()
        if setup_module is None:
            raise ToolError("Strata's setup module is not available here: reset the model from the Terminal (strata models reset)")
        if not confirm:
            result = model_reset.plan(config, setup_module=setup_module, presets_module=presets, profiles_module=profiles)
            return {"summary": model_reset.words(result, False).replace("Run it again with --yes to do it.", "Nothing was done yet: ask the user, then call again with confirm=true."), "plan": result}
        with s.lock:
            job = s.install_job()
            if job and job["running"]:
                raise ToolError("an install is running: wait for it to finish or stop it first")
            tracked = s.tracked_server()
            if tracked and not tracked.get("ended") and tracked.get("model") == config.stem[len("strata-"):]:
                raise ToolError("this model is running: stop it first")
            try:
                result = model_reset.apply(config, setup_module=setup_module, presets_module=presets, profiles_module=profiles, launch_dir=paths.state_base() / "launch")
            except OSError as e:
                raise ToolError(str(e)) from None
        return {"summary": model_reset.words(result, True), "result": result}

    # ---- strata_remove
    def strata_remove(self, model=None, confirm=False) -> dict:
        s = self.s
        config = s.find_config(model)
        plan = s.removal_plan(config)
        if not confirm:
            return {"summary": f"Plan: delete {plan['model']} ({plan['gb']:.1f} GB). Nothing was done yet.", "plan": plan}
        with s.lock:
            job = s.install_job()
            if job and job["running"]:
                raise ToolError("an install is running: wait for it to finish or stop it first")
            tracked = s.tracked_server()
            if tracked and not tracked.get("ended") and tracked.get("model") == plan["model"]:
                raise ToolError("this model is running: stop it first")
            failed = []
            # The plan can list a folder and files inside it, or a file that is already gone (an earlier delete, a file moved by hand):
            # a path that is not there is already removed, not an error. Only what is still there afterwards counts as a failure.
            for item in sorted(plan["remove"], key=lambda x: (x["path"] == str(config), x["path"])):
                p = Path(item["path"])
                try:
                    if p.is_dir() and not p.is_symlink():
                        shutil.rmtree(p, onerror=_rmtree_ignore_missing)
                    else:
                        try:
                            p.unlink(missing_ok=True)
                        except PermissionError:
                            if not _writable_retry(os.unlink, p):
                                raise
                except FileNotFoundError:
                    pass
                except OSError as e:
                    if p.exists() or p.is_symlink():
                        failed.append(f"{p.name}: {e}")
            files, dirs = s.model_paths(s.read_config(config)) if config.exists() else ([], [])
            for p in {x.parent for x in [Path(i["path"]) for i in plan["remove"]] if x.suffix == ".gguf"}:
                try:
                    p.rmdir()                           # the model's own folder, when nothing else is in it
                except OSError:
                    pass
        return {"summary": f"Deleted {plan['model']} ({plan['gb']:.1f} GB)" + (f"; could not remove {len(failed)} item(s)" if failed else ""),
                "plan": plan, "failed": failed}

    # ---- strata_install
    def check_data_dir(self, raw: str) -> Path:
        s = self.s
        if raw.startswith("\\\\") or raw.startswith("//"):
            raise ToolError("data_dir: network (UNC) paths are not allowed; use a local drive")
        p = Path(os.path.expandvars(raw)).expanduser()
        if not p.is_absolute():
            raise ToolError("data_dir must be an absolute path (e.g. D:\\Strata-data or /mnt/big/Strata-data)")
        if ".." in p.parts:
            raise ToolError("data_dir must not contain '..'")
        n = norm(p)
        current = norm(s.data_dir())
        if n == current or is_inside(n, norm(s.root)) or n == norm(s.root.parent / "Strata-data"):
            pass
        else:
            if not p.name.lower().startswith("strata"):
                raise ToolError(f"data_dir {raw!r}: a new data folder must be named Strata... (e.g. "
                                f"{Path(p.anchor or '/') / 'Strata-data'}), so that no other folder is filled with "
                                "model files")
            if not p.parent.is_dir():
                raise ToolError(f"data_dir {raw!r}: its parent folder {p.parent} does not exist")
            if not mounted_drive(n) and any(n == f or is_inside(n, f) for f in system_folders()):
                raise ToolError(f"data_dir {raw!r} is inside a system folder")
            if p.exists() and not p.is_dir():
                raise ToolError(f"data_dir {raw!r} is a file")
        return p

    def strata_install(self, family=None, model=None, context=None, vision=None, kv=None, gpu=None, gpus=None,
                       backend=None, low_ram=None, port=None, data_dir=None, confirm=False, cancel=False,
                       gguf_dir=None, drafter=None, mtp=None, custom_label=None, tier=None, ple=None, effort=None, loop=None,
                       gguf_files=None, prepared_beside=None, progress_only=False) -> dict:
        s = self.s
        asked = time.monotonic()                         # when this call came in (before it waits for the lock)
        asked_seq = next(_INSTALL_SEQ)
        with s.lock:
            job = s.install_job()
            if cancel:
                if not job or not job["running"]:
                    # A start that came in before this cancel and is still waiting for the lock must not launch the job after it
                    # (the app quit while "Prepare and load" was starting: the job and its packer then ran on with nobody to stop them).
                    s.install_cancelled_at = time.monotonic()
                    s.install_cancelled_seq = next(_INSTALL_SEQ)
                    return {"summary": "no install is running", "install": job}
                j = s.state("install")
                res = s.state("install-result")
                child = res.get("child_pid") if res.get("job") == j.get("job") else None
                tree = proc_tree_snapshot(j["pid"]) if proc_alive(j["pid"], j["ident"]) else []   # setup.py and what it runs (#3257)
                if child:
                    proc_kill_tree(child, res.get("child_ident"))
                proc_kill_tree(j["pid"], j["ident"])
                kill_snapshot(tree)
                wait_gone(j["pid"], j["ident"], 15)
                s.save_state("install-stopped", {"job": j.get("job"), "at": time.strftime("%Y-%m-%d %H:%M:%S")})        # the person pressed Stop: the job reads "stopped", not "ended unexpectedly"
                return {"summary": "the install was stopped; calling strata_install again resumes it (downloads "
                                   "continue where they stopped)", "install": s.install_job()}
            if job and job["running"]:
                return {"summary": f"an install is running: {job.get('step') or 'starting'}"
                                   + (f", downloading {job['download']['file']} {job['download']['percent']}%"
                                      if job.get("download") else ""),
                        "install": job, "follow": "call strata_install again for progress, or strata_logs "
                                                  "source=setup for the full output"}
            if confirm and (asked < getattr(s, "install_cancelled_at", 0)
                            or asked_seq < getattr(s, "install_cancelled_seq", 0)):
                raise ToolError("the install was cancelled before it started")
            if progress_only and not job and not confirm:      # the app's progress poll with no install job at all: there is NO plan to show (the call used to fall through to the default model's plan and the app waited for ever)
                return {"summary": "no install is running", "running": False, "not_running": True,
                        "next": "call strata_install with the family and model to get a plan, then again with confirm=true"}
            given = [x for x in (family, model, context, vision, kv, gpu, gpus, backend, low_ram, port, data_dir)
                     if x is not None]
            if job and not given and not confirm:
                return {"summary": ("Stopped. What came in is kept." if job["result"] == "stopped" else f"the last install {job['result']}" + (f": {job['error']}" if job.get("error") else "")),
                        "install": job,
                        "next": "strata_start" if job.get("exit_code") == 0 else
                                "fix the problem above and call strata_install again with confirm=true (finished "
                                "steps are skipped)"}
            plan, args = self.install_plan(family, model, context, vision, kv, gpu, gpus, backend, low_ram, port,
                                           data_dir, gguf_dir, drafter, mtp, custom_label, tier, ple, effort, loop, gguf_files, prepared_beside)
            tracked = s.tracked_server()
            if tracked and not tracked.get("ended"):
                raise ToolError("Strata is running (started by strata_start): stop it first with strata_stop - setup "
                                "may update the engine files it uses")
            if not confirm:
                return {"summary": f"Plan: install {plan['title']} ({plan['download_gb']:.0f} GB download"
                                   f"{' at most; part of it is already here' if plan['partly_downloaded'] else ''}). "
                                   "Nothing was done yet: ask the user, then call strata_install again with the "
                                   "same arguments and confirm=true.", "plan": plan}
            if plan["disk_short"]:
                raise ToolError(plan["disk_short"])
            return self.launch_install(plan, args)

    def install_plan(self, family, model, context, vision, kv, gpu, gpus, backend, low_ram, port, data_dir, gguf_dir=None, drafter=None, mtp=None, custom_label=None, tier=None, ple=None, effort=None, loop=None, gguf_files=None, prepared_beside=None):
        s = self.s
        models, families, contexts, _src = s.install_tool_tables()
        preview = {}
        if gguf_dir:
            from strata_control import models as local_models
            from strata_control.profiles import ProfileError

            local = Path(os.path.expandvars(gguf_dir)).expanduser()
            is_model_file = local.is_file() and local.suffix.lower() in (".gguf", ".strata")
            if not local.is_absolute() or (not local.is_dir() and not is_model_file) or ".." in local.parts:
                raise ToolError("gguf_dir must be an existing absolute folder or .gguf/.strata file")
            # Empty acquisition folders retain the existing setup behavior.
            if is_model_file or any(local.glob("*.gguf")):
                try:
                    preview = local_models.plan_import(str(local))
                except ProfileError as error:
                    if family != "nemochonk" or not local_models.nemochonk_files(local):
                        raise ToolError(str(error)) from error
                    preview = {}                           # NemoChonk's own GGUF: its runner reads it where it is (setup.py NEMOCHONK_FAMILIES)
            if preview.get("local_runtime") == "PrismML":
                raise ToolError("These GGUF files require PrismML and cannot use native Qwen Q2_0 preparation. "
                                "In Models, choose Load with Strata (PrismML). "
                                "No model download or native pack preparation is needed.")
        context_asked = context is not None
        if gpu is not None and gpus is not None:
            raise ToolError("give gpu (one card) or gpus (several), not both")
        if sys.version_info < (3, 10) or (WIN and sys.maxsize <= 2**32):
            raise ToolError("this Python is too old or 32-bit: Strata's setup needs 64-bit Python 3.10+; run "
                            + ("START-HERE.bat" if WIN else "./setup.sh") + " once instead (it installs Python)")
        hw = s.hardware()
        s.note_qwen4_backend(hw)
        rec = s.recommend(hw)
        if model is None and family is None:
            if not rec.get("model"):
                raise ToolError("no model was given and none fits this PC: " + rec["why"])
            family, model = rec["family"], rec["model"]
            context = context or rec["context"]
        elif model is None:
            sizes = s.sizes_of(models, family)
            model = rec["model"] if rec.get("family") == family else ("IQ3_XXS" if "IQ3_XXS" in sizes and
                                                                     hw.get("ram_gb", 0) >= 60 else sizes[0])
        elif family is None:
            fams = [f for f in families if model in s.sizes_of(models, f)]
            family = "qwen" if "qwen" in fams else fams[0]
        import_sel = (preview or {}).get("candidate_selection") or {}
        if gguf_dir and import_sel.get("family") and family is None:
            family = import_sel["family"]
        if gguf_dir and import_sel.get("model") and model is None:
            model = import_sel["model"]
        if family == "muse-glimmer" and "glimmer" in families:
            family = "glimmer"
            if model == "local" or not model:
                from strata_control import glimmer_family
                model = glimmer_family.infer_local_build(gguf_dir) if gguf_dir else "INT4-Q4_K"
        if family == "universal" and family not in families:
            families = {**families, "universal": {"title": "Universal GGUF", "about": "Pure-native universal GGUF runner", "tag": "universal-", "license": "Model license", "vision": False, "own_path": True, "universal": True}}
        if family not in families:
            raise ToolError(f"unknown family {family}; the families: {', '.join(families)}")
        sizes = s.sizes_of(models, family) if family != "universal" else [model or "LOCAL"]
        if family == "glimmer" and model not in sizes:
            from strata_control import glimmer_family
            resolved = glimmer_family.resolve_build(model)
            if resolved in sizes:
                model = resolved
            elif gguf_dir:
                inferred = glimmer_family.infer_local_build(gguf_dir)
                model = inferred if inferred in sizes else ("INT4-Q4_K" if "INT4-Q4_K" in sizes else (sizes[0] if sizes else model))
        if family == "universal" and (not model or model not in sizes):
            model = model or "LOCAL"
            sizes = list(sizes) + [model]
        if model not in sizes and gguf_dir and import_sel.get("family") == family and import_sel.get("model") == model:
            sizes = list(sizes) + [model]
        elif model not in sizes and family in ("deepseek41", "glimmer", "universal") and gguf_dir and model:
            sizes = list(sizes) + [model]
        if model not in sizes:
            raise ToolError(f"{families[family]['title']} has no {model}; its sizes: {', '.join(sizes)}")
        md = s.own_size(family, model) or models.get(model) or {"format": "gguf", "ram_gb": 4, "download_gb": 0.0, "vision": False, "universal": family == "universal"}   # Qwen3.6 / universal local GGUF: sizes not in setup's MODELS
        if family == "deepseek41" and gguf_dir and not md.get("multi_file"):
            md = s.dsv41_size(family, model) or {**md, "multi_file": True, "dsv41": True, "vision": True}
        if family == "glimmer" and gguf_dir and not md.get("glimmer"):
            md = s.glimmer_size(family, model) or {**md, "glimmer": True, "format": "gguf", "vision": True}
        mac = bool(hw.get("mac"))
        if mac:                                         # a Mac: no card to pick, no KV choice, no RAM mode: unified memory decides
            if not md.get("hy4") and not md.get("inkling") and not md.get("ling32") and not md.get("nemochonk") and not md.get("qwen4") and not md.get("glimmer") and not md.get("universal") and rec.get("model") is None and model is not None and s.mac() and hw.get("ram_gb", 0) < s.mac().MIN_STREAM_RAM_GB:
                raise ToolError(f"{model} does not fit this Mac: {rec['why']}")
            if md.get("glimmer"):
                from strata_control import glimmer_family
                if not glimmer_family.backend_shipped("metal", "macos-arm64"):
                    raise ToolError(f"{families[family]['title']} {model}: {glimmer_family.not_shipped_words('metal')}")
            gpu = gpus = kv = low_ram = None
            if md.get("multi_file"):                    # DeepSeek on a Mac (0.2.7.1): the sets that were run there, 8K like everywhere, text only
                from strata_control import dsv41_fit
                if model in dsv41_fit.MAC_NOT_YET:
                    raise ToolError(dsv41_fit.MAC_NOT_YET_LINE)
                if model not in dsv41_fit.MAC_SET_PACK:
                    raise ToolError(f"{model} is not offered on a Mac: DeepSeek runs there as " + " or ".join(dsv41_fit.MAC_SET_PACK))
                if not s.mac_deepseek_pictures():
                    if vision in ("yes", "gpu", "cpu"):
                        from strata_control import dsv41_engine
                        raise ToolError(dsv41_engine.MAC_TEXT_LINE + " Use vision=no.")
                    vision = "no"
                context = context or getattr(s.setup_module(), "DSV41_MAC_CONTEXT", 8192)
            elif md.get("hy4"):
                from strata_control import hy4_family
                context = context or hy4_family.DEFAULT_CONTEXT
            elif md.get("inkling"):
                from strata_control import inkling_family, inkling_fit
                context = context or inkling_fit.default_context(model, None, float(hw.get("ram_gb") or 0.0), True, backend="metal")["context"]   # 128K, or the largest size that fits the unified memory
            elif md.get("glimmer"):
                from strata_control import glimmer_family
                context = context or glimmer_family.DEFAULT_CONTEXT
            else:
                context = context or (s.mac().recommend_context(hw.get("ram_gb") or 0) if s.mac() else 32768)
        if context is None and md.get("multi_file"):
            context = getattr(s.setup_module(), "DSV41_CONTEXT", 8192)      # the context the engine was checked at
        if md.get("multi_file"):                          # DeepSeek-V4.1-Flash reads up to 1,048,576 positions (Project Maya #442): a size past that cannot run
            from strata_control import dsv41_context
            if dsv41_context.problem(int(context)):
                raise ToolError(dsv41_context.problem(int(context)))
        if context is None:
            usable = s.engine_gpus(hw)
            vram = max((g["vram_gb"] for g in usable), default=12)
            if md.get("inkling"):
                from strata_control import inkling_fit
                context = inkling_fit.default_context(model, max(0.0, float(vram) - 0.75), float(hw.get("ram_gb") or 0.0), False, desktop=True)["context"]   # 128K, or the largest size that fits the card
            elif md.get("ling32"):
                from strata_control import ling32_family
                context = ling32_family.DEFAULT_CONTEXT
            elif md.get("nemochonk"):
                from strata_control import nemochonk_family
                context = nemochonk_family.DEFAULT_CONTEXT
            elif md.get("qwen4"):
                from strata_control import qwen4_family
                context = qwen4_family.DEFAULT_CONTEXT
            elif md.get("glimmer"):
                from strata_control import glimmer_family
                context = glimmer_family.DEFAULT_CONTEXT
            elif md.get("universal"):
                from strata_control import universal_family
                context = universal_family.DEFAULT_CONTEXT
            else:
                context = 131072                          # 128K on every card (owner, 2026-11-01; strata_control/default_context.py)
            own = (getattr(s.setup_module(), "OWN_PATH_FAMILIES", None) or {}).get(family)
            if own:                                   # Qwen3.6: the largest size that fits the card when 128K does not (#5715, setup's own rule)
                context = s.setup_module().own_path_context(own, max((g["vram_gb"] for g in usable), default=0.0), model)
        if vision in ("yes", "gpu", "cpu") and md.get("vision", families[family].get("vision")) is False:
            vision = "no"                         # a model that cannot read pictures here installs and runs with them off: no error, no text (owner rule: never block)
        if vision is None:
            # owner rule (2026-10-18): pictures are on by default wherever the model can read them and the engine has a reader; setup picks
            # the reader (strata_control/vision_reader.py: the CPU under 24 GB, the GPU from 24 GB, every make of card; a Mac reads on its GPU).
            can_read = md.get("vision", families[family].get("vision")) is not False
            vision = "yes" if can_read else "no"
        target = self.check_data_dir(data_dir) if data_dir else s.data_dir()
        tag = (families[family].get("tag", "") + model)
        have_dir = target / "models" / tag
        if not gguf_dir and not md.get("multi_file") and not md.get("hy4") and not md.get("inkling") and not families[family].get("ready"):
            from strata_control.models import existing_model_folder
            from strata_control.profiles import ProfileError
            try:
                existing = existing_model_folder(target, family, model, managed=have_dir)
            except ProfileError as error:
                raise ToolError(str(error)) from error
            if existing:
                gguf_dir = str(existing)

        # An Intel Arc (Linux, the SYCL engine): setup.py's `--backend sycl` in its CONTROL mode prepares the model's files and writes the run config, as the
        # Terminal does (strata_control/intel_app.py); it downloads the files that are not there when intel_app.can_download says so (the gated Qwen packs). NVIDIA and AMD never come here.
        arc = backend == "sycl" or (backend in (None, "auto") and any(g.get("vendor") == "intel" for g in hw.get("gpus", [])))
        if arc:
            from strata_control import intel_app
            ling_arc = bool(md.get("ling32"))                    # Ling-3.2-Air: its own Intel engine (setup.py routes it before the GGUF route)
            if mac or not any(g.get("vendor") == "intel" for g in hw.get("gpus", [])):
                raise ToolError("no Intel Arc card Strata can use was found in this computer")
            if md.get("nemochonk"):                           # no Intel Arc row in 0.2.35 (nemochonk_family.SYCL_LATER_WORDS)
                from strata_control import nemochonk_family
                if not nemochonk_family.backend_shipped("sycl"):
                    raise ToolError(f"{families[family]['title']} {model}: {nemochonk_family.SYCL_LATER_WORDS}")
            if md.get("glimmer"):
                from strata_control import glimmer_family
                if not glimmer_family.backend_shipped("sycl"):
                    raise ToolError(f"{families[family]['title']} {model}: {glimmer_family.not_shipped_words('sycl')}")
            if md.get("dsv41"):
                from strata_control import dsv41_family
                if not dsv41_family.engine_offered("sycl", s.nemochonk_feed()):
                    raise ToolError(f"{families[family]['title']} {model}: {dsv41_family.not_shipped_words('sycl')}")
            if not intel_app.route_here(intel_app.family_kind(md), model=model, family=family):
                raise ToolError(f"{families[family]['title']} {model} has no Intel Arc engine for Windows yet (it runs on Linux); Qwen4-35B-A3B, Ling-3.2-Air, Inkling-2-Mini and the Qwen3.8-Flash-Next Coder IQ1_M, IQ2_XS and IQ3_S sizes run on an Arc card on Windows")
            if md.get("multi_file") or (not ling_arc and not intel_app.can_set_up(family, families[family])):
                raise ToolError(f"{families[family]['title']} {model} can't be set up for an Intel Arc card yet; "
                                "the Qwen4-35B-A3B, Qwen3.8-Flash-Next, Swift, Coder, Gyro, Unsloth, Hy4-Flash and Inkling-2-Mini sizes can")
            backend = "sycl"
            if not md.get("hy4") and not md.get("inkling") and not md.get("ling32") and not md.get("nemochonk") and not md.get("qwen4") and not md.get("glimmer") and not md.get("dsv41"):
                vision = "no"                  # pictures stay off on an Arc for GGUF families (strata_cli/launch/adopt.py)
                if not gguf_dir and not intel_app.model_files_in(have_dir, family, families[family]) and not intel_app.can_download(family, model, families[family]):
                    raise ToolError(intel_app.NO_DOWNLOAD)
        if md.get("hy4") and md.get("gguf"):                    # AngelSlim's GGUF build: both shards and the picture reader in <models>/hy4-flash; a folder of the person's own files downloads nothing
            from strata_control import hy4_gguf
            hy4_dir = next((d / hy4_gguf.FAMILY for d in (target / "models", target / "Models") if (d / hy4_gguf.FAMILY).is_dir()), target / "models" / hy4_gguf.FAMILY)
            have_files = hy4_gguf.local_files(hy4_dir)
            md = {**md, "download_gb": 0.0 if gguf_dir else round(sum(hy4_gguf.size_of(n) / 1e9 for n in hy4_gguf.files_of(model, vision != "no") if n not in have_files), 1)}
        elif md.get("hy4"):                                     # Hy4-Flash: the files are in <models>/hy4-flash (the build, the shared Engram shard); the disk need is what is not there yet
            from strata_control import hy4_family
            hy4_dir = next((d / hy4_family.FAMILY for d in (target / "models", target / "Models") if (d / hy4_family.FAMILY).is_dir()), target / "models" / hy4_family.FAMILY)
            have_files = hy4_family.local_files(hy4_dir)
            md = {**md, "download_gb": round(sum(hy4_family.size_of(n) / 1e9 for n in hy4_family.files_of(model, vision != "no") if n not in have_files), 1)}
        elif md.get("glimmer"):
            from strata_control import glimmer_family
            if gguf_dir:
                md = {**md, "download_gb": 0.0}
            else:
                have_files = glimmer_family.local_files(target / "models" / glimmer_family.FAMILY)
                md = {**md, "download_gb": round(sum((glimmer_family.size_of(n) or 0) / 1e9 for n in glimmer_family.files_of(model, vision != "no", mtp != "off") if n not in have_files), 1)}
        elif md.get("nemochonk"):                               # NemoChonk-Nano-95B-A7B: the files in <models>/nemochonk-nano-95b-a7b (the pack, Vision, DMTP5, tokenizer/); the disk need is what is not there yet
            from strata_control import nemochonk_family
            if gguf_dir:
                md = {**md, "download_gb": 0.0}
            else:
                have_files = nemochonk_family.local_files(target / "models" / nemochonk_family.FAMILY)
                md = {**md, "download_gb": round(sum(nemochonk_family.size_of(n) / 1e9 for n in nemochonk_family.files_of(model, vision != "no", mtp == "on") if n not in have_files), 1)}
        elif md.get("ling32"):                                  # Ling-3.2-Air: the one file in <models>/ling-3.2-air; the disk need is what is not there yet
            from strata_control import ling32_family
            if gguf_dir:
                md = {**md, "download_gb": 0.0}
            else:
                have_files = ling32_family.local_files(target / "models" / ling32_family.FAMILY)
                md = {**md, "download_gb": round(sum(ling32_family.size_of(n) / 1e9 for n in ling32_family.files_of(vision=vision != "no") if n not in have_files), 1)}
        elif md.get("qwen4"):                                   # Qwen4-35B-A3B: the files in <models>/qwen4-35b-a3b (build, PLE table, Loop, Vision, MTP); the disk need is what is not there yet
            from strata_control import qwen4_family
            loop = "off" if loop == "on" and not qwen4_family.loop_ready(model, backend) else loop       # Loop is coming for this build and backend: on counts as off (no download, no flag)
            qwen4_fit_loop_gb = qwen4_family.size_of(qwen4_family.LOOP_FILE) / 1e9
            if gguf_dir:
                md = {**md, "download_gb": 0.0}
            else:
                # the figure the label says: the files this PC's install fetches (the PLE table its RAM picks, the files the engine takes), minus what is in the models folder
                md = {**md, "download_gb": s.qwen4_download_gb(model, hw.get("ram_gb"), s.engine_gpus(hw), md["download_gb"], vision=vision != "no", mtp_mode=mtp or "auto", loop=loop == "on", ple=ple,
                                                               data_dir=target),
                      "qwen4_names": s.qwen4_tier_names(model, hw.get("ram_gb"), s.engine_gpus(hw), vision=vision != "no", mtp_mode=mtp or "auto", loop=loop == "on", ple=ple)}
        elif md.get("inkling"):
            from strata_control import inkling_family
            if gguf_dir:
                md = {**md, "download_gb": 0.0}
            else:
                ink_dir = next((d / inkling_family.FAMILY for d in (target / "models", target / "Models") if (d / inkling_family.FAMILY).is_dir()), target / "models" / inkling_family.FAMILY)
                have_files = inkling_family.local_files(ink_dir)
                md = {**md, "download_gb": round(sum(inkling_family.size_of(n) / 1e9 for n in inkling_family.files_of(model, vision != "no", drafter=True) if n not in have_files), 1)}
        ready_dir = ready_pack_dir(target, md)
        # the models folder that already holds this build's files when it is not <data>/models: setup takes it as --models-dir, so nothing is fetched twice (every family: one rule, `models_base`)
        found_base, found_rem = (None, None)
        if not gguf_dir:
            if md.get("qwen4"):
                found_base = s.qwen4_models_base(target)
            else:
                found_base, found_rem = s.models_base_found(s.setup_module(), family, model, md, families[family], target)
                if found_base is not None and found_rem is not None:
                    md = {**md, "download_gb": found_rem if vision != "no" else 0.0}      # (found_rem counts the picture reader the files are missing; with pictures off nothing is left)
        qwen4_base = found_base
        partly = (have_dir.is_dir() and any(have_dir.glob("*.gguf*"))) or bool(gguf_dir) \
            or (ready_dir is not None and ready_dir.is_dir() and any(ready_dir.glob("*.gguf*")))   # a local folder: nothing to download
        repack_gb = 0 if (md.get("hy4") or md.get("inkling") or md.get("ling32") or md.get("nemochonk") or md.get("qwen4") or md.get("glimmer") or md.get("universal")) else (s.mac().repacked_gb(model) if mac and s.mac() else 0)
        vision_extra = 0 if (md.get("hy4") or md.get("inkling") or md.get("ling32") or md.get("nemochonk") or md.get("qwen4") or md.get("glimmer") or md.get("universal")) else (1 if vision in ("yes", "gpu", "cpu") else 0)
        need = (8 if partly else md["download_gb"] + 8) + vision_extra + repack_gb       # a Mac repacks Unsloth's shards into one file for the GPU (mac_fit.repacked_gb)
        free = s.disk_free(target)
        short = None
        if free is not None and free < need:
            example = "D:\\Strata-data" if WIN else "/mnt/big/Strata-data"      # a path of this OS (QA34-MAC-01: a Mac was told D:\Strata-data)
            short = (f"not enough free disk space for {model}: about {need:.0f} GB needed at {target}, "
                     f"{free:.0f} GB free; free some space or choose data_dir on a bigger drive (e.g. {example})")
        args = ["--yes", "--no-start", "--family", family, "--model", model]
        if not (md.get("gguf") and not context_asked):          # a Hy4-Flash GGUF build with no context asked for: the engine's own fit picks 128K or the largest step the card holds
            args += ["--context", str(context)]
        args += ["--vision", vision or "no"]
        if family in ("qwen", "coder"):
            args += ["--experimental-speed-projection", "off"]
        own = bool(s.own_families().get(family)) or family == "universal"
        for flag, v in (("--kv", kv), ("--gpu", gpu), ("--gpus", gpus), ("--low-ram", low_ram), ("--port", port),
                        ("--data-dir", str(target) if data_dir else None),
                        ("--models-dir", str(qwen4_base) if qwen4_base else None)):
            if own and flag in ("--kv", "--low-ram") and not ((md.get("gguf") or md.get("glimmer")) and flag == "--kv"):      # Flash-Next settings: Qwen3.6's engine path does not use them (setup would warn)
                continue
            if v is not None:
                args += [flag, str(v)]
        if gguf_dir:
            local = Path(os.path.expandvars(gguf_dir)).expanduser()
            is_model_file = local.is_file() and local.suffix.lower() in (".gguf", ".strata")
            if not local.is_absolute() or (not local.is_dir() and not is_model_file) or ".." in local.parts:
                raise ToolError("gguf_dir must be an existing absolute folder or .gguf/.strata file")
            args += ["--gguf-dir", str(local)]
            for role in ("shard1", "shard2", "mmproj", "mtp"):             # files strata_scan found by content, under names of the user's own
                one = (gguf_files or {}).get(role)
                if one:
                    f = Path(os.path.expandvars(str(one))).expanduser()
                    if not f.is_absolute() or ".." in f.parts or not f.is_file():
                        raise ToolError(f"gguf_files.{role} must be an existing absolute file")
                    args += ["--gguf-file", f"{role}={f}"]
            if prepared_beside:
                args += ["--prepared-beside-files"]
        run_id = None
        if custom_label is not None and gguf_dir and str(custom_label).strip():
            # the person's own files under a name of their own: setup writes a run config of its own (custom_models.py) and never the official one
            from strata_control import custom_models
            label = custom_models.clean_label(custom_label)
            args += ["--custom-label", label]
            used = {}
            for c in s.configs():
                cc = s.read_config(c)
                if custom_models.is_custom_cfg(cc):
                    used[c.stem[len("strata-"):].lower()] = cc.get("custom_source")
            try:
                run_id = custom_models.run_tag(family, label, str(local), used)
            except ValueError:
                raise ToolError("custom_label is for Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, HY-4 Flash and Inkling-2-Mini model files")
        if backend in ("cuda", "hip", "sycl"):
            args += ["--backend", backend]
        if drafter in ("mtp", "dflash2") and backend != "sycl" and (not md.get("hy4") or md.get("gguf")) and not md.get("inkling") and not md.get("ling32") and not md.get("nemochonk") and not md.get("qwen4") and not md.get("glimmer") and not md.get("universal"):
            args += ["--drafter", drafter]
        if mtp in ("on", "off") and (not md.get("hy4") or md.get("gguf")) and not md.get("inkling"):      # Ling-3.2-Air, NemoChonk & Glimmer too: --mtp on|off controls the draft sidecar
            args += ["--mtp", mtp]
        if tier in ("A", "B", "C") and md.get("ling32"):
            args += ["--tier", tier]
        if tier in ("A", "B", "C") and md.get("nemochonk"):
            args += ["--tier", tier]
        if md.get("nemochonk") and effort in ("off", "low", "high", "xhigh"):      # NemoChonk-Nano-95B-A7B: the model card's reasoning levels (setup.py --effort; off = none)
            args += ["--effort", effort]
        if md.get("glimmer") and effort in ("low", "medium", "high", "xhigh"):     # Meta Muse-Glimmer 1.5: 4 reasoning effort levels (default xhigh)
            args += ["--effort", effort]
        if md.get("qwen4"):                                     # Qwen4-35B-A3B: the PLE table and the thinking effort are its own settings (setup.py --ple, --effort)
            if ple in ("q4", "q8") and not md.get("format") == "gguf":
                args += ["--ple", ple]
            elif ple in ("default", "bf16") and md.get("format") == "gguf":       # the word table of a kquants build or GSQ-RCO-IQ3_S (setup keeps it in the run config: qwen4_ple)
                args += ["--ple", ple]
            if effort in ("off", "low", "high", "xhigh"):
                args += ["--effort", effort]
            if loop in ("on", "off"):
                args += ["--loop", loop]
        fit = None
        ram = hw.get("ram_gb")
        if ram is not None and md.get("multi_file"):
            fit = s.dsv41_words(hw, model)
        elif ram is not None and md.get("hy4"):
            row = s.hy4_fit_row(model, ram, s.engine_gpus(hw))
            fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" else "fits")
        elif ram is not None and md.get("inkling"):
            row = s.inkling_fit_row(model, ram, s.engine_gpus(hw))
            fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" else "fits")
        elif ram is not None:
            from strata_control import fit_label
            fit = fit_label.label(fit_label.files_gb(family, model, md), ram, fit_label.card_room_gb(s.engine_gpus(hw)))
            if md.get("hy4"):
                row = s.hy4_fit_row(model, ram, s.engine_gpus(hw))
                fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" else "fits")
            elif md.get("ling32"):
                row = s.ling32_fit_row(model, ram, s.engine_gpus(hw), context, vision != "no")
                fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" else "fits")
            elif md.get("nemochonk"):
                row = s.nemochonk_fit_row(model, ram, s.engine_gpus(hw), context, vision != "no", ram_available_gib=hw.get("ram_available_gb"))
                if row is not None and not row.get("shipped", True):
                    raise ToolError(row["backend_words"])
                fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" or not row["feasible"] else "fits")
            elif md.get("glimmer"):
                row = s.glimmer_fit_row(model, ram, s.engine_gpus(hw), context, vision != "no", kv)
                if row is not None and not row.get("shipped", True):
                    raise ToolError(row["backend_words"])
                fit = None if row is None else ("may run slower" if row["mode"] == "hybrid_cpu_ffn" or not row["feasible"] else "fits")
            elif md.get("dsv41"):
                row = s.dsv41_fit_row(model, ram, s.engine_gpus(hw), context, vision != "no")
                if row is not None and not row.get("shipped", True):
                    raise ToolError(row["backend_words"])
                fit = None if row is None else ("may run slower" if row["mode"] == "ssd_spill" or not row["feasible"] else "fits")
            elif md.get("qwen4"):
                row = s.qwen4_fit_row(model, ram, s.engine_gpus(hw), context, vision != "no", loop == "on", kv)
                fit = None if row is None else ("fits" if row["mode"] in ("resident", "unified") else "may run slower")
            elif md.get("inkling"):
                row = s.inkling_fit_row(model, ram, s.engine_gpus(hw))
                fit = None if row is None else ("may run slower" if row["mode"] == "cross_tier_ssd" else "fits")
        installed = (s.root / f"strata-{(run_id or tag).lower()}.json").exists()      # a custom build has its own run config
        here = None                                   # the page's "already on this computer": the files whole, by the pinned sizes (a local folder: not asked)
        if not gguf_dir and not arc and s.setup_module() is not None:
            try:
                here = files_here(s.setup_module(), family, model, target / "models", vision in ("yes", "gpu", "cpu"), backend=s.qwen4_backend(s.engine_gpus(hw)) if md.get("qwen4") else None)
            except Exception:                           # noqa: BLE001 - a hint for the page: never break the plan
                here = None
        download_gb = 0.0 if gguf_dir and family == "qwen36" else md["download_gb"]
        plan = {"title": f"{families[family]['title']} {model}", "family": family, "model": model,
                "context": context, "images": vision or "no", "download_gb": 0 if gguf_dir else download_gb, "install_names": md.get("qwen4_names"), "ple": ple,
                "qwen4_backend": s.qwen4_backend(s.engine_gpus(hw)) if md.get("qwen4") else None,
                "partly_downloaded": partly, "files_complete": here["complete"] if here else None,
                "download_left_gb": here["left_gb"] if here else None, "ram": fit, "data_folder": str(target), "model_folder": str(have_dir),
                "disk_free_gb": free,
                "disk_needed_gb": round(need), "disk_short": short, "already_installed": installed,
                "setup_command": ("START-HERE.bat " if WIN else "./setup.sh ") + " ".join(args),
                "takes": "about 20-90 minutes, mostly the download; the PC stays usable",
                "recommended_for_this_pc": rec if rec.get("model") else None}
        if gguf_dir:
            plan["model_folder"] = gguf_dir
            plan["reuse_local_files"] = True
            plan["takes"] = "Uses existing model files; preparation time depends on the model and disk."
        if run_id:
            plan["run_id"] = run_id
            plan["custom"] = True
        if installed:
            plan["note"] = ("this model is already installed: running setup again updates the engine and applies "
                            "the options (finished steps are skipped)")
        if families[family].get("license"):
            plan["license"] = families[family]["license"]
        if families[family].get("experimental") or md.get("experimental"):
            plan["experimental"] = True
        return plan, args

    def launch_install(self, plan: dict, args: list) -> dict:
        s = self.s
        try:                                              # the person's own files are recorded as theirs: they are never offered for deletion (strata_control/provenance.py)
            from strata_control import provenance
            for i, word in enumerate(args[:-1]):
                if word == "--gguf-dir":
                    provenance.record_user(args[i + 1], what="use model files I have")
                elif word == "--gguf-file":
                    provenance.record_user(args[i + 1].partition("=")[2], what="use model files I have")
        except Exception:                                 # noqa: BLE001 - a ledger that cannot be written never stops an install
            pass
        s.state_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"{int(time.time())}-{os.getpid()}"
        log_path = s.state_dir / "setup.log"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== strata-mcp: install {plan['title']} at {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        spec = {"job": job_id, "root": str(s.root), "src": str(s.src), "control": CONTROL,
                "python": s.run_python(), "base_python": sys.executable,
                "create_venv": s.python_override is None and not s.venv_python().exists(),
                "args": args, "result": str(s.state_dir / "install-result.json")}
        spec_path = s.state_dir / "install-job.json"
        spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
        s.save_state("install-result", None)
        s.save_state("install-stopped", None)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        p = spawn_detached([sys.executable, str(Path(__file__).resolve()), "--install-job", str(spec_path)],
                           s.root, log_path, env)
        s.children.append(p)
        time.sleep(0.2)
        ident = proc_identity(p.pid)
        if ident is None and p.poll() and s.state("install-result").get("job") != job_id:
            raise ToolError("setup did not start: " + " | ".join(read_tail(log_path, 5)))
        folder = plan.get("model_folder")
        files = []
        if s.setup_module() is not None and folder and not plan.get("reuse_local_files"):     # own GGUFs are not a catalog download
            files = expected_files(s.setup_module(), plan["family"], plan["model"], Path(folder).parent,
                                   plan.get("images") in ("yes", "gpu", "cpu"), names=plan.get("install_names"), ple=plan.get("ple"), backend=plan.get("qwen4_backend"))
        s.save_state("install", {"job": job_id, "pid": p.pid, "ident": ident, "log": str(log_path),
                                 "model": plan["model"], "family": plan["family"], "folder": folder, "files": files,
                                 "total_gb": plan.get("download_gb"), "run_id": plan.get("run_id"),
                                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": args})
        return {"summary": f"Install of {plan['title']} started in the background (about 20-90 minutes, mostly the "
                           f"{plan['download_gb']:.0f} GB download). Call strata_install again to see the progress; "
                           "when it is done, start it with strata_start.",
                "plan": plan, "log": str(log_path), "pid": p.pid}

    # ---- strata_start
    def strata_start(self, model=None, port=None, gpu=None, wait_seconds=50) -> dict:
        s = self.s
        with s.lock:
            job = s.install_job()
            if job and job["running"]:
                raise ToolError("an install is still running (strata_install shows its progress); start the model "
                                "when it is done")
            cfg_path = s.find_config(model)
            desc = s.describe_config(cfg_path)
            if not desc["ready"]:
                raise ToolError(f"{cfg_path.name} refers to missing files ({', '.join(desc['missing_files'])}): run "
                                "the install again (strata_install with confirm=true) to repair it")
            port = port or desc["port"] or DEFAULT_PORT
            tracked = s.tracked_server()
            if tracked and not tracked.get("ended"):
                info = s.probe(tracked["port"])
                return {"summary": f"Strata is already {'running' if info else 'loading'} ({tracked.get('model')}, "
                                   f"port {tracked['port']}, started by this MCP server)"
                                   + ("" if tracked.get("model") == desc["model"] else
                                      ": stop it first (strata_stop) to start another model"),
                        "server": info}
            info = s.probe(port, deep=False)
            if info and not info.get("other"):
                return {"summary": f"a Strata server already runs on port {port} ({info.get('model')}), started "
                                   "outside this MCP server; stop it (close its window) or use another port",
                        "server": info}
            if info or not port_free(port):
                raise ToolError(f"port {port} is used by another program; choose another port (port=...)")
            py = s.run_python()
            if not Path(py).exists():
                raise ToolError("Strata's Python environment (.venv) is missing: run the install again")
            cmd = [py, str(s.root / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
                   "--port", str(port)]
            if gpu is not None:
                cmd += ["--gpu", str(gpu)]
            log_path = s.state_dir / "server.log"
            s.state_dir.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n===== strata-mcp: start {desc['model']} on port {port} at "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            try:
                os.utime(cfg_path)                      # the most recently used model, as setup's start marks it
            except OSError:
                pass
            p = spawn_detached(cmd, s.root, log_path, env)
            s.children.append(p)
            time.sleep(0.1)
            ident = proc_identity(p.pid)
            s.save_state("server", {"pid": p.pid, "ident": ident, "port": port, "model": desc["model"],
                                    "config": cfg_path.name, "log": str(log_path),
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        return self.wait_ready(p, ident, port, desc, wait_seconds, log_path)

    def wait_ready(self, p, ident, port, desc, wait_seconds, log_path) -> dict:
        s = self.s
        end = time.time() + wait_seconds
        while True:
            if p.poll() is not None or not proc_alive(p.pid, ident):
                tail = read_tail(log_path, 15)
                end_group_leftovers(p.pid)
                s.save_state("server", None)
                raise ToolError(f"Strata stopped while starting (exit code {p.poll()}). Its last output:\n"
                                + "\n".join(tail))
            info = s.probe(port)
            if info and not info.get("other"):
                return {"summary": f"Strata is running: {info.get('model')} on http://127.0.0.1:{port}/v1 "
                                   "(OpenAI and Anthropic APIs; chat page at http://127.0.0.1:" + str(port) + "/)",
                        "server": {**info, "pid": p.pid}}
            if time.time() >= end:
                return {"summary": f"Strata is loading {desc['model']} (this takes 1-3 minutes; the PC may be slow "
                                   "meanwhile). Check with strata_status in a minute.",
                        "loading": {"pid": p.pid, "port": port,
                                    "last_log_line": (read_tail(log_path, 1) or [None])[-1]}}
            time.sleep(1.0)

    # ---- strata_stop
    def strata_stop(self, port=None, force=False) -> dict:
        s = self.s
        with s.lock:
            tracked = s.tracked_server()
            if tracked and tracked.get("ended"):
                s.save_state("server", None)
                tracked = None
            if tracked:
                port = tracked["port"]
                key = s.api_key_for(port)
                st, body = http_json(f"http://127.0.0.1:{port}/status", api_key=key, timeout=3)
                if st == 200 and isinstance(body, dict) and body.get("busy") and not force:
                    raise ToolError("a request is running on Strata right now; wait for it, or call strata_stop "
                                    "with force=true to stop anyway")
                st, body = http_json(f"http://127.0.0.1:{port}/unload", "POST", api_key=key, timeout=120)
                unloaded = (body or {}).get("status") if isinstance(body, dict) else None
                if st == 409 and not force:
                    raise ToolError("Strata is busy (a request is running or queued); call again with force=true "
                                    "to stop anyway")
                proc_terminate(tracked["pid"], tracked["ident"])   # POSIX: SIGTERM = the server's own Ctrl+C path
                clean = wait_gone(tracked["pid"], tracked["ident"], 30)
                if not clean:
                    proc_kill_tree(tracked["pid"], tracked["ident"])
                    wait_gone(tracked["pid"], tracked["ident"], 15)
                s.reap()
                gone = not proc_alive(tracked["pid"], tracked["ident"])
                if gone:
                    end_group_leftovers(tracked["pid"])
                    s.save_state("server", None)
                return {"summary": "Strata stopped" + ("" if gone else " - but its process still runs; see strata_logs")
                                   + (" (the engine unloaded itself first)" if unloaded == "unloaded" else ""),
                        "model": tracked.get("model"), "port": port, "engine_unloaded": unloaded,
                        "ended_cleanly": clean}
            for p in s.ports(port):
                info = s.probe(p, deep=False)
                if info and not info.get("other"):
                    key = s.api_key_for(p)
                    st, body = http_json(f"http://127.0.0.1:{p}/unload", "POST", api_key=key, timeout=120)
                    r = body.get("status") if isinstance(body, dict) else None
                    if st == 409:
                        raise ToolError("Strata is busy (a request is running); try again when it is done")
                    if st == 401:
                        raise ToolError("Strata (started outside this MCP server) wants an API key this folder's "
                                        "configs do not have; close its window to stop it")
                    return {"summary": f"Strata on port {p} was started outside this MCP server (its own window or a "
                                       f"service), so only its model was unloaded ({r}): its VRAM and RAM are free, "
                                       "but the server still listens and loads the model again on the next request. "
                                       "Close its window to end it completely.",
                            "port": p, "engine_unloaded": r}
            return {"summary": "Strata is not running"}

    # ---- strata_logs
    def strata_logs(self, source=None, model=None, lines=80) -> dict:
        s = self.s
        if source is None:
            job = s.install_job()
            source = "setup" if job and job["running"] else "server"
        if source == "setup":
            path = s.state_dir / "setup.log"
        elif source == "server":
            path = s.state_dir / "server.log"
        else:
            cfg = s.find_config(model or (s.state("server").get("model")))
            raw = s.read_config(cfg).get("log")
            if not raw:
                raise ToolError(f"{cfg.name} names no engine log")
            path = Path(raw)
            if not s.allowed(path):
                raise ToolError(f"{cfg.name}'s log {raw} is outside the Strata folder and its data folder: not shown")
        if not path.exists():
            return {"summary": f"no {source} log yet ({path})", "log": str(path), "lines": []}
        tail = read_tail(path, lines)
        return {"summary": f"last {len(tail)} lines of the {source} log", "log": str(path), "lines": tail}

    # ---- strata_benchmark
    def strata_benchmark(self, port=None, max_tokens=200) -> dict:
        s = self.s
        target = None
        for p in s.ports(port):
            info = s.probe(p, deep=False)
            if info and not info.get("other"):
                target = info
                break
        if target is None:
            raise ToolError("Strata is not running: start it first (strata_start)")
        p = target["port"]
        key = s.api_key_for(p)
        st, stat = http_json(f"http://127.0.0.1:{p}/status", api_key=key, timeout=3)
        if st == 200 and isinstance(stat, dict) and (stat.get("busy") or stat.get("queued")):
            raise ToolError("Strata is busy with a request; run the speed test when it is idle")
        body = {"model": target.get("model") or "strata", "max_tokens": max_tokens, "temperature": 0,
                "reasoning_effort": "none", "stream": False,
                "messages": [{"role": "user", "content": BENCH_PROMPT}]}
        t0 = time.time()
        st, r = http_json(f"http://127.0.0.1:{p}/v1/chat/completions", "POST", body, api_key=key, timeout=600)
        wall = time.time() - t0
        if st != 200 or not isinstance(r, dict):
            msg = (r or {}).get("error", {}).get("message") if isinstance(r, dict) else None
            raise ToolError(f"the request failed (HTTP {st}): {msg or 'no answer'}")
        usage, tm = r.get("usage") or {}, r.get("timings") or {}
        n = usage.get("completion_tokens") or tm.get("predicted_n") or 0
        out = {"model": r.get("model"), "port": p, "prompt_tokens": usage.get("prompt_tokens"),
               "output_tokens": n, "wall_s": round(wall, 2),
               "output_tok_s": round(tm["predicted_per_second"], 1) if tm.get("predicted_per_second") else None,
               "prompt_tok_s": round(tm["prompt_per_second"], 1) if tm.get("prompt_per_second") else None,
               "wall_tok_s": round(n / wall, 1) if wall > 0 and n else None,
               "finish_reason": ((r.get("choices") or [{}])[0]).get("finish_reason"),
               "settings": f"greedy (temperature 0), thinking off, max_tokens {max_tokens}, a fixed story prompt"}
        speed = out["output_tok_s"] or out["wall_tok_s"]
        out["summary"] = (f"{n} tokens at {speed} tokens/s" + (f" (prompt {out['prompt_tok_s']} tokens/s)"
                                                              if out["prompt_tok_s"] else "")
                          + f", {wall:.1f} s in total")
        out["note"] = ("output speed depends on the context length, the GPU's free VRAM and what else the PC does; "
                       "the first request after a start is slower")
        return out

    # ---- strata_connect_info
    def strata_connect_info(self, port=None) -> dict:
        s = self.s
        target = None
        for p in s.ports(port):
            info = s.probe(p, deep=False)
            if info and not info.get("other"):
                target = info
                break
        if port is None:
            cfgs = s.configs()
            port = target["port"] if target else (s.describe_config(cfgs[0])["port"] if cfgs else DEFAULT_PORT)
        model = (target or {}).get("model") or "strata"
        key_needed = (target or {}).get("api_key_required")
        if key_needed is None:
            key_needed = any(s.describe_config(c)["api_key_set"] for c in s.configs())
        key = "<your api_key from strata-<model>.json>" if key_needed else "none"
        base = f"http://127.0.0.1:{port}"
        return {
            "summary": (f"Strata {'runs' if target else 'will run'} at {base}: OpenAI base URL {base}/v1, Anthropic "
                        f"base URL {base}" + (" (an API key is required)" if key_needed else " (any API key works)")),
            "running": bool(target), "openai_base_url": f"{base}/v1", "anthropic_base_url": base,
            "anthropic_messages_endpoint": f"{base}/v1/messages", "chat_page": base + "/", "model": model,
            "api_key": ("required: the \"api_key\" value in the Strata folder's strata-<model>.json"
                        if key_needed else "not required (send any value)"),
            "examples": {
                "claude_code": {"env": {"ANTHROPIC_BASE_URL": base, "ANTHROPIC_AUTH_TOKEN": key,
                                        "ANTHROPIC_MODEL": "claude-sonnet-4-5"},
                                "note": "Claude Code needs a Claude model name it knows; Strata ignores the name"},
                "codex_cli": {"file": "~/.codex/config.toml",
                              "toml": f'model = "{model}"\nmodel_provider = "strata"\n\n[model_providers.strata]\n'
                                      f'name = "Strata"\nbase_url = "{base}/v1"\nwire_api = "chat"'},
                "openai_python": (f'from openai import OpenAI\nclient = OpenAI(base_url="{base}/v1", api_key="{key}")\n'
                                  f'r = client.chat.completions.create(model="{model}", messages=[{{"role": "user", '
                                  f'"content": "Hello!"}}])\nprint(r.choices[0].message.content)'),
                "curl": (f"curl {base}/v1/chat/completions -H \"Content-Type: application/json\" "
                         + (f"-H \"Authorization: Bearer {key}\" " if key_needed else "")
                         + f"-d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": "
                           "\"Hello!\"}]}'"),
                "openai_compatible_apps": {"base_url": f"{base}/v1", "api_key": key, "model": model,
                                           "apps": "Cursor (Settings > Models > OpenAI base URL override), "
                                                   "Continue, Open WebUI, LM Studio clients, aider "
                                                   f"(--openai-api-base {base}/v1)"}},
            "other_devices": "the server listens on this PC only; to reach it from your network, run setup with "
                             "--host 0.0.0.0 --api-key <secret> (docs/DETAILS.md, 'Using it')"}


# ------------------------------------------------------------------------------------------------ MCP over stdio
INSTRUCTIONS = ("Strata runs a large AI model (Qwen3.8-Flash-Next, a mixture of experts) locally on this PC's GPU and "
                "RAM, with an OpenAI- and Anthropic-compatible server on http://127.0.0.1:8080. Call strata_status "
                "first. To install: strata_install (it returns a plan; get the user's OK for the 58-111 GB download, "
                "then call it with confirm=true; it runs in the background - call it again for progress). Then "
                "strata_start, strata_stop, strata_logs for problems, strata_connect_info to point other apps at it.")


class McpServer:
    def __init__(self, strata: Strata, out=None):
        self.strata = strata
        self.tools = Tools(strata)
        self.out = out
        self.write_lock = threading.Lock()
        self.protocol = PROTOCOL

    def send(self, msg: dict) -> None:
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        with self.write_lock:
            self.out.write(data)
            self.out.flush()

    @staticmethod
    def result(rid, result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    @staticmethod
    def error(rid, code, message):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}

    def handle(self, msg) -> dict | None:
        """One JSON-RPC message -> its response (None for a notification or a response)."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return self.error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
        if "method" not in msg:
            return None                                 # a response to something we never ask: ignored
        method, rid, params = msg["method"], msg.get("id"), msg.get("params") or {}
        if "id" not in msg:
            return None                                 # notifications (initialized, cancelled ...): nothing to say
        if not isinstance(params, dict):
            return self.error(rid, -32602, "params must be an object")
        if method == "initialize":
            asked = str(params.get("protocolVersion") or PROTOCOL)
            self.protocol = asked if asked in PROTOCOLS else PROTOCOL
            return self.result(rid, {"protocolVersion": self.protocol,
                                     "capabilities": {"tools": {"listChanged": False}},
                                     "serverInfo": {"name": "strata", "title": "Strata", "version": VERSION},
                                     "instructions": INSTRUCTIONS})
        if method == "ping":
            return self.result(rid, {})
        if method == "tools/list":
            return self.result(rid, {"tools": self.tools.defs()})
        if method == "tools/call":
            name = params.get("name")
            try:
                res = self.tools.call(name, params.get("arguments"))
                return self.result(rid, self.content(res, error=False))
            except KeyError:
                return self.error(rid, -32602, f"unknown tool: {name}")
            except ToolError as e:
                return self.result(rid, self.content({"error": str(e)}, error=True))
            except Exception as e:                      # noqa: BLE001 - a bug must not end the server
                log("tool failed:\n" + traceback.format_exc())
                return self.result(rid, self.content({"error": f"internal error in {name}: {e}"}, error=True))
        if method in ("resources/list", "prompts/list"):
            return self.result(rid, {method.split("/")[0]: []})
        return self.error(rid, -32601, f"method not found: {method}")

    def content(self, res: dict, error: bool) -> dict:
        text = json.dumps(res, indent=1, ensure_ascii=False)
        out = {"content": [{"type": "text", "text": text}], "isError": error}
        if self.protocol >= "2025-06-18":
            out["structuredContent"] = res
        return out

    def serve(self, inp) -> None:
        """Read JSON-RPC lines until stdin closes; tool calls run in their own threads (a start waits for the model
        while pings and status calls are still answered)."""
        threads = []
        for raw in inp:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.send(self.error(None, -32700, "parse error"))
                continue
            batch = isinstance(msg, list)
            if batch or (isinstance(msg, dict) and msg.get("method") == "tools/call"):
                t = threading.Thread(target=self._run, args=(msg,), daemon=True)
                t.start()
                threads.append(t)
                threads = [x for x in threads if x.is_alive()]
            else:
                self._run(msg)
        for t in threads:
            t.join(timeout=5)

    def _run(self, msg) -> None:
        if isinstance(msg, list):
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            if out:
                data = (json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8")
                with self.write_lock:
                    self.out.write(data)
                    self.out.flush()
            return
        r = self.handle(msg)
        if r is not None:
            self.send(r)


# ------------------------------------------------------------------------------------------------ the install job
def install_job(spec_path: str) -> int:
    """The background half of strata_install (this file started again with --install-job): make .venv like
    START-HERE.bat / setup.sh do when it is missing, run setup, record its exit code."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    root = Path(spec["root"])
    result = Path(spec["result"])

    def record(**kw):
        try:
            old = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
        except (OSError, ValueError):
            old = {}
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps({**old, "job": spec["job"], **kw}, indent=1), encoding="utf-8")
        os.replace(tmp, result)

    py = Path(spec["python"])
    src = Path(spec.get("src") or root)
    try:
        if spec.get("create_venv"):
            venv = root / ".venv"
            if py.exists() and subprocess.run([str(py), "-m", "pip", "--version"], capture_output=True).returncode:
                print("strata-mcp: .venv has no pip (an earlier run stopped half-way): making it again", flush=True)
                shutil.rmtree(venv, ignore_errors=True)
            if not py.exists():
                print(f"strata-mcp: creating Strata's Python environment in {venv} ...", flush=True)
                r = subprocess.run([spec["base_python"], "-m", "venv", str(venv)])
                if r.returncode or not py.exists():
                    print("\n  [X]  could not create the Python environment (.venv)", flush=True)
                    print("       Linux: install python3-venv (sudo apt install python3-venv) or run ./setup.sh "
                          "once in a terminal", flush=True)
                    record(exit_code=1, ended=time.strftime("%Y-%m-%d %H:%M:%S"))
                    return 1
        cmd = [str(py), str(src / "setup.py"), *spec["args"]]
        print("strata-mcp: running " + " ".join(cmd), flush=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if spec.get("control"):                         # the app: the installer's own mode, writing to `root`
            env.update(STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(root), PYTHONNOUSERSITE="1")
            for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
                env.pop(key, None)
            # This job is the explicit install the user asked for (it downloads model files and the preparation sources). The
            # server that started it, and every start or serve, keep STRATA_NO_ACQUIRE; setup.py's CONTROL mode still runs
            # no pip, git, compiler or engine fetch.
            env.pop("STRATA_NO_ACQUIRE", None)
        p = subprocess.Popen(cmd, cwd=str(src if spec.get("control") else root), stdin=subprocess.DEVNULL, env=env)
        record(child_pid=p.pid, child_ident=proc_identity(p.pid))
        rc = p.wait()
    except Exception as e:                              # noqa: BLE001
        print(f"\n  [X]  strata-mcp could not run setup: {e}", flush=True)
        rc = 1
    print(f"strata-mcp: setup ended with exit code {rc}", flush=True)
    record(exit_code=rc, ended=time.strftime("%Y-%m-%d %H:%M:%S"))
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strata's MCP server (stdio): install, start, check and stop Strata "
                                             "from an AI assistant. See docs/MCP_SERVER.md.")
    ap.add_argument("--root", help="the Strata folder (default: the one this file is in)")
    ap.add_argument("--src", help="where setup.py, tools/ and serve/ are, when that is not the Strata folder (the app)")
    ap.add_argument("--install-job", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.install_job:
        return install_job(a.install_job)
    if sys.version_info < (3, 10):
        log("Python 3.10 or newer is needed")
        return 2
    root = Path(a.root).expanduser().resolve() if a.root else DEFAULT_ROOT
    src = Path(a.src).expanduser().resolve() if a.src else root
    if not (src / "setup.py").is_file() or not (src / "serve" / "server.py").is_file():
        log(f"{src} is not a Strata folder (no setup.py / serve/server.py)")
        return 2
    out = sys.stdout.buffer
    sys.stdout = sys.stderr                             # stray prints must never corrupt the protocol stream
    server = McpServer(Strata(root, src), out)
    log(f"ready (Strata folder {root})")
    try:
        server.serve(sys.stdin.buffer)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
