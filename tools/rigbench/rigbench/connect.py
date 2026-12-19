"""Connecting a server: check that RigBench can sign in, read what the machine is, find the programs that serve
models, suggest where copied models should go, and (optionally) set up key sign-in with the password once."""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys

from . import vault
from .remote import NO_WINDOW, Remote, RemoteError

DETECT = r"""
echo '@@host'; hostname 2>/dev/null
echo '@@os'; (lsb_release -ds 2>/dev/null || grep PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '"')
echo '@@cpu'; lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//'
echo '@@ram'; grep MemTotal /proc/meminfo 2>/dev/null | awk '{print $2}'
echo '@@gpus'; nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits 2>/dev/null
echo '@@home'; echo "$HOME"
echo '@@vllm'; for p in "$(command -v vllm 2>/dev/null)" "$HOME"/*/bin/vllm "$HOME"/.*/bin/vllm "$HOME"/*/*/bin/vllm "$HOME"/miniconda3/envs/*/bin/vllm "$HOME"/anaconda3/envs/*/bin/vllm /opt/*/bin/vllm; do [ -n "$p" ] && [ -x "$p" ] && echo "$p"; done 2>/dev/null | head -3
echo '@@llama'; for p in "$(command -v llama-server 2>/dev/null)" "$HOME"/llama.cpp/build/bin/llama-server "$HOME"/*/llama.cpp/build/bin/llama-server "$HOME"/*/build/bin/llama-server /usr/local/bin/llama-server; do [ -n "$p" ] && [ -x "$p" ] && echo "$p"; done 2>/dev/null | head -3
echo '@@strata'; for p in "$(command -v strata 2>/dev/null)" "$HOME"/.local/bin/strata; do [ -n "$p" ] && [ -x "$p" ] && echo "$p"; done 2>/dev/null | head -1
echo '@@disks'; df -Pk -x tmpfs -x devtmpfs -x squashfs -x overlay -x efivarfs 2>/dev/null | tail -n +2
"""

PROBLEMS = [
    ("Permission denied", "signin", "The server did not accept the sign-in. Check the user name and the password or key."),
    ("Too many authentication failures", "signin", "The server refused after too many sign-in attempts. Choose the key "
                                                     "file to use, or sign in with the password."),
    ("Could not resolve hostname", "address", "This address was not found. Check the spelling, or use the server's "
                                              "IP address, for example 192.168.1.50."),
    ("Name or service not known", "address", "This address was not found. Check the spelling, or use the IP address."),
    ("nodename nor servname", "address", "This address was not found. Check the spelling, or use the IP address."),
    ("Connection refused", "unreachable", "The server answered but does not accept SSH on this port. Is the SSH server "
                                          "(openssh-server) running, and is the port right?"),
    ("timed out", "unreachable", "No answer from this address. Is the server on, and on the same network as this computer?"),
    ("No route to host", "unreachable", "No route to this address. Is the server on, and on the same network?"),
    ("Network is unreachable", "unreachable", "This computer has no network path to that address."),
    ("REMOTE HOST IDENTIFICATION HAS CHANGED", "hostkey",
     "The server's identity changed since the last connection. If you reinstalled the server, remove its old entry "
     "from ~/.ssh/known_hosts; otherwise do not connect."),
    ("Host key verification failed", "hostkey", "The server's identity could not be confirmed (see ~/.ssh/known_hosts)."),
    ("passphrase", "passphrase", "The key file needs its passphrase."),
    ("Load key", "key", "The key file could not be read. Check the path."),
    ("no password saved", "password", "Enter the server's password."),
]


def explain(err: str) -> tuple[str, str]:
    for needle, stage, text in PROBLEMS:
        if needle.lower() in err.lower():
            return stage, text
    return "other", "Could not connect: " + (err.strip().splitlines() or ["no answer"])[-1][:240]


def sections(out: str) -> dict:
    cur, res = None, {}
    for line in out.splitlines():
        if line.startswith("@@"):
            cur = line[2:].strip()
            res[cur] = []
        elif cur and line.strip():
            res[cur].append(line.strip())
    return res


def disks(lines: list[str], home: str) -> list[dict]:
    out = []
    for line in lines:
        f = line.split()
        if len(f) < 6 or not f[1].isdigit():
            continue
        mount = " ".join(f[5:])
        if mount.startswith(("/boot", "/snap", "/run", "/dev", "/sys", "/proc")) or int(f[1]) < 8 * 1024 * 1024:
            continue
        out.append({"device": f[0], "mount": mount, "size_gb": round(int(f[1]) / 1048576), "free_gb": round(int(f[3]) / 1048576),
                    "nvme": "nvme" in f[0], "home": bool(home) and (home == mount or home.startswith(mount.rstrip("/") + "/"))})
    return sorted(out, key=lambda d: -d["free_gb"])


def suggest_store(ds: list[dict]) -> str:
    if not ds:
        return "~/models"
    # most free space, NVMe first; the home folder's drive gives ~/models
    best = sorted(ds, key=lambda d: (not d["nvme"], -d["free_gb"]))[0]
    homes = [d for d in ds if d["home"]]
    if homes and (homes[-1] is best or homes[-1]["mount"] == best["mount"]):
        return "~/models"
    if best["mount"] == "/":
        return "~/models"
    return best["mount"].rstrip("/") + "/models"


def test(ssh: dict) -> dict:
    """Sign in and read the machine. Never raises: problems come back as {"ok": False, "stage", "message"}."""
    try:
        r = Remote(ssh)
    except RemoteError as e:
        return {"ok": False, "stage": "setup", "message": str(e)}
    if r.missing_secret:
        return {"ok": False, "stage": "password", "message": "Enter the server's password."}
    rc, out, err = r.run(DETECT, timeout=60)
    if "@@host" not in out:
        stage, msg = explain(err or out)
        return {"ok": False, "stage": stage, "message": msg, "detail": (err or out).strip()[-600:]}
    s = sections(out)
    home = (s.get("home") or [""])[0]
    gpus = []
    for line in s.get("gpus", []):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and p[0].isdigit():
            gpus.append({"index": int(p[0]), "name": p[1], "memory_gb": round(float(p[2]) / 1024, 1) if p[2].replace(".", "").isdigit() else None,
                         "pcie": f"PCIe {p[3]} x{p[4]}" if p[3].isdigit() else ""})
    ds = disks(s.get("disks", []), home)
    try:
        ram = round(int(s["ram"][0]) / 1048576)
    except (KeyError, IndexError, ValueError):
        ram = None
    return {"ok": True, "hostname": (s.get("host") or [""])[0], "os": (s.get("os") or [""])[0],
            "cpu": (s.get("cpu") or [""])[0], "ram_gb": ram, "gpus": gpus, "home": home, "disks": ds,
            "store": suggest_store(ds),
            "programs": {"vllm": (s.get("vllm") or [None])[0], "llama.cpp": (s.get("llama") or [None])[0],
                         "strata": (s.get("strata") or [None])[0]}}


def describe(info: dict) -> str:
    gpus = info.get("gpus") or []
    names = {}
    for g in gpus:
        n = g["name"].replace("NVIDIA ", "").replace("GeForce ", "")
        names[n] = names.get(n, 0) + 1
    parts = [f"{c}x {n}" if c > 1 else n for n, c in names.items()]
    if info.get("cpu"):
        parts.append(re.sub(r"\s+\d+-Core Processor$", "", info["cpu"]))
    if info.get("ram_gb"):
        parts.append(f"{info['ram_gb']} GB RAM")
    return ", ".join(parts)


def programs(info: dict) -> dict:
    """Server entries for the programs that were found, with their full paths and both GPUs in use."""
    n = len(info.get("gpus") or []) or 1
    found, out = info.get("programs") or {}, {}
    if found.get("vllm"):
        out["vLLM"] = {"engine": "vllm", "port": 8000, "ready_timeout": 1800, "stop": "pkill -f '[v]llm serve'",
                       "start": f"{shlex.quote(found['vllm'])} serve {{model}} --port {{port}} --max-model-len 32768"
                                + (f" --tensor-parallel-size {n}" if n > 1 else "")}
    if found.get("llama.cpp"):
        out["llama.cpp"] = {"engine": "llama.cpp", "port": 8081, "ready_timeout": 900, "stop": "pkill -f '[l]lama-server'",
                            "start": f"{shlex.quote(found['llama.cpp'])} -m {{model}} --port {{port}} -ngl 999 -c 32768"
                                     + (" --split-mode layer" if n > 1 else "")}
    if found.get("strata"):
        gpus = ",".join(str(i) for i in range(n))
        out["Strata"] = {"engine": "strata", "port": 8080, "ready_timeout": 1800,
                         "stop": f"{shlex.quote(found['strata'])} launch --stop",
                         "start": f"{shlex.quote(found['strata'])} launch --model-path {{model}} --gpu {gpus} "
                                  f"--port {{port}} --yes --no-tui"}
    if not out:
        out["Already running"] = {"engine": "other", "port": 8000, "start": None, "stop": None}
    return out


# ---------------------------------------------------------------------------------------------- key sign-in
def key_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".ssh", "rigbench_ed25519")


def ensure_key() -> str:
    path = key_path()
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        p = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "rigbench", "-f", path],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=60)
        if p.returncode != 0:
            raise RemoteError(f"could not make a key: {p.stderr.strip()[-200:]}")
    return path


def install_key(ssh: dict, password: str) -> dict:
    """Sign in once with the password, add this computer's RigBench key to the server, and return the new
    connection settings (key sign-in). The password is not kept."""
    path = ensure_key()
    with open(path + ".pub", encoding="utf-8") as f:
        pub = f.read().strip()
    pw_ssh = {**ssh, "auth": "password", "identity": None}
    vault.put(pw_ssh, password, remember=False)
    try:
        q = shlex.quote(pub)
        rc, out, err = Remote(pw_ssh).run(
            "umask 077; mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && "
            f"(grep -qxF {q} ~/.ssh/authorized_keys || echo {q} >> ~/.ssh/authorized_keys) && echo added",
            timeout=60, login=False)
    finally:
        vault.forget(pw_ssh)
    if "added" not in out:
        stage, msg = explain(err or out)
        raise RemoteError(msg)
    return {k: v for k, v in ssh.items() if k not in ("auth", "identity")} | {"auth": "key", "identity": path}


def askpass_main() -> bool:
    """Inside the desktop app ssh runs the app itself as its askpass program; answer and exit."""
    if os.environ.get("RIGBENCH_ASKPASS") == "1" and "RIGBENCH_PW" in os.environ:
        sys.stdout.write(os.environ["RIGBENCH_PW"] + "\n")
        sys.stdout.flush()
        return True
    return False
