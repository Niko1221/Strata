"""Reach the server: run commands over the system `ssh` (macOS, Windows 10+, Linux), forward the API port, sample
GPU telemetry. A profile whose "ssh" is null runs everything on this computer instead."""
from __future__ import annotations

import os
import shlex
import shutil
import socket
import subprocess
import threading
import time

GPU_FIELDS = ["index", "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu",
              "clocks.sm", "pcie.link.gen.current", "pcie.link.width.current"]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

INFO_SCRIPT = r"""
echo '@@gpus'; nvidia-smi --query-gpu=index,name,memory.total,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.max,vbios_version --format=csv,noheader 2>&1
echo '@@topo'; nvidia-smi topo -m 2>&1 | head -20
echo '@@cuda'; nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1
echo '@@cpu'; (lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//') || sysctl -n machdep.cpu.brand_string
echo '@@cores'; nproc 2>/dev/null
echo '@@mem'; grep MemTotal /proc/meminfo 2>/dev/null
echo '@@os'; (lsb_release -ds 2>/dev/null || grep PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '"')
echo '@@kernel'; uname -r
echo '@@board'; cat /sys/devices/virtual/dmi/id/board_name 2>/dev/null
echo '@@disk'; lsblk -d -o NAME,MODEL,SIZE,ROTA 2>/dev/null | grep -v '^loop'
echo '@@vllm'; (python3 -c 'import vllm;print(vllm.__version__)' 2>/dev/null || vllm --version 2>/dev/null) | tail -1
echo '@@strata'; strata --version 2>/dev/null | head -1
"""


class RemoteError(RuntimeError):
    pass


class Remote:
    def __init__(self, ssh: dict | None):
        self.ssh = ssh or None
        self.local = self.ssh is None
        if not self.local and not shutil.which("ssh"):
            raise RemoteError("the ssh command is missing; on Windows add the optional feature 'OpenSSH Client'")

    # ---- commands -------------------------------------------------------------------------------
    def base(self, extra: list[str] | None = None) -> list[str]:
        s = self.ssh
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ConnectTimeout=15"]
        if s.get("port"):
            cmd += ["-p", str(s["port"])]
        if s.get("identity"):
            cmd += ["-i", os.path.expanduser(s["identity"])]
        cmd += list(s.get("options") or []) + list(extra or [])
        cmd.append(f"{s['user']}@{s['host']}" if s.get("user") else s["host"])
        return cmd

    def argv(self, command: str, login: bool = True) -> list[str]:
        """A login shell so that PATH holds ~/.local/bin and the venv tools set up in .profile."""
        if self.local:
            if os.name == "nt":
                return ["cmd", "/c", command]
            return ["bash", "-lc", command] if login else ["sh", "-c", command]
        return self.base() + [f"bash -lc {shlex.quote(command)}" if login else command]

    def run(self, command: str, timeout: float = 60, login: bool = True) -> tuple[int, str, str]:
        try:
            p = subprocess.run(self.argv(command, login), capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {timeout:.0f} s"
        except FileNotFoundError as e:
            return 127, "", str(e)
        return p.returncode, p.stdout, p.stderr

    def start_detached(self, command: str, log_name: str) -> tuple[int, str, str]:
        """Start a server command so that it outlives this SSH call; its output goes to ~/rigbench-logs/."""
        if self.local and os.name == "nt":
            subprocess.Popen(["cmd", "/c", command], creationflags=NO_WINDOW | getattr(subprocess, "DETACHED_PROCESS", 0))
            return 0, "", ""
        log = f"$HOME/rigbench-logs/{log_name}.log"
        wrapped = (f"mkdir -p $HOME/rigbench-logs && nohup setsid bash -lc {shlex.quote(command)} "
                   f"> {log} 2>&1 < /dev/null & sleep 2; echo started; tail -5 {log}")
        return self.run(wrapped, timeout=120)

    def info(self) -> dict:
        rc, out, err = self.run(INFO_SCRIPT, timeout=60)
        sections, cur = {}, None
        for line in out.splitlines():
            if line.startswith("@@"):
                cur = line[2:].strip()
                sections[cur] = []
            elif cur:
                sections[cur].append(line.rstrip())
        info = {k: "\n".join(v).strip() for k, v in sections.items()}
        gpus = []
        for line in info.get("gpus", "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7 and parts[0].isdigit():
                gpus.append({"index": int(parts[0]), "name": parts[1], "memory_total": parts[2], "driver": parts[3],
                             "power_limit": parts[4], "pcie_gen_max": parts[5], "pcie_width_max": parts[6]})
        info["gpu_list"] = gpus
        if "mem" in info:
            try:
                info["ram_gib"] = round(int(info["mem"].split()[1]) / 1048576, 1)
            except (IndexError, ValueError):
                pass
        if rc not in (0, 1) and not out:
            info["error"] = err.strip()[-400:]
        return info

    def gpu_snapshot(self) -> list[dict]:
        """One nvidia-smi reading of every GPU, for the app's sidebar."""
        rc, out, _ = self.run("nvidia-smi --query-gpu=" + ",".join(GPU_FIELDS) + " --format=csv,noheader,nounits",
                              timeout=20, login=False)
        rows = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) != len(GPU_FIELDS) or not p[0].isdigit():
                continue
            num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
            rows.append({"index": int(p[0]), "name": p[1], "util": num(p[2]), "mem_used": num(p[3]),
                         "mem_total": num(p[4]), "power": num(p[5]), "temp": num(p[6]),
                         "pcie_gen": num(p[8]), "pcie_width": num(p[9])})
        return rows

    # ---- API port -------------------------------------------------------------------------------
    def tunnel(self, remote_port: int, remote_host: str = "127.0.0.1") -> "Tunnel":
        return Tunnel(self, remote_port, remote_host)

    # ---- telemetry ------------------------------------------------------------------------------
    def telemetry(self) -> "Telemetry":
        return Telemetry(self)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Tunnel:
    """ssh -L to the server's API port. On a local profile it just points at the port."""

    def __init__(self, remote: Remote, remote_port: int, remote_host: str):
        self.remote, self.remote_port, self.remote_host = remote, int(remote_port), remote_host
        self.proc = None
        self.port = self.remote_port if remote.local else free_port()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        if self.remote.local:
            return self
        argv = self.remote.base(["-N", "-o", "ExitOnForwardFailure=yes",
                                 "-L", f"127.0.0.1:{self.port}:{self.remote_host}:{self.remote_port}"])
        self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", "replace")
                raise RemoteError(f"the SSH tunnel stopped: {err.strip()[-400:]}")
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return self
            except OSError:
                time.sleep(0.3)
        self.close()
        raise RemoteError("the SSH tunnel did not open within 30 s")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __exit__(self, *_):
        self.close()


class Telemetry:
    """One long-lived `nvidia-smi -lms 1000` and one `vmstat 1` on the server; samples carry local monotonic times."""

    def __init__(self, remote: Remote):
        self.remote = remote
        self.t0 = time.time()
        self.gpu: list[dict] = []
        self.host: list[dict] = []
        self.marks: list[dict] = []
        self.procs: list[subprocess.Popen] = []
        self.lock = threading.Lock()

    def mark(self, label: str):
        with self.lock:
            self.marks.append({"t": round(time.time() - self.t0, 2), "label": label})

    def _spawn(self, command: str, parse):
        try:
            p = subprocess.Popen(self.remote.argv(command, login=False), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                 creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
        except OSError:
            return
        self.procs.append(p)

        def read():
            for line in p.stdout:
                try:
                    parse(line.strip())
                except (ValueError, IndexError):
                    pass

        threading.Thread(target=read, daemon=True).start()

    def _gpu_line(self, line: str):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != len(GPU_FIELDS) or not parts[0].isdigit():
            return
        num = lambda v: float(v) if v not in ("[N/A]", "N/A", "[Not Supported]", "") else None
        row = {"t": round(time.time() - self.t0, 2), "gpu": int(parts[0]), "util": num(parts[2]),
               "mem_used": num(parts[3]), "mem_total": num(parts[4]), "power": num(parts[5]),
               "temp": num(parts[6]), "sm_clock": num(parts[7]), "pcie_gen": num(parts[8]), "pcie_width": num(parts[9])}
        with self.lock:
            self.gpu.append(row)

    def _vmstat_line(self, line: str):
        f = line.split()
        if len(f) < 16 or not f[0].isdigit():
            return
        # procs r b | memory swpd free buff cache | swap si so | io bi bo | system in cs | cpu us sy id wa st
        row = {"t": round(time.time() - self.t0, 2), "free_mib": int(f[3]), "cache_mib": int(f[5]),
               "disk_read_mib_s": round(int(f[8]) / 1024, 1), "cpu_busy": 100 - int(f[14])}
        with self.lock:
            self.host.append(row)

    def __enter__(self):
        self.t0 = time.time()
        self._spawn("nvidia-smi --query-gpu=" + ",".join(GPU_FIELDS) + " --format=csv,noheader,nounits -lms 1000",
                    self._gpu_line)
        if not (self.remote.local and os.name == "nt"):
            self._spawn("vmstat -n -S M 1", self._vmstat_line)
        return self

    def __exit__(self, *_):
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()

    def data(self) -> dict:
        with self.lock:
            return {"gpu": list(self.gpu), "host": list(self.host), "marks": list(self.marks)}
