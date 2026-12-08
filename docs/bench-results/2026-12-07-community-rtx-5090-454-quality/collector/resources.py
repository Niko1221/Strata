"""One-second observations of an owned process tree and device-wide WSL GPU use."""
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

import psutil


def nvidia(pids):
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        result = subprocess.run([exe, "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        global_rows = [dict(zip(("index", "used_mib", "free_mib", "gpu_util_pct"),
                         (int(v.strip()) if v.strip().isdigit() else None for v in row.split(","))))
                for row in result.stdout.splitlines() if "," in row] or None
    except (OSError, subprocess.TimeoutExpired):
        global_rows = None
    try:
        apps = subprocess.run([exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=3)
        values = []
        unknown = False
        for line in apps.stdout.splitlines():
            parts = [w.strip() for w in line.split(",")]
            if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) not in pids:
                continue
            if parts[1].isdigit():
                values.append(int(parts[1]))
            else:
                unknown = True
        process_mib = sum(values) if values and not unknown and apps.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        process_mib = None
    return global_rows, process_mib


def nvml_sample(nvml, pids):
    rows = []
    values = []
    unknown = False
    try:
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            # v2 separates driver-reserved memory from the used value printed by nvidia-smi.
            memory = nvml.nvmlDeviceGetMemoryInfo(handle, version=nvml.nvmlMemory_v2)
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            rows.append(dict(index=index, used_mib=memory.used >> 20, free_mib=memory.free >> 20, gpu_util_pct=util.gpu))
            for proc in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if proc.pid in pids:
                    if proc.usedGpuMemory is None:
                        unknown = True
                    else:
                        values.append(proc.usedGpuMemory >> 20)
    except (nvml.NVMLError, AttributeError, TypeError, OSError):
        return nvidia(pids)
    return rows or None, sum(values) if values and not unknown else None


@contextmanager
def gpu_reader():
    try:
        import pynvml
        init = pynvml.nvmlInit
        shutdown = pynvml.nvmlShutdown
        nvml_error = pynvml.NVMLError
    except (ImportError, AttributeError):
        yield nvidia
        return
    try:
        init()
    except (nvml_error, OSError):
        yield nvidia
        return
    try:
        yield partial(nvml_sample, pynvml)
    finally:
        shutdown()


def sample(pid, read_gpu=nvidia):
    rss = pinned = 0
    pids = set()
    try:
        root = psutil.Process(pid)
        for proc in [root, *root.children(recursive=True)]:
            try:
                status = Path(f"/proc/{proc.pid}/status").read_text()
                rss += proc.memory_info().rss
                pinned += next((int(v.split()[1]) * 1024 for v in status.splitlines() if v.startswith("VmPin:")), 0)
                pids.add(proc.pid)
            except (OSError, psutil.Error):
                pass
    except psutil.Error:
        pass
    gpus, process_mib = read_gpu(pids)
    return {"epoch_s": time.time(), "tree_rss_bytes": rss if pids else None,
            "tree_vmpin_bytes": pinned if pids else None, "processes": len(pids), "tree_gpu_used_mib": process_mib,
            "host_available_bytes": psutil.virtual_memory().available, "gpus_global": gpus}


class Monitor:
    def __init__(self, directory, pid):
        self.directory = directory
        self.pid = pid
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.peaks = {"tree_rss_bytes": None, "tree_vmpin_bytes": None, "gpu_global_used_mib": None, "tree_gpu_used_mib": None}

    def __enter__(self):
        self.thread.start()
        return self

    def run(self):
        with gpu_reader() as read_gpu, (self.directory / "resources.jsonl").open("w") as f:
            while True:
                row = sample(self.pid, read_gpu)
                f.write(json.dumps(row) + "\n")
                f.flush()
                values = dict(tree_rss_bytes=row["tree_rss_bytes"], tree_gpu_used_mib=row["tree_gpu_used_mib"], tree_vmpin_bytes=row["tree_vmpin_bytes"],
                              gpu_global_used_mib=max((g["used_mib"] for g in row["gpus_global"] or []
                                                       if g["used_mib"] is not None), default=None))
                for k, v in values.items():
                    if v is not None:
                        old = self.peaks[k]
                        self.peaks[k] = v if old is None else max(old, v)
                if self.stop.wait(1):
                    break

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        (self.directory / "sampled-peaks.json").write_text(json.dumps(self.peaks, indent=2) + "\n")
