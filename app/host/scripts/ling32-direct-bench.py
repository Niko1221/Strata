"""Start serve/server.py from the saved run config of the installed Ling model, as `strata launch` does (no host, no Control sandbox beyond the pinned folders), and measure decode speed.
usage: python ling32-direct-bench.py <worktree> <run-config.json> [--mtp-off] [--engine-log FILE]
The run config is the one setup.py wrote (the same file the app's host loads from); a copy with a free port, no API key and the sandbox's folders is made here."""
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WT = Path(sys.argv[1]).resolve()
cfg = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
mtp_off = "--mtp-off" in sys.argv
TERMINAL = WT / "terminal"
spec = importlib.util.spec_from_file_location("ling32_bench_common", WT / "app" / "host" / "scripts" / "ling32-bench-common.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
if mtp_off:
    cfg.pop("ling32_mtp", None)
cfg.update({"host": "127.0.0.1", "port": port, "open_browser": False})
cfg.pop("api_key", None)
work = Path(os.environ["STRATA_HOME"]) / "direct-bench"
work.mkdir(parents=True, exist_ok=True)
cfg_path = work / "run.json"
cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
env = dict(os.environ)
env["PYTHONPATH"] = str(TERMINAL)
log = open(work / "serve.log", "w")
proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(port), "--no-api-key"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            if proc.poll() is not None:
                print("serve exited early", proc.returncode, (work / "serve.log").read_text(errors="replace")[-1500:], flush=True)
                sys.exit(1)
            time.sleep(2)
    print(f"DIRECT serve healthy after {time.time()-t0:.0f}s (port {port}, mtp {'off' if mtp_off else 'on'})", flush=True)
    time.sleep(3)
    common.bench(port, None, "direct-mtp-off" if mtp_off else "direct")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()
    txt = (work / "serve.log").read_text(errors="replace")
    keep = [l for l in txt.splitlines() if any(k in l for k in ("tier", "pinned", "lookahead", "ready in", "speculative", "INFO", "READY", "chunk", "slots", "GPU memory"))]
    print("ENGINE-LINES\n" + "\n".join(l[:240] for l in keep[:25]), flush=True)
