"""``strata topo [--json]``: what the GPUs in this machine look like and how fast data moves between them, as the engine measures it.

Runs the engine's ``strata-topo`` (engine/src/mgpu, PLAN-MULTIGPU.md part (a)): per card the compute capability, SMs, clock, VRAM, PCIe link and measured copy and memory
bandwidth; per pair of cards the path (peer-to-peer or through host memory), the measured bandwidth and latency, and whether a direct copy carried the data exactly.
It reads and measures only: a few hundred MiB of buffers while it runs, nothing written, no setting changed, no model loaded.  Other commands do not call it yet.

``--json`` prints the topology as JSON (schema_version 1, the same object the engine writes, plus ``"ok": true``).  Without it a table is printed.
``--exe`` names the program; without it the engine package's folder, ``$STRATA_TOPO_EXE`` and a source checkout's engine/ are tried.  An engine package built
before this command existed has no ``strata-topo``: that is said in a sentence, nothing is downloaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

EXE_NAME = "strata-topo.exe" if os.name == "nt" else "strata-topo"


def add_parser(sp) -> None:
    p = sp.add_parser("topo", help="the GPUs and the links between them, measured (PCIe, peer-to-peer, bandwidth, latency); changes nothing")
    p.add_argument("--json", action="store_true", help="print the topology as JSON (schema_version 1)")
    p.add_argument("--output", choices=("human", "json"), default=None, help="same as --json when it says json")
    p.add_argument("--exe", metavar="PATH", help="the strata-topo program (default: the engine package's, $STRATA_TOPO_EXE, a source checkout's engine/)")
    p.add_argument("--no-measure", action="store_true", help="only what the driver and the OS say: no copies, no kernels")
    p.add_argument("--no-p2p", action="store_true", help="never enable peer access while measuring (also STRATA_PEER_NO_P2P=1)")
    p.add_argument("--devices", metavar="0,1", help="probe only these GPU numbers")
    p.add_argument("--timeout", type=float, default=180.0, metavar="SECONDS", help="give up on the probe after this long (default 180)")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def candidates(explicit: str | None = None) -> list[Path]:
    """Where strata-topo may be, most specific first.  Nothing here starts or downloads anything."""
    found: list[Path] = []
    if explicit:
        return [Path(explicit)]
    env = os.environ.get("STRATA_TOPO_EXE")
    if env:
        found.append(Path(env))
    try:
        from strata_control import engine_component as EC
        comp = EC.resolve(full=False)
        found.append(Path(comp.root) / EXE_NAME)
    except Exception:                                   # noqa: BLE001 - no component folder, a damaged one, no GPU tool: the other places
        pass
    root = _repo_root()
    found += [root / "engine" / EXE_NAME, root / "engine" / "build" / EXE_NAME]
    return found


def find_exe(explicit: str | None = None) -> Path | None:
    for c in candidates(explicit):
        if c.is_file():
            return c
    return None


def run_probe(exe: Path, args: list[str], timeout: float) -> tuple[int, str, str]:
    from strata_control.childenv import quiet_crash_env
    done = subprocess.run([str(exe), *args], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(exe.parent), env=quiet_crash_env(dict(os.environ)),
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return done.returncode, done.stdout, done.stderr


def run(a) -> int:
    machine = bool(a.json) or a.output == "json"

    def fail(code: str, message: str) -> int:
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": message}}, ensure_ascii=False))
        else:
            print(f"strata: {message}", file=sys.stderr)
        return 5

    exe = find_exe(a.exe)
    if exe is None:
        where = a.exe or "the engine package, $STRATA_TOPO_EXE or a source checkout's engine/"
        return fail("topo_unavailable", f"There is no strata-topo program in {where}. An engine package made before this command existed does not have one; "
                                        "update the engine, or build it from a source checkout (cmake target strata-topo).")
    args: list[str] = []
    if machine:
        args.append("--json")
    if a.no_measure:
        args.append("--no-measure")
    if a.no_p2p:
        args.append("--no-p2p")
    if a.devices:
        args += ["--devices", a.devices]
    try:
        code, out, err = run_probe(exe, args, a.timeout)
    except subprocess.TimeoutExpired:
        return fail("topo_timeout", f"The topology probe did not finish in {a.timeout:.0f} seconds and was stopped.")
    except OSError as exc:
        return fail("topo_failed", f"The topology probe could not be started ({type(exc).__name__}: {exc.strerror or exc}).")
    if code not in (0, 3):                              # 3 = the runtime has no GPU: a valid (empty) answer
        tail = " ".join(err.strip().splitlines()[-2:]) if err.strip() else f"exit code {code}"
        return fail("topo_failed", f"The topology probe failed: {tail}")
    if err.strip():
        print(err.rstrip(), file=sys.stderr)
    if not machine:
        sys.stdout.write(out)
        return 0
    try:
        data = json.loads(out)
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("devices"), list):
            raise ValueError("not a version 1 topology")
    except ValueError as exc:
        return fail("topo_bad_output", f"The topology probe printed something that is not a topology ({exc}).")
    data["ok"] = True
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return 0
