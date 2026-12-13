"""Replay the two-card CUDA router and combine matrix, or validate its JSON offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

CARDS = {"86": "NVIDIA GeForce RTX 3080", "120": "NVIDIA GeForce RTX 5060 Ti"}
ARMS = ("stock", "plain", "alpha")


def cases():
    for cc in CARDS:
        for arm in ARMS:
            yield "router", cc, arm, None
        for arm in ("plain", "alpha"):
            for dispatch in ("0", "1"):
                yield "combine", cc, arm, dispatch


def key(kind, cc, arm):
    return f"router-{cc}-{arm}" if kind == "router" else f"combine-{arm}"


def expected(kind, cc, arm, dispatch):
    if kind == "router":
        return f"{arm}: prefill, window and decode passed\n"
    return f"PASS {CARDS[cc]} cc={cc} NV8211={dispatch} K=16 cases=34 rejected_K17=5 guards=ok\n"


def check(row, case, hashes):
    kind, cc, arm, dispatch = case
    identity = (row["probe"], row["cc"], row["arm"], row["dispatch"])
    if identity != case or row["device"] != CARDS[cc]:
        raise ValueError(f"Wrong probe or GPU: {identity}")
    if row["sha256"] != hashes[key(kind, cc, arm)]:
        raise ValueError(f"Wrong executable: {case}")
    if (type(row["exit"]) is not int or row["exit"] != 0 or row["stderr"] != ""
            or row["stdout"] != expected(*case)):
        raise ValueError(f"Probe did not pass: {row}")


def validate(receipt):
    hashes = receipt["executables"]
    if set(hashes) != {key(kind, cc, arm) for kind, cc, arm, _ in cases()}:
        raise ValueError("Wrong binary inventory")
    if len(set(hashes.values())) != 8 or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes.values()):
        raise ValueError("Expected eight distinct SHA-256 digests")
    for row, case in zip(receipt["runs"], cases(), strict=True):
        check(row, case, hashes)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gpu_table():
    args = ["nvidia-smi", "--query-gpu=name,uuid,compute_cap,driver_version,memory.free",
            "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(args, text=True, timeout=12).splitlines()
    table = {}
    for cc, name in CARDS.items():
        rows = [s.split(", ") for s in lines if s.startswith(name + ", ")]
        if len(rows) != 1:
            raise RuntimeError(f"Expected one {name}")
        _, uuid, cap, driver, free = rows[0]
        if not uuid.startswith("GPU-") or cap.replace(".", "") != cc:
            raise RuntimeError(f"Unexpected GPU identity: {name}")
        if int(free) <= (3072 if cc == "86" else 7000):
            raise RuntimeError(f"Insufficient free VRAM: {name}")
        table[cc] = uuid, driver
    return table


def idle():
    import psutil

    busy = {"nvcc.exe", "ninja.exe", "cl.exe", "cicc.exe", "ptxas.exe", "cmake.exe", "cudafe++.exe",
            "strata.exe", "strata-q4lite.exe"}
    if any((p.info["name"] or "").lower() in busy for p in psutil.process_iter(["name"])):
        raise RuntimeError("Competing compiler or engine")
    if psutil.virtual_memory().available <= 8192 << 20:
        raise RuntimeError("Insufficient free host RAM")
    if any(c.status == "LISTEN" and c.laddr.port == 8080 for c in psutil.net_connections("tcp")):
        raise RuntimeError("Local service is listening")


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = {}
    for kind, cc, arm, _ in cases():
        folder = args.combine if kind == "combine" else getattr(args, "router" + cc)
        paths[key(kind, cc, arm)] = (folder / (arm + ".exe")).resolve(strict=True)
    hashes = {name: sha(exe) for name, exe in paths.items()}
    if args.pins and json.loads(args.pins.read_bytes()) != hashes:
        raise ValueError("Binary inventory does not match the separate input pins")
    idle()
    table = gpu_table()
    report = {"executables": hashes, "drivers": {cc: row[1] for cc, row in table.items()}, "runs": []}
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("STRATA_", "CUDA_", "NVIDIA_", "HIP_"))}
    if args.cache:
        env["CUDA_CACHE_PATH"] = str(args.cache.resolve(strict=True))
    for case in cases():
        kind, cc, arm, mode = case
        name = key(kind, cc, arm)
        path = paths[name]
        idle()
        if sha(path) != hashes[name] or gpu_table()[cc] != table[cc]:
            raise RuntimeError(f"Changed binary or GPU: {case}")
        child = dict(env, CUDA_VISIBLE_DEVICES=table[cc][0])
        command = [str(path), arm]
        if kind == "combine":
            child["STRATA_NV8211"] = mode
            command = [str(path), cc, mode]
        result = subprocess.run(command, cwd=path.parent, env=child, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, encoding="utf-8", timeout=45,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        row = dict(probe=kind, cc=cc, device=CARDS[cc], arm=arm, dispatch=mode, sha256=hashes[name],
                   exit=result.returncode, stdout=result.stdout, stderr=result.stderr)
        print(json.dumps(row), flush=True)
        check(row, case, hashes)
        report["runs"].append(row)
    validate(report)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    replay = subs.add_parser("run")
    for option in ("combine", "router86", "router120", "out", "pins", "cache"):
        replay.add_argument("--" + option, type=Path, required=option not in {"pins", "cache"})
    subs.add_parser("check").add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        validate(json.loads(args.receipt.read_bytes()))
    print("PASS: 6 router and 8 combine records")


if __name__ == "__main__":
    main()
