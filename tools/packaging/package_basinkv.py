"""Stage the reviewed Windows SM120a BasinKV llama-server and dependency closure."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import lib_notices
from package_engine import _bundle_missing_libraries, _vc_runtime_notice, sha256

BASE = "ca123ba76311290ec6ab041dd2058fed8d9f03d2"
BASIN = "267036b8d1c9a1f5ba5521027b339f34114b0c03"
REPOSITORY = "https://github.com/ggml-org/llama.cpp.git"
TARGET = "windows-x86_64-cuda-sm120a"
VERSION = "0.1.1"
ENTRY = "llama-server.exe"
PATCH_FILES = {
    "llamacpp_wiring.patch": "d2bd5265c937207bab7fab3d450e9ba53232edd0a98897146cb5e0b4c677f00a",
    "oasiskv_ggml.h": "9514ce0ba43ff1c6e57930825cfe0e4698b83ac70ac5e21d99df21648b883cc4",
    "oasiskv_ggml_cuda.cu": "78dd9b05537ef79ce60ebc0a37409a7aaac667070ec5d58223c985736f39fee1",
    "oasiskv_gpu_compat.cuh": "7b9648908080a5118e37fd56c05efde76f7bba0de1a1fa634de65c6eb8e1eff2",
}


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def inventory(folder: Path) -> list[dict]:
    return [
        {"path": file.relative_to(folder).as_posix(), "bytes": file.stat().st_size, "sha256": sha256(file)}
        for file in sorted(folder.rglob("*"))
        if file.is_file()
    ]


def package(basin: Path, llama: Path, binary_dir: Path, out: Path, search: list[Path]) -> None:
    if git(llama, "rev-parse", "HEAD") != BASE or git(basin, "rev-parse", "HEAD") != BASIN:
        raise SystemExit("Use the exact BasinKV and llama.cpp revisions in the build recipe.")
    integration = basin / "integrations" / "llamacpp"
    for name, digest in PATCH_FILES.items():
        if sha256(integration / name) != digest:
            raise SystemExit(f"BasinKV integration input changed: {name}")
    git(llama, "apply", "--reverse", "--check", str(integration / "llamacpp_wiring.patch"))
    cuda_src = llama / "ggml" / "src" / "ggml-cuda"
    for name, digest in PATCH_FILES.items():
        if name != "llamacpp_wiring.patch" and sha256(cuda_src / name) != digest:
            raise SystemExit(f"Applied BasinKV source changed: {name}")

    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(binary_dir / ENTRY, out / ENTRY)
    _bundle_missing_libraries(out, TARGET, [ENTRY], [binary_dir, *search], [])
    (out / "licenses").mkdir()
    shutil.copy2(llama / "LICENSE", out / "licenses" / "llama.cpp-MIT.txt")
    shutil.copy2(basin / "LICENSE", out / "licenses" / "BasinKV-Apache-2.0.txt")
    (out / "source").mkdir()
    for name in PATCH_FILES:
        shutil.copy2(integration / name, out / "source" / name)

    redistributables = [
        item for item in inventory(out)
        if not re.fullmatch(r"(?:ggml(?:-[a-z0-9]+)?|llama|mtmd|llama-common|llama-server-impl)\.dll", item["path"], re.I)
    ]
    redistributables.extend(_vc_runtime_notice(out, TARGET, redistributables))
    lib_notices.ensure(out, redistributables, ENTRY, "cuda")

    probe_env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("LLAMA_", "GGML_"))}
    probe_env["PATH"] = str(Path(probe_env.get("SystemRoot", r"C:\Windows")) / "System32")
    probes = {}
    for flag in ("--version", "--help"):
        result = subprocess.run(
            [out / ENTRY, flag], cwd=out, env=probe_env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", check=True, timeout=45,
        )
        probes[flag] = result.stdout + result.stderr
    if not re.search(r"\b" + BASE[:7] + r"[0-9a-f]{0,33}\b", probes["--version"]):
        raise SystemExit("llama-server does not report the pinned source revision.")
    for flag in ("--oasiskv", "--oasiskv-resident", "--oasiskv-cap", "--oasiskv-index", "--oasiskv-alpha", "--oasiskv-kv-quant"):
        if not re.search(r"(?<!\S)" + flag + r"(?=\s|,)", probes["--help"]):
            raise SystemExit(f"The built server does not expose {flag}.")

    manifest = {
        "schema": 1, "backend": "basinkv", "version": VERSION, "target": TARGET,
        "releaseQualified": False, "cacheTypes": ["f16"],
        "source": {
            "repository": REPOSITORY, "commit": BASE, "basinCommit": BASIN, "dirty": True,
            "patches": [{"path": f"source/{name}", "sha256": digest} for name, digest in PATCH_FILES.items()],
        },
        "files": inventory(out),
    }
    manifest_path = out / "runtime.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(probes["--version"].strip())
    print(f"runtime.json SHA-256 {sha256(manifest_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basin", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True, action="append")
    args = parser.parse_args()
    package(args.basin.resolve(), args.llama.resolve(), args.bin.resolve(), args.out.resolve(), args.search)


if __name__ == "__main__":
    main()
