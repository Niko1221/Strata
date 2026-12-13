"""Build the standalone Windows Q38 component and a single-release public trust record."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
from strata_control import engine_component as ec, signing  # noqa: E402


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sources(root: Path = ROOT):
    paths = [root / "terminal/data/spin8/reference.profile", root / "engine/src/kernels/cuda/fused_gdn.cu"]
    for folder in ("engine/q38", "engine/include"):
        paths.extend(p for p in (root / folder).rglob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(paths)}


def pack(build, cuda, out):
    folder = out / "q38-component"
    folder.mkdir(parents=True, exist_ok=False)
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    if "86-real;120-real;120-virtual" not in cache or str((ROOT / "engine/q38").as_posix()) not in cache:
        raise ValueError("Wrong standalone CUDA build")
    shutil.copyfile(build / "strata-q38.exe", folder / "strata-q38.exe")
    for name in ("cublas64_13.dll", "cublasLt64_13.dll"):
        shutil.copyfile(cuda / "bin/x64" / name, folder / name)
    notices = ROOT / "app/desktop/src-tauri/resources/notices"
    for name in ("Strata-MIT.txt", "NVIDIA-EULA.txt", "NVIDIA-LICENSE.txt", "ggml-MIT.txt"):
        shutil.copyfile(notices / name, folder / name)
    for src, dst in (("LICENSE-formats.txt", "LICENSE-q38-formats.txt"),
                     ("tqcodec/DIALECT_LICENSE.txt", "LICENSE-turbo-dialects.txt"),
                     ("spin8/third_party/sha256/LICENSE", "LICENSE-sha256.txt"),
                     ("spin8/third_party/sha256/rotate-bits/LICENSE.md", "LICENSE-rotate-bits.md")):
        shutil.copyfile(ROOT / "engine/q38/src" / src, folder / dst)
    exe = folder / "strata-q38.exe"
    if subprocess.check_output([exe, "--geometry"], cwd=folder).strip() != b"qwen38_dense":
        raise ValueError("Wrong runner geometry")
    version = subprocess.check_output([exe, "--version"], cwd=folder, text=True).strip()
    if "cudart=13050 cublas=131000" not in version:
        raise ValueError("Unexpected CUDA runtime")
    record = dict(version=version, releaseQualified=False, sources=sources(), sha256=sha(exe),
                  architectures=["86-real", "120-real", "120-virtual"], jobs=5)
    (folder / "q38-build.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    files = [dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(folder.iterdir())]
    manifest = dict(schema_version=2, id="strata-qwen38-dense", name="strata-qwen38-dense", shape="qwen38_dense",
                    version="0.11.15", platform="windows-x86_64", backend="cuda", variant="cuda13",
                    archs=["sm_86", "sm_120"], min_driver={}, build_id="q38-" + sha(exe)[:16],
                    entrypoint=exe.name, files=files)
    # The private seed is never serialized. The public key is valid only for this exact component payload.
    key = signing.generate_key()
    payload = ec.signing_payload(manifest)
    manifest["signature"] = signing.sign_bytes(key, payload)
    (folder / ec.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    pin = dict(key=signing.public_part(key), payload_sha256=hashlib.sha256(payload).hexdigest())
    (out / "q38-release.json").write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8", newline="\n")
    component = ec.read_manifest_any(folder)
    ec.verify(component, full=True)
    signing.verify_bytes(dict([signing.parse_public(pin["key"])]), ec.signing_payload(component.raw), component.signature)
    archive = out / "Strata-Q38-Dense-v0.11.15a-windows-x64-cuda13.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        for p in sorted(folder.iterdir()):
            zf.write(p, p.name)
    print(sha(archive), archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("build", "cuda", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.build.resolve(), args.cuda.resolve(), args.out.resolve())
