"""Freeze a verified Hakua Windows release, or compare a public download to the local receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal"))
from strata_control import engine_component, q38_release, signing  # noqa: E402

PRISM_NAME = "Strata-PrismML-0.4.1-v0.11.15a-windows-x64-cuda13-sm86-sm120.zip"
PRISM_ROOT = "local-backends/prism-sm86-sm120/"
SETUP_NAME = "Strata-v0.11.21a-windows-x64-setup.exe"
DENSE_NAME = "Strata-Dense-v0.11.21a-windows-x64-cuda13.zip"
Q4_NAME = "Strata-Q4-Lite-v0.11.21a-windows-x64-cuda13.zip"
Q4_KEY = "1daf8588d50b1049"
Q4_PAYLOAD_SHA256 = "1fbcb1de158dffa38f94b7e66d27d2b09c32dd94465990fa39e7071f69911b69"
Q4_EXE_SHA256 = "2cb64ce7c8be1e61a953321b9ff66bdcd28687ca257f3cce1d841ca3a19264f8"
DENSE_DLL = "strata_dense.dll"
DENSE_DLL_SIZE = 686080
DENSE_DLL_SHA256 = "9cad987f8d18738518bd50246acc757dc9b967b40370879cc9deefa920f02ab1"
ROOT = Path(__file__).resolve().parents[2]
DENSE_SOURCES = {
    "LICENSE": ROOT / "LICENSE",
    "NVIDIA-LICENSE.txt": ROOT / "app/desktop/src-tauri/resources/notices/NVIDIA-LICENSE.txt",
    "tools/gguf_reader.py": ROOT / "tools/gguf_reader.py",
    "tools/strata_tokenizer.py": ROOT / "tools/strata_tokenizer.py",
    **{
        f"tools/strata_dense/{name}": ROOT / "tools/strata_dense" / name
        for name in (
            "__init__.py",
            "__main__.py",
            "model.py",
            "runtime.py",
            "tokenizer.py",
            "test_dense.py",
            "README.md",
        )
    },
}
SC_NAME = "Strata-SafeConstellations-v0.11.21a.zip"
SC_FILES = ("strata_sc.py", "README.md", "safe_constellations/__init__.py", "safe_constellations/LICENSE", "safe_constellations/memory_bank.py", "safe_constellations/steering.py")
SC_SOURCE = Path(__file__).resolve().parents[1] / "safe_constellations"


def verify_constellations(path: Path) -> None:
    """Only the CLI, the upstream algorithms, their license and documentation belong in this ZIP."""
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(SC_FILES):
            raise ValueError("Unexpected SafeConstellations package contents")
        for name in SC_FILES:
            source = (SC_SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
            if archive.getinfo(name).file_size != len(source) or archive.read(name) != source:
                raise ValueError("SafeConstellations source mismatch: " + name)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dense_source(name: str) -> bytes:
    path = DENSE_SOURCES[name]
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError(f"Invalid Strata Dense source path: {name}")
    return path.read_bytes().replace(b"\r\n", b"\n")


def verify_strata_dense(path: Path) -> None:
    """Match the original engine binary and the exact source inventory without extracting anything."""
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted([DENSE_DLL, *DENSE_SOURCES]):
            raise ValueError("Unexpected, missing or duplicate Strata Dense file")
        for entry in archive.infolist():
            name = entry.filename
            if entry.orig_filename != name or not stat.S_ISREG(entry.external_attr >> 16) or entry.flag_bits & 1:
                raise ValueError(f"Invalid Strata Dense ZIP entry: {name}")
            if name == DENSE_DLL:
                if entry.file_size != DENSE_DLL_SIZE or hashlib.sha256(archive.read(entry)).hexdigest() != DENSE_DLL_SHA256:
                    raise ValueError("Unapproved Strata Dense DLL")
            else:
                expected = dense_source(name)
                if entry.file_size != len(expected) or archive.read(entry) != expected:
                    raise ValueError(f"Strata Dense source mismatch: {name}")


def verify_q4_lite(path: Path) -> None:
    """Authenticate the shape component before using any of its member names."""
    keys = json.loads((ROOT / "terminal/strata_control/update_keys.json").read_bytes())["keys"]
    public = dict(signing.parse_public(k) for k in keys if k["key_id"] == Q4_KEY)
    with ZipFile(path) as zf:
        name = engine_component.MANIFEST
        if zf.namelist().count(name) != 1 or zf.getinfo(name).file_size > 1048576:
            raise ValueError("Expected one Q4 Lite component manifest")
        if any(f.orig_filename != f.filename or f.flag_bits & 1 or stat.S_ISLNK(f.external_attr >> 16) for f in zf.infolist()):
            raise ValueError("Invalid Q4 Lite ZIP entry")
        manifest = json.loads(zf.read(name))
        expected = {"version": "0.11.21a", "shape": "q4_lite", "backend": "cuda", "variant": "cuda13", "platform": "windows-x86_64", "entrypoint": "strata.exe", "archs": ["sm_86", "sm_120"]}
        if any(manifest.get(k) != value for k, value in expected.items()):
            raise ValueError("Unexpected Q4 Lite build")
        payload = engine_component.signing_payload(manifest)
        if hashlib.sha256(payload).hexdigest() != Q4_PAYLOAD_SHA256:
            raise ValueError("Unexpected Q4 Lite component inventory")
        signing.verify_bytes(public, payload, manifest["signature"])
        rows = manifest["files"]
        if [row["sha256"] for row in rows if row["path"] == "strata.exe"] != [Q4_EXE_SHA256]:
            raise ValueError("Unexpected Q4 Lite executable")
        verify_files(zf, name, rows)


def verify_dense(path: Path) -> None:
    """Require the exact pinned Q38 release and verify each signed entry without extracting it."""
    with ZipFile(path) as zf:
        manifest_name = engine_component.MANIFEST
        if zf.getinfo(manifest_name).file_size > 1048576:
            raise ValueError("Oversized component manifest")
        manifest = json.loads(zf.read(manifest_name))
        payload = engine_component.signing_payload(manifest)
        pin = q38_release.PIN
        if hashlib.sha256(payload).hexdigest() != pin["payload_sha256"] or manifest["shape"] != "qwen38_dense":
            raise ValueError("Unexpected Q38 payload")
        signing.verify_bytes(dict([signing.parse_public(pin["key"])]), payload, manifest["signature"])
        verify_files(zf, manifest_name, manifest["files"])


def verify_files(zf: ZipFile, manifest_name: str, rows: list[dict], prefix: str = "") -> None:
    if sorted(zf.namelist()) != sorted([manifest_name, *(prefix + row["path"] for row in rows)]):
        raise ValueError("Unexpected or duplicate component file")
    for row in rows:
        name = prefix + row["path"]
        if zf.getinfo(name).file_size != row["bytes"]:
            raise ValueError(f"Incorrect size for {name}")
        with zf.open(name) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Incorrect SHA-256 for {name}")


def verify_prism(path: Path) -> None:
    """Use the exact same manifest pin as the host, before interpreting any payload paths."""
    host = Path(__file__).resolve().parents[2] / "app/host/server/local-backends.mjs"
    pins = re.findall(r"^export const PRISM_DUAL_SHA256='([a-f0-9]{64})';", host.read_text(encoding="utf-8"), re.M)
    with ZipFile(path) as zf:
        manifest_name = PRISM_ROOT + "runtime.json"
        if zf.getinfo(manifest_name).file_size > 1048576:
            raise ValueError("Oversized PrismML manifest")
        raw = zf.read(manifest_name)
        if pins != [hashlib.sha256(raw).hexdigest()]:
            raise ValueError("Unapproved PrismML manifest")
        manifest = json.loads(raw)
        if manifest["backend"] != "prism" or manifest["build"]["cudaCubins"] != ["sm_86", "sm_120"]:
            raise ValueError("Unexpected PrismML architecture")
        verify_files(zf, manifest_name, manifest["files"], PRISM_ROOT)


def verify_desktop(setup: Path, extracted: Path, public_dist: Path | None, nsis_input: str | None = None) -> None:
    """Compare the NSIS extraction with the actual Windows release staging tree."""
    root = Path(__file__).resolve().parents[2]
    tauri = root / "app/desktop/src-tauri"
    config = json.loads((tauri / "tauri.conf.json").read_text(encoding="utf-8"))
    expected = {}
    for source, destination in config["bundle"]["resources"].items():
        path = public_dist if public_dist and destination == "host/dist" else tauri / source
        if path.is_file():
            expected[destination] = path
        elif path.is_dir():
            for f in path.rglob("*"):
                if f.is_file():
                    expected[destination + "/" + f.relative_to(path).as_posix()] = f
        else:
            raise ValueError(f"Missing staging path {path}")
    bootstrap = {"$PLUGINSDIR/" + s for s in ("NSISdl.dll", "StartMenu.dll", "System.dll", "modern-wizard.bmp", "nsDialogs.dll", "nsExec.dll", "nsis_tauri_utils.dll")}
    bootstrap.update({"uninstall.exe", "strata-desktop.exe"})
    files = {f.relative_to(extracted).as_posix() for f in extracted.rglob("*") if f.is_file()}
    if files != set(expected) | bootstrap:
        raise ValueError(f"Unexpected NSIS file list: {sorted(files ^ (set(expected) | bootstrap))[:8]}")

    def compare(name: str) -> None:
        if sha(expected[name]) != sha(extracted / name):
            raise ValueError(f"NSIS changed {name}")

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(compare, expected))
    # Tauri sets the bundle identifier while packaging and restores the build output afterwards.
    original = (setup.parents[2] / "strata-desktop.exe").read_bytes()
    packaged = (extracted / "strata-desktop.exe").read_bytes()
    verify_desktop_binary(original, packaged, nsis_input)
    print(f"Verified {len(expected)} resources and desktop binary")


def verify_desktop_binary(original: bytes, packaged: bytes, nsis_input: str | None = None) -> None:
    marker = b"TAURI_BUNDLE_TYPE_VAR_UNK"
    if nsis_input:
        # On an interrupted bundle Tauri can leave the patched NSIS input in place.
        # A separate makensis run must keep that exact input, including both markers.
        if hashlib.sha256(original).hexdigest() != nsis_input or packaged != original or marker in original or original.count(b"TAURI_BUNDLE_TYPE_VAR_NSS") != 2:
            raise ValueError("Desktop binary differs from the recorded NSIS input")
        print(f"Exact match for recorded NSIS input {nsis_input}")
        return
    if original.count(marker) != 1 or packaged != original.replace(marker, b"TAURI_BUNDLE_TYPE_VAR_NSS"):
        raise ValueError("Unexpected desktop binary or NSIS marker")


def verify(directory: Path, installer: Path | None, receipt: Path | None) -> None:
    if (installer is None) == (receipt is None):
        raise ValueError("Supply either a verified installer or a separate frozen receipt")
    setup = directory / SETUP_NAME
    dense = directory / DENSE_NAME
    q4 = directory / Q4_NAME
    constellation = directory / SC_NAME
    sums = directory / "SHA256SUMS"
    files = (setup, dense, q4, constellation)
    allowed = {p.name for p in files}
    if receipt is not None:
        allowed.add(sums.name)
    entries = list(directory.iterdir())
    if {p.name for p in entries} != allowed or any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("Unexpected or missing Hakua release file")
    if installer is not None and (installer.samefile(setup) or sha(installer) != sha(setup)):
        raise ValueError("Supply the original, separately verified NSIS build output")
    verify_strata_dense(dense)
    verify_q4_lite(q4)
    verify_constellations(constellation)
    expected = "".join(f"{sha(p)}  {p.name}\n" for p in files).encode("ascii")
    if installer is not None:
        with sums.open("xb") as stream:
            stream.write(expected)
    elif receipt is None or receipt.samefile(sums) or receipt.read_bytes() != expected or sums.read_bytes() != expected:
        raise ValueError("Downloaded artifacts or checksums differ from the frozen receipt")
    print(expected.decode("ascii"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-from", type=Path, help="Original NSIS build, after comparing the extracted application")
    mode.add_argument("--against", type=Path, help="Local, previously frozen SHA256SUMS")
    parser.add_argument("--extracted", type=Path, help="Fresh 7-Zip extraction of the setup file")
    parser.add_argument("--public-dist", type=Path, help="Frozen public host/dist used for this build")
    parser.add_argument("--nsis-input-sha256", help="SHA-256 recorded before retrying Tauri's generated NSIS script")
    args = parser.parse_args()
    if args.nsis_input_sha256 and not args.freeze_from:
        parser.error("--nsis-input-sha256 requires --freeze-from")
    if args.freeze_from is not None:
        if args.extracted is None:
            parser.error("--freeze-from requires --extracted")
        verify_desktop(args.freeze_from.resolve(), args.extracted, args.public_dist, args.nsis_input_sha256)
    verify(args.directory, args.freeze_from, args.against)
