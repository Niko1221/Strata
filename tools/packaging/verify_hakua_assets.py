"""Freeze a verified Hakua Windows release, or compare a public download to the local receipt."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal"))
from strata_control import engine_component, q38_release, signing  # noqa: E402

PRISM_NAME = "Strata-PrismML-0.4.1-v0.11.15a-windows-x64-cuda13-sm86-sm120.zip"
PRISM_ROOT = "local-backends/prism-sm86-sm120/"
SC_NAME = "Strata-SafeConstellations-v0.11.16.zip"
SC_FILES = ("strata_sc.py", "README.md", "safe_constellations/__init__.py", "safe_constellations/LICENSE",
            "safe_constellations/memory_bank.py", "safe_constellations/steering.py")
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
    bootstrap = {"$PLUGINSDIR/" + s for s in (
        "NSISdl.dll", "StartMenu.dll", "System.dll", "modern-wizard.bmp",
        "nsDialogs.dll", "nsExec.dll", "nsis_tauri_utils.dll")}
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
        if (hashlib.sha256(original).hexdigest() != nsis_input or packaged != original
                or marker in original or original.count(b"TAURI_BUNDLE_TYPE_VAR_NSS") != 2):
            raise ValueError("Desktop binary differs from the recorded NSIS input")
        print(f"Exact match for recorded NSIS input {nsis_input}")
        return
    if original.count(marker) != 1 or packaged != original.replace(marker, b"TAURI_BUNDLE_TYPE_VAR_NSS"):
        raise ValueError("Unexpected desktop binary or NSIS marker")


def verify(directory: Path, installer: Path | None, receipt: Path | None, prism_file: Path | None = None) -> None:
    tag = "v0.11.16"
    setup = directory / f"Strata-{tag}-windows-x64-setup.exe"
    dense = directory / "Strata-Q38-Dense-v0.11.15a-windows-x64-cuda13.zip"
    prism = prism_file or directory / PRISM_NAME
    if prism.name != PRISM_NAME or (prism_file and (directory / PRISM_NAME).exists()
                                    and not prism.samefile(directory / PRISM_NAME)):
        raise ValueError("Unexpected or ambiguous PrismML archive")
    sums = directory / "SHA256SUMS"
    if installer is not None and (installer.samefile(setup) or sha(installer) != sha(setup)):
        raise ValueError("Supply the original, separately verified NSIS build output")
    verify_dense(dense)
    verify_prism(prism)
    constellation = directory / SC_NAME
    verify_constellations(constellation)
    expected = "".join(f"{sha(p)}  {p.name}\n" for p in (setup, dense, prism, constellation)).encode("ascii")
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
    parser.add_argument("--prism-file", type=Path, help="Exact separate PrismML archive when freezing on two volumes")
    args = parser.parse_args()
    if args.prism_file and not args.freeze_from:
        parser.error("--prism-file requires --freeze-from")
    if args.nsis_input_sha256 and not args.freeze_from:
        parser.error("--nsis-input-sha256 requires --freeze-from")
    if args.freeze_from is not None:
        if args.extracted is None:
            parser.error("--freeze-from requires --extracted")
        verify_desktop(args.freeze_from.resolve(), args.extracted, args.public_dist, args.nsis_input_sha256)
    verify(args.directory, args.freeze_from, args.against, args.prism_file)
