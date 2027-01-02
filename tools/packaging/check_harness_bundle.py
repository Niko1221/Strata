#!/usr/bin/env python3
"""Check that each installer ships the pinned Strata Harness and its upstream patches.

0.2.23 and 0.2.24 shipped three different Harness bundles: the Windows installer carried a 2026-10-16 staging with commit null and one of the three
patches, Linux a 2026-11-17 staging, macOS a fresh one. The Windows users' fixes #5964 (fs search) and #6014 (MCP session) never reached the Windows
installer. This reads the Harness BUNDLE.json out of what is actually shipped and fails unless it matches app/desktop/harness-pin.json:

  * commit == the pinned commit, version == the pinned version, builtAt present
  * the patch ids are exactly the pinned ones (a missing patch fails; so does an unknown one, since a different patch set is a different Harness)
  * each patch's package, file and afterSha256 equal the pin's, and the bytes of that file inside the installer hash to afterSha256
    (BUNDLE.json is a record; the file is the fact)
  * the platform in BUNDLE.json is the platform of the installer (win32 for *.exe, linux for *.AppImage, darwin for *.dmg / Strata.app)
  * the Strata metadata and every distributed Strata file match the pin, including the two compiled modules
  * the browser server and Playwright packages have the pinned names and versions

    python -I check_harness_bundle.py [--pin app/desktop/harness-pin.json] [--platform win32|linux|darwin] [--legacy-harness] [--no-files] <installer or folder> [...]

A target is one of: a staged Harness folder (the folder that holds BUNDLE.json, or an app / install folder that holds harness/BUNDLE.json), a BUNDLE.json,
a .tar.gz / .tgz / .tar / .zip (the Strata.app archive of the macOS build, a zipped install), a .AppImage (needs `unsquashfs` from squashfs-tools; Linux),
a Windows setup .exe or a .dmg (need 7-Zip: `7z` or `7za` on PATH). A target that cannot be read FAILS: the gate never passes on something it did not see.
Exit 0 when every target passes, 1 otherwise. Standard library only.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PIN = HERE.parent.parent / "app" / "desktop" / "harness-pin.json"
# Where the Harness folder sits inside each kind of target (tried in order).
PREFIXES = ("", "harness/", "resources/harness/", "Contents/Resources/harness/", "Strata.app/Contents/Resources/harness/", "usr/lib/Strata/harness/")


class Unreadable(Exception):
    pass


def appimage_squashfs_offset(path):
    """The squashfs starts where the ELF runtime ends: the end of its section header table (type 2 runtime; the same number `--appimage-offset` prints)."""
    with open(path, "rb") as f:
        head = f.read(64)
    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
        raise Unreadable("not an ELF64 little-endian AppImage")
    shoff, = struct.unpack_from("<Q", head, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", head, 0x3A)
    return shoff + shentsize * shnum


def seven_zip():
    for name in ("7z", "7za", "7zz"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if os.path.isfile(candidate):
            return candidate
    raise Unreadable("7-Zip is needed to look inside this installer and was not found; unpack it and give the installed folder")


class Source:
    """read(rel) -> bytes of <harness root>/<rel>; raises Unreadable. kind and root say what was found."""

    def __init__(self, target):
        self.target = Path(target)
        self.kind = None
        self.root = None
        self._open()

    # -- folder / json ---------------------------------------------------------------------------------------------
    def _open(self):
        t = self.target
        low = t.name.lower()
        if not t.exists():
            raise Unreadable("no such file or folder")
        if t.is_dir():
            self.kind = "folder"
            for p in PREFIXES:
                if (t / p / "BUNDLE.json").is_file():
                    self.root = p
                    self._read = lambda rel, p=p: (t / p / rel).read_bytes()
                    return
            raise Unreadable("no harness/BUNDLE.json in the folder")
        if low == "bundle.json":
            self.kind = "json"
            self.root = ""
            self._read = lambda rel: (t.parent / rel).read_bytes()
            return
        if low.endswith((".tar.gz", ".tgz", ".tar")):
            self._open_tar()
        elif low.endswith(".zip"):
            self._open_zip()
        elif low.endswith(".appimage"):
            self._open_appimage()
        elif low.endswith((".exe", ".dmg")):
            self._open_7z()
        else:
            raise Unreadable("unknown kind of target")

    def _find_root(self, names):
        for name in names:
            norm = name.lstrip("./")
            if norm == "BUNDLE.json" or norm.endswith("harness/BUNDLE.json"):
                return norm[: -len("BUNDLE.json")]
        raise Unreadable("no harness/BUNDLE.json inside")

    def _open_tar(self):
        self.kind = "tar"
        with tarfile.open(self.target) as tf:
            names = [m.name for m in tf.getmembers() if m.isfile()]
        # the macOS app archive: prefer the app's own Resources/harness over any other harness folder
        pref = [n for n in names if n.endswith("Contents/Resources/harness/BUNDLE.json")]
        self.root = self._find_root(pref or names)
        original = {n.lstrip("./"): n for n in names}

        def read(rel):
            with tarfile.open(self.target) as tf:
                member = original.get(self.root + rel)
                if member is None:
                    raise Unreadable(f"{rel} not in the archive")
                return tf.extractfile(member).read()
        self._read = read

    def _open_zip(self):
        self.kind = "zip"
        with zipfile.ZipFile(self.target) as zf:
            names = zf.namelist()
        self.root = self._find_root(names)

        def read(rel):
            with zipfile.ZipFile(self.target) as zf:
                try:
                    return zf.read(self.root + rel)
                except KeyError:
                    raise Unreadable(f"{rel} not in the archive") from None
        self._read = read

    def _open_appimage(self):
        self.kind = "appimage"
        tool = shutil.which("unsquashfs")
        if not tool:
            raise Unreadable("unsquashfs (squashfs-tools) is needed to read an AppImage and was not found")
        offset = appimage_squashfs_offset(self.target)

        def read(rel):
            r = subprocess.run([tool, "-o", str(offset), "-cat", str(self.target), self.root + rel], capture_output=True)
            if r.returncode != 0 or not r.stdout:
                raise Unreadable(f"{rel} not in the AppImage ({r.stderr.decode(errors='replace').strip()[:120]})")
            return r.stdout
        for p in PREFIXES[1:]:
            self.root = p
            try:
                read("BUNDLE.json")
                break
            except Unreadable:
                continue
        else:
            raise Unreadable("no harness/BUNDLE.json inside the AppImage")
        self._read = read

    def _open_7z(self):
        self.kind = "7z"
        tool = seven_zip()

        def read(rel):
            r = subprocess.run([tool, "e", "-so", "-y", str(self.target), self.root + rel], capture_output=True)
            if r.returncode != 0 or not r.stdout:
                raise Unreadable(f"{rel} not in the installer")
            return r.stdout
        for p in PREFIXES[1:]:
            self.root = p
            try:
                read("BUNDLE.json")
                break
            except Unreadable:
                continue
        else:
            raise Unreadable("no harness/BUNDLE.json inside the installer")
        self._read = read

    def read(self, rel):
        try:
            return self._read(rel)
        except OSError as e:
            raise Unreadable(f"{rel}: {e.strerror or e}") from None


def expected_platform(target):
    low = Path(target).name.lower()
    if low.endswith((".exe", ".msi")):
        return "win32"
    if low.endswith(".appimage"):
        return "linux"
    if low.endswith(".dmg") or "strata.app" in low or "macos" in low or "darwin" in low:
        return "darwin"
    return None


def check_bundle(bundle, pin, platform=None, legacy=False):
    """Problems of a parsed BUNDLE.json against the pin (a list of strings, empty = good)."""
    bad = []
    if bundle.get("component") != pin["component"]:
        bad.append(f"component {bundle.get('component')!r}")
    if bundle.get("version") != pin["version"]:
        bad.append(f"version {bundle.get('version')!r}, pinned {pin['version']}")
    if bundle.get("commit") != pin["commit"]:
        bad.append(f"commit {bundle.get('commit')!r}, pinned {pin['commit']}")
    if not bundle.get("builtAt"):
        bad.append("no builtAt")
    if platform and bundle.get("platform") != platform:
        bad.append(f"platform {bundle.get('platform')!r}, expected {platform}")
    patches = bundle.get("patches")
    if not isinstance(patches, list):
        bad.append("invalid patches")
        patches = []
    have = {p["id"]: p for p in patches if isinstance(p, dict) and isinstance(p.get("id"), str)}
    if len(have) != len(patches):
        bad.append("invalid or duplicate patch ids")
    for want in pin["patches"]:
        got = have.get(want["id"])
        if got is None:
            bad.append(f"patch {want['id']} is missing")
            continue
        for key in ("package", "file", "afterSha256"):
            if got.get(key) != want[key]:
                bad.append(f"patch {want['id']}: {key} is {got.get(key)!r}, pinned {want[key]!r}")
    for extra in sorted(set(have) - {p["id"] for p in pin["patches"]}):
        bad.append(f"patch {extra} is not in the pin")
    # Older upstream-only pins have no Strata section. A modern pin must
    # positively identify Strata unless the caller chose the rollback build.
    if legacy:
        if "strata" in bundle:
            bad.append("unexpected Strata layer in a legacy bundle")
    elif "strata" in pin:
        want = pin["strata"]
        got = bundle.get("strata")
        if not isinstance(got, dict):
            bad.append("missing Strata Harness metadata")
        else:
            for key, expected in (("name", "strata-harness"), ("upstream", pin["commit"]),
                                  ("version", want["version"]), ("protocol", want["protocol"]),
                                  ("sessionFormat", want["sessionFormat"])):
                if type(got.get(key)) is not type(expected) or got[key] != expected:
                    bad.append(f"Strata Harness {key} differs from pin")
            if not want.get("outputs") or got.get("sha256") != want["outputs"]:
                bad.append("Strata Harness output hashes differ from pin")
    return bad


def check_target(target, pin, platform=None, files=True, legacy=False):
    """(problems, one-line description). Any failure to read is a problem."""
    try:
        src = Source(target)
        bundle = json.loads(src.read("BUNDLE.json").decode("utf-8"))
        if not isinstance(bundle, dict):
            raise Unreadable("BUNDLE.json must contain an object")
    except Unreadable as e:
        return [f"cannot read: {e}"], "unreadable"
    except (ValueError, tarfile.TarError, zipfile.BadZipFile) as e:
        return [f"cannot read: {e}"], "unreadable"
    hint = "darwin" if "Contents/Resources" in (src.root or "") else "linux" if "usr/lib/Strata" in (src.root or "") else None   # where the folder sits tells the OS
    bad = check_bundle(bundle, pin, platform or expected_platform(target) or hint, legacy)
    if files:
        for want in pin["patches"]:
            try:
                digest = hashlib.sha256(src.read(want["file"])).hexdigest()
            except Unreadable as e:
                bad.append(f"patched file {want['file']}: {e}")
                continue
            if digest != want["afterSha256"]:
                bad.append(f"patched file {want['file']} hashes to {digest[:12]}, pinned {want['afterSha256'][:12]}")
        if not legacy and "strata" in pin:
            outputs = pin["strata"].get("outputs", {})
            for name, expected in outputs.items():
                try:
                    data = src.read("strata/" + name)
                    if hashlib.sha256(data).hexdigest() != expected:
                        bad.append(f"Strata file {name} differs from pin")
                    elif name == "package.json":
                        spec = json.loads(data)
                        if not isinstance(spec, dict) or bundle.get("strata") != dict(spec, sha256=outputs):
                            bad.append("Strata metadata differs from its packaged manifest")
                except (Unreadable, ValueError) as e:
                    bad.append(f"Strata file {name}: {e}")
        for name, version in pin.get("browser", {}).items():
            try:
                root = "node_modules/" + name + "/"
                pkg = json.loads(src.read(root + "package.json"))
                if not isinstance(pkg, dict) or pkg.get("name") != name or pkg.get("version") != version:
                    bad.append(f"browser package {name} differs from pin")
                if name == "@playwright/mcp" and not src.read(root + "cli.js"):
                    bad.append("empty browser server entry")
            except (Unreadable, ValueError) as e:
                bad.append(f"browser package {name}: {e}")
    count = len(bundle["patches"]) if isinstance(bundle.get("patches"), list) else 0
    what = f"{src.kind} {bundle.get('platform')} v{bundle.get('version')} commit {str(bundle.get('commit'))[:10]} built {bundle.get('builtAt')} patches {count}"
    return bad, what


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--pin", default=str(DEFAULT_PIN))
    ap.add_argument("--platform", choices=("win32", "linux", "darwin"))
    ap.add_argument("--no-files", action="store_true", help="diagnostics only, check BUNDLE.json without inspecting installed files")
    ap.add_argument("--legacy-harness", action="store_true", help="explicitly verify an upstream-only rollback without the Strata layer")
    args = ap.parse_args(argv)
    pin = json.loads(Path(args.pin).read_text(encoding="utf-8"))
    failed = 0
    for target in args.targets:
        bad, what = check_target(target, pin, args.platform, not args.no_files, args.legacy_harness)
        print(f"{'FAIL' if bad else 'ok  '} {target}: {what}")
        for b in bad:
            print(f"       - {b}")
        failed += bool(bad)
    print(f"HARNESS GATE {'FAILED' if failed else 'OK'} ({len(args.targets) - failed} of {len(args.targets)} pass; pin {pin['commit'][:10]})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
