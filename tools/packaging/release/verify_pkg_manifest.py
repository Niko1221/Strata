#!/usr/bin/env python3
"""Is an engine package folder complete? Every file against the package's own manifest (engine-component.json).

    python -I verify_pkg_manifest.py <package folder> [--expect-files N] [--expect-exe <sha256>] [--plan release-plan.json | --glibc-max 2.35 | --no-glibc]

Checks: each listed file is present with the listed size and sha256, no file on disk is unlisted, the file count (listed + the manifest) equals what the builder
reported (--expect-files), the entrypoint has the expected sha256 (--expect-exe). For a Linux package every ELF file must run on the glibc floor: the highest
GLIBC_x.y symbol version it needs (the strings in its version-needs table) may not be above --glibc-max (default per platform: the plan's glibc_floor, else
x86_64 2.35 = Ubuntu 22.04 and aarch64 2.38). This is the manifest and floor check, not the import check (tools/packaging/binary_deps.py).
Prints PKG-SHA lines (the manifest and the entrypoint: the GATE-BIN of what was received); exit 0 and PKG-MANIFEST-OK only if everything matches.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import sys

_PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PACK_DIR not in sys.path:
    sys.path.insert(0, _PACK_DIR)
import hip_runtime_check  # noqa: E402

GLIBC_RE = re.compile(rb"GLIBC_(\d+)\.(\d+)")
DEFAULT_FLOOR = {"linux-x86_64": "2.35", "linux-aarch64": "2.38"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def elf_glibc(path):
    """Highest (major, minor) GLIBC version an ELF file needs; (0, 0) for a file that is not ELF or needs none."""
    found, tail = (0, 0), b""
    with open(path, "rb") as fh:
        if fh.read(4) != b"\x7fELF":
            return found
        fh.seek(0)
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            buf = tail + chunk
            for m in GLIBC_RE.finditer(buf):
                v = (int(m.group(1)), int(m.group(2)))
                if v > found:
                    found = v
            tail = buf[-24:]
    return found


def check_folder(root, expect_files=0, expect_exe="", glibc_max="", floors=None, no_glibc=False,
                 hip_probe=False, require_gpu=False):
    """-> (problems, info lines)."""
    man_path = os.path.join(root, "engine-component.json")
    with open(man_path, encoding="utf-8-sig") as f:
        man = json.load(f)
    bad, info = [], []
    listed = {e["path"].replace("\\", "/"): e for e in man["files"]}
    for rel, e in sorted(listed.items()):
        p = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(p):
            bad.append("missing " + rel)
        elif os.path.getsize(p) != e["bytes"]:
            bad.append("size differs %s: %d vs %d" % (rel, os.path.getsize(p), e["bytes"]))
        elif sha(p) != e["sha256"]:
            bad.append("sha256 differs " + rel)
    on_disk = set()
    for dp, dn, fn in os.walk(root):
        for f in fn:
            on_disk.add(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))
    for x in sorted(on_disk - set(listed) - {"engine-component.json"}):
        bad.append("unlisted file " + x)
    info.append("package %s: %d listed files + manifest = %d expected on disk; %d found on disk; total listed bytes %d" % (
        os.path.basename(root.rstrip("/\\")), len(listed), len(listed) + 1, len(on_disk), sum(e["bytes"] for e in listed.values())))
    if expect_files and len(on_disk) != expect_files:
        bad.append("file count %d, builder says %d" % (len(on_disk), expect_files))
    plat = str(man.get("platform", ""))
    if plat.startswith("linux") and not no_glibc:
        gmax = glibc_max or (floors or DEFAULT_FLOOR).get(plat) or DEFAULT_FLOOR.get(plat, "2.35")
        floor = tuple(int(x) for x in gmax.split("."))
        worst = (0, 0)
        for rel in sorted(listed):
            p = os.path.join(root, *rel.split("/"))
            if not os.path.isfile(p):
                continue
            found = elf_glibc(p)
            worst = max(worst, found)
            if found > floor:
                bad.append("%s needs GLIBC_%d.%d, above the floor %s" % (rel, found[0], found[1], gmax))
        info.append("GLIBC max needed by the ELF files of this package: %d.%d (floor %s)" % (worst[0], worst[1], gmax))
    if plat.startswith("linux") and man.get("backend") == "hip":
        bad += hip_runtime_check.check_folder(root)
        if hip_probe:
            probe_bad, probe_info = hip_runtime_check.probe_folder(root, require_gpu=require_gpu)
            bad += probe_bad
            if probe_info.get("ok"):
                info.append("HIP probe ok (hsa_init=0, hip_devices=%s, rocr=%s)" % (
                    probe_info.get("device_count"), probe_info.get("rocr_build_id", "unknown")))
            elif probe_info.get("skipped_no_kfd") and not probe_bad:
                info.append("HIP probe skipped (/dev/kfd absent)")
    if plat in ("windows-x86_64", "linux-x86_64") and man.get("backend") == "sycl" and man.get("shape") == "q4_lite":
        archs = [str(a) for a in (man.get("archs") or [])]
        if "spir64" not in archs and "intel-arc" not in archs:
            missing_bmg = [a for a in ("bmg-g31", "bmg-g21") if a not in archs]
            if missing_bmg:
                bad.append("%s sycl q4_lite package archs %s missing %s (build with --aot bmg-g31,bmg-g21)" % (plat, archs, ", ".join(missing_bmg)))
    ent = man.get("entrypoint")
    ent_sha = sha(os.path.join(root, ent)) if ent and os.path.isfile(os.path.join(root, ent)) else "-"
    info.append("PKG-SHA manifest %s  entrypoint %s %s" % (sha(man_path), ent, ent_sha))
    if expect_exe and ent_sha != expect_exe:
        bad.append("entrypoint sha256 %s is not the expected %s" % (ent_sha, expect_exe))
    return bad, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--expect-files", type=int, default=0)
    ap.add_argument("--expect-exe", default="")
    ap.add_argument("--plan", help="release plan: its glibc_floor per platform")
    ap.add_argument("--glibc-max", default="", help="highest GLIBC_x.y any ELF file may need (overrides the floor)")
    ap.add_argument("--no-glibc", action="store_true")
    ap.add_argument("--hip-probe", action="store_true", help="for Linux HIP packages: run isolated env -i hsa_init() + hipGetDeviceCount() probe")
    ap.add_argument("--require-gpu", action="store_true", help="with --hip-probe: fail if /dev/kfd is absent or hipGetDeviceCount() < 1")
    a = ap.parse_args(argv)
    floors = json.load(open(a.plan, encoding="utf-8")).get("glibc_floor") if a.plan else None
    bad, info = check_folder(a.folder, a.expect_files, a.expect_exe, a.glibc_max, floors, a.no_glibc,
                             hip_probe=a.hip_probe, require_gpu=a.require_gpu)
    print("\n".join(info))
    if bad:
        print("PKG-MANIFEST-FAILED")
        for b in bad[:30]:
            print("  -", b)
        return 1
    print("PKG-MANIFEST-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
