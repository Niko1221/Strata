#!/usr/bin/env python3
"""Publish check: every installer in the upload folder ships the pinned Harness (commit, version, all Strata patches, patched bytes).

0.2.23 and 0.2.24 shipped three different Harness bundles; the Windows installer lacked the fixes for two issues. This runs tools/packaging/check_harness_bundle.py
(from the release tree) on what is in the upload folder, with the pin of that same tree (app/desktop/harness-pin.json).

    python -I check_harness.py --upload <UPLOAD folder> --src <release worktree> [--plan release-plan.json] [--win-folder <installed or extracted Windows install>]
                               [--appimage-log <log of the gate run on a Linux box>]

  Strata-*-windows-x64-setup.exe   read with 7-Zip when it is on this PC; otherwise give --win-folder (the install folder of that exact setup.exe, e.g. the silent
                                   install into a sandbox that the Windows QA step makes): the check then reads that folder and says so. Neither: FAIL.
  Strata-*-linux-x86_64.AppImage   read with unsquashfs (run this on Linux, or on a box that has squashfs-tools). A PC without it gives --appimage-log, the log of
                                   check_harness_bundle.py on a Linux box: it must name the sha256 of THIS AppImage and say HARNESS GATE OK.
  Strata.app.tar.gz                the macOS app archive of the same Strata.app that is in the DMG: read directly.
  Strata-*-macos-arm64.dmg         read with 7-Zip when present; otherwise only a WARNING (the DMG is checked on the Mac by mac/mac_dmgcheck.sh, which mounts it and runs this gate).
With --plan the installers the plan leaves out (without: appimage, dmg, installers) are not required. Exit 0 and "HARNESS OK" only if every required target passed;
a missing installer is a failure.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upload", required=True, type=Path)
    ap.add_argument("--src", required=True, type=Path, help="the release worktree (HEAD = the release commit)")
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--win-folder", type=Path, default=None)
    ap.add_argument("--appimage-log", type=Path, default=None)
    a = ap.parse_args(argv)
    without = set(json.loads(a.plan.read_text(encoding="utf-8")).get("without", [])) if a.plan else set()

    gate_path = a.src / "tools" / "packaging" / "check_harness_bundle.py"
    pin_path = a.src / "app" / "desktop" / "harness-pin.json"
    if not gate_path.is_file() or not pin_path.is_file():
        sys.exit("the release tree %s has no tools/packaging/check_harness_bundle.py or app/desktop/harness-pin.json" % a.src)
    spec = importlib.util.spec_from_file_location("check_harness_bundle", gate_path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    bad, warn = [], []

    def one(label, target, platform, required=True):
        problems, what = gate.check_target(str(target), pin, platform)
        if problems:
            if what == "unreadable" and not required:
                warn.append("%s: %s" % (label, problems[0]))
                print("warn %s: %s" % (label, problems[0]))
                return "unreadable"
            bad.extend("%s: %s" % (label, p) for p in problems)
            print("FAIL %s: %s" % (label, what))
            for p in problems:
                print("       - %s" % p)
            return "fail"
        print("ok   %s: %s" % (label, what))
        return "ok"

    def find(pattern):
        hits = sorted(a.upload.glob(pattern))
        if len(hits) != 1:
            bad.append("%s: %d files in %s, expected exactly 1" % (pattern, len(hits), a.upload))
            print("FAIL %s: %d files" % (pattern, len(hits)))
            return None
        return hits[0]

    exe = find("Strata-*-windows-x64-setup.exe")
    if exe and one(exe.name, exe, "win32", required=a.win_folder is None) == "unreadable" and a.win_folder is not None:
        print("     (the setup.exe could not be opened here; reading its install folder %s instead)" % a.win_folder)
        one("%s via install folder" % exe.name, a.win_folder, "win32")
    if "appimage" not in without:
        img = find("Strata-*-linux-x86_64.AppImage")
        if img:
            if a.appimage_log is not None and a.appimage_log.is_file():
                hh = hashlib.sha256()
                with open(img, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 22), b""):
                        hh.update(b)
                txt = a.appimage_log.read_text(encoding="utf-8", errors="replace")
                if hh.hexdigest() in txt and "HARNESS GATE OK" in txt and "FAIL" not in txt:
                    print("ok   %s: read on a Linux box (log %s names sha256 %s... and says HARNESS GATE OK)" % (img.name, a.appimage_log.name, hh.hexdigest()[:16]))
                else:
                    bad.append("%s: the log %s does not name this file's sha256 with HARNESS GATE OK" % (img.name, a.appimage_log))
                    print("FAIL %s: the Linux log does not match this file" % img.name)
            else:
                one(img.name, img, "linux")
    app = a.upload / "Strata.app.tar.gz"
    if "macapp" in without:
        print("skip Strata.app.tar.gz: the plan says without: macapp (the Mac app stays on the earlier release)")
    elif app.is_file():
        one(app.name, app, "darwin")
    else:
        bad.append("Strata.app.tar.gz: not in the upload folder")
        print("FAIL Strata.app.tar.gz: missing")
    if "dmg" not in without:
        dmg = find("Strata-*-macos-arm64.dmg")
        if dmg:
            one(dmg.name, dmg, "darwin", required=False)
    if bad:
        print("HARNESS FAILED:")
        for b in bad:
            print("  -", b)
        return 1
    for w in warn:
        print("WARNING: %s (covered by Strata.app.tar.gz and mac/mac_dmgcheck.sh)" % w)
    print("HARNESS OK (pin %s, %d patches)" % (pin["commit"][:10], len(pin["patches"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
