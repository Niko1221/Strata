#!/usr/bin/env python3
"""Assemble the upload folder of a release (or of a private release candidate): sign the packages, build both feeds, write the sums.

    python -I assemble_release.py --plan release-plan.json --key-dir <folder with feed-key.json> --out <new folder> \\
        --pkg <unsigned engine package folder> [--pkg ...] --ctl <strata-control-*.zip|.tar.gz> [--ctl ...] [--packed <signed engine archive>] \\
        [--app-dir <installers + their .sig>] [--tauri-pub <updater public key file>] [--src <release worktree>] [--real]

Nothing signs by default and no key location is built in: the key folder is a required argument, and the script prints which key id it signs with.
  * test run (no --real): the key must NOT be the plan's release_key_id. Packages and feeds are signed with the test key, the feeds expire in 60 days.
  * --real: the key folder must hold the plan's release_key_id (a plan without one refuses --real). The script says what it signs, then signs every package
    and both feeds with it; no expiry. Use it only for the final folder and only on the machine that holds the release key.
What it does:
  1. every --pkg is an UNSIGNED package folder (strata-engine, strata-inkling, strata-ling32, as built from the release commit). It is checked against its own manifest
     (verify_pkg_manifest.py, incl. the glibc floor of the plan), copied into <out>.work (files hard-linked, the manifest a real copy, so the builder's folder never
     changes), signed (feed_tool.sign_package) and archived (feed_tool.pack_engine) into <out>/UPLOAD with flat names. Its version must be the plan's engine_version.
  2. every --ctl is a Control archive made by feed_tool.py pack-control with its <name>.entry.json beside it; its version must be the plan's control_version.
  3. every --packed is an engine archive that is already signed (the Mac Metal engines from mac_intake.py) with its .entry.json beside it.
  4. carried from the previous release's live feeds (plan previous.feeds_dir): every engine / shape-engine entry that a `carried` rule of the plan covers (longest prefix
     wins) and that this run did not rebuild, with an ABSOLUTE url into the rule's release; the drafters and the dsv41 member. Control entries are never carried.
  5. app member + latest.json only when --app-dir holds the installers with their Tauri .sig files (and --tauri-pub the updater PUBLIC key text); installers the
     plan leaves out (`without`) are not looked for.
  6. both feeds (sequence = the plan's feed_sequence_min), install-manifest.txt, install.sh / install.ps1 from the release commit, SHA256SUMS.txt.
Refuses an --out that exists, a --src whose HEAD is not the plan's commit or whose tracked files changed. The result goes through check_release.py.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_plan as rp  # noqa: E402


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def absolute_url(plan, rule, name):
    return "https://github.com/%s/releases/download/%s/%s" % (plan["repo"], rule["tag"], name)


def carry_entries(plan, live_feed, rebuilt):
    """[(entry, is_shape)] of the live feed's engine / shape-engine packages that the plan's carried rules cover and that were not rebuilt in this run."""
    sys.path.insert(0, str(HERE))
    import check_release as cr  # noqa: E402
    out = []
    for member, is_shape in (("engine", False), ("shape_engines", True)):
        for p in live_feed.get(member, {}).get("packages", []):
            name = p["url"].rsplit("/", 1)[-1]
            rule = cr.carried_rule(plan, name)
            if rule is None or p.get("version") != rule["version"] or name in rebuilt:
                continue
            e = dict(p)
            e["url"] = absolute_url(plan, rule, name)
            out.append((e, is_shape))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    rp.add_plan_argument(ap)
    ap.add_argument("--src", type=Path, default=rp.REPO, help="the release worktree (HEAD must be the plan's commit); default: the checkout this script is in")
    ap.add_argument("--key-dir", required=True, type=Path, help="folder with feed-key.json (the SECRET feed key; read by feed_tool only, never printed)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pkg", action="append", type=Path, default=[])
    ap.add_argument("--ctl", action="append", type=Path, default=[])
    ap.add_argument("--packed", action="append", type=Path, default=[])
    ap.add_argument("--app-dir", type=Path, default=None)
    ap.add_argument("--tauri-pub", type=Path, default=None)
    ap.add_argument("--app-url-base", default=None, help="TEST runs only: the base url latest.json gives the installers (for example http://127.0.0.1:19080/); default the GitHub latest-download address")
    ap.add_argument("--retain-dir", type=Path, default=None, help="folder holding the files of the plan's held_install_lines (the archive of a platform this release ships no Control for); each is copied into UPLOAD after its size and sha256 are checked against the line")
    ap.add_argument("--expires-days", type=int, default=None, help="feed expiry (default: 60 for a test run, none with --real)")
    ap.add_argument("--real", action="store_true", help="sign with the RELEASE key: the key folder must hold the plan's release_key_id")
    a = ap.parse_args(argv)
    try:
        plan = rp.load_plan(a.plan, a.manifest)
    except (rp.PlanError, OSError, ValueError) as e:
        sys.exit("PLAN REFUSED: %s" % e)
    av, cv, ev = plan["app_version"], plan["control_version"], plan["engine_version"]
    out, work = a.out, Path(str(a.out) + ".work")
    up = out / "UPLOAD"
    for p in (out, work):
        if p.exists():
            sys.exit("%s exists: refusing (use a new --out)" % p)
    sys.path.insert(0, str(a.src / "tools" / "packaging"))
    sys.path.insert(0, str(a.src / "terminal"))
    import feed_tool as ft  # noqa: E402
    from strata_control import feed as feedmod  # noqa: E402

    def git(*x):
        return subprocess.run(["git", "-C", str(a.src), *x], capture_output=True, text=True).stdout.strip()

    key_file = a.key_dir / "feed-key.json"
    if not key_file.is_file():
        sys.exit("no feed-key.json in %s" % a.key_dir)
    key = ft._load_key(key_file)
    is_release_key = bool(plan["release_key_id"]) and key["key_id"] == plan["release_key_id"]
    if a.real:
        if not plan["release_key_id"]:
            sys.exit("--real needs release_key_id in the plan")
        if not is_release_key:
            sys.exit("--real: the key in %s is %s, not the plan's release key %s" % (a.key_dir, key["key_id"], plan["release_key_id"]))
    elif is_release_key:
        sys.exit("the key in %s is the release key: a test run must use a test key (pass --real for the release)" % a.key_dir)
    expires = a.expires_days if a.expires_days is not None else (0 if a.real else 60)
    trusted = {key["key_id"]: base64.b64decode(key["public"])}
    print("%s: %d package folder(s), %d Control archive(s), %d signed archive(s) will be signed / packed into %s with key id %s%s; feeds %s, %s" % (
        "REAL RELEASE SIGNING" if a.real else "TEST SIGNING", len(a.pkg), len(a.ctl), len(a.packed), up, key["key_id"], " (the RELEASE key)" if a.real else " (a test key)",
        plan["feed_sequence_min"]["strata-feed.json"], plan["feed_sequence_min"]["strata-feed-linux-aarch64.json"]), flush=True)
    head, commit = git("rev-parse", "HEAD"), plan["commit"]
    if head != commit:
        sys.exit("--src HEAD %s is not the plan's release commit %s" % (head[:12], commit[:12]))
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("%s has uncommitted changes in tracked files" % a.src)
    print("GATE-SRC-COMMIT %s (worktree HEAD, tracked files clean)" % commit, flush=True)

    live = json.loads((Path(plan["previous"]["feeds_dir"]) / "strata-feed.json").read_text(encoding="utf-8"))
    live_arm = json.loads((Path(plan["previous"]["feeds_dir"]) / "strata-feed-linux-aarch64.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    up.mkdir()
    stage = work / "stage"
    d = {n: stage / n for n in ("engine", "shapes", "control", "drafters", "engine-arm", "shapes-arm", "control-arm")}
    for p in d.values():
        p.mkdir(parents=True)
    rebuilt = set()

    # 1. engine packages: verify, copy (hard links, manifest real), sign, pack
    for i, folder in enumerate(a.pkg):
        if not (folder / "engine-component.json").is_file():
            sys.exit("%s is not a package folder (no engine-component.json)" % folder)
        r = subprocess.run([sys.executable, "-I", str(HERE / "verify_pkg_manifest.py"), str(folder), "--plan", str(a.plan)], capture_output=True, text=True)
        print((r.stdout.strip().splitlines() or [""])[0], flush=True)
        if r.returncode:
            sys.exit("%s: the package is not complete against its own manifest: %s" % (folder, " | ".join(r.stdout.splitlines())))
        wf = work / "signed" / ("%02d" % i) / folder.name
        shutil.copytree(folder, wf, copy_function=lambda s, t: shutil.copy2(s, t) if Path(s).name == "engine-component.json" else link_or_copy(s, t))
        ft.sign_package(wf, key)
        e = ft.pack_engine(wf, up, "tar.gz", url_prefix="")
        sub = ("shapes" if e.get("shape") else "engine") + ("-arm" if e["platform"].endswith("aarch64") else "")
        shutil.move(str(up / (e["url"] + ".entry.json")), str(d[sub] / (e["url"] + ".entry.json")))
        rebuilt.add(e["url"])
        print("PACKAGE %s version %s shape %s %s B sha256 %s (source folder %s)" % (e["url"], e["version"], e.get("shape") or "-", format(e["size"], ","), e["sha256"], folder), flush=True)
        if e["version"] != ev:
            sys.exit("%s: version %s is not the plan's engine_version %s" % (e["url"], e["version"], ev))

    # 2. Control archives
    for c in a.ctl:
        e = json.loads(Path(str(c) + ".entry.json").read_text(encoding="utf-8"))
        if e["version"] != cv or e["url"] != c.name or e["sha256"] != rp.sha256_file(c):
            sys.exit("%s.entry.json does not match %s (version %s, plan %s)" % (c, c.name, e["version"], cv))
        link_or_copy(c, up / c.name)
        (d["control-arm" if e["platform"] == "linux-aarch64" else "control"] / (c.name + ".entry.json")).write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")
        print("CONTROL %s %s B sha256 %s" % (c.name, format(c.stat().st_size, ","), e["sha256"]), flush=True)

    # 3. already signed engine archives
    for pk in a.packed:
        e = json.loads(Path(str(pk) + ".entry.json").read_text(encoding="utf-8"))
        if e["version"] != ev or e["url"] != pk.name or e["sha256"] != rp.sha256_file(pk):
            sys.exit("%s.entry.json does not match %s (version %s, plan %s)" % (pk, pk.name, e["version"], ev))
        link_or_copy(pk, up / pk.name)
        sub = ("shapes" if e.get("shape") else "engine") + ("-arm" if str(e["platform"]).endswith("aarch64") else "")
        (d[sub] / (pk.name + ".entry.json")).write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")
        rebuilt.add(pk.name)
        print("PACKED %s version %s shape %s %s B sha256 %s" % (pk.name, e["version"], e.get("shape") or "-", format(pk.stat().st_size, ","), e["sha256"]), flush=True)

    # 4. carried from the previous release's live feeds
    carried = 0
    for feed, sd, shd in ((live, d["engine"], d["shapes"]), (live_arm, d["engine-arm"], d["shapes-arm"])):
        for e, is_shape in carry_entries(plan, feed, rebuilt):
            (shd if is_shape else sd).joinpath(e["url"].rsplit("/", 1)[-1] + ".entry.json").write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")
            carried += 1
    for p in live.get("drafters", {}).get("packages", []):
        (d["drafters"] / (p["url"].rsplit("/", 1)[-1] + ".entry.json")).write_text(json.dumps(p, indent=1) + "\n", encoding="utf-8")
    print("CARRIED %d package entr%s from %s (plus the drafters and the dsv41 member)" % (carried, "y" if carried == 1 else "ies", plan["previous"]["tag"]), flush=True)

    # 5. app member
    app_json = work / "tauri-latest.json"
    have_app = False
    names = rp.installer_names(plan)
    latest = "https://github.com/%s/releases/latest/download/" % plan["repo"]
    if a.app_url_base:
        if a.real:
            sys.exit("--app-url-base is for a local TEST feed only (never with --real)")
        latest = a.app_url_base.rstrip("/") + "/"       # a local test feed: latest.json names the installers on the local server (QA's sandbox update)
    if a.app_dir and "installers" not in plan["without"]:
        pub = a.tauri_pub.read_text(encoding="utf-8").strip() if a.tauri_pub else None
        targets = {"windows-x86_64": names["windows"]}
        if "macapp" not in plan["without"]:
            targets["darwin-aarch64"] = names["mac_app"]
        if "appimage" not in plan["without"]:
            targets["linux-x86_64"] = names["appimage"]
        for target, fn in targets.items():
            f, s = a.app_dir / fn, a.app_dir / (fn + ".sig")
            if not f.is_file() or not s.is_file():
                print("APP %s: %s or its .sig missing: left out of the app member" % (target, fn), flush=True)
                continue
            ent = ft.set_app_platform(app_json, target=target, archive=f, signature_file=s, url=latest + fn, version=av, pubkey=pub)
            link_or_copy(f, up / fn)
            link_or_copy(s, up / (fn + ".sig"))
            print("APP %s: %s %s B sha256 %s" % (target, fn, format(ent["size"], ","), rp.sha256_file(f)), flush=True)
            have_app = True
        dmg = a.app_dir / names["dmg"]
        if "dmg" not in plan["without"] and dmg.is_file():
            link_or_copy(dmg, up / dmg.name)
            print("DMG %s %s B sha256 %s" % (dmg.name, format(dmg.stat().st_size, ","), rp.sha256_file(dmg)), flush=True)

    # 6. feeds
    seq, arm_seq = plan["feed_sequence_min"]["strata-feed.json"], plan["feed_sequence_min"]["strata-feed-linux-aarch64.json"]
    rel, rel_arm = work / "RELEASE", work / "RELEASE-arm"
    ft.build_feed(rel, key=key, sequence=seq, engine_dir=d["engine"], shapes_dir=d["shapes"], control_dir=d["control"], app_json=app_json if have_app else None,
                  drafters_dir=d["drafters"], dsv41_member=live.get("dsv41"), expires_days=expires)
    ft.build_feed(rel_arm, key=key, sequence=arm_seq, engine_dir=d["engine-arm"], shapes_dir=d["shapes-arm"], control_dir=d["control-arm"],
                  drafters_dir=d["drafters"], dsv41_member=live_arm.get("dsv41"), expires_days=expires)
    for dd, want in ((rel, seq), (rel_arm, arm_seq)):
        loaded = feedmod.verify_and_parse((dd / "strata-feed.json").read_bytes(), (dd / "strata-feed.json.sig").read_bytes(), source=str(dd / "strata-feed.json"), trusted=trusted)
        print("FEED ok: seq %s key %s engines=%d shapes=%d control=%d app=%s" % (loaded.sequence, loaded.key_id, len(loaded.engine), len(loaded.shape_engines), len(loaded.control),
                                                                              loaded.app.version if loaded.app else None), flush=True)
        if loaded.sequence != want:
            sys.exit("feed sequence mismatch")
    link_or_copy(rel / "strata-feed.json", up / "strata-feed.json")
    link_or_copy(rel / "strata-feed.json.sig", up / "strata-feed.json.sig")
    link_or_copy(rel_arm / "strata-feed.json", up / "strata-feed-linux-aarch64.json")
    link_or_copy(rel_arm / "strata-feed.json.sig", up / "strata-feed-linux-aarch64.json.sig")
    if have_app:
        link_or_copy(rel / "app" / "latest.json", up / "latest.json")
    main_lines = [ln for ln in (rel / "install-manifest.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (rel / "install-manifest.txt").is_file() else []
    arm_lines = [ln for ln in (rel_arm / "install-manifest.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (rel_arm / "install-manifest.txt").is_file() else []
    held = list(plan.get("held_install_lines") or [])
    for ln in held:
        plat, _ver, fname, hsha, hsize = ln.split()
        if a.retain_dir is None or not (a.retain_dir / fname).is_file():
            sys.exit("held install line of %s: --retain-dir must hold %s" % (plat, fname))
        src_f = a.retain_dir / fname
        if src_f.stat().st_size != int(hsize) or rp.sha256_file(src_f) != hsha:
            sys.exit("held install line of %s: %s differs from the line (size, sha256)" % (plat, fname))
        link_or_copy(src_f, up / fname)
        print("RETAINED %s %s B sha256 %s (held install line of %s)" % (fname, format(int(hsize), ","), hsha, plat), flush=True)
    # the order of the live install-manifest.txt: the main feed's lines and the held ones by platform name, the aarch64 lines last
    man_lines = sorted(main_lines + held, key=lambda ln: ln.split()[0]) + arm_lines
    (up / "install-manifest.txt").write_text("".join(ln + "\n" for ln in man_lines), encoding="utf-8", newline="\n")
    for n in ("install.sh", "install.ps1"):
        r = subprocess.run(["git", "-C", str(a.src), "show", "%s:tools/packaging/%s" % (commit, n)], capture_output=True)
        if r.returncode:
            sys.exit("git show %s failed" % n)
        (up / n).write_bytes(r.stdout)
    files = sorted(p.name for p in up.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (up / "SHA256SUMS.txt").write_text("".join("%s  %s\n" % (rp.sha256_file(up / n), n) for n in files), encoding="utf-8", newline="\n")
    total = sum(p.stat().st_size for p in up.iterdir())
    print("folder %s: %d files, %s B (%.2f GiB), key %s, commit %s" % (up, len(files) + 1, format(total, ","), total / 2**30, key["key_id"], commit), flush=True)
    print("next: python -I check_release.py --plan %s --upload %s%s" % (a.plan, up, "" if a.real else " --pub <the test key's feed-key.pub.json>"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
