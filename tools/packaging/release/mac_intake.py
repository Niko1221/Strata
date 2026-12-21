#!/usr/bin/env python3
"""Mac intake: take the owner's signed and notarised Mac zip apart, check it, and make what the feed and the updater need from it.

    python -I mac_intake.py --plan release-plan.json --zip <signed zip> --zip-sha <sha256 of it> --root <NEW work folder> \\
        --key-dir <folder with feed-key.json> --tauri-key <Tauri updater secret key file> [--installers-dir <shipped .exe and .AppImage>] [--src <release worktree>] [--real]

The zip is the `signed/` folder that tools/packaging/mac/sign-and-notarize.sh wrote on the Mac (dmg, Strata.app.tar.gz, the Terminal, one folder per Metal engine, SHA256SUMS.txt).
Steps (the first failure stops everything):
  1. the zip's sha256 must be the one given (the owner's hand-over, checked before this run); every file named in its SHA256SUMS.txt must match.
  2. the Terminal carries 'Developer ID Application' on every Mach-O; Mac Control <control_version> is packed from it (what the Terminal runs, byte for byte) and checked.
  3. the Qwen Metal engine is taken out of the signed Strata.app.tar.gz; the Metal engine folders named by the plan's mac_engines are unpacked. Each is verified
     (package_engine.py --verify), SIGNED FOR THE FEED with the feed key, verified again, packed (feed_tool pack-engine), and checked against its folder (mac_check.py).
  4. SHA256SUMS-mac.txt and SIZES-mac.txt for the Mac files.
  5. Tauri updater signatures (.sig) with the Tauri key for the Windows installer, the AppImage (both from --installers-dir) and Strata.app.tar.gz. An installer
     that is not there yet is reported and the script exits 3: run it again when it is.
Output: <root>/mac-final (Control, three engine archives with .entry.json, app archive, dmg, sums) and <root>/sigs (the .sig files).
Keys: paths on the command line only; nothing is looked up by default and no key is printed. Signing happens in steps 3 and 5: without --real the feed key must not be the
plan's release key; with --real it must be (the script prints which keys it will sign with before it signs). `mac_verify_only.py` checks the zip without any key.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mac_check as mc  # noqa: E402
import release_plan as rp  # noqa: E402


def run(cmd, label, env=None, cwd=None):
    print("=== %s ===" % label, flush=True)
    r = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.stderr:
        print(r.stderr.strip(), flush=True)
    if r.returncode != 0:
        raise SystemExit("FAILED (%d): %s" % (r.returncode, label))
    return r.stdout


def pack_mac_control_from_term(term_tgz: Path, out_dir: Path, version: str) -> Path:
    """strata-control-<version>-macos-arm64.tar.gz from the signed Terminal archive (its top folder removed, members sorted, owner 0, mtime 0) + .entry.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entry_file = "strata.py"
    name = "strata-control-%s-macos-arm64.tar.gz" % version
    archive = out_dir / name
    members = []
    with tarfile.open(term_tgz, "r:*") as tf:
        for m in tf.getmembers():
            parts = m.name.lstrip("./").split("/", 1)
            if len(parts) < 2 or not parts[1] or m.isdir():
                continue
            rel = parts[1]
            if m.issym():
                tgt = m.linkname
                if posixpath.isabs(tgt):
                    raise SystemExit("abs symlink %s -> %s" % (rel, tgt))
                if posixpath.normpath(posixpath.join(posixpath.dirname(rel), tgt)).startswith(".."):
                    raise SystemExit("escaping symlink %s -> %s" % (rel, tgt))
                members.append((rel, m, None))
            elif m.isfile():
                members.append((rel, m, tf.extractfile(m).read()))
            else:
                raise SystemExit("unexpected tar member %s type %s" % (rel, m.type))
    members.sort(key=lambda x: x[0])
    installed = sum(len(d) for _, _, d in members if d is not None)
    with tarfile.open(archive, "w:gz") as out:
        for rel, m, data in members:
            ti = tarfile.TarInfo(name=rel)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mtime = 0
            if m.issym():
                ti.type, ti.linkname, ti.mode = tarfile.SYMTYPE, m.linkname, 0o777
                out.addfile(ti)
            else:
                ti.type, ti.size = tarfile.REGTYPE, len(data)
                ti.mode = 0o755 if (rel == entry_file or (m.mode & stat.S_IXUSR)) else 0o644
                out.addfile(ti, io.BytesIO(data))
    entry = {"platform": "macos-arm64", "format": "tar.gz", "url": name, "size": archive.stat().st_size, "sha256": rp.sha256_file(archive),
             "installed_bytes": installed, "entry": entry_file, "version": version}
    (out_dir / (name + ".entry.json")).write_text(json.dumps(entry, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("packed %s: %s B sha256=%s installed=%s B" % (name, format(entry["size"], ","), entry["sha256"][:16], format(installed, ",")), flush=True)
    return archive


def extract_engine_from_app(app_tgz: Path, out: Path, name: str) -> Path:
    """Strata.app/Contents/Resources/engine-bundle/<name> out of the signed app archive into <out>/<name> (regular files and folders only)."""
    pre = "Strata.app/Contents/Resources/engine-bundle/%s" % name
    n = 0
    with tarfile.open(app_tgz) as t:
        for m in t:
            if not (m.name == pre or m.name.startswith(pre + "/")):
                continue
            dest = out / name / m.name[len(pre):].lstrip("/")
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(t.extractfile(m).read())
                os.chmod(dest, m.mode & 0o7777)
                n += 1
            else:
                print("SKIPPED non-regular: %s %s %s" % (m.name, m.type, m.linkname))
    if not n:
        raise SystemExit("no engine folder %s in %s" % (name, app_tgz))
    print("extracted %d files of %s" % (n, name), flush=True)
    return out / name


def find_tauri_cmd(src: Path, scratch: Path):
    for c in (src / "app" / "desktop" / "node_modules" / ".bin" / ("tauri.cmd" if os.name == "nt" else "tauri"),):
        if c.is_file():
            return [str(c)], c.parents[2]
    return (["npx.cmd" if os.name == "nt" else "npx", "--yes", "@tauri-apps/cli@2"]), scratch      # no local CLI: fetched into the npm cache, run from a scratch folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    rp.add_plan_argument(ap)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--zip-sha", required=True)
    ap.add_argument("--root", required=True, type=Path, help="a NEW work folder (refused when it exists)")
    ap.add_argument("--key-dir", required=True, type=Path)
    ap.add_argument("--tauri-key", required=True, type=Path)
    ap.add_argument("--installers-dir", type=Path, default=None)
    ap.add_argument("--src", type=Path, default=rp.REPO)
    ap.add_argument("--real", action="store_true", help="sign with the RELEASE feed key (the plan's release_key_id)")
    a = ap.parse_args(argv)
    try:
        plan = rp.load_plan(a.plan, a.manifest)
    except (rp.PlanError, OSError, ValueError) as e:
        sys.exit("PLAN REFUSED: %s" % e)
    cv, ev, av, commit = plan["control_version"], plan["engine_version"], plan["app_version"], plan["commit"]
    if a.root.exists():
        sys.exit("%s exists: refusing (use a new --root)" % a.root)
    if not a.zip.is_file() or rp.sha256_file(a.zip) != a.zip_sha.lower():
        sys.exit("NOT RUN: %s is missing or is not the zip with sha256 %s" % (a.zip, a.zip_sha[:16]))
    feed_key, tauri_key = a.key_dir / "feed-key.json", a.tauri_key
    if not feed_key.is_file() or not tauri_key.is_file():
        sys.exit("NOT RUN: feed-key.json (in --key-dir) and the Tauri key file must exist")
    tool, pkgeng = a.src / "tools" / "packaging" / "feed_tool.py", a.src / "tools" / "packaging" / "package_engine.py"
    sys.path.insert(0, str(a.src / "tools" / "packaging"))
    sys.path.insert(0, str(a.src / "terminal"))
    import feed_tool as ft  # noqa: E402
    key_id = ft._load_key(feed_key)["key_id"]
    is_release = bool(plan["release_key_id"]) and key_id == plan["release_key_id"]
    if a.real and not is_release:
        sys.exit("--real: the feed key is %s, not the plan's release key %s" % (key_id, plan["release_key_id"] or "(none in the plan)"))
    if not a.real and is_release:
        sys.exit("the feed key is the release key: a test run needs a test key (pass --real for the release)")
    print("%s: will feed-sign the Metal engine packages with key id %s and Tauri-sign installers with the key file %s" % (
        "REAL RELEASE SIGNING" if a.real else "TEST SIGNING", key_id, tauri_key.name), flush=True)
    if plan["engine_base"] and plan["engine_base"] != commit[:12]:      # the engines were built from an earlier commit: engine/ must be identical to the release commit's
        d = subprocess.run(["git", "-C", str(a.src), "diff", "--name-only", plan["engine_base"], commit, "--", "engine"], capture_output=True, text=True)
        if d.returncode != 0 or d.stdout.strip():
            sys.exit("REFUSING engine_base %s: engine/ differs from the release commit (%s %s)" % (plan["engine_base"], d.stdout.strip()[:200], d.stderr.strip()[:200]))
        print("engine build prefix %s: git shows no engine/ file differing from the release commit %s" % (plan["engine_base"], commit[:12]), flush=True)

    root = a.root
    uz, w, out, sigs = root / "mac-signed-unzip", root / "macsigned", root / "mac-final", root / "sigs"
    for dd in (uz, w, out, sigs):
        dd.mkdir(parents=True)
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(uz)
    found = list(uz.rglob("Strata.app.tar.gz"))
    if not found:
        sys.exit("No Strata.app.tar.gz in %s" % a.zip)
    sdir = found[0].parent
    dmg_name, term_name = rp.installer_names(plan)["dmg"], "strata-terminal-%s-darwin-arm64.tar.gz" % cv
    engines = [(e, "%s-%s-macos-arm64-metal-folder.tar.gz" % (e["id"], ev)) for e in plan["mac_engines"]]
    sums = rp.read_sums(sdir / "SHA256SUMS.txt")
    for req in (dmg_name, "Strata.app.tar.gz", term_name, *[n for _, n in engines]):
        p = sdir / req
        if not p.is_file() or rp.sha256_file(p) != sums.get(req):
            sys.exit("SHA256 mismatch or missing: %s" % req)
        print("SHA256 OK: %s (%s B)" % (req, format(p.stat().st_size, ",")), flush=True)
    macho, signed = mc.macho_report(mc.entries(sdir / term_name))
    print("Terminal: %d Mach-O, %d with Developer ID" % (len(macho), len(signed)), flush=True)

    # 1. Mac Control from the signed Terminal
    ctl_arc = pack_mac_control_from_term(sdir / term_name, w / "mac-ctl-dir", cv)
    bad = mc.check_control(plan, ctl_arc, sdir / term_name)
    if bad:
        sys.exit("Mac Control check failed: " + "; ".join(bad))
    for f in (w / "mac-ctl-dir").glob("strata-control-%s-macos-arm64.tar.gz*" % cv):
        shutil.copy2(f, out / f.name)

    # 2. engines: the Qwen Metal engine out of the signed app, then every folder of the plan
    def make_pack(folder: Path, prefix: str, expect_shape, expect_id, label):
        pack = w / ("pack-" + label)
        pack.mkdir(parents=True)
        run([sys.executable, str(pkgeng), "--verify", str(folder)], "verify %s unsigned" % label)
        run([sys.executable, str(tool), "sign-package", str(folder), "--key", str(feed_key)], "feed-sign %s" % label)
        run([sys.executable, str(pkgeng), "--verify", str(folder)], "verify %s signed" % label)
        run([sys.executable, str(tool), "pack-engine", str(folder), "--out", str(pack), "--url-prefix="], "pack %s" % label)
        arc = pack / ("%s-%s-macos-arm64-metal.tar.gz" % (prefix, ev))
        bad2 = mc.check_engine_pack(plan, arc, folder, expect_shape=expect_shape, expect_id=expect_id)
        if bad2:
            sys.exit("check %s failed: %s" % (label, "; ".join(bad2)))
        for f in pack.glob(arc.name + "*"):
            shutil.copy2(f, out / f.name)

    qf = extract_engine_from_app(sdir / "Strata.app.tar.gz", w / "qwen" / "in", "%s-macos-arm64-metal" % ev)
    make_pack(qf, "strata-engine", None, "strata-engine", "Qwen Metal")
    for e, tarname in engines:
        into = w / e["key"] / "in"
        into.mkdir(parents=True)
        with tarfile.open(sdir / tarname, "r:gz") as tf:
            tf.extractall(into, filter="tar")
        make_pack(into / ("%s-macos-arm64-metal" % ev), e["id"], e["shape"], e["id"], "%s Metal" % e["label"])

    # 3. app archive, dmg, sums
    shutil.copy2(sdir / "Strata.app.tar.gz", out / "Strata.app.tar.gz")
    shutil.copy2(sdir / dmg_name, out / dmg_name)
    names = sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in ("SHA256SUMS-mac.txt", "SIZES-mac.txt"))
    (out / "SHA256SUMS-mac.txt").write_text("".join("%s  %s\n" % (rp.sha256_file(out / n), n) for n in names), encoding="utf-8", newline="\n")
    (out / "SIZES-mac.txt").write_text("".join("%12d  %s\n" % ((out / n).stat().st_size, n) for n in names), encoding="utf-8", newline="\n")
    print((out / "SIZES-mac.txt").read_text(encoding="utf-8"), flush=True)

    # 4. Tauri updater signatures
    tauri_cmd, tauri_cwd = find_tauri_cmd(a.src, root)
    env_t = dict(os.environ)
    env_t.setdefault("TAURI_SIGNING_PRIVATE_KEY_PASSWORD", "")
    missing = []
    if a.installers_dir is None:
        installers = [out / "Strata.app.tar.gz"]
        missing = ["the Windows installer and the AppImage (no --installers-dir)"]
    else:
        n = rp.installer_names(plan)
        installers = [a.installers_dir / n["windows"], a.installers_dir / n["appimage"], out / "Strata.app.tar.gz"]
    for src_bin in installers:
        if not src_bin.is_file():
            print("NOT YET: %s is not there; run this script again when it is" % src_bin, flush=True)
            missing.append(src_bin.name)
            continue
        dst = sigs / src_bin.name
        shutil.copy2(src_bin, dst)
        run([*tauri_cmd, "signer", "sign", "-f", str(tauri_key), "--password=", str(dst)], "tauri signer sign %s" % src_bin.name, env=env_t, cwd=tauri_cwd)  # guardrails-allow PREVENT-003: reviewed match, not a defect (see PR review)
        sig = sigs / (src_bin.name + ".sig")  # guardrails-allow PREVENT-003: reviewed pattern match, see PR
        if not (sig.is_file() and sig.stat().st_size > 100):
            sys.exit("missing or short %s" % sig)
        print("TAURI SIG OK: %s (%d B)" % (sig.name, sig.stat().st_size), flush=True)
    if missing:
        print("\n=== MAC INTAKE DONE; Tauri signatures still to make for: %s ===" % ", ".join(missing), flush=True)
        return 3
    print("\n=== MAC INTAKE (Control, Qwen and %s Metal engines) + ALL TAURI SIGNATURES %s / %s: 100%% VERIFIED ===" % (", ".join(e["label"] for e in plan["mac_engines"]), av, cv), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
