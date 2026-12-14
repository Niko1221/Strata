#!/usr/bin/env python3
"""VERIFY-ONLY check of the owner's signed Mac zip: no key, no signing, no network, nothing written outside the verify folder.

    python -I mac_verify_only.py --plan release-plan.json --zip <signed zip> --zip-sha <sha256> --kit-zip <the unsigned kit zip you sent> --verify-dir <NEW folder> [--feed <assembled strata-feed.json>]

Checks: the zip's sha256; the zip's own SHA256SUMS for the dmg, the app archive, the Terminal and every Metal engine folder of the plan; every notary log says Accepted
with no issue (app, dmg, terminal and at least one per engine); self-test.json says ok; every Mach-O of the Terminal, the app archive and the engine folders carries
'Developer ID Application'; VERSION / COMMIT of the Terminal and of the app's Control; the Info.plist version; the build ids of the Qwen Metal engine (inside the app) and of
the engine folders (the plan's engine_base / release commit / extra_build_ids, or a Metal build id the assembled feed already lists: --feed); against the unsigned kit: the
same member names and byte-identical non-Mach-O files in the Terminal and the engine folders (an engine-component.json may differ only in its `files` list), and
Mach-O files that are larger when signed or re-signed in place.
Exit 0 and "MAC VERIFY-ONLY OK" only if nothing failed.
"""
import argparse
import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_check as C  # noqa: E402
import release_plan as rp  # noqa: E402


def say(s):
    print(s, flush=True)


def compare(label, signed_e, unsigned_e, fails):
    a, b = set(signed_e), set(unsigned_e)
    if a != b:
        fails.append("%s: member names differ: only signed %s, only unsigned %s" % (label, sorted(a - b)[:5], sorted(b - a)[:5]))
    same = diff_nonmacho = bigger = smaller = 0
    for n in sorted(a & b):
        d1, d2 = signed_e[n]["data"], unsigned_e[n]["data"]
        if d1 is None or d2 is None:
            continue
        if d1[:4] in C.MACHO or d2[:4] in C.MACHO:
            if len(d1) > len(d2):
                bigger += 1
            elif d1 != d2 and d1[:4] in C.MACHO and C.DEVID in d1:
                smaller += 1       # a file that already carried an upstream signature (python / numpy libraries) is re-signed in place
            else:
                fails.append("%s: signed Mach-O %s is not larger and not re-signed (identical or no Developer ID)" % (label, n))
        elif d1 == d2:
            same += 1
        else:
            diff_nonmacho += 1
            if n.endswith("engine-component.json"):
                ms, mu = json.loads(d1), json.loads(d2)
                other = [k for k in set(ms) | set(mu) if k != "files" and ms.get(k) != mu.get(k)]
                if other:
                    fails.append("%s: %s: keys differ other than files: %s" % (label, n, other))
                base = n.rsplit("/", 1)[0] if "/" in n else ""
                for f in ms.get("files", []):
                    fe = signed_e.get((base + "/" if base else "") + f["path"])
                    if fe is None or fe["sha"] != f["sha256"] or fe["size"] != f["bytes"]:
                        fails.append("%s: signed manifest does not match the file %s" % (label, f["path"]))
            elif not n.endswith("_CodeSignature/CodeResources"):
                fails.append("%s: non-Mach-O file differs: %s" % (label, n))
    say("  %s: %d common names; non-Mach-O identical %d, differing %d; Mach-O larger when signed %d, re-signed in place %d" % (label, len(a & b), same, diff_nonmacho, bigger, smaller))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    rp.add_plan_argument(ap)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--zip-sha", required=True)
    ap.add_argument("--kit-zip", required=True, type=Path)
    ap.add_argument("--verify-dir", required=True, type=Path)
    ap.add_argument("--feed", type=Path, default=None)
    a = ap.parse_args(argv)
    plan = rp.load_plan(a.plan, a.manifest)
    v, p, commit = plan["control_version"], plan["app_version"], rp.mac_commit(plan)       # the Mac Terminal / app Control carry the plan's mac_control_commit when it differs from the release commit
    ev = plan["engine_version"]
    vdir = a.verify_dir
    fails = []
    extra_ids = set()
    if a.feed and a.feed.is_file():
        fd = json.loads(a.feed.read_text(encoding="utf-8"))
        for sec in ("engine", "shape_engines"):
            for pk in fd.get(sec, {}).get("packages", []):
                if str(pk.get("platform", "")).startswith("macos") and pk.get("version") == ev:
                    extra_ids.add(pk.get("build_id"))

    def build_ok(bid):
        return C.build_id_ok(plan, bid) or str(bid) in extra_ids

    got = rp.sha256_file(a.zip)
    say("signed zip sha256 %s %s" % (got, "OK" if got == a.zip_sha.lower() else "MISMATCH"))
    if got != a.zip_sha.lower():
        sys.exit("STOP: not the zip the owner handed over")
    if vdir.exists():
        sys.exit("%s exists: refusing (use a new --verify-dir)" % vdir)
    (vdir / "s").mkdir(parents=True)
    (vdir / "u").mkdir(parents=True)
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(vdir / "s")
    with zipfile.ZipFile(a.kit_zip) as z:
        z.extractall(vdir / "u")
    S, U = vdir / "s" / "signed", vdir / "u"
    say("signed zip members: " + ", ".join(sorted(x.name for x in S.iterdir())))
    summary = S / "RUN-SUMMARY.txt"
    if summary.is_file():
        say("\n== RUN-SUMMARY.txt\n" + summary.read_text(encoding="utf-8", errors="replace"))
    st = json.loads((S / "self-test.json").read_text(encoding="utf-8"))
    say("== self-test.json\n" + json.dumps({k: st[k] for k in list(st)[:12]}, indent=1)[:1500])
    if st.get("ok") is not True:
        fails.append("self-test.json ok is not true")

    say("\n== notary logs")
    logs = sorted(x.name for x in S.glob("notary-log-*.json"))
    for need in ("app", "dmg", "terminal"):
        if "notary-log-%s.json" % need not in logs:
            fails.append("notary-log-%s.json missing" % need)
    if sum(1 for n in logs if n not in ("notary-log-app.json", "notary-log-dmg.json", "notary-log-terminal.json")) < len(plan["mac_engines"]):
        fails.append("fewer than %d engine notary logs" % len(plan["mac_engines"]))
    for n in logs:
        j = json.loads((S / n).read_text(encoding="utf-8"))
        say("%s: status=%s issues=%s archiveFilename=%s" % (n, j.get("status"), j.get("issues"), j.get("archiveFilename")))
        if j.get("status") != "Accepted" or j.get("issues"):
            fails.append("notary log %s: %s %s" % (n, j.get("status"), j.get("issues")))

    say("\n== SHA256SUMS of the zip")
    sums = rp.read_sums(S / "SHA256SUMS.txt")
    for n, h in sums.items():
        ok = (S / n).is_file() and rp.sha256_file(S / n) == h
        say("  %s: %s" % (n, "OK" if ok else "FAIL"))
        if not ok:
            fails.append("SHA256SUMS " + n)
    term_name = "strata-terminal-%s-darwin-arm64.tar.gz" % v
    engines = [(e, "%s-%s-macos-arm64-metal-folder.tar.gz" % (e["id"], ev), "%s-%s-macos-arm64-metal-unsigned-folder.tar.gz" % (e["id"], ev)) for e in plan["mac_engines"]]
    for need in (rp.installer_names(plan)["dmg"], "Strata.app.tar.gz", term_name, *[e[1] for e in engines]):
        if need not in sums:
            fails.append("%s not in SHA256SUMS" % need)

    say("\n== Terminal")
    term = C.entries(S / term_name, strip_top=True)
    macho, signed = C.macho_report(term)
    say("  members %d; Mach-O %d; with Developer ID %d" % (len(term), len(macho), len(signed)))
    if not macho or len(signed) != len(macho):
        fails.append("Terminal: %d Mach-O, %d signed; unsigned: %s" % (len(macho), len(signed), sorted(set(macho) - set(signed))[:5]))
    ver = (term.get("VERSION") or {}).get("data", b"").decode().strip()
    com = (term.get("COMMIT") or {}).get("data", b"").decode().strip()
    say("  VERSION %s COMMIT %s" % (ver, com))
    if ver != v or com != commit:
        fails.append("Terminal VERSION/COMMIT %s/%s" % (ver, com))
    uterm = C.entries(U / term_name, strip_top=True)

    eng_entries = {}
    for e, sname, uname in engines:
        key, label = e["key"], e["label"]
        say("\n== %s Metal engine folder" % label)
        for tarname, suffix, base in ((S / sname, "s", S), (U / uname, "u", U)):
            (vdir / ("%s-%s" % (key, suffix))).mkdir()
            with tarfile.open(tarname) as t:
                t.extractall(vdir / ("%s-%s" % (key, suffix)), filter="tar")
        es, eu = C.dir_entries(vdir / (key + "-s")), C.dir_entries(vdir / (key + "-u"))
        eng_entries[label] = (es, eu)
        mi, si = C.macho_report(es)
        say("  files %d; Mach-O %d; with Developer ID %d" % (len(es), len(mi), len(si)))
        if not mi or len(si) != len(mi):
            fails.append("%s folder: %d Mach-O, %d signed" % (label, len(mi), len(si)))
        for k in es:
            if k.endswith("engine-component.json"):
                m = json.loads(es[k]["data"])
                say("  %s: id=%s shape=%s version=%s build_id=%s signature=%s" % (k, m.get("id"), m.get("shape"), m.get("version"), m.get("build_id"), "yes" if m.get("signature") else "none"))
                if m.get("version") != ev or not build_ok(m.get("build_id")):
                    fails.append("%s folder manifest %s %s" % (label, m.get("version"), m.get("build_id")))

    say("\n== against the unsigned kit")
    compare("Terminal", term, uterm, fails)
    for label, (es, eu) in eng_entries.items():
        compare("%s folder" % label, es, eu, fails)

    say("\n== Strata.app.tar.gz (signed app)")
    app = C.entries(S / "Strata.app.tar.gz")
    ma, sa = C.macho_report(app)
    say("  members %d; Mach-O %d; with Developer ID %d" % (len(app), len(ma), len(sa)))
    if not ma or len(sa) != len(ma):
        fails.append("app: %d Mach-O, %d signed; unsigned: %s" % (len(ma), len(sa), sorted(set(ma) - set(sa))[:5]))
    for k in ("Strata.app/Contents/Resources/control/VERSION", "Strata.app/Contents/Resources/control/COMMIT"):
        val = (app.get(k) or {}).get("data")
        say("  %s: %s" % (k.split("Resources/")[1], val.decode().strip() if val else "MISSING"))
        if k.endswith("VERSION") and (not val or val.decode().strip() != v):
            fails.append("app Control VERSION")
        if k.endswith("COMMIT") and (not val or val.decode().strip() != commit):
            fails.append("app Control COMMIT")
    for k, ent in app.items():
        if k.endswith("engine-bundle/%s-macos-arm64-metal/engine-component.json" % ev):
            m = json.loads(ent["data"])
            say("  Qwen Metal engine in the app: id=%s version=%s build_id=%s signature=%s" % (m.get("id"), m.get("version"), m.get("build_id"), "yes" if m.get("signature") else "none"))
            if m.get("version") != ev or not build_ok(m.get("build_id")):
                fails.append("app Qwen Metal manifest %s %s" % (m.get("version"), m.get("build_id")))
    info = app.get("Strata.app/Contents/Info.plist")
    if info:
        t = info["data"].decode("utf-8", "replace")
        i = t.find("CFBundleShortVersionString")
        say("  Info.plist: " + " ".join(t[i:i + 90].split()))
        if p not in t[i:i + 90]:
            fails.append("Info.plist version is not %s" % p)

    say("\n== RESULT")
    if fails:
        for f in fails:
            say("FAIL: " + f)
        return 1
    say("MAC VERIFY-ONLY OK (no signing, no key used)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
