#!/usr/bin/env python3
"""Checks for the owner-signed Mac files of a release (used by mac_intake.py and mac_verify_only.py).

    python -I mac_check.py --plan release-plan.json devid <tar.gz>                      # count the Mach-O files and the Developer ID ones
    python -I mac_check.py --plan release-plan.json control <Control .tar.gz> <signed Terminal .tar.gz>
    python -I mac_check.py --plan release-plan.json engine <qwen|NAME> <engine pack .tar.gz> <engine folder>       # NAME = a plan mac_engines `key`

An engine pack is checked against the folder it was packed from: same member names, same bytes (the manifest apart), every Mach-O carries 'Developer ID Application',
the manifest names the right id / shape / version / platform / backend, carries a feed-key signature, a build id that starts with the engine base or the release commit
(or one of the plan's extra_build_ids), and the entrypoint is mode 0755. The Control archive is checked against the signed Terminal it was made from.
A Developer ID signature is recognised by its text in the Mach-O file; this is a quick intake check, `codesign --verify` and the notary log on the Mac are the authority.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_plan as rp  # noqa: E402

DEVID = b"Developer ID Application"
MACHO = (bytes.fromhex("cffaedfe"), bytes.fromhex("cafebabe"), bytes.fromhex("bebafeca"), bytes.fromhex("feedfacf"))


def entries(path, strip_top=False):
    out = {}
    with tarfile.open(path) as t:
        for m in t:
            name = m.name.lstrip("./")
            if strip_top:
                parts = name.split("/", 1)
                if len(parts) == 1:
                    continue
                name = parts[1]
            if not name or m.isdir():
                continue
            data = t.extractfile(m).read() if m.isfile() else None
            out[name] = {"type": m.type, "mode": m.mode & 0o7777, "size": m.size, "link": m.linkname, "data": data,
                         "sha": hashlib.sha256(data).hexdigest() if data is not None else None}
    return out


def dir_entries(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            full = os.path.join(d, f)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            data = Path(full).read_bytes()
            out[rel] = {"type": tarfile.REGTYPE, "mode": 0, "size": len(data), "link": "", "data": data, "sha": hashlib.sha256(data).hexdigest()}
    return out


def macho_report(ents):
    macho, signed = [], []
    for n, e in ents.items():
        d = e["data"]
        if d and d[:4] in MACHO:
            macho.append(n)
            if DEVID in d:
                signed.append(n)
    return macho, signed


def build_prefixes(plan):
    return tuple(p for p in (plan["engine_base"], plan["commit"][:12], *plan["extra_build_ids"]) if p)


def build_id_ok(plan, build_id, extra=()):
    return str(build_id or "").startswith(build_prefixes(plan) + tuple(extra))


def check_engine_pack(plan, pack_path, src_dir, *, expect_shape=None, expect_id="strata-engine", log=print):
    bad = []
    pack, src = entries(pack_path), dir_entries(src_dir)
    if set(pack) != set(src):
        bad.append("member lists differ: %s" % sorted(set(pack) ^ set(src))[:5])
    for n in sorted(set(pack) & set(src)):
        if n != "engine-component.json" and pack[n]["sha"] != src[n]["sha"]:
            bad.append("content differs: " + n)
    mo, so = macho_report(pack)
    log("Mach-O in pack: %d, with Developer ID: %d" % (len(mo), len(so)))
    if not mo or len(so) != len(mo):
        bad.append("%d Mach-O file(s) without Developer ID" % (len(mo) - len(so)))
    m = json.loads(pack["engine-component.json"]["data"].decode("utf-8"))
    log("engine-component.json: %s | signature key %s" % ({k: m.get(k) for k in ("id", "shape", "version", "platform", "backend", "archs", "build_id", "entrypoint")}, (m.get("signature") or {}).get("key_id")))
    if m.get("id") != expect_id:
        bad.append("id %r != %r" % (m.get("id"), expect_id))
    if expect_shape is not None and m.get("shape") != expect_shape:
        bad.append("shape %r != %r" % (m.get("shape"), expect_shape))
    if m.get("platform") != "macos-arm64" or m.get("backend") != "metal" or m.get("version") != plan["engine_version"]:
        bad.append("platform/backend/version wrong (plan engine_version %s)" % plan["engine_version"])
    if not build_id_ok(plan, m.get("build_id")):
        bad.append("build_id %s does not start with %s" % (m.get("build_id"), " or ".join(build_prefixes(plan))))
    if not m.get("signature"):
        bad.append("engine-component.json carries no feed-key signature")
    ep = m.get("entrypoint")
    if ep in pack and pack[ep]["mode"] != 0o755:
        bad.append("entrypoint %s mode %s" % (ep, oct(pack[ep]["mode"])))
    return bad


def check_control(plan, control, terminal, log=print):
    bad = []
    ctl, term = entries(control), entries(terminal, strip_top=True)
    if set(ctl) != set(term):
        bad.append("member lists differ: %s" % sorted(set(ctl) ^ set(term))[:5])
    macho, signed = macho_report(term)
    macho_c, signed_c = macho_report(ctl)
    log("%d members; Mach-O in signed Terminal: %d, with Developer ID: %d; in Control: %d, with Developer ID: %d" % (len(ctl), len(macho), len(signed), len(macho_c), len(signed_c)))
    if not macho or len(signed_c) != len(signed):
        bad.append("Control signature check failed")
    ver = (ctl.get("VERSION") or {}).get("data", b"").decode("utf-8", "replace").strip()
    com = (ctl.get("COMMIT") or {}).get("data", b"").decode("utf-8", "replace").strip()
    if ver != plan["control_version"] or com != rp.mac_commit(plan):
        bad.append("Control VERSION/COMMIT %s/%s != %s/%s" % (ver, com, plan["control_version"], rp.mac_commit(plan)))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("mode", choices=["devid", "control", "engine"])
    ap.add_argument("args", nargs="+")
    a = ap.parse_args(argv)
    plan = rp.load_plan(a.plan)
    if a.mode == "devid":
        macho, signed = macho_report(entries(a.args[0]))
        print("%d Mach-O files, %d carry '%s'" % (len(macho), len(signed), DEVID.decode()))
        return 0
    if a.mode == "control":
        bad = check_control(plan, a.args[0], a.args[1])
    else:
        kind, pack, folder = a.args
        if kind == "qwen":
            bad = check_engine_pack(plan, pack, folder, expect_shape=None, expect_id="strata-engine")
        else:
            eng = next((e for e in plan["mac_engines"] if e["key"] == kind), None)
            if eng is None:
                print("unknown engine key %r; the plan names %s" % (kind, ", ".join(e["key"] for e in plan["mac_engines"])))
                return 2
            bad = check_engine_pack(plan, pack, folder, expect_shape=eng["shape"], expect_id=eng["id"])
    if bad:
        for b in bad:
            print("FAIL:", b)
        return 1
    print("OK (%s)" % a.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
