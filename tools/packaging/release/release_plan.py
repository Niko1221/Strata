#!/usr/bin/env python3
"""The release plan: every value that used to be typed into a release script by hand, in one JSON file.

    python tools/packaging/release/release_plan.py <plan.json> [--manifest docs/data/release.json]     # validate, print the derived names

Every script in this folder takes ``--plan <plan.json>``. See release-plan.example.json (a documented example) and README.md for the fields.
This module loads and validates a plan, derives the file names that follow from the versions, and holds the small helpers the scripts share
(sha256 of a file, the repository root, the SHA256SUMS reader). Standard library only; no key, no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]          # the checkout this script lives in; --src overrides it where a script needs another tree
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
VER = re.compile(r"^\d+\.\d+(?:\.\d+){0,2}$")
TAG = re.compile(r"^v\d+\.\d+(?:\.\d+){0,2}$")

#: the plan fields every script may rely on (name -> what it is); a plan without one is refused
REQUIRED = {
    "app_version": "app and Terminal version, e.g. 0.2.26",
    "control_version": "version of the Control archives",
    "engine_version": "version of the strata-engine / strata-inkling / strata-ling32 packages built for this release",
    "commit": "the full 40-hex release commit",
    "tree_hash": "the expected whole-tree hash of that commit (64 hex, gate_src.py)",
    "repo": "GitHub repository, owner/name",
    "previous": "{tag, feeds_dir}: the live release this one follows; feeds_dir holds copies of its two live feeds",
    "feed_sequence_min": "{feed file name: lowest sequence this release may carry} (live sequence + 1)",
}
FEEDS = ("strata-feed.json", "strata-feed-linux-aarch64.json")
WITHOUT = {"installers", "appimage", "dmg", "aarch64", "macapp"}


class PlanError(ValueError):
    pass


def _need(cond, msg):
    if not cond:
        raise PlanError(msg)


def load_plan(path, manifest=None) -> dict:
    """Read and validate a plan. ``manifest`` (a path to docs/data/release.json) also checks the versions, the tag and the planned families against it."""
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    _need(isinstance(plan, dict), "the plan is not a JSON object")
    for key, what in REQUIRED.items():
        _need(key in plan, "plan field %r is missing (%s)" % (key, what))
    for key in ("app_version", "control_version", "engine_version"):
        _need(isinstance(plan[key], str) and VER.match(plan[key]), "plan %s %r is not a version like 1.2.3" % (key, plan[key]))
    plan.setdefault("terminal_version", plan["app_version"])
    _need(HEX40.match(str(plan["commit"])), "plan commit must be 40 lowercase hex")
    _need(HEX64.match(str(plan["tree_hash"])), "plan tree_hash must be 64 lowercase hex")
    _need(re.match(r"^[\w.-]+/[\w.-]+$", str(plan["repo"])), "plan repo must be owner/name")
    plan.setdefault("tag", "v" + plan["app_version"])
    _need(plan["tag"] == "v" + plan["app_version"], "plan tag %s is not v%s" % (plan["tag"], plan["app_version"]))
    prev = plan["previous"]
    _need(isinstance(prev, dict) and TAG.match(str(prev.get("tag", ""))) and prev.get("feeds_dir"), "plan previous needs a tag (v1.2.3) and feeds_dir")
    seq = plan["feed_sequence_min"]
    _need(isinstance(seq, dict) and set(seq) == set(FEEDS) and all(isinstance(v, int) and v > 0 for v in seq.values()),
          "plan feed_sequence_min needs a positive integer for %s" % " and ".join(FEEDS))
    carried = plan.setdefault("carried", [])
    _need(isinstance(carried, list), "plan carried must be a list")
    for c in carried:
        _need(isinstance(c, dict) and c.get("prefix") and TAG.match(str(c.get("tag", ""))) and VER.match(str(c.get("version", ""))),
              "every carried rule needs prefix, tag (v1.2.3) and version: %r" % (c,))
    for key in ("required_packages", "planned_families", "forbidden_name_parts", "body_forbidden_words"):
        plan.setdefault(key, [])
        _need(isinstance(plan[key], list) and all(isinstance(x, str) for x in plan[key]), "plan %s must be a list of strings" % key)
    for fam in plan["planned_families"]:
        _need(re.match(r"^[a-z0-9][a-z0-9_-]*$", fam), "planned family %r is not a family id" % fam)
    plan.setdefault("without", [])
    _need(set(plan["without"]) <= WITHOUT, "plan without may name only %s" % ", ".join(sorted(WITHOUT)))
    plan.setdefault("release_key_id", "")
    _need(not plan["release_key_id"] or re.match(r"^[0-9a-f]{16}$", plan["release_key_id"]), "plan release_key_id must be 16 hex (or empty)")
    plan.setdefault("glibc_floor", {"linux-x86_64": "2.35", "linux-aarch64": "2.38"})
    plan.setdefault("expected_main", [])
    plan.setdefault("docker_flavors", [])
    # The Mac part: the Metal engine folders the owner signs next to the app (the Qwen Metal engine travels inside the app), the build id prefix they carry when they were
    # built from an earlier commit whose engine/ tree is identical (engine_base, 12 hex; empty = the release commit), and extra build ids a lane names by release.
    plan.setdefault("mac_engines", [{"label": "Inkling", "id": "strata-inkling", "shape": "inkling2", "key": "ink"},
                                    {"label": "Ling", "id": "strata-ling32", "shape": "ling32", "key": "ling"}])
    for e in plan["mac_engines"]:
        _need(isinstance(e, dict) and all(e.get(k) for k in ("label", "id", "shape", "key")), "every mac_engines entry needs label, id, shape and key: %r" % (e,))
    plan.setdefault("engine_base", "")
    _need(not plan["engine_base"] or re.match(r"^[0-9a-f]{12}$", plan["engine_base"]), "plan engine_base must be 12 hex (or empty)")
    # mac_control_commit: the commit the notarised Mac Terminal / Control were built from when it is EARLIER than the release commit (the owner signs the Mac kit once; a later
    # Control-only commit that cannot matter on a Mac, e.g. 0.1.75.1: ca1be5afc256 for the Mac, the release commit for Windows and Linux). 40 hex; empty = the release commit.
    plan.setdefault("mac_control_commit", "")
    _need(not plan["mac_control_commit"] or HEX40.match(str(plan["mac_control_commit"])), "plan mac_control_commit must be 40 lowercase hex (or empty)")
    # manifest_engine_version: docs/data/release.json engine_version names the main engine family (strata-engine ... 0.1.74 on the 0.1.75.1 round); the plan's engine_version is the version
    # of the packages the run UPLOADS (the strata-q4-lite shape engines 0.1.75.1). Empty = the same as engine_version. Only the manifest agreement uses it.
    plan.setdefault("manifest_engine_version", "")
    _need(not plan["manifest_engine_version"] or re.match(r"^\d+(\.\d+)*$", str(plan["manifest_engine_version"])), "plan manifest_engine_version must be a version (or empty)")
    # retained_assets: flat file names an ATTACH to an existing release leaves on it (an attach never deletes): the complete folder may hold them next to the upload; no feed points at them.
    plan.setdefault("retained_assets", [])
    _need(isinstance(plan["retained_assets"], list) and all(isinstance(n, str) and n and "/" not in n for n in plan["retained_assets"]), "plan retained_assets must be a list of flat file names")
    # held_install_lines: install-manifest.txt lines of the live release kept word for word for a platform this release ships no Control for (0.1.76: no Mac update);
    # the archive each names must be in retained_assets. check_release.py checks them against the live install-manifest.txt and the file.
    plan.setdefault("held_install_lines", [])
    _need(isinstance(plan["held_install_lines"], list) and all(isinstance(ln, str) and len(ln.split()) == 5 and ln == ln.strip() for ln in plan["held_install_lines"]),
          "plan held_install_lines must be install-manifest lines: platform version file sha256 size")
    plan.setdefault("extra_build_ids", [])
    plan.setdefault("carried_expect", None)
    base = path.parent
    fd = Path(prev["feeds_dir"])
    prev["feeds_dir"] = str(fd if fd.is_absolute() else (base / fd).resolve())
    plan["_path"] = str(path)
    if manifest:
        m = json.loads(Path(manifest).read_text(encoding="utf-8"))
        for pk, mk in (("app_version", "product_version"), ("control_version", "control_version"), ("engine_version", "engine_version"), ("tag", "tag")):
            want = plan["manifest_engine_version"] if pk == "engine_version" and plan["manifest_engine_version"] else plan[pk]
            _need(want == m.get(mk), "plan %s %s disagrees with %s %s of the manifest" % (pk, want, mk, m.get(mk)))
        missing = [f for f in m.get("planned_families", []) if f not in plan["planned_families"]]
        _need(not missing, "the manifest plans the families %s, the plan does not" % ", ".join(missing))
    return plan


def mac_commit(plan: dict) -> str:
    """The commit the notarised Mac Terminal and the Mac Control must carry in their COMMIT file: the plan's mac_control_commit, else the release commit."""
    return plan.get("mac_control_commit") or plan["commit"]


def fill(template: str, plan: dict) -> str:
    """{app_version} {control_version} {engine_version} {tag} in a plan string."""
    return template.format(app_version=plan["app_version"], control_version=plan["control_version"], engine_version=plan["engine_version"], tag=plan["tag"])


def required_packages(plan: dict) -> list:
    return [fill(t, plan) for t in plan["required_packages"]]


def installer_names(plan: dict) -> dict:
    """Plain (non-package) file names of the release that follow from the app version."""
    v = plan["app_version"]
    return {
        "windows": "Strata-%s-windows-x64-setup.exe" % v,
        "appimage": "Strata-%s-linux-x86_64.AppImage" % v,
        "dmg": "Strata-%s-macos-arm64.dmg" % v,
        "mac_app": "Strata.app.tar.gz",
    }


def plain_files(plan: dict) -> list:
    """The non-package files an upload folder must hold: installers and their .sig, install scripts, latest.json, the sums and both feeds with their signatures."""
    n = installer_names(plan)
    w = set(plan["without"])
    out = ["install.sh", "install.ps1", "install-manifest.txt", "SHA256SUMS.txt", "strata-feed.json", "strata-feed.json.sig"]
    if "aarch64" not in w:
        out += ["strata-feed-linux-aarch64.json", "strata-feed-linux-aarch64.json.sig"]
    if "installers" not in w:
        out += [n["windows"], n["windows"] + ".sig", "latest.json"]
        if "macapp" not in w:
            out += [n["mac_app"], n["mac_app"] + ".sig"]
        if "appimage" not in w:
            out += [n["appimage"], n["appimage"] + ".sig"]
        if "dmg" not in w:
            out.append(n["dmg"])
    return sorted(out)


def sha256_file(p, block=1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def read_sums(path) -> dict:
    """SHA256SUMS.txt (sha256, two spaces or ' *', name) -> {name: sha256}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").replace("\r", "").splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            out[n.strip().lstrip("*")] = h
    return out


def add_plan_argument(ap: argparse.ArgumentParser):
    ap.add_argument("--plan", required=True, type=Path, help="the release plan (release-plan.example.json)")
    ap.add_argument("--manifest", type=Path, default=None, help="docs/data/release.json: refuse a plan whose versions, tag or planned families disagree with it")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plan", type=Path)
    ap.add_argument("--manifest", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        plan = load_plan(a.plan, a.manifest)
    except (PlanError, OSError, ValueError) as e:
        print("PLAN REFUSED: %s" % e)
        return 1
    print("plan ok: app %s, control %s, engines %s, commit %s, previous %s" % (plan["app_version"], plan["control_version"], plan["engine_version"], plan["commit"][:12], plan["previous"]["tag"]))
    print("plain files: %s" % ", ".join(plain_files(plan)))
    print("required packages: %s" % (", ".join(required_packages(plan)) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
