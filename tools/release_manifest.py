#!/usr/bin/env python3
"""Independent fork release and upstream documentation reference: docs/data/release.json.

    python tools/release_manifest.py --check     fail when a current page or a version source disagrees
    python tools/release_manifest.py --write     update owned upstream-reference version lines

What it covers (standard library only, no network):
  * the manifest against the code: app/Terminal version (terminal/strata_cli/__init__.py, app/host and app/desktop package
    files, Cargo.toml) and Control/engine version (the CMake project version);
  * the three installer file names in the manifest's asset list;
  * fork product versions against the app/Terminal sources, Control against
    CONTROL_VERSION and the engine against the CMake project version;
  * the declared platform installers (all three for an upstream-only manifest,
    Windows only for the Hakua fork);
  * every installer file name (Strata-<version>-windows-x64-setup.exe, ...-linux-x86_64.AppImage, ...-macos-arm64.dmg)
    in a current page: the version must be the manifest's, and the file must be in the release's asset list;
  * a GitHub release published under an optional "release_tag" (an immutable-release recovery tag such as v0.13.7b
    carrying product 0.13.7 builds) accepts download URLs at that tag when the installer is named for product_version;
  * the version lines of the pages listed in LINES below.
Release notes, measurement logs and docs/history/ keep the versions they were written with; tools/doc_pages.py says which
pages are archived.  To bump a release: change the version sources, edit docs/data/release.json, run --write, run --check.
    in a current page: each must be in the current, upstream or explicitly
    declared historical release's asset list. Immutable URL tags must agree;
  * upstream-reference version lines listed in LINES below, independently of
    fork product and component versions.
Release notes, measurement logs and history/ keep the versions they were written with; tools/doc_pages.py says which
pages are archived. Review new installer links explicitly: --write preserves
every immutable URL and historical installer name. Run --check after a bump.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import doc_pages  # noqa: E402

ROOT = doc_pages.ROOT
MANIFEST = os.path.join(ROOT, "docs", "data", "release.json")

INSTALLER_NAMES = ("Strata-{v}-windows-x64-setup.exe", "Strata-{v}-linux-x86_64.AppImage", "Strata-{v}-macos-arm64.dmg")
# Any installer-looking file name in a current page.  Group 1 is the version.
INSTALLER_RE = re.compile(r"Strata-v?(\d+\.\d+(?:\.\d+)*[a-z]?)-(?:windows-x64-setup\.exe|linux-x86_64\.AppImage|macos-arm64\.dmg)")

V = r"(\d+\.\d+(?:\.\d+)*)"
# (page, regex, manifest keys): the regex has one group per key, each holding a version.  A rule that matches nothing is
# an error, so rewording a line cannot quietly switch its check off.
LINES = [
    ("docs/README.md", r"This documentation is for version " + V + r"\.", ["product_version"]),
    ("docs/INSTALL.md", r"\(version " + V + r"\)", ["product_version"]),
    ("docs/AI_SETUP.md", r"install Strata \(version " + V + r"\)", ["product_version"]),
    ("docs/SOURCE_INSTALL.md", r"use Strata \(version " + V + r"\)", ["product_version"]),
    # Upstream v0.2.19 reworded the AGENTS.md version line; the version and the
    # three installer asset names are now on separate lines.
    ("AGENTS.md", r"Version " + V + r", engine " + V + r"\.", ["product_version", "engine_version"]),
    # Upstream installer names in AGENTS.md are validated by INSTALLER_RE
    # against the declared upstream.assets list (see the check loop above).
    # A version-line rule here would also match this fork's own v0.5.9 Hakua
    # installer line and falsely report it as an upstream version mismatch.
    ("docs/AI_REFERENCE.md", r"against the " + V + r" release tree \(app and Terminal " + V + r"; Control " + V + r", engines " + V + r"\)",
     ["product_version", "product_version", "control_version", "engine_version"]),
    ("tools/packaging/UPDATES.md", r"one per OS \(" + V + r"\)", ["product_version"]),
    ("tools/packaging/UPDATES.md", r'"app": \{[^\n]*\n\s*"version": "' + V + '"', ["product_version"]),
    ("tools/packaging/UPDATES.md", r"--target [a-z0-9_-]+ +--version " + V, ["product_version"]),
    ("tools/packaging/UPDATES.md", r'"control": \{"version": "' + V + '"', ["control_version"]),
    ("tools/packaging/UPDATES.md", r"pack-control <control folder> --version " + V, ["control_version"]),
    ("tools/packaging/UPDATES.md", r"VERSION file\s*\n\s*# \(" + V + r"\)", ["control_version"]),
    ("tools/packaging/UPDATES.md", r'"version": "' + V + r'", "platform": "linux-x86_64", "backend": "cuda"', ["engine_version"]),
    ("tools/packaging/UPDATES.md", r"engine/strata-engine-" + V + r"-linux-x86_64-cuda-cuda13", ["engine_version"]),
    ("docs/MEDIA_KIT.md", r"for Strata " + V + r"\.", ["product_version"]),
    # Historical source baselines use the same tuple and must never be rewritten.
    ("docs/HAKUA_RELEASE.md", r"Current upstream documentation reference \(app and Terminal " + V + r", Control " + V + r", engines " + V + r"\)", ["product_version", "control_version", "engine_version"]),
    ("tools/packaging/ENGINE-COMPONENT.md", r'"name": "strata-engine", "version": "' + V + '"', ["engine_version"]),
    ("tools/packaging/ENGINE-COMPONENT.md", r"package_engine.py --src <build folder> --backend cuda --version " + V, ["engine_version"]),
]


def load():
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def read(rel_path):
    with open(os.path.join(ROOT, rel_path), encoding="utf-8", newline="") as f:
        return f.read()


def first(rel_path, pattern):
    m = re.search(pattern, read(rel_path), re.M)
    return m.group(1) if m else None


def code_versions():
    """Where the versions come from in the source tree: name -> (value found, manifest key)."""
    cmake = first("engine/CMakeLists.txt", r"^project\(strata VERSION ([0-9.]+) ")
    return {
        # the Terminal says the product version, or (a Control-only hotfix such as 0.2.13.1) the manifest's optional terminal_version
        "terminal/strata_cli/__init__.py": (first("terminal/strata_cli/__init__.py", r'^PRODUCT_VERSION = "([^"]+)"'), "terminal_version"),
        "app/host/package.json": (json.loads(read("app/host/package.json")).get("version"), "product_version"),
        "app/desktop/package.json": (json.loads(read("app/desktop/package.json")).get("version"), "product_version"),
        "app/desktop/src-tauri/Cargo.toml": (first("app/desktop/src-tauri/Cargo.toml", r'^version = "([^"]+)"'), "product_version"),
        "CMakeLists.txt (engine)": (cmake, "engine_version"),
        "CONTROL_VERSION": (read("CONTROL_VERSION").strip(), "control_version"),
    }


def held_installers(manifest):
    """Installer file names that stay on an EARLIER release (0.2.29: the Mac dmg of v0.2.28; the Mac app does not move with it): the pages keep naming them, the check does not
    ask for them in this release's asset list, and --write leaves them alone. Optional key "held_installers" of docs/data/release.json."""
    return set(manifest.get("held_installers") or [])


def expand(manifest):
    version = manifest.get("public_version", manifest["product_version"])
    held = {m.group(0)[m.end(1):] for name in held_installers(manifest)
            if (m := INSTALLER_RE.fullmatch(name))}
    return [n.format(v=version) for n in manifest.get("installer_names", INSTALLER_NAMES)
            if n.split("{v}", 1)[-1] not in held]


def rewrite(text, regex, keys, manifest):
    """Replace each version group of every match of `regex` with the manifest's value."""
    def sub(m):
        out, last = [], m.start()
        for i, key in enumerate(keys, 1):
            out.append(text[last:m.start(i)])
            out.append(manifest[key])
            last = m.end(i)
        out.append(text[last:m.end()])
        return "".join(out)

    return re.sub(regex, sub, text, flags=re.M)


def write(manifest):
    changed = []
    for rel_path in doc_pages.current_pages():
        text = read(rel_path)
        # Immutable release URLs and historical installer references must never
        # be upgraded by an unscoped text replacement. Only owned version lines
        # are generated here; new installer links are reviewed with the release.
        new = text
        for page, regex, keys in LINES:
            if page == rel_path:
                new = rewrite(new, regex, keys, manifest.get("upstream", manifest))
        if new != text:
            with open(os.path.join(ROOT, rel_path), "w", encoding="utf-8", newline="") as f:
                f.write(new)
            changed.append(rel_path)
    return changed


def _vkey(version):
    return tuple(int(p) for p in str(version).split("."))


FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def release_switch_problems(families, data_dir=None):
    """The release switch of every model family the release plan names.

    A family that is planned for the release but whose terminal/data/<family>-sources.json still says `"released": false` ships hidden: its
    sources are ignored and it is in no model list (0.2.25: Ling was nearly shipped like that). `families` is the list the release plan names
    (the manifest's "planned_families", the --families option or STRATA_RELEASE_FAMILIES). A family whose sources file has no `released`
    word has no switch and passes; a file that is missing, unreadable or whose `released` is anything but the real true fails."""
    data_dir = data_dir or os.path.join(ROOT, "terminal", "data")
    problems = []
    for fam in families:
        if not FAMILY_RE.match(fam):
            problems.append("release plan: %r is not a model family id" % fam)
            continue
        name = "terminal/data/%s-sources.json" % fam
        path = os.path.join(data_dir, "%s-sources.json" % fam)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            problems.append("%s: cannot read the sources file of the planned family %s (%s)" % (name, fam, e))
            continue
        if not isinstance(data, dict):
            problems.append("%s: not a JSON object" % name)
        elif "released" in data and data["released"] is not True:
            problems.append("%s: family %s is planned for this release but ships \"released\": %s (hidden from every model list); flip it to true or take %s out of the release plan"
                            % (name, fam, json.dumps(data["released"]), fam))
    return problems


def split_families(text):
    return [p.strip() for p in re.split(r"[,\s]+", text or "") if p.strip()]


def check(manifest, families=()):
    problems = []
    for key in ("tag", "product_version", "control_version", "engine_version", "assets"):
        if key not in manifest:
            problems.append("docs/data/release.json has no %r" % key)
    if problems:
        return problems
    public = manifest.get("public_version", manifest["product_version"])
    if "public_version" in manifest:
        preview = re.fullmatch(r"(\d+\.\d+\.\d+)[a-z]", public)
        if not preview or not re.fullmatch(re.escape(preview[1]) + r"\+\d+", manifest["product_version"]):
            problems.append("public_version must use the app build's version and a preview letter")
    if manifest["tag"] != "v" + public:
        problems.append("tag %s does not match release version %s" % (manifest["tag"], public))
    release_tag = manifest.get("release_tag", manifest["tag"])
    if release_tag != manifest["tag"] and not re.fullmatch(re.escape("v" + manifest["product_version"]) + r"[a-z]", release_tag):
        problems.append("release_tag %s does not name product version %s" % (release_tag, manifest["product_version"]))
    for where, (found, key) in code_versions().items():
        want = manifest.get(key, manifest["product_version"]) if key == "terminal_version" else manifest[key]
        if where == "CMakeLists.txt (engine)" and "upstream" in manifest:
            # Fork releases can pin a source version independently of the upstream docs and shipped components.
            source_version = manifest.get("engine_source_version", manifest["upstream"]["engine_version"])
            if found != source_version and not found.startswith(source_version + "."):
                problems.append("%s says %s, declared engine source version is %s" % (where, found, source_version))
        elif where == "CMakeLists.txt (engine)" and "upstream" not in manifest:
            # the CMake project version is Control's. The engine packages carry it, except after a Control-only hotfix (Control 0.1.59.1,
            # engines still 0.1.59): then Control is the engine version plus one hotfix part.
            # A release that builds no engine (0.2.15: Control 0.1.61, the 0.1.60 engines of v0.2.14 carried by absolute url) names the release
            # it takes them from in "engines_from"; then Control may be ahead of the engines, and the engine packages at engine_version must be
            # in the asset list (the packages the feed offers).
            carried = bool(manifest.get("engines_from")) and manifest["engines_from"] != manifest["tag"] \
                and _vkey(manifest["control_version"]) > _vkey(want) \
                and any(re.match(r"^strata-(?!control-)[a-z0-9-]+-" + re.escape(want) + "-", a) for a in manifest["assets"])
            if found != manifest["control_version"] or not (found == want or found.startswith(want + ".") or carried):
                problems.append("%s says %s, docs/data/release.json %s is %s (control_version %s)" % (where, found, key, want, manifest["control_version"]))
        elif found != want:
            problems.append("%s says %s, docs/data/release.json %s is %s" % (where, found, key, want))
    assets = set(manifest["assets"])
    for name in expand(manifest):
        if name not in assets:
            problems.append("docs/data/release.json: the asset list has no %s" % name)
    reference = manifest.get("upstream", manifest)
    allowed_assets = assets | set(reference["assets"]) | held_installers(manifest) | held_installers(reference)
    recovery_assets = set()
    for historical in manifest.get("historical_releases", []):
        if historical.get("tag") != "v" + historical.get("product_version", ""):
            problems.append("historical release tag/version mismatch")
        recovery = historical.get("release_tag")
        if recovery and not re.fullmatch(re.escape(historical.get("tag", "")) + "[a-z]", recovery):
            problems.append("invalid historical recovery tag")
        for asset in historical.get("assets", []):
            match = INSTALLER_RE.fullmatch(asset)
            if not match or match.group(1) != historical.get("product_version"):
                problems.append("historical release has invalid installer: " + asset)
            allowed_assets.add(asset)
            if recovery:
                recovery_assets.add((recovery, asset))
    if reference["tag"] != "v" + reference["product_version"]:
        problems.append("upstream reference tag/version mismatch")
    for rel_path in doc_pages.current_pages():
        text = read(rel_path)
        for m in INSTALLER_RE.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            tail = re.match(r"[A-Za-z0-9_.-]*", text[m.start():]).group(0).rstrip(".")
            if tail not in allowed_assets:
                problems.append("%s:%d names %s, which is not in a declared release's asset list" % (rel_path, line, tail))
        for link in re.finditer(r"https://github\.com/[^\s/]+/Strata/releases/download/v([0-9.]+[a-z]?)/(?P<asset>Strata-[^\s)`]+)", text):
            installer = INSTALLER_RE.match(link.group('asset'))
            if installer and installer.group(1) != link.group(1):
                # An immutable-release recovery tag (product 0.13.7 published as v0.13.7b) keeps product-version installer names.
                if ("v" + link.group(1), installer.group(0)) in recovery_assets:
                    continue
                if not ("v" + link.group(1) == release_tag and installer.group(1) == manifest["product_version"]):
                    problems.append("%s: installer version differs from its immutable download tag" % rel_path)
    for page, regex, keys in LINES:
        text = read(page)
        matches = list(re.finditer(regex, text, re.M))
        if not matches:
            problems.append("%s: the version-line rule /%s/ matches nothing (line reworded? update LINES in tools/release_manifest.py)" % (page, regex[:50]))
        for m in matches:
            line = text.count("\n", 0, m.start()) + 1
            for i, key in enumerate(keys, 1):
                if m.group(i) != reference[key]:
                    problems.append("%s:%d says %s, the upstream reference's %s is %s" % (page, line, m.group(i), key, reference[key]))
    planned = list(dict.fromkeys(list(manifest.get("planned_families") or []) + list(families)))
    problems += release_switch_problems(planned)
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    ap.add_argument("--families", default="", help="model families the release plan names (comma separated, ids as in terminal/data/<family>-sources.json); "
                    "the check fails when one still ships \"released\": false. Added to \"planned_families\" of docs/data/release.json and to STRATA_RELEASE_FAMILIES.")
    args = ap.parse_args(argv)
    manifest = load()
    if args.write:
        changed = write(manifest)
        print("updated %d page(s)%s" % (len(changed), "".join("\n  " + c for c in changed)))
    problems = check(manifest, split_families(args.families) + split_families(os.environ.get("STRATA_RELEASE_FAMILIES", "")))
    for p in problems:
        print("FAIL " + p)
    print("release manifest: %s" % ("%d problem(s)" % len(problems) if problems else "ok (%s, engine %s)" % (manifest["product_version"], manifest["engine_version"])))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
