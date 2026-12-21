#!/usr/bin/env python3
"""Sync Hakua fork product semver across the tree.

Canonical source: repository-root ``VERSION`` (one line, Semantic Versioning
2.0.0, for example ``0.4.1-beta.1``).

The app, Terminal, Control and native engines share one release number.
Control and CMake use its three numeric components. The Metal runtime
keeps its existing backend suffix. Upstream and historical records stay pinned.

Usage:
  py -3 tools/bump_hakua_product_version.py                 # inspect current versions
  py -3 tools/bump_hakua_product_version.py --set 0.4.1-beta.1
  py -3 tools/bump_hakua_product_version.py --next-prerelease beta
  py -3 tools/bump_hakua_product_version.py --check         # exit 1 on product mismatches
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_RE = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


def read_version() -> str:
    text = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if not PRODUCT_RE.fullmatch(text):
        raise SystemExit(f"VERSION is not a Hakua product semver: {text!r}")
    return text


def write_version(version: str) -> None:
    if not PRODUCT_RE.fullmatch(version):
        raise SystemExit(f"refusing non-product semver: {version!r}")
    (ROOT / "VERSION").write_text(version + "\n", encoding="utf-8", newline="\n")


def next_prerelease(channel: str, current: str | None = None,
                    tags: list[str] | None = None) -> str:
    if channel not in ("alpha", "beta", "rc"):
        raise ValueError("prerelease channel must be alpha, beta or rc")
    current = current or read_version()
    match = PRODUCT_RE.fullmatch(current)
    if not match:
        raise ValueError(f"invalid SemVer: {current!r}")
    major, minor, patch = map(int, match.group(1, 2, 3))
    prior = match.group(4)
    # A stable release or a lexically later channel must not be downgraded.
    same_channel_other_form = (
        prior is not None and prior.startswith(channel + '.')
        and not re.fullmatch(rf"{channel}\.[0-9]+", prior)
    )
    if prior is None or prior.split('.')[0] > channel or same_channel_other_form:
        patch += 1
    base = f"{major}.{minor}.{patch}"
    n = 1
    if tags is None:
        # Fail rather than accidentally reusing a release number when Git fails.
        tags = subprocess.check_output(
            ["git", "tag", "--list", f"v{base}-{channel}.*"],
            cwd=ROOT, text=True,
        ).splitlines()
    for version in [current, *(tag.removeprefix('v') for tag in tags)]:
        m = re.fullmatch(rf"{re.escape(base)}-{channel}\.([1-9][0-9]*)(?:\+.*)?", version)
        if m:
            n = max(n, int(m.group(1)) + 1)
    return f"{base}-{channel}.{n}"


def replace_once(path: Path, pattern: str, repl: str, flags: int = 0) -> None:
    text = path.read_text(encoding="utf-8")
    new, count = re.subn(pattern, repl, text, count=1, flags=flags)
    if count != 1:
        raise SystemExit(f"{path}: expected 1 match for {pattern!r}, got {count}")
    path.write_text(new, encoding="utf-8", newline="\n")


def set_json_version(path: Path, version: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = version
    if "packages" in data and "" in data["packages"]:
        data["packages"][""]["version"] = version
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def set_cargo_lock_package(path: Path, name: str, version: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = rf'(name = "{re.escape(name)}"\r?\n)version = "[^"]+"'
    new, count = re.subn(pattern, rf'\1version = "{version}"', text, count=1)
    if count != 1:
        raise SystemExit(f"{path}: could not set {name} version ({count} matches)")
    path.write_text(new, encoding="utf-8", newline="\n")


def patch_product_constant(path: Path, version: str) -> None:
    replace_once(
        path,
        r'^PRODUCT_VERSION = "[^"]+"',
        f'PRODUCT_VERSION = "{version}"',
        flags=re.M,
    )


def patch_fork_readme(path: Path, version: str) -> None:
    text = path.read_text(encoding="utf-8")
    # Accept prose ("tree: `ver`") or fork-notes table ("tree | `ver`").
    # Rewritten Hakua READMEs may omit this line; skip those instead of aborting sync.
    new, count = re.subn(
        r"(App version in this preview tree\s*[:|]\s*`)[^`]+(`)",
        rf"\g<1>{version}\2",
        text,
        count=1,
    )
    if count == 0:
        print(f"skip {path.name}: no fork-notes app version line")
        return
    if count != 1:
        raise SystemExit(f"{path}: expected 0 or 1 fork-notes match, got {count}")
    path.write_text(new, encoding="utf-8", newline="\n")


def patch_agents(path: Path, version: str, engine: str, metal: str) -> None:
    text = path.read_text(encoding="utf-8")
    # Prefer a surgical product/engine/Metal swap so longer Hakua banners stay intact.
    # Some banners say "(Metal source X-metal)"; keep the "source " wording.
    new, count = re.subn(
        r"^(Hakua product version )[^\s,]+(, engine )[^\s,]+( \(Metal (?:source )?)[^)]+(\))",
        rf"\g<1>{version}\g<2>{engine}\g<3>{metal}\g<4>",
        text,
        count=1,
        flags=re.M,
    )
    if count == 1:
        path.write_text(new, encoding="utf-8", newline="\n")
        return
    banner = (
        f"Hakua product version {version}, engine {engine} "
        f"(Metal {metal}). Upstream Niko1221 docs in this file still describe "
        f"the v0.2.7.x line.\n"
    )
    # Keep upstream installer file names in the body; only the banner states Hakua product.
    new, count = re.subn(
        r"^(?:Version|Hakua product version) [^\n]+\n",
        banner,
        text,
        count=1,
        flags=re.M,
    )
    if count != 1:
        raise SystemExit(f"{path}: version banner missing")
    path.write_text(new, encoding="utf-8", newline="\n")


def cmake_engine() -> str:
    text = (ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"^project\(strata VERSION ([0-9.]+) ", text, re.M)
    if not m:
        raise SystemExit("CMake project version missing")
    return m.group(1)


def metal_engine() -> str:
    text = (ROOT / "engine" / "metal" / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r'^set\(STRATA_METAL_VERSION "([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("Metal STRATA_VERSION missing")
    return m.group(1)


def numeric_version(version: str) -> str:
    match = PRODUCT_RE.fullmatch(version)
    if not match:
        raise ValueError(f"invalid SemVer: {version!r}")
    return ".".join(match.group(i) for i in (1, 2, 3))


def manual_fields(version: str) -> dict:
    numeric = numeric_version(version)
    setup = f"Strata-{version}-windows-x64-setup.exe"
    return dict(tag=f"v{version}", product_version=version, terminal_version=version,
                control_version=numeric, engine_version=numeric, engine_source_version=numeric,
                installer_names=[setup], assets=[setup, f"Strata-{version}-windows-x64-portable.zip", "SHA256SUMS"])


def sync_manual_manifest(data: dict, version: str) -> dict:
    if data.get("distribution") != "unsigned-manual":
        raise ValueError("expected the Hakua manual Windows contract")
    fields = manual_fields(version)
    if all(data.get(key) == value for key, value in fields.items()):
        return data
    # Prior qualification never carries across a source version or asset change.
    return {**data, **fields, "status": "unreleased", "windows_qualified": False,
            "_about": f"Hakua {version} unsigned Windows x64 test candidate. Upstream and historical records are independent."}


def sync(version: str) -> None:
    previous = read_version()
    numeric = numeric_version(version)
    manifest_path = ROOT / "docs/data/release.json"
    current = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = sync_manual_manifest(current, version)
    write_version(version)
    (ROOT / "CONTROL_VERSION").write_text(numeric + "\n", encoding="utf-8", newline="\n")
    replace_once(ROOT / "engine/CMakeLists.txt", r"^project\(strata VERSION [0-9.]+ ",
                 f"project(strata VERSION {numeric} ", re.M)
    replace_once(ROOT / "engine/metal/CMakeLists.txt", r'^set\(STRATA_METAL_VERSION "[^"]+"',
                 f'set(STRATA_METAL_VERSION "{numeric}-metal"', re.M)
    if manifest != current:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for rel in (
        "app/desktop/package.json",
        "app/desktop/package-lock.json",
        "app/host/package.json",
        "app/host/package-lock.json",
    ):
        set_json_version(ROOT / rel, version)
    replace_once(
        ROOT / "app/desktop/src-tauri/Cargo.toml",
        r'^version = "[^"]+"',
        f'version = "{version}"',
        flags=re.M,
    )
    set_cargo_lock_package(ROOT / "app/desktop/src-tauri/Cargo.lock", "strata-desktop", version)
    patch_product_constant(ROOT / "terminal" / "strata_cli" / "__init__.py", version)
    for name in sorted(path.name for path in ROOT.glob("README*.md")):
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        text = text.replace(f"Strata-{previous}-windows-x64-setup.exe", f"Strata-{version}-windows-x64-setup.exe")
        text = text.replace(f"Strata-{previous}-windows-x64-portable.zip", f"Strata-{version}-windows-x64-portable.zip")
        path.write_text(text, encoding="utf-8", newline="\n")
        patch_fork_readme(ROOT / name, version)
    patch_agents(ROOT / "AGENTS.md", version, cmake_engine(), metal_engine())
    folder = f"Strata-{version}"
    # NSIS still carries literal defaults (build can override via /D later).
    nsi = ROOT / "tools" / "packaging" / "full_installer.nsi"
    nsi_text = nsi.read_text(encoding="utf-8")
    nsi_text = re.sub(
        r'VIAddVersionKey /LANG=1033 "FileVersion" "[^"]+"',
        f'VIAddVersionKey /LANG=1033 "FileVersion" "{version}"',
        nsi_text,
        count=1,
    )
    nsi_text = re.sub(
        r'InstallDir "\$LOCALAPPDATA\\Programs\\Strata-[^"]+"',
        lambda _m: f'InstallDir "$LOCALAPPDATA\\Programs\\{folder}"',
        nsi_text,
        count=1,
    )
    nsi_text = re.sub(r'^VIProductVersion "[^"]+"', f'VIProductVersion "{numeric}.0"', nsi_text, count=1, flags=re.M)
    nsi.write_text(nsi_text, encoding="utf-8", newline="\n")
    # Full-package CPU fixture pins the product id in folder / component names.
    fixture = ROOT / "terminal" / "tests" / "test_full_windows.py"
    fx = fixture.read_text(encoding="utf-8")
    fx = re.sub(r"0\.3\.2-preview\.\d{8}\.\d+", version, fx)
    fixture.write_text(fx, encoding="utf-8", newline="\n")
    print(f"synced product version -> {version}")
    print("Control and native engine version", numeric)


def collect() -> dict[str, str]:
    cargo = re.search(
        r'^version = "([^"]+)"',
        (ROOT / "app/desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8"),
        re.M,
    ).group(1)
    lock = re.search(
        r'name = "strata-desktop"\r?\nversion = "([^"]+)"',
        (ROOT / "app/desktop/src-tauri/Cargo.lock").read_text(encoding="utf-8"),
    ).group(1)
    desk = json.loads((ROOT / "app/desktop/package.json").read_text(encoding="utf-8"))["version"]
    desk_lock = json.loads((ROOT / "app/desktop/package-lock.json").read_text(encoding="utf-8"))["version"]
    host = json.loads((ROOT / "app/host/package.json").read_text(encoding="utf-8"))["version"]
    host_lock = json.loads((ROOT / "app/host/package-lock.json").read_text(encoding="utf-8"))["version"]
    product = re.search(
        r'^PRODUCT_VERSION = "([^"]+)"',
        (ROOT / "terminal" / "strata_cli" / "__init__.py").read_text(encoding="utf-8"),
        re.M,
    ).group(1)
    version_file = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    agents_text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    banner = re.search(r"^Hakua product version [^\n]+", agents_text, re.M)
    agents = banner.group(0) if banner else ""
    readme = re.search(
        r"App version in this preview tree\s*[:|]\s*`([^`]+)`",
        (ROOT / "README.md").read_text(encoding="utf-8"),
    )
    sys.path.insert(0, str(ROOT / "tools" / "packaging"))
    import full_windows as fw

    nsi = (ROOT / "tools" / "packaging" / "full_installer.nsi").read_text(encoding="utf-8")
    m_nsi = re.search(r'FileVersion" "([^"]+)"', nsi)
    return {
        "VERSION": version_file,
        "Cargo.toml": cargo,
        "Cargo.lock/strata-desktop": lock,
        "desktop/package.json": desk,
        "desktop/package-lock.json": desk_lock,
        "host/package.json": host,
        "host/package-lock.json": host_lock,
        "PRODUCT_VERSION": product,
        "AGENTS.md[banner]": agents,
        "README.md[fork]": readme.group(1) if readme else "",
        "full_windows.programs_folder": fw.programs_folder(),
        "full_installer.nsi[FileVersion]": m_nsi.group(1) if m_nsi else "",
        "CONTROL_VERSION": (ROOT / "CONTROL_VERSION").read_text(encoding="utf-8").strip(),
        "desktop/locked root": json.loads((ROOT / "app/desktop/package-lock.json").read_text(encoding="utf-8"))["packages"][""]["version"],
        "host/locked root": json.loads((ROOT / "app/host/package-lock.json").read_text(encoding="utf-8"))["packages"][""]["version"],
        "full_installer.nsi[VIProductVersion]": re.search(r'^VIProductVersion "([^"]+)"', nsi, re.M).group(1),
        "engine(CMake)": cmake_engine(),
        "engine(Metal)": metal_engine(),
    }


def check() -> int:
    read_version()
    rows = collect()
    product = rows["VERSION"]
    mismatches = []
    for key in (
        "Cargo.toml",
        "Cargo.lock/strata-desktop",
        "desktop/package.json",
        "desktop/locked root",
        "host/locked root",
        "desktop/package-lock.json",
        "host/package.json",
        "host/package-lock.json",
        "PRODUCT_VERSION",
        "full_installer.nsi[FileVersion]",
    ):
        if rows[key] != product:
            mismatches.append((key, rows[key], product))
    # Rewritten READMEs may omit the fork-notes line; only enforce when present.
    if rows["README.md[fork]"] and rows["README.md[fork]"] != product:
        mismatches.append(("README.md[fork]", rows["README.md[fork]"], product))
    folder = f"Strata-{product}"
    if rows["full_windows.programs_folder"] != folder:
        mismatches.append(("full_windows.programs_folder", rows["full_windows.programs_folder"], folder))
    core = numeric_version(product)
    banner = f"Hakua product version {product}, engine {core} (Metal source {core}-metal)"
    if not rows["AGENTS.md[banner]"].startswith(banner):
        mismatches.append(("AGENTS.md[banner]", rows["AGENTS.md[banner]"], banner))
    for key, expected in (("CONTROL_VERSION",core), ("engine(CMake)",core), ("engine(Metal)",f"{core}-metal"),
                          ("full_installer.nsi[VIProductVersion]",f"{core}.0")):
        if rows[key] != expected:
            mismatches.append((key, rows[key], expected))
    release = json.loads((ROOT / "docs/data/release.json").read_text(encoding="utf-8"))
    if release.get("distribution") == "unsigned-manual":
        for key, expected in manual_fields(product).items():
            if release.get(key) != expected:
                mismatches.append(("release.json " + key, release.get(key), expected))
    for key, got, want in mismatches:
        print(f"MISMATCH {key}: got {got!r} want {want!r}")
    if not mismatches:
        print("OK product sources match", product)
        print("Control and native release", core, "Metal runtime", rows["engine(Metal)"])
    return 1 if mismatches else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    change = ap.add_mutually_exclusive_group()
    change.add_argument("--set", dest="set_version", help="write VERSION then sync")
    change.add_argument("--next-prerelease", choices=("alpha", "beta", "rc"))
    change.add_argument("--next-today", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--check", action="store_true", help="verify product sources agree")
    ap.add_argument("--show", action="store_true", help="print current version map")
    args = ap.parse_args()
    changing = args.set_version or args.next_today or args.next_prerelease
    if args.show or (not changing and not args.check):
        for k, v in collect().items():
            print(f"{k}: {v}")
        if args.show and not args.check and not changing:
            return 0
    if args.next_today:
        print("--next-today is deprecated; using --next-prerelease beta", file=sys.stderr)
        sync(next_prerelease("beta"))
    elif args.next_prerelease:
        sync(next_prerelease(args.next_prerelease))
    elif args.set_version:
        sync(args.set_version)
    if args.check or changing:
        return check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
