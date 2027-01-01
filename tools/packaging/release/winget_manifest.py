#!/usr/bin/env python3
"""Generate and validate microsoft/winget-pkgs manifests for Niko1221.Strata.

Usage:
  python tools/packaging/release/winget_manifest.py \
      --version 0.2.45 \
      --sha256 <64-hex> \
      --out <dir> \
      [--release-date YYYY-MM-DD] \
      [--validate]

Outputs the standard three-file multi-manifest layout under
`<out>/manifests/n/Niko1221/Strata/<version>/` and optionally runs
`winget validate --manifest <dir>` to verify schema compliance locally.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE_ID = "Niko1221.Strata"
SCHEMA_VERSION = "1.9.0"
REPO_SLUG = "Niko1221/Strata"


def build_manifests(
    version: str,
    sha256: str,
    release_date: str,
    installer_url: str | None = None,
) -> dict[str, str]:
    ver = version.lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?", ver):
        raise ValueError(f"Invalid version: {version!r}")
    sha = sha256.strip().upper()
    if not re.fullmatch(r"[0-9A-F]{64}", sha):
        raise ValueError(f"Invalid SHA-256 hex digest: {sha256!r}")
    tag = f"v{ver}"
    url = installer_url or (
        f"https://github.com/{REPO_SLUG}/releases/download/{tag}/"
        f"Strata-{ver}-windows-x64-setup.exe"
    )
    release_url = f"https://github.com/{REPO_SLUG}/releases/tag/{tag}"

    version_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.{SCHEMA_VERSION}.schema.json\n"
        f"\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {ver}\n"
        f"DefaultLocale: en-US\n"
        f"ManifestType: version\n"
        f"ManifestVersion: {SCHEMA_VERSION}\n"
    )

    installer_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.{SCHEMA_VERSION}.schema.json\n"
        f"\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {ver}\n"
        f"InstallerType: nullsoft\n"
        f"Scope: user\n"
        f"UpgradeBehavior: install\n"
        f"ReleaseDate: {release_date}\n"
        f"AppsAndFeaturesEntries:\n"
        f"- DisplayName: Strata\n"
        f"  Publisher: strata\n"
        f"  DisplayVersion: {ver}\n"
        f"  ProductCode: strata\n"
        f"Installers:\n"
        f"- Architecture: x64\n"
        f"  InstallerUrl: {url}\n"
        f"  InstallerSha256: {sha}\n"
        f"ManifestType: installer\n"
        f"ManifestVersion: {SCHEMA_VERSION}\n"
    )

    locale_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.{SCHEMA_VERSION}.schema.json\n"
        f"\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {ver}\n"
        f"PackageLocale: en-US\n"
        f"Publisher: strata\n"
        f"PublisherUrl: https://github.com/Niko1221\n"
        f"PublisherSupportUrl: https://github.com/{REPO_SLUG}/issues\n"
        f"PrivacyUrl: https://github.com/{REPO_SLUG}/blob/HEAD/docs/SAFETY.md\n"
        f"Author: Niko1221\n"
        f"PackageName: Strata\n"
        f"PackageUrl: https://github.com/{REPO_SLUG}\n"
        f"License: MIT\n"
        f"LicenseUrl: https://github.com/{REPO_SLUG}/blob/HEAD/LICENSE\n"
        f"Copyright: Copyright (c) 2026 Niko1221 and the Strata contributors\n"
        f"ShortDescription: Run powerful AI models on your own computer.\n"
        f"Description: |-\n"
        f"  Strata runs powerful AI models on your own computer. Chat, code and work with images locally,\n"
        f"  with an OpenAI and Anthropic compatible API served on localhost. No account is needed.\n"
        f"\n"
        f"  The installer carries the desktop app, the App Host, Node and Strata Control. On first start\n"
        f"  the app downloads the inference engine for your graphics card and fetches the model you choose.\n"
        f"Tags:\n"
        f"- ai\n"
        f"- large-language-model\n"
        f"- llm\n"
        f"- local-llm\n"
        f"ReleaseNotesUrl: {release_url}\n"
        f"Documentations:\n"
        f"- DocumentLabel: Installation guide\n"
        f"  DocumentUrl: https://github.com/{REPO_SLUG}/blob/HEAD/docs/INSTALL.md\n"
        f"- DocumentLabel: Supported models\n"
        f"  DocumentUrl: https://github.com/{REPO_SLUG}/blob/HEAD/docs/MODELS.md\n"
        f"- DocumentLabel: Troubleshooting\n"
        f"  DocumentUrl: https://github.com/{REPO_SLUG}/blob/HEAD/docs/TROUBLESHOOTING.md\n"
        f"ManifestType: defaultLocale\n"
        f"ManifestVersion: {SCHEMA_VERSION}\n"
    )

    return {
        f"{PACKAGE_ID}.yaml": version_yaml,
        f"{PACKAGE_ID}.installer.yaml": installer_yaml,
        f"{PACKAGE_ID}.locale.en-US.yaml": locale_yaml,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate & validate winget-pkgs manifests for Niko1221.Strata")
    ap.add_argument("--version", required=True, help="Release version (e.g. 0.2.45 or v0.2.45)")
    ap.add_argument("--sha256", required=True, help="64-hex SHA-256 of Strata-<ver>-windows-x64-setup.exe")
    ap.add_argument("--out", required=True, help="Output root directory")
    ap.add_argument("--release-date", default=dt.date.today().isoformat(), help="Release date YYYY-MM-DD")
    ap.add_argument("--url", default=None, help="Override installer URL")
    ap.add_argument("--validate", action="store_true", help="Run `winget validate --manifest` on generated files")
    args = ap.parse_args(argv)

    ver = args.version.lstrip("v")
    files = build_manifests(ver, args.sha256, args.release_date, args.url)
    target = Path(args.out) / "manifests" / "n" / "Niko1221" / "Strata" / ver
    target.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (target / name).write_text(body, encoding="utf-8", newline="\n")
    print(f"Wrote {len(files)} winget manifest files to {target}")

    url = args.url or (
        f"https://github.com/{REPO_SLUG}/releases/download/v{ver}/"
        f"Strata-{ver}-windows-x64-setup.exe"
    )
    print(f"komac command: komac update {PACKAGE_ID} --version {ver} --urls {url} --submit")

    if args.validate:
        winget = shutil.which("winget")
        if not winget:
            print("winget CLI not found on PATH; cannot validate", file=sys.stderr)
            return 2
        res = subprocess.run([winget, "validate", "--manifest", str(target)], check=False)
        return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
