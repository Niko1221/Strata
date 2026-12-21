#!/usr/bin/env python3
"""Regenerate every Hakua icon from the single square master image.

Master: app/host/public/brand/hakua-icon-master.png (Hakua brand artwork).
Derived outputs, all resized with Pillow LANCZOS:

- app/desktop/src-tauri/icons/ : every existing PNG keeps its exact size,
  plus icon.ico (Windows installer, taskbar) and icon.icns (macOS)
- app/host/public/ : favicon-{16,32,48}.png, favicon-dark-{16,32,48}.png,
  apple-touch-icon.png, icon-192.png, icon-512.png, favicon.svg
- terminal/serve/web/favicon.svg : the local server page tab icon
- docs/media/favicon.ico : the landing page tab icon

app/host/public/brand/hakua-icon-manifest.json records the master hash and
every output hash. Run from anywhere:

  py app/host/scripts/prepare-hakua-icons.py [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[3]
MASTER = Path("app/host/public/brand/hakua-icon-master.png")
TAURI_ICONS = Path("app/desktop/src-tauri/icons")
HOST_PUBLIC = Path("app/host/public")
SERVE_FAVICON = Path("terminal/serve/web/favicon.svg")
DOCS_FAVICON = Path("docs/media/favicon.ico")

ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]
DOCS_ICO_SIZES = [16, 32, 48]
WEB_PNGS = {
    "favicon-16.png": 16,
    "favicon-32.png": 32,
    "favicon-48.png": 48,
    "favicon-dark-16.png": 16,
    "favicon-dark-32.png": 32,
    "favicon-dark-48.png": 48,
    "apple-touch-icon.png": 180,
    "icon-192.png": 192,
    "icon-512.png": 512,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def square_master(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    width, height = image.size
    if width != height:
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
    return image


def resized(master: Image.Image, size: int) -> Image.Image:
    return master.resize((size, size), Image.LANCZOS)


def embedded_svg(master: Image.Image) -> str:
    buf = io.BytesIO()
    resized(master, 32).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">\n'
        f'<image width="32" height="32" href="data:image/png;base64,{encoded}"/>\n'
        "</svg>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", default=str(MASTER))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    master_path = (REPO / args.master).resolve() if not Path(args.master).is_absolute() else Path(args.master)
    master = square_master(master_path)
    tauri = REPO / TAURI_ICONS
    public = REPO / HOST_PUBLIC

    outputs: list[Path] = []

    # 1. Every existing PNG in the Tauri icon tree keeps its exact size.
    for png in sorted(tauri.rglob("*.png")):
        size = Image.open(png).size[0]
        if not args.dry_run:
            resized(master, size).save(png, format="PNG")
        outputs.append(png)

    # 2. Windows .ico (multi-size) and macOS .icns.
    ico = tauri / "icon.ico"
    if not args.dry_run:
        resized(master, max(ICO_SIZES)).save(ico, format="ICO", sizes=[(s, s) for s in ICO_SIZES])
    outputs.append(ico)

    icns = tauri / "icon.icns"
    if not args.dry_run:
        resized(master, 1024).save(icns, format="ICNS")
    outputs.append(icns)

    # 3. Web favicons / touch / manifest icons.
    for name, size in WEB_PNGS.items():
        out = public / name
        if not args.dry_run:
            resized(master, size).save(out, format="PNG")
        outputs.append(out)

    # 4. SVG tab icons embed the 32px raster, so the brand art is the icon.
    for svg in (public / "favicon.svg", REPO / SERVE_FAVICON):
        if not args.dry_run:
            svg.parent.mkdir(parents=True, exist_ok=True)
            svg.write_text(embedded_svg(master))
        outputs.append(svg)

    # 5. The landing page's tab icon, already linked from docs/index.html.
    docs_ico = REPO / DOCS_FAVICON
    if not args.dry_run:
        docs_ico.parent.mkdir(parents=True, exist_ok=True)
        resized(master, max(DOCS_ICO_SIZES)).save(
            docs_ico, format="ICO", sizes=[(s, s) for s in DOCS_ICO_SIZES]
        )
    outputs.append(docs_ico)

    manifest_path = public / "brand" / "hakua-icon-manifest.json"
    manifest = {
        "source": MASTER.as_posix(),
        "source_sha256": sha256(master_path),
        "preparation": "app/host/scripts/prepare-hakua-icons.py",
        "note": "Every Hakua icon is derived from the single master; outputs are Pillow LANCZOS resizes.",
        "outputs": {
            p.relative_to(REPO).as_posix(): (sha256(p) if not args.dry_run else "<dry-run>")
            for p in outputs
        },
    }
    if not args.dry_run:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    outputs.append(manifest_path)

    for out in outputs:
        print(out.relative_to(REPO))


if __name__ == "__main__":
    main()
