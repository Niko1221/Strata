"""Build a piece manifest for a pinned-file delta update.

A pinned model file that moves to a new revision of the same repository and name (a re-quantization like the Gyro
v1 -> v2, a changed chat template, a rebuilt KV) is usually identical in all but a few bytes.  Instead of making every
Strata install re-read the whole file, the release can publish this manifest: it lists the SHA-256 of every piece of
the old and the new file, and of every sub-block of the pieces that differ.  `setup.py`'s delta path (opt-in,
STRATA_DELTA_UPDATE=1) uses it to fetch only the differing sub-blocks by byte range, then verifies the whole file
against the new pin.  A wrong source file is detected before a single byte is downloaded.

    python tools/delta_manifest.py --from old.gguf --to new.gguf \\
        --url https://huggingface.co/<repo>/resolve/<rev>/<name>.gguf --out manifest.json [--file <name>]

The manifest names the exact (from_sha256 -> to_sha256) pair it describes: it can only update a file that hashes to
`from_sha256`, and the client stops when that is not the file on disk.  Only pieces that differ carry sub-block
hashes, so the file stays small (the 92 GB Gyro re-quantization: ~200 KB for 127 differing pieces).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

PIECE = 32 << 20            # the same piece size setup.py downloads in (DL_CHUNK)
SUB = 1 << 20               # the granularity a differing piece is narrowed to before anything is fetched


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(PIECE), b""):
            h.update(b)
    return h.hexdigest()


def build_manifest(src: Path, dst: Path, url: str, piece: int = PIECE, sub: int = SUB) -> dict:
    """The manifest of src -> dst: whole-file hashes, one hash per piece of both files, and sub-block hashes for every
    piece that differs.  Reads the two files side by side once; a piece is kept in memory only while it differs."""
    if piece % sub:
        raise ValueError("the piece must be a whole number of sub-blocks")
    n = -(-src.stat().st_size // piece)
    if dst.stat().st_size != src.stat().st_size:
        raise SystemExit("the two files have different sizes: a delta update needs the same layout, use a full download")
    hs = [hashlib.sha256(), hashlib.sha256()]
    piece_from, piece_to, subs = [], [], {}
    with open(src, "rb") as a, open(dst, "rb") as b:
        for i in range(n):
            ba = a.read(piece); bb = b.read(piece)
            ha, hb = hashlib.sha256(ba).hexdigest(), hashlib.sha256(bb).hexdigest()
            piece_from.append(ha); piece_to.append(hb)
            hs[0].update(ba); hs[1].update(bb)
            if ha != hb:
                subs[str(i)] = {"from": [hashlib.sha256(ba[j:j + sub]).hexdigest() for j in range(0, len(ba), sub)],
                                "to":   [hashlib.sha256(bb[j:j + sub]).hexdigest() for j in range(0, len(bb), sub)]}
    if not subs:
        raise SystemExit("the two files are identical: nothing to update")
    return {"format": 1, "file": dst.name, "url": url, "total": src.stat().st_size,
            "piece": piece, "sub": sub,
            "from_sha256": hs[0].hexdigest(), "to_sha256": hs[1].hexdigest(),
            "piece_from": piece_from, "piece_to": piece_to, "sub_hashes": subs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", required=True, type=Path, help="the file the manifest updates FROM (the older revision)")
    ap.add_argument("--to", dest="dst", required=True, type=Path, help="the file it updates TO (the new revision, downloaded whole here)")
    ap.add_argument("--url", required=True, help="the address Strata will fetch the differing pieces from (the new revision's resolve URL)")
    ap.add_argument("--out", required=True, type=Path, help="where to write the manifest JSON")
    ap.add_argument("--file", help="the file name the manifest is for (default: --to's name)")
    a = ap.parse_args(argv)
    man = build_manifest(a.src, a.dst, a.url)
    man["file"] = a.file or man["file"]
    a.out.write_text(json.dumps(man), encoding="utf-8")
    diff = len(man["sub_hashes"])
    print(f"{man['file']}: {man['total'] / 1e9:.1f} GB, {math.ceil(man['total'] / man['piece'])} pieces, "
          f"{diff} differ ({len(man['sub_hashes']) and sum(len(v['to']) for v in man['sub_hashes'].values())} sub-blocks)")
    print(f"  {man['from_sha256'][:16]}... -> {man['to_sha256'][:16]}...  ({a.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
