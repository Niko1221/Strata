"""Build a piece manifest for a pinned-file delta update.

A pinned model file that moves to a new revision of the same repository and name (a re-quantization like the Gyro
v1 -> v2, a changed chat template, a rebuilt KV) is usually identical in all but a few bytes.  Instead of making every
Strata install re-read the whole file, the release can publish this manifest: it lists the SHA-256 of every piece of
the old and the new file, and of every sub-block of the pieces that differ.  `setup.py`'s delta path (opt-in,
STRATA_DELTA_UPDATE=1) uses it to fetch only the differing sub-blocks by byte range, then verifies the whole file
against the new pin.  A wrong source file is detected before a single byte is downloaded.

    python tools/delta_manifest.py --from old.gguf --to new.gguf \\
        --url https://huggingface.co/<repo>/resolve/<rev>/<name>.gguf --out manifest.json [--file <name>] [--force]

The manifest names the exact (from_sha256 -> to_sha256) pair it describes: it can only update a file that hashes to
`from_sha256`, and the client stops when that is not the file on disk.  Only pieces that differ carry sub-block
hashes, so the file stays small (the 92 GB Gyro re-quantization: ~200 KB for 127 differing pieces).

Two files the same size are a byte delta (format 1, above).  A file whose size changed is not a byte shift of the
same layout: GGUF lays tensors out one after another with alignment padding, so a metadata change moves every
payload and a re-quantization moves each tensor to its own new place.  Byte ranges then match almost nothing, and
a forced byte manifest would fetch (and re-hash) the whole file.  For those the builder writes a format-2 tensor
manifest instead: it compares the two GGUFs tensor by tensor (the comparison `gguf-sections --same-tensors` does)
and records, for every byte of the new file, either a copy from a byte range of the old file — every weight whose
bytes did not change, wherever they moved to — or a fetch of a byte range of the new file.  The header and tensor
table are fetched as a unit when they differ, which is exactly what a chat-template or token change costs: a few MB.

The size policy follows the work: tensors identical, metadata changed, needs no `--force`; a re-quantization
(tensors with different dtypes, shapes or bytes) is a deliberate act, so `--force` says the builder may emit it
and prints what fraction of the new file the patch would fetch.  A pair whose tensor names differ is not the same
model and `--force` cannot make it one.  The tensor table comes from the repo's own `gguf_reader.py`, the same
reader setup.py uses, so dtype ids outside gguf-py's enum (Q2_0, the trellis types) parse fine.
"""
from __future__ import annotations

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402  (the tools dir, so a direct `python tools/delta_manifest.py` works too)

import argparse
import hashlib
import json
import math
from pathlib import Path

PIECE = 32 << 20            # the same piece size setup.py downloads in (DL_CHUNK)
SUB = 1 << 20               # the granularity a differing piece is narrowed to before anything is fetched
FETCH_CAP = 8 << 20         # the size of one format-2 fetch run (one ranged GET, hash-checked as a whole)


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


# ---- tensor manifest (format 2): a file whose size moved is a move of tensors, not a shift of bytes ---------------

def _span_equal(a: Path, a_off: int, b: Path, b_off: int, length: int) -> bool:
    """Do these two byte ranges of the two files hold the same bytes?  Reads in chunks; a difference stops the read."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        fa.seek(a_off); fb.seek(b_off)
        left = length
        while left > 0:
            ba = fa.read(min(1 << 20, left)); bb = fb.read(min(1 << 20, left))
            if ba != bb:
                return False
            left -= len(ba)
    return True


def _tensor_spans(g: GGUFFile, total: int) -> dict:
    """Each tensor's (offset, span) in its own file: the room the file gives it is the gap to the next tensor's
    start (the last one reaches the end of the file), which is the span a copy has to carry to be byte-exact."""
    order = sorted(g.tensors, key=lambda t: t.offset)
    spans = {}
    for i, t in enumerate(order):
        end = order[i + 1].offset if i + 1 < len(order) else total - g.data_start
        spans[t.name] = (t.offset, end - t.offset)
    return spans


def build_tensor_manifest(src: Path, dst: Path, url: str, file_name: str | None = None) -> dict:
    """The tensor-level manifest src -> dst for two GGUFs of one model (a re-quantization or a metadata change).
    The runs cover every byte of the new file, in order: `src: <offset>` copies that many bytes from the old file
    (the client hash-checks them), `src: null` fetches them from the URL by range, each fetch at most FETCH_CAP.
    Raises SystemExit when the two files are not the same model (tensor names differ)."""
    sa, sb = src.stat().st_size, dst.stat().st_size
    try:
        a, b = GGUFFile(src), GGUFFile(dst)
    except ValueError as e:
        raise SystemExit(f"a size change can only be patched between GGUF files ({e})")
    if {t.name for t in a.tensors} != {t.name for t in b.tensors}:
        raise SystemExit(f"not the same model: the tensor names differ ({len(a.tensors)} in {src.name}, "
                         f"{len(b.tensors)} in {dst.name}); only a re-quantization or a metadata change can be patched")
    if not a.tensors:
        raise SystemExit("the file has no tensors: there is nothing to compare weight by weight")
    span_a, span_b = _tensor_spans(a, sa), _tensor_spans(b, sb)

    def fetch(lo: int, hi: int) -> list:
        runs = []
        off = lo
        while off < hi:
            length = min(FETCH_CAP, hi - off)
            runs.append({"dst": off, "len": length, "src": None})
            off += length
        return runs

    runs: list = []
    header_fetch = 0     # fetched bytes of the header region: what a metadata change alone costs
    # the header and tensor table: copied whole when both files place an identical header, fetched otherwise
    if a.data_start == b.data_start and _span_equal(src, 0, dst, 0, b.data_start):
        runs.append({"dst": 0, "len": b.data_start, "src": 0})
    else:
        runs += fetch(0, b.data_start)
        header_fetch = b.data_start
    cursor = b.data_start
    for t in sorted(b.tensors, key=lambda x: x.offset):
        off = b.data_start + t.offset
        if off > cursor:                       # alignment padding before the tensor (and it moved with the tensor)
            length = off - cursor
            if cursor + length <= sa and _span_equal(src, cursor, dst, cursor, length):
                runs.append({"dst": cursor, "len": length, "src": cursor})
            else:
                runs += fetch(cursor, off)
        o_b, l_b = off, span_b[t.name][1]
        o_a, l_a = span_a[t.name]
        if l_a >= l_b and _span_equal(src, a.data_start + o_a, dst, o_b, l_b):
            runs.append({"dst": o_b, "len": l_b, "src": a.data_start + o_a})   # the same weight bytes, wherever they moved to
        else:
            runs += fetch(o_b, o_b + l_b)
        cursor = o_b + l_b
    if cursor < sb:                            # trailing padding to the end of the file
        if cursor + (sb - cursor) <= sa and _span_equal(src, cursor, dst, cursor, sb - cursor):
            runs.append({"dst": cursor, "len": sb - cursor, "src": cursor})
        else:
            runs += fetch(cursor, sb)

    # merge copy runs that are consecutive in both files (a run of unchanged tensors becomes one entry),
    # then hash every run over the NEW file's bytes: the client verifies its copy or fetch against that hash
    merged = []
    for r in runs:
        m = merged[-1] if merged else None
        if m and m["src"] is not None and r["src"] is not None and \
                r["dst"] == m["dst"] + m["len"] and r["src"] == m["src"] + m["len"]:
            m["len"] += r["len"]
            continue
        merged.append(dict(r))
    fetched = 0
    for r in merged:
        h = hashlib.sha256()
        with open(dst, "rb") as f:
            f.seek(r["dst"])
            left = r["len"]
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                h.update(chunk); left -= len(chunk)
        r["sha"] = h.hexdigest()
        if r["src"] is None:
            fetched += r["len"]
    return {"format": 2, "file": file_name or dst.name, "url": url,
            "src_total": sa, "total": sb,
            "from_sha256": sha256_file(src), "to_sha256": sha256_file(dst),
            "fetch_cap": FETCH_CAP, "fetched_bytes": fetched, "header_fetch": header_fetch,
            "runs": merged}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", required=True, type=Path, help="the file the manifest updates FROM (the older revision)")
    ap.add_argument("--to", dest="dst", required=True, type=Path, help="the file it updates TO (the new revision, downloaded whole here)")
    ap.add_argument("--url", required=True, help="the address Strata will fetch the differing pieces from (the new revision's resolve URL)")
    ap.add_argument("--out", required=True, type=Path, help="where to write the manifest JSON")
    ap.add_argument("--file", help="the file name the manifest is for (default: --to's name)")
    ap.add_argument("--force", action="store_true",
                    help="emit the tensor manifest even when the tensors themselves changed (a re-quantization of the same model); without it a size change is refused unless the tensors are identical and only metadata moved")
    a = ap.parse_args(argv)
    if a.src.stat().st_size == a.dst.stat().st_size and not a.force:
        man = build_manifest(a.src, a.dst, a.url)
        man["file"] = a.file or man["file"]
        a.out.write_text(json.dumps(man), encoding="utf-8")
        diff = len(man["sub_hashes"])
        print(f"{man['file']}: {man['total'] / 1e9:.1f} GB, {math.ceil(man['total'] / man['piece'])} pieces, "
              f"{diff} differ ({len(man['sub_hashes']) and sum(len(v['to']) for v in man['sub_hashes'].values())} sub-blocks)")
        print(f"  {man['from_sha256'][:16]}... -> {man['to_sha256'][:16]}...  ({a.out})")
        return 0
    # the size moved (or --force): the tensor manifest.  A re-quantization is a deliberate act, so it asks for --force.
    try:
        g_a, g_b = GGUFFile(a.src), GGUFFile(a.dst)
    except ValueError as e:
        raise SystemExit(f"--force builds a tensor manifest, which needs two GGUF files ({e})")
    if sorted((t.name, tuple(t.shape), t.type_id) for t in g_a.tensors) != \
            sorted((t.name, tuple(t.shape), t.type_id) for t in g_b.tensors) and not a.force:
        man = build_tensor_manifest(a.src, a.dst, a.url, a.file)   # the estimate the message quotes
        frac = man["fetched_bytes"] / man["total"]
        raise SystemExit(f"{a.src.name} and {a.dst.name} hold the same tensors differently (a re-quantization): a patch would fetch "
                         f"{man['fetched_bytes'] / 1e9:.1f} GB of the {man['total'] / 1e9:.1f} GB new file ({frac:.0%}); pass --force to emit it anyway")
    man = build_tensor_manifest(a.src, a.dst, a.url, a.file)
    a.out.write_text(json.dumps(man), encoding="utf-8")
    copied = man["total"] - man["fetched_bytes"]
    print(f"{man['file']}: {man['total'] / 1e9:.1f} GB, {len(man['runs'])} runs, "
          f"fetch {man['fetched_bytes'] / 1e9:.2f} GB ({man['fetched_bytes'] / man['total']:.1%}), "
          f"reuse {copied / 1e9:.2f} GB from {a.src.name}")
    print(f"  {man['from_sha256'][:16]}... -> {man['to_sha256'][:16]}...  ({a.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
