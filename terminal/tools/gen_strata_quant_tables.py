"""tools/gen_strata_quant_tables.py - writes tools/strata_quant_tables.py from the codebook data files in tools/format_tables/.

    python tools/gen_strata_quant_tables.py            (rewrites tools/strata_quant_tables.py)
    python tools/gen_strata_quant_tables.py --check    (exit 1 when the file is not what the data files give, or a data file or property is wrong)

The IQ grids, the sign table and the 4-bit value tables are data of the GGUF format (phaseA-tests/hy4gguf/FORMAT-SPEC.md, section 18 of
Part II).  tools/format_tables/*.txt hold them as text, one entry per line "index: v0 v1 ..." (decimal, element order); this script builds
tools/strata_quant_tables.py from those files and from nothing else.  The Python dequantizers (tools/strata_quants.py) read the module, and
tools/gen_quant_header.py writes the engines' quant header (include/strata/quant/strata-quant-common.h) from it.

Each table is stored as little-endian bytes (zlib + base64), the memory image of the C array: an entry of 8 one-byte values is one uint64
(value j in byte j), an entry of 4 one-byte values is one uint32, the small tables are arrays of single bytes (kvalues are int8).

--check also verifies each data file against its recorded sha256 and the format's properties: row counts, value sets, the sign table's
parity rule (ksigns[v] = v with bit 7 set when v has an odd number of one bits) and kmask[j] == 1 << j.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import pathlib
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tools" / "format_tables"
OUT = ROOT / "tools" / "strata_quant_tables.py"

#: (name, entry width in bytes, signed values) in the order of the module; the entry width is the number of values per row
TABLES = (("kmask_iq2xs", 1, False), ("ksigns_iq2xs", 1, False),
          ("iq2xxs_grid", 8, False), ("iq2xs_grid", 8, False), ("iq2s_grid", 8, False),
          ("iq3xxs_grid", 4, False), ("iq3s_grid", 4, False),
          ("kvalues_iq4nl", 1, True), ("kvalues_fp4", 1, True),
          ("iq1s_grid", 8, False))
EXPECT = {"kmask_iq2xs": 8, "ksigns_iq2xs": 128, "iq2xxs_grid": 256, "iq2xs_grid": 512, "iq2s_grid": 1024, "iq3xxs_grid": 256,
          "iq3s_grid": 512, "kvalues_iq4nl": 16, "kvalues_fp4": 16, "iq1s_grid": 2048}
#: the file each table is in (the four small tables share small_tables.txt)
FILE_OF = {"kmask_iq2xs": "small_tables", "ksigns_iq2xs": "small_tables", "kvalues_iq4nl": "small_tables", "kvalues_fp4": "small_tables"}
#: allowed values per grid
VALUES = {"iq2xxs_grid": {8, 25, 43}, "iq2xs_grid": {8, 25, 43}, "iq2s_grid": {8, 25, 43},
          "iq3xxs_grid": {4, 12, 20, 28, 36, 44, 52, 62}, "iq3s_grid": {1, 3, 5, 7, 9, 11, 13, 15}, "iq1s_grid": {-1, 0, 1}}
#: sha256 of the data files with line ends normalised to LF
SHA256 = {
    "iq1s_grid": "072f02f8d9698f80573b3962d9b98ee0273e81d24b0e11e32ab54ccdbb4f7c1a",
    "iq2s_grid": "a891d57c3b8e394b6f2533e8078667643d042621a0c3c538d746e509fdc56c2d",
    "iq2xs_grid": "1d6030aa7c4975d4e23186d4da90b2e2dac281b7f8342b9acd49dbba52ecc8c5",
    "iq2xxs_grid": "542bed543eeae4958eaee179bed2c355c427ab50a7db4a84b0bc94c5065ef87e",
    "iq3s_grid": "2f499401b32258d354dcc49b97d0e9337e18a16b3ed15ec2f601ccabd5f96b3d",
    "iq3xxs_grid": "b7343ebe4ac4e1d96e0f3b108dd5adf5128925a64a97d26efe77b19814109f1a",
    "small_tables": "f972dd0ea55384de1648e4b9f52dc28cb5e15fe82945bc15af657f7445a73756",
}


def _read(stem: str) -> str:
    return (DATA / (stem + ".txt")).read_bytes().decode("utf-8").replace("\r\n", "\n")


def load(name: str) -> list[list[int]]:
    """the rows of a table: a list of value lists (the small tables have one row, a list of all their values)"""
    stem = FILE_OF.get(name, name)
    rows: list[list[int]] = []
    for ln in _read(stem).split("\n"):
        if not ln.strip() or ln.startswith("#"):
            continue
        key, _, vals = ln.partition(":")
        if stem == "small_tables":
            if key.strip() == name:
                return [[int(v) for v in vals.split()]]
        else:
            if int(key) != len(rows):
                raise SystemExit("%s: row index %s out of order (expected %d)" % (stem, key, len(rows)))
            rows.append([int(v) for v in vals.split()])
    if stem == "small_tables":
        raise SystemExit("table %s not found in %s" % (name, DATA / "small_tables.txt"))
    return rows


def table_bytes(name: str, width: int, signed: bool) -> bytes:
    rows = load(name)
    out = bytearray()
    if name in FILE_OF:   # small table: one byte per value
        vals = rows[0]
        count = len(vals)
        for v in vals:
            if not (-128 <= v < 256 if signed else 0 <= v < 256):
                raise SystemExit("table %s: value %d does not fit a byte" % (name, v))
            out.append(v & 0xFF)
    else:
        count = len(rows)
        for r in rows:
            if len(r) != width:
                raise SystemExit("table %s: a row has %d values, expected %d" % (name, len(r), width))
            for v in r:
                out.append(v & 0xFF)   # -1 is the byte 0xFF
    if count != EXPECT[name]:
        raise SystemExit("table %s: %d entries, expected %d" % (name, count, EXPECT[name]))
    return bytes(out)


def check_properties() -> list[str]:
    bad: list[str] = []
    for stem, want in SHA256.items():
        got = hashlib.sha256(_read(stem).encode("utf-8")).hexdigest()
        if got != want:
            bad.append("format_tables/%s.txt: sha256 %s, recorded %s" % (stem, got[:16], want[:16]))
    for name, vals in VALUES.items():
        rows = load(name)
        seen = {v for r in rows for v in r}
        if len(rows) != EXPECT[name]:
            bad.append("%s: %d rows, expected %d" % (name, len(rows), EXPECT[name]))
        if not seen <= vals:
            bad.append("%s: values outside %s: %s" % (name, sorted(vals), sorted(seen - vals)))
        if len({tuple(r) for r in rows}) != len(rows):
            bad.append("%s: duplicate rows" % name)
    ks = load("ksigns_iq2xs")[0]
    if ks != [v | ((bin(v).count("1") & 1) << 7) for v in range(128)]:
        bad.append("ksigns_iq2xs: not the parity rule")
    if load("kmask_iq2xs")[0] != [1 << j for j in range(8)]:
        bad.append("kmask_iq2xs: not 1 << j")
    if len(load("kvalues_iq4nl")[0]) != 16 or len(load("kvalues_fp4")[0]) != 16:
        bad.append("kvalues: not 16 values")
    if sorted(load("kvalues_iq4nl")[0]) != load("kvalues_iq4nl")[0]:
        bad.append("kvalues_iq4nl: not increasing")
    return bad


def render() -> str:
    lines = ['"""GENERATED by tools/gen_strata_quant_tables.py from the GGUF reference tables. Do not edit.',
             '',
             'Each table is the little-endian memory image of the C array (zlib + base64); strata_quants.py reads them with numpy, and',
             'tools/gen_quant_header.py writes include/strata/quant/strata-quant-common.h from them."""',
             'import base64 as _b64',
             'import zlib as _zlib',
             '',
             '', 'def _t(s):', '    return _zlib.decompress(_b64.b64decode(s))', '', '']
    for name, width, signed in TABLES:
        raw = table_bytes(name, width, signed)
        blob = base64.b64encode(zlib.compress(raw, 9)).decode()
        lines.append("%s = _t(" % name.upper())
        for i in range(0, len(blob), 96):
            lines.append("    %r" % blob[i:i + 96])
        lines.append(")")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = check_properties()
    if bad:
        for b in bad:
            print("format table problem:", b)
        return 1
    want = render()
    if a.check:
        have = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if have != want:
            print("tools/strata_quant_tables.py is out of date: run python tools/gen_strata_quant_tables.py")
            return 1
        print("strata_quant_tables.py: ok (data files, properties, module)")
        return 0
    OUT.write_text(want, encoding="utf-8", newline="\n")
    print("wrote %s (%d bytes)" % (OUT, len(want)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
