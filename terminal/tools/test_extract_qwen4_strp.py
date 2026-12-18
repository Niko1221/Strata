"""Unit tests for `terminal/tools/extract_qwen4_strp.py` and the bundled `terminal/data/qwen4_strp_ranks.bin`."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import extract_qwen4_strp as ext
from strata_control import qwen4_family as F


def _compress_zstd(data: bytes) -> bytes:
    try:
        import zstandard
        return zstandard.ZstdCompressor().compress(data)
    except ImportError:
        from compression import zstd
        return zstd.compress(data)


def _zstd_available() -> bool:
    """The fixture's Section 0 is zstd-compressed and the extractor decompresses it: needs the `zstandard` package or Python 3.14's `compression.zstd`.  Neither is in the Linux test runners' Python 3.12 venv
    (requirements.txt does not list it): the test then skips there instead of failing on an ImportError of the fixture builder (l620, 2026-12-16)."""
    for name in ("zstandard", "compression.zstd"):
        try:
            __import__(name)
            return True
        except ImportError:
            continue
    return False


def _write_fake_strata(path: Path, recs: list[tuple[int, int, float, float, int]]) -> None:
    """Build a minimal valid `.strata` v1.1 container with Section 0 (zstd manifest) and Section 1 (`sq.expert_profile_strp`)."""
    payload = bytearray(struct.pack("<4sI", b"STRP", len(recs)))
    for l, e, p, pb, b in recs:
        payload += struct.pack("<HHffI", l, e, p, pb, b)

    s1_off = 16384
    t_off = 2048
    sec1 = b"\x00" * t_off + bytes(payload)
    manifest = {"trunk_tensors": [{"name": "sq.expert_profile_strp", "format": "BIN", "offset": t_off, "bytes": len(payload)}]}
    sec0 = _compress_zstd(json.dumps(manifest).encode("utf-8"))
    s0_off = s1_off + len(sec1)

    hdr = bytearray(16384)
    hdr[0:16] = b"STRATA\x00\x01\x01\x00\x00\x00\x00\x00\x06\x00"
    struct.pack_into("<QQ", hdr, 0x20, s0_off, len(sec0))
    struct.pack_into("<QQ", hdr, 0x20 + 64, s1_off, len(sec1))
    path.write_bytes(bytes(hdr) + sec1 + sec0)


class ExtractQwen4StrpTests(unittest.TestCase):
    @unittest.skipUnless(_zstd_available(), "needs the zstandard package or Python 3.14's compression.zstd (not in the Linux runners' Python 3.12)")
    def test_extracts_and_sorts_real_format_fixture(self):
        # 40 x 256 fixture with distinct non-uniform p_hit and slab_bytes
        recs = []
        for l in range(ext.N_LAYER):
            for e in range(ext.N_EXPERT):
                # Make (l=7, e=200) hottest by p_hit, and (l=0, e=1) hottest by per_byte (tiny slab)
                p = float((l * 13 + e * 37) % 10000 + 1) / 100000.0
                slab = 2_000_000
                if (l, e) == (7, 200):
                    p = 0.99
                    slab = 2_000_000
                elif (l, e) == (0, 1):
                    p = 0.50
                    slab = 100_000
                recs.append((l, e, p, p / float(slab), slab))

        with tempfile.TemporaryDirectory() as td:
            strata_p = Path(td) / "fixture.strata"
            out_p = Path(td) / "ranks.bin"
            _write_fake_strata(strata_p, recs)

            got_recs = ext.extract_records(strata_p)
            self.assertEqual(len(got_recs), ext.N_TOTAL)

            rc = ext.main(["--strata", str(strata_p), "--out", str(out_p)])
            self.assertEqual(rc, 0)
            raw = out_p.read_bytes()
            self.assertEqual(len(raw), ext.STRP_V1_BYTES)
            ranked = ext.verify_strp_v1(raw)
            self.assertEqual(ranked[0], (7, 200))

            # --verify succeeds
            self.assertEqual(ext.main(["--verify", str(out_p)]), 0)

            # per_byte ordering puts (0, 1) first
            raw_pb = ext.build_strp_v1(got_recs, sort_by="per_byte")
            ranked_pb = ext.verify_strp_v1(raw_pb)
            self.assertEqual(ranked_pb[0], (0, 1))

    def test_missing_or_invalid_strata_fails_without_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                ext.extract_records(Path(td) / "missing.strata")
            bad = Path(td) / "bad.strata"
            bad.write_bytes(b"not a strata file" * 32)
            with self.assertRaises(ValueError):
                ext.extract_records(bad)

    def test_bundled_qwen4_strp_ranks_bin_is_valid_real_strp_v1(self):
        self.assertTrue(F.CALIBRATED_PROFILE_FILE.is_file(), f"missing {F.CALIBRATED_PROFILE_FILE}")
        raw = F.CALIBRATED_PROFILE_FILE.read_bytes()
        self.assertEqual(len(raw), ext.STRP_V1_BYTES)
        ranked = ext.verify_strp_v1(raw)
        uniform = [(l, e) for e in range(ext.N_EXPERT) for l in range(ext.N_LAYER)]
        self.assertNotEqual(ranked, uniform, "bundled profile must be calibrated, not uniform 0..255")
        # Real Compact.strata sq.expert_profile_strp top-3 experts by p_hit
        self.assertEqual(ranked[:3], [(3, 246), (13, 5), (23, 10)])


if __name__ == "__main__":
    unittest.main()
