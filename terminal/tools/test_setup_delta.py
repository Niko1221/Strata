"""Tests for setup.py's delta-update path (opt-in: STRATA_DELTA_UPDATE=1): a manifest (terminal/tools/delta_manifest.py)
named by DELTA_MANIFESTS turns a finished file at an older pin into the pinned file by fetching only the differing
sub-blocks over byte ranges.  Covers the whole download() flow with a stale finish mark, the byte count actually
asked of the server, the reject-without-touching paths (wrong file, wrong pin, bytes that do not hash, no manifest),
the strict manifest reading, the builder, and the opt-in itself.

    python -m unittest tools.test_setup_delta
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import delta_manifest  # noqa: E402
from test_setup_download import Server, small_pieces  # the local Range server and the downsized constants

NAME = "m.gguf"
PIECE, SUB = 8 << 10, 1 << 10              # 8 KiB pieces of 8 1-KiB sub-blocks (the manifest carries its own sizes)
N = 5 * PIECE + 3000                      # five whole pieces and a short last one
FROM = bytes((i * 7 + (i >> 8)) & 0xFF for i in range(N))


def changed(base: bytes, piece: int, sub: int, edits: list) -> bytes:
    """`base` with the sub-blocks of these pieces rewritten; the edits are (piece, sub, delta) triples."""
    out = bytearray(base)
    for i, j, d in edits:
        a = i * piece + j * sub
        out[a:a + min(sub, N - a)] = bytes((b + d) & 0xFF for b in base[a:a + min(sub, N - a)])
    return bytes(out)


# what the "new revision" of the model is: one sub-block in piece 1, three consecutive ones in piece 3
TO = changed(FROM, PIECE, SUB, [(1, 2, 1), (3, 0, 2), (3, 1, 2), (3, 2, 2)])
TO_BAD = changed(TO, PIECE, SUB, [(3, 1, 1)])    # the server's copy with one byte the manifest does not describe


def pin_of(data):
    return len(data), hashlib.sha256(data).hexdigest()


@contextlib.contextmanager
def delta_env(manifests: dict, on: bool = True):
    """The opt-in, the manifest table and a copy that does not need reflink (the tests run on tmpfs)."""
    def clone(src, dst):
        import shutil
        shutil.copyfile(src, dst)
        return True
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(setup, "DELTA_MANIFESTS", manifests))
        st.enter_context(mock.patch.object(setup, "_delta_clone", clone))
        env = dict(os.environ)
        if on:
            env["STRATA_DELTA_UPDATE"] = "1"
        else:
            env.pop("STRATA_DELTA_UPDATE", None)
        st.enter_context(mock.patch.dict(os.environ, env, clear=True))
        yield


def run_download(srv, d, pin, out=None):
    """setup.download() of the server's file into folder d, pinned to `pin`; returns (exit code or None, stdout)."""
    dst = Path(d) / NAME
    out = out or io.StringIO()
    code = None
    with mock.patch.object(setup, "file_pin", lambda u: pin), contextlib.redirect_stdout(out):
        try:
            setup.download(srv.url, dst, "the model")
        except SystemExit as e:
            code = e.code if e.code is not None else 0
    return code, out.getvalue()


def fetched(srv):
    """The bytes the ranged GETs brought back, the one-byte probes left out."""
    return sum(e - s + 1 for s, e in srv.gets if (s, e) != (0, 0))


class Builder(unittest.TestCase):
    def test_the_manifest_names_both_versions_and_only_the_differing_pieces(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(FROM); b.write_bytes(TO)
            man = delta_manifest.build_manifest(a, b, "https://x/y.gguf", piece=PIECE, sub=SUB)
            self.assertEqual(man["from_sha256"], pin_of(FROM)[1])
            self.assertEqual(man["to_sha256"], pin_of(TO)[1])
            self.assertEqual(len(man["piece_from"]), 6)                      # five whole pieces and the short one
            self.assertEqual(sorted(man["sub_hashes"]), ["1", "3"])          # only the pieces that differ carry sub-hashes
            self.assertEqual(len(man["sub_hashes"]["3"]["to"]), 8)

    def test_identical_files_and_different_sizes_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(FROM); b.write_bytes(FROM)
            with self.assertRaises(SystemExit):
                delta_manifest.build_manifest(a, b, "u", piece=PIECE, sub=SUB)
            b.write_bytes(FROM + b"x")
            with self.assertRaises(SystemExit):
                delta_manifest.build_manifest(a, b, "u", piece=PIECE, sub=SUB)


class ManifestReading(unittest.TestCase):
    def test_a_manifest_that_is_not_a_manifest_reads_as_none(self):
        with tempfile.TemporaryDirectory() as d:
            man = json.dumps({"format": 1, "file": NAME, "total": N, "piece": PIECE, "sub": SUB,
                              "from_sha256": "z" * 64, "to_sha256": "z" * 64,
                              "piece_from": [], "piece_to": [], "sub_hashes": {}})
            (Path(d) / NAME).write_text(man)                                # a hash the reader will not accept
            srv = Server(data=man.encode())
            with srv, delta_env({NAME: srv.url}):
                self.assertIsNone(setup._delta_manifest(NAME))

    def test_a_wrongly_sized_sub_block_table_reads_as_none(self):
        a = Path(tempfile.mkdtemp())
        (a / "f").write_bytes(FROM); (a / "g").write_bytes(TO)
        man = delta_manifest.build_manifest(a / "f", a / "g", "u", piece=PIECE, sub=SUB)
        man["sub_hashes"]["1"]["to"] = man["sub_hashes"]["1"]["to"][:1]
        srv = Server(data=json.dumps(man).encode())
        with srv, delta_env({NAME: srv.url}):
            self.assertIsNone(setup._delta_manifest(NAME))


class Plan(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp()
        self.src, self.new = Path(d) / "f", Path(d) / "g"
        self.src.write_bytes(FROM); self.new.write_bytes(TO)
        self.man = delta_manifest.build_manifest(self.src, self.new, "u", piece=PIECE, sub=SUB)

    def test_consecutive_sub_blocks_merge_and_the_ranges_are_absolute(self):
        ranges = setup.delta_plan(self.src, self.man)
        self.assertEqual(ranges, [(1 * PIECE + 2 * SUB, SUB), (3 * PIECE, 3 * SUB)])

    def test_a_file_that_is_not_the_source_of_the_manifest_is_rejected(self):
        hurt = bytearray(FROM)
        hurt[500] ^= 0xFF                                                   # a byte in a piece the manifest calls identical
        (self.src).write_bytes(bytes(hurt))
        self.assertIsNone(setup.delta_plan(self.src, self.man))
        self.new.write_bytes(FROM[:N // 2])
        self.assertIsNone(setup.delta_plan(self.new, self.man))             # wrong size


class DeltaThroughDownload(unittest.TestCase):
    """The whole flow behind download(): a file at the older pin, its old finish mark, and the server serving the
    new revision.  This is also the regression test for the finish mark: a mark naming an older SHA-256 used to make
    download() declare the file done, and the file stayed at the old version."""

    def file_at_old_pin(self, d, mark=True):
        dst = Path(d) / NAME
        dst.write_bytes(FROM)
        if mark:
            dst.with_name(NAME + ".done").write_text(f"sha256 {pin_of(FROM)[1]}")
        return dst

    def test_the_changed_parts_only_and_nothing_else(self):
        srv = Server(data=TO)
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file(srv.url), srv.url, piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}):
            with tempfile.TemporaryDirectory() as d:
                dst = self.file_at_old_pin(d)
                code, out = run_download(srv, d, pin_of(TO))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), TO)
                self.assertIn(f"sha256 {pin_of(TO)[1]}", dst.with_name(NAME + ".done").read_text())
                self.assertLess(fetched(srv), len(TO) // 2)                 # only the differing sub-blocks, not the model
                self.assertEqual(fetched(srv), SUB + 3 * SUB)               # exactly the four changed sub-blocks
                self.assertIn("updated to the pinned version", out)

    def test_a_corrupt_byte_in_an_identical_piece_falls_back_to_the_repair(self):
        """delta rejects the file cheaply (its piece hash says it is not the manifest's source); the repair path then
        reads it again against the server and fixes exactly that piece."""
        srv = Server(data=TO)
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file(srv.url), "u", piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        hurt = bytearray(FROM); hurt[PIECE // 2] ^= 0xFF
        with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}):
            with tempfile.TemporaryDirectory() as d:
                dst = Path(d) / NAME
                dst.write_bytes(bytes(hurt))
                code, out = run_download(srv, d, pin_of(TO))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), TO)
                self.assertIn("downloading only those parts", out)         # delta said no, the repair said which parts

    def test_the_opt_in_off_means_the_old_behaviour_the_whole_file_read(self):
        """With STRATA_DELTA_UPDATE unset nothing new is fetched: the repair path compares the file against the
        server piece by piece, which is the whole file over the wire.  The pair of these two tests is the bandwidth claim."""
        srv = Server(data=TO)
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file(srv.url), "u", piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}, on=False):
            with tempfile.TemporaryDirectory() as d:
                dst = self.file_at_old_pin(d)
                code, out = run_download(srv, d, pin_of(TO))
                self.assertIsNone(code, out)
                self.assertGreaterEqual(fetched(srv), len(TO))              # everything again: the repair re-reads the whole file

    def test_a_manifest_for_another_pin_does_not_run(self):
        srv = Server(data=TO)
        d = tempfile.mkdtemp()
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file("u"), "u", piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        with srv, msrv, delta_env({NAME: msrv.url}):
            dst = Path(d) / NAME
            dst.write_bytes(FROM)
            self.assertFalse(setup.delta_update(srv.url, dst, (len(FROM), "0" * 64)))   # the manifest ends at another SHA-256
            self.assertEqual(dst.read_bytes(), FROM)
            self.assertEqual(fetched(srv), 0)                              # not a byte asked of the file server

    def test_bytes_that_do_not_hash_to_the_manifest_stop_the_update_before_the_replace(self):
        srv = Server(data=TO_BAD)                                          # a server whose bytes are not the manifest's TO file
        d = tempfile.mkdtemp()
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file(srv.url), "u", piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        with srv, msrv, delta_env({NAME: msrv.url}):
            dst = Path(d) / NAME
            dst.write_bytes(FROM)
            self.assertFalse(setup.delta_update(srv.url, dst, pin_of(TO)))
            self.assertEqual(dst.read_bytes(), FROM)                       # the original was never opened for writing
            self.assertEqual(list(Path(d).glob("*.delta.part")), [])       # the copy is gone
            self.assertFalse(dst.with_name(NAME + ".done").exists())       # nothing was marked done

    def _tmp(self):
        return Path(tempfile.mkdtemp())

    def _src(self):
        p = self._tmp() / "from.bin"
        p.write_bytes(FROM)
        return p

    def _to_file(self, url):
        p = self._tmp() / "to.bin"
        p.write_bytes(TO)
        return p


if __name__ == "__main__":
    unittest.main()
