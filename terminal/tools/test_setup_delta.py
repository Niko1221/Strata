"""Tests for setup.py's delta-update path (opt-in: STRATA_DELTA_UPDATE=1): a manifest (terminal/tools/delta_manifest.py)
named by DELTA_MANIFESTS turns a finished file at an older pin into the pinned file by fetching only the differing
sub-blocks over byte ranges (format 1, same-size), or by copying the unchanged tensors out of the old file and
fetching the rest (format 2, a file whose size moved: a metadata change, a re-quantization of the same model).
Covers the whole download() flow with a stale finish mark, the byte count actually asked of the server, the
reject-without-touching paths (wrong file, wrong pin, bytes that do not hash, no manifest), the strict manifest
reading, the builder, and the opt-in itself.

    python -m unittest tools.test_setup_delta
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import struct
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
from gguf_reader import GGUFFile  # noqa: E402  (what the tensor manifest reads the files with)
import local_delta  # noqa: E402  (the client-side planner: a format-2 plan with nothing published)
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
def delta_env(manifests: dict, on: bool = True, local: bool = False):
    """The opt-in, the manifest table and a copy that does not need reflink (the tests run on tmpfs).
    `local` adds STRATA_DELTA_LOCAL=1: ask the pinned URL for its header instead of reading a manifest."""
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
        if local:
            env["STRATA_DELTA_LOCAL"] = "1"
        else:
            env.pop("STRATA_DELTA_LOCAL", None)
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


class DeltaFixtures:
    """The files and servers the through-download tests share: the FROM and TO files, and a file already at the
    older pin with the finish mark the update must look past."""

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

    def file_at_old_pin(self, d, mark=True):
        dst = Path(d) / NAME
        dst.write_bytes(FROM)
        if mark:
            dst.with_name(NAME + ".done").write_text(f"sha256 {pin_of(FROM)[1]}")
        return dst


class DeltaThroughDownload(DeltaFixtures, unittest.TestCase):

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


def _kv(key, value) -> bytes:
    """One GGUF metadata entry: the test fixtures use strings and u32s, which is all the reader needs."""
    out = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 8 if isinstance(value, str) else 4)
    if isinstance(value, str):
        out += struct.pack("<Q", len(value)) + value.encode()
    else:
        out += struct.pack("<I", value)
    return out


def gguf_bytes(kvs: list, tensors: list, align: int = 32) -> bytes:
    """A minimal GGUF v3 with `tensors` (name, dtype id, payload) laid out one after another, each padded to
    `align` — the same layout a real quant uses, which is what the tensor manifest reads."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(_kv(k, v) for k, v in kvs)
    ti_len = sum(8 + len(n.encode()) + 4 + 16 + 4 + 8 for n, _, _ in tensors)
    data_start = -(- (len(header) + ti_len) // align) * align
    ti, body, cursor = bytearray(), bytearray(), data_start
    for name, dtype, payload in tensors:
        ti += (struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", 2)
               + struct.pack("<2Q", len(payload), 1) + struct.pack("<I", dtype)
               + struct.pack("<Q", cursor - data_start))
        body += payload + bytes(-(-len(payload) // align) * align - len(payload))   # padding to the next tensor
        cursor += -(-len(payload) // align) * align
    return header + bytes(ti) + bytes(data_start - len(header) - ti_len) + bytes(body)


def pay(seed: int, n: int) -> bytes:
    return bytes((i * 31 + seed) & 0xFF for i in range(n))


class TensorDeltaBuilder(unittest.TestCase):
    """delta_manifest's tensor manifest (format 2): what it accepts, what it refuses, and what it names."""

    T = [("tok.weight", 0, pay(1, 4096)), ("blk.a.weight", 1, pay(2, 8192)), ("blk.b.weight", 1, pay(3, 4096))]
    K0 = [("general.architecture", "qwen")]

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        (self.d / "a.gguf").write_bytes(gguf_bytes(self.K0, self.T))
        # a rebuilt chat template: the same weights, a bigger header, every payload byte shifted
        (self.d / "b.gguf").write_bytes(gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], self.T))
        # the same model requantized: one tensor stored differently (new dtype, new size), the others untouched
        requant = [("tok.weight", 0, pay(1, 4096)), ("blk.a.weight", 23, pay(9, 12288)), ("blk.b.weight", 1, pay(3, 4096))]
        (self.d / "r.gguf").write_bytes(gguf_bytes(self.K0, requant))
        # a different model: the same shape of file, but not the same tensors
        (self.d / "w.gguf").write_bytes(gguf_bytes(self.K0, [("tok.weight", 0, pay(1, 4096)),
                                                             ("other.weight", 1, pay(2, 8192))]))

    def run_cli(self, args) -> int:
        return delta_manifest.main(["--from", str(self.d / args[0]), "--to", str(self.d / args[1]),
                                    "--url", "https://x/y.gguf", "--out", str(self.d / "m.json"), *args[2:]])

    def test_a_metadata_size_change_is_a_tensor_manifest_without_force(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_cli(["a.gguf", "b.gguf"]), 0)
        man = json.loads((self.d / "m.json").read_text())
        self.assertEqual(man["format"], 2)
        self.assertEqual(man["src_total"], (self.d / "a.gguf").stat().st_size)
        self.assertEqual(man["total"], (self.d / "b.gguf").stat().st_size)
        # the only fetched bytes are the header (and its tensor table): the weights are copied from the old file
        self.assertEqual(man["fetched_bytes"], man["header_fetch"])
        self.assertLess(man["fetched_bytes"], man["total"])
        copied = sum(r["len"] for r in man["runs"] if r["src"] is not None)
        self.assertEqual(copied, sum(len(p) for _, _, p in self.T))   # every payload byte, copied from the old file

    def test_a_requantization_is_refused_without_force_and_named_with_it(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as e:
                self.run_cli(["a.gguf", "r.gguf"])
            self.assertIn("--force", str(e.exception))
            self.assertEqual(self.run_cli(["a.gguf", "r.gguf", "--force"]), 0)
        man = json.loads((self.d / "m.json").read_text())
        self.assertEqual(man["format"], 2)
        self.assertGreater(man["fetched_bytes"], man["header_fetch"])          # the changed tensor is fetched
        copied = sum(r["len"] for r in man["runs"] if r["src"] is not None)
        self.assertGreaterEqual(copied, 4096 + 4096)                            # tok and blk.b are reused
        # the runs cover the new file exactly, in order
        cursor = 0
        for r in man["runs"]:
            self.assertEqual(r["dst"], cursor)
            cursor += r["len"]
        self.assertEqual(cursor, man["total"])

    def test_a_different_model_is_refused_even_with_force(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as e:
                self.run_cli(["a.gguf", "w.gguf", "--force"])
        self.assertIn("not the same model", str(e.exception))

    def test_a_non_gguf_size_change_is_refused(self):
        (self.d / "x.bin").write_bytes(b"\0" * 100)
        (self.d / "y.bin").write_bytes(b"\0" * 200)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as e:
                self.run_cli(["x.bin", "y.bin", "--force"])
        self.assertIn("GGUF", str(e.exception))


class TensorDeltaReading(unittest.TestCase):
    def test_a_run_list_that_does_not_cover_the_file_reads_as_none(self):
        (d := Path(tempfile.mkdtemp()))
        a = d / "a.gguf"; a.write_bytes(gguf_bytes([("general.architecture", "qwen")],
                                                   [("t", 0, pay(1, 2048))]))
        b = d / "b.gguf"; b.write_bytes(gguf_bytes([("general.architecture", "qwen"), ("k", "new")],
                                                   [("t", 0, pay(1, 2048))]))
        man = delta_manifest.build_tensor_manifest(a, b, "u")
        self.assertIs(setup._delta_tensor_manifest_ok(man, man["total"]), man)
        for run in man["runs"][1:]:                                            # opening a gap must read as nothing
            run["dst"] += 1
            self.assertIsNone(setup._delta_tensor_manifest_ok(man, man["total"]))
            run["dst"] -= 1
        self.assertIsNone(setup._delta_tensor_manifest_ok({**man, "total": man["total"] - 1}, man["total"] - 1))


class TensorDeltaThroughDownload(unittest.TestCase):
    """download() against a format-2 manifest: the file on disk is a complete older version of a DIFFERENT size,
    the server holds the new revision, and the only bytes asked of it are the manifest's fetch runs."""

    def fixtures(self, d):
        k0 = [("general.architecture", "qwen")]
        tensors = [("tok.weight", 0, pay(1, 1000)), ("blk.a.weight", 1, pay(2, 2000)), ("blk.b.weight", 1, pay(3, 500))]
        old = gguf_bytes(k0, tensors)
        new = gguf_bytes(k0 + [("tokenizer.chat_template", "y" * 1000)], tensors)   # grew, same weights
        (Path(d) / "old.gguf").write_bytes(old)
        (Path(d) / "new.gguf").write_bytes(new)
        return old, new

    def test_the_header_is_fetched_and_the_weights_are_copied(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            srv = Server(data=new)
            man = delta_manifest.build_tensor_manifest(Path(d) / "old.gguf", Path(d) / "new.gguf", srv.url)
            man["file"] = NAME
            msrv = Server(data=json.dumps(man).encode())
            with srv, msrv, delta_env({NAME: msrv.url}):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                dst.with_name(NAME + ".done").write_text(f"sha256 {pin_of(old)[1]}")   # the stale mark: it must not skip the file
                code, out = run_download(srv, d, pin_of(new))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), new)
                self.assertIn(f"sha256 {pin_of(new)[1]}", dst.with_name(NAME + ".done").read_text())
                self.assertIn("patched to the pinned version", out)
                self.assertEqual(fetched(srv), man["fetched_bytes"])                    # the header only, not the weights
                self.assertLess(fetched(srv), len(new) // 2)

    def test_a_shrink_works_too(self):
        with tempfile.TemporaryDirectory() as d:
            big, small = self.fixtures(d)[::-1]
            srv = Server(data=small)
            man = delta_manifest.build_tensor_manifest(Path(d) / "old.gguf", Path(d) / "new.gguf", srv.url)
            man["file"] = NAME
            msrv = Server(data=json.dumps(man).encode())
            with srv, msrv, delta_env({NAME: msrv.url}):
                dst = Path(d) / NAME
                dst.write_bytes(big)
                code, out = run_download(srv, d, pin_of(small))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), small)

    def test_a_file_of_another_size_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            srv = Server(data=new)
            man = delta_manifest.build_tensor_manifest(Path(d) / "old.gguf", Path(d) / "new.gguf", srv.url)
            with srv, delta_env({NAME: "unused"}), mock.patch.object(setup, "_delta_manifest", lambda n: man):
                dst = Path(d) / NAME
                dst.write_bytes(old[:len(old) - 10])                                    # not the manifest's src size
                self.assertFalse(setup.delta_update(srv.url, dst, (man["total"], man["to_sha256"])))
                self.assertEqual(dst.read_bytes(), old[:len(old) - 10])
                self.assertEqual(fetched(srv), 0)                                       # not a byte asked
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])

    def test_a_corrupt_byte_in_a_copied_tensor_stops_the_patch(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            hurt = bytearray(old); hurt[len(old) - 20] ^= 0xFF                          # a byte inside blk.b
            srv = Server(data=new)
            man = delta_manifest.build_tensor_manifest(Path(d) / "old.gguf", Path(d) / "new.gguf", srv.url)
            with srv, delta_env({NAME: "unused"}), mock.patch.object(setup, "_delta_manifest", lambda n: man):
                dst = Path(d) / NAME
                dst.write_bytes(bytes(hurt))
                self.assertFalse(setup.delta_update(srv.url, dst, (man["total"], man["to_sha256"])))
                self.assertEqual(dst.read_bytes(), bytes(hurt))                         # the original was never written
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])
                self.assertFalse(dst.with_name(NAME + ".done").exists())

    def test_fetched_bytes_that_do_not_hash_stop_the_patch(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            bad = bytearray(new); bad[128] ^= 0xFF                                      # the server's header is not the manifest's
            srv = Server(data=bytes(bad))
            man = delta_manifest.build_tensor_manifest(Path(d) / "old.gguf", Path(d) / "new.gguf", "u")
            with srv, delta_env({NAME: "unused"}), mock.patch.object(setup, "_delta_manifest", lambda n: man):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                self.assertFalse(setup.delta_update(srv.url, dst, (man["total"], man["to_sha256"])))
                self.assertEqual(dst.read_bytes(), old)
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])


class RemoteHeaderRead(unittest.TestCase):
    """gguf_reader can parse a byte source that is not a file on disk — which is what lets local_delta.py read a
    live URL's header and tensor table with a few ranged GETs instead of downloading the file."""

    DATA = gguf_bytes([("general.architecture", "qwen"), ("tokenizer.chat_template", "t" * 900)],
                      [("tok.weight", 0, pay(1, 1000)), ("blk.a.weight", 1, pay(2, 2000))])

    def test_a_reader_gives_the_same_table_as_a_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.gguf"
            p.write_bytes(self.DATA)
            local = GGUFFile(p)
            remote = GGUFFile(None, reader=local_delta.RangeFile(lambda s, e: self.DATA[s:e], len(self.DATA), 13),
                              size=len(self.DATA))
            self.assertEqual(remote.data_start, local.data_start)
            self.assertEqual(remote.metadata, local.metadata)
            self.assertEqual([(t.name, t.type_id, t.shape, t.offset) for t in remote.tensors],
                             [(t.name, t.type_id, t.shape, t.offset) for t in local.tensors])

    def test_a_reader_without_a_size_is_refused(self):
        with self.assertRaises(ValueError):
            GGUFFile(None, reader=local_delta.RangeFile(lambda s, e: self.DATA[s:e], len(self.DATA)))

    def test_the_reader_hands_back_what_it_read(self):
        """The header is read once by the parse and wanted again by the diff; `upto` answers from the kept bytes
        and only reads past them when the header region runs beyond what was kept."""
        r = local_delta.RangeFile(lambda s, e: self.DATA[s:e], len(self.DATA), 13)
        GGUFFile(None, reader=r, size=len(self.DATA))
        self.assertEqual(r.upto(len(self.DATA)), self.DATA)
        self.assertEqual(r.upto(r.MAX_KEEP + 1000), self.DATA[:r.MAX_KEEP + 1000])

    def test_a_source_that_ends_inside_the_header_is_refused(self):
        """The declared length is the pinned size; a live file that stops partway through the header is refused,
        not read as a shorter table (which would plan a patch against bytes that are not there)."""
        data = gguf_bytes([("general.architecture", "qwen"), ("tokenizer.chat_template", "t" * (1 << 16))],
                          [("tok.weight", 0, pay(1, 64))])
        cut = len(data) // 2                                  # inside the metadata, well before the payloads
        with self.assertRaises(ValueError):
            GGUFFile(None, reader=local_delta.RangeFile(lambda s, e: data[s:min(e, cut)], cut), size=cut)


class LocalPlanner(unittest.TestCase):
    """tools/local_delta.py: a format-2 plan made from the live bytes alone, with nothing published.
    What it may claim unchanged is what it can prove cheaply; everything else it refuses, and the caller
    downloads the file the ordinary way."""

    K0 = [("general.architecture", "qwen")]
    T = [("tok.weight", 0, pay(1, 4096)), ("blk.a.weight", 1, pay(2, 8192)), ("blk.b.weight", 1, pay(3, 4096))]

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.a = gguf_bytes(self.K0, self.T)
        self.b = gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], self.T)   # grew: the same weights
        (self.d / "a.gguf").write_bytes(self.a)

    def plan(self, live: bytes, name: str = "a.gguf", **kw) -> dict:
        return local_delta.plan(self.d / name, lambda s, e: live[s:e], "https://x/y.gguf", len(live), "0" * 64, **kw)

    def test_a_metadata_change_fetches_the_header_and_copies_every_weight(self):
        man = self.plan(self.b)
        data_start = GGUFFile(None, reader=io.BytesIO(self.b), size=len(self.b)).data_start
        self.assertEqual(man["format"], 2)
        self.assertTrue(man["provisional"])
        self.assertEqual(man["src_total"], len(self.a))
        self.assertEqual(man["total"], len(self.b))
        self.assertEqual(man["fetched_bytes"], man["header_fetch"])                  # no weight byte is fetched
        self.assertEqual(man["header_fetch"], data_start)                             # only the header and its table
        copied = sum(r["len"] for r in man["runs"] if r["src"] is not None)
        self.assertEqual(copied, len(self.b) - data_start)                             # every payload, where it moved to
        self.assertLess(man["probe_bytes"], 1 << 20)                                   # proved by samples, not by reading

    def test_the_plan_assembles_the_bytes_it_planned(self):
        man = self.plan(self.b)
        seen, out = 0, bytearray()
        with open(self.d / "a.gguf", "rb") as f:
            for r in man["runs"]:
                self.assertEqual(r["dst"], seen)                                      # a cover in order, no gaps
                seen += r["len"]
                if r["src"] is None:
                    out += self.b[r["dst"]:r["dst"] + r["len"]]
                else:
                    f.seek(r["src"])
                    out += f.read(r["len"])
        self.assertEqual(seen, len(self.b))
        self.assertEqual(bytes(out), self.b)

    def test_a_payload_that_is_only_moved_is_recognised_as_only_moved(self):
        """The template grew by a KB, so the payload below it is the same bytes moved down the file: the
        payload-wide shift check sees that, and the weights are copied from disk without full sampling."""
        big = [("tok.weight", 0, pay(1, 1 << 20)), ("blk.a.weight", 1, pay(2, 1 << 20)),
               ("blk.b.weight", 1, pay(3, 1 << 20))]
        grown = gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], big)
        (self.d / "big.gguf").write_bytes(gguf_bytes(self.K0, big))           # the same weights, the smaller header
        p = self.plan(grown, name="big.gguf")
        self.assertTrue(p["shift_ok"])
        self.assertEqual(p["fetched_bytes"], p["header_fetch"])                # nothing below the header is fetched
        hurt = [("tok.weight", 0, pay(1, 1 << 20)),
                ("blk.a.weight", 1, bytes(x ^ 0xFF for x in pay(2, 1 << 20))),  # one tensor rewritten
                ("blk.b.weight", 1, pay(3, 1 << 20))]
        q = self.plan(gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], hurt), name="big.gguf")
        self.assertFalse(q["shift_ok"])
        self.assertGreaterEqual(q["fetched_bytes"], q["header_fetch"] + (1 << 20))   # the rewritten tensor is fetched
        copied = sum(r["len"] for r in q["runs"] if r["src"] is not None)
        self.assertGreaterEqual(copied, 2 << 20)                                      # the other two weights are copied

    def test_the_same_file_again_is_no_update(self):
        with self.assertRaises(local_delta.Refused) as cm:
            self.plan(self.a)
        self.assertIn("same tensor table", str(cm.exception))

    def test_a_same_size_edit_inside_the_weights_is_refused_not_guessed(self):
        """The measured case (notes/delta-diff/gyro-m-patch-analysis.md): an identical tensor table and the same
        length carry an edit inside the payloads.  A client has no oracle for where, so guessing here would fetch
        4.96x what the publisher's block patch fetched."""
        hurt = bytearray(self.a)
        hurt[-20] ^= 0xFF
        with self.assertRaises(local_delta.Refused) as cm:
            self.plan(bytes(hurt))
        self.assertIn("inside the weights", str(cm.exception))

    def test_another_model_is_refused(self):
        other = gguf_bytes(self.K0, [("tok.weight", 0, pay(1, 4096)), ("other.weight", 1, pay(2, 8192))])
        with self.assertRaises(local_delta.Refused) as cm:
            self.plan(other)
        self.assertIn("not the same model", str(cm.exception))

    def test_a_dtype_change_needs_force(self):
        rq = gguf_bytes(self.K0, [("tok.weight", 0, pay(1, 4096)), ("blk.a.weight", 23, pay(9, 12288)),
                                   ("blk.b.weight", 1, pay(3, 4096))])
        with self.assertRaises(local_delta.Refused) as cm:
            self.plan(rq)
        self.assertIn("changed type or shape", str(cm.exception))
        man = self.plan(rq, force=True)
        self.assertTrue(any(r["src"] is None and r["len"] >= 12288 for r in man["runs"]))

    def test_a_tensor_whose_bytes_moved_is_fetched_while_the_rest_is_copied(self):
        moved = [("tok.weight", 0, pay(1, 4096)), ("blk.a.weight", 1, bytes(x ^ 0xFF for x in pay(2, 8192))),
                 ("blk.b.weight", 1, pay(3, 4096))]
        target = gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], moved)
        man = self.plan(target)
        got = sum(r["len"] for r in man["runs"] if r["src"] is None)
        self.assertGreaterEqual(got, 8192)                                            # the tensor that changed, plus the header
        self.assertLess(got, len(target) - 4096)                                      # the other two weights are copied

    def test_a_change_too_large_to_patch_is_refused(self):
        allnew = [(n, t, bytes(x ^ 0x5A for x in p)) for n, t, p in self.T]
        target = gguf_bytes(self.K0 + [("tokenizer.chat_template", "x" * 200)], allnew)
        with self.assertRaises(local_delta.Refused) as cm:
            self.plan(target)
        self.assertIn("full download is cheaper", str(cm.exception))
        man = self.plan(target, force=True)
        self.assertLessEqual(max(r["len"] for r in man["runs"] if r["src"] is None), local_delta.FETCH_CAP)


class LocalDeltaThroughDownload(unittest.TestCase):
    """download() when nothing is published: STRATA_DELTA_LOCAL=1 makes the pinned URL answer for the manifest, and
    without that flag the download is the plain one, byte for byte as it was before this path existed."""

    def fixtures(self, d):
        """Weights big enough that a probe is a fraction of a tensor, the way a real quant is: a 4 MB file whose
        chat template grew by a KB, so the patch should ask for a few hundred KB and not the file."""
        k0 = [("general.architecture", "qwen")]
        tensors = [("tok.weight", 0, pay(1, 1 << 20)), ("blk.a.weight", 1, pay(2, 2 << 20)),
                   ("blk.b.weight", 1, pay(3, 1 << 20))]
        old = gguf_bytes(k0, tensors)
        new = gguf_bytes(k0 + [("tokenizer.chat_template", "y" * 1000)], tensors)     # the chat template grew
        (Path(d) / "old.gguf").write_bytes(old)
        return old, new

    def test_the_pinned_url_answers_for_the_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            srv = Server(data=new)
            with srv, delta_env({}, local=True):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                code, out = run_download(srv, d, pin_of(new))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), new)
                self.assertIn(f"sha256 {pin_of(new)[1]}", dst.with_name(NAME + ".done").read_text())
                self.assertIn("reading", out)
                self.assertLess(fetched(srv), len(new))                               # not a re-download of the file

    def test_without_the_local_flag_the_download_is_the_ordinary_one(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            srv = Server(data=new)
            with srv, delta_env({}):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                code, out = run_download(srv, d, pin_of(new))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), new)
                self.assertNotIn("pinned header", out)
                self.assertGreaterEqual(fetched(srv), len(new))                       # the whole file, as before

    def test_a_wrong_pinned_hash_still_stops_the_patch(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = self.fixtures(d)
            bad = bytearray(new)
            bad[64] ^= 0xFF                                             # the server is not the pinned revision
            srv = Server(data=bytes(bad))
            with srv, delta_env({}, local=True):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                code, out = run_download(srv, d, pin_of(new))
                self.assertIn("pinned header", out)                                   # the local plan was made and applied
                self.assertIn("does not match the pinned SHA-256", out)               # and the pin stopped it
                self.assertFalse(dst.exists())                                        # nothing landed as the file
                self.assertFalse(dst.with_name(NAME + ".done").exists())
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])


class DryRun(DeltaFixtures, unittest.TestCase):
    """STRATA_DELTA_DRY=1 (--delta-dry-run): the worth-it question.  download() builds the very plan delta_update
    would follow and reports what it fetches — but the file, its finish mark and the wire stay untouched."""

    def test_a_published_manifest_plan_is_reported_without_a_fetch(self):
        srv = Server(data=TO)
        man = json.dumps(delta_manifest.build_manifest(self._src(), self._to_file(srv.url),
                                                       srv.url, piece=PIECE, sub=SUB))
        msrv = Server(data=man.encode())
        with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}), \
                mock.patch.dict(os.environ, {"STRATA_DELTA_DRY": "1"}):
            with tempfile.TemporaryDirectory() as d:
                dst = self.file_at_old_pin(d)
                code, out = run_download(srv, d, pin_of(TO))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), FROM)                       # nothing was patched
                self.assertIn(f"sha256 {pin_of(FROM)[1]}",                      # and the old mark still stands
                              dst.with_name(NAME + ".done").read_text())
                self.assertEqual(fetched(srv), 0)                              # the new revision was never fetched
                self.assertIn("would fetch", out)
                self.assertIn("a re-download would fetch", out)
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])

    def test_the_local_planner_reports_the_same_answer_with_no_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = LocalDeltaThroughDownload.fixtures(self, d)
            srv = Server(data=new)
            with srv, delta_env({}), mock.patch.dict(os.environ, {"STRATA_DELTA_DRY": "1"}):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                code, out = run_download(srv, d, pin_of(new))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), old)                        # nothing was patched
                self.assertIn("would fetch", out)
                self.assertLess(fetched(srv), len(new) // 2)                   # header and samples only, not the file
                self.assertFalse(dst.with_name(NAME + ".done").exists())

    def test_a_stale_mark_does_not_short_circuit_the_answer(self):
        """download() has its own done-mark fast path for a mark naming this pin; a dry run of a file whose mark
        names an older SHA-256 must reach the planner and answer the worth-it question, not say "done"."""
        with tempfile.TemporaryDirectory() as d:
            old, new = LocalDeltaThroughDownload.fixtures(self, d)
            srv = Server(data=new)
            with srv, delta_env({}), mock.patch.dict(os.environ, {"STRATA_DELTA_DRY": "1"}):
                dst = Path(d) / NAME
                dst.write_bytes(old)
                dst.with_name(NAME + ".done").write_text(f"sha256 {pin_of(old)[1]}")   # the stale mark of the old file
                code, out = run_download(srv, d, pin_of(new))
                self.assertIsNone(code, out)
                self.assertIn("would fetch", out)                                       # answered, not short-circuited
                self.assertEqual(dst.read_bytes(), old)                                 # and the stale mark still stands

    def test_without_a_plan_the_answer_is_the_full_download(self):
        """FROM/TO are not GGUFs and no manifest is published: the planner has nothing to settle, and the honest
        answer is that the update is a full re-download — which a dry run does not start."""
        with tempfile.TemporaryDirectory() as d:
            srv = Server(data=FROM)                                           # the served file is not even this model
            with srv, delta_env({}), mock.patch.dict(os.environ, {"STRATA_DELTA_DRY": "1"}):
                dst = Path(d) / NAME
                dst.write_bytes(TO)                                         # a file at the wrong bytes for this pin
                code, out = run_download(srv, d, pin_of(FROM))
                self.assertIsNone(code, out)
                self.assertIn("no delta plan", out)
                self.assertEqual(dst.read_bytes(), TO)                        # no re-download: the bytes on disk are still the old file's
                self.assertEqual(list(Path(d).glob("*.part")), [])


class DeltaStabilityHardening(unittest.TestCase):
    """Stability & Windows edge-case stress tests for opt-in delta updates (PR #12064 hardening)."""

    def _manifest_server(self, tmp: str):
        src = Path(tmp) / "from.gguf"
        dst = Path(tmp) / "to.gguf"
        src.write_bytes(FROM)
        dst.write_bytes(TO)
        return json.dumps(delta_manifest.build_manifest(src, dst, "u", piece=PIECE, sub=SUB)).encode()

    def test_corrupt_http_range_200_or_bad_content_range_falls_back_cleanly(self):
        """Non-206 (e.g. 200 OK) or mismatched Content-Range fails delta safely, leaves dst intact, cleans .delta.part."""
        class _FakeResp:
            def __init__(self, status, headers, data):
                self.status = status
                self.headers = headers
                self._buf = io.BytesIO(data)
            def read(self, n=-1):
                return self._buf.read(n)
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        with mock.patch.object(setup, "_open_net", return_value=_FakeResp(200, {}, b"x" * 16)):
            with self.assertRaises(setup._NoRange):
                setup._delta_fetch_range("http://127.0.0.1/x", 10, 26)
        with mock.patch.object(setup, "_open_net", return_value=_FakeResp(206, {"Content-Range": "bytes 0-15/100"}, b"x" * 16)):
            with self.assertRaises(setup._NoRange):
                setup._delta_fetch_range("http://127.0.0.1/x", 10, 26)
        with mock.patch.object(setup, "_open_net", return_value=_FakeResp(206, {"Content-Range": "bytes 10-25/100"}, b"x" * 8)):
            with self.assertRaises(OSError):
                setup._delta_fetch_range("http://127.0.0.1/x", 10, 26)

    def test_interrupted_transfer_cleans_delta_part_and_preserves_original_file(self):
        """An exception mid-transfer removes .delta.part completely and never corrupts the existing model file."""
        with tempfile.TemporaryDirectory() as d:
            msrv = Server(data=self._manifest_server(d))
            srv = Server(data=TO)
            with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}, on=True):
                dst = Path(d) / NAME
                dst.write_bytes(FROM)
                calls = [0]
                real_fetch = setup._delta_fetch_range
                def flaky_fetch(url, start, end):
                    calls[0] += 1
                    if calls[0] >= 2:
                        raise OSError("simulated mid-transfer disconnect")
                    return real_fetch(url, start, end)
                with mock.patch.object(setup, "_delta_fetch_range", side_effect=flaky_fetch):
                    ok = setup.delta_update(srv.url, dst, pin_of(TO))
                self.assertFalse(ok)
                self.assertEqual(dst.read_bytes(), FROM)
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])

    def test_whole_file_sha_mismatch_discards_part_and_falls_back_to_full_download(self):
        """If assembled file fails final whole-file SHA-256 verification, .delta.part is discarded and download() recovers."""
        with tempfile.TemporaryDirectory() as d:
            msrv = Server(data=self._manifest_server(d))
            srv = Server(data=TO)
            with srv, msrv, small_pieces(), delta_env({NAME: msrv.url}, on=True):
                dst = Path(d) / NAME
                dst.write_bytes(FROM)
                # Force _hash_file to fail ONLY on .delta.part so whole-file check rejects and falls back to full download
                real_hash = setup._hash_file
                def bad_delta_hash(path, expected_size=None, *a, **kw):
                    if Path(path).name.endswith(".delta.part"):
                        return "0" * 64
                    return real_hash(path, expected_size, *a, **kw)
                with mock.patch.object(setup, "_hash_file", side_effect=bad_delta_hash):
                    code, out = run_download(srv, d, pin_of(TO))
                self.assertIsNone(code, out)
                self.assertEqual(dst.read_bytes(), TO)
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])

    def test_dual_version_also_sha_in_done_mark_never_forces_redownload(self):
        """Dual-version pins (e.g. F22 UD-Q8_K_XL v2 + v3.5) with `also=` stay skipped when .done names the accepted alt SHA."""
        with tempfile.TemporaryDirectory() as d:
            srv = Server(data=TO)
            with srv, small_pieces(), delta_env({}, on=True):
                dst = Path(d) / NAME
                dst.write_bytes(FROM)
                dst.with_name(NAME + ".done").write_text(f"sha256 {pin_of(FROM)[1]}")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    setup.download(srv.url, dst, expect=pin_of(TO), also=(pin_of(FROM),), rewrite_source=False)
                self.assertEqual(fetched(srv), 0)
                self.assertEqual(dst.read_bytes(), FROM)

    def test_native_clone_and_fsync_on_current_os(self):
        """Real _delta_clone (no mock!) + writable-handle fsync + atomic.replace succeed natively on Windows & POSIX."""
        with tempfile.TemporaryDirectory() as d:
            msrv = Server(data=self._manifest_server(d))
            srv = Server(data=TO)
            with srv, msrv, small_pieces(), mock.patch.dict(setup.DELTA_MANIFESTS, {NAME: msrv.url}, clear=True), \
                    mock.patch.dict(os.environ, {"STRATA_DELTA_UPDATE": "1"}, clear=False):
                dst = Path(d) / NAME
                dst.write_bytes(FROM)
                self.assertTrue(setup.delta_update(srv.url, dst, pin_of(TO)))
                self.assertEqual(dst.read_bytes(), TO)
                self.assertEqual(list(Path(d).glob("*.delta.part")), [])


if __name__ == "__main__":
    unittest.main()
