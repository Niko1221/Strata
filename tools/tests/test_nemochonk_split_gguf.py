"""tools/tests/test_nemochonk_split_gguf.py - the NemoChonk role splitter (tools/hakua/nemochonk_split_gguf.py).

    python -m pytest tools/tests/test_nemochonk_split_gguf.py

Three tiny synthetic `nemochonk` shards carry tensors of every role (dense attention / norm / router /
shared expert, routed expert stacks, a token map, an MTP head and DFlash2 drafter tensors), and two
more cases carry the real shapes: a `blk.40.*` MTP shard (block_count 41 with one NextN layer, as the
real NemoChonk MTP GGUF) and a `dflash` drafter shard (selector / conv tensors beside ordinary names).
The tests check the role table, the inspect counts and sizes, that a full split reproduces every
tensor byte for byte, the --roles selection, that --delete-consumed removes a shard only once every
role in it was written, and that a .gguf.tmp resumes when one shard is gone.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS / "hakua"))
import nemochonk_split_gguf as SPLIT  # noqa: E402
import nemochonk_splitter  # noqa: E402
from dsv41.pack_gguf import Gguf  # noqa: E402  (the reader the splitter uses)

F32, Q8_0, I32 = 0, 8, 26
ALIGN = 32
# (name, ggml type, dims, payload bytes)
SHARD1 = [
    ("token_embd.weight", F32, [8, 4], 128),
    ("blk.0.attn_norm.weight", F32, [4], 16),
    ("blk.0.ffn_up_exps.weight", Q8_0, [32, 2], 68),          # 2 blocks of 34 bytes
    ("blk.0.ffn_down_exps.weight", F32, [4, 2], 32),
]
SHARD2 = [
    ("blk.0.ffn_gate_inp.weight", F32, [4, 2], 32),
    ("blk.0.ffn_up_shexp.weight", F32, [4, 2], 32),
    ("blk.0.ffn_latent_down.weight", F32, [4], 16),
    ("tokenizer.ggml.token_map", I32, [4], 16),
    ("output_norm.weight", F32, [4], 16),
    ("blk.40.nextn.eh_proj.weight", F32, [4], 16),
]
SHARD3 = [
    ("mtp.0.enorm.weight", F32, [4], 16),
    ("dspark.markov_w1.weight", F32, [4], 16),
    ("enc.output_norm.weight", F32, [4], 16),
    ("fc.weight", F32, [4], 16),
]
ALL = SHARD1 + SHARD2 + SHARD3
# the real NemoChonk-Nano-95B-A7B-Preview-MTP.gguf shape: blk.40.* of a 40-block trunk, declaring
# block_count 41 and one NextN layer (read from its header by a Range request)
MTP_TRUNK = [
    ("blk.0.attn_q.weight", F32, [4], 16),
    ("blk.39.attn_q.weight", F32, [4], 16),
]
MTP_SHARD = [
    ("blk.40.attn_q.weight", F32, [4], 16),
    ("blk.40.ffn_down_exps.weight", F32, [4], 16),
    ("blk.40.ffn_gate_inp.weight", F32, [4], 16),
]
# the real `dflash` drafter shape (foobarbif/Qwen4-35B-A3B-DFlash2-GGUF): selector and conv tensors
# beside ordinary names, every one dflash2 by the shard's architecture
DFLASH_SHARD = [
    ("selector_hidden.weight", F32, [4], 16),
    ("selector_predecessor.weight", F32, [4], 16),
    ("selector_successor.weight", F32, [4], 16),
    ("fc.weight", F32, [4], 16),
    ("enc.output_norm.weight", F32, [4], 16),
    ("blk.0.attn_conv_base", F32, [4], 16),
    ("blk.0.attn_conv_proj.weight", F32, [4], 16),
    ("blk.0.ffn_conv_base", F32, [4], 16),
    ("blk.0.ffn_conv_proj.weight", F32, [4], 16),
    ("blk.0.attn_q.weight", F32, [4], 16),
]


def tensor_payload(name: str, nbytes: int) -> bytes:
    """Deterministic bytes for one tensor, so every copy can be compared exactly."""
    seed = sum(name.encode("utf-8")) % 251
    return bytes((seed + 7 * i) & 0xFF for i in range(nbytes))


def expected(tensors) -> dict[str, tuple[int, list[int], bytes]]:
    return {name: (typ, list(dims), tensor_payload(name, n)) for name, typ, dims, n in tensors}


def _align_up(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _kv_bytes(key: str, value) -> bytes:
    kb = key.encode("utf-8")
    out = struct.pack("<Q", len(kb)) + kb
    if isinstance(value, str):
        vb = value.encode("utf-8")
        return out + struct.pack("<IQ", 8, len(vb)) + vb
    if isinstance(value, int):
        return out + struct.pack("<II", 4, value)
    raise TypeError(value)


def write_fixture(path: Path, tensors, kv: dict | None = None) -> None:
    """Write one minimal GGUF v3 shard: the metadata, the tensor infos and their padded data."""
    meta = {"general.architecture": "nemochonk", "general.name": "NemoChonk-Synthetic", **(kv or {})}
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        header += _kv_bytes(key, value)
    cur = 0
    for name, typ, dims, nbytes in tensors:
        nb = name.encode("utf-8")
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", typ, cur)
        cur += _align_up(nbytes)
    header += b"\x00" * (_align_up(len(header)) - len(header))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        for name, _typ, _dims, nbytes in tensors:
            f.write(tensor_payload(name, nbytes))
            f.write(b"\x00" * (_align_up(nbytes) - nbytes))


def read_tensors(path: Path) -> dict[str, tuple[int, list[int], bytes]]:
    """Every tensor of a GGUF read back through the Gguf class: type, dims and data bytes."""
    g = Gguf(path)
    out = {}
    with path.open("rb") as f:
        for name, typ, dims, off in g.tensors:
            f.seek(g.data_start + off)
            out[name] = (typ, list(dims), f.read(SPLIT.tensor_nbytes(typ, dims)))
    return out


def write_shards(src: Path) -> tuple[Path, Path, Path]:
    s1, s2, s3 = (src / ("m-%05d-of-00003.gguf" % i) for i in (1, 2, 3))
    write_fixture(s1, SHARD1)
    write_fixture(s2, SHARD2)
    write_fixture(s3, SHARD3)
    return s1, s2, s3


KV = {"general.architecture": "nemochonk", "general.name": "NemoChonk-Synthetic"}


class ClassifyTensor(unittest.TestCase):
    def test_roles_of_the_real_nemochonk_tensor_names(self):
        # names from the engine's NemoChonk layout table (family_layout.hpp: layer_tensors / global_tensors)
        # and from the DFlash2 / DSpark packs (tools/dflash2_pack.py, tools/dsv41/pack_gguf.py)
        table = {
            "token_embd.weight": "dense",
            "output.weight": "dense",
            "output_norm.weight": "dense",
            "hc_head_read.weight": "dense",
            "blk.0.attn_norm.weight": "dense",
            "blk.0.attn_q.weight": "dense",
            "blk.0.attn_k.weight": "dense",
            "blk.0.attn_v.weight": "dense",
            "blk.0.attn_output.weight": "dense",
            "blk.0.attn_gate.weight": "dense",
            "blk.0.ssm_a.weight": "dense",
            "blk.0.ssm_conv1d.weight": "dense",
            "blk.0.ssm_norm.weight": "dense",
            "blk.0.indexer.attn_k.weight": "dense",
            "blk.0.indexer.q_norm.bias": "dense",
            "blk.0.hc_attn_read.weight": "dense",
            "blk.0.ffn_norm.weight": "dense",
            "blk.0.ffn_gate_inp.weight": "dense",          # the router
            "blk.0.exp_probs_b.bias": "dense",             # the router bias
            "blk.0.ffn_latent_down.weight": "dense",
            "blk.0.ffn_up_shexp.weight": "dense",          # shared expert
            "blk.0.ffn_down_shexp.weight": "dense",
            "blk.0.ffn_up.weight": "dense",                # dense FFN
            "blk.0.ffn_down.weight": "dense",
            "blk.0.ffn_up_exps.weight": "experts",
            "blk.0.ffn_down_exps.weight": "experts",
            "blk.7.ffn_gate_exps.weight": "experts",
            "tokenizer.ggml.token_map": "shared",
            "blk.0.something_unlisted.weight": "shared",
            # MTP / NextN heads
            "blk.40.nextn.eh_proj.weight": "mtp",
            "blk.40.nextn.enorm.weight": "mtp",
            "blk.40.nextn.hnorm.weight": "mtp",
            "blk.40.nextn.shared_head_norm.weight": "mtp",
            "mtp.0.encoder.weight": "mtp",
            "blk.40.mtp.proj.weight": "mtp",
            # DFlash2 drafter tensors
            "dspark.markov_head.markov_w1.weight": "dflash2",
            "markov_w2.weight": "dflash2",
            "conf_proj.weight": "dflash2",
            "enc.output_norm.weight": "dflash2",
            "fc.weight": "dflash2",
            "model.fc.weight": "dflash2",
            "dflash2.encoder.weight": "dflash2",
            "draft.head.weight": "dflash2",
            "selector_hidden.weight": "dflash2",
            "blk.0.attn_conv_proj.weight": "dflash2",
            # an explicit drafter name wins over an mtp prefix (a packed drafter's heads sit under mtp.N.*)
            "mtp.0.markov_w1.weight": "dflash2",
        }
        for name, role in table.items():
            self.assertEqual(SPLIT.classify_tensor(name), role, name)

    def test_a_block_past_the_trunk_count_is_mtp(self):
        # NemoChonk-Nano-95B-A7B-Preview-MTP.gguf: blk.40.* of a 40-block trunk (block_count 41, NextN 1)
        self.assertEqual(SPLIT.classify_tensor("blk.39.attn_q.weight", 40), "dense")
        self.assertEqual(SPLIT.classify_tensor("blk.40.attn_q.weight", 40), "mtp")
        self.assertEqual(SPLIT.classify_tensor("blk.40.ffn_down_exps.weight", 40), "mtp")
        self.assertEqual(SPLIT.classify_tensor("blk.40.ffn_gate_inp.weight", 40), "mtp")
        self.assertEqual(SPLIT.classify_tensor("blk.41.attn_q.weight", 40), "mtp")
        self.assertEqual(SPLIT.classify_tensor("blk.40.attn_q.weight"), "dense")  # no block count: name rules only
        self.assertEqual(SPLIT.classify_tensor("blk.40.markov_w1.weight", 40), "dflash2")  # explicit drafter name


class Inspect(unittest.TestCase):
    def test_counts_sizes_and_only_shards(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            s1, s2, s3 = write_shards(src)
            info = SPLIT.inspect_shards([s1, s2, s3])
            self.assertEqual(
                info["counts"], {"dense": 6, "experts": 2, "shared": 1, "mtp": 2, "dflash2": 3}
            )
            self.assertEqual(info["bytes"]["dense"], 128 + 16 + 32 + 32 + 16 + 16)
            self.assertEqual(info["bytes"]["experts"], 68 + 32)
            self.assertEqual(info["bytes"]["shared"], 16)
            self.assertEqual(info["bytes"]["mtp"], 16 + 16)
            self.assertEqual(info["bytes"]["dflash2"], 16 + 16 + 16)
            info1 = SPLIT.inspect_shards([s1])
            self.assertEqual(info1["counts"], {"dense": 2, "experts": 2, "shared": 0, "mtp": 0, "dflash2": 0})
            self.assertEqual(info1["bytes"]["dense"], 128 + 16)
            out = Path(td) / "out"
            rc = SPLIT.main(
                ["--input-dir", str(src), "--only-shards", "00002-of", "--inspect-only", "--out-dir", str(out)]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["counts"], {"dense": 4, "experts": 0, "shared": 1, "mtp": 1, "dflash2": 0}
            )

    def test_inspect_only_writes_no_role_files(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            write_shards(src)
            self.assertEqual(SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--inspect-only"]), 0)
            self.assertEqual(list(out.glob("nemochonk-*.gguf*")), [])
            manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["counts"], {"dense": 6, "experts": 2, "shared": 1, "mtp": 2, "dflash2": 3}
            )
            self.assertNotIn("tensors", manifest)


class Split(unittest.TestCase):
    def test_a_full_split_reproduces_every_tensor(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            write_shards(src)
            self.assertEqual(SPLIT.main(["--input-dir", str(src), "--out-dir", str(out)]), 0)
            want = expected(ALL)
            got = {}
            for role in SPLIT.ROLES:
                tensors = read_tensors(out / ("nemochonk-%s.gguf" % role))
                self.assertEqual(set(tensors), {n for n in want if SPLIT.classify_tensor(n) == role}, role)
                got.update(tensors)
            self.assertEqual(got, want)

    def test_roles_selection(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            write_shards(src)
            rc = SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--roles", "dflash2,mtp"])
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in out.glob("nemochonk-*.gguf")),
                ["nemochonk-dflash2.gguf", "nemochonk-mtp.gguf"],
            )
            got = {}
            for role in ("mtp", "dflash2"):
                got.update(read_tensors(out / ("nemochonk-%s.gguf" % role)))
            want = {n: v for n, v in expected(ALL).items() if SPLIT.classify_tensor(n) in ("mtp", "dflash2")}
            self.assertEqual(got, want)
            with self.assertRaises(SystemExit):
                SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--roles", "bogus"])

    def test_the_mtp_file_is_split_by_its_nextn_block_count(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            s1 = src / "NemoChonk-00001-of-00002.gguf"
            s2 = src / "NemoChonk-MTP-00002-of-00002.gguf"
            write_fixture(s1, MTP_TRUNK, kv={"nemochonk.block_count": 40})
            write_fixture(s2, MTP_SHARD, kv={"nemochonk.block_count": 41, "nemochonk.nextn_predict_layers": 1})
            info = SPLIT.inspect_shards([s1, s2])
            self.assertEqual(info["counts"], {"dense": 2, "experts": 0, "shared": 0, "mtp": 3, "dflash2": 0})
            self.assertEqual(SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--roles", "mtp"]), 0)
            self.assertEqual(sorted(p.name for p in out.glob("nemochonk-*.gguf")), ["nemochonk-mtp.gguf"])
            self.assertEqual(read_tensors(out / "nemochonk-mtp.gguf"), expected(MTP_SHARD))

    def test_a_dflash_shard_is_all_dflash2(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            s = src / "dflash2-00001-of-00001.gguf"
            write_fixture(s, DFLASH_SHARD, kv={"general.architecture": "dflash", "dflash.block_count": 1})
            info = SPLIT.inspect_shards([s])
            self.assertEqual(info["counts"]["dflash2"], len(DFLASH_SHARD))
            self.assertEqual(sum(info["counts"].values()), len(DFLASH_SHARD))
            self.assertEqual(
                SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--roles", "dense,dflash2"]), 0
            )
            self.assertEqual(sorted(p.name for p in out.glob("nemochonk-*.gguf")), ["nemochonk-dflash2.gguf"])
            self.assertEqual(read_tensors(out / "nemochonk-dflash2.gguf"), expected(DFLASH_SHARD))

    def test_delete_consumed_removes_only_fully_written_shards(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            s1, s2, s3 = write_shards(src)
            rc = SPLIT.main(
                ["--input-dir", str(src), "--out-dir", str(out), "--roles", "dense,experts", "--delete-consumed"]
            )
            self.assertEqual(rc, 0)
            self.assertFalse(s1.exists(), "every tensor of the first shard was written")
            self.assertTrue(s2.exists(), "the shared token map and the MTP head were not requested")
            self.assertTrue(s3.exists(), "no DFlash2 or MTP tensor was requested")
            self.assertIn("tokenizer.ggml.token_map", read_tensors(s2))
            got = {}
            for role in ("dense", "experts"):
                got.update(read_tensors(out / ("nemochonk-%s.gguf" % role)))
            want = {n: v for n, v in expected(ALL).items() if SPLIT.classify_tensor(n) in ("dense", "experts")}
            self.assertEqual(got, want)

    def test_delete_consumed_waits_for_every_role_of_a_shard(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            s1, s2, s3 = write_shards(src)
            # shard 3 holds mtp and dflash2: writing mtp only must keep it
            rc = SPLIT.main(["--input-dir", str(src), "--out-dir", str(out), "--roles", "mtp", "--delete-consumed"])
            self.assertEqual(rc, 0)
            self.assertTrue(s3.exists())
            # once both of its roles are written, shard 3 is fully consumed
            rc = SPLIT.main(
                ["--input-dir", str(src), "--out-dir", str(out), "--roles", "mtp,dflash2", "--delete-consumed"]
            )
            self.assertEqual(rc, 0)
            self.assertFalse(s3.exists())
            self.assertTrue(s1.exists(), "no dense or expert tensor was requested")
            self.assertTrue(s2.exists(), "its shared token map was not requested")
            got = {}
            for role in ("mtp", "dflash2"):
                got.update(read_tensors(out / ("nemochonk-%s.gguf" % role)))
            want = {n: v for n, v in expected(ALL).items() if SPLIT.classify_tensor(n) in ("mtp", "dflash2")}
            self.assertEqual(got, want)

    def test_resume_after_a_shard_is_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            src, out, ref = Path(td) / "src", Path(td) / "out", Path(td) / "ref"
            s1, s2, s3 = write_shards(src)
            entries = SPLIT.inspect_shards([s1, s2, s3])["tensors"]["dense"]
            target = out / "nemochonk-dense.gguf"
            # a run that wrote the data but crashed before the rename keeps the .tmp and its manifest
            with mock.patch.object(SPLIT.Path, "replace", side_effect=OSError("simulated crash")):
                with self.assertRaises(OSError):
                    SPLIT.write_split_gguf(target, KV, entries, "dense")
            tmp = target.with_suffix(".gguf.tmp")
            self.assertTrue(tmp.exists())
            self.assertTrue(tmp.with_name(tmp.name + ".manifest.json").exists())
            # the same plan with every shard still here, as the reference
            SPLIT.write_split_gguf(ref / "nemochonk-dense.gguf", KV, entries, "dense")
            s1.unlink()
            # the first shard is gone; the tmp already holds its region, so the run resumes and finishes
            SPLIT.write_split_gguf(target, KV, SPLIT.inspect_shards([s2, s3])["tensors"]["dense"], "dense")
            self.assertFalse(tmp.exists())
            self.assertFalse(tmp.with_name(tmp.name + ".manifest.json").exists())
            self.assertEqual(target.read_bytes(), (ref / "nemochonk-dense.gguf").read_bytes())

    def test_metadata_kv_prefers_nemochonk_over_dflash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dflash = root / "DSpark.gguf"
            trunk = root / "nemochonk-00001.gguf"
            write_fixture(
                dflash,
                [("fc.weight", F32, [4], 16)],
                {"general.architecture": "dflash", "nemochonk.block_count": 40},
            )
            write_fixture(
                trunk,
                [("token_embd.weight", F32, [8, 4], 128)],
                {"general.architecture": "nemochonk", "nemochonk.block_count": 40},
            )
            kv = SPLIT.metadata_kv([dflash, trunk])
            self.assertEqual(kv.get("general.architecture"), "nemochonk")
            self.assertIs(nemochonk_splitter.main, SPLIT.main)

    def test_resume_refuses_when_a_gone_shards_tensor_is_not_in_the_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            s1, s2, s3 = write_shards(src)
            entries = SPLIT.inspect_shards([s1, s2, s3])["tensors"]["dense"]
            target = out / "nemochonk-dense.gguf"
            with mock.patch.object(SPLIT.Path, "replace", side_effect=OSError("simulated crash")):
                with self.assertRaises(OSError):
                    SPLIT.write_split_gguf(target, KV, entries, "dense")
            tmp = target.with_suffix(".gguf.tmp")
            manifest = json.loads(tmp.with_name(tmp.name + ".manifest.json").read_text(encoding="utf-8"))
            with tmp.open("r+b") as f:                    # a partial tensor at the end of the tmp
                f.truncate(manifest["header_bytes"] + 1)
            s1.unlink()
            with self.assertRaises(SystemExit):
                SPLIT.write_split_gguf(target, KV, SPLIT.inspect_shards([s2, s3])["tensors"]["dense"], "dense")


if __name__ == "__main__":
    unittest.main()
