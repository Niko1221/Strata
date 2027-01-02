"""strata_control/model_scan.py: what a folder or file of the person's own model files holds, by content, and what is missing.

Synthetic files only (tiny GGUF headers and .strata stubs); the pinned tables are the real ones with their sizes and hashes replaced by the synthetic
files' own, so the structure (builds, slots, companions) is the product's and the sizes are small. No model, no download, no GPU.
"""

from __future__ import annotations

import hashlib
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from strata_control import model_scan, qwen4_family as q4    # noqa: E402


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf_bytes(arch="qwen4exp", tensors=(("blk.0.attn_q.weight", 0),), split=None, file_type=None, extra=b"", name=None) -> bytes:
    """A GGUF v3 file that has a real header and tensor directory and a little payload (the scan never reads weights)."""
    kv = [(_s("general.architecture") + struct.pack("<I", 8) + _s(arch))]
    if name:
        kv.append(_s("general.name") + struct.pack("<I", 8) + _s(name))
    if file_type is not None:
        kv.append(_s("general.file_type") + struct.pack("<I", 4) + struct.pack("<I", file_type))
    if split:
        kv.append(_s("split.no") + struct.pack("<I", 2) + struct.pack("<H", split[0]))
        kv.append(_s("split.count") + struct.pack("<I", 2) + struct.pack("<H", split[1]))
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
    out += b"".join(kv)
    for i, (tname, _t) in enumerate(tensors):
        out += _s(tname) + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<I", 0) + struct.pack("<Q", i * 128)
    return out + b"\0" * 64 + extra


def strata_bytes(extra=b"x") -> bytes:
    return b"STRATA\x00\x01" + b"\0" * 24 + extra


def scaled_registry(contents: dict) -> model_scan.Registry:
    """The real pinned tables with the size and hash of every file we have replaced by the synthetic file's; the other files get a size that no
    synthetic file has."""
    reg = model_scan.Registry.__new__(model_scan.Registry)
    reg.sets = model_scan.build_sets()
    fake = 10_000_000
    names = {}
    for s in reg.sets:
        for slot in s["slots"]:
            for p in slot["pins"]:
                if p["name"] in contents:
                    data = contents[p["name"]]
                    p["size"], p["sha"] = len(data), hashlib.sha256(data).hexdigest()
                elif p["name"] not in names:
                    fake += 1000
                    names[p["name"]] = fake
                if p["name"] not in contents:
                    p["size"] = names[p["name"]]
    reg.pins = [p for s in reg.sets for sl in s["slots"] for p in sl["pins"]]
    reg.generic = []
    reg.by_size, reg.by_name = {}, {}
    for p in reg.pins:
        reg.by_size.setdefault(p["size"], []).append(p)
        reg.by_name.setdefault(p["name"].lower(), []).append(p)
    return reg


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "my models"
        self.folder.mkdir()
        state = self.root / "state"
        patch = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, name, data):
        (self.folder / name).write_bytes(data)
        return self.folder / name

    def snapshot(self):
        return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in self.folder.iterdir())


class BalancedFolder(Base):
    """APP-QA's folder: Balanced.strata + PLE-Q8_0.gguf + MTP.strata. The PLE table was judged to be "the model"; it is a companion."""

    def files(self):
        ple = gguf_bytes(tensors=(("per_layer_token_embd.weight", 0),), name="ple")
        return {q4.MODEL_FILES["Balanced"]: strata_bytes(b"balanced"), q4.PLE_FILES["Q8"]: ple, q4.MTP_FILE: strata_bytes(b"mtp sidecar")}

    def test_companions_are_not_models(self):
        contents = self.files()
        for name, data in contents.items():
            self.put(name, data)
        before = self.snapshot()
        r = model_scan.scan(self.folder, registry=scaled_registry(contents))
        self.assertTrue(r["ok"])
        self.assertEqual([b["model"] for b in r["builds"]], ["Balanced"])
        b = r["builds"][0]
        self.assertTrue(b["can_start"])
        self.assertEqual(b["state"], "partial" if b["missing"] else "complete")
        roles = {f["name"]: f["role"] for f in r["files"]}
        self.assertEqual(roles[q4.PLE_FILES["Q8"]], "ple")
        self.assertEqual(roles[q4.MTP_FILE], "mtp")
        self.assertEqual(roles[q4.MODEL_FILES["Balanced"]], "model")
        self.assertEqual({f["verified"] for f in r["files"]}, {"size"})
        # pictures are wanted by default and not here: listed as missing, and they never stop the start
        self.assertEqual([m["role"] for m in b["missing"]], ["vision"])
        self.assertTrue(b["can_start"])
        self.assertTrue(r["writes_nothing"])
        self.assertEqual(self.snapshot(), before)

    def test_ple_by_content_without_a_pin(self):
        """A PLE table of another size (no pin): still a companion by its header, never a model."""
        self.put("some-ple-table.gguf", gguf_bytes(tensors=(("per_layer_token_embd.weight", 0),)))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual(r["builds"], [])
        self.assertEqual(r["files"][0]["role"], "ple")
        self.assertTrue(any("companion" in p for p in r["problems"]))

    def test_picking_the_ple_file_is_never_the_model(self):
        """The picked file is a companion: the answer is the model beside it (Balanced), and the picked file stays a PLE table."""
        contents = self.files()
        for name, data in contents.items():
            self.put(name, data)
        r = model_scan.scan(self.folder / q4.PLE_FILES["Q8"], registry=scaled_registry(contents))
        self.assertEqual([b["model"] for b in r["builds"]], ["Balanced"])
        self.assertEqual({f["name"]: f["role"] for f in r["files"]}[q4.PLE_FILES["Q8"]], "ple")

    def test_a_folder_of_companions_only_has_no_build(self):
        contents = self.files()
        for name in (q4.PLE_FILES["Q8"], q4.MTP_FILE):
            self.put(name, contents[name])
        r = model_scan.scan(self.folder, registry=scaled_registry(contents))
        self.assertEqual(r["builds"], [])
        self.assertTrue(any("companion" in p for p in r["problems"]))

    def test_picking_the_model_file_takes_its_companions(self):
        contents = self.files()
        for name, data in contents.items():
            self.put(name, data)
        r = model_scan.scan(self.folder / q4.MODEL_FILES["Balanced"], registry=scaled_registry(contents))
        self.assertEqual([b["model"] for b in r["builds"]], ["Balanced"])
        self.assertEqual({f["role"] for f in r["builds"][0]["files"]}, {"model", "ple", "mtp"})


class RenamedAndMissing(Base):
    def shards(self):
        files = q4.gguf_files("UD-Q4_K_XL")
        return {files["shard1"][0]: gguf_bytes(split=(1, 2), tensors=(("token_embd.weight", 0),), extra=b"shard one"),
                files["shard2"][0]: gguf_bytes(split=(2, 2), arch="qwen4exp", tensors=(("per_layer_token_embd.weight", 0),), extra=b"shard two")}

    def test_renamed_shards_are_recognised(self):
        contents = self.shards()
        reg = scaled_registry(contents)
        for i, (name, data) in enumerate(contents.items()):
            self.put(f"my-q4-{i}-final.gguf", data)
        r = model_scan.scan(self.folder, registry=reg)
        self.assertEqual([b["model"] for b in r["builds"]], ["UD-Q4_K_XL"])
        b = r["builds"][0]
        self.assertTrue(b["can_start"])
        self.assertEqual({f["role"] for f in b["files"]}, {"shard1", "shard2"})
        self.assertEqual(r["use"]["gguf_dir"], str(self.folder))
        self.assertEqual({f["pinned_name"] for f in r["files"]}, set(contents))
        self.assertTrue(all(f["matched_by"] == "size+header" for f in r["files"]))

    def test_missing_files_say_where_they_would_go_and_nothing_is_written(self):
        contents = self.shards()
        name1 = q4.gguf_files("UD-Q4_K_XL")["shard1"][0]
        self.put("renamed-first-part.gguf", contents[name1])
        before = self.snapshot()
        reg = scaled_registry(contents)
        r = model_scan.scan(self.folder, registry=reg)
        b = r["builds"][0]
        self.assertFalse(b["can_start"])
        self.assertEqual(b["state"], "partial")
        need = {m["role"]: m for m in b["missing"]}
        self.assertIn("shard2", need)
        self.assertEqual(Path(need["shard2"]["to"]), self.folder / q4.gguf_files("UD-Q4_K_XL")["shard2"][0])
        self.assertEqual(r["write_to"], str(self.folder))
        self.assertGreater(b["download_gb"], 0)
        elsewhere = self.root / "downloads"
        r2 = model_scan.scan(self.folder, registry=reg, dest=str(elsewhere))
        self.assertEqual(Path(r2["builds"][0]["missing"][0]["to"]).parent, elsewhere)
        self.assertFalse(elsewhere.exists())
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(len(list(self.folder.iterdir())), 1)


class RepositorySplitSets(Base):
    swift_repo = "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
    swift_prefix = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"
    unsloth_repo = "unsloth/Qwen3.8-Flash-Next-GGUF"
    unsloth_prefix = "Qwen3.8-Flash-Next-UD-IQ4_XS"

    def pins(self, prefix, count, modified=(), absent=()):
        pins = {}
        for i in range(count):
            name = f"{prefix}-{i + 1:05d}-of-{count:05d}.gguf"
            contents = gguf_bytes(split=(i, count), extra=b"a" * (i + 1))
            pins[name] = len(contents), hashlib.sha256(contents).hexdigest()
            if i not in absent:
                self.put(name, contents[:-1] + b"b" if i in modified else contents)
        return pins

    def test_published_swift_set_uses_catalog_install_choice(self):
        setup = model_scan._load_setup()
        pins = self.pins(self.swift_prefix, 2)
        with mock.patch.object(setup, "REPO_PINS", {self.swift_repo: pins}):
            for mode in ("size", "sha"):
                with self.subTest(mode=mode):
                    result = model_scan.scan(self.folder, verify=mode, setup=setup)
                    self.assertTrue(result["builds"][0]["can_start"])
                    self.assertEqual((result["use"]["family"], result["use"]["model"]), ("swift", "IQ3_S"))

    def test_mismatch_in_later_shards_is_a_custom_set(self):
        setup = model_scan._load_setup()
        pins = self.pins(self.unsloth_prefix, 3, modified=(1, 2))
        before = self.snapshot()
        with mock.patch.object(setup, "REPO_PINS", {self.unsloth_repo: pins}):
            for mode in ("sha", "size"):
                with self.subTest(mode=mode):
                    result = model_scan.scan(self.folder, verify=mode, setup=setup)
                    self.assertCountEqual([row["verified"] for row in result["files"]], ["yes", "mismatch", "mismatch"])
                    self.assertTrue(result["builds"][0]["custom"])
                    self.assertFalse(result["builds"][0]["can_start"])
                    self.assertIsNone(result["use"])
        self.assertEqual(self.snapshot(), before)

    def test_partial_set_with_verified_mismatch_does_not_offer_catalog_download(self):
        setup = model_scan._load_setup()
        pins = self.pins(self.unsloth_prefix, 3, modified=(1,), absent=(2,))
        with mock.patch.object(setup, "REPO_PINS", {self.unsloth_repo: pins}):
            result = model_scan.scan(self.folder, verify="sha", setup=setup)
        build = result["builds"][0]
        self.assertEqual(build["state"], "partial")
        self.assertEqual(build["download_gb"], 0)
        self.assertFalse(build["missing"][0]["source"])
        self.assertIsNone(result["use"])

    def test_known_names_from_an_unrelated_pin_repository_are_custom(self):
        setup = model_scan._load_setup()
        pins = self.pins(self.swift_prefix, 2)
        with mock.patch.object(setup, "REPO_PINS", {"other/repository": pins}):
            result = model_scan.scan(self.folder, verify="sha", setup=setup)
        self.assertTrue(result["builds"][0]["custom"])
        self.assertIsNone(result["use"])


class OwnSplitSets(Base):
    """#8670, #8272, #8364, #8672: a two-shard set of the person's own whose shard 2 is only the per-layer table is complete, not "shard 2 missing"."""

    first = "custom-00001-of-00002.gguf"
    second = "custom-00002-of-00002.gguf"

    def test_a_ple_only_shard_2_is_part_of_the_set(self):
        self.put(self.first, gguf_bytes(arch="llama", split=(0, 2), tensors=(("token_embd.weight", 0),)))
        self.put(self.second, gguf_bytes(arch="llama", split=(1, 2), tensors=(("per_layer_token_embd.weight", 0),)))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual({f["name"]: f["role"] for f in r["files"]}[self.second], "ple")
        b = r["builds"][0]
        self.assertEqual(b["missing"], [])
        self.assertEqual(b["state"], "complete")
        self.assertTrue(b["custom"])                      # the app offers "Use as my own build"; Start would post an install with no family
        self.assertFalse(b["can_start"])
        self.assertIsNone(r["use"])
        self.assertEqual([f["name"] for f in b["files"]], [self.first, self.second])
        self.assertNotIn(str(self.folder / self.second), r["other"])
        self.assertFalse(any("companion" in p for p in r["problems"]))

    def test_a_ple_file_with_other_split_numbers_does_not_fill_the_slot(self):
        self.put(self.first, gguf_bytes(arch="llama", split=(0, 2), tensors=(("token_embd.weight", 0),)))
        self.put(self.second, gguf_bytes(arch="llama", split=(0, 3), tensors=(("per_layer_token_embd.weight", 0),)))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        b = r["builds"][0]
        self.assertFalse(b["can_start"])
        self.assertEqual([m["name"] for m in b["missing"]], [self.second])

    def test_a_numbered_ple_file_alone_is_still_a_companion(self):
        self.put(self.second, gguf_bytes(arch="llama", split=(1, 2), tensors=(("per_layer_token_embd.weight", 0),)))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual(r["builds"], [])
        self.assertIn(str(self.folder / self.second), r["other"])

    def test_a_set_with_no_known_family_never_offers_start(self):
        """#8363: Start posted an install with family '' ("Family must be one of ... (got '')"); such a set is the person's own build."""
        for i in (1, 2, 3):
            self.put(f"mine-{i:05d}-of-00003.gguf", gguf_bytes(arch="llama", split=(i - 1, 3), tensors=(("token_embd.weight", 0),)))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        b = r["builds"][0]
        self.assertEqual(b["missing"], [])
        self.assertFalse(b["can_start"])
        self.assertTrue(b["custom"])
        self.assertIsNone(r["use"])

    def test_a_published_build_takes_the_other_per_layer_table(self):
        """#8650: Unsloth's Q8_0 table under the UD-Q4_K_XL name (size of the Q6_K_XL table): the Q4_K_XL set is complete, setup is told that file."""
        files = q4.gguf_files("UD-Q4_K_XL")
        q8 = q4.GGUF_PLE_SHARDS["Q8_0"][0]
        contents = {files["shard1"][0]: gguf_bytes(split=(0, 2), tensors=(("token_embd.weight", 0),), extra=b"trunk"),
                    q8: gguf_bytes(arch="qwen4exp", split=(1, 2), tensors=(("per_layer_token_embd.weight", 0),), extra=b"the Q8_0 table")}
        self.put(files["shard1"][0], contents[files["shard1"][0]])
        self.put(files["shard2"][0], contents[q8])        # the Q8_0 table under the name of the IQ4_NL one
        r = model_scan.scan(self.folder, registry=scaled_registry(contents))
        b = next(x for x in r["builds"] if x["model"] == "UD-Q4_K_XL")
        self.assertNotIn("shard2", [m["role"] for m in b["missing"]])
        self.assertTrue(b["can_start"])
        self.assertEqual(r["use"]["files"]["shard2"], str(self.folder / files["shard2"][0]))


class RoleNames(Base):
    def test_the_second_file_of_a_ud_gguf_and_a_ple_gguf_are_per_layer_embeddings_never_an_n_gram_table(self):
        for role in ("shard2", "ple"):
            self.assertIn("PLE", model_scan.ROLE_WORDS[role])
        self.assertFalse([w for w in model_scan.ROLE_WORDS.values() if "gram" in w.lower()])
        contents = {q4.gguf_files("UD-Q4_K_XL")["shard2"][0]: gguf_bytes(tensors=(("per_layer_token_embd.weight", 0),), split=(2, 2)),
                    q4.PLE_FILES["Q8"]: gguf_bytes(tensors=(("per_layer_token_embd.weight", 0),))}
        for name, data in contents.items():
            self.put(name, data)
        r = model_scan.scan(self.folder, registry=scaled_registry(contents))
        roles = {f["name"]: f["role"] for f in r["files"]}
        self.assertEqual(roles[q4.PLE_FILES["Q8"]], "ple")
        self.assertIn(roles[q4.gguf_files("UD-Q4_K_XL")["shard2"][0]], ("shard2", "ple"))
        self.assertFalse(any("gram" in (f.get("note") or "").lower() for f in r["files"]))
        self.assertFalse(any("gram" in p.lower() for p in r["problems"]))


class Verification(Base):
    def setUp(self):
        super().setUp()
        self.data = gguf_bytes(split=(1, 2), tensors=(("token_embd.weight", 0),), extra=b"the real shard")
        self.name = q4.gguf_files("UD-Q4_K_XL")["shard1"][0]

    def test_sha_verified_and_remembered(self):
        reg = scaled_registry({self.name: self.data})
        path = self.put("renamed.gguf", self.data)
        events = []
        r = model_scan.scan(self.folder, verify="sha", registry=reg, on_progress=events.append)
        self.assertEqual(r["files"][0]["verified"], "yes")
        self.assertTrue(events and events[-1]["event"] == "verify" and events[-1]["done_bytes"] == events[-1]["total_bytes"] == len(self.data))
        again = model_scan.scan(self.folder, verify="size", registry=reg)
        self.assertEqual(again["files"][0]["verified"], "yes")          # the hash of an earlier scan counts while path, size and time are the same
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
        self.assertEqual(model_scan.scan(self.folder, verify="size", registry=reg)["files"][0]["verified"], "size")

    def test_a_different_file_of_the_same_size_is_a_mismatch_and_is_left_alone(self):
        reg = scaled_registry({self.name: self.data})
        other = bytearray(self.data)
        other[-3] ^= 0xFF                                                # the same size, a different byte
        self.put("mine.gguf", bytes(other))
        before = self.snapshot()
        r = model_scan.scan(self.folder, verify="sha", registry=reg)
        f = r["files"][0]
        self.assertEqual(f["verified"], "mismatch")
        self.assertIn("not changed", f["note"])
        self.assertTrue(any("not the published file" in p for p in r["problems"]))
        self.assertEqual(self.snapshot(), before)                        # no byte, name or time of the file moved

    def test_earlier_unsloth_shard1_hash_verifies_yes_alongside_current_pin(self):
        earlier = bytearray(self.data)
        earlier[-5] ^= 0x33                                              # same size, simulates 2026-12-04 85a51187 blk.40
        earlier_bytes = bytes(earlier)
        earlier_sha = hashlib.sha256(earlier_bytes).hexdigest()
        reg = scaled_registry({self.name: self.data})
        for p in reg.pins:
            if p["name"] == self.name:
                p["alt_shas"] = (earlier_sha,)
        self.put(self.name, earlier_bytes)
        r = model_scan.scan(self.folder, verify="sha", registry=reg)
        self.assertEqual(r["files"][0]["verified"], "yes")
        self.assertEqual(r["problems"], [])
        # Real registry wires all 6 Unsloth shard 1 earlier hashes and emits alt_sha256 on missing entries
        real_sets = {s["model"]: s for s in model_scan.build_sets() if s["family"] == q4.FAMILY}
        for quant in ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"):
            pin = real_sets[quant]["slots"][0]["pins"][0]
            self.assertEqual(pin["alt_shas"], q4.gguf_earlier_shas(quant, "shard1"), quant)
        for quant in q4.GSQ_BUILDS:
            if quant in real_sets:
                pin = real_sets[quant]["slots"][0]["pins"][0]
                self.assertEqual(pin["alt_shas"], (), quant)

    def test_the_pinned_name_with_another_size_is_a_mismatch(self):
        reg = scaled_registry({self.name: self.data})
        self.put(self.name, self.data + b"more bytes")
        r = model_scan.scan(self.folder, registry=reg)
        self.assertEqual(r["files"][0]["verified"], "mismatch")
        self.assertEqual(r["files"][0]["matched_by"], "name_only")
        self.assertEqual(r["builds"][0]["model"], "UD-Q4_K_XL")         # the build is still recognised, by its name

    def test_unknown_file_is_not_pinned(self):
        self.put("something.gguf", gguf_bytes(arch="llama", tensors=(("token_embd.weight", 0),), extra=b"?"))
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual(r["files"][0]["verified"], "not_pinned")
        self.assertEqual(r["files"][0]["role"], "model")


class Odd(Base):
    def test_missing_path(self):
        r = model_scan.scan(self.root / "nope", registry=scaled_registry({}))
        self.assertFalse(r["ok"])

    def test_empty_folder(self):
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertFalse(r["ok"])
        self.assertTrue(r["writes_nothing"])

    def test_broken_gguf_is_reported_not_raised(self):
        self.put("broken.gguf", b"GGUFnot really")
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual(r["files"][0]["role"], "other")
        self.assertTrue(any("cannot be read" in p for p in r["problems"]))

    def test_qwen4_f16_reader_is_matched_by_size(self):
        reg = model_scan.Registry()
        sha = "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"
        pin, _ = reg.match("mmproj-F16.gguf", 899_283_200, "mmproj")
        self.assertEqual((pin["family"], pin["role"], pin["sha"]), (q4.FAMILY, "mmproj", sha))
        self.assertEqual(reg.match("mmproj-F16.gguf", 899_283_584, "mmproj")[0]["family"], "qwen36")
        self.assertNotEqual(reg.match("mmproj-F16.gguf", 123, "mmproj")[0]["family"], q4.FAMILY)
        ud_set = next(s for s in reg.sets if s["family"] == q4.FAMILY and s["model"] == "UD-IQ4_XS")
        pins = next(slot["pins"] for slot in ud_set["slots"] if slot["role"] == "mmproj")
        self.assertEqual(pins[0]["name"], "mmproj-BF16.gguf")
        self.assertIn("mmproj-F16.gguf", [p["name"] for p in pins])

    def test_the_real_tables_know_the_files(self):
        from strata_control import glimmer_family as gl
        reg = model_scan.Registry()
        names = {p["name"] for p in reg.pins}
        self.assertIn(q4.PLE_FILES["Q8"], names)
        self.assertIn(q4.gguf_files("UD-IQ4_XS")["shard1"][0], names)
        self.assertTrue(any(s["family"] == q4.FAMILY and s["model"] == "Balanced" for s in reg.sets))
        # a file of exactly the published size of the Q8_0 PLE table is that table, whatever its name
        self.assertEqual(reg.match("x.gguf", q4.FILES[q4.PLE_FILES["Q8"]][0], "ple")[0]["name"], q4.PLE_FILES["Q8"])
        # #11060: Meta Muse-Glimmer 1.5 30B (GSQ-RCO, Unsloth primary & extended, Meta official, and alternate companions)
        for build in ("GSQ-RCO-IQ3_S", "UD-Q4_K_XL", "UD-IQ3_M", "INT4-Q4_K"):
            self.assertTrue(any(s["family"] == gl.FAMILY and s["model"] == build for s in reg.sets), build)
        for comp in (gl.DFLASH_FILE, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                     gl.MMPROJ_FILE, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"):
            self.assertIn(comp, names, comp)


class GlimmerFolder(Base):
    """#11060: Meta Muse-Glimmer 1.5 30B local folder adoption (Unsloth, Meta, GSQ-RCO, and DFlash-2 drafter companions)."""

    def test_dflash_drafter_is_a_companion_never_a_model(self):
        dflash = gguf_bytes(arch="dflash", tensors=tuple((f"blk.{i}.attn_norm.weight", 0) for i in range(81)), name="Muse-Glimmer-1.5-30B-assistant")
        self.put("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", dflash)
        r = model_scan.scan(self.folder, registry=scaled_registry({}))
        self.assertEqual(r["builds"], [])
        self.assertEqual(r["files"][0]["role"], "mtp")
        self.assertTrue(any("companion" in p for p in r["problems"]))

    def test_unsloth_ud_q4_k_xl_with_unsloth_dflash_is_recognised_and_startable(self):
        from strata_control import glimmer_family as gl
        model_data = gguf_bytes(arch="muse-glimmer", name="Muse-Glimmer-1.5-30B", extra=b"q4xl")
        dflash_data = gguf_bytes(arch="dflash", tensors=tuple((f"blk.{i}.attn_norm.weight", 0) for i in range(81)), name="Muse-Glimmer-1.5-30B-assistant", extra=b"df")
        contents = {gl.MODEL_FILES["UD-Q4_K_XL"]: model_data, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf": dflash_data}
        for name, data in contents.items():
            self.put(name, data)
        before = self.snapshot()
        r = model_scan.scan(self.folder, verify="sha", registry=scaled_registry(contents))
        self.assertTrue(r["ok"])
        self.assertEqual([(b["family"], b["model"]) for b in r["builds"]], [(gl.FAMILY, "UD-Q4_K_XL")])
        b = r["builds"][0]
        self.assertTrue(b["can_start"])
        self.assertEqual({f["role"]: f["verified"] for f in b["files"]}, {"model": "yes", "mtp": "yes"})
        self.assertEqual([m["role"] for m in b["missing"]], ["vision"])
        self.assertEqual(b["missing"][0]["name"], gl.MMPROJ_FILE)
        self.assertEqual(r["use"]["family"], gl.FAMILY)
        self.assertEqual(r["use"]["model"], "UD-Q4_K_XL")
        self.assertEqual(self.snapshot(), before)

    def test_meta_and_unsloth_extended_companions_verify_cleanly(self):
        from strata_control import glimmer_family as gl
        iq3 = gguf_bytes(arch="muse-glimmer", name="Muse-Glimmer-1.5-30B", extra=b"iq3m")
        meta_df = gguf_bytes(arch="dflash", tensors=tuple((f"blk.{i}.attn_norm.weight", 0) for i in range(81)), name="Muse-Glimmer-1.5-30B-assistant", extra=b"meta_df")
        unsloth_mm = gguf_bytes(arch="clip", name="mmproj", extra=b"unsloth_q4km_mm")
        contents = {gl.MODEL_FILES["UD-IQ3_M"]: iq3, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": meta_df, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf": unsloth_mm}
        for name, data in contents.items():
            self.put(name, data)
        r = model_scan.scan(self.folder, verify="sha", registry=scaled_registry(contents))
        self.assertEqual([(b["family"], b["model"]) for b in r["builds"]], [(gl.FAMILY, "UD-IQ3_M")])
        b = r["builds"][0]
        self.assertTrue(b["can_start"])
        self.assertEqual(b["missing"], [])
        self.assertEqual({f["role"]: f["verified"] for f in b["files"]}, {"model": "yes", "mtp": "yes", "vision": "yes"})

    def test_unsloth_mmproj_alt_sha_verifies_yes(self):
        from strata_control import glimmer_family as gl
        reg = model_scan.Registry()
        gl_set = next(s for s in reg.sets if s["family"] == gl.FAMILY and s["model"] == "UD-Q4_K_XL")
        vis_pins = next(slot["pins"] for slot in gl_set["slots"] if slot["role"] == "vision")
        self.assertEqual(vis_pins[0]["name"], gl.MMPROJ_FILE)
        self.assertIn(gl.COMPANION_ALT_SHAS[gl.MMPROJ_FILE][0], vis_pins[0]["alt_shas"])


class OldCheckerSeesTheSameFolder(Base):
    """`strata models import --plan` (the check the app used before the scan) judged the PLE table to be "the model" in APP-QA's folder."""

    def test_the_ple_gguf_is_not_a_model_candidate(self):
        from strata_control import models
        from tests.terminal.strata_fixtures import synthetic_strata
        manifest = {"format": "strata-v1.1", "arch": "qwen4exp_q4_lite", "config": {"model_type": "qwen4_moe"}}
        self.put(q4.MODEL_FILES["Balanced"], synthetic_strata(manifest))
        self.put(q4.PLE_FILES["Q8"], gguf_bytes(tensors=(("per_layer_token_embd.weight", 0),)))
        self.put(q4.MTP_FILE, synthetic_strata(manifest))
        shards, _readers, _cut = models._list_gguf(self.folder)
        self.assertEqual(shards, [])                                         # the PLE table is not listed as a model file
        plan = models.plan_import(str(self.folder))
        self.assertEqual(plan["file_kind"], "strata")
        self.assertNotIn("unsupported_or_missing_architecture", plan["issues"])
        with self.assertRaises(Exception) as caught:
            models.plan_import(str(self.folder / q4.PLE_FILES["Q8"]))
        self.assertIn("per-layer embeddings", str(caught.exception))


class Cli(Base):
    def test_strata_scan_json_and_words(self):
        import io
        from contextlib import redirect_stdout
        from strata_cli import cli, scan_cmd
        self.put("renamed.gguf", gguf_bytes(arch="llama", tensors=(("token_embd.weight", 0),), extra=b"?"))
        before = self.snapshot()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["scan", str(self.folder), "--output", "json"])
        import json
        data = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(data["schema_version"], 1)
        self.assertTrue(data["writes_nothing"])
        self.assertEqual(data["files"][0]["verified"], "not_pinned")
        text = scan_cmd.words(data)
        self.assertIn("Your files are not changed.", text)
        self.assertEqual(self.snapshot(), before)

    def test_strata_scan_missing_folder_exits_5(self):
        import io
        from contextlib import redirect_stdout
        from strata_cli import cli
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["scan", str(self.root / "nope"), "--output", "json"]), 5)


if __name__ == "__main__":
    unittest.main()
