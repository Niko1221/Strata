"""strata_control/drafter_source.py: which weights a prepared draft-layer runtime was made from, and the swap that puts a new one in place only when whole."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from strata_control import drafter_source as DS
from strata_control import prepared_files, qwen4_family as F

UD, GSQ = "UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS"


def make_rt(folder: Path, name: str, tool: str, source=None, files=("dense.bin", "experts.bin")) -> Path:
    rt = folder / name
    rt.mkdir(parents=True)
    for f in files:
        (rt / f).write_bytes(b"x")
    if tool:
        prepared_files.stamp(rt, tool)
    if source:
        DS.stamp(rt, source)
    return rt


class Expected(unittest.TestCase):
    def test_the_unsloth_builds_follow_the_pinned_qwen_revision(self):
        for b in F.GGUF_BUILDS[:6]:
            self.assertEqual(DS.expected(b), "qwen4-bf16:" + F.HF_REVISION)
        self.assertEqual(F.HF_REVISION, "e45bb9529f2e6c3f4c2c91984926a3e1619f296d")     # Qwen's "Update MTP weights (1207)"

    def test_the_gsq_builds_follow_their_own_pinned_file(self):
        for b in F.GSQ_BUILDS:
            self.assertEqual(DS.expected(b), "blk40-of:" + F.GGUF_QUANTS[b]["shard1"][2])
        self.assertEqual(len({DS.expected(b) for b in F.GSQ_BUILDS}), len(F.GSQ_BUILDS))          # every GSQ-RCO file, the abliterated ones included, is its own drafter source

    def test_the_strata_tiers_are_not_tracked(self):
        for b in ("Compact", "Balanced", "Ultra", None, "nonsense"):
            self.assertIsNone(DS.expected(b))


class State(unittest.TestCase):
    def test_every_state(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(DS.state(d / "mtp-rt", UD), "missing")
            rt = make_rt(d, "mtp-rt", "mtp_rt")                                         # made before the source was recorded: the earlier weights
            self.assertEqual(DS.state(rt, UD), "old")
            DS.stamp(rt, "qwen4-bf16:849378c8db0d4537b7c6731738147378729d8920")
            self.assertEqual(DS.state(rt, UD), "old")
            DS.stamp(rt, DS.expected(UD))
            self.assertEqual(DS.state(rt, UD), "current")
            self.assertEqual(DS.state(rt, "Ultra"), "own")                              # a build this module does not track
            byhand = make_rt(d, "mine", None)                                           # no setup stamp: the person's own folder is never replaced
            self.assertEqual(DS.state(byhand, UD), "own")
            self.assertEqual(DS.state(make_rt(d, "nodense", "mtp_rt", files=("experts.bin",)), UD), "missing")

    def test_a_gsq_runtime_is_current_only_for_its_own_file(self):
        with tempfile.TemporaryDirectory() as d:
            rt = make_rt(Path(d), "mtp-rt-blk40", "qwen4_mtp_rt", "blk40-of:" + F.GGUF_QUANTS["GSQ-RCO-IQ2_S"]["shard1"][2])
            self.assertEqual(DS.state(rt, "GSQ-RCO-IQ2_S"), "current")
            self.assertEqual(DS.state(rt, GSQ), "old")


class RefreshNeeded(unittest.TestCase):
    def cfg(self, folder, rt_name="mtp-rt", **extra):
        return {"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", str(folder / "trunk40.gguf")], F.MTP_CONFIG_KEY: str(folder / rt_name), **extra}

    def test_an_old_runtime_is_refreshed_once(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rt = make_rt(d, "mtp-rt", "mtp_rt")
            self.assertTrue(DS.refresh_needed(self.cfg(d)))
            DS.stamp(rt, DS.expected(UD))
            self.assertFalse(DS.refresh_needed(self.cfg(d)))

    def test_the_cases_that_are_not_ours(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            make_rt(d, "mtp-rt", "mtp_rt")
            self.assertTrue(DS.refresh_needed(self.cfg(d)))
            self.assertFalse(DS.refresh_needed(self.cfg(d, mtp=False)), "the draft layer is off")
            self.assertFalse(DS.refresh_needed(self.cfg(d, **{F.MTP_MODE_KEY: "off"})), "the sidecar's mode word is off")
            self.assertFalse(DS.refresh_needed(self.cfg(d, own_gguf_dir=str(d))), "the person's own files")
            self.assertFalse(DS.refresh_needed(self.cfg(d, backend="metal")), "a Mac has its own layout")
            self.assertFalse(DS.refresh_needed({k: v for k, v in self.cfg(d).items() if k != F.MTP_CONFIG_KEY}), "no draft layer installed: nothing to refresh")
            self.assertFalse(DS.refresh_needed(self.cfg(d, rt_name="somewhere-else")), "not the folder setup makes")
            self.assertFalse(DS.refresh_needed({"model_name": "qwen4-35b-a3b-ultra", "args": ["--model", str(d / "Qwen4-35B-A3B-Ultra.strata")], F.MTP_CONFIG_KEY: str(d / "mtp-rt")}), ".strata tiers keep their co-trained sidecar")
            self.assertFalse(DS.refresh_needed(None))
            self.assertFalse(DS.refresh_needed({}))

    def test_a_gsq_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            make_rt(d, "mtp-rt-blk40", "qwen4_mtp_rt")
            cfg = {"model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs", "args": ["--native", str(d / "trunk.gguf")], F.MTP_CONFIG_KEY: str(d / "mtp-rt-blk40")}
            self.assertEqual(F.build_of_config(cfg), GSQ)
            self.assertTrue(DS.refresh_needed(cfg))

    def test_a_failed_rebuild_is_left_alone_for_a_while(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rt = make_rt(d, "mtp-rt", "mtp_rt")
            now = time.time()
            DS.mark_failed(rt, "no connection", now=now)
            self.assertFalse(DS.refresh_needed(self.cfg(d), now=now + 60))
            self.assertTrue(DS.retry_blocked(rt, now=now + DS.RETRY_AFTER_S - 1))
            self.assertTrue(DS.refresh_needed(self.cfg(d), now=now + DS.RETRY_AFTER_S + 1))
            DS.clear_failed(rt)
            self.assertTrue(DS.refresh_needed(self.cfg(d)))
            (rt / DS.RETRY_NAME).write_text("not json", encoding="utf-8")
            self.assertFalse(DS.retry_blocked(rt))


class Swap(unittest.TestCase):
    def test_the_new_runtime_takes_the_place_and_the_vocabulary_subset_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rt = make_rt(d, "mtp-rt", "mtp_rt")
            (rt / "draft_vocab.bin").write_bytes(b"cyrillic subset")
            (rt / "dense.bin").write_bytes(b"OLD")
            new = make_rt(d, "mtp-rt.new", "mtp_rt", DS.expected(UD))
            (new / "dense.bin").write_bytes(b"NEW")
            self.assertIsNone(DS.swap(new, rt))
            self.assertEqual((rt / "dense.bin").read_bytes(), b"NEW")
            self.assertEqual((rt / "draft_vocab.bin").read_bytes(), b"cyrillic subset")
            self.assertEqual(DS.state(rt, UD), "current")
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["mtp-rt"])           # no .new, no .old left

    def test_a_second_rename_that_fails_puts_the_old_one_back(self):
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rt = make_rt(d, "mtp-rt", "mtp_rt")
            (rt / "dense.bin").write_bytes(b"OLD")
            new = make_rt(d, "mtp-rt.new", "mtp_rt")
            real = os.replace
            calls = []

            def flaky(a, b, *x):
                calls.append((Path(a).name, Path(b).name))
                if Path(b).name == "mtp-rt" and Path(a).name == "mtp-rt.new":
                    raise PermissionError(13, "in use")
                return real(a, b, *x)

            with mock.patch.object(DS.os, "replace", flaky):
                why = DS.swap(new, rt)
            self.assertIn("earlier one is used", why)
            self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")                    # never missing
            self.assertEqual(calls[0], ("mtp-rt", "mtp-rt.old"))

    def test_recover_after_a_stop_between_the_renames(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            old = make_rt(d, "mtp-rt.old", "mtp_rt")
            (old / "dense.bin").write_bytes(b"OLD")
            make_rt(d, "mtp-rt.new", "mtp_rt")
            DS.recover(d / "mtp-rt")
            self.assertEqual((d / "mtp-rt" / "dense.bin").read_bytes(), b"OLD")
            self.assertFalse((d / "mtp-rt.new").exists())
            self.assertFalse((d / "mtp-rt.old").exists())


class PreparedFilesUntouched(unittest.TestCase):
    def test_the_prepared_files_versions_did_not_move(self):
        # a rebuild is decided by the SOURCE, not by raising the tool's output version: that would also remake the Mac and the .strata drafters
        self.assertEqual(prepared_files.REQUIRED["mtp_rt"], 0)
        self.assertEqual(prepared_files.REQUIRED["qwen4_mtp_rt"], 0)


class ExplicitSidecarProtectedFromRefresh(unittest.TestCase):
    def test_refresh_needed_is_false_when_explicit_sidecar_is_configured(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # 1. GGUF build whose mtp-rt otherwise looks "old" (built by setup without current source stamp)
            rt = make_rt(d, "mtp-rt", "mtp_rt")
            gguf_cfg = {
                "model_name": F.model_key("UD-Q4_K_XL"),
                F.MTP_CONFIG_KEY: str(rt),
                F.MTP_MODE_KEY: "on",
                "backend": "cuda",
            }
            with mock.patch.object(DS.sys, "platform", "linux"):
                self.assertTrue(DS.refresh_needed(gguf_cfg))
                self.assertFalse(DS.refresh_needed({**gguf_cfg, F.MTP_SIDECAR_CONFIG_KEY: str(d / "custom.gguf")}))
            # 2. GGUF build using packed mtp-rt-sidecar folder (even without qwen4_mtp_sidecar key)
            rt_sc = make_rt(d, F.GGUF_MTP_RT_SIDECAR, "qwen4_mtp_rt")
            with mock.patch.object(DS.sys, "platform", "linux"):
                self.assertFalse(DS.refresh_needed({**gguf_cfg, F.MTP_CONFIG_KEY: str(rt_sc)}))
            # 3. .strata build whose sidecar file otherwise looks "old" (matches FILES_EARLIER .done stamp)
            side = d / F.MTP_FILE
            side_bytes = b"old-sidecar"
            side.write_bytes(side_bytes)
            side.with_name(F.MTP_FILE + ".done").write_text("sha256 " + F.FILES_EARLIER[F.MTP_FILE][0], encoding="utf-8")
            strata_cfg = {
                "model_name": F.model_key("Balanced"),
                "args": ["--model", str(d / "Qwen4-35B-A3B-Balanced.strata")],
                F.MTP_CONFIG_KEY: str(side),
                F.MTP_MODE_KEY: "on",
                "backend": "cuda",
            }
            with mock.patch.object(DS.sys, "platform", "linux"), \
                    mock.patch.dict(F.FILES, {F.MTP_FILE: (len(side_bytes), F.FILES[F.MTP_FILE][1])}):
                self.assertTrue(DS.refresh_needed(strata_cfg))
                self.assertFalse(DS.refresh_needed({**strata_cfg, F.MTP_SIDECAR_CONFIG_KEY: str(side)}))


if __name__ == "__main__":
    unittest.main()
