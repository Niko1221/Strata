"""A start never hands the engine a path that is not there.  setup marks a step done once; the start used to trust the run config, so a deleted derived file (cleaned disk, an
interrupted move, a harness that removed the .gguf files and left the .done marks) ended the start with "strata serve: cannot open .../mtp-q2_0.gguf".  Now an OPTIONAL part (the draft
layer, the picture reader) that is not whole is left out with one plain line and the model starts; a REQUIRED part (trunk view, PLE shard, pack, profile) is named in one plain sentence."""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402


def run(cfg, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = K.extra_args(cfg, args, None, announce=True)
    return out, buf.getvalue()


class Gguf:
    """A UD GGUF build's prepared files in a folder."""

    def __init__(self, root: Path, *, mtp=True, vision=True):
        self.trunk, self.shard2, self.pack, self.rt = root / "trunk40.gguf", root / "shard2.gguf", root / "pack", root / "mtp-rt"
        self.mmproj, self.reader, self.profile = root / "mmproj.gguf", root / "strata-vision", root / "profile.json"
        for f in (self.trunk, self.shard2, self.mmproj, self.reader, self.profile):
            f.write_bytes(b"x")
        self.pack.mkdir()
        (self.rt).mkdir()
        (self.rt / "dense.bin").write_bytes(b"rt")
        self.args = ["--pack", str(self.pack), "--native", str(self.trunk), "--native-dense-gguf", str(self.trunk), "--ple-gguf", str(self.shard2),
                     "--expert-profile", str(self.profile), "--vision", "--spec", "2"]
        self.cfg = {"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda", "args": list(self.args), F.MTP_CONFIG_KEY: str(self.rt), F.MTP_MODE_KEY: "auto",
                    "vision": {"exe": str(self.reader), "mmproj": str(self.mmproj), "model": str(self.trunk)}}


class DraftLayer(unittest.TestCase):
    def test_the_gguf_runtime_must_hold_dense_bin(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gguf(Path(d))
            out, said = run(g.cfg, g.args)
            self.assertIn("--mtp", out)
            self.assertNotIn("draft layer is not complete", said)
            (g.rt / "dense.bin").unlink()                                   # mtp-rt/ still there, its file gone (the .done mark would still say done)
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--mtp", out)
            self.assertEqual(out[out.index("--spec") + 1], "2")             # the plain start
            self.assertIn("the draft layer is not complete on this computer", said)
            self.assertNotIn("dense.bin", said)                              # plain words, no file names
            shutil.rmtree(g.rt)                                              # the whole runtime folder gone
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--mtp", out)

    def test_a_mac_tier_needs_the_converted_gguf_beside_the_runtime_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "mtp" / "rt").mkdir(parents=True)                        # the empty rt folder setup makes
            gguf = root / "mtp" / F.METAL_MTP_GGUF
            gguf.write_bytes(b"g")
            trunk = root / "trunk.gguf"
            trunk.write_bytes(b"x")
            cfg = {"model_name": F.model_key("Compact"), "backend": "metal", "args": ["--native", str(trunk), "--spec", "2"], F.MTP_CONFIG_KEY: str(root / "mtp" / "rt"), F.MTP_MODE_KEY: "auto"}
            out, said = run(cfg, cfg["args"])
            self.assertEqual(out[out.index("--mtp") + 1], str(root / "mtp" / "rt"))
            gguf.unlink()                                                     # REL's real start: "strata serve: cannot open .../mtp-q2_0.gguf"
            out, said = run(cfg, cfg["args"])
            self.assertNotIn("--mtp", out)
            self.assertIn("Drafting is not available for this build on a Mac yet; the model runs without it.", said)
            self.assertNotIn(F.METAL_MTP_GGUF, said)
            self.assertEqual(out[out.index("--spec") + 1], "2")

    def test_a_ud_build_on_a_mac_needs_the_metal_layout_not_the_cuda_runtime(self):
        """Q4-METAL2's clean m1002 start: models/qwen4-35b-a3b/mtp-rt (dense.bin, experts.bin) is there, mtp-q2_0.gguf beside it is not: no --mtp, the model starts without drafting."""
        with tempfile.TemporaryDirectory() as d:
            g = Gguf(Path(d))
            (g.rt / "experts.bin").write_bytes(b"e")
            g.cfg["backend"] = "metal"
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--mtp", out)
            self.assertEqual(out[out.index("--spec") + 1], "2")
            self.assertIn("Drafting is not available for this build on a Mac yet; the model runs without it.", said)
            (Path(d) / F.METAL_MTP_GGUF).write_bytes(b"g")                               # the Metal layout beside the runtime folder
            out, said = run(g.cfg, g.args)
            self.assertEqual(out[out.index("--mtp") + 1], str(g.rt))
            self.assertEqual(out[out.index("--spec") + 1], str(F.GGUF_SPEC_DEFAULT_K))        # `--mtp <rt> --spec 3` (Q4-METAL2, M5 Max), no --spec-min-p
            self.assertNotIn("--spec-min-p", out)
            self.assertEqual(out.count("--spec"), 1)
            self.assertNotIn("Drafting is not available", said)
            source = Path(d) / F.METAL_MTP_SOURCE_FILE                                            # the GGUF reads its experts from the MTP.strata it was made from
            source.write_text(str(Path(d) / "gone" / "MTP.strata"), encoding="utf-8")
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--mtp", out)                                                         # that file is gone: no --mtp, the plain line
            self.assertIn("Drafting is not available", said)
            (Path(d) / "gone").mkdir()
            (Path(d) / "gone" / "MTP.strata").write_bytes(b"x")
            out, said = run(g.cfg, g.args)
            self.assertIn("--mtp", out)
            source.unlink()
            g.cfg["backend"] = "cuda"                                                      # the same files on CUDA: the CUDA runtime is what counts
            (Path(d) / F.METAL_MTP_GGUF).unlink()
            out, said = run(g.cfg, g.args)
            self.assertIn("--mtp", out)

    def test_drafting_off_says_nothing_about_a_missing_layer(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gguf(Path(d))
            (g.rt / "dense.bin").unlink()
            g.cfg[F.MTP_MODE_KEY] = "off"
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--mtp", out)
            self.assertNotIn("draft layer is not complete", said)

    def test_the_helper_by_kind(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNotNone(F.mtp_files_missing(root / "MTP.strata"))                 # a .strata build's sidecar file
            (root / "MTP.strata").write_bytes(b"x")
            self.assertIsNone(F.mtp_files_missing(root / "MTP.strata"))
            self.assertIsNotNone(F.mtp_files_missing(root / "nope", gguf=True))
            self.assertIsNotNone(F.mtp_files_missing(root / "nope", metal=True))

    def test_main_mtp_resolves_relative_and_repairs_cross_os_strata_file(self):
        """#13252: relative strata_file resolves against rt_dir, and stale cross-OS absolute paths self-heal."""
        from strata_control import drafting

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            strata = root / "Qwen4-35B-A3B-MTP.strata"
            strata.write_bytes(b"s")
            rt = root / "main" / "compact" / "mtp" / "rt"
            rt.mkdir(parents=True)
            for req in ("dense.bin", "dense.txt"):
                (rt / req).write_bytes(b"x")

            # Relative strata_file resolves against rt_dir even from an unrelated CWD
            (rt / "experts.txt").write_text("format q4s\nstrata_file ../../../../Qwen4-35B-A3B-MTP.strata\n", encoding="utf-8")
            self.assertIsNone(F.mtp_files_missing(rt, main=True))

            # Stale container/Windows absolute path fails direct check, then self-heals to relative POSIX path on start
            for foreign in ("/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata", r"D:\models\qwen4-35b-a3b\Qwen4-35B-A3B-MTP.strata"):
                (rt / "experts.txt").write_text(f"format q4s\nstrata_file {foreign}\n", encoding="utf-8")
                self.assertEqual(F.mtp_files_missing(rt, main=True), "Qwen4-35B-A3B-MTP.strata")
                pack = root / "main" / "compact" / "pack"
                pack.mkdir(exist_ok=True)
                trunk = root / "main" / "compact" / "compact.gguf"
                ple = root / "ple.gguf"
                prof = root / "main" / "compact" / "profile.json"
                for f in (trunk, ple, prof):
                    f.write_bytes(b"x")
                args = ["--pack", str(pack), "--native", str(trunk), "--ple-gguf", str(ple), "--expert-profile", str(prof), "--spec", "2"]
                cfg = {"exe": F.exe_reference("Compact"), "model_name": F.model_key("Compact"), "backend": "cuda", "args": list(args), F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto"}
                out, said = run(cfg, args)
                self.assertIn("--mtp", out)
                self.assertNotIn("draft layer is not complete", said)
                repaired = (rt / "experts.txt").read_text(encoding="utf-8")
                self.assertIn("strata_file ../../../../Qwen4-35B-A3B-MTP.strata", repaired)

            # When MTP.strata is genuinely missing, drop is recorded via drafting.remember_note
            strata.unlink()
            drafting.take_note()
            out, said = run(cfg, args)
            self.assertNotIn("--mtp", out)
            self.assertIn("the draft layer is not complete on this computer", said)
            self.assertEqual(drafting.take_note(), K.MISSING_MTP_NOTE)


class PictureReader(unittest.TestCase):
    def test_a_missing_picture_file_starts_the_model_without_the_reader(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gguf(Path(d))
            out, said = run(g.cfg, g.args)
            self.assertIn("--vision", out)
            g.mmproj.unlink()
            out, said = run(g.cfg, g.args)
            self.assertNotIn("--vision", out)
            self.assertIn("the picture reader's file is missing", said)


class RequiredParts(unittest.TestCase):
    def test_each_missing_prepared_file_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gguf(Path(d))
            self.assertEqual(F.required_files_missing(g.args), [])
            g.trunk.unlink()
            g.shard2.unlink()
            g.profile.unlink()
            shutil.rmtree(g.pack)
            self.assertEqual(sorted(F.required_files_missing(g.args)), sorted(map(str, (g.trunk, g.shard2, g.profile, g.pack))))
            out, said = run(g.cfg, g.args)
            for p in (g.trunk, g.shard2, g.profile, g.pack):
                self.assertIn(p.name, said)
            self.assertIn("cannot start until it is prepared again", said)

    def test_relative_values_and_flags_are_not_judged(self):
        self.assertEqual(F.required_files_missing(["--native", "trunk.gguf", "--max-context", "65536"]), [])


if __name__ == "__main__":
    unittest.main()
