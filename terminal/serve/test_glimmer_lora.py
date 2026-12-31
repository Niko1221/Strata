"""Glimmer startup options and a tiny GGUF round trip. No GPU or model download."""
from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from serve import server
from serve.server_parts import glimmer_lora as inner
from gguf_reader import GGUFFile
from glimmer_inner_lora import prepare
from strata_gguf import GGUFWriter
import numpy as np


class AdapterArgs(unittest.TestCase):
    def test_order_and_disable(self):
        args = ["--x", "2", "--inner-loras", "a,b,c", "--inner-lora-scales", "0,1,.5"]
        plain, files = inner.parse(args, "/models")
        self.assertEqual(plain, ["--x", "2"])
        self.assertEqual(files, [(str(Path("/models/b").resolve()), 1), (str(Path("/models/c").resolve()), .5)])
        singles = ["--inner-lora", "a", "--inner-lora", "b", "--inner-lora", "c", *args[-2:]]
        self.assertEqual(inner.parse(singles, "/models"), ([], files))
        self.assertEqual(inner.parse(["--inner-lora", "a,b"], "/models")[1],
                         [(str(Path("/models/a,b").resolve()), 1)])
        for extra in ([], ["--inner-lora", "x", "--inner-lora-scales", "0"]):
            with patch.object(inner.subprocess, "run") as worker, inner.prepare(plain + extra, None) as launch:
                self.assertEqual(launch, (plain, {}))
            worker.assert_not_called()

    def test_bad_options(self):
        for args in ("--inner-lora a --inner-loras b,c", "--inner-loras a --inner-lora b",
                     "--inner-loras a --inner-loras b", "--inner-lora a --inner-lora-scales inf",
                     "--inner-loras", "--inner-loras a,,b", "--inner-loras a,./a",
                     "--inner-lora a --inner-lora-scales nan", "--inner-lora a --inner-lora-scales -1",
                     "--inner-loras a,b --inner-lora-scales 1", "--inner-lora-scales 1",
                     "--inner-lora a --inner-lora-scales 1 --inner-lora-scales 2", "--inner-lora a b",
                     "--inner-loras a,b,c,d,e,f,g,h,i", "--inner-lora a --inner-lora-scales 2.01"):
            with self.subTest(args=args), self.assertRaises(ValueError):
                inner.parse(args.split(), None)


def write(path, tensors, *, adapter=False):
    with closing(GGUFWriter(path, "muse-glimmer")) as w:
        if adapter:
            w.add_string("general.type", "adapter")
            w.add_string("adapter.type", "lora")
            w.add_float32("adapter.lora.alpha", 6.)
        else:
            w.add_uint32("muse-glimmer.block_count", 52)
            w.add_uint32("muse-glimmer.embedding_length", 6656)
        for name, value in tensors.items():
            w.add_tensor(name, value)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()


@unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
class ProjectionOverlay(unittest.TestCase):
    args = ["--model", __file__, "--inner-lora", "a"]

    def test_two_updates_round_once_and_only_touch_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "blk.3.attn_q.weight"
            base = np.ones((4, 6656), dtype="<f4")
            write(root / "model", {name: base, "blk.3.ffn_up.weight": base})
            raw = (root / "model").read_bytes()
            for path in ("a", "b"):
                write(root / path, {name + ".lora_a": np.ones((2, 6656), dtype="<f4"),
                                    name + ".lora_b": np.full((4, 2), 2**-13, dtype="<f2")}, adapter=True)
            args = ["--model", "model", "--inner-loras", "a,b", "--inner-lora-scales", ".5,.5"]
            with inner.prepare(args, root) as (cmd, opts):
                self.assertEqual(cmd[:-1], ["--model", "model", "--projection-overlay"])
                with self.assertRaises(OSError):
                    os.write(opts["pass_fds"][0], b"x")
                # Only the child keeps the descriptor after the launch context exits.
                reader = "import sys\nfrom pathlib import Path\nsys.stdout.buffer.write(Path(sys.stdin.read()).read_bytes())"
                child = subprocess.Popen([sys.executable, "-c", reader], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, **opts)
            with child:
                overlay = child.communicate(cmd[-1].encode(), timeout=10)[0]
            self.assertEqual(child.returncode, 0)
            self.assertEqual((root / "model").read_bytes(), raw)
            result = GGUFFile(reader=BytesIO(overlay), size=len(overlay))
            self.assertEqual([(t.name, t.type_name) for t in result.tensors], [(name, "F16")])
            # Each update is below half a ULP. Rounding twice would lose both.
            actual = np.frombuffer(overlay, dtype="<f2", offset=result.data_start).reshape(base.shape)
            np.testing.assert_array_equal(actual, (base + 6 * 2**-13).astype("<f2"))

    def test_invalid_factors_fail_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, name = Path(tmp), "blk.3.attn_q.weight"
            write(root / "model", {name: np.ones((4, 6656), "f")})
            for bad in [None, np.zeros((3, 2), "f"), np.full((4, 2), np.nan, "f")]:
                pair = {name + ".lora_a": np.ones((2, 6656), "f")}
                if bad is not None:
                    pair[name + ".lora_b"] = bad
                write(root / "a", pair, adapter=True)
                with self.assertRaises(ValueError):
                    prepare(root / "out", root / "model", [(root / "a", 1)])
                self.assertFalse((root / "out").exists())

    def test_worker_respects_backtrace_setting_without_changing_parent(self):
        for dev, expected in (("0", "1"), ("1", None)):
            with patch.dict(os.environ, {"STRATA_BACKTRACE": dev}, clear=True), patch.object(inner.subprocess, "run") as run:
                with inner.prepare(self.args, None):
                    self.assertEqual(run.call_args.kwargs["env"].get("GGML_NO_BACKTRACE"), expected)
                self.assertNotIn("GGML_NO_BACKTRACE", os.environ)

    def test_worker_failure_releases_fd(self):
        with patch.object(inner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "worker")) as run:
            with self.assertRaises(subprocess.CalledProcessError), inner.prepare(self.args, None):
                self.fail("launched after a failed conversion")
            with self.assertRaises(OSError):
                os.fstat(run.call_args.kwargs["pass_fds"][0])

    def test_no_spill_or_second_overlay(self):
        for flag in ("--pack", "--native", "--model", "--kv-spill-dir", "--projection-overlay"):
            with self.subTest(flag=flag), self.assertRaises(ValueError), inner.prepare(self.args + [flag, "b"], None):
                self.fail("accepted incompatible settings")

    def test_failed_spawn_keeps_original_args_and_closes_fd(self):
        args = self.args.copy()
        with patch.object(inner.subprocess, "run"), patch.object(server, "popen", side_effect=OSError("test")) as popen, \
                patch.object(server, "end_leftover_engines"), patch.object(server.oomd_pacer, "make_room"):
            with self.assertRaisesRegex(OSError, "test"):
                server.StrataEngine("strata-glimmer", args)
            self.assertIn("--projection-overlay", popen.call_args.args[1])
            self.assertEqual(args, self.args)
            with self.assertRaises(OSError):
                os.fstat(popen.call_args.kwargs["pass_fds"][0])
