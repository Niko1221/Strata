"""Startup adapter selection and lifetime. No weights, network or accelerator needed."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from serve import server
from serve.server_parts import glimmer_lora as inner


class InnerLora(unittest.TestCase):
    def test_order_and_disable(self):
        args = ["--x", "2", "--inner-loras", "a,b,c", "--inner-lora-scales", "0,1,.5"]
        plain, files = inner.parse(args, "/models")
        self.assertEqual(plain, ["--x", "2"])
        self.assertEqual(files, [(str(Path("/models/b").resolve()), 1), (str(Path("/models/c").resolve()), .5)])
        singles = ["--inner-lora", "a", "--inner-lora", "b", "--inner-lora", "c", *args[-2:]]
        self.assertEqual(inner.parse(singles, "/models"), ([], files))
        self.assertEqual(inner.parse(["--inner-lora", "a,b"], "/models")[1],
                         [(str(Path("/models/a,b").resolve()), 1)])
        with inner.prepare(["--inner-lora", "x", "--inner-lora-scales", "0"], None) as launch:
            self.assertEqual(launch, ([], {}))

    def test_bad_options(self):
        for args in ("--inner-lora a --inner-loras b,c", "--inner-loras a --inner-lora b",
                     "--inner-loras a --inner-loras b", "--inner-lora a --inner-lora-scales inf",
                     "--inner-loras", "--inner-loras a,,b", "--inner-loras a,./a",
                     "--inner-lora a --inner-lora-scales nan", "--inner-lora a --inner-lora-scales -1",
                     "--inner-loras a,b --inner-lora-scales 1", "--inner-lora-scales 1",
                     "--inner-loras a,b,c,d,e,f,g,h,i", "--inner-lora a --inner-lora-scales 2.01"):
            with self.subTest(args=args), self.assertRaises(ValueError):
                inner.parse(args.split(), None)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
    def test_worker_respects_backtrace_setting_without_changing_parent(self):
        for dev, expected in (("0", "1"), ("1", None)):
            with patch.dict(os.environ, {"STRATA_BACKTRACE": dev}, clear=True), patch.object(inner.subprocess, "run") as run:
                with inner.prepare(["--model", __file__, "--inner-lora", "a"], None):
                    self.assertEqual(run.call_args.kwargs["env"].get("GGML_NO_BACKTRACE"), expected)
                self.assertNotIn("GGML_NO_BACKTRACE", os.environ)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
    def test_child_keeps_read_only_overlay(self):
        def write(cmd, **kw):
            fd, = kw["pass_fds"]
            self.assertEqual(cmd[3], f"/proc/self/fd/{fd}")
            os.write(fd, b"private")

        args = ["--model", __file__, "--inner-lora", "a"]
        with patch.object(inner.subprocess, "run", side_effect=write):
            with inner.prepare(args, None) as (launch, opts):
                self.assertEqual(launch[:-1], ["--model", __file__, "--projection-overlay"])
                with self.assertRaises(OSError):
                    os.write(opts["pass_fds"][0], b"x")
                child = subprocess.Popen([sys.executable, "-c",
                                          "import sys\nsys.stdin.read()\nprint(open(sys.argv[1]).read())",
                                          launch[-1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, **opts)
        with child:
            self.assertEqual(child.communicate(b"", timeout=10)[0], b"private\n")
        self.assertEqual(args[-2:], ["--inner-lora", "a"])

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
    def test_worker_failure_releases_fd(self):
        with patch.object(inner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "worker")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                with inner.prepare(["--model", __file__, "--inner-lora", "a"], None):
                    self.fail("launched after a failed conversion")
            with self.assertRaises(OSError):
                os.fstat(run.call_args.kwargs["pass_fds"][0])

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
    def test_no_spill_or_second_overlay(self):
        for flag in ("--pack", "--kv-spill-dir", "--projection-overlay"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                with inner.prepare(["--model", __file__, flag, "b", "--inner-lora", "a"], None):
                    self.fail("accepted incompatible settings")

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux")
    def test_failed_spawn_keeps_original_args_and_closes_fd(self):
        args = ["--model", __file__, "--inner-lora", "a"]
        with patch.object(inner.subprocess, "run"), patch.object(server, "popen", side_effect=OSError("test")) as popen, \
                patch.object(server, "end_leftover_engines"), patch.object(server.oomd_pacer, "make_room"):
            with self.assertRaisesRegex(OSError, "test"):
                server.StrataEngine("strata-glimmer", args)
            self.assertIn("--projection-overlay", popen.call_args.args[1])
            self.assertEqual(args, ["--model", __file__, "--inner-lora", "a"])
            with self.assertRaises(OSError):
                os.fstat(popen.call_args.kwargs["pass_fds"][0])
