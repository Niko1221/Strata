"""0.2.25 item 1: the launcher gives an Inkling CUDA engine `--conversation-cache-dir <state>/conversations/<model> --conversation-cache-gb N`.

    python -m pytest serve/test_inkling_conversation_cache_args.py
(run it sandboxed: the state folder is taken from the `environ` the test passes, nothing under the real home is touched)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind, runconfig  # noqa: E402
from strata_control import inkling_family  # noqa: E402


class ConversationCacheArgs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(self._rm)
        self.env = {"XDG_STATE_HOME": str(self.tmp / "state"), "LOCALAPPDATA": str(self.tmp / "local")}

    def _rm(self):
        for root, dirs, files in os.walk(self.tmp, topdown=False):
            for f in files:
                os.unlink(os.path.join(root, f))
            for d in dirs:
                os.rmdir(os.path.join(root, d))
        os.rmdir(self.tmp)

    def exe(self, with_flag: bool) -> str:
        p = self.tmp / "strata-inkling"
        p.write_bytes(b"\x7fELF ... --slot-cache-mib ... " + (b"--conversation-cache-dir --conversation-cache-gb " if with_flag else b"") + b"... end")
        return str(p)

    def call(self, args, cfg, with_flag=True):
        return inkling_kind.conversation_cache_args(args, cfg, self.exe(with_flag), announce=False, environ=self.env)

    def test_an_engine_with_the_options_gets_the_folder_and_the_default_cap(self):
        out = self.call(["--native", "/models/Inkling-2-Mini-SQv2-20.strata"], {})
        self.assertEqual(out[:2], ["--native", "/models/Inkling-2-Mini-SQv2-20.strata"])
        self.assertEqual(out[2], "--conversation-cache-dir")
        folder = Path(out[3])
        self.assertEqual(out[4:], ["--conversation-cache-gb", "%g" % inkling_family.CONVERSATION_CACHE_GB])
        self.assertTrue(folder.is_dir(), "the folder is created")
        self.assertEqual(folder.name, "Inkling-2-Mini-SQv2-20.strata")
        self.assertEqual(folder.parent.name, "conversations")
        self.assertTrue(str(folder).startswith(str(self.tmp)), "it is under the state folder, not the real home")

    def test_the_cap_is_the_run_configs(self):
        out = self.call(["--native", "m.strata"], {"conversation_cache_gb": 2.5})
        self.assertEqual(out[-2:], ["--conversation-cache-gb", "2.5"])

    def test_zero_turns_it_off_and_so_do_bad_values(self):
        for value in (0, -1, True, "8", 0.0):
            self.assertEqual(self.call(["--native", "m.strata"], {"conversation_cache_gb": value}), ["--native", "m.strata"], value)

    def test_an_engine_without_the_options_is_left_alone(self):
        self.assertEqual(self.call(["--native", "m.strata"], {}, with_flag=False), ["--native", "m.strata"])

    def test_only_the_cuda_engine_gets_it(self):
        for backend in ("hip", "sycl", "metal", "cpu"):
            self.assertEqual(self.call(["--native", "m.strata"], {"backend": backend}), ["--native", "m.strata"], backend)
        self.assertEqual(len(self.call(["--native", "m.strata"], {"backend": "cuda"})), 6)

    def test_the_persons_own_option_wins(self):
        for args in (["--native", "m", "--conversation-cache-dir", "/x"], ["--native", "m", "--conversation-cache-gb", "1"]):
            self.assertEqual(self.call(list(args), {}), args)

    def test_each_model_has_its_own_folder(self):
        a = self.call(["--native", "/a/Inkling-2-Mini-SQ-10.strata"], {})[3]
        b = self.call(["--native", "/a/Inkling-2-Mini-SQ-20.strata"], {})[3]
        self.assertNotEqual(a, b)

    def test_no_model_in_the_arguments_adds_nothing(self):
        self.assertEqual(self.call(["--serve"], {}), ["--serve"])

    def test_a_missing_program_is_no_error(self):
        self.assertEqual(inkling_kind.conversation_cache_args(["--native", "m"], {}, "/no/such/exe", announce=False, environ=self.env), ["--native", "m"])
        self.assertEqual(inkling_kind.conversation_cache_args(["--native", "m"], {}, None, announce=False, environ=self.env), ["--native", "m"])

    def test_the_one_line_switch_for_the_default(self):
        old = inkling_family.CONVERSATION_CACHE_DEFAULT_ON
        self.addCleanup(lambda: setattr(inkling_family, "CONVERSATION_CACHE_DEFAULT_ON", old))
        inkling_family.CONVERSATION_CACHE_DEFAULT_ON = False
        self.assertEqual(self.call(["--native", "m.strata"], {}), ["--native", "m.strata"])
        self.assertEqual(len(self.call(["--native", "m.strata"], {"conversation_cache_gb": 4})), 6, "a person's explicit cap turns it on even when the default is off")

    def test_the_key_is_a_known_run_config_key(self):
        self.assertIn("conversation_cache_gb", [row[0] for row in runconfig.EDITABLE])


if __name__ == "__main__":
    unittest.main()
