"""`strata launch` for Xing4.0-29B-A4B: its arch is xing4_0 in the main CUDA engine, its engine flag is --context,
it has no drafter, pictures or parallel slots, and the Flash-Next flags stay away from it."""

from __future__ import annotations

import unittest

from strata_cli.launch import runner as R
from strata_cli.launch import settings as S

BASE = {"exe": "component:strata-engine", "arch": "xing4_0", "model_name": "xing4-29b-a4b-q6_k", "port": 8096, "drafting": "off",
        "args": ["--native", "/data/m/xing4_0-29b-q6_k.gguf", "--context", "4096", "--chunk", "256"]}


def runner_for(family: str | None, **kw) -> R.Runner:
    r = object.__new__(R.Runner)
    r.s = S.LaunchSettings(family=family, **kw)
    return r


class Which(unittest.TestCase):
    def test_xing4_is_its_own_native_family(self):
        self.assertTrue(runner_for("xing4-29b-a4b").is_xing4())
        self.assertTrue(runner_for("xing4-29b-a4b").is_native_strata_family())
        self.assertFalse(runner_for("xing4-29b-a4b").is_qwen4())
        self.assertFalse(runner_for("qwen").is_xing4())

    def test_no_drafter_is_promised(self):
        self.assertEqual(runner_for("xing4-29b-a4b").drafting_plan_line(), "Drafting: off")


class Flags(unittest.TestCase):
    def test_context_is_the_engine_context_flag(self):
        cfg = R.apply_choices(dict(BASE), S.LaunchSettings(family="xing4-29b-a4b", context=8192, vision="off"))
        args = cfg["args"]
        self.assertEqual(args[args.index("--context") + 1], "8192")
        self.assertNotIn("--max-context", args)
        self.assertNotIn("--max-ctx", args)
        self.assertNotIn("--prompt-cache-spread", args)

    def test_the_arch_alone_is_enough(self):
        cfg = R.apply_choices(dict(BASE), S.LaunchSettings(family=None, context=2048, vision="off"))
        self.assertEqual(cfg["args"][cfg["args"].index("--context") + 1], "2048")


class Slots(unittest.TestCase):
    def test_one_request_at_a_time(self):
        self.assertEqual(S.max_parallel("xing4-29b-a4b"), 1)
        out = S.check_parallel(S.LaunchSettings(family="xing4-29b-a4b", parallel=2), vram_gb=15.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].level, "warn")


if __name__ == "__main__":
    unittest.main()
