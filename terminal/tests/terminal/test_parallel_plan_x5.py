"""0.2.34 X5 regression (QA34-MAC-11): parallel_args / parallel_plan / the launch notice for "parallel" 2 / 16 / 64 on every path, with no exception.

The X5 merge put the X4 Mac RAM cap into parallel_plan without its parameters: every "parallel" >= 2 start raised NameError ('components'), on every
platform, and the launch notice's qwen4_planned_slots swallowed it (None: the old number).  These cases pin the exact --batch value and line:
- the generic --batch path: an 8-row package, an unmarked wide package (16), the Control's KQP default on a marked W=128 package (its VRAM cap);
- a Mac (darwin, 36 / 128 GB, the wide switch off / on): the RAM rule, ONE line, no --batch for one request;
- n <= 1: nothing.

    python -m pytest tests/terminal/test_parallel_plan_x5.py
"""
from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from serve import kqp_default as kd                       # noqa: E402
from serve import test_kqp_default as T                   # noqa: E402  (its package / card helpers)
from serve.server_parts import engines                    # noqa: E402
from strata_control import qwen4_family as F              # noqa: E402

NS = (2, 16, 64)


def run_args(cfg, **kw):
    buf = io.StringIO()
    with redirect_stdout(buf):
        out = engines.parallel_args(cfg, list(cfg.get("args") or []), **kw)
    return out, buf.getvalue().strip()


class Generic(T.CleanEnv):
    """Off a Mac: (--batch, slots, line) and the args / printed line of parallel_args agree, for each package kind."""

    def case(self, n, window, fix, card=T.RTX3090):
        cfg = T.cfg_cuda(parallel=n)
        with T.pc([card], window, fix=fix), mock.patch.object(kd, "verify_max_t", return_value=window), mock.patch("sys.platform", "linux"):
            plan = engines.parallel_plan(cfg, list(cfg.get("args") or []), n)
            out, said = run_args(cfg)
        return plan, out, said

    def check(self, window, fix, want):
        for n in NS:
            plan, out, said = self.case(n, window, fix)
            batch, slots, line = want[n]
            self.assertEqual(plan[:2], (batch, slots), (window, fix, n))
            self.assertEqual(out, ["--batch", str(batch)], (window, fix, n))
            if line:
                self.assertIn(line, plan[2], (window, fix, n))
                self.assertEqual(said, plan[2], (window, fix, n))
            else:
                self.assertEqual((plan[2], said), ("", ""), (window, fix, n))

    def test_the_8_row_package(self):
        self.check(8, 1, {2: (2, 2, ""), 16: (16, 8, "it will use 8"), 64: (64, 8, "it will use 8")})
        self.check(None, None, {2: (2, 2, ""), 16: (16, 8, "it will use 8"), 64: (64, 8, "it will use 8")})

    def test_an_unmarked_wide_package(self):
        self.check(128, None, {2: (2, 2, ""), 16: (16, 16, ""), 64: (64, 16, "it will use 16")})

    def test_the_kqp_default_on_a_marked_wide_package(self):
        self.check(128, 1, {2: (2, 2, ""), 16: (16, 16, ""), 64: (32, 32, "it will use 32")})        # a 24 GB card: the VRAM cap of 32

    def test_one_request_or_none_passes_nothing(self):
        for n in (1, 0, None):
            cfg = T.cfg_cuda(parallel=n)
            with T.pc([T.RTX3090], 128, fix=1), mock.patch.object(kd, "verify_max_t", return_value=128):
                self.assertEqual(run_args(cfg), ([], ""), n)


def mac_cfg(n) -> dict:
    return {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "metal", "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", "parallel": n,
            "args": ["--pack", "/p", "--native", "/nonexistent/trunk40-GSQ-RCO-Q4_K_S.gguf", "--kv", "int8", "--max-context", "8192"], "env": dict(F.METAL_ENV)}


class Mac(unittest.TestCase):
    """GSQ at 8K on a Mac: the memory holds 6 (36 GB) / 64 (128 GB); the switch off keeps the engine's own 8 rows."""

    def setUp(self):
        for p in (mock.patch("sys.platform", "darwin"), mock.patch.dict(os.environ, {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("STRATA_BATCH_MTP", None)
        os.environ.pop("STRATA_KQP_PARALLEL", None)

    def case(self, n, ram, switch):
        cfg = mac_cfg(n)
        with mock.patch.object(engines, "kqp_metal_switch_on", return_value=switch):
            plan = engines.parallel_plan(cfg, list(cfg["args"]), n, ram_gb=ram, platform_name="darwin")
            out, said = run_args(cfg, ram_gb=ram, platform_name="darwin")
        return plan, out, said

    def check(self, ram, switch, want):
        for n in NS:
            plan, out, said = self.case(n, ram, switch)
            used, line = want[n]
            self.assertEqual(plan[:2], (used, used), (ram, switch, n))
            self.assertEqual(out, ["--batch", str(used)] if used > 1 else [], (ram, switch, n))
            if line:
                self.assertIn(line, plan[2], (ram, switch, n))
                self.assertEqual(said, plan[2], (ram, switch, n))
                self.assertEqual(said.count("it will use"), 1, said)
            else:
                self.assertEqual((plan[2], said), ("", ""), (ram, switch, n))

    def test_36_gb(self):
        for switch in (False, True):
            self.check(36, switch, {2: (2, ""), 16: (6, "holds about 6 requests"), 64: (6, "holds about 6 requests")})

    def test_128_gb_switch_off_keeps_the_8_rows(self):
        self.check(128, False, {2: (2, ""), 16: (8, "engine runs at most 8 requests"), 64: (8, "engine runs at most 8 requests")})

    def test_128_gb_switch_on_runs_what_the_memory_holds(self):
        self.check(128, True, {2: (2, ""), 16: (16, ""), 64: (64, "")})

    def test_a_mac_that_holds_one_passes_no_batch(self):
        plan, out, said = self.case(16, 16, False)                                   # 16 GB: one GSQ request
        self.assertEqual((plan[:2], out), ((1, 1), []))
        self.assertIn("holds about 1 requests", said)


class LaunchNotice(T.CleanEnv):
    """The Terminal's notice asks the same rule (qwen4_planned_slots -> parallel_plan) and must get a number, never swallow an exception."""

    def notice(self, n, window, fix, env=None):
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="GSQ-RCO-Q4_K_S", parallel=n)
        with mock.patch.dict(os.environ, env or {}), T.pc([T.RTX3090], window, fix=fix), mock.patch.object(kd, "verify_max_t", return_value=window), \
                mock.patch("strata_control.qwen4_family.parallel_offered", return_value=True), mock.patch("strata_control.qwen4_family.main_parallel_offered", return_value=True):
            planned = S.qwen4_planned_slots("GSQ-RCO-Q4_K_S", "cuda", n)
            text = " ".join(x.line() for x in S.qwen4_parallel_notices(s, vram_gb=None, ram_gb=None, vendor="nvidia"))
        return planned, text

    def test_the_wide_packages_get_the_servers_number(self):
        for window, fix, n, slots in ((128, None, 2, 2), (128, None, 16, 16), (128, None, 64, 16), (128, 1, 2, 2), (128, 1, 16, 16), (128, 1, 64, 32)):
            planned, text = self.notice(n, window, fix)
            self.assertEqual(planned, slots, (window, fix, n))                                  # a number: the server's rule ran without an exception
            self.assertEqual(text, f"{n} requests at once is more than this engine runs for Qwen4-35B-A3B: it keeps {slots}. The others wait their turn." if n > slots else "",
                             (window, fix, n))

    def test_the_8_row_package_keeps_its_own_number(self):
        for n in NS:
            planned, text = self.notice(n, 8, 1)
            self.assertIsNone(planned, n)
            self.assertEqual("keeps 8" in text, n > 8, (n, text))


if __name__ == "__main__":
    unittest.main()
