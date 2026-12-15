"""#7967 / #7915: a Qwen4 start on a Windows Radeon RX 9000 (gfx1200 / gfx1201) gets STRATA_VERIFY_ASYNC_LAUNCH=1.

About half the cold starts of the HIP engine hung after "captured the 1-token window" on these cards (the main thread launches the verify window's graph and is also the thread that serves its doorbells),
`--batch` deadlocked every time, and Windows then reset the driver.  The engine already sets the switch for gfx11 and gfx1151; it does not for gfx12 (PR #8008 would).  Linux, other cards, other models, and a
value the person set (0 included) are as they were.

    python -m pytest tests/terminal/test_qwen4_gfx12_verify_async.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

CFG = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "hip", "model_name": F.model_key("UD-IQ4_XS"), "args": []}


class VerifyAsync(unittest.TestCase):
    def env(self, cfg=None, env=None, **kw):
        kw.setdefault("windows", True)
        kw.setdefault("gfx12", True)
        kw.setdefault("announce", False)
        return K.with_verify_async_env(CFG if cfg is None else cfg, {} if env is None else env, **kw)

    def test_a_windows_rx_9000_start_gets_the_switch_once(self):
        self.assertEqual(self.env(), {"STRATA_VERIFY_ASYNC_LAUNCH": "1"})
        with mock.patch("builtins.print") as printed:
            self.env(announce=True)
        self.assertEqual(printed.call_count, 1)
        self.assertIn("helper thread", printed.call_args[0][0])

    def test_the_persons_value_and_the_configs_stay(self):
        for value in ("0", "1", "", "off"):
            self.assertEqual(self.env(env={"STRATA_VERIFY_ASYNC_LAUNCH": value}), {"STRATA_VERIFY_ASYNC_LAUNCH": value}, value)

    def test_the_engines_gfx12_off_switch_leaves_it_unset(self):
        """The engine (PR #8008) sets the launch by default on Windows gfx12 and turns all its gfx12 defaults off with STRATA_GFX12_DEFAULTS=0: Strata passes nothing then."""
        self.assertEqual(self.env(env={"STRATA_GFX12_DEFAULTS": "0"}), {"STRATA_GFX12_DEFAULTS": "0"})
        self.assertEqual(self.env(env={"STRATA_GFX12_DEFAULTS": " 0 "}), {"STRATA_GFX12_DEFAULTS": " 0 "})
        self.assertEqual(self.env(env={"STRATA_GFX12_DEFAULTS": "1"}), {"STRATA_GFX12_DEFAULTS": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1"})     # on, or anything else: as before
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.object(K, "_windows_gfx12", lambda cfg: True), mock.patch.dict("os.environ", {}, clear=False):
            import os
            from serve import server
            os.environ.pop("STRATA_VERIFY_ASYNC_LAUNCH", None)
            os.environ.pop("STRATA_GFX12_DEFAULTS", None)
            self.assertNotIn("STRATA_VERIFY_ASYNC_LAUNCH", server.child_env(dict(CFG, env={"STRATA_GFX12_DEFAULTS": "0"})))        # the run config's env
            os.environ["STRATA_GFX12_DEFAULTS"] = "0"
            self.assertNotIn("STRATA_VERIFY_ASYNC_LAUNCH", server.child_env(dict(CFG)))                                           # the person's environment
            self.assertEqual(server.child_env(dict(CFG, env={"STRATA_VERIFY_ASYNC_LAUNCH": "1"})).get("STRATA_VERIFY_ASYNC_LAUNCH"), "1")   # a value named on its own still wins

    def test_nothing_else_is_touched(self):
        self.assertEqual(self.env(windows=False), {})                              # Linux
        self.assertEqual(self.env(gfx12=False), {})                                # an older Radeon, an NVIDIA card, a card that cannot be read
        self.assertEqual(self.env(cfg=dict(CFG, backend="cuda")), {})
        self.assertEqual(self.env(cfg=dict(CFG, backend="metal")), {})
        self.assertEqual(self.env(cfg={"arch": "qwen35moe", "backend": "hip", "args": []}), {})   # another model
        self.assertEqual(K.with_verify_async_env(None, {}, windows=True, gfx12=True, announce=False), {})

    def test_the_arch_test_wants_every_card_to_be_a_gfx12(self):
        for archs, want in ((["gfx1201"], True), (["gfx1200", "gfx1201"], True), (["gfx1100"], False), (["gfx1201", "gfx1100"], False), ([], False)):
            with mock.patch("strata_control.engine_component.hip_archs_present", lambda archs=archs: archs):
                self.assertEqual(K._windows_gfx12(CFG), want, archs)
        with mock.patch("strata_control.engine_component.hip_archs_present", side_effect=OSError):
            self.assertFalse(K._windows_gfx12(CFG))

    def test_child_env_carries_it(self):
        from serve import server
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.object(K, "_windows_gfx12", lambda cfg: True), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_VERIFY_ASYNC_LAUNCH", None)
            self.assertEqual(server.child_env(dict(CFG)).get("STRATA_VERIFY_ASYNC_LAUNCH"), "1")
            self.assertEqual(server.child_env(dict(CFG, env={"STRATA_VERIFY_ASYNC_LAUNCH": "0"})).get("STRATA_VERIFY_ASYNC_LAUNCH"), "0")
        with mock.patch.object(K, "_is_windows", lambda: False), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_VERIFY_ASYNC_LAUNCH", None)
            self.assertNotIn("STRATA_VERIFY_ASYNC_LAUNCH", server.child_env(dict(CFG)))


if __name__ == "__main__":
    unittest.main()
