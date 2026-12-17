"""0.2.32, the owner's "Auto-repair on Load": a Qwen4 .strata tier on the main `strata` engine whose draft layer (MTP) is missing while Drafting Auto means the MTP on this card
is repaired at its next Load (the app) or start (the Terminal): Control says so (strata_control/qwen4_mtp_repair.needed, `strata drafting plan`: mtp_needed / mtp_repair / mtp_gb),
the app and the Terminal run setup again with Drafting still Auto (setup's qwen4_main_repairs_drafter fetches, checks, converts and writes the keys), and the start then passes --mtp.

    python -m pytest tools/test_qwen4_mtp_repair_load.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from serve import qwen4_kind as K  # noqa: E402
from strata_cli import drafting_cmd  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_control import qwen4_family as F, qwen4_mtp_repair as Q  # noqa: E402

BIG = 24.0          # GiB: a card where Auto means the MTP for Compact (qwen4_fit.mtp_auto_on)


def main_config(root: Path, build: str = "Compact", **extra) -> dict:
    """A saved run config of a .strata tier converted for the main `strata` engine (as setup's install_qwen4_main writes it), without the draft-layer keys."""
    d = root / "models" / F.FAMILY / F.MAIN_SUBDIR / build.lower()
    (d / "pack").mkdir(parents=True, exist_ok=True)
    gguf = d / (build + ".gguf")
    gguf.write_bytes(b"x")
    cfg = {"exe": str(root / "engine" / "strata"), "model_name": F.model_key(build), "arch": F.ARCH, "drafting": "off",
           "args": ["--pack", str(d / "pack"), "--native", str(gguf), "--kv-grow", "--spec", "2"]}
    cfg.update(extra)
    return cfg


def converted_layer(root: Path) -> Path:
    """The main route's converted draft layer (<rt>/dense.bin, dense.txt, experts.txt naming the .strata it reads)."""
    rt = root / "models" / F.FAMILY / F.MAIN_SUBDIR / "compact" / "mtp" / "rt"
    rt.mkdir(parents=True, exist_ok=True)
    src = root / "models" / F.FAMILY / F.MTP_FILE
    src.write_bytes(b"mtp")
    (rt / "dense.bin").write_bytes(b"d")
    (rt / "dense.txt").write_text("dense\n", encoding="utf-8")
    (rt / "experts.txt").write_text(f"strata_file {src}\n", encoding="utf-8")
    return rt


class Needed(unittest.TestCase):
    def test_the_main_route_with_auto_and_no_layer_on_a_card_where_auto_means_the_mtp(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = main_config(Path(d))
            self.assertTrue(F.is_main_converted_config(cfg))
            self.assertTrue(Q.needed(cfg, vram_gib=BIG))
            self.assertTrue(Q.needed({**cfg, "backend": "sycl"}, vram_gib=BIG))                  # Intel Arc Compact on a 24 GB card: Auto means the MTP there too
            self.assertTrue(Q.needed({**cfg, F.MTP_CONFIG_KEY: str(Path(d) / "gone")}, vram_gib=BIG))   # the key names a layer that is not there any more

    def test_each_condition_alone_says_no(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = main_config(root)
            rt = converted_layer(root)
            cases = {
                "off (the app's switch)": {**cfg, "mtp": False},
                "on (forced)": {**cfg, "mtp": True},
                "the mode word on": {**cfg, F.MTP_MODE_KEY: "on"},
                "DFlash2 chosen": {**cfg, "drafting": "dflash2"},
                "the layer is here": {**cfg, F.MTP_CONFIG_KEY: str(rt)},
                "the person's own files": {**cfg, "own_gguf_dir": str(root)},
                "a GGUF build": {**cfg, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", str(root / "trunk40.gguf")]},
                "another model": {"exe": "strata", "model_name": "qwen3.8-flash-next", "args": []},
                "not a config": None,
            }
            for why, c in cases.items():
                self.assertFalse(Q.needed(c, vram_gib=BIG), why)
            self.assertFalse(Q.needed(cfg, vram_gib=4.0), "a card under 6 GB: Auto means no MTP")
            self.assertTrue(Q.needed(cfg, vram_gib=None), "an unknown card on CUDA / HIP: Auto keeps the MTP (qwen4_fit.mtp_auto_on), so it is repaired too")
            self.assertFalse(Q.needed({**cfg, "backend": "sycl"}, vram_gib=None), "Intel Arc's own rule: unknown memory stays plain")
            self.assertFalse(Q.needed(main_config(root, "Ultra"), vram_gib=BIG), "Ultra on a 24 GB card: Auto is plain there")
            self.assertTrue(Q.needed(main_config(root, "Ultra"), vram_gib=48.0))
            self.assertFalse(Q.needed({**cfg, "backend": "sycl"}, vram_gib=16.0), "Intel Arc: Compact needs a card that holds it with the drafter")

    def test_a_mac_and_strata_q4_lite_are_repaired_too(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tier = root / "models" / F.FAMILY / "Qwen4-35B-A3B-Compact.strata"
            tier.parent.mkdir(parents=True)
            tier.write_bytes(b"t")
            mac = {"exe": "component:strata-q4-lite", "backend": "metal", "model_name": F.model_key("Compact"), "args": ["--native", str(root / "Compact.gguf"), "--spec", "2"]}
            self.assertEqual(Q.route_of(mac), "metal")
            self.assertTrue(Q.needed(mac, vram_gib=None), "a Mac is a unified pool: Auto means the MTP")
            self.assertFalse(Q.needed({**mac, "mtp": False}, vram_gib=None))
            amd = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "model_name": F.model_key("Compact"), "args": ["--model", str(tier)]}
            self.assertEqual(Q.route_of(amd), "q4lite")
            self.assertTrue(Q.needed(amd, vram_gib=BIG))
            self.assertFalse(Q.needed(amd, vram_gib=4.0))
            side = root / "models" / F.FAMILY / F.MTP_FILE
            side.write_bytes(b"m")
            self.assertFalse(Q.needed({**amd, F.MTP_CONFIG_KEY: str(side)}, vram_gib=BIG), "q4-lite's sidecar file is here")
            side.unlink()
            self.assertTrue(Q.needed({**amd, F.MTP_CONFIG_KEY: str(side)}, vram_gib=BIG), "the sidecar the config names is gone")

    def test_setup_repairs_on_every_route(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("qwen4_main_repairs_drafter(mtp_mode, own, vram_gib, True, model, \"metal\")"), 1)          # install_qwen4_metal
        self.assertEqual(src.count("qwen4_main_repairs_drafter(mtp_mode, own, vram_gib, unified, model, backend, (gpu or {}).get(\"name\"))"), 0)     # install_qwen4's strata-q4-lite install is gone (0.2.34)
        self.assertEqual(src.count("say(QWEN4_MTP_REPAIR_LINE.format("), 2)                                                     # main and Metal each say it (the q4-lite install is gone, 0.2.34)

    def test_the_size_is_the_pinned_file(self):
        self.assertAlmostEqual(Q.mtp_gb(), F.FILES[F.MTP_FILE][0] / 1e9)
        self.assertLess(Q.mtp_gb(), 1.0)
        self.assertIn("{gb:.2f}", Q.LOAD_LINE)


class DraftingPlan(unittest.TestCase):
    def test_the_plan_says_mtp_needed_and_the_layer_s_own_size(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4.json"
            path.write_text(json.dumps(main_config(Path(d))), encoding="utf-8")
            a = SimpleNamespace(config=str(path))
            self.assertTrue(drafting_cmd._qwen4_mtp_repair(a, {"vram_mib": BIG * 1024}))
            self.assertFalse(drafting_cmd._qwen4_mtp_repair(a, {"vram_mib": 4 * 1024}))
            self.assertFalse(drafting_cmd._qwen4_mtp_repair(SimpleNamespace(config=None), {"vram_mib": BIG * 1024}))
            self.assertEqual(drafting_cmd._qwen4_mtp_gb(), round(F.FILES[F.MTP_FILE][0] / 1e9, 2))

    def test_the_plan_wiring(self):
        src = (HERE.parent / "strata_cli" / "drafting_cmd.py").read_text(encoding="utf-8")
        self.assertIn("mtp_needed = q4_repair if is_q4 else (", src)
        self.assertIn('"mtp_repair": q4_repair', src)
        self.assertIn("(_qwen4_mtp_gb(a) if q4_repair else MTP_FETCH_GB) if mtp_needed else 0.0", src)      # 0 GB when the file is already here (test_qwen4_mtp_key_repair.py)


class TerminalStart(unittest.TestCase):
    def fake(self, ensure):
        said = []
        me = SimpleNamespace(drafting_inputs=lambda cfg: {"backend": "cuda", "archs": ["sm_86"]}, ensure_model=ensure,
                             emit=lambda kind, text, pct, **kw: said.append((text, kw.get("level"))))
        return me, said

    def test_a_missing_layer_runs_setup_again_with_auto_and_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "strata-qwen4.json"
            base.write_text(json.dumps(main_config(root)), encoding="utf-8")
            fixed = root / "strata-qwen4-fixed.json"
            fixed.write_text(json.dumps(main_config(root, **{F.MTP_CONFIG_KEY: str(converted_layer(root)), F.MTP_MODE_KEY: "auto"})), encoding="utf-8")
            seen = {}

            def ensure():
                seen["flag"] = getattr(me, "_qwen4_mtp_repair", None)
                return fixed
            me, said = self.fake(ensure)
            with mock.patch("strata_control.drafting.card_vram_mib", return_value=BIG * 1024):
                got = R.Runner.repair_qwen4_mtp(me, base)
            self.assertEqual(got, fixed)
            self.assertTrue(seen["flag"], "setup ran with the repair flag (ensure_model then does not skip the installed model)")
            self.assertFalse(me._qwen4_mtp_repair)
            self.assertEqual(said, [(Q.LOAD_LINE.format(gb=Q.mtp_gb()), None)])

    def test_offline_or_an_error_starts_without_it_and_one_line_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "strata-qwen4.json"
            base.write_text(json.dumps(main_config(root)), encoding="utf-8")

            def ensure():
                raise R.LaunchError("no connection", "", 1)
            me, said = self.fake(ensure)
            with mock.patch("strata_control.drafting.card_vram_mib", return_value=BIG * 1024):
                self.assertEqual(R.Runner.repair_qwen4_mtp(me, base), base)
            self.assertEqual(said[-1], (Q.FAILED_LINE, "warn"))

    def test_a_first_pass_that_leaves_the_layer_out_is_followed_by_a_second_before_the_start_goes_on_without(self):
        """QA0234 LNX-11 (fresh install, first start): the first repair pass wrote a config without the layer although MTP.strata was on the disk; the next launch's pass built it. One more pass."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "strata-qwen4.json"
            base.write_text(json.dumps(main_config(root)), encoding="utf-8")
            without = root / "strata-qwen4-1.json"
            without.write_text(json.dumps(main_config(root)), encoding="utf-8")
            fixed = root / "strata-qwen4-2.json"
            fixed.write_text(json.dumps(main_config(root, **{F.MTP_CONFIG_KEY: str(converted_layer(root)), F.MTP_MODE_KEY: "auto"})), encoding="utf-8")
            passes = [without, fixed]
            me, said = self.fake(lambda: passes.pop(0))
            with mock.patch("strata_control.drafting.card_vram_mib", return_value=BIG * 1024):
                got = R.Runner.repair_qwen4_mtp(me, base)
            self.assertEqual(got, fixed)
            self.assertEqual(passes, [])
            self.assertNotIn((Q.FAILED_LINE, "warn"), said, "the layer came with the second pass: no 'could not be downloaded'")

    def test_two_passes_without_the_layer_say_so_once_and_go_on(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "strata-qwen4.json"
            base.write_text(json.dumps(main_config(root)), encoding="utf-8")
            calls = []
            me, said = self.fake(lambda: (calls.append(1), base)[1])
            with mock.patch("strata_control.drafting.card_vram_mib", return_value=BIG * 1024):
                self.assertEqual(R.Runner.repair_qwen4_mtp(me, base), base)
            self.assertEqual(len(calls), 2)
            self.assertEqual([s for s in said if s == (Q.FAILED_LINE, "warn")], [(Q.FAILED_LINE, "warn")])
            self.assertFalse(me._qwen4_mtp_repair)

    def test_nothing_runs_when_it_is_not_needed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = root / "strata-qwen4.json"
            base.write_text(json.dumps(main_config(root, mtp=False)), encoding="utf-8")
            me, said = self.fake(lambda: self.fail("setup must not run"))
            with mock.patch("strata_control.drafting.card_vram_mib", return_value=BIG * 1024):
                self.assertEqual(R.Runner.repair_qwen4_mtp(me, base), base)
            self.assertEqual(said, [])

    def test_the_start_calls_it_for_qwen4_and_setup_does_not_skip_the_model(self):
        src = (HERE.parent / "strata_cli" / "launch" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("return self.repair_qwen4_mtp(base_path) if self.is_qwen4() else base_path", src)
        flat = " ".join(src.split())                                   # the condition may wrap over lines (#9303 split it)
        self.assertIn('and not getattr(self, "_layer_fetch", False) and not getattr(self, "_qwen4_mtp_repair", False)', flat)


class RepairedStart(unittest.TestCase):
    def test_a_repaired_config_starts_the_engine_with_the_draft_layer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            before = main_config(root)
            out = K.extra_args(before, list(before["args"]), None, announce=False)
            self.assertNotIn("--mtp", out)                                                     # 0.2.31's fresh install: no key, no drafting
            rt = converted_layer(root)
            after = {**before, F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto", F.MTP_SPEC_CONFIG_KEY: 2}       # what setup writes once the layer is here
            self.assertFalse(Q.needed(after, vram_gib=BIG))
            with contextlib.redirect_stdout(io.StringIO()):
                out = K.extra_args(after, list(after["args"]), None, announce=True)
            self.assertIn("--mtp", out)
            self.assertEqual(out[out.index("--mtp") + 1], str(rt))
            self.assertIn("--spec", out)


if __name__ == "__main__":
    unittest.main()
