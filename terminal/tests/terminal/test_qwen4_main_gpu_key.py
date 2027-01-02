"""0.2.34 (BOXIA, RX 7900 XT + RX 6700 XT, Control 0.1.83): `strata install --model Compact --gpu 1` wrote the MAIN-route tier config without the
"gpu" key (the GGUF builds kept it).  The start then ran on card 0 (the RX 7900 XT) with the rx6000 engine and stopped: "GPU 0 (RX 7900 XT, gfx1100) is
not an architecture this Strata engine was compiled for".  With every AMD tier on main in 0.2.34 this hit every mixed-card AMD PC that picks a card;
on two NVIDIA cards the start silently used the other card.

The chosen card has to survive every path:
- the fresh install (setup.install_qwen4_main): the same card keys as the GGUF build (setup.qwen4_card_keys);
- the move to main on update / Load / `strata models move-to-main` / the launch's move (setup.qwen4_main_prepare_if_needed keeps every key it does not write);
- the start (serve/server.child_env: HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES from "gpu");
- the launch (strata_cli.launch.runner.installed_cards: a launch that names no card keeps the saved one).
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_cli.launch import runner  # noqa: E402


def ns(gpu=None, roles=None):
    a = SimpleNamespace(gpu=gpu)
    if roles is not None:
        a._roles = roles
    return a


RX7900 = {"index": 0, "name": "AMD Radeon RX 7900 XT", "arch": "gfx1100", "vram_gb": 20.0}
RX6700 = {"index": 1, "name": "AMD Radeon RX 6700 XT", "arch": "gfx1031", "vram_gb": 12.0}


class CardKeys(unittest.TestCase):
    """setup.qwen4_card_keys: one rule for the GGUF build and the .strata tiers."""

    def test_amd_two_cards_and_gpu_1(self):
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=1), {**RX6700, "count": 2}), {"gpu": 1, "gpus_asked": True})

    def test_nvidia_two_cards_and_gpu_1(self):
        card = {"index": 1, "name": "NVIDIA GeForce RTX 3090", "arch": "sm_86", "count": 2}
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=1), card), {"gpu": 1, "gpus_asked": True})

    def test_two_cards_without_gpu_records_the_card_setup_used(self):
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=None), {**RX7900, "count": 2}), {"gpu": 0, "gpus_asked": True})

    def test_one_card_named_or_not(self):
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=None), {**RX7900, "count": 1}), {})
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=0), {**RX7900, "count": 1}), {"gpu": 0, "gpus_asked": True})
        self.assertEqual(setup.qwen4_card_keys(ns(gpu=None), {"index": 0}), {})               # no count: one card

    def test_roles_mirror_the_cards_step(self):
        from strata_control import gpu_roles as GR
        with mock.patch.object(GR, "parse_saved", return_value={1: "main", 0: "off"}), \
                mock.patch.object(GR, "mirror", return_value={"gpu": 1, "gpu_roles": {"1": "main", "0": "off"}}) as mirror:
            got = setup.qwen4_card_keys(ns(gpu=1, roles={"1": "main", "0": "off"}), {**RX6700, "count": 2})
        self.assertEqual(got, {"gpu": 1, "gpu_roles": {"1": "main", "0": "off"}, "gpus_asked": True})
        self.assertEqual(mirror.call_count, 1)


class BothInstallsWriteThem(unittest.TestCase):
    """The main-route install and the GGUF install both put the card keys into the config before it is written."""

    def body(self, name):
        src = (TERMINAL / "setup.py").read_text(encoding="utf-8")
        start = src.index(f"\ndef {name}(")
        end = src.index("\ndef ", start + 10)
        return src[start:end]

    def test_multi_gpu_gpus_writes_list_as_given_and_layer_split(self):
        self.assertEqual(
            setup.qwen4_card_keys(ns(gpu=0), {**RX7900, "count": 2}, multi=[0, 1]),
            {"gpu": [0, 1], "gpu_order": "as_given", "gpus_asked": True, "layer_split": "auto"},
        )
        self.assertEqual(
            setup.qwen4_card_keys(ns(gpu=1), {**RX6700, "count": 2}, multi=[1, 0]),
            {"gpu": [1, 0], "gpu_order": "as_given", "gpus_asked": True, "layer_split": "auto"},
        )

    def test_carry_over_drops_stale_card_block_keys(self):
        old = {"exe": "x", "args": [], "gpu": [0, 1], "gpu_roles": {"0": "helper", "1": "main"},
               "gpu_order": "as_given", "gpu_cards": {"0": "A", "1": "B"}, "gpu_none": False, "hip_ordinal": 1, "sampling": {"temperature": 0.6}}
        new = {"exe": "x", "args": [], "gpu": 1, "gpus_asked": True}
        setup.carry_over(old, new)
        self.assertEqual(new["gpu"], 1)
        self.assertEqual(new["sampling"], {"temperature": 0.6})
        for stale in ("gpu_roles", "gpu_order", "gpu_cards", "gpu_none", "hip_ordinal"):
            self.assertNotIn(stale, new)

    def test_the_main_route_install(self):
        body = self.body("install_qwen4_main")
        self.assertEqual(body.count("cfg.update(qwen4_card_keys(a, gpu, multi=multi))"), 1)
        self.assertLess(body.index("cfg.update(qwen4_card_keys(a, gpu, multi=multi))"), body.index("write_qwen4_setup_config(a, tag, cfg"))
        self.assertLess(body.index("qwen4_engine_result(a, gpu, hip, amd, cuda_tk)"), body.index("cfg.update(qwen4_card_keys(a, gpu, multi=multi))"))

    def test_the_gguf_install(self):
        body = self.body("install_qwen4_gguf")
        self.assertEqual(body.count("cfg.update(qwen4_card_keys(a, gpu, multi=multi))"), 1)
        self.assertLess(body.index("cfg.update(qwen4_card_keys(a, gpu, multi=multi))"), body.index("write_qwen4_setup_config(a, tag, cfg"))
        self.assertNotIn('cfg["gpu"] = gpu["index"]', body)                                     # one rule, not two copies


class TheMoveKeepsTheCard(unittest.TestCase):
    """A saved strata-q4-lite config (0.2.33 wrote "gpu" + "gpus_asked" for it) moved to main by update / Load / move-to-main / launch keeps its card."""

    def convert(self, extra, backend="cuda"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata, ple, mtp = (root / n for n in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata"))
            for p in (strata, ple, mtp):
                p.write_bytes(b"x")
            tdir = root / "tok"
            tdir.mkdir()
            tok = {}
            for name in F.TOKENIZER_FILES:
                (tdir / name).write_text("{}", encoding="utf-8")
                tok[name] = tdir / name

            def fake_run(cmd, cwd=None, env=None, check=True, quiet=False):
                tool = Path(cmd[1]).name
                out = Path(cmd[cmd.index("--out") + 1]) if "--out" in cmd else None
                if tool == "qwen4_strata_to_gguf.py":
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"GGUF")
                elif tool == "iq_pack.py":
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("# v4\n", encoding="utf-8")
                elif tool == "qwen4_strata_pack_fix.py":
                    (Path(cmd[2]) / "native_experts.txt").write_text("# strata native experts v6 (n_expert 256)\n", encoding="utf-8")
                elif tool == "qwen4_mtp_strata_rt.py":
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"d")
                    (out / "dense.txt").write_text("t f32 1 1 0 4\n", encoding="utf-8")
                    (out / "experts.txt").write_text(f"format q4s\nstrata_file {mtp}\n", encoding="utf-8")
            old = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": backend,
                   "args": ["--model", str(strata), "--ple-gguf", str(ple), "--max-ctx", "131072", "--kv", "int8"],
                   F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto", **extra}
            with mock.patch.object(setup, "run", side_effect=fake_run), mock.patch.object(setup, "qwen4_ensure_zstd"):
                out = setup.qwen4_main_prepare_if_needed(old, tok=tok, free_bytes=50_000_000_000, env={F.QWEN4_ON_MAIN_ENV: "1"})
            self.assertIsNot(out, old, "the conversion ran")
            self.assertTrue(F.is_main_converted_config(out))
            return out

    def test_one_card(self):
        out = self.convert({"gpu": 1, "gpus_asked": True})
        self.assertEqual((out.get("gpu"), out.get("gpus_asked")), (1, True))

    def test_a_card_list_and_who_chose_it(self):
        out = self.convert({"gpu": [1, 0], "gpus_asked": True, "gpus_by": "person", "layer_split": "auto"})
        self.assertEqual((out.get("gpu"), out.get("gpus_asked"), out.get("gpus_by"), out.get("layer_split")), ([1, 0], True, "person", "auto"))

    def test_no_card_stays_no_card(self):
        out = self.convert({})
        self.assertNotIn("gpu", out)
        self.assertNotIn("gpus_asked", out)


class TheStartUsesIt(unittest.TestCase):
    """serve: the main-route tier config's "gpu" is the card the engine sees (it was card 0 for every start)."""

    def cfg(self, backend, gpu):
        c = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "args": ["--native", "/m/main/compact/trunk.gguf"],
             "gpu": gpu, "gpus_asked": True}
        if backend != "cuda":
            c["backend"] = backend
        return c

    def test_amd(self):
        env = server.child_env(self.cfg("hip", 1))
        self.assertEqual(env.get("HIP_VISIBLE_DEVICES"), "1")

    def test_nvidia(self):
        with mock.patch.object(server, "ordered_gpus", side_effect=lambda cfg, *a, **k: server.gpu_list(cfg)):
            env = server.child_env(self.cfg("cuda", 1))
        self.assertEqual((env.get("CUDA_VISIBLE_DEVICES"), env.get("CUDA_DEVICE_ORDER")), ("1", "PCI_BUS_ID"))


class TheLaunchKeepsIt(unittest.TestCase):
    """`strata launch` that names no card keeps the card the main-route tier was installed for."""

    def test_installed_cards(self):
        cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "hip", "gpu": 1, "gpus_asked": True}
        self.assertEqual(runner.installed_cards(cfg), [1])
        self.assertIsNone(runner.installed_cards({k: v for k, v in cfg.items() if k not in ("gpu", "gpus_asked")}))   # the 0.2.33 main config: nothing kept


if __name__ == "__main__":
    unittest.main()
