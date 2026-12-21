"""0.2.32 QA (Vast RTX 5080 16 GB, Linux): a fresh public 0.2.31 install of Qwen4-35B-A3B Compact on the main route, then the 0.2.32 update, loaded with Drafting Auto, never repaired its missing
draft layer.  Two causes, both on the app's side (app/host/tests/mtp-repair-0232.test.mjs): the app's draftPlan asks Control nothing for a Qwen4 model whose drafter is not DFlash2, and the
Models screen's Load carries values.drafting 'auto'.  This file pins Control's half with the run config exactly as 0.2.31's install_qwen4_main wrote it ("drafting": "off" = DFlash2's word,
no "backend" key on CUDA, no qwen4_mtp keys, the MTP file absent): `strata drafting plan --mode auto` says mtp_needed and mtp_repair with the layer's size.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from strata_cli import drafting_cmd  # noqa: E402
from strata_control import drafting, qwen4_family as F, qwen4_mtp_repair as Q  # noqa: E402


def config_0231(root: Path, build: str = "Compact") -> dict:
    """The run config 0.2.31's install_qwen4_main wrote on CUDA when the draft layer was not fetched (its main_engine_args, without --mtp: --spec 2)."""
    d = root / "data" / "models" / F.FAMILY / F.MAIN_SUBDIR / build.lower()
    (d / "pack" / "tokenizer").mkdir(parents=True, exist_ok=True)
    gguf = d / f"Qwen4-35B-A3B-{build}.gguf"
    gguf.write_bytes(b"x")
    ple = root / "data" / "models" / F.FAMILY / "Qwen4-35B-A3B-PLE-Q8_0.gguf"
    ple.write_bytes(b"p")
    args = ["--pack", str(d / "pack"), "--native", str(gguf), "--native-dense-gguf", str(gguf), "--ple-gguf", str(ple), "--expert-profile", str(d / "profile.bin"),
            "--ple-io", "direct", "--expert-cache", "auto", "--kv-grow", "--prefill", "4096", "--kv", "int8", "--spec", "2", "--max-context", "131072"]
    return {"exe": str(root / "engine" / "strata"), "args": args, "cwd": str(root), "tokenizer": str(d / "pack" / "tokenizer"), "model_name": F.model_key(build), "arch": F.ARCH,
            "log": str(root / "strata-qwen4-35b-a3b-compact.log"), "lib_dirs": [], "port": 8080, "drafting": "off", "env": {"STRATA_PREFILL_CPU_SHARE": "auto"},
            "effort": "high", "thinking": "on"}


class TheConfig0231(unittest.TestCase):
    def test_it_is_a_main_route_tier_with_drafting_auto_and_no_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config_0231(Path(tmp))
            self.assertEqual(Q.route_of(cfg), "main")
            self.assertTrue(Q.drafting_auto(cfg), '"drafting": "off" is DFlash2\'s word: the draft layer is Auto')
            self.assertFalse(Q.layer_present(cfg))
            for vram in (15.9, 16.0, None):                     # the 5080's memory, and a card whose memory is not read (CUDA: Auto keeps the MTP)
                self.assertTrue(Q.needed(cfg, vram_gib=vram), vram)

    def test_the_plan_with_mode_auto_says_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "strata-qwen4-35b-a3b-compact.json"
            cfg_file.write_text(json.dumps(config_0231(root)), encoding="utf-8")
            for vram_mib in (16303.0, None):
                with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])), mock.patch.object(drafting, "card_vram_mib", return_value=vram_mib), \
                        mock.patch("sys.stdout.write") as out:
                    buf: list[str] = []
                    out.side_effect = buf.append
                    rc = drafting_cmd.run(SimpleNamespace(drafting_command="plan", data_dir=str(root / "data"), config=str(cfg_file), family=None, model=None, mode="auto",
                                                          no_split=False, engines_unloading=False, output="json"))
                self.assertEqual(rc, 0)
                plan = json.loads("".join(buf))
                self.assertTrue(plan["mtp_repair"], (vram_mib, plan))
                self.assertTrue(plan["mtp_needed"], (vram_mib, plan))
                self.assertEqual(plan["mtp_gb"], round(F.FILES[F.MTP_FILE][0] / 1e9, 2))


if __name__ == "__main__":
    unittest.main()
