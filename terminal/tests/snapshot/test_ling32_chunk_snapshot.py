"""The chunk and regrow rules of the Ling-3.2-Air launcher for the NVIDIA cards the machine-class snapshot does not cover (its Ling goldens only record what the host hands to Control, not the engine
arguments the launcher's plan writes): for every row below, what setup writes (`setup.ling32_engine_args`: the app's install and the Terminal's setup) and what the Terminal's own config writer
writes (`strata_cli.launch.adopt.plan`), as the engine's flags after `--ctx`.  Own golden file (golden_ling32_chunk/chunk_rows.json); a change of the plan's chunk, of `--regrow` or of the tier
the plan predicts shows up here as a diff.

Rows: the cards of the 8, 12 and 16 GB classes with the RAM that makes tier B or C, on Linux and on Windows (the engine's pin cap there is half of the system RAM).
Nothing real is used: no GPU, no model file, no engine.  Write the golden file after an intended change with STRATA_SNAPSHOT_UPDATE=1 and review the diff."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLDEN = Path(__file__).resolve().parent / "golden_ling32_chunk" / "chunk_rows.json"
UPDATE = os.environ.get("STRATA_SNAPSHOT_UPDATE") == "1"

#: key -> (what it is, the card's own size in GiB as the hardware report gives it, system RAM in GiB, Windows?)
ROWS = {
    "nv_12gb_win_tier_c_64gb": ("RTX 5070 / 3060 12 GB, Windows, 64 GB RAM (the owner's PC)", 11.95, 64.0, True),
    "nv_12gb_linux_tier_b_128gb": ("12 GB card, Linux, 128 GB RAM", 11.95, 128.0, False),
    "nv_12gb_linux_tier_c_64gb": ("12 GB card, Linux, 64 GB RAM", 11.95, 64.0, False),
    "nv_12gb_win_tier_b_192gb": ("12 GB card, Windows, 192 GB RAM", 11.95, 192.0, True),
    "nv_8gb_linux_tier_c_64gb": ("RTX 3060 Ti 8 GB, Linux, 64 GB RAM", 7.8, 64.0, False),
    "nv_8gb_win_tier_c_64gb": ("RTX 3060 Ti 8 GB, Windows, 64 GB RAM", 7.8, 64.0, True),
    "nv_16gb_win_tier_c_64gb": ("RTX 5070 Ti / A4000 16 GB, Windows, 64 GB RAM", 15.9, 64.0, True),
    "nv_16gb_linux_tier_c_64gb": ("16 GB card, Linux, 64 GB RAM", 15.9, 64.0, False),
}


def setup_row(card_gib: float, ram_gib: float, windows: bool) -> dict:
    import setup
    a = types.SimpleNamespace(tier=None, vram_budget_gib=None, ram_budget_gib=None, turbo_ssd=False, cpu_coexec=None)
    args, adv = setup.ling32_engine_args(a, round(card_gib * 0.93, 2), ram_gib, False, 32768, backend="cuda", card_gib=card_gib, pin_half=windows)
    return {"args": [str(x) for x in args], "tier": adv["tier"], "chunk": adv["plan"]["chunk"], "regrow_off": bool(adv["plan"].get("regrow_off"))}


def launch_row(card_gib: float, ram_gib: float, windows: bool) -> dict:
    from strata_cli.launch import adopt
    from strata_control import ling32_family
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        models = root / "models"
        models.mkdir()
        (models / ling32_family.MODEL_FILE).write_bytes(b"x")
        tok = root / "data" / "packs" / "ling-3.2-air-sq-96" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").write_text("{}")
        cfg, problems = adopt.plan(family="ling-3.2-air", model="SQ-96", model_dir=models, data_dir=root / "data", src=root, context=32768, kv=None, model_name="Ling",
                                   family_def={"name": "ling"}, log=root / "x.log", backend="cuda", vram_gb=card_gib, ram_gb=ram_gib, pin_half=windows, pack_name="ling-3.2-air-sq-96")
        if cfg is None:
            return {"problems": problems}
        args = [str(x) for x in cfg["args"]]
        return {"args": args[2:]}                                   # without --model <path>


def build_rows() -> dict:
    out = {}
    for key, (what, card, ram, windows) in ROWS.items():
        out[key] = {"what": what, "card_gib": card, "ram_gib": ram, "platform": "windows" if windows else "linux",
                    "setup": setup_row(card, ram, windows), "launch": launch_row(card, ram, windows)}
    return out


def dump(rows: dict) -> str:
    return json.dumps(rows, indent=1, sort_keys=True) + "\n"


class Ling32ChunkSnapshot(unittest.TestCase):
    maxDiff = None

    def test_the_rows_match_the_golden_file(self):
        got = dump(build_rows())
        if UPDATE:
            GOLDEN.parent.mkdir(parents=True, exist_ok=True)
            GOLDEN.write_text(got, encoding="utf-8", newline="\n")
        self.assertTrue(GOLDEN.is_file(), f"{GOLDEN} is missing: write it with STRATA_SNAPSHOT_UPDATE=1")
        self.assertEqual(got, GOLDEN.read_text(encoding="utf-8"))

    def test_setup_and_the_terminal_write_the_same_chunk_and_regrow(self):
        for key, row in build_rows().items():
            la = row["launch"]["args"]
            sa = row["setup"]["args"]
            self.assertEqual(la[la.index("--chunk") + 1], sa[sa.index("--chunk") + 1], key)
            self.assertEqual("--regrow" in la, "--regrow" in sa, key)


if __name__ == "__main__":
    unittest.main()
