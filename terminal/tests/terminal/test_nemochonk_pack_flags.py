"""The two flag sets of NemoChonk, keyed by the kind of model file: `pack` = ncx (nc-cuda's runtime for OUR `.strata` packs: `--model PACK --ctx N [--vision V --vision-mode cpu|gpu] [--dmtp5 FILE]
[--peer-device N] [--peer-pool] [--kv FORMAT]`; it plans tiers, KV and experts itself) and `gguf` = the PR #10138 engine (community GGUF / safetensors: --promote --elastic --kv --mtp* --mmproj ...).  A pack never gets the PR engine's
flags and a GGUF never gets ncx's."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N

NCX = {"--model", "--ctx", "--kv", "--vision", "--vision-mode", "--dmtp5", "--peer-device", "--peer-auto", "--peer-pool", "--vram-gib", "--vram-gib1", "--ram-gib", "--cpu-experts", "--prefix-cache", "--kv-resident", "--kv-grow", "--no-kv-grow"}      # ncx_main.cu: its serve options
PR_ONLY = {"--promote", "--elastic", "--mtp", "--mtp-depth", "--mtp-dir", "--mtp-gguf", "--mmproj", "--gpus", "--gpu-ids", "--peer-direct", "--lookup", "--expert-profile",
           "--vram-reserve-gb", "--cpu-threads", "--tier", "--max-running", "--kv-host", "--ep", "--tokenizer", "--script-filter", "--max-context"}


def card(i, gb):
    return {"index": i, "name": f"card{i}", "compute_cap": "8.6", "vram_gb": gb}


def draft_card(i, gb):
    return {"index": i, "name": "NVIDIA GeForce RTX 5090", "compute_cap": "12.0", "vram_gb": gb}


def flags_of(args):
    return {a for a in args if str(a).startswith("--")}


class Sets(unittest.TestCase):
    def test_the_sets_are_keyed_by_kind(self):
        self.assertIs(N.engine_flags(kind="gguf"), N.ENGINE_FLAGS)
        self.assertIs(N.engine_flags(kind="pack"), N.PACK_ENGINE_FLAGS)
        self.assertIs(N.engine_flags("C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata"), N.PACK_ENGINE_FLAGS)
        self.assertIs(N.engine_flags("C:/m/NemoChonk-Q4_K_M.gguf"), N.ENGINE_FLAGS)
        self.assertIs(N.engine_flags("C:/m/NemoChonk-Nano-95B-A7B-Preview"), N.ENGINE_FLAGS)
        self.assertEqual(set(N.ENGINE_FLAGS_BY_KIND), {"pack", "gguf"})
        self.assertLessEqual(set(N.PACK_ENGINE_FLAGS.values()), NCX)

    def test_pack_args_in_order(self):
        self.assertEqual(N.pack_args(65536), ["--ctx", "65536"])
        self.assertEqual(N.pack_args(8192, vision_path="/v", vision_device="cpu", dmtp5_path="/d", peer_device=1, vram_gib=20, ram_gib=48, cpu_experts=6),
                         ["--ctx", "8192", "--vision", "/v", "--vision-mode", "cpu", "--dmtp5", "/d", "--peer-device", "1", "--vram-gib", "20", "--ram-gib", "48", "--cpu-experts", "6"])


class PackStarts(unittest.TestCase):
    def test_every_machine_ultra_and_compact(self):
        for build in ("Ultra", "Compact"):
            for gb, ram, device in ((8.0, 32.0, "gpu"), (24.0, 64.0, "gpu"), (32.0, 64.0, "gpu"), (96.0, 128.0, "gpu")):
                for vision in (False, True):
                    for drafting in (False, True):
                        out = N.launch_plan(build, [draft_card(0, gb)], ram, dmtp5="on" if drafting else None, dmtp5_path="/m/D" if drafting else None, vision=vision, vision_path="/m/V" if vision else None)
                        a = out["args"]
                        tag = (build, gb, vision, drafting)
                        self.assertEqual(a[:2], ["--ctx", str(F.DEFAULT_CONTEXT)], tag)
                        self.assertLessEqual(flags_of(a), NCX, tag)
                        self.assertFalse(flags_of(a) & PR_ONLY, tag)
                        self.assertEqual("--vision" in a, vision, tag)
                        if vision:
                            self.assertEqual(a[a.index("--vision") + 1], "/m/V")
                            self.assertEqual(a[a.index("--vision-mode") + 1], device, tag)              # 0.2.36 policy: <40 GB discrete defaults CPU, 40 GB+ GPU
                        else:
                            self.assertNotIn("--vision-mode", a)
                        self.assertEqual("--dmtp5" in a, drafting, tag)
                        self.assertEqual(out["vision_device"], device if vision else None, tag)
                        self.assertEqual(out["engine"], "ncx")

    def test_the_persons_vision_mode_wins(self):
        out = N.launch_plan("Ultra", [card(0, 8)], 32.0, vision_path="/m/V", vision_device_choice="gpu")
        self.assertEqual(out["args"][out["args"].index("--vision-mode") + 1], "gpu")
        out = N.launch_plan("Ultra", [card(0, 48)], 64.0, vision_path="/m/V", vision_device_choice="cpu")
        self.assertEqual(out["args"][out["args"].index("--vision-mode") + 1], "cpu")

    def test_a_missing_shard_is_no_flag(self):
        out = N.launch_plan("Ultra", [draft_card(0, 24)], 64.0, dmtp5="on", vision=True)     # drafting asked for, pictures on, but neither file is on the disk
        self.assertEqual(out["args"], ["--ctx", str(F.DEFAULT_CONTEXT)])
        self.assertFalse(out["dmtp5"])
        self.assertTrue(out["dmtp5_planned"])

    def test_two_cards_name_the_peer(self):
        # Peer mode requires 100 % expert VRAM fit (tier == "vram") or hybrid with >= 36 GiB combined VRAM (#11405) on CUDA
        out = N.launch_plan("Compact", [card(0, 24), card(1, 24)], 64.0)
        self.assertEqual(out["args"], ["--ctx", str(F.DEFAULT_CONTEXT), "--peer-device", "1"])
        self.assertEqual(out["mode"], "split_pipeline")
        asym = N.launch_plan("Ultra", [{**card(0, 24), "compute_cap": "8.9"}, {**card(1, 32), "compute_cap": "12.0"}], 64.0)
        self.assertEqual(asym["args"][asym["args"].index("--peer-device") + 1], "0")           # the stronger card (index 1) leads, the other is the expert tier
        self.assertEqual(asym["mode"], "peer_direct")
        # 2x12 GB (2x3060) Compact stays single-GPU pool+RAM (#10329); 2x20 GB / 2x24 GB Ultra split via --peer-device (#11405)
        small_pair = N.launch_plan("Compact", [card(0, 12), card(1, 12)], 64.0)
        self.assertNotIn("--peer-device", small_pair["args"])
        self.assertEqual(small_pair["mode"], "single_gpu")
        ultra_pair = N.launch_plan("Ultra", [card(0, 24), card(1, 24)], 64.0)
        self.assertIn("--peer-device", ultra_pair["args"])
        ultra_3080 = N.launch_plan("Ultra", [card(0, 20), card(1, 20)], 64.0)
        self.assertIn("--peer-device", ultra_3080["args"])

    def test_saved_peer_follows_the_two_visible_cards_after_selection_changes(self):
        from serve import nemochonk_kind as K
        cfg = {"arch": "nemochonk", "exe": "component:strata-nemochonk",
               "args": ["--model", "/m/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "4096",
                        "--peer-device", "2", "--peer-pool"], "gpu": [2, 1]}
        args = K.engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--peer-device") + 1], "1")
        self.assertIn("--peer-pool", args)
        cfg["gpu"] = [1, 2]
        args = K.engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--peer-device") + 1], "1")
        cfg["gpu"] = [2]
        args = K.engine_args(cfg, announce=False)
        self.assertNotIn("--peer-device", args)
        self.assertNotIn("--peer-pool", args)
        self.assertEqual(cfg["args"][cfg["args"].index("--peer-device") + 1], "2")
        cfg["gpu"] = [2, 1]
        cfg["args"][1] = "/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf"
        args = K.engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--peer-device") + 1], "2")  # legacy engine keeps its own device numbering

    def test_a_vram_budget_is_ncxs_vram_gib(self):
        out = N.launch_plan("Ultra", [card(0, 24)], 64.0, vram_budget_gib=20.0, cpu_threads=6)
        self.assertEqual(out["args"], ["--ctx", str(F.DEFAULT_CONTEXT), "--vram-gib", "20", "--cpu-experts", "6"])

    def test_a_pack_run_config(self):
        cfg = F.build_run_config("C:/m/NemoChonk-Nano-95B-A7B-Compact.strata", "component:strata-nemochonk", [card(0, 24)], 64.0, ctx=32768)
        self.assertEqual(cfg["args"], ["--model", str(Path("C:/m/NemoChonk-Nano-95B-A7B-Compact.strata")), "--ctx", "32768"])
        self.assertEqual((cfg["arch"], cfg["exe"]), ("nemochonk", "component:strata-nemochonk"))


class GgufStarts(unittest.TestCase):
    def test_a_community_gguf_keeps_the_pr_engines_flags(self):
        gg = F.build_run_config("C:/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "component:strata-nemochonk", [card(0, 24)], 64.0, lookup=3, elastic=True, expert_profile="auto")
        a = gg["args"]
        self.assertEqual(a[:2], ["--model", str(Path("C:/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf"))])
        for flag in ("--gpus", "--gpu-ids", "--ctx", "--promote", "--mtp", "--elastic", "--lookup", "--expert-profile"):
            self.assertIn(flag, a)
        self.assertEqual(a[a.index("--elastic") + 1], "1")
        for flag in ("--vision", "--vision-mode", "--dmtp5"):
            self.assertNotIn(flag, a)                                   # ncx's words are never written to the PR engine

    def test_the_asymmetric_pair_of_the_pr_tests(self):
        plan = N.plan_nemochonk([{**card(0, 16), "compute_cap": "8.9"}, {**card(1, 16), "compute_cap": "12.0"}], ram_gb=95.0, ctx=8192, mtp=True)
        a = plan["args"]
        self.assertEqual((plan["mode"], a[a.index("--gpu-ids") + 1], a[a.index("--peer-device") + 1], a[a.index("--peer-direct") + 1], a[a.index("--mtp-depth") + 1]), ("peer_direct", "1", "0", "1", "2"))


if __name__ == "__main__":
    unittest.main()
