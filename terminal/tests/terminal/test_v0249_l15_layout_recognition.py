"""L15 (v0.2.49) regression tests for local-file layout-only recognition (GG-01, GG-02, GG-09, GG-10, #12872)
and Qwen4 UD-IQ3_S install/launch parity (GG-06 / #12877), plus catalog-integrity assertions proving ZERO
unapproved public download entries were added."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import (  # noqa: E402
    custom_models,
    gguf_preflight,
    glimmer_family,
    glimmer_fit,
    model_scan,
    models,
    nemochonk_family,
    qwen4_family,
)
from tools import quantscope, strata_inspect  # noqa: E402


def _gguf_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_gguf(
    *,
    architecture: str | None = "qwen4exp",
    general_name: str | None = None,
    tokenizer: bool = True,
    block_count: int | None = None,
    expert_count: int | None = None,
    tensors: list[tuple[str, int, int, int]] | None = None,
) -> bytes:
    """Write a minimal valid GGUF v3 file.

    Each entry in `tensors` is `(name, n_elements, ggml_type, byte_len)`.
    """
    pairs: list[tuple[str, int, bytes]] = []
    if architecture is not None:
        pairs.append(("general.architecture", 8, _gguf_str(architecture)))
    if general_name is not None:
        pairs.append(("general.name", 8, _gguf_str(general_name)))
    if architecture and block_count is not None:
        pairs.append((f"{architecture}.block_count", 4, struct.pack("<I", int(block_count))))
    if architecture and expert_count is not None:
        pairs.append((f"{architecture}.expert_count", 4, struct.pack("<I", int(expert_count))))
    if tokenizer:
        pairs += [
            ("tokenizer.ggml.model", 8, _gguf_str("gpt2")),
            ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a")),
            ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a b")),
        ]
    if tensors is None:
        tensors = [("blk.0.ffn_gate_exps.weight", 256, 12, 144)]  # Q4_K
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)))
    for key, kind, val in pairs:
        header += _gguf_str(key) + struct.pack("<I", kind) + val
    offset = 0
    for name, n_elem, gtype, nbytes in tensors:
        header += _gguf_str(name) + struct.pack("<IQIQ", 1, n_elem, gtype, offset)
        offset += (nbytes + 31) & ~31
    pad = (-len(header)) % 32
    return bytes(header) + (b"\x00" * pad) + (b"\x00" * offset)


class TestLayoutRecognitionL15(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-l15-layout-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_catalog_has_zero_unapproved_download_rows(self):
        """GG-01, GG-02, GG-09, GG-10, #12872 MUST be strictly layout-only with zero new public download rows."""
        forbidden = ("ora", "3.1bpw", "2.5bpw", "uep1up", "davidau", "apus", "venus", "thinkingcap")
        for b in glimmer_family.ALL_BUILDS:
            low = b.lower()
            for bad in forbidden:
                self.assertNotIn(bad, low, f"Unexpected glimmer catalog build {b!r}")
        for b in nemochonk_family.ALL_BUILDS:
            low = b.lower()
            for bad in forbidden:
                self.assertNotIn(bad, low, f"Unexpected nemochonk catalog build {b!r}")
        for b in qwen4_family.GGUF_BUILDS:
            low = b.lower()
            for bad in forbidden:
                self.assertNotIn(bad, low, f"Unexpected qwen4 catalog build {b!r}")
        for src_name in ("glimmer-sources.json", "nemochonk-sources.json"):
            txt = (ROOT / "data" / src_name).read_text(encoding="utf-8").lower()
            for bad in forbidden:
                self.assertNotIn(bad, txt, f"Unexpected source entry {bad!r} in {src_name}")

    def test_gg01_ora_glimmer_31bpw_and_25bpw_layout_only(self):
        """GG-01 (#12301): Local Ora Computing 3.1bpw / 2.5bpw Muse-Glimmer GGUFs recognize cleanly as custom Glimmer."""
        for fname, gname, size_gb in (
            ("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf", "Muse-Glimmer-1.5-30B-Ora-3.1bpw", 11.1),
            ("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf", "Muse-Glimmer-1.5-30B-Ora-2.5bpw", 9.4),
        ):
            with self.subTest(fname=fname):
                sub = self.root / fname.removesuffix(".gguf")
                sub.mkdir()
                f = sub / fname
                f.write_bytes(_make_gguf(architecture="muse-glimmer", general_name=gname, tensors=[("blk.0.attn_q.weight", 256, 8, 272)]))
                # Sibling DFlash drafter and mmproj should be treated as auxiliary, not a second model
                (sub / "dflash-muse-glimmer-1.5.gguf").write_bytes(b"aux-dflash")
                (sub / "mmproj-Muse-Glimmer-1.5-F16.gguf").write_bytes(
                    _make_gguf(architecture="clip", tokenizer=False, tensors=[("v.patch_embd.weight", 256, 1, 512)])
                )
                self.assertTrue(glimmer_family.is_glimmer_model_path(f))
                self.assertIn(glimmer_family.local_layout_build(f, int(size_gb * 1e9)), glimmer_family.ALL_BUILDS)

                plan = models.plan_import(str(f))
                self.assertEqual(plan["issues"], [])
                self.assertEqual(plan["file_set_status"], "plausible")
                self.assertTrue(plan["custom"])
                self.assertIn("mmproj-Muse-Glimmer-1.5-F16.gguf", plan["ignored_auxiliary_files"])
                cand = plan["candidate_selection"]
                self.assertEqual(cand["family"], "glimmer")
                self.assertIn(cand["model"], glimmer_family.ALL_BUILDS)
                self.assertEqual(custom_models.DISPLAY_FAMILY["glimmer"], "Meta Muse-Glimmer 1.5 30B")

                # 12 GB discrete card auto-enables DFlash-2 when compact local model_bytes <= 11.3 GiB
                p12 = glimmer_fit.plan(12.0, 32.0, build=cand["model"], model_bytes=int(size_gb * (1 << 30)))
                self.assertTrue(p12.use_dflash)

                scanned = model_scan.scan(sub)
                self.assertTrue(scanned["ok"])
                self.assertEqual(len(scanned["builds"]), 1)
                self.assertEqual(scanned["builds"][0]["family"], "glimmer")
                self.assertTrue(scanned["builds"][0]["can_start"])
                roles_found = {x["role"] for x in scanned["builds"][0]["files"]}
                self.assertIn("model", roles_found)
                self.assertTrue(bool(roles_found & {"mmproj", "vision"}))

    def test_gg02_uep1up_abliterated_glimmer_layout_only(self):
        """GG-02 (#11327 / #12116): Local abliterated/JA-EN Muse-Glimmer GGUFs recognize cleanly as custom Glimmer."""
        sub = self.root / "glimmer-abliterated"
        sub.mkdir()
        f = sub / "Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ2_XS.gguf"
        f.write_bytes(_make_gguf(architecture="muse-glimmer", general_name="Muse-Glimmer-1.5-JA-EN-Abliterated",
                                 tensors=[("blk.0.attn_q.weight", 256, 8, 272)]))
        plan = models.plan_import(str(f))
        self.assertEqual(plan["issues"], [])
        self.assertTrue(plan["custom"])
        self.assertEqual(plan["candidate_selection"]["family"], "glimmer")
        self.assertEqual(plan["candidate_selection"]["model"], "GSQ-RCO-IQ2_XS")

        scanned = model_scan.scan(sub)
        self.assertTrue(scanned["ok"])
        self.assertEqual(len(scanned["builds"]), 1)
        self.assertEqual(scanned["builds"][0]["family"], "glimmer")
        self.assertTrue(scanned["builds"][0]["can_start"])

    def test_gg09_davidau_nemochonk_gsqrco_layout_only_and_non_gsq_still_rejected(self):
        """GG-09 (#12696): Local DavidAU NemoChonk GSQ-RCO GGUFs recognize cleanly, while non-GSQ-RCO GGUFs stay rejected (#10327)."""
        for fname, expect_build in (
            ("NemoChonk-Nano-95B-A7B-Preview-NSFW-Uncensored-GSQ-RCO-IQ2_M.gguf", "GSQ-RCO-IQ3_XXS"),
            ("NemoChonk-Nano-95B-A7B-Preview-Brainstorm-GSQ-RCO-IQ2_XS.gguf", "GSQ-RCO-IQ2_XS"),
            ("NemoChonk-Nano-95B-A7B-Preview-GSQ_RCO-IQ2_XXS.gguf", "GSQ-RCO-IQ2_XXS"),
        ):
            with self.subTest(fname=fname):
                sub = self.root / fname.removesuffix(".gguf")
                sub.mkdir()
                f = sub / fname
                f.write_bytes(_make_gguf(architecture="nemochonk", general_name=fname.removesuffix(".gguf")))
                self.assertTrue(nemochonk_family.is_gsqrco_path(f))
                self.assertEqual(nemochonk_family.local_gsqrco_build(f), expect_build)

                plan = models.plan_import(str(f))
                self.assertEqual(plan["issues"], [])
                self.assertTrue(plan["custom"])
                self.assertEqual(plan["candidate_selection"]["family"], "nemochonk")
                self.assertEqual(plan["candidate_selection"]["model"], expect_build)

                scanned = model_scan.scan(sub)
                self.assertTrue(scanned["ok"])
                self.assertEqual(len(scanned["builds"]), 1)
                self.assertEqual(scanned["builds"][0]["family"], "nemochonk")
                self.assertTrue(scanned["builds"][0]["can_start"])

        # Non-GSQ-RCO community NemoChonk GGUF MUST still be rejected (#10327)
        bad_dir = self.root / "nemochonk-unsloth"
        bad_dir.mkdir()
        bad_f = bad_dir / "NemoChonk-Nano-95B-A7B-UD-Q4_K_XL.gguf"
        bad_f.write_bytes(_make_gguf(architecture="nemochonk"))
        bad_plan = models.plan_import(str(bad_f))
        self.assertIn("nemochonk_gguf_unsupported", bad_plan["issues"])
        self.assertIsNone(bad_plan["candidate_selection"])

    def test_gg10_apus_reflex_qwen36_layout_only(self):
        """GG-10 (#11492): APUS-Reflex-35B-A3B (`qwen35moe` + imatrix.gguf) routes to qwen36 without colliding with Qwen4."""
        sub = self.root / "apus"
        sub.mkdir()
        f = sub / "APUS-Reflex-35B-A3B-Q4_K_M.gguf"
        f.write_bytes(_make_gguf(architecture="qwen35moe", general_name="APUS-Reflex-35B-A3B",
                                 block_count=40, expert_count=256))
        (sub / "imatrix.gguf").write_bytes(b"aux-imatrix")
        plan = models.plan_import(str(f))
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["family"], "qwen36")
        scanned = model_scan.scan(sub)
        self.assertTrue(scanned["ok"])
        self.assertEqual(len(scanned["builds"]), 1)
        self.assertEqual(scanned["builds"][0]["family"], "qwen36")

    def test_gg10_agent_venus_35b_single_file_qwen4_layout_only(self):
        """GG-10 (#12451): bartowski Agent-Venus-35BA3B (single-file 41-block 256-expert qwen4exp) routes to qwen4-35b-a3b."""
        sub = self.root / "venus35"
        sub.mkdir()
        f = sub / "Agent-Venus-35BA3B-Q4_K_M.gguf"
        f.write_bytes(_make_gguf(architecture="qwen4exp", general_name="Agent-Venus-35BA3B",
                                 block_count=41, expert_count=256,
                                 tensors=[("blk.0.ffn_gate_exps.weight", 256, 12, 144)]))
        geom = gguf_preflight.arch_geometry(f)
        self.assertEqual(geom["block_count"], 41)
        self.assertEqual(geom["expert_count"], 256)

        plan = models.plan_import(str(f))
        self.assertEqual(plan["issues"], [])
        self.assertTrue(plan["custom"])
        cand = plan["candidate_selection"]
        self.assertEqual(cand["family"], "qwen4-35b-a3b")
        self.assertIn("--gguf-dir", cand["setup_args_hint"])
        self.assertEqual(cand["setup_args_hint"][-1], str(f))

    def test_12872_thinkingcap_qwen4_two_shard_finetune_layout_only(self):
        """#12872: bottlecapai/ThinkingCap-Qwen4-35B-A3B (2-shard IQ4_XS + PLE shard 2) registers cleanly as qwen4-35b-a3b."""
        import setup as strata_setup

        sub = self.root / "ThinkingCap" / "IQ4_XS"
        sub.mkdir(parents=True)
        s1 = sub / "ThinkingCap-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf"
        s2 = sub / "ThinkingCap-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf"
        # IQ4_XS is ggml_type=23 (256 elems -> 136 bytes)
        s1.write_bytes(_make_gguf(architecture="qwen4exp", general_name="ThinkingCap-Qwen4-35B-A3B",
                                  block_count=41, expert_count=256,
                                  tensors=[("blk.0.ffn_gate_exps.weight", 256, 23, 136)]))
        s2.write_bytes(_make_gguf(architecture=None, tokenizer=False,
                                  tensors=[("per_layer_token_embd.weight", 256, 20, 144)]))

        plan = models.plan_import(str(sub))
        self.assertEqual(plan["issues"], [])
        self.assertTrue(plan["custom"])
        cand = plan["candidate_selection"]
        self.assertEqual(cand["family"], "qwen4-35b-a3b")
        self.assertEqual(cand["model"], "UD-IQ4_XS")

        # setup.qwen4_gguf_own_file and own_file_map pair custom shard 2 cleanly
        self.assertEqual(strata_setup.qwen4_gguf_own_file("shard2", sub, "UD-IQ4_XS"), s2)
        ns = SimpleNamespace(gguf_file=[f"shard1={s1}"], gguf_dir=str(sub))
        mapped = strata_setup.own_file_map(ns)
        self.assertEqual(mapped.get("shard1"), s1)
        self.assertEqual(mapped.get("shard2"), s2)

    def test_gg10_agent_venus_125b_flash_next_and_nvfp4_inspect(self):
        """GG-10 (#11873): 49-block 512-expert Agent-Venus-125BA6B (with NVFP4 + .scale) routes to Flash-Next, never q4_lite."""
        sub = self.root / "venus125"
        sub.mkdir()
        f = sub / "Agent-Venus-125BA6B-NVFP4.gguf"
        f.write_bytes(_make_gguf(
            architecture="qwen4exp",
            general_name="Agent-Venus-125BA6B",
            block_count=49,
            expert_count=512,
            tensors=[
                ("blk.0.ffn_gate_exps.weight", 256, 40, 144),
                ("blk.0.ffn_gate_exps.weight.scale", 16, 0, 64),
            ],
        ))
        self.assertEqual(quantscope.GGML_TYPES[40], "NVFP4")
        self.assertEqual(quantscope.GGML_TYPES[41], "Q1_0")
        self.assertEqual(quantscope.GGML_TYPES[43], "F8_E4M3")

        plan = models.plan_import(str(f))
        self.assertEqual(plan["issues"], [])
        self.assertTrue(plan["custom"])
        cand = plan["candidate_selection"]
        self.assertIn(cand["family"], ("unsloth", "qwen"))
        self.assertNotEqual(cand["family"], "qwen4-35b-a3b")

        fp = strata_inspect.fingerprint("qwen4exp", [
            {"name": "blk.0.ffn_gate_exps.weight", "type": "NVFP4", "elements": 256, "bytes": 144},
            {"name": "blk.0.ffn_gate_exps.weight.scale", "type": "F32", "elements": 16, "bytes": 64},
        ])
        fp_table = strata_inspect.load_fingerprints()
        kind, msg = strata_inspect.verdict(fp, fp_table)
        self.assertEqual(kind, "untested")
        self.assertNotIn("Stored differently", msg)

    def test_12877_qwen4_ud_iq3_s_full_install_and_catalog_parity(self):
        """#12877 / GG-06: UD-IQ3_S is in GGUF_BUILDS, menu=True in qwen4-builds.json with pinned 18,365,120,608-byte hash, and accepted by setup CLI."""
        import setup as strata_setup

        self.assertIn("UD-IQ3_S", qwen4_family.GGUF_BUILDS)
        self.assertTrue(qwen4_family.GGUF_QUANTS["UD-IQ3_S"]["menu"])
        self.assertEqual(qwen4_family.GGUF_QUANTS["UD-IQ3_S"]["shard1"][1], 18_365_120_608)
        self.assertEqual(
            qwen4_family.GGUF_QUANTS["UD-IQ3_S"]["shard1"][2],
            "2a4b83f05d1f335012f9dc1368c8ddfc7ab409d4a00361c6fe8931e075be80bf",
        )

        data = json.loads((ROOT / "data" / "qwen4-builds.json").read_text(encoding="utf-8"))
        row = next(b for b in data["builds"] if b["build"] == "UD-IQ3_S")
        self.assertTrue(row["menu"])
        self.assertEqual(row["shard1_bytes"], 18_365_120_608)
        self.assertEqual(row["shard1_sha256"], "2a4b83f05d1f335012f9dc1368c8ddfc7ab409d4a00361c6fe8931e075be80bf")

        # setup.py parser accepts --family qwen4-35b-a3b --model UD-IQ3_S without SystemExit(2)
        import subprocess
        out = subprocess.run(
            [sys.executable, str(ROOT / "setup.py"), "--family", "qwen4-35b-a3b", "--model", "UD-IQ3_S", "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("UD-IQ3_S", strata_setup.QWEN4_FAMILIES[qwen4_family.FAMILY]["models"])


if __name__ == "__main__":
    unittest.main()
