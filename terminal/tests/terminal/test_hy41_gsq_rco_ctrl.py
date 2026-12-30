"""Unit tests for Hy4.1-Flash GSQ-RCO own-file detection, BF16/IQ4_NL Engram validation,
--engram wiring across all 4 backends (CUDA, HIP, SYCL, Metal), Hy4.0 Shard-2 rejection,
staging-ready GSQ-RCO fit/schema, and public-catalog URL allowlist safety."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))

from serve import hy4_kind, server  # noqa: E402
from strata_cli.launch import cmd as launch_cmd  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_cli.launch.catalog import Computer  # noqa: E402
from strata_cli.launch.runner import Runner, apply_choices, read_config  # noqa: E402
from strata_control import (  # noqa: E402
    engine_component as ec,
    gguf_preflight,
    hy4_flash,
    hy4_gguf,
    model_delete,
    model_scan,
    models,
)
from tests.terminal.launch_support import Home, catalog  # noqa: E402
from tools import gguf_reader  # noqa: E402


def _gstr(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_gguf(
    kv_entries: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, tuple[int, ...], int]],
    *,
    alignment: int = 32,
) -> bytes:
    """Build a valid GGUF v3 binary whose header, tensor extents, and alignment pass gguf_preflight and GGUFFile."""
    kv_blob = bytearray()
    for key, vtype, payload in kv_entries:
        kv_blob += _gstr(key) + struct.pack("<I", vtype) + payload

    tensor_blob = bytearray()
    offset = 0
    for name, shape, tid in tensors:
        tname = gguf_reader.GGML_TYPES[tid]
        be, bb = gguf_reader.BLOCK_GEOMETRY[tname]
        elems = 1
        for d in shape:
            elems *= d
        nbytes = (elems // be) * bb
        tensor_blob += _gstr(name) + struct.pack("<I", len(shape))
        for d in shape:
            tensor_blob += struct.pack("<Q", d)
        tensor_blob += struct.pack("<IQ", tid, offset)
        offset = (offset + nbytes + alignment - 1) // alignment * alignment

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv_entries)) + bytes(kv_blob) + bytes(tensor_blob)
    pad = (-len(header)) % alignment
    return header + (b"\x00" * pad) + (b"\x00" * offset)


def _str_arr(items: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(items)) + b"".join(_gstr(x) for x in items)


def make_hy41_trunk(expert_types: tuple[int, ...] = (41, 16, 17, 22, 18)) -> bytes:
    """Build a synthetic single-file Hy4.1-Flash GGUF trunk (no split.count) with arbitrary expert quant types."""
    kv = [
        ("general.architecture", 8, _gstr("hy_v4_flash")),
        ("tokenizer.ggml.model", 8, _gstr("gpt2")),
        ("tokenizer.ggml.tokens", 9, _str_arr(["a", "b"])),
        ("tokenizer.ggml.merges", 9, _str_arr(["a b"])),
    ]
    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (256,), 8),
        ("output.weight", (256,), 21),  # IQ3_S
    ]
    for i, tid in enumerate(expert_types):
        tensors.append((f"blk.{i + 1}.ffn_gate_exps.weight", (256,), tid))
    return _make_gguf(kv, tensors)


def make_engram_gguf(type_id: int = 30, rows: int = 4) -> bytes:
    """Build a synthetic single-tensor Hy4.1 Engram GGUF (`per_layer_token_embd.weight`, [96, rows])."""
    kv = [("general.architecture", 8, _gstr("hy_v4_flash"))]
    tensors = [("per_layer_token_embd.weight", (96, rows), type_id)]
    return _make_gguf(kv, tensors)


def make_dfly_gguf(type_id: int = 8, *, arch: str = "hy_v4_flash_dfly21") -> bytes:
    """Build a synthetic Hy4.1 DFly drafter GGUF (`dfly-Q8_0.gguf` or `dfly-BF16.gguf`)."""
    kv = [
        ("general.architecture", 8, _gstr(arch)),
        ("hy_v4_next_dfly.block_size", 4, struct.pack("<I", 8)),
    ]
    tensors = [("blk.0.attn_q.weight", (32,), type_id)]
    return _make_gguf(kv, tensors)


def make_mmproj_gguf() -> bytes:
    """Build a synthetic Hy4.1 Vision mmproj GGUF (`clip.projector_type == 'hy_v4_flash'`)."""
    kv = [
        ("general.architecture", 8, _gstr("clip")),
        ("clip.projector_type", 8, _gstr("hy_v4_flash")),
    ]
    tensors = [("mm.0.weight", (32,), 30)]
    return _make_gguf(kv, tensors)


class Q10AndEngramValidationTests(unittest.TestCase):
    """Q1_0 type-41 geometry, multi-format BF16/IQ4_NL Engram acceptance, and strict Hy4.0 rejection."""

    def test_gguf_reader_defines_q1_0_type_41_geometry(self):
        self.assertEqual(gguf_reader.GGML_TYPES[41], "Q1_0")
        self.assertEqual(gguf_reader.BLOCK_GEOMETRY["Q1_0"], (128, 18))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "2.25.gguf"
            p.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
            info = gguf_preflight.inspect_metadata(p)
            self.assertEqual(info["architecture"], "hy_v4_flash")
            self.assertIn("Q1_0", info["expert_tensor_types"])
            gf = gguf_reader.GGUFFile(p)
            q1 = next(t for t in gf.tensors if t.type_id == 41)
            self.assertEqual(q1.type_name, "Q1_0")
            self.assertEqual(q1.expected_bytes(), 36)  # 256 / 128 * 18

    def test_engram_validation_accepts_bf16_iq4nl_q8_f16_and_rejects_hy40(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # BF16 ngram.gguf (type 30, 192 B/row)
            ngram = root / "ngram.gguf"
            ngram.write_bytes(make_engram_gguf(30))
            info_bf16 = hy4_gguf.verify_engram_gguf(ngram)
            self.assertEqual(info_bf16["type_id"], 30)
            self.assertEqual(info_bf16["type_name"], "BF16")
            self.assertEqual(info_bf16["row_bytes"], 192)
            # Default verify_shard2 MUST NOT reject valid BF16 ngram.gguf for not matching AngelSlim FP8 SHA
            self.assertTrue(hy4_gguf.verify_shard2(ngram))

            # IQ4_NL Xylolabs-style Engram (type 20, 54 B/row)
            iq4 = root / "Hy4.1-flash-IQ3_S-00002-of-00002.gguf"
            iq4.write_bytes(make_engram_gguf(20))
            info_iq4 = hy4_gguf.verify_engram_gguf(iq4)
            self.assertEqual(info_iq4["type_id"], 20)
            self.assertEqual(info_iq4["type_name"], "IQ4_NL")
            self.assertTrue(hy4_gguf.verify_shard2(iq4))

            # Q8_0 (type 8) and F16 (type 1) Engrams
            for tid, name in ((8, "Q8_0"), (1, "F16")):
                ep = root / f"engram_{name.lower()}.gguf"
                ep.write_bytes(make_engram_gguf(tid))
                got = hy4_gguf.verify_engram_gguf(ep)
                self.assertEqual(got["type_name"], name)
                self.assertTrue(hy4_gguf.verify_shard2(ep))

            # Legacy Hy4.0 FP8 Shard-2 SHAs MUST STILL be strictly rejected (both known SHAs!)
            fp8 = root / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
            fp8.write_bytes(make_engram_gguf(43))
            for legacy_sha in hy4_gguf.HY40_SHARD2_SHAS:
                with self.assertRaises(ValueError) as ctx1:
                    hy4_gguf.verify_engram_gguf(fp8, actual_sha256=legacy_sha)
                self.assertIn("Hy4.0", str(ctx1.exception))
                with self.assertRaises(ValueError) as ctx2:
                    hy4_gguf.verify_shard2(fp8, actual_sha256=legacy_sha)
                self.assertIn("Hy4.0", str(ctx2.exception))

            # Even a local file whose computed SHA matches HY40_SHARD2_SHAS is strictly rejected
            fp8_sha = hashlib.sha256(fp8.read_bytes()).hexdigest()
            with mock.patch.object(hy4_gguf, "HY40_SHARD2_SHAS", {fp8_sha: "Hy4.0 Q4_K_M_MTP_Q8_0"}):
                with self.assertRaises(ValueError) as ctx3:
                    hy4_gguf.verify_engram_gguf(fp8)
                self.assertIn("Hy4.0", str(ctx3.exception))
                # Isolate the legacy Hy4.0 FP8 file in its own folder to verify find_local_engram propagates rejection
                iso = root / "iso_hy40"
                iso.mkdir()
                (iso / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf").write_bytes(fp8.read_bytes())
                with self.assertRaises(ValueError) as ctx5:
                    hy4_gguf.find_local_engram(iso, verify=True, raise_on_hy40=True)
                self.assertIn("Hy4.0", str(ctx5.exception))

            # Trunk GGUF (contains blk.*) is NOT a valid Engram GGUF
            trunk = root / "2.25.gguf"
            trunk.write_bytes(make_hy41_trunk())
            self.assertIsNone(hy4_gguf.inspect_engram_gguf(trunk))
            with self.assertRaises(ValueError):
                hy4_gguf.verify_engram_gguf(trunk)


class OwnFileGSQRcoDetectionTests(unittest.TestCase):
    """Single-file GSQ-RCO trunks + ngram.gguf + dfly-Q8_0/BF16 + mmproj detection in models.py, model_scan.py, hy4_flash.py."""

    def _populate_folder(self, root: Path, trunk_name: str, expert_types: tuple[int, ...],
                         *, dfly_name: str = "dfly-Q8_0.gguf", dfly_type: int = 8) -> dict[str, Path]:
        trunk = root / trunk_name
        trunk.write_bytes(make_hy41_trunk(expert_types))
        ngram = root / "ngram.gguf"
        ngram.write_bytes(make_engram_gguf(30))
        dfly = root / dfly_name
        dfly.write_bytes(make_dfly_gguf(dfly_type))
        mmproj = root / "mmproj-Hy4.1-flash-bf16.gguf"
        mmproj.write_bytes(make_mmproj_gguf())
        return {"trunk": trunk, "ngram": ngram, "dfly": dfly, "mmproj": mmproj}

    def test_plan_import_recognizes_all_four_gsq_rco_trunks_and_custom_hy41_names(self):
        cases = (
            ("Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf", (41, 16, 17, 22, 18), "GSQ-RCO-IQ2_XXS"),
            ("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf", (41, 16, 17, 22, 18, 21), "GSQ-RCO-IQ2_S"),
            ("Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf", (10, 11, 13), "GSQ-RCO-Q2_K_XL"),
            ("Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf", (10, 11, 23, 12), "GSQ-RCO-Q3_K_S"),
            ("Hy4.1-flash-GSQ-RCO-Q3_K_XXS.gguf", (10, 11, 13), "GSQ-RCO-Q2_K_XL"),
            ("Hy4.1-flash-GSQ-RCO-Q3_K.gguf", (10, 11, 23, 12), "GSQ-RCO-Q3_K_S"),
            ("2.25.gguf", (41, 16, 17, 22, 18), "GSQ-RCO-IQ2_XXS"),
            ("2.75.gguf", (41, 16, 17, 22, 18, 21), "GSQ-RCO-IQ2_S"),
            ("3.0.gguf", (10, 11, 13), "GSQ-RCO-Q2_K_XL"),
            ("3.5.gguf", (10, 11, 23, 12), "GSQ-RCO-Q3_K_S"),
            ("my_custom_hy41.gguf", (41, 16, 18), "GSQ-RCO-IQ2_XXS"),
        )
        with mock.patch.object(models, "hy4_gguf_runs_here", return_value=True):
            for fname, etypes, want_model in cases:
                with self.subTest(fname=fname), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    files = self._populate_folder(root, fname, etypes, dfly_name="dfly-BF16.gguf" if fname == "3.5.gguf" else "dfly-Q8_0.gguf",
                                                  dfly_type=30 if fname == "3.5.gguf" else 8)
                    # Both folder import AND direct file import work cleanly
                    for target in (root, files["trunk"]):
                        plan = models.plan_import(str(target))
                        self.assertEqual(plan["issues"], [], (fname, target, plan["issues"]))
                        sel = plan["candidate_selection"]
                        self.assertEqual(sel["family"], "hy4-flash")
                        self.assertEqual(sel["model"], want_model)
                        self.assertEqual(Path(sel["engram_path"]).resolve(), files["ngram"].resolve())
                        self.assertTrue(plan["reads_pictures"])
                        self.assertEqual(plan["projectors"][0]["status"], "other_name")  # tiny synthetic fixture size

                    # Picking ngram.gguf or dfly-*.gguf directly gives a helpful companion refusal
                    with self.assertRaises(Exception) as ctx_ng:
                        models.plan_import(str(files["ngram"]))
                    self.assertIn("Engram", str(ctx_ng.exception))
                    with self.assertRaises(Exception) as ctx_df:
                        models.plan_import(str(files["dfly"]))
                    self.assertIn("drafter", str(ctx_df.exception))

                    # hy4_flash.model_file(folder) ignores ngram.gguf, dfly-*.gguf, mmproj*.gguf
                    self.assertEqual(hy4_flash.model_file(str(root)), files["trunk"])

    def test_plan_import_and_model_scan_reject_hy40_shard2_beside_gsq_rco_trunk(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trunk = root / "2.25.gguf"
            trunk.write_bytes(make_hy41_trunk((41, 16)))
            bad_engram = root / "ngram.gguf"
            bad_engram.write_bytes(make_engram_gguf(43))
            bad_sha = hashlib.sha256(bad_engram.read_bytes()).hexdigest()
            with mock.patch.object(models, "hy4_gguf_runs_here", return_value=True), \
                 mock.patch.object(hy4_gguf, "HY40_SHARD2_SHAS", {bad_sha: "Hy4.0 Q4_K_M_MTP_Q8_0"}):
                plan = models.plan_import(str(trunk))
                self.assertIn("hy40_engram_rejected", plan["issues"])
                self.assertIsNone(plan["candidate_selection"])

                scan_res = model_scan.scan(root)
                self.assertTrue(any("Hy4.0" in p for p in scan_res["problems"]), scan_res["problems"])
                self.assertIsNone(scan_res["use"])

    def test_model_scan_detects_single_file_trunk_ngram_dfly_and_mmproj(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = self._populate_folder(root, "2.25.gguf", (41, 16, 17, 22, 18), dfly_name="dfly-Q8_0.gguf", dfly_type=8)
            with mock.patch.object(models, "hy4_gguf_runs_here", return_value=True):
                res = model_scan.scan(root)
            roles = {f["name"]: f["role"] for f in res["files"]}
            self.assertEqual(roles["2.25.gguf"], "model")
            self.assertEqual(roles["ngram.gguf"], "ple")
            self.assertEqual(roles["dfly-Q8_0.gguf"], "mtp")
            self.assertEqual(roles["mmproj-Hy4.1-flash-bf16.gguf"], "mmproj")
            self.assertEqual(len(res["builds"]), 1)
            b = res["builds"][0]
            self.assertEqual((b["family"], b["model"], b["can_start"]), ("hy4-flash", "GSQ-RCO-IQ2_XXS", True))
            self.assertTrue(b.get("gsq_rco"))
            b_roles = {f["role"]: Path(f["path"]).name for f in b["files"]}
            self.assertEqual(b_roles["model"], "2.25.gguf")
            self.assertEqual(b_roles["engram"], "ngram.gguf")
            self.assertEqual(b_roles["mtp"], "dfly-Q8_0.gguf")
            self.assertEqual(b_roles["mmproj"], "mmproj-Hy4.1-flash-bf16.gguf")
            self.assertEqual(Path(res["use"]["files"]["engram"]).resolve(), files["ngram"].resolve())


class FourBackendEngramWiringTests(unittest.TestCase):
    """--engram <ngram_path> wiring across CUDA (strata-hy4 & strata), HIP (strata-hy4), SYCL (strata-hy4-sycl), and Metal (strata-hy4)."""

    def _make_backend_exe(self, root: Path, backend: str, *, exe_name: str | None = None) -> Path:
        markers = {
            "cuda": (
                b"\0HY4_FLASH_EXPERT_HOST mode=\0"
                b"hy4-flash requires a hy_v4_flash mmproj GGUF\0"
                b"--draft dfly requires F16 or Q8_0 KV\0"
                b"HY4_FLASH_KV_Q8 enabled\0dfly2.1\0"
            ),
            "hip": (
                b"\0arch=hy4flash format=gguf\0"
                b"arch=hy4flash-vision format=gguf\0"
                b"HY4_KV_Q8\0dfly2.1\0"
            ),
            "sycl": (
                b"\0strata-hy4-sycl\0backend=sycl\0formats=gguf\0"
                b"arch=hy4flash_vision format=gguf\0"
                b"kv=fp16,q8_0\0dfly21\0"
            ),
            "metal": (
                b"\0STRATA_METAL_ARENA_GB\0HY4_FLASH_EXPERT_HOST mode=\0"
                b"hy4-flash requires a hy_v4_flash mmproj GGUF\0"
                b"HY4_FLASH_KV_Q8 enabled\0dfly21\0"
            ),
        }
        default_name = "strata-hy4-sycl" if backend == "sycl" else "strata-hy4"
        exe = root / (exe_name or default_name)
        exe.write_bytes(markers[backend])
        exe.chmod(0o755)
        return exe

    def test_engram_wired_cleanly_across_cuda_hip_sycl_and_metal(self):
        backends = (
            ("cuda", "nvidia", "strata-hy4", 32.0, False, "gpu"),
            ("cuda", "nvidia", "strata", 16.0, False, "cpu"),
            ("hip", "amd", "strata-hy4", 24.0, False, "gpu"),
            ("sycl", "intel", "strata-hy4-sycl", 32.0, False, "gpu"),
            ("metal", "apple", "strata-hy4", 0.0, True, "gpu"),
        )
        for backend, vendor, exe_name, vram, unified, want_vmode in backends:
            with self.subTest(backend=backend, exe=exe_name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                trunk = root / "2.25.gguf"
                ngram = root / "ngram.gguf"
                dfly = root / "dfly-Q8_0.gguf"
                mmproj = root / "mmproj-Hy4.1-flash-bf16.gguf"
                trunk.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
                ngram.write_bytes(make_engram_gguf(30))
                dfly.write_bytes(make_dfly_gguf(8))
                mmproj.write_bytes(make_mmproj_gguf())
                exe = self._make_backend_exe(root, backend, exe_name=exe_name)

                gpu = {"index": 0, "vendor": vendor, "vram_gb": vram, "usable": True, "uma": unified}
                if unified:
                    gpu["unified_gb"] = 128.0
                comp = Computer(ram_gb=128.0, engine_vendor=vendor, gpus=[gpu])
                s = S.LaunchSettings(
                    family="hy4-flash",
                    model_path=str(root),  # directory auto-resolves to 2.25.gguf
                    engine_path=str(exe),
                    vision="on",
                )
                with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                     mock.patch.object(hy4_flash, "available_vram_gib", return_value=max(0.0, vram - 0.5)), \
                     mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                     mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
                    hy4_flash.defaults(s, comp, root)
                    self.assertEqual(Path(s.engram_path).resolve(), ngram.resolve())
                    self.assertEqual(Path(s.dfly_model).resolve(), dfly.resolve())
                    cfg = hy4_flash.config(s, root)

                self.assertEqual(cfg["arch"], "hy4-flash")
                self.assertEqual(cfg["backend"], backend)
                self.assertEqual(cfg["hy4_gguf_build"], "GSQ-RCO-IQ2_XXS")
                self.assertEqual(Path(cfg["hy4_engram"]).resolve(), ngram.resolve())
                self.assertIn("--engram", cfg["args"])
                self.assertEqual(Path(cfg["args"][cfg["args"].index("--engram") + 1]).resolve(), ngram.resolve())
                self.assertIn("--draft-model", cfg["args"])
                self.assertEqual(Path(cfg["args"][cfg["args"].index("--draft-model") + 1]).resolve(), dfly.resolve())
                self.assertEqual(cfg["args"][cfg["args"].index("--vision-mode") + 1], want_vmode)
                if backend == "sycl":
                    self.assertEqual(cfg["args"][cfg["args"].index("--draft") + 1], "dfly21")
                    self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
                elif backend == "hip":
                    self.assertEqual(cfg["args"][cfg["args"].index("--draft") + 1], "dfly2.1")
                    self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8")
                    self.assertEqual(cfg["env"]["HY4_KV_Q8"], "1")

                # _autocorrect_shape_config MUST NOT corrupt arch="hy4-flash" GGUF configs that carry --engram!
                cfg_copy = json.loads(json.dumps(cfg))
                server._autocorrect_shape_config(cfg_copy)
                self.assertEqual(cfg_copy["arch"], "hy4-flash")
                self.assertEqual(cfg_copy["exe"], cfg["exe"])

                # server.engine_args preserves --engram cleanly across all 4 backends
                srv_args = server.engine_args(cfg_copy, str(exe), announce=False)
                self.assertIn("--engram", srv_args)
                self.assertEqual(Path(srv_args[srv_args.index("--engram") + 1]).resolve(), ngram.resolve())
                if backend in ("cuda", "metal"):
                    self.assertNotIn("--session-reuse", srv_args)

                # Even if --engram is omitted from cfg["args"], server.engine_args auto-wires sibling ngram.gguf!
                bare_args = [a for i, a in enumerate(cfg["args"])
                             if a != "--engram" and not (i > 0 and cfg["args"][i - 1] == "--engram")]
                bare_cfg = {**cfg, "args": bare_args}
                bare_cfg.pop("hy4_engram", None)
                auto_args = server.engine_args(bare_cfg, str(exe), announce=False)
                self.assertIn("--engram", auto_args)
                self.assertEqual(Path(auto_args[auto_args.index("--engram") + 1]).resolve(), ngram.resolve())

                # runner.apply_choices still applies --kv and --vision off when --engram is present!
                if backend != "metal":
                    updated = apply_choices(cfg, S.LaunchSettings(family="hy4-flash", context=65536, kv="fp16", vision="off"))
                    self.assertEqual(updated["args"][updated["args"].index("--context") + 1], "65536")
                    self.assertEqual(updated["env"]["STRATA_HY4_FLASH_KV"], "f16")
                    if backend == "hip":
                        self.assertEqual(updated["args"][updated["args"].index("--kv") + 1], "fp16")
                        self.assertEqual(updated["env"]["HY4_KV_Q8"], "0")
                    elif backend == "sycl":
                        self.assertEqual(updated["args"][updated["args"].index("--kv") + 1], "fp16")
                    self.assertNotIn("--vision-shard", updated["args"])
                    self.assertIn("--engram", updated["args"])

    def test_cli_engram_flag_and_runner_end_to_end_and_safe_shared_delete(self):
        with Home() as home:
            cat = catalog()
            models_dir = home.base / "models" / "hy4-flash"
            models_dir.mkdir(parents=True)
            t225 = models_dir / "2.25.gguf"
            t30 = models_dir / "3.0.gguf"
            ngram = models_dir / "ngram.gguf"
            t225.write_bytes(make_hy41_trunk((41, 16, 18)))
            t30.write_bytes(make_hy41_trunk((10, 11, 13)))
            ngram.write_bytes(make_engram_gguf(30))
            pack = home.base / "pack-gsq"
            for name in hy4_flash.PACK_FILES:
                p = pack / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("fixture", encoding="utf-8")
            exe = home.base / "strata-hy4"
            exe.write_bytes(b"\0HY4_FLASH_EXPERT_HOST mode=\0HY4_FLASH_KV_Q8 enabled\0")
            exe.chmod(0o755)

            # Parse --engram via CLI parser
            parser = argparse.ArgumentParser()
            launch_cmd.add_parsers(parser.add_subparsers())
            ns = parser.parse_args([
                "launch", "--model-path", str(t225), "--engram", str(ngram),
                "--engine-path", str(exe), "--pack-path", str(pack), "--context", "8192", "--expert-vram", "16",
            ])
            s, _notices = launch_cmd.settings_from_args(ns, cat)
            self.assertEqual(Path(s.engram_path).resolve(), ngram.resolve())
            self.assertIn("--engram", S.flags_text(s))

            nv = Computer(ram_gb=128, engine_vendor="nvidia", gpus=[{"index": 0, "vendor": "nvidia", "usable": True, "vram_gb": 32}])
            runner = Runner(s, catalog=cat)
            with mock.patch.object(cat, "computer", return_value=nv), \
                 mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")), \
                 mock.patch.object(models, "hy4_gguf_runs_here", return_value=True), \
                 mock.patch.object(runner, "_spawn", side_effect=AssertionError("unexpected subprocess")):
                plan = runner.plan()
                self.assertEqual(s.family, "hy4-flash")
                self.assertEqual(s.model, "GSQ-RCO-IQ2_XXS")
                self.assertEqual(plan["download"]["gb"], 0)
                base = runner.ensure_model()
                cfg_path = runner.build_config(base)
            cfg = read_config(cfg_path)
            self.assertIn("--engram", cfg["args"])
            self.assertEqual(Path(cfg["args"][cfg["args"].index("--engram") + 1]).resolve(), ngram.resolve())

            # Deleting 2.25.gguf config MUST preserve shared ngram.gguf while 3.0.gguf still references it
            cfg_30 = home.base / "strata-hy4-flash-gsq-rco-3.0.json"
            cfg_30.write_text(json.dumps({
                "arch": "hy4-flash",
                "args": ["--native", str(t30), "--engram", str(ngram)],
            }), encoding="utf-8")
            del_plan = model_delete.plan_delete(cfg_path, all_configs=[cfg_path, cfg_30], managed_roots=[home.base])
            self.assertIn(t225, del_plan["disk_files"])
            self.assertNotIn(ngram, del_plan["disk_files"])
            self.assertIn(ngram, del_plan["kept_shared"])


class StagingGSQRcoSchemaAndPublicUrlSafetyTests(unittest.TestCase):
    """Official public ISTA-DASLab GSQ-RCO metadata, Engram dedup, fit across Linux/Windows/Mac/DGX Spark + ZERO private/temp URLs."""

    ALLOWED_PUBLIC_REPOS = frozenset({
        "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF",
        "AngelSlim/Hy4.1-flash-GGUF",
        "Xylolabs/Hy4.1-flash-GGUF",
        "strata-engine/Hy4.1-Flash-Strata",
    })

    def test_zero_private_or_temp_urls_in_public_catalog_and_sources(self):
        # Official public ISTA-DASLab GSQ-RCO repo & pinned SHA-1 commit
        self.assertEqual(hy4_gguf.GSQ_RCO_REPO, "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
        self.assertEqual(hy4_gguf.GSQ_RCO_REVISION, "d889a8ef40bc02a08db0719920607c095de81541")
        self.assertTrue(hy4_gguf.gsq_rco_released())
        self.assertEqual(
            hy4_gguf.GSQ_RCO_ORDER,
            ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-Q3_K_S"),
        )
        for b in hy4_gguf.GSQ_RCO_ORDER:
            self.assertIn(b, hy4_gguf.ORDER)
            self.assertIn(b, hy4_gguf.ALL_BUILDS)
            self.assertTrue(hy4_gguf.GSQ_RCO_BUILDS[b]["available"])
            urls = hy4_gguf.gsq_rco_urls(b, env={})
            self.assertIn(hy4_gguf.GSQ_RCO_BUILDS[b]["file"], urls)
            self.assertIn(hy4_gguf.GSQ_RCO_ENGRAM_FILE, urls)
            self.assertIn(hy4_gguf.GSQ_RCO_DFLY_FILE, urls)
            self.assertIn(hy4_gguf.VISION_FILE, urls)
            self.assertFalse(any("bf16" in k.lower() and "dfly" in k.lower() for k in urls))

        # Every URL in the public catalog strictly belongs to the verified permanent public allowlist
        for name in hy4_gguf.pins():
            url = hy4_gguf.url_of(name, env={})
            self.assertTrue(
                any(f"https://huggingface.co/{repo}/resolve/" in url for repo in self.ALLOWED_PUBLIC_REPOS),
                f"unexpected public catalog URL for {name}: {url}",
            )
            self.assertNotIn("ca92cfea", url)
            self.assertNotIn("tmp-dec-", url)
            self.assertNotIn(".r2.dev", url)
        src_doc = json.loads((HERE / "data" / "hy4-sources.json").read_text(encoding="utf-8"))
        self.assertEqual(src_doc["gsq_rco_repo"], "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
        self.assertEqual(src_doc["gsq_rco_revision"], "d889a8ef40bc02a08db0719920607c095de81541")
        self.assertIs(src_doc["gsq_rco_modelscope"], False)
        self.assertIn(src_doc["gguf_repo"], self.ALLOWED_PUBLIC_REPOS)
        self.assertIn(src_doc["companion_repo"], self.ALLOWED_PUBLIC_REPOS)
        for item in src_doc.get("companion_sources") or ():
            base = item.get("base", "") if isinstance(item, dict) else str(item)
            self.assertTrue(
                any(f"https://huggingface.co/{repo}/resolve/" in base for repo in self.ALLOWED_PUBLIC_REPOS),
                f"unexpected companion source URL: {base}",
            )

        # Official GSQ-RCO, AngelSlim, and V4 Xylolabs catalogs remain 100% intact
        self.assertEqual(hy4_gguf.ANGELSLIM_ORDER, ("IQ2_CH", "IQ2_AH", "Q4_K_M"))
        self.assertEqual(hy4_gguf.XYLOLABS_ORDER, ("IQ2_M", "IQ3_XXS", "IQ3_S", "IQ4_XS"))
        self.assertEqual(hy4_gguf.ORDER, (*hy4_gguf.GSQ_RCO_ORDER, *hy4_gguf.ANGELSLIM_ORDER, *hy4_gguf.XYLOLABS_ORDER))
        self.assertEqual(hy4_gguf.recommend_v4(64, 32)["build"], "IQ3_S")
        self.assertEqual(hy4_gguf.recommend_v4(128, 32)["build"], "Q4_K_M")

    def test_gsq_rco_official_urls_aliases_and_engram_deduplication(self):
        # Official URLs work via both canonical IDs and GSQ-RCO-2.25..3.5 aliases
        urls = hy4_gguf.gsq_rco_urls("2.25", env={})
        self.assertEqual(
            urls["Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"],
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf",
        )
        self.assertEqual(
            urls["Hy4.1-flash-Engram-BF16.gguf"],
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/Hy4.1-flash-Engram-BF16.gguf",
        )
        self.assertEqual(
            urls["dfly-Hy4.1-flash-Q8_0.gguf"],
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/dfly-Hy4.1-flash-Q8_0.gguf",
        )
        self.assertEqual(
            urls[hy4_gguf.VISION_FILE],
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/{hy4_gguf.VISION_FILE}",
        )
        # Shared BF16 Engram deduplication: local alias ngram.gguf links cleanly to Hy4.1-flash-Engram-BF16.gguf
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            engram_blob = make_engram_gguf(30)
            engram_sha = hashlib.sha256(engram_blob).hexdigest()
            alias_p = folder / "ngram.gguf"
            alias_p.write_bytes(engram_blob)
            deduped = hy4_gguf.deduplicate_gsq_engram(
                folder, verify=True, expected_bytes=len(engram_blob), expected_sha256=engram_sha
            )
            target = folder / hy4_gguf.GSQ_RCO_ENGRAM_FILE
            self.assertEqual(deduped, target)
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_bytes(), engram_blob)

    def test_gsq_rco_fit_across_linux_windows_mac_and_dgx_spark(self):
        # 1. DGX Spark (128 GB UMA Linux): all 4 trunks fit 100% in UMA; 126.72 GB BF16 Engram streams cleanly from NVMe/hybrid cache
        for b in hy4_gguf.GSQ_RCO_ORDER:
            fit = hy4_gguf.gsq_rco_fit(b, 128.0, unified=True, platform="linux")
            self.assertEqual(fit["trunk_mode"], "full_memory", b)
            self.assertEqual(fit["trunk_ssd_gib"], 0.0, b)
            self.assertEqual(fit["vision_mode"], "gpu")
            self.assertIn(fit["engram_tier"], ("ssd_async", "hybrid_cache_ssd"))
        self.assertEqual(hy4_gguf.recommend_gsq_rco(128.0, unified=True, platform="linux")["build"], "GSQ-RCO-Q3_K_S")

        # 2. Apple Silicon Mac 256 GB UMA: trunk + entire 118 GiB BF16 Engram fit RAM-resident!
        mac256 = hy4_gguf.gsq_rco_fit("GSQ-RCO-3.5", 256.0, unified=True, platform="darwin")
        self.assertEqual(mac256["build"], "GSQ-RCO-Q3_K_S")
        self.assertEqual(mac256["trunk_mode"], "full_memory")
        self.assertEqual(mac256["engram_tier"], "ram_resident")

        # 3. Apple Silicon Mac 64 GB UMA: IQ2_XXS (41.36 GiB) fits in memory; Q3_K_S spills
        self.assertEqual(hy4_gguf.recommend_gsq_rco(64.0, unified=True, platform="darwin")["build"], "GSQ-RCO-IQ2_XXS")
        mac64_35 = hy4_gguf.gsq_rco_fit("GSQ-RCO-Q3_K_S", 64.0, unified=True, platform="darwin")
        self.assertGreater(mac64_35["trunk_ssd_gib"], 0.0)
        # Legacy alias GSQ-RCO-Q3_K resolves identically to GSQ-RCO-Q3_K_S
        self.assertEqual(hy4_gguf.gsq_rco_fit("GSQ-RCO-Q3_K", 64.0, unified=True, platform="darwin")["build"], "GSQ-RCO-Q3_K_S")

        # 4. Windows 64 GB RAM + 16 GB VRAM: CPU Vision (0 VRAM), IQ2_S fits cleanly, Engram async NVMe
        win64 = hy4_gguf.gsq_rco_fit("GSQ-RCO-IQ2_S", 64.0, 16.0, unified=False, platform="win32")
        self.assertEqual(win64["vision_mode"], "cpu")
        self.assertEqual(win64["trunk_mode"], "full_memory")
        self.assertEqual(win64["engram_tier"], "ssd_async")

        # 5. Linux 64 GB RAM + 32 GB VRAM (e.g. RTX 5090 / Arc Pro B70): GPU Vision, Q3_K_S fits VRAM+RAM with 0 trunk SSD spill
        lin_32 = hy4_gguf.gsq_rco_fit("GSQ-RCO-Q3_K_S", 64.0, 32.0, unified=False, platform="linux")
        self.assertEqual(lin_32["vision_mode"], "gpu")
        self.assertEqual(lin_32["trunk_mode"], "full_memory")
        self.assertGreater(lin_32["trunk_vram_gib"], 20.0)


def _make_engram_header_and_virtual_size(
    type_id: int,
    rows: int = 660_006_416,
    *,
    split_no: int | None = None,
    split_count: int | None = None,
    target_total_bytes: int | None = None,
    alignment: int = 32,
) -> tuple[bytes, int]:
    """Build only the ~2 KB GGUF v3 header for a realistic multi-GB Engram GGUF and return `(header_bytes, virtual_size)`
    where `virtual_size == data_start + required_payload_bytes` (so `gguf_preflight` accepts it with 0 trailing bytes)."""
    tname = gguf_reader.GGML_TYPES[type_id]
    be, bb = gguf_reader.BLOCK_GEOMETRY[tname]
    payload_bytes = ((96 * rows) // be) * bb

    def _build(pad_str: str | None) -> tuple[bytes, int]:
        kv: list[tuple[str, int, bytes]] = [("general.architecture", 8, _gstr("hy_v4_flash"))]
        if split_no is not None and split_count is not None:
            kv.append(("split.no", 2, struct.pack("<H", split_no)))
            kv.append(("split.count", 2, struct.pack("<H", split_count)))
        if pad_str is not None:
            kv.append(("general.name", 8, _gstr(pad_str)))
        kv_blob = bytearray()
        for key, vtype, payload in kv:
            kv_blob += _gstr(key) + struct.pack("<I", vtype) + payload
        tensor_blob = (
            _gstr("per_layer_token_embd.weight")
            + struct.pack("<IQQIQ", 2, 96, rows, type_id, 0)
        )
        raw = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv)) + bytes(kv_blob) + bytes(tensor_blob)
        data_start = (len(raw) + alignment - 1) // alignment * alignment
        return raw + (b"\x00" * (data_start - len(raw))), data_start

    hdr0, start0 = _build(None)
    if target_total_bytes is None:
        return hdr0, start0 + payload_bytes
    want_data_start = target_total_bytes - payload_bytes
    if start0 == want_data_start:
        return hdr0, target_total_bytes
    base_hdr, base_start = _build("")
    need = want_data_start - base_start
    assert need >= 0, (want_data_start, base_start)
    hdr, data_start = _build("x" * need)
    # Adjust down by alignment padding if exact alignment shifted by < alignment
    while data_start > want_data_start and need > 0:
        need -= 1
        hdr, data_start = _build("x" * need)
    assert data_start == want_data_start, (data_start, want_data_start)
    return hdr, target_total_bytes


@contextlib.contextmanager
def _patch_virtual_sizes(size_map: dict[Path, int]):
    """Report multi-GB `st_size` for selected test files across `os.stat`, `os.fstat`, and `Path.stat` without disk allocation."""
    inode_map: dict[tuple[int, int], int] = {}
    for p, sz in size_map.items():
        st = os.stat(p)
        inode_map[(int(st.st_dev), int(st.st_ino))] = int(sz)

    real_os_stat = os.stat
    real_os_fstat = os.fstat
    real_path_stat = Path.stat

    def _override(st):
        key = (int(st.st_dev), int(st.st_ino))
        if key in inode_map:
            vals = list(st)
            vals[6] = inode_map[key]
            return os.stat_result(vals)
        return st

    def _fake_os_stat(path, *args, **kwargs):
        return _override(real_os_stat(path, *args, **kwargs))

    def _fake_os_fstat(fd):
        return _override(real_os_fstat(fd))

    def _fake_path_stat(self, *args, **kwargs):
        return _override(real_path_stat(self, *args, **kwargs))

    with mock.patch.object(os, "stat", side_effect=_fake_os_stat), \
         mock.patch.object(os, "fstat", side_effect=_fake_os_fstat), \
         mock.patch.object(Path, "stat", _fake_path_stat):
        yield


class VerifierRegressionTests(unittest.TestCase):
    """Regression coverage for O(1) multi-GB Engram checks, paired 2-shard plan_import, and renamed trunk classification."""

    def _make_cuda_and_metal_exes(self, root: Path) -> tuple[Path, Path]:
        cuda_exe = root / "strata-hy4"
        cuda_exe.write_bytes(
            b"\0HY4_FLASH_EXPERT_HOST mode=\0"
            b"hy4-flash requires a hy_v4_flash mmproj GGUF\0"
            b"--draft dfly requires F16 or Q8_0 KV\0"
            b"HY4_FLASH_KV_Q8 enabled\0dfly2.1\0"
        )
        cuda_exe.chmod(0o755)
        metal_exe = root / "strata-hy4-metal"
        metal_exe.write_bytes(
            b"\0STRATA_METAL_ARENA_GB\0HY4_FLASH_EXPERT_HOST mode=\0"
            b"hy4-flash requires a hy_v4_flash mmproj GGUF\0"
            b"HY4_FLASH_KV_Q8 enabled\0dfly21\0"
        )
        metal_exe.chmod(0o755)
        return cuda_exe, metal_exe

    def test_63gb_fp8_engram_never_hashes_on_launch_scan_or_plan_import(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cuda_exe, metal_exe = self._make_cuda_and_metal_exes(root)
            pack = root / "pack"
            pack.mkdir()
            (pack / "tokenizer.json").write_text("{}", encoding="utf-8")
            (pack / "config.json").write_text("{}", encoding="utf-8")

            # 1) Realistic 2-shard AngelSlim folder with 63.36 GB FP8 E4M3 Shard 2
            ang_dir = root / "angelslim"
            ang_dir.mkdir()
            kv1 = [
                ("general.architecture", 8, _gstr("hy_v4_flash")),
                ("split.no", 2, struct.pack("<H", 0)),
                ("split.count", 2, struct.pack("<H", 2)),
                ("tokenizer.ggml.model", 8, _gstr("gpt2")),
                ("tokenizer.ggml.tokens", 9, _str_arr(["a", "b"])),
                ("tokenizer.ggml.merges", 9, _str_arr(["a b"])),
            ]
            t1 = [
                ("token_embd.weight", (256,), 8),
                ("output.weight", (256,), 14),
                ("blk.1.ffn_gate_exps.weight", (256,), 12),  # Q4_K
            ]
            s1 = ang_dir / "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
            s1.write_bytes(_make_gguf(kv1, t1))
            s2_hdr, s2_vsize = _make_engram_header_and_virtual_size(
                43, split_no=1, split_count=2, target_total_bytes=hy4_gguf.SHARD2_BYTES
            )
            s2 = ang_dir / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
            s2.write_bytes(s2_hdr)

            # 2) Single-file trunk paired with standalone 63.36 GB FP8 Engram
            single_dir = root / "single_fp8"
            single_dir.mkdir()
            trunk = single_dir / "2.25.gguf"
            trunk.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
            engram_fp8 = single_dir / "engram_fp8.gguf"
            engram_fp8.write_bytes(s2_hdr)

            cuda_comp = Computer(
                ram_gb=128.0, engine_vendor="nvidia",
                gpus=[{"index": 0, "name": "NVIDIA RTX 5090", "vendor": "nvidia", "vram_gb": 32.0, "usable": True, "uma": False}],
            )
            metal_comp = Computer(
                ram_gb=128.0, engine_vendor="apple",
                gpus=[{"index": 0, "name": "Apple M4 Max", "vendor": "apple", "vram_gb": 0.0, "usable": True, "uma": True, "unified_gb": 128.0}],
            )

            with _patch_virtual_sizes({s2: s2_vsize, engram_fp8: s2_vsize}), \
                 mock.patch.object(models, "hy4_gguf_runs_here", return_value=True), \
                 mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                 mock.patch.object(hy4_flash, "available_vram_gib", return_value=30.0), \
                 mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                 mock.patch.object(hy4_gguf, "file_sha256", side_effect=AssertionError("must not hash 63.36 GB interactively")) as mock_sha:
                # Direct verify_engram_gguf (default full_hash=False) stays O(1) header-only
                info = hy4_gguf.verify_engram_gguf(s2)
                self.assertEqual(info["type_id"], 43)
                self.assertIsNone(info["sha256"])

                # 2-shard AngelSlim: CUDA & Metal defaults() + config() make 0 calls to file_sha256
                for comp, exe, bname in ((cuda_comp, cuda_exe, "cuda"), (metal_comp, metal_exe, "metal")):
                    st = S.LaunchSettings(
                        family="hy4-flash", model="Q4_K_M", model_path=str(s1),
                        pack_path=str(pack), engine_path=str(exe), vision="off", drafting="off",
                    )
                    with mock.patch.object(ec, "detect_backend", return_value=(bname, "")):
                        hy4_flash.defaults(st, comp, HERE)
                        cfg = hy4_flash.config(st, HERE)
                    self.assertNotIn("--engram", cfg["args"])

                # Single-file trunk + standalone 63.36 GB FP8 Engram: defaults() + config() attach --engram with 0 SHA hashes
                st2 = S.LaunchSettings(
                    family="hy4-flash", model="GSQ-RCO-2.25", model_path=str(trunk),
                    pack_path=str(pack), engine_path=str(cuda_exe), vision="off", drafting="off",
                )
                with mock.patch.object(ec, "detect_backend", return_value=("cuda", "")):
                    hy4_flash.defaults(st2, cuda_comp, HERE)
                    cfg2 = hy4_flash.config(st2, HERE)
                self.assertIn("--engram", cfg2["args"])
                self.assertEqual(Path(cfg2["args"][cfg2["args"].index("--engram") + 1]).resolve(), engram_fp8.resolve())

                # Interactive plan_import and model_scan on BOTH folders: 0 calls to file_sha256
                models.plan_import(str(ang_dir))
                models.plan_import(str(s1))
                models.plan_import(str(single_dir))
                models.plan_import(str(trunk))
                model_scan.scan(ang_dir)
                model_scan.scan(single_dir)
                self.assertEqual(mock_sha.call_count, 0)

            # Opt-in full_hash=True, explicit expected_sha256, and verify_shard2 STILL invoke file_sha256 and reject Hy4.0!
            legacy_sha = next(iter(hy4_gguf.HY40_SHARD2_SHAS))
            with _patch_virtual_sizes({s2: s2_vsize}), \
                 mock.patch.object(hy4_gguf, "file_sha256", return_value=legacy_sha) as mock_sha_hy40:
                with self.assertRaises(ValueError) as c1:
                    hy4_gguf.verify_engram_gguf(s2, full_hash=True)
                self.assertIn("Hy4.0", str(c1.exception))
                with self.assertRaises(ValueError) as c2:
                    hy4_gguf.verify_engram_gguf(s2, expected_sha256=hy4_gguf.SHARD2_SHA256)
                self.assertIn("Hy4.0", str(c2.exception))
                with self.assertRaises(ValueError) as c3:
                    hy4_gguf.verify_shard2(s2)
                self.assertIn("Hy4.0", str(c3.exception))
                self.assertEqual(mock_sha_hy40.call_count, 3)

    def test_plan_import_skips_redundant_engram_on_paired_numbered_2_shard_models(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            kv1 = [
                ("general.architecture", 8, _gstr("hy_v4_flash")),
                ("split.no", 2, struct.pack("<H", 0)),
                ("split.count", 2, struct.pack("<H", 2)),
                ("tokenizer.ggml.model", 8, _gstr("gpt2")),
                ("tokenizer.ggml.tokens", 9, _str_arr(["a", "b"])),
                ("tokenizer.ggml.merges", 9, _str_arr(["a b"])),
            ]
            t1 = [
                ("token_embd.weight", (256,), 8),
                ("output.weight", (256,), 14),
                ("blk.1.ffn_gate_exps.weight", (256,), 12),  # Q4_K
            ]
            s1 = root / "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
            s1.write_bytes(_make_gguf(kv1, t1))
            s2 = root / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
            s2.write_bytes(make_engram_gguf(43))

            with mock.patch.object(models, "hy4_gguf_runs_here", return_value=True):
                for target in (root, s1):
                    plan = models.plan_import(str(target))
                    self.assertEqual(plan["issues"], [], (target, plan["issues"]))
                    sel = plan["candidate_selection"]
                    self.assertEqual(sel["family"], "hy4-flash")
                    self.assertEqual(sel["model"], "Q4_K_M")
                    self.assertNotIn("engram_path", sel)
                    self.assertFalse(any("--engram" in m for m in plan["messages"]), plan["messages"])

            # Confirm hy4_flash and hy4_kind agree (no redundant --engram on paired 2-shard sets)
            st = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path=str(s1))
            self.assertIsNone(hy4_flash.engram_companion_file(st))
            self.assertIsNone(hy4_kind.resolve_engram_arg({"args": ["--native", str(s1)]}, ["--native", str(s1)]))

    def test_plan_import_renamed_44gb_2_25_trunk_with_127gb_ngram_stays_2_25_on_folder_and_file(self):
        cases = (
            ("my_renamed_225_trunk.gguf", 44_410_000_000, "GSQ-RCO-IQ2_XXS"),
            ("my_renamed_275_trunk.gguf", 54_100_000_000, "GSQ-RCO-IQ2_S"),
        )
        for fname, trunk_vsize, want_model in cases:
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                trunk = root / fname
                trunk.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
                ngram_hdr, ngram_vsize = _make_engram_header_and_virtual_size(30)  # BF16, ~126.72 GB
                ngram = root / "ngram.gguf"
                ngram.write_bytes(ngram_hdr)

                with _patch_virtual_sizes({trunk: trunk_vsize, ngram: ngram_vsize}), \
                     mock.patch.object(models, "hy4_gguf_runs_here", return_value=True), \
                     mock.patch.object(hy4_gguf, "file_sha256", side_effect=AssertionError("must not hash 127 GB ngram.gguf")):
                    folder_plan = models.plan_import(str(root))
                    file_plan = models.plan_import(str(trunk))
                    for label, plan in (("folder", folder_plan), ("file", file_plan)):
                        self.assertEqual(plan["issues"], [], (fname, label, plan["issues"]))
                        sel = plan["candidate_selection"]
                        self.assertEqual(sel["family"], "hy4-flash")
                        self.assertEqual(sel["model"], want_model, (fname, label, sel))
                        self.assertEqual(Path(sel["engram_path"]).resolve(), ngram.resolve())

    def test_compact_gsq_rco_dfly_v2_schema_i32_arrays_and_4backend_draft_flags(self):
        """Real GSQ-RCO `dfly-Q8_0.gguf` and `dfly-BF16.gguf` use `general.architecture=hy_v4_next_dfly`,
        `schema_version=2`, compact `dfly_correction_*` tensors, omitted shape-inferable metadata keys,
        and `ARR[I32]` layer arrays. Verify Python inspection, discovery, scan, import, and 4-backend flags."""
        def _i32_arr(vals: list[int]) -> bytes:
            return struct.pack("<IQ", 5, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)

        def _u32_arr(vals: list[int]) -> bytes:
            return struct.pack("<IQ", 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)

        def _make_dfly_v2(mat_type: int, *, block_size: int = 8, compact: bool = True,
                          include_schema_key: bool = True) -> bytes:
            kv = [
                ("general.architecture", 8, _gstr("hy_v4_next_dfly")),
                ("hy_v4_next_dfly.block_size", 4, struct.pack("<I", block_size)),
                ("hy_v4_next_dfly.block_count", 4, struct.pack("<I", 5)),
                ("hy_v4_next_dfly.logit_correction_rank", 4, struct.pack("<I", 128)),
                ("hy_v4_next_dfly.attention.causal", 7, struct.pack("<?", True)),
                ("hy_v4_next_dfly.has_confidence_head", 7, struct.pack("<?", True)),
                ("hy_v4_next_dfly.mtp_fusion", 8, _gstr("fuse012")),
                ("hy_v4_next_dfly.rope_layout", 8, _gstr("norm_adjacent")),
                # Compact GSQ-RCO uses ARR[I32] (type 5); standard AngelSlim uses ARR[U32] (type 4).
                ("hy_v4_next_dfly.target_kv_layers", 9, _i32_arr([25, 29, 33, 37, 41]) if compact else _u32_arr([25, 29, 33, 37, 41])),
                ("hy_v4_next_dfly.target_index_layers", 9, _i32_arr([25, 29, 33, 37, 41]) if compact else _u32_arr([25, 29, 33, 37, 41])),
                ("tokenizer.ggml.tokens", 9, _str_arr(["a", "b"])),
            ]
            if include_schema_key:
                kv.insert(1, ("hy_v4_next_dfly.schema_version", 4, struct.pack("<I", 2)))
            prefix = "dfly_correction" if compact else "dfly_logit_correction"
            scale_name = "dfly_correction_scale.weight" if compact else "dfly_logit_correction_slot_scale.weight"
            tensors = [
                ("output_norm.weight", (32,), 0),
                ("dfly_fusion_enorm.weight", (32,), 0),
                ("dfly_fusion_hnorm.weight", (32,), 0),
                ("dfly_fusion_eh.weight", (32, 32), mat_type),
                ("dfly_fusion_gate.weight", (32,), 0),
                ("dfly_fusion_gate1.weight", (32,), 0),
                ("dfly_fusion_gate2.weight", (32,), 0),
                (f"{prefix}_hnorm.weight", (32,), 0),
                (f"{prefix}_enorm.weight", (32,), 0),
                (f"{prefix}_gate.weight", (32, 64), mat_type),
                (f"{prefix}_up.weight", (32, 64), mat_type),
                (f"{prefix}_down.weight", (64, 32), mat_type),
                (f"{prefix}_out.weight", (128, 32), mat_type),
                (scale_name, (block_size - 1,), 0),
                ("dfly_confidence.weight", (160,), 0),
                ("dfly_confidence.bias", (1,), 0),
                ("blk.0.ffn_gate.weight", (32, 32), mat_type),
                ("blk.0.ffn_down.weight", (32, 32), mat_type),
            ]
            return _make_gguf(kv, tensors)

        for fname, mat_tid, mat_name, bs, want_max_k, is_compact, with_schema_key in (
            ("dfly-Q8_0.gguf", 8, "Q8_0", 8, 7, True, True),
            ("dfly-BF16.gguf", 30, "BF16", 8, 7, True, True),
            ("dfly-BF16.gguf", 30, "BF16", 6, 5, True, True),
            ("Hy4.1-flash-DFly2.1-Q8_0.gguf", 8, "Q8_0", 8, 7, False, True),
            # Standard AngelSlim `dfly_logit_correction_*` names under a generic filename & omitted schema_version
            ("dfly-standard-v2.gguf", 8, "Q8_0", 6, 5, False, False),
        ):
            with self.subTest(fname=fname, bs=bs, compact=is_compact), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                trunk = root / "2.25.gguf"
                trunk.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
                ngram = root / "ngram.gguf"
                ngram.write_bytes(make_engram_gguf(30))
                dfly = root / fname
                dfly.write_bytes(_make_dfly_v2(mat_tid, block_size=bs, compact=is_compact, include_schema_key=with_schema_key))

                # 1) GGUFFile + gguf_preflight + hy4_gguf.inspect_dfly_gguf parse ARR[I32]/ARR[U32] & omitted keys cleanly
                gf = gguf_reader.GGUFFile(dfly)
                self.assertEqual(gf.metadata["hy_v4_next_dfly.target_kv_layers"], [25, 29, 33, 37, 41])
                pf = gguf_preflight.inspect_metadata(dfly)
                self.assertEqual(pf["architecture"], "hy_v4_next_dfly")
                info = hy4_gguf.inspect_dfly_gguf(dfly)
                self.assertIsNotNone(info)
                self.assertEqual(info["compact_v2"], is_compact)
                self.assertEqual(info["standard_v2"], not is_compact)
                self.assertTrue(info["is_dfly21"])
                self.assertEqual(info["schema_version"], 2)
                self.assertEqual(info["max_drafts"], want_max_k)
                self.assertEqual(info["logit_correction_length"], 64)
                self.assertEqual(info["logit_correction_num_slots"], bs - 1)
                self.assertEqual(info["matrix_types"], [mat_name])

                # 2) plan_import & model_scan classify it as DFly companion (mtp) without error
                with mock.patch.object(models, "hy4_gguf_runs_here", return_value=True):
                    plan = models.plan_import(str(root))
                    self.assertEqual(plan["issues"], [])
                    self.assertEqual(plan["candidate_selection"]["model"], "GSQ-RCO-IQ2_XXS")
                    scan_res = model_scan.scan(root)
                    roles = {f["name"]: f["role"] for f in scan_res["files"]}
                    self.assertEqual(roles[fname], "mtp")
                    b_roles = {f["role"]: Path(f["path"]).name for f in scan_res["builds"][0]["files"]}
                    if mat_name == "Q8_0":
                        self.assertEqual(b_roles["mtp"], fname)
                    else:
                        # Owner policy: never auto-attach dfly-BF16.gguf as default drafter
                        self.assertNotIn("mtp", b_roles)

                # 3) All 4 backends accept the compact drafter, mark drafting=dfly2.1, default K=5, and emit exact CLI flag!
                backend_specs = (
                    ("cuda", "nvidia", "strata-hy4", b"\0HY4_FLASH_EXPERT_HOST mode=\0--draft dfly requires F16 or Q8_0 KV\0HY4_FLASH_KV_Q8 enabled\0dfly2.1\0", "dfly", "--draft-max"),
                    ("hip", "amd", "strata-hy4", b"\0arch=hy4flash format=gguf\0HY4_KV_Q8\0dfly2.1\0", "dfly2.1", "--draft-max"),
                    ("sycl", "intel", "strata-hy4-sycl", b"\0strata-hy4-sycl\0backend=sycl\0formats=gguf\0kv=fp16,q8_0\0dfly21\0", "dfly21", "--draft-max"),
                    ("metal", "apple", "strata-hy4", b"\0STRATA_METAL_ARENA_GB\0HY4_FLASH_EXPERT_HOST mode=\0HY4_FLASH_KV_Q8 enabled\0dfly21\0", "dfly21", "--draft-tokens"),
                )
                pack = root / "pack"
                pack.mkdir(exist_ok=True)
                (pack / "tokenizer.json").write_text("{}", encoding="utf-8")
                (pack / "config.json").write_text("{}", encoding="utf-8")
                for bname, vendor, exename, marker, want_flag, want_k_flag in backend_specs:
                    bdir = root / f"bin_{bname}"
                    bdir.mkdir(exist_ok=True)
                    exe = bdir / exename
                    exe.write_bytes(marker)
                    exe.chmod(0o755)
                    gpu = {"index": 0, "vendor": vendor, "vram_gb": 0.0 if bname == "metal" else 32.0,
                           "usable": True, "uma": bname == "metal"}
                    if bname == "metal":
                        gpu["unified_gb"] = 128.0
                    comp = Computer(ram_gb=128.0, engine_vendor=vendor, gpus=[gpu])
                    # Q8 drafters auto-discover; BF16 drafters require explicit --dfly-model (owner policy: never auto-select BF16).
                    st = S.LaunchSettings(family="hy4-flash", model_path=str(root), pack_path=str(pack),
                                          engine_path=str(exe), vision="off",
                                          dfly_model=(str(dfly) if mat_name != "Q8_0" else None))
                    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                         mock.patch.object(hy4_flash, "available_vram_gib", return_value=30.0), \
                         mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                         mock.patch.object(ec, "detect_backend", return_value=(bname, "test")):
                        hy4_flash.defaults(st, comp, HERE)
                        self.assertEqual(st.drafting, "dfly2.1", (fname, bs, bname))
                        # C4 (Rule 2.4): Leave draft_tokens=None when user did not override so C++ K auto-tuner stands!
                        self.assertIsNone(st.draft_tokens, (fname, bs, bname))
                        cfg = hy4_flash.config(st, HERE)
                    self.assertEqual(cfg["drafting"], "dfly2.1")
                    self.assertEqual(cfg["args"][cfg["args"].index("--draft") + 1], want_flag, (fname, bname, cfg["args"]))
                    self.assertNotIn(want_k_flag, cfg["args"], (fname, bname, cfg["args"]))
                    self.assertEqual(Path(cfg["args"][cfg["args"].index("--draft-model") + 1]).resolve(), dfly.resolve())
                    # Explicit user override still forwards --draft-max / --draft-tokens cleanly
                    st.draft_tokens = 4
                    with mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                         mock.patch.object(ec, "detect_backend", return_value=(bname, "test")):
                        cfg_exp = hy4_flash.config(st, HERE)
                    self.assertEqual(cfg_exp["args"][cfg_exp["args"].index(want_k_flag) + 1], "4", (fname, bname, cfg_exp["args"]))
                    srv_args = server.engine_args(cfg, str(exe), announce=False)
                    self.assertEqual(srv_args[srv_args.index("--draft") + 1], want_flag)
                    self.assertEqual(Path(srv_args[srv_args.index("--draft-model") + 1]).resolve(), dfly.resolve())

    def test_q8_only_dfly_default_and_hip_sycl_set_flag_guards(self):
        """Owner Q8-only DFly default + #95 P1-7 HIP/SYCL --set flag guard & translation."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trunk = root / "2.25.gguf"
            ngram = root / "ngram.gguf"
            dfly_bf16 = root / "dfly-BF16.gguf"
            trunk.write_bytes(make_hy41_trunk((41, 16, 17, 22, 18)))
            ngram.write_bytes(make_engram_gguf(30))
            dfly_bf16.write_bytes(make_dfly_gguf(30))

            # Lone dfly-BF16.gguf and dfly-Hy4.1-flash-BF16.gguf are NEVER auto-selected (owner rule).
            dfly_ista_bf16 = root / "dfly-Hy4.1-flash-BF16.gguf"
            dfly_ista_bf16.write_bytes(make_dfly_gguf(30))
            self.assertIsNone(hy4_gguf.find_local_dfly(root, exclude=trunk))
            # Adding dfly-Hy4.1-flash-Q8_0.gguf auto-selects it (never BF16).
            dfly_q8 = root / "dfly-Hy4.1-flash-Q8_0.gguf"
            dfly_q8.write_bytes(make_dfly_gguf(8))
            self.assertEqual(hy4_gguf.find_local_dfly(root, exclude=trunk).resolve(), dfly_q8.resolve())
            # Companion & GSQ-RCO download catalogs ONLY contain Q8_0 DFly (never BF16).
            self.assertEqual(hy4_gguf.DFLY_FILE, "Hy4.1-flash-DFly2.1-Q8_0.gguf")
            self.assertEqual(hy4_gguf.GSQ_RCO_DFLY_FILE, "dfly-Hy4.1-flash-Q8_0.gguf")
            self.assertFalse(any("bf16" in k.lower() and "dfly" in k.lower() for k in hy4_gguf.pins()))

            # HIP --set flag translation (--temp -> --temperature, --conversation-cache-mib -> --conversation-cache-gib) and guard
            hip_exe = root / "strata-hy4"
            hip_exe.write_bytes(b"\0arch=hy4flash format=gguf\0HY4_KV_Q8\0dfly2.1\0")
            hip_exe.chmod(0o755)
            hip_comp = Computer(ram_gb=128.0, engine_vendor="amd", gpus=[{"index": 0, "vendor": "amd", "vram_gb": 32.0, "usable": True}])
            s_hip = S.LaunchSettings(family="hy4-flash", model_path=str(trunk), engine_path=str(hip_exe),
                                     extra={"--temp": "0.8", "--conversation-cache-mib": "2048"})
            with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
                 mock.patch.object(hy4_flash, "available_vram_gib", return_value=30.0):
                hy4_flash.defaults(s_hip, hip_comp, HERE)
            self.assertNotIn("--temp", s_hip.extra)
            self.assertEqual(s_hip.extra["--temperature"], "0.8")
            self.assertNotIn("--conversation-cache-mib", s_hip.extra)
            self.assertEqual(s_hip.extra["--conversation-cache-gib"], "2")

            for bad_hip in ("--greedy", "--repeat-penalty", "--repeat-last", "--conversation-cache-slots"):
                s_bad = S.LaunchSettings(family="hy4-flash", model_path=str(trunk), engine_path=str(hip_exe), extra={bad_hip: "1"})
                with self.assertRaises(ValueError, msg=bad_hip):
                    hy4_flash.defaults(s_bad, hip_comp, HERE)

            # SYCL --set flag guard
            sycl_exe = root / "strata-hy4-sycl"
            sycl_exe.write_bytes(b"\0strata-hy4-sycl\0backend=sycl\0formats=gguf\0kv=fp16,q8_0\0dfly21\0")
            sycl_exe.chmod(0o755)
            sycl_comp = Computer(ram_gb=128.0, engine_vendor="intel", gpus=[{"index": 0, "vendor": "intel", "vram_gb": 32.0, "usable": True}])
            for bad_sycl in ("--temp", "--top-k", "--greedy", "--repeat-penalty", "--conversation-cache-mib"):
                s_bad = S.LaunchSettings(family="hy4-flash", model_path=str(trunk), engine_path=str(sycl_exe), extra={bad_sycl: "1"})
                with self.assertRaises(ValueError, msg=bad_sycl):
                    hy4_flash.defaults(s_bad, sycl_comp, HERE)

            # Defense-in-depth in hy4_kind.engine_args for saved HIP/SYCL configs carrying legacy CUDA flags
            hip_saved = {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_exe),
                         "args": ["--native", str(trunk), "--temp", "0.7", "--conversation-cache-mib", "3072", "--greedy", "--repeat-penalty", "1.1"]}
            hip_out = server.engine_args(hip_saved, str(hip_exe), announce=False)
            self.assertEqual(hip_out[hip_out.index("--temperature") + 1], "0.7")
            self.assertEqual(hip_out[hip_out.index("--conversation-cache-gib") + 1], "3")
            for gone in ("--temp", "--conversation-cache-mib", "--greedy", "--repeat-penalty"):
                self.assertNotIn(gone, hip_out)

            sycl_saved = {"arch": "hy4-flash", "backend": "sycl", "exe": str(sycl_exe),
                          "args": ["--native", str(trunk), "--temp", "0.7", "--greedy", "--conversation-cache-mib", "2048"]}
            sycl_out = server.engine_args(sycl_saved, str(sycl_exe), announce=False)
            for gone in ("--temp", "--greedy", "--conversation-cache-mib"):
                self.assertNotIn(gone, sycl_out)

            # #105 P1-1: --family hy4-flash --model-path <2.25.gguf|IQ2_CH> detects actual quant (never forces Q4_K_M),
            # and --custom-label preserves explicit --family.
            parser = argparse.ArgumentParser()
            launch_cmd.add_parsers(parser.add_subparsers())
            ns_225 = parser.parse_args(["launch", "--family", "hy4-flash", "--model-path", str(trunk)])
            s_225, _ = launch_cmd.settings_from_args(ns_225, catalog(root=root))
            self.assertEqual(s_225.family, "hy4-flash")
            self.assertEqual(s_225.model, "GSQ-RCO-IQ2_XXS")
            iq2_file = root / "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
            iq2_file.write_bytes(make_hy41_trunk((16, 18)))
            ns_iq2 = parser.parse_args(["launch", "--family", "hy4-flash", "--model-path", str(iq2_file)])
            s_iq2, _ = launch_cmd.settings_from_args(ns_iq2, catalog(root=root))
            self.assertEqual(s_iq2.model, "IQ2_CH")
            ns_lbl = parser.parse_args(["launch", "--family", "hy4-flash", "--model-path", str(trunk), "--custom-label", "MyHy4"])
            s_lbl, _ = launch_cmd.settings_from_args(ns_lbl, catalog(root=root))
            self.assertEqual(s_lbl.family, "hy4-flash")
            self.assertEqual(s_lbl.custom_label, "MyHy4")

            # #105 P2-2 + C4: draft_tokens=None omits --draft-max so C++ K auto-tuner runs (never emits '--draft-max None').
            pack_d = root / "pack_p22"
            pack_d.mkdir()
            (pack_d / "tokenizer").mkdir()
            s_none_k = S.LaunchSettings(family="hy4-flash", model_path=str(trunk), pack_path=str(pack_d),
                                        engine_path=str(hip_exe), dfly_model=str(dfly_q8), draft_tokens=None, expert_vram=16.0)
            with mock.patch.object(hy4_flash, "missing_pack", return_value=[]):
                cfg_k = hy4_flash.config(s_none_k, HERE)
            self.assertNotIn("--draft-max", cfg_k["args"])
            self.assertNotIn("None", cfg_k["args"])

            # M6 / A3 / I3 + C4: unified ~7.10 GiB compressed dense estimate below 36 GiB across all 4 vendors
            # (10.01 GiB BF16 at >= 36 GiB) & dfly_slim reserve savings!
            for be in ("cuda", "hip", "sycl", "metal"):
                self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=12.0, backend=be), 7.10, places=2, msg=be)
                self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=32.0, backend=be), 7.10, places=2, msg=be)
                self.assertAlmostEqual(hy4_flash.dense_trunk_gib("IQ2_CH", vram_gib=48.0, backend=be), 10.01, places=2, msg=be)
            with _patch_virtual_sizes({dfly_q8: 910_535_456}):
                s_slim_on = S.LaunchSettings(family="hy4-flash", dfly_model=str(dfly_q8), context=131072)
                s_slim_off = S.LaunchSettings(family="hy4-flash", dfly_model=str(dfly_q8), context=131072,
                                              extra={"STRATA_HY4_FLASH_DFLY_SLIM": "0"})
                r_on = hy4_flash.dfly_reserve_gib(s_slim_on)
                r_off = hy4_flash.dfly_reserve_gib(s_slim_off)
                self.assertGreater(r_off - r_on, 0.34)
                self.assertLess(r_on, 0.65)


class OfficialGsqRcoFetchDedupDeleteTests(unittest.TestCase):
    """End-to-end tests for official ISTA-DASLab GSQ-RCO fetch, Engram dedup + .done fast path,
    MS_UNAVAILABLE_REPOS + HF_ENDPOINT, safe shared deletion, and install_hy4_flash_gguf launch args."""

    def test_hy4_gguf_fetch_dedups_engram_honors_hf_endpoint_and_blocks_modelscope(self):
        import setup

        engram_blob = make_engram_gguf(30)
        engram_sha = hashlib.sha256(engram_blob).hexdigest()
        trunk1_blob = make_hy41_trunk((41, 16, 17, 22, 18))
        trunk1_sha = hashlib.sha256(trunk1_blob).hexdigest()
        trunk2_blob = make_hy41_trunk((41, 16, 17, 22, 18, 21))
        trunk2_sha = hashlib.sha256(trunk2_blob).hexdigest()
        dfly_blob = make_dfly_gguf(8)
        dfly_sha = hashlib.sha256(dfly_blob).hexdigest()
        vis_blob = make_mmproj_gguf()
        vis_sha = hashlib.sha256(vis_blob).hexdigest()

        fake_blobs = {
            "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf": trunk1_blob,
            "Hy4.1-flash-GSQ-RCO-IQ2_S.gguf": trunk2_blob,
            hy4_gguf.GSQ_RCO_ENGRAM_FILE: engram_blob,
            hy4_gguf.GSQ_RCO_DFLY_FILE: dfly_blob,
            hy4_gguf.VISION_FILE: vis_blob,
        }
        fake_pins = {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in fake_blobs.items()}

        # ModelScope MUST stay disabled for ISTA-DASLab GSQ-RCO while HF_ENDPOINT rehosts cleanly.
        for fname in ("Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf", hy4_gguf.GSQ_RCO_ENGRAM_FILE, hy4_gguf.GSQ_RCO_DFLY_FILE):
            url = hy4_gguf.url_of(fname)
            self.assertIsNone(setup.ms_file(url), fname)
            with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}, clear=False):
                self.assertTrue(setup.hf_rehost(url).startswith("https://hf-mirror.com/ISTA-DASLab/"), fname)

        downloaded: list[str] = []

        def fake_download(url: str, dst: Path, label: str = "") -> None:
            downloaded.append(dst.name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(fake_blobs[dst.name])

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            args = argparse.Namespace(gguf_dir=None, vision="auto", drafter=None, mtp=None)
            with mock.patch.object(hy4_gguf, "pins", return_value=fake_pins), \
                 mock.patch.object(setup, "download", side_effect=fake_download):
                # 1st build fetches trunk + Engram + Q8 DFly + Vision
                for fname in hy4_gguf.files_of("GSQ-RCO-IQ2_XXS", vision=True, dfly=True):
                    p = setup.hy4_gguf_fetch(args, fname, folder, own=False, build="GSQ-RCO-IQ2_XXS")
                    self.assertTrue(p.is_file())
                self.assertEqual(downloaded.count(hy4_gguf.GSQ_RCO_ENGRAM_FILE), 1)

                # 2nd build deduplicates the verified BF16 Engram using its .done mark without re-hashing or re-downloading!
                with mock.patch.object(hy4_gguf, "file_sha256", side_effect=AssertionError("must use .done mark")):
                    p2 = setup.hy4_gguf_fetch(args, hy4_gguf.GSQ_RCO_ENGRAM_FILE, folder, own=False, build="GSQ-RCO-IQ2_S")
                self.assertEqual(p2, folder / hy4_gguf.GSQ_RCO_ENGRAM_FILE)
                self.assertEqual(downloaded.count(hy4_gguf.GSQ_RCO_ENGRAM_FILE), 1)

            # In --gguf-dir (own=True) mode, local alias `ngram.gguf` satisfies Hy4.1-flash-Engram-BF16.gguf cleanly
            own_dir = Path(d) / "own"
            own_dir.mkdir()
            (own_dir / "ngram.gguf").write_bytes(engram_blob)
            with mock.patch.object(hy4_gguf, "pins", return_value=fake_pins):
                got_alias = setup.hy4_gguf_fetch(args, hy4_gguf.GSQ_RCO_ENGRAM_FILE, own_dir, own=True, build="GSQ-RCO-IQ2_XXS")
            self.assertEqual(got_alias.name, "ngram.gguf")

    def test_model_delete_preserves_shared_gsq_engram_dfly_and_vision_until_last_build_removed(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            mdir = data / "models" / "hy4-flash"
            mdir.mkdir(parents=True)
            t1 = mdir / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
            t2 = mdir / "Hy4.1-flash-GSQ-RCO-IQ2_S.gguf"
            engram = mdir / hy4_gguf.GSQ_RCO_ENGRAM_FILE
            dfly = mdir / hy4_gguf.GSQ_RCO_DFLY_FILE
            vis = mdir / hy4_gguf.VISION_FILE
            t1.write_bytes(make_hy41_trunk((41, 16)))
            t2.write_bytes(make_hy41_trunk((41, 16, 18)))
            engram.write_bytes(make_engram_gguf(30))
            dfly.write_bytes(make_dfly_gguf(8))
            vis.write_bytes(make_mmproj_gguf())

            p1 = data / "packs" / "hy4-flash-gsq-rco-iq2_xxs"
            p2 = data / "packs" / "hy4-flash-gsq-rco-iq2_s"
            p1.mkdir(parents=True)
            p2.mkdir(parents=True)
            (p1 / "index.txt").write_text("ok", encoding="utf-8")
            (p2 / "index.txt").write_text("ok", encoding="utf-8")

            c1 = data / "strata-hy4-flash-gsq-rco-iq2_xxs.json"
            c2 = data / "strata-hy4-flash-gsq-rco-iq2_s.json"
            for cfg_p, trunk, pack, bname in (
                (c1, t1, p1, "GSQ-RCO-IQ2_XXS"),
                (c2, t2, p2, "GSQ-RCO-IQ2_S"),
            ):
                cfg_p.write_text(json.dumps({
                    "arch": "hy4-flash",
                    "model": bname,
                    "hy4_gguf_build": bname,
                    "hy4_engram": str(engram),
                    "hy4_dfly": str(dfly),
                    "hy4_vision": str(vis),
                    "args": [
                        "--native", str(trunk),
                        "--pack", str(pack),
                        "--engram", str(engram),
                        "--draft", "dfly",
                        "--draft-model", str(dfly),
                        "--vision-shard", str(vis),
                    ],
                }), encoding="utf-8")

            # Deleting build 1 while build 2 still exists MUST keep Engram, Q8 DFly, and Vision untouched!
            plan_one = model_delete.plan_delete(c1, all_configs=[c1, c2], managed_roots=[data])
            remove_names = {Path(x).name for x in plan_one["disk_files"]}
            shared_names = {Path(x).name for x in plan_one["kept_shared"]}
            self.assertIn(t1.name, remove_names)
            self.assertNotIn(engram.name, remove_names)
            self.assertNotIn(dfly.name, remove_names)
            self.assertNotIn(vis.name, remove_names)
            self.assertTrue({engram.name, dfly.name, vis.name}.issubset(shared_names), shared_names)

            # Deleting build 2 when it is the SOLE remaining config removes trunk + Engram + Q8 DFly + Vision cleanly.
            plan_last = model_delete.plan_delete(c2, all_configs=[c2], managed_roots=[data])
            last_remove = {Path(x).name for x in plan_last["disk_files"]}
            self.assertTrue({t2.name, engram.name, dfly.name, vis.name}.issubset(last_remove), last_remove)

    def test_optional_iq4_nl_engram_choice_reduces_footprint_and_deduplicates(self):
        import setup

        # Spec & metadata verification: 33.2 GiB (35.64 GB) IQ4_NL vs 118.2 GiB (126.9 GB) BF16
        self.assertEqual(hy4_gguf.normalize_engram_quant("iq4"), "iq4_nl")
        self.assertEqual(hy4_gguf.normalize_engram_quant("compact"), "iq4_nl")
        self.assertEqual(hy4_gguf.normalize_engram_quant("bf16"), "bf16")
        self.assertEqual(hy4_gguf.normalize_engram_quant(None), "bf16")

        bf16_spec = hy4_gguf.gsq_engram_spec("bf16")
        iq4_spec = hy4_gguf.gsq_engram_spec("iq4_nl")
        self.assertEqual(bf16_spec[0], hy4_gguf.GSQ_RCO_ENGRAM_FILE)
        self.assertEqual(iq4_spec[0], hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE)
        self.assertEqual(iq4_spec[1], 35_640_346_656)
        self.assertIn("Xylolabs/Hy4.1-flash-GGUF", hy4_gguf.url_of(hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE))
        self.assertEqual(hy4_gguf.url_of(hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE), hy4_gguf.GSQ_RCO_ENGRAM_IQ4_URL)

        # Files & download_gb drop by ~91 GB when iq4_nl is chosen
        files_bf16 = hy4_gguf.files_of("GSQ-RCO-IQ2_XXS", vision=False, dfly=True, engram_quant="bf16")
        files_iq4 = hy4_gguf.files_of("GSQ-RCO-IQ2_XXS", vision=False, dfly=True, engram_quant="iq4_nl")
        self.assertIn(hy4_gguf.GSQ_RCO_ENGRAM_FILE, files_bf16)
        self.assertIn(hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE, files_iq4)
        self.assertNotIn(hy4_gguf.GSQ_RCO_ENGRAM_FILE, files_iq4)
        dl_bf16 = hy4_gguf.download_gb("GSQ-RCO-IQ2_XXS", vision=False, dfly=True, engram_quant="bf16")
        dl_iq4 = hy4_gguf.download_gb("GSQ-RCO-IQ2_XXS", vision=False, dfly=True, engram_quant="iq4_nl")
        self.assertGreater(dl_bf16 - dl_iq4, 85.0)

        # gsq_rco_fit(build, ram_gb, vram_gb): 33.2 GiB iq4_nl fits RAM-resident on 64 GB RAM + 32 GB VRAM, whereas 118 GiB bf16 spills to hybrid/ssd
        fit_bf16 = hy4_gguf.gsq_rco_fit("GSQ-RCO-IQ2_XXS", 64.0, 32.0, engram_quant="bf16", platform="linux")
        fit_iq4 = hy4_gguf.gsq_rco_fit("GSQ-RCO-IQ2_XXS", 64.0, 32.0, engram_quant="iq4_nl", platform="linux")
        self.assertEqual(fit_bf16["engram_quant"], "bf16")
        self.assertEqual(fit_iq4["engram_quant"], "iq4_nl")
        self.assertEqual(fit_iq4["engram_tier"], "ram_resident")
        self.assertNotEqual(fit_bf16["engram_tier"], "ram_resident")

        # Launch CLI & Runner forward --engram-quant cleanly
        ap = argparse.ArgumentParser()
        launch_cmd.add_parsers(ap.add_subparsers(dest="cmd"))
        parsed = ap.parse_args(["launch", "--family", "hy4-flash", "--model", "GSQ-RCO-IQ2_XXS", "--engram-quant", "iq4_nl"])
        self.assertEqual(parsed.engram_quant, "iq4_nl")
        with Home():
            cat = catalog()
            s = S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-IQ2_XXS", engram_quant="iq4_nl")
            r = Runner(s, catalog=cat)
            sargs = r.setup_args()
            self.assertIn("--engram-quant", sargs)
            self.assertEqual(sargs[sargs.index("--engram-quant") + 1], "iq4_nl")

        # Deduplication reuses an existing Xylolabs Shard-2 IQ4_NL Engram without redownloading
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            engram_blob = make_engram_gguf(20)  # IQ4_NL
            fake_pins = {hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE: (len(engram_blob), hashlib.sha256(engram_blob).hexdigest())}
            existing = root / "Hy4.1-flash-IQ2_M-00002-of-00002.gguf"
            existing.write_bytes(engram_blob)
            dst = root / hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE
            with mock.patch.object(hy4_gguf, "pins", return_value=fake_pins):
                found = hy4_gguf.find_existing_gsq_engram(root, verify=False, expected_bytes=len(engram_blob), engram_quant="iq4_nl")
                self.assertEqual(found, existing)
                reused = hy4_gguf.deduplicate_gsq_engram(root, verify=False, expected_bytes=len(engram_blob), engram_quant="iq4_nl")
                self.assertEqual(reused, dst)
                self.assertTrue(dst.is_file())
                # setup.hy4_gguf_fetch verifies & returns without invoking download
                args = argparse.Namespace(gguf_dir=None, vision="auto", drafter=None, mtp=None, engram_quant="iq4_nl")
                with mock.patch.object(setup, "download", side_effect=AssertionError("must not download")):
                    got = setup.hy4_gguf_fetch(args, hy4_gguf.GSQ_RCO_ENGRAM_IQ4_FILE, root, own=False, build="GSQ-RCO-IQ2_XXS")
                self.assertEqual(got, dst)


if __name__ == "__main__":
    unittest.main()
