"""Tests for Qwen4-35B-A3B opt-in DFlash2 drafting (RadixArk/Qwen4-35B-A3B-Dflash2) on NVIDIA."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from serve import qwen4_kind, server
from strata_cli import drafting_cmd
from strata_control import acquisition, drafting, drafting_fetch, qwen4_family


def _write_fake_q4lite_exe(folder: Path, *, with_dflash2: bool = True) -> Path:
    """Create an executable script reporting `strata-q4-lite --features` (with or without `dflash2=1`)."""
    folder.mkdir(parents=True, exist_ok=True)
    feat = "features vision=1 mtp=1 loop=1 parallel=1 serve=1" + (" dflash2=1" if with_dflash2 else "") + " version=0.1.76"
    if os.name == "nt":
        exe = folder / "strata-q4-lite.cmd"
        exe.write_text(f"@echo off\r\nif \"%1\"==\"--features\" (\r\n  echo {feat}\r\n  exit /b 0\r\n)\r\nexit /b 2\r\n", encoding="utf-8")
    else:
        exe = folder / "strata-q4-lite"
        exe.write_text(f"#!/bin/sh\nif [ \"$1\" = \"--features\" ]; then\n  echo \"{feat}\"\n  exit 0\nfi\nexit 2\n", encoding="utf-8")
        exe.chmod(0o755)
    return exe


def _write_fake_gguf_exe(folder: Path, *, with_qwen4_df2: bool = True) -> Path:
    """Create a stub `strata` binary carrying (or lacking) the Qwen4 DF2P geometry and `--draft-tap` markers."""
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / ("strata.exe" if os.name == "nt" else "strata")
    blob = bytearray(b"strata stub\n--mtp-draft-vocab FILE (or --mtp DIR\n--draft-fallback\nselector codebooks: Q4_0 rows\n")
    if with_qwen4_df2:
        blob += b"--draft-tap\n512-wide GEMM tiles\n"
    exe.write_bytes(bytes(blob))
    return exe


def _seed_qwen4_selq4_pack(data_dir: Path) -> Path:
    """Write a marker-verified Qwen4 selq4 pack stub at the pinned size so start-time `.ok` fast-path succeeds."""
    pack = drafting.qwen4_converted_path(data_dir)
    pack.parent.mkdir(parents=True, exist_ok=True)
    with pack.open("wb") as fh:
        fh.truncate(drafting.QWEN4_CONVERTED_BYTES)
    stat = pack.stat()
    marker = pack.with_name(pack.name + ".ok")
    marker.write_text(
        json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": drafting.QWEN4_CONVERTED_SHA256}),
        encoding="utf-8",
    )
    drafting.provide_vocab(data_dir)
    return pack


class Qwen4Dflash2PinAndOfferTests(unittest.TestCase):
    def test_pins_and_filenames_are_distinct_from_flash_next(self) -> None:
        self.assertEqual(drafting.QWEN4_REPO, "RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertEqual(drafting.QWEN4_REVISION, "e2d573467f835d61d460885e34eb2b0fdd52f187")
        self.assertEqual(drafting.QWEN4_LICENSE, "Apache-2.0")
        self.assertNotEqual(drafting.QWEN4_PACK_NAME, drafting.PACK_NAME)
        self.assertNotEqual(drafting.QWEN4_CONVERTED_NAME, drafting.CONVERTED_NAME)
        for _name, size, sha in drafting.QWEN4_FILES:
            self.assertGreater(size, 0)
            self.assertEqual(len(sha), 64)
        self.assertEqual(len(drafting.QWEN4_PACK_SHA256), 64)
        self.assertEqual(len(drafting.QWEN4_CONVERTED_SHA256), 64)

    def test_mtp_remains_auto_default_for_qwen4(self) -> None:
        for model in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-ultra", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-iq2_s"):
            self.assertEqual(
                drafting.choice_of("auto", model_name=model, backend="cuda", archs=["sm_120"], vram_mib=32768),
                "mtp",
                model,
            )

    def test_sycl_qwen4_gguf_explicit_pack_replaces_only_generated_width(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = _write_fake_gguf_exe(Path(tmp))
            bmg = str(drafting.QWEN4_GGUF_WINDOW)
            for arch, generated, explicit, expected in (
                ("arc_b", None, None, bmg),
                ("arc_b", "2", None, bmg),
                ("arc_b", "3", None, bmg),
                ("arc_b", "2", "4", "4"),
            ):
                args = ["--native", "qwen4.gguf", "--draft-model", "qwen4.pack", "--mtp-draft-vocab", "vocab.bin"]
                if generated is not None:
                    args += ["--spec", generated]
                cfg = {
                    "arch": qwen4_family.ARCH, "drafting": "dflash2", "args": args,
                    "user_args": ["--spec", explicit] if explicit else [],
                }
                decision = drafting.apply(cfg, backend="sycl", archs=[arch], slots=1, engine=exe)
                self.assertEqual(decision.drafter, "dflash2")
                self.assertEqual(cfg["args"].count("--spec"), 1)
                self.assertEqual(drafting._flag_value(cfg["args"], "--spec"), expected)

    def test_sycl_qwen4_dflash2_slots_require_engine_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current = _write_fake_gguf_exe(root / "current")
            with current.open("ab") as out:
                out.write(b"SYCL DFlash2 slot batching:")
            two_slots = _write_fake_gguf_exe(root / "two-slots")
            with two_slots.open("ab") as out:
                out.write(b"SYCL DFlash2 two-slot batching:")
            legacy = _write_fake_gguf_exe(root / "legacy")
            for exe, slots, arch, stages, expected in (
                (current, 2, "arc_b", 1, True),
                (current, 3, "arc_b", 1, True),
                (current, 4, "arc_b", 1, True),
                (current, 8, "arc_b", 1, True),
                (current, 9, "arc_b", 1, False),
                (current, 2, "arc_a", 1, False),
                (current, 2, "arc_b", 2, False),
                (two_slots, 2, "arc_b", 1, True),
                (two_slots, 3, "arc_b", 1, False),
                (legacy, 2, "arc_b", 1, False),
                (legacy, 1, "arc_b", 1, True),
            ):
                with self.subTest(exe=exe, slots=slots, arch=arch, stages=stages):
                    cfg = {"arch": qwen4_family.ARCH, "drafting": "dflash2",
                           "args": ["--native", "qwen4.gguf", "--draft-model", "qwen4.pack", "--mtp-draft-vocab", "vocab.bin"]}
                    decision = drafting.apply(cfg, backend="sycl", archs=[arch], slots=slots, engine=exe, stages=stages)
                    self.assertEqual(decision.drafter == "dflash2", expected)
                    self.assertEqual("--draft" in cfg["args"], expected)

    def test_offered_only_on_nvidia_sm75_plus_with_capable_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4_new = _write_fake_q4lite_exe(root / "new_q4", with_dflash2=True)
            q4_old = _write_fake_q4lite_exe(root / "old_q4", with_dflash2=False)
            gguf_new = _write_fake_gguf_exe(root / "new_gguf", with_qwen4_df2=True)
            gguf_old = _write_fake_gguf_exe(root / "old_gguf", with_qwen4_df2=False)
            for p in (q4_new.parent, q4_old.parent, gguf_new.parent, gguf_old.parent):
                p.mkdir(parents=True, exist_ok=True)
            q4_new = _write_fake_q4lite_exe(root / "new_q4", with_dflash2=True)
            q4_old = _write_fake_q4lite_exe(root / "old_q4", with_dflash2=False)
            gguf_new = _write_fake_gguf_exe(root / "new_gguf", with_qwen4_df2=True)
            gguf_old = _write_fake_gguf_exe(root / "old_gguf", with_qwen4_df2=False)

            for arch in ("sm_75", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121"):
                sup_s = drafting.qwen4_hardware_support("cuda", [arch], "qwen4-35b-a3b-compact", engine=q4_new, strata_tier=True)
                sup_g = drafting.qwen4_hardware_support("cuda", [arch], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_new, strata_tier=False)
                self.assertTrue(sup_s.can_run, arch)
                self.assertTrue(sup_g.can_run, arch)
                expected_level = "tested" if arch in ("sm_86", "sm_89", "sm_120") else "untested"
                self.assertEqual(sup_s.level, expected_level, arch)
                self.assertEqual(sup_g.level, expected_level, arch)

            # Intel Arc SYCL is offered when the installed SYCL engine carries Qwen4 DFlash2 capability
            for arch in ("bmg-g31", "acm-g10"):
                sup_sy_s = drafting.qwen4_hardware_support("sycl", [arch], "qwen4-35b-a3b-compact", engine=q4_new, strata_tier=True)
                sup_sy_g = drafting.qwen4_hardware_support("sycl", [arch], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_new, strata_tier=False)
                self.assertTrue(sup_sy_s.can_run, arch)
                self.assertTrue(sup_sy_g.can_run, arch)
                self.assertFalse(drafting.qwen4_hardware_support("sycl", [arch], "qwen4-35b-a3b-compact", engine=q4_old, strata_tier=True).can_run, arch)
                self.assertFalse(drafting.qwen4_hardware_support("sycl", [arch], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_old, strata_tier=False).can_run, arch)

            # 0.2.33: Pascal and Volta on the CUDA 12 engine (measured, QWEN4_OLD_NVIDIA_SM): offered by name; Pascal says slower, Volta tested
            for arch, level in (("sm_60", "slower"), ("sm_61", "slower"), ("sm_70", "tested")):
                sup_s = drafting.qwen4_hardware_support("cuda", [arch], "qwen4-35b-a3b-compact", engine=q4_new, strata_tier=True)
                sup_g = drafting.qwen4_hardware_support("cuda", [arch], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_new, strata_tier=False)
                self.assertTrue(sup_s.can_run and sup_g.can_run, arch)
                self.assertEqual((sup_s.level, sup_g.level), (level, level), arch)

            # Apple silicon (Metal, MAC-DF2): offered for both Mac routes (the .strata tiers and the GGUF builds both run `strata`, strata_tier False) when the installed engine
            # carries the Qwen4 geometry and --draft-tap markers; an engine from before that (0.1.81) is not offered it; "tested" (measured on an M5 Max)
            for strata_tier in (False,):
                for name in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-q4_k_s"):
                    sup_m = drafting.qwen4_hardware_support("metal", [], name, engine=gguf_new, strata_tier=strata_tier)
                    self.assertTrue(sup_m.can_run, name)
                    self.assertEqual(sup_m.level, "tested", name)
                    self.assertFalse(drafting.qwen4_hardware_support("metal", [], name, engine=gguf_old, strata_tier=strata_tier).can_run, name)
            empty = root / "no_components"
            for build in ("Compact", "Balanced", "Ultra", "UD-Q4_K_XL", "GSQ-RCO-Q4_K_S"):
                self.assertTrue(qwen4_family.dflash2_ready(build, "metal", [], empty), build)

            # Older NVIDIA (Maxwell sm_52, Volta's Xavier sm_72) and AMD archs of no DFlash2 class (QWEN4_HIP_DF2_CLASSES, test_amd_one_0233) are never offered
            for be, arch in (("cuda", "sm_52"), ("cuda", "sm_72"), ("hip", "gfx906"), ("hip", "gfx90a")):
                self.assertFalse(drafting.qwen4_hardware_support(be, [arch], "qwen4-35b-a3b-compact", engine=q4_new, strata_tier=True).can_run, (be, arch))
                self.assertFalse(drafting.qwen4_hardware_support(be, [arch], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_new, strata_tier=False).can_run, (be, arch))
                self.assertFalse(qwen4_family.dflash2_ready("Compact", be, [arch]), (be, arch))
                self.assertFalse(qwen4_family.dflash2_ready("UD-Q4_K_XL", be, [arch]), (be, arch))

            # Capable hardware with older binaries lacking Qwen4 DFlash2 capability -> not offered
            self.assertFalse(drafting.qwen4_hardware_support("cuda", ["sm_120"], "qwen4-35b-a3b-compact", engine=q4_old, strata_tier=True).can_run)
            self.assertFalse(drafting.qwen4_hardware_support("cuda", ["sm_120"], "qwen4-35b-a3b-ud-q4_k_xl", engine=gguf_old, strata_tier=False).can_run)


class Qwen4Dflash2FetchTests(unittest.TestCase):
    def test_ensure_qwen4_packs_synthetic_files_and_coexists_with_flash_next(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            fn_pack = drafting.converted_path(data_dir)
            fn_pack.parent.mkdir(parents=True, exist_ok=True)
            fn_pack.write_bytes(b"flash-next-pack-untouched")

            cfg_bytes = json.dumps({"num_hidden_layers": 5, "hidden_size": 2048}).encode("utf-8")
            st_bytes = b"synthetic-safetensors"
            spec = (
                ("config.json", len(cfg_bytes), hashlib.sha256(cfg_bytes).hexdigest()),
                ("model.safetensors", len(st_bytes), hashlib.sha256(st_bytes).hexdigest()),
            )

            def fake_download(url: str, dest: Path, **_kw):
                payload = cfg_bytes if url.endswith("config.json") else st_bytes
                dest.write_bytes(payload)

            fake_packer = SimpleNamespace(
                pack=lambda st, cf, out, **_kw: Path(out).write_bytes(b"DF2P-qwen4-synthetic"),
                convert_selector_q4=lambda src, out, **_kw: Path(out).write_bytes(b"DF2P-qwen4-selq4"),
            )
            with (
                mock.patch.dict(os.environ, {"STRATA_NO_ACQUIRE": ""}, clear=False),
                mock.patch.object(drafting_fetch, "online", return_value=True),
                mock.patch.object(drafting_fetch.transfer, "download", side_effect=fake_download),
                mock.patch.object(drafting_fetch, "_packer", return_value=fake_packer),
            ):
                out = drafting_fetch.ensure_qwen4(data_dir, base_url="https://example.invalid/df2/", files=spec)

            self.assertEqual(out, drafting.qwen4_target_path(data_dir))
            self.assertEqual(out.read_bytes(), b"DF2P-qwen4-synthetic")
            self.assertTrue((data_dir / drafting.FOLDER / drafting.VOCAB_NAME).is_file())
            self.assertEqual(fn_pack.read_bytes(), b"flash-next-pack-untouched")

    def test_plan_and_cli_serves_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            q4_exe = _write_fake_q4lite_exe(root, with_dflash2=True)
            p = drafting_fetch.plan(data_dir, q4_exe, model_name="qwen4-35b-a3b-compact", backend="cuda", archs=["sm_120"])
            self.assertFalse(p["ready"])
            self.assertEqual(p["repo"], drafting.QWEN4_REPO)
            self.assertEqual(p["revision"], drafting.QWEN4_REVISION)
            self.assertAlmostEqual(p["gb"], drafting.QWEN4_DOWNLOAD_GB)

            cfg_file = root / "strata-qwen4-35b-a3b-compact.json"
            cfg_file.write_text(json.dumps({
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": qwen4_family.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "args": ["--model", str(data_dir / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Compact.strata")],
                "drafting": "dflash2",
            }), encoding="utf-8")

            with (
                mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx906"])),          # an AMD card of no DFlash2 class
                mock.patch.object(drafting, "installed_qwen4_engine_exe", return_value=q4_exe),
                mock.patch("sys.stdout.write") as out_hip,
            ):
                buf: list[str] = []
                out_hip.side_effect = buf.append
                rc = drafting_cmd.run(SimpleNamespace(
                    drafting_command="plan", data_dir=str(data_dir), config=str(cfg_file),
                    family=None, model=None, mode="dflash2", no_split=False, engines_unloading=False, output="json",
                ))
                self.assertEqual(rc, 0)
                parsed_hip = json.loads("".join(buf))
                self.assertFalse(parsed_hip["serves"])
                self.assertEqual(parsed_hip["drafter"], "off")
                self.assertFalse(parsed_hip["mtp_needed"])


class Qwen4Dflash2ServerArgvTests(unittest.TestCase):
    def test_not_selected_leaves_both_engines_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            _seed_qwen4_selq4_pack(data_dir)
            m_dir = data_dir / "models" / "qwen4-35b-a3b"
            m_dir.mkdir(parents=True, exist_ok=True)
            model_s = m_dir / "Qwen4-35B-A3B-Compact.strata"
            ple_s = m_dir / "Qwen4-35B-A3B-PLE-Q4.gguf"
            mtp_s = m_dir / "Qwen4-35B-A3B-MTP.strata"
            for f in (model_s, ple_s, mtp_s):
                f.write_bytes(b"stub")

            cfg_strata = {
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": qwen4_family.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "args": ["--model", str(model_s), "--ple-gguf", str(ple_s), "--max-ctx", "131072", "--kv", "int8"],
                "qwen4_mtp": str(mtp_s),
                "qwen4_mtp_mode": "auto",
                "drafting": "off",
            }
            argv_s = qwen4_kind.strata_engine_args(cfg_strata, announce=False)
            self.assertNotIn("--draft", argv_s)
            self.assertIn("--mtp", argv_s)
            self.assertEqual(argv_s[argv_s.index("--mtp") + 1], str(mtp_s))

            mtp_rt = m_dir / "mtp-rt"
            mtp_rt.mkdir(parents=True, exist_ok=True)
            (mtp_rt / "dense.bin").write_bytes(b"stub")
            trunk = m_dir / "trunk40.gguf"
            shard2 = m_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            prof = m_dir / "expert-profile-40x256.bin"
            pack_dir = data_dir / "packs" / "qwen4-35b-a3b-ud-q4_k_xl"
            pack_dir.mkdir(parents=True, exist_ok=True)
            for f in (trunk, shard2, prof):
                f.write_bytes(b"stub")

            cfg_gguf = {
                "exe": "component:strata-q4-lite",
                "arch": qwen4_family.ARCH,
                "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "args": qwen4_family.gguf_engine_args(trunk, shard2, pack=pack_dir, profile=prof, ctx=131072, kv="int8", backend="cuda"),
                "qwen4_mtp": str(mtp_rt),
                "qwen4_mtp_mode": "auto",
                "drafting": "off",
            }
            with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
                argv_g = server.engine_args(cfg_gguf, announce=False)
            self.assertNotIn("--draft", argv_g)
            self.assertIn("--mtp", argv_g)
            self.assertEqual(argv_g[argv_g.index("--mtp") + 1], str(mtp_rt))

    def test_selected_emits_dflash2_flags_and_omits_mtp_on_both_engines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            pack_df2 = _seed_qwen4_selq4_pack(data_dir)
            q4_exe = _write_fake_q4lite_exe(root, with_dflash2=True)
            gguf_exe = _write_fake_gguf_exe(root, with_qwen4_df2=True)

            m_dir = data_dir / "models" / "qwen4-35b-a3b"
            m_dir.mkdir(parents=True, exist_ok=True)
            model_s = m_dir / "Qwen4-35B-A3B-Compact.strata"
            ple_s = m_dir / "Qwen4-35B-A3B-PLE-Q4.gguf"
            mtp_s = m_dir / "Qwen4-35B-A3B-MTP.strata"
            for f in (model_s, ple_s, mtp_s):
                f.write_bytes(b"stub")

            cfg_strata = {
                "exe": str(q4_exe),
                "arch": qwen4_family.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "args": ["--model", str(model_s), "--ple-gguf", str(ple_s), "--max-ctx", "131072", "--kv", "int8"],
                "qwen4_mtp": str(mtp_s),
                "qwen4_mtp_mode": "auto",
                "drafting": "dflash2",
            }
            with (
                mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])),
                mock.patch.object(qwen4_family, "card_vram_gib", return_value=24.0),
                mock.patch.object(qwen4_family, "parallel_offered", return_value=True),
            ):
                argv_s = qwen4_kind.strata_engine_args(cfg_strata, str(q4_exe), announce=False)
            self.assertNotIn("--mtp", argv_s)
            self.assertEqual(argv_s[argv_s.index("--draft") + 1], "dflash2")
            self.assertEqual(argv_s[argv_s.index("--draft-model") + 1], str(pack_df2))
            self.assertEqual(argv_s[argv_s.index("--draft-tap") + 1], "block-input")
            self.assertEqual(argv_s[argv_s.index("--draft-fallback") + 1], "none")
            self.assertEqual(argv_s[argv_s.index("--spec") + 1], "5")
            self.assertEqual(argv_s[argv_s.index("--draft-conf") + 1], "0.5")
            self.assertIn("--mtp-draft-vocab", argv_s)
            self.assertNotIn("--parallel", argv_s)

            # Explicit parallel > 1 on strata-q4-lite (AMD: the only backend that still has it, owner 2026-12-14) falls back cleanly to MTP
            with (
                mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])),
                mock.patch.object(qwen4_family, "card_vram_gib", return_value=24.0),
                mock.patch.object(qwen4_family, "parallel_offered", return_value=True),
            ):
                argv_s_par = qwen4_kind.strata_engine_args({**cfg_strata, "parallel": 4, "backend": "hip"}, str(q4_exe), announce=False)
            self.assertNotIn("--draft", argv_s_par)
            self.assertIn("--mtp", argv_s_par)
            self.assertEqual(argv_s_par[argv_s_par.index("--parallel") + 1], "4")

            # Older strata-q4-lite lacking dflash2=1 falls back cleanly to MTP without sending unknown flags
            q4_old = _write_fake_q4lite_exe(root / "old", with_dflash2=False) if (root / "old").mkdir() or True else q4_exe
            with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
                argv_s_old = qwen4_kind.strata_engine_args({**cfg_strata, "exe": str(q4_old)}, str(q4_old), announce=False)
            self.assertNotIn("--draft", argv_s_old)
            self.assertIn("--mtp", argv_s_old)

            # GGUF strata engine with DFlash2 (including --parallel 4 per-slot drafting!)
            mtp_rt = m_dir / "mtp-rt"
            mtp_rt.mkdir(parents=True, exist_ok=True)
            (mtp_rt / "dense.bin").write_bytes(b"stub")
            trunk = m_dir / "trunk40.gguf"
            shard2 = m_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            prof = m_dir / "expert-profile-40x256.bin"
            pack_dir = data_dir / "packs" / "qwen4-35b-a3b-ud-q4_k_xl"
            pack_dir.mkdir(parents=True, exist_ok=True)
            for f in (trunk, shard2, prof):
                f.write_bytes(b"stub")

            cfg_gguf = {
                "exe": str(gguf_exe),
                "arch": qwen4_family.ARCH,
                "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "args": qwen4_family.gguf_engine_args(trunk, shard2, pack=pack_dir, profile=prof, ctx=131072, kv="int8", backend="cuda"),
                "qwen4_mtp": str(mtp_rt),
                "qwen4_mtp_mode": "auto",
                "drafting": "dflash2",
                "parallel": 4,
            }
            with (
                mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])),
                mock.patch.object(server, "drafting_vram_mib", return_value=24576.0),
            ):
                argv_g = server.engine_args(cfg_gguf, str(gguf_exe), announce=False)
            self.assertNotIn("--mtp", argv_g)
            self.assertNotIn("--spec-min-p", argv_g)
            self.assertEqual(argv_g[argv_g.index("--draft") + 1], "dflash2")
            self.assertEqual(argv_g[argv_g.index("--draft-model") + 1], str(pack_df2))
            self.assertEqual(argv_g[argv_g.index("--draft-tap") + 1], "block-input")
            self.assertEqual(argv_g[argv_g.index("--spec") + 1], "6")
            self.assertEqual(argv_g[argv_g.index("--draft-conf") + 1], "0.35")
            self.assertEqual(argv_g[argv_g.index("--batch") + 1], "4")

            # Missing pack falls back cleanly to MTP on both engines
            pack_df2.unlink()
            pack_df2.with_name(pack_df2.name + ".ok").unlink(missing_ok=True)
            with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
                argv_s_miss = qwen4_kind.strata_engine_args(cfg_strata, str(q4_exe), announce=False)
                argv_g_miss = server.engine_args({**cfg_gguf, "parallel": 1}, str(gguf_exe), announce=False)
            self.assertNotIn("--draft", argv_s_miss)
            self.assertIn("--mtp", argv_s_miss)
            self.assertNotIn("--draft", argv_g_miss)
            self.assertIn("--mtp", argv_g_miss)


class Qwen4Dflash2ReasonTests(unittest.TestCase):
    """0.2.33 (owner: everyone can select DFlash2): the menu never hides DFlash2; where it cannot run, Control gives one line why."""

    def test_no_reason_where_it_can_run(self) -> None:
        with mock.patch.object(qwen4_family, "dflash2_ready", return_value=True):
            for be, arch in (("cuda", "sm_120"), ("hip", "gfx1201"), ("metal", None), ("sycl", None), ("cuda", "sm_61")):
                self.assertIsNone(qwen4_family.dflash2_reason("GSQ-RCO-Q4_K_S", be, [arch] if arch else None), (be, arch))

    def test_reason_follows_the_gate_per_backend(self) -> None:
        with mock.patch.object(qwen4_family, "dflash2_ready", return_value=False):
            cases = {("cuda", "sm_61"): qwen4_family.DF2_REASON_OLD_NVIDIA, ("cuda", "sm_70"): qwen4_family.DF2_REASON_OLD_NVIDIA,
                     ("cuda", "sm_120"): qwen4_family.DF2_REASON_ENGINE, ("cuda", None): qwen4_family.DF2_REASON_ENGINE,
                     ("hip", "gfx1030"): qwen4_family.DF2_REASON_AMD, ("hip", "gfx1100"): qwen4_family.DF2_REASON_AMD,
                     ("metal", None): qwen4_family.DF2_REASON_ENGINE, ("sycl", None): qwen4_family.DF2_REASON_ENGINE}     # Mac: MAC-DF2, only an old engine says no
            for (be, arch), want in cases.items():
                for build in ("GSQ-RCO-Q4_K_S", "UD-Q4_K_XL", "Compact"):
                    self.assertEqual(qwen4_family.dflash2_reason(build, be, [arch] if arch else None), want, (build, be, arch))

    def test_every_reason_is_one_short_line_and_unknown_builds_have_none(self) -> None:
        for line in (qwen4_family.DF2_REASON_AMD, qwen4_family.DF2_REASON_MAC, qwen4_family.DF2_REASON_OLD_NVIDIA,
                     qwen4_family.DF2_REASON_ENGINE, qwen4_family.DF2_REASON_OTHER):
            self.assertTrue(line.endswith(".") and "\n" not in line and len(line) <= 80, line)
            self.assertIn("DFlash2", line)
        self.assertIsNone(qwen4_family.dflash2_reason("not-a-build", "hip", ["gfx1100"]))

    def test_the_catalog_passes_the_card_class_to_the_gate_and_carries_the_note(self) -> None:
        """tools/strata_mcp.py: sm_NN on NVIDIA, the gfx name on AMD (AMD-ONE's per-class gate reads it), and the note next to dflash2_ready."""
        here = Path(__file__).resolve()
        root = next(p for p in here.parents if (p / "tools" / "strata_mcp.py").is_file())
        text = (root / "tools" / "strata_mcp.py").read_text(encoding="utf-8")
        self.assertIn('"dflash2_note": qwen4_family.dflash2_reason(build, backend, self._qwen4_df2_archs(backend, arch)),', text)
        self.assertIn('"dflash2_ready": qwen4_family.dflash2_ready(build, backend, self._qwen4_df2_archs(backend, arch)),', text)
        self.assertIn('return [str(arch).split(":")[0].lower()]', text)

    def test_the_real_gate_on_a_closed_card_gives_a_reason(self) -> None:
        """Without mocks: an NVIDIA card below sm_75 that was not measured (Maxwell sm_52) is closed (drafting.qwen4_cuda_arch_ok), so it gets the older-card line."""
        self.assertEqual(qwen4_family.dflash2_reason("GSQ-RCO-Q4_K_S", "cuda", ["sm_52"]), qwen4_family.DF2_REASON_OLD_NVIDIA)

    def test_pascal_and_volta_by_name_only_auto_unchanged_and_the_pascal_note(self) -> None:
        """0.2.33 gate (KQV measurement): DFlash2 by name on sm_60 / 61 / 70; Auto keeps what 0.2.32 chose (the MTP, or plain where qwen4_auto_plain says so); Pascal gets the slower note."""
        for sm in ("sm_60", "sm_61", "sm_70"):
            self.assertTrue(drafting.qwen4_cuda_arch_ok("cuda", [sm]), sm)
            for model in ("qwen4-35b-a3b-gsq-rco-q4_k_s", "qwen4-35b-a3b-ud-q4_k_xl"):
                self.assertEqual(drafting.choice_of("dflash2", model_name=model, backend="cuda", archs=[sm]), "dflash2", (sm, model))
                self.assertEqual(drafting.choice_of("auto", model_name=model, backend="cuda", archs=[sm]), "mtp", (sm, model))
                self.assertEqual(drafting.choice_of("mtp", model_name=model, backend="cuda", archs=[sm]), "mtp", (sm, model))
        for sm in ("sm_52", "sm_72"):
            self.assertFalse(drafting.qwen4_cuda_arch_ok("cuda", [sm]), sm)
            self.assertEqual(drafting.choice_of("dflash2", model_name="qwen4-35b-a3b-gsq-rco-q4_k_s", backend="cuda", archs=[sm]), "mtp", sm)
        with mock.patch.object(qwen4_family, "dflash2_ready", return_value=True):
            self.assertEqual(qwen4_family.dflash2_hint("GSQ-RCO-Q4_K_S", "cuda", ["sm_61"]), qwen4_family.DF2_HINT_SLOWER)
            self.assertEqual(qwen4_family.dflash2_hint("GSQ-RCO-Q4_K_S", "cuda", ["sm_60"]), qwen4_family.DF2_HINT_SLOWER)
            for sm in ("sm_70", "sm_86", "sm_120"):
                self.assertIsNone(qwen4_family.dflash2_hint("GSQ-RCO-Q4_K_S", "cuda", [sm]), sm)
        with mock.patch.object(qwen4_family, "dflash2_ready", return_value=False):
            self.assertIsNone(qwen4_family.dflash2_hint("GSQ-RCO-Q4_K_S", "cuda", ["sm_61"]), "a card that cannot run it has the reason, not the hint")


class Qwen4MetalDflash2Tests(unittest.TestCase):
    """MAC-DF2: a Mac (Metal) start of a Qwen4 build with Drafting DFlash2 named.  Both Mac routes (the .strata tier converted to a qwen4exp GGUF, and the GGUF build) run `strata`."""

    def _seed(self, root: Path):
        data_dir = root / "data"
        pack_df2 = _seed_qwen4_selq4_pack(data_dir)
        m_dir = data_dir / "models" / "qwen4-35b-a3b"
        m_dir.mkdir(parents=True, exist_ok=True)
        mtp_rt = m_dir / "mtp" / "rt"      # a Mac: the runtime folder and the converted GGUF beside it (qwen4_family.mtp_files_missing metal)
        mtp_rt.mkdir(parents=True, exist_ok=True)
        (mtp_rt / "dense.bin").write_bytes(b"stub")
        (mtp_rt.parent / qwen4_family.METAL_MTP_GGUF).write_bytes(b"stub")
        trunk = m_dir / "trunk40.gguf"
        shard2 = m_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
        prof = m_dir / "expert-profile-40x256.bin"
        pack_dir = data_dir / "packs" / "qwen4-35b-a3b-gsq-rco-q4_k_s"
        pack_dir.mkdir(parents=True, exist_ok=True)
        for f in (trunk, shard2, prof):
            f.write_bytes(b"stub")
        return data_dir, pack_df2, mtp_rt, trunk, shard2, prof, pack_dir

    def _argv(self, cfg: dict, exe: Path) -> list[str]:
        with (
            mock.patch.object(drafting, "hardware_for", return_value=("metal", [])),
            mock.patch.object(server, "drafting_vram_mib", return_value=None),
        ):
            return server.engine_args(cfg, str(exe), announce=False)

    def test_named_dflash2_on_a_mac_starts_the_drafter_on_both_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, pack_df2, mtp_rt, trunk, shard2, prof, pack_dir = self._seed(root)
            exe_new = _write_fake_gguf_exe(root / "new", with_qwen4_df2=True)
            exe_old = _write_fake_gguf_exe(root / "old", with_qwen4_df2=False)
            tier_pack = data_dir / "models" / "qwen4-35b-a3b" / qwen4_family.METAL_SUBDIR / "compact" / "pack"      # a Mac tier's own layout (metal_paths): the data folder is above "models"
            tier_pack.mkdir(parents=True, exist_ok=True)
            self.assertEqual(drafting.data_dir_of(["--pack", str(tier_pack)]), data_dir)
            self.assertEqual(drafting.data_dir_of(["--pack", str(data_dir / "packs" / "x")]), data_dir)
            for name, build in (("qwen4-35b-a3b-gsq-rco-q4_k_s", "GSQ-RCO-Q4_K_S"), ("qwen4-35b-a3b-compact", "Compact")):
                cfg = {
                    "exe": str(exe_new),
                    "arch": qwen4_family.ARCH,
                    "model_name": name,
                    "backend": "metal",
                    "args": qwen4_family.gguf_engine_args(trunk, shard2, pack=tier_pack if build == "Compact" else pack_dir, profile=prof, ctx=32768, kv="int8", backend="metal"),
                    "qwen4_mtp": str(mtp_rt),
                    "qwen4_mtp_mode": "auto",
                    "drafting": "dflash2",
                }
                argv = self._argv(cfg, exe_new)
                self.assertNotIn("--mtp", argv, build)
                self.assertEqual(argv[argv.index("--draft") + 1], "dflash2", build)
                self.assertEqual(argv[argv.index("--draft-model") + 1], str(pack_df2), build)
                self.assertEqual(argv[argv.index("--draft-tap") + 1], "block-input", build)
                self.assertEqual(argv[argv.index("--draft-fallback") + 1], "none", build)
                self.assertIn("--mtp-draft-vocab", argv, build)
                self.assertEqual(argv[argv.index("--spec") + 1], "4", build)            # the Mac window (QWEN4_METAL_WINDOW), measured on m1002
                self.assertEqual(argv[argv.index("--draft-conf") + 1], "0.35", build)
                # an engine from before MAC-DF2 (no Qwen4 geometry marker) keeps the MTP, said once, and sends no DFlash2 flag
                old = self._argv({**cfg, "exe": str(exe_old)}, exe_old)
                self.assertNotIn("--draft", old, build)
                self.assertIn("--mtp", old, build)
                # Auto stays the MTP on a Mac (not changed by MAC-DF2)
                auto = self._argv({**cfg, "drafting": "auto"}, exe_new)
                self.assertNotIn("--draft", auto, build)
                self.assertIn("--mtp", auto, build)


if __name__ == "__main__":
    unittest.main()
