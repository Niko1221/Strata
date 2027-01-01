"""Tests for Qwen4-35B-A3B `.strata` builds on the main `strata` engine (STRATA_QWEN4_ON_MAIN / capability strata_on_main).

Verifies:
1. ONE ENGINE (owner decision 2026-12-14, release 0.2.32; AMD 2026-12-16, release 0.2.34): every tier runs on the main `strata` on NVIDIA, AMD and Intel Arc whatever the retired switch
   STRATA_QWEN4_ON_MAIN or the engine manifest says; a Mac is its own conversion.
2. The main route of a tier on CUDA / HIP / SYCL (`main_paths`, `main_engine_args`, `MAIN_ENV`, calibrated hot-expert profile).
3. Parallel > 1 never changes the route (no backend has strata-q4-lite).
4. Disk-space check (`need + 5 GB` headroom) refuses with one plain sentence and stays cleanly on `strata-q4-lite`.
5. `setup.qwen4_main_prepare` and lazy `qwen4_main_prepare_if_needed` invoke the exact conversion chain (`Q4S_ROT=0`,
   `iq_pack --compat-bf16`, `qwen4_strata_pack_fix --q4s --strata`, `write_main_profile`, `qwen4_mtp_strata_rt`,
   `qwen4_vision_strata_to_gguf`) and skip fresh outputs.
6. `serve/qwen4_kind.py` routes converted `.strata` tiers via the `strata` main dialect: `/health` reports `images: true`
   when `vision` (`mmproj`) is present, MTP points at `<D>/mtp/rt` (and degrades if `MTP.strata` is deleted), and Loop
   passes `--loop-adapter ... --loop-passes 2 --loop-coda compact|universal` + `loop_direct_default`.
7. `qwen4_fit.py` `on_main=True` RAM page-cache spill mode and `STRATA_QWEN4_SPILL_GGUF=1` stopgap rule.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as FIT  # noqa: E402


def _fake_component(version: str = "0.1.79", features=None):
    return [SimpleNamespace(version=version, exe=Path("/eng/strata.exe"), raw={"features": features or []})]


class TestQwen4OnMainSwitchAndRouting(unittest.TestCase):
    def test_default_behavior_is_the_main_route_on_nvidia_amd_and_intel_and_unchanged_on_the_mac(self):
        env = {}
        with mock.patch("strata_control.shape_engine.installed", return_value=_fake_component("0.1.78", [])):
            self.assertFalse(F.qwen4_on_main_enabled(env=env))                    # no build named: nothing to judge
            for b in F.BUILDS:
                for be in ("cuda", "hip", "sycl"):                                # one engine (owner 2026-12-14; AMD 2026-12-16): the main route, whatever the engine manifest declares
                    self.assertTrue(F.uses_main_converter(b, be, env=env))
                    self.assertEqual(F.program_for(b, be, env=env), F.GGUF_PROGRAM)
                    self.assertFalse(F.uses_standalone_host(b, be, env=env))
                    self.assertEqual(F.exe_reference(b, be, env=env), "component:strata-q4-lite")
                # Mac Metal unchanged
                self.assertTrue(F.uses_metal_converter(b, "metal"))
                self.assertEqual(F.program_for(b, "metal", env=env), F.GGUF_PROGRAM)
        self.assertEqual(FIT.recommend(16, 32), {"build": "Compact", "ple": "Q4"})          # (the v3 Compact file is bigger than v2: the Q8_0 table no longer fits beside it on 32 GB of RAM)
        self.assertEqual(FIT.recommend_build(16, 32, env={}), {"build": "Compact", "ple": "Q4"})

    def test_the_retired_switch_and_the_engine_word_do_not_decide_the_route(self):
        with mock.patch("strata_control.shape_engine.installed", return_value=_fake_component("0.1.78", [])):
            for word in ("1", "true", "ON", "yes", "0", "false", "off", "no", ""):
                self.assertFalse(F.qwen4_on_main_enabled(env={F.QWEN4_ON_MAIN_ENV: word}), repr(word))          # no build named: nothing to judge, whatever the retired switch says
                for be in ("cuda", "hip", "sycl"):
                    self.assertTrue(F.qwen4_on_main_enabled(env={F.QWEN4_ON_MAIN_ENV: word}, build="Compact", backend=be), (word, be))
                    self.assertEqual(F.program_for("Compact", be, env={F.QWEN4_ON_MAIN_ENV: word}), F.GGUF_PROGRAM, (word, be))

        # One engine (owner 2026-12-14): the capability word, the card and the RAM no longer decide the route (tests/terminal/test_qwen4_route_default.py); the word says whether the engine can run it (tier_engine_ready)
        with mock.patch("strata_control.shape_engine.installed", return_value=_fake_component("0.1.79", ["strata_on_main"])):
            self.assertFalse(F.qwen4_on_main_enabled(env={}))                                       # nothing named: nothing to judge
            for be in ("cuda", "hip"):
                self.assertTrue(F.uses_main_converter("Compact", be, env={}, vram_gib=48.0, ram_gib=64.0), be)      # fits a 48 GB card: the main route as well
                self.assertTrue(F.uses_main_converter("Compact", be, env={}, vram_gib=12.0, ram_gib=64.0), be)
                self.assertEqual(F.program_for("Compact", be, env={}, vram_gib=48.0, ram_gib=64.0), F.GGUF_PROGRAM, be)

    def test_parallel_greater_than_1_never_changes_the_route(self):
        on = {F.QWEN4_ON_MAIN_ENV: "1"}
        for b in F.BUILDS:
            for be in ("cuda", "hip", "sycl"):
                for env in (on, {}):
                    for par in (1, 4):
                        self.assertTrue(F.uses_main_converter(b, be, env=env, parallel=par), (b, be, par))
                        self.assertEqual(F.program_for(b, be, env=env, parallel=par), F.GGUF_PROGRAM, (b, be, par))
                        self.assertFalse(F.uses_standalone_host(b, be, env=env, parallel=par), (b, be, par))
        # GGUF builds and Metal are never routed through main_converter
        self.assertFalse(F.uses_main_converter(F.GGUF_BUILD, "cuda", env=on))
        self.assertFalse(F.uses_main_converter("Compact", "metal", env=on))

    def test_main_paths_args_profile_and_disk_check(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp = F.main_paths(root / "models", "Compact")
            self.assertEqual(mp["dir"], root / "models" / "main" / "compact")
            self.assertEqual(mp["gguf"], root / "models" / "main" / "compact" / "Compact.gguf")
            self.assertEqual(mp["pack"], root / "models" / "main" / "compact" / "pack")
            self.assertEqual(mp["profile"], root / "models" / "main" / "compact" / "profile.bin")
            self.assertEqual(mp["mtp_rt"], root / "models" / "main" / "compact" / "mtp" / "rt")
            self.assertEqual(mp["mmproj"], root / "models" / "main" / "compact" / "vision" / F.METAL_VISION_GGUF)
            self.assertEqual(F.MAIN_ENV, {"STRATA_PREFILL_CPU_SHARE": "auto"})

            # Disk check: need + 5 GB headroom
            need = F.main_disk_need_bytes("Compact", mtp=True, vision=True)
            ok_low, msg_low = F.main_disk_check(root, "Compact", mtp=True, vision=True, free_bytes=need + 4_999_999_999)
            self.assertFalse(ok_low)
            self.assertIsNone(__import__("re").search(r"q4.?lite", msg_low or "", __import__("re").I))   # NVIDIA: no engine to stay on (the default backend is cuda); AMD keeps its text (test_qwen4_display_names)
            self.assertIn("5 GB headroom", msg_low)
            ok_hi, msg_hi = F.main_disk_check(root, "Compact", mtp=True, vision=True, free_bytes=need + 5_000_000_000)
            self.assertTrue(ok_hi)
            self.assertIsNone(msg_hi)

            # main_engine_args
            args = F.main_engine_args(mp, "/m/PLE.gguf", ctx=131072, kv="int8", vision=True, build="Compact", backend="cuda")
            for pair in (
                ("--pack", str(mp["pack"])),
                ("--native", str(mp["gguf"])),
                ("--native-dense-gguf", str(mp["gguf"])),
                ("--ple-gguf", "/m/PLE.gguf"),
                ("--ple-io", "direct"),
                ("--expert-profile", str(mp["profile"])),
                ("--expert-cache", "auto"),
                ("--prefill", "4096"),
                ("--kv", "int8"),
                ("--spec", "2"),
                ("--max-context", "131072"),
            ):
                i = args.index(pair[0])
                self.assertEqual(args[i + 1], pair[1], pair)
            self.assertIn("--kv-grow", args)
            self.assertIn("--vision", args)

            # With Loop on Compact -> compact coda; on Balanced -> universal coda
            args_loop = F.main_engine_args(mp, "/m/PLE.gguf", loop="/m/Loop.safetensors", build="Compact", backend="cuda")
            i = args_loop.index("--loop-adapter")
            self.assertEqual(args_loop[i:i + 6], ["--loop-adapter", "/m/Loop.safetensors", "--loop-passes", "2", "--loop-coda", "compact"])
            args_loop_b = F.main_engine_args(mp, "/m/PLE.gguf", loop="/m/Loop.safetensors", build="Balanced", backend="cuda")
            j = args_loop_b.index("--loop-adapter")
            self.assertEqual(args_loop_b[j:j + 6], ["--loop-adapter", "/m/Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal"])

            # write_main_profile prefers calibrated profile (81,944 B) and falls back to uniform when absent
            prof_cal = root / "prof_cal.bin"
            src_kind = F.write_main_profile(prof_cal)
            self.assertEqual(src_kind, "calibrated")
            self.assertEqual(prof_cal.read_bytes(), F.CALIBRATED_PROFILE_FILE.read_bytes())

            prof_uni = root / "prof_uni.bin"
            src_kind_u = F.write_main_profile(prof_uni, calibrated_path=root / "missing.bin")
            self.assertEqual(src_kind_u, "uniform")
            self.assertEqual(prof_uni.stat().st_size, 81944)


class TestSetupMainPrepare(unittest.TestCase):
    def _tok_files(self, root: Path) -> dict:
        td = root / "tok"
        td.mkdir(parents=True, exist_ok=True)
        out = {}
        for name in F.TOKENIZER_FILES:
            p = td / name
            p.write_text("{}", encoding="utf-8")
            out[name] = p
        return out

    def test_disk_refusal_falls_back_cleanly_without_running_converters(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata = root / "Qwen4-35B-A3B-Compact.strata"
            ple = root / "Qwen4-35B-A3B-PLE-Q4.gguf"
            mtp = root / "Qwen4-35B-A3B-MTP.strata"
            vis = root / "Qwen4-35B-A3B-Vision.strata"
            for p in (strata, ple, mtp, vis):
                p.write_bytes(b"x")
            mp = F.main_paths(root, "Compact")
            with mock.patch.object(setup, "run") as m_run, mock.patch.object(setup, "warn") as m_warn:
                res = setup.qwen4_main_prepare(mp, strata, ple, self._tok_files(root), mtp, vis, free_bytes=1_000_000_000)
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "disk")
            self.assertIn("free some disk space", res["message"])          # (no backend named: NVIDIA, which has no other engine to stay on)
            m_run.assert_not_called()
            m_warn.assert_called_once()

    def test_main_prepare_chain_and_lazy_first_start(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata = root / "Qwen4-35B-A3B-Compact.strata"
            ple = root / "Qwen4-35B-A3B-PLE-Q4.gguf"
            mtp = root / "Qwen4-35B-A3B-MTP.strata"
            vis = root / "Qwen4-35B-A3B-Vision.strata"
            reader = root / "strata-vision.exe"
            for p in (strata, ple, mtp, vis, reader):
                p.write_bytes(b"x")
            tok = self._tok_files(root)

            ran = []
            envs = []

            def fake_run(cmd, cwd=None, env=None, check=True, quiet=False):
                tool = Path(cmd[1]).name
                ran.append((tool, list(cmd)))
                envs.append(env)
                if tool == "qwen4_strata_to_gguf.py":
                    out = Path(cmd[cmd.index("--out") + 1])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"GGUF")
                elif tool == "iq_pack.py":
                    out = Path(cmd[cmd.index("--out") + 1])
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("# v4\n", encoding="utf-8")
                elif tool == "qwen4_strata_pack_fix.py":
                    pack = Path(cmd[2])
                    (pack / "native_experts.txt").write_text("# strata native experts v6 (n_expert 256)\n", encoding="utf-8")
                elif tool == "qwen4_mtp_strata_rt.py":
                    out = Path(cmd[cmd.index("--out") + 1])
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"d")
                    (out / "dense.txt").write_text("t f32 1 1 0 4\n", encoding="utf-8")
                    (out / "experts.txt").write_text(f"format q4s\nstrata_file {mtp}\n", encoding="utf-8")
                elif tool == "qwen4_vision_strata_to_gguf.py":
                    out = Path(cmd[cmd.index("--out") + 1])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"MMPROJ")

            old_cfg = {
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "backend": "hip",          # AMD: since 0.2.34 on the main route like every backend (the retired switch changes nothing)
                "args": ["--model", str(strata), "--ple-gguf", str(ple), "--max-ctx", "131072", "--kv", "int8", "--vision", str(vis)],
                F.MTP_CONFIG_KEY: str(mtp),
                F.MTP_MODE_KEY: "auto",
            }

            with mock.patch.object(setup, "run", side_effect=fake_run), mock.patch.object(setup, "qwen4_ensure_zstd"):
                # With switch ON + low disk: returns original config unchanged
                low_disk = setup.qwen4_main_prepare_if_needed(old_cfg, tok=tok, reader=reader, free_bytes=1_000_000_000, env={F.QWEN4_ON_MAIN_ENV: "1"})
                self.assertEqual(low_disk, old_cfg)
                self.assertEqual(ran, [])

                # With switch ON + ample disk: converts and returns main `strata` config
                converted = setup.qwen4_main_prepare_if_needed(old_cfg, tok=tok, reader=reader, free_bytes=50_000_000_000, env={F.QWEN4_ON_MAIN_ENV: "1"})

            self.assertEqual(
                [t for t, _ in ran],
                ["qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py", "qwen4_mtp_strata_rt.py", "qwen4_vision_strata_to_gguf.py"],
            )
            # Q4S_ROT=0 explicitly set for dense GGUF conversion
            self.assertEqual(envs[0]["Q4S_ROT"], "0")
            # pack_fix invoked with --q4s --strata <strata>
            pf_cmd = ran[2][1]
            self.assertIn("--q4s", pf_cmd)
            self.assertEqual(pf_cmd[pf_cmd.index("--strata") + 1], str(strata))

            self.assertEqual(converted["exe"], "component:strata-q4-lite")
            self.assertEqual(converted["env"]["STRATA_PREFILL_CPU_SHARE"], "auto")
            self.assertTrue(F.is_main_converted_config(converted))
            self.assertEqual(converted["vision"]["mmproj"], str(F.main_paths(root, "Compact")["mmproj"]))
            self.assertEqual(converted[F.MTP_CONFIG_KEY], str(F.main_paths(root, "Compact")["mtp_rt"]))


class TestMainInstallErrors(unittest.TestCase):
    def install(self, folder):
        args = SimpleNamespace(gguf_dir=None, kv="int8")
        return setup.install_qwen4_main(
            args, F.FAMILY, {"title": "Qwen4"}, None, False, False, None, 8080, None,
            model="Balanced", ctx=8192, tag="balanced", folder=folder, own=False,
            backend="cuda", vram_gib=16, ram_gib=64, unified=False,
            mtp_mode="off", effort="off", ple_asked="Q4", kv="int8", vision=False,
        )

    def error(self, folder):
        events = io.StringIO()
        transcript = io.StringIO()
        with contextlib.redirect_stdout(transcript), mock.patch.object(setup, "_JSONL", [events]):
            with self.assertRaises(SystemExit) as exc:
                self.install(folder)
        self.assertEqual(exc.exception.code, 1)
        errors = [e for line in events.getvalue().splitlines() if (e := json.loads(line))["event"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn(errors[0]["message"], transcript.getvalue())
        return errors[0]["message"]

    def test_disk_preflight_preserves_the_reason_in_the_error_event(self):
        with tempfile.TemporaryDirectory() as loc, mock.patch.object(setup, "free_gb", return_value=2.0), \
                mock.patch.object(setup, "pip_install") as packages:
            self.assertIn("Not enough free disk space to prepare Balanced", self.error(Path(loc)))
        packages.assert_not_called()

    def test_missing_tokenizer_preserves_the_reason_in_the_error_event(self):
        with tempfile.TemporaryDirectory() as loc, contextlib.ExitStack() as stack:
            folder = Path(loc)
            for name, result in {
                "free_gb": 120.0, "pip_install": None, "qwen4_ensure_zstd": None,
                "qwen4_engine_result": (None, "/engine", {"component": "missing"}, [], None, None),
                "qwen4_gguf_engine_gate": None, "qwen4_optional": None,
                "data_folder_for": (folder, None),
            }.items():
                stack.enter_context(mock.patch.object(setup, name, return_value=result))
            stack.enter_context(mock.patch.object(setup, "qwen4_fetch", side_effect=lambda a, name, dest, own: dest / name))
            stack.enter_context(mock.patch.object(setup, "qwen4_tokenizer_raw", return_value=None))
            prepare = stack.enter_context(mock.patch.object(setup, "qwen4_main_prepare"))
            self.assertIn("tokenizer files were not found", self.error(folder))
        prepare.assert_not_called()


class TestPictureBudgetIsKept(unittest.TestCase):
    """W1-15: a `.strata` tier's picture budget (vision.max_tokens) survives a setup run again and the v3 conversion; it became the 1024 default because only the GGUF builds (#9362) read the earlier config."""

    def convert(self, old_vision):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata, ple, mtp, vis, reader = (root / n for n in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata", "strata-vision.exe"))
            for p in (strata, ple, mtp, vis, reader):
                p.write_bytes(b"x")
            tok = TestSetupMainPrepare._tok_files(None, root)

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
                elif tool == "qwen4_vision_strata_to_gguf.py":
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"MMPROJ")
            old = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
                   "args": ["--model", str(strata), "--ple-gguf", str(ple), "--max-ctx", "131072", "--kv", "int8", "--vision", str(vis)], F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"}
            if old_vision is not None:
                old["vision"] = old_vision
            with mock.patch.object(setup, "run", side_effect=fake_run), mock.patch.object(setup, "qwen4_ensure_zstd"):
                return setup.qwen4_main_prepare_if_needed(old, tok=tok, reader=reader, free_bytes=50_000_000_000, env={F.QWEN4_ON_MAIN_ENV: "1"})

    def test_a_saved_budget_stays_through_the_conversion_again(self):
        got = self.convert({"gpu": True, "max_tokens": 700, "exe": "x", "mmproj": "y", "model": "z"})
        self.assertEqual(got["vision"]["max_tokens"], 700)
        self.assertIs(got["vision"]["gpu"], True)

    def test_no_saved_budget_is_the_default_as_before(self):
        self.assertEqual(self.convert(None)["vision"]["max_tokens"], setup.VISION["gpu"]["max_tokens"])
        self.assertEqual(self.convert({"gpu": True, "max_tokens": 1024})["vision"]["max_tokens"], 1024)

    def test_the_install_reads_the_earlier_config_of_the_model_or_the_adopted_one(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "install"
            adopted_dir = Path(td) / "adopted"
            home.mkdir()
            adopted_dir.mkdir()
            tag = "qwen4-35b-a3b-compact"
            with mock.patch.object(setup, "home", return_value=home):
                self.assertIsNone(setup.qwen4_saved_vision(tag, None))
                adopted = adopted_dir / f"strata-{tag}.json"
                adopted.write_text(json.dumps({"vision": {"gpu": True, "max_tokens": 700}}), encoding="utf-8")
                self.assertEqual(setup.qwen4_saved_vision(tag, adopted)["max_tokens"], 700)
                self.assertIsNone(setup.qwen4_saved_vision(tag, adopted_dir / "strata-another-model.json"), "an adopted config of another model is not this one's")
                (home / f"strata-{tag}.json").write_text(json.dumps({"vision": {"gpu": True, "max_tokens": 512}}), encoding="utf-8")
                self.assertEqual(setup.qwen4_saved_vision(tag, adopted)["max_tokens"], 512, "the model's own config comes first")
                self.assertEqual(setup.vision_tokens(None, "gpu", setup.qwen4_saved_vision(tag, adopted)), 512)
                self.assertEqual(setup.vision_tokens(2048, "gpu", setup.qwen4_saved_vision(tag, adopted)), 2048, "an explicit --vision-tokens wins")
                self.assertEqual(setup.vision_tokens(None, "cpu", setup.qwen4_saved_vision(tag, adopted)), 300, "another reader device does not take a GPU budget")


class TestServeMainDialectAndHealth(unittest.TestCase):
    def test_converted_strata_tier_uses_main_dialect_vision_mtp_and_loop(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp = F.main_paths(root, "Compact")
            mp["pack"].mkdir(parents=True)
            mp["mtp_rt"].mkdir(parents=True)
            mp["vision_dir"].mkdir(parents=True)
            mp["gguf"].write_bytes(b"g")
            mp["profile"].write_bytes(b"p")
            mp["mmproj"].write_bytes(b"m")
            ple = root / "PLE.gguf"
            ple.write_bytes(b"p")
            mtp_strata = root / "Qwen4-35B-A3B-MTP.strata"
            mtp_strata.write_bytes(b"s")
            (mp["mtp_rt"] / "dense.bin").write_bytes(b"d")
            (mp["mtp_rt"] / "dense.txt").write_text("x\n", encoding="utf-8")
            (mp["mtp_rt"] / "experts.txt").write_text(f"format q4s\nstrata_file {mtp_strata}\n", encoding="utf-8")
            loop_file = root / F.LOOP_FILE
            loop_file.write_bytes(b"l")

            cfg = {
                "exe": "component:strata-q4-lite",
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "backend": "cuda",
                "drafting": "off",
                "args": F.main_engine_args(mp, ple, ctx=131072, kv="int8", vision=True, build="Compact", backend="cuda"),
                F.MTP_CONFIG_KEY: str(mp["mtp_rt"]),
                F.MTP_MODE_KEY: "auto",
                "vision": F.main_vision_section(root / "strata-vision.exe", mp, 2048),
            }
            self.assertFalse(K.is_strata_build(cfg))

            with mock.patch.object(K, "probe", return_value=None), mock.patch.object(F, "main_spec_deep_backend", return_value=None):   # an engine without --spec-long-ctx
                args = server.engine_args(cfg, "C:/eng/strata.exe", announce=False)
            self.assertIn("--vision", args)
            self.assertEqual(args[args.index("--mtp") + 1], str(mp["mtp_rt"]))
            self.assertEqual(args.count("--spec"), 1)
            self.assertEqual(args[args.index("--spec") + 1], "2")
            with mock.patch.object(K, "probe", return_value=None), mock.patch.object(F, "main_spec_deep_backend", return_value="cuda"):  # ONE-ENG: an engine that takes it
                args = server.engine_args(cfg, "C:/eng/strata.exe", announce=False)
            self.assertEqual((args.count("--spec"), args[args.index("--spec") + 1], args[args.index("--spec-long-ctx") + 1]), (1, "3", "3072"))

            # Verify /health images=True when vision section creates svc.vision
            fake_svc = SimpleNamespace(vision=object(), hy4=False, inkling=False, ling32=False, engine=SimpleNamespace(info={}))
            self.assertTrue(server.Service.has_vision(fake_svc))

            # Loop on Compact main-route drops MTP cleanly and passes --loop-coda compact + loop_direct_default
            cfg_loop = {**cfg, F.LOOP_CONFIG_KEY: str(loop_file)}
            with mock.patch.object(K, "probe", return_value=None):
                args_loop = server.engine_args(cfg_loop, "C:/eng/strata.exe", announce=False)
            self.assertNotIn("--mtp", args_loop)
            i = args_loop.index("--loop-adapter")
            self.assertEqual(args_loop[i:i + 6], ["--loop-adapter", str(loop_file), "--loop-passes", "2", "--loop-coda", "compact"])
            self.assertTrue(K.loop_direct_default(cfg_loop))

            # If MTP.strata referenced by experts.txt is deleted, MTP degrades cleanly without blocking start
            mtp_strata.unlink()
            with mock.patch.object(K, "probe", return_value=None):
                args_no_mtp = server.engine_args(cfg, "C:/eng/strata.exe", announce=False)
            self.assertNotIn("--mtp", args_no_mtp)
            self.assertIn("--vision", args_no_mtp)


class TestFitOnMainAndStopgap(unittest.TestCase):
    def test_on_main_ram_page_cache_spill_mode(self):
        # 12 GB card + 32 GB RAM: Compact spills ~3-4 GiB into RAM page cache -> hybrid
        self.assertEqual(FIT.mode_of("Compact", 12.0, 32.0, "Q4", backend="cuda", on_main=True), "hybrid")
        # 12 GB card + 8 GB RAM: not enough RAM for spill + OS_RESERVE_GIB -> drive
        self.assertEqual(FIT.mode_of("Compact", 12.0, 8.0, "Q4", backend="cuda", on_main=True), "drive")
        # 24 GB card: Compact fits resident
        self.assertEqual(FIT.mode_of("Compact", 24.0, 32.0, "Q4", backend="cuda", on_main=True), "resident")

        rec_hip = FIT.recommend_build(16.0, 32.0, backend="hip", on_main=True)
        self.assertTrue(rec_hip["on_main"])
        self.assertEqual(rec_hip["build"], "Compact")
        self.assertIn(rec_hip["mode"], ("resident", "hybrid"))

        rec_cuda = FIT.recommend_build(16.0, 32.0, backend="cuda", on_main=True)
        self.assertTrue(rec_cuda["on_main"])
        self.assertEqual(rec_cuda["build"], "UD-IQ3_XXS")  # GG-08 / B1: NVIDIA defaults to memory-matched Unsloth v3.5 GGUF
        self.assertIn(rec_cuda["mode"], ("resident", "hybrid"))

        adv_main = FIT.advise(16.0, 32.0, backend="cuda", on_main=True)
        for backend in ("cuda", "hip", "sycl"):          # every backend follows the main route by default (owner 2026-12-14; AMD 2026-12-16)
            self.assertEqual(FIT.advise(16.0, 32.0, backend=backend)["download_gb"], adv_main["download_gb"], backend)

    def test_stopgap_spill_gguf_flag(self):
        # GG-08 / B1: NVIDIA defaults directly to memory-matched Unsloth v3.5 GGUF (even without stopgap flag)
        self.assertEqual(FIT.recommend_build(12.0, 32.0, backend="cuda", env={})["build"], "UD-IQ3_XXS")
        self.assertEqual(FIT.recommend_build(24.0, 32.0, backend="cuda", env={})["build"], "UD-Q4_K_S")
        self.assertEqual(FIT.recommend_build(32.0, 64.0, backend="cuda", env={})["build"], "UD-Q5_K_XL")
        # AMD (.strata default) unset -> unchanged (.strata)
        self.assertEqual(FIT.recommend_build(12.0, 32.0, backend="hip", env={})["build"], "Compact")
        # Enabled -> 12-16 GB AMD cards spilling .strata recommend UD-Q4_K_XL (RAM >= 32) or GSQ-RCO-IQ3_S (tighter RAM)
        stop_env = {FIT.STRATA_SPILL_GGUF_ENV: "1"}
        r12_32 = FIT.recommend_build(12.0, 32.0, backend="hip", env=stop_env)
        self.assertEqual(r12_32["build"], "UD-Q4_K_XL")
        self.assertTrue(r12_32.get("stopgap"))
        r12_24 = FIT.recommend_build(12.0, 24.0, backend="hip", env=stop_env)
        self.assertEqual(r12_24["build"], "GSQ-RCO-IQ3_S")
        self.assertTrue(r12_24.get("stopgap"))
        # 16 GB card at 512K where Compact spills triggers stopgap; with the v3 Compact file (14.2 GiB) a 16 GB card spills at 128K too
        r16_512k = FIT.recommend_build(16.0, 24.0, ctx=524288, backend="hip", env=stop_env)
        self.assertEqual(r16_512k["build"], "GSQ-RCO-IQ3_S")
        self.assertTrue(r16_512k.get("stopgap"))
        self.assertEqual(FIT.recommend_build(16.0, 24.0, ctx=131072, backend="hip", env=stop_env)["build"], "GSQ-RCO-IQ3_S")
        self.assertEqual(FIT.recommend_build(24.0, 24.0, ctx=131072, backend="hip", env=stop_env)["build"], "Balanced")
        # 24 GB / 32 GB cards where .strata fits keep .strata!
        self.assertEqual(FIT.recommend_build(24.0, 32.0, backend="hip", env=stop_env)["build"], "Balanced")
        self.assertEqual(FIT.recommend_build(32.0, 64.0, backend="hip", env=stop_env)["build"], "Ultra")
        # Stopgap env never crashes on CUDA GGUF recommendations either
        self.assertEqual(FIT.recommend_build(12.0, 32.0, backend="cuda", env=stop_env)["build"], "UD-IQ3_XXS")


class TestModelPathMainDataDir(unittest.TestCase):
    def test_fresh_model_path_uses_data_dir_and_avoids_same_tier_collisions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_a = root / "src_a"
            src_b = root / "src_b"
            data_dir = root / "data"
            src_a.mkdir()
            src_b.mkdir()
            data_dir.mkdir()
            file_a = src_a / "Qwen4-Compact-A.strata"
            file_b = src_b / "Qwen4-Compact-B.strata"
            file_a.write_bytes(b"a")
            file_b.write_bytes(b"b")

            mp_a = F.main_paths_for(src_a, "Compact", data_dir=data_dir, source_path=file_a)
            mp_b = F.main_paths_for(src_b, "Compact", data_dir=data_dir, source_path=file_b)
            self.assertTrue(str(mp_a["dir"].resolve()).startswith(str(data_dir.resolve())))
            self.assertTrue(str(mp_b["dir"].resolve()).startswith(str(data_dir.resolve())))
            self.assertNotEqual(mp_a["dir"], mp_b["dir"])
            self.assertEqual(sorted(p.name for p in src_a.iterdir()), ["Qwen4-Compact-A.strata"])

    def test_existing_complete_conversion_in_source_folder_is_reused_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            data_dir = root / "data"
            src.mkdir()
            data_dir.mkdir()
            existing = F.main_paths(src, "Compact")
            existing["dir"].mkdir(parents=True)
            existing["gguf"].write_bytes(b"gguf-bytes")

            mp = F.main_paths_for(src, "Compact", data_dir=data_dir, source_path=src / "Qwen4-Compact.strata")
            self.assertEqual(mp["dir"], existing["dir"])

    def test_legacy_conversion_with_conflicting_source_identity_is_isolated(self):
        from strata_control import prepared_files
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            data_dir = root / "data"
            src.mkdir()
            data_dir.mkdir()
            file_a = src / "Qwen4-Compact-A.strata"
            file_b = src / "Qwen4-Compact-B.strata"
            file_a.write_bytes(b"content-a")
            file_b.write_bytes(b"content-b-different")

            existing = F.main_paths(src, "Compact")
            existing["dir"].mkdir(parents=True)
            existing["gguf"].write_bytes(b"gguf-bytes")
            prepared_files.stamp(existing["gguf"], "qwen4_main_gguf", version=1, source=prepared_files.source_identity(file_a))

            mp_a = F.main_paths_for(src, "Compact", data_dir=data_dir, source_path=file_a)
            mp_b = F.main_paths_for(src, "Compact", data_dir=data_dir, source_path=file_b)
            self.assertEqual(mp_a["dir"], existing["dir"])
            self.assertTrue(str(mp_b["dir"].resolve()).startswith(str(data_dir.resolve())))
            self.assertIn(F.main_source_id(file_b), mp_b["dir"].name)

    def test_legacy_conversion_with_conflicting_gguf_header_path_is_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            data_dir = root / "data"
            src.mkdir()
            data_dir.mkdir()
            file_a = src / "Qwen4-Compact-A.strata"
            file_b = src / "Qwen4-Compact-B.strata"
            file_a.write_bytes(b"same-bytes")
            file_b.write_bytes(b"same-bytes")

            existing = F.main_paths(src, "Compact")
            existing["dir"].mkdir(parents=True)
            val = str(file_a).encode("utf-8")
            hdr = b"qwen4exp.strata_experts" + (8).to_bytes(4, "little") + len(val).to_bytes(8, "little") + val
            existing["gguf"].write_bytes(b"GGUF" + hdr)

            mp_a = F.main_paths_for(src, "Compact", data_dir=data_dir, source_path=file_a)
            mp_b = F.main_paths_for(src, "Compact", data_dir=data_dir, source_path=file_b)
            self.assertEqual(mp_a["dir"], existing["dir"])
            self.assertTrue(str(mp_b["dir"].resolve()).startswith(str(data_dir.resolve())))

    def test_qwen4_optional_finds_published_mtp_alias(self):
        import types
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            published = folder / F.REMOTE_NAMES[F.MTP_FILE]
            published.write_bytes(b"mtp")
            with mock.patch.dict(F.FILES, {F.MTP_FILE: (3, "0" * 64)}):
                got = setup.qwen4_optional(types.SimpleNamespace(), F.MTP_FILE, folder, True, None, (), "MTP")
            self.assertEqual(got, published)

    def test_qwen4_main_disk_probe_walks_up_data_dir_not_source_folder(self):
        import types
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            fresh_data = root / "bigdisk" / "nested" / "fresh-data"
            (root / "bigdisk").mkdir()
            model_file = src / F.build_file("Compact")
            model_file.write_bytes(b"x")
            probed = []
            def fake_free(path):
                probed.append(Path(path))
                return 0.5
            a = types.SimpleNamespace(
                gguf_dir=str(model_file), model="Compact", ple="Q4", mtp="off", vision="off",
                data_dir=str(fresh_data), backend="cuda", yes=True,
            )
            with mock.patch.object(setup, "data_folder_for", return_value=(fresh_data, True)), \
                    mock.patch.object(setup, "free_gb", side_effect=fake_free), \
                    mock.patch.object(setup, "own_strata_check", lambda *_: None), \
                    mock.patch.object(setup, "qwen4_have", lambda *_: True), \
                    mock.patch.object(setup, "qwen4_mtp_sidecar", lambda *_, **__: (None, None)), \
                    mock.patch.object(F, "main_disk_check", return_value=(False, "disk short")), \
                    mock.patch.object(F, "ple_on_disk", return_value=("Q4", None)), \
                    mock.patch.object(setup.qwen4_fit, "advise", return_value={"kv_stepped": False, "kv": "int8", "ple": "Q4", "warnings": []}):
                with self.assertRaises(SystemExit):
                    setup.install_qwen4_main(
                        a, F.FAMILY, {"title": "Qwen4"}, {"name": "GPU"}, False, False, None, 8080, False,
                        model="Compact", ctx=32768, tag="qwen4-compact", folder=src, own=True,
                        backend="cuda", vram_gib=24.0, ram_gib=64.0, unified=False,
                        mtp_mode="off", effort="medium", ple_asked="Q4", kv="int8", vision=False, loop_on=False,
                    )
            self.assertEqual(probed, [root / "bigdisk"])

    def test_qwen4_main_prepare_if_needed_forwards_data_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            data_dir = root / "data"
            src.mkdir()
            data_dir.mkdir()
            strata = src / F.build_file("Compact")
            ple = src / F.ple_file("Q4")
            strata.write_bytes(b"strata")
            ple.write_bytes(b"ple")
            tok_dir = root / "tok"
            tok_dir.mkdir()
            tok = {}
            for name in F.TOKENIZER_FILES:
                p = tok_dir / name
                p.write_text("{}", encoding="utf-8")
                tok[name] = p
            cfg = {
                "exe": "component:strata-q4-lite/strata-q4-lite",
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-compact",
                "backend": "cuda",
                "args": ["--model", str(strata), "--ple-gguf", str(ple)],
            }
            seen_mp = {}

            def fake_prepare(mp, *a, **kw):
                seen_mp.update(mp)
                return {"ok": False, "mtp_ok": False, "vision_ok": False}

            with mock.patch.object(setup, "qwen4_main_prepare", side_effect=fake_prepare):
                setup.qwen4_main_prepare_if_needed(cfg, tok=tok, free_bytes=50_000_000_000, env={F.QWEN4_ON_MAIN_ENV: "1"}, data_dir=data_dir)
            self.assertTrue(seen_mp, "qwen4_main_prepare should have been invoked")
            self.assertTrue(str(seen_mp["dir"].resolve()).startswith(str(data_dir.resolve())), seen_mp["dir"])


if __name__ == "__main__":
    unittest.main()
