"""A .strata tier (Compact / Balanced / Ultra) of Qwen Qwen4-35B-A3B on a Mac: Q4-METAL's converter chain run by setup (the HF directory, the dense GGUF, the pack and its fix, the neutral profile, the draft
layer), the run config for the Metal engine `strata`, the program table by backend, serve's start of such a config, the fit rows of the one memory pool and the launcher's adopt.  The outside world
(downloads, pip, the tools themselves) is replaced: no engine, no Mac, nothing real is converted.

    python -m pytest tools/test_setup_qwen4_mac.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402
from strata_cli.launch import adopt  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402
from test_setup_qwen4 import BLOB, TINY, ns  # noqa: E402


def fake_tools(ran: list, fail: str | None = None):
    """A `run` that records each tool's command line and writes what the real tool would: the dense GGUF, the pack folder, the draft layer's GGUF.  `fail`: the tool file name that stops."""
    def run(cmd, *a, **k):
        cmd = [str(c) for c in cmd]
        ran.append(cmd)
        tool = Path(cmd[1]).name
        if tool == fail:
            raise SystemExit(1)
        if tool in ("qwen4_strata_to_gguf.py", "qwen4_mtp_strata_to_gguf.py", "qwen4_vision_strata_to_gguf.py"):
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"gguf")
        elif tool == "qwen4_mtp_strata_rt.py":
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "dense.bin").write_bytes(Path(cmd[cmd.index("--strata") + 1]).read_bytes())
            (out / "dense.txt").write_text("dense")
            (out / "experts.txt").write_text("strata_file " + cmd[cmd.index("--strata") + 1])
        elif tool == "iq_pack.py":
            out = Path(cmd[cmd.index("--out") + 1])
            (out / "tokenizer").mkdir(parents=True, exist_ok=True)
            (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            (out / "native_experts.txt").write_text("0 1 2 3 4\n", encoding="utf-8")
    return run


def tok_files(root: Path) -> dict:
    d = root / "tok"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in F.TOKENIZER_FILES:
        (d / n).write_text(n, encoding="utf-8")
        out[n] = d / n
    return out


class Programs(unittest.TestCase):
    def test_the_program_table_by_source_and_backend(self):
        for b in F.BUILDS:
            self.assertEqual(F.program_for(b, "cuda"), "strata")                           # one engine (owner 2026-12-14): every tier runs on the main strata on NVIDIA and Intel
            self.assertEqual(F.program_for(b), "strata")                                   # no backend: cuda
            self.assertEqual(F.program_for(b, "sycl"), "strata")
            self.assertEqual(F.program_for(b, "hip"), "strata-q4-lite")                  # AMD keeps the standalone host
            self.assertEqual(F.program_for(b, "metal"), "strata")
        for be in ("cuda", "hip", "metal"):
            self.assertEqual(F.program_for(F.GGUF_BUILD, be), "strata")
        self.assertEqual(F.exe_reference("Compact"), "component:strata-q4-lite")
        self.assertEqual(F.exe_reference("Compact", "hip"), "component:strata-q4-lite/strata-q4-lite")
        self.assertEqual(F.exe_reference("Compact", "metal"), "component:strata-q4-lite")        # the same folder's own program: byte-identical to the GGUF build's reference
        self.assertEqual(F.exe_reference(F.GGUF_BUILD, "metal"), "component:strata-q4-lite")
        self.assertTrue(F.uses_metal_converter("Ultra", "metal"))
        self.assertFalse(F.uses_metal_converter("Ultra", "cuda"))
        self.assertFalse(F.uses_metal_converter(F.GGUF_BUILD, "metal"))
        self.assertFalse(F.uses_standalone_host("Ultra", "metal"))

    def test_the_draft_layer_is_ready_on_every_backend(self):
        self.assertTrue(F.mtp_ready("Compact", "metal"))
        self.assertTrue(F.mtp_ready("Compact", "cuda"))                                   # the standalone host takes `--mtp <MTP.strata> --spec 2` too (Q4-CORE #53/#56)
        self.assertTrue(F.mtp_ready("Compact"))
        self.assertTrue(F.mtp_ready(F.GGUF_BUILD, "cuda"))
        self.assertTrue(F.vision_ready("Compact"))                                        # NVIDIA: the main route reads pictures
        self.assertFalse(F.vision_ready("Compact", "hip"))                                # AMD: the standalone host reads no pictures yet
        self.assertTrue(F.vision_ready("Compact", "metal"))                               # a Mac tier: Vision.strata converted to the mmproj
        self.assertTrue(F.vision_ready(F.GGUF_BUILD))
        self.assertTrue(F.loop_ready("Compact", "metal"))                                 # Loop on a Mac tier: `strata` with --loop-adapter / --loop-passes / --loop-coda (INT #54); MTP stays on

    def test_the_hf_directory_layout_and_the_args(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hf = F.build_hf_dir(tok_files(root), root / "hf")
            for name, rel in F.HF_DIR_LAYOUT.items():
                self.assertEqual((hf / rel).read_text(encoding="utf-8"), name)
            self.assertTrue((hf / "tokenizer-compat" / "chat_template.jinja").is_file())
            self.assertTrue((hf / "generation_config.json").is_file())
            self.assertFalse((hf / "tokenizer.json").exists())                            # tokenizer.json lives in tokenizer-compat/ only
            paths = F.metal_paths(root / "models", "Compact")
            self.assertEqual(paths["dir"], root / "models" / "metal" / "compact")
            self.assertEqual(paths["gguf"], root / "models" / "metal" / "compact" / "Compact.gguf")
            args = F.metal_engine_args(paths, "/m/PLE.gguf", 65536)
            self.assertEqual(args, ["--pack", str(paths["pack"]), "--native", str(paths["gguf"]), "--native-dense-gguf", str(paths["gguf"]), "--ple-gguf", "/m/PLE.gguf",
                                    "--expert-profile", str(paths["profile"]), "--expert-cache", "64", "--mmap-experts", "--prefill", "auto", "--spec", "2", "--max-context", "65536"])
            with_pics = F.metal_engine_args(paths, "/m/PLE.gguf", 8192, True)
            self.assertEqual(with_pics[with_pics.index("--vision"):][:2], ["--vision", "--max-context"])
            self.assertNotIn("--kv", with_pics)                                                       # the Metal window keeps the K/V cache in int8 only and ignores --kv


class Chain(unittest.TestCase):
    def inputs(self, root: Path):
        strata, ple, mtp = root / "Compact.strata", root / "PLE.gguf", root / "MTP.strata"
        for p in (strata, ple, mtp):
            p.write_bytes(b"x")
            os.utime(p, (time.time() - 100, time.time() - 100))
        return strata, ple, mtp

    def test_the_steps_run_in_order_with_the_right_flags(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            strata, ple, mtp = self.inputs(root)
            paths = F.metal_paths(root, "Compact")
            ran: list = []
            with mock.patch.multiple(setup, run=fake_tools(ran), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None):
                mtp_ok = setup.qwen4_metal_prepare(paths, strata, ple, tok_files(root), mtp)
            self.assertTrue(mtp_ok)
            self.assertEqual([Path(c[1]).name for c in ran], ["qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py", "qwen4_mtp_strata_to_gguf.py"])
            self.assertEqual(ran[0][2:], ["--strata", str(strata), "--hf-dir", str(paths["hf"]), "--ple-gguf", str(ple), "--out", str(paths["gguf"])])
            self.assertEqual(ran[1][2:], ["--gguf", str(paths["gguf"]), "--out", str(paths["pack"]), "--compat-bf16"])
            self.assertEqual(ran[2][2:], [str(paths["pack"])])
            self.assertEqual(ran[3][2:-1], ["--strata", str(mtp), "--out"])
            self.assertEqual(paths["mtp_gguf"].read_bytes(), b"gguf")
            self.assertTrue((paths["hf"] / "tokenizer-compat" / "tokenizer.json").is_file())          # the HF directory the converter reads
            self.assertTrue((paths["mtp_dir"] / "rt").is_dir())                                       # the engine reads mtp-q2_0.gguf next to the rt folder it is given
            self.assertEqual(paths["profile"].stat().st_size, 81944)                                 # the neutral 40 x 256 profile
            self.assertEqual(paths["profile"].read_bytes()[:4], b"STRP")

    def test_a_second_run_skips_every_step_whose_output_is_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            strata, ple, mtp = self.inputs(root)
            paths = F.metal_paths(root, "Balanced")
            ran: list = []
            with mock.patch.multiple(setup, run=fake_tools(ran), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None):
                setup.qwen4_metal_prepare(paths, strata, ple, tok_files(root), mtp)
                first = len(ran)
                self.assertEqual(setup.qwen4_metal_prepare(paths, strata, ple, tok_files(root), mtp), True)
            self.assertEqual((first, len(ran)), (4, 4))                                               # nothing ran the second time
            with mock.patch.multiple(setup, run=fake_tools(ran), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None):
                os.utime(strata, None)                                                                # a newer .strata: the conversion and what depends on it run again, not the draft layer
                setup.qwen4_metal_prepare(paths, strata, ple, tok_files(root), mtp)
            self.assertEqual([Path(c[1]).name for c in ran[4:]], ["qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py"])

    def test_tier_conversion_does_not_write_through_linked_draft_directories(self):
        for main in (False, True):
            for key in ("mtp_dir", "mtp_rt"):
                with self.subTest(main=main, key=key), tempfile.TemporaryDirectory() as sd:
                    root = Path(sd)
                    paths = (F.main_paths if main else F.metal_paths)(root, "Compact")
                    a, b = root / "a.strata", root / "b.strata"
                    a.write_bytes(b"A")
                    b.write_bytes(b"B")
                    paths["dir"].mkdir(parents=True, exist_ok=True)
                    with mock.patch.object(setup, "run", fake_tools([])):
                        setup.qwen4_convert_tier_draft(paths, a, main=main)
                        target = root / "other"
                        paths[key].rename(target)
                        try:
                            paths[key].symlink_to(target, target_is_directory=True)
                        except (NotImplementedError, OSError):
                            self.skipTest("directory symlinks unavailable")
                        def contents():
                            return {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
                        before = contents()
                        with self.assertRaises(OSError):
                            setup.qwen4_convert_tier_draft(paths, b, main=main)
                        self.assertEqual(contents(), before)
                        self.assertTrue(paths[key].is_symlink())

    def test_tier_partial_write_keeps_previous_draft_launchable(self):
        for main in (False, True):
            with self.subTest(main=main), tempfile.TemporaryDirectory() as sd:
                root = Path(sd)
                strata, ple, a = self.inputs(root)
                b = root / "B.strata"
                b.write_bytes(b"B")
                paths = (F.main_paths if main else F.metal_paths)(root, "Compact")
                tok = tok_files(root)

                def prepare(source):
                    if main:
                        return setup.qwen4_main_prepare(paths, strata, ple, tok, source, free_bytes=10**12)["mtp_ok"]
                    return setup.qwen4_metal_prepare(paths, strata, ple, tok, source)

                def partial(cmd, **kw):
                    out = Path(cmd[cmd.index("--out") + 1])
                    if main:
                        out.mkdir(parents=True, exist_ok=True)
                        out = out / "dense.bin"
                    out.write_bytes(b"partial B")
                    raise OSError("disk full")

                with mock.patch.multiple(setup, run=fake_tools([]), qwen4_ensure_zstd=lambda: None):
                    self.assertTrue(prepare(a))
                    args = F.main_engine_args(paths, ple, ctx=65536, kv="int8", build="Compact", backend="cuda") if main else F.metal_engine_args(paths, ple, 65536)
                    cfg = {"args": args, "exe": "component:strata-q4-lite", "model_name": F.model_key("Compact"), "backend": "cuda" if main else "metal",
                           F.MTP_CONFIG_KEY: str(paths["mtp_rt"]), F.MTP_SIDECAR_CONFIG_KEY: str(a)}
                    def snapshot():
                        return {p.name: p.read_bytes() for p in paths["mtp_dir"].rglob("*") if p.is_file()}

                    before = snapshot()
                    with mock.patch.object(setup, "run", partial):
                        self.assertFalse(prepare(b))
                    self.assertEqual(snapshot(), before)
                    self.assertEqual((paths["mtp_dir"] / F.METAL_MTP_SOURCE_FILE).read_text(), str(a.resolve()))
                    flags = K.extra_args(cfg, args, announce=False)
                    self.assertEqual(flags[flags.index("--mtp") + 1], cfg[F.MTP_CONFIG_KEY])

    @unittest.skipUnless(hasattr(setup, "qwen4_update_tier"), "this version predates tier updates")
    def test_v3_update_preserves_installed_main_draft_while_off(self):
        old, new = b"v2" * 500, b"v3" * 800
        name = F.MODEL_FILES["Compact"]

        def pin(data):
            return len(data), hashlib.sha256(data).hexdigest()

        for choice in ("default", "explicit", "absent", "shared", "legacy", "competing", "failed"):
            with self.subTest(choice=choice), tempfile.TemporaryDirectory() as sd, \
                    mock.patch.dict(F.FILES, {name: pin(new), F.MTP_FILE: pin(b"default")}), \
                    mock.patch.dict(F.FILES_V2, {name: pin(old)}), \
                    mock.patch.object(F, "main_disk_check", return_value=(True, None)), \
                    mock.patch.multiple(setup, run=fake_tools([]), qwen4_ensure_zstd=lambda: None):
                root = Path(sd)
                strata, ple = root / name, root / F.PLE_FILES["Q4"]
                strata.write_bytes(old)
                ple.write_bytes(b"ple")
                (root / F.MTP_FILE).write_bytes(b"default")
                source = root / F.MTP_FILE if choice != "absent" else None
                paths = F.main_paths(root, "Compact")
                args = F.main_engine_args(paths, ple, ctx=65536, kv="int8", build="Compact", backend="cuda")
                cfg = {"args": args, "exe": "component:strata-q4-lite", "model_name": F.model_key("Compact"), "backend": "cuda", "mtp": False}
                if choice in ("shared", "legacy", "competing", "failed"):
                    shared = root / "data" / "models" / F.FAMILY
                    shared.mkdir(parents=True)
                    source = source.rename(shared / F.MTP_FILE)
                if choice == "explicit":
                    source = root / "custom.strata"
                    source.write_bytes(b"explicit")
                    cfg[F.MTP_SIDECAR_CONFIG_KEY] = str(source)
                if source:
                    cfg[F.MTP_CONFIG_KEY] = str(paths["mtp_rt"])
                setup.qwen4_main_prepare(paths, strata, ple, tok_files(root), source)
                if choice == "competing":
                    (root / F.MTP_FILE).write_bytes(b"another")
                if choice == "legacy":
                    (paths["mtp_dir"] / F.METAL_MTP_SOURCE_FILE).unlink()
                config = root / "config.json"
                config.write_text(json.dumps(cfg))
                ran = []
                fail = "qwen4_mtp_strata_rt.py" if choice == "failed" else None
                with mock.patch.object(setup, "run", fake_tools(ran, fail)), \
                        mock.patch.object(setup, "download", side_effect=AssertionError("unexpected download")):
                    result = setup.qwen4_update_tier(config, fetch=lambda p: p.write_bytes(new), free_bytes=10**12, running=lambda p: False)
                self.assertEqual(result["updated"], not fail, result)
                if fail:
                    self.assertTrue(any(c[1].endswith(fail) for c in ran))
                self.assertEqual(strata.read_bytes(), old if fail else new)
                self.assertEqual(json.loads(config.read_text()), cfg)
                self.assertNotIn("--mtp", K.extra_args(cfg, args, announce=False))
                if not source:
                    self.assertFalse(paths["mtp_dir"].exists())
                    self.assertFalse(any("qwen4_mtp" in c[1] for c in ran))
                    continue
                flags = K.extra_args({**cfg, "mtp": True}, args, announce=False)
                self.assertIn("--mtp", flags)
                self.assertEqual(flags[flags.index("--mtp") + 1], cfg[F.MTP_CONFIG_KEY])
                self.assertEqual((paths["mtp_rt"] / "dense.bin").read_bytes(), source.read_bytes())
                self.assertEqual((paths["mtp_dir"] / F.METAL_MTP_SOURCE_FILE).read_text(), str(source.resolve()))

    def test_tier_sidecar_switches_older_sources_and_returns_to_default(self):
        for main in (False, True):
            with self.subTest(main=main), tempfile.TemporaryDirectory() as sd:
                root = Path(sd)
                strata, ple, _ = self.inputs(root)
                tok = tok_files(root)
                paths = (F.main_paths if main else F.metal_paths)(root, "Compact")
                default, a, b = (root / name for name in (F.MTP_FILE, "A.strata", "B.strata"))
                for source in (default, a, b):
                    source.write_bytes(BLOB)
                    os.utime(source, (100, 100))
                ran = []
                with mock.patch.multiple(setup, run=fake_tools(ran), qwen4_ensure_zstd=lambda: None):
                    for source in (default, a, a, b, default):
                        if main:
                            self.assertTrue(setup.qwen4_main_prepare(paths, strata, ple, tok, source, free_bytes=100_000_000_000)["mtp_ok"])
                        else:
                            self.assertTrue(setup.qwen4_metal_prepare(paths, strata, ple, tok, source))
                self.assertEqual([Path(c[c.index("--strata") + 1]) for c in ran if "qwen4_mtp_strata" in c[1]], [default, a, b, default])

    def test_a_failing_draft_layer_step_is_one_warning_and_mtp_off(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            strata, ple, mtp = self.inputs(root)
            paths = F.metal_paths(root, "Compact")
            warned: list = []
            with mock.patch.multiple(setup, run=fake_tools([], fail="qwen4_mtp_strata_to_gguf.py"), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None, warn=lambda t="", *x: warned.append(t)):
                self.assertFalse(setup.qwen4_metal_prepare(paths, strata, ple, tok_files(root), mtp))
            self.assertEqual(len(warned), 1)
            self.assertIn("MTP is off", warned[0])
            self.assertTrue(paths["gguf"].is_file())                                                  # the model itself is there

    def test_no_draft_layer_file_means_no_draft_layer_step(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            strata, ple, _mtp = self.inputs(root)
            ran: list = []
            with mock.patch.multiple(setup, run=fake_tools(ran), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None):
                self.assertFalse(setup.qwen4_metal_prepare(F.metal_paths(root, "Compact"), strata, ple, tok_files(root), None))
            self.assertNotIn("qwen4_mtp_strata_to_gguf.py", [Path(c[1]).name for c in ran])

    def test_a_failing_required_step_stops(self):
        for tool in ("qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py"):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                strata, ple, mtp = self.inputs(root)
                with mock.patch.multiple(setup, run=fake_tools([], fail=tool), qwen4_ensure_zstd=lambda: None, say=lambda *x, **y: None):
                    with self.assertRaises(SystemExit):
                        setup.qwen4_metal_prepare(F.metal_paths(root, "Compact"), strata, ple, tok_files(root), mtp)

    def test_a_missing_tool_is_one_plain_sentence(self):
        with mock.patch.object(setup, "ROOT", Path(tempfile.gettempdir()) / "no-such-strata-tree"), mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                setup.qwen4_metal_tool("to_gguf", "converts the model")
        self.assertIn("tools/qwen4_strata_to_gguf.py", fail.call_args[0][0])


class Install(unittest.TestCase):
    """install_qwen4 for a .strata tier with the Mac backend, end to end with the outside world replaced."""

    def run_install(self, *, fail=None, mtp_file=True, reader=True, local_source=False, **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.FILES, TINY):
            root = Path(d)
            ram = kw.pop("ram", 64)
            seed = kw.pop("seed", ())                                  # files of the model already on the disk (a Load / Prepare of an existing model, not a fresh download)
            written, says, fetched, ran = {}, [], [], []
            gpu = {"index": 0, "name": "Apple M5 Max", "vendor": "apple", "vram_gb": 0.0, "unified_gb": float(ram), "uma": True, "count": 1}
            a = ns(context=kw.pop("context", 65536), models_dir=str(root / "models"), rope_scaling=None, rope_scale=None, kv=kw.pop("kv", None), resident_budget_gib=None, low_ram=None,
                   backend=None, gpu=None, host=None, api_key=None, browser=None, no_start=True, **kw)
            eng = root / "engine"
            eng.mkdir()
            if reader:
                (eng / setup.VEXE).write_bytes(b"strata-vision")                              # the picture reader program of the engine package
            model_folder = root / "models" / F.FAMILY
            model_folder.mkdir(parents=True)
            for name in seed:
                (model_folder / name).write_bytes(BLOB)
            if local_source:
                a.gguf_dir = str(model_folder)
            toks = tok_files(root)
            fetch_local = setup.qwen4_fetch

            def fake_fetch(a_, name, folder, own):
                fetched.append(name)
                if own:
                    return fetch_local(a_, name, folder, own)
                p = Path(folder) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(BLOB)
                return p

            def fake_optional(a_, name, folder, own, model, extra=(), what=""):
                return fake_fetch(a_, name, folder, own) if mtp_file else None
            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t), step=lambda *x: None,
                           pip_install=lambda *x, **y: None, runtime_packages=lambda: [], own_strata_check=lambda p: None, qwen4_ensure_zstd=lambda: None,
                           engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"), data_folder_for=lambda a: (root / "data", False), home=lambda: root,
                           write_setup_config=lambda path, cfg, *x, **y: written.update(path=path, cfg=cfg), write_run_script=lambda *x, **y: Path("run.sh"),
                           engine_exe=lambda e: "component:strata-q4-lite", run_tag=lambda a, family, fam, model: fam["tag"] + model.lower(),
                           qwen4_fetch=fake_fetch, qwen4_optional=fake_optional, qwen4_tokenizer_raw=lambda *x, **y: toks, qwen4_backend=lambda *x, **y: "metal",
                           hy4_pc=lambda g, r: (None, float(r), True), explicit_args=lambda a: [], run=fake_tools(ran, fail))
            with mock.patch.multiple(setup, **patches):
                rc = setup.install_qwen4(a, "qwen4-35b-a3b", gpu, False, [], None, False, 8080, ram, None)
            return rc, written, says, fetched, ran, root

    def test_a_local_tier_uses_the_ple_already_on_disk(self):
        q8 = F.ple_file("Q8")
        options = dict(model="Compact", seed=(F.build_file("Compact"), q8), local_source=True,
                       mtp_file=False, mtp="off", vision="no")
        rc, written, _, fetched, ran, _ = self.run_install(**options)
        self.assertEqual(rc, 0)
        self.assertEqual(fetched, [F.build_file("Compact"), q8])
        args = written["cfg"]["args"]
        self.assertEqual(Path(args[args.index("--ple-gguf") + 1]).name, q8)
        self.assertTrue(any("--ple-gguf" in cmd and Path(cmd[cmd.index("--ple-gguf") + 1]).name == q8
                            for cmd in ran))
        with self.assertRaises(SystemExit):
            self.run_install(ple="q4", **options)

    def test_a_tier_that_is_on_the_disk_never_fetches_the_draft_layer_with_drafting_auto(self):
        seed = (F.build_file("Compact"), F.ple_file("Q4"))
        with mock.patch.object(setup, "qwen4_main_repairs_drafter", return_value=False):            # where Auto does not mean the MTP: the 0.2.28 rule as it was
            rc, w, says, fetched, ran, root = self.run_install(model="Compact", seed=seed)
        self.assertEqual(rc, 0)
        self.assertNotIn(F.MTP_FILE, fetched)
        self.assertNotIn("qwen4_mtp_strata_to_gguf.py", [Path(c[1]).name for c in ran])            # no draft-layer conversion either
        self.assertNotIn(F.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("Draft layer not downloaded; turn Drafting to MTP to download it" in s for s in says), says)
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", seed=seed)              # the owner's repair (0.2.32): a Mac is a unified pool, Auto means the MTP: fetched once
        self.assertEqual(rc, 0)
        self.assertIn(F.MTP_FILE, fetched)
        self.assertIn(F.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("The draft layer (MTP) is missing; downloading it once" in s for s in says), says)
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", seed=seed, mtp="on")    # named: fetched and converted
        self.assertIn(F.MTP_FILE, fetched)
        self.assertIn(F.MTP_CONFIG_KEY, w["cfg"])
        rc, w, says, fetched, ran, root = self.run_install(model="Compact")                          # a fresh download: fetched
        self.assertIn(F.MTP_FILE, fetched)

    def test_the_config_the_mac_install_writes(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact")
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        folder = root / "models" / "qwen4-35b-a3b"
        paths = F.metal_paths(folder, "Compact")
        self.assertEqual(sorted(fetched), sorted([F.build_file("Compact"), F.ple_file("Q4"), F.MTP_FILE, F.VISION_FILE]))        # the tier, the PLE table (Q4: it is read from the disk), the drafter's and the picture reader's files
        self.assertEqual(cfg["exe"], F.exe_reference("Compact", "metal"))                                         # the component's own program `strata`
        self.assertEqual((cfg["arch"], cfg["model_name"], cfg["backend"], cfg["drafting"]), (F.ARCH, "qwen4-35b-a3b-compact", "metal", "off"))
        self.assertEqual(cfg["args"], F.metal_engine_args(paths, folder / F.ple_file("Q4"), 65536, True))
        self.assertEqual(cfg["env"], {"STRATA_METAL_STREAM": "0", "STRATA_HC_Q8": "0", "STRATA_PREFILL_CPU_SHARE": "0"})
        self.assertEqual(cfg["tokenizer"], str(paths["pack"] / "tokenizer"))
        self.assertEqual(cfg[F.MTP_CONFIG_KEY], str(paths["mtp_rt"]))
        self.assertEqual((cfg[F.MTP_MODE_KEY], cfg[F.MTP_SPEC_CONFIG_KEY]), ("auto", 2))                          # on by default; the depth stays 2 on this path
        self.assertEqual(cfg[F.EFFORT_CONFIG_KEY], F.DEFAULT_EFFORT)
        self.assertEqual(cfg["args"].count("--vision"), 1)                                                        # a bare flag: the reader is the "vision" section
        self.assertEqual(cfg["args"][cfg["args"].index("--vision") + 1].startswith("--"), True)
        self.assertEqual(cfg["vision"], {"exe": str(root / "engine" / setup.VEXE), "mmproj": str(paths["mmproj"]), "model": str(paths["gguf"]), "gpu": True,
                                         "max_tokens": setup.vision_tokens(None, "gpu", None)})
        self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
        for flag in F.ALL_LOOP_FLAGS:
            self.assertNotIn(flag, cfg["args"])
        for f in ("--model", "--max-ctx", "--mtp"):                                                               # the standalone host's spellings are not here
            self.assertNotIn(f, cfg["args"])
        self.assertEqual([Path(c[1]).name for c in ran], ["qwen4_strata_to_gguf.py", "iq_pack.py", "qwen4_strata_pack_fix.py", "qwen4_mtp_strata_to_gguf.py", "qwen4_vision_strata_to_gguf.py"])
        self.assertEqual(ran[-1][2:], ["--strata", str(folder / F.VISION_FILE), "--out", str(paths["mmproj"])])
        self.assertFalse(any("Memory plan" in s or "never wrong" in s or "share the one memory pool" in s for s in says), says)

    def test_loop_on_fetches_the_file_and_writes_the_qwen4exp_flags_with_mtp_still_on(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", loop="on")
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        loop = root / "models" / "qwen4-35b-a3b" / F.LOOP_FILE
        self.assertIn(F.LOOP_FILE, fetched)
        self.assertEqual(cfg[F.LOOP_CONFIG_KEY], str(loop))
        a = cfg["args"]
        self.assertEqual(a[a.index("--loop-adapter") + 1], str(loop))
        self.assertEqual(a[a.index("--loop-passes") + 1], "2")
        self.assertEqual(a[a.index("--loop-coda") + 1], "compact")                       # the Metal engine takes universal | compact (never auto): compact for the Compact tier
        self.assertNotIn("--loop-direct-t1", a)      # the server's own option, never an engine flag
        self.assertIs(cfg[F.LOOP_DIRECT_CONFIG_KEY], True)
        self.assertNotIn("--kv", a)
        self.assertNotIn("--loop", a)                                                    # the standalone host's spelling is not here
        self.assertIn(F.MTP_CONFIG_KEY, cfg)                                             # MTP stays on with the Loop on a Mac
        rc, w, says, fetched, ran, root = self.run_install(model="Ultra", loop="on")
        a = w["cfg"]["args"]
        self.assertEqual(a[a.index("--loop-coda") + 1], "universal")
        rc, w, says, fetched, ran, root = self.run_install(model="Compact")
        self.assertNotIn(F.LOOP_CONFIG_KEY, w["cfg"])                                    # Loop off: nothing, as before
        self.assertNotIn(F.LOOP_FILE, fetched)

    def test_mtp_off_leaves_the_drafter_out(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Balanced", mtp="off")
        cfg = w["cfg"]
        self.assertNotIn(F.MTP_FILE, fetched)
        self.assertNotIn(F.MTP_CONFIG_KEY, cfg)
        self.assertNotIn("qwen4_mtp_strata_to_gguf.py", [Path(c[1]).name for c in ran])
        self.assertEqual(cfg["exe"], "component:strata-q4-lite")

    def test_a_failing_draft_layer_still_installs(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", fail="qwen4_mtp_strata_to_gguf.py")
        self.assertEqual(rc, 0)
        self.assertNotIn(F.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any(s.startswith("warn") and "MTP is off" in s for s in says), says)

    def test_pictures_off_downloads_the_reader_but_does_not_use_it(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", vision="no")
        cfg = w["cfg"]
        self.assertIn(F.VISION_FILE, fetched, "0.2.28 (owner): the picture file comes with the model; the box only decides use")
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("vision", cfg)
        self.assertNotIn("qwen4_vision_strata_to_gguf.py", [Path(c[1]).name for c in ran])

    def test_a_failing_picture_conversion_is_one_warning_and_pictures_off(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", fail="qwen4_vision_strata_to_gguf.py")
        self.assertEqual(rc, 0)
        self.assertNotIn("vision", w["cfg"])
        self.assertNotIn("--vision", w["cfg"]["args"])
        self.assertEqual(len([s for s in says if s.startswith("warn") and "picture reader" in s]), 1, says)
        self.assertIn(F.MTP_CONFIG_KEY, w["cfg"])                                                         # the draft layer is not touched by it

    def test_a_missing_picture_tool_is_one_sentence_and_pictures_off(self):
        real_root = setup.ROOT
        with tempfile.TemporaryDirectory() as d:
            fake_root = Path(d)
            for rel in F.METAL_TOOLS.values():
                if "vision" not in rel:
                    (fake_root / rel).parent.mkdir(parents=True, exist_ok=True)
                    (fake_root / rel).write_text("# fake", encoding="utf-8")
            (fake_root / "tests" / "data").mkdir(parents=True)
            with mock.patch.object(setup, "ROOT", fake_root):
                rc, w, says, fetched, ran, root = self.run_install(model="Compact")
        self.assertEqual(rc, 0)
        self.assertNotIn("vision", w["cfg"])
        self.assertTrue(any(s == "warn " + F.METAL_COMING_NOTE for s in says), says)
        self.assertEqual(real_root, setup.ROOT)

    def test_no_reader_program_in_the_engine_package_means_pictures_off(self):
        rc, w, says, fetched, ran, root = self.run_install(model="Compact", reader=False)
        self.assertNotIn("vision", w["cfg"])
        self.assertNotIn("--vision", w["cfg"]["args"])
        self.assertTrue(any(s.startswith("warn") and setup.VEXE in s for s in says), says)

    def test_a_failing_conversion_stops_before_a_config_is_written(self):
        with self.assertRaises(SystemExit):
            self.run_install(model="Compact", fail="qwen4_strata_to_gguf.py")

    def test_no_kv_flag_is_ever_written_on_a_mac(self):
        for word in (None, "fp16", "int8", "q4_0"):
            with self.subTest(kv=word):
                rc, w, says, *_ = self.run_install(model="Compact", kv=word)
                self.assertNotIn("--kv", w["cfg"]["args"])
                self.assertEqual(any(s.startswith("warn") and "--kv is not used on a Mac" in s for s in says), word is not None)

    def test_the_menu_default_for_a_mac_follows_the_pool(self):
        rc, w, says, fetched, ran, root = self.run_install(model=None, ram=36)
        self.assertEqual(w["cfg"]["model_name"], "qwen4-35b-a3b-compact")           # a 36 GB Mac: the largest tier whose experts, dense half and cache fit what the pool keeps (the v3 Balanced needs 40 GB)
        rc, w, says, fetched, ran, root = self.run_install(model=None, ram=40)
        self.assertEqual(w["cfg"]["model_name"], "qwen4-35b-a3b-balanced")


class Fit(unittest.TestCase):
    def test_a_mac_tier_is_one_pool_with_the_ple_table_on_the_disk(self):
        rows = {r["build"]: r for r in qwen4_fit.rows(None, 36, unified=True, backend="metal")}
        self.assertEqual({b: r["mode"] for b, r in rows.items()}, {"Compact": "unified", "Balanced": "drive", "Ultra": "drive"})       # nothing is refused: the v3 Balanced and Ultra on a 36 GB Mac stream from the drive
        self.assertTrue(all(r["ple"] == "Q4" for r in rows.values()))
        self.assertEqual([b for b, r in rows.items() if r["recommended"]], ["Compact"])
        c, u = qwen4_fit.metal_pool_gib("Compact"), qwen4_fit.metal_pool_gib("Ultra")
        self.assertLess(c, u)
        self.assertGreater(c, 11.0)                                                     # about 8 GB of experts + 3.6 GB dense (Q4-METAL) + the cache and the work memory
        adv = qwen4_fit.advise(None, 16, unified=True, build="Compact", backend="metal")
        self.assertEqual(adv["mode"], "drive")                                          # nothing is refused: a 16 GB Mac streams from the drive (slower, never wrong)
        self.assertEqual(qwen4_fit.advise(None, 64, unified=True, build="Ultra", backend="metal")["mode"], "unified")
        self.assertEqual(qwen4_fit.advise(None, 64, unified=True, build="Compact", backend="metal")["ram_need_gib"], round(qwen4_fit.metal_pool_gib("Compact", None, True) + qwen4_fit.UMA_RESERVE_GIB, 2))

    def test_the_other_backends_are_not_touched(self):
        self.assertEqual(qwen4_fit.rows(24.0, 64), qwen4_fit.rows(24.0, 64, backend="cuda"))
        self.assertEqual(qwen4_fit.recommend(None, 64, unified=True), qwen4_fit.recommend(None, 64, unified=True, backend="cuda"))

    def test_the_draft_depth_is_two_on_a_mac_tier_and_three_elsewhere(self):
        self.assertEqual(qwen4_fit.mtp_spec_k("Apple M5 Max", "Compact", "metal"), 2)
        self.assertEqual(qwen4_fit.mtp_spec_k("RTX 3060", F.GGUF_BUILD, "cuda"), 3)
        self.assertEqual(qwen4_fit.mtp_spec_k("RTX 3060"), 3)
        self.assertEqual(qwen4_fit.mtp_spec_k(None, F.GGUF_BUILD, "metal"), 3)


class Serve(unittest.TestCase):
    CFG = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "drafting": "off", "backend": "metal",
           "args": ["--pack", "/d/pack", "--native", "/d/Compact.gguf", "--native-dense-gguf", "/d/Compact.gguf", "--ple-gguf", "/m/PLE.gguf", "--expert-profile", "/d/profile.bin",
                    "--expert-cache", "64", "--mmap-experts", "--prefill", "auto", "--spec", "2", "--max-context", "65536"]}

    def test_a_mac_tier_is_not_the_standalone_host(self):
        self.assertFalse(K.is_strata_build(self.CFG))
        self.assertTrue(K.is_strata_build({**self.CFG, "backend": "hip"}))          # only AMD still has the standalone host (owner 2026-12-14)
        self.assertFalse(K.is_strata_build({**self.CFG, "backend": "cuda"}))
        self.assertFalse(K.is_strata_build({k: v for k, v in self.CFG.items() if k != "backend"}))
        self.assertTrue(K.engine_serves(self.CFG, None))
        self.assertIsNone(K.serve_blocked(self.CFG, None))

    def test_the_draft_layer_is_added_without_touching_the_spec_depth(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "rt"
            rt.mkdir()
            (Path(d) / F.METAL_MTP_GGUF).write_bytes(b"g")                           # the converted draft layer beside the runtime folder (a start leaves a missing one out)
            cfg = {**self.CFG, F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto", F.MTP_SPEC_CONFIG_KEY: 2}
            args = K.extra_args(cfg, cfg["args"], None, announce=False)
            self.assertEqual(args[args.index("--mtp") + 1], str(rt))
            self.assertEqual(args[args.index("--spec") + 1], "2")                       # not --spec 3, not --spec-min-p
            self.assertNotIn("--spec-min-p", args)
            self.assertEqual(args.count("--spec"), 1)
            off = {**cfg, F.MTP_MODE_KEY: "off"}
            self.assertNotIn("--mtp", K.extra_args(off, off["args"], None, announce=False))

    def test_the_mac_tier_keeps_pictures_where_the_engine_reads_them_and_loop_off(self):
        cfg = {**self.CFG, "args": [*self.CFG["args"], "--vision"]}
        with mock.patch.object(K, "probe", return_value={"images": "1"}):
            args = K.extra_args(cfg, cfg["args"], "/e/strata", announce=False)
        self.assertIn("--vision", args)                                                 # the engine says images=1: kept
        with mock.patch.object(K, "probe", return_value={"images": "0"}):
            args = K.extra_args(cfg, cfg["args"], "/e/strata", announce=False)
        self.assertNotIn("--vision", args)                                              # an engine that reads none starts without
        self.assertEqual(args[args.index("--spec") + 1], "2")


class Adopt(unittest.TestCase):
    def test_adopt_writes_the_same_config_setup_does(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.FILES, TINY):
            td = Path(d)
            folder = td / "models" / "qwen4-35b-a3b"
            folder.mkdir(parents=True)
            (folder / F.build_file("Compact")).write_bytes(b"x")
            (folder / F.ple_file("Q4")).write_bytes(BLOB)
            paths = F.metal_paths(folder, "Compact")
            paths["gguf"].parent.mkdir(parents=True)
            paths["gguf"].write_bytes(b"x")
            paths["profile"].write_bytes(b"x")
            (paths["pack"] / "tokenizer").mkdir(parents=True)
            (paths["pack"] / "native_experts.txt").write_text("x", encoding="utf-8")
            (paths["pack"] / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            (paths["mtp_rt"]).mkdir(parents=True)
            (paths["mtp_rt"] / "dense.bin").write_bytes(b"x")
            cfg, problems = adopt.plan(family="qwen4-35b-a3b", model="Compact", model_dir=folder, data_dir=td, src=td, context=65536, kv=None, model_name="qwen4-35b-a3b-compact",
                                       family_def={}, log=td / "x.log", backend="metal")
            self.assertEqual(problems, [])
            self.assertEqual(cfg["exe"], F.exe_reference("Compact", "metal"))
            self.assertEqual(cfg["args"], F.metal_engine_args(paths, folder / F.ple_file("Q4"), 65536))
            self.assertNotIn("--kv", cfg["args"])
            self.assertEqual(cfg["env"], F.METAL_ENV)
            self.assertEqual(cfg[F.MTP_CONFIG_KEY], str(paths["mtp_rt"]))
            self.assertEqual(cfg[F.MTP_SPEC_CONFIG_KEY], 2)
            self.assertEqual(cfg["backend"], "metal")

    def test_adopt_says_what_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            folder = td / "models" / "qwen4-35b-a3b"
            folder.mkdir(parents=True)
            (folder / F.build_file("Compact")).write_bytes(b"x")
            cfg, problems = adopt.plan(family="qwen4-35b-a3b", model="Compact", model_dir=folder, data_dir=td, src=td, context=65536, kv=None, model_name="qwen4-35b-a3b-compact",
                                       family_def={}, log=td / "x.log", backend="metal")
            self.assertIsNone(cfg)
            self.assertTrue(any("setup makes" in p for p in problems), problems)


class Catalog(unittest.TestCase):
    def test_a_mac_tier_needs_no_second_program(self):
        self.assertEqual(M.Strata.qwen4_program_row("Compact", "metal"), {})
        self.assertEqual(M.Strata.qwen4_program_row(F.GGUF_BUILD, "cuda"), {})
        with mock.patch.object(F, "engine_has_program", return_value=False):
            self.assertEqual(M.Strata.qwen4_program_row("Compact", "hip"), {"engine_has_program": False})
            self.assertEqual(M.Strata.qwen4_program_row("Compact", "cuda"), {})                   # no engine installed here: nothing to judge (NVIDIA asks the main-route word, tier_engine_ready)
            self.assertEqual(M.Strata.qwen4_program_row("Compact", "metal"), {})
            with mock.patch.object(M.sys, "platform", "darwin"):                       # no fit row on a Mac (backend unknown): still no second program needed
                self.assertEqual(M.Strata.qwen4_program_row("Compact", None), {})

    def test_the_launch_says_nothing_about_a_second_program_on_a_mac(self):
        """A q4_lite package with only `strata` (and `strata-vision`): the Terminal's Engine step warns "needs a newer engine" for a .strata build on cuda, never on metal."""
        from strata_cli.launch import runner as R
        from strata_control import shape_engine as SE
        for backend, warned in (("metal", False), ("hip", True)):
            fake = mock.Mock()
            fake.components_dir = None
            fake.feed = "/feed"
            fake.is_qwen4.return_value = True
            fake.s = mock.Mock(model="Compact")
            fake.model_title.return_value = "Qwen Qwen4-35B-A3B"
            fake.loop_backend.return_value = backend
            events = []
            fake.emit.side_effect = lambda stage, text, *a, **k: events.append((text, k.get("level")))
            found = mock.Mock(version="0.1.74", backend=backend)
            with mock.patch.object(SE, "ensure", return_value=Path("/x/strata")), mock.patch.object(SE, "find", return_value=found), \
                    mock.patch.object(F, "engine_has_program", return_value=False):
                R.Runner.ensure_shape_engine(fake, "q4_lite")
            self.assertEqual(any(level == "warn" and "needs a newer engine" in text for text, level in events), warned, (backend, events))


class ZstandardForTheConverters(unittest.TestCase):
    """The Mac converters read the .strata manifest (zstd).  The app's install mode never runs pip, so the package has to be IN the hash-locked bundle, and setup must say so plainly when it is not."""

    def test_every_runtime_lock_names_zstandard_with_a_hash(self):
        import re
        locks = HERE.parents[1] / "tools" / "packaging" / "locks"
        found = sorted(locks.glob("runtime-*-cp312.txt"))
        self.assertGreaterEqual(len(found), 4)
        for lock in found:
            text = lock.read_text(encoding="utf-8")
            self.assertRegex(text, r"(?m)^zstandard==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock.name)
        self.assertIn("zstandard==", (HERE.parent / "requirements.txt").read_text(encoding="utf-8"))

    def test_the_app_install_mode_with_and_without_the_module(self):
        with mock.patch.object(setup, "CONTROL", True), mock.patch.dict(sys.modules, {"zstandard": object()}), \
                mock.patch.object(setup, "pip_install", side_effect=AssertionError("the app never runs pip")), mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            setup.qwen4_ensure_zstd()                          # present: nothing to do
            fail.assert_not_called()
        with mock.patch.object(setup, "CONTROL", True), mock.patch.dict(sys.modules, {"zstandard": None}), \
                mock.patch.object(setup, "pip_install", side_effect=AssertionError("the app never runs pip")), mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                setup.qwen4_ensure_zstd()
            self.assertIn("lacks the zstandard package", fail.call_args[0][0])
            self.assertIn("reinstall", fail.call_args[0][1])

    def test_a_source_checkout_still_installs_it(self):
        with mock.patch.object(setup, "CONTROL", False), mock.patch.dict(sys.modules, {"zstandard": None}), mock.patch.object(setup, "pip_install") as pip:
            setup.qwen4_ensure_zstd()
        self.assertEqual(pip.call_args[0][0], ["zstandard"])


if __name__ == "__main__":
    unittest.main()
