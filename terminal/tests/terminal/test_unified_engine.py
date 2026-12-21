"""Native family dispatch, without an engine, GPU, network or model files."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from strata_control import engine_component as ec, shape_engine as shapes


class UnifiedEngine(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "tests" / "fictional components"
        self.exe = self.root / "engine" / "package" / "strata.exe"
        self.main = Mock(id=ec.COMPONENT_ID, exe=self.exe, root=self.exe.parent,
                         files=(), platform="windows-x86_64", version="0.13.1")
        ec._native_families.cache_clear()
        self.addCleanup(ec._native_families.cache_clear)

    def test_probe_requires_both_queries_and_caches_per_file(self):
        result = subprocess.CompletedProcess([], 0, "qwen4exp hy4 inkling2 qwen35 nemochonk")
        with patch.object(Path, "stat", return_value=Mock(st_size=1, st_mtime_ns=123, st_ino=5)) as stat, \
                patch.object(ec, "package_lib_dirs", return_value=[]), patch.object(subprocess, "run", return_value=result) as run:
            self.assertEqual(ec.family_args(self.exe, "hy4"), ["--family", "hy4"])
            self.assertEqual(ec.family_args(self.exe, "hy4"), ["--family", "hy4"])
            self.assertEqual(ec.family_args(self.exe, "q4_lite"), [])
            self.assertEqual(ec.family_args(self.exe.with_name("strata-hy4.exe"), "hy4"), [])
            self.assertEqual([c.args[0][1:] for c in run.call_args_list], [["--families"], ["--family", "hy4", "--families"]])
            stat.return_value.st_mtime_ns += 1
            run.side_effect = [result, subprocess.CompletedProcess([], 2, "")]
            self.assertEqual(ec.family_args(self.exe, "nemochonk"), [])
            self.assertEqual(run.call_count, 4)

    def test_shape_fallback_only_for_real_advertised_families(self):
        def choose(root, **kw):
            if root != self.root:
                raise ec.EngineMissing("no dedicated installation")
            self.assertTrue(kw["full"])
            self.assertEqual(kw["backend"], "cuda")
            return self.main

        with patch.object(ec, "resolve", side_effect=choose), patch.object(ec, "family_args") as select:
            select.side_effect = lambda exe, shape: ["--family", shape] if shape != "q4_lite" else []
            for shape in ("hy4", "ling32", "inkling2", "nemochonk", "ergo"):
                self.assertEqual(ec.expand(shapes.reference(shape), {"backend": "cuda"}, root=self.root), str(self.exe))
                select.assert_called_with(self.exe, "ncx" if shape == "nemochonk" else shape)
                self.assertEqual(ec.NATIVE_FAMILY[ec.reference_arch(shapes.reference(shape))], shape)
            with self.assertRaises(shapes.ShapeEngineMissing):
                ec.expand(shapes.reference("q4_lite"), {"backend": "cuda"}, root=self.root)
            select.side_effect = None
            select.return_value = ["--family", "q4_lite"]
            self.assertEqual(ec.expand(shapes.reference("q4_lite"), {"backend": "cuda"}, root=self.root), str(self.exe))
            for ref in ("component:strata-q4-lite/strata-q4-lite", "component:strata-q4-mid"):
                with self.assertRaises(shapes.ShapeEngineMissing):
                    ec.expand(ref, {"backend": "cuda"}, root=self.root)

    def test_nemochonk_pack_does_not_use_a_gguf_only_dispatcher(self):
        cfg = {"arch": "nemochonk", "args": ["--model", "Compact.strata", "--dmtp5", "DMTP5.strata"]}
        self.assertEqual(ec.native_family(cfg), "ncx")
        with patch.object(ec, "resolve", side_effect=[ec.EngineMissing("missing shape"), self.main]), \
                patch.object(ec, "family_args", side_effect=lambda exe, family: ["--family", family] if family == "nemochonk" else []):
            with self.assertRaises(shapes.ShapeEngineMissing):
                ec.expand("component:strata-nemochonk", cfg, root=self.root)
        gguf = {"arch": "nemochonk", "args": ["--model", "local.gguf"]}
        self.assertEqual(ec.native_family(gguf), "nemochonk")
        with patch.object(ec, "resolve", side_effect=[ec.EngineMissing("missing shape"), self.main]), \
                patch.object(ec, "family_args", return_value=["--family", "nemochonk"]) as select:
            self.assertEqual(ec.expand("component:strata-nemochonk", gguf, root=self.root), str(self.exe))
            select.assert_called_once_with(self.exe, "nemochonk")

    def test_existing_and_corrupt_dedicated_packages_never_fall_through(self):
        exe = self.exe.with_name("strata-inkling.exe")
        with patch.object(ec, "resolve", return_value=Mock(exe=exe)) as resolve, patch.object(ec, "family_args") as select:
            self.assertEqual(ec.expand(str(exe)), str(exe))
            resolve.assert_not_called()
            self.assertEqual(ec.expand("component:strata-inkling", root=self.root), str(exe))
            resolve.side_effect = ec.EngineIntegrityError("bad hash")
            with self.assertRaises(ec.EngineIntegrityError):
                ec.expand("component:strata-inkling", root=self.root)
            select.assert_not_called()

    def test_dense_main_is_checked_in_full(self):
        with patch.object(ec, "resolve", return_value=self.main) as resolve, \
                patch.object(ec, "family_args", return_value=["--family", "qwen35"]) as select:
            path = ec.expand("component:strata-engine", {"native_runner": "qwen38_dense"}, root=self.root, full=False)
            self.assertEqual(path, str(self.exe))
            self.assertTrue(resolve.call_args.kwargs["full"])
            select.assert_called_once_with(self.exe, "qwen35")

    def test_local_shape_launch_never_acquires_a_second_package(self):
        from strata_control import updater
        with patch.object(shapes, "newest_version", return_value=None), patch.object(shapes, "find", return_value=self.main), \
                patch.object(updater, "open_feed", side_effect=AssertionError("unexpected download")):
            self.assertEqual(shapes.ensure("ling32", "offline", components=self.root, hardware={"backend": "cuda"}), self.exe)

    def test_worker_info_targets_the_same_family(self):
        from serve import hy4_kind, inkling_kind, ling32_kind, qwen4_kind
        for kind, family in ((hy4_kind, "hy4"), (inkling_kind, "inkling2"), (ling32_kind, "ling32"), (qwen4_kind, "q4_lite")):
            with self.subTest(family=family), patch.object(Path, "is_file", return_value=True), \
                    patch.object(Path, "stat", return_value=Mock(st_size=1, st_mtime_ns=47)), \
                    patch.object(kind, "_PROBES", {}), patch.object(ec, "family_args", return_value=["--family", family]) as select, \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "arch=fixture")) as run:
                kind.probe(str(self.exe), ["--model", "pack.strata"])
                select.assert_called_once_with(str(self.exe), family)
                self.assertEqual(run.call_args.args[0][:5], [str(self.exe), "--family", family, "--info", "pack.strata"])

    def test_reference_without_arch_keeps_its_adapter_and_the_saved_config(self):
        from serve.server import with_component_engine
        cfg = {"exe": "component:strata-hy4", "args": ["--model", "pack.strata"]}
        with patch.object(ec, "expand", return_value=str(self.exe)):
            ready = with_component_engine(cfg)
        self.assertEqual(ready["arch"], "hy4flash")
        self.assertEqual(ready["exe"], str(self.exe))
        self.assertEqual(ready["args"], cfg["args"])
        self.assertNotIn("arch", cfg)
        self.assertEqual(cfg["exe"], "component:strata-hy4")

    def test_server_preserves_family_on_restart_and_selector_precedes_serve(self):
        from serve import server
        args = ["--model", "pack.strata", "--ctx", "256"]
        for family in ("hy4", "ling32"):
            with patch.object(ec, "family_args", return_value=["--family", family]), \
                    patch.object(server, "end_leftover_engines"), patch.object(server, "engine_nice", return_value=0), \
                    patch.object(server, "popen", side_effect=OSError("mock start")) as launch:
                engine = server.StrataEngine(str(self.exe), args, env={}, lazy=True, native_family=family)
                self.assertTrue(getattr(engine, family + "_engine"))
                self.assertEqual(engine.spawn[1], args)
                with self.assertRaisesRegex(OSError, "mock start"):
                    engine.__init__(*engine.spawn)
                self.assertEqual(launch.call_args.args[1], [str(self.exe), "--family", family, "--serve", *args])
