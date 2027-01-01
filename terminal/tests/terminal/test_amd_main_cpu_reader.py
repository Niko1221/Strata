"""0.2.34 X3 (R9700-DEC): on AMD (hip) the main route's picture reader is the CPU `strata-vision` ("gpu": false) for every card, in a new config and in a saved
one.  Before, the main route wrote the plain `strata-vision` with "gpu": true; on AMD that program has no GPU tower, so every start tried `strata-vision --gpu`,
failed ("no GPU backend for the own tower") and fell back to the CPU with a note that the reader could not start on graphics card 0."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4_kind as K
from strata_control import qwen4_family as F

MP = {"pack": Path("/m/main/compact/pack"), "gguf": Path("/m/main/compact/Compact.gguf"), "profile": Path("/m/main/compact/profile.bin"),
      "mmproj": Path("/m/main/compact/vision/mmproj-Qwen4-35B-A3B-Vision.gguf")}


def saved(backend="hip", exe="/c/engine/0.1.84-linux-x86_64-hip-rx7900/strata-vision", gpu=True, **more):
    """A saved main-route config as 0.2.33 / X2 setup wrote it (QA's linux-amd cand-gpu0-config.json, trimmed)."""
    cfg = {"exe": "component:strata-q4-lite", "arch": K.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": backend,
           "args": ["--pack", "/m/main/compact/pack", "--native", "/m/main/compact/Compact.gguf", "--native-dense-gguf", "/m/main/compact/Compact.gguf",
                    "--ple-gguf", "/m/PLE.gguf", "--expert-profile", "/m/main/compact/profile.bin", "--ple-io", "direct", "--expert-cache", "auto", "--prefill", "4096",
                    "--kv", "int8", "--vision", "--max-context", "131072"],
           "vision": {"exe": exe, "mmproj": str(MP["mmproj"]), "model": str(MP["gguf"]), "gpu": gpu, "max_tokens": 1024, **more}}
    if backend == "cuda":
        cfg.pop("backend")
    return cfg


class ReaderKind(unittest.TestCase):
    def test_amd_follows_all_gpu_elastic_rule_and_others_are_consistent(self):
        self.assertEqual(F.main_reader_kind("hip"), "gpu")
        self.assertEqual(F.main_reader_kind("HIP", vram_gb=32.0), "gpu")
        self.assertEqual(F.main_reader_kind("hip", unified=True), "gpu")
        self.assertEqual(F.main_reader_kind("hip", vram_gb=20.0), "gpu") # v0.2.47 ALL-GPU Elastic Vision
        self.assertEqual(F.main_reader_kind("hip", vram_gb=12.0), "gpu") # v0.2.47 ALL-GPU Elastic Vision
        self.assertEqual(F.main_reader_kind("sycl"), "gpu")              # v0.2.47 ALL-GPU Elastic Vision
        self.assertEqual(F.main_reader_kind("cuda"), "gpu")
        self.assertEqual(F.main_reader_kind(None), "gpu")

    def test_cpu_reader_of(self):
        self.assertEqual(F.cpu_reader_of("/e/strata-vision-hip"), "/e/strata-vision")
        self.assertEqual(F.cpu_reader_of(r"C:\e\strata-vision-hip.exe"), r"C:\e\strata-vision.exe")
        self.assertEqual(F.cpu_reader_of("component:strata-q4-lite/strata-vision-hip"), "component:strata-q4-lite/strata-vision")
        self.assertEqual(F.cpu_reader_of(Path("/e/strata-vision-hip")), Path("/e/strata-vision"))
        self.assertEqual(F.cpu_reader_of("/e/strata-vision"), "/e/strata-vision")
        self.assertEqual(F.cpu_reader_of("/e/strata-vision-sycl"), "/e/strata-vision")
        self.assertIsNone(F.cpu_reader_of(None))


class NewConfig(unittest.TestCase):
    """setup writes main_vision_section(reader, ..., gpu=main_reader_kind(be, ...) == "gpu"): the section of each backend."""

    def section(self, backend, reader, tokens=1024, *, vram_gb=None, unified=False, cpu_exe=None):
        kind = F.main_reader_kind(backend, vram_gb=vram_gb, unified=unified)
        return F.main_vision_section(reader, MP, tokens, gpu=kind == "gpu", cpu_exe=cpu_exe)

    def test_windows_and_linux_amd_all_vram_get_elastic_gpu_reader(self):
        for reader, cpu in (
            (r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision-hip.exe", r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision.exe"),
            ("/c/engine/0.1.84-linux-x86_64-hip-rx6000/strata-vision-hip", "/c/engine/0.1.84-linux-x86_64-hip-rx6000/strata-vision"),
        ):
            v = self.section("hip", reader, vram_gb=16.0, cpu_exe=cpu)
            self.assertIs(v["gpu"], True)
            self.assertEqual(v["exe"], reader)
            self.assertEqual(v["cpu_exe"], cpu)
            self.assertEqual(v["max_tokens"], 1024)

    def test_amd_24gb_and_uma_get_gpu_hip_reader_with_cpu_fallback(self):
        v = self.section("hip", r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision-hip.exe", vram_gb=32.0,
                         cpu_exe=r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision.exe")
        self.assertEqual((v["exe"], v["gpu"]), (r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision-hip.exe", True))
        self.assertEqual(v["cpu_exe"], r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision.exe")

    def test_explicit_cpu_section_downgrades_hip_reader_to_cpu_reader(self):
        v = F.main_vision_section(r"C:\c\engine\0.1.83-windows-x86_64-hip-rx9070\strata-vision-hip.exe", MP, 1024, gpu=False)
        self.assertEqual((v["exe"], v["gpu"]), (r"C:\c\engine\0.1.83-windows-x86_64-hip-rx9070\strata-vision.exe", False))

    def test_cuda_and_sycl_sections_use_gpu_reader(self):
        cuda = self.section("cuda", "/c/engine/strata-vision")
        self.assertEqual((cuda["exe"], cuda["gpu"]), ("/c/engine/strata-vision", True))
        sycl = self.section("sycl", "/c/engine-sycl/strata-vision-sycl", cpu_exe="/c/engine-sycl/strata-vision")
        self.assertEqual((sycl["exe"], sycl["gpu"], sycl["cpu_exe"]), ("/c/engine-sycl/strata-vision-sycl", True, "/c/engine-sycl/strata-vision"))

    def test_the_budget_of_the_amd_cpu_reader_is_the_qwen4_default(self):
        import setup
        self.assertEqual(setup.qwen4_main_vision_tokens(None, None, F.main_reader_kind("hip", vram_gb=12.0)), 1024)
        self.assertEqual(setup.qwen4_main_vision_tokens(None, {"gpu": True, "max_tokens": 2048}, F.main_reader_kind("hip", vram_gb=12.0)), 2048)


class SavedConfig(unittest.TestCase):
    def test_legacy_plain_strata_vision_with_gpu_true_is_downgraded_to_cpu(self):
        for exe in (r"C:\c\engine\0.1.84-windows-x86_64-hip-rx9070\strata-vision.exe", "/c/engine/0.1.84-linux-x86_64-hip-rx7900/strata-vision",
                    "/c/engine/0.1.84-linux-x86_64-hip-rx6000/strata-vision"):
            for vram in (12.0, 20.0, 24.0, 32.0):
                cfg = saved(exe=exe, vram_gib=vram)
                before = copy.deepcopy(cfg)
                out = K.amd_main_cpu_reader(cfg)
                self.assertIs(out["vision"]["gpu"], False, (exe, vram))
                self.assertEqual(out["vision"]["exe"], exe)
                self.assertEqual(out["vision"]["max_tokens"], 1024)
                self.assertEqual({k: v for k, v in out.items() if k != "vision"}, {k: v for k, v in before.items() if k != "vision"})
                self.assertEqual(cfg, before)

    def test_a_saved_hip_reader_keeps_gpu_mode(self):
        cfg = saved(exe="/c/engine/strata-vision-hip", cpu_exe="/c/engine/strata-vision", elastic=True)
        out = K.amd_main_cpu_reader(cfg)
        self.assertIs(out, cfg)
        self.assertEqual(out["vision"]["exe"], "/c/engine/strata-vision-hip")
        self.assertIs(out["vision"]["gpu"], True)

    def test_docker_missing_qwen4_mtp_key_recovers_sibling_rt(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "main" / "balanced"
            (root / "pack").mkdir(parents=True)
            rt = root / "mtp" / "rt"
            rt.mkdir(parents=True)
            (rt / "dense.bin").write_bytes(b"x")
            (rt / "dense.txt").write_text("x", encoding="utf-8")
            (rt / "experts.txt").write_text("x", encoding="utf-8")
            cfg = {"exe": "component:strata-q4-lite", "arch": K.ARCH, "model_name": "qwen4-35b-a3b-balanced", "backend": "hip", "drafting": "mtp",
                   "args": ["--pack", str(root / "pack"), "--native", str(root / "Balanced.gguf"), "--native-dense-gguf", str(root / "Balanced.gguf"), "--ple-gguf", str(root / "PLE.gguf")]}
            out_args = K.extra_args(cfg, cfg["args"], None, announce=False)
            self.assertIn("--mtp", out_args)
            self.assertEqual(out_args[out_args.index("--mtp") + 1], str(rt))
            off_args = K.extra_args({**cfg, "mtp": False}, cfg["args"], None, announce=False)
            self.assertNotIn("--mtp", off_args)

    def test_a_cpu_reader_already_is_left_alone(self):
        cfg = saved(gpu=False)
        self.assertIs(K.amd_main_cpu_reader(cfg), cfg)

    def test_other_backends_and_routes_are_untouched(self):
        cuda = saved(backend="cuda", exe="/c/engine/strata-vision")
        self.assertIs(K.amd_main_cpu_reader(cuda), cuda)
        sycl = saved(backend="sycl", exe="/c/engine-sycl/strata-vision")
        self.assertIs(K.amd_main_cpu_reader(sycl), sycl)
        metal = saved(backend="metal", exe="/c/engine/strata-vision")
        self.assertIs(K.amd_main_cpu_reader(metal), metal)
        gguf = saved(exe="/c/engine/strata-vision-hip", cpu_exe="/c/engine/strata-vision")      # a GGUF build on AMD (not the main route): its reader is as setup wrote it
        gguf["args"] = ["--pack", "/m/packs/gsq", "--native", "/m/trunk40-GSQ-RCO-Q4_K_S.gguf", "--native-dense-gguf", "/m/trunk40-GSQ-RCO-Q4_K_S.gguf", "--vision"]
        gguf["model_name"] = "qwen4-35b-a3b-gsq-rco-q4_k_s"
        self.assertIs(K.amd_main_cpu_reader(gguf), gguf)
        other = {"exe": "/x/llama-server", "backend": "hip", "vision": {"exe": "/x/strata-vision", "gpu": True}}
        self.assertIs(K.amd_main_cpu_reader(other), other)
        self.assertIsNone(K.amd_main_cpu_reader(None))

    def test_the_server_applies_it_before_the_reader_is_built(self):
        src = (Path(K.__file__).parent / "server.py").read_text(encoding="utf-8")
        self.assertIn("cfg = vision_policy(apply_vision_defaults(with_component_engine(qwen4_kind.amd_main_cpu_reader(cfg))))", src)

    def test_the_on_demand_rule_no_longer_applies(self):
        from serve import server as S
        out = K.amd_main_cpu_reader(saved())
        self.assertFalse(S.vision_on_demand_by_default(out))
        self.assertEqual(S.Vision.reader_args({**out["vision"]})[-2:], ["--max-tokens", "1024"])
        self.assertNotIn("--gpu", S.Vision.reader_args({**out["vision"]}))
        json.dumps(out)                                                   # still a plain config


if __name__ == "__main__":
    unittest.main()
