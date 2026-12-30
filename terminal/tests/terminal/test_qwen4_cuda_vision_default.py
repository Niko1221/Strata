"""Standing invariant (v0.2.47): Universal ALL-GPU Dynamic Elastic Vision defaults Qwen4 Vision to GPU
across ALL GPUs (6-96 GB discrete + UMA, with 0 MiB idle VRAM via elastic swap), while always honoring
explicit `--vision-mode cpu|gpu` / `--vision cpu|gpu` overrides."""
from __future__ import annotations

import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import setup
from serve import server as S
from strata_control import qwen4_family as F


class TestQwen4CudaVisionDefault(unittest.TestCase):
    def test_main_reader_kind_respects_vram_and_uma(self):
        # Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): ALL GPUs default to GPU Vision (0 MiB idle VRAM)
        for vram in (6.0, 8.0, 12.0, 16.0, 20.0, 22.9, 23.0, 23.99, 24.0, 32.0, 48.0, 96.0):
            self.assertEqual(F.main_reader_kind("cuda", vram_gb=vram), "gpu", vram)
        # Unknown VRAM (legacy callers passing no vram_gb) -> GPU default
        self.assertEqual(F.main_reader_kind("cuda"), "gpu")
        self.assertEqual(F.main_reader_kind(None), "gpu")
        # Unified memory (Mac UMA, Strix Halo UMA, GB10 UMA) -> GPU Vision
        self.assertEqual(F.main_reader_kind("metal"), "gpu")
        self.assertEqual(F.main_reader_kind("metal", vram_gb=16.0, unified=True), "gpu")
        self.assertEqual(F.main_reader_kind("cuda", vram_gb=16.0, unified=True), "gpu")
        self.assertEqual(F.main_reader_kind("hip", vram_gb=16.0, unified=True), "gpu")
        # Intel Arc defaults to GPU Vision (setup falls back to CPU if package lacks strata-vision-sycl)
        self.assertEqual(F.main_reader_kind("sycl", vram_gb=32.0), "gpu")
        self.assertEqual(F.main_reader_kind("sycl", vram_gb=12.0), "gpu")

    def _run_main_install(self, *, vram_gib: float, unified: bool = False, backend: str = "cuda",
                          vision=None, vision_mode=None):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / "models" / F.FAMILY
            folder.mkdir(parents=True)
            eng = root / "engine"
            eng.mkdir()
            (eng / setup.VEXE).write_bytes(b"vision")
            written = {}

            def fake_write(a, tag, cfg, adopted, loop_on, sidecar_used=False):
                written["cfg"] = cfg
                return root / f"strata-{tag.lower()}.json"

            args = types.SimpleNamespace(
                gguf_dir=None, kv="int8", vision=vision, vision_mode=vision_mode,
                vision_tokens=None, host=None, api_key=None, browser=None, no_start=True,
                gpu=None, gpus=None, data_dir=str(root / "data"), models_dir=str(root / "models"),
            )
            gpu = {"index": 0, "name": "Test GPU", "vram_gb": vram_gib, "count": 1, "arch": "120"}
            with contextlib.ExitStack() as stack:
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                stack.enter_context(mock.patch.object(setup, "home", return_value=root))
                stack.enter_context(mock.patch.object(setup, "data_folder_for", return_value=(root / "data", False)))
                stack.enter_context(mock.patch.object(setup, "free_gb", return_value=500.0))
                stack.enter_context(mock.patch.object(setup, "pip_install"))
                stack.enter_context(mock.patch.object(setup, "qwen4_ensure_zstd"))
                stack.enter_context(mock.patch.object(setup, "qwen4_engine_result", return_value=(None, str(eng), {}, [], gpu, None)))
                stack.enter_context(mock.patch.object(setup, "qwen4_gguf_engine_gate"))
                stack.enter_context(mock.patch.object(setup, "qwen4_have", return_value=True))
                stack.enter_context(mock.patch.object(setup, "qwen4_fetch", side_effect=lambda a, n, d, o: d / n))
                stack.enter_context(mock.patch.object(setup, "qwen4_optional", return_value=folder / F.VISION_FILE))
                stack.enter_context(mock.patch.object(setup, "qwen4_tokenizer_raw", return_value={"tokenizer.json": folder / "tokenizer.json"}))
                stack.enter_context(mock.patch.object(setup, "qwen4_main_prepare", return_value={"ok": True, "reason": None, "message": None, "mtp_ok": False, "vision_ok": True}))
                stack.enter_context(mock.patch.object(setup, "qwen4_saved_vision", return_value=None))
                stack.enter_context(mock.patch.object(setup, "write_qwen4_setup_config", side_effect=fake_write))
                stack.enter_context(mock.patch.object(setup, "write_run_script", return_value=root / "run.bat"))
                stack.enter_context(mock.patch.object(F, "ple_on_disk", return_value=("Q4", None)))
                stack.enter_context(mock.patch.object(F, "main_disk_check", return_value=(True, None)))
                stack.enter_context(mock.patch.object(setup.qwen4_fit, "advise", return_value={"kv_stepped": False, "kv": "int8", "ple": "Q4", "warnings": []}))
                rc = setup.install_qwen4_main(
                    args, F.FAMILY, {"title": "Qwen4", "arch": F.ARCH}, gpu, False, False, None, 8080, None,
                    model="Compact", ctx=65536, tag="qwen4-compact", folder=folder, own=False,
                    backend=backend, vram_gib=vram_gib, ram_gib=64.0, unified=unified,
                    mtp_mode="off", effort="off", ple_asked="Q4", kv="int8", vision=True, loop_on=False,
                )
            self.assertEqual(rc, 0)
            return written["cfg"]

    def test_12gb_nvidia_cuda_defaults_to_elastic_gpu_vision_zero_idle_vram(self):
        cfg = self._run_main_install(vram_gib=12.0, unified=False, backend="cuda")
        self.assertIs(cfg["vision"]["gpu"], True)
        self.assertIn("--gpu", S.Vision.reader_args(cfg["vision"]))
        self.assertTrue(S.vision_on_demand_by_default(cfg))
        applied = S.apply_vision_defaults(dict(cfg))
        self.assertIs(applied["vision"]["elastic"], True)
        self.assertIs(applied["vram_elastic"], True)
        self.assertNotIn("--vram-reserve-mib", applied["args"])

    def test_24gb_nvidia_cuda_defaults_to_gpu_vision(self):
        cfg = self._run_main_install(vram_gib=24.0, unified=False, backend="cuda")
        self.assertIs(cfg["vision"]["gpu"], True)
        self.assertIn("--gpu", S.Vision.reader_args(cfg["vision"]))

    def test_12gb_nvidia_cuda_explicit_vision_mode_gpu_override(self):
        cfg_mode = self._run_main_install(vram_gib=12.0, unified=False, backend="cuda", vision_mode="gpu")
        self.assertIs(cfg_mode["vision"]["gpu"], True)
        cfg_flag = self._run_main_install(vram_gib=12.0, unified=False, backend="cuda", vision="gpu")
        self.assertIs(cfg_flag["vision"]["gpu"], True)

    def test_24gb_nvidia_cuda_explicit_vision_mode_cpu_override(self):
        cfg_mode = self._run_main_install(vram_gib=24.0, unified=False, backend="cuda", vision_mode="cpu")
        self.assertIs(cfg_mode["vision"]["gpu"], False)
        cfg_flag = self._run_main_install(vram_gib=24.0, unified=False, backend="cuda", vision="cpu")
        self.assertIs(cfg_flag["vision"]["gpu"], False)

    def test_uma_nvidia_and_mac_default_to_gpu_vision(self):
        cfg_uma = self._run_main_install(vram_gib=16.0, unified=True, backend="cuda")
        self.assertIs(cfg_uma["vision"]["gpu"], True)
        self.assertEqual(F.main_reader_kind("metal", vram_gb=16.0, unified=True), "gpu")


if __name__ == "__main__":
    unittest.main()
