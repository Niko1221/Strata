"""0.2.34 X3 (R9700-DEC): a Loop (2 steps) start on Windows AMD runs rocBLAS without hipBLASLt (ROCBLAS_USE_HIPBLASLT=0).  On an R9700 (Windows, 0.1.84 rx9070)
Compact + Loop stopped the engine at a 1,314-token prompt (hipblasSgemm -> rocBLAS -> hipBLASLt heuristic, access violation); with the switch, prompts of 1.3K-22.7K
answered.  Only Loop-on starts on Windows HIP get it; a value of the person's wins; Loop-off starts, Linux, NVIDIA and the rest are untouched."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from serve import qwen4_kind as K
from strata_control import qwen4_family as F

ARGS = ["--pack", "/m/main/compact/pack", "--native", "/m/main/compact/Compact.gguf", "--native-dense-gguf", "/m/main/compact/Compact.gguf",
        "--ple-gguf", "/m/PLE.gguf", "--expert-profile", "/m/main/compact/profile.bin", "--expert-cache", "auto", "--kv-grow", "--prefill", "4096", "--kv", "int8",
        "--max-context", "131072", "--spec", "2"]
LOOP_ARGS = ["--loop-adapter", "/m/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "compact"]


def cfg(loop=True, backend="hip", flags=True, build="compact"):
    c = {"exe": "component:strata-q4-lite", "arch": K.ARCH, "model_name": f"qwen4-35b-a3b-{build}", "backend": backend,
         "args": list(ARGS) + (list(LOOP_ARGS) if flags else [])}
    if loop:
        c[F.LOOP_CONFIG_KEY] = "/m/Qwen4-35B-A3B-Loop.safetensors"
    if backend == "cuda":
        c.pop("backend")
    return c


def env_of(c, env=None, windows=True):
    out = io.StringIO()
    e = dict(env or {})
    with redirect_stdout(out):
        K.with_loop_hipblaslt_env(c, list(c["args"]), e, windows=windows)
    return e, out.getvalue()


class LoopHipblasltEnv(unittest.TestCase):
    def test_a_windows_amd_loop_start_gets_the_switch_and_one_line(self):
        for build in ("compact", "balanced", "ultra"):
            e, said = env_of(cfg(build=build))
            self.assertEqual(e.get("ROCBLAS_USE_HIPBLASLT"), "0", build)
            self.assertEqual(said.count(K.LOOP_HIPBLASLT_NOTE), 1)

    def test_a_saved_config_without_flags_in_its_args_still_counts_by_its_key(self):
        e, _ = env_of(cfg(flags=False))
        self.assertEqual(e.get("ROCBLAS_USE_HIPBLASLT"), "0")

    def test_loop_off_starts_are_untouched(self):
        for c in (cfg(loop=False, flags=False), cfg(loop=False, flags=True)):            # flags without the key: Loop is off (extra_args strips them), so no switch
            e, said = env_of(c)
            self.assertNotIn("ROCBLAS_USE_HIPBLASLT", e)
            self.assertEqual(said, "")

    def test_a_value_of_the_persons_wins(self):
        for v in ("1", "0", ""):
            e, said = env_of(cfg(), {"ROCBLAS_USE_HIPBLASLT": v})
            self.assertEqual(e["ROCBLAS_USE_HIPBLASLT"], v)
            self.assertEqual(said, "")

    def test_linux_nvidia_and_other_backends_are_untouched(self):
        e, _ = env_of(cfg(), windows=False)                                                  # Linux AMD: its own rocBLAS / hipBLASLt (the boxia repro decides later)
        self.assertNotIn("ROCBLAS_USE_HIPBLASLT", e)
        for be in ("cuda", "sycl", "metal"):
            e, _ = env_of(cfg(backend=be))
            self.assertNotIn("ROCBLAS_USE_HIPBLASLT", e, be)
        e = {}
        K.with_loop_hipblaslt_env({"exe": "/x/llama-server", "backend": "hip"}, [], e, windows=True)
        self.assertEqual(e, {})
        K.with_loop_hipblaslt_env(None, [], e, windows=True)
        self.assertEqual(e, {})

    def test_loop_not_ready_means_no_switch(self):
        with mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):
            e, _ = env_of(cfg())
        self.assertNotIn("ROCBLAS_USE_HIPBLASLT", e)

    def test_the_server_sets_it_in_the_engine_env(self):
        src = (Path(K.__file__).parent / "server.py").read_text(encoding="utf-8")
        self.assertIn('qwen4_kind.with_loop_hipblaslt_env(cfg, list(cfg.get("args") or []), env)', src)

    def test_windows_is_the_pcs_own_by_default(self):
        with mock.patch.object(K, "_is_windows", return_value=True):
            e = {}
            with redirect_stdout(io.StringIO()):
                K.with_loop_hipblaslt_env(cfg(), list(cfg()["args"]), e)
            self.assertEqual(e.get("ROCBLAS_USE_HIPBLASLT"), "0")
        with mock.patch.object(K, "_is_windows", return_value=False):
            e = {}
            K.with_loop_hipblaslt_env(cfg(), list(cfg()["args"]), e)
            self.assertNotIn("ROCBLAS_USE_HIPBLASLT", e)


if __name__ == "__main__":
    unittest.main()
