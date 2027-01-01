"""#4640: on a PC with two AMD cards, an "Automatic" start (or the person's own HIP_VISIBLE_DEVICES) ran the engine on card 1 while the
Monitor and the benchmark export read card 0, an idle card beside it. The Monitor's card now follows the engine's visible devices when the
config names no card; a config that names cards keeps them; an environment that does not say clearly leaves card 0.

    python -m pytest serve/test_monitored_gpu.py
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server, telemetry


def amd_tree(d):
    """Two AMD cards as KFD numbers them (the CPU node skipped): HIP 0 is idle (renderD129), HIP 1 runs the engine (renderD128)."""
    nodes = Path(d) / "class/kfd/kfd/topology/nodes"
    for n, props in ((0, "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\ndrm_render_minor 0\n"),
                     (1, "simd_count 60\ngfx_target_version 90006\ndrm_render_minor 129\n"),
                     (2, "simd_count 128\ngfx_target_version 120001\ndrm_render_minor 128\n")):
        (nodes / str(n)).mkdir(parents=True)
        (nodes / str(n) / "properties").write_text(props)
    for minor, name, busy, used in ((129, "AMD Radeon Instinct MI50", 0, 1 << 30), (128, "AMD Radeon AI PRO R9700", 97, 20 << 30)):
        dev = Path(d) / f"class/drm/renderD{minor}/device"
        (dev / "hwmon" / "hwmon1").mkdir(parents=True)
        (dev / "gpu_busy_percent").write_text(f"{busy}\n")
        (dev / "mem_info_vram_used").write_text(f"{used}\n")
        (dev / "mem_info_vram_total").write_text(f"{32 << 30}\n")
        (dev / "product_name").write_text(name + "\n")


class MonitoredGpu(unittest.TestCase):
    def test_the_engine_s_visible_card_when_the_config_names_none(self):
        self.assertEqual(server.monitored_gpu([], {"HIP_VISIBLE_DEVICES": "1"}, "hip"), 1)
        self.assertEqual(server.monitored_gpu([], {"HIP_VISIBLE_DEVICES": "2,0"}, "hip"), 2)

    def test_the_config_s_cards_win(self):
        self.assertEqual(server.monitored_gpu([3, 1], {"HIP_VISIBLE_DEVICES": "1"}, "hip"), 3)

    def test_an_unclear_environment_leaves_card_0(self):
        for env, backend in (({}, "hip"), (None, "hip"), ({"HIP_VISIBLE_DEVICES": "GPU-abc"}, "hip"), ({"HIP_VISIBLE_DEVICES": "1,1"}, "hip"),
                             ({"CUDA_VISIBLE_DEVICES": "1"}, "cuda"),          # CUDA's own order is not the bus order the readers use
                             ({"HIP_VISIBLE_DEVICES": "1"}, "vulkan")):
            self.assertEqual(server.monitored_gpu([], env, backend), 0, (env, backend))
        self.assertEqual(server.monitored_gpu([], {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, "cuda"), 1)

    def test_the_monitor_reads_the_card_the_engine_runs_on(self):
        with tempfile.TemporaryDirectory() as d:
            amd_tree(d)
            with mock.patch.object(telemetry, "SYSFS", d):
                cfg = {"env": {"STRATA_ENGINE_BACKEND": "hip-rdna2", "HIP_VISIBLE_DEVICES": "1"}}
                env = server.child_env(cfg)
                backend = server.monitor_backend(cfg, env)
                index = server.monitored_gpu([], env, backend)
                self.assertEqual(server.visible_device_order(env, backend), [1])
                reader = telemetry.gpu_reader(index, amd=backend == "hip")
                self.assertIn("R9700", reader.name())
                self.assertEqual(reader.read()["util"], 97)
                self.assertIn("MI50", telemetry.gpu_reader(0, amd=True).name(), "card 0 is the idle one the Monitor used to read")

    def test_monitor_backend_keeps_explicit_config_and_ignores_unknown_hints(self):
        for hint in ("hip", "amd", "hip-rdna2"):
            with self.subTest(hint=hint):
                self.assertEqual(server.monitor_backend({}, {"STRATA_ENGINE_BACKEND": hint}), "hip")
                self.assertEqual(server.monitor_backend({"backend": "cuda"}, {"STRATA_ENGINE_BACKEND": hint}), "cuda")
        with mock.patch.object(server.engine_component, "saved_backend", return_value=None):
            self.assertIsNone(server.monitor_backend({}, {"STRATA_ENGINE_BACKEND": "unknown"}))
            self.assertIsNone(server.monitor_backend({}, {}))
        self.assertIsNone(server.monitor_backend({}, None))

    def test_the_saved_engine_family_names_the_card_when_the_config_does_not(self):
        """#9990: an RTX 5080 beside an RX 6900 XT, the engine started on the AMD card by the saved `--backend` choice: the Monitor,
        /v1/status and the bench report named the NVIDIA card."""
        with mock.patch.object(server.engine_component, "saved_backend", return_value="hip") as saved:
            self.assertEqual(server.monitor_backend({}, {"PATH": "/usr/bin"}), "hip")
            self.assertEqual(server.monitor_backend({"backend": "cuda"}, {"PATH": "/usr/bin"}), "cuda")                        # the config's own word wins
            self.assertEqual(server.monitor_backend({}, {"STRATA_ENGINE_BACKEND": "cuda"}), "cuda")            # then the engine's env hint
            self.assertIsNone(server.monitor_backend({}, None))                                                 # no engine of ours: nothing is guessed
        self.assertEqual(saved.call_count, 1)
        with mock.patch.object(server.engine_component, "saved_backend", return_value="martian"):
            self.assertIsNone(server.monitor_backend({}, {"PATH": "/usr/bin"}))


class TelemetryFollowsTheBackend(unittest.TestCase):
    """#9823, the server's own wiring: which reader the Monitor's sampler is told to use.

        An RTX 5060 Ti beside two Arc Pro B60, `strata launch --backend sycl --gpu 0,1`: the sampler was asked with
        amd=False only, so gpu_reader went to NVML first and the tiles read the GeForce as GPU 0 and the SECOND Arc as
        GPU 1. start_telemetry now passes the engine's backend, so the Arcs' own sysfs and Level Zero readings answer."""

    def service(self, backend):
        import types
        svc = types.SimpleNamespace(telemetry=None, backend=backend, engine=None, gpu_index=0, gpu_indices=[0, 1])
        svc._tok_s = svc._tok_s_mean = svc._prefill_tok_s_mean = lambda: 0.0
        return svc

    def sampled_cards(self, backend):
        import serve.telemetry as tm
        with mock.patch.object(tm, "Telemetry") as tel:
            server.Service.start_telemetry(self.service(backend))
            return tel.call_args.kwargs

    def test_the_sycl_start_reads_the_intel_cards(self):
        kw = self.sampled_cards("sycl")
        self.assertEqual((kw["amd"], kw["intel"], kw["gpu_indices"]), (False, True, [0, 1]))

    def test_the_other_backends_are_unchanged(self):
        for backend, amd, intel in (("hip", True, False), ("cuda", False, False), (None, False, False), ("metal", False, False)):
            self.assertEqual(self.sampled_cards(backend)["amd"], amd, backend)
            self.assertEqual(self.sampled_cards(backend)["intel"], intel, backend)

    def test_the_sycl_servers_own_reader_shim_takes_the_same_call(self):
        """The SYCL port (engine/sycl/serve/server_intel.py) replaces telemetry.gpu_reader with its xe reader. It must answer to
        the arguments the shared path calls with now, or the SYCL server's Monitor dies with a TypeError when Telemetry()
        builds its readers - the same #9823 crash, this time inside the SYCL port that fixed it there (#2001)."""
        import importlib.util
        import inspect
        path = Path(__file__).resolve().parents[2] / "engine" / "sycl" / "serve" / "server_intel.py"
        spec = importlib.util.spec_from_file_location("strata_test_server_intel_reader", path)
        self.assertIsNotNone(spec)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        orig, installed = telemetry.gpu_reader, None
        try:
            mod.install_xe_reader()
            installed = telemetry.gpu_reader
            self.assertEqual(set(inspect.signature(installed).parameters), {"index", "amd", "intel"},
                             "the shim must take what serve/telemetry.py passes it")
            with mock.patch.object(mod._XeGpu, "ok", return_value=True):      # no real driver needed
                self.assertIsInstance(installed(0, False, True), telemetry._Intel, "the xe reader answers for the SYCL route")
                self.assertIsInstance(telemetry.monitor_reader(0, False, None, True), telemetry._Intel, "what Telemetry() asks with")
        finally:
            telemetry.gpu_reader = orig


class MonitorWithoutABackendName(unittest.TestCase):
    """#3157: a HIP run config that names no backend, on Linux: the Monitor's tiles were empty although the amdgpu files answer."""

    def pick(self, make, nvml=False, arc=False, platform="linux", **kw):
        with tempfile.TemporaryDirectory() as d:
            amd_tree(d)
            with mock.patch.object(telemetry, "SYSFS", d), mock.patch.object(telemetry.sys, "platform", platform), \
                    mock.patch.object(telemetry, "_Nvml", return_value=mock.Mock(ok=mock.Mock(return_value=nvml))) as nv, \
                    mock.patch.object(telemetry, "_Intel", return_value=mock.Mock(ok=mock.Mock(return_value=arc))) as intel:
                got = make(0, **kw)
                return "nvml" if got is nv.return_value else "intel" if got is intel.return_value else got.name()

    def test_the_monitor_reads_the_amd_card_when_no_other_answers(self):
        self.assertEqual(self.pick(telemetry.monitor_reader), "AMD Radeon Instinct MI50")
        self.assertEqual(self.pick(telemetry.monitor_reader, nvml=True), "nvml")
        self.assertEqual(self.pick(telemetry.monitor_reader, arc=True), "intel")
        self.assertEqual(self.pick(telemetry.monitor_reader, intel=True), "nvml", "the SYCL backend's card is never an AMD one")
        self.assertEqual(self.pick(telemetry.monitor_reader, platform="freebsd"), "nvml")

    def test_the_server_s_vram_checks_are_unchanged(self):
        self.assertEqual(self.pick(telemetry.gpu_reader), "nvml")


if __name__ == "__main__":
    unittest.main()
