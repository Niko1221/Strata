"""The Linux Monitor selects the engine's Intel reader on a mixed-GPU host."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import telemetry  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402


class SyclMonitor(unittest.TestCase):
    def test_linux_monitor_uses_only_the_vendor_running_the_engine(self):
        for backend, intel_ok, selected in (("sycl", True, "Intel Arc Pro B65"),
                                             ("cuda", True, "GeForce GTX 1080"),
                                             ("sycl", False, None)):
            with self.subTest(backend=backend, intel_ok=intel_ok):
                tok = ByteTokenizer()
                service = Service(MockEngine(tok, "x"), tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
                service.backend = backend
                service.gpu_index = 1
                with (mock.patch.object(telemetry.sys, "platform", "linux"),
                      mock.patch.object(telemetry, "_Intel") as intel,
                      mock.patch.object(telemetry, "_Nvml") as nvml):
                    intel.return_value.ok.return_value = intel_ok
                    intel.return_value.name.return_value = "Intel Arc Pro B65"
                    intel.return_value.read.return_value = {"mem_total": 32 << 30}
                    nvml.return_value.ok.return_value = True
                    nvml.return_value.name.return_value = "GeForce GTX 1080"
                    nvml.return_value.read.return_value = {"mem_total": 8 << 30}
                    service.start_telemetry()
                    try:
                        self.assertEqual(service.telemetry.static["gpu_name"], selected)
                        actual_vram = service.telemetry.sample().get("gpu_mem_total")
                        if backend == "sycl":
                            intel.assert_called_once_with(1)
                            nvml.assert_not_called()
                            self.assertEqual(actual_vram, (32 << 30) if intel_ok else None)
                            if not intel_ok:
                                self.assertEqual(service.telemetry.static["gpu_note"], "Intel GPU telemetry is unavailable")
                        else:
                            nvml.assert_called_once_with(1)
                            intel.assert_not_called()
                            self.assertEqual(actual_vram, 8 << 30)
                    finally:
                        service.telemetry.close()
