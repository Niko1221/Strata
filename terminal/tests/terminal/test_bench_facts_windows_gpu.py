"""Windows benchmark facts using the names and capacities reported by Intel's DXGI adapters."""
from types import SimpleNamespace
from unittest import TestCase, mock

from serve import telemetry
from strata_cli import bench_facts


DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def display_registry(rows):
    """The Windows display-class keys, in registry order."""
    def open_key(key, name):
        if key == "HKLM" and name == DISPLAY_CLASS:
            return DISPLAY_CLASS
        if key == DISPLAY_CLASS and name.isdecimal() and int(name) < len(rows):
            return rows[int(name)]
        raise OSError(name)

    def enum_key(key, index):
        if key != DISPLAY_CLASS or index >= len(rows):
            raise OSError(index)
        return f"{index:04d}"

    def query_value(key, name):
        if name not in key:
            raise OSError(name)
        return key[name], 0

    return SimpleNamespace(HKEY_LOCAL_MACHINE="HKLM", OpenKey=open_key, EnumKey=enum_key, QueryValueEx=query_value)


class WindowsBenchmarkGpu(TestCase):
    def facts(self, dxgi_cards, registry, *, served_gpu=None, selected=()):
        win_os = SimpleNamespace(name="nt")
        win_sys = SimpleNamespace(platform="win32", path=bench_facts.sys.path)
        with (
            mock.patch.object(bench_facts, "os", win_os),
            mock.patch.object(bench_facts, "sys", win_sys),
            mock.patch.object(bench_facts, "run_cmd", return_value=""),
            mock.patch.object(bench_facts, "ram_bytes", return_value=64 << 30),
            mock.patch.object(bench_facts, "cpu_name", return_value="CPU"),
            mock.patch.object(bench_facts, "os_info", return_value={"name": "Windows", "version": "10.0.26300"}),
            mock.patch.object(telemetry, "os", win_os),
            mock.patch.object(telemetry, "sys", win_sys),
            mock.patch.dict("sys.modules", {"winreg": display_registry(registry)}),
            mock.patch.object(telemetry._IntelWin, "_query_cards", return_value=dxgi_cards) as probe,
        ):
            why = bench_facts.Why()
            hardware, machine = bench_facts.hardware(why, selected=list(selected), served_gpu=served_gpu, model_dir=None,
                                                     declared_background=[])
            software = bench_facts.software(why, machine, engine_version="0.1.81", build_options=None)
        return hardware, software, why, probe.call_count

    def test_intel_only_b70_keeps_64_bit_capacity_and_its_driver(self):
        # Public standard run #9926 had no GPU or driver fields on its Windows Arc Pro B70.
        dxgi = [("Intel(R) Arc(TM) Pro B70", 32 << 30, (101, 0), None, False)]
        driver = "32.0.101.9175"
        registry = [{"DriverDesc": "Intel Arc Pro B70", "ProviderName": "Intel Corporation", "DriverVersion": driver}]
        hw, sw, why, calls = self.facts(dxgi, registry, served_gpu="Intel Arc Pro B70")
        self.assertEqual(hw["gpus"], [{"device_index": 0, "name": "Intel(R) Arc(TM) Pro B70", "memory_bytes": 32 << 30,
                                      "memory_kind": "dedicated", "power_limit_w": None}])
        self.assertEqual(sw["drivers"], [{"name": "gpu-driver", "version": driver}])
        self.assertNotIn("/software/drivers", why)
        self.assertIsNone(sw["runtime"])
        self.assertEqual(calls, 1)

    def test_unified_arc_keeps_shared_bytes_with_unknown_driver(self):
        dxgi = [("Intel(R) Arc(TM) B390 GPU", 28 << 30, (101, 0), None, True)]
        registry = [{"DriverDesc": "Intel Arc Pro B70", "ProviderName": "Intel Corporation", "DriverVersion": "different"}]
        hw, sw, why, calls = self.facts(dxgi, registry)
        self.assertEqual(hw["gpus"], [{"device_index": 0, "name": "Intel(R) Arc(TM) B390 GPU", "memory_bytes": 28 << 30,
                                      "memory_kind": "shared", "power_limit_w": None}])
        self.assertIsNone(sw["drivers"])
        self.assertIn("/software/drivers", why)
        self.assertEqual(calls, 1)

    def test_driver_belongs_to_the_arc_selected_by_the_server(self):
        dxgi = [("Intel(R) Arc(TM) Pro B65", 24 << 30, (100, 0), None, False),
                ("Intel(R) Arc(TM) Pro B70", 32 << 30, (101, 0), None, False)]
        registry = [{"DriverDesc": f"Intel Arc Pro B{model}", "ProviderName": "Intel Corporation",
                     "DriverVersion": version} for model, version in ((65, "1.2.3.4"), (70, "32.0.101.9175"))]
        hw, sw, _, _ = self.facts(dxgi, registry, served_gpu="Intel Arc Pro B70")
        self.assertEqual(hw["gpus"][0]["device_index"], 1)
        self.assertEqual(sw["drivers"], [{"name": "gpu-driver", "version": "32.0.101.9175"}])

    def test_amd_probe_keeps_precedence(self):
        registry = [{"DriverDesc": "AMD Radeon RX 9070 XT", "ProviderName": "Advanced Micro Devices",
                     "HardwareInformation.qwMemorySize": 16 << 30, "DriverVersion": "amd-driver"}]
        hw, sw, _, calls = self.facts([], registry)
        self.assertEqual(hw["gpus"][0]["name"], "AMD Radeon RX 9070 XT")
        self.assertEqual(sw["drivers"], [{"name": "gpu-driver", "version": "amd-driver"}])
        self.assertEqual(calls, 0)

    def test_served_arc_when_amd_is_also_present(self):
        dxgi = [("Intel(R) Arc(TM) Pro B65 Graphics", 24 << 30, (100, 0), None, False),
                ("Intel(R) Arc(TM) Pro B70 Graphics", 32 << 30, (101, 0), None, False)]
        registry = [
            {"DriverDesc": "AMD Radeon RX 7900 XTX", "ProviderName": "Advanced Micro Devices",
             "HardwareInformation.qwMemorySize": 24 << 30, "DriverVersion": "amd-driver"},
            {"DriverDesc": "Intel Arc Pro B70 Graphics", "ProviderName": "Intel Corporation",
             "DriverVersion": "intel-driver"},
        ]
        for name in (dxgi[1][0], registry[1]["DriverDesc"]):
            with self.subTest(name=name):
                hw, sw, _, calls = self.facts(dxgi, registry, served_gpu=name)
                self.assertEqual(hw["gpus"][0]["name"], dxgi[1][0])
                self.assertEqual(hw["gpus"][0]["device_index"], 1)
                self.assertEqual(hw["gpus"][0]["memory_bytes"], 32 << 30)
                self.assertEqual(sw["drivers"], [{"name": "gpu-driver", "version": "intel-driver"}])
                self.assertEqual(calls, 1)
        # Keep the existing probe order for explicit indices, multiple cards, and unnamed runs.
        for name, selected in ((dxgi[1][0], [0]), ("AMD Radeon RX 7900 XTX + Intel Arc Pro B70 Graphics", []),
                               (None, []), ("AMD Radeon RX 7900 XTX", [])):
            with self.subTest(name=name, selected=selected):
                _, _, _, calls = self.facts(dxgi, registry, served_gpu=name, selected=selected)
                self.assertEqual(calls, 0)

    def test_mixed_cards_do_not_guess_between_identical_arcs(self):
        name = "Intel Arc Pro B70"
        dxgi = [(name, 32 << 30, (i, 0), None, False) for i in (100, 101)]
        registry = [{"DriverDesc": "AMD Radeon RX 7900 XTX", "ProviderName": "Advanced Micro Devices",
                     "HardwareInformation.qwMemorySize": 24 << 30, "DriverVersion": "amd-driver"}]
        hw, sw, _, _ = self.facts(dxgi, registry, served_gpu=name)
        self.assertEqual(hw["gpus"][0]["name"], name)
        self.assertIsNone(hw["gpus"][0]["memory_bytes"])
        self.assertIsNone(sw["drivers"])
