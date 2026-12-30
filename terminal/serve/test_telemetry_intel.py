"""#5353: the Monitor reads an Intel Arc card from sysfs on every serve/server.py route (no GPU, no root: a fake sysfs tree).

Before, serve/telemetry.py knew NVML, amdgpu and Metal only; the Intel reader lived in sycl/serve/xe_telemetry.py and only the source
route through sycl/serve/server_intel.py installed it, so the container, the packaged Terminal and the app showed no GPU readings on an
Arc. The fake trees: an xe Arc Pro B70 beside a UHD iGPU (card0, no hwmon), and an i915 Arc A750 (no tile0, hwmon "i915").
#5988 (from PR #5994): the engine's load from its DRM clients' fdinfo (xe cycles, i915 nanoseconds) and VRAM / PCIe traffic from Level
Zero sysman (a fake library object here), without root or the sampler.
#6448: an Arc Pro B390 built into the processor (xe, no hwmon) with a fake /proc/meminfo: its memory is the RAM."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import telemetry  # noqa: E402


class NoZes:
    """sysman with nothing to say (no Level Zero, or the card not found)."""
    def read(self):
        return None, None

    def integrated(self):
        return None

    def pci_stats(self):
        return None


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def pci(root, bus, vendor, device, width=16, speed="16.0 GT/s PCIe"):
    d = root / "devices" / "pci0000:00" / bus
    write(d / "vendor", vendor + "\n")
    write(d / "device", device + "\n")
    for k, v in (("current_link_speed", speed), ("max_link_speed", speed), ("current_link_width", str(width))):
        write(d / k, v + "\n")
    return d


def link_card(root, n, dev):
    c = root / "class" / "drm" / f"card{n}"
    c.mkdir(parents=True, exist_ok=True)
    os.symlink(dev, c / "device")


def b70_tree(root):
    igpu = pci(root, "0000:00:02.0", "0x8086", "0x3e92", width=0)              # UHD 630: no hwmon, no tile0
    link_card(root, 0, igpu)
    b70 = pci(root, "0000:03:00.0", "0x8086", "0xe223")
    (b70 / "tile0").mkdir()
    h = b70 / "hwmon" / "hwmon3"
    write(h / "name", "xe\n")
    write(h / "temp1_label", "vram\n"); write(h / "temp1_input", "60000\n")
    write(h / "temp2_label", "pkg\n"); write(h / "temp2_input", "52000\n")
    write(h / "energy1_input", "1000000\n")
    write(h / "power1_cap", "230000000\n")
    link_card(root, 1, b70)
    return h


def a750_tree(root):
    a750 = pci(root, "0000:2d:00.0", "0x8086", "0x56a1", speed="8.0 GT/s PCIe")
    h = a750 / "hwmon" / "hwmon2"
    write(h / "name", "i915\n")
    write(h / "temp1_input", "47000\n")
    write(h / "energy1_input", "5000000\n")
    write(h / "power1_max", "190000000\n")
    link_card(root, 0, a750)
    return h


@unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "symlink"), "sysfs trees with symlinks: Linux")
class IntelSysfsReader(unittest.TestCase):
    def test_b70_beside_an_igpu_is_found_and_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            h = b70_tree(root)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "no-gpustat.json"), proc=str(root / "proc"), zes=NoZes())
            self.assertTrue(r.ok(), "the B70 (xe, tile0), not the UHD iGPU at card0")
            self.assertEqual(r.name(), "Intel Arc Pro B70")
            first = r.read()
            self.assertEqual(first["temp"], 52.0, "xe's pkg sensor, not temp1 (vram)")
            self.assertEqual(first["power_limit"], 230.0)
            self.assertIsNone(first["power"], "power needs two energy readings")
            for k in ("util", "mem_used", "mem_total"):
                self.assertIsNone(first[k], f"{k}: needs the root sampler, absent without it")
            self.assertEqual((first["pcie_gen"], first["pcie_gen_max"], first["pcie_width"]), (4, 4, 16))
            r._e = (r._e[0] - 1.0, r._e[1])                          # one second earlier
            write(h / "energy1_input", "51000000\n")                  # +50 J
            second = r.read()
            self.assertAlmostEqual(second["power"], 50.0, delta=5.0)
            self.assertFalse(telemetry._Intel(1, sysfs=str(root), zes=NoZes()).ok(), "only one discrete Intel card here")

    def test_the_pkg_energy_label_is_not_the_temperature_sensor(self):
        # 0.2.17 (#6243): an xe card labels its energy counter "pkg" too (energy2_label), in microjoules; the scan for the "pkg" sensor
        # took any *_label, so with that file listed first the counter / 1000 showed as the temperature (hundreds of millions of degrees).
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            h = b70_tree(root)
            write(h / "energy1_label", "card\n")
            write(h / "energy2_label", "pkg\n"); write(h / "energy2_input", "190990789367\n")
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "no-gpustat.json"), proc=str(root / "proc"), zes=NoZes())
            real = os.listdir
            order = lambda p: sorted(real(p), key=lambda n: (not n.startswith("energy"), n)) if str(p) == str(h) else real(p)
            with mock.patch.object(telemetry.os, "listdir", side_effect=order):
                self.assertEqual(r.read()["temp"], 52.0)

    def test_a750_on_i915_is_found_and_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a750_tree(root)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "no-gpustat.json"), proc=str(root / "proc"), zes=NoZes())
            self.assertTrue(r.ok(), "an i915 Arc has no tile0; its hwmon marks it as a discrete card")
            self.assertEqual(r.name(), "Intel Arc A750")
            out = r.read()
            self.assertEqual(out["temp"], 47.0)
            self.assertEqual(out["power_limit"], 190.0)
            self.assertEqual(out["pcie_gen"], 3)

    def test_the_root_sampler_adds_load_and_vram(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            stat = root / "gpustat.json"
            stat.write_text(json.dumps({"ts": time.time(), "busy_pct": 37, "vram_used_mb": 1024, "vram_total_mb": 32768}))
            out = telemetry._Intel(0, sysfs=str(root), stat=str(stat), proc=str(root / "proc"), zes=NoZes()).read()
            self.assertEqual((out["util"], out["mem_used"], out["mem_total"]), (37, 1024 * 2**20, 32768 * 2**20))
            stat.write_text(json.dumps({"ts": time.time() - 60, "busy_pct": 99}))
            self.assertIsNone(telemetry._Intel(0, sysfs=str(root), stat=str(stat), proc=str(root / "proc"), zes=NoZes()).read()["util"],
                              "a stale sampler file is not read")


def fdinfo(root, pid, fd, text):
    write(root / "proc" / str(pid) / "fdinfo" / str(fd), text)


class FakeZes:
    """sysman with a card: 30 of 32 GiB free memory, PCIe counters that move 2 GiB in and 1 GiB out per second."""
    def __init__(self):
        self.t = 1_000_000

    def read(self):
        return 2 * 2**30, 32 * 2**30

    def integrated(self):
        return False

    def pci_stats(self):
        self.t += 1_000_000
        k = self.t // 1_000_000
        return k * 2 * 2**30, k * 2**30, self.t


@unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "symlink"), "sysfs trees with symlinks: Linux")
class RootlessLoadAndVram(unittest.TestCase):
    def test_xe_load_from_the_engines_fdinfo_cycles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            other = "drm-driver:\txe\ndrm-pdev:\t0000:09:00.0\ndrm-client-id:\t7\ndrm-cycles-ccs:\t999\ndrm-total-cycles-ccs:\t1000\n"
            fdinfo(root, 222, 4, other)                              # another card's client: not counted
            def mine(busy, total):
                fdinfo(root, 111, 5, f"drm-driver:\txe\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t42\n"
                                     f"drm-cycles-rcs:\t0\ndrm-cycles-ccs:\t{busy}\ndrm-total-cycles-ccs:\t{total}\n")
            mine(1000, 10000)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=NoZes())
            self.assertIsNone(r.read()["util"], "one read: nothing to compare yet")
            mine(1000 + 4000, 10000 + 10000)                         # 4000 busy of 10000 cycles
            self.assertAlmostEqual(r.read()["util"], 40.0, places=3)
            mine(5000, 30000)                                        # idle
            self.assertEqual(r.read()["util"], 0.0)

    def test_i915_load_from_busy_nanoseconds_over_wall_time(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a750_tree(root)
            def mine(ns):
                fdinfo(root, 333, 6, f"drm-driver:\ti915\ndrm-pdev:\t0000:2d:00.0\ndrm-client-id:\t9\n"
                                     f"drm-engine-render:\t0 ns\ndrm-engine-compute:\t{ns} ns\n")
            mine(0)
            clock = iter([10_000_000_000, 11_000_000_000])           # one second of wall time
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=NoZes())
            with mock.patch.object(telemetry.time, "monotonic_ns", side_effect=lambda: next(clock)):
                self.assertIsNone(r.read()["util"])
                mine(250_000_000)                                    # 0.25 s busy
                self.assertAlmostEqual(r.read()["util"], 25.0, places=3)

    def test_vram_and_pcie_traffic_from_sysman(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=FakeZes())
            first = r.read()
            self.assertEqual((first["mem_used"], first["mem_total"]), (2 * 2**30, 32 * 2**30))
            self.assertIsNone(first["pcie_rx_mb"], "traffic needs two counter readings")
            second = r.read()
            self.assertAlmostEqual(second["pcie_rx_mb"], 2048.0, places=3)
            self.assertAlmostEqual(second["pcie_tx_mb"], 1024.0, places=3)

    def test_i915_vram_is_the_engines_fdinfo_memory_not_sysmans_zero(self):
        """sysman on i915 reports the size but free == size (used 0 while an engine holds gigabytes: an A750, p1006 11-16)."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a750_tree(root)
            fdinfo(root, 444, 7, "drm-driver:\ti915\ndrm-pdev:\t0000:2d:00.0\ndrm-client-id:\t3\ndrm-engine-render:\t0 ns\n"
                                 "drm-engine-compute:\t0 ns\ndrm-total-local0:\t6291456 KiB\ndrm-resident-local0:\t6291456 KiB\n"
                                 "drm-resident-system0:\t1024 KiB\n")
            fdinfo(root, 444, 8, "drm-driver:\ti915\ndrm-pdev:\t0000:2d:00.0\ndrm-client-id:\t3\ndrm-resident-local0:\t6291456 KiB\n")
            out = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=FakeZes()).read()
            self.assertEqual(out["mem_used"], 6 * 2**30, "one client (two fds of it) holding 6 GiB of local memory; system memory not counted")
            self.assertEqual(out["mem_total"], 32 * 2**30, "the size still comes from sysman")
            empty = Path(d) / "empty"
            a750_tree(empty)
            out = telemetry._Intel(0, sysfs=str(empty), stat=str(empty / "none.json"), proc=str(empty / "proc"), zes=FakeZes()).read()
            self.assertIsNone(out["mem_used"], "no engine client: no reading, never sysman's 0")

    def test_the_sampler_still_wins_for_load_and_vram(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            stat = root / "gpustat.json"
            stat.write_text(json.dumps({"ts": time.time(), "busy_pct": 37, "vram_used_mb": 1024, "vram_total_mb": 32768}))
            out = telemetry._Intel(0, sysfs=str(root), stat=str(stat), proc=str(root / "proc"), zes=FakeZes()).read()
            self.assertEqual((out["util"], out["mem_used"]), (37, 1024 * 2**20))

    def test_a_load_that_cannot_be_measured_is_unknown_not_idle(self):
        """GUI-1116's rules for #5994 (0f6994f52): new clients only, or a counter that went back, say nothing; never 0 %."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            def client(pid, cid, busy, total, cap=""):
                fdinfo(root, pid, 5, f"drm-driver:\txe\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t{cid}\ndrm-cycles-rcs:\t0\n"
                                     f"drm-cycles-ccs:\t{busy}\ndrm-total-cycles-ccs:\t{total}\n{cap}")
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=NoZes())
            client(111, 1, 0, 1000)
            self.assertIsNone(r.read()["util"])
            (root / "proc" / "111" / "fdinfo" / "5").unlink()
            client(112, 2, 900, 1000)                                 # the first client ended, a new one began
            self.assertIsNone(r.read()["util"], "a client seen for the first time says nothing yet")
            client(112, 2, 10, 100)                                   # its counters went back (a reset)
            self.assertIsNone(r.read()["util"], "a reset is not a negative or zero load")
            client(112, 2, 60, 200)
            self.assertAlmostEqual(r.read()["util"], 50.0, places=3)

    def test_an_engine_class_with_capacity_0_adds_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            def client(rcs, ccs, total):
                fdinfo(root, 111, 5, f"drm-driver:\txe\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t1\ndrm-cycles-rcs:\t{rcs}\n"
                                     f"drm-cycles-ccs:\t{ccs}\ndrm-total-cycles-ccs:\t{total}\ndrm-engine-capacity-ccs:\t0\n")
            client(0, 0, 1000)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=NoZes())
            r.read()
            client(200, 900, 2000)
            self.assertAlmostEqual(r.read()["util"], 20.0, places=3)

    def test_only_the_cards_own_driver_counts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)                                            # an xe card
            def both(xe_busy, xe_total, i915_ns):
                fdinfo(root, 111, 5, f"drm-driver:\txe\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t1\n"
                                     f"drm-cycles-ccs:\t{xe_busy}\ndrm-total-cycles-ccs:\t{xe_total}\n")
                fdinfo(root, 113, 1, f"drm-driver:\ti915\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t8\n"
                                     f"drm-engine-compute:\t{i915_ns} ns\ndrm-resident-local0:\t1048576 KiB\n")
            both(0, 1000, 0)
            r = telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=NoZes())
            r.read()
            both(100, 2000, 10**12)
            self.assertAlmostEqual(r.read()["util"], 10.0, places=3, msg="nanoseconds of another driver never mix with xe's cycles")
            self.assertIsNone(r._fd_mem, "nor its memory")

    def test_the_sampler_file_can_be_pointed_elsewhere_on_the_instance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b70_tree(root)
            r = telemetry._Intel(0, sysfs=str(root), proc=str(root / "proc"), zes=NoZes())
            r.STAT = str(root / "gpustat.json")
            Path(r.STAT).write_text(json.dumps({"ts": time.time(), "busy_pct": 12, "vram_used_mb": 512, "vram_total_mb": 32768}))
            self.assertEqual(r.read()["util"], 12)

    def test_a_missing_level_zero_is_no_reading_not_an_error(self):
        z = telemetry._Zes("0000:03:00.0", lib=mock.Mock(zesInit=mock.Mock(return_value=0x78000001)))
        self.assertEqual(z.read(), (None, None))
        self.assertIsNone(z.pci_stats())


def b390_tree(root):
    """An Arc Pro B390 (Panther Lake), built into the processor: xe (tile0), no hwmon, no PCIe link of its own."""
    igpu = pci(root, "0000:00:02.0", "0x8086", "0xb086", width=0)
    (igpu / "tile0").mkdir()
    link_card(root, 0, igpu)


def meminfo(root, total_gib, available_gib, reclaim_gib=None):
    lines = [f"MemTotal:       {total_gib << 20} kB", f"MemFree:        {1 << 20} kB", f"MemAvailable:   {available_gib << 20} kB",
             f"Cached:         {12 << 20} kB"]
    if reclaim_gib is not None:
        lines.append(f"GPUReclaim:     {reclaim_gib << 20} kB")
    write(root / "proc" / "meminfo", "\n".join(lines) + "\n")


class IgpuZes(FakeZes):
    """sysman on an integrated GPU: the INTEGRATED flag, and MemAvailable as the size with MemFree as free (19 of 20 GiB "used"),
    both moving with every program on the computer."""
    def integrated(self):
        return True

    def read(self):
        return 19 * 2**30, 20 * 2**30


#: the engine's client on the fake B390 holds 30 GiB in gtt and 2 GiB in system (drm-total-* is not what it holds)
IGPU_CLIENT = ("drm-driver:\txe\ndrm-pdev:\t0000:00:02.0\ndrm-client-id:\t4\ndrm-cycles-ccs:\t0\ndrm-total-cycles-ccs:\t1000\n"
               "drm-total-gtt:\t31457280 KiB\ndrm-resident-gtt:\t31457280 KiB\ndrm-resident-system:\t2097152 KiB\n")


@unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "symlink"), "sysfs trees with symlinks: Linux")
class IntegratedIntelGpu(unittest.TestCase):
    """#6448: an Intel GPU built into the processor (Level Zero's INTEGRATED flag) has no memory of its own. Its size is the RAM
    (MemTotal), its use what the GPU clients hold of the RAM (xe's gtt and system regions), and its free memory what the system
    can still give it (MemAvailable + GPUReclaim), never sysman's figures. A card, and a GPU sysman cannot answer for, read as before."""

    def reader(self, root, zes):
        return telemetry._Intel(0, sysfs=str(root), stat=str(root / "none.json"), proc=str(root / "proc"), zes=zes)

    def free(self, reader):
        with mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False, intel=False: reader):
            return telemetry.free_vram_mib(0)

    def test_the_size_is_the_ram_and_the_use_the_clients_gtt_and_system_memory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b390_tree(root)
            meminfo(root, 62, 20, reclaim_gib=8)
            fdinfo(root, 111, 5, IGPU_CLIENT)
            r = self.reader(root, IgpuZes())
            self.assertTrue(r.ok(), "xe (tile0) without a hwmon")
            self.assertTrue(r.integrated)
            self.assertEqual(r.name(), "Intel Arc Pro B390")
            out = r.read()
            self.assertEqual(out["mem_total"], 62 * 2**30, "MemTotal, not sysman's size (MemAvailable)")
            self.assertEqual(out["mem_used"], 32 * 2**30, "gtt + system of the client, not sysman's size less MemFree")
            self.assertEqual(self.free(r), 28 << 10, "MemAvailable + GPUReclaim, not the size less the use")

    def test_no_gpureclaim_line_no_client_and_no_meminfo(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b390_tree(root)
            meminfo(root, 62, 20)                                     # a kernel that does not report GPUReclaim (#2412)
            r = self.reader(root, IgpuZes())
            out = r.read()
            self.assertEqual((out["mem_used"], out["mem_total"]), (None, 62 * 2**30), "no client: no use, never a 0")
            self.assertEqual(self.free(r), 20 << 10, "MemAvailable alone")
            (root / "proc" / "meminfo").unlink()
            self.assertIsNone(self.free(r), "unknown, so nothing is refused for it")

    def test_a_card_and_a_gpu_sysman_cannot_answer_for_read_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "card"
            b70_tree(root)
            meminfo(root, 62, 20, reclaim_gib=8)
            fdinfo(root, 111, 5, IGPU_CLIENT.replace("0000:00:02.0", "0000:03:00.0"))
            card = self.reader(root, FakeZes())
            self.assertFalse(card.integrated)
            out = card.read()
            self.assertEqual((out["mem_used"], out["mem_total"]), (2 * 2**30, 32 * 2**30), "sysman's, as before")
            self.assertIsNone(card._fd_mem, "a card's gtt and system memory is not its VRAM")
            self.assertEqual(self.free(card), 30 << 10, "the size less the use, as before")
            root = Path(d) / "igpu"
            b390_tree(root)
            meminfo(root, 62, 20, reclaim_gib=8)
            fdinfo(root, 111, 5, IGPU_CLIENT)
            unknown = self.reader(root, NoZes())
            self.assertFalse(unknown.integrated, "sysman cannot say: read as a card")
            self.assertIsNone(unknown.read()["mem_total"])
            self.assertIsNone(self.free(unknown))

    def test_the_servers_free_memory_checks_read_the_same(self):
        """min_free_vram_mib's load gate and the GPU picture reader's room (Service.free_vram_mib), and the note when the reader found no
        room (card_free_mib), read free_vram_mib: before, each took the size less the use, 62 - 32 = 30 GiB on this fake B390."""
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, card_free_mib
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "igpu"
            b390_tree(root)
            meminfo(root, 62, 20, reclaim_gib=8)
            fdinfo(root, 111, 5, IGPU_CLIENT)
            igpu = self.reader(root, IgpuZes())
            with mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False, intel=False: igpu):
                self.assertEqual((svc.free_vram_mib(), card_free_mib(0)), (28 << 10, 28 << 10), "MemAvailable + GPUReclaim")
            root = Path(d) / "card"
            b70_tree(root)
            card = self.reader(root, FakeZes())
            with mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False, intel=False: card):
                self.assertEqual((svc.free_vram_mib(), card_free_mib(0)), (30 << 10, 30 << 10), "a card: the size less the use, as before")


@unittest.skipUnless(sys.platform.startswith("linux"), "the Intel fallback is Linux only")
class GpuReaderFallback(unittest.TestCase):
    def test_no_nvml_and_an_arc_card_gives_the_intel_reader(self):
        fake = mock.Mock(ok=mock.Mock(return_value=True))
        with mock.patch.object(telemetry._Nvml, "ok", return_value=False), mock.patch.object(telemetry, "_Intel", return_value=fake):
            self.assertIs(telemetry.gpu_reader(0), fake)

    def test_nvml_wins_and_amd_is_unchanged(self):
        with mock.patch.object(telemetry._Nvml, "ok", return_value=True), mock.patch.object(telemetry, "_Intel") as intel:
            self.assertIsInstance(telemetry.gpu_reader(0), telemetry._Nvml)
            intel.assert_not_called()
        with mock.patch.object(telemetry, "_Intel") as intel:
            self.assertIsInstance(telemetry.gpu_reader(0, amd=True), telemetry._Amd)
            intel.assert_not_called()

    def test_no_nvml_and_no_arc_keeps_the_not_ok_nvml_reader(self):
        with mock.patch.object(telemetry._Nvml, "ok", return_value=False), \
                mock.patch.object(telemetry, "_Intel", return_value=mock.Mock(ok=mock.Mock(return_value=False))):
            self.assertIsInstance(telemetry.gpu_reader(0), telemetry._Nvml)

    def test_the_sycl_reader_takes_the_arc_beside_a_geforce(self):
        """#9823 on the Terminal's own route: an RTX 5060 Ti beside two Arc Pro B60, started with `--backend sycl`.
        gpu_reader asked NVML first (it loads as soon as the NVIDIA driver is there) so the Monitor read the GeForce as
        GPU 0, fell through to the SECOND Arc for GPU 1, showed one card the engine never uses, never sampled the other
        Arc, and summed those two into the VRAM, power and PCIe totals (measured on 2x Arc Pro B60 + RTX 5060 Ti: the
        tiles said "NVIDIA GeForce RTX 5060 Ti + Intel Arc Pro B60", 26.5 / 39.8 GiB and 48.8 W of a 400 W limit).
        With the SYCL backend the Intel list is the engine's list, in the order setup_intel.intel_devices numbers it."""
        arc = mock.Mock(ok=mock.Mock(return_value=True))
        with mock.patch.object(telemetry._Nvml, "ok", return_value=True), mock.patch.object(telemetry, "_Intel", return_value=arc) as intel:
            self.assertIs(telemetry.gpu_reader(0, amd=False, intel=True), arc)
            self.assertIs(telemetry.monitor_reader(1, amd=False, intel=True), arc)
            self.assertEqual([c.args[0] for c in intel.call_args_list], [0, 1], "the engine's card 1 is the SECOND Intel card")
            intel.reset_mock()
            self.assertIsInstance(telemetry.gpu_reader(0), telemetry._Nvml)        # the default path stays as it was
            intel.assert_not_called()

    def test_a_sycl_run_watches_both_arc_cards_and_nothing_else(self):
        class Arc:
            def __init__(self, i): self.i = i
            def ok(self): return True
            def name(self): return f"Intel Arc Pro B60 #{self.i}"
            def read(self):
                return {"util": 40 + self.i, "mem_used": (12 + self.i) << 30, "mem_total": 24 << 30,
                        "temp": 60 + self.i, "power": 20.0 + self.i, "power_limit": 220.0}
        cards = [Arc(0), Arc(1)]
        with mock.patch.object(telemetry._Nvml, "ok", return_value=True), \
                mock.patch.object(telemetry, "_Intel", side_effect=lambda index=0, *a: cards[index]):
            tel = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=False, intel=True)
            try:
                self.assertEqual(tel.static["gpu_name"], "Intel Arc Pro B60 #0 + Intel Arc Pro B60 #1",
                                 "the two cards the SYCL engine runs on, not the GeForce beside them")
                self.assertEqual([i for i, _ in tel.gpus], [0, 1])
                s = tel.sample()
                self.assertEqual(s["gpu_mem_used"], (12 << 30) + (13 << 30))
                self.assertEqual(s["gpu_mem_total"], 48 << 30)
                self.assertEqual(s["gpu_power_limit"], 440.0)
                self.assertAlmostEqual(s["gpu_util"], 40.5)
                self.assertEqual(s["gpu_temp"], 61)
            finally:
                tel.close()

    def test_a_sycl_reader_with_nothing_to_read_keeps_the_other_readers(self):
        """A container with no /sys/class/drm, or a driver the reader cannot read: no readings of its own, and the reader of
        the other backends as before (the rule sycl/serve/server_intel.py's install_xe_reader already follows)."""
        with mock.patch.object(telemetry._Nvml, "ok", return_value=True), \
                mock.patch.object(telemetry, "_Intel", return_value=mock.Mock(ok=mock.Mock(return_value=False))):
            self.assertIsInstance(telemetry.gpu_reader(0, amd=False, intel=True), telemetry._Nvml)


class MultiCardStatAndWindowsUmaTests(unittest.TestCase):
    """Cross-platform checks for #3117 (per-PCI gpustat cards entry) and #4712 (Windows UMA SharedSystemMemory)."""

    def test_intel_stat_indexes_per_pci_cards_entry(self):
        with tempfile.TemporaryDirectory() as d:
            stat = Path(d) / "gpustat.json"
            doc = {
                "ts": time.time(),
                "pci": "0000:0d:00.0",
                "vram_total_mb": 32768,
                "vram_used_mb": 100,
                "cards": {
                    "0000:0d:00.0": {"pci": "0000:0d:00.0", "vram_total_mb": 32768, "vram_used_mb": 100},
                    "0000:11:00.0": {"pci": "0000:11:00.0", "vram_total_mb": 16384, "vram_used_mb": 200},
                },
            }
            stat.write_text(json.dumps(doc), encoding="utf-8")
            r0 = telemetry._Intel.__new__(telemetry._Intel)
            r0._stat_path = str(stat)
            r0.pci = "0000:0d:00.0"
            r1 = telemetry._Intel.__new__(telemetry._Intel)
            r1._stat_path = str(stat)
            r1.pci = "0000:11:00.0"
            r2 = telemetry._Intel.__new__(telemetry._Intel)
            r2._stat_path = str(stat)
            r2.pci = "0000:99:00.0"
            self.assertEqual(r0._stat()["vram_total_mb"], 32768)
            self.assertEqual(r1._stat()["vram_total_mb"], 16384)
            self.assertIsNone(r2._stat())

    def test_intel_win_classifies_discrete_and_uma_shared_system_memory(self):
        # Discrete Arc Pro B70: DedicatedVideoMemory >= 4 GiB, unified == False
        self.assertEqual(
            telemetry._IntelWin._classify_adapter(0x8086, 0xE223, 0, "Intel(R) Arc(TM) Pro B70", 32 << 30, 16 << 30),
            (32 << 30, False),
        )
        # Integrated Arc B390 / Lunar Lake 140V: DedicatedVideoMemory == 0, SharedSystemMemory >= 2 GiB, unified == True
        self.assertEqual(
            telemetry._IntelWin._classify_adapter(0x8086, 0xB082, 0, "Intel(R) Arc(TM) B390 GPU", 0, 28 << 30),
            (28 << 30, True),
        )
        self.assertEqual(
            telemetry._IntelWin._classify_adapter(0x8086, 0x64A0, 0, "Intel(R) Arc(TM) 140V GPU", 128 << 20, 16 << 30),
            (16 << 30, True),
        )
        # Software / non-Arc UHD adapter is rejected
        self.assertIsNone(telemetry._IntelWin._classify_adapter(0x8086, 0x3E92, 0, "Intel(R) UHD Graphics 630", 0, 16 << 30))
        self.assertIsNone(telemetry._IntelWin._classify_adapter(0x8086, 0xB082, 2, "Software Adapter", 0, 16 << 30))

    def test_intel_win_read_reports_shared_system_memory_and_unified_flag(self):
        fake_cards = [("Intel(R) Arc(TM) B390 GPU", 28 << 30, (101, 0), 6 << 30, True)]
        with mock.patch.object(telemetry.os, "name", "nt"), \
             mock.patch.object(telemetry.sys, "platform", "win32"), \
             mock.patch.object(telemetry._IntelWin, "_query_cards", return_value=fake_cards):
            r = telemetry._IntelWin(0)
            self.assertTrue(r.ok())
            self.assertTrue(r.unified)
            out = r.read()
        self.assertEqual(out["mem_total"], 28 << 30)
        self.assertEqual(out["mem_used"], 6 << 30)
        self.assertTrue(out["unified"])


if __name__ == "__main__":
    unittest.main()
