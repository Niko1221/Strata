"""macOS resident-memory planner: plan/apply/measure/pressure.

Unit tests inject platform, ram, run and popen callables. They never run
real memory_pressure and never depend on Mac hardware.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import mac_memory  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_max_on_16gb_targets_12_and_keeps_about_5(self):
        plan = mac_memory.plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.mode, "max")
        self.assertEqual(plan.keep_free_gb, 5.0)
        self.assertEqual(plan.target_resident_gb, 12.0)
        self.assertIsNone(plan.arena_gb)
        self.assertEqual(plan.system_floor_gb, 5.0)
        self.assertTrue(plan.estimated)

    def test_safe_on_16gb_uses_engine_default_7gb_and_targets_about_10(self):
        plan = mac_memory.plan(16.0, "Q2_0", mode="safe", system="Darwin", machine="arm64")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.mode, "safe")
        self.assertEqual(plan.keep_free_gb, 7.0)
        self.assertEqual(plan.target_resident_gb, 10.0)
        self.assertIsNone(plan.arena_gb)
        self.assertEqual(plan.system_floor_gb, 7.0)

    def test_max_never_sets_arena_above_the_computed_cap(self):
        # 16 GB: min(0.75 * 16, 16 - 5) = 11.0
        cap = min(0.75 * 16.0, 16.0 - 5.0)
        plan = mac_memory.plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.arena_gb)

        clamped = mac_memory.plan(
            16.0, "Q2_0", mode="max", system="Darwin", machine="arm64", arena_gb=20.0,
        )
        self.assertIsNotNone(clamped)
        self.assertIsNotNone(clamped.arena_gb)
        self.assertLessEqual(clamped.arena_gb, cap)
        self.assertEqual(clamped.arena_gb, cap)

    def test_unsupported_or_small_machine_returns_no_plan(self):
        self.assertIsNone(mac_memory.plan(16.0, "Q2_0", system="Linux", machine="x86_64"))
        self.assertIsNone(mac_memory.plan(16.0, "Q2_0", system="Darwin", machine="x86_64"))
        self.assertIsNone(mac_memory.plan(8.0, "Q2_0", system="Darwin", machine="arm64"))
        self.assertIsNone(mac_memory.plan(15.9, "Q2_0", system="Darwin", machine="arm64"))


class ApplyTest(unittest.TestCase):
    def test_apply_only_changes_the_launch_copy(self):
        plan = mac_memory.plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        cfg = {
            "args": ["--pack", "/m.gguf", "--spec", "2"],
            "env": {"EXISTING": "1"},
            "port": 8080,
        }
        original_args = list(cfg["args"])
        original_env = dict(cfg["env"])

        out = mac_memory.apply(plan, cfg)

        self.assertIsNot(out, cfg)
        self.assertEqual(cfg["args"], original_args)
        self.assertEqual(cfg["env"], original_env)
        self.assertEqual(out["args"], original_args)
        self.assertEqual(out["env"]["EXISTING"], "1")
        self.assertEqual(out["env"]["STRATA_METAL_KEEP_FREE_GB"], "5.0")
        self.assertNotIn("STRATA_METAL_ARENA_GB", out["env"])
        self.assertEqual(out["port"], 8080)

    def test_apply_sets_arena_only_when_present_and_preserves_unrelated_env(self):
        plan = mac_memory.MemoryPlan(
            mode="max", target_resident_gb=12.0, keep_free_gb=5.0,
            arena_gb=11.0, system_floor_gb=5.0, estimated=True,
        )
        cfg = {"args": ["--x"], "env": {"KEEP": "yes", "STRATA_METAL_ARENA_GB": "99"}}
        out = mac_memory.apply(plan, cfg)
        self.assertEqual(out["env"]["KEEP"], "yes")
        self.assertEqual(out["env"]["STRATA_METAL_KEEP_FREE_GB"], "5.0")
        self.assertEqual(out["env"]["STRATA_METAL_ARENA_GB"], "11.0")
        # saved cfg untouched
        self.assertEqual(cfg["env"]["STRATA_METAL_ARENA_GB"], "99")


class MeasureTest(unittest.TestCase):
    def test_measure_reports_rss_and_swap_separately(self):
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            cmd = argv[0]
            if cmd == "ps":
                return FakeCompleted("12582912\n")  # 12 GB in KB
            if cmd == "vmmap":
                return FakeCompleted(
                    "Physical footprint:         11.8G\n"
                    "Physical footprint (peak):  12.0G\n"
                )
            if cmd == "vm_stat":
                return FakeCompleted(
                    "Pages occupied by compressor: 12345.\n"
                    "Pages stored in compressor: 67890.\n"
                )
            if cmd == "sysctl":
                return FakeCompleted("vm.swapusage: total = 2048.00M  used = 512.00M  free = 1536.00M\n")
            raise AssertionError(argv)

        m = mac_memory.measure(4242, run=fake_run)
        self.assertAlmostEqual(m["rss_gb"], 12.0, places=3)
        self.assertAlmostEqual(m["phys_footprint_gb"], 11.8, places=2)
        self.assertAlmostEqual(m["swap_used_gb"], 0.5, places=2)
        self.assertEqual(m["compressor_pages"], 12345)
        # never uses virtual size as RSS
        self.assertTrue(any(c[0] == "ps" and "-o" in c and "rss=" in c for c in calls))
        self.assertFalse(any("vsize" in " ".join(c).lower() for c in calls))

    def test_measure_is_defensive_when_fields_missing(self):
        def fake_run(argv, **kwargs):
            if argv[0] == "ps":
                return FakeCompleted("")
            if argv[0] == "vmmap":
                raise OSError("no vmmap")
            return FakeCompleted("garbage")

        m = mac_memory.measure(1, run=fake_run)
        self.assertIsNone(m["rss_gb"])
        self.assertIsNone(m["phys_footprint_gb"])
        self.assertIsNone(m["swap_used_gb"])
        self.assertIsNone(m["compressor_pages"])


class PressureTest(unittest.TestCase):
    def test_pressure_times_out_and_kills_the_child(self):
        events = []

        class FakeProc:
            def __init__(self):
                self.killed = False
                self.terminated = False
                self.wait_calls = []

            def poll(self):
                return None

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if timeout is not None:
                    raise TimeoutExpired()
                return -9

            def terminate(self):
                self.terminated = True
                events.append("terminate")

            def kill(self):
                self.killed = True
                events.append("kill")

        proc = FakeProc()

        def fake_popen(argv, **kwargs):
            events.append(("popen", list(argv)))
            return proc

        counters = iter([
            {"swap_used_gb": 1.0, "compressor_pages": 100, "pageouts": 10},
            {"swap_used_gb": 1.2, "compressor_pages": 120, "pageouts": 12},
        ])

        def fake_counters(run=None):
            return next(counters)

        result = mac_memory.pressure(
            mac_memory.MemoryPlan("max", 12.0, 5.0, None, 5.0, True),
            timeout_s=0.01,
            popen=fake_popen,
            counters=fake_counters,
            system="Darwin",
            sleep=lambda _: None,
        )

        self.assertEqual(events[0][0], "popen")
        argv = events[0][1]
        self.assertEqual(argv[:4], ["/usr/bin/memory_pressure", "-l", "warn", "-Q"])
        self.assertNotIn("-S", argv)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertEqual(result["before"]["swap_used_gb"], 1.0)
        self.assertEqual(result["after"]["swap_used_gb"], 1.2)
        self.assertTrue(result["timed_out"])

    def test_pressure_only_runs_on_darwin(self):
        called = []

        def fake_popen(*args, **kwargs):
            called.append(True)
            raise AssertionError("should not run")

        result = mac_memory.pressure(
            mac_memory.MemoryPlan("max", 12.0, 5.0, None, 5.0, True),
            popen=fake_popen,
            system="Linux",
        )
        self.assertEqual(called, [])
        self.assertFalse(result.get("ran", True))


class FakeCompleted:
    def __init__(self, stdout="", returncode=0):
        self.stdout = stdout
        self.stderr = ""
        self.returncode = returncode


class TimeoutExpired(Exception):
    pass


class TunedPlanTest(unittest.TestCase):
    def test_plan_stays_budget_only(self):
        # The budget planner keeps the numbers its tests pinned; tuning is opt-in.
        plan = mac_memory.plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        self.assertIsNone(plan.context_tokens)
        self.assertIsNone(plan.vision)

    def test_tuned_plan_on_16gb_frees_the_arena(self):
        plan = mac_memory.tuned_plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.context_tokens, 32768)
        self.assertIs(plan.vision, False)
        self.assertTrue(plan.notes)
        # The budget itself is unchanged.
        self.assertEqual(plan.keep_free_gb, 5.0)
        self.assertEqual(plan.target_resident_gb, 12.0)

    def test_tuned_plan_leaves_a_big_mac_alone(self):
        plan = mac_memory.tuned_plan(32.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.context_tokens)
        self.assertIsNone(plan.vision)

    def test_tuned_plan_skips_inkling_and_hy4(self):
        for model in ("inkling-2-mini", "hy4-flash"):
            plan = mac_memory.tuned_plan(16.0, model, mode="max", system="Darwin", machine="arm64")
            self.assertIsNotNone(plan)
            self.assertIsNone(plan.context_tokens, model)

    def test_apply_adds_the_flags_and_keeps_the_person_s_own(self):
        plan = mac_memory.tuned_plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        out = mac_memory.apply(plan, {"args": ["--pack", "/m.gguf"]})
        self.assertEqual(out["args"][-4:], ["--max-context", "32768", "--vision", "off"])

        mine = mac_memory.apply(plan, {"args": ["--max-context", "131072", "--vision", "on"]})
        self.assertEqual(mine["args"], ["--max-context", "131072", "--vision", "on"])

    def test_apply_twice_is_idempotent(self):
        plan = mac_memory.tuned_plan(16.0, "Q2_0", mode="max", system="Darwin", machine="arm64")
        once = mac_memory.apply(plan, {"args": []})
        twice = mac_memory.apply(plan, once)
        self.assertEqual(once["args"], twice["args"])


if __name__ == "__main__":
    unittest.main()
