"""Machine budget: the process ceiling and the thermal guard.

Pure logic only: probes are injected, no real powermetrics, no real signal.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import machine_budget as mb  # noqa: E402
from strata_control import mac_memory  # noqa: E402


class MemoryCeilingTest(unittest.TestCase):
    def test_a_79_gb_ceiling_on_a_16_gb_mac_keeps_9_28_free(self):
        self.assertEqual(mb.keep_free_for_cap(17.18, 7.9), 9.28)

    def test_a_ceiling_above_the_ram_keeps_nothing(self):
        self.assertEqual(mb.keep_free_for_cap(16.0, 32.0), 0.0)

    def test_a_negative_ceiling_is_refused(self):
        with self.assertRaises(ValueError):
            mb.keep_free_for_cap(16.0, 0)

    def test_context_fit_is_arithmetic_and_honest(self):
        # 7.9 GB = base 4.0 + KV 2.1 + arena 1.0 -> just fits
        self.assertTrue(mb.cap_fits_context(17.18, 7.9, base_gb=4.0, kv_gb=2.1))
        # the 37 GB model's pre-arena holdings alone do not fit
        self.assertFalse(mb.cap_fits_context(17.18, 7.9, base_gb=7.4, kv_gb=2.3))


class ThermalParseTest(unittest.TestCase):
    def test_os_state_maps_by_index(self):
        self.assertEqual(mb.parse_thermal_state("0"), "nominal")
        self.assertEqual(mb.parse_thermal_state("2"), "serious")
        self.assertEqual(mb.parse_thermal_state("3"), "critical")
        self.assertEqual(mb.parse_thermal_state("junk"), "nominal")

    def test_pmset_speed_limit_is_a_thermal_signal(self):
        hot = mb.parse_pmset_therm("CPU_Speed_Limit = 45\nCPU_Scheduler_Limit = 100")
        self.assertEqual(hot.speed_limit, 45)
        self.assertEqual(hot.state, "serious")
        warm = mb.parse_pmset_therm("CPU_Speed_Limit = 85")
        self.assertEqual(warm.state, "fair")

    def test_celsius_wins_when_present(self):
        self.assertTrue(mb.is_hot(mb.ThermSample(state="nominal", celsius=96.0)))
        self.assertFalse(mb.is_hot(mb.ThermSample(state="serious", celsius=80.0)))

    def test_no_sensor_falls_back_to_the_os_state(self):
        self.assertTrue(mb.is_hot(mb.ThermSample(state="critical")))
        self.assertFalse(mb.is_hot(mb.ThermSample(state="fair")))


class ThermalGuardTest(unittest.TestCase):
    def test_backoff_then_pause_then_resume_with_hysteresis(self):
        g = mb.ThermalGuard(limit_c=95.0, cool_margin_c=5.0)
        hot = mb.ThermSample(celsius=96.0)
        cool = mb.ThermSample(celsius=80.0)
        self.assertEqual(g.observe(hot), "backoff")
        self.assertEqual(g.observe(hot), "pause")
        # 92 is under the limit but not cool enough to resume
        self.assertEqual(g.observe(mb.ThermSample(celsius=92.0)), "pause")
        self.assertEqual(g.observe(cool), "pause")
        self.assertEqual(g.observe(cool), "ok")

    def test_the_default_limit_is_95(self):
        self.assertEqual(mb.ThermalGuard().limit_c, 95.0)

    def test_apply_action_never_touches_a_pid_in_dry_run(self):
        self.assertEqual(mb.apply_action("pause", 1234, dry_run=True), "pause")

    def test_apply_action_stops_and_resumes(self):
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            return None

        self.assertEqual(mb.apply_action("backoff", 99, run=fake_run), "backoff")
        self.assertEqual(calls, [["taskpolicy", "-b", "-p", "99"]])

    def test_watch_uses_the_injected_probe(self):
        seen = []
        samples = [mb.ThermSample(celsius=99.0), mb.ThermSample(celsius=70.0), mb.ThermSample(celsius=70.0)]

        def probe():
            return samples.pop(0) if samples else mb.ThermSample(celsius=70.0)

        def sleep(_s):
            if not samples:
                raise StopIteration

        with self.assertRaises(StopIteration):
            mb.watch(1, probe=probe, sleep=sleep, dry_run=True,
                     on_action=lambda a, s: seen.append(a))
        self.assertEqual(seen[:3], ["backoff", "backoff", "ok"])


class EnginePidTest(unittest.TestCase):
    PS = (
        "  PID COMM\n"
        "    1 /sbin/launchd\n"
        "  124 /Applications/The Stats.app/Contents/MacOS/strata-desktop\n"
        "  900 /opt/c/strata-engine\n"
        "  901 /opt/c/strata-inkling\n"
        "  902 python3 -m strata_cli\n"
    )

    def test_only_the_engine_is_matched(self):
        self.assertEqual(mb.parse_ps_pids(self.PS), [900, 901])

    def test_the_cli_and_the_shell_are_not_the_engine(self):
        self.assertEqual(mb.parse_ps_pids("  902 python3 -m strata_cli\n  903 /bin/zsh\n"), [])

    def test_find_is_silent_when_ps_fails(self):
        class Boom:
            def __call__(self, *a, **k):
                raise OSError("no ps")

        self.assertEqual(mb.find_engine_pids(run=Boom()), [])


class CapInPlanTest(unittest.TestCase):
    def test_a_process_cap_becomes_the_engine_floor(self):
        plan = mac_memory.plan(17.18, "Q2_0", mode="max",
                               system="Darwin", machine="arm64", process_cap_gb=7.9)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.keep_free_gb, 9.28)
        self.assertLessEqual(plan.target_resident_gb, 7.9)

    def test_an_arena_request_above_the_cap_is_clamped(self):
        plan = mac_memory.plan(17.18, "Q2_0", mode="max",
                               system="Darwin", machine="arm64",
                               process_cap_gb=7.9, arena_gb=20.0)
        self.assertIsNotNone(plan)
        self.assertLessEqual(plan.arena_gb, 7.9)

    def test_tuned_plan_carries_the_cap(self):
        plan = mac_memory.tuned_plan(17.18, "Q2_0", mode="max",
                                     system="Darwin", machine="arm64", process_cap_gb=7.9)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.keep_free_gb, 9.28)
        self.assertEqual(plan.context_tokens, 32768)


if __name__ == "__main__":
    unittest.main()
