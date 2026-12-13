from pathlib import Path
import struct
import tempfile
import unittest

from qwen4_residency import bound, budget_for_files, count_pages, manual_budget, plan, profile


class Qwen4Residency(unittest.TestCase):
    def test_profile_bytes(self):
        p = plan()
        self.assertEqual(p["int8_page_bytes"], 4224)
        self.assertEqual(p["gpu_payload_before"], 1384120320)
        self.assertEqual(p["gpu_payload_after"], 216268800)
        self.assertEqual(p["host_payload_after"], p["gpu_payload_before"])
        self.assertEqual(p["additional_map_arrays"], 10 * (5120 * 20 + 64))
        self.assertEqual(p["one_layer_staging_payload"], 132 * 2**20)
        self.assertEqual(p["saved_payload"], 111375 * 2**20 // 100)
        self.assertEqual(p["slots"], 5120)

    def test_unstructured_and_blocked_are_different_hypotheses(self):
        self.assertEqual(bound(2), 4102)
        self.assertEqual(bound(8, blocked=True), 4112)
        with self.assertRaises(ValueError):
            plan(rows=8)
        self.assertEqual(plan(rows=8, blocked=True)["slots"], 5120)
        for slots in (0, -2, 1, 4096, 16384, 20479, 131072, True, 20480.0):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                plan(resident=slots)
        for rows in (0, 9, 1.0, True):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bound(rows)

    def test_actual_distinct_pages_and_limits(self):
        # Two fragments on different pages after 512 complete blocks.
        row = [*range(2048), 2050, 2052, 2053]
        self.assertEqual(count_pages([row, row]), 514)
        self.assertEqual(count_pages([[4, 5, 4], [0, 131071]]), 3)
        for bad in ([], [[]], [[True]], [[-1]], [[131072]], [range(2052)], [[0]] * 9):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                count_pages(bad)
        # Valid row widths, arbitrary singletons. A grouped-width assumption would be unsafe.
        with self.assertRaises(ValueError):
            count_pages([range(i * 4, (i + 2051) * 4, 4) for i in (0, 2051, 4102)])

    def test_manual_budget_is_not_the_effective_count(self):
        # Round bytes up before summing. A budget of one largest blob fits two small ones.
        self.assertEqual(manual_budget([1, 256, 512], 2), 1)
        self.assertEqual(manual_budget([1, 256, 512], 3), 2)
        for sizes, target in (([1, 256, 512], 1), ([], 1), ([1], 0),
                              ([1], 2), ([0, 1], 1), ([1, 2.0], 1)):
            with self.subTest(sizes=sizes, target=target), self.assertRaises(ValueError):
                manual_budget(sizes, target)

    def test_native_profile_requires_all_layer_expert_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            native, placement = Path(tmp)/"native.txt", Path(tmp)/"rank.bin"
            native.write_text("file.gguf\n" + "".join(
                f"{i} 16 21 0 {256 if i < 20 else 512} 0 0 0\n" for i in range(40)))
            head = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
            body = b"".join(struct.pack("<HH", i, j) for i in range(40) for j in range(256))
            placement.write_bytes(head + body + bytes(40960))
            self.assertEqual(budget_for_files(native, placement, 5121), 2561)
            placement.write_bytes(head + body[4:8] + body[4:] + bytes(40960))
            with self.assertRaises(ValueError):
                budget_for_files(native, placement, 5121)

    def test_only_change_residency_and_staging(self):
        args = ["--spec", "2", "--max-context", "131072", "--kv", "int8",
                "--expert-cache", "auto", "--gpu", "0"]
        cfg = dict(args=args, args_written=args.copy(), user_args=args[-4:],
                   env={"STRATA_PHOTON_KV": "1"}, untouched=5)
        out = profile(cfg)
        self.assertEqual(cfg["args"], args)
        for k in ("args", "args_written", "user_args"):
            self.assertEqual(out[k], cfg[k] + ["--kv-resident", "20480"])
        self.assertEqual(out["untouched"], 5)
        self.assertEqual(out["env"], dict(STRATA_PHOTON_KV="1", STRATA_KV_STAGE_OWN="1"))
        self.assertEqual(profile(out), out)
        self.assertNotIn("STRATA_KV_STAGE_OWN", cfg["env"])
        fixed = profile(cfg, expert_budget=6435)
        for key in ("args", "args_written", "user_args"):
            values = fixed[key]
            self.assertEqual(values[values.index("--expert-cache")+1], "6435")
        self.assertEqual(profile(fixed, expert_budget=6435), fixed)
        for budget in (0, -1, 10241, True, "auto"):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                profile(cfg, expert_budget=budget)
        with self.assertRaises(ValueError):
            profile(fixed, expert_budget=90)
        self.assertEqual(cfg["user_args"][1], "auto")
        for change in (dict(args_written=[]), dict(user_args=["--kv-resident", "4096"]),
                       dict(env={"STRATA_KV_MAIN_OFF": "0"}),
                       dict(env={"STRATA_KV_RESIDENT_MIN": "32768"}),
                       dict(env={"STRATA_KV_STAGE_OWN": "0"})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                profile({**cfg, **change})
        for other in (["--kv", "int8"], ["--kv-resident=8192"], ["--spec", "4"],
                      ["--kv-resident", "4096"], ["--max-context", "4096"]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                profile({**cfg, "args": args + other, "args_written": args + other})
