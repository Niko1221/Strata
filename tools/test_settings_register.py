"""The settings register must list exactly the STRATA_* settings the engine reads (tools/settings_register.py, terminal/data/settings-register.json).

Fails when
  * the engine reads a setting that is not in the register (add it: python tools/settings_register.py, then set its status);
  * the register lists a setting that no engine code reads, unless its status is "retired" and it names the version in "retired_in";
  * an entry has no status, an unknown status, or a retire-candidate / unsure entry without a note that cites its evidence.

Run:  python -m unittest tools.test_settings_register   (or pytest tools/test_settings_register.py)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402


def _register():
    return json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]


class SettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sr.engine_names()
        cls.entries = _register()
        cls.registered = {e["name"] for e in cls.entries}

    def test_engine_reads_nothing_unregistered(self):
        missing = sorted(self.engine - self.registered)
        self.assertEqual(missing, [], "the engine reads settings that are not in terminal/data/settings-register.json "
                                      "(run python tools/settings_register.py and give each a status): " + ", ".join(missing[:20]))

    def test_register_has_no_orphans(self):
        retired = {e["name"] for e in self.entries if e.get("status") == "retired" and e.get("retired_in")}
        orphans = sorted(self.registered - self.engine - retired)
        self.assertEqual(orphans, [], "listed in the register but read by no engine code (remove them, or mark them "
                                      "status=retired with retired_in=<version>): " + ", ".join(orphans[:20]))

    def test_names_are_unique_and_sorted(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(names, sorted(set(names)))

    def test_every_entry_has_a_valid_status(self):
        bad = [e["name"] for e in self.entries if e.get("status") not in sr.STATUSES]
        self.assertEqual(bad, [], "entries without a valid status: " + ", ".join(bad[:20]))

    def test_judgement_entries_cite_evidence(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") in ("retire-candidate", "unsure", "rollback") and not str(e.get("note", "")).strip()]
        self.assertEqual(bad, [], "retire-candidate, unsure and rollback entries need a note with the evidence: " + ", ".join(bad[:20]))

    def test_retire_candidates_cite_a_file_and_line(self):
        import re
        bad = [e["name"] for e in self.entries
               if e.get("status") == "retire-candidate" and not re.search(r"[\w./\\-]+\.\w+:\d+", str(e.get("note", "")))]
        self.assertEqual(bad, [], "retire-candidate notes must cite file:line: " + ", ".join(bad[:20]))

    def test_retired_entries_name_a_version(self):
        bad = [e["name"] for e in self.entries if e.get("status") == "retired" and not e.get("retired_in")]
        self.assertEqual(bad, [], "retired entries need retired_in: " + ", ".join(bad))

    def test_the_kqp_parallel_switches_are_labelled_experimental(self):
        # 0.2.34 X4: a draining-batch drafter-graph crash (stale MtpDrafter prefill graph-exec handle) can stop the engine when many parallel chats finish together; X5 packages
        # marked kqp_fix carry the fix, so the NVIDIA names say where it is fixed and stay experimental on older packages
        fixed = "fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: can stop the engine when many parallel chats finish together"
        names = ("STRATA_KQP_PARALLEL", "STRATA_KQP_PARALLEL_EXACT", "STRATA_KQP_R9700", "STRATA_KQP_R9700_EXACT")
        found = {e["name"]: e for e in _register() if e["name"] in names}
        self.assertEqual(sorted(found), sorted(names))
        for name, entry in found.items():
            self.assertTrue(str(entry.get("note", "")).startswith(fixed if name.startswith("STRATA_KQP_PARALLEL") else "experimental: off by default in 0.2.34"), name)
        strata = "turning it on yourself for a Compact / Balanced / Ultra tier can stop the engine when parallel chats start"     # the Q4S drafter exit (FIX-GRAPH, 2026-12-17)
        nvidia = {e["name"]: e for e in _register() if e["name"] in ("STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA")}
        for name, entry in nvidia.items():
            self.assertIn(strata, str(entry.get("note", "")), name)
            self.assertIn("K-quant GGUF tiers", str(entry.get("note", "")), name)
        self.assertEqual(found["STRATA_KQP_R9700"]["status"], "opt-in")                     # 0.2.34 X5 fallback: the default is off
        self.assertEqual(found["STRATA_KQP_R9700_EXACT"]["status"], "opt-in")

    def test_the_b70_kqp_switches_say_where_they_are_fixed(self):
        # X4: on devcloud2 KQP on with the Control's default draft layer made the engine exit at the first request (fused_gr_read_multi: invalid arguments); X5 kqp_fix packages carry the fix
        fixed = "fixed in engine packages marked kqp_fix (0.2.34 X5); experimental on older packages: with the draft layer on, the engine stops at the first request"
        names = ("STRATA_KQP_B70", "STRATA_KQP_B70_EXACT")
        found = {e["name"]: e for e in _register() if e["name"] in names}
        self.assertEqual(sorted(found), sorted(names))
        for name, entry in found.items():
            self.assertTrue(str(entry.get("note", "")).startswith(fixed), name)
        self.assertEqual(found["STRATA_KQP_B70"]["status"], "rollback")                     # X5: the Control's default is on (Windows, kqp_fix packages); =0 turns it off
        self.assertEqual(found["STRATA_KQP_B70_EXACT"]["status"], "opt-in")

    def test_green_context_numbers(self):
        reads, _ = sr.scan_engine()
        for name, default in (("STRATA_GREEN_PREFILL_SMS", "0"), ("STRATA_GREEN_PREFILL_MIN_TOKENS", "512")):
            entry = next(e for e in self.entries if e["name"] == name)
            self.assertEqual(sr._merge_parse(reads[name]), ("int", None, default))
            self.assertEqual({site["backend"] for site in reads[name]}, {"cuda"})
            self.assertEqual((entry["parse"], entry["code_default"], entry["backends"]), ("int", default, ["cuda"]))

    def test_runtime_applicability_overrides_read_sites_in_docs(self):
        rebuilt = sr.build(with_git=False)["settings"]
        entries = {entry["name"]: entry for entry in rebuilt}
        fast_kernels = entries["STRATA_INK_FAST_KERNELS"]
        self.assertIn("cuda-hip", fast_kernels["backends"])
        self.assertEqual(fast_kernels["applies_to"], "AMD Radeon AI PRO R9700 (HIP)")
        self.assertNotIn("applies_to", entries["STRATA_INK_ELASTIC_HEAT"])
        page = sr.render_page(rebuilt)
        self.assertIn("| `STRATA_INK_FAST_KERNELS` | on / off | AMD Radeon AI PRO R9700 (HIP) |", page)
        self.assertIn("| `STRATA_INK_ELASTIC_HEAT` | on / off | NVIDIA and AMD |", page)

    def test_scan_sees_the_known_shapes(self):
        # guards the scanner itself: a plain getenv, a helper, and an off-switch
        self.assertIn("STRATA_HIPBLASLT_TUNING", self.engine)
        self.assertIn("STRATA_KVA", self.engine)
        self.assertGreater(len(self.engine), 900)


class LaunchSettings(unittest.TestCase):
    """The hand-kept launch_settings of a model family (Ling-3.2-Air): every flag and Python-side variable the family adds is in the register, and each is still defined where it says."""

    def test_entries_are_whole_and_still_defined(self):
        self.assertEqual(sr.launch_setting_problems(), [])

    def test_ling_options_are_all_there(self):
        names = {e["name"] for e in sr.launch_settings() if e.get("family") == "ling-3.2-air"}
        for want in ("--thinking on|off", "--tier auto|A|B|C", "--vram-budget-gib N", "--ram-budget-gib N", "--turbo-ssd", "--cpu-coexec N", "--mtp auto/on/off", "--map-experts",
                     "STRATA_LING32_SOURCE", "STRATA_LING32_SHOW"):
            self.assertIn(want, names)
        self.assertFalse([n for n in names if "dfly" in n.lower()])                       # no DFly for Ling

    def test_every_ling_flag_of_the_launcher_is_registered(self):
        import re
        cmd = (sr.ROOT / "terminal" / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        flags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', cmd))
        text = " ".join(e["name"] for e in sr.launch_settings())
        for flag in ("--thinking", "--tier", "--vram-budget-gib", "--ram-budget-gib", "--turbo-ssd", "--cpu-coexec"):
            self.assertIn(flag, flags)
            self.assertIn(flag, text)

    def test_a_dead_entry_is_caught(self):
        bad = sr.launch_setting_problems([{"name": "--gone", "kind": "launcher-flag", "family": "x", "status": "opt-in", "note": "n", "where": {"terminal/setup.py": "--no-such-flag-anywhere"}}])
        self.assertEqual(len(bad), 1)
        self.assertIn("does not contain", bad[0])
        self.assertTrue(sr.launch_setting_problems([{"name": "x"}]))

    def test_the_scan_keeps_them(self):
        doc = sr.build(with_git=False)
        self.assertEqual(doc[sr.LAUNCH_KEY], sr.launch_settings())

    def test_qwen4_options_are_all_there(self):
        names = {e["name"] for e in sr.launch_settings() if e.get("family") == "qwen4-35b-a3b"}
        for want in ("--effort off|low|high|xhigh", "--thinking on|off", "--loop on|off", "--ple q4|q8", "--model Compact|Balanced|Ultra|UD-Q4_K_XL", "--mtp auto/on/off", "--vision on/off/gpu/cpu", "STRATA_QWEN4_SOURCE",
                     "STRATA_QWEN4_SHOW", "qwen4_mtp (run config key)", "qwen4_loop (run config key)", "effort (run config key)"):
            self.assertIn(want, names)

    def test_every_qwen4_flag_of_the_launcher_is_registered(self):
        import re
        cmd = (sr.ROOT / "terminal" / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        flags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', cmd))
        text = " ".join(e["name"] for e in sr.launch_settings() if e.get("family") == "qwen4-35b-a3b")
        for flag in ("--effort", "--loop", "--ple"):
            self.assertIn(flag, flags)
            self.assertIn(flag, text)

    def test_the_page_names_the_qwen4_options(self):
        page = sr.render_page(_register())
        self.assertIn("## Qwen4-35B-A3B options", page)
        self.assertIn("--effort", page)

    def test_the_page_names_the_ling_options(self):
        page = sr.render_page(_register())
        self.assertIn("## Ling-3.2-Air options", page)
        self.assertIn("--turbo-ssd", page)


if __name__ == "__main__":
    unittest.main()
