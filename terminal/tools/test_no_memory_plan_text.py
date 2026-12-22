"""The owner is tired of "Memory plan: ..." and "the least-used parts are read from the drive: replies get slower, never wrong".  Setup (Ling and Qwen4, the install panel and the Terminal print its output) and the
host strings carry none of it; where a build does not fit, ONE short factual line: "<build> needs about N GB; this PC has M GB."

    python -m pytest tools/test_no_memory_plan_text.py
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import test_setup_qwen4 as T4  # noqa: E402
import test_setup_ling32 as TL  # noqa: E402
from strata_control import qwen4_fit  # noqa: E402

BANNED = re.compile(r"memory plan|never wrong|least-used|replies get slower|read from the drive: ", re.I)


class SetupSaysNone(unittest.TestCase):
    def test_every_qwen4_install_says_no_plan_paragraph(self):
        for name, build in (("gguf", T4.GgufBuild),):          # (the .strata builds' standalone-host install is gone since 0.2.34)
            for kw in ({"model": "Balanced"} if name == "strata" else {"model": "UD-Q4_K_XL"},
                       {"model": "Ultra", "vram_gb": 12.0, "ram": 16} if name == "strata" else {"model": "UD-Q4_K_XL", "vram_gb": 8.0, "ram": 16}):
                with self.subTest(build=name, **kw):
                    run = build()
                    out = run.run_install(**kw) if name == "strata" else run.run_install(source=True, **kw)
                    says = out[2]
                    self.assertFalse([s for s in says if BANNED.search(s)], says)

    def test_the_mac_install_says_none(self):
        import test_setup_qwen4_mac as TM
        cls = next(c for c in vars(TM).values() if isinstance(c, type) and hasattr(c, "run_install") and issubclass(c, unittest.TestCase))
        out = cls().run_install(backend="metal", ram=16) if "backend" in cls.run_install.__code__.co_varnames else cls().run_install(ram=16)
        self.assertFalse([s for s in out[2] if BANNED.search(s)], out[2])

    def test_a_build_that_does_not_fit_gets_one_factual_line(self):
        a = qwen4_fit.advise(12.0, 16.0, build="Balanced")
        self.assertEqual(a["mode"], "drive")
        self.assertRegex(a["warnings"][0], r"^Balanced needs about \d+ GB; this PC has \d+ GB\.$")      # the one line about memory
        self.assertFalse([w for w in a["warnings"] if BANNED.search(w)], a["warnings"])
        for mode, words in qwen4_fit.MODE_WORDS.items():
            self.assertFalse(BANNED.search(words), (mode, words))


class HostStringsSayNone(unittest.TestCase):
    def test_the_locale_files_and_the_host_sources_carry_none(self):
        src = ROOT / "app" / "host"
        bad = []
        for path in sorted((src / "src" / "locales").glob("*.json")):
            for key, value in json.loads(path.read_text(encoding="utf-8")).items():
                if isinstance(value, str) and re.search(r"memory plan|never wrong|least-used", value, re.I):
                    bad.append(f"{path.name} {key}: {value[:80]}")
        for path in list((src / "src").rglob("*.ts*")) + list((src / "server").rglob("*.mjs")):
            lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith(("/*", "*", "//"))]      # strings, not comments
            text = "\n".join(lines)
            if re.search(r"memory plan|never wrong|least-used parts", text, re.I):
                bad.append(f"{path.relative_to(src)}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
