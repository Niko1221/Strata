"""The Monitor's expert residency projection for engines with different INFO fields."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class ExpertResidency(unittest.TestCase):
    def project(self, engine):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = ("const fmt = (n) => String(n); const gb = (n) => (n / 1073741824).toFixed(2);\n"
                  + function_source(app, "expertResidency")
                  + f"process.stdout.write(JSON.stringify(expertResidency({json.dumps(engine)})));\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "expert_residency.js"
            path.write_text(script, encoding="utf-8")
            out = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def test_q4lite_counts_and_resident_fraction(self):
        got = self.project({"vram_experts": "1810", "host_experts": "8430"})
        self.assertEqual(got, {
            "text": "1810 VRAM · 8430 RAM",
            "about": "1810 in VRAM · 8430 in RAM",
            "ratio": 0.1767578125,
        })

    def test_flash_next_keeps_its_cache_size_display(self):
        got = self.project({"expert_slots": 1200, "expert_cache_mib": 1536, "vram_experts": 1810, "host_experts": 8430})
        self.assertEqual(got["text"], "1200 · 1.50 GB")
        self.assertEqual(got["about"], "1200 (1.50 GB)")
        self.assertIsNone(got["ratio"])

    def test_missing_or_invalid_q4lite_counts_stay_unavailable(self):
        self.assertIsNone(self.project({"expert_slots": 0, "vram_experts": "unknown"}))


if __name__ == "__main__":
    unittest.main()
