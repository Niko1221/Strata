"""tools/bench/report_inkling_vs_llama.py: the report the benchmark run becomes."""
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
import report_inkling_vs_llama as report  # noqa: E402

HOME = "/home/tester"
MODEL = HOME + "/Strata-data/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"


def row(arm, cell, decode, prompt=12.0, ttft=3.0, **extra):
    data = {"arm": arm, "round": 0, "cell": cell, "temp": 0.0, "question": "q0", "status": "ok",
            "prompt_n": 4016, "output_n": 100, "prompt_tps": prompt, "decode_tps": decode, "ttft_s": ttft,
            "first_answer_s": ttft + 1.0, "total_s": ttft + 20.0, "load_s": 22.0, "vram_peak_mib": 3490,
            "vram_source": "amdgpu sysfs", "rss_peak_bytes": 15224957952, "sys_used_bytes": 26158106624}
    data.update(extra)
    return data


class Slug(unittest.TestCase):
    def test_the_vendor_is_not_in_the_name(self):
        self.assertEqual(report.slug_of("AMD Radeon RX 570 Series"), "rx-570-series")

    def test_a_card_without_a_name_still_has_a_slug(self):
        self.assertEqual(report.slug_of(""), "card")


class Report(unittest.TestCase):
    def setUp(self):
        self.run = pathlib.Path(tempfile.mkdtemp(prefix="report-inkling-"))
        (self.run / "raw").mkdir()
        (self.run / "prompts").mkdir()
        (self.run / "prompts" / "short-q0.txt").write_text("<|message_user|>hello<|end_message|>", encoding="utf-8")
        config = self.run / "strata-inkling.json"
        config.write_text(json.dumps({"exe": "/nix/store/aaa-strata-inkling", "args": [
            "--native", MODEL, "--max-context", "32768", "--vram-experts-gb", "0.00", "--ram-experts-gb", "12.69"]}),
            encoding="utf-8")
        (self.run / "machine.json").write_text(json.dumps({
            "gguf": MODEL, "model_file": {"path": MODEL, "size": 11425259648},
            "strata_cfg": str(config), "context": 32768, "threads": 12}), encoding="utf-8")
        (self.run / "versions.json").write_text(json.dumps({
            "strata": {"version": "0.1.70", "archs": ["gfx803"], "rocm": "5.7"},
            "llama-cpu": {"version": "version: 12939 (abc)"}}), encoding="utf-8")
        for arm, decode in (("strata", 7.2), ("llama-cpu", 2.0), ("llama-vulkan", 1.9)):
            with (self.run / "raw" / (arm + ".jsonl")).open("w", encoding="utf-8") as stream:
                stream.write(json.dumps(row(arm, "short", decode)) + "\n")
                stream.write(json.dumps(row(arm, "4k", decode, error="failed for /home/tester/secret.gguf at 192.168.1.7")) + "\n")
        self.out = pathlib.Path(tempfile.mkdtemp(prefix="report-out-"))

    def write(self):
        return report.write_report(self.run, self.out, "2026-12-04", "AMD Radeon RX 570 Series")

    def test_the_page_has_the_shape_of_the_other_reports(self):
        folder = self.write()
        page = (folder / "README.md").read_text(encoding="utf-8")
        for heading in ("## Hardware and software", "## Model and configuration", "## Method", "## Results",
                        "## Correctness and limitations"):
            self.assertIn(heading, page)

    def test_the_numbers_are_in_the_page(self):
        page = (self.write() / "README.md").read_text(encoding="utf-8")
        self.assertIn("7.20", page)
        self.assertIn("2.00", page)
        self.assertIn("1.90", page)
        self.assertIn("3490", page)

    def test_the_model_is_named_and_pinned(self):
        page = (self.write() / "README.md").read_text(encoding="utf-8")
        self.assertIn("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", page)
        self.assertIn("8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb", page)

    def test_nothing_names_the_machine_or_the_user(self):
        folder = self.write()
        page = (folder / "README.md").read_text(encoding="utf-8")
        rows = (folder / "runs.json").read_text(encoding="utf-8")
        for text in (page, rows):
            self.assertNotIn(HOME, text)
            self.assertNotIn("tester", text)
            self.assertNotIn("192.168.1.7", text)

    def test_the_rows_keep_what_a_reader_needs(self):
        folder = self.write()
        rows = json.loads((folder / "runs.json").read_text(encoding="utf-8"))["rows"]
        self.assertTrue(rows)
        self.assertEqual(rows[0]["arm"], "strata")
        self.assertIn("decode_tps", rows[0])
        self.assertNotIn("model_file", rows[0])

    def test_the_prompts_are_published(self):
        folder = self.write()
        self.assertTrue((folder / "prompts" / "short-q0.txt").is_file())

    def test_the_answers_are_published(self):
        quality = self.run / "quality"
        quality.mkdir()
        (quality / "strata.txt").write_text("the answer of /home/tester", encoding="utf-8")
        folder = self.write()
        answers = (folder / "answers" / "strata.txt").read_text(encoding="utf-8")
        self.assertNotIn(HOME, answers)
        self.assertIn("[answers](answers/)", (folder / "README.md").read_text(encoding="utf-8"))

    def test_the_folder_is_named_after_the_card_and_the_day(self):
        folder = self.write()
        self.assertEqual(folder.name, "2026-12-04-community-rx-570-series-gfx803-inkling-vs-llamacpp")


class Versions(unittest.TestCase):
    def test_a_source_build_has_no_release_number(self):
        self.assertEqual(report.engine_version_of({"version": "local"}), "a source build")
        self.assertEqual(report.engine_version_of({}), "a source build")

    def test_a_release_number_is_kept(self):
        self.assertEqual(report.engine_version_of({"version": "0.1.70"}), "0.1.70")

    def test_llama_cpp_reports_its_version_line(self):
        self.assertEqual(report.llama_version_of("version: 12939 (abc)"), "version: 12939 (abc)")
        self.assertEqual(report.llama_version_of({"version": "version: 12939"}), "version: 12939")
        self.assertEqual(report.llama_version_of(""), "")


class Names(unittest.TestCase):
    def test_the_model_keeps_the_name_the_package_gave_it(self):
        config = {"args": ["--native", "/nix/store/aaa-strata/share/strata/model/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"]}
        self.assertEqual(report.model_name_of(config, pathlib.Path("/nix/store/bbb-source")),
                         "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")

    def test_a_config_without_a_model_keeps_the_path_name(self):
        self.assertEqual(report.model_name_of({}, pathlib.Path("/models/one.gguf")), "one.gguf")

    def test_the_card_comes_from_the_machine_file_when_the_logs_are_silent(self):
        run = pathlib.Path(tempfile.mkdtemp(prefix="report-card-"))
        self.assertEqual(report.card_name(run, {"card": "AMD Radeon RX 570"}), "AMD Radeon RX 570")

    def test_a_machine_file_without_a_card_has_none(self):
        run = pathlib.Path(tempfile.mkdtemp(prefix="report-card-"))
        self.assertEqual(report.card_name(run, {}), "")


class FitNote(unittest.TestCase):
    def test_the_machine_file_says_where_the_number_came_from(self):
        notes = ["The Vulkan arm fits none: a separate load with llama.cpp's verbose output "
                 "(run/llama-vulkan-fit.log) says 0 of 49 layers offloaded."]
        note = report.fit_note_of_notes(notes)
        self.assertIn("separate load", note)
        self.assertIn("0 of 49 layers", note)

    def test_a_machine_file_without_a_fit_note_has_none(self):
        self.assertEqual(report.fit_note_of_notes(["Threads: 12."]), "")

    def test_the_logs_own_line_is_used_when_it_is_there(self):
        run = pathlib.Path(tempfile.mkdtemp(prefix="report-fit-"))
        (run / "raw").mkdir()
        (run / "server-llama-vulkan-1.txt").write_text("fit: 0/49 layers\n", encoding="utf-8")
        result = report.build(run, "AMD Radeon RX 570")
        self.assertIn("0 of 49 layers", result["fit_note"])

    def test_the_other_line_of_the_log_is_used_too(self):
        run = pathlib.Path(tempfile.mkdtemp(prefix="report-fit-"))
        (run / "raw").mkdir()
        (run / "server-llama-vulkan-1.txt").write_text("loaded 3/49 layers\n", encoding="utf-8")
        result = report.build(run, "AMD Radeon RX 570")
        self.assertIn("3 of 49 layers", result["fit_note"])


if __name__ == "__main__":
    unittest.main()
