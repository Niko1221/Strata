"""tools/bench/bench_inkling_vs_llama.py: the harness that measures Strata against llama.cpp."""
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
import bench_inkling_vs_llama as bench  # noqa: E402


class StripFlag(unittest.TestCase):
    def test_the_flag_and_its_value_go(self):
        self.assertEqual(bench.strip_flag(["--draft", "dflash2", "--native", "m.gguf"], "--draft"),
                         ["--native", "m.gguf"])

    def test_a_flag_without_a_value_goes_alone(self):
        self.assertEqual(bench.strip_flag(["--draft", "--native", "m.gguf"], "--draft"), ["--native", "m.gguf"])

    def test_a_flag_that_is_not_there_changes_nothing(self):
        self.assertEqual(bench.strip_flag(["--native", "m.gguf"], "--draft"), ["--native", "m.gguf"])


class Keys(unittest.TestCase):
    def test_none_means_no_key(self):
        self.assertEqual(bench.key_of("none"), "")
        self.assertEqual(bench.key_of(" None "), "")

    def test_a_key_is_kept(self):
        self.assertEqual(bench.key_of(" secret "), "secret")

    def test_no_key_is_no_key(self):
        self.assertEqual(bench.key_of(""), "")
        self.assertEqual(bench.key_of(None), "")


class RocmUsed(unittest.TestCase):
    def test_the_csv_column_in_bytes(self):
        text = ('device,VRAM Total Memory (B),VRAM Total Used Memory (B),VRAM Free Memory (B)\n'
                '0,4294967296,1073741824,3221225472\n')
        self.assertEqual(bench.rocm_used_mib(text), 1024)

    def test_a_csv_without_the_column_is_nothing(self):
        self.assertIsNone(bench.rocm_used_mib("device,temperature\n0,42\n"))


class Vram(unittest.TestCase):
    def test_the_amdgpu_counter_is_bytes(self):
        """The driver's own counter is in bytes; the number that comes out is MiB (a 4 GB card reads under 4096)."""
        used, source = bench.vram_used_mib()
        if source == "amdgpu sysfs":
            self.assertLess(used, 1024 * 1024)
        else:
            self.assertIn(source, ("rocm-smi", "nvidia-smi", ""))


class ConfigOverride(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="bench-inkling-")
        self.machine = {"strata_cfg": self._write({
            "exe": "/engines/strata-inkling",
            "args": ["--native", "/models/m.gguf", "--max-context", "32768"],
            "user_args": ["--draft", "dflash2"],
            "drafting": "auto",
            "port": 8080,
        })}

    def _write(self, config):
        path = os.path.join(self.out, "run.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(config, stream)
        return path

    def _config(self, arm):
        server = bench.Server(self.machine, arm, pathlib.Path(self.out), 8191)
        return server.strata_config()

    def test_the_override_is_put_in_the_config(self):
        config = self._config({"name": "a", "kind": "strata", "config_override": {"drafting": "off"}})
        self.assertEqual(config["drafting"], "off")

    def test_remove_args_takes_the_option_out_of_args_and_user_args(self):
        config = self._config({"name": "a", "kind": "strata",
                               "config_override": {"drafting": "off", "remove_args": ["--draft"]}})
        self.assertNotIn("--draft", config["args"])
        self.assertNotIn("--draft", config["user_args"])
        self.assertIn("--native", config["args"])

    def test_the_port_and_the_log_are_the_bench_ones(self):
        config = self._config({"name": "a", "kind": "strata"})
        self.assertEqual(config["port"], 8191)
        self.assertTrue(config["log"].endswith("engine-a.txt"))

    def test_the_rest_of_the_config_is_untouched(self):
        config = self._config({"name": "a", "kind": "strata"})
        self.assertEqual(config["args"], ["--native", "/models/m.gguf", "--max-context", "32768"])
        self.assertEqual(config["drafting"], "auto")


class SameModel(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="bench-inkling-")
        self.gguf = os.path.join(self.out, "m.gguf")
        open(self.gguf, "w", encoding="utf-8").close()
        self.cfg = os.path.join(self.out, "run.json")
        with open(self.cfg, "w", encoding="utf-8") as stream:
            json.dump({"args": ["--native", self.gguf]}, stream)

    def _machine(self, model=None):
        machine = {"strata_cfg": self.cfg}
        if model is not None:
            machine["gguf"] = model
        return machine

    def test_the_file_the_engine_reads_is_the_one_every_arm_uses(self):
        machine = self._machine()
        notes = bench.check_same_model(machine, [{"name": "strata", "kind": "strata"}])
        self.assertEqual(machine["gguf"], self.gguf)
        self.assertEqual(notes[0]["model"], self.gguf)

    def test_the_same_file_passes(self):
        notes = bench.check_same_model(self._machine(self.gguf), [{"name": "strata", "kind": "strata"}])
        self.assertTrue(notes[0]["same_file"])

    def test_another_file_is_refused(self):
        other = os.path.join(self.out, "other.gguf")
        open(other, "w", encoding="utf-8").close()
        with self.assertRaises(SystemExit):
            bench.check_same_model(self._machine(other), [{"name": "strata", "kind": "strata"}])

    def test_another_file_may_be_allowed_on_purpose(self):
        other = os.path.join(self.out, "other.gguf")
        open(other, "w", encoding="utf-8").close()
        machine = self._machine(other)
        machine["allow_different_model"] = True
        notes = bench.check_same_model(machine, [{"name": "strata", "kind": "strata"}])
        self.assertFalse(notes[0]["same_file"])

    def test_a_model_file_that_is_not_there_is_refused(self):
        machine = self._machine()
        with open(self.cfg, "w", encoding="utf-8") as stream:
            json.dump({"args": ["--native", os.path.join(self.out, "gone.gguf")]}, stream)
        with self.assertRaises(SystemExit):
            bench.check_same_model(machine, [{"name": "strata", "kind": "strata"}])

    def test_another_context_is_refused(self):
        with open(self.cfg, "w", encoding="utf-8") as stream:
            json.dump({"args": ["--native", self.gguf, "--max-context", "8192"]}, stream)
        machine = self._machine()
        machine["context"] = 32768
        with self.assertRaises(SystemExit):
            bench.check_same_model(machine, [{"name": "strata", "kind": "strata"}])

    def test_the_same_context_passes(self):
        with open(self.cfg, "w", encoding="utf-8") as stream:
            json.dump({"args": ["--native", self.gguf, "--max-context", "32768"]}, stream)
        machine = self._machine()
        machine["context"] = 32768
        notes = bench.check_same_model(machine, [{"name": "strata", "kind": "strata"}])
        self.assertEqual(notes[0]["context"], 32768)


class Prompts(unittest.TestCase):
    def test_the_prompt_text_is_the_same_for_every_arm_and_round(self):
        prompts = bench.Prompts()
        first = prompts.cell("4k", "c4k t0.0")
        again = prompts.cell("4k", "c4k t0.0")
        self.assertEqual(first, again)
        self.assertNotIn("strata", first[0][1])

    def test_the_short_cell_holds_the_shared_questions(self):
        questions = bench.Prompts().cell("short", "cshort t0.0")
        self.assertEqual([text for _, text in questions], list(bench.PROMPTS))

    def test_a_measured_ratio_keeps_the_prompt_the_same(self):
        prompts = bench.Prompts(1.4)
        self.assertTrue(prompts.calibrated)
        self.assertEqual(prompts.cell("4k", "c4k t0.0")[0][1], bench.Prompts(1.4).cell("4k", "c4k t0.0")[0][1])

    def test_the_ratio_of_an_earlier_run_is_read_back(self):
        out = tempfile.mkdtemp(prefix="bench-inkling-")
        self.assertIsNone(bench.saved_tokens_per_word(pathlib.Path(out)))
        with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as stream:
            json.dump({"tokens_per_word": 1.37}, stream)
        self.assertEqual(bench.saved_tokens_per_word(pathlib.Path(out)), 1.37)


class SharedPrompt(unittest.TestCase):
    """The prompt the arms read: the Strata server's own rendering, and the same text for llama.cpp."""

    def setUp(self):
        self.out = pathlib.Path(tempfile.mkdtemp(prefix="bench-inkling-"))
        self.tokenizer = self.out / "tokenizer"
        self.tokenizer.mkdir()
        (self.tokenizer / "chat_template.jinja").write_text(
            "{{ '<|message_user|>' }}{{ '<|content_text|>' }}{{ messages[0]['content'] }}"
            "{{ '<|end_message|>' }}{{ '<|message_model|><|content_text|>' }}", encoding="utf-8")
        self.cfg = self.out / "cfg.json"
        with open(self.cfg, "w", encoding="utf-8") as stream:
            json.dump({"tokenizer": str(self.tokenizer)}, stream)
        self.machine = {"strata_cfg": str(self.cfg)}

    def test_the_prompt_ends_with_the_visible_text_turn(self):
        rendered = bench.render_prompt(self.machine, "hello", False)
        self.assertTrue(rendered.endswith("<|message_model|><|content_text|>"))
        self.assertIn("hello", rendered)

    def test_the_prompt_is_the_same_for_every_arm(self):
        rendered = bench.render_prompt(self.machine, "hello", False)
        path, body = bench.arm_request({"kind": "llama"}, self.machine, "hello", 10, 0.0, 1, False, rendered)
        self.assertEqual(path, "/v1/completions")
        self.assertEqual(body["prompt"], rendered)
        path, body = bench.arm_request({"kind": "strata"}, self.machine, "hello", 10, 0.0, 1, False, rendered)
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["messages"][0]["content"], "hello")

    def test_the_llama_request_stops_at_the_end_of_the_turn(self):
        _, body = bench.arm_request({"kind": "llama"}, self.machine, "hello", 10, 0.0, 1, False)
        self.assertEqual(body["stop"], ["<|end_message|>"])
        self.assertEqual(body["max_tokens"], 10)
        self.assertEqual(body["seed"], 1)


class Requests(unittest.TestCase):
    """The request every arm gets: the same prompt, and the thinking level the Inkling template reads."""

    def test_thinking_off_is_the_template_s_word_none(self):
        body = bench.request_body("hello", 10, 0.0, 1, False)
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "none")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])

    def test_thinking_on_names_a_level(self):
        body = bench.request_body("hello", 10, 0.0, 1, True)
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "low")
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])

    def test_the_sampler_is_the_same_for_every_arm(self):
        body = bench.request_body("hello", 10, 0.0, 7, False)
        self.assertEqual(body["seed"], 7)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 10)
        self.assertTrue(body["stream"])


class Summary(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="bench-inkling-")
        raw = os.path.join(self.out, "raw")
        os.mkdir(raw)
        with open(os.path.join(raw, "strata.jsonl"), "w", encoding="utf-8") as stream:
            for round_index in range(2):
                stream.write(json.dumps({"arm": "strata", "round": round_index, "cell": "4k", "temp": 0.0,
                                         "status": "completed", "prompt_tps": 100.0, "decode_tps": 10.0,
                                         "ttft_s": 1.0, "first_answer_s": 1.2, "total_s": 12.0, "output_n": 100,
                                         "load_s": 30.0, "vram_peak_mib": 3900, "rss_peak_bytes": 2 ** 30,
                                         "sys_used_bytes": 3 * 2 ** 30}) + "\n")

    def test_the_tables_are_written(self):
        result = bench.summarize(pathlib.Path(self.out))
        self.assertEqual(len(result["summaries"]), 1)
        self.assertEqual(result["summaries"][0]["decode_tps"]["n"], 2)
        self.assertEqual(result["summaries"][0]["decode_tps"]["median"], 10.0)
        with open(os.path.join(self.out, "summary.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("| strata | 4k |", text)
        self.assertIn("3900", text)

    def test_the_run_s_context_stays_in_the_results(self):
        bench.summarize(pathlib.Path(self.out), {"gguf": "/models/m.gguf"},
                        {"baseline_sys_used_bytes": 1024, "notes": [{"arm": "strata"}]})
        with open(os.path.join(self.out, "results.json"), encoding="utf-8") as stream:
            saved = json.load(stream)
        self.assertEqual(saved["machine"]["gguf"], "/models/m.gguf")
        self.assertEqual(saved["baseline_sys_used_bytes"], 1024)
        with open(os.path.join(self.out, "summary.md"), encoding="utf-8") as stream:
            self.assertIn("/models/m.gguf", stream.read())

    def test_a_cut_off_request_is_counted_and_named(self):
        with open(os.path.join(self.out, "raw", "llama-cpu.jsonl"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"arm": "llama-cpu", "round": 0, "cell": "16k", "temp": 0.0,
                                     "status": "failed", "error": "TimeoutError: timed out",
                                     "prompt_tps": None, "decode_tps": None}) + "\n")
        result = bench.summarize(pathlib.Path(self.out))
        summary = next(one for one in result["summaries"] if one["arm"] == "llama-cpu")
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["decode_tps"]["n"], 0)
        self.assertIn("timed out", summary["failed_errors"][0])
        with open(os.path.join(self.out, "summary.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("| llama-cpu | 16k |", text)
        self.assertIn("timed out", text)


class Timeout(unittest.TestCase):
    """The request timeout: one request may not run forever, and the limit is the user's to set."""

    def test_the_default_is_an_hour(self):
        args = bench.build_parser().parse_args(["run", "--machine", "m.json", "--out", "out"])
        self.assertEqual(args.timeout, 3600.0)

    def test_the_limit_can_be_set(self):
        args = bench.build_parser().parse_args(["run", "--machine", "m.json", "--out", "out", "--timeout", "1800"])
        self.assertEqual(args.timeout, 1800.0)


if __name__ == "__main__":
    unittest.main()
