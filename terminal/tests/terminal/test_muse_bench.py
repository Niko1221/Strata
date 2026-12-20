import unittest

from strata_cli.muse_bench import parse_result


class MuseBenchTests(unittest.TestCase):
    sample = "READY 128 stop\nT 27\nT 157938\nT 1165\nT 82\nDONE 4 2 1594.4 2179.9 length\n"

    def test_three_steps_after_prefill(self):
        result = parse_result(self.sample)
        self.assertEqual(result["tokens"], [27, 157938, 1165, 82])
        self.assertEqual(result["prefill_tps"], round(2000 / 1594.4, 4))
        self.assertEqual(result["decode_tps"], round(3000 / 2179.9, 4))

    def test_invalid_runs(self):
        for bad in ("", self.sample.replace("T 82", ""), self.sample.replace("length", "cancel"),
                    self.sample.replace("2179.9", "0"), self.sample + "ERR test"):
            with self.assertRaises(ValueError):
                parse_result(bad)

    def test_completion_stops_at_eos(self):
        from strata_cli.muse_bench import completion
        from unittest.mock import Mock
        tokenizer = Mock()
        tokenizer.decode.return_value = 'text'
        result = completion(self.sample.replace('length', 'stop'), tokenizer, 2)
        self.assertEqual(result['text'], 'text')
        tokenizer.decode.assert_called_once_with([27, 157938, 1165])
        with self.assertRaises(ValueError):
            completion(self.sample.replace('length', 'cancel'), tokenizer, 2)

    def test_auto_pair_and_explicit_override(self):
        import argparse
        from unittest.mock import patch
        from strata_cli.muse_bench import configure, gpu_flags
        parser = configure(argparse.ArgumentParser())
        base = ["--engine", __file__, "--model-path", __file__]
        with patch("strata_cli.muse_bench.subprocess.run") as run:
            run.return_value.stdout = "device 0: RTX 3080\ndevice 1: RTX 5060 Ti\n"
            run.return_value.stderr = ""
            self.assertEqual(gpu_flags(parser.parse_args(base)), ["--gpus", "0,1"])
            self.assertEqual(gpu_flags(parser.parse_args(base + ["--device", "1"])), ["--device", "1"])
            run.assert_called_once()

    def test_vram_only_scope(self):
        import argparse
        import os
        from unittest.mock import patch
        from strata_cli.muse_bench import configure, run
        parser = configure(argparse.ArgumentParser())
        args = parser.parse_args(["--engine", __file__, "--model-path", __file__, "--device", "1"])
        for setting, strict in (("1", True), ("0", False), ("", False)):
            with patch.dict(os.environ, {"STRATA_MUSE_VRAM_ONLY": setting}), \
                    patch("strata_cli.muse_bench.subprocess.run") as proc:
                proc.return_value.stdout = self.sample
                self.assertEqual(run(args), 0)
                command = proc.call_args.args[0]
                self.assertEqual("--vram-only" in command, strict)
                self.assertEqual("--ram-budget-mib" in command, not strict)
