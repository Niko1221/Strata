import unittest

from strata_cli.muse_bench import parse_result


class MuseBenchTests(unittest.TestCase):
    sample = "READY 128 stop\nT 27\nT 157938\nT 1165\nT 82\nDONE 4 2 1594.4 2179.9 length\n"

    def test_three_steps_after_prefill(self):
        result = parse_result(self.sample)
        self.assertEqual(result["tokens"], [27, 157938, 1165, 82])
        self.assertEqual(result["prefill_tps"], round(2000 / 1594.4, 4))
        self.assertEqual(result["decode_tps"], round(3000 / 2179.9, 4))

    def test_julietta_draft_validated_before_launch_and_forwarded_only_on_request(self):
        import argparse
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from strata_cli import muse_bench as bench
        parser = bench.configure(argparse.ArgumentParser())
        base = ["--engine", __file__, "--model-path", __file__, "--device", "1"]
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"STRATA_MUSE_JULIETTA_DRAFT": "configured-only"}), \
                patch.object(bench.subprocess, "run") as proc:
            os.environ.pop("STRATA_MUSE_FULL_LOGITS", None)
            sidecar = Path(tmp) / "下書き draft.bin"
            argv = base + ["--julietta-draft", str(sidecar)]
            with self.assertRaisesRegex(ValueError, "only be combined on Q8_0"):
                bench.prepare_target(parser.parse_args(argv + ["--julietta-layer0", "layer0.mgjt"]))
            self.assertIsNone(parser.parse_args(base).julietta_draft)
            self.assertEqual(bench._run(parser.parse_args(argv)), 1)  # missing file
            for data in (b"MGDRAFT1", b"MGJT0001" + bytes(134276)):
                sidecar.write_bytes(data)
                self.assertEqual(bench._run(parser.parse_args(argv)), 1)
            sidecar.write_bytes(b"MGDRAFT1" + bytes(134276))  # only the engine checks weights
            with patch.dict(os.environ, {"STRATA_MUSE_FULL_LOGITS": "1"}):
                self.assertEqual(bench._run(parser.parse_args(argv)), 1)
            self.assertEqual(bench._run(parser.parse_args(argv + ["--device", "-1"])), 1)
            proc.assert_not_called()
            proc.return_value.stdout = self.sample
            self.assertEqual(bench._run(parser.parse_args(argv)), 0)
            cmd = proc.call_args.args[0]
            self.assertIn("--serve", cmd)
            self.assertNotIn("--julietta-layer0", cmd)
            self.assertEqual(cmd[cmd.index("--julietta-draft") + 1], str(sidecar.resolve()))
            self.assertEqual(proc.call_args.kwargs["input"], "GEN 4 temperature=0 15,198\n")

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
            # This option forwarding test must not compete with a real resident
            # engine for the global Windows launch mutex. Verify delegation.
            with patch.dict(os.environ, {"STRATA_MUSE_VRAM_ONLY": setting}), \
                    patch("strata_cli.muse_io_guard.guarded_run", side_effect=lambda call, a: call(a)) as guard, \
                    patch("strata_cli.muse_bench.subprocess.run") as proc:
                proc.return_value.stdout = self.sample
                self.assertEqual(run(args), 0)
                guard.assert_called_once()
                command = proc.call_args.args[0]
                self.assertEqual("--vram-only" in command, strict)
                self.assertEqual("--ram-budget-mib" in command, not strict)
