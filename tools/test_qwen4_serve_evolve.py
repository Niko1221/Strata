"""Check GPU selection and native GEN framing without a GPU."""

from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evolution import qwen4_serve_evolve as search  # noqa: E402


class ServeTest(unittest.TestCase):
    def evaluate(self, done, *tokens):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                search.os.environ,
                TEMP=tmp,
                CUDA_VISIBLE_DEVICES="0",
                CUDA_DEVICE_ORDER="FASTEST_FIRST",
            ),
            patch.object(search.subprocess, "Popen") as spawn,
        ):
            proc = spawn.return_value
            proc.stdin = StringIO()
            proc.stdout = StringIO("READY\n" + "".join(f"T {t}\n" for t in tokens) + done + "\n")
            proc.poll.return_value = 0
            result = search.eval_serve_genome(
                search.ServeGenome(gpu_order="1,0"),
                Path("engine"),
                Path("pack"),
                Path("model"),
                Path("table"),
                Path("profile"),
                None,
                "42,0,17",
                3,
                2,
                8192,
                5,
            )
            self.assertEqual(search.os.environ["CUDA_VISIBLE_DEVICES"], "0")
            return result, proc.stdin.getvalue(), spawn.call_args.kwargs["env"]

    def test_send_exact_ids_and_pin_before_spawn(self):
        result, sent, env = self.evaluate("DONE 2 3 2.0 8.0 length 0 0 0", 7, 8)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.generated_ids, [7, 8])
        self.assertEqual(sent, "GEN 2 42,0,17\nQUIT\n")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,0")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_do_not_rank_invalid_measurements(self):
        for done in (
            "DONE 2 4 2.0 8.0 length 0 0 0",
            "DONE 1 3 2.0 8.0 stop 0 0 0",
            "DONE 2 3 2.0 8.0 cancel 0 0 0",
            "DONE 2 3 2.0 8.0 length 0 0 2",
            "DONE 2 3 nan 8.0 length 0 0 0",
        ):
            with self.subTest(done=done):
                result, _, _ = self.evaluate(done, 7, 8)
                self.assertFalse(result.ok)
                self.assertEqual(result.fitness, 0)
                self.assertTrue(result.error)
