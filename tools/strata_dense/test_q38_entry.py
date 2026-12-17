import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

from .__main__ import main


class Q38Entry(unittest.TestCase):
    def setUp(self):
        self.child = self.enterContext(patch("subprocess.run"))
        self.child.return_value.returncode = 0
        header = self.enterContext(patch("tools.strata_dense.model._Header"))
        header.return_value.metadata = {"qwen35.block_count": 33, "qwen35.nextn_predict_layers": 1}
        self.base = ["weights.gguf", "--prompt-ids", "1,2", "--q38-engine", "q38.exe"]
        self.vector = ["--control-vector-scaled", r"C:\a b.gguf:-0.5"]
        self.layers = ["--control-vector-layer-range", "1", "32"]

    def test_fresh_process_and_exact_arguments(self):
        for mode in ("project", "add"):
            flags = self.vector + self.layers + ["--cvec-mode", mode]
            self.assertEqual(main(self.base + flags), 0)
            self.assertEqual(self.child.call_args.args[0][1:], ["--model", "weights.gguf", "--ctx-size", "512",
                "--tokens", "1,2", "--n", "32"] + flags)
        self.assertEqual(self.child.call_count, 2)

    def test_reject_unwired_or_invalid(self):
        for args in [self.base[:-2] + ["--library", "dense.dll"] + self.vector,
                     self.base + self.layers, self.base + ["--cvec-mode", "add"],
                     self.base + ["--control-vector-scaled", "a:nan"],
                     *[self.base + self.vector + self.layers[:1] + pair for pair in
                       (["0", "1"], ["2", "1"], ["32", "33"])]]:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args)
        self.child.assert_not_called()

    def test_single_layer_and_child_failure(self):
        self.child.return_value.returncode = 7
        self.assertEqual(main(self.base + self.vector + self.layers[:1] + ["32", "32"]), 7)
