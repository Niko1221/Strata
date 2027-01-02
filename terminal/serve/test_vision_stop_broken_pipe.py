"""Vision.close() stops the encoder and then closes its pipes.  A reader that has already gone leaves a broken
pipe, and closing it raised OSError out of a stop that had otherwise succeeded.  A stop is not a failure.

    python -m serve.test_vision_stop_broken_pipe
"""
import unittest
from unittest import mock

import serve.server as server

CFG = {"exe": "strata-vision", "mmproj": "mmproj.gguf", "model": "model.gguf", "gpu": False}  # no reader starts: lazy


class StopWithABrokenPipe(unittest.TestCase):
    def reader(self):
        v = server.Vision(CFG, lazy=True)         # no process: the test gives it one
        self.addCleanup(v.shutdown)
        proc = mock.Mock()
        pipe = mock.Mock()
        pipe.close.side_effect = OSError(22, "Invalid argument")   # the reader died first (PR #1862's report)
        proc.stdin, proc.stdout = pipe, mock.Mock()
        proc.wait.return_value = 0
        v.proc, v.stopped = proc, False
        return v, proc

    def test_a_broken_pipe_does_not_fail_the_stop(self):
        v, proc = self.reader()
        v.close()                                  # no OSError
        self.assertIsNone(v.proc)
        self.assertTrue(v.stopped)
        proc.stdin.close.assert_called_once()      # the other pipe is still closed
        proc.stdout.close.assert_called_once()

    def test_a_healthy_stop_is_unchanged(self):
        v = server.Vision(CFG, lazy=True)
        self.addCleanup(v.shutdown)
        proc = mock.Mock()
        proc.wait.return_value = 0
        v.proc, v.stopped = proc, False
        v.close()
        self.assertIsNone(v.proc)
        self.assertTrue(v.stopped)
        proc.stdin.close.assert_called_once()
        proc.stdout.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
