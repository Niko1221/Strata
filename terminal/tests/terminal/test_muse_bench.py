import unittest

from strata_cli.muse_bench import parse_result


class MuseBenchTests(unittest.TestCase):
    sample = "READY 128 stop\nT 27\nT 157938\nT 1165\nT 82\nDONE 4 2 1594.4 2179.9 length\n"

    def test_three_steps_after_prefill(self):
        result = parse_result(self.sample)
        self.assertEqual(result["tokens"], [27, 157938, 1165, 82])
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
