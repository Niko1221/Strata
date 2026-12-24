import unittest

from serve import glm54_kind


class Glm54Adapter(unittest.TestCase):
    def test_identification_requires_explicit_family_arch_or_program(self):
        for cfg in ({"family": "glm54"}, {"arch": "glm-loop"},
                    {"exe": r"C:\strata\strata-glm54.exe"}, {"exe": "component:strata-glm54"}):
            self.assertTrue(glm54_kind.is_glm54(cfg))
        self.assertFalse(glm54_kind.is_glm54({"exe": "strata-universal", "args": ["--model", "glm4.gguf"]}))

    def test_server_supplies_serve_once(self):
        args = ["--model", "shard.gguf", "--ctx", "128", "--ngram-table", "table.gguf"]
        cfg = {"family": "glm54", "args": ["--serve", *args]}
        self.assertEqual(glm54_kind.engine_args(cfg), args)
        self.assertEqual(cfg["args"][0], "--serve")

    def test_greedy_protocol_includes_zero_and_sorted_stops(self):
        self.assertEqual(glm54_kind.sampling_keys({"temperature": 0, "seed": 0}, {12, 5}),
                         " temp=0 seed=0 stop=5,12")
        for value in (True, "0\nQUIT", float("nan")):
            with self.assertRaises(ValueError):
                glm54_kind.sampling_keys({"temperature": value})
