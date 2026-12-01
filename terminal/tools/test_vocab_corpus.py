"""Tests for tools/vocab_corpus.py and the shipped draft_vocab_en_code.bin (LEADS.md Part X X17, KhaledElzarw b81206d6b9, MIT).

    python -m unittest tools.test_vocab_corpus -v
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import vocab_corpus as VC  # noqa: E402


def ids(name: str) -> array:
    a = array("i")
    a.frombytes((ROOT / "data" / name).read_bytes())
    return a


class ShippedList(unittest.TestCase):
    def test_en_code_list_extends_the_english_one(self):
        en, code = ids("draft_vocab_en.bin"), ids("draft_vocab_en_code.bin")
        self.assertEqual(len(code), 55034)
        self.assertEqual(len(set(code)), len(code))                  # no id twice
        self.assertGreaterEqual(min(code), 0)
        self.assertEqual(max(code), max(en))                          # the same vocabulary (Qwen3.8-Flash-Next, 248,320 ids)
        self.assertEqual(list(code[:len(en)]), list(en))              # the base keeps its order, the added ids follow
        self.assertEqual(list(code[len(en):]), sorted(code[len(en):]))


class Corpus(unittest.TestCase):
    def repo(self, tmp: Path) -> Path:
        r = tmp / "repo"
        (r / "src").mkdir(parents=True)
        (r / "src" / "a.cpp").write_text("int main() { return compute_the_answer(42) + other_function(); }\n" * 40, encoding="utf-8")
        (r / "src" / "b.py").write_text("def handler(request):\n    return request.get('payload_value', None)\n" * 40, encoding="utf-8")
        (r / "README.md").write_text("# Title\nA readable sentence about the project and how to build it.\n" * 20, encoding="utf-8")
        (r / "src" / "cjk.py").write_text("# 你好世界\n" * 50, encoding="utf-8")   # not mostly ASCII: left out
        env = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "-C", str(r), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(r)] + env + ["commit", "-q", "-m", "init"], check=True)
        return r

    def test_build_writes_the_files_and_holds_out_half_the_turns(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            repo = self.repo(tmp)
            turns = tmp / "turns.jsonl"
            rows = [{"content": f"turn {i} says hello", "tool_calls": [{"name": "Read", "input": {"file_path": f"/x/{i}.py"}}]} for i in range(10)]
            turns.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            names = VC.build(repo, tmp / "out", turns, scale=0.01, verbose=False)
            for n in ("repo_cpp.txt", "repo_py.txt", "repo_docs.txt", "tool_calls.txt", "turns_train.txt", "git_diffs.txt", "py_stdlib.txt"):
                self.assertIn(n, names)
                self.assertTrue((tmp / "out" / "corpus" / n).is_file())
            self.assertIn("compute_the_answer", (tmp / "out" / "corpus" / "repo_cpp.txt").read_text(encoding="utf-8"))
            self.assertNotIn("你", (tmp / "out" / "corpus" / "repo_py.txt").read_text(encoding="utf-8"))
            train = (tmp / "out" / "corpus" / "turns_train.txt").read_text(encoding="utf-8")
            held = (tmp / "out" / "turns_heldout.txt").read_text(encoding="utf-8")
            self.assertIn("turn 0 says", train)
            self.assertNotIn("turn 9 says", train)
            self.assertIn("turn 9 says", held)
            self.assertNotIn("turn 0 says", held)

    def test_tool_calls_are_json_and_deterministic(self):
        pool = ["src/a.py", "include/b.hpp", "README.md"]
        lines = ["    return compute(value) + 1", "def handler(request):", "int main() { return 0; }"]
        a = VC.tool_call_lines(random.Random(7), pool, lines, 200)
        b = VC.tool_call_lines(random.Random(7), pool, lines, 200)
        self.assertEqual(a, b)
        calls = 0
        for s in a:
            if s.startswith("<tool_call>"):
                json.loads(s[len("<tool_call>\n"):-len("\n</tool_call>")])
                calls += 1
            elif s.startswith("{"):
                json.loads(s)
                calls += 1
        self.assertEqual(calls, 200)

    def test_turn_text_collects_reasoning_content_and_calls(self):
        t = VC.turn_text({"reasoning": "think", "content": "say", "tool_calls": [{"name": "Bash"}, "raw"]})
        self.assertEqual(t.split("\n")[:2], ["think", "say"])
        self.assertIn('"Bash"', t)
        self.assertTrue(t.endswith("raw"))


if __name__ == "__main__":
    unittest.main()
