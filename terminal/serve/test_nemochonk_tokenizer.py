"""NemoChonk-Nano-95B-A7B's tokenizer (tools/nemochonk_tokenizer.py + strata_tokenizer's `nemochonk` pre-tokenizer) against the ground truth.

The ground truth is mistral_common's Tekken v15 encoder, which is tiktoken over the model's own `tekken.json` ranks (ids = 1000 + rank, the 1000 control tokens first) with the file's `config.pattern`:
this test builds exactly that with tiktoken and compares id for id.  The real files are not in the repository (33 MB + 22 MB): the test looks for them in $NEMOCHONK_TOKENIZER_DIR (the pack's
tokenizer/ folder: tokenizer.json) and $NEMOCHONK_TEKKEN (the model's tekken.json), then in the lane's data folder, and is SKIPPED when they are absent.  The tests that need no file run always.
(The one-off proof against mistral_common 1.13.1 itself, 5,457 strings / 2,259,778 tokens, 0 mismatches, is in notes-nc-control.md.)
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import nemochonk_tokenizer as NT
import strata_tokenizer as ST

LANE = Path("C:/strata-lanes/nc-control-data")


def _find(env, *candidates):
    for c in ([os.environ.get(env)] if os.environ.get(env) else []) + [str(x) for x in candidates]:
        p = Path(c)
        if p.is_file():
            return p
    return None


HF_JSON = _find("NEMOCHONK_TOKENIZER_JSON", LANE / "hfmeta/hf/tokenizer/tokenizer.json")
TEKKEN = _find("NEMOCHONK_TEKKEN", LANE / "orig/tekken.json")
TEMPLATE = TERMINAL / "tests" / "data" / "nemochonk" / "chat_template.jinja"
GOLDEN = TERMINAL / "tests" / "data" / "nemochonk" / "mistral_common_render.json"

CORPUS = [
    'a": "b", "c": 12345678901234567890, "d": [1,2,3], "e": {"f": null}',
    '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]',
    "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 1,234,567.89 3.14159 0xdeadbeef 007",
    "x = 1234567\ny = 12\nz=99999", "def f(x):\n\treturn x  # comment\n    \n   \n\n\n  indented\n", "\n    \n", "\r\n\r\n", "a\r\nb\rc\n", "   ", " ", "\t\t\t", "a  b   c    d",
    " leading", "trailing ", "x\n\n\ny", " * item\n * item2\n", ' "quoted" (paren) +plus -minus /slash \\back', "path/to/file.py:12: error: foo", "a/b//c///d",
    "http://example.com/a?b=c&d=e#f", "foo.bar(baz)[0]->qux", "Hello, world! How are you? I'm fine; thanks. It's 5 o'clock; don't.", "can't won't shouldn't I've we'll they're",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002\u201c\u5f15\u7528\u201d\u2014\u2014\u7834\u6298\u53f7\u2026\u2026", "\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8\u3067\u3059\u3002\u30ab\u30bf\u30ab\u30ca\u3068\u3072\u3089\u304c\u306a\u3002",
    "\ud55c\uad6d\uc5b4 \ud14c\uc2a4\ud2b8 \ubb38\uc7a5\uc785\ub2c8\ub2e4.", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u042d\u0442\u043e \u0442\u0435\u0441\u0442.", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "\u0939\u093f\u0928\u094d\u0926\u0940 \u092a\u0930\u0940\u0915\u094d\u0937\u0923", "caf\u00e9 na\u00efve \u00fcber \u00dfstra\u00dfe", "e\u0301 a\u0308 combining marks \u0301\u0308", "\u00a0nbsp\u3000ideographic space\u2003em space",
    "emoji \U0001f600\U0001f680\U0001f469\u200d\U0001f4bb \u2764\ufe0f \U0001f1fa\U0001f1f8 \u2728", "\u2500\u2502\u250c\u2510 box \u2192 \u2190 \u2211 \u221e", "CamelCaseWord snake_case_word SCREAMING_CASE HTTPServer XMLHttpRequest",
    "\x00\x01\x02 control \x7f \x1b[31mred\x1b[0m", "tab\tseparated\tvalues\n1\t2\t3", "```python\nprint('hi')\n```\n\n- a\n- b\n\n# Title\n\n> quote\n", "<div class=\"x\">&amp; &lt;tag&gt;</div>",
    "[INST] literal [/INST] [TOOL_CALLS] [THINK] [/THINK] </s> <s> [ARGS]{\"a\": 1}", "SELECT * FROM t WHERE id IN (1,2,3) AND name = 'x';", "std::vector<int> v{1, 2, 3}; auto x = v[0] * 2;",
]


def _more_texts():
    """Real source text too: slices of this repository's own files (code, markdown, JSON)."""
    out = []
    here = TERMINAL
    for rel in ("serve/frontend.py", "serve/server.py", "tools/strata_tokenizer.py", "setup.py", "../README.md", "data/hy4-sources.json"):
        p = here / rel
        if p.is_file():
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            for k in range(0, min(len(lines), 6000), 61):
                out.append("\n".join(lines[k:k + 61]))
    return out


def tiktoken_reference():
    import tiktoken
    d = json.loads(TEKKEN.read_text(encoding="utf-8"))
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in d["vocab"]}
    enc = tiktoken.Encoding("tekken-v15-test", pat_str=d["config"]["pattern"], mergeable_ranks=ranks, special_tokens={})
    offset = d["config"]["default_num_special_tokens"]
    return lambda s: [offset + r for r in enc.encode_ordinary(s)]


@unittest.skipUnless(HF_JSON and TEKKEN, "the pack's tokenizer.json / the model's tekken.json are not here (set NEMOCHONK_TOKENIZER_JSON, NEMOCHONK_TEKKEN)")
class TokenizerAgainstTekkenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import tiktoken  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("tiktoken is not installed")
        cls.tok = NT.load_hf(HF_JSON)
        cls.ref = staticmethod(tiktoken_reference())

    def test_the_pattern_is_the_files_own(self):
        d = json.loads(TEKKEN.read_text(encoding="utf-8"))
        self.assertEqual(ST.NEMOCHONK_PATTERN, d["config"]["pattern"])
        hf = json.loads(HF_JSON.read_text(encoding="utf-8"))
        NT._check_pre(hf)

    def test_ids_equal_the_reference_over_the_corpus(self):
        bad = []
        for s in CORPUS + _more_texts():
            if self.tok.encode(s, parse_special=False) != self.ref(s):
                bad.append(s[:60])
        self.assertEqual(bad, [])

    def test_numbers_are_cut_in_threes_from_the_right_and_a_colon_space_is_one_token(self):
        self.assertEqual(self.tok.encode("1234567", parse_special=False), self.ref("1234567"))
        self.assertEqual(len(self.tok.encode('": "', parse_special=False)), len(self.ref('": "')))
        self.assertEqual(self.tok.encode(" (", parse_special=False), self.ref(" ("))

    def test_decode_round_trips(self):
        for s in CORPUS:
            self.assertEqual(self.tok.decode(self.tok.encode(s, parse_special=False)), s)

    def test_control_texts_are_text_unless_parse_special(self):
        text = "[INST]hi[/INST]"
        plain = self.tok.encode(text, parse_special=False)
        self.assertTrue(all(i >= 1000 for i in plain))
        self.assertEqual(plain, self.ref(text))
        spec = self.tok.encode(text, parse_special=True)
        self.assertEqual((spec[0], spec[-1]), (3, 4))

    def test_the_rendered_templates_ids_are_mistral_commons(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        codec = NT.ChatCodec(TEMPLATE.read_text(encoding="utf-8"), self.tok)
        for name, case in golden.items():
            if name == "effort_none":
                continue
            text = codec.render(case["messages"], case["tools"], reasoning_effort=case["effort"])
            self.assertEqual(text, case["text"], name)
            self.assertEqual(codec.encode(text), case["tokens"], name)

    def test_tools_and_schema_prompts_have_mistral_commons_ids(self):
        from serve import frontend
        from serve.structured import format_schema
        golden = json.loads((TERMINAL / "tests" / "data" / "nemochonk" / "mistral_common_render2.json").read_text(encoding="utf-8"))
        frontend.use_family("nemochonk")
        try:
            tpl = frontend.ChatTemplate(TEMPLATE)
            for name, case in golden.items():
                kw = {"reasoning_effort": case["effort"]}
                if case["response_format"]:
                    kw["json_schema"] = format_schema(case["response_format"])
                tools = [t["function"] for t in case["tools"]] if case["tools"] else None          # as serve's front end unwraps them
                text = tpl.render(case["messages"], tools=tools, **kw)
                self.assertEqual(self.tok.encode(text, parse_special=True), case["tokens"], name)
        finally:
            frontend.use_family(None)

    def test_the_directory_serve_reads_gives_the_same_tokenizer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            cfg = NT.convert_files(HF_JSON, TEMPLATE, td)
            self.assertEqual((cfg["pre"], cfg["vocab_size"], cfg["special_ids"]), ("nemochonk", 262144, {"bos": 1, "eos": 2, "pad": 11}))
            types = json.loads((Path(td) / "token_type.json").read_text())
            self.assertEqual((types[1], types[2], types[34], types[35], types[20]), (3, 3, 3, 3, 1))     # <SPECIAL_20> is a plain placeholder
            tok2 = NT.load_dir(td)
            for s in CORPUS[:12]:
                self.assertEqual(tok2.encode(s, parse_special=False), self.tok.encode(s, parse_special=False))
            # a message that spells a placeholder keeps it as text
            self.assertTrue(all(i >= 1000 for i in tok2.encode("<SPECIAL_20>", parse_special=True)))
            # never over the pack's own Hugging Face file
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pack:
                (Path(pack) / "tokenizer.json").write_text(HF_JSON.read_text(encoding="utf-8"), encoding="utf-8")
                with self.assertRaises(NT.NotNemochonkTokenizer):
                    NT.convert_files(HF_JSON, TEMPLATE, pack)


class PatternTest(unittest.TestCase):
    """No file needed: the splitting rule itself."""

    def setUp(self):
        import regex
        self.pieces = lambda s: regex.compile(ST.NEMOCHONK_PATTERN).findall(s)

    def test_digits_in_groups_of_three_from_the_right(self):
        self.assertEqual(self.pieces("1234567"), ["1", "234", "567"])
        self.assertEqual(self.pieces("12"), ["12"])
        self.assertEqual(self.pieces("a 12345"), ["a", " ", "12", "345"])

    def test_no_contraction_arm(self):
        self.assertEqual(self.pieces("don't"), ["don", "'t"])        # `'t` is punctuation + letters, as in o200k without its contraction arm

    def test_a_leading_space_attaches_to_a_punctuation_run(self):
        self.assertEqual(self.pieces(' "x'), [' "', "x"])
        self.assertEqual(self.pieces("a: b"), ["a", ":", " b"])

    def test_pre_tokenizer_names(self):
        self.assertEqual(ST.pre_tokenizer_kind("nemochonk"), "nemochonk")
        self.assertEqual(ST.pre_tokenizer_kind("tekken-num3"), "tekken")
        tok = ST.Tokenizer(["a"], [], None, "tekken-num3")
        self.assertEqual(tok._split("12345"), ["12", "345"])
        with self.assertRaises(ST.UnknownPreTokenizer):
            ST.Tokenizer(["a"], [], None, "tekken-unknown")


class ConvertTest(unittest.TestCase):
    def tiny(self):
        b2u = ST.bytes_to_unicode()
        added = [{"id": i, "content": (fam_text(i)), "special": True} for i in range(1000)]
        vocab = {a["content"]: a["id"] for a in added}
        for b in range(256):
            vocab[b2u[b]] = 1000 + b
        vocab["ab"] = 1256
        return {"added_tokens": added, "normalizer": None,
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": ST.NEMOCHONK_PATTERN}, "behavior": "Isolated", "invert": False},
                                                                        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
                "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]], "ignore_merges": False, "byte_fallback": False}}

    def test_convert_writes_the_directory_and_refuses_another_rule(self):
        hf = self.tiny()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            cfg = NT.convert(hf, "{{ bos_token }}", td)
            self.assertEqual(cfg["pre"], "nemochonk")
            tok = NT.load_dir(td)
            self.assertEqual(tok.encode("[INST]ab[/INST]", parse_special=True), [3, 1256, 4])
            self.assertEqual(tok.encode("[INST]", parse_special=False)[0], 1000 + ord("["))
            self.assertEqual(tok.decode([3, 1256, 4]), "[INST]ab[/INST]")
        bad = self.tiny()
        bad["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ST.QWEN35_PATTERN
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.assertRaises(NT.NotNemochonkTokenizer):
            NT.convert(bad, "x", td)
        bad = self.tiny()
        bad["model"]["ignore_merges"] = True
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.assertRaises(NT.NotNemochonkTokenizer):
            NT.convert(bad, "x", td)


def fam_text(i):
    from strata_control import nemochonk_family as fam
    return fam.TOKEN_TEXTS.get(i, "<unk>" if i == 0 else f"<SPECIAL_{i}>")


if __name__ == "__main__":
    unittest.main()
