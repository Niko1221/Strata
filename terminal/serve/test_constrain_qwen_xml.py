"""CPU-only regression for the Control bare-call grammar and Qwen4 XML envelope.

Run in terminal package directory with llguidance:
    python -B -m unittest serve.test_constrain_qwen_xml -v
Optionally set STRATA_TEST_QWEN_TOKENIZER to the read-only local Qwen4 tokenizer
directory to repeat core checks against the actual artifact vocabulary.
"""
import base64
import collections
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import constrain as C
from serve import frontend as FE
from serve.server import ByteTokenizer, Service, StrataEngine

NAMES = ["read_file", "read_file_extra"]
TOOLS = [
    {"name": name, "description": "Read a synthetic fixture only.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"]}}
    for name in NAMES
]
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}},
          "required": ["n"], "additionalProperties": False}
FMT = {"type": "json_schema", "json_schema": {"name": "num", "strict": True,
                                              "schema": SCHEMA}}
CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>"
OPENER = "<tool_call>\n<function="
REASON = "Plan a synthetic read.</think>"


CAPTURED_PLAN = '**Plan:** Update `fee` to return 25 when cents ≥ 1000, else 0; update `invoice_total` to add fee to cents; preserve KEEP constants and signatures; then report example_total for 1750 cents as bare JSON (fee(1750)=25, invoice_total(1750,25)=1775). No scripts, no network.\n\nCalculation check: 1750 ≥ 1000 → fee = 25; 1750 + 25 = 1775. ✓ (1775 is the expected example_total.)\n\n**Act:** Two independent edits: two edits.\n\n**Act:** Two independent edits:\n\n\n'


class TagTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<tool_call>"]


def load_real_tokenizer(path):
    # Same asset load path as the normal (but here NOT launched) Control.
    from strata_tokenizer import Tokenizer
    path = Path(path)
    cfg = json.loads((path / "tokenizer.json").read_text("utf8"))
    data = json.loads((path / "vocab.json").read_text("utf8"))
    tokens = [None] * len(data)
    for t, i in data.items():
        tokens[i] = t
    types = json.loads((path / "token_type.json").read_text("utf8"))
    merges = [m for m in (path / "merges.txt").read_text("utf8").split("\n") if m]
    return Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35",
                     cfg.get("special_ids") or None, normalizer=cfg.get("normalizer"),
                     ignore_merges=cfg.get("ignore_merges"))


@unittest.skipUnless(C.available(), "llguidance not installed")
class Portable(unittest.TestCase):
    @classmethod
    def make_tokenizer(cls):
        return TagTokenizer()

    @classmethod
    def setUpClass(cls):
        cls.tok = cls.make_tokenizer()
        cls.stop = set(cls.tok.encode("<|im_end|>", parse_special=True)
                       + cls.tok.encode("<|endoftext|>", parse_special=True))
        cls.vocab = C.Vocab(cls.tok, cls.stop)

    def setUp(self):
        self.svc = SimpleNamespace(engine=SimpleNamespace(supports_mask=True), tok=self.tok,
                                   stop_ids=self.stop, family="qwen4", _llg_vocab=self.vocab,
                                   template=SimpleNamespace(source="<tool_call><function=NAME><parameter=NAME>"))

    def arm(self, fmt=None, *, enabled=True, enum=True, thinking=False, force=None,
            tools=TOOLS, family="qwen4", template_source="<tool_call><function=NAME><parameter=NAME>"):
        self.svc.family = family
        self.svc.template.source = template_source
        s = {} if fmt is None else {"response_format": fmt}
        with patch.dict(os.environ, {"STRATA_TOOL_MASK": "1" if enabled else "0",
                                     "STRATA_TOOL_NAME_ENUM": "1" if enum else "0"}):
            return Service._with_constraint(self.svc, s, tools, thinking, force=force)

    def ids(self, text):
        return self.tok.encode(text, parse_special=True)

    def rows(self, c, drafts=None):
        # Exercise the actual Control MQ reply code without subprocess/GPU.
        from io import StringIO
        out = StringIO()
        d = SimpleNamespace(proc=SimpleNamespace(stdin=out))
        line = "MQ" + (" " + " ".join(map(str, drafts)) if drafts else "")
        StrataEngine._mask_reply(d, c, line)
        reply = out.getvalue().strip().split()
        if reply[0] == "MK":
            self.assertEqual(len(reply), 2)
            return "MK", [base64.b64decode(reply[1])]
        if reply[0] == "MKN":
            self.assertEqual(len(reply) - 2, int(reply[1]))
            self.assertLessEqual(len(reply) - 2, 8)
            return "MKN", [base64.b64decode(v) for v in reply[2:]]
        self.assertEqual(reply[0], "MF")
        return "MF", []

    def advance(self, c, text, counts=None, *, after=None):
        ids = self.ids(text)
        for i, t in enumerate(ids):
            label, rows = self.rows(c, ids[i:i+3])
            if counts is not None:
                counts[label] += 1
            if rows:
                self.assertTrue(C.Constraint.allowed(rows[0], t),
                                (self.tok.decode([t]), c.failed, label))
            c.feed(t)
            if after is not None:
                after(c, t)

    def exercise_parser(self, text, expected):
        p = FE.OutputParser(thinking=False, tools=TOOLS, declared_only=True)
        events = []
        # Feed exact text in incremental slices, including split marker boundaries.
        for i in range(0, len(text), 5):
            events += p.feed(text[i:i+5])
        events += p.finish("stop")
        calls = [e.call for e in events if e.kind == "tool_call" and e.call]
        self.assertEqual([(c.name, c.arguments) for c in calls], [expected])

    def test_schema_final_answer_and_tool_call_are_separate_branches(self):
        c = self.arm(FMT, thinking=True)[C.KEY]
        self.assertFalse(c.armed)
        self.advance(c, REASON)
        self.assertTrue(c.armed)
        self.advance(c, '{"n":3}')
        self.assertIsNone(c.failed)
        self.assertFalse(C.Constraint.allowed(c.mask(), self.ids("x")[0]))
        c = self.arm(FMT, thinking=True)[C.KEY]
        self.advance(c, REASON)
        self.advance(c, OPENER + "read_file>")
        self.assertEqual(c.failed, "tool call")
        self.exercise_parser(CALL, ("read_file", {"path": "x.txt"}))

    def test_schema_xml_enum_stays_live_until_function_close(self):
        c = self.arm(FMT)[C.KEY]
        ids = self.ids(OPENER + "read_file>")
        for t in ids[:-1]:
            self.assertIsNotNone(c.mask(), (self.tok.decode([t]), c.failed))
            self.assertTrue(C.Constraint.allowed(c.mask(), t))
            c.feed(t)
            self.assertIsNone(c.failed, (self.tok.decode([t]), c.failed))
        self.assertTrue(C.Constraint.allowed(c.mask(), ids[-1]))
        c.feed(ids[-1])
        self.assertEqual(c.failed, "tool call")
        self.assertIsNone(c.mask())

    def test_default_non_qwen_name_enum_unmodified(self):
        c = self.arm(FMT, family="ling32", template_source="<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>")[C.KEY]
        self.advance(c, "<tool_call>read_file\n")
        # This is the pre-existing non-Qwen direct-name grammar, NOT a Qwen4 template.
        self.assertEqual(c.failed, "tool call")

    def test_schema_xml_unknown_name_denied(self):
        c = self.arm(FMT)[C.KEY]
        for t in self.ids(OPENER + "unlisted>"):
            if not C.Constraint.allowed(c.mask(), t):
                break
            c.feed(t)
            self.assertIsNone(c.failed)
        else:
            self.fail("undeclared header was allowed")

    def test_legacy_qwen_xml_template_uses_native_envelope(self):
        c = self.arm(FMT, family=None)[C.KEY]
        self.advance(c, OPENER + "read_file>")
        self.assertEqual(c.failed, "tool call")

    def test_exact_special_marker(self):
        opener = self.vocab.single(C.TOOL_CALL)
        self.assertIsNotNone(opener)
        self.assertEqual(self.vocab.exact_special(C.TOOL_CALL), opener)
        # An encode alias to a different special id is not evidence of this literal.
        with patch.object(self.vocab, "single", return_value=next(iter(self.stop))):
            self.assertIsNone(self.vocab.exact_special(C.TOOL_CALL))


    def test_mtp_window_stops_at_function_header_release(self):
        c = self.arm(FMT)[C.KEY]
        self.advance(c, OPENER + "read_file")
        drafts = self.ids(">\nbody text")[:4]
        self.assertIn(b">", self.vocab.bytes_of(drafts[0]))
        before = c.mask()
        label, rows = self.rows(c, drafts)
        self.assertEqual(label, "MK", "do not mask body tokens beyond name release")
        self.assertEqual(rows[0], before)
        self.assertEqual(c.mask(), before, "lookahead must not mutate matcher")
        self.assertTrue(C.Constraint.allowed(rows[0], drafts[0]))
        c.feed(drafts[0])
        self.assertEqual(c.failed, "tool call")
        self.assertEqual(self.rows(c)[0], "MF")

    def test_bare_actual_route_and_capability_gate(self):
        self.assertNotIn(C.KEY, self.arm(enabled=False))
        self.assertNotIn(C.KEY, self.arm(force="<tool_call>"))
        self.assertNotIn(C.KEY, self.arm(tools=[]))
        self.svc.engine.supports_mask = False
        self.assertNotIn(C.KEY, self.arm())
        self.svc.engine.supports_mask = True
        with patch.object(C, "available", return_value=False):
            self.assertNotIn(C.KEY, self.arm())
        self.assertIn(C.KEY, self.arm(enum=False))
        self.assertIn(C.KEY, self.arm(enum=True))

    def test_bare_enum_real_xml_and_mtp(self):
        c = self.arm()[C.KEY]
        counts = collections.Counter()
        self.advance(c, OPENER + "read_file>", counts)
        self.assertEqual(c.failed, "tool call")
        self.assertIsNone(c.mask())
        self.assertEqual(self.rows(c)[0], "MF")
        self.assertGreater(counts["MKN"], 0, counts)
        self.exercise_parser(CALL, ("read_file", {"path": "x.txt"}))

    def test_wrong_name_is_denied_before_function_close(self):
        c = self.arm()[C.KEY]
        # Tokenize the whole candidate: the real vocabulary may fuse "=" with the first name
        # bytes. The rejection may therefore occur at a different token than in a byte tokenizer.
        rejected = []
        for t in self.ids(OPENER + "unknown>"):
            if not C.Constraint.allowed(c.mask(), t):
                rejected.append(t)
                break
            c.feed(t)
        self.assertEqual(len(rejected), 1)
        self.assertIsNone(c.failed)
        c = self.arm()[C.KEY]
        self.advance(c, OPENER + "read_file_extra>")
        self.assertEqual(c.failed, "tool call")

    def test_longer_prefix_name_and_closing_delimiter(self):
        c = self.arm()[C.KEY]
        self.advance(c, OPENER + "read_file")
        # A complete shorter name may close, and a longer declared name may continue.
        self.assertTrue(C.Constraint.allowed(c.mask(), self.ids(">")[0]))
        self.assertTrue(C.Constraint.allowed(c.mask(), self.ids("_extra")[0]))
        self.assertIsNone(c.failed)
        self.advance(c, "_extra>")
        self.assertEqual(c.failed, "tool call")

    def test_prose_stays_possible_and_bare_without_enum_releases(self):
        c = self.arm()[C.KEY]
        self.advance(c, "Ordinary answer; no file needed.")
        self.assertIsNone(c.failed)
        c = self.arm(enum=False)[C.KEY]
        self.advance(c, "<tool_call>")
        self.assertEqual(c.failed, "tool call")
        self.assertIsNone(c.mask())


    def test_bare_unsupported_dialects_keep_free_decoding(self):
        # The grammar supports only native XML with the exact special opener. Other
        # supported server dialects use their own envelope; a generic mask would forbid it.
        cases = (("nemochonk", "[TOOL_CALLS][ARGS][MODEL_SETTINGS]"),
                 ("hy4", "<tool_calls{}>"),
                 ("deepseek41", "<|DSML|function_calls>"),
                 ("inkling2", "<|content_invoke_tool_json|>"),
                 ("muse", "<atem:function_calls>"),
                 ("ling32", "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"),
                 (None, '<tool_call> tools {"name":"x"}'),
                 (None, "unknown template"))
        for family, template in cases:
            for enum in (True, False):
                with self.subTest(family=family, enum=enum):
                    self.assertNotIn(C.KEY, self.arm(enum=enum, family=family, template_source=template))
        # The established explicit schema path is not disabled just because bare needs a gate.
        self.assertIn(C.KEY, self.arm(FMT, family="nemochonk", template_source="[TOOL_CALLS][ARGS][MODEL_SETTINGS]"))

    def test_bare_text_opener_and_alias_fallback(self):
        t = ByteTokenizer()
        stop = set(t.encode("<|im_end|>", parse_special=True))
        v = C.Vocab(t, stop)
        self.assertIsNone(v.exact_special(C.TOOL_CALL))
        self.svc.tok, self.svc.stop_ids, self.svc._llg_vocab = t, stop, v
        self.assertNotIn(C.KEY, self.arm())
        self.assertNotIn(C.KEY, self.arm(enum=False))
        self.svc.tok, self.svc.stop_ids, self.svc._llg_vocab = self.tok, self.stop, self.vocab
        with patch.object(self.vocab, "single", return_value=next(iter(self.stop))):
            self.assertNotIn(C.KEY, self.arm())

    def test_bare_prose_prefix_native_tool_and_parser(self):
        # Exact prefix before pseudo-editor JSON in synthetic Cline code_pricing trace c53685bf3cc0.
        prefix = CAPTURED_PLAN
        for enum in (True, False):
            with self.subTest(enum=enum):
                c = self.arm(enum=enum)[C.KEY]
                self.advance(c, prefix)
                opener = self.ids("<tool_call>")[0]
                self.assertTrue(C.Constraint.allowed(c.mask(), opener))
                # Test actual lookahead through the engine MQ protocol. The special opener
                # is a cut id, so row 0 still must permit it even if no draft is accepted.
                label, rows = self.rows(c, self.ids(OPENER + "read_file>")[:3])
                self.assertIn(label, ("MK", "MKN"))
                self.assertTrue(C.Constraint.allowed(rows[0], opener))
                self.advance(c, OPENER + "read_file>" if enum else "<tool_call>")
                self.assertEqual(c.failed, "tool call")
                self.assertIsNone(c.mask())
                self.exercise_parser(prefix + CALL, ("read_file", {"path":"x.txt"}))

    def test_bare_prose_prefix_names_remain_constrained(self):
        for prefix in ("", "Ordinary plan: first read it.\n\n", CAPTURED_PLAN):
            for bad in (OPENER + "unknown>", "<tool_call>\n<parameter=path>",
                        "<tool_call>\nread_file>", OPENER + "read_file_invalid>"):
                with self.subTest(prefix=prefix[:10], bad=bad):
                    c = self.arm()[C.KEY]
                    self.advance(c, prefix)
                    for t in self.ids(bad):
                        if not C.Constraint.allowed(c.mask(), t):
                            break
                        c.feed(t)
                        self.assertIsNone(c.failed)
                    else:
                        self.fail("malformed or undeclared function header accepted")
            c = self.arm()[C.KEY]
            self.advance(c, prefix)
            tokens = self.ids(OPENER + "read_file_extra>")
            for t in tokens[:-1]:
                self.assertIsNotNone(c.mask())
                self.assertTrue(C.Constraint.allowed(c.mask(), t))
                c.feed(t)
                self.assertIsNone(c.failed)
            self.assertTrue(C.Constraint.allowed(c.mask(), tokens[-1]))
            c.feed(tokens[-1])
            self.assertEqual(c.failed, "tool call")

    def test_bare_prose_only_and_strict_schema_preservation(self):
        c = self.arm()[C.KEY]
        self.advance(c, "Ordinary answer, with <literal> text and no tool.")
        self.assertTrue(any(C.Constraint.allowed(c.mask(), t) for t in self.stop))
        self.assertTrue(c.active())
        self.assertNotIn(C.KEY, self.arm(force="<tool_call>"))
        self.assertNotIn(C.KEY, self.arm(enabled=False))
        self.assertNotIn(C.KEY, self.arm(tools=[]))
        c = self.arm(FMT)[C.KEY]
        self.assertFalse(C.Constraint.allowed(c.mask(), self.ids("Plan")[0]))
        self.advance(c, '{"n":3}')
        self.assertFalse(C.Constraint.allowed(c.mask(), self.ids(".")[0]))
        self.assertTrue(any(C.Constraint.allowed(c.mask(), t) for t in self.stop))

    def test_bare_mixed_declared_names_fall_back_to_free_body(self):
        # The existing parser accepts a declared dotted name; enumerating only the
        # safe subset would make a legitimate tool unreachable before it could parse.
        t = {"name": "functions.exec", "parameters": {"type": "object", "properties": {"input": {"type": "string"}}}}
        mixed = TOOLS + [t]
        native = "<tool_call>\n<function=functions.exec>\n<parameter=input>\nx\n</parameter>\n</function>\n</tool_call>"
        parser = FE.OutputParser(thinking=False, tools=mixed, declared_only=True)
        events = parser.feed(native) + parser.finish("stop")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call" and e.call],
                         [("functions.exec", {"input":"x"})])
        c = self.arm(tools=mixed)[C.KEY]
        self.assertFalse(c.name_enum)
        self.advance(c, "<tool_call>")
        self.assertEqual(c.failed, "tool call")
        self.assertEqual(C.safe_tool_names(mixed), NAMES) # old explicit schema path unchanged
        self.assertEqual(C.safe_tool_names(mixed, require_all=True), [])
        self.assertEqual(C.safe_tool_names(TOOLS + [TOOLS[0]], require_all=True), NAMES)



@unittest.skipUnless(os.environ.get("STRATA_TEST_QWEN_TOKENIZER"),
                     "actual tokenizer directory not configured")
class ActualQwen4(Portable):
    @classmethod
    def make_tokenizer(cls):
        tok = load_real_tokenizer(os.environ["STRATA_TEST_QWEN_TOKENIZER"])
        assert len(tok.tokens) == 248320
        assert tok.encode("<tool_call>", parse_special=True) == [248058]
        return tok


if __name__ == "__main__":
    unittest.main()
