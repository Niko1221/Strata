"""NemoChonk's consecutive turns and effort words against mistral_common 1.13.1's Tekken v15 (tests/data/nemochonk/mistral_common_render3.json; cases that mistral_common itself refuses
carry an "error" and are not compared).

What mistral_common does, and what serve now does for the pinned pack template (serve/nemochonk_dialect.merge_turns, applied before the template):
  * consecutive user messages are ONE `[INST]..[/INST]`: texts joined by a blank line, an empty one adds nothing, a picture ends the text run (A [IMG] then B is `A[IMG]B`);
    the text blocks of one message follow each other as they are (`AB`);
  * consecutive assistant messages are ONE turn: each message's `[THINK]..[/THINK]` stays in front of its text (`[THINK]R1[/THINK]A1[THINK]R2[/THINK]A2`), a text after a text is
    separated by a blank line, the calls come after all the text, one `</s>` at the end;
  * a last assistant message is a prefill: no `</s>`; tool results stay one `[TOOL_RESULTS]` each;
  * a turn of reasoning only is a turn (`[THINK]..[/THINK]</s>`).
Serve's own policy, not compared: a system message after the first message is a user message (frontend._late_system_to_user), so the conversation cache keeps its start.
reasoning_effort: tekken.json declares low / high (default) / max only; `medium` is `high` everywhere (never written into [MODEL_SETTINGS])."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import frontend, nemochonk_dialect as D
from serve.frontend import ChatTemplate

DATA = TERMINAL / "tests" / "data" / "nemochonk"
GOLDEN = json.loads((DATA / "mistral_common_render3.json").read_text(encoding="utf-8"))
SERVE_POLICY = {"system_after_user", "two_systems", "system_between_assistant", "assistant_first"}       # serve's own handling of a system message not at the start


class TurnsAgainstMistralCommon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(DATA / "chat_template.jinja")

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def test_every_case_mistral_common_accepts_is_the_same_text(self):
        compared = 0
        for name, case in GOLDEN.items():
            if "text" not in case or name in SERVE_POLICY:
                continue
            tools = [t["function"] for t in case["tools"]] if case["tools"] else None             # as serve's front end unwraps them
            got = self.t.render(case["messages"], tools=tools, reasoning_effort=case["effort"])
            self.assertEqual(got, case["text"], name)
            compared += 1
        self.assertGreaterEqual(compared, 19)

    def test_merging_changes_nothing_when_no_run_is_longer_than_one(self):
        msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
        self.assertIs(D.merge_turns(msgs), msgs)
        self.assertEqual(D.merge_turns([]), [])
        self.assertEqual(D.merge_turns(None), None)

    def test_two_users_and_the_picture_rule(self):
        img = {"type": "image_url", "image_url": {"url": "x"}}
        got = D.merge_turns([{"role": "user", "content": [{"type": "text", "text": "A"}, img]}, {"role": "user", "content": "B"}, {"role": "user", "content": "C"}])
        self.assertEqual(len(got), 1)
        self.assertEqual([p.get("text") if p["type"] == "text" else "IMG" for p in got[0]["content"]], ["A", "IMG", "B", "\n\nC"])

    def test_merged_assistants_keep_the_calls_for_the_end_and_each_think_in_front_of_its_text(self):
        calls1, calls2 = [{"function": {"name": "f", "arguments": "{}"}}], [{"function": {"name": "g", "arguments": "{}"}}]
        got = D.merge_turns([{"role": "assistant", "content": "A1", "reasoning_content": "R1", "tool_calls": calls1}, {"role": "assistant", "content": "A2", "reasoning_content": "R2", "tool_calls": calls2}])
        self.assertEqual(got[0]["tool_calls"], calls1 + calls2)
        text = self.t.render([{"role": "user", "content": "q"}] + [{"role": "assistant", "content": "A1", "reasoning_content": "R1", "tool_calls": calls1},
                                                                  {"role": "assistant", "content": "A2", "reasoning_content": "R2", "tool_calls": calls2}, {"role": "tool", "content": "r"}],
                             reasoning_effort="high")
        self.assertIn("[THINK]R1[/THINK]A1[THINK]R2[/THINK]A2[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]", text)

    def test_a_prefill_has_no_end_token_and_none_adds_no_empty_thinking(self):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer is"}]
        self.assertTrue(self.t.render(msgs, reasoning_effort="high").endswith("[INST]q[/INST]The answer is"))
        self.assertEqual(self.t.render(msgs, reasoning_effort="none"), "<s>[INST]q[/INST]The answer is")
        calls = [{"function": {"name": "f", "arguments": "{}"}}]
        self.assertTrue(self.t.render(msgs[:1] + [{"role": "assistant", "content": "", "tool_calls": calls}], reasoning_effort="high").endswith("[ARGS]{}</s>"))     # a call is not a prefill

    def test_the_pack_template_alone_is_unchanged_for_other_templates(self):
        import tempfile
        other = (DATA / "chat_template.jinja").read_text(encoding="utf-8").replace("[SYSTEM_PROMPT]", "[SYSTEM_PROMPT] ")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = Path(td) / "t.jinja"
            p.write_text(other, encoding="utf-8")
            t2 = ChatTemplate(p)
        text = t2.render([{"role": "user", "content": "U1"}, {"role": "user", "content": "U2"}], reasoning_effort="high")
        self.assertIn("[INST]U1[/INST][INST]U2[/INST]", text)                            # not the pinned template: no merge

    def test_assistant_image_single_merged_thinking_calls_and_prefill(self):
        img = {"type": "image", "source": "data:image/png;base64,AST_IMG"}
        calls = [{"function": {"name": "f", "arguments": "{}"}}]
        # D10: single assistant image in history
        single = self.t.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": [img]}, {"role": "user", "content": "next"}], reasoning_effort="high")
        self.assertIn("[INST]q[/INST][IMG]</s>[INST]next[/INST]", single)
        self.assertNotIn("AST_IMG", single)
        # D11 + D12: consecutive assistant text -> image -> text + thinking + tool_calls
        merged_msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "A", "reasoning_content": "R1"},
            {"role": "assistant", "content": [img]},
            {"role": "assistant", "content": "B", "tool_calls": calls},
            {"role": "tool", "content": "ok"},
        ]
        merged = self.t.render(merged_msgs, reasoning_effort="high")
        self.assertIn("[THINK]R1[/THINK]A[IMG]B[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]", merged)
        # D13: trailing assistant image prefill keeps finish_prompt() EOS stripping
        prefill = self.t.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "text", "text": "Here:"}, img]}], reasoning_effort="high")
        self.assertTrue(prefill.endswith("[INST]q[/INST]Here:[IMG]"), prefill)


class EffortWords(unittest.TestCase):
    """tekken.json declares low / high / max; every way a client or the config says `medium` is `high`, and the word never reaches the prompt."""

    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(DATA / "chat_template.jinja")

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def prompt(self, kwargs):
        return self.t.render([{"role": "user", "content": "x"}], **kwargs)

    def test_chat_responses_anthropic_and_config_words(self):
        for given, want in (("medium", "high"), ("MEDIUM", "high"), ("minimal", "low"), ("xhigh", "max"), ("high", "high"), ("low", "low"), ("max", "max")):
            _, _, kw = frontend.openai_to_messages({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": given})
            self.assertEqual(kw["reasoning_effort"], want if given.lower() != "minimal" else "low", given)
            self.assertIn(f'"reasoning_effort": "{want}"', self.prompt(kw), given)
            self.assertNotIn("medium", self.prompt(kw))
        _, _, kw = frontend.openai_to_messages({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"reasoning_effort": "medium"}})
        self.assertEqual(kw["reasoning_effort"], "high")
        # Anthropic: output_config.effort and the thinking budget (4000 tokens is the "medium" band)
        for req in ({"output_config": {"effort": "medium"}}, {"thinking": {"type": "enabled", "budget_tokens": 4000}}):
            out = frontend.anthropic_to_messages({"messages": [{"role": "user", "content": "x"}], "max_tokens": 64, **req})
            _msgs, _tools, kw = out
            self.assertEqual(kw.get("reasoning_effort"), "high", req)
        self.assertEqual(frontend.budget_effort(1000), {"reasoning_effort": "low"})
        self.assertEqual(frontend.budget_effort(31999), {"reasoning_effort": "high"})
        # the Responses route
        from serve import responses as R
        self.assertEqual(R.template_kwargs({"reasoning": {"effort": "medium"}}, {}), {"reasoning_effort": "high"})

    def test_the_run_configs_default_and_the_dialect_never_write_medium(self):
        from serve import nemochonk_kind as K
        self.assertEqual(K.default_effort({"reasoning_effort": "medium"}), "high")
        try:
            D.set_default("medium")
            self.assertEqual(D.default_effort(), "medium")                                # the word the config said ...
            self.assertIn('"reasoning_effort": "high"', self.prompt({}))                   # ... is high in the prompt
        finally:
            D.set_default("high")
        for word in ("medium", "high"):
            self.assertEqual(D.render_v15_prompt([{"role": "user", "content": "x"}], None, word), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]')
        self.assertEqual(D.effort_of({"reasoning_effort": "medium"}), "high")


if __name__ == "__main__":
    unittest.main()
