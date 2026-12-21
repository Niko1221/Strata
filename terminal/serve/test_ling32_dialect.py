"""Ling-3.2-Air's text spelling (serve/ling32_dialect.py), its parser (frontend.Ling32OutputParser), the template switch (thinking), the tool-format detection and the engine
kind (serve/ling32_kind.py).  No engine, no server: the end-to-end tests are test_ling32_serve_e2e.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import ling32_dialect as D, ling32_kind as K, toolformat
from serve.frontend import ChatTemplate, Ling32OutputParser, OutputParser, parser_for_template

TEMPLATE = TERMINAL / "tests" / "data" / "ling32" / "chat_template.jinja"
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
CALL = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"
QWEN = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


def feed_by(text: str, size: int) -> str:
    d = D.Ling32Dialect()
    out = [d.feed(text[i:i + size]) for i in range(0, len(text), size)]
    out.append(d.feed("", final=True))
    return "".join(out)


class DialectTest(unittest.TestCase):
    def test_a_call_becomes_the_qwen_form(self):
        self.assertEqual(D.translate(CALL), QWEN)

    def test_every_split_of_the_text_gives_the_same_result(self):
        text = f"Let me check.\n{CALL}\n{CALL}tail <b>bold</b> <think>t</think>"
        want = D.translate(text)
        self.assertEqual(want.count("<function=get_weather>"), 2)
        for size in range(1, 12):
            self.assertEqual(feed_by(text, size), want, size)
        for cut in range(len(text) + 1):
            d = D.Ling32Dialect()
            got = d.feed(text[:cut]) + d.feed(text[cut:]) + d.feed("", final=True)
            self.assertEqual(got, want, cut)

    def test_value_streams_as_it_comes_and_keeps_angle_brackets(self):
        d = D.Ling32Dialect()
        out = d.feed("<tool_call>write\n<arg_key>code</arg_key>\n<arg_value>if a < b && c > d:\n    x = '</parameter>'")
        self.assertIn("if a < b && c > d:", out)                 # passed on before the value ended
        out += d.feed("</arg_value>\n</tool_call>", final=True)
        self.assertEqual(out, "<tool_call>\n<function=write>\n<parameter=code>\nif a < b && c > d:\n    x = '</parameter>'\n</parameter>\n</function>\n</tool_call>")

    def test_json_valued_arguments_pass_through_as_text(self):
        text = '<tool_call>f\n<arg_key>o</arg_key>\n<arg_value>{"a": [1, 2], "b": null}</arg_value>\n<arg_key>n</arg_key>\n<arg_value>1.5</arg_value>\n</tool_call>'
        self.assertIn('<parameter=o>\n{"a": [1, 2], "b": null}\n</parameter>', D.translate(text))

    def test_call_without_arguments_and_text_around_calls(self):
        self.assertEqual(D.translate("hi <tool_call>ping\n</tool_call> bye"), "hi <tool_call>\n<function=ping>\n</function>\n</tool_call> bye")

    def test_think_tags_and_other_text_are_untouched(self):
        text = "<think>reason about <tool_x> and </think>answer <arg_key> alone"
        self.assertEqual(D.translate(text), text)

    def test_tool_call_mention_inside_think_stays_plain_text(self):
        # thinking=False with an explicit <think>...</think> block
        explicit = f"<think>Do not emit <tool_call> yet.</think>Sure.\n{CALL}"
        want_explicit = f"<think>Do not emit <tool_call> yet.</think>Sure.\n{QWEN}"
        self.assertEqual(D.translate(explicit), want_explicit)
        for size in (1, 2, 3, 5, 9):
            self.assertEqual(feed_by(explicit, size), want_explicit, size)
        # thinking=True: prompt already ended with <think>
        opened = f"I will use <tool_call> after thinking.\n</think>\nSure.\n{CALL}"
        want_opened = f"I will use <tool_call> after thinking.\n</think>\nSure.\n{QWEN}"
        self.assertEqual(D.translate(opened, thinking=True), want_opened)
        for size in (1, 2, 3, 5, 9):
            d = D.Ling32Dialect(thinking=True)
            got = "".join(d.feed(opened[i:i + size]) for i in range(0, len(opened), size)) + d.feed("", final=True)
            self.assertEqual(got, want_opened, size)

    def test_prose_tool_call_mention_does_not_swallow_following_call(self):
        text = f"Use <tool_call> to call a tool.\n{CALL}"
        want = f"Use <tool_call> to call a tool.\n{QWEN}"
        self.assertEqual(D.translate(text), want)
        for size in (1, 2, 4, 7):
            self.assertEqual(feed_by(text, size), want, size)
        long_prose = "<tool_call>" + ("a" * 300) + "<arg_key>k</arg_key>"
        self.assertEqual(D.translate(long_prose), long_prose)
        for size in (1, 7, 50):
            self.assertEqual(feed_by(long_prose, size), long_prose, size)

    def test_a_cut_call_is_closed_for_the_parser_like_a_cut_qwen_call(self):
        self.assertEqual(D.translate("<tool_call>get_wea"), "<tool_call>\n<function=get_wea>")
        self.assertEqual(D.translate("<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>par"), "<tool_call>\n<function=f>\n<parameter=a>\npar")

    def test_force_text(self):
        self.assertEqual(D.force_text("<tool_call>\n<function=get_weather>\n"), "<tool_call>get_weather\n")
        self.assertEqual(D.force_text("<tool_call>\n"), "<tool_call>")
        self.assertEqual(D.force_text(None), None)
        self.assertEqual(D.force_text("other"), "other")
        self.assertEqual(D.translate(D.force_text("<tool_call>\n<function=f>\n") + "<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"),
                         "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>")


class ParserTest(unittest.TestCase):
    def parse(self, text, *, thinking, size=3, tools=WEATHER):
        p = Ling32OutputParser(thinking=thinking, tools=[t["function"] for t in tools], stream_tools=True, recover=True)
        events = []
        for i in range(0, len(text), size):
            events += p.feed(text[i:i + size])
        events += p.finish("stop")
        return events

    def test_tool_call_event(self):
        for size in (1, 2, 7, 1000):
            ev = self.parse(f"Checking.\n{CALL}", thinking=False, size=size)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].name, "get_weather")
            self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 3})           # the "3" is read as the number it is
            self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Checking.")

    def test_two_calls(self):
        ev = self.parse(CALL + "\n" + CALL.replace("Paris", "Rome"), thinking=False)
        self.assertEqual([e.call.arguments["city"] for e in ev if e.kind == "tool_call"], ["Paris", "Rome"])

    def test_thinking_on_starts_in_the_reasoning(self):
        ev = self.parse("I should call the tool.</think>\n\nSure." , thinking=True)
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning").strip(), "I should call the tool.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Sure.")

    def test_thinking_off_starts_in_the_answer(self):
        ev = self.parse("Just the answer.", thinking=False)
        self.assertFalse([e for e in ev if e.kind == "reasoning"])
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Just the answer.")

    def test_reasoning_then_a_call(self):
        ev = self.parse("Need weather.</think>" + CALL, thinking=True, size=5)
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning").strip(), "Need weather.")
        self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["get_weather"])

    def test_reasoning_mentioning_tool_call_preserves_answer_and_real_call(self):
        for size in (1, 2, 5, 1000):
            plain = self.parse("I do not need a <tool_call> right now.\n</think>\nFinal answer: 42.", thinking=True, size=size)
            self.assertEqual([e for e in plain if e.kind == "tool_call"], [], size)
            self.assertEqual("".join(e.text for e in plain if e.kind == "reasoning").strip(), "I do not need a <tool_call> right now.", size)
            self.assertEqual("".join(e.text for e in plain if e.kind == "content").strip(), "Final answer: 42.", size)

            with_call = self.parse(f"I will inspect weather using <tool_call> after thinking.\n</think>\nChecking.\n{CALL}", thinking=True, size=size)
            calls = [e.call for e in with_call if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, size)
            self.assertEqual((calls[0].name, calls[0].arguments), ("get_weather", {"city": "Paris", "days": 3}), size)
            self.assertEqual("".join(e.text for e in with_call if e.kind == "reasoning").strip(),
                             "I will inspect weather using <tool_call> after thinking.", size)
            self.assertEqual("".join(e.text for e in with_call if e.kind == "content").strip(), "Checking.", size)

            quoted_close = self.parse(f"Emit `</think>` before `<tool_call>`.\n</think>\n{CALL}", thinking=True, size=size)
            calls2 = [e.call for e in quoted_close if e.kind == "tool_call"]
            self.assertEqual(len(calls2), 1, size)
            self.assertEqual((calls2[0].name, calls2[0].arguments), ("get_weather", {"city": "Paris", "days": 3}), size)
            self.assertEqual("".join(e.text for e in quoted_close if e.kind == "reasoning").strip(),
                             "Emit `</think>` before `<tool_call>`.", size)

    def test_parser_for_the_template(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "ling32")
        self.assertIs(parser_for_template(src), Ling32OutputParser)
        self.assertIs(parser_for_template(None), OutputParser)


class TemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE)

    def test_always_passes_enable_thinking(self):
        msgs = [{"role": "user", "content": "hi"}]
        off = self.t.render(msgs)
        self.assertTrue(off.endswith("<role>ASSISTANT</role>\n<think></think>"))           # the template's own default would be ON
        self.assertIn("detailed thinking off", off)
        on = self.t.render(msgs, enable_thinking=True)
        self.assertTrue(on.endswith("<role>ASSISTANT</role>\n<think>")) and self.assertIn("detailed thinking on", on)
        self.assertTrue(self.t.render(msgs, reasoning_effort="high").endswith("<role>ASSISTANT</role>\n<think>"))
        self.assertTrue(self.t.render(msgs, reasoning_effort="none").endswith("<think></think>"))
        self.assertTrue(self.t.render(msgs, enable_thinking=False, reasoning_effort="high").endswith("<think></think>"))

    def test_default_follows_the_config(self):
        msgs = [{"role": "user", "content": "hi"}]
        try:
            D.set_default("on")
            self.assertTrue(self.t.render(msgs).endswith("<role>ASSISTANT</role>\n<think>"))
            self.assertTrue(self.t.render(msgs, enable_thinking=False).endswith("<think></think>"))      # a request wins
        finally:
            D.set_default("off")
        self.assertTrue(self.t.render(msgs).endswith("<think></think>"))

    def test_caps(self):
        self.assertEqual(self.t.caps, {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True, "supports_parallel_tool_calls": True,
                                       "supports_preserve_reasoning": True})

    def test_the_tool_call_history_is_rendered_in_ling_spelling(self):
        msgs = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris", "n": 3}}}]},
                {"role": "tool", "content": "sunny"}]
        text = self.t.render(msgs, tools=[w["function"] for w in WEATHER])
        self.assertIn("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>n</arg_key>\n<arg_value>3</arg_value>\n</tool_call>", text)
        self.assertIn("<role>OBSERVATION</role>\n<tool_response>\nsunny\n</tool_response><|role_end|>", text)

    def test_wants_thinking(self):
        self.assertFalse(D.wants_thinking({}))
        self.assertTrue(D.wants_thinking({"enable_thinking": True}))
        self.assertFalse(D.wants_thinking({"enable_thinking": False, "reasoning_effort": "high"}))
        for word in ("low", "medium", "high", "xhigh", "max"):
            self.assertTrue(D.wants_thinking({"reasoning_effort": word}), word)
        for word in ("none", "off", "no_think", "minimal"):
            self.assertFalse(D.wants_thinking({"reasoning_effort": word}), word)
        self.assertEqual(D.template_kwargs({"reasoning_effort": "high", "preserve_thinking": False}), {"enable_thinking": True, "preserve_thinking": False})


class KindTest(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(K.is_ling32({"arch": "ling32"}) and K.is_ling32({"exe": "component:strata-ling32"}) and K.is_ling32({"exe": "C:\\x\\strata-ling32.exe"}))
        self.assertFalse(K.is_ling32({"arch": "hy4flash", "exe": "strata-hy4"}) or K.is_ling32(None) or K.is_ling32({}))
        self.assertTrue(K.is_ling32_exe("/opt/strata-ling32") and not K.is_ling32_exe("/opt/strata"))
        self.assertTrue(K.is_ling32_model_path("D:/m/Ling-3.2-Air-SQ-96.strata") and K.is_ling32_model_path("ling-3.2-air-vision.strata") and not K.is_ling32_model_path("Hy4-Flash-SQ-64.strata"))

    def test_engine_args_keep_the_configs_and_translate_pool_workers(self):
        cfg = {"args": ["--model", "M.strata", "--ctx", "32768", "--tier", "hybrid", "--vram-budget-gib", "12", "--pool-workers", "8"]}
        self.assertEqual(K.engine_args(cfg), ["--model", "M.strata", "--ctx", "32768", "--tier", "hybrid", "--vram-budget-gib", "12", "--threads", "8"])
        # user_args win over the generated ones
        cfg = {"args": ["--model", "M", "--tier", "hybrid"], "user_args": ["--tier", "nvme", "--turbo-ssd"], "args_written": ["--model", "M", "--tier", "hybrid"]}
        got = K.engine_args(cfg)
        self.assertEqual(got[got.index("--tier") + 1], "nvme")
        self.assertIn("--turbo-ssd", got)
        # no drafter flags are ever added, and no Flash-Next flags
        for banned in ("--draft", "--spec", "--mtp", "--batch", "--vram-reserve-mib", "--resident-budget-gib", "--gpus"):
            self.assertNotIn(banned, K.engine_args({"args": ["--model", "M"]}))

    def test_server_engine_args_route_to_the_kind(self):
        from serve import server
        got = server.engine_args({"arch": "ling32", "args": ["--model", "M.strata", "--tier", "nvme"], "drafting": "auto"}, None)
        self.assertEqual(got, ["--model", "M.strata", "--tier", "nvme"])
        self.assertIsNone(server.mtp_retry_args({"arch": "ling32", "args": ["--model", "M"], "drafting": "auto"}, None))
        self.assertIsNone(server.nodraft_retry_args({"arch": "ling32", "args": ["--model", "M"], "drafting": "auto"}, None))

    def test_thinking_default_and_effort(self):
        self.assertEqual(K.thinking_default({}), "off")
        self.assertEqual(K.thinking_default({"thinking": "on"}), "on")
        self.assertEqual(K.thinking_default({"thinking": "OFF"}), "off")
        self.assertEqual(K.config_effort({"thinking": "on"}), "high")
        self.assertEqual(K.config_effort({}), "none")
        self.assertIsNone(K.config_effort({"reasoning_effort": "low"}))

    def test_parse_stat_info_and_ready_window(self):
        self.assertEqual(K.parse_stat("STAT prefetch_hit=0.31 h2d_mb_per_tok=212 ssd_mb_per_tok=0 decode_tps=61.5 prefill_tps=480.2 spec_accept=0.4 tok_per_verify=1.4 bogus=1 x=y"),
                         {"prefetch_hit": 0.31, "h2d_mb_per_tok": 212.0, "ssd_mb_per_tok": 0.0, "decode_tps": 61.5, "prefill_tps": 480.2, "spec_accept": 0.4, "tok_per_verify": 1.4})
        self.assertEqual(K.parse_stat("STAT prefetch_hit=oops"), {})
        self.assertEqual(K.parse_info("noise\narch=ling32 layers=42 vocab=157184 drafter=none images=0 tiers=A,B,C\n")["tiers"], "A,B,C")
        self.assertGreaterEqual(K.ready_window({}), 600)
        self.assertIsNone(K.ready_window({"engine_ready_s": 5}))

    def test_server_ready_timeout_for_ling(self):
        from serve import server
        old = server.ENGINE_READY_S
        try:
            server.ENGINE_READY_S = 900.0
            server.apply_ready_timeout({"arch": "hy4flash"})
            self.assertEqual(server.ENGINE_READY_S, 900.0)
            if "STRATA_ENGINE_READY_S" not in os.environ:
                server.apply_ready_timeout({"arch": "ling32"})
                self.assertGreaterEqual(server.ENGINE_READY_S, 1800.0)
                server.apply_ready_timeout({"arch": "ling32", "engine_ready_s": 120})
                self.assertEqual(server.ENGINE_READY_S, 120.0)
        finally:
            server.ENGINE_READY_S = old

    def test_gen_keys(self):
        from serve.server import StrataEngine as Engine
        k = Engine.sampling_keys({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 7, "min_p": 0.1, "repetition_penalty": 1.2, "presence_penalty": 0.5,
                                  "frequency_penalty": 0.3, "strata_tune": {"pcie_frac": 0.5}}, ling32=True)
        self.assertEqual(k, " temperature=0.6 top_p=0.95 top_k=20 seed=7")
        self.assertEqual(Engine.sampling_keys({"top_k": 0}, ling32=True), " top_k=64")
        self.assertEqual(Engine.sampling_keys({"top_k": 500, "temperature": 0}, ling32=True), " top_k=64")
        self.assertEqual(Engine.sampling_keys({}, ling32=True), "")
        # the other engines' keys are what they were
        self.assertIn("min_p=0.1", Engine.sampling_keys({"min_p": 0.1}))
        self.assertIn("penalty_repeat=1.2", Engine.sampling_keys({"repetition_penalty": 1.2}, hy4=True))

    def test_refusals(self):
        class Eng:
            ling32_engine = True
        class Other:
            pass
        for key, value in (("min_p", 0.1), ("repetition_penalty", 1.1), ("presence_penalty", 0.5), ("frequency_penalty", -0.2)):
            with self.assertRaisesRegex(ValueError, key):
                K.refuse(Eng(), {key: value})
            K.refuse(Other(), {key: value})                                        # another engine: not this module's business
        K.refuse(Eng(), {"min_p": 0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "temperature": 0.7})
        with self.assertRaisesRegex(ValueError, "logprobs"):
            K.refuse(Eng(), {"logprobs": True, "top_logprobs": 2})
        from serve.server import refuse_for_split
        with self.assertRaisesRegex(ValueError, "min_p"):
            refuse_for_split(Eng(), {"min_p": 0.2})

    def test_stats_view(self):
        v = K.stats_view({"tier": "C", "vram_ranks": 22, "ram_ranks": 83, "ssd_ranks": 407, "dyn_slots": 222, "lookahead_k": 4, "prefetch": 1, "turbo_ssd": 0, "spec": "off"},
                         {"hits": 30, "lookups": 120}, {"prefetch_hit": 0.31, "decode_tps": 6.5, "prefill_tps": 90.0})
        self.assertEqual(v["tier"], "C")
        self.assertEqual(v["experts"], {"vram_ranks": 22, "ram_ranks": 83, "ssd_ranks": 407, "dyn_slots": 222})
        self.assertEqual((v["prefetch"], v["turbo_ssd"], v["lookahead_k"]), (True, False, 4))
        lr = v["last_request"]
        self.assertEqual((lr["lookahead_hit_rate"], lr["expert_hit_rate"], lr["decode_tok_s"], lr["prefill_tok_s"]), (0.31, 0.25, 6.5, 90.0))
        self.assertIsNone(K.stats_view({}, {}, {})["last_request"]["expert_hit_rate"])

    def test_probe_asks_the_engine_for_its_one_line(self):
        import tempfile
        mock = TERMINAL / "tools" / "ling32_mock_engine.py"
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / ("strata-ling32.bat" if os.name == "nt" else "strata-ling32")
            exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            exe.chmod(0o755)
            info = K.probe(str(exe), ["--model", str(Path(td) / "m.strata")])
            self.assertEqual(info["arch"], "ling32")
            self.assertEqual(info["drafter"], "none")
            self.assertFalse(K.has_mtp(info))                                        # this mock says no MTP unless LING32_MOCK_CAPS says mtp=1
            args = K.engine_args({"args": ["--model", str(Path(td) / "m.strata"), "--tier", "hybrid"]}, str(exe), announce=False)
            self.assertEqual(args, ["--model", str(Path(td) / "m.strata"), "--tier", "hybrid"])


if __name__ == "__main__":
    unittest.main()
