"""#4663: a call to a tool that this turn's `tools` no longer lists, but that the conversation already called, is a tool call (not raw text).

    python -m unittest serve.test_history_tools
"""
import unittest

import serve.server as server
from serve.frontend import OutputParser

TODO = {"name": "TodoWrite", "parameters": {"type": "object", "properties": {"todos": {"type": "array"}}}}
CALL = "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"


def history(*names):
    return {"messages": [{"role": "user", "content": "go"},
                         *[{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                           "function": {"name": n, "arguments": "{}"}}]} for i, n in enumerate(names)]]}


def run(tools, text=CALL):
    p = OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True, declared_only=True)
    evs = p.feed(text) + p.finish("stop")
    return [e.call.name for e in evs if e.kind == "tool_call"], "".join(e.text for e in evs if e.kind == "content")


class HistoryTools(unittest.TestCase):
    def test_a_tool_the_conversation_called_is_a_tool_call_again(self):
        names, answer = run(server.with_history_tools([TODO], history("Bash")))
        self.assertEqual(names, ["Bash"])
        self.assertEqual(answer, "")

    def test_without_the_history_it_stays_text(self):
        names, answer = run(server.with_history_tools([TODO], history("Read")))
        self.assertEqual(names, [])
        self.assertIn("<tool_call>", answer)

    def test_declared_names_are_not_doubled_and_no_tools_stays_no_tools(self):
        tools = [TODO, {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
        self.assertIs(server.with_history_tools(tools, history("Bash", "TodoWrite")), tools)
        self.assertEqual(server.with_history_tools([], history("Bash")), [])
        self.assertIsNone(server.with_history_tools(None, history("Bash")))

    def test_anthropic_tool_use_blocks_count(self):
        req = {"messages": [{"role": "user", "content": "go"},
                            {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                                              {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]}]}
        names, answer = run(server.with_history_tools([TODO], req))
        self.assertEqual(names, ["Bash"])
        self.assertEqual(answer, "")

    def test_responses_function_call_items_count(self):
        req = {"input": [{"type": "message", "role": "user", "content": "go"},
                         {"type": "function_call", "name": "Bash", "call_id": "c1", "arguments": "{}"}]}
        names, answer = run(server.with_history_tools([TODO], req))
        self.assertEqual(names, ["Bash"])
        self.assertEqual(answer, "")

    def test_responses_namespace_is_part_of_the_name(self):
        req = {"input": [{"type": "function_call", "namespace": "mcp", "name": "Bash", "call_id": "c1", "arguments": "{}"}]}
        self.assertEqual([t["name"] for t in server.with_history_tools([TODO], req)], ["TodoWrite", "mcp.Bash"])

    def test_the_other_routes_without_history_stay_text(self):
        names, answer = run(server.with_history_tools([TODO], {"input": [{"type": "message", "role": "user", "content": "go"}]}))
        self.assertEqual(names, [])
        self.assertIn("<tool_call>", answer)

    def test_odd_requests_are_left_alone(self):
        self.assertEqual(server.with_history_tools([TODO], None), [TODO])
        self.assertEqual(server.with_history_tools([TODO], {"messages": [None, {"role": "assistant", "tool_calls": [None, {}]}]}), [TODO])



class PrefixedNames(unittest.TestCase):
    """#4751: `tools.write` for a declared `write` (a programmatic-tool-calling harness shows the model `tools.write(...)`)."""

    WRITE = {"name": "write", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}}
    TEXT = ("<tool_call>\n<function=tools.write>\n<parameter=file_path>/a/b.py</parameter>\n"
            "<parameter=content>x = 1\n</parameter>\n</function>\n</tool_call>")

    def calls(self, tools, text=None):
        p = OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True, declared_only=True)
        evs = p.feed(text or self.TEXT) + p.finish("stop")
        return [e.call for e in evs if e.kind == "tool_call"], "".join(e.text for e in evs if e.kind == "content")

    def test_the_prefix_is_read_as_the_declared_tool(self):
        calls, answer = self.calls([self.WRITE])
        self.assertEqual([(c.name, c.arguments["file_path"]) for c in calls], [("write", "/a/b.py")])
        self.assertEqual(answer, "")

    def test_functions_prefix_too(self):
        calls, _ = self.calls([self.WRITE], self.TEXT.replace("tools.write", "functions.write"))
        self.assertEqual([c.name for c in calls], ["write"])

    def test_an_undeclared_name_stays_text(self):
        calls, answer = self.calls([self.WRITE], self.TEXT.replace("tools.write", "tools.delete"))
        self.assertEqual(calls, [])
        self.assertIn("<tool_call>", answer)

    def test_a_declared_dotted_name_wins(self):
        dotted = {"name": "tools.write", "parameters": self.WRITE["parameters"]}
        calls, _ = self.calls([self.WRITE, dotted])
        self.assertEqual([c.name for c in calls], ["tools.write"])


class ToolSearchAlias(unittest.TestCase):
    """One-way alias from model XML `tool_search` to declared `tool_search_tool` with a string `query`."""

    TOOL = {"name": "tool_search_tool", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}
    TEXT = "<tool_call> <function=tool_search> <parameter=query> browser snapshot </parameter> </function> </tool_call>"

    def parse(self, tools, text=None, chunked=False):
        parser = OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True, declared_only=True)
        source = self.TEXT if text is None else text
        chunks = source if chunked else (source,)
        events = []
        for chunk in chunks:
            events.extend(parser.feed(chunk))
        events.extend(parser.finish("stop"))
        starts = [event.call.name for event in events if event.kind == "tool_start"]
        calls = [event.call for event in events if event.kind == "tool_call"]
        answer = "".join(event.text for event in events if event.kind == "content")
        return starts, calls, answer

    def test_aliases_to_tool_search_tool_in_one_chunk_and_char_chunks(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                starts, calls, answer = self.parse([self.TOOL], chunked=chunked)
                self.assertEqual(starts, ["tool_search_tool"])
                self.assertEqual([(c.name, c.arguments["query"]) for c in calls],
                                 [("tool_search_tool", " browser snapshot ")])
                self.assertEqual(answer, "")

    def test_exact_declaration_wins_when_both_present(self):
        exact = {"name": "tool_search", "parameters": self.TOOL["parameters"]}
        starts, calls, answer = self.parse([self.TOOL, exact])
        self.assertEqual(starts, ["tool_search"])
        self.assertEqual([(c.name, c.arguments["query"]) for c in calls], [("tool_search", " browser snapshot ")])
        self.assertEqual(answer, "")

    def test_text_preserved_with_no_declaration(self):
        starts, calls, answer = self.parse([TODO])
        self.assertEqual(starts, [])
        self.assertEqual(calls, [])
        self.assertEqual(answer, self.TEXT)

    def test_alias_is_one_way(self):
        exact = {"name": "tool_search", "parameters": self.TOOL["parameters"]}
        text = self.TEXT.replace("function=tool_search", "function=tool_search_tool")
        starts, calls, answer = self.parse([exact], text=text)
        self.assertEqual(starts, [])
        self.assertEqual(calls, [])
        self.assertEqual(answer, text)

    def test_text_preserved_with_non_string_query(self):
        non_string = {"name": "tool_search_tool",
                      "parameters": {"type": "object", "properties": {"query": {"type": "integer"}}}}
        starts, calls, answer = self.parse([non_string])
        self.assertEqual(starts, [])
        self.assertEqual(calls, [])
        self.assertEqual(answer, self.TEXT)

    def test_text_preserved_when_alternate_collides_with_other_tool_search(self):
        other = {"name": "other.tool_search", "parameters": self.TOOL["parameters"]}
        for tools in ([self.TOOL, other], [other, self.TOOL]):
            with self.subTest(tools=[t["name"] for t in tools]):
                starts, calls, answer = self.parse(tools)
                self.assertEqual(starts, [])
                self.assertEqual(calls, [])
                self.assertEqual(answer, self.TEXT)


if __name__ == "__main__":
    unittest.main()
