"""#10203: a tool call whose parameters have no `</parameter>` closer (Hy4-Flash wrote `<parameter=oldString>` + value, `<parameter=newString>` + value,
`<parameter=path>` + value and `</tool_call>`, with neither `</parameter>` nor `</function>`) came back as text and the turn stopped.  With tool_call_recovery
on (`recover`), a value now ends where the next declared, not yet set parameter opens on a line of its own, and the last one at the call's own closing
tag when nothing or another call follows it.

The text of the issue is the first case.  Every feed is whole, 1, 2 and 7 characters at a time, with the streamed arguments on and off; the arguments
streamed are the arguments of the final call.  The rules that keep a quoted call format in a value (#4701, #5756, #5883) are pinned at the end.

    python -m unittest serve.test_parser_no_closers
"""
import json
import unittest

from serve.frontend import OutputParser, param_end

S, I = {"type": "string"}, {"type": "integer"}
EDIT = {"name": "edit", "parameters": {"type": "object", "properties": {"oldString": S, "newString": S, "path": S}}}
READ = {"name": "read", "parameters": {"type": "object", "properties": {"path": S, "limit": I}}}
TOOLS = [EDIT, READ]

# the issue's call: the three parameters, no `</parameter>`, no `</function>`
ISSUE = ("<tool_call>\n<function=edit>\n<parameter=oldString>\n\tif err != nil {\n\t\treturn err\n\t}\n<parameter=newString>\n\tif err != nil {\n"
         "\t\treturn fmt.Errorf(\"report: %w\", err)\n\t}\n<parameter=path>\n/home/user/proj/report_release.go\n</tool_call>")
ISSUE_ARGS = {"oldString": "\tif err != nil {\n\t\treturn err\n\t}", "newString": "\tif err != nil {\n\t\treturn fmt.Errorf(\"report: %w\", err)\n\t}",
              "path": "/home/user/proj/report_release.go"}


def run(text, step, stream, recover=True, finish="stop", tools=TOOLS, thinking=False):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=stream, recover=recover)
    ev = []
    for k in range(0, len(text), step):
        ev += p.feed(text[k:k + step])
    ev += p.finish(finish)
    return ev


def calls(ev):
    return [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]


def kind(ev, k):
    return "".join(e.text for e in ev if e.kind == k)


class Base(unittest.TestCase):
    def each(self, text, **kw):
        for step in (1, 2, 7, 100000):
            for stream in (False, True):
                yield f"step={step} stream={stream}", run(text, step, stream, **kw), stream


class Issue(Base):
    def test_the_text_of_the_issue(self):
        for where, ev, stream in self.each(ISSUE):
            self.assertEqual(calls(ev), [("edit", ISSUE_ARGS)], where)
            self.assertEqual(kind(ev, "content"), "", where)

    def test_the_issue_reproduction_as_written(self):
        # `p = OutputParser(thinking=False, tools=tools, recover=True); events = p.feed(TEXT) + p.finish("stop")`
        p = OutputParser(thinking=False, tools=TOOLS, recover=True)
        ev = p.feed(ISSUE) + p.finish("stop")
        self.assertEqual(calls(ev), [("edit", ISSUE_ARGS)])
        self.assertEqual([e.kind for e in ev if e.kind == "content"], [])

    def test_the_streamed_arguments_are_the_final_arguments(self):
        for step in (1, 2, 7, 100000):
            ev = run(ISSUE, step, True)
            streamed = json.loads("".join(e.text for e in ev if e.kind == "tool_args"))
            self.assertEqual(streamed, ISSUE_ARGS, step)
            self.assertEqual(calls(ev), [("edit", ISSUE_ARGS)], step)
            self.assertEqual(len([e for e in ev if e.kind == "tool_start"]), 1, step)

    def test_the_text_before_it_stays_the_answer(self):
        for where, ev, stream in self.each("I will edit the file.\n\n" + ISSUE):
            self.assertEqual(calls(ev), [("edit", ISSUE_ARGS)], where)
            self.assertEqual(kind(ev, "content"), "I will edit the file.", where)


class Shapes(Base):
    def test_the_function_closer_is_there_the_parameter_closers_are_not(self):
        t = "<tool_call>\n<function=edit>\n<parameter=oldString>\nA\n<parameter=newString>\nB\n<parameter=path>\nC\n</function>\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"oldString": "A", "newString": "B", "path": "C"})], where)

    def test_only_the_last_closer_is_missing(self):
        t = "<tool_call>\n<function=edit>\n<parameter=oldString>\nA\n</parameter>\n<parameter=newString>\nB\n</parameter>\n<parameter=path>\nC\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"oldString": "A", "newString": "B", "path": "C"})], where)

    def test_a_closer_after_the_next_opener_is_a_quoted_pair_as_before(self):
        # the model closed SOME of them: a `</parameter>` that comes after an opener of a declared parameter is the reading of #5756 / #4701 (a documented
        # format in the value, and this text has the same shape); only a call with no closer between its openers and its end is read as the issue's
        t = ("<tool_call>\n<function=edit>\n<parameter=oldString>\nA\n<parameter=newString>\nB\n</parameter>\n<parameter=path>\nC\n</parameter>\n"
             "</function>\n</tool_call>")
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"oldString": "A\n<parameter=newString>\nB", "path": "C"})], where)

    def test_one_parameter_and_no_closer(self):
        t = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/a.go\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("read", {"path": "src/a.go"})], where)

    def test_a_number_without_its_closer(self):
        t = "<tool_call>\n<function=read>\n<parameter=limit>\n25\n<parameter=path>\nsrc/a.go\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("read", {"limit": 25, "path": "src/a.go"})], where)

    def test_two_calls_in_a_row(self):
        t = ISSUE + "\n" + ISSUE.replace("report_release.go", "other.go")
        for where, ev, stream in self.each(t):
            self.assertEqual([c[1]["path"] for c in calls(ev)], ["/home/user/proj/report_release.go", "/home/user/proj/other.go"], where)
            self.assertEqual(kind(ev, "content"), "", where)

    def test_the_call_in_the_batch_of_one_wrapper(self):
        t = ("<tool_call>\n<function=read>\n<parameter=path>\na.go\n</function>\n<function=read>\n<parameter=path>\nb.go\n</function>\n</tool_call>")
        for where, ev, stream in self.each(t):
            self.assertEqual([c[1]["path"] for c in calls(ev)], ["a.go", "b.go"], where)

    def test_crlf_line_breaks(self):
        t = ISSUE.replace("\n", "\r\n")
        for step in (1, 7, 100000):
            for stream in (False, True):
                ev = run(t, step, stream)
                got = calls(ev)
                self.assertEqual([c[0] for c in got], ["edit"], (step, stream))
                self.assertEqual(got[0][1]["path"].strip(), "/home/user/proj/report_release.go", (step, stream))

    def test_param_end_of_the_issue(self):
        # the walk's own answer for the first value of the issue: it ends where `<parameter=newString>` opens its line
        text = ISSUE.split("<parameter=oldString>", 1)[1]
        end = param_end(text, final=True, name="oldString", allow_reopen=True, names={"newString", "path"})
        self.assertEqual(text[:end], "\n\tif err != nil {\n\t\treturn err\n\t}\n")
        self.assertEqual(param_end(text, final=True, name="oldString", allow_reopen=True, names=None), -1)


class StaysAsBefore(Base):
    def test_a_cut_call_is_still_the_text_it_was(self):
        # no closing tag of the call at all: the output ended inside it
        t = ISSUE.rsplit("</tool_call>", 1)[0]
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [], where)

    def test_a_call_cut_by_max_tokens(self):
        for where, ev, stream in self.each(ISSUE, finish="length"):
            self.assertLessEqual(len(calls(ev)), 1, where)

    def test_without_recovery(self):
        for step in (7, 100000):
            ev = run(ISSUE, step, False, recover=False)
            self.assertEqual(calls(ev), [], step)
            self.assertEqual(kind(ev, "content"), ISSUE, step)

    def test_a_pair_quoted_in_a_value_is_part_of_it(self):
        # #5756: `<parameter=path>` + value + its own closer on one line inside a value is a quoted pair, not the next parameter
        t = ("<tool_call>\n<function=edit>\n<parameter=newString>\nsee\n<parameter=path>docs/a.md</parameter>\nabove\n</parameter>\n"
             "<parameter=path>\nreal.md\n</parameter>\n</function>\n</tool_call>")
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"newString": "see\n<parameter=path>docs/a.md</parameter>\nabove", "path": "real.md"})], where)

    def test_an_opener_that_is_not_a_declared_parameter_is_part_of_the_value(self):
        t = "<tool_call>\n<function=edit>\n<parameter=newString>\nusage:\n<parameter=bogus>\nx\n</parameter>\n</function>\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"newString": "usage:\n<parameter=bogus>\nx"})], where)

    def test_an_opener_in_the_middle_of_a_line_is_part_of_the_value(self):
        t = ("<tool_call>\n<function=edit>\n<parameter=newString>\nwrite <parameter=path>\nnext line\n</parameter>\n"
             "<parameter=path>\nreal.md\n</parameter>\n</function>\n</tool_call>")
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"newString": "write <parameter=path>\nnext line", "path": "real.md"})], where)

    def test_a_file_that_documents_the_call_format_is_a_value(self):
        # #4701: `</parameter>` + `</function>` + `</tool_call>` on lines of their own inside a value, and the real closers after them
        doc = "Example:\n<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>\nend of the example."
        t = "<tool_call>\n<function=edit>\n<parameter=newString>\n" + doc + "\n</parameter>\n</function>\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"newString": doc})], where)

    def test_closing_tags_on_lines_of_their_own_in_a_value_with_a_closer_after_them(self):
        doc = "line one\n</function>\n</tool_call>\nline two"
        t = "<tool_call>\n<function=edit>\n<parameter=newString>\n" + doc + "\n</parameter>\n</function>\n</tool_call>"
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"newString": doc})], where)

    def test_a_call_with_all_its_closers_is_unchanged(self):
        t = ("<tool_call>\n<function=edit>\n<parameter=oldString>\nA\n</parameter>\n<parameter=newString>\nB\n</parameter>\n"
             "<parameter=path>\nC\n</parameter>\n</function>\n</tool_call>")
        for where, ev, stream in self.each(t):
            self.assertEqual(calls(ev), [("edit", {"oldString": "A", "newString": "B", "path": "C"})], where)

    def test_a_long_value_streams_before_the_call_ends(self):
        body = "".join(f"line {k}\n" for k in range(200))
        t = "<tool_call>\n<function=edit>\n<parameter=newString>\n" + body + "<parameter=path>\nx\n</tool_call>"
        ev = run(t, 5, True)
        first_call = next(i for i, e in enumerate(ev) if e.kind == "tool_call")
        args_before = "".join(e.text for e in ev[:first_call] if e.kind == "tool_args")
        self.assertIn("line 100", args_before)
        self.assertEqual(calls(ev), [("edit", {"newString": body.rstrip("\n"), "path": "x"})])


class Dialects(unittest.TestCase):
    def test_hy4_text_spelling(self):
        from serve.frontend import Hy4OutputParser
        for step in (1, 7, 100000):
            p = Hy4OutputParser(thinking=False, tools=TOOLS, stream_tools=True, recover=True)
            ev = []
            for k in range(0, len(ISSUE), step):
                ev += p.feed(ISSUE[k:k + step])
            ev += p.finish("stop")
            self.assertEqual(calls(ev), [("edit", ISSUE_ARGS)], step)

    def test_the_json_form_of_the_wrapper(self):
        from serve.frontend import JsonOutputParser
        t = '<tool_call>\n{"name": "read", "arguments": {"path": "a.go", "limit": 3}}\n</tool_call>'
        for step in (1, 7, 100000):
            p = JsonOutputParser(thinking=False, tools=TOOLS, stream_tools=True)
            ev = []
            for k in range(0, len(t), step):
                ev += p.feed(t[k:k + step])
            ev += p.finish("stop")
            self.assertEqual(calls(ev), [("read", {"path": "a.go", "limit": 3})], step)


if __name__ == "__main__":
    unittest.main()
