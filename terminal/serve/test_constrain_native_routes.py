"""CPU HTTP integration: real route, streaming parser, and speculative mock protocol.
No external tool invocation, model, or GPU process. All requests use an ephemeral loopback port.
"""
import json
import os
import unittest
import urllib.request
from unittest.mock import patch

from serve import constrain as C
from serve.test_constrain import Http, MTPWindowMock
from serve.test_constrain_qwen_xml import TagTokenizer, CALL, TOOLS


class FullTagTokenizer(TagTokenizer):
    # Model both single special cuts; the ordinary ByteTokenizer's text THINK_END
    # otherwise accidentally cuts every token ending in '>'.
    SPECIALS = list(dict.fromkeys(TagTokenizer.SPECIALS + ["</think>", "</tool_call>"]))


class InspectingMock(MTPWindowMock):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.observed_constraint = (sampling or {}).get(C.KEY)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


@unittest.skipUnless(C.available(), "llguidance not installed")
class NativeRoutes(Http):
    tok = FullTagTokenizer()
    second = CALL.replace("read_file>", "read_file_extra>").replace("x.txt", "z.txt")
    body = "Plan: inspect matching files.\n\n" + CALL + "\n" + second
    tools = [{"type": "function", "function": t} for t in TOOLS]

    def setUp(self):
        env = patch.dict(os.environ, {"STRATA_TOOL_MASK":"1", "STRATA_TOOL_NAME_ENUM":"1"})
        env.start(); self.addCleanup(env.stop)
        eng = InspectingMock(self.tok, self.body, max_context=16384)
        eng.supports_mask = True
        self.start(eng)
        # The real default compatibility template is XML; Qwen4 production family
        # uses the same native envelope. Use the actual Service route, not a bypass.
        self.svc.family = "qwen4"

    def request(self, **kw):
        return {"messages":[{"role":"user","content":"Read two synthetic fixtures."}],
                "tools":self.tools,"max_tokens":512,"reasoning_effort":"none", **kw}

    def stream(self, **kw):
        req = urllib.request.Request(self.base+"/v1/chat/completions",data=json.dumps(self.request(stream=True,**kw)).encode(),
                                     headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=30) as resp:
            raw=resp.read()
        rows=[l[5:].strip() for l in raw.decode("utf8").splitlines() if l.startswith("data:")]
        self.assertTrue(rows and rows[-1]=="[DONE]")
        out=[json.loads(l) for l in rows[:-1]]
        self.assertTrue(all("error" not in r for r in out))
        calls={};reasoning=[];finish=[];content=[]
        for r in out:
            for choice in r.get("choices",[]):
                d=choice.get("delta",{})
                if choice.get("finish_reason"):
                    finish.append(choice["finish_reason"])
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
                for t in d.get("tool_calls") or []:
                    row=calls.setdefault(t["index"], {"name":"", "arguments":""})
                    for key in row:
                        row[key] += t.get("function",{}).get(key) or ""
        return [(v["name"],json.loads(v["arguments"])) for _,v in sorted(calls.items())], "".join(reasoning), "".join(content), finish

    def test_stream_two_native_calls_and_free_release(self):
        calls,reasoning,content,finish=self.stream()
        self.assertEqual(calls, [("read_file",{"path":"x.txt"}),("read_file_extra",{"path":"z.txt"})])
        self.assertIn("Plan:",content)
        self.assertIn("tool_calls",finish)
        self.assertEqual(self.engine.observed_constraint.failed,"tool call")
        kinds=[r.split()[0] for r in self.engine.mask_log]
        self.assertIn("MK", kinds);self.assertIn("MKN", kinds)
        self.assertIn("MF", kinds)
        self.assertTrue(all(k=="MF" for k in kinds[kinds.index("MF"):]))
        self.assertIn(self.tok.encode("</tool_call>",parse_special=True)[0],self.engine.emitted)

    def test_thinking_stream_then_call_and_explicit_cut(self):
        self.engine.scripts=[self.tok.encode("Plan privately for synthetic fixture.</think>\n\n"+self.body,parse_special=True)+self.tok.encode("<|im_end|>",parse_special=True)]
        self.engine.script=self.engine.scripts[0]
        calls,reasoning,content,finish=self.stream(reasoning_effort="high")
        self.assertEqual(calls, [("read_file",{"path":"x.txt"}),("read_file_extra",{"path":"z.txt"})])
        self.assertIn("Plan privately",reasoning)
        self.assertTrue(any(r.startswith("MF cut=") for r in self.engine.mask_log))
        self.assertTrue(any(r.startswith("MKN") for r in self.engine.mask_log))

    def test_fallback_compile_has_no_mask_but_retains_tool_calls(self):
        with patch.object(C,"grammar",side_effect=ValueError("synthetic matcher build fault")):
            code, r = self.post("/v1/chat/completions", self.request())
        self.assertEqual(code,200,r)
        self.assertIsNone(self.engine.observed_constraint)
        self.assertEqual([x["function"]["name"] for x in r["choices"][0]["message"]["tool_calls"]],
                         ["read_file","read_file_extra"])

if __name__ == "__main__":
    unittest.main()
