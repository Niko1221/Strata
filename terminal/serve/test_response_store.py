"""Opt-in Responses continuations using the existing mock engine (no GPU or model)."""
import concurrent.futures
import importlib.util
import json
import unittest

from serve.response_store import ResponseStore
from serve.responses import ResponsesError
from serve.test_responses import ANSWER, CALL, TOOLS, Server


class Store(unittest.TestCase):
    def save(self, store, response_id, text="answer", **req):
        response = {"id": response_id, "store": True, "status": "completed",
                    "output": [{"role": "assistant", "content": text}]}
        store.save({"input": "question", **req}, response, None)
        return response

    def replay(self, store, response_id):
        return store.prepare({"previous_response_id": response_id, "input": "next"}, None)["input"]

    def test_expiry_count_and_byte_limits(self):
        now = [0]
        store = ResponseStore(10000, ttl_seconds=10, max_entries=2, clock=lambda: now[0])
        self.save(store, "a")
        self.save(store, "b")
        self.save(store, "c")
        with self.assertRaises(ResponsesError):
            self.replay(store, "a")
        one = store.bytes_used // 2
        now[0] = 10
        with self.assertRaises(ResponsesError) as e:
            self.replay(store, "b")
        self.assertEqual((e.exception.status, store.bytes_used), (404, 0))
        store = ResponseStore(one + 1)
        self.save(store, "a")
        self.save(store, "b")
        with self.assertRaises(ResponsesError):
            self.replay(store, "a")
        with self.assertRaises(ResponsesError) as e:
            self.save(store, "large", "字" * 10000)
        self.assertEqual(e.exception.status, 413)
        self.assertLessEqual(store.bytes_used, store.max_bytes)
        self.assertEqual(self.replay(store, "b")[1]["content"], "answer")

    def test_copy_and_concurrent_accounting(self):
        store = ResponseStore(10000)
        items = [{"role": "user", "content": "original"}]
        saved = self.save(store, "a", input=items)
        items[0]["content"] = "mutated"
        saved["output"].clear()
        self.replay(store, "a")[0]["content"] = "mutated"
        self.assertEqual(self.replay(store, "a")[0]["content"], "original")
        def round_trip(n):
            self.save(store, str(n))
            self.assertEqual(self.replay(store, str(n))[1]["content"], "answer")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(round_trip, range(64)))
        self.assertEqual(store.bytes_used, sum(len(blob) for _, blob in store.records.values()))
        self.assertLessEqual(store.bytes_used, store.max_bytes)

    def test_invalid_limits(self):
        for values in ({"max_bytes": 0}, {"max_bytes": True}, {"max_bytes": 100, "max_entries": 0},
                       {"max_bytes": 100, "ttl_seconds": 0}, {"max_bytes": 100, "ttl_seconds": float("nan")}):
            with self.assertRaises(ValueError):
                ResponseStore(**values)


class StoredOverHttp(Server):
    def setUp(self):
        super().setUp()
        self.svc.responses_store = ResponseStore(1024 * 1024)

    def test_default_off_is_unchanged(self):
        self.svc.responses_store = None
        for field in ({}, {"store": True}, {"store": "false"}, {"previous_response_id": ""}):
            code, result = self.post({"input": "hi", **field})
            self.assertEqual((code, result["store"], result["previous_response_id"]), (200, False, None))
        code, error = self.post({"input": "hi", "previous_response_id": "resp_x"})
        self.assertEqual((code, error["error"]["param"], error["error"]["code"]),
                         (400, "previous_response_id", "unsupported_parameter"))

    def test_continuation_prompt_matches_full_history_and_instructions_are_not_inherited(self):
        _, first = self.post({"input": "first question", "instructions": "old instructions"})
        self.assertTrue(first["store"])
        code, second = self.post({"previous_response_id": first["id"], "input": "follow-up",
                                  "instructions": "new instructions", "store": False})
        self.assertEqual(code, 200, second)
        self.assertEqual((second["previous_response_id"], second["store"]), (first["id"], False))
        replayed = self.engine.last_prompt[:]
        self.assertNotIn("old instructions", self.tok.decode(replayed))
        self.post({"input": [{"role": "user", "content": "first question"}, *first["output"],
                             {"role": "user", "content": "follow-up"}],
                   "instructions": "new instructions", "store": False})
        self.assertEqual(replayed, self.engine.last_prompt)
        self.assertEqual(self.post({"previous_response_id": second["id"], "input": "next"})[0], 404)

    def test_tool_result_continuation_matches_full_history(self):
        self.engine.scripts = [self.tok.encode(s + "<|im_end|>", parse_special=True) for s in (CALL, ANSWER, ANSWER)]
        _, first = self.post({"input": "read a.txt", "tools": TOOLS})
        before = self.engine.last_prompt[:]
        call = next(x for x in first["output"] if x["type"] == "function_call")
        result = {"type": "function_call_output", "call_id": call["call_id"], "output": "UNIQUE_TOOL_RESULT"}
        code, second = self.post({"tools": TOOLS, "input": [result], "previous_response_id": first["id"]})
        self.assertEqual(code, 200, second)
        replayed = self.engine.last_prompt[:]
        code, whole = self.post({"tools": TOOLS, "store": False, "input": [
            {"role": "user", "content": "read a.txt"}, *first["output"], result]})
        self.assertEqual(code, 200, whole)
        self.assertEqual(replayed, self.engine.last_prompt)
        self.assertEqual(replayed[:len(before)], before)

    def test_streamed_continuation_and_independent_branches(self):
        self.svc.responses_store = ResponseStore(1024 * 1024, max_entries=2)
        _, streamed = self.post({"input": "root question", "stream": True})
        self.assertEqual(streamed[-1]["type"], "response.completed")
        first = streamed[-1]["response"]
        _, left = self.post({"previous_response_id": first["id"], "input": "left branch"})
        _, right = self.post({"previous_response_id": first["id"], "input": "right branch"})
        self.assertNotIn("left branch", self.tok.decode(self.engine.last_prompt))
        self.assertTrue(right["store"])
        self.assertEqual(self.post({"previous_response_id": first["id"], "input": "evicted"})[0], 404)
        code, response = self.post({"previous_response_id": left["id"], "input": "third turn"})
        self.assertEqual(code, 200, response)
        prompt = self.tok.decode(self.engine.last_prompt)
        for text in ("root question", "left branch", "third turn"):
            self.assertIn(text, prompt)
        self.assertNotIn("right branch", prompt)

    def test_api_key_isolation(self):
        self.svc.api_key = ["first-key", "second-key"]
        first = {"Authorization": "Bearer first-key"}
        second = {"Authorization": "Bearer second-key"}
        code, response = self.post({"input": "private"}, headers=first)
        self.assertEqual(code, 200, response)
        body = {"previous_response_id": response["id"], "input": "continue"}
        self.assertEqual(self.post(body, headers=second)[0], 404)
        self.assertEqual(self.post(body)[0], 401)
        self.assertEqual(self.post(body, headers=first)[0], 200)

    def test_invalid_ids_and_oversize_storage(self):
        for fields, expected in (({"previous_response_id": "missing"}, 404),
                                 ({"previous_response_id": 4}, 400), ({"store": "true"}, 400)):
            self.assertEqual(self.post({"input": "hi", **fields})[0], expected)
        self.svc.responses_store = ResponseStore(100)
        self.assertEqual(self.post({"input": "x" * 200})[0], 413)
        self.assertEqual(self.post({"input": "hi"})[0], 413)
        code, events = self.post({"input": "hi", "stream": True})
        self.assertEqual((code, events[-1]["type"]), (200, "response.failed"))
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertFalse(self.svc.responses_store.records)
        self.assertEqual(self.post({"input": "hi", "store": False})[0], 200)

    def test_incomplete_and_title_responses_are_stored(self):
        code, incomplete = self.post({"input": "hi", "max_output_tokens": 1})
        self.assertEqual((code, incomplete["status"]), (200, "incomplete"))
        self.assertEqual(self.post({"input": "next", "previous_response_id": incomplete["id"]})[0], 200)
        self.svc.codex_thread_titles = True
        meta = json.dumps({"thread_source": "thread_title"})
        code, title = self.post({"input": "User prompt:\nhello", "client_metadata": {"x-codex-turn-metadata": meta}})
        self.assertEqual((code, title["store"]), (200, True))
        self.assertEqual(self.post({"input": "next", "previous_response_id": title["id"]})[0], 200)

    @unittest.skipUnless(importlib.util.find_spec("openai"), "OpenAI SDK is optional")
    def test_sdk_continuation(self):
        from openai import DefaultHttpxClient, OpenAI
        client = OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="unused",
                        http_client=DefaultHttpxClient(trust_env=False))
        self.addCleanup(client.close)
        first = client.responses.create(model="m", input="first", store=True)
        second = client.responses.create(model="m", input="second", previous_response_id=first.id)
        self.assertEqual(second.previous_response_id, first.id)
        self.assertIn("first", self.tok.decode(self.engine.last_prompt))
        self.assertIn("second", self.tok.decode(self.engine.last_prompt))
