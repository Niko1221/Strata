"""Tests for DeepSeek-V4.1 restore-point GEN hints (`shared=`, `marks=`, `tail=`) wired from `terminal/serve/`.

Verifies:
- `dsv41_kind.boundary_token_ids` and `dsv41_kind.restore_hints` boundary invariants (1024 min, `len(ids) - 2` upper
  bound for `shared=`, tail `[max(1024, len(ids) - 512), len(ids) - 16)` scan with >= 256 spacing for `marks=`,
  `tail=len(ids) - 512` fallback when `marks=` is empty and `len(ids) >= 2048`, `pin=`/`shared=` deduplication)
- `StrataEngine.sampling_keys` formatting, type validation, and suppression for non-dsv41 / split engines
- `Service._prepare` automatic population, client-injection stripping, `strata_checkpoint=False` / image / `strata_prefix`
  respect, and tokenizer-swap cache refresh
- End-to-end `GEN` wire-line emission for single-slot and `--parallel N` `strata-dsv41` plus `run_with_mcp` round-2
  stale-hint stripping
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import dsml, dsv41_kind, frontend, server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, run_with_mcp, serve  # noqa: E402

USER_ID = 9001
ASST_ID = 9002


class Ds4ByteTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        dsv41_kind.USER_TURN_TEXT,
        dsv41_kind.ASSISTANT_TURN_TEXT,
    ]


class RecordingDsv41MockEngine(MockEngine):
    def __init__(self, tok, script, *, dsv41=True, max_context=32768):
        super().__init__(tok, script, max_context=max_context)
        self.dsv41_engine = dsv41
        self.seen_sampling: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen_sampling.append(dict(sampling or {}))
        return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


FAKE_DSV41_LOG = r'''import sys
args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
log_path = args[args.index("--log") + 1]
eos = int(args[args.index("--eos") + 1])
if slots > 1:
    print(f"READY 32768 stop multi={slots}", flush=True)
else:
    print("READY 32768 stop", flush=True)
with open(log_path, "a", encoding="utf-8") as log:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line.startswith("GEN "):
            parts = line.split()
            ids = parts[-1].split(",")
            keys = " ".join(parts[:-1])
            log.write(f"{keys} LEN={len(ids)}\n")
            log.flush()
            rid = None
            for tok in parts[2:-1]:
                if tok.startswith("rid="):
                    rid = tok[4:]
            if rid is not None:
                print(f"T {rid} {ord('o')}", flush=True)
                print(f"T {rid} {ord('k')}", flush=True)
                print(f"T {rid} {eos}", flush=True)
                print(f"DONE {rid} 3 {len(ids)} 1.0 1.0 stop 0 0 0 0 0", flush=True)
            else:
                print(f"T {ord('o')}", flush=True)
                print(f"T {ord('k')}", flush=True)
                print(f"T {eos}", flush=True)
                print(f"DONE 3 {len(ids)} 1.0 1.0 stop 0 0 0 0 0", flush=True)
'''


class RestoreHintsUnitTests(unittest.TestCase):
    def test_boundary_token_ids_resolution(self):
        tok = Ds4ByteTokenizer()
        uid, aid = dsv41_kind.boundary_token_ids(tok)
        self.assertEqual(uid, 256 + Ds4ByteTokenizer.SPECIALS.index(dsv41_kind.USER_TURN_TEXT))
        self.assertEqual(aid, 256 + Ds4ByteTokenizer.SPECIALS.index(dsv41_kind.ASSISTANT_TURN_TEXT))
        # ByteTokenizer encodes multi-byte UTF-8 without single-token special IDs -> (None, None).
        self.assertEqual(dsv41_kind.boundary_token_ids(ByteTokenizer()), (None, None))

        class BadTok:
            def encode(self, *_a, **_kw):
                raise RuntimeError("boom")

        self.assertEqual(dsv41_kind.boundary_token_ids(BadTok()), (None, None))

    def test_shared_bounds_and_first_user_only(self):
        # Too short (< 1026): empty.
        self.assertEqual(dsv41_kind.restore_hints([1] * 1025, (USER_ID, ASST_ID)), {})
        # Exact lower bound 1024 on length 1027 -> shared=1024 (1024 < 1027 - 2 = 1025).
        ids = [7] * 1027
        ids[1024] = USER_ID
        self.assertEqual(dsv41_kind.restore_hints(ids, (USER_ID, ASST_ID)), {"strata_dsv41_shared": 1024})
        # pos == len(ids) - 2 is excluded (must be < len(ids) - 2).
        ids_edge = [7] * 1026
        ids_edge[1024] = USER_ID
        self.assertEqual(dsv41_kind.restore_hints(ids_edge, (USER_ID, ASST_ID)), {})
        # pos == 1023 is below STRATA_DS4_PREFIX_MIN (1024): Turn 2's USER_ID at 1500 must NOT become shared=.
        ids_short_sys = [7] * 1800
        ids_short_sys[1023] = USER_ID
        ids_short_sys[1500] = USER_ID
        hints = dsv41_kind.restore_hints(ids_short_sys, (USER_ID, ASST_ID))
        self.assertNotIn("strata_dsv41_shared", hints)
        self.assertEqual(hints.get("strata_dsv41_marks"), [1500])

    def test_marks_window_spacing_order_and_dedup(self):
        # n=3000 -> tail window [2488, 2984).
        ids = [7] * 3000
        ids[1600] = USER_ID          # shared
        ids[2400] = USER_ID          # before window (< 2488) -> ignored
        ids[2520] = ASST_ID          # kept (2800 - 2520 = 280 >= 256)
        ids[2700] = USER_ID          # skipped (2800 - 2700 = 100 < 256)
        ids[2800] = ASST_ID          # kept (newest inside [2488, 2984))
        ids[2984] = USER_ID          # at hi (len - 16) -> excluded
        ids[2990] = ASST_ID          # after hi -> excluded
        hints = dsv41_kind.restore_hints(ids, (USER_ID, ASST_ID))
        self.assertEqual(hints, {"strata_dsv41_shared": 1600, "strata_dsv41_marks": [2520, 2800]})
        # No tail= when marks= is non-empty.
        self.assertNotIn("strata_dsv41_tail", hints)

    def test_tail_fallback_and_collision_avoidance(self):
        # No marks in tail window, n=2047 (< 2048) -> no tail=.
        ids_short = [7] * 2047
        ids_short[1200] = USER_ID
        self.assertEqual(dsv41_kind.restore_hints(ids_short, (USER_ID, ASST_ID)), {"strata_dsv41_shared": 1200})
        # n=2048 -> tail = 2048 - 512 = 1536.
        ids = [7] * 2048
        ids[1200] = USER_ID
        self.assertEqual(
            dsv41_kind.restore_hints(ids, (USER_ID, ASST_ID)),
            {"strata_dsv41_shared": 1200, "strata_dsv41_tail": 1536},
        )
        # shared == 1536 collides with tail == 1536 -> tail omitted, marks also excludes 1536.
        ids_same = [7] * 2048
        ids_same[1536] = USER_ID
        self.assertEqual(dsv41_kind.restore_hints(ids_same, (USER_ID, ASST_ID)), {"strata_dsv41_shared": 1536})
        # Explicit pin_pos suppresses shared= and deduplicates from marks=/tail=.
        ids_pin = [7] * 2048
        ids_pin[1200] = USER_ID
        self.assertEqual(
            dsv41_kind.restore_hints(ids_pin, (USER_ID, ASST_ID), pin_pos=1536),
            {},
        )
        self.assertEqual(
            dsv41_kind.restore_hints(ids_pin, (USER_ID, ASST_ID), pin_pos=1200),
            {"strata_dsv41_tail": 1536},
        )


class SamplingKeysAndPrepareTests(unittest.TestCase):
    def test_sampling_keys_formatting_validation_and_engine_isolation(self):
        req = {"strata_dsv41_shared": 1400, "strata_dsv41_marks": [2600, 2900], "strata_dsv41_tail": 2488}
        toks = StrataEngine.sampling_keys(req).split()
        self.assertIn("shared=1400", toks)
        self.assertIn("marks=2600,2900", toks)
        self.assertIn("tail=2488", toks)
        for kw in ({"split": True}, {"hy4": True}, {"inkling": True}, {"ling32": True}, {"nemochonk": True}, {"muse": True}):
            out = StrataEngine.sampling_keys(req, **kw)
            self.assertNotIn("shared=", out)
            self.assertNotIn("marks=", out)
            self.assertNotIn("tail=", out)
        # Reject bools, non-positive ints, malformed lists, and over-cap mark lists (> _RESTORE_MARK_MAX).
        bad = {"strata_dsv41_shared": True, "strata_dsv41_marks": [0, True], "strata_dsv41_tail": -5}
        self.assertEqual(StrataEngine.sampling_keys(bad), "")
        self.assertEqual(StrataEngine.sampling_keys({"strata_dsv41_marks": [1024, 1280, 1536, 1792]}), "")
        self.assertIn("marks=1024,1280,1536", StrataEngine.sampling_keys({"strata_dsv41_marks": [1024, 1280, 1536]}).split())

    def test_service_prepare_populates_strips_and_respects_flags(self):
        tok = Ds4ByteTokenizer()
        tpl = ChatTemplate(dsml.FIXTURE_TEMPLATE)
        eng = RecordingDsv41MockEngine(tok, "done", dsv41=True)
        svc = Service(eng, tok, tpl)

        sys_msg = {"role": "system", "content": "S" * 1300}
        msgs = [sys_msg, {"role": "user", "content": "U" * 800}, {"role": "assistant", "content": "A" * 300},
                {"role": "user", "content": "final question"}]
        req = {"strata_dsv41_shared": 999999, "strata_dsv41_tail": 888888}
        ids, _, _ = svc.prepare(msgs, None, {"reasoning_effort": "none"}, 64, req=req)
        uid = 256 + Ds4ByteTokenizer.SPECIALS.index(dsv41_kind.USER_TURN_TEXT)
        self.assertEqual(req["strata_dsv41_shared"], ids.index(uid))
        self.assertIn("strata_dsv41_marks", req)
        self.assertNotIn("strata_dsv41_tail", req)

        # strata_checkpoint=False strips any injected keys and emits nothing.
        req_oneshot = {"strata_checkpoint": False, "strata_dsv41_shared": 1500}
        svc.prepare(msgs, None, {"reasoning_effort": "none"}, 64, req=req_oneshot)
        for k in dsv41_kind.RESTORE_REQ_KEYS:
            self.assertNotIn(k, req_oneshot)

        # Explicit strata_prefix suppresses shared= so pin= is not shadowed.
        req_pin = {"strata_prefix": {"tokens": 1100}}
        svc.prepare(msgs, None, {"reasoning_effort": "none"}, 64, req=req_pin)
        self.assertEqual(req_pin["strata_prefix"], {"tokens": 1100})
        self.assertNotIn("strata_dsv41_shared", req_pin)
        self.assertIn("strata_dsv41_marks", req_pin)

        # Non-dsv41 engine strips client-injected keys and never populates them.
        other_svc = Service(RecordingDsv41MockEngine(tok, "done", dsv41=False), tok, tpl)
        req_other = {"strata_dsv41_shared": 1500, "strata_dsv41_marks": [2000], "strata_dsv41_tail": 2100}
        other_svc.prepare(msgs, None, {"reasoning_effort": "none"}, 64, req=req_other)
        for k in dsv41_kind.RESTORE_REQ_KEYS:
            self.assertNotIn(k, req_other)

        # Image requests suppress restore hints and strip any injected keys.
        class FakeDsPictures(server.ds_pictures.DsPictures):
            def __init__(self):
                pass

            def build(self, ids_in, _imgs):
                return list(ids_in) + [129264], "fake-ds-pics.bin"

        svc.vision = FakeDsPictures()
        img_msgs = [
            sys_msg,
            {"role": "user", "content": [{"type": "text", "text": "U" * 800},
                                         {"type": "image", "source": "data:image/png;base64,AAAA"}]},
        ]
        req_img = {"strata_dsv41_shared": 1500}
        with mock.patch.object(server.Vision, "load", lambda src: src):
            svc.prepare(img_msgs, None, {"reasoning_effort": "none"}, 64, req=req_img)
        for k in dsv41_kind.RESTORE_REQ_KEYS:
            self.assertNotIn(k, req_img)
        svc.vision = None

        # Swapping svc.tok invalidates the cached boundary IDs cleanly.
        svc.tok = ByteTokenizer()
        req_swap = {}
        svc.prepare([sys_msg, {"role": "user", "content": "U" * 1000}], None, {"reasoning_effort": "none"}, 64, req=req_swap)
        self.assertNotIn("strata_dsv41_shared", req_swap)
        self.assertIn("strata_dsv41_tail", req_swap)

    def test_run_with_mcp_strips_stale_restore_keys_on_round_two(self):
        tok = Ds4ByteTokenizer()
        tpl = ChatTemplate(dsml.FIXTURE_TEMPLATE)
        tool_call = '<｜DSML｜ calls><｜DSML｜ invoke name="ping"><｜DSML｜ parameter name="x" string="true">1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
        eng = RecordingDsv41MockEngine(tok, [tool_call, "all good"], dsv41=True)
        svc = Service(eng, tok, tpl)
        svc.set_family("deepseek41")
        try:
            class FakeHub:
                settings = {"max_rounds": 1}

                def routes(self):
                    return {"ping": (None, "ping")}

                def call(self, _name, _args, _cancel):
                    return {"ok": True, "text": "pong", "chars": 4, "truncated": False, "ms": 1}

            tools = [{"name": "ping", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]
            msgs = [{"role": "system", "content": "S" * 1300}, {"role": "user", "content": "U" * 800}]
            req = {"reasoning_effort": "none"}
            ids, thinking, max_new = svc.prepare(msgs, tools, {"reasoning_effort": "none"}, 256, req=req)
            self.assertIn("strata_dsv41_shared", req)
            cancel = threading.Event()
            events = list(run_with_mcp(svc, FakeHub(), msgs, tools, {"reasoning_effort": "none"}, ids, thinking, max_new, 256, req, cancel, {"ping"}))
            self.assertEqual([e[0] for e in events if e[0] == "done"], ["done"])
            self.assertEqual(len(eng.seen_sampling), 2)
            self.assertIn("strata_dsv41_shared", eng.seen_sampling[0])
            for k in dsv41_kind.RESTORE_REQ_KEYS:
                self.assertNotIn(k, eng.seen_sampling[1])
        finally:
            frontend.use_family(None)

    def test_completions_route_and_non_dsv41_run_strip_client_injected_restore_keys(self):
        tok = Ds4ByteTokenizer()
        tpl = ChatTemplate(dsml.FIXTURE_TEMPLATE)
        for dsv41_flag in (False, True):
            eng = RecordingDsv41MockEngine(tok, "ok", dsv41=dsv41_flag)
            svc = Service(eng, tok, tpl)
            httpd = serve(svc, port=0)
            try:
                body = {
                    "prompt": "hello",
                    "max_tokens": 8,
                    "strata_dsv41_shared": 1024,
                    "strata_dsv41_marks": [1280, 1536],
                    "strata_dsv41_tail": 1792,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{httpd.server_address[1]}/v1/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    resp.read()
                self.assertEqual(len(eng.seen_sampling), 1)
                for k in dsv41_kind.RESTORE_REQ_KEYS:
                    self.assertNotIn(k, eng.seen_sampling[0])
                self.assertEqual(StrataEngine.sampling_keys(eng.seen_sampling[0]), "")
            finally:
                httpd.shutdown()
                httpd.server_close()

        # Direct Service.run on non-dsv41 strips injected keys without mutating caller's dict in place.
        eng = RecordingDsv41MockEngine(tok, "ok", dsv41=False)
        svc = Service(eng, tok, tpl)
        caller_sampling = {"strata_dsv41_shared": 1024, "strata_dsv41_marks": [1280], "strata_dsv41_tail": 1536}
        list(svc.run([1, 2, 3], False, None, 8, caller_sampling, threading.Event()))
        self.assertEqual(caller_sampling, {"strata_dsv41_shared": 1024, "strata_dsv41_marks": [1280], "strata_dsv41_tail": 1536})
        for k in dsv41_kind.RESTORE_REQ_KEYS:
            self.assertNotIn(k, eng.seen_sampling[0])


class EndToEndWireTests(unittest.TestCase):
    def _run_wire(self, slots: int) -> str:
        tok = Ds4ByteTokenizer()
        eos = 256 + Ds4ByteTokenizer.SPECIALS.index("<｜end▁of▁sentence｜>")
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_dsv41.py"
            log = Path(d) / "gen.log"
            script.write_text(FAKE_DSV41_LOG, encoding="utf-8")
            real = server.subprocess.Popen
            extra = ["--log", str(log), "--eos", str(eos)]
            if slots > 1:
                extra += ["--parallel", str(slots)]
            with mock.patch.object(server.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = StrataEngine("strata-dsv41", extra)
            svc = Service(engine, tok, ChatTemplate(dsml.FIXTURE_TEMPLATE))
            svc.set_family("deepseek41")
            httpd = serve(svc, port=0)
            try:
                body = {
                    "messages": [
                        {"role": "system", "content": "S" * 1300},
                        {"role": "user", "content": "U" * 900},
                    ],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode())
                self.assertEqual(payload["choices"][0]["message"]["content"], "ok")
                return log.read_text(encoding="utf-8").strip()
            finally:
                frontend.use_family(None)
                httpd.shutdown()
                httpd.server_close()
                engine.unload()

    def test_single_slot_and_parallel_gen_lines_carry_restore_hints(self):
        single = self._run_wire(slots=1)
        self.assertIn("shared=", single)
        self.assertIn("tail=", single)
        self.assertNotIn("rid=", single)

        multi = self._run_wire(slots=2)
        self.assertIn("shared=", multi)
        self.assertIn("tail=", multi)
        self.assertIn("rid=1", multi)


if __name__ == "__main__":
    unittest.main()
