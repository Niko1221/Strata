"""Tests for native hold=N:ID + hold_brake=M soft-landing thinking budget on strata-dsv41."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import strata_tokenizer as ST  # noqa: E402
from serve import dsml, frontend, server  # noqa: E402


def _make_mini_tok() -> ST.Tokenizer:
    b2u = ST.bytes_to_unicode()
    tokens = [b2u[i] for i in range(256)] + [
        "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
        "<\uff5cend\u2581of\u2581sentence\uff5c>",
        "<\uff5cSystem\uff5c>",
        "<\uff5cUser\uff5c>",
        "<\uff5cAssistant\uff5c>",
        "<think>",
        "</think>",
    ]
    return ST.Tokenizer(tokens, [], [1] * 256 + [3] * 7, "deepseek3")


# Fake strata-dsv41 subprocess mirroring ds4_main.cpp hold + hold_brake + drafting + KV tracking.
FAKE_HOLD_ENGINE = textwrap.dedent(
    r"""
    #!{py}
    import json, os, sys
    from pathlib import Path

    log_path = Path(os.environ["FAKE_HOLD_LOG"])
    scenario = os.environ.get("FAKE_HOLD_SCENARIO", "soft_land_sentence")
    multi_slots = int(os.environ.get("FAKE_HOLD_MULTI", "4"))
    THINK_END_ID, DRAFT_BLOCK = 262, 6

    if multi_slots > 1:
        print(f"INFO multi={{multi_slots}}", flush=True)
        print(f"READY 16384 stop hold holdb multi={{multi_slots}}", flush=True)
    else:
        print("READY 16384 stop hold", flush=True)

    kv_tokens, pass_idx = [], 0
    for raw in sys.stdin:
        line = raw.strip()
        if not line or line.startswith("STOP"):
            continue
        if line == "QUIT":
            break
        if not line.startswith("GEN "):
            continue
        parts = line.split()
        max_new = int(parts[1])
        rid, hold_n, hold_end, hold_brake, ids = None, 0, -1, 0, []
        for tok in parts[2:]:
            if "=" not in tok:
                ids = [int(x) for x in tok.split(",") if x]
                break
            k, v = tok.split("=", 1)
            if k == "rid":
                rid = int(v)
            elif k == "hold" and ":" in v:
                hold_n, hold_end = (int(x) for x in v.split(":", 1))
            elif k == "hold_brake":
                hold_brake = int(v)

        pass_idx += 1
        n_state = len(kv_tokens)
        c = 0
        while c < n_state and c < len(ids) and kv_tokens[c] == ids[c]:
            c += 1
        continued = n_state > 0 and c == n_state and n_state < len(ids)
        reused = n_state if continued else 0
        kv_tokens = list(ids)

        if scenario == "soft_land_sentence":
            if pass_idx == 1:
                stream_ids = list(("Step one done. " * 30).encode("ascii"))
            elif pass_idx == 2:
                stream_ids = list(("Finishing plan now. " * 15).encode("ascii"))
            else:
                stream_ids = list(b"Final answer ok.")
        elif scenario in ("soft_land_grace_hold", "hard_budget"):
            stream_ids = list(("abcdefg " * 60).encode("ascii")) if pass_idx == 1 else list(b"Wrapped answer.")
        elif scenario == "natural_think_end":
            stream_ids = list(b"Quick thought done.") + [THINK_END_ID] + list(b"Natural answer stays fast with DSpark!")
        else:
            stream_ids = list(b"ok")

        # Mirror strata::ds4::HoldState
        hold_active = hold_n > 0 and hold_end >= 0
        hold_rem = hold_n if hold_active else 0
        brake = hold_brake if hold_active and hold_brake > 0 else 0
        produced, cursor, max_burst_after_brake, max_burst_after_think_end = 0, 1, 0, 0
        finish = "stop" if pass_idx >= 3 or scenario == "natural_think_end" else "length"
        saw_think_end, tok, got = False, stream_ids[0], []
        pfx = f" {{rid}}" if rid is not None else ""
        while True:
            print(f"T{{pfx}} {{tok}}", flush=True)
            produced += 1
            if hold_active:
                if tok == hold_end:
                    hold_active, saw_think_end, hold_rem, brake = False, True, 0, 0
                else:
                    hold_rem -= 1
                    if hold_rem <= 0:
                        hold_active, finish = False, "hold"
                        break
            if produced >= max_new or (not got and cursor >= len(stream_ids)):
                if not got and cursor >= len(stream_ids):
                    finish = "stop"
                break
            if not got:
                raw_room = min(max_new - produced, len(stream_ids) - cursor)
                if hold_active:
                    cap = min(raw_room, hold_rem)
                    if brake > 0:
                        cap = 1 if produced >= brake else min(cap, brake - produced)
                    room = max(1, cap)
                else:
                    room = raw_room
                burst = min(room, 1 + DRAFT_BLOCK)
                if hold_active and brake > 0 and produced >= brake:
                    max_burst_after_brake = max(max_burst_after_brake, burst)
                if saw_think_end:
                    max_burst_after_think_end = max(max_burst_after_think_end, burst)
                kv_tokens.append(tok)
                for _ in range(burst - 1):
                    dt = stream_ids[cursor]
                    cursor += 1
                    kv_tokens.append(dt)
                    got.append(dt)
                got.append(stream_ids[cursor])
                cursor += 1
                got.reverse()
            tok = got.pop()
            if scenario == "soft_land_sentence" and hold_active and brake > 0 and produced >= brake and tok == ord("."):
                print(f"T{{pfx}} {{tok}}", flush=True)
                produced += 1
                kv_tokens.append(tok)
                finish = "cancel"
                break

        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({{
                "pass": pass_idx, "rid": rid, "prompt_len": len(ids), "prev_kv_len": n_state,
                "continued": continued, "reused": reused, "hold_n": hold_n, "hold_end": hold_end,
                "hold_brake": hold_brake, "produced": produced, "finish": finish,
                "max_burst_after_brake": max_burst_after_brake,
                "max_burst_after_think_end": max_burst_after_think_end,
            }}) + "\n")
        print(f"DONE{{pfx}} {{produced}} {{len(ids)}} 2.0 5.0 {{finish}} 0 0 {{reused}} 0 0", flush=True)
    """
)


class Dsv41SoftLandingHoldTests(unittest.TestCase):
    def setUp(self):
        self.tok = _make_mini_tok()
        self.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def tearDown(self):
        frontend.use_family(None)

    def _run_scenario(self, scenario: str, req_extra: dict, *, multi_slots: int = 4):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exe, log = d / "strata-dsv41-hold-fake", d / "hold.jsonl"
            exe.write_text(FAKE_HOLD_ENGINE.format(py=sys.executable).lstrip(), encoding="utf-8", newline="\n")
            exe.chmod(0o755)
            env = {
                **os.environ,
                "FAKE_HOLD_LOG": str(log),
                "FAKE_HOLD_SCENARIO": scenario,
                "FAKE_HOLD_MULTI": str(multi_slots),
            }
            args = ["--model", "m.gguf"] + (["--parallel", str(multi_slots)] if multi_slots > 1 else [])
            real_popen = server.popen

            def _win_popen(what, cmd, role="engine", **kw):
                if cmd and cmd[0] == str(exe):
                    cmd = [sys.executable, *cmd]
                return real_popen(what, cmd, role=role, **kw)

            patch_popen = (
                mock.patch.object(server, "popen", side_effect=_win_popen)
                if os.name == "nt"
                else contextlib.nullcontext()
            )
            with patch_popen:
                eng = server.StrataEngine(str(exe), args, str(d), None, env)
            try:
                self.assertTrue(eng.dsv41_engine)
                self.assertTrue(eng.can_hold)
                if multi_slots > 1:
                    self.assertTrue(eng.can_hold_batch)
                    self.assertEqual(eng.dsv41_multi, multi_slots)
                else:
                    self.assertEqual(eng.dsv41_multi, 0)

                svc = server.Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
                svc.set_family("deepseek41")
                svc.reasoning_soft_landing = bool(req_extra.get("reasoning_soft_landing", True))
                req = {
                    "model": "deepseek-v4.1-flash",
                    "reasoning_soft_landing": True,
                    "thinking_budget": 300,
                    "max_tokens": 2048,
                    **req_extra,
                }
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": "check hold and soft landing"}], None, {}, 2048, req=req,
                )
                self.assertTrue(thinking)
                events = list(svc.run(ids, thinking, None, max_new, req, threading.Event()))
                recs = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                return events, recs
            finally:
                eng.close()

    def test_sampling_keys_hold_brake_dsv41_only(self):
        key = server.HOLD_BRAKE_KEY
        self.assertEqual(server.StrataEngine.sampling_keys({key: 172}, dsv41=True), " hold_brake=172")
        self.assertNotIn("hold_brake=", server.StrataEngine.sampling_keys({key: 172}))
        self.assertNotIn("hold_brake=", server.StrataEngine.sampling_keys({key: 172}, split=True))
        for bad in (0, -5, True, False, "172", 1.5, None):
            self.assertNotIn("hold_brake=", server.StrataEngine.sampling_keys({key: bad}, dsv41=True))

    def test_soft_landing_passes_preserve_100pct_kv_and_brake_drafts(self):
        events, recs = self._run_scenario("soft_land_sentence", {server.HOLD_BRAKE_KEY: 9999})
        self.assertEqual(len(recs), 3, f"expected 3 passes, got {recs}")
        p1, p2, p3 = recs
        self.assertEqual((p1["hold_n"], p1["hold_end"], p1["hold_brake"]), (332, 262, 172))
        self.assertLessEqual(p1["max_burst_after_brake"], 1)
        self.assertTrue(p2["continued"])
        self.assertEqual(p2["reused"], p2["prev_kv_len"])
        self.assertGreater(p2["reused"], p1["prompt_len"] + 150)
        self.assertGreater(p2["hold_n"], 0)
        self.assertGreater(p2["hold_brake"], 0)
        self.assertLessEqual(p2["max_burst_after_brake"], 1)
        self.assertTrue(p3["continued"])
        self.assertEqual(p3["reused"], p3["prev_kv_len"])
        self.assertEqual((p3["hold_n"], p3["hold_brake"]), (0, 0))
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Final answer ok.", answer)

    def test_solo_mode_advertises_hold_and_preserves_kv(self):
        events, recs = self._run_scenario("soft_land_sentence", {}, multi_slots=1)
        self.assertEqual(len(recs), 3)
        self.assertIsNone(recs[0]["rid"])
        self.assertEqual((recs[0]["hold_n"], recs[0]["hold_brake"]), (332, 172))
        self.assertTrue(recs[1]["continued"] and recs[2]["continued"])
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Final answer ok.", answer)

    def test_grace_exhaustion_stops_with_finish_hold_and_100pct_kv_reuse(self):
        events, recs = self._run_scenario("soft_land_grace_hold", {})
        self.assertEqual(len(recs), 2)
        p1, p2 = recs
        self.assertEqual((p1["finish"], p1["produced"]), ("hold", 332))
        self.assertTrue(p2["continued"])
        self.assertEqual(p2["reused"], p2["prev_kv_len"])
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Wrapped answer.", answer)

    def test_hard_budget_without_soft_landing_omits_hold_brake(self):
        events, recs = self._run_scenario(
            "hard_budget",
            {"reasoning_soft_landing": False, "thinking_budget": 200, server.HOLD_BRAKE_KEY: 5},
        )
        self.assertEqual(len(recs), 2)
        p1, p2 = recs
        self.assertEqual((p1["hold_n"], p1["hold_end"], p1["hold_brake"]), (200, 262, 0))
        self.assertEqual((p1["finish"], p1["produced"]), ("hold", 200))
        self.assertTrue(p2["continued"])
        self.assertEqual(p2["reused"], p2["prev_kv_len"])
        self.assertEqual((p2["hold_n"], p2["hold_brake"]), (0, 0))
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Wrapped answer.", answer)

    def test_natural_think_end_clears_hold_and_keeps_full_dspark_answer(self):
        events, recs = self._run_scenario("natural_think_end", {})
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["finish"], "stop")
        self.assertGreater(recs[0]["max_burst_after_think_end"], 1)
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Natural answer stays fast with DSpark!", answer)


if __name__ == "__main__":
    unittest.main()
