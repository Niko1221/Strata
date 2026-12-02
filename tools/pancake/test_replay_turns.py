"""Tests for replay_turns.py without a server: conversation split, side-request repeats, the synthetic session and the
sizing loop (estimate counter, so no tokenizer is needed).  python -m pytest tools/pancake/test_replay_turns.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_turns as RT  # noqa: E402


def row(t, total, reused, out, think=True, max_new=32768, dur=1.0):
    return {"time": t, "duration_s": dur, "prompt_total": total, "reused": reused, "output_tokens": out,
            "max_new": max_new, "reasoning_tokens": out if think else 0, "prompt_ms": 100.0}


def test_split_keeps_cold_rereads_in_their_conversation():
    rows = [row(0, 65, 0, 4, think=False, max_new=60), row(10, 70082, 0, 1397), row(70, 71788, 71478, 273),
            row(80, 34261, 0, 484), row(120, 34777, 34744, 191),
            row(130, 69, 0, 400, max_new=400), row(135, 69, 64, 400, max_new=400),       # a side text and its repeat
            row(140, 35900, 0, 300),                                                       # cold re-read of B
            row(150, 73, 0, 158, think=False, max_new=700), row(155, 71, 66, 380, max_new=700)]   # off/on pair
    plan = RT.plan_from_rows(rows, 8192, 16384, 2.0, "output")
    assert [e["kind"] for e in plan] == ["side", "agent", "agent", "agent", "agent", "side", "side", "agent", "side", "side"]
    assert [e["conv"] for e in plan if e["kind"] == "agent"] == ["A", "A", "B", "B", "B"]
    assert [e["first"] for e in plan if e["kind"] == "agent"] == [True, False, True, False, False]
    assert plan[6]["repeat"] and plan[6]["conv"] == plan[5]["conv"]
    assert plan[9]["repeat"] and plan[9]["conv"] == plan[8]["conv"]      # thinking off counts 2 tokens more
    assert plan[1]["max_new"] == 1397 and plan[1]["gap_s"] == 2.0 and not plan[0]["thinking"]


def test_synthetic_shape():
    plan = RT.plan_synthetic(gap_s=0.5)
    agent = [e for e in plan if e["kind"] == "agent"]
    assert len(agent) == 18 and agent[0]["target"] == 40000 and agent[-1]["target"] == 62000
    assert len(plan) == 48 and all(e["gap_s"] == 0.5 for e in plan)
    assert sum(e["kind"] == "side" and e["repeat"] for e in plan) == 15


def test_sizing_hits_the_recorded_prompt():
    C = RT.Counter("/nonexistent")              # the estimate counter
    assert not C.exact
    convs = RT.Conversations(C, RT.Corpus(RT.ROOT))
    plan = RT.plan_synthetic()
    for e in plan[:12]:
        msgs, n = convs.build(e)
        assert abs(n - e["target"]) <= RT.TOL + 1, (e, n)
        convs.placeholder_reply(e)
    # an agent turn extends the previous one: same messages, then the reply and the tool result
    first = convs.msgs["S"]
    assert first[0]["role"] == "system" and first[-1]["content"].startswith("<tool_response>")


def test_engine_lines():
    text = ("strata serve: conversation cache: skip parking (snapshot 1286 MiB exceeds available budget)\n"
            "strata serve: conversation cache: restored 66 tokens (checkpoint) in 38.5 ms; parked=4 bytes=1\n"
            "strata serve: prompt 4084 tokens = 4079 reused + 5 read in 200 ms (25.0 tok/s), 1 generated in 43 ms "
            "(23.3 tok/s), drafts accepted 0 of 0, 1 checkpoints\n"
            "strata serve: conversation cache: parked 4084 tokens in 129.8 ms; parked=4 bytes=1 evictions=19 "
            "snapshot_bytes=298508196 reused_kv_bytes=62216064\n")
    p = RT.parse_engine(text)
    assert p["prompt_lines"][0]["reused"] == 4079 and p["prompt_lines"][0]["read_ms"] == 200
    assert p["events"] == ["skip (snapshot 1286 MiB exceeds available budget)", "restored 66 (checkpoint, 38 ms)",
                           "parked 4084 (284 MiB)"] and p["evictions"] == 19


def test_shared_system_prompt_is_opt_in():
    C = RT.Counter("/nonexistent")
    plan = RT.plan_synthetic()
    side = max((e for e in plan if e["kind"] == "side" and not e["repeat"]), key=lambda e: e["target"])   # room for the shared text
    agent = plan[[e["kind"] for e in plan].index("agent")]
    try:
        RT.SHARED_SYSTEM = 0
        off = RT.Conversations(C, RT.Corpus(RT.ROOT))
        off_agent, _ = off.build(agent)
        off_side, _ = off.build(side)
        assert off.shared is None and off_side[0]["role"] == "user"          # the default: nothing changed
        RT.SHARED_SYSTEM = min(600, side["target"] // 2)   # the shared system text must fit in the shortest side request
        on = RT.Conversations(C, RT.Corpus(RT.ROOT))
        on_agent, n1 = on.build(agent)
        on_side, n2 = on.build(side)
        assert on_agent[0] == on_side[0] and on_agent[0]["role"] == "system" and on.shared
        assert abs(n1 - agent["target"]) <= RT.TOL + 1 and abs(n2 - side["target"]) <= RT.TOL + 1
    finally:
        RT.SHARED_SYSTEM = 0


def test_shared_system_prompt_is_cut_for_short_prompts():
    """The A15 spec replays the 11-09 trace with shared_system 1024; its side requests are 55-90 tokens and must stay that size
    (the sizing check printed 1026 tokens of error before the shared text was cut to what a prompt has room for)."""
    C = RT.Counter("/nonexistent")
    plan = RT.plan_synthetic()
    try:
        RT.SHARED_SYSTEM = 1024
        convs = RT.Conversations(C, RT.Corpus(RT.ROOT))
        sides = [e for e in plan if e["kind"] == "side" and not e["repeat"]]
        assert min(e["target"] for e in sides) < 1024 + RT.SHARED_ROOM          # the synthetic session has short ones too
        for e in sides:
            msgs, n = convs.build(e)
            assert abs(n - e["target"]) <= RT.TOL + 1, (e["target"], n)
            if e["target"] >= 1024 + RT.SHARED_ROOM:
                assert msgs[0]["content"] == convs.shared                          # the whole text
            elif msgs[0]["role"] == "system":
                assert len(msgs[0]["content"]) < len(convs.shared)                 # a leading part of it
        agent = [e for e in plan if e["kind"] == "agent"][0]
        msgs, n = convs.build(agent)
        assert msgs[0]["content"] == convs.shared and abs(n - agent["target"]) <= RT.TOL + 1
        # a 70-token request has no room for the shared text: none, as without the switch
        assert convs.shared_for(70) is None and convs.shared_for(70 + RT.SHARED_ROOM) is not None
    finally:
        RT.SHARED_SYSTEM = 0


def test_followups_plan_shape():
    """Spec 752: one conversation, a 9,000-token start and follow-ups whose prompt grows by the controlled read size plus the fixed overhead."""
    plan = RT.plan_followups()
    assert [e["i"] for e in plan] == list(range(len(plan))) and all(e["conv"] == "S" and e["kind"] == "agent" for e in plan)
    assert plan[0]["target"] == 9000 and plan[0]["first"] and not any(e["first"] for e in plan[1:])
    grow = [b["target"] - a["target"] for a, b in zip(plan, plan[1:])]
    assert grow == [s + RT.FOLLOWUP_OVERHEAD for s in RT.FOLLOWUP_SIZES]
    assert sorted(RT.FOLLOWUP_SIZES) == [64, 128, 256, 512, 1024, 1536, 3000] and plan[-1]["target"] < 20000
    assert RT.PLANS["followups"] is RT.plan_followups
    C = RT.Counter("/nonexistent")
    convs = RT.Conversations(C, RT.Corpus(RT.ROOT))
    prev = None
    for e in plan[:3]:
        msgs, n = convs.build(e)
        if prev is not None:
            assert msgs[:len(prev)] == prev and abs(n - e["target"]) <= RT.TOL + 40     # extends the history, lands near its target
        prev = [dict(m) for m in msgs]
        convs.placeholder_reply(e)
        prev = prev + [dict(role="assistant", content=convs.msgs["S"][-1]["content"])] if convs.msgs["S"][-1]["role"] == "assistant" else prev


def test_multiturn_plan_shape():
    """The multi-turn cache plan (specs 440b / 402b): S is reused turn by turn with a transient last message, the dead family
    repeats, the twin T leaves S's first message, and the transient message is not in the history the next turn builds on."""
    plan = RT.plan_multiturn(gap_s=0.5)
    S = [e for e in plan if e["conv"] == "S"]
    assert len(S) == 10 and S[0]["target"] == 9000 and S[-1]["target"] == 19800 and all(e["target"] >= 8192 for e in S)
    assert [e["transient"] for e in S] == [False] + [True] * 9
    assert sum(e.get("family") == "titles" for e in plan) >= 6          # a family serve calls dead from its sixth sample
    assert [e["twin"] for e in plan if e.get("twin")] == ["S"]
    assert [e["i"] for e in plan] == list(range(len(plan)))
    C = RT.Counter("/nonexistent")
    convs = RT.Conversations(C, RT.Corpus(RT.ROOT))
    seen = []
    for e in plan[:9]:
        msgs, n = convs.build(e)
        seen.append((e, msgs))
        convs.placeholder_reply(e)
    s1 = [m for e, m in seen if e["conv"] == "S" and e["turn"] == 1][0]
    s0 = [m for e, m in seen if e["conv"] == "S" and e["turn"] == 0][0]
    assert s1[-1]["content"].startswith("<system-reminder>")            # sent with the request ...
    assert not any(m["content"].startswith("<system-reminder>") for m in convs.msgs["S"])   # ... never kept in the history
    assert s1[:len(s0)] == s0                                           # the turn extends the previous history
    fam = [m for e, m in seen if e.get("family")][0]
    assert fam[0]["role"] == "system" and "title" in fam[0]["content"]
    tw = RT.Conversations(C, RT.Corpus(RT.ROOT))
    t_first = next(e for e in plan if e.get("twin"))
    s_first = next(e for e in plan if e["conv"] == "S")
    ms, _ = tw.build(s_first)
    mt, _ = tw.build(t_first)
    assert ms[0] == mt[0] and mt[1]["content"].startswith(ms[1]["content"][:2000])   # same system, same first text


def test_proof_counts():
    log = "x\nstrata serve: divergence checkpoint at 9000 (read from 0, prompt 9600)\nstrata serve: divergence checkpoint at 1\n"
    assert RT.proof_counts(log, ["divergence checkpoint at", "never there"]) == {"divergence checkpoint at": 2, "never there": 0}
    assert RT.proof_counts(log, None) == {}
