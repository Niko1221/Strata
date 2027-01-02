"""Regression tests for Hy4.1-Flash post-canonicalize max_new clamping and reactive retry."""
from __future__ import annotations

import threading
from pathlib import Path
import unittest

try:
    import pytest
except ImportError:
    raise unittest.SkipTest("needs pytest")

from serve import frontend
from serve.server import ByteTokenizer, MockEngine, Service

FIXTURE = Path(__file__).parent / "fixtures" / "hy4_flash" / "chat_template.jinja"


class _CanonRejectOnceEngine(MockEngine):
    """Mock engine that rejects the first call with an exact Hy4 reserved-positions error, then succeeds."""

    def __init__(self, tok: ByteTokenizer, err_msg: str, reply: str = "ok", max_context: int = 8192):
        super().__init__(tok, reply)
        self.max_context = max_context
        self.err_msg = err_msg
        self.calls: list[int] = []

    def generate(self, prompt_ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(int(max_new))
        if len(self.calls) == 1:
            raise ValueError(self.err_msg)
        yield from super().generate(prompt_ids, max_new, sampling, cancel)


def _make_service(engine: MockEngine) -> Service:
    tok = engine.tok
    tok.special_ids = {"eos": 120025}
    template = frontend.ChatTemplate(FIXTURE)
    svc = Service(engine, tok, template, fit_max_tokens=True)
    svc.set_family("hy4-flash")
    return svc


@pytest.mark.parametrize("requested,minimum,expected", [
    (1, 0, 1), (300, 0, 300), (10000, 0, 1024), (None, 0, 1024), (10000, 2048, 2048),
])
def test_hy4_pad_preserves_answer_room(requested, minimum, expected):
    eng = MockEngine(ByteTokenizer(), "done", max_context=131072)
    svc = _make_service(eng)
    try:
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": "x" * 125000}], "reasoning_effort": "none"}
        )
        ids, _, limit = svc.prepare(messages, tools, kwargs, requested, req={"strata_min_completion_tokens": minimum})
        assert 2048 < eng.max_context - 8 - len(ids) < len(ids) // 20
        assert limit == expected
    finally:
        frontend.use_family(None)


def test_hy4_fit_max_tokens_applies_canonicalization_pad():
    tok = ByteTokenizer()
    eng = MockEngine(tok, "done")
    eng.max_context = 4096
    svc = _make_service(eng)
    try:
        big_msg = "hello world " * 180  # ~2160 bytes, leaves > fit_floor(4096) room
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": big_msg}], "reasoning_effort": "none"}
        )
        ids, _thinking, limit = svc.prepare(messages, tools, kwargs, 2000)
        # Prompt is ~2470 tokens; room ~1610 (> fit_floor), Hy4 5% pad reserves ~123 tokens so canonicalize expansion fits.
        raw_room = 4096 - 8 - len(ids)
        assert limit < raw_room
        assert limit >= 1
    finally:
        frontend.use_family(None)


@pytest.mark.parametrize("err_msg", [
    "dfly: prompt + max_new exceeds the 8192 reserved positions",
    "the prompt and its 1024 new tokens need 8320 of 8192 context positions",
])
def test_hy4_reactive_zero_token_retry_clamps_max_new(err_msg):
    tok = ByteTokenizer()
    eng = _CanonRejectOnceEngine(tok, err_msg=err_msg, reply="recovered", max_context=8192)
    svc = _make_service(eng)
    try:
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}
        )
        ids, thinking, limit = svc.prepare(messages, tools, kwargs, 1024)
        events = list(svc.run(ids, thinking, tools, limit, {"temperature": 0.0}, threading.Event()))
        assert len(eng.calls) == 2
        assert eng.calls[1] < eng.calls[0]
        assert eng.calls[1] >= 1
        assert any(kind == "done" for kind, _ in events)
        content = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        assert "recovered" in content
    finally:
        frontend.use_family(None)


def test_hy4_no_retry_when_canonical_prompt_fills_context():
    eng = _CanonRejectOnceEngine(ByteTokenizer(), "the prompt and its 300 new tokens need 8492 of 8192 context positions")
    svc = _make_service(eng)
    try:
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}
        )
        ids, thinking, limit = svc.prepare(messages, tools, kwargs, 300)
        with pytest.raises(ValueError, match="8492 of 8192"):
            list(svc.run(ids, thinking, tools, limit, {}, threading.Event()))
        assert eng.calls == [300]
    finally:
        frontend.use_family(None)
