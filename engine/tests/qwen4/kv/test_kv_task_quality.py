"""Offline Chat and /metrics transcripts for kv_task_quality."""
import io
import json
from contextlib import contextmanager
from copy import deepcopy

import pytest

import kv_task_quality as tasks


class Local:
    def __init__(self, fmt):
        self.engine = dict(model="qwen4", engine="0.1.74", images=True, gen=3, context=16384,
                           kv=fmt, kv_resident=4096, prefill_stages=2, prefill_cap=256,
                           drafting="mtp", mtp_max=2, lookup=0, spec=2, spec_min_p="0.50",
                           cvec=0, prefill_pipe=0, stream_all_min=8192, tail_role_token=248046)
        if fmt.startswith("kvarn"):
            self.engine.update(kv_extended=fmt, T=128, I=16)
        self.count = 0
        self.record = {}
        self.change = lambda state: None

    def metrics(self):
        state = dict(engine=self.engine.copy(), live=dict(state="idle", queued=0),
                     totals=dict(requests=self.count), requests=[self.record])
        if self.count:
            self.change(state)
        return state

    @contextmanager
    def open(self, path, body):
        assert path == "/v1/chat/completions" and not body["stream"] and body["temperature"] == 0
        self.count += 1
        name = list(tasks.TASKS)[self.count - 1]
        assert body == tasks.request("qwen4", name)
        answer = ["321", "Ben", "AX-82", "2378", "Blue", "green"][self.count - 1]
        message = dict(content=answer)
        finish = "stop"
        if name.startswith("reason"):
            message["reasoning_content"] = "private scratch text"
        if name.startswith("tool"):
            fn = dict(name="record_code", arguments=json.dumps(dict(code=answer)))
            message = dict(content=None, tool_calls=[dict(function=fn)])
            finish = "tool_calls"
        self.record = dict(gen=3, finish="stop", prompt_total=699, prompt_tokens=699, projection=None,
                           drafts_accepted=3, drafts_offered=4)
        reply = dict(usage=dict(prompt_tokens=699, completion_tokens=10),
                     choices=[dict(finish_reason=finish, message=message)])
        yield io.BytesIO(json.dumps(reply).encode())


def test_matched_scores_and_privacy():
    a = tasks.capture(Local("int8"), "int8")
    b = tasks.capture(Local("kvarn4"), "kvarn4")
    result = tasks.compare(a, b)
    assert result["passed"] and result["regressions"] == []
    assert result["candidate"]["passed"] == 6
    assert result["candidate"]["draft_acceptance"] == .75
    assert result["candidate"]["drafts_accepted"] == 18
    assert "private scratch text" not in json.dumps([a, b])


def test_vision_prompts_hold_text_fixed():
    def content(name):
        return tasks.request("qwen4", name)["messages"][0]["content"]

    left, right = content("vision-a"), content("vision-b")
    assert left[0]["image_url"]["url"] != right[0]["image_url"]["url"]
    assert left[1] == right[1] and "blue" not in left[1]["text"] and "green" not in left[1]["text"]


def test_wrong_semantics_and_tool_arguments_do_not_pass():
    assert not tasks.score("reason-stock", ("320", "yes", [], (50, 4)))
    assert not tasks.score("reason-order", ("Ben", "", [], (50, 4)))
    calls = [("record_code", dict(code="2378"))]
    assert not tasks.score("tool-sort", ("", "", calls * 2, (50, 4)))
    assert not tasks.score("tool-sort", ("", "", [("record_code", dict(code=2378))], (50, 4)))
    assert not tasks.score("tool-sort", ("", "", [("unrequested", dict(code="2378"))], (50, 4)))
    assert not tasks.score("vision-a", ("green", "", [], (50, 4)))


@pytest.mark.parametrize("change", [
    lambda s: s["engine"].update(gen=4),
    lambda s: s["engine"].update(kv="int8"),
    lambda s: s["engine"].update(cvec="add:1-39"),
    lambda s: s["engine"].update(loop_passes=2),
    lambda s: s["requests"][0].update(projection=True),
    lambda s: s["requests"][0].pop("projection"),
    lambda s: s["totals"].update(requests=2),
    lambda s: s["live"].update(state="reading"),
    lambda s: s["requests"][0].update(finish="cancel"),
    lambda s: s["requests"][0].update(prompt_tokens=400),
])
def test_reject_unmatched_server_or_request(change):
    client = Local("kvarn4")
    client.change = change
    with pytest.raises(RuntimeError):
        tasks.capture(client, "kvarn4")


def test_no_vision_or_wrong_reference():
    client = Local("int8")
    client.engine["images"] = False
    with pytest.raises(RuntimeError):
        tasks.capture(client, "int8")
    client.engine.update(images=True, kv_extended="int8")
    with pytest.raises(RuntimeError):
        tasks.capture(client, "int8")
    assert client.count == 0


@pytest.mark.parametrize("fmt", ["int8", "kvarn4"])
def test_steering_disabled_before_any_request(fmt):
    client = Local(fmt)
    client.engine["cvec"] = "add:1-39"
    client.change = lambda state: state["requests"][0].update(projection=True)
    with pytest.raises(RuntimeError, match="control vectors"):
        tasks.capture(client, fmt)
    client.engine.pop("cvec")
    with pytest.raises(RuntimeError, match="control vectors"):
        tasks.capture(client, fmt)
    assert client.count == 0


@pytest.mark.parametrize("key,value", [("T", 0), ("I", 8)])
def test_require_explicit_stable_policy(key, value):
    client = Local("kvarn4")
    client.engine.pop(key)
    with pytest.raises(RuntimeError):
        tasks.capture(client, "kvarn4")
    assert client.count == 0
    client = Local("kvarn4")
    client.change = lambda state: state["engine"].update({key: value})
    with pytest.raises(RuntimeError, match="engine changed"):
        tasks.capture(client, "kvarn4")
    client = Local("kvarn4")
    client.change = lambda state: state["engine"].pop(key)
    with pytest.raises(RuntimeError):
        tasks.capture(client, "kvarn4")


def test_explicit_zero_tail_and_eight_iterations_are_preserved():
    client = Local("kvarn4")
    client.engine.update(T=0, I=8)
    control = tasks.capture(Local("int8"), "int8")
    candidate = tasks.capture(client, "kvarn4")
    result = tasks.compare(control, candidate)
    assert result["candidate"]["tail"] == 0 and result["candidate"]["iterations"] == 8
    control["iterations"] = 8
    with pytest.raises(RuntimeError):
        tasks.compare(control, candidate)


def test_unmatched_runs_or_missing_evidence_rejected():
    control = tasks.capture(Local("int8"), "int8")
    candidate = tasks.capture(Local("kvarn4"), "kvarn4")
    for change in (
        lambda b: b["settings"].update(model="other"),
        lambda b: b["settings"].update(lookup=3),
        lambda b: b["settings"].update(cvec="add:1-39"),
        lambda b: b["settings"].update(loop_passes=2),
        lambda b: b["settings"].update(prefill_pipe=1),
        lambda b: b["tasks"]["tool-sort"].update(projection=True),
        lambda b: b["tasks"]["tool-sort"].pop("projection"),
        lambda b: b["tasks"].pop("vision-b"),
        lambda b: b["tasks"]["reason-order"].update(prompt=696),
        lambda b: b["tasks"]["tool-sort"].update(offered=None),
        lambda b: b["tasks"]["tool-sum"].update(accepted=5),
        lambda b: b.pop("tail"),
        lambda b: b.pop("iterations"),
        lambda b: b.update(iterations=0),
        lambda b: b.update(iterations=12),
        lambda b: b.update(tail=1),
        lambda b: b.update(tail=640),
    ):
        changed = deepcopy(candidate)
        change(changed)
        with pytest.raises(RuntimeError):
            tasks.compare(control, changed)


def test_shared_failures_are_still_failures_and_summary_is_recomputed():
    control = tasks.capture(Local("int8"), "int8")
    candidate = tasks.capture(Local("kvarn4"), "kvarn4")
    candidate["summary"] = tasks.summarize(candidate)
    candidate["tasks"]["vision-a"]["correct"] = False
    result = tasks.compare(control, candidate)
    assert not result["passed"] and result["regressions"] == ["vision-a"]
    control["tasks"]["vision-a"]["correct"] = False
    result = tasks.compare(control, candidate)
    assert not result["passed"] and result["regressions"] == []
