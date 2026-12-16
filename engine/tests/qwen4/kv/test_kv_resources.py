"""CPU-only checks for the Windows resource sampler. No NVML calls."""
import json
from argparse import Namespace
from datetime import datetime, timedelta, timezone

import pytest

import kv_resources as monitor


def at(seconds):
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()


def sample(t, used=10, duration=.01):
    return dict(start=at(t), end=at(t + duration), values={
        "physical": [100, 100-used], "commit": [200, 150-used],
        "gpu0": [100, 100-used, used], "gpu1": [100, used, 100-used]})


def arm(kv="int8", t=0):
    return dict(round=0, kv=kv, status="measured", started=at(t), ended=at(t+2))


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return path


def trace(tmp_path, rows, closed=True):
    end = [dict(stopped=at(5))] if closed else []
    path = write(tmp_path / "raw", dict(gpus=[0, 1], interval_ms=500, units="bytes"), *rows, *end)
    return monitor.trace(path, [0, 1])


def test_isolated_peaks_and_changing_commit_limit(tmp_path):
    rows = [sample(-.1, 99), sample(.1, 20), sample(.6, 40), sample(1.1, 30), sample(1.6, 10),
            sample(1.99, 98, .02), sample(2.2, 97)]
    rows[2]["values"]["commit"] = [400, 180]
    out = monitor.measure(arm(), [trace(tmp_path, rows)])
    assert out["issues"] == [] and out["count"] == 4 and out["max_gap_ms"] == 510
    assert out["peaks"]["physical"]["peak_used"] == 40
    assert out["peaks"]["commit"]["peak_used"] == 220
    assert out["peaks"]["commit"]["min_available"] == 120
    assert out["peaks"]["gpu0"]["peak_at"] == at(.61)
    assert out["peaks"]["gpu1"]["peak_used"] == 90


def test_incomplete_trace(tmp_path):
    rows = [sample(.05), dict(start=at(.55), end=at(.56), error="failure"), sample(1.6)]
    data = trace(tmp_path, rows, closed=False)
    result = monitor.measure(arm(), [data])
    assert result["errors"] == 1
    assert result["issues"] == ["trace_not_closed", "read_error", "sampling_gap"]
    assert monitor.measure(arm(), [data, data])["issues"] == ["multiple_traces"]
    assert monitor.measure(arm(t=5), [data])["issues"] == ["no_samples"]
    one = trace(tmp_path, [sample(.5)])
    assert "insufficient_samples" in monitor.measure(arm(), [one])["issues"]
    assert "arm_not_measured" in monitor.measure(dict(arm(), status="error"), [one])["issues"]


def test_reject_corrupt_samples(tmp_path):
    bad = sample(.1)
    bad["values"]["gpu1"][2] = 101
    with pytest.raises(ValueError):
        trace(tmp_path, [bad])
    with pytest.raises(ValueError):
        trace(tmp_path, [sample(1), sample(.5)])
    with pytest.raises(ValueError):
        monitor.trace(tmp_path / "raw", [1])
    with pytest.raises(ValueError):
        monitor.measure(dict(arm(), kv="invalid"), [])


def test_read_straddling_arm_boundary(tmp_path):
    rows = [dict(start=at(-.1), end=at(.01), error="failure")]
    rows.extend(sample(.1 + i * .5) for i in range(4))
    assert monitor.measure(arm(), [trace(tmp_path, rows)])["issues"] == ["read_error"]


def test_windows_calls_mocked(monkeypatch):
    calls = []

    class Stub:
        def __init__(self, name, winmode):
            assert winmode == 0x800
            self.GetPerformanceInfo = host

        def nvmlInit_v2(self):
            calls.append("init")
            return 0

        def nvmlDeviceGetHandleByIndex_v2(self, index, out):
            out._obj.value = index.value + 1
            return 0

        def nvmlDeviceGetMemoryInfo(self, handle, out):
            out._obj.total = 900
            out._obj.used = handle.value * 100
            out._obj.free = 900 - out._obj.used
            return 0

        def nvmlShutdown(self):
            calls.append("shutdown")
            return 0

    def host(out, size):
        p = out._obj
        assert p.cb == size == monitor.ctypes.sizeof(monitor.Performance)
        p.PageSize = 4096
        p.PhysicalAvailable, p.PhysicalTotal = 2, 10
        p.CommitLimit, p.CommitTotal = 20, 17
        return 1

    monkeypatch.setattr(monitor.ctypes, "WinDLL", Stub, raising=False)
    monkeypatch.setattr(monitor.ctypes, "CDLL", Stub)
    source = monitor.Windows([1, 0])
    assert source.sample() == dict(physical=[40960, 8192], commit=[81920, 12288],
                                   gpu1=[900, 700, 200], gpu0=[900, 800, 100])
    source.close()
    assert calls == ["init", "shutdown"]


def test_campaign_report(tmp_path):
    trace(tmp_path, [sample(.1 + i * .5) for i in range(8)])
    first = dict(case=dict(gpus=[0, 1], rounds=1, candidate="kvarn4",
                           exclude=["fp8", "fp16", "q4_0", "k8v4"]))
    results = write(tmp_path / "results", first, arm(), arm("kvarn4", 2), {"status": "smoke"})
    args = Namespace(results=results, output=tmp_path / "summary", traces=[tmp_path / "raw"])
    assert monitor.report(args) == 0
    assert json.loads(args.output.read_text().splitlines()[-1]) == dict(arms=2, expected=2, issues=[])
    with pytest.raises(FileExistsError):
        monitor.report(args)
    args.output = tmp_path / "partial"
    write(results, first, arm())
    assert monitor.report(args) == 1
    assert "campaign_incomplete" in args.output.read_text()


@pytest.mark.parametrize("failure", [True, False])
def test_watch_records_errors_without_private_text(tmp_path, monkeypatch, failure):
    args = Namespace(trace=tmp_path / "trace", stop=tmp_path / "stop", gpus=[0, 1], interval_ms=500)
    calls = []

    class Fake:
        def __init__(self, gpus):
            assert gpus == [0, 1]

        def sample(self):
            calls.append(1)
            if len(calls) == 2:
                args.stop.touch()
                if failure:
                    raise OSError("private detail")
            return sample(0)["values"]

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(monitor, "Windows", Fake)
    monkeypatch.setattr(monitor.time, "sleep", lambda delay: None)
    assert monitor.watch(args) == int(failure)
    assert calls[-1] == "closed"
    assert "private detail" not in args.trace.read_text()
    data = monitor.trace(args.trace, [0, 1])
    assert len(data["samples"]) == 2
    assert ("error" in data["samples"][1][2]) == failure
