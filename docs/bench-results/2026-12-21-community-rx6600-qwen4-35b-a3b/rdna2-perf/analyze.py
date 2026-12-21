#!/usr/bin/env python3
"""Validate the compact JSONL evidence package and recompute its statistics."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEQUENCE = [
    ("block1-control-1", 1, "control"), ("block1-test-1", 1, "test"),
    ("block1-test-2", 1, "test"), ("block1-control-2", 1, "control"),
    ("block2-control-1", 2, "control"), ("block2-test-1", 2, "test"),
    ("block2-test-2", 2, "test"), ("block2-control-2", 2, "control"),
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["run"]: row for row in rows}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_sse(raw: bytes) -> dict:
    content = []
    reasoning = []
    usage = None
    finish = None
    response_id = None
    for line in raw.splitlines():
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            continue
        chunk = json.loads(data)
        response_id = chunk.get("id") or response_id
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    text = "".join(content)
    thought = "".join(reasoning)
    return {
        "sha256": sha(raw), "id": response_id, "content": text, "reasoning_content": thought,
        "usage": usage, "finish_reason": finish,
        "content_sha256": sha(text.encode("utf-8")), "reasoning_sha256": sha(thought.encode("utf-8")),
    }


def window_stats(rows: list[dict], start: float, end: float) -> dict:
    selected = [r for r in rows if start <= r["_utc"] <= end and float(r.get("util_pct") or 0) > 50]
    if not selected:
        return {"load_samples": 0}
    mem = [float(r["mem_mhz"]) for r in selected]
    tgp = [float(r["tgp_w"]) for r in selected if r.get("tgp_w")]
    return {
        "load_samples": len(selected), "memory_clock_median_mhz": statistics.median(mem),
        "memory_clock_min_mhz": min(mem), "memory_clock_last_mhz": mem[-1],
        "samples_below_1700_mhz": sum(value < 1700 for value in mem),
        "samples_below_1500_mhz": sum(value < 1500 for value in mem),
        "tgp_median_w": statistics.median(tgp) if tgp else None,
        "tgp_min_w": min(tgp) if tgp else None, "tgp_max_w": max(tgp) if tgp else None,
    }


def trace_stats(raw: str, started_unix: float, engine: dict) -> dict:
    rows = [r for r in csv.DictReader(io.StringIO(raw)) if r.get("mem_mhz")]
    for row in rows:
        row["_utc"] = started_unix + float(row["t"])
    start = engine["time"]
    prompt_end = start + engine["prompt_ms"] / 1000
    end = start + engine.get("duration_s", (engine["prompt_ms"] + engine["decode_ms"]) / 1000)
    prefill = window_stats(rows, start, prompt_end)
    decode = window_stats(rows, prompt_end, end)
    count = decode.get("load_samples", 0)
    clock_valid = (
        count >= 5 and decode.get("memory_clock_median_mhz", 0) >= 1700
        and decode.get("memory_clock_last_mhz", 0) >= 1700
        and (count - decode.get("samples_below_1700_mhz", count)) / count >= 0.9
    )
    tgp_ok = decode.get("tgp_median_w") is not None and decode["tgp_median_w"] >= 65
    notes = ["brief memory-clock dip during decode; see raw trace"] if decode.get("samples_below_1700_mhz") else []
    return {
        "samples": len(rows), "trace_started_unix": started_unix, "prefill": prefill, "decode": decode,
        "clock_valid": clock_valid, "tgp_not_degraded": tgp_ok, "notes": notes,
        "valid": clock_valid and tgp_ok,
    }


def validate_run(run: dict, responses: dict, metrics_rows: dict, logs: dict, traces: dict) -> dict:
    name = run["name"]
    arm = run["arm"]
    measurement = run["measurement"]
    engine = measurement["engine"]
    output = run["output"]
    response_row = responses[name]
    response_raw = response_row["raw"].encode("utf-8")
    sse = parse_sse(response_raw)
    metrics_row = metrics_rows[name]
    metrics_raw = metrics_row["raw"].encode("utf-8")
    metrics = json.loads(metrics_raw)
    metric_request = next((r for r in metrics.get("requests", []) if r.get("id") == engine.get("id")), None)
    log_row = logs[name]
    log_raw = log_row["sanitized_text"].encode("utf-8")
    log = log_raw.decode("utf-8")
    command = next((line for line in log.splitlines() if "engine started:" in line), "").split("engine started: ", 1)[-1]
    prompt_line = next((line for line in log.splitlines() if "prompt 12998 tokens =" in line), "")
    preset_on = "RDNA2 perf preset ON" in log
    pin_by_need = "pin by need:" in log and " GiB pinned" in log and "experts via mmap" not in log
    trace_row = traces[name]
    trace_raw = trace_row["raw"].encode("utf-8")
    trace = trace_stats(trace_row["raw"], run["trace_started_unix"], engine)
    checks = {
        "http_complete": run.get("status") == "complete" and measurement.get("status") == "complete",
        "preflight_mode": run.get("preflight", {}).get("engine_mode") == "pin-by-need",
        "preflight_preset": run.get("preflight", {}).get("preset_on") == (arm == "control"),
        "log_mode": pin_by_need, "log_preset": preset_on == (arm == "control"),
        "prompt_fresh": engine.get("reused") == 0 and engine.get("prompt_read") == 12998,
        "usage_fresh": measurement.get("usage", {}).get("prompt_tokens") == 12998
                      and measurement.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens") == 0,
        "output_cap": measurement.get("usage", {}).get("completion_tokens") == 512,
        "response_hash": measurement.get("response_sha256") == sse["sha256"] == response_row["sha256"] == sha(response_raw),
        "metrics_hash": measurement.get("metrics_sha256") == metrics_row["sha256"] == sha(metrics_raw),
        "engine_log_hash": run.get("engine_log_sha256") == log_row["sanitized_sha256"] == sha(log_raw),
        "raw_engine_log_hash": run.get("raw_engine_log_sha256") == log_row["raw_sha256"],
        "trace_hash": run.get("trace_sha256") == trace_row["sha256"] == sha(trace_raw),
        "trace_timestamp": trace_row["started_unix"] == run["trace_started_unix"],
        "sse_output_match": all((
            sse["id"] == output.get("id"), sse["content"] == output.get("content"),
            sse["reasoning_content"] == output.get("reasoning_content"),
            sse["usage"] == output.get("usage"), sse["finish_reason"] == output.get("finish_reason"),
        )),
        "metrics_request_match": metric_request is not None and all((
            metric_request.get("prompt_tokens") == engine.get("prompt_tokens"),
            metric_request.get("output_tokens") == engine.get("output_tokens"),
            metric_request.get("prompt_ms") == engine.get("prompt_ms"),
            metric_request.get("decode_ms") == engine.get("decode_ms"),
            metric_request.get("reused") == engine.get("reused"),
        )),
        "log_request_present": bool(prompt_line) and " 512 generated in " in prompt_line,
        "trace_valid": trace["valid"],
    }
    return {
        "name": name, "block": run["block"], "arm": arm, "valid": all(checks.values()),
        "checks": checks, "trace": trace, "engine_command": command, "prompt_log_line": prompt_line,
        "prefill_tok_s": measurement.get("engine_prefill_tok_s"), "decode_tok_s": measurement.get("engine_decode_tok_s"),
        "ttft_s": measurement.get("client", {}).get("ttft_s"), "wall_s": measurement.get("client", {}).get("wall_s"),
        "prompt_tokens": engine.get("prompt_tokens"), "reused_tokens": engine.get("reused"),
        "output_tokens": engine.get("output_tokens"),
        "reasoning_tokens": measurement.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens"),
        "hit_rate": engine.get("hit_rate"), "mtp_acceptance": measurement.get("mtp_acceptance"),
        "finish_reason": engine.get("finish"), "content_sha256": sse["content_sha256"],
        "reasoning_sha256": sse["reasoning_sha256"], "response_sha256": sse["sha256"],
    }


def stats(values: list[float]) -> dict:
    return {"n": len(values), "median": statistics.median(values), "mean": statistics.mean(values),
            "min": min(values), "max": max(values)}


def main() -> int:
    campaign = load_json(ROOT / "campaign.json")
    responses = load_jsonl(ROOT / "responses.jsonl")
    metrics_rows = load_jsonl(ROOT / "metrics.jsonl")
    logs = load_jsonl(ROOT / "engine-logs.jsonl")
    traces = load_jsonl(ROOT / "traces.jsonl")
    by_name = {run["name"]: run for run in campaign["runs"]}
    runs = [validate_run(by_name[name], responses, metrics_rows, logs, traces) for name, _, _ in SEQUENCE]
    valid_runs = [run for run in runs if run["valid"]]
    payload_raw = (ROOT / "payload-template.json").read_bytes()
    payload = json.loads(payload_raw)
    prompt_raw = payload["messages"][0]["content"].encode("utf-8")
    result = {
        "ok": len(valid_runs) == 8, "run_count": len(runs), "valid_count": len(valid_runs),
        "payload_hashes": sorted({run["payload_sha256"] for run in campaign["runs"]}),
        "prompt_hashes": sorted({run["prompt_sha256"] for run in campaign["runs"]}),
        "engine_command_count": len({run["engine_command"] for run in runs}),
        "payload_file_valid": sha(payload_raw) == campaign["payload"]["sha256"],
        "prompt_file_valid": sha(prompt_raw) == campaign["prompt"]["sha256"],
        "runs": runs,
    }
    result["ok"] = (result["ok"] and len(result["payload_hashes"]) == 1 and len(result["prompt_hashes"]) == 1
                    and result["engine_command_count"] == 1 and result["payload_file_valid"] and result["prompt_file_valid"])
    (ROOT / "analysis").mkdir(exist_ok=True)
    write_json(ROOT / "analysis" / "validation.json", result)

    summary = {"ok": result["ok"], "arms": {}, "blocks": {}, "changes": {}, "outputs": {}}
    for arm in ("control", "test"):
        selected = [run for run in valid_runs if run["arm"] == arm]
        summary["arms"][arm] = {
            key: stats([run[key] for run in selected if run.get(key) is not None])
            for key in ("prefill_tok_s", "decode_tok_s", "ttft_s", "wall_s", "hit_rate", "mtp_acceptance", "output_tokens", "reasoning_tokens")
            if any(run.get(key) is not None for run in selected)
        }
    for block in (1, 2):
        summary["blocks"][str(block)] = {}
        for arm in ("control", "test"):
            selected = [run for run in valid_runs if run["block"] == block and run["arm"] == arm]
            summary["blocks"][str(block)][arm] = {key: stats([run[key] for run in selected]) for key in ("prefill_tok_s", "decode_tok_s")}
    for key in ("prefill_tok_s", "decode_tok_s"):
        control = summary["arms"].get("control", {}).get(key)
        test = summary["arms"].get("test", {}).get(key)
        if control and test:
            summary["changes"][key] = {
                "median_percent": 100 * (test["median"] / control["median"] - 1),
                "mean_percent": 100 * (test["mean"] / control["mean"] - 1),
            }
    groups = {}
    for run in valid_runs:
        groups.setdefault(run["content_sha256"] + ":" + run["reasoning_sha256"], []).append(run["name"])
    summary["outputs"] = {"distinct_content_and_reasoning_hashes": len(groups), "groups": list(groups.values())}
    write_json(ROOT / "analysis" / "stats.json", summary)
    for run in runs:
        print(f"{run['name']:20s} {run['arm']:7s} valid={run['valid']} prefill={run['prefill_tok_s']:.2f} decode={run['decode_tok_s']:.2f}")
        if not run["valid"]:
            print("  failed:", [key for key, value in run["checks"].items() if not value])
    print(json.dumps({"ok": summary["ok"], "changes": summary["changes"], "outputs": summary["outputs"]}, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
