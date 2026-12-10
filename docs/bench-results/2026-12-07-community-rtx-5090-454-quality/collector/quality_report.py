"""Reconstruct paired quality and client latency from one or more stream journals."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import csv
from itertools import combinations
import json
import re
from pathlib import Path
from statistics import median, quantiles
import tempfile

from quality_stream import attempts_of, configuration, manifests_dir, records, sha256, tasks_of
from rubric import binom_two_sided, check, final


def trace_output(path):
    text, calls = [], {}
    reasoning_chars = 0
    usage, timings = {}, {}
    first, first_kind, answer = None, None, None
    for offset, data in records(path):
        if not isinstance(data, str) or data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            break
        if not isinstance(event, dict) or "error" in event:
            break
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        if isinstance(event.get("timings"), dict):
            timings = event["timings"]
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            content = delta.get("content")
            kinds = []
            if isinstance(reasoning, str) and reasoning:
                reasoning_chars += len(reasoning)
                kinds.append("reasoning")
            if isinstance(content, str) and content:
                text.append(content)
                kinds.append("answer")
            fragments = delta.get("tool_calls")
            for i, call in enumerate(fragments if isinstance(fragments, list) else []):
                if not isinstance(call, dict):
                    continue
                idx = call.get("index") if isinstance(call.get("index"), int) else i
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                target = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                for key, value in (("id", call.get("id")), ("name", function.get("name")), ("arguments", function.get("arguments"))):
                    if isinstance(value, str) and value:
                        target[key] += value
                        if key != "id":
                            kinds.append("tool_call")
            if kinds and first is None:
                first, first_kind = offset, kinds[0]
            if answer is None and any(k in ("answer", "tool_call") for k in kinds):
                answer = offset
    count, ms = timings.get("predicted_n"), timings.get("predicted_ms")
    tps = None
    if isinstance(count, (float, int)) and count >= 0 and isinstance(ms, (int, float)) and ms > 0:
        tps = count * 1000 / ms
    prompt_count, prompt_ms = timings.get("prompt_n"), timings.get("prompt_ms")
    prompt_rate = (1000 * prompt_count / prompt_ms if isinstance(prompt_count, int) and prompt_count >= 0
                   and isinstance(prompt_ms, (float, int)) and prompt_ms > 0 else None)
    details = usage.get("completion_tokens_details") or {}
    return {"content": "".join(text), "reasoning_len": reasoning_chars,
            "tool_calls": [calls[i] for i in sorted(calls)], "first_delta_kind": first_kind,
            "ttft_client_s": first, "first_answer_client_s": answer,
            "usage": usage or None, "usage_source": "server" if usage else None,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details, dict) else None,
            "engine_timings": timings or None, "decode_tps_engine": tps, "prefill_tps_engine": prompt_rate,
            "engine_decode_s": ms / 1000 if isinstance(ms, (float, int)) else None,
            "engine_prefill_s": prompt_ms / 1000 if isinstance(prompt_ms, (float, int)) else None}



def distribution(values):
    ordered = sorted(values)
    quartiles = quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else None
    return {"n": len(ordered), "median": median(ordered) if ordered else None,
            "q1": quartiles[0] if quartiles else None, "q3": quartiles[2] if quartiles else None}


def summarize(rows):
    result = {"planned": len(rows), "correct": sum(r["correct"] for r in rows),
              "observed": sum(bool(r["attempts"]) for r in rows),
              "retries": sum(max(0, len(r["attempts"]) - 1) for r in rows),
              "completed_on_retry": sum(any(a.get("status") == "completed" for a in r["attempts"][1:]) for r in rows),
              "status_counts": dict(Counter(r["status"] for r in rows)),
              "quality_counts": dict(Counter(r["quality_status"] for r in rows))}
    for field in ("ttft_client_s", "first_answer_client_s", "attempt_total_s", "user_total_s",
                  "decode_tps_engine", "effective_output_tps", "prefill_tps_engine", "engine_prefill_s", "engine_decode_s",
                  "completion_tokens", "reasoning_tokens"):
        values = [r[field] for r in rows if r.get(field) is not None and (field == "user_total_s" or r["status"] == "completed")]
        result[field] = distribution(values)
    return result


def quality_status(task, row):
    if row["status"] not in ("completed", "truncated"):
        return row["status"]
    if not row.get("content", "").strip():
        return "no_final_answer"
    if row["correct"]:
        return "correct"
    text = row["content"]
    if ((task["suite"] == "mmlupro" and final(text, r"\(?([A-J])\b") is None) or
            (task["suite"] == "gsm8k" and not re.search(r"\d", text))):
        return "invalid_format"
    return "incorrect"


def report(tasks_path, journals, phase, replicate, limit, planned=()):
    digest = sha256(tasks_path.read_bytes())
    tasks = tasks_of(tasks_path, limit)
    configs = {}
    data = defaultdict(list)
    for journal in journals:
        store = manifests_dir(journal)
        for path in sorted(store.glob("*.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["taskset_sha256"] == digest:
                configs[path.stem] = manifest
        for (cid, group_phase, rep, tid), group in attempts_of(journal).items():
            if group_phase == phase and rep == replicate:
                data[cid, tid].extend((a, store) for a in group)
    selected = {cid for cid, _ in data}
    if selected or planned:
        configs = {cid: m for cid, m in configs.items() if cid in selected}
    # A service which never starts still belongs to the planned denominator.
    def declared(cfg):
        dep = {k: v for k, v in cfg.get("deployment", {}).items() if k != "observed"}
        return {**cfg, "deployment": dep}
    for path in planned:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if not any(declared(m["config"]) == declared(cfg) for m in configs.values()):
            cid, manifest, _ = configuration(cfg, digest)
            configs[cid] = manifest
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for cid, manifest in configs.items():
            rows = []
            for task in tasks:
                group = sorted(data[cid, task["id"]], key=lambda item: (item[0]["attempt"], item[0]["started_utc"]))
                row = {"id": task["id"], "suite": task["suite"], "status": "missing", "correct": False, "attempts": []}
                if group:
                    entries = [a for a, _ in group]
                    primary, store = group[0]
                    row.update(trace_output(store / primary["trace"]))
                    row.update(status=primary.get("status", "interrupted"), finish=primary.get("finish"),
                               attempt_total_s=primary.get("attempt_total_s"), error=primary.get("error"))
                    for idx, (a, d) in enumerate(group):
                        parsed = row if idx == 0 else trace_output(d / a["trace"])
                        timing = {k: parsed[k] for k in ("ttft_client_s", "first_answer_client_s", "first_delta_kind",
                                                         "reasoning_len", "usage", "engine_timings", "decode_tps_engine")}
                        row["attempts"].append({**a, **timing, "trace": str(d / a["trace"])})
                    session_lengths = {}
                    for a in entries:
                        if "task_active_s" in a:
                            session_lengths[a["session"]] = a["task_active_s"]
                    ended = entries[-1].get("ended_utc")
                    row["active_user_s"] = (round(sum(session_lengths.values()), 6)
                        if all("task_active_s" in a for a in entries) else None)
                    # On a single invocation the monotonic timer includes client work and automatic waits.
                    # Across restarts the first-to-last wall clock also includes the operator's downtime.
                    if ended and len({a.get("session") for a in entries}) > 1:
                        row["user_total_s"] = round((datetime.fromisoformat(ended) - datetime.fromisoformat(primary["started_utc"])).total_seconds(), 6)
                    else:
                        row["user_total_s"] = row["active_user_s"]
                    if not ended and all("attempt_total_s" in a for a in entries):
                        row["user_total_s"] = round(sum(a["attempt_total_s"] + a.get("wait_before_s", 0) for a in entries), 6)
                    tokens = (row["usage"] or {}).get("completion_tokens")
                    elapsed = row.get("attempt_total_s")
                    row["effective_output_tps"] = tokens / elapsed if isinstance(tokens, int) and elapsed else None
                    if row["status"] in ("completed", "truncated") and row["content"]:
                        row["correct"] = bool(check(task, row, tmp))
                row["quality_status"] = quality_status(task, row)
                rows.append(row)
            suites = {s: summarize([r for r in rows if r["suite"] == s]) for s in dict.fromkeys(t["suite"] for t in tasks)}
            results.append({"name": manifest["config"]["name"], "config_id": cid, "manifest": manifest, "suites": suites,
                            "overall": summarize(rows), "questions": rows})
    pairs = []
    for a, b in combinations(results, 2):
        left = {r["id"] for r in a["questions"] if r["correct"]}
        right = {r["id"] for r in b["questions"] if r["correct"]}
        shared = ({r["id"] for r in a["questions"] if r["status"] == "completed"} &
                  {r["id"] for r in b["questions"] if r["status"] == "completed"})
        discordant = (left ^ right) & shared
        completed_comparison = {"n": len(shared), "only_a": len((left-right) & shared), "only_b": len((right-left) & shared),
                                "mcnemar_exact_p": binom_two_sided(len((left-right) & shared), len(discordant)) if shared else None}
        pairs.append({"a": a["config_id"], "b": b["config_id"], "both_correct": len(left & right),
                      "mcnemar_exact_p": binom_two_sided(len(left - right), len(left ^ right)), "both_completed": completed_comparison,
                      "only_a": sorted(left-right), "only_b": sorted(right-left),
                      "neither_correct": len(tasks) - len(left | right)})
    return {"taskset_sha256": digest, "rubric_sha256": sha256(Path(check.__code__.co_filename).read_bytes()),
            "reporter_sha256": sha256(Path(__file__).read_bytes()), "phase": phase, "replicate": replicate,
            "runs": results, "pairs": pairs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("tasks", type=Path)
    ap.add_argument("journals", type=Path, nargs="*")
    ap.add_argument("--planned-config", action="append", type=Path, default=[])
    ap.add_argument("--phase", choices=("quality", "pilot", "latency", "warmup"), default="quality")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--limit-per-suite", type=int)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args(argv)
    limit = args.limit_per_suite if args.limit_per_suite is not None else (4 if args.phase in ("pilot", "latency") else None)
    result = report(args.tasks, args.journals, args.phase, args.replicate, limit, args.planned_config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            fields = ["id", "suite", "config", "config_id", "status", "quality_status", "correct", "finish", "ttft_client_s", "first_answer_client_s",
                      "attempt_total_s", "user_total_s", "active_user_s", "decode_tps_engine", "effective_output_tps",
                      "prefill_tps_engine", "engine_prefill_s", "engine_decode_s", "prompt_tokens", "completion_tokens", "reasoning_tokens"]
            w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for run in result["runs"]:
                for row in run["questions"]:
                    w.writerow(dict(row, config=run["name"], config_id=run["config_id"]))
    for run in result["runs"]:
        total = run["overall"]
        print(f"{run['name']}: {total['correct']}/{total['planned']}  {total['status_counts']}")
    return 0
