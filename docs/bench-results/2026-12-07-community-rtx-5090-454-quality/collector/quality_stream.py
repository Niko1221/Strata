"""Capture stream attempts for the quality corpus. The journal and traces can be scored offline."""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_line(stream, obj):
    stream.write(json_bytes(obj) + b"\n")


def records(path):
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                # A process can stop in the middle of the last write.
                if line.endswith(b"\n") and line.strip():
                    yield json.loads(line)


def tasks_of(path, limit=None):
    counts = Counter()
    tasks = []
    for line in path.read_bytes().splitlines():
        task = json.loads(line)
        if limit is None or counts[task["suite"]] < limit:
            tasks.append(task)
        counts[task["suite"]] += 1
    return tasks


def manifests_dir(journal):
    return journal.with_name(journal.name + ".d")


def attempts_of(journal):
    attempts = {}
    for row in records(journal):
        attempts.setdefault(row["trace"], {}).update(row)
    grouped = defaultdict(list)
    for row in attempts.values():
        key = (row["config_id"], row["phase"], row["replicate"], row["id"])
        grouped[key].append(row)
    return grouped


def request_path(url):
    path = urlsplit(url).path.rstrip("/")
    if path.endswith("/chat/completions"):
        return path
    return path + ("/chat/completions" if path.endswith("/v1") else "/v1/chat/completions")


def open_journal(path):
    """Keep completed records and retain any torn tail next to its raw trace."""
    stream = path.open("a+b")
    stream.seek(0, 2)
    end = stream.tell()
    if end:
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            start = end
            while start > 0:
                left = max(0, start - 8192)
                stream.seek(left)
                block = stream.read(start - left)
                if b"\n" in block:
                    start = left + block.rindex(b"\n") + 1
                    break
                start = left
            stream.seek(start)
            tail = stream.read()
            try:
                json.loads(tail)
            except ValueError:
                manifests_dir(path).joinpath("interrupted-" + uuid4().hex + ".part").write_bytes(tail)
                stream.truncate(start)
            else:
                stream.write(b"\n")
    return stream


def configuration(cfg, taskset_digest):
    request = {"temperature": 0, "max_tokens": 16384, **cfg["request"], "stream": True,
               "stream_options": {"include_usage": True, **cfg["request"].get("stream_options", {})}}
    manifest = {"config": cfg, "schema_version": 1, "request": request, "taskset_sha256": taskset_digest,
                "collector_sha256": sha256(Path(__file__).read_bytes())}
    config_id = sha256(json_bytes(manifest))
    return config_id, manifest, request


def capture(args):
    # The benchmark's transport is shared. The quality experiment supplies its own sampling and token budget.
    terminal = next(p / "terminal" for p in Path(__file__).resolve().parents if (p / "terminal/strata_cli").is_dir())
    sys.path.insert(0, str(terminal))
    from strata_cli.bench_standard import Target, stream_payload

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    config_id, manifest, request = configuration(cfg, sha256(args.tasks.read_bytes()))
    store = manifests_dir(args.out)
    store.mkdir(parents=True, exist_ok=True)
    (store / (config_id + ".json")).write_bytes(json_bytes(manifest) + b"\n")
    target = Target(args.url, os.environ.get(args.key_env))
    path = request_path(args.url)
    limit = args.limit_per_suite
    if limit is None and args.phase in ("pilot", "latency"):
        limit = 4
    tasks = tasks_of(args.tasks, limit)
    session = uuid4().hex
    with open_journal(args.out) as journal:
        previous = attempts_of(args.out)
        for task in tasks:
            key = (config_id, args.phase, args.replicate, task["id"])
            earlier = previous[key]
            if any(a.get("status") in ("completed", "truncated") for a in earlier):
                continue
            first = max((a["attempt"] for a in earlier), default=0) + 1
            active_start = time.monotonic()
            for number in range(first, args.attempts + 1):
                wait_start = time.monotonic()
                if number > first:
                    time.sleep(args.retry_wait)
                waited = time.monotonic() - wait_start if number > first else 0.0
                trace_name = uuid4().hex + ".jsonl"
                row = {"id": task["id"], "suite": task["suite"], "config_id": config_id,
                       "phase": args.phase, "replicate": args.replicate, "attempt": number, "session": session, "trace": trace_name,
                       "started_utc": datetime.now(timezone.utc).isoformat(), "wait_before_s": round(waited, 6)}
                write_line(journal, row)
                journal.flush()
                payload = {**request, "messages": [{"role": "user", "content": task["prompt"]}]}
                with (store / trace_name).open("xb") as trace:
                    def remember(offset, data):
                        try:
                            value = data.decode("utf-8")
                        except UnicodeDecodeError:
                            value = {"base64": base64.b64encode(data).decode("ascii")}
                        write_line(trace, [offset, value])

                    raw = stream_payload(target, payload, timeout_s=args.timeout, on_data=remember, path=path,
                                         collect_deltas=False)
                error = raw.get("error")
                finish = raw.get("finish_reason")
                if raw.get("interrupted"):
                    status = "interrupted"
                elif error and error.get("kind") == "malformed_stream":
                    status = "incomplete"
                elif error:
                    status = "failed"
                elif finish == "length":
                    status = "truncated"
                elif raw["done"] and finish in ("stop", "tool_calls"):
                    status = "completed"
                else:
                    status = "incomplete"
                elapsed = round((raw["t_end"] - raw["t0"]) / 1e9, 6)
                write_line(journal, {**row, "status": status, "http_status": raw["http_status"], "error": error,
                                     "attempt_total_s": elapsed, "task_active_s": round(time.monotonic() - active_start, 6),
                                     "ended_utc": datetime.now(timezone.utc).isoformat(), "finish": finish, "done": raw["done"]})
                journal.flush()
                print(f"{task['id']}  attempt {number}  {status}  {elapsed:.3f}s", flush=True)
                if raw.get("interrupted"):
                    return 130
                if status in ("completed", "truncated"):
                    break
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("url")
    ap.add_argument("key_env")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--config", type=Path, required=True, help="JSON with name, request and deployment identity")
    ap.add_argument("--phase", choices=("quality", "pilot", "latency", "warmup"), default="quality")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--limit-per-suite", type=int)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--retry-wait", type=float, default=20)
    ap.add_argument("--timeout", type=float, default=1800)
    return capture(ap.parse_args(argv))
