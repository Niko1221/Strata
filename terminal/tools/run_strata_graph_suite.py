#!/usr/bin/env python3
"""Run the graph benchmark sequentially, waiting for a verified idle endpoint."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import strata_graph_agent as agent
import strata_graph_benchmark as benchmark


DEFAULT_MODES = ("no_context", "fixed_context", "adaptive")


class SuiteError(RuntimeError):
    pass


def completed_pairs(path: Path, model: str) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise SuiteError(f"invalid result JSONL at line {line_no}") from exc
        if not isinstance(row, dict):
            raise SuiteError(f"invalid result row at line {line_no}")
        rows.append(row)
    return {
        (row["case_id"], row["mode"])
        for row in rows
        if isinstance(row.get("case_id"), str)
        and row.get("mode") in DEFAULT_MODES
        and row.get("status") == "completed"
        and (row.get("result") or {}).get("model") == model
    }


def build_schedule(
    cases: list[dict],
    modes: tuple[str, ...] = DEFAULT_MODES,
    completed: set[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    completed = completed or set()
    schedule = []
    for index, case in enumerate(cases):
        rotated = modes[index % len(modes):] + modes[:index % len(modes)]
        for mode in rotated:
            pair = (case["id"], mode)
            if pair not in completed:
                schedule.append(pair)
    return schedule


def external_benchmark_processes(
    target_port: int | None = None,
    proc_root: Path = Path("/proc"),
) -> list[str]:
    """Find unrelated benchmark runners and competing Strata servers."""
    found = []
    current_pid = os.getpid()
    benchmark_names = (
        "strata_bench.py",
        "strata_graph_benchmark.py",
        "run_strata_graph_suite.py",
        "run_strata_selective_suite.py",
        "run_strata_compact_semantic_suite.py",
    )

    # A suite and its child benchmark are one workflow, not competitors.
    ancestors = set()
    parent = current_pid
    while parent > 1:
        try:
            raw = (proc_root / str(parent) / "stat").read_text()
            fields = raw.rsplit(")", 1)[1].split()
            parent = int(fields[1])
        except (OSError, ValueError, IndexError):
            break
        if parent <= 1 or parent in ancestors:
            break
        ancestors.add(parent)

    for cmdline_path in proc_root.glob("[0-9]*/cmdline"):
        try:
            pid = int(cmdline_path.parent.name)
            if pid == current_pid or pid in ancestors:
                continue
            argv = [
                part.decode("utf-8", errors="replace")
                for part in cmdline_path.read_bytes().split(b"\0")
                if part
            ]
            comm = (cmdline_path.parent / "comm").read_text().strip()
        except (OSError, ValueError):
            continue

        matched = None
        if comm in ("python", "python3", "python3.12", "pypy3"):
            matched = next(
                (name for name in benchmark_names if any(Path(arg).name == name for arg in argv)),
                None,
            )
        elif comm in ("bash", "sh", "dash") and "-c" in argv:
            command_text = " ".join(argv)
            if "python" not in command_text:
                command_text = ""
            matched = next((name for name in benchmark_names if name in command_text), None)
        if matched:
            found.append(f"{pid}:{matched}")
            continue

        is_server = any(arg.endswith("/terminal/serve/server.py") for arg in argv)
        if is_server and "--engine" in argv and "--port" in argv:
            try:
                engine = argv[argv.index("--engine") + 1]
                port = int(argv[argv.index("--port") + 1])
            except (IndexError, ValueError):
                continue
            if engine == "strata" and target_port is not None and port != target_port:
                found.append(f"{pid}:strata-server(port={port})")
    return sorted(found)


def wait_for_idle(
    base_url: str,
    model: str,
    *,
    max_wait: float,
    poll_interval: float,
    status_call=None,
    process_probe=None,
    sleep=time.sleep,
) -> None:
    status_call = status_call or agent.http_json
    process_probe = process_probe or external_benchmark_processes
    from urllib.parse import urlsplit
    target_port = urlsplit(base_url).port
    deadline = time.monotonic() + max_wait
    last_state = "unknown"
    while True:
        try:
            status = status_call(base_url.rstrip("/") + "/v1/status", timeout=5)
        except agent.GraphAgentError as exc:
            last_state = f"target API unavailable: {exc}"
        else:
            activity = status.get("activity") if isinstance(status.get("activity"), dict) else {}
            in_flight = activity.get("in_flight")
            if status.get("loaded") is not True:
                last_state = "target Strata model is not loaded"
            elif type(in_flight) is int and in_flight == 0:
                try:
                    listing = status_call(base_url.rstrip("/") + "/v1/models", timeout=5)
                except agent.GraphAgentError as exc:
                    last_state = f"target model catalog unavailable: {exc}"
                else:
                    data = listing.get("data")
                    if not isinstance(data, list) or not any(
                        isinstance(item, dict) and item.get("id") == model for item in data
                    ):
                        raise SuiteError("target model identity is not present in the loaded model catalog")
                    external = process_probe(target_port)
                    if not external:
                        return
                    last_state = "external benchmark active: " + ",".join(external)
            else:
                last_state = f"in_flight={in_flight!r}"
        if time.monotonic() >= deadline:
            raise SuiteError(f"timed out waiting for idle endpoint ({last_state})")
        sleep(poll_interval)


def run_suite(
    *,
    dataset: Path,
    output: Path,
    base_url: str,
    model: str,
    modes: tuple[str, ...] = DEFAULT_MODES,
    max_tokens: int = 768,
    timeout: float = 120,
    max_wait: float = 900,
    poll_interval: float = 3,
    max_attempts: int = 3,
    status_call=None,
    process_probe=None,
    process_run=subprocess.run,
    sleep=time.sleep,
) -> dict:
    cases = benchmark.load_cases(dataset)
    done = completed_pairs(output, model)
    schedule = build_schedule(cases, modes, done)
    if not schedule:
        return {"scheduled": 0, "completed": 0, "skipped": len(done), "held": 0}
    script = Path(__file__).with_name("strata_graph_benchmark.py")
    completed = held = 0
    for case_id, mode in schedule:
        success = False
        for attempt in range(1, max_attempts + 1):
            wait_for_idle(
                base_url, model, max_wait=max_wait,
                poll_interval=poll_interval, status_call=status_call,
                process_probe=process_probe, sleep=sleep,
            )
            command = [
                sys.executable, str(script),
                "--dataset", str(dataset),
                "--case-id", case_id,
                "--mode", mode,
                "--output", str(output),
                "--base-url", base_url,
                "--model", model,
                "--max-tokens", str(max_tokens),
                "--timeout", str(timeout),
                "--runs", "1",
            ]
            if mode in ("fixed_context", "adaptive"):
                command.append("--enable-repository-context")
            proc = process_run(
                command, capture_output=True, text=True,
                timeout=timeout + 30, check=False,
            )
            if proc.returncode != 0:
                raise SuiteError(
                    f"{case_id}/{mode} failed to execute: {(proc.stderr or proc.stdout)[-1000:]}"
                )
            try:
                record = json.loads(proc.stdout)
            except ValueError as exc:
                raise SuiteError(f"{case_id}/{mode} returned invalid benchmark output") from exc
            if record.get("status") == "completed":
                result = record.get("result") or {}
                usage = result.get("usage") or {}
                total = usage.get("total_tokens")
                latency = sum(
                    row.get("latency_ms", 0)
                    for row in result.get("model_rounds", [])
                    if isinstance(row, dict)
                )
                print(json.dumps({
                    "case_id": case_id, "mode": mode, "status": "completed",
                    "attempt": attempt, "total_tokens": total,
                    "model_latency_ms": round(latency, 2),
                    "tool_rounds": result.get("tool_rounds", 0),
                }), flush=True)
                completed += 1
                success = True
                break
            held += 1
            reason = (record.get("result") or {}).get("hold_reason")
            print(json.dumps({
                "case_id": case_id, "mode": mode, "status": "held",
                "attempt": attempt, "reason": reason,
            }), flush=True)
            if isinstance(reason, str) and (
                reason.startswith("local inference host ")
                or reason.startswith("x1-370 fleet pressure guard")
            ):
                raise SuiteError(
                    f"{case_id}/{mode} blocked by resource admission: {reason}"
                )
            sleep(poll_interval)
        if not success:
            raise SuiteError(f"{case_id}/{mode} remained held after {max_attempts} attempts")
    return {
        "scheduled": len(schedule),
        "completed": completed,
        "skipped": len(done),
        "held_attempts": held,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=benchmark.DEFAULT_DATASET)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", default=agent.DEFAULT_BASE)
    parser.add_argument("--model", required=True)
    parser.add_argument("--modes", nargs="+", choices=DEFAULT_MODES, default=list(DEFAULT_MODES))
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-wait", type=float, default=900)
    parser.add_argument("--poll-interval", type=float, default=3)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes cannot contain duplicates")
    lock_path = args.output.with_suffix(args.output.suffix + ".suite.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lock_path.open("w", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SuiteError("another benchmark suite is already running")
            result = run_suite(
                dataset=args.dataset, output=args.output, base_url=args.base_url,
                model=args.model, modes=tuple(args.modes), max_tokens=args.max_tokens,
                timeout=args.timeout, max_wait=args.max_wait,
                poll_interval=args.poll_interval, max_attempts=args.max_attempts,
            )
    except (OSError, ValueError, benchmark.BenchmarkError, agent.GraphAgentError, SuiteError) as exc:
        parser.exit(1, f"suite held: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
