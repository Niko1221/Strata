from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

JSON_PREFIX = "strata-q36: divergence-json "
CANONICAL_STAGES = ("input", "himage", "routed", "shared", "out")
TERMINAL_ROOT = Path(__file__).resolve().parents[1] / "terminal"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def split_complete_lines(data: bytes) -> tuple[list[bytes], bytes]:
    parts = data.split(b"\n")
    return parts[:-1], parts[-1]


def decode_records(data: bytes) -> tuple[list[dict], bytes, list[dict]]:
    lines, tail = split_complete_lines(data)
    records = []
    errors = []
    for index, raw in enumerate(lines):
        text = raw.decode("utf-8", "replace")
        if not text.startswith(JSON_PREFIX):
            continue
        payload = text[len(JSON_PREFIX):]
        try:
            record = json.loads(payload)
            if not isinstance(record, dict):
                raise ValueError("record is not an object")
            records.append(record)
        except (ValueError, TypeError) as exc:
            errors.append({"line": index, "error": str(exc), "payload": payload})
    return records, tail, errors


def canonical_key(record: dict) -> tuple:
    return (
        record.get("schema"), record.get("sequence"), record.get("layer"), record.get("stage"),
        record.get("status"), record.get("reason"), record.get("p0"), record.get("T"),
        record.get("entries"), record.get("blocks"), record.get("features"),
        record.get("row"), record.get("sample_scope"), record.get("metadata_hash"),
    )


def validate_canonical(records: list[dict]) -> list[dict]:
    errors = []
    previous_sequence = -1
    groups: list[tuple[tuple, list[str]]] = []
    for record in records:
        sequence = record.get("sequence")
        if not isinstance(sequence, int) or sequence <= previous_sequence:
            errors.append({"kind": "sequence", "record": record})
        previous_sequence = sequence if isinstance(sequence, int) else previous_sequence
        key = (record.get("layer"), record.get("p0"), record.get("T"))
        stage = record.get("stage")
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(stage)
    for key, stages in groups:
        if tuple(stages) != CANONICAL_STAGES:
            errors.append({"kind": "canonical_order", "layer": key[0], "p0": key[1], "T": key[2], "stages": stages})
    return errors


def compare_record(baseline: dict, candidate: dict) -> dict | None:
    identity = ("schema", "sequence", "layer", "stage", "p0", "T")
    if any(baseline.get(key) != candidate.get(key) for key in identity):
        return {"kind": "schema_order_mismatch", "baseline": baseline, "candidate": candidate}
    baseline_status = baseline.get("status")
    candidate_status = candidate.get("status")
    if baseline_status != candidate_status:
        if {baseline_status, candidate_status} == {"ok", "unavailable"}:
            return {"kind": "availability_difference", "baseline": baseline, "candidate": candidate}
        return {"kind": "schema_order_mismatch", "baseline": baseline, "candidate": candidate}
    if canonical_key(baseline) != canonical_key(candidate):
        return {"kind": "schema_order_mismatch", "baseline": baseline, "candidate": candidate}
    if baseline_status == "unavailable":
        return None
    if baseline_status != "ok":
        return {"kind": "schema_order_mismatch", "baseline": baseline, "candidate": candidate}
    if baseline.get("hash") is None or candidate.get("hash") is None:
        return {"kind": "schema_order_mismatch", "baseline": baseline, "candidate": candidate}
    if baseline.get("hash") != candidate.get("hash"):
        return {"kind": "numerical_mismatch", "field": "hash", "baseline": baseline, "candidate": candidate}
    if ("floats" in baseline) != ("floats" in candidate):
        return {"kind": "numerical_mismatch", "field": "floats_presence", "baseline": baseline, "candidate": candidate}
    if baseline.get("floats") != candidate.get("floats"):
        return {"kind": "numerical_mismatch", "field": "floats", "baseline": baseline, "candidate": candidate}
    return None


class StreamComparator:
    def __init__(self, baseline: list[dict]):
        self.baseline = baseline
        self.index = 0
        self.candidate: list[dict] = []
        self.events: list[dict] = []
        self.fatal: dict | None = None

    def push(self, record: dict) -> None:
        if self.fatal is not None:
            return
        self.candidate.append(record)
        if self.index >= len(self.baseline):
            self.fatal = {"kind": "schema_order_mismatch", "reason": "extra_record", "candidate": record}
            return
        event = compare_record(self.baseline[self.index], record)
        if event is not None:
            self.events.append(event)
            if event["kind"] in {"numerical_mismatch", "schema_order_mismatch"}:
                self.fatal = event
        self.index += 1

    def finish(self) -> dict:
        if not self.baseline or not self.candidate:
            return {"verdict": "incomplete", "reason": "empty_sequence", "events": self.events,
                    "compared": self.index, "baseline_records": len(self.baseline), "candidate_records": len(self.candidate)}
        if self.fatal is not None:
            return {"verdict": self.fatal["kind"], "mismatch": self.fatal, "events": self.events,
                    "compared": self.index, "baseline_records": len(self.baseline), "candidate_records": len(self.candidate)}
        if self.index != len(self.baseline):
            return {"verdict": "incomplete", "reason": "missing_records", "events": self.events,
                    "compared": self.index, "baseline_records": len(self.baseline), "candidate_records": len(self.candidate)}
        errors = validate_canonical(self.candidate)
        if errors:
            return {"verdict": "incomplete", "reason": "canonical_sequence", "errors": errors, "events": self.events,
                    "compared": self.index, "baseline_records": len(self.baseline), "candidate_records": len(self.candidate)}
        return {"verdict": "pass", "events": self.events, "compared": self.index,
                "baseline_records": len(self.baseline), "candidate_records": len(self.candidate)}


def compare_records(baseline: list[dict], candidate: list[dict], *, ignore_hash: bool = False) -> dict:
    comparator = StreamComparator(baseline)
    for record in candidate:
        if ignore_hash and record.get("status") == "ok":
            record = dict(record)
            record["hash"] = comparator.baseline[comparator.index].get("hash") if comparator.index < len(comparator.baseline) else record.get("hash")
        comparator.push(record)
    return comparator.finish()


def run_process_inventory(command: list[str], timeout: float) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise RuntimeError(f"process inventory failed: {type(exc).__name__}: {exc}") from exc
    if result.returncode != 0 or result.stdout is None or not result.stdout.strip():
        raise RuntimeError(f"process inventory failed: rc={result.returncode}, stdout={result.stdout!r}")
    return result.stdout


def baseline_incomplete(result: dict) -> bool:
    return any(result.get(key) for key in ("error", "parse_errors", "canonical_errors", "orphans", "partial_tail"))


def apply_partial_tail(result: dict, partial_tail: str) -> dict:
    if partial_tail and result.get("verdict") == "pass":
        return {"verdict": "incomplete", "reason": "partial_tail", "events": result.get("events", []),
                "compared": result.get("compared"), "baseline_records": result.get("baseline_records"),
                "candidate_records": result.get("candidate_records")}
    return result


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        output = run_process_inventory(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], 5.0)
        return str(pid) in output
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        raise RuntimeError(f"process liveness check failed: {exc}") from exc


def descendant_pids(pid: int) -> list[int]:
    pairs = []
    root_seen = False
    for attempt in range(5):
        if os.name == "nt":
            command = ["powershell", "-NoProfile", "-Command",
                       "Get-CimInstance Win32_Process | ForEach-Object { '{0} {1}' -f $_.ProcessId,$_.ParentProcessId }"]
            output = run_process_inventory(command, 10.0)
        else:
            output = run_process_inventory(["ps", "-eo", "pid=,ppid="], 5.0)
        lines = [line for line in output.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("process inventory is empty")
        pairs = []
        for line in lines:
            parts = line.split()
            if len(parts) != 2:
                raise RuntimeError(f"process inventory parse failed: {line!r}")
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except ValueError as exc:
                raise RuntimeError(f"process inventory parse failed: {line!r}") from exc
        root_seen = any(child == pid for child, _ in pairs)
        if root_seen:
            break
        if attempt != 4:
            time.sleep(0.1)
    if not root_seen:
        raise RuntimeError(f"process inventory missing root pid: {pid}")
    children = {pid}
    changed = True
    while changed:
        changed = False
        for child, parent in pairs:
            if parent in children and child not in children:
                children.add(child)
                changed = True
    children.discard(pid)
    return sorted(children)


def stop_process_tree(process: subprocess.Popen, grace: float = 10.0) -> list[int]:
    descendants = descendant_pids(process.pid)
    watched = [process.pid, *descendants]

    def terminate(sig: int) -> None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return
        try:
            group_leader = os.getpgid(process.pid) == process.pid
        except OSError:
            group_leader = False
        if group_leader:
            os.killpg(process.pid, sig)
        else:
            for pid in descendants:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    if process.poll() is None:
        terminate(signal.SIGTERM)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                terminate(signal.SIGKILL)
            process.wait(timeout=grace)
    elif descendants:
        terminate(signal.SIGKILL)
    deadline = time.monotonic() + grace
    survivors = []
    while time.monotonic() < deadline:
        survivors = [pid for pid in watched if pid_alive(pid)]
        if not survivors:
            break
        time.sleep(0.05)
    return survivors


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def http_json(url: str, payload=None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_health(port: int, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited before health: rc={process.returncode}")
        try:
            http_json(url, timeout=2.0)
            return
        except (OSError, ValueError, urllib.error.URLError):
            time.sleep(0.1)
    raise TimeoutError("server health timeout")


def start_server(config_path: Path, port: int, server_log_fd: int) -> subprocess.Popen:
    command = [sys.executable, "-m", "serve.server", "--engine", "strata",
               "--config", str(config_path), "--port", str(port)]
    kwargs = {"cwd": str(TERMINAL_ROOT), "stdout": server_log_fd, "stderr": subprocess.STDOUT}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, **kwargs)


def dummy_process_kwargs() -> dict:
    return {} if os.name == "nt" else {"start_new_session": True}


def make_config(exe: Path, model: Path, tokenizer: Path, log_path: Path, route: str,
                max_context: int, chunk: int, extra_args: list[str], floats: bool, cli_flag: bool = True) -> dict:
    env = {
        "STRATA_Q36_ROUTE_SELECTOR": route,
        "STRATA_Q36_DIVERGENCE_TRACE": "1",
        "STRATA_Q36_DIVERGENCE_TRACE_FLOATS": "1" if floats else "0",
        "STRATA_PF_FUSED_I8_PARITY": "1",
        "STRATA_PF_FUSED_I8_DP4A": "0",
    }
    args = ["--model", str(model.resolve()), "--max-context", str(max_context), "--chunk", str(chunk)]
    if cli_flag:
        args.append("--trace-divergence")
    args.extend(extra_args)
    return {
        "exe": str(exe.resolve()),
        "args": args,
        "cwd": str(exe.resolve().parent),
        "tokenizer": str(tokenizer.resolve()),
        "model_name": "q36-divergence-trace",
        "log": str(log_path.resolve()),
        "env": env,
    }


def read_new(path: Path, offset: int) -> tuple[bytes, int]:
    if not path.exists():
        return b"", offset
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read()
    return data, offset + len(data)


def run_baseline(exe: Path, model: Path, tokenizer: Path, prompt: str, max_tokens: int,
                 max_context: int, chunk: int, extra_args: list[str], floats: bool,
                 timeout: float, out_dir: Path, port: int | None = None) -> dict:
    side_dir = out_dir / "baseline"
    side_dir.mkdir(parents=True, exist_ok=True)
    log_path = side_dir / "engine.log"
    server_log_path = side_dir / "server.log"
    config_path = side_dir / "config.json"
    config = make_config(exe, model, tokenizer, log_path, "default", max_context, chunk, extra_args, floats, cli_flag=False)
    write_json(config_path, config)
    port = port or free_port()
    payload = {"model": "q36-divergence-trace", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "stream": False}
    result = {"side": "baseline", "port": port, "config": str(config_path), "engine_log": str(log_path),
              "server_log": str(server_log_path), "request": payload}
    with server_log_path.open("w", encoding="utf-8", errors="replace") as server_log:
        process = start_server(config_path, port, server_log.fileno())
        try:
            wait_health(port, process, timeout)
            result["response"] = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=timeout)
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["orphans"] = stop_process_tree(process)
    data = log_path.read_bytes() if log_path.exists() else b""
    records, tail, errors = decode_records(data)
    result["records"] = records
    result["partial_tail"] = tail.decode("utf-8", "replace")
    result["parse_errors"] = errors
    result["canonical_errors"] = validate_canonical(records)
    if not records:
        result["canonical_errors"].append({"kind": "empty_sequence"})
    (side_dir / "records.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in records), encoding="utf-8")
    (side_dir / "partial-tail.txt").write_text(result["partial_tail"], encoding="utf-8")
    return result


def run_candidate(exe: Path, model: Path, tokenizer: Path, prompt: str, max_tokens: int,
                  max_context: int, chunk: int, extra_args: list[str], floats: bool,
                  timeout: float, out_dir: Path, baseline_records: list[dict], port: int | None = None) -> dict:
    side_dir = out_dir / "candidate"
    side_dir.mkdir(parents=True, exist_ok=True)
    log_path = side_dir / "engine.log"
    server_log_path = side_dir / "server.log"
    config_path = side_dir / "config.json"
    config = make_config(exe, model, tokenizer, log_path, "fused", max_context, chunk, extra_args, floats)
    write_json(config_path, config)
    port = port or free_port()
    payload = {"model": "q36-divergence-trace", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "stream": False}
    comparator = StreamComparator(baseline_records)
    request_result = {}
    request_done = threading.Event()

    def request() -> None:
        try:
            request_result["response"] = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=timeout)
        except Exception as exc:
            request_result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            request_done.set()

    result = {"side": "candidate", "port": port, "config": str(config_path), "engine_log": str(log_path),
              "server_log": str(server_log_path), "request": payload}
    with server_log_path.open("w", encoding="utf-8", errors="replace") as server_log:
        process = start_server(config_path, port, server_log.fileno())
        thread = None
        offset = 0
        pending = b""
        parse_errors = []
        try:
            wait_health(port, process, timeout)
            thread = threading.Thread(target=request, name="q36-divergence-request", daemon=True)
            thread.start()
            deadline = time.monotonic() + timeout
            while True:
                data, offset = read_new(log_path, offset)
                if data:
                    pending += data
                    lines, pending = split_complete_lines(pending)
                    for raw in lines:
                        text = raw.decode("utf-8", "replace")
                        if not text.startswith(JSON_PREFIX):
                            continue
                        records, _, errors = decode_records(raw + b"\n")
                        parse_errors.extend(errors)
                        for record in records:
                            comparator.push(record)
                        if errors and comparator.fatal is None:
                            comparator.fatal = {"kind": "schema_order_mismatch", "reason": "invalid_json", "errors": errors}
                if comparator.fatal is not None:
                    result["early_stop"] = True
                    break
                if request_done.is_set():
                    break
                if time.monotonic() >= deadline:
                    result["timeout"] = True
                    break
                if process.poll() is not None:
                    result["unexpected_exit"] = process.returncode
                    break
                time.sleep(0.05)
            if thread is not None and not request_done.is_set():
                thread.join(timeout=max(0.1, deadline - time.monotonic()))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["orphans"] = stop_process_tree(process)
            data, offset = read_new(log_path, offset if 'offset' in locals() else 0)
            pending += data
            lines, pending = split_complete_lines(pending)
            for raw in lines:
                text = raw.decode("utf-8", "replace")
                if not text.startswith(JSON_PREFIX):
                    continue
                records, _, errors = decode_records(raw + b"\n")
                parse_errors.extend(errors)
                for record in records:
                    comparator.push(record)
                if errors and comparator.fatal is None:
                    comparator.fatal = {"kind": "schema_order_mismatch", "reason": "invalid_json", "errors": errors}
    result["request_result"] = request_result
    result["parse_errors"] = parse_errors
    result["partial_tail"] = pending.decode("utf-8", "replace")
    result["compare"] = comparator.finish()
    if result.get("timeout"):
        result["compare"] = {"verdict": "incomplete", "reason": "timeout", "events": comparator.events}
    elif result.get("unexpected_exit") is not None and comparator.fatal is None:
        result["compare"] = {"verdict": "incomplete", "reason": "unexpected_exit", "events": comparator.events}
    elif result.get("error") and comparator.fatal is None:
        result["compare"] = {"verdict": "error", "reason": result["error"], "events": comparator.events}
    elif result["orphans"]:
        result["compare"] = {"verdict": "error", "reason": "orphan_processes", "orphans": result["orphans"], "events": comparator.events}
    result["compare"] = apply_partial_tail(result["compare"], result["partial_tail"])
    (side_dir / "records.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in comparator.candidate), encoding="utf-8")
    (side_dir / "partial-tail.txt").write_text(result["partial_tail"], encoding="utf-8")
    if result["compare"].get("mismatch"):
        write_json(side_dir / "mismatch.json", result["compare"]["mismatch"])
    return result


def self_test() -> int:
    base = {"schema": 1, "sequence": 0, "layer": 0, "stage": "input", "status": "ok", "reason": "",
            "p0": 0, "T": 8, "route": 2, "hash": "0000000000000001", "row": 7, "sample_scope": "last64"}
    candidate = dict(base, route=0)
    if compare_record(base, candidate) is not None:
        return 1
    if compare_record(base, dict(base, hash="0000000000000002"))["kind"] != "numerical_mismatch":
        return 1
    if compare_record(base, dict(base, floats=[1.0]))["kind"] != "numerical_mismatch":
        return 1
    unavailable = dict(base, status="unavailable", reason="route_not_fused_or_i8", hash=None)
    unavailable.pop("row", None)
    unavailable.pop("sample_scope", None)
    if compare_record(unavailable, dict(unavailable)) is not None:
        return 1
    if compare_record(unavailable, base)["kind"] != "availability_difference":
        return 1
    sequence = [dict(base, sequence=index, stage=stage) for index, stage in enumerate(CANONICAL_STAGES)]
    if compare_records(sequence, [])["verdict"] != "incomplete":
        return 1
    if compare_records(sequence, sequence + [sequence[-1]])["verdict"] != "schema_order_mismatch":
        return 1
    if compare_records(sequence, [sequence[0], sequence[2], sequence[1], *sequence[3:]])["verdict"] != "schema_order_mismatch":
        return 1
    data, tail = split_complete_lines(b'{"ok":1}\n{"partial":')
    if len(data) != 1 or tail != b'{"partial":':
        return 1
    sabotaged_candidate = [dict(item, route=0) for item in sequence]
    sabotaged_candidate[2]["hash"] = "0000000000000002"
    normal = compare_records(sequence, sabotaged_candidate)
    sabotaged = compare_records(sequence, sabotaged_candidate, ignore_hash=True)
    if normal["verdict"] == sabotaged["verdict"]:
        return 1
    child_file = Path(__file__).resolve().parent / ".q36-divergence-child-pid"
    child_file.unlink(missing_ok=True)
    code = ("import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            "open(sys.argv[1],'w').write(str(p.pid)); time.sleep(60)")
    process = subprocess.Popen([sys.executable, "-c", code, str(child_file)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               **dummy_process_kwargs())
    try:
        deadline = time.monotonic() + 5
        child_pid = 0
        while time.monotonic() < deadline:
            if child_file.exists():
                child_pid = int(child_file.read_text(encoding="ascii").strip() or "0")
                break
            time.sleep(0.05)
        if not child_pid:
            return 1
        if stop_process_tree(process):
            return 1
        if pid_alive(child_pid):
            return 1
    finally:
        try:
            if process.poll() is None:
                stop_process_tree(process)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            child_file.unlink(missing_ok=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run one default/fused divergence trace AB pair through serve.server")
    parser.add_argument("--baseline-exe", type=Path)
    parser.add_argument("--candidate-exe", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--floats", action="store_true")
    parser.add_argument("--engine-arg", action="append", default=[])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    required = [args.baseline_exe, args.candidate_exe, args.model, args.tokenizer, args.prompt, args.out]
    if any(item is None for item in required):
        parser.error("--baseline-exe, --candidate-exe, --model, --tokenizer, --prompt and --out are required")
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_sha = hashlib.sha256(args.prompt.encode("utf-8")).hexdigest()
    summary = {
        "prompt_sha256": prompt_sha,
        "prompt": args.prompt,
        "model": {"path": str(args.model.resolve()), "sha256": sha256_file(args.model)},
        "tokenizer": str(args.tokenizer.resolve()),
        "baseline_exe": {"path": str(args.baseline_exe.resolve()), "sha256": sha256_file(args.baseline_exe)},
        "candidate_exe": {"path": str(args.candidate_exe.resolve()), "sha256": sha256_file(args.candidate_exe)},
        "max_tokens": args.max_tokens,
        "max_context": args.max_context,
        "chunk": args.chunk,
        "extra_args": args.engine_arg,
    }
    try:
        baseline = run_baseline(args.baseline_exe, args.model, args.tokenizer, args.prompt, args.max_tokens,
                                args.max_context, args.chunk, args.engine_arg, args.floats, args.timeout, out_dir)
        summary["baseline"] = {key: value for key, value in baseline.items() if key != "records"}
        if baseline_incomplete(baseline):
            summary["verdict"] = "error"
            summary["reason"] = "baseline_incomplete"
            write_json(out_dir / "summary.json", summary)
            return 2
        candidate = run_candidate(args.candidate_exe, args.model, args.tokenizer, args.prompt, args.max_tokens,
                                  args.max_context, args.chunk, args.engine_arg, args.floats, args.timeout, out_dir,
                                  baseline["records"])
        summary["candidate"] = {key: value for key, value in candidate.items() if key != "request_result"}
        summary["verdict"] = candidate["compare"]["verdict"]
        summary["compare"] = candidate["compare"]
        if summary["verdict"] != "pass":
            summary["reason"] = candidate["compare"].get("reason") or candidate["compare"].get("mismatch", {}).get("kind")
    except Exception as exc:
        summary["verdict"] = "error"
        summary["reason"] = f"{type(exc).__name__}: {exc}"
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({"verdict": summary["verdict"], "reason": summary.get("reason"), "out": str(out_dir)}, ensure_ascii=False))
    return 0 if summary["verdict"] == "pass" else 2


if __name__ == "__main__":
    sys.exit(main())
