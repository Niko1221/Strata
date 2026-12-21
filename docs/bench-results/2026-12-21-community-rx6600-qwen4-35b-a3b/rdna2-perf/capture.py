#!/usr/bin/env python3
"""Capture two ABBA blocks for the Strata RDNA2 preset A/B campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

CAMPAIGN_DIR = Path(__file__).resolve().parent
PROMPT = Path(r"<models>\Qwen4-35B-A3B-GSQ-RCO-GGUF\docs\prompt-long.txt")
STRATA = Path(r"<user-profile>\AppData\Local\Strata\terminal\current\bin\strata.cmd")
ENGINE_LOG = Path(r"<user-profile>\AppData\Local\Strata\launch\gsq-rco-iq3_xxs-32k.engine.log")
POLL = Path(r"<models>\Qwen4-35B-A3B-GSQ-RCO-GGUF\docs\runs-strata\outils\poll.py")
EXTRACT = Path(r"<models>\Qwen4-35B-A3B-GSQ-RCO-GGUF\docs\runs-strata\outils\extract-run-log.py")
MODEL_PATH = r"<models>\Qwen4-35B-A3B-GSQ-RCO-GGUF"
SEQUENCE = [
    ("block1-control-1", 1, "control"),
    ("block1-test-1", 1, "test"),
    ("block1-test-2", 1, "test"),
    ("block1-control-2", 1, "control"),
    ("block2-control-1", 2, "control"),
    ("block2-test-1", 2, "test"),
    ("block2-test-2", 2, "test"),
    ("block2-control-2", 2, "control"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        return sha256_bytes(path.read_bytes())
    except FileNotFoundError:
        return None


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def command_text(args: list[str]) -> str:
    return subprocess.list2cmdline([str(STRATA), *args])


def run_strata(args: list[str], env: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        command_text(args), shell=True, env=env, capture_output=True,
        text=True, errors="replace", timeout=timeout,
    )


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, wanted: bool, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_open(port) == wanted:
            return True
        time.sleep(1)
    return False


def wait_ready(port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
                if response.status == 200:
                    return
                last_error = f"HTTP {response.status}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"server not ready on port {port}: {last_error}")


def stop_server(env: dict[str, str], port: int, timeout: int) -> subprocess.CompletedProcess | None:
    if not port_open(port):
        return None
    try:
        result = run_strata(["launch", "--stop"], env, timeout)
    except subprocess.TimeoutExpired:
        result = None
    if not wait_port(port, False, 90):
        raise RuntimeError(f"port {port} is still open after strata launch --stop")
    return result


def start_poller(run_dir: Path, interval: float) -> tuple[subprocess.Popen, object, object]:
    trace = run_dir / "trace.csv"
    error = run_dir / "poll.err"
    trace_handle = trace.open("wb")
    error_handle = error.open("wb")
    proc = subprocess.Popen(
        [sys.executable, str(POLL), "3600", str(interval)],
        stdout=trace_handle, stderr=error_handle,
    )
    time.sleep(1.5)
    if proc.poll() is not None or not trace.exists() or trace.stat().st_size == 0:
        proc.terminate()
        trace_handle.close()
        error_handle.close()
        raise RuntimeError(f"HWiNFO poller failed; see {error}")
    return proc, trace_handle, error_handle


def stop_poller(proc: subprocess.Popen, trace_handle: object, error_handle: object) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    trace_handle.close()
    error_handle.close()


def count_engine_starts() -> int:
    try:
        return ENGINE_LOG.read_text(encoding="utf-8", errors="replace").count("engine started")
    except FileNotFoundError:
        return 0


def latest_engine_block() -> str:
    try:
        lines = ENGINE_LOG.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except FileNotFoundError:
        return ""
    starts = [i for i, line in enumerate(lines) if "engine started" in line]
    return "".join(lines[starts[-1]:]) if starts else ""


def preflight_engine(run_dir: Path, arm: str) -> dict:
    block = latest_engine_block()
    if "experts via mmap" in block or "not enough RAM for the expert arena" in block:
        mode = "mmap"
    elif "pin by need:" in block and " GiB pinned" in block:
        mode = "pin-by-need"
    else:
        mode = "unknown"
    preset_on = "RDNA2 perf preset ON" in block
    expected_on = arm == "control"
    result = {
        "engine_mode": mode,
        "preset_on": preset_on,
        "expected_preset_on": expected_on,
        "block_sha256": sha256_bytes(block.encode("utf-8")),
    }
    write_json(run_dir / "preflight.json", result)
    if mode != "pin-by-need":
        raise RuntimeError(f"invalid engine memory mode: {mode}")
    if preset_on != expected_on:
        raise RuntimeError(f"preset mismatch for {arm}: preset_on={preset_on}")
    return result


def extract_engine_log(run_dir: Path, before: int) -> tuple[int, str | None]:
    after = count_engine_starts()
    if after <= before:
        return after, "no new engine-started block"
    result = subprocess.run(
        [sys.executable, str(EXTRACT), str(ENGINE_LOG), str(run_dir / "engine.log")],
        capture_output=True, text=True, errors="replace", timeout=60,
    )
    if result.returncode != 0:
        return after, (result.stderr or result.stdout)[-500:]
    return after, None


def get_metrics(port: int, run_dir: Path) -> tuple[dict | None, str | None]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=15) as response:
            raw = response.read()
        (run_dir / "metrics.json").write_bytes(raw)
        return json.loads(raw), None
    except Exception as exc:
        (run_dir / "metrics-error.txt").write_text(str(exc), encoding="utf-8")
        return None, str(exc)


def select_request(metrics: dict | None, prompt_tokens: int | None) -> dict:
    if not metrics:
        return {}
    requests = metrics.get("requests") or []
    if not requests:
        return {}
    matching = [r for r in requests if prompt_tokens is None or r.get("prompt_tokens") == prompt_tokens]
    candidates = matching or requests
    return max(candidates, key=lambda r: (r.get("prompt_tokens") or 0, r.get("time") or 0))


def measure(run_dir: Path, port: int, payload: dict, payload_raw: bytes, timeout: int) -> dict:
    (run_dir / "payload.json").write_bytes(payload_raw)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload_raw,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token_s = None
    first_token_kind = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    finish_reason = None
    response_id = None
    error = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            (run_dir / "headers.txt").write_text(str(response.headers), encoding="utf-8")
            with (run_dir / "response.sse").open("wb") as sse:
                for raw_line in response:
                    sse.write(raw_line)
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    response_id = chunk.get("id") or response_id
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        tool_calls = delta.get("tool_calls") or []
                        content_parts.append(content)
                        reasoning_parts.append(reasoning)
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                        if first_token_s is None and (content or reasoning or tool_calls):
                            first_token_s = time.perf_counter() - started
                            first_token_kind = "reasoning" if reasoning else ("tool_call" if tool_calls else "answer")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall_s = time.perf_counter() - started
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    output = {
        "id": response_id,
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "usage": usage,
        "first_token_kind": first_token_kind,
        "first_token_s": first_token_s,
        "wall_s": wall_s,
        "error": error,
        "content_sha256": sha256_bytes(content.encode("utf-8")),
        "reasoning_sha256": sha256_bytes(reasoning.encode("utf-8")),
    }
    write_json(run_dir / "output.json", output)
    metrics, metrics_error = get_metrics(port, run_dir)
    prompt_tokens = (usage or {}).get("prompt_tokens")
    engine = select_request(metrics, prompt_tokens)
    result = {
        "status": "complete" if (
            error is None and usage and engine.get("prompt_tokens") == prompt_tokens
            and engine.get("reused") == 0 and engine.get("prompt_ms") and engine.get("decode_ms")
        ) else "failed",
        "error": error,
        "metrics_error": metrics_error,
        "usage": usage,
        "client": {
            "ttft_s": first_token_s,
            "wall_s": wall_s,
            "first_token_kind": first_token_kind,
            "prefill_tok_s": (prompt_tokens / first_token_s) if prompt_tokens and first_token_s else None,
            "decode_tok_s": ((usage or {}).get("completion_tokens") / (wall_s - first_token_s))
            if usage and first_token_s and wall_s > first_token_s else None,
        },
        "engine": engine,
        "output_sha256": sha256_file(run_dir / "output.json"),
        "response_sha256": sha256_file(run_dir / "response.sse"),
        "metrics_sha256": sha256_file(run_dir / "metrics.json"),
    }
    if engine.get("prompt_ms") and engine.get("prompt_tokens"):
        result["engine_prefill_tok_s"] = engine["prompt_tokens"] / (engine["prompt_ms"] / 1000)
    if engine.get("decode_ms") and engine.get("output_tokens"):
        result["engine_decode_tok_s"] = engine["output_tokens"] / (engine["decode_ms"] / 1000)
    offered = engine.get("drafts_offered")
    accepted = engine.get("drafts_accepted")
    result["mtp_acceptance"] = (accepted / offered) if offered and accepted is not None else None
    return result


def summarize(out: Path) -> dict:
    rows = []
    for name, block, arm in SEQUENCE:
        path = out / name / "run.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    result = {"runs": len(rows), "arms": {}}
    for arm in ("control", "test"):
        selected = [r for r in rows if r.get("arm") == arm and r.get("status") == "complete"]
        values = {}
        for key in ("engine_prefill_tok_s", "engine_decode_tok_s"):
            numbers = [r["measurement"].get(key) for r in selected if r.get("measurement", {}).get(key) is not None]
            if numbers:
                values[key] = {
                    "n": len(numbers), "median": statistics.median(numbers),
                    "min": min(numbers), "max": max(numbers), "mean": statistics.mean(numbers),
                }
        result["arms"][arm] = values
    write_json(out / "campaign-summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=CAMPAIGN_DIR / "artifacts")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--only", help="comma-separated run names to resume")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    prompt_raw = PROMPT.read_bytes()
    prompt = prompt_raw.decode("utf-8")
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"preserve_thinking": True},
    }
    payload_raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    selected = set(args.only.split(",")) if args.only else None
    plan = [
        {"name": name, "block": block, "arm": arm,
         "STRATA_RDNA2_PERF": "0" if arm == "test" else None}
        for name, block, arm in SEQUENCE if selected is None or name in selected
    ]
    if args.dry_run:
        print(json.dumps({"plan": plan, "prompt_sha256": sha256_bytes(prompt_raw),
                          "payload_sha256": sha256_bytes(payload_raw), "payload": payload}, ensure_ascii=False, indent=2))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "prompt.txt").write_bytes(prompt_raw)
    (args.out / "payload-template.json").write_bytes(payload_raw)
    campaign = {
        "created_utc": utc_now(), "sequence": plan,
        "prompt": {"sha256": sha256_bytes(prompt_raw), "bytes": len(prompt_raw)},
        "payload": {"sha256": sha256_bytes(payload_raw), "temperature": args.temperature,
                    "max_tokens": args.max_tokens, "seed": args.seed},
        "strata_version": subprocess.run(command_text(["--version"]), shell=True, capture_output=True, text=True, errors="replace").stdout.strip(),
        "runs": [],
    }
    write_json(args.out / "campaign.json", campaign)
    clean_env = os.environ.copy()
    clean_env.pop("STRATA_RDNA2_PERF", None)

    for name, block, arm in SEQUENCE:
        if selected is not None and name not in selected:
            continue
        run_dir = args.out / name
        run_dir.mkdir(parents=True, exist_ok=True)
        env = clean_env.copy()
        if arm == "test":
            env["STRATA_RDNA2_PERF"] = "0"
        meta = {
            "name": name, "block": block, "arm": arm,
            "preset": "OFF (STRATA_RDNA2_PERF=0)" if arm == "test" else "ON (variable unset)",
            "env": {"STRATA_RDNA2_PERF": env.get("STRATA_RDNA2_PERF")},
            "started_utc": utc_now(), "status": "running",
            "prompt_sha256": sha256_bytes(prompt_raw), "payload_sha256": sha256_bytes(payload_raw),
            "launch_command": command_text([
                "launch", "--model-path", MODEL_PATH, "--family", "qwen4-35b-a3b",
                "--model", "GSQ-RCO-IQ3_XXS", "--gpu", "0", "--context", "32k",
                "--vision", "cpu", "--port", str(args.port), "--yes", "--no-tui",
            ]),
        }
        write_json(run_dir / "run.json", meta)
        print(f"RUN {name} {arm} starting", flush=True)
        poller = None
        starts_before = None
        try:
            stop_server(clean_env, args.port, 90)
            starts_before = count_engine_starts()
            poller = start_poller(run_dir, args.poll_interval)
            trace_stat = (run_dir / "trace.csv").stat()
            meta["trace_started_unix"] = getattr(trace_stat, "st_birthtime", trace_stat.st_ctime)
            launch_args = [
                "launch", "--model-path", MODEL_PATH, "--family", "qwen4-35b-a3b",
                "--model", "GSQ-RCO-IQ3_XXS", "--gpu", "0", "--context", "32k",
                "--vision", "cpu", "--port", str(args.port), "--yes", "--no-tui",
            ]
            try:
                launch = run_strata(launch_args, env, 240)
                (run_dir / "launch.out").write_text(launch.stdout, encoding="utf-8")
                (run_dir / "launch.err").write_text(launch.stderr, encoding="utf-8")
                meta["launch_returncode"] = launch.returncode
            except subprocess.TimeoutExpired as exc:
                (run_dir / "launch.out").write_text(exc.stdout or "", encoding="utf-8")
                (run_dir / "launch.err").write_text(exc.stderr or "", encoding="utf-8")
                meta["launch_returncode"] = "timeout"
            wait_ready(args.port, 180)
            meta["preflight"] = preflight_engine(run_dir, arm)
            measurement = measure(run_dir, args.port, payload, payload_raw, 3600)
            meta["measurement"] = measurement
            meta["status"] = measurement["status"]
        except Exception as exc:
            meta["status"] = "failed"
            meta["error"] = f"{type(exc).__name__}: {exc}"
            (run_dir / "error.txt").write_text(meta["error"], encoding="utf-8")
        finally:
            if poller is not None:
                stop_poller(*poller)
            try:
                stop_result = stop_server(clean_env, args.port, 90)
                if stop_result is not None:
                    meta["stop_returncode"] = stop_result.returncode
            except Exception as exc:
                meta["stop_error"] = str(exc)
            try:
                if starts_before is None:
                    starts_before = count_engine_starts()
                starts_after, log_error = extract_engine_log(run_dir, starts_before)
                meta["engine_starts_before"] = starts_before
                meta["engine_starts_after"] = starts_after
                if log_error:
                    meta["engine_log_error"] = log_error
            except Exception as exc:
                meta["engine_log_error"] = str(exc)
            meta["ended_utc"] = utc_now()
            for filename, key in (("trace.csv", "trace_sha256"), ("engine.log", "engine_log_sha256"),
                                  ("payload.json", "payload_file_sha256"), ("output.json", "output_file_sha256")):
                meta[key] = sha256_file(run_dir / filename)
            write_json(run_dir / "run.json", meta)
            campaign["runs"] = [json.loads((args.out / n / "run.json").read_text(encoding="utf-8"))
                                for n, _, _ in SEQUENCE if (args.out / n / "run.json").exists()]
            write_json(args.out / "campaign.json", campaign)
        measurement = meta.get("measurement", {})
        engine = measurement.get("engine", {})
        print(
            f"RUN {name} {arm} {meta['status']} "
            f"prefill={measurement.get('engine_prefill_tok_s')} "
            f"decode={measurement.get('engine_decode_tok_s')} "
            f"tokens={(measurement.get('usage') or {}).get('completion_tokens')} "
            f"reused={engine.get('reused')}", flush=True,
        )
        if meta["status"] != "complete":
            print(f"Campaign stopped on failure: {meta.get('error') or measurement.get('error')}", flush=True)
            return 1
    print(json.dumps(summarize(args.out), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
