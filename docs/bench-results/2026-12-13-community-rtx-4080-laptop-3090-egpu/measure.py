"""Check recorded results offline, or replay the requests on a local Strata server."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

model = "qwen4-35b-a3b-compact"
question = (
    "List every integer from 1 to 20 inclusive, in ascending order. Use one line, with a comma "
    "and one space between numbers. Return only the list."
)
ledger = "".join(f"Row {i:03d}: sample from bin {i % 7}, batch {i + 200}, status clear.\n" for i in range(1, 57))
prompts = {
    "warmup": "Return only the word OK.",
    "short": question,
    "long": "The following inventory is background only.\n" + ledger + "\nIgnore the inventory. " + question,
}
sequence = ["warmup", "short", "long", "short", "long", "short", "long"]


def request_body(size):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompts[size]}],
        "temperature": 0,
        "reasoning_effort": "off",
        "stream": True,
        "max_tokens": 8 if size == "warmup" else 80,
    }


def fetch(url, body=None):
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1200)


def metrics(url):
    with fetch(url + "/metrics") as reply:
        report = json.load(reply)
    return {key: report[key] for key in ("engine", "requests", "totals")}


def measure(port, folder, i, size):
    path = Path(folder) / f"{i}-{size}"
    path.mkdir()
    url = f"http://127.0.0.1:{port}"
    before = metrics(url)
    old_ids = {r["id"] for r in before["requests"]}
    body = json.dumps(request_body(size)).encode()
    (path / "request.json").write_bytes(body)
    start = time.perf_counter()
    first = finish = elapsed = None
    parts = []
    with fetch(url + "/v1/chat/completions", body) as resp, (path / "stream.txt").open("xb") as capture:
        for line in resp:
            now = time.perf_counter() - start
            capture.write(line)
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                elapsed = now
                break
            message = json.loads(data)
            if "error" in message:
                raise RuntimeError(message["error"])
            if not message.get("choices"):
                continue
            choice = message["choices"][0]
            delta = choice.get("delta", {})
            if delta.get("reasoning_content") or delta.get("reasoning"):
                raise RuntimeError("Unexpected reasoning tokens")
            text = delta.get("content") or ""
            if text:
                if first is None:
                    first = now
                parts.append(text)
            finish = choice.get("finish_reason") or finish
    if elapsed is None or first is None or not finish:
        raise RuntimeError("Incomplete stream")

    deadline = time.monotonic() + 10
    while True:
        after = metrics(url)
        if after["engine"].get("commit_warning") or after["engine"]["gen"] != before["engine"]["gen"]:
            raise RuntimeError("Commit warning or engine restart")
        fresh = [r for r in after["requests"] if r["id"] not in old_ids]
        if fresh or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    (path / "metrics.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
    if len(fresh) != 1:
        raise RuntimeError("Expected one new request. Use an isolated server.")
    timing = fresh[0]
    text = "".join(parts)
    exact = text.strip() == ("OK" if size == "warmup" else ", ".join(map(str, range(1, 21))))
    result = dict(
        size=size, index=i, input_sha256=hashlib.sha256(body).hexdigest(), output=text, exact=exact,
        finish=finish, ttft_s=round(first, 5), end_s=round(elapsed, 5), timing=timing,
    )
    (path / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not exact or timing["reused"] or timing["finish"] != "stop" or finish != "stop":
        raise RuntimeError("Check the saved answer, finish reason and prefix cache before comparing.")
    return result


def verify(path):
    """Validate the recorded evidence locally and compute the table directly from the requests."""
    from statistics import median

    data = json.loads(path.read_bytes())
    runs = data["orders"]
    fields = ("prompt_tps", "decode_tps", "ttft_s", "end_s")
    for name in ("A1", "B1", "B2", "A2", "A6", "B6"):
        run = runs[name]
        order = [0, 1] if name.startswith("A") else [1, 0]
        layers = run["layers"]
        args = run["engine_args"]
        reserve = {0: "6144" if name.endswith("6") else "4096", 1: "16384"}
        expected = {
            "--layer-split": "auto",
            "--vram-reserve-mib": reserve[order[0]],
            "--vram-reserve-later-mib": reserve[order[1]],
        }
        if any(args[args.index(key) + 1] != value for key, value in expected.items()):
            raise ValueError(f"{name}: unexpected split or reserve")
        if run["cuda_visible_devices"] != ",".join(map(str, order)) or [r["physical"] for r in layers] != order:
            raise ValueError(f"{name}: GPU order mismatch")
        if [i for r in layers for i in range(r["first"], r["last"] + 1)] != list(range(40)):
            raise ValueError(f"{name}: missing or duplicate layer")
        for index, layer in enumerate(layers):
            line = f'CUDA{index} runs layers {layer["first"]}-{layer["last"]}'
            if layer["first"] > layer["last"] or not any(line in s for s in run["log"]):
                raise ValueError(f"{name}: invalid range or missing layer log")
        rows = run["timings"]
        if [r["size"] for r in rows] != sequence:
            raise ValueError(f"{name}: missing request or incorrect order")
        for i, row in enumerate(rows):
            size = row["size"]
            payload = json.dumps(request_body(size)).encode()
            answer = "OK" if i == 0 else ", ".join(map(str, range(1, 21)))
            tokens = {"warmup": 29, "short": 57, "long": 1301}[size]
            if row["input_sha256"] != hashlib.sha256(payload).hexdigest():
                raise ValueError(f"{name}/{i}: request hash mismatch")
            if row["finish"] != "stop" or row["output"].strip() != answer or not row["exact"]:
                raise ValueError(f"{name}/{i}: answer mismatch")
            if row["reused"] or row["prompt_tokens"] != tokens or row["prompt_read"] != tokens:
                raise ValueError(f"{name}/{i}: input length or prefix reuse mismatch")
            if row["output_tokens"] != (2 if i == 0 else 70) or not 0 < row["ttft_s"] < row["end_s"]:
                raise ValueError(f"{name}/{i}: unexpected output length or timing")
            # Use fractional milliseconds from /metrics. The text log rounds durations.
            for count, ms, tps in (("prompt_read", "prompt_ms", "prompt_tps"), ("output_tokens", "decode_ms", "decode_tps")):
                if abs(1000 * row[count] / row[ms] - row[tps]) > 0.11:
                    raise ValueError(f"{name}/{i}: engine rate mismatch")
        for size in ("short", "long"):
            for field in fields:
                values = [r[field] for r in rows if r["size"] == size]
                if run["summary"][size][field] != [median(values), min(values), max(values)]:
                    raise ValueError(f"{name}: summary mismatch for {size} {field}")
        minimum = run["memory_and_link"]["min_free_mib"][0]
        print(f'{name}  cut={layers[1]["first"]}  min display free={minimum} MiB  7/7 exact')

    print("Group  size   n  prompt tok/s  decode tok/s  first text (s)  total (s)")
    for label, names in (("A", ("A1", "A2")), ("B", ("B1", "B2")), ("A6", ("A6",)), ("B6", ("B6",))):
        for size in ("short", "long"):
            group = [r for n in names for r in runs[n]["timings"] if r["size"] == size]
            medians = [median(r[f] for r in group) for f in fields]
            print(f"{label:5}  {size:5}  {len(group)}", *(f"{v:12.4f}" for v in medians))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="JSON", help="Check benchmark-results.json without the server")
    parser.add_argument("port", type=int, nargs="?")
    parser.add_argument("output", type=Path, nargs="?", help="New directory for local responses and metrics")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        if not args.port or not args.output:
            parser.error("Specify a local server port and a new output directory, or use --verify JSON.")
        info = metrics(f"http://127.0.0.1:{args.port}")["engine"]
        if info.get("model") != model or info.get("commit_warning") or info.get("images"):
            raise SystemExit("Check Compact, Windows commit headroom and vision settings first.")
        args.output.mkdir()
        for i, size in enumerate(sequence):
            row = measure(args.port, args.output, i, size)
            print(size, row["ttft_s"], row["end_s"], row["exact"], flush=True)
