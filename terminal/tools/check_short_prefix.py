"""Check repeated lookups and stale answers on a running OpenAI-compatible Strata server.

Run this on an idle test instance, first without STRATA_CACHE_SHORT_PREFIX, then with
STRATA_CACHE_SHORT_PREFIX=1 after a restart. No real tool is called.
"""
import argparse
import json
import statistics
import time
import urllib.request


def queries():
    # Keep module positions fixed. Change the mapping both early and late in the prefix.
    for version in range(3):
        names = [f"src/group_{i % 13}/task_{i}.py" for i in range(112)]
        if version:
            names[93] = "src/revised.py"
        if version == 2:
            names[8] = "src/moved.py"
        registry = "".join(f"Module {i} -> {path}\n" for i, path in enumerate(names))
        for index in (8, 24, 93, 51, 60, 37):
            yield [
                {"role": "system", "content": "Call read once with the exact path of the requested module.\n" + registry},
                {"role": "user", "content": f"Inspect the source for module {index}."},
            ], names[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Local API base including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--expect-reuse", action="store_true", help="Require a cache hit on each repeated registry")
    args = parser.parse_args()
    tool = {"type": "function", "function": {
        "name": "read", "description": "Read a file relative to this project.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"], "additionalProperties": False}}}
    warm = []
    hits = errors = 0
    last = None
    for messages, path in queries():
        body = dict(model=args.model, messages=messages, tools=[tool], temperature=0,
                    seed=41, reasoning_effort="high", max_tokens=1024)
        req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
        elapsed = (time.perf_counter() - start) * 1000
        choice = result["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        fn = calls[0]["function"] if len(calls) == 1 else {}
        if (choice["finish_reason"] != "tool_calls" or fn.get("name") != "read" or
                json.loads(fn["arguments"]) != {"path": path}):
            print("Wrong call for", path, calls)
            errors += 1
        cached = result["timings"]["cache_n"]
        if messages[0] == last:
            warm.append(elapsed)
            hits += int(cached >= 1024)
        last = messages[0]
        print(f"{path}  {cached} cached  {elapsed:.0f} ms")
    print(f"{errors} wrong calls, {hits}/{len(warm)} follow-up hits, median {statistics.median(warm):.0f} ms")
    return int(errors > 0 or (args.expect_reuse and hits != len(warm)))


if __name__ == "__main__":
    raise SystemExit(main())
