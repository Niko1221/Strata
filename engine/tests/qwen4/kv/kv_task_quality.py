"""Score Qwen4 reasoning, tool arguments and image use on isolated local servers.

Start Strata with vision enabled, no control vectors and the same model,
placement and settings for each run. Disable suffix lookup and lookup chains
for MTP attribution.
Run one capture per format (the port may be reused after changing the engine).

  python kv_task_quality.py capture --port 11434 --kv int8 --run > control.json
  python kv_task_quality.py capture --port 11434 --kv kvarn4 --run > candidate.json
  python kv_task_quality.py compare control.json candidate.json

Each task has a fixed answer. Both sides must pass all six. Never execute a
returned tool or save a model's reasoning. An incorrect answer exits 1, invalid
evidence exits 2. This probes buffered Chat replies, not concurrency or speed.
Keep the native launch logs to verify the actual weights, split and drafter.
Metrics alone cannot identify the source of every draft or prove eviction.
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "terminal" / "tools"))
import kv_api_parity as api

# (task, instruction, expected answer). Put the evidence before the filler so
# it can enter sealed records instead of staying entirely in the precision tail.
TASKS = {
    "reason-stock": ("A warehouse had 16 boxes of 24 parts. It shipped 105 parts, then received "
                     "three boxes of 14. How many parts remain? Answer with the integer only.", "321"),
    "reason-order": ("Ari arrived after Ben. Dia arrived before Ben. Cleo arrived after Ari. "
                     "Who arrived second among the four? Answer with just the name.", "Ben"),
    "tool-sum": ("Call record_code once. The code is AX- followed by the sum of 37 and 45.", "AX-82"),
    "tool-sort": ("Call record_code once. The code is these digits in ascending order, "
                  "with no spaces: 7, 3, 8, 2.", "2378"),
    "vision-a": ("What color is the RIGHT half of this picture? Answer with one color word.", "blue"),
    "vision-b": ("What color is the RIGHT half of this picture? Answer with one color word.", "green"),
}
CONTROLS = ("int8", "fp8", "q4_0", "k8v4", "fp16")
SETTINGS = ("model", "engine", "context", "kv_resident", "prefill_stages", "prefill_cap",
            "drafting", "mtp_max", "lookup", "spec", "spec_min_p", "cvec",
            "prefill_pipe", "stream_all_min", "tail_role_token")
OPTIONAL = ("loop_passes", "loop_cd_omega", "loop_cd_thinking", "slot_read", "slot_cache")
VERSION = 3


def request(model, name):
    question, expected = TASKS[name]
    mode = name.split("-")[0]
    filler = "\n".join(f"Archive row {i} was checked and filed." for i in range(60))
    prompt = (question + "\nIgnore these unrelated archive entries.\n" + filler
              + "\nEnd of archive. Now complete the original request exactly.")
    body = api.request(api.CHAT, model, prompt, False, mode)
    if mode == "vision":
        url = "data:image/png;base64," + api.color_fixture(expected)
        body["messages"][0]["content"] = [
            dict(type="image_url", image_url=dict(url=url)), dict(type="text", text=prompt)]
    return body


def score(name, result):
    text, reasoning, calls, _ = result
    expected = TASKS[name][1]
    if name.startswith("tool-"):
        return calls == [("record_code", {"code": expected})] and not text.strip() and not reasoning.strip()
    return (not calls and bool(reasoning.strip()) == name.startswith("reason-")
            and text.strip().casefold() == expected.casefold())


def policy(fmt, context, tail, iterations):
    api.check(type(tail) is int and 0 <= tail <= context and tail % 128 == 0, "invalid precision tail")
    api.check(type(iterations) is int, "missing or invalid iteration count")
    if fmt in CONTROLS:
        api.check(tail == iterations == 0, "unexpected extended reference settings")
    else:
        api.check(re.fullmatch(r"kvarn[2-8](/kvarn[2-8])?", fmt) and iterations in (8, 16),
                  "invalid KVarN policy")
    return tail, iterations


def settings(metrics, fmt):
    engine, live = metrics["engine"], metrics["live"]
    api.check(api.idle(live) and engine.get("gen") is not None, "server busy or unavailable")
    # Engine._update_info converts the native cvec=0 marker to integer zero.
    api.check(type(engine.get("cvec")) is int and engine["cvec"] == 0, "disable control vectors")
    api.check(engine["images"] and engine["kv"] == fmt, "need vision and the requested KV format")
    standard = fmt in CONTROLS
    if standard:
        api.check(not engine.get("kv_extended"), "reference uses an extended cache")
    else:
        api.check(engine.get("kv_extended") == fmt, "unverified KVarN format")
    config = {key: engine[key] for key in SETTINGS}
    config.update({key: engine.get(key) for key in OPTIONAL})
    config.update(slots=live.get("parallel") or 1, groups=engine.get("batch_groups", 1))
    api.check(config["slots"] == (engine.get("batch_slots") or 1), "effective slot count changed")
    api.check(re.fullmatch(r"[A-Za-z0-9_.-]+", config["model"]), "use a public model alias")
    default = 0 if standard else None
    return config, policy(fmt, config["context"], engine.get("T", default), engine.get("I", default))


def capture(client, fmt):
    state = client.metrics()
    config, kv_policy = settings(state, fmt)
    generation = state["engine"]["gen"]
    rows = {}
    for name in TASKS:
        answer = api.complete(client, api.CHAT, request(config["model"], name))
        after = client.metrics()
        api.check(settings(after, fmt) == (config, kv_policy) and after["engine"]["gen"] == generation,
                  "engine changed during capture")
        api.check(after["totals"]["requests"] == state["totals"]["requests"] + 1,
                  "expected exactly one completed request")
        record = after["requests"][0]
        api.check("projection" in record and record["projection"] is None,
                  "missing or unexpected request projection")
        prompt, output = answer[3]
        api.check(record["gen"] == generation and record["finish"] == "stop"
                  and record["prompt_total"] == record["prompt_tokens"] == prompt,
                  "prompt or generation mismatch")
        rows[name] = dict(correct=score(name, answer), prompt=prompt, output=output, projection=record["projection"],
                          offered=record["drafts_offered"], accepted=record["drafts_accepted"])
        state = after
    return dict(version=VERSION, kv=fmt, tail=kv_policy[0], iterations=kv_policy[1], settings=config, tasks=rows)


def summarize(report):
    config, tasks = report["settings"], report["tasks"]
    api.check(report["version"] == VERSION and set(tasks) == set(TASKS), "incomplete task set")
    api.check(set(config) == {*SETTINGS, *OPTIONAL, "slots", "groups"}, "missing or unknown settings")
    api.check(type(config["cvec"]) is int and config["cvec"] == 0, "unexpected control vector")
    tail, iterations = policy(report["kv"], config["context"], report.get("tail"), report.get("iterations"))
    failures = []
    accepted = offered = 0
    for name, row in tasks.items():
        api.check("projection" in row and row["projection"] is None, "invalid projection evidence")
        api.check(type(row["correct"]) is bool and all(type(row[k]) is int for k in
                  ("accepted", "offered", "prompt", "output")), "missing task or drafting evidence")
        api.check(0 <= row["accepted"] <= row["offered"] and row["output"] > 0 and
                  row["prompt"] > report["tail"] + 128, "bad counts or prompt too short for sealed KV")
        if not row["correct"]:
            failures.append(name)
        accepted += row["accepted"]
        offered += row["offered"]
    # DONE combines proposal sources. Even lookup=0 cannot rule out --lookup-chain.
    return dict(kv=report["kv"], tail=tail, iterations=iterations, failures=failures, passed=len(tasks) - len(failures),
                drafts_accepted=accepted, drafts_offered=offered,
                draft_acceptance=accepted / offered if offered else None,
                drafting=config["drafting"], lookup=config["lookup"])


def compare(control, candidate):
    left, right = summarize(control), summarize(candidate)
    api.check(left["kv"] in CONTROLS and control["tail"] == 0 and
              re.fullmatch(r"kvarn[2-8](/kvarn[2-8])?", right["kv"]), "invalid control or candidate")
    api.check(control["settings"] == candidate["settings"], "unmatched model or engine settings")
    api.check(all(control["tasks"][k]["prompt"] == candidate["tasks"][k]["prompt"] for k in TASKS),
              "prompt lengths differ")
    regressions = [k for k in right["failures"] if k not in left["failures"]]
    return dict(control=left, candidate=right, regressions=regressions,
                passed=not left["failures"] and not right["failures"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(required=True, dest="action")
    live = actions.add_parser("capture")
    live.add_argument("--port", type=int, required=True)
    live.add_argument("--kv", required=True)
    live.add_argument("--run", action="store_true", required=True)
    pair = actions.add_parser("compare")
    pair.add_argument("control", type=Path)
    pair.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        api.check(0 < args.port < 65536, "invalid loopback port")
        report = capture(api.Client(args.port), args.kv)
        report["summary"] = summarize(report)
        passed = not report["summary"]["failures"]
    else:
        report = compare(*(json.loads(path.read_text(encoding="utf-8-sig"))
                           for path in (args.control, args.candidate)))
        passed = report["passed"]
    print(json.dumps(report, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        print(str(error) if isinstance(error, RuntimeError) else type(error).__name__, file=sys.stderr)
        sys.exit(2)
