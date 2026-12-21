"""Select the next Muse Q4_K experiment offline from complete run78 receipts."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re

import numpy as np

from muse_compare import BENCH, TARGET_TPS, parse, speeds


VOCAB = 202048
ENDPOINTS = (200000, 200023)
WIDTHS = (8, 16, 32, 64, 128)
KEYS = {
    "width": "STRATA_MUSE_PREFILL_ROWS",
    "tail": "STRATA_MUSE_PP_TAIL",
    "input": "STRATA_MUSE_GRAPH_INPUT",
    "graph": "STRATA_MUSE_GRAPH",
    "qk": "STRATA_MUSE_FUSED_QK",
}
INVALID = (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError, AttributeError)


class SafetyStop(RuntimeError):
    pass


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True, order=True)
class Settings:
    width: int = 8
    tail: int = 0
    input: int = 0
    graph: int = 1
    qk: int = 1

    def effective(self):
        return self.width in WIDTHS and (self.graph or not self.input)

    def env(self):
        # Remove all five keys from the parent environment first.
        return {KEYS[k]: str(v) for k, v in asdict(self).items() if k == "width" or v != getattr(DEFAULT, k)}


DEFAULT = Settings()
WIDE = Settings(64, 1, 1)
SEEDS = (DEFAULT, WIDE)


def settings(env):
    need(isinstance(env, dict) and env.keys() <= set(KEYS.values()), "unknown environment setting")
    fields = {}
    for field, key in KEYS.items():
        if key not in env:
            continue
        allowed = WIDTHS if field == "width" else (0, 1)
        need(env[key] in tuple(map(str, allowed)), "invalid " + key)
        fields[field] = int(env[key])
    result = Settings(**fields)
    need(result.effective(), "graph input requires CUDA graphs")
    return result


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        need(key not in obj, "duplicate JSON key " + key)
        obj[key] = value
    return obj


def text(path):
    # Only named receipt files are read. No path from a logged command is opened.
    with path.open("rb") as stream:
        data = stream.read((1 << 20) + 1)
    need(len(data) <= 1 << 20, "oversized text evidence: " + path.name)
    return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def read_json(path):
    return json.loads(text(path), object_pairs_hook=unique_object)


def ids_ok(values):
    return isinstance(values, list) and all(type(v) is int and 0 <= v < VOCAB for v in values)


def requests_from(raw):
    requests = []
    for line in raw.splitlines():
        op, limit, temperature, ids = line.split()
        values = list(map(int, ids.split(",")))
        need(op == "GEN" and temperature == "temperature=0" and ids_ok(values), "expected greedy input IDs")
        requests.append((tuple(values), int(limit)))
    need(len(requests) == 5 and requests[1:] == [(BENCH, 32)] * 4, "need four run78 BENCH requests")
    probe, n = requests[0]
    need(len(probe) == 159 and (probe[0], probe[-1]) == ENDPOINTS and n == 8, "wrong first request")
    return requests


def validate_progress(protocol, req, ctx, cfg):
    # Match prefill_chunk(). A requested width can be silently reduced for capacity.
    lines = protocol.splitlines()
    need(lines and lines[0].split() == ["READY", ctx, "stop"], "unexpected READY")
    progress, expected = [], []
    for ids, _ in req:
        end = len(ids)
        position = 0
        while position < end:
            left = end - position
            position += left if left == 1 or (cfg.tail and left <= cfg.width) else min(cfg.width, left - 1)
            expected.append((position, end))
        expected.append(None)
    for line in lines:
        if line.startswith("PP "):
            _, position, end, _, _ = line.split()
            progress.append((int(position), int(end)))
        elif line.startswith("DONE "):
            progress.append(None)
    need(progress == expected, "protocol prefill steps differ from the effective width or tail")


def validate_times(summary, rows, events, protocol):
    saved = summary["rows"]
    need(isinstance(saved, list) and len(saved) == 5, "summary needs five rows")
    done = [line.strip() for line in protocol.splitlines() if line.startswith("DONE ")]
    for i, (row, ref, event) in enumerate(zip(rows, saved, events[3:-1], strict=True)):
        need(ids_ok(ref["tokens"]) and ids_ok(event["ids"]) and ref["tokens"] == row["tokens"] == event["ids"],
             "tokens differ across summary, protocol or run.jsonl")
        need(type(event["index"]) is int and event["index"] == i and event["done"] == done[i], "different DONE")
        for key in ("pp_ms", "tg_ms"):
            need(type(ref[key]) in (int, float) and ref[key] == row[key] and ref[key] > 0, "invalid " + key)
    need(rows[0]["tokens"][0] == 30, "arithmetic first token differs")
    need(len(rows[1]["tokens"]) == 32 and all(r["tokens"] == rows[1]["tokens"] for r in rows[2:]),
         "incomplete or unstable benchmark output")
    rates = speeds(rows[1:], len(BENCH), 32)
    for phase, value in rates.items():
        claimed = summary["rates"][phase]
        need(type(claimed) in (int, float) and math.isfinite(value) and value > 0
             and math.isclose(claimed, value, rel_tol=1e-10), "median disagrees with summary: " + phase)
    return rates


def one(pattern, log):
    matches = re.findall(pattern, log, re.M)
    need(len(matches) == 1, "missing or ambiguous evidence: " + pattern[:45])
    return matches[0]


def device_settings(log, device, first):
    prefix = rf"^CUDA {device} Muse "
    width = int(one(prefix + r"prefill batch (\d+), causal KV$", log))
    fused = re.findall(prefix + r"fused QK width (\d+)$", log, re.M)
    need(fused in ([], ["128"]), "unexpected fused QK evidence")
    graphs = re.findall(prefix + r"graph recordings=(\d+) replays=(\d+)$", log, re.M)
    need(not graphs or (len(graphs) == 1 and min(map(int, graphs[0])) > 0), "CUDA graphs did not replay")
    flags = re.findall(prefix + r"prompt tail=([01]) graph input=([01]) packed IDs=([01])$", log, re.M)
    need(len(flags) <= 1, "ambiguous prompt flags")
    tail, graph_input, packed = map(int, flags[0]) if flags else (0, 0, 0)
    need(packed == int(first and graph_input), "packed input path did not activate as expected")
    cfg = Settings(width, tail, graph_input, int(bool(graphs)), int(bool(fused)))
    need(cfg.effective(), "ineffective runtime settings")
    return cfg


def identity(start, log, moe):
    cmd = start["cmd"]
    need(isinstance(cmd, list) and len(cmd) == 16 and all(isinstance(v, str) and v for v in cmd), "wrong launch")
    need(cmd[1] == "--model" and cmd[3:5] == ["--serve", "--ctx"] and cmd[6:11:2] ==
         ["--gpus", "--reserve-mib", "--ram-budget-mib"] and cmd[12:15] == ["--qsa-index", "off", "--dump-logits"]
         and PureWindowsPath(cmd[15]).name == "prompts.f32", "unexpected run78 flags")
    need(int(cmd[5]) >= 544 and int(cmd[9]) >= 1024 and int(cmd[11]) >= 0, "invalid context or reserve")
    pci_pattern = r"([a-fA-F0-9]{4}:[a-fA-F0-9]{2}:[a-fA-F0-9]{2}\.[0-7])"
    left, pci_a, right, pci_b = one(r"^CUDA (\d+) PCI " + pci_pattern + r", CUDA (\d+) PCI " + pci_pattern + "$", log)
    need(left != right and pci_a.lower() != pci_b.lower() and cmd[7].lower() == (pci_a + "," + pci_b).lower(),
         "requested and observed PCI devices differ")
    a, cut, b, other = one(rf"^CUDA {left} (.+?) layers \[0,(\d+)\), CUDA {right} (.+?) layers \[(\d+),52\)$", log)
    need(cut == other and 0 < int(cut) < 52, "inconsistent layer split")
    need(one(rf"^.*52 layers, hidden 6656, 32 Q / 2 KV heads x 128, FFN (\d+), .*vocab {VOCAB}$", log)
         == ("5120" if moe else "19968"), "unexpected Dense/MoE geometry")
    need("Muse direct GGUF load, 4 MiB unbuffered transfer window" in log
         and int(one(r"^Muse direct GGUF read: (\d+) bytes, 4 MiB staging$", log)) > 0, "missing direct transfer")
    if moe:
        for device, n in ((left, int(cut)), (right, 52 - int(cut))):
            need(f"CUDA {device} Muse paired gate/up for {n} layers" in log, "all-active MoE path missing")
    actual = device_settings(log, left, True)
    need(actual == device_settings(log, right, False), "different effective settings across GPUs")
    transfer = one(r"^Muse transfer: (.+)$", log)
    common = dict(pci=cmd[7].lower(), gpus=[a, b], split=[int(cut), 52 - int(cut)], transfer=transfer,
                  ctx=cmd[5], reserve_mib=cmd[9], ram_budget_mib=cmd[11])
    build = dict(engine=str(PureWindowsPath(cmd[0])), model=str(PureWindowsPath(cmd[2])))
    for key in ("engine_sha256", "model_sha256"):
        if key in start:
            need(re.fullmatch("[0-9a-f]{64}", start[key]), "invalid " + key)
            build[key] = start[key]
    return common, build, actual


def prompt_logits(path, tokens):
    size = 5 * VOCAB * 4
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    need(len(raw) == size, "need exactly five full-vocabulary float32 rows")
    values = np.frombuffer(raw, dtype="<f4").reshape(5, VOCAB)
    for v, ids in zip(values, tokens, strict=True):
        need(np.isfinite(v).all(), "non-finite prompt logits")
        need(int(v.argmax()) == ids[0], "greedy ID differs from the first prediction")
    need(all(np.array_equal(v.view("<u4"), values[1].view("<u4")) for v in values[2:]),
         "repeated prompt logits changed")
    return raw


def read_run(folder, moe):
    events = [json.loads(line, object_pairs_hook=unique_object) for line in text(folder / "run.jsonl").splitlines()]
    kinds = [e["event"] for e in events]
    if "reserve" in kinds:
        raise SafetyStop("system memory reserve triggered")
    log = text(folder / "stderr.log")
    if re.search(r"out of memory|illegal memory access|device-side assert|cudaErrorMemoryAllocation", log, re.I):
        raise SafetyStop("GPU memory or execution error")
    need(kinds == ["start", "spawn", "ready"] + ["result"] * 5 + ["closed"] and
         type(events[-1]["code"]) is int and events[-1]["code"] == 0, "incomplete or unsuccessful run")
    summary = read_json(folder / "summary.json")
    free = summary["free_min_mib"]
    need(type(free) is int, "invalid memory evidence")
    if free <= 3072:
        raise SafetyStop("system memory reserve was not maintained")
    common, build, cfg = identity(events[0], log, moe)
    raw = text(folder / "input")
    req = requests_from(raw)
    protocol = text(folder / "protocol")
    rows = parse(protocol, req, VOCAB)
    validate_progress(protocol, req, common["ctx"], cfg)
    rates = validate_times(summary, rows, events, protocol)
    tokens = [r["tokens"] for r in rows]
    common["input_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    logits = prompt_logits(folder / "prompts.f32", tokens)
    return dict(common=common, build=build, cfg=cfg, rates=rates, tokens=tokens, logits=logits, free_min_mib=free)


def matched(reference, actual):
    need(reference["common"] == actual["common"], "PCI, placement, command conditions or inputs differ")
    need(reference["tokens"] == actual["tokens"], "generated IDs differ")
    # Equal finite float32 bytes imply equal distributions and exactly zero KL.
    # Equality also distinguishes +0.0 and -0.0. Never relax it to a tolerance.
    need(reference["logits"] == actual["logits"], "prompt logits differ byte-for-byte")


def priority(row):
    # Maximise the slower phase's fraction of its own goal, then the other
    # phase. Comparing raw prefill and decode token rates would bias decoding.
    progress = {k: row["rates"][k] / target for k, target in TARGET_TPS.items()}
    slow = min(progress, key=progress.get)
    return slow, min(progress.values()), max(progress.values())


def child_id(cfg):
    if cfg in SEEDS:
        return "default8" if cfg == DEFAULT else "wide64"
    return f"w{cfg.width}-t{cfg.tail}-i{cfg.input}-g{cfg.graph}-q{cfg.qk}"


def mutations(parent, phase):
    at = WIDTHS.index(parent.width)
    directions = (1, -1) if phase == "prefill" else (-1, 1)
    fields = ("width", "tail", "input", "qk", "graph") if phase == "prefill" else (
        "input", "graph", "qk", "tail", "width")
    for field in fields:
        if field == "width":
            for d in directions:
                if 0 <= at + d < len(WIDTHS):
                    yield replace(parent, width=WIDTHS[at + d])
        elif field == "graph":
            yield replace(parent, graph=1 - parent.graph, input=0)
        else:
            yield replace(parent, **{field: 1 - getattr(parent, field)})


def proposals(population, seen, count, ceiling, phase):
    """Deterministic crossover of measured elites and one-step neighbourhood search."""
    result = []
    tried = set(seen)

    def offer(cfg, method, *parents):
        if cfg in tried or not cfg.effective() or cfg.width > ceiling or len(result) >= count:
            return False
        tried.add(cfg)
        result.append(dict(id=child_id(cfg), env={} if cfg == DEFAULT else cfg.env(), method=method,
                           parents=[population[p]["id"] for p in parents]))
        return True

    for seed in SEEDS:
        offer(seed, "seed")
    if result or not population:
        return result

    def rank(cfg):
        _, low, high = priority(population[cfg])
        return -low, -high, cfg

    elite = sorted(population, key=rank)
    # For a second parent favour strong observed performance in the bottleneck.
    first = elite[0]
    partners = sorted(elite[1:], key=lambda c: (-population[c]["rates"][phase], rank(c)))
    for mate in partners:
        fields = ("width", "tail", "input", "qk", "graph") if phase == "prefill" else (
            "input", "graph", "qk", "tail", "width")
        if any(offer(replace(first, **{k: getattr(mate, k)}), "crossover", first, mate) for k in fields):
            break
    for parent in elite:
        for child in mutations(parent, phase):
            offer(child, "mutation", parent)
        if len(result) >= count:
            break
    return result


def score(manifest, root=Path("."), count=3):
    need(isinstance(manifest, dict) and manifest.keys() <= {"dense", "arms"}, "expected dense and arms")
    arms = manifest["arms"]
    need(isinstance(arms, list) and type(count) is int and 1 <= count <= 8, "invalid arms or count")
    report = dict(status="seeding", targets=TARGET_TPS, selected=None, accepted=[], rejected=[], next=[],
                  quality_scope="All generated IDs and five prompt predictions only. No general task evaluation.")
    ids, configurations, paths = set(), set(), set()
    trials = []
    for arm in arms:
        need(isinstance(arm, dict) and arm.keys() <= {"id", "env", "path", "dense"}, "unknown arm key")
        label, cfg = arm["id"], settings(arm["env"])
        need(isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", label), "invalid arm ID")
        path = (root / arm["path"]).resolve()
        need(label not in ids and cfg not in configurations and path not in paths, "duplicate ID, configuration or run")
        ids.add(label)
        configurations.add(cfg)
        paths.add(path)
        trials.append((label, cfg, path, arm.get("dense", manifest.get("dense"))))
    reference = None
    if trials:
        ref_path = root / (manifest.get("dense") or trials[0][3])
        need(ref_path.resolve() not in paths, "Dense and MoE paths must differ")
        reference = read_run(ref_path, False)
        report["reference"] = dict(**reference["common"], **reference["build"], vocab=VOCAB,
                                   logits_sha256=hashlib.sha256(reference["logits"]).hexdigest())
    population = {}
    ceiling = WIDTHS[-1]
    baseline_build = None
    # Always anchor identity to the default-width arm before inspecting competitors.
    for label, cfg, path, dense_path in sorted(trials, key=lambda t: (t[1] != DEFAULT, t[1])):
        try:
            if dense_path is not None and (root / dense_path).resolve() != ref_path.resolve():
                dense = read_run(root / dense_path, False)
                need(dense["build"] == reference["build"], "different Dense reference")
                matched(reference, dense)
            run = read_run(path, True)
            if run["cfg"].width < cfg.width:
                ceiling = min(ceiling, run["cfg"].width)
            need(run["cfg"] == cfg, "effective settings disagree with manifest")
            matched(reference, run)
            need(run["build"]["model"] != reference["build"]["model"], "same model used for both roles")
            if cfg == DEFAULT:
                baseline_build = run["build"]
            if baseline_build is not None:
                need(run["build"] == baseline_build, "different MoE model or engine")
            row = dict(id=label, env=cfg.env(), rates=run["rates"], repeats=3, warmups=1,
                       free_min_mib=run["free_min_mib"], **run["build"], same_ids=True, finite=True,
                       exact_prompt_rows=5, max_kl=0.0, mean_kl=0.0,
                       dense_engine_same_path=reference["build"]["engine"] == run["build"]["engine"])
            population[cfg] = row
            report["accepted"].append(row)
        except SafetyStop as exc:
            report["rejected"].append(dict(id=label, reason=str(exc)))
            report["status"] = "safety_stop"
            return report
        except INVALID as exc:
            report["rejected"].append(dict(id=label, reason=str(exc)))
    if DEFAULT in configurations and DEFAULT not in population:
        report["status"] = "blocked"
        return report
    phase = "prefill"
    if DEFAULT in population:
        baseline = population[DEFAULT]["rates"]
        # Retain the default until a measured arm improves without a regression.
        eligible = [c for c in population if all(population[c]["rates"][k] >= v for k, v in baseline.items())]
        best = min(eligible, key=lambda c: (*(-x for x in priority(population[c])[1:]), c != DEFAULT, c))
        choice = population[best]
        phase = priority(choice)[0]
        report["selected"] = dict(id=choice["id"], env=choice["env"], rates=choice["rates"],
                                  relative_to_default={k: choice["rates"][k] / v for k, v in baseline.items()},
                                  absolute={k: choice["rates"][k] >= v for k, v in TARGET_TPS.items()})
        report["bottleneck"] = phase
        report["phase_priority"] = "smaller fraction of the per-phase target"
    report["width_ceiling"] = ceiling
    report["next"] = proposals(population, configurations, count, ceiling, phase)
    if not report["next"]:
        report["status"] = "exhausted"
    elif report["next"][0]["method"] != "seed":
        report["status"] = "exploring"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="omit to list the two seed configurations")
    parser.add_argument("--count", type=int, default=3, help="maximum proposed trials, 1 through 8")
    args = parser.parse_args()
    try:
        result = score(read_json(args.manifest), args.manifest.parent, args.count) if args.manifest else score(
            {"arms": []}, count=args.count)
    except SafetyStop as exc:
        result = dict(status="safety_stop", reason=str(exc), selected=None, next=[])
    except INVALID as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))
    return int(result["status"] in ("safety_stop", "blocked") or bool(result.get("rejected")))


if __name__ == "__main__":
    raise SystemExit(main())
