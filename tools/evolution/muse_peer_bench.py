"""Score matched, resident Muse runs offline. See MUSE_PEER_BENCH.md."""
import argparse
from datetime import date
import json
import math
from pathlib import Path
import re
from statistics import median

PEERS = ("basalt", "maya", "yasakani", "leansonic")
FLOORS = {"prefill": 2000, "decode": 150}
RATIO = 2.2
VOCAB = 202048
MATCH = ("date", "system", "driver", "gpus", "model", "dense_sha256", "quant", "kv",
         "qsa", "draft", "context", "prompt_ids", "max_new")
INVALID = (KeyError, TypeError, ValueError, OSError, OverflowError, AttributeError)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_json(path):
    require(path.suffix.lower() == ".json", "expected a JSON evidence file")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def valid_ids(ids, vocab=VOCAB):
    return (type(vocab) is int and vocab > 0 and isinstance(ids, list)
            and all(type(i) is int and 0 <= i < vocab for i in ids))


def measurement(arm, rows, *, vocab=VOCAB):
    """The first row warms the resident engine. Never take the fastest subset."""
    for key in ("model", "system", "driver", "version", "quant", "kv", "qsa", "draft"):
        require(isinstance(arm[key], str) and arm[key].strip(), "missing " + key)
    date.fromisoformat(arm["date"])
    gpus = arm["gpus"]
    require(isinstance(gpus, list) and gpus, "missing GPUs")
    pci = set()
    for gpu in gpus:
        match = re.fullmatch(r".+\S@([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", gpu, re.I)
        require(match and match[1].lower() not in pci, "expected distinct named GPUs with PCI IDs")
        pci.add(match[1].lower())
    require(re.fullmatch("[0-9a-f]{64}", arm["dense_sha256"]), "missing Dense source SHA-256")
    require(arm["qsa"] == "off" or re.fullmatch("[0-9a-f]{64}", arm["qsa"]), "invalid QSA digest")
    require(arm["draft"] in ("off", "lookup") or re.fullmatch(r"julietta:[0-9a-f]{64}", arm["draft"]),
            "draft must be off, lookup or julietta:<SHA-256>")
    require(arm["timing"] == "resident" and arm["prefix_cache"] is False and
            type(arm["batch"]) is int and arm["batch"] == 1 and
            type(arm["temperature"]) in (int, float) and arm["temperature"] == 0,
            "expected resident greedy batch 1 with a fresh KV cache")
    ids, count = arm["prompt_ids"], arm["max_new"]
    require(valid_ids(ids, vocab) and len(ids) >= 512, "need at least 512 input IDs")
    require(type(count) is int and count >= 32, "need at least 32 outputs")
    require(type(arm["context"]) is int and arm["context"] >= len(ids) + count, "short context")
    require(isinstance(rows, list) and len(rows) >= 4, "need a warmup and at least three runs")
    for row in rows:
        tokens = row["tokens"]
        require(valid_ids(tokens, vocab) and len(tokens) == count, "invalid IDs or short generation")
        require(tokens == rows[0]["tokens"], "greedy output changed between runs")
        for key in ("pp_ms", "tg_ms"):
            ms = row[key]
            require(type(ms) in (int, float) and math.isfinite(ms) and ms > 0, "invalid " + key)
    rates = dict(prefill=median(1000 * len(ids) / r["pp_ms"] for r in rows[1:]),
                 decode=median(1000 * (count - 1) / r["tg_ms"] for r in rows[1:]))
    require(all(0 < v < math.inf for v in rates.values()), "invalid throughput")
    return dict(status="measured", version=arm["version"], rates=rates, input_count=len(ids),
                gpus=gpus, quant=arm["quant"], context=arm["context"],
                output_count=count, repeats=len(rows) - 1, warmups=1)


def import_compare(arm, path):
    """Use recorded inputs and raw timings, never the precomputed speed flags."""
    data = read_json(path)
    runs = data["runs"]
    lines = (path.parent / "candidate.input").read_text(encoding="ascii").splitlines()
    require(len(lines) == len(runs["candidate"]) and len(lines) >= 11, "incomplete candidate input")
    require(lines == (path.parent / "dense.input").read_text(encoding="ascii").splitlines(),
            "Dense and candidate have different inputs")
    require(lines[:4] == [lines[0]] * 4, "not four identical benchmark requests")
    gen, count, temp, ids = lines[0].split()
    require(gen == "GEN" and temp == "temperature=0", "unexpected benchmark command")
    prompt = [int(i) for i in ids.split(",")]
    require(arm.get("prompt_ids", prompt) == prompt and arm.get("max_new", int(count)) == int(count),
            "manifest disagrees with recorded benchmark")
    require(arm["context"] == data.get("context", 4096), "manifest disagrees with comparison context")
    return dict(arm, prompt_ids=prompt, max_new=int(count), rows=runs["candidate"][:4]), data


def verification_counts(record):
    attempts, batches, tokens = (record[k] for k in ("attempts", "batches", "delivered"))
    extra = record.get("extra_tiles", 0)
    require(all(type(v) is int for v in (attempts, batches, tokens, extra))
            and 0 <= extra <= 3*batches and record.get("target_tiles", batches) == batches + extra
            and 0 < batches <= attempts and batches <= tokens <= 8*(batches+extra)
            and record["tokens_per_batch"] == tokens / batches,
            "invalid draft verification counts")
    # Reader-assisted results need separate artifact provenance. Do not
    # qualify them as measurements of the unmodified MGDRAFT1 checkpoint.
    require("engram_offers" not in record and "engram_verified" not in record, "unbound Engram artifact")
    if any(key in record for key in ("ngram_offers", "ngram_backend", "neural_offers")):
        neural, fallback = record.get("neural_offers"), record.get("ngram_offers")
        require(type(neural) is int and type(fallback) is int and min(neural, fallback) > 0
                and neural + fallback == batches and isinstance(record.get("ngram_backend"), str)
                and record["ngram_backend"].strip(), "invalid mixed proposal counts")


def quality(arm, comparison, root):
    # Check every teacher-forced row, including the last token of each short probe.
    result = dict(dense_ids=False, exact_logits=False, practical=False, visuals=False)
    try:
        runs = comparison["runs"]
        dense = [r["tokens"] for r in runs["dense"]]
        actual = [r["tokens"] for r in runs["candidate"]]
        result["dense_ids"] = (comparison["same_tokens"] is True and actual == dense
                               and len(dense) >= 11 and all(t and valid_ids(t) for t in dense + actual))
        kl = comparison["kl"]
        n = sum(map(len, dense[4:]))
        result["exact_logits"] = (comparison["exact"] is True and kl["passed"] is True
                                  and kl["vocab"] == VOCAB and n > 0
                                  and kl["rows"] == kl["exact_rows"] == kl["top1_equal"] == n
                                  and kl["max_abs"] == kl["max_kl"] == kl["mean_kl"] == 0)
        path = root / arm["practical"]
        hashes = read_json(path.parent / "sha256.json")
        router = comparison.get("julietta_sha256")
        proposal = comparison.get("draft_sha256")
        require(not (router and proposal), "both router and proposal set")
        mode = ("julietta:" + proposal) if proposal else comparison.get("draft_mode", "off")
        require(arm["draft"] == mode and comparison.get("draft_mode", mode) == mode,
                "different benchmark draft")
        require(path.name == ("draft.json" if proposal else "julietta.json" if router else "moe.json"),
                "wrong practical arm")
        if proposal:
            require(re.fullmatch("[0-9a-f]{64}", proposal) and hashes["draft"] == proposal,
                    "different practical proposal")
            verification_counts(comparison["draft"])
        else:
            require(not mode.startswith("julietta:") and comparison.get("draft") is None,
                    "missing proposal digest")
        if router:
            require(re.fullmatch("[0-9a-f]{64}", router) and hashes["julietta"] == router,
                    "different practical router")
        if "engine_sha256" in comparison:
            require(arm["engine_sha256"] == comparison["engine_sha256"], "different comparison engine")
        for key in ("engine", "moe", "dense"):
            require(re.fullmatch("[0-9a-f]{64}", hashes[key]) and hashes[key] == arm[key + "_sha256"],
                    "different practical " + key)
        require(hashes["qsa"] == (None if arm["qsa"] == "off" else arm["qsa"]), "different practical QSA")
        tasks = read_json(path)
        if proposal:
            verification_counts(tasks["draft"])
        require(tasks.get("draft_mode", "off" if not proposal else None) == mode, "different practical draft")
        prompt = tasks["prompt_logits"]
        require(prompt["passed"] is True and prompt["vocab"] == VOCAB
                and prompt["rows"] == prompt["exact_rows"] == 4 and prompt["max_kl"] == 0,
                "missing or different first predictions")
        checks = {}
        for key in ("arithmetic_ja", "python", "pelican", "pagoda"):
            task = tasks[key]
            require(task["stopped"] is True and task["same_as_dense"] is True
                    and type(task["output_count"]) is int and task["output_count"] > 1,
                    "incomplete or divergent " + key)
            checks[key] = task["checks"]
        code = checks["python"]
        result["practical"] = (checks["arithmetic_ja"]["correct"] is True
                               and code["tests"] == code["tests_passed"] == 22
                               and checks["pelican"]["svg_root"] is True
                               and checks["pagoda"]["closed_html"] is True
                               and checks["pagoda"]["script"] is True)
        result["visuals"] = all(arm["review"][k] == "pass" for k in ("pelican", "pagoda"))
    except INVALID as exc:
        return dict(result, passed=False, reason=str(exc))
    return dict(result, passed=all(result.values()))


def score(manifest, root=Path(".")):
    report = dict(passed=False, floors=FLOORS, minimum_ratio=RATIO, peers={})
    try:
        candidate = manifest["candidate"]
        require(candidate["scope"] == "model", "candidate requires whole-model evidence")
        require(candidate["model"] == "Muse-Glimmer-1.5-30B", "unexpected candidate model")
        candidate, comparison = import_compare(candidate, root / candidate["comparison"])
        summary = measurement(candidate, candidate["rows"])
        report["candidate"] = summary
        report["absolute"] = {k: summary["rates"][k] >= v for k, v in FLOORS.items()}
        report["quality"] = quality(candidate, comparison, root)
    except INVALID as exc:
        report["candidate"] = dict(status="invalid", reason=str(exc))
        return report

    for name in PEERS:
        arm = manifest.get(name, {"scope": "unmeasured"})
        try:
            scope = arm["scope"]
            if scope in ("unmeasured", "incompatible", "kernel"):
                report["peers"][name] = dict(status=scope, reason=arm.get("reason", ""), passed=False)
                continue
            require(scope == "model", "unknown scope")
            peer = measurement(arm, arm["rows"])
            mismatches = [k for k in MATCH if arm[k] != candidate[k]]
            if peer["repeats"] != summary["repeats"]:
                mismatches.append("repeats")
            ids_equal = arm["rows"][0]["tokens"] == candidate["rows"][0]["tokens"]
            peer.update(passed=False, different=mismatches, same_ids=ids_equal)
            if mismatches or not ids_equal:
                peer["status"] = "incompatible"
            else:
                ratios = {k: summary["rates"][k] / peer["rates"][k] for k in FLOORS}
                require(all(0 < v < math.inf for v in ratios.values()), "invalid ratio")
                target = {k: v >= RATIO for k, v in ratios.items()}
                peer.update(status="comparable", ratios=ratios, relative=target, passed=all(target.values()))
            report["peers"][name] = peer
        except INVALID as exc:
            report["peers"][name] = dict(status="invalid", reason=str(exc), passed=False)
    report["all_peers"] = all(p["passed"] for p in report["peers"].values())
    report["passed"] = report["all_peers"] and all(report["absolute"].values()) and report["quality"]["passed"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = score(read_json(args.manifest), args.manifest.parent)
    except INVALID as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
