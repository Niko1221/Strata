"""Offline 2.2x speed coverage for the unified strata --families inventory.

Read one small JSON receipt, or omit it to show every evidence gap. No models,
executables, GPU probes, or paths from the receipt are opened. See ALL_PEER_BENCH.md.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from muse_peer_bench import INVALID, MATCH, PEERS, RATIO, VOCAB, measurement, require


# engine/src/program/generate.cpp (--families) in its printed order. The titles
# are from artifact/model_family.hpp, except the separate dsv41 dispatcher.
FAMILIES = {
    "qwen4exp": "Qwen3.8-Flash-Next",
    "qwen35moe": "Qwen3.6-35B-A3B",
    "hy_v4_flash": "Tencent Hy4-Flash",
    "qwen35": "Qwen3.8-27B dense (fork native CUDA)",
    "nemochonk": "NemoChonk-Nano-95B-A7B",
    "muse-glimmer": "Muse-Glimmer 1.5 30B",
    "deepseek41": "DeepSeek-V4.1-Flash-1017",
}
WINDOW = "prefill_first_decode_rest"
PAIR_FIELDS = tuple(k for k in MATCH if k != "dense_sha256") + (
    "weights_sha256", "tokenizer_sha256", "vocab", "runtime", "placement",
)
ARM_FIELDS = set(PAIR_FIELDS) | {
    "scope", "engine", "arch", "version", "engine_sha256", "timing", "window",
    "prefix_cache", "batch", "temperature", "rows",
}
NOT_MEASURED = ("unmeasured", "incompatible", "kernel")
NO_DATA = {"scope": "unmeasured"}


def model_names(arch, geometry):
    """A family token alone does not identify the model or a compatible shape."""
    if arch == "qwen4exp" and geometry == "q4_lite":
        return ["Qwen4-35B-A3B"]
    if arch == "qwen35moe":
        return [FAMILIES[arch], "Ornith-1.5-35B-A3B"]
    if arch == "qwen35":
        return ["Qwen3.8-27B"]
    if arch == "muse-glimmer":
        return ["Muse-Glimmer-1.5-30B"]
    return [FAMILIES[arch]]


def ids_sha256(ids):
    """Digest only the recorded decimal ID sequence. No weight-file reads."""
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def check_fields(obj, expected):
    require(isinstance(obj, dict), "expected an object")
    missing = expected - obj.keys()
    extra = obj.keys() - expected
    require(not missing, "missing: " + ", ".join(sorted(missing)))
    require(not extra, "unexpected: " + ", ".join(sorted(extra)))


def check_text(value, key):
    require(isinstance(value, str) and value == value.strip() and value
            and value.casefold() not in ("unknown", "none", "n/a", "pending", "?")
            and not value.startswith("<"), "invalid " + key)


def check_hash(value, key):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
            and value != "0" * 64, "missing or invalid " + key)


def inventory(build):
    check_fields(build, {"version", "engine_sha256", "families", "geometry"})
    check_text(build["version"], "build version")
    check_hash(build["engine_sha256"], "build engine_sha256")
    require(build["geometry"] in ("flash_next", "q4_lite"), "unverified qwen4exp geometry")
    require(isinstance(build["families"], str), "expected saved --families text")
    names = build["families"].split()
    require(names and names[0] == "qwen4exp", "missing mandatory qwen4exp")
    require(names == [k for k in FAMILIES if k in names], "unknown, repeated or unordered --families token")
    return names


def measured(arch, name, arm, build):
    check_fields(arm, ARM_FIELDS)
    engine = "strata" if name == "candidate" else name
    require(arm["arch"] == arch and arm["engine"] == engine, "wrong engine or architecture")
    require(arm["model"] in model_names(arch, build["geometry"]), "model does not match architecture or geometry")
    for key in ("system", "version", "driver", "runtime", "placement", "quant", "kv"):
        check_text(arm[key], key)
    for key in ("engine_sha256", "weights_sha256", "tokenizer_sha256"):
        check_hash(arm[key], key)
    if name == "candidate":
        require(all(arm[k] == build[k] for k in ("engine_sha256", "version")), "different Strata build")
    else:
        require(arm["engine_sha256"] != build["engine_sha256"], "peer is the candidate binary")
    vocab = arm["vocab"]
    require(type(vocab) is int and 1 < vocab <= 2**31, "invalid vocabulary size")
    if arch == "muse-glimmer":
        require(vocab == VOCAB, "unexpected Muse vocabulary")
    require(arm["window"] == WINDOW, "unknown timing boundaries")
    # The shared scorer calls its source hash dense_sha256. Here it must bind
    # the actual loaded weight set, including all shards, even for a MoE.
    raw = dict(arm, dense_sha256=arm["weights_sha256"])
    summary = measurement(raw, arm["rows"], vocab=vocab)
    digest = ids_sha256(arm["prompt_ids"])
    for row in arm["rows"]:
        check_fields(row, {"prompt_ids_sha256", "tokens", "pp_ms", "tg_ms"})
        require(row["prompt_ids_sha256"] == digest, "run input disagrees with prompt_ids")
    summary.update(engine=engine, model=arm["model"], vocab=vocab, prompt_ids_sha256=digest,
                   output_ids_sha256=ids_sha256(arm["rows"][0]["tokens"]))
    for key in ("date", "system", "driver", "runtime", "placement", "kv", "qsa", "draft",
                "engine_sha256", "weights_sha256", "tokenizer_sha256"):
        summary[key] = arm[key]
    return summary


def inspect_arm(arch, name, arm, build, availability):
    try:
        scope = arm["scope"]
        if scope in NOT_MEASURED:
            require(arm.keys() <= {"scope", "reason"}, "non-model record contains measurement fields")
            reason = arm.get("reason", "")
            require(isinstance(reason, str), "invalid reason")
            return dict(status=scope, reason=reason)
        require(scope == "model", "unknown measurement scope")
        require(availability == "advertised", "family availability is " + availability)
        return measured(arch, name, arm, build)
    except INVALID as exc:
        return dict(status="invalid", reason=str(exc))


def compare(candidate, peer, candidate_data, peer_data):
    if peer["status"] != "measured":
        return
    if candidate["status"] != "measured":
        peer.update(status="no_candidate", reason="candidate is " + candidate["status"])
        return
    different = [k for k in PAIR_FIELDS if candidate_data[k] != peer_data[k]]
    if candidate["repeats"] != peer["repeats"]:
        different.append("repeats")
    # measurement() already checked every row, including warmup, for stability.
    if candidate_data["rows"][0]["tokens"] != peer_data["rows"][0]["tokens"]:
        different.append("tokens")
    if different:
        peer.update(status="incompatible", different=different)
        return
    ratios = {k: candidate["rates"][k] / peer["rates"][k] for k in ("prefill", "decode")}
    if not all(math.isfinite(x) and x > 0 for x in ratios.values()):
        peer.update(status="invalid", reason="non-finite or underflowed ratio")
        return
    relative = {k: x >= RATIO for k, x in ratios.items()}
    peer.update(status="comparable", ratios=ratios, relative=relative, speed_passed=all(relative.values()))


def family_report(arch, records, build, advertised):
    availability = "unverified" if advertised is None else (
        "advertised" if arch in advertised else "not_advertised")
    result = dict(title=FAMILIES[arch], availability=availability, quality="not_evaluated",
                  speed_passed=False, peers={})
    if advertised is not None:
        result["model_names"] = model_names(arch, build["geometry"])
    if not isinstance(records, dict) or records.keys() - {"candidate", *PEERS}:
        result["error"] = "invalid records or unexpected engine"
        records = {}
    raw = records.get("candidate", NO_DATA)
    candidate = inspect_arm(arch, "candidate", raw, build, availability)
    result["candidate"] = candidate
    peers = result["peers"]
    for name in PEERS:
        peer = inspect_arm(arch, name, records.get(name, NO_DATA), build, availability)
        peer["speed_passed"] = False
        peers[name] = peer
    # A single executable relabelled four ways is not four independent baselines.
    hashes = Counter(p["engine_sha256"] for p in peers.values() if p["status"] == "measured")
    for name, peer in peers.items():
        if peer["status"] == "measured" and hashes[peer["engine_sha256"]] > 1:
            peer.update(status="invalid", reason="duplicate peer executable")
        compare(candidate, peer, raw, records.get(name))
    result["speed_passed"] = all(p["speed_passed"] for p in peers.values())
    return result


def score(manifest):
    """One workload per family. Never promote a subset or infer task quality."""
    errors = []
    build, advertised, records = {}, None, {}
    try:
        check_fields(manifest, {"build", "results"})
        build = manifest["build"]
        advertised = inventory(build)
        require(isinstance(manifest["results"], dict), "expected results by architecture")
        records = manifest["results"]
        require(records.keys() <= FAMILIES.keys(), "unrecognised result architecture")
    except INVALID as exc:
        errors.append(str(exc))
    families = {arch: family_report(arch, records.get(arch, {}), build, advertised) for arch in FAMILIES}
    counts = Counter(p["status"] for f in families.values() for p in f["peers"].values())
    gaps = {arch: [name for name, p in f["peers"].items() if p["status"] != "comparable"]
            for arch, f in families.items()}
    complete = not errors and all(f["speed_passed"] for f in families.values())
    return dict(speed_passed=complete, quality="not_evaluated", minimum_ratio=RATIO,
                build=build if advertised is not None else None, errors=errors,
                required_comparisons=len(FAMILIES) * len(PEERS), comparison_counts=dict(counts),
                comparison_gaps={k: v for k, v in gaps.items() if v}, families=families)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON field " + key)
        out[key] = value
    return out


def read_receipt(path):
    require(path.suffix.lower() == ".json", "expected an offline JSON receipt")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="omit to list all open comparisons")
    args = parser.parse_args()
    try:
        report = score(read_receipt(args.manifest) if args.manifest else {})
    except INVALID as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["speed_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
