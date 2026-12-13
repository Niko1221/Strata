"""Recompute STOP control comparisons offline and export only anonymous aggregates."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct
import sys


HERE = Path(__file__).resolve().parent
ARMS = ("stopped", "matched", "fresh")
PHASE = {
    "initial": "baseline",
    "repeat": "baseline",
    "at2051": "boundary",
    "at2052": "boundary",
    "branch": "branch",
    "cap": "cap",
    "live": "continuation",
}
FIELDS = ("gdn", "kv", "ple", "pooled")
WIDTH = 248320
# The original capture predates STATE_REUSE. Accept its two exact script
# digests together, never a mixture of old and current capture scripts.
LEGACY = (
    "c4e7cac34e8c4632ddbec759d3fd6c199a7faa779de1332eb121b2d5a72ac81a",
    "eab771791cd481b06dd114788584e65297418137cebe59984f9decddcf82a6af",
)


def require(value):
    if not value:
        raise ValueError("incomplete or inconsistent private evidence")


def read(path):
    return json.loads(path.read_bytes())


def scalar(value):
    """Every finite binary32 is exactly representable as a Python binary64."""
    numerator, denominator = value.as_integer_ratio()
    return numerator * ((1 << 149) // denominator)


def rank(blob):
    # struct decodes IEEE values independently of the probe's bit masks.
    require(len(blob) == WIDTH * 4)
    values = struct.unpack(f"<{WIDTH}f", blob)
    require(all(map(math.isfinite, values)))
    first = values.index(max(values))
    other = max(values[:first] + values[first + 1 :])
    second = next(i for i, value in enumerate(values) if value == other and i != first)
    return first, second, scalar(values[first]) - scalar(other)


def compare(left, right):
    a, b = left["blob"], right["blob"]
    changed = numeric = error = 0
    where = None
    if a != b:
        for i, ((x,), (y,)) in enumerate(zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b), strict=True)):
            if x == y:
                if x == 0 and math.copysign(1, x) != math.copysign(1, y):
                    changed += 1
                continue
            changed += 1
            numeric += 1
            delta = abs(scalar(x) - scalar(y))
            if delta > error:
                where, error = i, delta

    def top(row):
        first, second, gap = row["rank"]
        return dict(
            argmax=first,
            runner_up=second,
            gap=gap / (1 << 149),
            gap_gt_2err=gap > 2 * error,
        )

    return dict(
        count=WIDTH,
        different_words=changed,
        different_values=numeric,
        bitwise_equal=a == b,
        max_abs=error / (1 << 149),
        worst_index=where,
        actual=top(left),
        reference=top(right),
        argmax_equal=left["rank"][0] == right["rank"][0],
    )


def load(folder, plan):
    arm = folder.name
    fresh = arm == "fresh"
    ready = read(folder / "ready.json")
    require(ready["deterministic"] is True and ready["pcie_frac"] == 1)
    cases = list(PHASE)
    if fresh:
        cases.extend(["long", *(f"reset{i}" for i in range(6))])
    require(read(folder / "complete.json") == dict(verified=True, count=len(cases)))
    require({p.stem for p in folder.glob("*.f32")} == set(cases))
    rows = {}
    for name in cases:
        row = read(folder / (name + ".json"))
        blob = (folder / (name + ".f32")).read_bytes()
        require(sha256(blob).hexdigest() == row["first_logits"])
        winners = rank(blob)
        require(winners[0] == row["ids"][0])
        reset = name.startswith("reset")
        stop = arm == "stopped" and PHASE.get(name) == "boundary"
        limit = {"long": 3, "branch": 4, "cap": 2}.get(name, 1)
        require(row["cap"] == (32 if stop else limit) and len(row["ids"]) == limit)
        require(row["finish"] == ("cancel" if stop else "length"))
        resume = 0
        if name == "repeat" or (not fresh and name != "initial"):
            resume = 2052 if name == "live" else 2049
        require(row["resume"] == resume and row["retained"] == int(not reset))
        require(row["checkpoint_at"] == ([] if reset or resume else [2049]))
        if reset:
            require(row["prompt"] == 3)
        else:
            extra = {"at2052": plan["tail"][:1], "live": plan["tail"], "branch": plan["fork"]}
            prompt = plan["prompt"] + extra.get(name, [])
            encoded = (json.dumps(prompt, indent=2) + "\n").encode()
            require(row["prompt"] == len(prompt) and sha256(encoded).hexdigest() == row["prompt_sha256"])
            once = arm == "matched" and PHASE.get(name) == "boundary"
            mode = "ckpt=0" if once else "pin=2049"
            command = f"GEN {row['cap']} {mode} " + ",".join(map(str, prompt)) + "\n"
            require(sha256(command.encode()).hexdigest() == row["command_sha256"])
            consumed = prompt + row["ids"][:-1]
            require(row["state"]["ple_prev"] == ",".join(map(str, consumed[-2:])))
        n = row["prompt"]
        require(int(row["state"]["L"]) == n + limit - 1)
        require(all(re.fullmatch("[0-9a-f]{16}", row["state"][k]) for k in FIELDS))
        require(row["dropped"] == ([[n, 2, 1]] if stop else []))
        require(row["windows"][0] == [n - 1, 1])
        if stop:
            require(row["windows"] == [[n - 1, 1], [n, 2]])
            require(row["accepted"] == row["offered"] == 0)
        rows[name] = dict(row, blob=blob, rank=winners)
    if fresh:
        for key in ("command_sha256", "prompt_sha256"):
            require(len({rows[f"reset{i}"][key] for i in range(6)}) == 1)
    return rows


def pairs():
    for arm in ARMS:
        yield arm, "repeat", arm, "initial"
        yield arm, "at2051", arm, "repeat"
    for a, b in combinations(ARMS, 2):
        for name in PHASE:
            yield a, name, b, name


def count(records):
    return {
        "pairs": len(records),
        "fingerprint_matches": {k: sum(r["fields"][k] for r in records) for k in FIELDS},
        **{
            key: sum(int(r[key]) for r in records)
            for key in (
                "output_equal",
                "winner_equal",
                "bits_equal",
                "numeric_equal",
                "both_strict_gaps",
                "four_fingerprints_equal",
            )
        },
    }


def audit(root):
    plan = read(root / "plan.json")
    require(plan["arms"] == list(ARMS) and plan["pin"] == 2049)
    require(len(plan["prompt"]) == 2051 and len(plan["tail"]) == len(plan["fork"]) == 2)
    for key, value in {"STRATA_DETERMINISTIC": "1", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_SPEC_FIXED": "1", "STRATA_HP_RESIDUAL": "1"}.items():
        require(plan["env"][key] == value)
    scripts = ("stop_probe.py", "stop_controls.py")
    captured = tuple(plan["sha256"][name] for name in scripts)
    require(captured in (LEGACY, tuple(sha256((HERE / name).read_bytes()).hexdigest() for name in scripts)))
    data = {a: load(root / a, plan) for a in ARMS}
    saved = read(root / "report.json")
    reuse = {a: {k: r.get("reuse") for k, r in rows.items()} for a, rows in data.items()}
    if all(info is None for rows in reuse.values() for info in rows.values()):
        require(saved.get("reuse", "unknown") == "unknown")
    else:
        require(captured != LEGACY and saved["reuse"] == reuse)
        for a, rows in data.items():
            for k, row in rows.items():
                source = "fresh" if not row["resume"] else "live" if k == "live" else "checkpoint"
                once = k.startswith("reset") or (a == "matched" and PHASE[k] == "boundary")
                require(row["reuse"] == dict(source=source, live_ok=not (row["dropped"] or once), dropped_window=bool(row["dropped"])))
    reference = data["fresh"]["long"]
    witness = (
        reference["windows"] == [[2050, 1], [2051, 2]]
        and reference["accepted"] == reference["offered"] == 1
        and all(arm["cap"]["windows"] == reference["windows"] and arm["cap"]["accepted"] == 0 and arm["cap"]["offered"] == 1 for arm in data.values())
    )
    continuation = all(arm["at2051"]["ids"] + arm["at2052"]["ids"] == arm["cap"]["ids"] == reference["ids"][:2] == plan["tail"] and arm["live"]["ids"] == reference["ids"][2:] for arm in data.values())
    require(saved["continuation"] is continuation and saved["cap_witness"] is witness)
    rows = []
    failures = {"ids": [], "argmax": [], "logits": [], "committed": []}
    require(len(saved["comparisons"]) == len(list(pairs())) == 27)
    for a, x, b, y in pairs():
        key = f"{a}/{x} vs {b}/{y}"
        left, right = data[a][x], data[b][y]
        require(left["prompt_sha256"] == right["prompt_sha256"])
        fields = {s: left["state"][s] == right["state"][s] for s in FIELDS}
        logits = compare(left, right)
        same = left["ids"] == right["ids"]
        require(
            saved["comparisons"][key]
            == dict(
                ids_equal=same,
                actual_ids=left["ids"],
                reference_ids=right["ids"],
                resumes=[left["resume"], right["resume"]],
                first_logits=logits,
                committed_hashes=fields,
            )
        )
        for name, ok in zip(failures, [same, logits["argmax_equal"], logits["bitwise_equal"], all(fields.values())], strict=True):
            if not ok:
                failures[name].append(key)
        top = [logits["actual"], logits["reference"]]
        rows.append(
            dict(
                phase=PHASE[x],
                group="within" if a == b else f"{a}_vs_{b}",
                output_equal=same,
                winner_equal=logits["argmax_equal"],
                bits_equal=logits["bitwise_equal"],
                numeric_equal=not logits["different_values"],
                both_strict_gaps=all(t["gap_gt_2err"] for t in top),
                four_fingerprints_equal=all(fields.values()),
                fields=fields,
                error=logits["max_abs"],
                gap=min(t["gap"] for t in top),
                changed=logits["different_values"],
            )
        )
    passed = witness and continuation and not any(failures.values())
    require(saved["failures"] == failures and saved["passed"] is passed)
    changed = [r for r in rows if not r["numeric_equal"]]
    return dict(
        strict_parity=passed,
        processes=len(data),
        requests=sum(map(len, data.values())),
        row_width=WIDTH,
        verified_drops=sum(len(r["dropped"]) for arm in data.values() for r in arm.values()),
        cap_witness=witness,
        continuation_equal=continuation,
        totals=count(rows),
        by_phase={p: count([r for r in rows if r["phase"] == p]) for p in sorted(set(PHASE.values()))},
        by_group={g: count([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
        numerically_different_pairs=dict(
            pairs=len(changed),
            min_changed_coordinates=min((r["changed"] for r in changed), default=None),
            max_abs_error=max((r["error"] for r in changed), default=None),
            min_top_two_gap=min((r["gap"] for r in changed), default=None),
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, required=True)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = cli.parse_args()
    try:
        result = audit(args.results)
        data = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        if args.output:
            with args.output.open("xb") as out:
                out.write(data)
        else:
            require(args.verify.read_bytes() == data)
    except Exception:
        # Private paths, identifiers and recorded responses must stay out of logs.
        print("Audit failed or output unavailable. No parity verdict.", file=sys.stderr)
        return 2
    print("Independent replay agrees with the saved comparisons.")
    print("Strict parity", "PASS" if result["strict_parity"] else "FAIL")
    return 0 if result["strict_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
