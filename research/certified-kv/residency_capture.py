"""Check the controlled Qwen4 capture or read a fresh pair of native dumps."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

from audit_logits import compare
from qwen4_residency import CONTEXT, PAGE_BYTES, RESIDENT, plan


VOCAB = 248320
QUESTIONS = (("single_digit", 1, 20), ("repeat_letter", 1, 49), ("countdown", 8, None))


def require(value, why):
    if not value:
        raise ValueError(why)


def mcnemar(a, b):
    """Two-sided exact test given the number of discordant binary pairs."""
    n = a + b
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return min(1, 2 * tail / 2**n)


def requests(data):
    return "".join(f'GEN {case["limit"]} ' + ",".join(map(str, case["ids"])) + "\n"
                   for case in data["cases"])


def misses(hit_pct, lookups, rounded_mib):
    """Integer misses compatible with both rounded engine counters, including ties."""
    require(type(lookups) is int and 0 < lookups <= 1_000_000, "invalid short-run count")
    require(re.fullmatch(r"[0-9]+\.[0-9]{2}", hit_pct) and
            re.fullmatch(r"[0-9]+\.[0-9]", rounded_mib), "invalid precision")
    h = int(hit_pct.replace(".", ""))
    m = int(rounded_mib.replace(".", ""))
    # Percent is printed in hundredths, MiB in tenths.
    low = max(0, (lookups * (20000 - 2*h - 1) + 19999) // 20000,
              -(-((2*m-1) << 20) // (20*PAGE_BYTES)))
    high = min(lookups, lookups * (20000 - 2*h + 1) // 20000,
               ((2*m+1) << 20) // (20*PAGE_BYTES))
    require(low <= high, "inconsistent traffic counters")
    return [low, high]


def check(data):
    a, b = data["full"], data["stream"]
    n = len(QUESTIONS)
    require(len(data["cases"]) == len(a["outputs"]) == len(b["outputs"]) == n, "case count")
    for arm, cells in ((a, 0), (b, RESIDENT)):
        info = arm["info"]
        expected = dict(context=CONTEXT, kv="int8", kv_resident=cells, spec=2,
                        mtp_max=0, lookup=0, conversation_cache_mib=0, prefill_cap=256)
        require(all(info[k] == v for k, v in expected.items()), "incorrect effective setting")
        require(arm["overflow"] is False and arm["exit"] == 0, "incomplete run")
        counts = arm["memory"]["wddm_process_dedicated_bytes"]
        require(len(counts) == 3 and all(type(x) is int and x > 0 for x in counts),
                "missing dedicated-memory samples")
    for k in ("expert_slots", "expert_cache_mib", "engine", "pool_workers", "arena_mib", "pcie_frac"):
        require(a["info"][k] == b["info"][k], "uncontrolled " + k)
    require(len(b["traffic"]) == n and not a["traffic"], "missing or unexpected counters")
    reads = []
    only_full = only_stream = 0
    for i, (name, limit, answer) in enumerate(QUESTIONS):
        case = data["cases"][i]
        ids = case["ids"]
        require(case["id"] == name and case["limit"] == limit, "task order")
        require(ids and all(type(x) is int and 0 <= x < VOCAB for x in ids), "invalid input ID")
        packed = b"".join(struct.pack("<I", t) for t in ids)
        require(hashlib.sha256(packed).hexdigest() == case["input_ids_sha256"], "changed input")
        x, y = a["outputs"][i], b["outputs"][i]
        for out in (x, y):
            tokens = out["tokens"]
            require(len(tokens) == limit and out["finish"] == "length", "incomplete generation")
            require(all(type(t) is int and 0 <= t < VOCAB for t in tokens), "invalid output ID")
            require(re.fullmatch("[0-9a-f]{64}", out["first_sha256"]), "invalid logit digest")
            require(out["first_winner"] == tokens[0], "first token differs from winner")
        if answer is not None:
            ca, cb = x["tokens"] == [answer], y["tokens"] == [answer]
            only_full += int(ca and not cb)
            only_stream += int(cb and not ca)
        require(x == y, "controlled outputs differ")
        row = b["traffic"][i]
        require(row["task"] == name, "counter order")
        reads.append(misses(row["hit_pct"], row["lookups"], row["rounded_mib"]))
    require(any(low > 0 for low, _ in reads), "no confirmed reload")
    dedicated = [statistics.median(arm["memory"]["wddm_process_dedicated_bytes"]) for arm in (a, b)]
    return dict(controlled_match=True, first_vectors=n, emitted_ids=sum(c[1] for c in QUESTIONS),
                wddm_ready_bytes=dedicated, wddm_saved_bytes=dedicated[0]-dedicated[1],
                misses_per_snapshot=reads, paired_correctness_discordant=[only_full, only_stream],
                exact_p=mcnemar(only_full, only_stream), payload_bytes_saved=plan()["saved_payload"])


def generated(path):
    """Read the native GEN sequence from a single-process stdout log."""
    sent, out = [], []
    for text in path.read_text(encoding="ascii").splitlines():
        fields = text.split()
        if not fields:
            continue
        if fields[0] == "T":
            sent.append(int(fields[1]))
        elif fields[0] == "DONE":
            require(len(sent) == int(fields[1]), "invalid DONE count")
            out.append((sent, fields[5]))
            sent = []
        elif fields[0] == "ERR" or (fields[0] == "REUSED" and fields[1] != "0"):
            raise ValueError("engine error or reused prefix")
    require(not sent and len(out) == len(QUESTIONS), "incomplete stdout")
    return out


def audit(data, root):
    """Compare all scores and generated IDs against the archived controlled run."""
    dirs = [root / str(cells) for cells in (0, RESIDENT)]
    outputs = [generated(d / "stdout.log") for d in dirs]
    for i, case in enumerate(data["cases"]):
        files = [d / f"raw.{i}" for d in dirs]
        prefixes = [d / f"{i}.ids" for d in dirs]
        result = compare(*files, *prefixes, VOCAB)
        require(result["input_ids_sha256"] == case["input_ids_sha256"], "prefix mismatch")
        require(files[0].read_bytes() == files[1].read_bytes(), "logit bytes differ")
        for j, (name, key) in enumerate((("full", "reference"), ("stream", "approximate"))):
            stored = data[name]["outputs"][i]
            require(result[key+"_sha256"] == stored["first_sha256"], "changed capture")
            require(result["last"][key]["winner"] == stored["first_winner"], "winner mismatch")
            require(outputs[j][i] == (stored["tokens"], stored["finish"]), "output mismatch")
    return len(data["cases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--requests", action="store_true")
    modes.add_argument("--capture", type=Path)
    args = parser.parse_args()
    record = json.loads(Path(__file__).with_name("residency.json").read_bytes())
    summary = check(record)
    if args.requests:
        print(requests(record), end="")
    elif args.capture:
        print("Checked raw vector pairs and sequences", audit(record, args.capture))
    else:
        print(json.dumps({"stored_summaries_only": summary}, indent=2))
