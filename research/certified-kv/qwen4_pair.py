"""Verify the published first-token summaries or re-audit separate native dumps."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from audit_logits import compare


def check(data):
    def require(ok):
        if not ok:
            raise ValueError("inconsistent paired capture")

    for task in data["tasks"]:
        require(task["rows"] == 1 and task["unit"] == "2^-149" and task["vocab"] == 248320)
        ids = task["ids"]
        require(len(ids) == task["input_tokens"] and all(type(t) is int and 0 <= t < task["vocab"] for t in ids))
        packed = b"".join(struct.pack("<I", t) for t in ids)
        require(hashlib.sha256(packed).hexdigest() == task["input_ids_sha256"])
        row = task["last"]
        error = int(row["linf_units"])
        require(error >= 0 and row["result"] == "strict_gap" and row["approx_gap_gt_twice_linf"] is True)
        first, second = row["reference"], row["approximate"]
        require(int(second["margin_units"]) > 2 * error)
        require(int(first["margin_units"]) > 0)
        require(first["winner"] == first["emitted"] == second["winner"] == second["emitted"])
        require(0 <= first["winner"] < task["vocab"])
    return len(data["tasks"])


def requests(data):
    return "".join("GEN 1 " + ",".join(map(str, t["ids"])) + "\n" for t in data["tasks"])


def audit(data, root):
    for i, task in enumerate(data["tasks"]):
        files = [root / kind / f"raw.{i}" for kind in ("fp16", "int8")]
        inputs = [root / kind / f"{i}.ids" for kind in ("fp16", "int8")]
        result = compare(*files, *inputs, task["vocab"])
        if result["input_ids_sha256"] != task["input_ids_sha256"]:
            raise ValueError("prefix differs from the recorded question")
        identical = all(result[k] == task[k] for k in ("reference_sha256", "approximate_sha256"))
        if identical:
            expected = {k: task[k] for k in result}
            expected["last"] = json.loads(json.dumps(expected["last"]))
            for arm in ("reference", "approximate"):
                del expected["last"][arm]["emitted"]
            if expected != result:
                raise ValueError("same raw files, different audit")
        print(json.dumps(dict(task=task["id"], same_files=identical, audit=result)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--requests", action="store_true")
    group.add_argument("--capture", type=Path)
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("qwen4.json").read_bytes())
    count = check(data)
    if args.requests:
        print(requests(data), end="")
    elif args.capture:
        audit(data, args.capture)
    else:
        print(f"Checked {count} stored summaries. Raw vectors were not read.")


if __name__ == "__main__":
    main()
