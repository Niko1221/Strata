"""results.jsonl -> results.json and a markdown table.  usage: summarize.py <results dir>"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    res = Path(sys.argv[1])
    rows = [json.loads(l) for l in (res / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (res / "results.jsonl").is_file() else []
    (res / "results.json").write_text(json.dumps(rows, indent=1, sort_keys=True), encoding="utf-8")
    keys = ("prefill_tps", "decode_tps", "plain_tps", "mtp_tps", "speedup", "speed_vs_plain", "accept_rate", "tok_per_verify", "parity", "worst_err", "vram_gib", "picks", "ratio_on_over_off", "resume_ok", "cancel_ok")
    lines = ["| check | status | numbers |", "| --- | --- | --- |"]
    for r in rows:
        nums = ", ".join(f"{k}={r[k]}" for k in keys if k in r and r[k] not in (None, "", []))
        lines.append(f"| {r['name']} | {r['status']} | {nums} |")
    (res / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = [r for r in rows if r["status"] == "FAIL"]
    print("\n".join(lines))
    print(f"SUMMARY rows={len(rows)} fail={len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
