"""Print the reported scores and timings from the attached CSVs. No inference or network."""
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
ARMS = ("A1", "A2", "A3")


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    requests = rows("requests.csv")
    sessions = {r["run"]: r for r in rows("sessions.csv")}
    quality = {arm: {r["id"]: r for r in requests if r["phase"] == "quality" and r["arm"] == arm}
               for arm in ARMS}
    print("Quality (HumanEval / GSM8K / MMLU-Pro, total, cuts, elapsed, whole-device peak)")
    for arm, values in quality.items():
        records = list(values.values())
        correct = Counter(r["suite"] for r in records if r["correct"] == "True")
        start = min(datetime.fromisoformat(r["started_utc"]) for r in records)
        end = max(datetime.fromisoformat(r["ended_utc"]) for r in records)
        cuts = sum(r["finish"] == "length" for r in records)
        peak = sessions[f"quality-0-{arm}"]["gpu_peak_mib"]
        print(arm, *(correct[s] for s in ("humaneval", "gsm8k", "mmlupro")),
              f"{sum(correct.values())}/{len(records)}", cuts, f"{(end-start).total_seconds():.2f} s", f"{peak} MiB")

    same = sum(a["content_sha256"] == quality["A2"][qid]["content_sha256"]
               and a["completion_tokens"] == quality["A2"][qid]["completion_tokens"]
               for qid, a in quality["A1"].items())
    cut = [r for r in quality["A3"].values() if r["finish"] == "length"]
    print("A1/A2 matching final text and token count:", same)
    print("A3 capped requests:", len(cut), "with no final answer:", sum(r["quality_status"] == "no_final_answer" for r in cut),
          "time:", round(sum(float(r["attempt_total_s"]) for r in cut), 2), "s")

    latency = {(r["arm"], r["replicate"], r["id"]): r for r in requests if r["phase"] == "latency"}
    print("Latency differences in seconds (right minus left, completed pairs, inclusive quartiles)")
    for left, right, rounds in (("A1", "A2", ("1",)), ("A1", "A2", ("2", "3")), ("A2", "A3", ("1", "2", "3"))):
        for metric in ("ttft_client_s", "first_answer_client_s", "attempt_total_s"):
            values = []
            for (arm, rep, qid), a in latency.items():
                if arm != left or rep not in rounds:
                    continue
                b = latency[right, rep, qid]
                if a["status"] == b["status"] == "completed" and a[metric] and b[metric]:
                    values.append(float(b[metric]) - float(a[metric]))
            q1, _, q3 = quantiles(values, n=4, method="inclusive")
            print(f"{right}-{left} rounds {','.join(rounds)} {metric} n={len(values)} "
                  f"{median(values):+.3f} [{q1:+.3f}, {q3:+.3f}]")


if __name__ == "__main__":
    summarize()
