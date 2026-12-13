"""Replay the predeclared short-output checks using only synthetic prompts."""
from pathlib import Path
from math import comb
import json
import re


def grade(case, answer):
    if case["language"] == "literal":
        return {"literal": answer.strip() == case["target"]}
    text = answer.strip()
    kana = bool(re.search("[ぁ-ゖァ-ヺ]", text))
    han = bool(re.search("[一-鿿]", text))
    eng = bool(re.search("[a-zA-Z]{2,}", text))
    script = {
        "ja": kana and not eng,
        "en": eng and not (han or kana),
        "zh": han and not (kana or eng),
    }
    return {
        "digits": re.findall("[0-9]+", text)[-1:] == [str(case["target"])],
        "script": script[case["language"]],
        "sentence": bool(re.fullmatch(r"[^。.！!？?\n]+[。.!！]", text)),
    }


def replay(rows):
    if [row["id"] for row in rows] != list(range(12)):
        raise ValueError("expected the twelve frozen questions in order")
    if len({row["prompt"] for row in rows}) != len(rows):
        raise ValueError("repeated prompt")
    results = {}
    for field in ("digits", "script", "sentence", "literal"):
        pairs = []
        for row in rows:
            a, b = [grade(row, row[mode]["content"]) for mode in ("fixed", "auto")]
            if field in a:
                pairs.append((a[field], b[field]))
        gains = pairs.count((False, True))
        losses = pairs.count((True, False))
        discordant = gains + losses
        p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(gains, losses) + 1)) / 2**discordant)
        results[field] = dict(n=len(pairs), fixed=sum(a for a, b in pairs), auto=sum(b for a, b in pairs),
                              gains=gains, losses=losses, exact_p=p)
    largest = 0
    for rank, values in enumerate(sorted(results.values(), key=lambda r: r["exact_p"])):
        largest = max(largest, min(1.0, (len(results) - rank) * values["exact_p"]))
        values["holm_p"] = largest
    return results


if __name__ == "__main__":
    cases = json.loads(Path(__file__).with_name("pairs.json").read_bytes())
    print(json.dumps(replay(cases), indent=2))
