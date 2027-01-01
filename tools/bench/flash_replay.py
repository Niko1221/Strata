"""Replay the four-slot Flash-Next diagnostic at the first changed decision.

Only the prefix before input/dispatch divergence is usable. The final
recorded update governs the next call. Later calls are left unknown.
"""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from decision_replay import load_counts, read_routes, screen

VOCAB = 248320
ROW_BYTES = 4 * VOCAB


@dataclass(frozen=True)
class Observation:
    row: int
    route: tuple
    share: int
    eligible: int
    lanes: Optional[tuple] = None


def output_row(step):
    # Four prompt admissions, each in three chunks. Fifteen four-writer decodes.
    trial, offset = divmod(step, 27)
    return trial * 64 + (offset // 3 if offset < 12 else (offset - 11) * 4)


def window(row):
    return row if row is None or row % 64 < 4 else row // 4 * 4


def first_change(a, b):
    result = dict(intent=None, eligible=None, stop="end of observations")
    if len(a) != len(b):
        raise ValueError("different observation lengths")
    for i, (x, y) in enumerate(zip(a, b)):
        observed = x.lanes is not None and y.lanes is not None
        if (x.row != y.row or x.route != y.route or
                (observed and x.lanes != y.lanes and
                 [e for e, _ in x.lanes] != [e for e, _ in y.lanes])):
            result.update(stop="different input")
            break
        if x.share != y.share and result["intent"] is None:
            result.update(intent=x.row)
        if x.eligible != y.eligible:
            result.update(eligible=x.row, route_index=i, before=x.eligible, after=y.eligible,
                          stop="missing dispatch" if not observed else
                          "unchanged lanes at first count change" if x.lanes == y.lanes else "different lanes")
            break
        if observed and x.lanes != y.lanes:
            result.update(stop="different lanes with equal count", route_index=i)
            break
    return result


def read_lanes(path, routes):
    lines = path.read_text().splitlines()
    if len(lines) != len(routes):
        raise ValueError(f"{path}: dispatch length mismatch")
    for i, (line, route) in enumerate(zip(lines, routes)):
        header, entries = line.split(" | ")
        layer, width, k = map(int, header.split())
        lanes = tuple(tuple(map(int, entry.split(":"))) for entry in entries.split())
        expected = {int(e): int(n) for e, n, _ in (r.split(":") for r in route[3].split())}
        if ((layer, width) != route[:2] or width * k != len(lanes) or
                any(lane not in (-2, -1, 0, 1, 2) for _, lane in lanes) or
                Counter(e for e, _ in lanes) != expected or
                list(dict.fromkeys(e for e, _ in lanes)) != list(expected)):
            raise ValueError(f"{path}:{i+1} dispatch not aligned to route")
        yield lanes


def shares(controller):
    # on_window runs after each window. Its return is the next window's
    # input, even if that window does not itself call the controller.
    values = [float(controller[0]["before"])]
    for item in controller:
        if float(item["before"]) != values[-1]:
            raise ValueError("discontinuous controller inputs")
        values.append(float(item["applied"]))
    if not all(0 <= value <= 1 for value in values):
        raise ValueError("invalid PCIe share")
    return [int(value * 256 + 0.5) for value in values]


def observations(folder, table):
    routes = list(read_routes(folder / "route.log"))
    sidecar = folder / "dispatch.log"
    lanes = list(read_lanes(sidecar, routes)) if sidecar.exists() else [None] * len(routes)
    with (folder / "windows.csv").open() as f:
        controller = list(csv.DictReader(f))
    if len(routes) != 4 * 27 * 48 or len(controller) not in (72, 76):
        raise ValueError(f"{folder}: unexpected trial or controller length")
    for idx, item in enumerate(controller):
        if int(item["call"]) != idx+1 or int(item["rows"]) != (1 if idx % 19 < 4 else 4):
            raise ValueError(f"{folder}: controller call {idx+1} out of order")
    applied = shares(controller)
    points = []
    for i, route in enumerate(routes):
        step, layer = divmod(i, 48)
        trial, offset = divmod(step, 27)
        width = (4, 2, 1)[offset % 3] if offset < 12 else 4
        if route[:2] != (layer, width) or sum(int(t.split(":")[1]) for t in route[3].split()) != width*10:
            raise ValueError(f"{folder}: unexpected route {i+1}")
        call = trial * 19 + (offset // 3 if offset < 12 else offset - 8)
        if call >= len(applied):
            continue
        share = applied[call]
        if route[2] not in table:
            raise ValueError(f"{folder}: decision outside measured domain")
        points.append(Observation(output_row(step), route, share, table[route[2]][share], lanes[i]))
    return points, [r[2] for r in routes]


def capture(folder, checksums):
    import numpy as np  # Only needed when reading real FP32 captures.

    path = folder / "capture.lgb"
    logs = list(folder.glob("run*A.jsonl"))
    if len(logs) != 1:
        raise ValueError(f"{folder}: need a single trial log")
    trials = [json.loads(s) for s in logs[0].read_text().splitlines()]
    if len(trials) != 4 or any(t["read"] != [128]*4 or t["peak"] != 4 for t in trials):
        raise ValueError(f"{folder}: unexpected workload")
    vectors, ids = [], []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for row in range(256):
            header, data = stream.read(24), stream.read(ROW_BYTES)
            digest.update(header)
            digest.update(data)
            t, s, n = row // 64, row % 4, row // 4 % 16
            token = trials[t]["output"][s][n]
            expected = [0x3142474C, s, n, 127+n, token, VOCAB]
            if len(data) != ROW_BYTES or np.frombuffer(header, "<i4").tolist() != expected:
                raise ValueError(f"{path}:{row} missing or misaligned scores")
            scores = np.frombuffer(data, "<f4")
            if (not np.isfinite(scores).all() or scores.argmax() != token or
                    np.count_nonzero(scores == scores[token]) != 1):
                raise ValueError(f"{path}:{row} invalid greedy score row")
            vectors.append(hashlib.sha256(data).digest())
            ids.append(token)
        if stream.read(1) or digest.hexdigest() != checksums[folder.name]:
            raise ValueError(f"{path}: capture mismatch")
    return [t["inputs"] for t in trials], vectors, ids


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def score_delta(a, b):
    """Distance in representable finite FP32 values. Both zeros have rank 0."""
    import numpy as np

    def rank(x):
        if x.dtype != np.dtype("<f4") or not np.isfinite(x).all():
            raise ValueError("expected finite FP32 scores")
        bits = x.view("<u4")
        magnitude = (bits & 0x7fffffff).astype("i8")
        return np.where(bits >> 31, -magnitude, magnitude)

    if a.shape != b.shape or not a.size:
        raise ValueError("unaligned score arrays")
    return dict(bitwise=a.tobytes() == b.tobytes(),
                max_ulp=int(np.abs(rank(a) - rank(b)).max()),
                max_abs=float(np.abs(a.astype("f8") - b).max()))


def read_vector(folder, row):
    import numpy as np
    with (folder / "capture.lgb").open("rb") as f:
        f.seek((24 + ROW_BYTES) * row + 24)
        return np.frombuffer(f.read(ROW_BYTES), "<f4", count=VOCAB)


def replay(root, table):
    checksums = {Path(name).parent.name: digest for digest, name in
                 (s.split() for s in (root / "capture.sha256").read_text().splitlines())}
    folders = sorted(root.glob("1[1-9]-*"))
    if [p.name[:2] for p in folders] != [str(i) for i in range(11, 20)]:
        raise ValueError("need all nine diagnostic runs")
    control = folders[0]
    decisions, scores, ids = {}, {}, {}
    baseline = None
    for p in folders:
        verified = json.loads((p / "verified.json").read_text())
        if not (verified["settings_match"] and verified["schedule_match"]):
            raise ValueError(f"{p}: unverified settings")
        decisions[p.name], misses = observations(p, table)
        prompts, scores[p.name], ids[p.name] = capture(p, checksums)
        identity = (json.loads((p / "case.json").read_text())["binary"],
                    json.loads((p / "args.json").read_text()), prompts)
        if p == control:
            baseline = identity
            selection = screen(table, misses)
        if identity != baseline:
            raise ValueError(f"{p}: different binary, launch arguments or inputs")
    pairs = []
    for a, b in itertools.combinations(decisions, 2):
        change = first_change(decisions[a], decisions[b])
        score = first_difference(scores[a], scores[b])
        token = first_difference(ids[a], ids[b])
        if score is not None:
            change["first_row_delta"] = score_delta(read_vector(root/a, score), read_vector(root/b, score))
        pairs.append(dict(change, left=a, right=b, score=score, token=token,
                          equal_vectors=sum(x == y for x, y in zip(scores[a], scores[b])),
                          equal_tokens=sum(x == y for x, y in zip(ids[a], ids[b]))))
    controls = []
    for p in sorted(root.glob("2[23]-stock")):
        prompts, vectors, tokens = capture(p, checksums)
        if prompts != baseline[2]:
            raise ValueError(f"{p}: different control prompts")
        controls.append(dict(name=p.name, exact=vectors == scores[control.name] and tokens == ids[control.name]))
    if len(controls) != 2:
        raise ValueError("missing stock control")

    def matched(field):
        return sum(x["score"] is not None and x[field] == window(x["score"]) for x in pairs)

    return dict(selection=selection, pairs=len(pairs), by_intent=matched("intent"),
                by_count=matched("eligible"),
                exact_first_vector=sum(x["score"] is not None and x["eligible"] == x["score"] for x in pairs),
                equal_tokens_changed_scores=sum(x["score"] is not None and x["token"] is None for x in pairs),
                stops=Counter(x["stop"] for x in pairs), controls=controls, comparisons=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.receipts, load_counts(args.counts)), indent=2))
