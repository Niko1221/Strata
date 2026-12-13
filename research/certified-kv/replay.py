"""Reproduce PROTOCOL.md with a file of exact pages and an in-memory preview."""

from fractions import Fraction
import json
from math import comb
from pathlib import Path
from random import Random
import struct
import tempfile

from planner import Block, resolve


PAGE = struct.Struct("68b")
SEED = 20261213
N = 16


class Reads:
    def __init__(self, source):
        self.source = source
        self.seen = set()

    def page(self, index):
        if index in self.seen:
            raise ValueError("page requested twice")
        self.seen.add(index)
        self.source.seek(index * PAGE.size)
        data = self.source.read(PAGE.size)
        if len(data) != PAGE.size:
            raise EOFError("short page")
        return data


def contribution(page, query):
    if type(query) is not int or query not in (0, 1, 2):
        raise ValueError("no bound for this query")
    result = [0, 0, 0]
    for key, *values in struct.iter_unpack("17b", page):
        mass = 1 << (query * key)
        for j, v in enumerate(values):
            result[j % 3] += mass * v
    return tuple(result)


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def preview(page):
    cheap = PAGE.pack(*(min(v, 6) if i % 17 == 0 else (v // 4) * 4
                        for i, v in enumerate(PAGE.unpack(page))))
    table = tuple(distance(contribution(page, q), contribution(cheap, q)) for q in range(3))
    return cheap, table


def generate(rng, path):
    items = []
    with path.open("xb") as out:
        for _ in range(N):
            fields = []
            for _ in range(4):
                fields.append(rng.randrange(8))
                fields.extend(rng.randint(-63, 63) for _ in range(16))
            page = PAGE.pack(*fields)
            items.append(preview(page))
            out.write(page)
    return items


def winner(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def total(parts):
    return tuple(map(sum, zip(*parts, strict=True)))


def run_policy(reader, items, query):
    parts = [contribution(cheap, query) for cheap, _ in items]
    blocks = [Block(str(i), table[query], 0, PAGE.size) for i, (_, table) in enumerate(items)]
    start = total(parts)
    checked = [(start, sum(b.before for b in blocks))]

    def restore(keys):
        for key in keys:
            i = int(key)
            parts[i] = contribution(reader.page(i), query)
        value = total(parts)
        checked.append((value, sum(b.before for i, b in enumerate(blocks) if i not in reader.seen)))
        return value

    def exact():
        missing = [str(i) for i in range(len(parts)) if i not in reader.seen]
        return winner(restore(missing))

    answer = resolve(blocks, start, restore=restore, exact=exact)
    return answer, checked


def run_case(path, rng):
    query = rng.randrange(3)
    items = generate(rng, path)
    with path.open("rb", buffering=0) as f:
        reads = Reads(f)
        answer, checked = run_policy(reads, items, query)
    # Open the reference only after the policy has returned.
    with path.open("rb", buffering=0) as f:
        baseline = Reads(f)
        ref = total([contribution(baseline.page(i), query) for i in range(N)])
    before = len(baseline.seen) * PAGE.size
    after = len(reads.seen) * PAGE.size
    if after > before or any(distance(scores, ref) > bound for scores, bound in checked):
        raise AssertionError("byte ceiling or score bound violated")
    if answer.token != winner(ref):
        raise AssertionError("wrong greedy decision")
    return dict(query=query, reference=winner(ref), preview=winner(checked[0][0]),
                token=answer.token, source=answer.source, baseline_bytes=before,
                bytes_read=after, pages=sorted(reads.seen))


def stale_gap_control():
    # The same counterexample is kernel-checked in both formalizations.
    before, after, ref = [4, 0], [2, 1], [1, 2]
    decision = resolve([Block("a", 3, 1, 1)], before,
                       restore=lambda _: after, exact=lambda: winner(ref))
    return (distance(before, ref) == 3 and distance(after, ref) == 1
            and max(before) - min(before) > 2 and winner(after) != winner(ref)
            and decision.token == winner(ref) and decision.source == "exact")


def sign_test(wins, losses):
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return str(min(1, Fraction(2 * tail, 2**n)))


def experiment():
    if not stale_gap_control():
        raise AssertionError("negative control failed")
    rng = Random(SEED)
    with tempfile.TemporaryDirectory() as scratch:
        rows = [run_case(Path(scratch) / str(i), rng) for i in range(120)]
    wins = sum(r["bytes_read"] < r["baseline_bytes"] for r in rows)
    losses = sum(r["bytes_read"] > r["baseline_bytes"] for r in rows)
    return dict(seed=SEED, cases=len(rows), mismatches=sum(r["token"] != r["reference"] for r in rows),
                preview_errors=sum(r["preview"] != r["reference"] for r in rows),
                decisions={s: sum(r["source"] == s for r in rows) for s in ("preview", "rechecked", "exact")},
                reference_bytes=sum(r["baseline_bytes"] for r in rows),
                selected_bytes=sum(r["bytes_read"] for r in rows),
                wins=wins, losses=losses, ties=len(rows) - wins - losses,
                exact_sign_p=sign_test(wins, losses), stale_gap_rejected=True, trials=rows)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, separators=(",", ":")))
