"""Generate a review ledger, never a qualification verdict. No engine required.

  python kv_ledger.py open.jsonl
  python kv_ledger.py next.jsonl --timing RESULTS.jsonl --notes evidence.jsonl

Rebuild from all inputs each time. Use one build per ledger. --build selects
the planned inventory, not detected support. Compare with --kv-capabilities.
Per candidate, 2,184 API cases exercise client behavior. The 1,092 native
workloads include 840 explicit placements and 252 automatic retry targets.
For retries also collect launch proof and link matched performance evidence
for the actual placement. The inventory is a proposed expansion of the plan.
No counts imply a pass or waive measurements on other claimed routes.
--timing reads unedited kv_parity.py JSONL including interrupted runs. Each
native case retains individual rounds, controls and the runner's own report.
--with-contention adds targeted cold native trials to the topology inventory.
Use kv_parity.py --switch NAME=N for STRATA_ entries. Other entries are CLI
flags. Each distinct combination has its own ID, including imported variants.
Nonstandard workloads appear separately. Evidence references are basenames
and line numbers. Keep originals, command lines, machine details, peaks and
review alongside the ledger. Never include private inputs or credentials.

For slot, API, retry or other probes, copy case_id from open.jsonl into a
--notes JSONL entry. Supply a public owner and a raw evidence reference, e.g.
{"case_id":"...","owner":"api","status":"skipped","evidence":"no-gpu.log:3"}
Allowed statuses are observed, failed, skipped and na. For na also cite
standard_restriction and negative_test. Review both references manually.
Optional info and rows use kv_parity's INFO keys and per-request fields
(slot, prompt, fresh, reused, dispatch, admit, end in seconds, proposed,
accepted). Omit unknowns. Never substitute HTTP concurrency for admissions.
Use separate notes for retries or repeats. Report only the actual route.
For contention observations supply effective (the measured controls) and
unverified (a list). Missing or mismatched proof stays incomplete.
"""
import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


CONTROLS = ("int8", "q4_0", "k8v4", "fp8", "fp16")
ROUTES = ["native"] + [f"{api}-{mode}" for api in ("chat", "messages", "responses")
                       for mode in ("buffered", "streamed")]
INFO = ("kv", "kv_extended", "T", "I", "context", "kv_resident", "prefill_stages",
        "prefill_cap", "batch_slots", "batch_groups", "spec", "mtp_max", "lookup",
        "engine", "reply", "route", "split", "gpus", "piped_mtp", "stream_all_min",
        "prefill_pipe", "expert_slots", "expert_slots_primary", "expert_cache_mib",
        "expert_cache_primary_mib", "arena_mib", "kv_mapped_bytes", "kv_reserved_bytes")
BUILD = ("baseline", "matrix", "k-ge-v", "all-pairs")


def candidates(build):
    # Mirrors kv_ext_kvarn_pair_compiled on kvarn-k-v-matrix.
    def tier(bits):
        return 6 if bits >= 7 else 5 if bits >= 5 else bits

    for k, v in itertools.product(range(2, 9), repeat=2):
        if k == v:
            yield f"kvarn{k}"
        elif (build == "all-pairs" or (k > v and
              (build == "k-ge-v" or build == "matrix" and tier(k) <= tier(v) + 1))):
            yield f"kvarn{k}/kvarn{v}"


def inventory():
    """Per format. Reduced contexts do not stand in for the release workload."""
    for split, slots, mtp in itertools.product(("", "22"), (1, 2, 4), (False, True)):
        for groups in ((1, 2) if split and slots > 1 else (1,)):
            base = dict(gpus=[0, 1] if split else [0], split=split, slots=slots,
                        groups=groups, mtp=mtp, decode=128, prefill=256)
            windows = [(32768, w, None) for w in (0, 32768, 20480, 8192, 4096)]
            windows.append((524288, 196608, None))
            windows.extend((32768, "auto", w) for w in (20480, 8192, 4096))
            for context, resident, retry in windows:
                case = dict(base, context=context, resident=resident, retry=retry)
                prompts = ((8192, 196480, 196608, 196736, 524032)
                           if context == 524288 else (24576,))
                for prompt, route in itertools.product(prompts, ROUTES):
                    modes = ("cold", "warm", "reuse") if route == "native" else ("cold",)
                    arrivals = ("simultaneous", "staggered") if slots > 1 else ("simultaneous",)
                    for mode, arrival in itertools.product(modes, arrivals):
                        yield dict(case, prompt=prompt, route=route, mode=mode, arrival=arrival,
                                   suffix=2048 if mode == "reuse" else None,
                                   stagger=0.1 if arrival == "staggered" else None,
                                   tail=None, iters=None)


def contention_inventory(case):
    """Representative independent variations. Extra combinations import separately."""
    if not (case["route"] == "native" and case["mode"] == "cold" and
            case["arrival"] == "simultaneous" and case["resident"] == 4096):
        return
    variants = [{"--ple-io": mode} for mode in ("direct", "mmap", "ram")]
    variants.extend([{"--mmap-experts": True}, {"--resident-experts": True},
                     {"--expert-cache": "256", "STRATA_PREFILL_STREAM_MIN": "1"},
                     {"STRATA_PREFILL_RING": "96", "STRATA_PREFILL_STREAM_MIN": "1"}])
    for key in ("KV_HOST_DMA", "KV_HOST_REGISTER", "KV_PREFETCH", "PREFILL_LAYER_MAJOR"):
        variants.extend({"STRATA_" + key: value} for value in ("0", "1"))
    if case["mtp"]:
        # Exercise a real draft ring beyond the default MTP window of 32768.
        for name in ("STRATA_KV_RING_OFF", "STRATA_KV_MAIN_OFF"):
            yield dict(case, context=65536, prompt=40960, contention={name: "1"})
    if case["split"]:
        # A cap of 256 cannot be reduced on the native 256-token grid.
        yield dict(case, prompt=6144, prefill=4096, contention={"--prefill-pipe": "1"})
        variants.extend([{"STRATA_SPLIT_RING": "96", "STRATA_PREFILL_STREAM_MIN": "1"},
                         {"STRATA_P2P_HANDOFF": "0"}, {"STRATA_HANDOFF_PIPE": "2"},
                         {"STRATA_SPLIT_OVERLAP": "1"}])
    else:
        yield dict(case, gpus=[0, 1], contention={"--peer-device": "1"})
        yield dict(case, gpus=[0, 1], contention={"--expert-cache-device1": "auto"})
    for controls in variants:
        yield dict(case, contention=controls)


def identifier(build, kv, case):
    # Explicit field order keeps references stable across JSON key orderings.
    keys = ("route", "gpus", "split", "slots", "groups", "mtp", "context", "resident",
            "retry", "prompt", "decode", "prefill", "mode", "suffix", "arrival",
            "stagger", "tail", "iters")
    key = "|".join([build, kv] + [str(case[k]) for k in keys])
    if case.get("contention"):
        key += "|" + json.dumps(case["contention"], sort_keys=True, separators=(",", ":"))
    return key


def observation(record, slots):
    """Keep partial failures. Only complete admission intervals prove overlap."""
    info = record.get("info", {})
    effective = {k: info[k] for k in INFO if k in info}
    if "effective" in record or "unverified" in record:
        effective["contention"] = record.get("effective", {})
        effective["unverified"] = record.get("unverified")
    lengths, events = [], []
    rows = record.get("rows", [])
    complete = len(rows) == slots and {r.get("slot") for r in rows} == set(range(slots))
    for row in rows:
        lengths.append({k: row[k] for k in ("slot", "prompt", "fresh", "reused",
                                            "proposed", "accepted", "dispatch", "admit", "end",
                                            "experts_streamed", "chunk", "expert_hits", "expert_lookups",
                                            "expert_ram_reads", "expert_file_reads", "expert_file_mb", "expert_offload")
                        if k in row})
        if "tokens" in row:
            lengths[-1]["output"] = len(row["tokens"])
        start = row.get("admit" if slots > 1 else "dispatch")
        end = row.get("end")
        if (not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end))
                or not 0 <= start < end):
            complete = False
        elif complete:
            events.extend([(start, 1, row["slot"]), (end, -1, row["slot"])])
    timeline = []
    if complete:
        active = set()
        for t, delta, slot in sorted(events):  # close before open at a tie
            if delta > 0:
                active.add(slot)
            else:
                active.remove(slot)
            timeline.append([t, sorted(active)])
    return dict(effective=effective, inputs=lengths, timeline=timeline,
                clock="admission" if slots > 1 else "dispatch",
                peak=max((len(active) for _, active in timeline), default=None))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as src:
        for index, line in enumerate(src, 1):
            yield f"{path.name}:{index}", json.loads(line)


def controls_observed(case, record):
    requested = case.get("contention")
    if not requested:
        return True
    actual = record.get("effective")
    return (record.get("unverified") == [] and isinstance(actual, dict)
            and all(type(actual.get(k)) is type(v) and actual[k] == v
                    for k, v in requested.items()))


def timing(path, build, owner):
    lines = read_jsonl(path)
    header, first = next(lines, (None, {}))
    c = first["case"]
    kv = c["candidate"]
    if kv not in candidates(build):
        raise ValueError("candidate outside selected build inventory")
    case = {k: c[k] for k in ("gpus", "split", "slots", "groups", "mtp", "context",
                              "resident", "prompt", "decode", "prefill", "mode", "arrival")}
    case.update(route="native", retry=None, tail=c.get("tail"), iters=c.get("iters"),
                suffix=c["suffix"] if c["mode"] == "reuse" else None,
                stagger=c["stagger"] if c["arrival"] == "staggered" else None)
    if c.get("contention"):
        case["contention"] = c["contention"]
    records, seen = [], Counter()
    report = None
    failed = False
    verified = True
    for ref, record in lines:
        if report is not None:
            raise ValueError("unexpected data after timing report")
        status = record["status"]
        if "kv" not in record:
            if status not in ("fail", "pass", "smoke", "incomplete", "inconclusive"):
                raise ValueError("unknown timing report")
            report = dict(evidence=ref, status=status)
            failed |= status == "fail"
            continue
        fmt = record["kv"]
        if fmt not in (*CONTROLS, kv) or status not in ("measured", "legacy", "error"):
            raise ValueError("unknown timing record")
        failed |= status == "error"
        verified &= controls_observed(case, record)
        if record["round"] != seen[fmt]:
            raise ValueError("out-of-order or duplicate format round")
        seen[fmt] += 1
        records.append(dict(evidence=ref, kv=fmt, round=record["round"], status=status,
                            **observation(record, case["slots"])))
    expected = c["rounds"]
    incomplete = (not verified or not report or report["status"] == "incomplete" or
                  any(seen[fmt] != expected for fmt in (kv, *CONTROLS[:-1])))
    result = "failed" if failed else "incomplete" if incomplete else "observed"
    return kv, case, dict(status=result, evidence=header, owner=owner, rounds=expected,
                          counts={fmt: seen[fmt] for fmt in (kv, *CONTROLS)},
                          report=report, records=records)


def reference(note, key):
    value = note.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def manual(note, slots):
    status = note["status"]
    entry = dict(status=status, owner=reference(note, "owner"), evidence=reference(note, "evidence"))
    if status == "na":
        for key in ("standard_restriction", "negative_test"):
            entry[key] = reference(note, key)
    elif status not in ("observed", "failed", "skipped"):
        raise ValueError("unknown note status")
    return dict(entry, **observation(note, slots))


def ledger(build, timings, notes, owner, with_contention=False):
    attempts, pending, extra = defaultdict(list), defaultdict(list), {}
    for path in timings:
        kv, case, attempt = timing(path, build, owner)
        key = identifier(build, kv, case)
        attempts[key].append(attempt)
        extra[key] = (kv, case)
    for path in notes:
        for _, note in read_jsonl(path):
            pending[note["case_id"]].append(note)

    def row(key, kv, case, planned):
        entries = attempts.pop(key, [])
        for note in pending.pop(key, []):
            entry = manual(note, case["slots"])
            if entry["status"] == "observed" and not controls_observed(case, note):
                entry["status"] = "incomplete"
            entries.append(entry)
        statuses = {e["status"] for e in entries}
        if "na" in statuses and len(statuses) > 1:
            raise ValueError("conflicting inapplicability and other evidence")
        result = next((s for s in ("failed", "incomplete", "observed", "skipped", "na")
                       if s in statuses), "unrun")
        scope = "api" if case["route"] != "native" else "retry" if case["retry"] else "timing"
        return dict(case_id=key, planned=planned, scope=scope, requested=dict(case, candidate=kv),
                    owner=owner if case["route"] == "native" else "api",
                    result=result, attempts=entries)

    for base in inventory():
        variants = contention_inventory(base) if with_contention else ()
        for case in itertools.chain([base], variants):
            for kv in candidates(build):
                key = identifier(build, kv, case)
                extra.pop(key, None)
                yield row(key, kv, case, True)
    for key, (kv, case) in extra.items():
        yield row(key, kv, case, False)
    if pending:
        raise ValueError("unknown case_id in notes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", choices=BUILD, default="baseline")
    parser.add_argument("--owner", default="benchmark")
    parser.add_argument("--with-contention", action="store_true")
    for name in ("--timing", "--notes"):
        parser.add_argument(name, action="append", default=[], type=Path)
    args = parser.parse_args(argv)
    if not args.owner.strip():
        parser.error("empty owner")
    if len(set(p.name for p in args.timing)) != len(args.timing):
        parser.error("use distinct timing basenames for evidence references")
    counts = Counter()
    # Validate the complete input before creating the output.
    rows = list(ledger(args.build, args.timing, args.notes, args.owner, args.with_contention))
    with args.output.open("x", encoding="utf-8") as out:
        for row in rows:
            counts[row["result"]] += 1
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
