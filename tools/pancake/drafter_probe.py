#!/usr/bin/env python3
"""drafter_probe.py - a COARSE test of whether the MTP drafter helps on THIS computer, run only when asked (the installer asks; or by hand).

Owner decision 2026-12-01: the MTP drafter (`"drafting": "mtp"` with `--lookup-max-t 12`) stays OFF by default (the shipped default is `auto`
= DFlash 2 on a card that has it).  On our box (5950X, RX 7900 XT) MTP measured +4..+8% on long decode (longdec32k / longdec64k) and -8% on
a warm code edit; both are exact (a drafter only proposes tokens, greedy verification decides).  Another computer can differ, so a NEW
install may measure it and write the answer into ITS OWN run config.  Nothing here changes an engine default or a shipped preset.

What it does
  1. builds a 3-arm spec for tools/pancake/abtest.py from the run config: `base` (the config as it is), `plus-mtp` (drafting mtp and
     --lookup-max-t 12), `base-late` (the config again, the drift check); cases `edit` (a code rewrite, decode tok/s) and one long-decode case
     (`longdec10k` / `longdec32k` / `longdec64k`: decode tok/s after a cold prompt of that size; chosen to fit the config's --max-context);
     1 rep per arm, screen tier: three engine starts, about 10-15 minutes in total (the run is killed at --max-minutes, default 15);
  2. reads the abtest records, takes the decode tok/s per case and arm in the same session;
  3. asks (unless --workload is given) what this computer is mostly used for, and applies the table below;
  4. with --apply writes the choice into the run config (the `"drafting"` key and the `--lookup-max-t` argument), never into the engine.

It is a COARSE probe: one start per arm, a screen. The base / base-late drift decides whether the numbers can be used at all; the printed
numbers are in the log line and in the report so that a person can run it again.

Decision table (deltas are plus-mtp against the mean of base and base-late, in % of decode tok/s)
  workload         MTP on when
  ---------------  -----------------------------------------------------------------------------------------------
  editing          edit delta >= +3
  long documents   long delta >= +3
  mixed            long delta >= +3 and edit delta >= -3
  (any)            the two bases differ by more than 8% on a case used by the rule -> INCONCLUSIVE, MTP stays off
  Everything else leaves the default (`auto`) and removes nothing. On = {"drafting": "mtp"} and `--lookup-max-t 12`; off = {"drafting": "auto"}
  and no `--lookup-max-t` that this probe added.

Usage
  python tools/pancake/drafter_probe.py --config <run config.json> [--workload editing|long|mixed] [--long-case longdec32k] [--apply] [--port 8080]
  python tools/pancake/drafter_probe.py --decide edit=-8.0,long=+6.0 --workload mixed        # the rule alone, no engine
The installer (terminal/setup.py, after the run config is written) asks once, default no, and calls this with --apply only when you answer yes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABTEST = HERE / "abtest.py"

GAIN_BAR = 3.0        # % : the gain that counts as a win
LOSS_BAR = -3.0       # % : the loss that is still acceptable in a mixed workload
DRIFT_BAR = 8.0       # % : bases further apart than this make a case unusable
WORKLOADS = ("editing", "long", "mixed")
LONG_CASES = ("longdec10k", "longdec32k", "longdec64k")
LOOKUP = ("--lookup-max-t", "12")


# ------------------------------------------------------------------------------------------------ pure parts
def pick_long_case(max_context):
    """The biggest long-decode case that fits the config's --max-context with room for the 256-token reply (None / unreadable: 32K)."""
    try:
        mc = int(max_context)
    except (TypeError, ValueError):
        return "longdec32k"
    for case, need in (("longdec64k", 70000), ("longdec32k", 36000)):
        if mc >= need:
            return case
    return "longdec10k"


def max_context_of(cfg):
    a = [str(x) for x in (cfg.get("args") or [])]
    for i, x in enumerate(a[:-1]):
        if x == "--max-context":
            return a[i + 1]
    return None


def build_spec(base_path, long_case):
    """The abtest spec of the probe: base, plus-mtp, base-late; cases edit + one long-decode case; 1 rep, no text comparison (drafting is exact)."""
    return {
        "base": str(base_path),
        "drift_check": False,
        "lossy": False,
        "prefill": True,
        "cases": ["edit", long_case],
        "reps": 1,
        "note": "drafter_probe.py: coarse single-run screen of drafting mtp + --lookup-max-t 12 against the run config as it is (T-1895).",
        "arms": {
            "base": {},
            "plus-mtp": {"drafting": "mtp", "args": {LOOKUP[0]: LOOKUP[1]}},
            "base-late": {},
        },
    }


def per_case(records):
    """{arm: {case: mean decode tok/s}} from abtest records (clean ones when there are any, else all; the last attempt of a rep wins)."""
    use = [r for r in records if r.get("clean")] or list(records)
    last = {}
    for r in use:
        last[(r.get("arm"), r.get("rep"))] = r
    acc = {}
    for (arm, _rep), r in last.items():
        for row in r.get("rows") or []:
            case, v = row.get("case"), row.get("decode_tps")
            if case is None or v is None:
                continue
            acc.setdefault(arm, {}).setdefault(case, []).append(float(v))
    return {arm: {c: sum(v) / len(v) for c, v in cs.items()} for arm, cs in acc.items()}


def deltas(means, long_case):
    """{'edit': %, 'long': %, 'drift_edit': %, 'drift_long': %}: plus-mtp against the mean of the two bases; the spread of the bases.  None where a number is missing."""
    out = {}
    for key, case in (("edit", "edit"), ("long", long_case)):
        b1 = (means.get("base") or {}).get(case)
        b2 = (means.get("base-late") or {}).get(case)
        m = (means.get("plus-mtp") or {}).get(case)
        bases = [x for x in (b1, b2) if x]
        if not bases or not m:
            out[key], out["drift_" + key] = None, None
            continue
        ref = sum(bases) / len(bases)
        out[key] = round((m - ref) / ref * 100.0, 1)
        out["drift_" + key] = round(abs(b1 - b2) / ref * 100.0, 1) if len(bases) == 2 else 0.0
    return out


def decide(d, workload):
    """(on: bool, reason: str).  d = deltas(); workload in WORKLOADS.  MTP stays off on anything unclear."""
    need = {"editing": ("edit",), "long": ("long",), "mixed": ("edit", "long")}.get(workload)
    if need is None:
        return False, f"unknown workload {workload!r}: MTP stays off"
    for k in need:
        if d.get(k) is None:
            return False, f"INCONCLUSIVE: no {k} number: MTP stays off"
        if (d.get("drift_" + k) or 0.0) > DRIFT_BAR:
            return False, f"INCONCLUSIVE: the two bases differ by {d['drift_' + k]:.1f}% on {k} (> {DRIFT_BAR:.0f}%): MTP stays off, run again on a quiet computer"
    if workload == "editing":
        on = d["edit"] >= GAIN_BAR
        why = f"edit {d['edit']:+.1f}% (bar {GAIN_BAR:+.0f}%)"
    elif workload == "long":
        on = d["long"] >= GAIN_BAR
        why = f"long decode {d['long']:+.1f}% (bar {GAIN_BAR:+.0f}%)"
    else:
        on = d["long"] >= GAIN_BAR and d["edit"] >= LOSS_BAR
        why = f"long decode {d['long']:+.1f}% (bar {GAIN_BAR:+.0f}%), edit {d['edit']:+.1f}% (floor {LOSS_BAR:+.0f}%)"
    return on, ("MTP ON: " if on else "MTP stays off: ") + why


def apply_choice(config_path, on, reason=""):
    """Write the choice into the RUN CONFIG: the `drafting` key and the --lookup-max-t argument.  Engine defaults and shipped presets are never touched.
    Returns the changed config.  off = drafting "auto" and the --lookup-max-t 12 pair removed only when it is exactly the one this probe adds."""
    p = Path(config_path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    args = [str(x) for x in (cfg.get("args") or [])]
    i = next((j for j, x in enumerate(args) if x == LOOKUP[0]), None)
    if on:
        cfg["drafting"] = "mtp"
        if i is None:
            args += list(LOOKUP)
        else:
            args[i + 1] = LOOKUP[1] if i + 1 < len(args) else LOOKUP[1]
    else:
        cfg["drafting"] = "auto"
        if i is not None and i + 1 < len(args) and args[i + 1] == LOOKUP[1]:
            del args[i:i + 2]
    cfg["args"] = args
    cfg["drafter_probe"] = {"on": bool(on), "reason": reason}
    p.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return cfg


def ask_workload(input_fn=input, say=print):
    say("What do you mostly use it for?\n  1) mostly editing code\n  2) mostly long documents\n  3) mixed (both)")
    while True:
        a = input_fn("choose 1 / 2 / 3 [3]: ").strip().lower() or "3"
        if a in ("1", "editing", "e"):
            return "editing"
        if a in ("2", "long", "l"):
            return "long"
        if a in ("3", "mixed", "m"):
            return "mixed"


# ------------------------------------------------------------------------------------------------ the run
def run_abtest(spec_path, out_path, port, max_minutes, runner=subprocess.run):
    cmd = [sys.executable, str(ABTEST), str(spec_path), "--tier", "screen", "--reps", "1", "--out", str(out_path), "--port", str(port)]
    r = runner(cmd, timeout=max_minutes * 60)
    return getattr(r, "returncode", 0)


def read_records(path):
    recs = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("{"):
                recs.append(json.loads(line))
    except OSError:
        pass
    return recs


def probe(config_path, long_case=None, port=8080, max_minutes=15, workdir=None, runner=subprocess.run):
    """Run the three-start screen; returns (means, deltas, long_case).  Raises RuntimeError when abtest fails or yields no rows."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    long_case = long_case or pick_long_case(max_context_of(cfg))
    work = Path(workdir or tempfile.mkdtemp(prefix="drafter-probe-"))
    work.mkdir(parents=True, exist_ok=True)
    spec = work / "probe-spec.json"
    out = work / "probe.jsonl"
    spec.write_text(json.dumps(build_spec(Path(config_path).resolve(), long_case), indent=1), encoding="utf-8")
    try:
        rc = run_abtest(spec, out, port, max_minutes, runner)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"the probe did not finish in {max_minutes} minutes: nothing changed")
    means = per_case(read_records(out))
    if rc not in (0, None) and not means:
        raise RuntimeError(f"abtest exited {rc} and wrote no numbers: nothing changed (log in {work})")
    return means, deltas(means, long_case), long_case


def main(argv=None):
    ap = argparse.ArgumentParser(description="coarse test: does the MTP drafter help on this computer? (docstring: the decision table)")
    ap.add_argument("--config", help="the run config to test (and to change with --apply)")
    ap.add_argument("--workload", choices=WORKLOADS, help="skip the question")
    ap.add_argument("--long-case", choices=LONG_CASES, help="default: the biggest that fits the config's --max-context")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-minutes", type=int, default=15)
    ap.add_argument("--apply", action="store_true", help="write the choice into the run config (never into the engine)")
    ap.add_argument("--decide", metavar="edit=X,long=Y", help="apply the rule to numbers you give; no engine is started")
    a = ap.parse_args(argv)

    if a.decide:
        d = {"drift_edit": 0.0, "drift_long": 0.0}
        for kv in a.decide.split(","):
            k, v = kv.split("=")
            d[k.strip()] = float(v)
        on, why = decide(d, a.workload or "mixed")
        print(("MTP ON" if on else "MTP OFF") + " - " + why)
        return 0
    if not a.config:
        ap.error("--config is needed (or --decide)")
    workload = a.workload or (ask_workload() if sys.stdin.isatty() else "mixed")
    print("drafter probe: 3 engine starts, about 10-15 minutes; a COARSE test (one start per arm).", flush=True)
    try:
        means, d, long_case = probe(a.config, a.long_case, a.port, a.max_minutes)
    except RuntimeError as e:
        print(f"drafter probe: {e}")
        return 1
    print("decode tok/s per case (base / plus-mtp / base-late): " + json.dumps(means))
    print(f"deltas of plus-mtp against the bases: edit {d['edit']}%, {long_case} {d['long']}%; base drift edit {d['drift_edit']}%, long {d['drift_long']}%")
    on, why = decide(d, workload)
    print(f"workload {workload}: {why}")
    if a.apply:
        apply_choice(a.config, on, f"{workload}; {why}; edit {d['edit']}%, {long_case} {d['long']}%")
        print(f"written into {a.config}: drafting {'mtp + --lookup-max-t 12' if on else 'auto'} (engine defaults untouched)")
    else:
        print("nothing written (add --apply)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
