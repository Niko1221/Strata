#!/usr/bin/env python3
"""Read Strata bench results.json files and print one row per run.

Every cell comes out of the file: nothing here is typed by hand, so the tables in
docs/bench-results/ and the figures in docs/images/ can be rebuilt from the raw runs.

  tools/thor/summarize_context_sweep.py docs/bench-results/2026-12-06-.../*
  tools/thor/summarize_context_sweep.py --markdown docs/bench-results/2026-12-06-.../*
"""
import argparse
import json
import pathlib
import sys

CASES = ("short", "prompt-4k", "prompt-16k")


def rows(folder):
    """One row per results.json found under folder (bench writes one per run)."""
    folder = pathlib.Path(folder)
    for path in sorted(folder.glob("**/results.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            print(f"unreadable {path}: {exc}", file=sys.stderr)
            continue
        run = data.get("run") or {}
        if not run.get("id"):
            continue  # a summary or a fragment, not a run record
        conf = data.get("configuration") or {}
        cell = {}
        for s in data.get("summaries") or []:
            if s.get("concurrency") not in (None, 1):
                continue  # the serial cells only; the four-at-once round is reported separately
            cell.setdefault(s.get("case_id"), {})[s.get("metric")] = s.get("median")
        quality = data.get("quality") or {}
        concurrent = [s for s in (data.get("summaries") or []) if (s.get("concurrency") or 1) > 1]
        yield {
            "folder": str(path.parent),
            "run": run.get("id"),
            "status": run.get("status"),
            "suite": (data.get("suite") or {}).get("id") or run.get("suite"),
            "model": (data.get("model") or {}).get("id"),
            "context": conf.get("context_tokens"),
            "slots": conf.get("server_capacity"),
            "short_decode": (cell.get("short") or {}).get("decode_tps"),
            "prompt_4k": (cell.get("prompt-4k") or {}).get("prompt_tps"),
            "decode_4k": (cell.get("prompt-4k") or {}).get("decode_tps"),
            "ttft_4k": (cell.get("prompt-4k") or {}).get("ttft_s"),
            "prompt_16k": (cell.get("prompt-16k") or {}).get("prompt_tps"),
            "decode_16k": (cell.get("prompt-16k") or {}).get("decode_tps"),
            "ttft_16k": (cell.get("prompt-16k") or {}).get("ttft_s"),
            "ttft_short": (cell.get("short") or {}).get("ttft_s"),
            "lo": {k: (cell.get(c) or {}).get("min") for k, c in
                   (("ttft_16k", "prompt-16k"), ("decode_16k", "prompt-16k"),
                    ("ttft_4k", "prompt-4k"), ("decode_4k", "prompt-4k"))},
            "hi": {k: (cell.get(c) or {}).get("max") for k, c in
                   (("ttft_16k", "prompt-16k"), ("decode_16k", "prompt-16k"),
                    ("ttft_4k", "prompt-4k"), ("decode_4k", "prompt-4k"))},
            "sanity": f"{quality.get('passed')}/{quality.get('total')}" if quality.get("total") else None,
            "at_once": max((s.get("median") or 0 for s in concurrent if s.get("metric") == "decode_tps"), default=None),
            "source": pathlib.Path(r_dir).parent.name if (r_dir := str(path)) else None,
        }



def serving_rows(folder):
    """serving-smoke runs: one serial round and one round of N requests at once.

    The phase summary carries latencies but not a rate, so the rate is computed the same way the
    bench tool prints it: completion tokens of the successful requests over the phase duration.
    """
    folder = pathlib.Path(folder)
    for path in sorted(folder.glob("**/results.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("kind") != "strata.serving.benchmark":
            continue
        conf = data.get("configuration") or {}
        rates = {}
        for phase in data.get("phases") or []:
            reqs = [r for r in (phase.get("requests") or []) if r.get("ok")]
            dur = phase.get("duration_s") or 0
            tokens = sum(r.get("completion_tokens") or 0 for r in reqs)
            if dur and tokens:
                rates[phase.get("kind")] = {
                    "tps": tokens / dur,
                    "per_request": tokens / dur / max(1, len(reqs)),
                    "ttft": (phase.get("summary") or {}).get("p50_ttft_s"),
                    "workers": phase.get("client_workers"),
                }
        yield {
            "run": data.get("run_id"),
            "model": data.get("model_id"),
            "context": conf.get("context_tokens"),
            "slots": conf.get("server_capacity"),
            "successful": data.get("successful"),
            "serial": rates.get("serial", {}).get("tps"),
            "serial_ttft": rates.get("serial", {}).get("ttft"),
            "at_once": rates.get("mixed", {}).get("tps"),
            "per_request": rates.get("mixed", {}).get("per_request"),
            "at_once_ttft": rates.get("mixed", {}).get("ttft"),
            "workers": rates.get("mixed", {}).get("workers"),
        }


def serving_table(folders):
    out = []
    for folder in folders:
        for r in serving_rows(folder):
            out.append((
                r["model"] or "-", f'{r["context"] // 1024}K' if r["context"] else "-",
                r["slots"] or "-",
                fmt(r["serial"], ".1f"), fmt(r["serial_ttft"], ".2f"),
                f'{r["workers"]}x' if r["workers"] else "-",
                fmt(r["at_once"], ".1f"), fmt(r["per_request"], ".1f"), fmt(r["at_once_ttft"], ".2f"),
                "ok" if r["successful"] else "incomplete", (r["run"] or "")[:12],
            ))
    header = ("model", "ctx", "slots", "serial tok/s", "TTFT serial", "at once", "total tok/s",
              "each tok/s", "TTFT at once", "run", "id")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in out:
        print("| " + " | ".join(str(c) for c in row) + " |")
    return len(out)


def fmt(value, spec=".1f"):
    return "-" if value in (None, 0) else format(value, spec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--markdown", action="store_true", help="emit a markdown table instead of a text grid")
    ap.add_argument("--serving", action="store_true", help="read the serving-smoke runs (serial round and N at once) instead")
    args = ap.parse_args(argv)
    if args.serving:
        n = serving_table(args.folders)
        print(f"\n{n} serving runs read", file=sys.stderr)
        return 0
    collected = []
    for folder in args.folders:
        collected.extend(rows(folder))
    header = ("model", "ctx", "slots", "prompt 4K", "decode 4K", "TTFT 4K", "prompt 16K", "decode 16K",
              "TTFT 16K", "sanity", "status", "run", "run record in")
    out = []
    for r in collected:
        out.append((
            r["model"] or pathlib.Path(r["folder"]).name,
            f'{r["context"] // 1024}K' if r["context"] else "-",
            r["slots"] or "-",
            fmt(r["prompt_4k"], ",.0f"), fmt(r["decode_4k"], ".1f"), fmt(r["ttft_4k"], ".2f"),
            fmt(r["prompt_16k"], ",.0f"), fmt(r["decode_16k"], ".1f"), fmt(r["ttft_16k"], ".2f"),
            r["sanity"] or "-", r["status"] or "-", (r["run"] or "")[:8], r["source"] or "-",
        ))
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in out:
            print("| " + " | ".join(str(c) for c in row) + " |")
    else:
        widths = [max(len(str(h)), *(len(str(r[i])) for r in out)) if out else len(h) for i, h in enumerate(header)]
        print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
        for row in out:
            print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f"\n{len(collected)} runs read", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
