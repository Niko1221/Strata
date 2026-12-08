#!/usr/bin/env python3
"""Turn the acceleration campaign (manifest.json + per-arm results.json + engine logs)
into the complete table and a machine-readable summary for the figure script.

Reads  : <out>/manifest.json, <out>/arms/<arm>/results.json, <out>/logs/<arm>.engine.log
Writes : <out>/summary.json, <out>/table.md
"""
import json
import os
import re
import sys

MARK = {
    "q4": [r"MTP: weights", r"for the MTP drafter"],
    "iq": [r"draft layer loaded", r"DFlash2", r"\[DF2"],
    "q36": [r"draft layer loaded", r"suffix", r"MTP"],
    "ink": [r"\[InkDFlash2\]"],
    "hy4": [r"dfly", r"DFly"],
}


def fam(arm_id):
    for k in MARK:
        if arm_id.startswith(k + "_") or arm_id.startswith("q4_") and k == "q4":
            return k
    return "q4"


def evidence(log_path, arm_id):
    if not os.path.exists(log_path):
        return ""
    hits = []
    for pat in MARK[fam(arm_id)]:
        for line in open(log_path, errors="replace"):
            if re.search(pat, line, re.I):
                hits.append(line.strip()[:150])
                break
    return " | ".join(hits[:3])


def smoke_rows(path):
    d = json.load(open(path))
    out = {}
    for ph in d.get("phases") or []:
        s = ph.get("summary") or {}
        if ph.get("kind") == "serial":
            out["serial_tok_s"] = s.get("output_tok_s")
            out["serial_ttft_s"] = s.get("p50_ttft_s")
        elif ph.get("kind") == "mixed":
            out["concurrent_tok_s"] = s.get("output_tok_s")
            out["concurrent_ttft_s"] = s.get("p50_ttft_s")
    return out


def std_rows(path):
    d = json.load(open(path))
    out = {}
    for s in d.get("summaries") or []:
        if s.get("phase") != "performance" or s.get("concurrency") != 1:
            continue
        cell, metric = s.get("case_id"), s.get("metric")
        if metric in ("prompt_tps", "decode_tps", "ttft_s"):
            out[f"{cell}_{metric}"] = round(s.get("median") or 0, 2)
    sanity = d.get("sanity") or d.get("sanity_checks") or []
    if isinstance(sanity, list) and sanity:
        out["sanity"] = f"{sum(1 for x in sanity if x.get('ok'))}/{len(sanity)}"
    reqs = d.get("requests") or []
    if reqs:
        out["truncated"] = sum(1 for r in reqs if r.get("status") == "truncated")
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        "/home/sedanrobot2/strata-thor-work/docs/bench-results/"
        "2026-12-08-community-jetson-thor-sm110-accel")
    man = json.load(open(os.path.join(out, "manifest.json")))
    rows = []
    lp_rows = []
    for rec in man:
        arm, tag = rec["arm_id"], rec.get("tag", "")
        stage = tag.split(":")[0] if ":" in tag else "?"
        leaf = arm + ("-std" if stage == "B" else "")
        res = os.path.join(out, "arms", leaf, "results.json")
        row = dict(arm=arm, stage=stage, model=rec.get("model"), spec=rec.get("spec"),
                   status=rec.get("status"), engine_args=" ".join(rec.get("engine_args") or []),
                   env_extra=rec.get("env_extra") or {},
                   log_evidence=evidence(os.path.join(out, "logs", f"{arm}.engine.log"), arm))
        if os.path.exists(res):
            try:
                row.update(smoke_rows(res) if stage == "A" else std_rows(res))
            except Exception as exc:
                row["parse_error"] = str(exc)
        rows.append(row)

    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    # ---- stage C: the long-input arms (each is one long_prompt_sweep JSON)
    lpdir = os.path.join(out, "longprompt")
    lpman = os.path.join(lpdir, "manifest.json")
    if os.path.exists(lpman):
        for rec in json.load(open(lpman)):
            arm = rec["arm_id"]
            jf = os.path.join(lpdir, f"{arm}.json")
            if not os.path.exists(jf):
                lp_rows.append(dict(arm=arm, status=rec.get("status"), cells=[]))
                continue
            d = json.load(open(jf))
            lp_rows.append(dict(arm=arm, model=rec.get("model"), spec=rec.get("spec"),
                                status=rec.get("status"), ctx=(d.get("cells") or [{}])[0].get("target_tokens"),
                                cells=d.get("cells") or []))
        with open(os.path.join(out, "summary-longprompt.json"), "w") as fh:
            json.dump(lp_rows, fh, indent=1)

    # ---- markdown: one table per stage, models grouped, ratio vs that model's first 'off' arm
    def fmt(v, nd=1):
        return "-" if v is None else f"{v:.{nd}f}"

    lines = []
    for stage, title in (("A", "serving-smoke (context 32K, 4 slots)"),
                         ("B", "standard-v1 (context 32K, 4 slots)")):
        sel = [r for r in rows if r["stage"] == stage]
        if not sel:
            continue
        lines.append(f"### {title}\n")
        if stage == "A":
            lines.append("| arm | model | what is on | serial tok/s | 4-up tok/s | 4-up TTFT s | engine log says |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
            for r in sel:
                lines.append(f"| `{r['arm']}` | {r['model']} | {r['spec']} | "
                             f"{fmt(r.get('serial_tok_s'),1)} | {fmt(r.get('concurrent_tok_s'),1)} | "
                             f"{fmt(r.get('concurrent_ttft_s'),2)} | {r['log_evidence'][:70] or '-'} |")
        else:
            lines.append("| arm | model | what is on | 4K prompt | 4K decode | 4K TTFT | 16K prompt | 16K decode | 16K TTFT |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in sel:
                lines.append(f"| `{r['arm']}` | {r['model']} | {r['spec']} | "
                             f"{fmt(r.get('prompt-4k_prompt_tps'),0)} | {fmt(r.get('prompt-4k_decode_tps'),1)} | "
                             f"{fmt(r.get('prompt-4k_ttft_s'),2)} | {fmt(r.get('prompt-16k_prompt_tps'),0)} | "
                             f"{fmt(r.get('prompt-16k_decode_tps'),1)} | {fmt(r.get('prompt-16k_ttft_s'),2)} |")
        lines.append("")
    if lp_rows:
        lines.append("### long inputs, one slot (the acceleration measured against a real long prompt)\n")
        lines.append("| arm | model | what is on | prompt tokens | TTFT s | prompt tok/s | decode tok/s |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        for r in lp_rows:
            for c in r.get("cells") or []:
                lines.append(f"| `{r['arm']}` | {r.get('model','')} | {r.get('spec','')} | "
                             f"{c.get('prompt_tokens_median') or '-'} | {fmt(c.get('ttft_s_median'),1)} | "
                             f"{fmt(c.get('prompt_tps_median'),0)} | {fmt(c.get('decode_tps_median'),1)} |")
            if not (r.get("cells") or []):
                lines.append(f"| `{r['arm']}` | {r.get('model','')} | {r.get('spec','')} | "
                             f"not run ({r.get('status')}) | - | - | - |")
        lines.append("")
    with open(os.path.join(out, "table.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {os.path.join(out,'summary.json')} and {os.path.join(out,'table.md')} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
