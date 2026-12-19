"""Turns run.json into report.html (charts), README.md (community format) and CSV files; compares runs."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from . import charts

STYLE = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--grid:#e6e6e6;--good:#008a17;--bad:#c62828;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;
--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--good:#0aac23;
--bad:#eb6263;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);min-height:100vh;padding:24px 32px;box-sizing:border-box}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid var(--grid);padding-bottom:4px}
h3{font-size:14px;margin:16px 0 4px;color:var(--text-secondary);font-weight:600}
.sub{color:var(--text-secondary)}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.tile{background:var(--surface-2);border-radius:8px;padding:10px 14px;min-width:150px}
.tile b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.tile span{color:var(--text-secondary);font-size:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px 28px}
svg{width:100%;height:auto;max-width:720px;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}svg .label{font-size:12px}
svg .grid{stroke:var(--grid);stroke-width:1}svg .axis{stroke:var(--text-secondary);stroke-width:1}
svg .mark{stroke:var(--text-secondary);stroke-dasharray:3 3;stroke-width:1}svg .marklabel{font-size:10px}
svg .dot{stroke:var(--surface-1);stroke-width:2}svg .hit{fill:transparent;cursor:crosshair}
svg .bar{stroke:var(--surface-1);stroke-width:1}svg .val{fill:var(--text-primary);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin:4px 0}
.key i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--grid);padding:3px 10px;text-align:left;vertical-align:top}
th{color:var(--text-secondary);font-weight:600}
.pass{color:var(--good);font-weight:600}.fail{color:var(--bad);font-weight:600}
details{margin:8px 0}summary{cursor:pointer;color:var(--text-secondary)}
#tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);padding:4px 8px;
border-radius:4px;font-size:12px;display:none;z-index:9}
pre{white-space:pre-wrap;font-size:12px;background:var(--surface-2);padding:8px;border-radius:6px}
.empty{color:var(--text-secondary)}
"""
SCRIPT = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');
if(!t){tip.style.display='none';return}tip.textContent=t.dataset.tip;tip.style.display='block';
tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px'});
"""


def e(v) -> str:
    return html.escape("" if v is None else str(v))


def page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{e(title)}</title><style>{STYLE}</style></head>'
            f'<body><div class="viz-root">{body}</div><div id="tip"></div><script>{SCRIPT}</script></body></html>')


def table(headers: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{e(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c if isinstance(c, Markup) else e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


class Markup(str):
    pass


def verdict(p) -> Markup:
    if p is None:
        return Markup('<span class="sub">skipped</span>')
    return Markup('<span class="pass">PASS</span>' if p else '<span class="fail">FAIL</span>')


def ctx_label(v) -> str:
    v = int(v)
    return f"{v // 1024}K" if v >= 1024 and v % 1024 == 0 else f"{v:,}"


# ------------------------------------------------------------------------------------------------ facts
def telemetry_stats(run: dict) -> dict:
    gpu = (run.get("telemetry") or {}).get("gpu") or []
    stats = {}
    for row in gpu:
        g = stats.setdefault(row["gpu"], {"peak_mem": 0, "peak_power": 0, "peak_temp": 0, "max_gen": 0,
                                          "max_width": 0, "util": []})
        g["peak_mem"] = max(g["peak_mem"], row.get("mem_used") or 0)
        g["mem_total"] = row.get("mem_total")
        g["peak_power"] = max(g["peak_power"], row.get("power") or 0)
        g["peak_temp"] = max(g["peak_temp"], row.get("temp") or 0)
        g["max_gen"] = max(g["max_gen"], row.get("pcie_gen") or 0)
        g["max_width"] = max(g["max_width"], row.get("pcie_width") or 0)
        if row.get("util") is not None:
            g["util"].append(row["util"])
    for g in stats.values():
        u = g.pop("util")
        g["mean_util"] = round(sum(u) / len(u), 1) if u else None
    return stats


def headline(run: dict) -> dict:
    s = run.get("suites", {})
    h = {}
    sp = (s.get("speed") or {}).get("summary") or []
    if sp:
        h["decode_short"] = sp[0].get("decode_tps")
        h["ttft_short"] = sp[0].get("ttft_s")
        h["prefill_long"] = sp[-1].get("prefill_tps")
        h["long_ctx"] = sp[-1].get("prompt_tokens") or sp[-1].get("target")
    cc = (s.get("concurrency") or {}).get("summary") or []
    if cc:
        best = max(cc, key=lambda r: r.get("aggregate_tps") or 0)
        h["peak_aggregate"], h["peak_at"] = best.get("aggregate_tps"), best.get("concurrency")
    cap = (s.get("capability") or {}).get("score")
    if cap:
        h["capability"] = f"{cap['passed']}/{cap['total']}"
    nd = (s.get("needle") or {}).get("score")
    if nd:
        h["needle"] = f"{nd['passed']}/{nd['total']}"
    ts = telemetry_stats(run)
    if ts:
        h["peak_vram_gib"] = round(sum(g["peak_mem"] for g in ts.values()) / 1024, 1)
        h["peak_power_w"] = round(sum(g["peak_power"] for g in ts.values()))
    return h


def hardware_rows(run: dict) -> list[list]:
    hw = run.get("hardware") or {}
    ts = telemetry_stats(run)
    rows = []
    for g in hw.get("gpu_list", []):
        t = ts.get(g["index"], {})
        link = f"gen {g['pcie_gen_max']} x{g['pcie_width_max']} max"
        if t.get("max_width"):
            link += f"; gen {int(t['max_gen'])} x{int(t['max_width'])} seen under load"
        rows.append([f"GPU {g['index']}", f"{g['name']}, {g['memory_total']}, power limit {g['power_limit']}, {link}"])
    for key, name in (("cpu", "CPU"), ("cores", "Threads"), ("board", "Board"), ("os", "OS"), ("kernel", "Kernel"),
                      ("cuda", "Driver CUDA"), ("disk", "Disks"), ("vllm", "vLLM"), ("strata", "Strata")):
        if hw.get(key):
            rows.append([name, hw[key]])
    if hw.get("gpu_list"):
        rows.append(["NVIDIA driver", hw["gpu_list"][0]["driver"]])
    if hw.get("ram_gib"):
        rows.append(["RAM", f"{hw['ram_gib']} GiB"])
    return rows


# ------------------------------------------------------------------------------------------------ one run
def html_report(run: dict) -> str:
    s = run.get("suites", {})
    model = (run.get("model") or {}).get("id") or "unknown model"
    h = headline(run)
    out = [f"<h1>{e(run.get('label'))}</h1><div class='sub'>{e(model)} · server <b>{e(run['server']['name'])}</b> "
           f"({e(run['server'].get('engine'))}) · {e(run.get('started_utc'))} → {e(run.get('finished_utc'))} UTC · "
           f"RigBench {e(run.get('tool_version'))}</div>"]
    tiles = [("decode_short", "decode tok/s, short prompt"), ("ttft_short", "first token, short prompt (s)"),
             ("prefill_long", f"prefill tok/s at {h.get('long_ctx', '')} tokens"),
             ("peak_aggregate", f"total tok/s at {h.get('peak_at', '')} parallel"), ("capability", "capability tests"),
             ("needle", "long-context recall"), ("peak_vram_gib", "peak VRAM, all GPUs (GiB)"),
             ("peak_power_w", "peak GPU power, sum (W)")]
    out.append("<div class='tiles'>" + "".join(f"<div class='tile'><b>{e(charts.fmt(h[k]) if not isinstance(h[k], str) else h[k])}"
                                               f"</b><span>{e(lab)}</span></div>" for k, lab in tiles if h.get(k) is not None) + "</div>")
    if run.get("errors"):
        out.append("<h3>Errors</h3><pre>" + e("\n".join(run["errors"])) + "</pre>")
    out.append("<h2>Machine</h2>" + table(["", ""], hardware_rows(run)))
    if run.get("machine_description"):
        out.append(f"<p class='sub'>{e(run['machine_description'])}</p>")
    cmd = run["server"].get("start_command")
    if cmd:
        out.append(f"<p class='sub'>Server command: <code>{e(cmd)}</code></p>")

    sp = (s.get("speed") or {}).get("summary") or []
    if sp:
        st = s["speed"]["settings"]
        out.append(f"<h2>Speed by prompt length</h2><p class='sub'>Median of {st['repeats']} runs, "
                   f"{st['gen_tokens']} new tokens, temperature 0, a unique first line so no cache is reused. "
                   "Prefill tok/s = prompt tokens ÷ time to first token (includes request overhead).</p>")
        x = [(r["prompt_tokens"] or r["target"]) for r in sp]
        out.append("<div class='grid2'><div><h3>Decode speed</h3>" +
                   charts.line({"decode": list(zip(x, [r["decode_tps"] for r in sp]))}, "prompt tokens", "tokens/s",
                               logx=True, unit=" tok/s", xfmt=ctx_label) + "</div>")
        out.append("<div><h3>Prefill speed</h3>" +
                   charts.line({"prefill": list(zip(x, [r["prefill_tps"] for r in sp]))}, "prompt tokens", "tokens/s",
                               logx=True, unit=" tok/s", xfmt=ctx_label) + "</div>")
        out.append("<div><h3>Time to first token</h3>" +
                   charts.line({"TTFT": list(zip(x, [r["ttft_s"] for r in sp]))}, "prompt tokens", "seconds",
                               logx=True, unit=" s", xfmt=ctx_label) + "</div></div>")
        out.append("<details><summary>Table</summary>" + table(
            ["target", "prompt tokens", "TTFT s", "prefill tok/s", "decode tok/s", "new tokens", "runs"],
            [[r["target"], r["prompt_tokens"], r["ttft_s"], r["prefill_tps"], r["decode_tps"], r["completion_tokens"],
              r["n"]] for r in sp]) + "</details>")

    cc = (s.get("concurrency") or {}).get("summary") or []
    if cc:
        st = s["concurrency"]["settings"]
        out.append(f"<h2>Parallel requests</h2><p class='sub'>Each request: about {st['prompt_tokens']} prompt tokens, "
                   f"{st['gen_tokens']} new tokens, all sent at once.</p>")
        x = [r["concurrency"] for r in cc]
        out.append("<div class='grid2'><div><h3>Throughput</h3>" + charts.line(
            {"total": list(zip(x, [r["aggregate_tps"] for r in cc])),
             "per request": list(zip(x, [r["per_request_tps"] for r in cc]))},
            "parallel requests", "tokens/s", logx=True, unit=" tok/s") + "</div>")
        out.append("<div><h3>Time to first token</h3>" + charts.line(
            {"p50": list(zip(x, [r["ttft_p50"] for r in cc])), "p95": list(zip(x, [r["ttft_p95"] for r in cc]))},
            "parallel requests", "seconds", logx=True, unit=" s") + "</div></div>")
        out.append("<details><summary>Table</summary>" + table(
            ["parallel", "ok", "failed", "wall s", "total tok/s", "tok/s each", "TTFT p50", "TTFT p95"],
            [[r["concurrency"], r["ok"], r["failed"], r["wall_s"], r["aggregate_tps"], r["per_request_tps"],
              r["ttft_p50"], r["ttft_p95"]] for r in cc]) + "</details>")

    nd = s.get("needle")
    if nd and nd.get("requests"):
        lengths = sorted({r["target"] for r in nd["requests"]})
        depths = sorted({r["depth"] for r in nd["requests"]})
        grid = {(r["target"], r["depth"]): r["passed"] for r in nd["requests"]}
        out.append(f"<h2>Long-context recall</h2><p class='sub'>A six-digit passcode hidden at a depth of the "
                   f"prompt. {nd['score']['passed']} of {nd['score']['total']} found.</p>")
        out.append(table(["prompt"] + [f"{int(d * 100)}% deep" for d in depths],
                         [[ctx_label(n)] + [verdict(grid.get((n, d))) for d in depths] for n in lengths]))

    cap = s.get("capability")
    if cap and cap.get("results"):
        cats = cap["categories"]
        names = list(cats)
        out.append(f"<h2>Capability</h2><p class='sub'>{cap['score']['passed']} of {cap['score']['total']} passed. "
                   "Every answer is graded by a fixed rule (exact numbers, parsed JSON, the tool call, running the "
                   "code), not by another model. Up to " + e(cap['settings']['max_tokens']) + " new tokens each.</p>")
        out.append(charts.bars(names, {"pass rate": [round(100 * cats[c]["passed"] / cats[c]["total"]) for c in names]},
                               "% passed", unit="%", ymax=100))
        out.append("<details><summary>Every test</summary>" + table(
            ["test", "area", "result", "time s", "tokens", "answer (end)", "note"],
            [[r["id"], r["cat"], verdict(r["passed"]), r.get("total"), r.get("completion_tokens"),
              (json.dumps(r["tool_calls"]) if r.get("tool_calls") else (r.get("answer") or ""))[-160:],
              r.get("note", "")] for r in cap["results"]]) + "</details>")

    std = s.get("standard")
    if std:
        out.append("<h2>Strata standard benchmark</h2>")
        if std.get("results"):
            out.append("<p class='sub'>results.json from <code>strata bench run</code> is saved as "
                       "<code>strata-standard-results.json</code> next to this report.</p>")
        out.append("<pre>" + e(std.get("error") or "") + "\n" + e(std.get("log_tail", "")[-1500:]) + "</pre>")

    tel = run.get("telemetry") or {}
    if tel.get("gpu"):
        marks = [m for m in tel.get("marks", []) if m["label"] != "end"]
        ids = sorted({r["gpu"] for r in tel["gpu"]})
        out.append("<h2>GPU telemetry</h2><p class='sub'>nvidia-smi on the server, once a second. Dashed lines "
                   "mark where each test began.</p><div class='grid2'>")
        for key, title, unit in (("util", "Utilization", "%"), ("mem_used", "Memory used", "MiB"),
                                 ("power", "Power", "W"), ("temp", "Temperature", "°C")):
            series = {f"GPU {g}": [(r["t"], r.get(key)) for r in tel["gpu"] if r["gpu"] == g] for g in ids}
            out.append(f"<div><h3>{title}</h3>" + charts.line(series, "seconds", unit, unit=" " + unit, marks=marks,
                                                             dots=False, ymax=100 if unit == "%" else None) + "</div>")
        out.append("</div>")
        ts = telemetry_stats(run)
        out.append(table(["GPU", "peak memory MiB", "mean util %", "peak power W", "peak temp °C", "PCIe seen"],
                         [[g, v["peak_mem"], v["mean_util"], round(v["peak_power"]), v["peak_temp"],
                           f"gen {int(v['max_gen'])} x{int(v['max_width'])}"] for g, v in ts.items()]))
    if tel.get("host"):
        marks = [m for m in tel.get("marks", []) if m["label"] != "end"]
        out.append("<div class='grid2'><div><h3>Server CPU busy</h3>" + charts.line(
            {"CPU": [(r["t"], r["cpu_busy"]) for r in tel["host"]]}, "seconds", "%", unit=" %", marks=marks,
            dots=False, ymax=100) + "</div><div><h3>Disk reads (expert streaming shows here)</h3>" + charts.line(
            {"read": [(r["t"], r["disk_read_mib_s"]) for r in tel["host"]]}, "seconds", "MiB/s", unit=" MiB/s",
            marks=marks, dots=False) + "</div></div>")
    return page(f"{run.get('label')} — RigBench", "".join(out))


def markdown(run: dict) -> str:
    s, h = run.get("suites", {}), headline(run)
    model = (run.get("model") or {}).get("id") or "unknown model"
    lines = [f"# {run.get('label')}: {model}", "",
             f"Measured with RigBench {run.get('tool_version')} from {run.get('started_utc')} to "
             f"{run.get('finished_utc')} UTC. Server `{run['server']['name']}` ({run['server'].get('engine')}).", "",
             "## Machine", "", "| | |", "|---|---|"]
    lines += [f"| {a} | {str(b).replace(chr(10), '; ')} |" for a, b in hardware_rows(run)]
    if run["server"].get("start_command"):
        lines += ["", f"Server command: `{run['server']['start_command']}`"]
    sp = (s.get("speed") or {}).get("summary") or []
    if sp:
        st = s["speed"]["settings"]
        lines += ["", "## Speed by prompt length", "",
                  f"Median of {st['repeats']} runs, {st['gen_tokens']} new tokens, temperature 0, no cache reuse.", "",
                  "| prompt tokens | first token s | prefill tok/s | decode tok/s |", "|---:|---:|---:|---:|"]
        lines += [f"| {r['prompt_tokens'] or r['target']} | {r['ttft_s']} | {r['prefill_tps']} | {r['decode_tps']} |"
                  for r in sp]
    cc = (s.get("concurrency") or {}).get("summary") or []
    if cc:
        lines += ["", "## Parallel requests", "", "| parallel | total tok/s | tok/s each | TTFT p50 s | TTFT p95 s | failed |",
                  "|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['concurrency']} | {r['aggregate_tps']} | {r['per_request_tps']} | {r['ttft_p50']} | "
                  f"{r['ttft_p95']} | {r['failed']} |" for r in cc]
    if h.get("needle"):
        lines += ["", f"## Long-context recall: {h['needle']} found"]
    cap = s.get("capability")
    if cap:
        lines += ["", f"## Capability: {h.get('capability')} passed", "", "| area | passed |", "|---|---:|"]
        lines += [f"| {c} | {v['passed']}/{v['total']} |" for c, v in cap["categories"].items()]
    ts = telemetry_stats(run)
    if ts:
        lines += ["", "## GPUs during the run", "", "| GPU | peak MiB | mean util % | peak W | PCIe seen |",
                  "|---|---:|---:|---:|---|"]
        lines += [f"| {g} | {v['peak_mem']:.0f} | {v['mean_util']} | {v['peak_power']:.0f} | "
                  f"gen {int(v['max_gen'])} x{int(v['max_width'])} |" for g, v in ts.items()]
    lines += ["", "Not tested: anything not listed above. Numbers are from one machine on one day.", ""]
    return "\n".join(lines)


def write(folder: Path) -> None:
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    (folder / "report.html").write_text(html_report(run), encoding="utf-8")
    (folder / "README.md").write_text(markdown(run), encoding="utf-8")
    std = (run.get("suites", {}).get("standard") or {}).get("results")
    if std:
        (folder / "strata-standard-results.json").write_text(json.dumps(std, indent=1), encoding="utf-8")
    rows = []
    for name, res in run.get("suites", {}).items():
        for r in res.get("requests") or res.get("results") or []:
            rows.append({"suite": name, **{k: v for k, v in r.items() if not isinstance(v, (list, dict))}})
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(folder / "requests.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    tel = run.get("telemetry") or {}
    if tel.get("gpu"):
        with open(folder / "gpu-telemetry.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(tel["gpu"][0]))
            w.writeheader()
            w.writerows(tel["gpu"])


# ------------------------------------------------------------------------------------------------ compare
def compare(folders: list[Path], out: Path) -> Path:
    runs = [json.loads((Path(f) / "run.json").read_text(encoding="utf-8")) for f in folders]
    names = []
    for r in runs:
        n = f"{r.get('label')} · {(r.get('model') or {}).get('id') or '?'}"
        while n in names:
            n += "'"
        names.append(n)
    body = [f"<h1>Comparison of {len(runs)} runs</h1>"]
    hl = [headline(r) for r in runs]
    body.append(table(["run", "decode tok/s (short)", "prefill tok/s (longest)", "peak total tok/s", "capability",
                       "recall", "peak VRAM GiB", "peak W"],
                      [[n, h.get("decode_short"), h.get("prefill_long"), h.get("peak_aggregate"), h.get("capability"),
                        h.get("needle"), h.get("peak_vram_gib"), h.get("peak_power_w")] for n, h in zip(names, hl)]))
    if len(runs) > 8:
        body.append("<p class='sub'>More than eight runs: charts show the first eight; the table has all.</p>")
    rn = list(zip(names, runs))[:8]
    body.append("<div class='grid2'>")
    for key, title, unit in (("decode_tps", "Decode speed", "tok/s"), ("prefill_tps", "Prefill speed", "tok/s"),
                             ("ttft_s", "Time to first token", "s")):
        series = {n: [((x["prompt_tokens"] or x["target"]), x[key]) for x in
                      ((r.get("suites", {}).get("speed") or {}).get("summary") or [])] for n, r in rn}
        body.append(f"<div><h3>{title}</h3>" + charts.line(series, "prompt tokens", unit, logx=True, unit=" " + unit,
                                                            xfmt=ctx_label) + "</div>")
    series = {n: [(x["concurrency"], x["aggregate_tps"]) for x in
                  ((r.get("suites", {}).get("concurrency") or {}).get("summary") or [])] for n, r in rn}
    body.append("<div><h3>Total throughput, parallel requests</h3>" +
                charts.line(series, "parallel requests", "tok/s", logx=True, unit=" tok/s") + "</div></div>")
    cats = sorted({c for _, r in rn for c in ((r.get("suites", {}).get("capability") or {}).get("categories") or {})})
    if cats:
        series = {}
        for n, r in rn:
            cc = (r.get("suites", {}).get("capability") or {}).get("categories") or {}
            series[n] = [round(100 * cc[c]["passed"] / cc[c]["total"]) if c in cc else None for c in cats]
        body.append("<h2>Capability by area</h2>" + charts.bars(cats, series, "% passed", unit="%", ymax=100))
    body.append("<h2>Runs</h2>" + table(["run", "folder", "started UTC"],
                                        [[n, str(f), r.get("started_utc")] for n, f, r in zip(names, folders, runs)]))
    out = Path(out)
    out.write_text(page("RigBench comparison", "".join(body)), encoding="utf-8")
    return out
