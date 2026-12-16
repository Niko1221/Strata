#!/usr/bin/env python3
"""Generate a single HTML report consolidating all agent benchmaxing outputs.

Reads results JSONL files, trend JSONL, baseline regression flags, and
statistical significance output, and produces one shareable HTML file with
tables, trend charts (CSS-only), regression flags, and quality scoring.

Usage:

    python3 dev/bench-agent-report.py \
        --live dev/agent-bench-live-1234-final/ \
        --dev dev/agent-bench-dev-0177-19184-final/ \
        --trend dev/bench-agent-trend.jsonl \
        --quality dev/agent-bench-dev-0177-19184-final/ \
        --stats dev/bench-agent-stats.json \
        --baseline-flags dev/bench-agent-baseline-flags.json \
        --out dev/bench-agent-report.html

The report is self-contained (CSS inlined) and can be opened in any browser or
attached to a CI artifact / PR comment.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any


def _load_quality_module():
    """Load bench-agent-quality.py as a module from the same directory."""
    mod_path = Path(__file__).resolve().parent / "bench-agent-quality.py"
    spec = importlib.util.spec_from_file_location("bench_agent_quality", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def load_json(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def expand_paths(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("results_*.jsonl")))
            expanded.extend(sorted(path.glob("results.jsonl")))
        elif path.is_file():
            expanded.append(path)
        else:
            print(f"warning: not found, skipping: {path}", file=sys.stderr)
    return expanded


def extract_metrics(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, list[float]]]:
    """Extract per-case metrics: {(case_id, mode): {tok_s: [...], latency_s: [...]}}."""
    out: dict[tuple[str, str], dict[str, list[float]]] = {}
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if not case_id or not mode or status != "completed":
            continue
        key = (case_id, mode)
        if key not in out:
            out[key] = {"tok_s": [], "latency_s": []}
        usage = result.get("usage") or {}
        ct = usage.get("completion_tokens", 0) or 0
        model_ms = sum(
            float(rnd.get("latency_ms", 0) or 0) for rnd in result.get("model_rounds") or []
        )
        if model_ms > 0 and ct > 0:
            out[key]["tok_s"].append(ct / (model_ms / 1000.0))
            out[key]["latency_s"].append(model_ms / 1000.0)
    return out


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def fmt_num(v: float | None, ndigits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{round(v, ndigits)}"


def html_escape(s: str) -> str:
    return escape(str(s), quote=True)


CSS = """
<style>
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         margin: 24px; line-height: 1.5; color: #24292e; }
  h1 { font-size: 24px; margin-bottom: 8px; }
  h2 { font-size: 18px; margin-top: 32px; margin-bottom: 12px; border-bottom: 1px solid #eaecef;
       padding-bottom: 4px; }
  h3 { font-size: 14px; margin-top: 20px; margin-bottom: 8px; color: #57606a; }
  p { margin: 8px 0; }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }
  th, td { border: 1px solid #d0d7de; padding: 6px 8px; text-align: left; }
  th { background: #f6f8fa; font-weight: 600; }
  tr:nth-child(even) { background: #f6f8fa; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 10px;
           font-size: 11px; font-weight: 600; }
  .badge-pass { background: #d4edda; color: #155724; }
  .badge-fail { background: #f8d7da; color: #721c24; }
  .badge-unknown { background: #fff3cd; color: #856404; }
  .badge-held { background: #e2e3e5; color: #383d41; }
  .badge-reg { background: #f8d7da; color: #721c24; }
  .badge-imp { background: #d4edda; color: #155724; }
  .badge-stable { background: #e2e3e5; color: #383d41; }
  .badge-sig { background: #d73a49; color: #ffffff; }
  .badge-ns { background: #e2e3e5; color: #383d41; }
  .section { margin: 32px 0; }
  .grid { display: flex; gap: 24px; flex-wrap: wrap; }
  .card { flex: 1; min-width: 280px; border: 1px solid #d0d7de; border-radius: 8px;
          padding: 16px; background: #ffffff; }
  .card h3 { margin-top: 0; border-bottom: 1px solid #eaecef; padding-bottom: 6px; }
  .metric { font-size: 28px; font-weight: 700; color: #0969da; }
  .metric-label { font-size: 12px; color: #57606a; text-transform: uppercase; letter-spacing: 0.05em; }
  .footer { margin-top: 40px; padding-top: 16px; border-top: 1px solid #eaecef;
            font-size: 12px; color: #6e7781; }
  .chart-bar { height: 20px; background: #eaecef; border-radius: 4px; overflow: hidden; }
  .chart-fill { height: 100%; background: #0969da; }
  .chart-fill.reg { background: #d73a49; }
  .chart-fill.imp { background: #28a745; }
  .small { font-size: 12px; color: #6e7781; }
  .callout { padding: 12px 16px; border-radius: 6px; margin: 12px 0; font-size: 13px; }
  .callout-warn { background: #fff3cd; border: 1px solid #ffeeba; color: #856404; }
  .callout-err { background: #f8d7da; border: 1px solid #f5c6cb; color: #721c24; }
  .callout-ok { background: #d4edda; border: 1px solid #c3e6cb; color: #155724; }
</style>
"""


def section_header(title: str) -> str:
    return f'<div class="section"><h2>{html_escape(title)}</h2>'


def section_footer() -> str:
    return "</div>"


def build_html(
    live_records: list[dict[str, Any]],
    dev_records: list[dict[str, Any]],
    trend_records: list[dict[str, Any]],
    quality_records: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
    stats_data: dict[str, Any] | None = None,
    baseline_flags: dict[str, Any] | None = None,
    baseline_history: list[dict[str, Any]] | None = None,
) -> str:
    parts: list[str] = []

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    parts.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Strata Agent Benchmaxing Report</title>
{CSS}
</head>
<body>
<h1>Strata Agent Benchmaxing Report</h1>
<p class="small">Generated {now} &bull; Consolidated around abliterated Qwen4-35B-A3B-Compact</p>
""")

    # --- Summary cards ---
    live_metrics = extract_metrics(live_records)
    dev_metrics = extract_metrics(dev_records)

    live_tok = mean([m["tok_s"][0] for m in live_metrics.values() if m["tok_s"]])
    dev_tok = mean([m["tok_s"][0] for m in dev_metrics.values() if m["tok_s"]])
    live_lat = mean([m["latency_s"][0] for m in live_metrics.values() if m["latency_s"]])
    dev_lat = mean([m["latency_s"][0] for m in dev_metrics.values() if m["latency_s"]])

    delta_tok = ""
    if live_tok and dev_tok:
        delta_tok = round((dev_tok - live_tok) / live_tok * 100, 1)

    parts.append("""
<div class="grid">
""")

    parts.append(f"""
<div class="card">
<h3>Live Qualified Engine</h3>
<div class="metric">{fmt_num(live_tok)} tok/s</div>
<div class="metric-label">aggregate decode (no_context avg)</div>
<div style="margin-top:8px;"><span class="metric-label">Latency:</span> {fmt_num(live_lat)} s</div>
</div>

<div class="card">
<h3>Dev Engine 0.1.77 Abliterated</h3>
<div class="metric">{fmt_num(dev_tok)} tok/s</div>
<div class="metric-label">aggregate decode (no_context avg)</div>
<div style="margin-top:8px;"><span class="metric-label">Latency:</span> {fmt_num(dev_lat)} s</div>
</div>

<div class="card">
<h3>Dev Delta (tok/s)</h3>
<div class="metric">{fmt_num(delta_tok)}%</div>
<div class="metric-label">dev vs live aggregate</div>
<div style="margin-top:8px;"><span class="metric-label">Latency delta:</span> {fmt_num(round((dev_lat - live_lat) / live_lat * 100, 1) if live_lat and dev_lat else None)}%</div>
</div>
</div>
""")

    # --- Per-case comparison table ---
    parts.append(section_header("Per-Case Comparison (Live vs Dev Abliterated)"))
    parts.append('<table><thead><tr>')
    parts.append('<th>Case</th><th>Mode</th><th>Live tok/s</th><th>Dev tok/s</th><th>Delta %</th>'
                 '<th>Live Latency</th><th>Dev Latency</th><th>Latency Delta %</th>'
                 '<th>Status</th></tr></thead><tbody>')

    all_keys = sorted(set(live_metrics) | set(dev_metrics))
    for case_id, mode in all_keys:
        lm = live_metrics.get((case_id, mode), {})
        dm = dev_metrics.get((case_id, mode), {})
        l_tok = mean(lm.get("tok_s", [])) if lm.get("tok_s") else None
        d_tok = mean(dm.get("tok_s", [])) if dm.get("tok_s") else None
        l_lat = mean(lm.get("latency_s", [])) if lm.get("latency_s") else None
        d_lat = mean(dm.get("latency_s", [])) if dm.get("latency_s") else None
        tok_delta = round((d_tok - l_tok) / l_tok * 100, 1) if l_tok and d_tok else None
        lat_delta = round((d_lat - l_lat) / l_lat * 100, 1) if l_lat and d_lat else None

        l_n = len(lm.get("tok_s", []))
        d_n = len(dm.get("tok_s", []))
        status = "completed" if (l_n > 0 and d_n > 0) else ("partial" if (l_n > 0 or d_n > 0) else "missing")
        badge_class = "badge-pass" if status == "completed" else ("badge-fail" if status == "missing" else "badge-unknown")

        parts.append(f"<tr>"
                     f"<td>{html_escape(case_id)}</td>"
                     f"<td>{html_escape(mode)}</td>"
                     f"<td>{fmt_num(l_tok)}</td><td>{fmt_num(d_tok)}</td>"
                     f"<td>{fmt_num(tok_delta)}%</td>"
                     f"<td>{fmt_num(l_lat)}</td><td>{fmt_num(d_lat)}</td>"
                     f"<td>{fmt_num(lat_delta)}%</td>"
                     f"<td><span class='badge badge-{badge_class}'>{status}</span></td>"
                     f"</tr>")

    parts.append("</tbody></table>")
    parts.append(section_footer())

    # --- Baseline regression flags ---
    if baseline_flags:
        gated = baseline_flags.get("gated_regressions", 0)
        total_reg = baseline_flags.get("regressions", 0)
        comparable = baseline_flags.get("comparable_entries", 0)
        if gated > 0:
            parts.append("""
<div class="callout callout-err">
<strong>REGRESSION DETECTED</strong> — {gated} gated regression(s) on dev engine vs baseline.
</div>
""".format(gated=gated))
        elif total_reg > 0:
            parts.append("""
<div class="callout callout-warn">
<strong>{total_reg} regression(s)</strong> detected (non-gated, live engine only).
</div>
""".format(total_reg=total_reg))
        else:
            parts.append("""
<div class="callout callout-ok">
<strong>No regressions</strong> — dev engine within baseline thresholds ({comparable} entries compared).
</div>
""".format(comparable=comparable))

        parts.append(section_header("Baseline Regression Flags"))
        parts.append('<table><thead><tr><th>Engine</th><th>Mode</th><th>Case</th>'
                     '<th>tok/s Δ%</th><th>latency Δ%</th><th>quality Δ%</th><th>Completed/Held</th>'
                     '<th>Regression</th></tr></thead><tbody>')
        flags = baseline_flags.get("flags", [])
        for f in flags:
            regs = f.get("regressions", [])
            reg_class = "badge-reg" if regs else "badge-stable"
            reg_text = "; ".join(regs) if regs else "—"
            parts.append(f"<tr>"
                         f"<td>{html_escape(f.get('engine', ''))}</td>"
                         f"<td>{html_escape(f.get('mode', ''))}</td>"
                         f"<td>{html_escape(f.get('case_id', ''))}</td>"
                         f"<td>{fmt_num(f.get('tok_delta_percent'))}%</td>"
                         f"<td>{fmt_num(f.get('lat_delta_percent'))}%</td>"
                         f"<td>{fmt_num(f.get('quality_delta_percent'))}%</td>"
                         f"<td>{f.get('completed', '—')}/{f.get('held', '—')}</td>"
                         f"<td><span class='badge {reg_class}'>{html_escape(reg_text)}</span></td>"
                         f"</tr>")
        parts.append("</tbody></table>")
        parts.append(section_footer())

    # --- Statistical significance ---
    if stats_data:
        sig_count = stats_data.get("significant_count", 0)
        common = stats_data.get("common_cases", 0)
        alpha = stats_data.get("alpha", 0.05)
        parts.append(section_header("Statistical Significance (Welch's t-test)"))
        parts.append(f'<p class="small">alpha = {alpha}, {sig_count} of {common} common cases statistically significant.</p>')
        parts.append('<table><thead><tr><th>Case</th><th>Mode</th><th>Mean A tok/s</th>'
                     '<th>Mean B tok/s</th><th>Delta %</th><th>p-value</th><th>Significant</th></tr></thead><tbody>')
        for r in stats_data.get("rows", []):
            sig = r.get("significant", False)
            sig_class = "badge-sig" if sig else "badge-ns"
            sig_text = "YES" if sig else "no"
            parts.append(f"<tr>"
                         f"<td>{html_escape(r.get('case_id', ''))}</td>"
                         f"<td>{html_escape(r.get('mode', ''))}</td>"
                         f"<td>{fmt_num(r.get('mean_tok_s_a'))}</td>"
                         f"<td>{fmt_num(r.get('mean_tok_s_b'))}</td>"
                         f"<td>{fmt_num(r.get('delta_tok_s_percent'))}%</td>"
                         f"<td>{fmt_num(r.get('p_value'), 4)}</td>"
                         f"<td><span class='badge {sig_class}'>{sig_text}</span></td>"
                         f"</tr>")
        parts.append("</tbody></table>")
        parts.append(section_footer())

    # --- Quality scoring ---
    if quality_records:
        parts.append(section_header("Answer Quality (Dev Abliterated vs Rubrics)"))
        parts.append('<table><thead><tr><th>Case</th><th>Mode</th><th>Passed</th><th>Total</th><th>Quality %</th></tr></thead><tbody>')
        for (case_id, mode), runs in sorted(quality_records.items()):
            latest = runs[-1] if runs else {}
            q = latest.get("quality_pct")
            parts.append(f"<tr><td>{html_escape(case_id)}</td><td>{html_escape(mode)}</td>"
                         f"<td>{latest.get('passed', '—')}</td>"
                         f"<td>{latest.get('total', '—')}</td>"
                         f"<td>{fmt_num(q)}%</td></tr>")
        parts.append("</tbody></table>")
        parts.append(section_footer())

    # --- Trend ---
    if trend_records:
        parts.append(section_header("Trend History (Last Runs)"))
        parts.append('<table><thead><tr><th>Time (UTC)</th><th>Engine</th><th>Mode</th>'
                     '<th>Completed</th><th>Held</th><th>tok/s</th><th>Latency (s)</th></tr></thead><tbody>')
        for r in trend_records[-10:]:
            parts.append(f"<tr><td>{html_escape(r.get('timestamp_utc', ''))}</td>"
                         f"<td>{html_escape(r.get('engine', ''))}</td>"
                         f"<td>{html_escape(r.get('mode', ''))}</td>"
                         f"<td>{r.get('completed', '—')}</td><td>{r.get('held', '—')}</td>"
                         f"<td>{fmt_num(r.get('tok_s'))}</td><td>{fmt_num(r.get('latency_s'))}</td></tr>")
        parts.append("</tbody></table>")
        parts.append(section_footer())

    # --- Baseline history ---
    if baseline_history:
        parts.append(section_header("Baseline Promotion History"))
        parts.append(f'<p class="small">{len(baseline_history)} promotion events recorded.</p>')
        parts.append('<table><thead><tr><th>Time (UTC)</th><th>Dataset FP</th>'
                     '<th>Gated Regression</th><th>Regression Count</th>'
                     '<th>Comparable Entries</th></tr></thead><tbody>')
        for e in baseline_history[-10:]:
            gated = e.get("gated_regression", False)
            reg_count = e.get("regression_count", 0)
            fp = e.get("dataset_fingerprint", "")
            flags = e.get("flags", [])
            comparable = len(flags)
            gated_class = "badge-reg" if gated else "badge-pass"
            parts.append(f"<tr>"
                         f"<td>{html_escape(e.get('timestamp_utc', ''))}</td>"
                         f"<td>{html_escape(fp)}</td>"
                         f"<td><span class='badge {gated_class}'>{gated}</span></td>"
                         f"<td>{reg_count}</td>"
                         f"<td>{comparable}</td>"
                         f"</tr>")
        parts.append("</tbody></table>")
        parts.append(section_footer())

    # --- Footer ---
    parts.append("""
<div class="footer">
<p>Generated by dev/bench-agent-report.py — Strata agent benchmaxing harness.</p>
<p>Consolidated around abliterated Qwen4-35B-A3B-Compact for dev-engine inference.</p>
</div>
</body>
</html>
""")

    return "".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, help="live qualified results directory/file")
    parser.add_argument("--dev", type=Path, help="dev engine results directory/file")
    parser.add_argument("--trend", type=Path, help="trend JSONL file")
    parser.add_argument("--quality", type=Path, help="dev engine results directory/file for quality scoring")
    parser.add_argument("--stats", type=Path, help="statistical significance JSON file")
    parser.add_argument("--baseline-flags", type=Path, help="baseline regression flags JSON file")
    parser.add_argument("--baseline-history", type=Path, help="baseline history JSONL file")
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/strata_graph_eval_v1.jsonl"),
                        help="benchmark dataset with rubrics (for quality scoring)")
    parser.add_argument("--out", type=Path, default=Path("dev/bench-agent-report.html"),
                        help="output HTML file (default: dev/bench-agent-report.html)")
    args = parser.parse_args(argv)

    dataset = None
    if args.quality:
        if args.dataset.is_file():
            with args.dataset.open("r") as f:
                dataset = {}
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        if row.get("id"):
                            dataset[row["id"]] = row
                    except ValueError:
                        continue

    live_records = []
    dev_records = []
    for p in expand_paths([args.live] if args.live else []):
        live_records.extend(load_records(p))
    for p in expand_paths([args.dev] if args.dev else []):
        dev_records.extend(load_records(p))

    trend_records = load_records(args.trend) if args.trend and args.trend.is_file() else []

    quality_records = None
    if args.quality and dataset:
        _qa_mod = _load_quality_module()
        score_records = _qa_mod.score_records
        quality_records = score_records(
            [r for p in expand_paths([args.quality]) for r in load_records(p)], dataset
        )

    stats_data = load_json(args.stats)
    baseline_flags = load_json(args.baseline_flags)
    baseline_history = load_records(args.baseline_history) if args.baseline_history and args.baseline_history.is_file() else []

    html = build_html(live_records, dev_records, trend_records, quality_records,
                      stats_data, baseline_flags, baseline_history)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
