"""Flatten records.jsonl into CSV tables and a first summary.md (Claude Code writes the full analysis on the laptop).

python -m bench.report results/<run>
"""
from __future__ import annotations

import csv
import json
import pathlib
import statistics
import sys

REQ_COLS = ["phase", "attempt", "test_id", "engine", "ok", "status", "error", "prompt_tokens", "completion_tokens", "reasoning_tokens",
            "cached_tokens", "t_cache_n", "t_prompt_n", "t_prompt_ms", "t_prompt_per_second", "t_predicted_n", "t_predicted_ms",
            "t_predicted_per_second", "t_draft_n", "t_draft_n_accepted", "draft_accept_rate", "ttfb_s", "ttft_s", "ttft_content_s",
            "wall_s", "e2e_tok_s", "stream_gap_p50_ms", "stream_gap_p95_ms", "stream_gap_max_ms", "finish_reason", "cancelled",
            "check_pass", "target_tokens", "chars",
            "tel_gpu_vram_used_gb_max", "tel_gpu_gtt_used_gb_max", "tel_ram_used_gb_max", "tel_ram_avail_gb_mean",
            "tel_swap_used_gb_max", "tel_gpu_busy_pct_mean", "tel_gpu_power_w_mean", "tel_gpu_power_w_max", "tel_gpu_energy_j",
            "tel_gpu_temp_junction_c_max", "tel_gpu_temp_edge_c_max", "tel_gpu_temp_mem_c_max", "tel_gpu_sclk_mhz_mean",
            "tel_gpu_mclk_mhz_mean", "tel_cpu_pct_mean", "tel_eng_rss_gb_max", "tel_eng_locked_gb_max", "tel_eng_vram_gb_max",
            "tel_nvme_read_gb_delta", "tel_swap_in_mb_delta", "log_expert_cache_hit_pct", "iso"]


def load(run_dir: pathlib.Path) -> list:
    recs = []
    with open(run_dir / "records.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    return recs


def flat_request(r: dict) -> dict:
    res = r.get("result") or {}
    tel = r.get("telemetry") or {}
    meta = r.get("prompt_meta") or {}
    out = {k: res.get(k) for k in REQ_COLS if k in res}
    out.update(phase=r.get("phase"), attempt=r.get("attempt"), test_id=r.get("test_id"), engine=r.get("engine"), iso=r.get("iso"),
               check_pass=(r.get("check") or {}).get("pass"), target_tokens=meta.get("target_tokens"), chars=meta.get("chars"))
    if isinstance(out.get("error"), str):
        out["error"] = out["error"][:200]
    for k in REQ_COLS:
        if k.startswith("tel_"):
            out[k] = tel.get(k[4:])
    hits = (r.get("engine_log") or {}).get("expert_cache_hit_pct")
    out["log_expert_cache_hit_pct"] = hits[-1] if hits else None
    return out


def write_csv(path: pathlib.Path, rows: list, cols: list | None = None) -> None:
    if not rows:
        return
    cols = cols or sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


def build(run_dir) -> pathlib.Path:
    run_dir = pathlib.Path(run_dir)
    recs = load(run_dir)
    tables = run_dir / "tables"
    tables.mkdir(exist_ok=True)
    reqs = [flat_request(r) for r in recs if r["kind"] == "request"]
    write_csv(tables / "requests.csv", reqs, REQ_COLS)
    by_kind: dict = {}
    for r in recs:
        by_kind.setdefault(r["kind"], []).append(r)
    for kind in ("engine_start", "engine_stop", "start_cycle", "edge_case", "config_result", "concurrency_load",
                 "concurrency_config", "tool_check", "json_check", "math_score", "needle_multi", "official_run",
                 "matrix_text_vs_baseline", "determinism", "soak_summary", "swap_basics", "swap_ttl", "swap_backend_killed",
                 "swap_host_header", "host_header", "stream_equality", "endpoint", "error", "phase_end", "llamacpp_start",
                 "llamacpp_build", "diag_rss", "diag_determinism", "diag_spill", "diag_batch_mtp", "diag_candidate", "soak_engine_restart", "engine_restart_ram",
                 "ram_floor_crossed"):
        rows = []
        for r in by_kind.get(kind, []):
            rr = {k: v for k, v in r.items() if k not in ("telemetry", "log_tail", "stdout_tail", "traceback")}
            rows.append(rr)
        write_csv(tables / f"{kind}.csv", rows)

    lines = [f"# strata-bench summary: {run_dir.name}", ""]
    ends = by_kind.get("phase_end", [])
    lines.append("## Phases")
    for r in ends:
        lines.append(f"- {r['phase']} attempt {r.get('attempt')}: {'ok' if r.get('ok') else 'FAILED'} ({r.get('minutes')} min)")
    lines.append("")
    ctxrows = [q for q in reqs if (q.get("test_id") or "").startswith("ctx_") and "followup" not in q["test_id"] and q.get("ok")]
    if ctxrows:
        lines += ["## Context sweep (median of reps)", "", "| target | prompt tokens | prefill tok/s | decode tok/s | TTFT s | VRAM max GB | RAM max GB | junction max C |",
                  "|---|---|---|---|---|---|---|---|"]
        groups: dict = {}
        for q in ctxrows:
            groups.setdefault(q.get("target_tokens"), []).append(q)
        for t in sorted(k for k in groups if k):
            g = groups[t]
            lines.append(f"| {t} | {med([x.get('prompt_tokens') for x in g])} | {med([x.get('t_prompt_per_second') for x in g])} | "
                         f"{med([x.get('t_predicted_per_second') for x in g])} | {med([x.get('ttft_s') for x in g])} | "
                         f"{med([x.get('tel_gpu_vram_used_gb_max') for x in g])} | {med([x.get('tel_ram_used_gb_max') for x in g])} | "
                         f"{med([x.get('tel_gpu_temp_junction_c_max') for x in g])} |")
        lines.append("")
    needles = [q for q in reqs if (q.get("test_id") or "").startswith("needle_") and q.get("check_pass") is not None]
    if needles:
        lines.append(f"## Needles: {sum(1 for q in needles if q['check_pass'])}/{len(needles)} found")
        lines.append("")
    edges = by_kind.get("edge_case", [])
    if edges:
        lines += ["## Edge and failure cases", "", "| case | verdict | expected |", "|---|---|---|"]
        for r in edges:
            lines.append(f"| {r.get('case')} | {r.get('verdict')} | {r.get('expected')} |")
        lines.append("")
    cfg = by_kind.get("config_result", [])
    if cfg:
        lines += ["## Configuration matrix", "", "| config | started | load s | short decode tok/s (median) | long prefill tok/s (median) | needle pass |",
                  "|---|---|---|---|---|---|"]
        for r in cfg:
            name = r.get("config")
            sq = [q for q in reqs if (q.get("test_id") or "").startswith(f"cfg_{name}_short")]
            lq = [q for q in reqs if (q.get("test_id") or "").startswith(f"cfg_{name}_long")]
            lines.append(f"| {name} | {r.get('started')} | {r.get('load_s')} | {med([x.get('t_predicted_per_second') for x in sq])} | "
                         f"{med([x.get('t_prompt_per_second') for x in lq])} | {sum(1 for x in lq if x.get('check_pass'))}/{len(lq)} |")
        lines.append("")
    errs = by_kind.get("error", [])
    lines.append(f"## Errors recorded: {len(errs)}")
    for r in errs[:40]:
        lines.append(f"- [{r.get('phase')}] {r.get('where')}: {r.get('error')}")
    lines.append("")
    lines.append(f"Requests: {len(reqs)} total, {sum(1 for q in reqs if q.get('ok'))} ok.")
    out = run_dir / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build(sys.argv[1]))
