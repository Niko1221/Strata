"""Up-to-1M Context Scaling & 5-Tier Pagoda Benchmark Suite for Strata Hakua (vs vLLM).

Evaluates:
  1. 1M Context Ladder: 4K -> 16K -> 64K -> 131K -> 256K -> 512K -> 1M (1,048,576) tokens
     - Prefill tok/s, TTFT (ms), Decode tok/s, TPOT (ms/tok), VRAM/RAM peak, NaN-free check,
       and Needle-in-a-Haystack (NIAH) exact passkey recall.
  2. 5-Tier Pagoda Benchmark (L1..L5 memory-hierarchy & prefix-reuse pyramid):
     - L1 (4K VRAM-hot), L2 (32K KV-active), L3 (131K Prefix-Reuse / APC),
       L4 (262K-512K 3-tier VRAM+RAM+NVMe + Engram Direct I/O), L5 (1M Anti-Divergence).

Supports both OpenAI-compatible HTTP endpoints (Strata Hakua and vLLM head-to-head)
and direct Strata CLI execution, with 3-generation JSON checkpoints and Markdown reports.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from scipy import stats as scipy_stats  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    scipy_stats = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Any = None, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return iterable


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("hakua_1m_pagoda_bench")

CONTEXT_LADDER_1M: list[int] = [4096, 16384, 65536, 131072, 262144, 524288, 1048576]

PAGODA_TIERS: list[dict[str, Any]] = [
    {"tier": "L1-Base", "context_tokens": 4096, "decode_tokens": 128, "prefix_reuse": False, "desc": "VRAM-hot Tensor Core + L2 Persisting Cache"},
    {"tier": "L2-Mid", "context_tokens": 32768, "decode_tokens": 128, "prefix_reuse": False, "desc": "KV bandwidth + Sparse/Flash Attention"},
    {"tier": "L3-Upper", "context_tokens": 131072, "decode_tokens": 128, "prefix_reuse": True, "desc": "Prefix-Reuse / Restore-Point vs vLLM APC"},
    {"tier": "L4-Spire", "context_tokens": 262144, "decode_tokens": 64, "prefix_reuse": True, "desc": "3-Tier VRAM+RAM+NVMe + Q8_0 Engram Direct I/O"},
    {"tier": "L5-Finial", "context_tokens": 1048576, "decode_tokens": 32, "prefix_reuse": False, "desc": "1M Extreme Context Anti-Divergence (mHC + Light-Cone v2.3)"},
]


@dataclass
class BenchPoint:
    """Single benchmark observation."""

    suite: str
    tier: str
    target_context: int
    depth_ratio: float
    prompt_tokens: int
    decode_tokens: int
    ttft_ms: float
    total_ms: float
    prefill_tps: float
    decode_tps: float
    niah_pass: bool
    finite_ok: bool
    gpu_mem_mib: list[int]
    error: str = ""


def query_gpu_mem_mib() -> list[int]:
    """Query used VRAM in MiB per GPU via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    except Exception:  # noqa: BLE001
        pass
    return []


def build_niah_prompt(target_tokens: int, needle_code: str, depth_ratio: float = 0.5) -> str:
    """Construct a deterministic ~target_tokens prompt containing an exact passkey needle."""
    filler = "The Strata Hakua heterogeneous inference engine preserves causal stability across deep contexts. "
    # Roughly ~14 tokens per filler sentence
    est_sentences = max(8, target_tokens // 14)
    needle_pos = max(1, min(est_sentences - 1, int(est_sentences * depth_ratio)))
    needle = f"\n[CRITICAL PASSKEY RECORD: HAKUA-{needle_code}]\n"
    parts = [filler] * needle_pos + [needle] + [filler] * (est_sentences - needle_pos)
    parts.append(
        "\nQuestion: What is the exact HAKUA passkey code stated in the CRITICAL PASSKEY RECORD above? "
        "Reply with the exact code only."
    )
    return "".join(parts)


def run_openai_point(
    base_url: str,
    model: str,
    suite: str,
    tier: str,
    target_context: int,
    max_tokens: int,
    depth_ratio: float = 0.5,
    timeout_sec: float = 1800.0,
) -> BenchPoint:
    """Run one streaming OpenAI-compatible /v1/chat/completions benchmark point."""
    needle_code = f"{(target_context + int(depth_ratio * 1000)) % 99991:05d}"
    prompt = build_niah_prompt(target_context, needle_code, depth_ratio=depth_ratio)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers=_headers(),
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks_text: list[str] = []
    prompt_toks = target_context
    comp_toks = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                    comp_toks = int(usage.get("completion_tokens") or comp_toks)
                choices = obj.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks_text.append(delta)
    except Exception as exc:  # noqa: BLE001
        return BenchPoint(
            suite=suite,
            tier=tier,
            target_context=target_context,
            depth_ratio=depth_ratio,
            prompt_tokens=prompt_toks,
            decode_tokens=0,
            ttft_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            prefill_tps=0.0,
            decode_tps=0.0,
            niah_pass=False,
            finite_ok=False,
            gpu_mem_mib=query_gpu_mem_mib(),
            error=str(exc),
        )

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    decode_ms = max(1.0, total_ms - ttft_ms)
    full_text = "".join(chunks_text)
    if comp_toks <= 0:
        comp_toks = max(1, len(chunks_text))
    prefill_tps = prompt_toks / max(0.001, ttft_ms / 1000.0)
    decode_tps = comp_toks / max(0.001, decode_ms / 1000.0)
    finite_ok = "nan" not in full_text.lower() and len(full_text.strip()) > 0
    niah_pass = needle_code in full_text

    return BenchPoint(
        suite=suite,
        tier=tier,
        target_context=target_context,
        depth_ratio=depth_ratio,
        prompt_tokens=prompt_toks,
        decode_tokens=comp_toks,
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms, 2),
        prefill_tps=round(prefill_tps, 2),
        decode_tps=round(decode_tps, 2),
        niah_pass=niah_pass,
        finite_ok=finite_ok,
        gpu_mem_mib=query_gpu_mem_mib(),
    )


def save_checkpoint_3gen(path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON checkpoint with 3-generation rotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for gen in (2, 1):
        older = path.with_suffix(f".gen{gen}.json")
        newer = path.with_suffix(f".gen{gen + 1}.json")
        if older.exists():
            older.replace(newer)
    if path.exists():
        path.replace(path.with_suffix(".gen1.json"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize_trials(values: list[float]) -> dict[str, float | int | None]:
    """Compute sample statistics (mean, sd, median, 95% t-CI, Shapiro-Wilk p-value)."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "median": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "shapiro_p": None}
    mean_v = statistics.fmean(values)
    med_v = statistics.median(values)
    sd_v = statistics.stdev(values) if n > 1 else 0.0
    se = sd_v / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1)) if (scipy_stats is not None and n > 1) else 1.96
    shapiro_p: float | None = None
    if scipy_stats is not None and n >= 3 and sd_v > 0.0:
        shapiro_p = float(scipy_stats.shapiro(values).pvalue)
    return {
        "n": n,
        "mean": round(mean_v, 3),
        "sd": round(sd_v, 3),
        "median": round(med_v, 3),
        "ci95_lo": round(mean_v - t_crit * se, 3),
        "ci95_hi": round(mean_v + t_crit * se, 3),
        "shapiro_p": round(shapiro_p, 4) if shapiro_p is not None else None,
    }


def render_markdown(
    results: list[BenchPoint],
    engine_label: str,
    stats_by_tier: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render Markdown summary table + multi-trial SciPy statistical summary."""
    lines = [
        f"# Strata Hakua 1M Context, Pagoda & Pelican Benchmark Report ({dt.datetime.now().strftime('%Y-%m-%d %H:%M')})",
        "",
        f"- **Engine**: `{engine_label}`",
        "",
        "| Suite | Tier | Target Ctx | Prompt Tok | Decode Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | NIAH/SVG | Finite | Peak VRAM (MiB) | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for r in results:
        vram = "/".join(str(x) for x in r.gpu_mem_mib) if r.gpu_mem_mib else "-"
        status = "OK" if not r.error else f"ERR: {r.error[:40]}"
        lines.append(
            f"| {r.suite} | {r.tier} | {r.target_context:,} | {r.prompt_tokens:,} | {r.decode_tokens} | "
            f"{r.ttft_ms:.1f} | {r.prefill_tps:.1f} | {r.decode_tps:.2f} | "
            f"{'PASS' if r.niah_pass else 'MISS'} | {'OK' if r.finite_ok else 'FAIL'} | {vram} | {status} |"
        )
    if stats_by_tier:
        lines.extend(
            [
                "",
                "## Statistical Summary (SciPy 95% Student-t CI & Shapiro-Wilk Normality)",
                "",
                "| Tier | Trials (n) | Decode Mean (tok/s) | SD | Median | 95% CI | Shapiro-Wilk p |",
                "|---|---:|---:|---:|---:|---|---:|",
            ]
        )
        for key, st in stats_by_tier.items():
            sp = f"{st['shapiro_p']:.4f}" if st["shapiro_p"] is not None else "-"
            lines.append(
                f"| {key} | {st['n']} | {st['mean']:.2f} | {st['sd']:.2f} | {st['median']:.2f} | "
                f"[{st['ci95_lo']:.2f}, {st['ci95_hi']:.2f}] | {sp} |"
            )
    return "\n".join(lines) + "\n"


API_KEY = ""


def _headers() -> dict:
    """The request headers: JSON, plus the bearer key when the server requires one."""
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = "Bearer " + API_KEY
    return h


def main() -> int:
    """Run 1M context scaling and/or 5-tier Pagoda benchmark suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:18501", help="OpenAI-compatible server URL")
    parser.add_argument("--model", type=str, default="strata", help="Model name for /v1/chat/completions")
    parser.add_argument("--api-key", type=str, default="", help="Bearer key when the server requires one (default: none)")
    parser.add_argument("--engine-label", type=str, default="Strata Hakua v0.12.6", help="Label for report")
    parser.add_argument("--suite", choices=["1m", "pagoda", "pelican", "both", "all"], default="all")
    parser.add_argument("--repeats", type=int, default=5, help="Repeated trials per point for SciPy statistical testing (>=5 recommended)")
    parser.add_argument(
        "--niah-depths",
        type=str,
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated NIAH needle depth ratios across 4K..1M contexts",
    )
    parser.add_argument("--max-context", type=int, default=1048576, help="Cap max context tested")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan & output schema without live server")
    parser.add_argument("--out-dir", type=Path, default=Path(r"H:\Strata\bench-results\1m_pagoda"))
    args = parser.parse_args()
    global API_KEY
    API_KEY = args.api_key

    depths = [max(0.0, min(1.0, float(x.strip()))) for x in args.niah_depths.split(",") if x.strip()]
    if not depths:
        depths = [0.5]
    plan: list[tuple[str, str, int, int, float]] = []
    if args.suite in ("1m", "both", "all"):
        for ctx in CONTEXT_LADDER_1M:
            if ctx <= args.max_context:
                for d in depths:
                    plan.append(("1M-NIAH", f"{ctx // 1024}K@d={int(d * 100)}%", ctx, 64 if ctx <= 131072 else 32, d))
    if args.suite in ("pagoda", "both", "all"):
        for t in PAGODA_TIERS:
            if int(t["context_tokens"]) <= args.max_context:
                plan.append(("Pagoda", str(t["tier"]), int(t["context_tokens"]), int(t["decode_tokens"]), 0.5))
    include_pelican = args.suite in ("pelican", "all")

    repeats = max(1, args.repeats)
    LOGGER.info(
        "Planned %d NIAH/pagoda points x %d repeats + pelican=%s (depths=%s, max_ctx=%d, dry_run=%s)",
        len(plan),
        repeats,
        include_pelican,
        depths,
        args.max_context,
        args.dry_run,
    )
    if args.dry_run:
        for suite, tier, ctx, dec, d in plan:
            LOGGER.info("  [DRY-RUN] %s | %s | ctx=%d | depth=%.2f | decode=%d | repeats=%d", suite, tier, ctx, d, dec, repeats)
        if include_pelican:
            LOGGER.info("  [DRY-RUN] Pelican-SVG | Pelican-Bicycle | max_tokens=2048 | repeats=%d -> pelican_bicycle.svg", repeats)
        return 0

    results: list[BenchPoint] = []
    decode_samples: dict[str, list[float]] = {}
    ckpt_path = args.out_dir / "1m_pagoda_checkpoint.json"
    if include_pelican:
        for rep in range(1, repeats + 1):
            LOGGER.info("Running Pelican-on-a-Bicycle SVG benchmark (trial %d/%d)...", rep, repeats)
            pt_pel = run_pelican_bicycle_bench(args.base_url, args.model, args.out_dir)
            results.append(pt_pel)
            if not pt_pel.error:
                decode_samples.setdefault("Pelican-SVG/Pelican-Bicycle", []).append(pt_pel.decode_tps)
            LOGGER.info(
                "  => trial %d/%d Pelican SVG valid=%s | decode=%.2f tok/s | TTFT=%.1f ms | err=%s",
                rep,
                repeats,
                pt_pel.niah_pass,
                pt_pel.decode_tps,
                pt_pel.ttft_ms,
                pt_pel.error or "none",
            )
            save_checkpoint_3gen(ckpt_path, {"engine": args.engine_label, "results": [asdict(r) for r in results]})
    for suite, tier, ctx, dec, d in tqdm(plan, desc="1M NIAH + Pagoda Bench"):
        key = f"{suite}/{tier}"
        for rep in range(1, repeats + 1):
            LOGGER.info("Running %s (ctx=%d, depth=%.2f, decode=%d, trial %d/%d)...", key, ctx, d, dec, rep, repeats)
            pt = run_openai_point(args.base_url, args.model, suite, tier, ctx, dec, depth_ratio=d)
            results.append(pt)
            if not pt.error:
                decode_samples.setdefault(key, []).append(pt.decode_tps)
            LOGGER.info(
                "  => trial %d/%d prefill=%.1f tok/s | decode=%.2f tok/s | TTFT=%.1f ms | NIAH=%s | err=%s",
                rep,
                repeats,
                pt.prefill_tps,
                pt.decode_tps,
                pt.ttft_ms,
                pt.niah_pass,
                pt.error or "none",
            )
            save_checkpoint_3gen(ckpt_path, {"engine": args.engine_label, "results": [asdict(r) for r in results]})

    stats_by_tier = {k: summarize_trials(v) for k, v in decode_samples.items()}
    save_checkpoint_3gen(
        ckpt_path,
        {"engine": args.engine_label, "repeats": repeats, "stats": stats_by_tier, "results": [asdict(r) for r in results]},
    )
    md_path = args.out_dir / "1m_pagoda_report.md"
    md_path.write_text(render_markdown(results, args.engine_label, stats_by_tier), encoding="utf-8")
    LOGGER.info("Wrote Markdown report with SciPy statistics: %s", md_path)
    return 0


def run_pelican_bicycle_bench(
    base_url: str,
    model: str,
    out_dir: Path,
    timeout_sec: float = 300.0,
) -> BenchPoint:
    """Run Simon Willison's 'SVG of a pelican riding a bicycle' benchmark and validate SVG XML."""
    prompt = (
        "Generate an SVG of a pelican riding a bicycle. "
        "Output valid standalone <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 600\">...</svg> "
        "markup with clear wheels, bicycle frame, pedals, handlebars, pelican beak, pouch, and wings."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(),
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    prompt_toks = 48
    comp_toks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                    comp_toks = int(usage.get("completion_tokens") or comp_toks)
                choices = obj.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(delta)
    except Exception as exc:  # noqa: BLE001
        return BenchPoint(
            suite="Pelican-SVG",
            tier="Pelican-Bicycle",
            target_context=48,
            depth_ratio=0.5,
            prompt_tokens=prompt_toks,
            decode_tokens=0,
            ttft_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            prefill_tps=0.0,
            decode_tps=0.0,
            niah_pass=False,
            finite_ok=False,
            gpu_mem_mib=query_gpu_mem_mib(),
            error=str(exc),
        )

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    decode_ms = max(1.0, total_ms - ttft_ms)
    full_text = "".join(chunks)
    if comp_toks <= 0:
        comp_toks = max(1, len(chunks))

    m = re.search(r"<svg[\s\S]*?</svg>", full_text, re.IGNORECASE)
    svg_valid = False
    if m:
        svg_str = m.group(0)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pelican_bicycle.svg").write_text(svg_str, encoding="utf-8")
        try:
            root = ET.fromstring(svg_str)
            svg_valid = len(list(root.iter())) >= 6
        except ET.ParseError:
            svg_valid = False

    return BenchPoint(
        suite="Pelican-SVG",
        tier="Pelican-Bicycle",
        target_context=48,
        depth_ratio=0.5,
        prompt_tokens=prompt_toks,
        decode_tokens=comp_toks,
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms, 2),
        prefill_tps=round(prompt_toks / max(0.001, ttft_ms / 1000.0), 2),
        decode_tps=round(comp_toks / max(0.001, decode_ms / 1000.0), 2),
        niah_pass=svg_valid,
        finite_ok="nan" not in full_text.lower() and bool(full_text.strip()),
        gpu_mem_mib=query_gpu_mem_mib(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
