"""Heterogeneous consumer-GPU Roofline bound & 131K context ladder benchmark.

Computes the extended sequential layer-split Roofline lower bound:
    T_min >= sum_i max(F_i / P_i, M_i / B_i) + T_comm + T_ple
    R_upper = E[alpha] / T_min
    eta_roof = R_observed / R_upper

Also runs a filled-context ladder (e.g. 1K -> 128K real prompt tokens) against
a running OpenAI-compatible Strata server and generates/invokes NVIDIA Nsight
Systems (nsys) and Nsight Compute (ncu) profiling commands.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any
import urllib.request

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is absent
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return iterable


LOGGER = logging.getLogger("roofline_hetero_bench")


@dataclass(frozen=True)
class GpuSpec:
    """Hardware specification for one GPU stage in a heterogeneous layer split."""

    index: int
    name: str
    vram_gib: float
    bandwidth_gbps: float
    peak_tflops: float
    layer_fraction: float


@dataclass(frozen=True)
class StageBound:
    """Per-GPU Roofline breakdown for one decode window."""

    gpu_name: str
    flops_g: float
    bytes_gb: float
    compute_ms: float
    memory_ms: float
    stage_ms: float
    bottleneck: str


@dataclass(frozen=True)
class RooflineResult:
    """Full extended heterogeneous Roofline result."""

    stages: tuple[StageBound, ...]
    t_comm_ms: float
    t_ple_ms: float
    t_min_ms: float
    t_naive_parallel_ms: float
    expected_accepted_tokens: float
    effective_bytes_per_token_gb: float
    r_upper_tok_s: float
    r_naive_tok_s: float
    r_observed_tok_s: float | None
    eta_roof: float | None


DEFAULT_RIG: tuple[GpuSpec, ...] = (
    GpuSpec(
        index=0,
        name="NVIDIA GeForce RTX 5060 Ti 16GB",
        vram_gib=16.0,
        bandwidth_gbps=448.0,
        peak_tflops=47.4,
        layer_fraction=26.0 / 40.0,
    ),
    GpuSpec(
        index=1,
        name="NVIDIA GeForce RTX 3080 10GB",
        vram_gib=10.0,
        bandwidth_gbps=760.0,
        peak_tflops=59.5,
        layer_fraction=14.0 / 40.0,
    ),
)


def compute_hetero_roofline(
    gpus: tuple[GpuSpec, ...] = DEFAULT_RIG,
    active_params_b: float = 3.0,
    bits_per_weight: float = 4.5,
    kv_bytes_gb: float = 0.05,
    flops_per_param: float = 2.0,
    window_tokens: float = 1.0,
    expected_accepted_tokens: float = 1.0,
    t_comm_ms: float = 0.069,
    t_ple_ms: float = 0.0,
    r_observed_tok_s: float | None = None,
) -> RooflineResult:
    """Compute sequential heterogeneous layer-split Roofline bounds."""
    if not gpus:
        raise ValueError("At least one GPU specification is required.")
    frac_sum = sum(g.layer_fraction for g in gpus)
    if frac_sum <= 0.0:
        raise ValueError("Sum of layer_fraction must be positive.")
    if expected_accepted_tokens <= 0.0 or window_tokens <= 0.0:
        raise ValueError("Token counts must be positive.")
    if t_comm_ms < 0.0 or t_ple_ms < 0.0:
        raise ValueError("Communication and PLE times must be non-negative.")

    total_weight_gb = active_params_b * (bits_per_weight / 8.0)
    total_bytes_gb = total_weight_gb + kv_bytes_gb
    total_flops_g = active_params_b * flops_per_param * window_tokens

    stages: list[StageBound] = []
    sum_stage_ms = 0.0
    for gpu in gpus:
        if gpu.bandwidth_gbps <= 0.0 or gpu.peak_tflops <= 0.0:
            raise ValueError(f"GPU {gpu.name} must have positive bandwidth and TFLOPS.")
        w = gpu.layer_fraction / frac_sum
        m_i = total_bytes_gb * w
        f_i = total_flops_g * w
        mem_ms = (m_i / gpu.bandwidth_gbps) * 1000.0
        comp_ms = (f_i / (gpu.peak_tflops * 1000.0)) * 1000.0
        st_ms = max(comp_ms, mem_ms)
        stages.append(
            StageBound(
                gpu_name=gpu.name,
                flops_g=f_i,
                bytes_gb=m_i,
                compute_ms=comp_ms,
                memory_ms=mem_ms,
                stage_ms=st_ms,
                bottleneck="memory" if mem_ms >= comp_ms else "compute",
            )
        )
        sum_stage_ms += st_ms

    t_min_ms = sum_stage_ms + t_comm_ms + t_ple_ms
    total_bw = sum(g.bandwidth_gbps for g in gpus)
    total_flops_cap = sum(g.peak_tflops for g in gpus)
    t_naive_ms = max(
        (total_bytes_gb / total_bw) * 1000.0,
        (total_flops_g / (total_flops_cap * 1000.0)) * 1000.0,
    )

    r_upper = (expected_accepted_tokens * 1000.0) / t_min_ms
    r_naive = (expected_accepted_tokens * 1000.0) / t_naive_ms
    m_eff = total_bytes_gb / expected_accepted_tokens
    eta = (r_observed_tok_s / r_upper) if r_observed_tok_s is not None else None

    return RooflineResult(
        stages=tuple(stages),
        t_comm_ms=t_comm_ms,
        t_ple_ms=t_ple_ms,
        t_min_ms=t_min_ms,
        t_naive_parallel_ms=t_naive_ms,
        expected_accepted_tokens=expected_accepted_tokens,
        effective_bytes_per_token_gb=m_eff,
        r_upper_tok_s=r_upper,
        r_naive_tok_s=r_naive,
        r_observed_tok_s=r_observed_tok_s,
        eta_roof=eta,
    )


def discover_nsight_tools() -> dict[str, str | None]:
    """Locate NVIDIA Nsight Systems (nsys) and Nsight Compute (ncu) executables."""
    nsys = shutil.which("nsys")
    ncu = shutil.which("ncu")
    nv_root = Path(r"C:\Program Files\NVIDIA Corporation")
    if nv_root.exists():
        if not nsys:
            hits = sorted(nv_root.rglob("nsys.exe"), reverse=True)
            nsys = str(hits[0]) if hits else None
        if not ncu:
            hits = sorted(nv_root.rglob("ncu.exe"), reverse=True)
            ncu = str(hits[0]) if hits else None
    return {"nsys": nsys, "ncu": ncu}


def build_nsight_commands(
    strata_exe: str,
    model_args: list[str],
    out_dir: Path,
) -> dict[str, list[str]]:
    """Construct reproducible nsys & ncu profiling commands for Roofline metrics."""
    tools = discover_nsight_tools()
    nsys_bin = tools["nsys"] or "nsys"
    ncu_bin = tools["ncu"] or "ncu"
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "nsys_timeline": [
            nsys_bin,
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--cuda-memory-usage=true",
            "--force-overwrite=true",
            "-o",
            str(out_dir / "strata_hetero_timeline"),
            strata_exe,
            *model_args,
        ],
        "ncu_roofline": [
            ncu_bin,
            "--set",
            "roofline",
            "--metrics",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,"
            "pcie__read_bytes.sum,pcie__write_bytes.sum",
            "--launch-skip",
            "200",
            "--launch-count",
            "80",
            "-f",
            "-o",
            str(out_dir / "strata_hetero_roofline"),
            strata_exe,
            *model_args,
        ],
    }


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Save checkpoint JSON with 3-generation rotation."""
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


def _synthetic_prompt(target_tokens: int) -> str:
    """Build deterministic non-repeating filler text near target_tokens."""
    chunks: list[str] = []
    # ~10 tokens per line
    lines = max(1, target_tokens // 10)
    for i in range(lines):
        chunks.append(f"Record {i:06d}: heterogeneous GPU roofline measurement token stream.")
    chunks.append("Summarize the last record index in one short sentence.")
    return "\n".join(chunks)


def run_context_ladder(
    base_url: str,
    model: str,
    contexts: list[int],
    max_tokens: int,
    api_key: str,
    out_path: Path,
    bits_per_weight: float = 4.5,
) -> dict[str, Any]:
    """Run live filled-context ladder and compute per-depth Roofline efficiency."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    results: list[dict[str, Any]] = []
    for ctx in tqdm(contexts, desc="Context ladder"):
        prompt = _synthetic_prompt(ctx)
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            LOGGER.error("Context %d failed: %s", ctx, exc)
            results.append({"target_tokens": ctx, "error": str(exc)})
            _save_checkpoint(out_path, {"base_url": base_url, "model": model, "results": results})
            continue

        wall_s = time.perf_counter() - t0
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        timings = data.get("timings") or {}
        prefill_tps = timings.get("prompt_per_second")
        decode_tps = timings.get("predicted_per_second")
        if decode_tps is None and comp_tok > 0 and wall_s > 0:
            decode_tps = comp_tok / wall_s

        # Estimate KV read per token at this actual depth (40 layers, QSA/GDN hybrid ~64 KiB/tok)
        kv_gb = (prompt_tok * 65536.0) / 1e9
        rf = compute_hetero_roofline(
            bits_per_weight=bits_per_weight,
            kv_bytes_gb=kv_gb,
            r_observed_tok_s=float(decode_tps) if decode_tps else None,
        )
        row = {
            "target_tokens": ctx,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "wall_s": round(wall_s, 3),
            "prefill_tok_s": round(float(prefill_tps), 2) if prefill_tps else None,
            "decode_tok_s": round(float(decode_tps), 2) if decode_tps else None,
            "t_min_ms": round(rf.t_min_ms, 3),
            "r_upper_tok_s": round(rf.r_upper_tok_s, 2),
            "eta_roof": round(rf.eta_roof, 4) if rf.eta_roof is not None else None,
        }
        LOGGER.info("Depth %d (actual %d): %s", ctx, prompt_tok, row)
        results.append(row)
        _save_checkpoint(out_path, {"base_url": base_url, "model": model, "results": results})

    return {"base_url": base_url, "model": model, "results": results}


def main() -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("model", "ladder", "nsight-cmd"), default="model")
    parser.add_argument("--base-url", default="http://127.0.0.1:18501/v1")
    parser.add_argument("--model", default="qwen4-35b-q4_k_m")
    parser.add_argument("--contexts", default="1024,8192,32768,65536,128000")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--observed-tok-s", type=float, default=150.0)
    parser.add_argument("--bits", type=float, default=4.5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--t-ple-ms", type=float, default=0.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"H:\Strata\docs\papers\hetero_gpu_roofline_bounds\roofline_report.json"),
    )
    args = parser.parse_args()

    if args.mode == "model":
        scenarios = {
            "q4_k_m_base_alpha1": compute_hetero_roofline(
                bits_per_weight=args.bits,
                expected_accepted_tokens=1.0,
                t_ple_ms=args.t_ple_ms,
                r_observed_tok_s=args.observed_tok_s,
            ),
            "q4_k_m_spec_alpha1_5": compute_hetero_roofline(
                bits_per_weight=args.bits,
                expected_accepted_tokens=1.5,
                t_ple_ms=args.t_ple_ms,
                r_observed_tok_s=args.observed_tok_s,
            ),
            "iq3_s_base_alpha1": compute_hetero_roofline(
                bits_per_weight=3.3,
                expected_accepted_tokens=1.0,
                t_ple_ms=args.t_ple_ms,
                r_observed_tok_s=133.44,
            ),
            "iq3_s_suffix3_alpha2_85": compute_hetero_roofline(
                bits_per_weight=3.3,
                expected_accepted_tokens=2.85,
                t_ple_ms=args.t_ple_ms,
                r_observed_tok_s=267.45,
            ),
        }
        payload = {
            "rig": [asdict(g) for g in DEFAULT_RIG],
            "nsight_tools": discover_nsight_tools(),
            "scenarios": {k: asdict(v) for k, v in scenarios.items()},
        }
        _save_checkpoint(args.out, payload)
        for name, res in scenarios.items():
            LOGGER.info(
                "%s: T_min=%.3f ms | R_upper=%.1f tok/s | R_obs=%s | eta_roof=%s (naive=%.1f tok/s)",
                name,
                res.t_min_ms,
                res.r_upper_tok_s,
                f"{res.r_observed_tok_s:.2f}" if res.r_observed_tok_s else "n/a",
                f"{res.eta_roof:.3f}" if res.eta_roof else "n/a",
                res.r_naive_tok_s,
            )
        return 0

    if args.mode == "nsight-cmd":
        cmds = build_nsight_commands(
            strata_exe=r"C:\Users\downl\AppData\Local\Strata\components\shapes\q4_lite\engine\0.12.1-windows-x86_64-cuda-cuda13\strata.exe",
            model_args=[
                "--pack",
                r"H:\Strata\models\packs\qwen4-35b-q4_k_m",
                "--native",
                r"H:\Strata\models\models\qwen4-35b-q4_k_m\trunk40.gguf",
                "--ple-gguf",
                r"H:\Strata\models\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
                "--gpu",
                "0,1",
                "--layer-split",
                "auto",
                "--expert-cache",
                "auto",
                "--ple-io",
                "direct",
                "--prompt",
                "Explain the Roofline model in two sentences.",
                "--max-tokens",
                "64",
            ],
            out_dir=args.out.parent / "nsight_profiles",
        )
        _save_checkpoint(args.out, {"nsight_tools": discover_nsight_tools(), "commands": cmds})
        LOGGER.info("Saved Nsight profiling commands to %s", args.out)
        return 0

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    api_key = os.environ.get("STRATA_API_KEY", "").strip()
    run_context_ladder(
        base_url=args.base_url,
        model=args.model,
        contexts=contexts,
        max_tokens=args.max_tokens,
        api_key=api_key,
        out_path=args.out,
        bits_per_weight=args.bits,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
