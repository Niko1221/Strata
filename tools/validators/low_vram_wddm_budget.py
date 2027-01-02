#!/usr/bin/env python3
"""Static VRAM residency budget simulator for 8/16/24 GB Windows WDDM and 32 GB Linux GPUs.

Runs offline on CPU using the Python standard library only. Models fixed Windows
DWM / WDDM overhead so changes that silently spill expert caches to shared system
RAM on 16 GB (RTX 5060 Ti / 5080) or 24 GB (RTX 3090 / 5090 Laptop) cards are
caught immediately.

Exit codes:
  0  budget within limits across all modeled profiles
  1  VRAM overhead or host-RAM headroom regression detected
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class GpuProfile:
    id: str
    label: str
    total_vram_gib: float
    os_overhead_gib: float
    min_residency_pct: float


DEFAULT_PROFILES: tuple[GpuProfile, ...] = (
    GpuProfile("rtx_3070_8gb_wddm", "RTX 3070 8 GB (Windows WDDM)", 8.0, 1.2, 20.0),
    GpuProfile("rtx_5060ti_16gb_wddm", "RTX 5060 Ti 16 GB (Windows WDDM)", 16.0, 1.4, 50.0),
    GpuProfile("rtx_5080_16gb_wddm", "RTX 5080 16 GB (Windows WDDM)", 16.0, 1.4, 50.0),
    GpuProfile("rtx_5090_laptop_24gb_wddm", "RTX 5090 Laptop 24 GB (Windows WDDM)", 24.0, 1.5, 80.0),
    GpuProfile("rtx_5090_32gb_linux", "RTX 5090 32 GB (Linux)", 31.84, 0.35, 98.0),
)


def simulate_vram_budget(
    *,
    expert_pack_gib: float,
    fixed_dense_kv_gib: float = 3.2,
    delta_overhead_mib: float = 0.0,
    total_experts: int = 10240,
    max_overhead_delta_mib: float = 0.0,
    profiles: tuple[GpuProfile, ...] = DEFAULT_PROFILES,
) -> tuple[int, dict[str, object]]:
    """Simulate resident expert slots across Windows WDDM and Linux GPU profiles."""
    delta_gib = delta_overhead_mib / 1024.0
    rows: list[dict[str, object]] = []
    metrics: dict[str, float] = {
        "expert_pack_gib": round(expert_pack_gib, 4),
        "delta_overhead_mib": round(delta_overhead_mib, 2),
    }
    regressions: list[str] = []

    if delta_overhead_mib > max_overhead_delta_mib:
        regressions.append(
            f"Fixed VRAM overhead increased by +{delta_overhead_mib:.1f} MiB "
            f"(limit: {max_overhead_delta_mib:.1f} MiB)."
        )

    for prof in profiles:
        usable_before = max(0.0, prof.total_vram_gib - prof.os_overhead_gib - fixed_dense_kv_gib)
        usable_after = max(0.0, usable_before - delta_gib)
        res_before = min(1.0, usable_before / expert_pack_gib) if expert_pack_gib > 0 else 1.0
        res_after = min(1.0, usable_after / expert_pack_gib) if expert_pack_gib > 0 else 1.0
        slots_before = res_before * total_experts
        slots_after = res_after * total_experts
        delta_slots = slots_after - slots_before
        pct_after = res_after * 100.0

        metrics[f"residency_pct_{prof.id}"] = round(pct_after, 2)
        metrics[f"delta_slots_{prof.id}"] = round(delta_slots, 1)

        row = {
            **asdict(prof),
            "usable_for_experts_gib": round(usable_after, 3),
            "residency_pct_before": round(res_before * 100.0, 2),
            "residency_pct_after": round(pct_after, 2),
            "resident_slots_after": round(slots_after, 1),
            "delta_slots": round(delta_slots, 1),
            "fully_resident": res_after >= 0.9999,
        }
        rows.append(row)

        if pct_after < prof.min_residency_pct and delta_overhead_mib > 0:
            regressions.append(
                f"{prof.label}: residency dropped to {pct_after:.1f}% "
                f"({delta_slots:+.1f} expert slots, min {prof.min_residency_pct:.1f}%)."
            )

    passed = len(regressions) == 0
    payload: dict[str, object] = {
        "passed": passed,
        "failure_class": None if passed else "wddm_vram_regression",
        "regressions": regressions,
        "profiles": rows,
        "metrics": metrics,
    }
    return (0 if passed else 1), payload


def simulate_dual_gpu_wddm_budget(
    *,
    expert_pack_gib: float,
    gpu0_total_gib: float = 16.0,
    gpu0_os_overhead_gib: float = 1.4,
    gpu1_total_gib: float = 16.0,
    gpu1_os_overhead_gib: float = 1.4,
    combined_fixed_dense_kv_gib: float = 4.5,
    delta_overhead_mib: float = 0.0,
    total_experts: int = 10240,
    min_combined_residency_pct: float = 95.0,
    host_ram_gib: float = 32.0,
    host_headroom_gib: float = 8.0,
    trunk_pack_gib: float = 0.0,
    ple_gib: float = 0.0,
    ple_io_direct: bool = False,
) -> tuple[int, dict[str, object]]:
    """Simulate 2-GPU WDDM split expert residency plus 32 GB host-RAM headroom."""
    delta_gib = delta_overhead_mib / 1024.0
    combined_usable = max(
        0.0,
        (gpu0_total_gib - gpu0_os_overhead_gib)
        + (gpu1_total_gib - gpu1_os_overhead_gib)
        - combined_fixed_dense_kv_gib
        - delta_gib,
    )
    residency = min(1.0, combined_usable / expert_pack_gib) if expert_pack_gib > 0 else 1.0
    residency_pct = residency * 100.0
    resident_slots = residency * total_experts

    # Unmapped trunk + PLE stays resident in host RAM unless --ple-io direct streams PLE from NVMe.
    host_mapped_gib = max(0.0, trunk_pack_gib) + (0.0 if ple_io_direct else max(0.0, ple_gib))
    host_budget_gib = max(0.0, host_ram_gib - host_headroom_gib)
    host_headroom_ok = host_mapped_gib <= 0.0 or host_mapped_gib <= host_budget_gib

    regressions: list[str] = []
    failure_class: str | None = None
    if residency_pct < min_combined_residency_pct:
        failure_class = "dual_gpu_wddm_vram_regression"
        regressions.append(
            f"Dual-GPU combined residency dropped to {residency_pct:.1f}% "
            f"(usable={combined_usable:.2f} GiB < {min_combined_residency_pct:.1f}% required)."
        )
    if not host_headroom_ok:
        failure_class = failure_class or "dual_gpu_host_ram_starvation"
        regressions.append(
            f"Host RAM budget exceeded on split: mapped={host_mapped_gib:.2f} GiB > "
            f"budget={host_budget_gib:.2f} GiB (ram={host_ram_gib:.1f} - headroom={host_headroom_gib:.1f}; "
            f"use --ple-io direct or lower STRATA_RESIDENT_HEADROOM_GIB)."
        )

    passed = len(regressions) == 0
    metrics = {
        "expert_pack_gib": round(expert_pack_gib, 4),
        "combined_usable_gib": round(combined_usable, 3),
        "dual_gpu_residency_pct": round(residency_pct, 2),
        "dual_gpu_resident_slots": round(resident_slots, 1),
        "host_mapped_gib": round(host_mapped_gib, 3),
        "host_budget_gib": round(host_budget_gib, 3),
        "host_headroom_ok": 1.0 if host_headroom_ok else 0.0,
    }
    payload: dict[str, object] = {
        "passed": passed,
        "failure_class": failure_class,
        "regressions": regressions,
        "metrics": metrics,
    }
    return (0 if passed else 1), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static WDDM and multi-GPU VRAM residency budget simulator."
    )
    parser.add_argument("--pack-gib", type=float, default=18.6, help="Total MoE expert weight size in GiB (default: 18.6 UD-IQ4_XS).")
    parser.add_argument("--fixed-gib", type=float, default=None, help="Dense layers + KV + runtime reserve in GiB (default: 3.2 single, 4.5 dual-GPU).")
    parser.add_argument("--delta-mib", type=float, default=0.0, help="VRAM overhead delta introduced by a change in MiB (negative = saved).")
    parser.add_argument("--max-delta-mib", type=float, default=0.0, help="Maximum allowed VRAM overhead increase in MiB (default: 0.0).")
    parser.add_argument("--pareto-json", type=Path, default=None, help="Optional JSON file to read flagship expert_gib from.")
    parser.add_argument("--dual-gpu-split", action="store_true", help="Simulate 2-GPU WDDM layer split + host RAM headroom.")
    parser.add_argument("--gpu0-gib", type=float, default=16.0, help="GPU0 total VRAM in GiB for dual-GPU split.")
    parser.add_argument("--gpu1-gib", type=float, default=16.0, help="GPU1 total VRAM in GiB for dual-GPU split.")
    parser.add_argument("--host-ram-gib", type=float, default=32.0, help="System RAM in GiB for dual-GPU split.")
    parser.add_argument("--host-headroom-gib", type=float, default=8.0, help="STRATA_RESIDENT_HEADROOM_GIB in GiB.")
    parser.add_argument("--trunk-gib", type=float, default=0.0, help="Host-resident pack size in GiB (e.g. 23.02 for UD-Q4_K_XL).")
    parser.add_argument("--ple-gib", type=float, default=0.0, help="PLE table size in GiB (e.g. 10.73 for UD-Q4_K_XL).")
    parser.add_argument("--ple-io-direct", action="store_true", help="Stream PLE with --ple-io direct (excludes PLE from host RAM budget).")
    parser.add_argument("--json", action="store_true", help="Print full JSON report instead of concise summary.")
    args = parser.parse_args(argv)

    pack_gib = args.pack_gib
    if args.pareto_json and args.pareto_json.is_file():
        data = json.loads(args.pareto_json.read_text(encoding="utf-8"))
        flagships = data.get("pareto_frontier_flagships") or []
        if flagships and isinstance(flagships[0], dict) and "expert_gib" in flagships[0]:
            pack_gib = float(flagships[0]["expert_gib"])

    if args.dual_gpu_split:
        fixed_gib = 4.5 if args.fixed_gib is None else args.fixed_gib
        code, payload = simulate_dual_gpu_wddm_budget(
            expert_pack_gib=pack_gib,
            gpu0_total_gib=args.gpu0_gib,
            gpu1_total_gib=args.gpu1_gib,
            combined_fixed_dense_kv_gib=fixed_gib,
            delta_overhead_mib=args.delta_mib,
            host_ram_gib=args.host_ram_gib,
            host_headroom_gib=args.host_headroom_gib,
            trunk_pack_gib=args.trunk_gib,
            ple_gib=args.ple_gib,
            ple_io_direct=args.ple_io_direct,
        )
        if args.json:
            print(json.dumps(payload, indent=2))
            return code
        m = payload["metrics"]
        assert isinstance(m, dict)
        print(
            f"Dual-GPU split ({args.gpu0_gib:.0f}+{args.gpu1_gib:.0f} GB WDDM): "
            f"{m['dual_gpu_residency_pct']:5.1f}% VRAM resident ({m['dual_gpu_resident_slots']:.0f} slots), "
            f"host mapped {m['host_mapped_gib']:.2f}/{m['host_budget_gib']:.2f} GiB"
        )
        if not payload["passed"]:
            for msg in payload["regressions"]:  # type: ignore[union-attr]
                print(f"FAIL: {msg}", file=sys.stderr)
        return code

    fixed_gib = 3.2 if args.fixed_gib is None else args.fixed_gib
    code, payload = simulate_vram_budget(
        expert_pack_gib=pack_gib,
        fixed_dense_kv_gib=fixed_gib,
        delta_overhead_mib=args.delta_mib,
        max_overhead_delta_mib=args.max_delta_mib,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
        return code
    for row in payload["profiles"]:  # type: ignore[union-attr]
        assert isinstance(row, dict)
        print(
            f"{row['label']}: {row['residency_pct_after']:5.1f}% VRAM resident "
            f"({row['resident_slots_after']:.0f} slots, delta {row['delta_slots']:+.1f})"
        )
    if not payload["passed"]:
        for msg in payload["regressions"]:  # type: ignore[union-attr]
            print(f"FAIL: {msg}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
