#!/usr/bin/env python3
"""Static simulated 16 GB WDDM and 24 GB consumer multi-slot VRAM gate (`SimVramGate_v1`).

Testing only on a 32 GB GPU can hide multi-slot KV OOMs on 16 GB and 24 GB
consumer cards when 2-8 slots grow without expert_cache borrow/return fallback
(commit 3736eddc3).

Computes exact `--vram-reserve-mib` values to simulate 16 GB WDDM (14.6 GiB
usable) and 24 GB consumer (22.5 GiB usable) GPUs on any host GPU, checks
multi-slot KV pool growth, and verifies resident expert floor safety when
borrow/return is enabled.

Exit codes:
  0  all simulated tiers pass without OOM or expert-floor breach
  1  simulated OOM or resident-expert floor regression detected
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Iterable

SCHEMA_VERSION = "SimVramGate_v1"
DEFAULT_HOST_VRAM_MIB = 32607.0  # RTX 5090 32 GB


@dataclass(frozen=True)
class SimVramTier:
    id: str
    label: str
    usable_gib: float
    min_resident_expert_pct: float
    oom_failure_class: str
    base_oom_failure_class: str
    floor_failure_class: str

    @property
    def usable_mib(self) -> float:
        return round(self.usable_gib * 1024.0, 2)


# Ordered 24 GB before 16 GB so catastrophic 24 GB regressions surface as primary failure_class.
DEFAULT_TIERS: tuple[SimVramTier, ...] = (
    SimVramTier(
        id="24gb_consumer",
        label="24 GB Consumer (22.5 GiB usable)",
        usable_gib=22.5,
        min_resident_expert_pct=65.0,
        oom_failure_class="sim_24gb_multi_slot_oom",
        base_oom_failure_class="sim_24gb_base_oom",
        floor_failure_class="sim_24gb_expert_floor_breach",
    ),
    SimVramTier(
        id="16gb_wddm",
        label="16 GB WDDM (14.6 GiB usable)",
        usable_gib=14.6,
        min_resident_expert_pct=40.0,
        oom_failure_class="sim_16gb_multi_slot_oom",
        base_oom_failure_class="sim_16gb_base_oom",
        floor_failure_class="sim_16gb_expert_floor_breach",
    ),
)


def parse_slots(raw: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val <= 0:
            raise ValueError(f"Slot count must be positive, got {val}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("At least one positive slot count is required.")
    return tuple(sorted(out))


def compute_reserve_mib(host_vram_mib: float, target_usable_mib: float) -> int:
    """Compute exact `--vram-reserve-mib` to cap a host GPU down to `target_usable_mib`."""
    return max(0, int(round(host_vram_mib - target_usable_mib)))


def simulate_vram_gate(
    *,
    host_vram_mib: float = DEFAULT_HOST_VRAM_MIB,
    slots: Iterable[int] = (1, 2, 4, 8),
    kv_per_slot_mib: float = 512.0,
    expert_pack_gib: float = 18.6,
    fixed_dense_mib: float = 2400.0,
    has_expert_borrow_fallback: bool = False,
    min_floor_16gb_pct: float = 40.0,
    min_floor_24gb_pct: float = 65.0,
    tier_ids: Iterable[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Simulate multi-slot KV growth across constrained 24 GB and 16 GB WDDM VRAM tiers."""
    slot_list = tuple(sorted({int(s) for s in slots if int(s) > 0}))
    if not slot_list:
        raise ValueError("slots must contain at least one positive integer.")

    expert_pack_mib = expert_pack_gib * 1024.0
    floor_overrides = {
        "16gb_wddm": min_floor_16gb_pct,
        "24gb_consumer": min_floor_24gb_pct,
    }
    wanted_ids = set(tier_ids) if tier_ids is not None else None

    selected_tiers: list[SimVramTier] = []
    for tier in DEFAULT_TIERS:
        if wanted_ids is not None and tier.id not in wanted_ids:
            continue
        selected_tiers.append(
            SimVramTier(
                id=tier.id,
                label=tier.label,
                usable_gib=tier.usable_gib,
                min_resident_expert_pct=floor_overrides.get(tier.id, tier.min_resident_expert_pct),
                oom_failure_class=tier.oom_failure_class,
                base_oom_failure_class=tier.base_oom_failure_class,
                floor_failure_class=tier.floor_failure_class,
            )
        )

    if not selected_tiers:
        raise ValueError("No valid simulated VRAM tiers selected.")

    metrics: dict[str, float] = {
        "host_vram_mib": round(host_vram_mib, 2),
        "expert_pack_gib": round(expert_pack_gib, 4),
        "fixed_dense_mib": round(fixed_dense_mib, 2),
        "kv_per_slot_mib": round(kv_per_slot_mib, 2),
        "has_expert_borrow_fallback": 1.0 if has_expert_borrow_fallback else 0.0,
    }

    tier_reports: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    primary_failure_class: str | None = None

    initial_slots = slot_list[0]

    for tier in selected_tiers:
        usable_mib = tier.usable_mib
        reserve_mib = compute_reserve_mib(host_vram_mib, usable_mib)
        metrics[f"reserve_mib_{tier.id}"] = float(reserve_mib)
        metrics[f"usable_mib_{tier.id}"] = float(usable_mib)

        # At boot (initial slot count), Strata pins as much of the expert pack as fits.
        boot_avail_for_experts = max(0.0, usable_mib - fixed_dense_mib - (initial_slots * kv_per_slot_mib))
        boot_resident_experts_mib = min(expert_pack_mib, boot_avail_for_experts)

        slot_rows: list[dict[str, Any]] = []
        max_deficit_mib = 0.0
        min_resident_pct = 100.0
        tier_passed = True

        for s in slot_list:
            kv_total_mib = s * kv_per_slot_mib
            avail_after_kv_mib = usable_mib - fixed_dense_mib - kv_total_mib

            if has_expert_borrow_fallback:
                if avail_after_kv_mib < 0.0:
                    # Even evicting 100% of experts cannot satisfy fixed_dense + KV.
                    active_experts_mib = 0.0
                    borrowed_mib = boot_resident_experts_mib
                    peak_vram_mib = fixed_dense_mib + kv_total_mib
                else:
                    active_experts_mib = min(boot_resident_experts_mib, avail_after_kv_mib)
                    borrowed_mib = max(0.0, boot_resident_experts_mib - active_experts_mib)
                    peak_vram_mib = fixed_dense_mib + active_experts_mib + kv_total_mib
            else:
                # Without borrow/return fallback, boot-resident experts stay pinned as slots grow.
                active_experts_mib = boot_resident_experts_mib
                borrowed_mib = 0.0
                peak_vram_mib = fixed_dense_mib + active_experts_mib + kv_total_mib

            headroom_mib = round(usable_mib - peak_vram_mib, 2)
            deficit_mib = round(max(0.0, peak_vram_mib - usable_mib), 2)
            resident_pct = (
                round((active_experts_mib / expert_pack_mib) * 100.0, 2)
                if expert_pack_mib > 0.0
                else 100.0
            )
            max_deficit_mib = max(max_deficit_mib, deficit_mib)
            min_resident_pct = min(min_resident_pct, resident_pct)

            slot_status = "pass"
            slot_failure_class: str | None = None
            slot_reason: str | None = None

            if deficit_mib > 0.0:
                tier_passed = False
                slot_status = "fail_oom"
                slot_failure_class = tier.oom_failure_class if s > 1 else tier.base_oom_failure_class
                slot_reason = (
                    f"{tier.label} @ {s} slots: peak {peak_vram_mib:.1f} MiB exceeds "
                    f"{usable_mib:.1f} MiB usable by {deficit_mib:.1f} MiB deficit "
                    f"(borrow_fallback={has_expert_borrow_fallback})."
                )
            elif has_expert_borrow_fallback and resident_pct < tier.min_resident_expert_pct:
                tier_passed = False
                slot_status = "fail_expert_floor"
                slot_failure_class = tier.floor_failure_class
                slot_reason = (
                    f"{tier.label} @ {s} slots: resident expert cache dropped to {resident_pct:.2f}% "
                    f"(below {tier.min_resident_expert_pct:.1f}% safety floor after borrowing "
                    f"{borrowed_mib:.1f} MiB for KV)."
                )

            if slot_failure_class is not None:
                if primary_failure_class is None:
                    primary_failure_class = slot_failure_class
                failures.append(
                    {
                        "tier": tier.id,
                        "slots": s,
                        "failure_class": slot_failure_class,
                        "deficit_mib": deficit_mib,
                        "resident_expert_pct": resident_pct,
                        "message": slot_reason,
                    }
                )

            metrics[f"headroom_mib_{tier.id}_s{s}"] = headroom_mib
            metrics[f"resident_pct_{tier.id}_s{s}"] = resident_pct

            slot_rows.append(
                {
                    "slots": s,
                    "kv_total_mib": round(kv_total_mib, 2),
                    "active_experts_mib": round(active_experts_mib, 2),
                    "borrowed_from_experts_mib": round(borrowed_mib, 2),
                    "peak_vram_mib": round(peak_vram_mib, 2),
                    "headroom_mib": headroom_mib,
                    "deficit_mib": deficit_mib,
                    "resident_expert_pct": resident_pct,
                    "status": slot_status,
                }
            )

        metrics[f"max_deficit_mib_{tier.id}"] = round(max_deficit_mib, 2)
        metrics[f"min_resident_pct_{tier.id}"] = round(min_resident_pct, 2)

        tier_reports.append(
            {
                **asdict(tier),
                "usable_mib": usable_mib,
                "vram_reserve_mib": reserve_mib,
                "host_smaller_than_tier": host_vram_mib < usable_mib,
                "passed": tier_passed,
                "max_deficit_mib": round(max_deficit_mib, 2),
                "min_resident_expert_pct_observed": round(min_resident_pct, 2),
                "cli_flag": f"--vram-reserve-mib {reserve_mib}",
                "slots": slot_rows,
            }
        )

    # Also compute unconstrained host headroom at max slots so callers see what 32 GB hides.
    max_s = slot_list[-1]
    host_peak_mib = fixed_dense_mib + min(expert_pack_mib, max(0.0, host_vram_mib - fixed_dense_mib)) + (
        max_s * kv_per_slot_mib
    )
    host_headroom_max_slots_mib = round(host_vram_mib - host_peak_mib, 2)
    metrics["host_headroom_max_slots_mib"] = host_headroom_max_slots_mib

    passed = len(failures) == 0
    commands = [
        f"strata --vram-reserve-mib {t['vram_reserve_mib']} "
        f"--slots {max_s}  # simulates {t['label']} on {host_vram_mib:.0f} MiB host"
        for t in tier_reports
    ]

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "passed": passed,
        "failure_class": primary_failure_class,
        "host_vram_mib": round(host_vram_mib, 2),
        "host_headroom_max_slots_mib": host_headroom_max_slots_mib,
        "has_expert_borrow_fallback": has_expert_borrow_fallback,
        "slots": list(slot_list),
        "kv_per_slot_mib": round(kv_per_slot_mib, 2),
        "expert_pack_gib": round(expert_pack_gib, 4),
        "fixed_dense_mib": round(fixed_dense_mib, 2),
        "tiers": tier_reports,
        "failures": failures,
        "commands": commands,
        "metrics": metrics,
    }
    return (0 if passed else 1), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static simulated 16 GB WDDM and 24 GB consumer multi-slot VRAM gate."
    )
    parser.add_argument(
        "--host-vram-mib",
        type=float,
        default=DEFAULT_HOST_VRAM_MIB,
        help="Host GPU total VRAM in MiB (default: 32607 for RTX 5090 32 GB).",
    )
    parser.add_argument(
        "--slots",
        type=str,
        default="1,2,4,8",
        help="Comma-separated concurrency slot counts to simulate (default: 1,2,4,8).",
    )
    parser.add_argument(
        "--kv-per-slot-mib",
        type=float,
        default=512.0,
        help="KV cache footprint per active slot in MiB (default: 512.0).",
    )
    parser.add_argument(
        "--expert-pack-gib",
        type=float,
        default=18.6,
        help="Total MoE expert weight size in GiB (default: 18.6).",
    )
    parser.add_argument(
        "--fixed-dense-mib",
        type=float,
        default=2400.0,
        help="Fixed dense layers + runtime overhead in MiB (default: 2400.0).",
    )
    parser.add_argument(
        "--has-expert-borrow-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Set true when runtime supports expert_cache borrow/return under KV growth.",
    )
    parser.add_argument(
        "--min-floor-16gb-pct",
        type=float,
        default=40.0,
        help="Minimum safe resident expert percentage on simulated 16 GB WDDM (default: 40.0).",
    )
    parser.add_argument(
        "--min-floor-24gb-pct",
        type=float,
        default=65.0,
        help="Minimum safe resident expert percentage on simulated 24 GB consumer (default: 65.0).",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default="24gb_consumer,16gb_wddm",
        help="Comma-separated simulated tiers to evaluate (default: 24gb_consumer,16gb_wddm).",
    )
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print ready-to-run `--vram-reserve-mib` CLI commands for GPU runs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report instead of concise summary.",
    )
    args = parser.parse_args(argv)

    slot_tuple = parse_slots(args.slots)
    tier_ids = [t.strip() for t in args.tiers.split(",") if t.strip()]

    exit_code, payload = simulate_vram_gate(
        host_vram_mib=args.host_vram_mib,
        slots=slot_tuple,
        kv_per_slot_mib=args.kv_per_slot_mib,
        expert_pack_gib=args.expert_pack_gib,
        fixed_dense_mib=args.fixed_dense_mib,
        has_expert_borrow_fallback=args.has_expert_borrow_fallback,
        min_floor_16gb_pct=args.min_floor_16gb_pct,
        min_floor_24gb_pct=args.min_floor_24gb_pct,
        tier_ids=tier_ids,
    )

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for tier in payload["tiers"]:
            status = "PASS" if tier["passed"] else "FAIL"
            slot_bits = ", ".join(
                f"s={r['slots']}:hdr={r['headroom_mib']:+.0f}MiB/res={r['resident_expert_pct']:.1f}%"
                for r in tier["slots"]
            )
            print(
                f"[{status}] {tier['label']} | {tier['cli_flag']} | "
                f"max_deficit={tier['max_deficit_mib']:.1f} MiB | {slot_bits}"
            )
        if args.print_commands:
            print("# Simulated VRAM commands:")
            for cmd in payload["commands"]:
                print(cmd)
        if not payload["passed"]:
            for item in payload["failures"]:
                print(f"FAIL [{item['failure_class']}]: {item['message']}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
