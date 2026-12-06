"""Which streamed model to run, and how fast it will be, from arithmetic alone.

This is the portable half of the tuning: no Metal, no macOS, no probes.  Given
the RAM a machine has, the ceiling the person set, and the context they want, it
says how much expert arena is left, which models fit that arena best, and the
decode speed the measured streaming model predicts.

The speed model is calibrated on this fork's own logs (a 16 GB M5 streaming a
37.6 GB MoE at 5.5-6.7 tok/s with a 0.8 GB arena): one decode step costs
`0.011 s` of GPU work plus the time to read the experts the arena missed,
`0.8 GB` of misses costing about `0.164 s`.  So

    tps ~= 1 / (0.011 + miss_fraction * active_gb_per_token / 4.9)

with 4.9 GB/s the measured read rate.  It is a planning number, not a promise:
`docs/MACHINE_BUDGET.md` says so too.
"""
from __future__ import annotations

from dataclasses import dataclass

GPU_FLOOR_S = 0.011          # one decode step's GPU work, s
READ_GBPS = 4.9              # measured expert read rate, GB/s


@dataclass(frozen=True)
class ModelSpec:
    """A model as streaming sees it: total bytes, bytes routed per token."""
    name: str
    total_gb: float          # the model file(s)
    expert_gb: float         # the routed-expert part of it (what streams)
    active_gb: float         # expert bytes read per token on a full miss


@dataclass(frozen=True)
class Tier:
    model: ModelSpec
    arena_gb: float
    resident_fraction: float
    expected_tps: float


# Sizes are from the files on disk or the publisher's file list; active_gb is
# top_k/experts of expert_gb, which is exact for a uniform MoE.
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("Qwen3.8-Flash-Next Q2_0", total_gb=37.6, expert_gb=35.0, active_gb=0.80),
    ModelSpec("Qwen4-35B-A3B UD-Q2_K_XL", total_gb=27.7, expert_gb=25.0, active_gb=0.60),
    ModelSpec("Inkling-2-Mini SQ-15", total_gb=13.36, expert_gb=11.4, active_gb=0.65),
    ModelSpec("Qwen3-30B-A3B UD-IQ2_M", total_gb=10.10, expert_gb=9.0, active_gb=0.35),
)


def predict_tps(arena_gb: float, model: ModelSpec) -> float:
    """Decode speed with `arena_gb` of this model's experts resident."""
    if model.expert_gb <= 0:
        return 1.0 / GPU_FLOOR_S
    resident = max(0.0, min(float(arena_gb), model.expert_gb))
    miss = 1.0 - resident / model.expert_gb
    return 1.0 / (GPU_FLOOR_S + miss * model.active_gb / READ_GBPS)


def arena_for(ram_gb: float, cap_gb: float | None, ctx_tokens: int, *, base_gb: float,
              kv_gb_per_1k: float = 0.0164) -> float:
    """GB the expert arena gets: the cap, minus the fixed parts and the context."""
    total = float(cap_gb) if cap_gb else max(0.0, float(ram_gb) - max(7.0, 0.15 * float(ram_gb)))
    return max(0.0, total - float(base_gb) - (float(ctx_tokens) / 1000.0) * kv_gb_per_1k)


def rank(ram_gb: float, cap_gb: float | None, ctx_tokens: int, *, base_gb: float = 2.5,
         catalog: tuple[ModelSpec, ...] = CATALOG) -> list[Tier]:
    """Every model, best predicted speed first, for this machine and context."""
    arena = arena_for(ram_gb, cap_gb, ctx_tokens, base_gb=base_gb)
    tiers = [
        Tier(m, arena, min(1.0, arena / m.expert_gb) if m.expert_gb else 1.0, predict_tps(arena, m))
        for m in catalog
    ]
    return sorted(tiers, key=lambda t: t.expected_tps, reverse=True)


def best(ram_gb: float, cap_gb: float | None, ctx_tokens: int, *,
         min_tps: float = 7.0, base_gb: float = 2.5,
         catalog: tuple[ModelSpec, ...] = CATALOG) -> Tier | None:
    """The strongest model that still clears `min_tps` (the catalog is ordered
    strongest first), or the fastest one when none does."""
    tiers = rank(ram_gb, cap_gb, ctx_tokens, base_gb=base_gb, catalog=catalog)
    order = {m.name: i for i, m in enumerate(catalog)}
    for t in sorted(tiers, key=lambda t: order[t.model.name]):
        if t.expected_tps >= min_tps:
            return t
    return tiers[0] if tiers else None
