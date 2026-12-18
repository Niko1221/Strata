"""Hardware fit and asymmetric dual-GPU placement planner for Mistral 5 NemoChonk (`strata-nemochonk`)."""

from __future__ import annotations

DEFAULT_CONTEXT = 8192
MAX_CONTEXT = 1048576
CONTEXTS = (4096, 8192, 16384, 32768, 65536)

DENSE_PLUS_KV_GIB = 8.6
MODEL_TOTAL_GIB = 63.33


def _cc_tuple(gpu: dict) -> tuple[int, int]:
    cc = str(gpu.get("compute_cap") or gpu.get("cc") or "")
    if "." in cc:
        parts = cc.split(".", 1)
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            pass
    sm = gpu.get("sm") or gpu.get("sm_version") or gpu.get("arch") or 0
    try:
        sm_i = int(sm)
        return (sm_i // 10, sm_i % 10) if sm_i >= 10 else (0, 0)
    except (TypeError, ValueError):
        return (0, 0)


def _vram_gib(gpu: dict) -> float:
    for k in ("vram_gb", "vram_gib", "memory_gb", "gb"):
        v = gpu.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    mb = gpu.get("vram_mib") or gpu.get("memory_mib") or 0
    try:
        return float(mb) / 1024.0
    except (TypeError, ValueError):
        return 0.0


def asymmetric_pair(gpus: list[dict]) -> dict | None:
    """Detect whether a 2-GPU CUDA pair is asymmetric (e.g. RTX 5080 + RTX 4060 Ti).
    Returns {primary, peer, reason} with the stronger GPU as primary, or None when symmetric."""
    if len(gpus) != 2:
        return None
    g0, g1 = gpus[0], gpus[1]
    id0 = int(g0.get("index", 0))
    id1 = int(g1.get("index", 1))
    cc0, cc1 = _cc_tuple(g0), _cc_tuple(g1)
    v0, v1 = _vram_gib(g0), _vram_gib(g1)
    bw0 = float(g0.get("bw_gbps") or 0.0)
    bw1 = float(g1.get("bw_gbps") or 0.0)

    vram_diff = abs(v0 - v1) > 0.15 * max(v0, v1, 1.0)
    cc_diff = (cc0 != (0, 0) and cc1 != (0, 0) and cc0 != cc1)
    bw_diff = (bw0 > 0 and bw1 > 0 and abs(bw0 - bw1) > 0.25 * max(bw0, bw1))
    if not (vram_diff or cc_diff or bw_diff):
        return None

    score0 = (cc0[0] * 100 + cc0[1], v0, bw0)
    score1 = (cc1[0] * 100 + cc1[1], v1, bw1)
    primary, peer = (id0, id1) if score0 >= score1 else (id1, id0)
    return {
        "primary": primary,
        "peer": peer,
        "reason": "asymmetric compute/VRAM/bandwidth pair; keeping dense/GDP/DSA on primary and MoE tier on peer",
    }


def plan_nemochonk(
    gpus: list[dict],
    ram_gb: float = 64.0,
    *,
    ctx: int = DEFAULT_CONTEXT,
    mtp: bool = True,
    promote: int = 3,
    gguf: bool = False,
) -> dict:
    """Build recommended `strata-nemochonk` launch plan & CLI args for the detected hardware."""
    asym = asymmetric_pair(gpus)
    args: list[str] = ["--ctx", str(ctx), "--promote", str(promote)]
    if mtp and not gguf:
        args += ["--mtp", "1", "--mtp-depth", "3"]
    else:
        args += ["--mtp", "0"]

    if asym is not None:
        mode = "peer_direct"
        args = [
            "--gpus", "1",
            "--gpu-ids", str(asym["primary"]),
            "--peer-device", str(asym["peer"]),
            "--peer-direct", "1",
            *args,
        ]
        note = f"Asymmetric dual-GPU: primary={asym['primary']}, peer={asym['peer']} (direct PCIe signal)"
    elif len(gpus) >= 2:
        mode = "split_pipeline"
        ids = ",".join(str(int(g.get("index", i))) for i, g in enumerate(gpus[:2]))
        args = ["--gpus", "2", "--gpu-ids", ids, *args]
        note = "Symmetric dual-GPU pipeline split"
    else:
        mode = "single_gpu"
        gid = str(int(gpus[0].get("index", 0))) if gpus else "0"
        args = ["--gpus", "1", "--gpu-ids", gid, *args]
        note = "Single-GPU + Host RAM MoE overlap"

    total_vram = sum(_vram_gib(g) for g in gpus[:2]) if gpus else 16.0
    est_ram_needed = max(0.0, MODEL_TOTAL_GIB - max(0.0, total_vram - DENSE_PLUS_KV_GIB))
    return {
        "mode": mode,
        "args": args,
        "ctx": ctx,
        "mtp": bool(mtp and not gguf),
        "promote": promote,
        "ram_needed_gb": round(est_ram_needed, 1),
        "ram_ok": ram_gb >= est_ram_needed * 0.9,
        "note": note,
    }
