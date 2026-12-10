"""#5723 + Live VRAM/RAM Residency Telemetry: the web page's Experts view.

Reads the optional STRP profile saved by `--expert-profile-save` AND (when available) the live atomic JSON
residency snapshot emitted by `--expert-residency-snapshot` (exact per-(layer, expert) VRAM vs RAM bitset,
per-layer byte sizes, KV grow state, adaptive tier status, dummy-profile detection, and quantized live heat).

Backward compatibility: when no live snapshot is present and no `expert_profile_save` is configured, returns
404 so legacy non-MoE / non-profiled configs behave identically to upstream #5723.
"""
from __future__ import annotations

import json
import math
import os
import struct

MAX_LAYERS = 512
MAX_EXPERTS = 4096
MAX_PAIRS = 1 << 20
MAX_SNAPSHOT_BYTES = 4 << 20
DEFAULT_EVERY_MIN = 10

_cache: dict = {}
_snap_cache: dict = {}


def parse(blob: bytes) -> dict | None:
    """{layers, experts, ranked, rank}: `rank` is layers * experts entries, row by row, each the pair's place among
    the ranked pairs (0 = first) or -1 for a pair the file does not rank. A pair named twice keeps its first place,
    so the places run 0 .. ranked - 1. None when the bytes are not a profile."""
    if len(blob) < 24 or blob[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack_from("<5I", blob, 4)
    if not (0 < nl <= MAX_LAYERS and 0 < ne <= MAX_EXPERTS and n <= min(MAX_PAIRS, nl * ne)) or len(blob) < 24 + 4 * n:
        return None
    rank = [-1] * (nl * ne)
    ranked = 0
    for layer, expert in struct.iter_unpack("<HH", blob[24:24 + 4 * n]):
        if layer < nl and expert < ne and rank[layer * ne + expert] < 0:
            rank[layer * ne + expert] = ranked
            ranked += 1
    return {"layers": nl, "experts": ne, "ranked": ranked, "rank": rank}


def is_dummy_identity_rank(rank: list[int], layers: int, experts: int) -> bool:
    """True when rank[l*experts + e] == l*experts + e for every cell (uncalibrated sequential STRP table)."""
    n = layers * experts
    if n <= 1 or len(rank) != n:
        return False
    return all(rank[i] == i for i in range(n))


def _load_snapshot(path: str | None) -> dict | None:
    if not isinstance(path, str) or not path.strip():
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_size <= 0 or st.st_size > MAX_SNAPSHOT_BYTES:
        return None
    key = (path, st.st_size, st.st_mtime_ns)
    if _snap_cache.get("key") != key:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        nl = data.get("layers")
        ne = data.get("experts")
        if (isinstance(nl, bool) or isinstance(ne, bool) or not isinstance(nl, int) or not isinstance(ne, int)
                or not (0 < nl <= MAX_LAYERS and 0 < ne <= MAX_EXPERTS)):
            return None
        bits_hex = data.get("resident_bits_hex")
        if not isinstance(bits_hex, str) or len(bits_hex) < ((nl * ne + 7) // 8) * 2:
            return None
        layer_bytes = data.get("layer_bytes") if isinstance(data.get("layer_bytes"), list) else []
        layer_res = data.get("layer_resident") if isinstance(data.get("layer_resident"), list) else []
        vram_bytes = 0
        total_bytes = 0
        def _safe_int(val, default: int = 0) -> int:
            if val is None or isinstance(val, bool):
                return default
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        clean_layer_bytes = [max(0, _safe_int(x)) for x in layer_bytes] if len(layer_bytes) == nl else []
        clean_layer_res = [max(0, _safe_int(x)) for x in layer_res] if len(layer_res) == nl else []
        if clean_layer_bytes and clean_layer_res:
            for l_idx in range(nl):
                vram_bytes += clean_layer_bytes[l_idx] * clean_layer_res[l_idx]
                total_bytes += clean_layer_bytes[l_idx] * ne
        raw_upd = data.get("updated_at")
        clean_upd = float(raw_upd) if isinstance(raw_upd, (int, float)) and not isinstance(raw_upd, bool) and math.isfinite(raw_upd) else None
        res_cnt = max(0, _safe_int(data.get("resident_count")))
        enriched = {
            "version": _safe_int(data.get("version"), 1),
            "updated_at": clean_upd,
            "reason": str(data.get("reason") or "unknown"),
            "layers": nl,
            "experts": ne,
            "total_pairs": nl * ne,
            "total_slots": max(0, _safe_int(data.get("total_slots"))),
            "resident_count": res_cnt,
            "offloaded_count": max(0, _safe_int(data.get("offloaded_count"), max(0, nl * ne - res_cnt))),
            "kv_cells": max(0, _safe_int(data.get("kv_cells"))),
            "kv_grow_on": bool(data.get("kv_grow_on", False)),
            "adapt_active": bool(data.get("adapt_active", False)),
            "is_dummy_profile": bool(data.get("is_dummy_profile", False)),
            "profile_path": str(data.get("profile_path") or ""),
            "layer_bytes": clean_layer_bytes,
            "layer_resident": clean_layer_res,
            "vram_mib": round(vram_bytes / (1024 * 1024), 1) if vram_bytes > 0 else None,
            "ram_mib": round(max(0, total_bytes - vram_bytes) / (1024 * 1024), 1) if total_bytes > 0 else None,
            "resident_bits_hex": bits_hex,
            "heat_u8_hex": str(data.get("heat_u8_hex") or ""),
        }
        _snap_cache.clear()
        _snap_cache.update(key=key, snap=enriched)
    return _snap_cache.get("snap")


def _extract_profile_path(cfg: dict | None) -> str | None:
    if not isinstance(cfg, dict):
        return None
    args = cfg.get("args")
    if isinstance(args, list) and "--expert-profile" in args[:-1]:
        idx = args.index("--expert-profile") + 1
        val = args[idx]
        if isinstance(val, str) and val.strip():
            return val if os.path.isabs(val) else os.path.join(cfg.get("cwd") or ".", val)
    return None


def view(cfg: dict | None, snapshot_path: str | None = None, runtime: dict | None = None) -> tuple[int, dict]:
    """Answer GET /api/expert-heat for a run config + optional live residency snapshot and runtime metrics.

    Returns 404 when neither `expert_profile_save` nor a live residency snapshot is configured/available.
    """
    save = (cfg or {}).get("expert_profile_save")
    has_save = isinstance(save, str) and bool(save.strip())
    cfg_snap = (cfg or {}).get("expert_residency_snapshot")
    eff_snap_path = snapshot_path or (cfg_snap if isinstance(cfg_snap, str) and cfg_snap.strip() else None)
    if eff_snap_path and not os.path.isabs(eff_snap_path):
        eff_snap_path = os.path.join((cfg or {}).get("cwd") or ".", eff_snap_path)
    live = _load_snapshot(eff_snap_path)

    if not has_save and live is None:
        return 404, {"error": {"message": "this model does not save its expert profile (expert_profile_save in its config)"}}

    every = (cfg or {}).get("expert_profile_save_every", DEFAULT_EVERY_MIN)
    if isinstance(every, bool) or not isinstance(every, (int, float)) or every < 0:
        every = DEFAULT_EVERY_MIN

    head: dict = {"configured": True, "every_min": every, "saved_at": None}
    profile_body: dict = {}

    # Read STRP rank table from expert_profile_save (preferred) or fall back to --expert-profile when live snapshot is active.
    strp_path = None
    if has_save:
        strp_path = save if os.path.isabs(save) else os.path.join((cfg or {}).get("cwd") or ".", save)
    elif live is not None:
        p = live.get("profile_path") or _extract_profile_path(cfg)
        if p:
            strp_path = p if os.path.isabs(p) else os.path.join((cfg or {}).get("cwd") or ".", p)

    if strp_path:
        try:
            st = os.stat(strp_path)
        except OSError:
            st = None
        if st is not None:
            if st.st_size > 24 + 4 * MAX_PAIRS:
                profile_body = {"saved_at": st.st_mtime, "error": "the saved profile is too large to show"}
            else:
                key = (strp_path, st.st_size, st.st_mtime_ns)
                if _cache.get("key") != key:
                    try:
                        with open(strp_path, "rb") as f:
                            blob = f.read(24 + 4 * MAX_PAIRS)
                    except OSError:
                        blob = None
                    if blob is not None:
                        _cache.clear()
                        _cache.update(key=key, parsed=parse(blob))
                parsed = _cache.get("parsed") if _cache.get("key") == key else None
                if parsed is None:
                    if has_save:
                        profile_body = {"saved_at": st.st_mtime, "error": "the saved file is not an expert profile"}
                else:
                    profile_body = {"saved_at": st.st_mtime, **parsed}

    if live is not None and "layers" in profile_body and (
        profile_body.get("layers") != live["layers"] or profile_body.get("experts") != live["experts"]
    ):
        # Drop stale STRP rank table from a different model geometry so live snapshot dimensions govern.
        profile_body = {}
    body = {**head, **profile_body}
    if live is not None:
        live_out = dict(live)
        if isinstance(runtime, dict):
            for k in ("hit_rate", "pcie_share", "experts_streamed", "expert_slots"):
                if runtime.get(k) is not None:
                    live_out[k] = runtime[k]
        if not live_out.get("is_dummy_profile") and "rank" in body and "layers" in body and "experts" in body:
            live_out["is_dummy_profile"] = is_dummy_identity_rank(body["rank"], body["layers"], body["experts"])
        body["live"] = live_out
        body["layers"] = live_out["layers"]
        body["experts"] = live_out["experts"]
    return 200, body
