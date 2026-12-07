"""Which weights a prepared draft-layer runtime of a Qwen4 GGUF build was made from, so one made from older weights is made again once.

The draft layer (MTP) of the Qwen4-35B-A3B GGUF builds is not downloaded as a file.  Setup builds a runtime folder from Qwen's weights and keeps it for ever:

  * the six Unsloth quants: `mtp-rt`, built from the `mtp.*` tensors of Qwen/Qwen4-35B-A3B at the pinned revision (qwen4_family.HF_REVISION);
  * the three ISTA-DASLab GSQ-RCO quants: `mtp-rt-blk40`, built from the block blk.40 inside the model file's shard 1 (its pinned SHA-256).

Qwen replaced the draft layer's weights on 2026-12-07 (revision e45bb952, "Update MTP weights (1207)"), and ISTA-DASLab put the new block into their files the same
day.  An install made before that holds a runtime of the old weights: it works, but it drafts less well.  prepared_files.py cannot tell the two apart (the tool is the
same), so this module adds the other half of a stamp: the SOURCE.  `<rt>/.strata-drafter-source.json` names what the runtime was built from; `state` compares it with what
this Strata pins.  A runtime without that file was built before this, from the old weights.

Everything here only reads and writes small files beside the runtime.  Nothing touches weights; setup does the rebuild (setup.refresh_stale_drafter) and swaps the new folder in
only when it is whole (`swap`), so a rebuild that fails leaves the old runtime exactly as it was.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

STAMP_NAME = ".strata-drafter-source.json"
RETRY_NAME = ".strata-drafter-retry.json"
#: after a rebuild that failed (offline, a source that did not answer, no disk space) the launcher does not try again for this long; setup run by hand always tries
RETRY_AFTER_S = 6 * 3600


def expected(build) -> str | None:
    """The source a runtime of `build` must have been built from to be current, or None for a build whose draft layer this module does not track (the .strata tiers: their sidecar is co-trained;
    a Mac build: its own layout)."""
    from strata_control import qwen4_family as q4
    if build not in q4.GGUF_BUILDS:
        return None
    if q4.gguf_mtp_in_file(build):
        return "blk40-of:" + q4.GGUF_QUANTS[build]["shard1"][2]
    return "qwen4-bf16:" + q4.HF_REVISION


def read(rt) -> dict | None:
    try:
        data = json.loads((Path(rt) / STAMP_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def stamp(rt, source: str) -> None:
    """Record what the runtime in `rt` was built from.  Never raises (a folder that cannot be written reads as "old" next time: made again, which is safe)."""
    try:
        (Path(rt) / STAMP_NAME).write_text(json.dumps({"source": source, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
    except OSError:
        pass


def made_by_setup(rt) -> bool:
    """Was this folder made by setup (it has setup's prepared-file stamp)?  A runtime a person made by hand, or took from elsewhere, is never replaced."""
    from strata_control import prepared_files
    return prepared_files.stamp_path(Path(rt)).is_file()


def state(rt, build) -> str:
    """"missing" (no runtime), "current" (built from what this Strata pins), "old" (built from the earlier weights: made again), "own" (not made by setup, or a build this module does not track:
    left as it is)."""
    rt = Path(rt)
    if not (rt / "dense.bin").is_file():
        return "missing"
    want = expected(build)
    if want is None or not made_by_setup(rt):
        return "own"
    have = (read(rt) or {}).get("source")
    return "current" if have == want else "old"


def mark_failed(rt, why: str, now: float | None = None) -> None:
    try:
        (Path(rt) / RETRY_NAME).write_text(json.dumps({"at": time.time() if now is None else now, "why": str(why)[:300]}), encoding="utf-8")
    except OSError:
        pass


def clear_failed(rt) -> None:
    try:
        (Path(rt) / RETRY_NAME).unlink()
    except OSError:
        pass


def retry_blocked(rt, now: float | None = None) -> bool:
    """A rebuild failed less than RETRY_AFTER_S ago: the launcher leaves it for later (the old runtime keeps working)."""
    try:
        at = float(json.loads((Path(rt) / RETRY_NAME).read_text(encoding="utf-8")).get("at"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return 0 <= (time.time() if now is None else now) - at < RETRY_AFTER_S


def refresh_needed(cfg, now: float | None = None) -> bool:
    """Does the installed model's run config name a draft-layer runtime that setup made from the earlier weights, with the draft layer on, and no failed rebuild in the last RETRY_AFTER_S?
    True = run `setup.py --refresh-draft-layer` for it before the start.  Cheap: reads two small files."""
    from strata_control import draft_layer, qwen4_family as q4
    try:
        if not isinstance(cfg, dict) or draft_layer.is_off(cfg) or str(cfg.get(q4.MTP_MODE_KEY) or "").lower() == "off":
            return False
        build = q4.build_of_config(cfg)
        if not q4.is_gguf_build(build) or str(cfg.get("backend") or "").lower() == "metal" or cfg.get("own_gguf_dir"):
            return False                                           # a .strata tier, a Mac, the person's own files: not ours to rebuild
        key = cfg.get(q4.MTP_CONFIG_KEY)
        if not key or Path(str(key)).name != q4.gguf_mtp_rt_name(build):
            return False
        return state(key, build) == "old" and not retry_blocked(key, now)
    except Exception:                                              # noqa: BLE001 - never block a start over this
        return False


def recover(rt) -> None:
    """Undo a rebuild that was stopped between its two renames: `<rt>.old` without `<rt>` is the working runtime; a left-over `<rt>.new` is a half-made one."""
    rt = Path(rt)
    new, old = rt.with_name(rt.name + ".new"), rt.with_name(rt.name + ".old")
    if old.exists() and not rt.exists():
        try:
            os.replace(old, rt)
        except OSError:
            pass
    shutil.rmtree(new, ignore_errors=True)
    if old.exists() and rt.exists():
        shutil.rmtree(old, ignore_errors=True)


def swap(new, rt, keep=("draft_vocab*.bin",)) -> str | None:
    """Put the finished runtime folder `new` in the place of `rt`.  The old one is renamed away first and put back if the second rename fails, so `rt` is never missing at the end.  The
    person's draft-vocabulary subset (draft_vocab*.bin in the old folder) is carried over.  None when done, else a plain sentence (the old runtime is then in place)."""
    new, rt = Path(new), Path(rt)
    old = rt.with_name(rt.name + ".old")
    try:
        if rt.exists():
            for pattern in keep:
                for f in rt.glob(pattern):
                    if f.is_file() and not (new / f.name).exists():
                        shutil.copy2(f, new / f.name)
            shutil.rmtree(old, ignore_errors=True)
            os.replace(rt, old)
        try:
            os.replace(new, rt)
        except OSError:
            if old.exists() and not rt.exists():
                os.replace(old, rt)
            raise
    except OSError as e:
        return f"{rt.name} could not be replaced ({e.strerror or e}): the earlier one is used"
    shutil.rmtree(old, ignore_errors=True)
    return None
