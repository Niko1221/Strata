"""Safe planning and deletion of an installed model's local files from disk (#10925).

Safety invariants:
  * Never touches files while any Strata engine is running (unless caller verified stopped).
  * Never deletes files inside a Hugging Face Hub cache (`discovery.in_hf_cache`).
  * Never deletes user-supplied external weights (custom builds or files outside Strata's managed
    `models/` / `packs/` folders): for those, only Strata's run config and sidecars can be removed.
  * Never deletes files or folders still referenced by any other installed model's run config
    (e.g., shared PLE tables, shared mmproj, shared draft layers).
  * Never deletes `models/`, `packs/`, or the data folder itself — only prunes empty subdirectories
    below them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

from strata_control import custom_models, discovery, model_reset, qwen4_family

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)


class ModelDeleteError(RuntimeError):
    """Plain-English refusal when a model's files cannot be deleted safely."""


def _norm(path: Path) -> str:
    try:
        return os.path.normcase(str(path.resolve()))
    except OSError:
        return os.path.normcase(str(path.absolute()))


def _is_under(child: Path, parent: Path) -> bool:
    try:
        c = child.resolve()
        p = parent.resolve()
    except OSError:
        c = child.absolute()
        p = parent.absolute()
    return c != p and p in c.parents


def _managed_subtrees(data_dir: Path | None, extra_roots: list[Path] | None = None) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(data_dir)
    for r in (extra_roots or []):
        candidates.append(Path(r))
    for d in candidates:
        for sub in ("models", "Models", "packs", "Packs"):
            p = d / sub
            key = _norm(p)
            if key not in seen:
                seen.add(key)
                roots.append(p)
    return roots


def _expand_gguf_shards(path: Path) -> list[Path]:
    """Expand a multi-shard GGUF path to all sibling shards present on disk."""
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, _idx, total_s, ext = m.groups()
    total = int(total_s)
    if total < 2 or total > 1000:
        return [path]
    out: list[Path] = []
    for i in range(1, total + 1):
        cand = path.parent / f"{prefix}-{i:05d}-of-{total:05d}{ext}"
        if cand.exists() or cand == path:
            out.append(cand)
    return out or [path]


def _file_sidecars(path: Path) -> list[Path]:
    """Download/setup sidecars belonging exclusively to `path`."""
    out: list[Path] = []
    for suf in (".done", ".part", ".part.chunks", ".part.src", ".bad"):
        cand = path.with_name(path.name + suf)
        if cand.is_file():
            out.append(cand)
    return out


def _dir_bytes(folder: Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(folder):
            for fn in files:
                try:
                    total += (Path(root) / fn).stat().st_size
                except OSError:
                    continue
    except OSError:
        pass
    return total


def _family_companions(cfg: dict) -> list[Path]:
    """Optional shared/exclusive companion files for DeepSeek-V4.1, Muse-Glimmer, and NemoChonk."""
    args = [str(a) for a in (cfg.get("args") or [])]
    out: list[Path] = []
    seen: set[str] = set()
    specs = (
        ("dsv41_engram", "--engram", (".gguf",)),
        ("dsv41_dspark", "--dspark-gguf", (".gguf",)),
        ("dsv41_mmproj", "--mmproj", (".gguf",)),
        ("glimmer_draft", "--draft", (".gguf",)),
        ("glimmer_mmproj", "--mmproj", (".gguf",)),
        ("hy4_engram", "--engram", (".gguf", ".strata")),
        ("hy4_vision", "--vision-shard", (".gguf",)),
        ("hy4_dfly", "--draft-model", (".gguf",)),
        ("nemochonk_dmtp5", "--dmtp5", (".strata",)),
        ("nemochonk_dmtp5", "--spec-pack", (".strata",)),
        ("nemochonk_vision", "--vision", (".strata",)),
    )
    for key, flag, exts in specs:
        for raw in (cfg.get(key), discovery._flag_value(args, flag)):
            if not isinstance(raw, str) or not raw.strip():
                continue
            p = Path(raw)
            if p.suffix.lower() not in exts:
                continue
            k = _norm(p)
            if k not in seen:
                seen.add(k)
                out.append(p)
    return out


def _weight_files(cfg: dict, fp: discovery.Footprint) -> list[Path]:
    """The weight files of one installed model: all shards of a split GGUF, and Qwen4's downloaded shard 1."""
    args = [str(a) for a in (cfg.get("args") or [])]
    qwen4 = str(cfg.get("arch") or "").lower() == "qwen4exp_q4_lite"
    # Only Qwen4: Swift names the same shard 1 on --native and --ple-gguf, and its shard 2 is its own.
    ple = discovery._flag_value(args, "--ple-gguf") if qwen4 else None
    out: list[Path] = []
    for w in fp.weights:
        # A Qwen4 PLE table is named like shard 2 of a build: shard 1 of that name is another model's file.
        out.extend([w] if ple and w == Path(ple) else _expand_gguf_shards(w))
    if qwen4:
        # --native names the trunk view; the download it was cut from sits beside it (or in the person's own folder).
        native = discovery._flag_value(args, "--native")
        build = qwen4_family.build_of_gguf_file(native)
        if build:
            mapped = (cfg.get("own_gguf_files") or {}).get("shard1")
            folder = Path(cfg.get("own_gguf_dir") or Path(native).parent)
            out.append(Path(mapped or folder / qwen4_family.GGUF_QUANTS[build]["shard1"][0]))
    return out


def _file_identity(path: Path) -> tuple[int, int] | None:
    """Stable filesystem identity `(st_dev, st_ino)` for hardlink-safe shared-file detection (e.g. deduplicated Hy4.1 Shard 2)."""
    try:
        st = path.stat()
        if st.st_ino:
            return (int(st.st_dev), int(st.st_ino))
    except OSError:
        pass
    return None


def _referenced_paths_and_idents(cfg: dict, cfg_path: Path) -> tuple[set[str], set[tuple[int, int]]]:
    """Normalized paths and filesystem identities of every weight, pack, and companion file referenced by `cfg`."""
    refs: set[str] = set()
    idents: set[tuple[int, int]] = set()
    fp = discovery.footprint(cfg, cfg_path)
    all_paths: list[Path] = list(_weight_files(cfg, fp))
    if fp.pack is not None:
        all_paths.append(fp.pack)
    if fp.mmproj is not None:
        all_paths.append(fp.mmproj)
    if fp.mtp is not None:
        all_paths.append(fp.mtp)
    all_paths.extend(_family_companions(cfg))
    for p in all_paths:
        refs.add(_norm(p))
        ident = _file_identity(p)
        if ident is not None:
            idents.add(ident)
    return refs, idents


def _referenced_paths(cfg: dict, cfg_path: Path) -> set[str]:
    """Normalized paths of every weight, pack, and vision file referenced by `cfg`."""
    return _referenced_paths_and_idents(cfg, cfg_path)[0]


def _all_other_configs(config_path: Path, explicit: list[Path] | None = None) -> list[Path]:
    me = _norm(config_path)
    if explicit is not None:
        return [Path(p) for p in explicit if _norm(Path(p)) != me]
    found: list[Path] = []
    seen: set[str] = {me}
    places: list[Path] = [config_path.parent]
    try:
        for pl in discovery.places():
            p = getattr(pl, "path", pl)
            if p:
                places.append(Path(p))
    except Exception:  # noqa: BLE001
        pass
    for place in places:
        try:
            for p in discovery.config_files(place):
                k = _norm(p)
                if k not in seen:
                    seen.add(k)
                    found.append(p)
        except OSError:
            continue
    return found


def format_bytes(n: int) -> str:
    """Human-readable disk size for confirmation dialogs."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f} GB"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.0f} MB"
    if n > 0:
        return "< 1 MB"
    return "0 MB"


def plan_delete(config_path: str | os.PathLike[str], *, all_configs: list[Path] | None = None,
                managed_roots: list[Path] | None = None) -> dict[str, Any]:
    """Plan what deleting an installed model removes from Strata and (optionally) from disk.

    Pure inspection — deletes nothing.
    """
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise ModelDeleteError(f"Run config not found: {cfg_path}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ModelDeleteError(f"Could not read {cfg_path.name}: {exc}") from None
    if not isinstance(cfg, dict):
        raise ModelDeleteError(f"Invalid run config: {cfg_path.name}")

    fp = discovery.footprint(cfg, cfg_path)
    is_custom = custom_models.is_custom_cfg(cfg)
    own_external = is_custom or bool(cfg.get("own_gguf_dir"))

    # Collect everything referenced by any OTHER installed model so shared files (including deduplicated Hy4.1 Shard 2) are never deleted.
    shared_refs: set[str] = set()
    shared_idents: set[tuple[int, int]] = set()
    for other in _all_other_configs(cfg_path, all_configs):
        try:
            ocfg = json.loads(other.read_text(encoding="utf-8-sig"))
            if isinstance(ocfg, dict):
                orefs, oidents = _referenced_paths_and_idents(ocfg, other)
                shared_refs.update(orefs)
                shared_idents.update(oidents)
        except (OSError, ValueError):
            continue

    subtrees = _managed_subtrees(fp.data_dir, managed_roots)

    def _is_managed(p: Path) -> bool:
        if discovery.in_hf_cache(p):
            return False
        return any(_is_under(p, root) for root in subtrees)

    config_files: list[Path] = [cfg_path, *model_reset.sidecars(cfg_path)]
    disk_files: list[Path] = []
    disk_dirs: list[Path] = []
    kept_shared: list[Path] = []
    kept_external: list[Path] = []
    seen_targets: set[str] = set()

    def _consider_file(p: Path, *, allow_external: bool = False) -> None:
        if not p.is_file():
            return
        k = _norm(p)
        if k in seen_targets:
            return
        seen_targets.add(k)
        ident = _file_identity(p)
        if k in shared_refs or (ident is not None and ident in shared_idents):
            kept_shared.append(p)
            return
        if not allow_external and (own_external or not _is_managed(p)):
            kept_external.append(p)
            return
        disk_files.append(p)
        for sc in _file_sidecars(p):
            sk = _norm(sc)
            if sk not in seen_targets and sk not in shared_refs:
                seen_targets.add(sk)
                disk_files.append(sc)

    for w in _weight_files(cfg, fp):
        _consider_file(w)

    if fp.pack is not None and fp.pack.exists():
        pk = _norm(fp.pack)
        if pk in shared_refs:
            kept_shared.append(fp.pack)
        elif _is_managed(fp.pack):
            if fp.pack.is_dir():
                disk_dirs.append(fp.pack)
            elif fp.pack.is_file():
                _consider_file(fp.pack, allow_external=True)
        else:
            kept_external.append(fp.pack)

    if fp.mmproj is not None and fp.mmproj.is_file():
        _consider_file(fp.mmproj)

    for comp in _family_companions(cfg):
        if comp.is_file():
            _consider_file(comp)

    disk_bytes = 0
    for f in disk_files:
        try:
            disk_bytes += f.stat().st_size
        except OSError:
            continue
    for d in disk_dirs:
        disk_bytes += _dir_bytes(d)

    display_paths: list[str] = []
    for p in [*disk_dirs, *disk_files]:
        if p.name.endswith((".done", ".part", ".chunks", ".src", ".bad")):
            continue
        parent_s = str(p.parent) if p.is_file() else str(p)
        if parent_s not in display_paths:
            display_paths.append(parent_s)

    return {
        "config": cfg_path,
        "config_files": config_files,
        "data_dir": fp.data_dir,
        "managed_subtrees": subtrees,
        "disk_files": disk_files,
        "disk_dirs": disk_dirs,
        "disk_bytes": disk_bytes,
        "can_delete_disk": bool(disk_files or disk_dirs),
        "kept_shared": kept_shared,
        "kept_external": kept_external,
        "is_custom": is_custom,
        "display_paths": display_paths,
        "model_name": str(cfg.get("model_name") or cfg_path.stem),
    }


def _prune_empty(start: Path, stops: list[Path]) -> None:
    """Remove empty parent directories strictly inside one of `stops`, never removing `stops` themselves."""
    stop_norms = {_norm(s) for s in stops}
    cur = start
    for _ in range(12):
        if _norm(cur) in stop_norms or not any(_is_under(cur, s) for s in stops):
            return
        try:
            if cur.is_dir() and not any(cur.iterdir()):
                cur.rmdir()
                cur = cur.parent
                continue
        except OSError:
            return
        return


def _is_model_running(config_path: Path) -> bool:
    """True while any Strata engine is serving (which model it runs is not always known), or when the check itself fails."""
    try:
        from strata_control import updater
        return bool(updater.serving_now())
    except Exception:  # noqa: BLE001
        return True


def apply_delete(plan: dict[str, Any], *, delete_files: bool = False,
                 running_check: Callable[[Path], bool] | None = None) -> dict[str, Any]:
    """Execute a plan from `plan_delete`.

    When ``delete_files`` is False, only Strata's run config and sidecars are deleted.
    When ``delete_files`` is True, exclusive Strata-managed weight files and packs are also deleted from disk.
    """
    cfg_path = Path(plan["config"])
    check = _is_model_running if running_check is None else running_check
    if delete_files and check(cfg_path):
        raise ModelDeleteError("A Strata model is running. Stop it before deleting model files from disk.")

    deleted_files: list[Path] = []
    deleted_dirs: list[Path] = []
    deleted_config: list[Path] = []
    bytes_freed = 0
    subtrees: list[Path] = [Path(p) for p in (plan.get("managed_subtrees") or [])]

    if delete_files:
        for f in plan.get("disk_files") or []:
            fp = Path(f)
            if not fp.is_file():
                continue
            try:
                sz = fp.stat().st_size
                fp.unlink()
                deleted_files.append(fp)
                bytes_freed += sz
                _prune_empty(fp.parent, subtrees)
            except OSError as exc:
                raise ModelDeleteError(f"Could not delete {fp.name}: {exc}") from None
        for d in plan.get("disk_dirs") or []:
            dp = Path(d)
            if not dp.is_dir():
                continue
            try:
                sz = _dir_bytes(dp)
                shutil.rmtree(dp)
                deleted_dirs.append(dp)
                bytes_freed += sz
                _prune_empty(dp.parent, subtrees)
            except OSError as exc:
                raise ModelDeleteError(f"Could not delete {dp.name}: {exc}") from None

    for cf in plan.get("config_files") or []:
        cp = Path(cf)
        if cp.is_file():
            try:
                cp.unlink()
                deleted_config.append(cp)
            except OSError as exc:
                raise ModelDeleteError(f"Could not remove {cp.name}: {exc}") from None

    return {
        "deleted_config": [str(p) for p in deleted_config],
        "deleted_files": [str(p) for p in deleted_files],
        "deleted_dirs": [str(p) for p in deleted_dirs],
        "bytes_freed": bytes_freed,
        "kept_shared": [str(p) for p in (plan.get("kept_shared") or [])],
        "kept_external": [str(p) for p in (plan.get("kept_external") or [])],
    }
