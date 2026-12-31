"""The child process of a download item: fetch the files of a job spec with setup.py's own downloader, and say what happens as jsonl events.

    python -c "... download_files.main(SPEC.json)"

The spec is {"files": [{name, to, bytes, sha256, key, skip}], family, model}. For each file that is not whole yet it calls setup.download() (resumable:
the finished pieces are kept in <name>.part.chunks, so a stopped download continues) and then setup.verify_sha256() when the file has a pinned hash (its
"Verifying <name>" progress events come from there). Events on stdout, one JSON line each: {"event": "progress", "label", "done_bytes", "total_bytes"}
(setup's own), {"event": "file", "name", "state": "downloading" | "done"}, {"event": "error", "message"}. The files' finish marks are kept in Strata's own
marks/ folder (setup.own_files_in): nothing but the file itself, and its .part pieces while it is coming, is written in the folder the person chose.

Exit codes: 0 every file is whole, 1 a download or a check failed, 2 no source for a file.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


def urls_for(setup, spec: dict, f: dict) -> list[str]:
    """Where one file of a scan comes from, from its key "family|model|role|name" (the sources are the product's own tables, never in the scan's output)."""
    parts = str(f.get("key") or "").split("|")
    family, model, role = (parts[0], parts[1], parts[2]) if len(parts) >= 4 else (spec.get("family"), spec.get("model"), f.get("role"))
    name = f["name"]
    try:
        from strata_control import qwen4_family
        if family == qwen4_family.FAMILY:
            if model in qwen4_family.GGUF_BUILDS and role in ("shard1", "shard2", "mmproj", "mtp", *(o["role"] for o in qwen4_family.GGUF_PLE_OPTIONS.values())):
                return list(setup.qwen4_gguf_urls(role, model))
            return list(setup.qwen4_repo_plan(name)[0])         # the hosts in the order of the Download source setting (see plain_qwen4_repo_file)
        own = (getattr(setup, "OWN_PATH_FAMILIES", None) or {}).get(family)
        if own:
            base = own["mmproj_hf"] if role == "mmproj" and own.get("mmproj_hf") else own["hf"]
            return [base + name]
        fam = (getattr(setup, "FAMILIES", None) or {}).get(family)
        if fam:
            if role == "mmproj":
                return [(fam.get("mmproj_hf") or fam["hf"]) + name]
            if model and hasattr(setup, "model_hf"):
                return [setup.model_hf(fam, model) + name]
            return [fam["hf"] + name]
        if family == "hy4-flash":
            from strata_control import hy4_gguf, hy4_family
            if name in hy4_gguf.FILES or hy4_gguf.is_build(model):
                return [hy4_gguf.url_of(name)]
            out = []
            for src in hy4_family.sources():
                out += hy4_family.urls_for(name, src)
            return out
        if family == "deepseek41":
            from strata_control import dsv41_family
            return list(dsv41_family.urls_for(name))
        if family == "nemochonk":
            from strata_control import nemochonk_family
            srcs = setup.nemochonk_source_plan(name)[0] if hasattr(setup, "nemochonk_source_plan") else nemochonk_family.sources_for_file(name)
            out = []
            for src in srcs:
                out += nemochonk_family.urls_for(name, src)
            return out
        for modname in ("ling32_family", "inkling_family"):
            mod = __import__(f"strata_control.{modname}", fromlist=["x"])
            if getattr(mod, "FAMILY", None) == family:
                out = []
                if hasattr(mod, "sources_for_file"):
                    srcs = mod.sources_for_file(name)
                elif hasattr(mod, "sources_for"):
                    srcs = mod.sources_for(name)
                else:
                    srcs = mod.sources()
                for src in srcs:
                    out += mod.urls_for(name, src)
                return out
        if family == "glimmer":
            from strata_control import glimmer_family
            return glimmer_family.urls_for(name)
    except Exception:                                     # noqa: BLE001 - no source is said as such below
        return []
    return []


def _ling32_part_groups(spec: dict, f: dict) -> list[list[str]]:
    """Source-grouped URLs for Ling-3.2-Air multi-part files (`kind == "http-parts"`), preserving part lists per source."""
    parts = str(f.get("key") or "").split("|")
    family = parts[0] if len(parts) >= 4 else spec.get("family")
    if family != "ling-3.2-air":
        return []
    try:
        from strata_control import ling32_family
        groups = [ling32_family.urls_for(f["name"], src) for src in ling32_family.sources()]
        groups = [g for g in groups if g]
        return groups if any(len(g) > 1 for g in groups) else []
    except Exception:                                     # noqa: BLE001
        return []


def plain_qwen4_repo_file(spec: dict, f: dict) -> bool:
    """Is this file one of the Qwen4-35B-A3B repo files (a .strata tier, the sidecars, the PLE tables, Loop), which setup.qwen4_download fetches from its model hosts in the order of the
    Download source setting (a host that fails or serves the wrong bytes hands over to the next, a .part goes on there)?  Not Unsloth's GGUF builds: those have their own two-host plan."""
    parts = str(f.get("key") or "").split("|")
    family, model = (parts[0], parts[1]) if len(parts) >= 4 else (spec.get("family"), spec.get("model"))
    try:
        from strata_control import qwen4_family
        return family == qwen4_family.FAMILY and model not in qwen4_family.GGUF_BUILDS and f.get("name") in qwen4_family.FILES
    except Exception:                                     # noqa: BLE001
        return False


def main(spec_path: str) -> int:
    from strata_control import model_scan
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    setup = model_scan._load_setup()
    if setup is None:
        print(json.dumps({"event": "error", "message": "Strata's downloader could not be loaded."}), flush=True)
        return 1
    setup.jsonl_start()                                   # the events go to the real stdout; setup's own text lines go to stderr (the job's log)
    for f in spec["files"]:
        dest = Path(f["to"])
        # A previous worker's "done" flag cannot prove the file survived a
        # disconnected drive, replacement or truncation between restarts.
        if f.get("skip") and f.get("sha256") and f.get("bytes") and dest.is_file() and dest.stat().st_size == f["bytes"]:
            # An old .done marker can outlive a replacement. own=True may
            # accept unrelated custom GGUF files, own=False may rename them.
            # Do a read-only comparison for resumed files and preserve both.
            try:
                if setup._hash_file(dest, f["bytes"]) not in (f["sha256"], *(f.get("alt_sha256") or ())):
                    setup.event("error", message=f"{dest.name} changed since download. Check the file before resuming.", kind="changed")
                    return 1
            except OSError:
                setup.event("error", message=f"Cannot read {dest.name}. Reconnect the drive and resume.", kind="missing")
                return 1
            setup.event("file", name=f["name"], state="done")
            continue
        # Hy4.1-Flash Shard-2 deduplication: reuse an already-verified Hy4.1 Shard 2 in the same folder (saves 59 GiB)
        if spec.get("family") == "hy4-flash":
            from strata_control import hy4_gguf
            if hy4_gguf.is_shard2_name(f["name"]):
                build = hy4_gguf.canonical(spec.get("model"))
                if build:
                    try:
                        deduped = hy4_gguf.deduplicate_shard2(dest.parent, build, verify=True)
                    except ValueError as exc:
                        setup.event("error", message=str(exc), kind="bad_shard2")
                        return 1
                    if deduped is not None and dest.is_file():
                        setup.event("file", name=f["name"], state="done")
                        continue
        setup.own_files_in(dest.parent)                   # finish marks in Strata's marks/, not beside the file
        part_groups = _ling32_part_groups(spec, f)
        urls = urls_for(setup, spec, f)
        if not urls and not part_groups:
            setup.event("error", message=f"No download source for {f['name']}.", kind="no_source")
            return 2
        setup.event("file", name=f["name"], state="downloading")
        expect = (int(f["bytes"]), str(f["sha256"]) if f.get("sha256") else None) if f.get("bytes") else None
        alt = tuple(str(x) for x in (f.get("alt_sha256") or ()))
        note = f"  {f['name']} is an earlier published revision (identical trunk); it is used as it is" if alt else None
        last = None
        if plain_qwen4_repo_file(spec, f) and hasattr(setup, "qwen4_download") and f.get("bytes") and f.get("sha256"):
            try:
                setup.qwen4_download(f["name"], dest, f["name"], size=int(f["bytes"]), sha=str(f["sha256"]))
            except SystemExit:
                return 1
        elif part_groups and hasattr(setup, "ling32_fetch_parts"):
            for grp in part_groups:
                try:
                    if len(grp) == 1:
                        setup.download(grp[0], dest, f["name"], expect=expect)
                    else:
                        setup.ling32_fetch_parts(grp, f["name"], dest.parent, dest)
                    last = None
                    break
                except SystemExit as exc:
                    last = exc
            if last is not None:
                return 1
        else:
            mirrors, switch = (), None
            from strata_control import qwen4_family as q4
            build, role = spec.get("model"), f.get("role")
            if expect and expect[1] and build in q4.GGUF_BUILDS and q4.gguf_files(build).get(role) == (f["name"], *expect):
                urls, mirrors, switch = setup.qwen4_auto_plan(urls, role, build, expect[0], sha=expect[1])
            for i, url in enumerate(urls):
                try:
                    with setup.next_source_follows(i + 1 < len(urls)) if hasattr(setup, "next_source_follows") else contextlib.nullcontext():
                        setup.download(url, dest, f["name"], expect=expect, mirrors=mirrors, switch_below=switch if i == 0 else None, also=alt, also_note=note)
                    last = None
                    break
                except getattr(setup, "SourceTooSlow", TimeoutError) as exc:
                    last = exc
                except SystemExit as exc:                 # fail() ended this source: the next one gets its turn
                    last = exc
            if last is not None:
                return 1
        if f.get("sha256") and f.get("bytes"):
            try:
                setup.verify_sha256(dest, int(f["bytes"]), str(f["sha256"]), own=False, also=alt, also_note=note)
            except SystemExit:
                return 1
        if spec.get("family") == "hy4-flash":
            from strata_control import hy4_gguf
            if hy4_gguf.is_shard2_name(f["name"]):
                try:
                    hy4_gguf.verify_shard2(dest)
                except ValueError as exc:
                    setup.event("error", message=str(exc), kind="bad_shard2")
                    return 1
        setup.event("file", name=f["name"], state="done")
    return 0
