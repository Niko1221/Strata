"""`strata scan PATH`: what the model files in a folder (or one file) are, whether they are the published files, what is missing and where it would go.

    strata scan D:\\models\\q4                      the answer in words; changes nothing
    strata scan FILE.gguf --verify sha             also check every matched file's SHA-256 (slow for big files; the result is remembered)
    strata scan FOLDER --dest E:\\more             where missing files would be downloaded (default: the folder the files are in)
    strata scan FOLDER --output json | jsonl       one JSON object | one event per line ("verify" progress, then "result")

Nothing here moves, renames, writes or deletes the person's files. Exit codes: 0 scanned (also when files are missing), 2 usage, 5 nothing to scan.
"""

from __future__ import annotations

import argparse
import json
import sys


def add_parsers(sp) -> None:
    scan = sp.add_parser("scan", help="say what the model files in a folder or one file are, what is missing and where it would go (changes nothing)")
    scan.add_argument("path", metavar="PATH", help="a folder with model files, or one .gguf / .strata file")
    scan.add_argument("--verify", choices=("none", "size", "sha"), default="size",
                      help="size (default): match the exact size to the published files; sha: also check the SHA-256 (reads every file)")
    scan.add_argument("--dest", default=None, metavar="FOLDER", help="where missing files would be downloaded (default: the folder your files are in)")
    scan.add_argument("--no-pictures", action="store_true", help="do not count the picture reader as missing")
    scan.add_argument("--no-draft", action="store_true", help="do not count the draft layer as missing")
    scan.add_argument("--loop", action="store_true", help="count the Loop adapter as missing")
    scan.add_argument("--output", choices=("human", "json", "jsonl"), default="human")


def gb(n) -> str:
    return "?" if not n else (f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB")


def words(result: dict) -> str:
    """The scan in a few plain lines."""
    lines: list[str] = []
    if not result.get("ok"):
        return "\n".join(result.get("problems") or ["Nothing to scan."])
    if result.get("choices"):
        return "\n".join([*(result.get("problems") or []), *result["choices"]])
    for b in result.get("builds", []):
        lines.append(f"{b['title']}" + ("  (your own build)" if b.get("custom") else ""))
        for f in b["files"]:
            lines.append(f"  found    {f['role']:<8} {gb(f['bytes']):>9}  {f['name']}  [{f['verified'].replace('not_pinned', 'not checked against a published file')}]")
        for m in b["missing"]:
            lines.append(f"  missing  {m['role']:<8} {gb(m['bytes']):>9}  {m['name']}  -> {m['to']}")
        for m in b.get("optional_missing", []):
            lines.append(f"  optional {m['role']:<8} {gb(m['bytes']):>9}  {m['name']}")
        for w in b.get("prepared", []):
            lines.append(f"  prepared {w['what']}: {w['name']} ({gb(w['bytes'])}) goes to {w['to']}")
        lines.append("  " + ("ready to start" if b["can_start"] and not b["missing"] else "can start" if b["can_start"] else f"needs {b['download_gb']} GB more"))
    others = [f for f in result.get("files", []) if not any(f["path"] == x["path"] for b in result.get("builds", []) for x in b["files"])]
    for f in others:
        lines.append(f"  other    {f['role']:<8} {gb(f['bytes']):>9}  {f['name']}" + (f"  ({f['note']})" if f.get("note") else ""))
    lines.extend(result.get("problems") or [])
    if result.get("writes_nothing"):
        lines.append("Your files are not changed.")
    return "\n".join(lines)


def run(a: argparse.Namespace) -> int:
    from strata_control import model_scan
    machine = a.output in ("json", "jsonl")

    def emit(obj: dict) -> None:
        print(json.dumps({"schema_version": 1, **obj}, ensure_ascii=False, allow_nan=False), flush=True)

    on_progress = (lambda ev: emit(ev)) if a.output == "jsonl" else None
    result = model_scan.scan(a.path, verify=a.verify, dest=a.dest, on_progress=on_progress,
                             wants={"vision": not a.no_pictures, "mtp": not a.no_draft, "loop": a.loop})
    if a.output == "jsonl":
        emit({"event": "result", **{k: v for k, v in result.items() if k != "schema_version"}})
    elif a.output == "json":
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print(words(result))
    if not result.get("ok"):
        if not machine:
            print("", file=sys.stderr)
        return 5
    return 0
