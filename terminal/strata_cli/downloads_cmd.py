"""`strata downloads`: the background download service (strata_control/download_service.py).

    strata downloads                         the list: every download with progress, speed and time left
    strata downloads add PATH [--dest DIR]   download the files `strata scan PATH` says are missing, into DIR (default: the folder of your files)
    strata downloads pause|resume|cancel ID  (cancel --discard also removes the half-downloaded pieces)
    strata downloads clear                   take finished downloads off the list (no file is touched)

A download keeps running when this command ends: a worker process fetches the queue one item after the other with setup.py's resumable downloader. With
--owner-pid N the worker also stops (the item becomes paused) when process N, the app host, is gone. Exit codes: 0 done, 2 usage, 5 nothing to do.
"""

from __future__ import annotations

import argparse
import json
import sys


def add_parsers(sp) -> None:
    d = sp.add_parser("downloads", help="the background downloads: list, add the missing files of a scan, pause, resume, cancel")
    ds = d.add_subparsers(dest="downloads_command")
    d.add_argument("--output", choices=("human", "json"), default="human")
    lst = ds.add_parser("list", help="every download with progress, speed and time left")
    lst.add_argument("--output", choices=("human", "json"), default="human")
    add = ds.add_parser("add", help="download what `strata scan PATH` says is missing")
    add.add_argument("path", metavar="PATH")
    add.add_argument("--dest", default=None, metavar="FOLDER", help="where the files go (default: the folder of your files)")
    add.add_argument("--build", type=int, default=0, help="which build of the scan (default: the first)")
    add.add_argument("--optional", action="store_true", help="also the optional files (picture reader, draft layer, Loop)")
    add.add_argument("--owner-pid", type=int, default=None, help="stop the downloads when this process ends (the app host)")
    add.add_argument("--output", choices=("human", "json"), default="human")
    for name in ("pause", "resume", "cancel", "source", "locate"):
        one = ds.add_parser(name, help=f"{name} one download")
        one.add_argument("id")
        if name == "cancel":
            one.add_argument("--discard", action="store_true", help="also remove the half-downloaded pieces")
        if name == "source":
            one.add_argument("provider", choices=("auto", "huggingface", "modelscope"))
        if name == "locate":
            one.add_argument("index", type=int, help="zero-based file index from downloads list")
            one.add_argument("path", help="absolute path of the file to verify")
            one.add_argument("--key", required=True, help="locate_key from downloads list --output json")
            one.add_argument("--confirm", help="review key returned by locate without --confirm")
        if name == "resume":
            one.add_argument("--owner-pid", type=int, default=None)
        one.add_argument("--output", choices=("human", "json"), default="human")
    clear = ds.add_parser("clear", help="take finished downloads off the list")
    clear.add_argument("--output", choices=("human", "json"), default="human")
    worker = ds.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--owner-pid", type=int, default=None)


def gb(n) -> str:
    return f"{(n or 0) / 1e9:.1f} GB" if (n or 0) >= 1e8 else f"{(n or 0) / 1e6:.0f} MB"


def minutes(seconds) -> str:
    if not seconds:
        return ""
    return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60)} min" if seconds >= 5400 else f"{max(1, int(seconds // 60))} min"


def words(listing: dict) -> str:
    rows = []
    for i in listing["items"]:
        extra = ""
        if i["state"] in ("running", "verifying"):
            extra = (f"  Verifying {i['current']} {i.get('verify_percent', 0)}%" if i.get("phase") == "verifying"
                     else f"  {gb(i['speed_bps'])}/s  {minutes(i['eta_s'])}")
        rows.append(f"{i['id']}  {i['state']:<9} {i['percent']:>3}%  {gb(i['done_bytes'])} / {gb(i['total_bytes'])}  {i['title']}{extra}" + (f"  ({i['error']})" if i.get("error") else ""))
    return "\n".join(rows) or "No downloads."


def run(a: argparse.Namespace) -> int:
    from strata_control import download_service as svc
    machine = getattr(a, "output", "human") == "json"
    cmd = getattr(a, "downloads_command", None) or "list"

    def out(obj: dict, human: str) -> int:
        print(json.dumps({"schema_version": 1, "ok": True, **obj}, ensure_ascii=False) if machine else human)
        return 0

    def fail(message: str, code: int = 5) -> int:
        print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": message}}) if machine else f"strata: {message}", file=sys.stderr if not machine else sys.stdout)
        return code

    if cmd == "worker":
        return svc.worker_main(a.owner_pid)
    if cmd == "list":
        listing = svc.list_items()
        return out(listing, words(listing))
    if cmd == "add":
        from strata_control import model_scan
        scan = model_scan.scan(a.path, dest=a.dest)
        if not scan.get("ok") or not scan.get("builds"):
            return fail(" ".join(scan.get("problems") or ["nothing to download"]))
        try:
            item = svc.add_from_scan(scan, a.build, include_optional=a.optional, owner_pid=a.owner_pid)
        except ValueError as exc:
            return fail(str(exc))
        return out({"item": item}, f"Queued {item['title']}: {gb(item['total_bytes'])} to {scan['write_to']}")
    try:
        if cmd == "pause":
            item = svc.pause(a.id)
        elif cmd == "source":
            item = svc.change_source(a.id, a.provider)
        elif cmd == "locate":
            item = svc.locate(a.id, a.index, a.path, a.key, a.confirm)
            if a.confirm is None:
                return out({"review": item}, f"Verify {item['source']} for {item['destination']} ({item['copy_bytes']} bytes to copy). Repeat with --confirm {item['key']}")
        elif cmd == "resume":
            item = svc.resume(a.id, a.owner_pid)
        elif cmd == "cancel":
            item = svc.cancel(a.id, a.discard)
        elif cmd == "clear":
            n = svc.clear()
            return out({"cleared": n}, f"Removed {n} finished downloads from the list.")
        else:
            return fail("unknown command", 2)
    except (ValueError, OSError) as exc:
        return fail(str(exc))
    except KeyError:
        return fail(f"no download {a.id}")
    return out({"item": item}, f"{item['id']}: {item['state']}")
