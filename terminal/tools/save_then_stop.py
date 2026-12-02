#!/usr/bin/env python3
"""tools/save_then_stop.py - save every conversation to the slot-save folder before stopping the server.

The engine's conversation cache is RAM: a stop loses whatever a conversation's checkpoint and live state were, unless
the session was saved.  POST /slots/0?action=save (--slot-save-path) writes one, but only for the conversation the
engine holds right now - a cache serving several clients needs one request per conversation first, and the stop must
not run until every save answered SAVED.

    python3 tools/save_then_stop.py --list sessions.txt --stop "systemctl stop strata-serve"
    python3 tools/save_then_stop.py --list sessions.txt --dry-run

The list has one conversation per line: a name, a pipe, the JSON file of its last request (the request is replayed so
the conversation is the engine's live one, then saved under that name).  Blank lines and # comments are ignored.

Exit codes: 0 every conversation saved (and the stop ran, if given); 1 one failed (nothing is stopped); 2 usage or
the server is not up.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8090"


def read_list(path):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, req = line.partition("|")
            name, req = name.strip(), req.strip()
            if not name or not req:
                raise SystemExit(f"{path}: expected <name>|<request.json>, got {line!r}")
            entries.append((name, req))
    return entries


def post(url, body, timeout):
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def save_one(url, slot, name, request_file, timeout):
    """Replay the request (so the conversation is live) and save it under `name`."""
    with open(request_file, "r", encoding="utf-8") as f:
        body = json.load(f)
    status, _ = post(f"{url}/v1/chat/completions", body, timeout)
    if status != 200:
        return False, f"request answered {status}"
    status, text = post(f"{url}/slots/{slot}?action=save", {"filename": name}, timeout)
    if status != 200:
        return False, f"save answered {status}"
    if "SAVED" not in text:
        return False, f"save answered {text.strip()[:80]!r}, not SAVED"
    return True, "saved"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", required=True, help="one <name>|<request.json> per line")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"server base URL (default {DEFAULT_URL})")
    ap.add_argument("--slot", type=int, default=0, help="slot index (default 0)")
    ap.add_argument("--stop", default=None, help="command to run once every save answered SAVED")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds (default 600)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be done, change nothing")
    args = ap.parse_args(argv)

    entries = read_list(args.list)
    if not entries:
        print(f"{args.list}: no conversations", file=sys.stderr)
        return 2
    if args.dry_run:
        for name, req in entries:
            print(f"would save {name} from {req}")
        if args.stop:
            print(f"would then run: {args.stop}")
        return 0
    try:
        status, _ = get(f"{args.url}/health", 5)
    except (urllib.error.URLError, OSError) as e:
        print(f"server not reachable at {args.url}: {e}", file=sys.stderr)
        return 2
    if status != 200:
        print(f"server not ready at {args.url} (health answered {status})", file=sys.stderr)
        return 2

    failed = 0
    for name, req in entries:
        ok, why = save_one(args.url, args.slot, name, req, args.timeout)
        print(f"{'SAVED' if ok else 'FAILED'} {name}: {why}")
        failed += 0 if ok else 1
    if failed:
        print(f"{failed} of {len(entries)} conversations were not saved; nothing is stopped", file=sys.stderr)
        return 1
    if args.stop:
        print(f"every conversation saved; running: {args.stop}")
        return subprocess.call(args.stop, shell=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())