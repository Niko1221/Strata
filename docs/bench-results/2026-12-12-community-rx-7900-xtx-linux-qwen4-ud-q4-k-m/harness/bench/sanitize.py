"""Make a shareable copy of a run: python -m bench.sanitize results/<run> submission/<name>

Replaces LAN / Tailscale addresses, host and user names, home paths, MAC addresses, API keys and other long hex
secrets. Model hashes (sha256 of public files) are kept on purpose: reviewers use them. Review the output anyway.
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import sys

TEXT_EXT = {".json", ".jsonl", ".csv", ".md", ".log", ".txt", ".yaml", ".yml"}

RULES = [
    (re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"), "<lan-ip>"),
    (re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "<tailscale-ip>"),
    (re.compile(r"\b[\w-]+\.tail[0-9a-f]+\.ts\.net\b"), "<tailnet-host>"),
    (re.compile(os.environ.get("BENCH_REDACT_HOST_RE", r"(?!)")), "<host>"),  # e.g. r"\bmybox-[a-z0-9-]+\b"
    (re.compile(r"/home/[A-Za-z0-9_.-]+"), "/home/<user>"),
    (re.compile(os.environ.get("BENCH_REDACT_USER_RE", r"(?!)")), "<user>"),  # e.g. r"\balice\b"
    (re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", re.I), "<mac>"),
    (re.compile(r"bench-test-key-[0-9a-f]+"), "<test-key>"),
    (re.compile(r"(?i)(api[_-]?key|authorization|bearer|token|secret)([\"'=: ]+)([A-Za-z0-9_\-]{16,})"), r"\1\2<redacted>"),
]
SHA256_LINE = re.compile(r"\b[0-9a-f]{64}\b")


def clean(text: str) -> str:
    for rx, rep in RULES:
        text = rx.sub(rep, text)
    return text


def main(src: str, dst: str) -> None:
    s, d = pathlib.Path(src), pathlib.Path(dst)
    if d.exists():
        shutil.rmtree(d)
    changed: list = []
    for p in s.rglob("*"):
        if p.is_dir():
            continue
        out = d / p.relative_to(s)
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in TEXT_EXT:
            # byte-exact unless a rule fires: UTF-8 in and out, no newline translation (on Windows read_text/write_text
            # used cp1252 and CRLF, which changed every file and broke the artifact hashes in results.json)
            raw = p.read_bytes()
            text = raw.decode("utf-8", errors="surrogateescape")
            new = clean(text)
            if new == text:
                shutil.copy2(p, out)
            else:
                out.write_bytes(new.encode("utf-8", errors="surrogateescape"))
                changed.append(str(p.relative_to(s)))
        else:
            shutil.copy2(p, out)
    left = []
    for p in d.rglob("*"):
        if p.is_file() and p.suffix in TEXT_EXT:
            t = p.read_bytes().decode("utf-8", errors="replace")
            for needle in ["192.168.", ".ts.net"] + [x for x in os.environ.get("BENCH_LEFTOVER_WORDS", "").split(",") if x]:
                if needle in t:
                    left.append((str(p), needle))
    print(f"sanitized copy: {d}  (files changed by the rules: {changed or 'none'}; {len(left)} possible leftovers)")
    for x in left[:50]:
        print("  check:", x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
