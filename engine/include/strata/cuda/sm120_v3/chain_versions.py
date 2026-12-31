#!/usr/bin/env python3
"""
chain_versions.py — Which version of each decoder a program is built with. The settings in chain_settings_sm120.hpp are used only for the version they were measured with.

  python chain_versions.py qwen4=<decoder header> [nemochonk=...] [hy41=...] --write <chain_versions_sm120.hpp>
  python chain_versions.py qwen4=<decoder header> [...] --check <chain_versions_sm120.hpp>     exit code 1 if the file is out of date

The version is a checksum over the decoder header and every header that it includes from its own folder, without the chain_* files. Comments, blank lines
and spaces at the ends of lines do not count: only what the compiler sees. Run --write whenever a
decoder or one of its kernels has changed, and --check in the build: the compiler itself cannot see that a kernel was edited.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

MODELS = ("qwen4", "nemochonk", "hy41")


# A string, a character or a comment, whichever begins first: a // inside a string is no comment
TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)


def code_of(data: bytes) -> bytes:
    text = TOKEN.sub(lambda m: " " if m.group(0)[0] == "/" else m.group(0), data.decode("utf-8").replace("\r\n", "\n"))
    return "\n".join(line.strip() for line in text.split("\n") if line.strip()).encode()


def code_version(path: Path) -> str:
    """The same for a single file."""
    return hashlib.sha256(code_of(path.read_bytes())).hexdigest()[:12]


def version(decoder: Path) -> str:
    queue, done = [decoder.name], {}
    while queue:
        name = queue.pop()
        path = decoder.parent / name
        if name in done or name.startswith("chain_") or not path.is_file():
            continue
        done[name] = code_of(path.read_bytes())
        queue += re.findall(r'^\s*#\s*include\s+"([^"]+)"', done[name].decode("utf-8"), re.M)
    return hashlib.sha256(b"".join(n.encode() + b"\0" + done[n] + b"\0" for n in sorted(done))).hexdigest()[:12]


def text(versions: dict) -> str:
    return "\n".join(["#pragma once", "// chain_versions_sm120.hpp — the versions of the decoders in this folder. Written by chain_versions.py: do not edit.", "",
                      "namespace strata::cuda::sm120_v3::chain {",
                      "inline constexpr const char* kPresent[] = {" + ", ".join(f'"{versions.get(m, "")}"' for m in MODELS) + "};  // Qwen4, NemoChonk, Hy4.1; empty: not here",
                      "}  // namespace strata::cuda::sm120_v3::chain", ""])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("decoders", nargs="+", help="<model>=<path of the decoder header>")
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--write")
    how.add_argument("--check")
    args = ap.parse_args()
    versions = {}
    for d in args.decoders:
        model, _, path = d.partition("=")
        if model not in MODELS or not Path(path).is_file():
            ap.error(f"{d}: give one of {', '.join(MODELS)} and an existing header")
        versions[model] = version(Path(path))
    for m, v in versions.items():
        print(f"{m} {v}")
    if args.write:
        Path(args.write).write_text(text(versions), encoding="utf-8", newline="\n")
        return 0
    same = Path(args.check).is_file() and Path(args.check).read_text(encoding="utf-8").replace("\r\n", "\n") == text(versions)
    print("up to date" if same else f"OUT OF DATE: {args.check}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
