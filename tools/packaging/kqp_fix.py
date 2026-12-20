"""The "kqp_fix" mark of an engine package's BUILD.json: the KQP fixes the source it was built from carries.

The Control turns a KQP default on (NVIDIA, R9700, B70; terminal/serve/kqp_default.py) only for a package whose BUILD.json says
"kqp_fix" >= its minimum.  A package without the key (every 0.2.33 one, the release 0.2.34 X / X4 packages and the unfixed
wide-window test builds) keeps KQP off.  The build recipes write the key only when the source tree they built has the fix,
found here by its code, never by a flag on the command line, so a build of an older tree can not claim it:

    level 1, cuda / hip:  engine/include/strata/core/mtp.hpp sizes the drafter's graph arrays with kMtpGraphT >= 65
                          (the arrays were 9 wide; a KQP window past 8 rows wrote past them)
    level 1, sycl:        engine/sycl's MtpDrafter has draft_long() and generate.cpp calls it (the B70 KQP lookup
                          windows of up to 11 rows against a drafter of 8)

    python tools/packaging/kqp_fix.py <cuda|hip|sycl> [--repo DIR]   ->  prints the level ("1"), or nothing without the fix
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KEY = "kqp_fix"
BACKENDS = ("cuda", "hip", "sycl")

_GRAPH_HPP = "engine/include/strata/core/mtp.hpp"
_SYCL_HPP = "engine/sycl/include/strata/core/mtp.hpp"
_SYCL_GEN = "engine/sycl/src/program/generate.cpp"
_GRAPH_T_MIN = 65


def _text(repo: Path, rel: str) -> str:
    try:
        return (repo / rel).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _graph_fix(repo: Path) -> bool:
    m = re.search(r"constexpr\s+int\s+kMtpGraphT\s*=\s*(\d+)\s*;", _text(repo, _GRAPH_HPP))
    return m is not None and int(m.group(1)) >= _GRAPH_T_MIN


def _sycl_fix(repo: Path) -> bool:
    return (re.search(r"\bbool\s+draft_long\s*\(", _text(repo, _SYCL_HPP)) is not None
            and re.search(r"\bdraft_long\s*\(", _text(repo, _SYCL_GEN)) is not None)


def level(backend: str, repo: Path = REPO) -> int | None:
    """The "kqp_fix" level the source at `repo` carries for `backend`, None when it has no fix (write no key then)."""
    if backend in ("cuda", "hip"):
        return 1 if _graph_fix(repo) else None
    if backend == "sycl":
        return 1 if _sycl_fix(repo) else None
    raise ValueError("backend %r is not one of %s" % (backend, ", ".join(BACKENDS)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("backend", choices=BACKENDS)
    ap.add_argument("--repo", type=Path, default=REPO)
    a = ap.parse_args(argv)
    n = level(a.backend, a.repo)
    if n is not None:
        print(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
