#!/usr/bin/env python3
"""The single source of truth for the DeepSeek-V4.1-Flash-1214 engine version: `project(strata VERSION x.y.z ...)` in engine/CMakeLists.txt.

    python tools/packaging/dsv41/engine_version.py          # prints x.y.z
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PATTERN = re.compile(r"^\s*project\(\s*strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)", re.MULTILINE)


def engine_version(repo: Path | None = None) -> str:
    cmake = Path(repo or REPO) / "engine" / "CMakeLists.txt"
    found = PATTERN.search(cmake.read_text(encoding="utf-8"))
    if not found:
        raise SystemExit(f"engine_version.py: no `project(strata VERSION x.y.z` line in {cmake}")
    return found.group(1)


if __name__ == "__main__":
    print(engine_version())
    sys.exit(0)
