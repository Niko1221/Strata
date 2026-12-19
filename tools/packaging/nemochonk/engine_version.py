#!/usr/bin/env python3
"""The ONE version of the NemoChonk-Nano-95B-A7B engine: the shared engine project version, `project(strata VERSION x.y.z ...)` in engine/CMakeLists.txt (the line strata-engine, Inkling, Hy4 and
Ling take theirs from).  Nothing else carries a literal:

  - engine/src/nemochonk/CMakeLists.txt reads the same line and passes it to the program as the define NEMOCHONK_VERSION;
  - build.py (this folder) takes the package version from here, so the package folder, the manifest, the archive name and the program agree;
  - verify_pkg.py fails a package whose manifest, folder name or `--version` line says another version.

    python tools/packaging/nemochonk/engine_version.py          # prints x.y.z
The release commit bumps the number in engine/CMakeLists.txt, in one place.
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
