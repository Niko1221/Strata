"""Where the native Rust front end is, and the one command that lives there while its Python parser entry is a bridge.

`strata hub` is implemented in `terminal/crates/strata-cli` (see docs/RUST_CLI.md).  The Python parser lists it so that
`strata --help`, tab completion and one consistent command grammar include it; the command itself is not reimplemented
here.  When the native binary is not built, the person gets the build command rather than a silent fallback to an older
command.  The launcher prefers the binary anyway, so this module is used only by a direct `python strata.py hub ...` run
(or when STRATA_PYTHON_CLI=1 forces the Python entry point).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def application_root() -> Path:
    return Path(__file__).resolve().parents[1]


def hub_binary() -> Path | None:
    """The native binary, when it is built: STRATA_RUST_CLI_BIN, bin/strata-native, or a cargo build in this checkout."""
    root = application_root()
    names = "strata-native.exe" if os.name == "nt" else "strata-native"
    candidates = [
        os.environ.get("STRATA_RUST_CLI_BIN", ""),
        str(root / "bin" / names),
        str(root / "crates" / "strata-cli" / "target" / "release" / ("strata.exe" if os.name == "nt" else "strata")),
        str(root / "crates" / "strata-cli" / "target" / "debug" / ("strata.exe" if os.name == "nt" else "strata")),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def hub(args: list) -> int:
    """Run `strata hub ARGS` with the native binary, or its Python reference when the binary is not built."""
    exe = hub_binary()
    if exe is None:
        from strata_cli import hub as python_hub
        return python_hub.run([str(a) for a in (args or [])])
    argv = [str(exe), "hub", *[str(a) for a in (args or [])]]
    try:
        return subprocess.call(argv)
    except OSError as e:
        sys.stderr.write(f"strata: could not run the Rust front end {exe}: {e}\n")
        return 5
