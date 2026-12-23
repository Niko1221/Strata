"""Terminal clients for the shared Strata server."""

import re
from pathlib import Path

SCHEMA_VERSION = 1

#: Hakua uses the repository VERSION for the app and Terminal. Control and the
#: native builds share its three numeric components. A preview label belongs to
#: the product. CONTROL_VERSION stores the numeric build for compatibility checks.
PRODUCT_VERSION = "0.13.6a"

_BUILD_VERSION = re.compile(r"^[0-9]+(?:\.[0-9]+)+$")


def version() -> str:
    """Control build: source CONTROL_VERSION, archive VERSION, or the legacy CMake version."""
    root = Path(__file__).resolve().parents[1]
    if (root.parent / "CONTROL_VERSION").is_file():
        root = root.parent
    control = root / "CONTROL_VERSION"
    if control.is_file():
        text = control.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", text):
            raise ValueError("CONTROL_VERSION must be a three-part release version")
        return text
    try:
        text = (root / "VERSION").read_text(encoding="utf-8").strip()
        # Hakua product previews live in VERSION for packaging; build number must stay dotted-numeric.
        if text and _BUILD_VERSION.fullmatch(text):
            return text
    except OSError:
        pass
    try:
        m = re.search(r"^\s*project\([^)]*?VERSION\s+([0-9]+(?:\.[0-9]+)+)",
                      (root / "engine" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
        if m:
            return m.group(1)
    except OSError:
        pass
    return "unknown"
