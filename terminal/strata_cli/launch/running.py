"""`python -m strata_cli.launch.running`: the running `strata launch` (its address, its other addresses and its API key) as one JSON
line, or null. bin/strata asks this when `strata status`, `monitor` or `logs` get no address, until the launch code is Rust."""

from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json  # noqa: E402


def main() -> int:
    from strata_cli.launch.cmd import launch_info
    try:
        info = launch_info()
    except Exception:                                        # noqa: BLE001 - no profiles, no launch: the default address
        info = None
    found = info if info and info.get("running") and info.get("url") else None
    print(json.dumps(None if found is None else {key: found.get(key) for key in ("url", "urls", "lan_url", "key")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
