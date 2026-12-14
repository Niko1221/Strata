"""`python -m strata_cli.launch.running [--preset NAME]`: the `strata launch` that is running (or the named preset) as one JSON line, or
null: its address, its other addresses, its API key, its model, its context and whether it runs. bin/strata asks this when `strata status`,
`monitor` or `logs` get no address, and for `strata connect`, until the launch code is Rust."""

from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    name = args[1] if len(args) == 2 and args[0] == "--preset" else None
    from strata_cli.launch.cmd import launch_info
    try:
        info = launch_info(name)
    except Exception:                                        # noqa: BLE001 - no profiles, no launch: the default address
        info = None
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
