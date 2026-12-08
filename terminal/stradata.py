"""Stradata's entry point: `python stradata.py ui` from a source checkout, or the `stradata` command (bin/stradata)."""
import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None                          # see strata.py: CPython 3.12's WMI helper can crash when WMI refuses the account

if __name__ == "__main__":
    from stradata.cli import main
    raise SystemExit(main())
