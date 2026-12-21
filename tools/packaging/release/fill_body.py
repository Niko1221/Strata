#!/usr/bin/env python3
"""Fill the Downloads table of the release body from ASSETS.txt.

    python -I fill_body.py <ASSETS.txt> <release-body.md> [<out.md>]

Replaces the placeholder line `[table of files and sizes ...]` (it must be in the body exactly once) by `Total: N files, B bytes.` and a table `File | Bytes`
sorted by name (case-insensitive). Writes the body in place when no out file is given. publish_github.py refuses a body that still has the placeholder.
Standard library only.
"""
import sys
from pathlib import Path

MARKER = "[table of files and sizes"


def fill(assets_text: str, body_text: str) -> str:
    rows = []
    for line in assets_text.replace("\r", "").splitlines():
        p = line.split()
        if len(p) >= 3:
            rows.append((p[-1], int(p[0])))
    rows.sort(key=lambda r: r[0].lower())
    marker = [ln for ln in body_text.splitlines() if ln.startswith(MARKER)]
    if len(marker) != 1:
        raise SystemExit("the placeholder line '%s ...]' is not in the body exactly once" % MARKER)
    total = sum(s for _, s in rows)
    table = "Total: %d files, %s bytes.\n\n| File | Bytes |\n|---|---|\n" % (len(rows), format(total, ",")) + "".join("| %s | %s |\n" % (n, format(s, ",")) for n, s in rows)
    return body_text.replace(marker[0] + "\n", table)


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not 2 <= len(args) <= 3:
        print(__doc__)
        return 2
    assets, body = Path(args[0]), Path(args[1])
    out = Path(args[2]) if len(args) > 2 else body
    text = fill(assets.read_text(encoding="utf-8"), body.read_text(encoding="utf-8"))
    out.write_text(text, encoding="utf-8", newline="\n")
    print("body written to %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
