#!/usr/bin/env python3
"""Write ASSETS.txt (size, sha256, name per line, SHA256SUMS.txt last) and UPLOAD-ORDER.txt next to an upload folder.

    python -I finalize_assets.py <root>          # root holds UPLOAD/ (made by assemble_release.py and passed by check_release.py)

UPLOAD-ORDER.txt is the order publish_github.py uploads in: the archives by size descending, then the .sig files, then the tail files one by one with
strata-feed.json LAST (a feed that names a file must never be visible before the file). First checks that SHA256SUMS.txt lists every other file with the right
sha256. Standard library only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_plan as rp  # noqa: E402

TAIL = ["install.sh", "install.ps1", "install-manifest.txt", "latest.json", "SHA256SUMS.txt",
        "strata-feed.json.sig", "strata-feed-linux-aarch64.json.sig", "strata-feed-linux-aarch64.json", "strata-feed.json"]


def finalize(root: Path):
    up = root / "UPLOAD"
    files = sorted(p.name for p in up.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    sums = {n: rp.sha256_file(up / n) for n in files}
    listed = rp.read_sums(up / "SHA256SUMS.txt")
    bad = [n for n in files if listed.get(n) != sums[n]]
    if bad or set(listed) != set(files):
        raise SystemExit("SHA256SUMS.txt does not match the folder: %s / extra %s" % (bad[:5], sorted(set(listed) - set(files))[:5]))
    rows = ["%12d  %s  %s" % ((up / n).stat().st_size, sums[n], n) for n in files]
    rows.append("%12d  %s  SHA256SUMS.txt" % ((up / "SHA256SUMS.txt").stat().st_size, rp.sha256_file(up / "SHA256SUMS.txt")))
    (root / "ASSETS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    allf = files + ["SHA256SUMS.txt"]
    tail = [n for n in TAIL if n in allf]
    first = sorted((n for n in allf if n not in TAIL and not n.endswith(".sig")), key=lambda n: (-(up / n).stat().st_size, n))
    first += sorted(n for n in allf if n.endswith(".sig") and n not in TAIL)
    order = first + tail
    if set(order) != set(allf) or order[-1] != "strata-feed.json":
        raise SystemExit("upload order is not complete (strata-feed.json must be in the folder and last)")
    (root / "UPLOAD-ORDER.txt").write_text("\n".join(order) + "\n", encoding="utf-8", newline="\n")
    return order, sum((up / n).stat().st_size for n in order)


def main(argv=None) -> int:
    args = (argv if argv is not None else sys.argv[1:])
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    order, total = finalize(Path(args[0]))
    print("ASSETS.txt and UPLOAD-ORDER.txt written: %d files, %s B (%.2f GiB)" % (len(order), format(total, ","), total / 2**30))
    return 0


if __name__ == "__main__":
    sys.exit(main())
