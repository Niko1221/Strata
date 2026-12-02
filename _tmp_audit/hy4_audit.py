"""Read-only: stream each hy4 package of the v0.2.21 release (nothing is saved) and run tools/packaging/lib_notices rules over its member list.
    python _tmp_audit/hy4_audit.py _tmp_audit/hy4_urls.txt"""
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "packaging"))
import lib_notices  # noqa: E402

for url in Path(sys.argv[1]).read_text().split():
    name = url.rsplit("/", 1)[-1]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "audit"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            names = []
            with tarfile.open(fileobj=resp, mode="r|gz") as t:
                for m in t:
                    if m.isfile():
                        names.append(m.name)
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: ERROR {exc}")
        continue
    names = [n[2:] if n.startswith("./") else n for n in names]
    lic = sorted(n for n in names if "licenses/" in "/" + n.lower())
    libs = [n for n in names if lib_notices.is_library(n)]
    bad = []
    for n in libs:
        rule = lib_notices.rule_for(n)
        if rule is None:
            bad.append(f"{Path(n).name} (no rule)")
        elif rule and not any(any(Path(l).name == r for l in lic) for r in rule):
            bad.append(f"{Path(n).name} (needs {rule[0]})")
    print(f"{name}: {len(names)} files, {len(libs)} libraries, licence files {len(lic)} {[Path(l).name for l in lic][:6]}; libraries without their notice: {len(bad)} {bad[:6]}", flush=True)
