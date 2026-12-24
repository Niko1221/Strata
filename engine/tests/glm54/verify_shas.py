import hashlib, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
d = Path(r"C:\Users\downl\models\glm54-uncensored-iq1m")
lines = (d / "SHA256SUMS").read_text().splitlines()
ok = True
for line in lines:
    parts = line.split()
    if len(parts) != 2:
        continue
    want, name = parts[0], parts[1].lstrip("*")
    p = d / Path(name).name
    if not p.exists():
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    got = h.hexdigest()
    status = "OK " if got == want else "FAIL"
    if got != want:
        ok = False
    print(f"{status} {name}")
print("ALL OK" if ok else "MISMATCH")
