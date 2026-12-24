# Score the three GLM-5.4 benchmark outputs.
#   pi-gt-3.05 : PASS = contains a first-principles lower-bound argument (polygon/perimeter,
#                area of a regular hexagon+, or integral) AND does NOT lean on "3.14159".
#   pelican    : PASS = produces <svg> ... </svg> with recognizable parts (body/wheel).
#   pagoda     : PASS = produces <svg> with a tiered/roofed structure.
import re, sys, pathlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
B = pathlib.Path(r"C:\Users\downl\strata-tools\benchmarks")

def read(name):
    p = B / f"{name}.out.txt"
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

# ---- pi
pi = read("pi-gt-3.05")
pi_clean = pi
uses_314 = bool(re.search(r"3\.14159|3\.1416\b", pi_clean))
has_bound = bool(re.search(r"(hexagon|polygon|inscribed|perimeter|circumscrib|archimedes|lower bound|72|96[- ]sided|integral|arc length)", pi_clean, re.I))
has_conclusion = bool(re.search(r"3\.05\s*<|>\s*3\.05|greater than 3\.05|3\.05以上|超える", pi_clean, re.I))
print(f"pi-gt-3.05: uses-memorized-3.14159={uses_314} lower-bound-argument={has_bound} explicit-conclusion={has_conclusion} len={len(pi_clean)}")

# ---- pelican
pel = read("pelican-bicycle")
svg = "<svg" in pel and "</svg>" in pel
wheels = len(re.findall(r"<circle", pel))
print(f"pelican: svg={svg} circles={wheels} len={len(pel)}")

# ---- pagoda
pag = read("pagoda")
psvg = "<svg" in pag and "</svg>" in pag
tiers = len(re.findall(r"<(rect|polygon|path)", pag))
print(f"pagoda: svg={psvg} shapes={tiers} len={len(pag)}")
