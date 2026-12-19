#!/usr/bin/env bash
# One-screen status of the newest (or named) run. usage: scripts/status.sh [run-name]
cd "$(dirname "$0")/.."
r="${1:-$(ls -td results/*/ 2>/dev/null | head -1)}"; r="${r%/}"; [ -d "$r" ] || r="results/$r"
echo "== run: $r   now: $(date '+%F %T')"
echo "== process:"; pgrep -fa "bench.run" | cut -c1-160 || echo "   (no bench.run process)"
echo "== progress:"; cat "$r/progress.json" 2>/dev/null
echo "== failed phases:"; python3 -c "import json;s=json.load(open('$r/state.json'));print({k:v[-300:] for k,v in s['failed'].items()} or 'none')" 2>/dev/null
echo "== last log lines:"; tail -n 15 "$r/run.log" 2>/dev/null | cut -c1-220
echo "== errors so far: $(grep -c '"kind": "error"' "$r/records.jsonl" 2>/dev/null)   requests: $(grep -c '"kind": "request"' "$r/records.jsonl" 2>/dev/null)"
echo "== telemetry (last row):"
python3 - "$r" <<'EOF' 2>/dev/null
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/telemetry.csv")))
if rows:
    last = rows[-1]
    keep = [k for k in last if any(s in k for s in ("vram", "ram_avail", "swap_used", "junction", "edge_c", "mem_c", "power", "busy", "sclk", "eng_rss"))]
    print("   " + "  ".join(f"{k}={last[k][:7]}" for k in keep))
    j = [float(r["gpu_temp_junction_c"]) for r in rows[-2400:] if r.get("gpu_temp_junction_c")]
    if j: print(f"   junction max (last ~20 min): {max(j):.0f} C")
EOF
echo "== strata processes:"; pgrep -fa "serve/server.py|/opt/strata/bin/" | cut -c1-140 || echo "   none"
echo "== disk: $(du -sh "$r" 2>/dev/null | cut -f1) in run folder, $(df -h --output=avail "$HOME" | tail -1) free"
echo "== production llama-swap: $(systemctl is-active llama-swap)"
