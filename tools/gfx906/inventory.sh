#!/usr/bin/env bash
set -euo pipefail
# MI50/Radeon VII (gfx906) bring-up inventory - READ ONLY.
# Collects host/GPU/ROCm evidence for Strata gfx906 bring-up.
# No BIOS changes, no package installs, no writes outside the output dir.

OUT_DIR="${1:-$(pwd)/bench/gfx906/manifests/$(date -u +%Y%m%dT%H%M%SZ)-inventory}"
mkdir -p "$OUT_DIR"

log() { printf '[inventory] %s\n' "$*" | tee -a "$OUT_DIR/inventory.log"; }
run() {
  local name="$1"; shift
  log "== $name =="
  { echo "\$ $*"; "$@"; } >"$OUT_DIR/${name}.txt" 2>&1 || true
}

log "output: $OUT_DIR"
run uname uname -a
run os_release cat /etc/os-release
run cpu lscpu
run mem free -h
run swap swapon --show
run pci_gpus bash -lc "lspci -nn | grep -Ei 'vga|display|3d|accel|1002|10de'"
run pci_amd_verbose bash -lc "lspci -nnvv -d 1002: 2>/dev/null | sed -n '1,260p'"
run drm_ls bash -lc "ls -la /dev/kfd /dev/dri/* 2>/dev/null || true"
run dmesg_amdgpu bash -lc "set -o pipefail; if ! dmesg 2>/dev/null | grep -iE 'amdgpu|gfx906|vega20|kfd|xgmi|mi50|radeon vii' | tail -200; then echo 'dmesg unavailable or no matching lines (permission denied is expected without root)'; fi"
run rocm_info bash -lc "if command -v rocminfo >/dev/null 2>&1; then rocminfo || echo 'rocminfo failed (see stderr above)'; else echo 'rocminfo not installed'; fi"
run rocm_smi bash -lc "if command -v rocm-smi >/dev/null 2>&1; then rocm-smi -a || echo 'rocm-smi failed (see stderr above)'; else echo 'rocm-smi not installed'; fi"
run hipcc bash -lc "command -v hipcc >/dev/null 2>&1 && hipcc --version || echo 'hipcc missing'"
run rocm_version bash -lc "ls -la /opt/rocm/.info/ 2>/dev/null || true; echo '---'; cat /opt/rocm/.info/version* 2>/dev/null || true"
run cmake bash -lc "command -v cmake >/dev/null 2>&1 && cmake --version | head -2 || echo 'cmake missing'"
run clang bash -lc "command -v clang >/dev/null 2>&1 && clang --version | head -2 || echo 'clang missing'"
run git_status bash -lc "git rev-parse --show-toplevel 2>/dev/null; git remote 2>/dev/null | sed 's/^/remote: /'; git status --short; git log --oneline -1"

python3 - <<'PY' >"$OUT_DIR/gfx906_candidates.txt" 2>&1 || true
import re, json, os
out = os.environ.get('OUT_DIR','')
# OUT_DIR not exported to this python; parse from arg-like env fallback
# fallback: read rocm_info.txt next to this script's output dir by scanning cwd
pass
PY
# Re-run candidate extraction with explicit path
python3 - "$OUT_DIR" <<'PY' >"$OUT_DIR/gfx906_candidates.txt" 2>&1 || true
import re, json, os, sys
out = sys.argv[1]
path = os.path.join(out,'rocm_info.txt')
text = open(path).read() if os.path.exists(path) else ''
agents=[]; cur={}
for line in text.splitlines():
    m=re.match(r"\s*Name:\s*(.*)",line)
    if m:
        if cur: agents.append(cur)
        cur={'name':m.group(1).strip()}
    for key,pat in [('marketing_name',r"\s*Marketing Name:\s*(.*)"),
                    ('device_type',r"\s*Device Type:\s*(.*)"),
                    ('gfx',r"\s*Name:\s*(gfx\w+)"),
                    ('uuid',r"\s*Uuid:\s*(.*)"),
                    ('location_id',r"\s*Location ID:\s*(.*)")]:
        m=re.match(pat,line)
        if m and cur is not None and key not in cur:
            cur[key]=m.group(1).strip()
    # also capture gfx target separately
    m=re.match(r"\s*Name:\s*(gfx\d+)",line)
    if m and cur is not None: cur['gfx']=m.group(1).strip()
if cur: agents.append(cur)
cands=[a for a in agents if a.get('gfx')=='gfx906' or 'MI50' in (a.get('marketing_name','') or '').upper() or 'RADEON VII' in (a.get('marketing_name','') or '').upper() or 'VEGA 20' in (a.get('marketing_name','') or '').upper() or 'MI60' in (a.get('marketing_name','') or '').upper()]
print(json.dumps({'agents':agents,'gfx906_candidates':cands}, indent=2, ensure_ascii=False))
PY

log "done. key files: rocm_info.txt, pci_gpus.txt, gfx906_candidates.txt"
log "if gfx906_candidates.txt shows a UUID, run the engine with: ROCR_VISIBLE_DEVICES=<UUID>"
