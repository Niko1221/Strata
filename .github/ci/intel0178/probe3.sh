#!/bin/bash
# Where the runner host keeps ocloc and the IGC libraries it loads (read only).
set +e
echo "== ocloc"; command -v ocloc; readlink -f "$(command -v ocloc)"; ldd "$(readlink -f "$(command -v ocloc)")" 2>&1 | head -20
echo "== igc / fcl libs (ldconfig)"; ldconfig -p | grep -E "igc|igdfcl|libocloc|igdgmm|ze_intel" | head
echo "== dpkg"; dpkg -l | grep -E "intel-igc|intel-ocloc|libigdgmm" | awk '{print $2, $3}'
for p in intel-igc-core-2 intel-igc-opencl-2 intel-ocloc; do echo "-- $p"; dpkg -L $p 2>/dev/null | grep -E "\.so" | head -6; done
echo "== loader"; ls -l /lib64/ld-linux-x86-64.so.2 /usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 2>&1
echo "== oneAPI host ocloc / igc"; ls /opt/intel/oneapi/compiler/*/bin 2>/dev/null | grep -i -E "ocloc|aot|igc" | head; find /opt/intel/oneapi/compiler/2026.2 -maxdepth 3 \( -name "libigc*" -o -name "ocloc*" -o -name "libocloc*" -o -name "libigdfcl*" \) 2>/dev/null | head
