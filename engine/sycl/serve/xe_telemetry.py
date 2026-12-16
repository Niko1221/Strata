"""Intel Arc readings for the server's Monitor tab: the shared reader in serve/telemetry.py.

sycl/serve/server_intel.py installs _XeGpu as telemetry.gpu_reader whenever an Intel Arc is there (also on a PC with an NVIDIA card:
the SYCL engine runs on the Intel one, #2001). The reader itself moved to serve/telemetry.py (_Intel, #5353), so every route that
starts serve/server.py reads the card the same way: temperature, power, power limit and the PCIe link from sysfs; VRAM and PCIe
traffic from Level Zero sysman; the engine's load from its DRM clients' fdinfo (#5988, from PR #5994); the optional root sampler's
/run/gpustat.json first when it is there (#3117 per-card PCI lookup). xe (B-series) and i915 (A-series) cards alike.
"""
from __future__ import annotations

import json
import os
import time

from serve.telemetry import ARC_NAMES, _Intel  # noqa: F401


class _XeGpu(_Intel):
    def _stat(self):
        """The sampler's entry for THIS card, or None (#3117)."""
        try:
            with open(getattr(self, "_stat_path", None) or self.STAT) as f:
                st = json.load(f)
            if time.time() - float(st.get("ts", 0)) >= 15:
                return None
            pci = getattr(self, "pci", "") or (os.path.basename(self.dev) if getattr(self, "dev", None) else "")
            cards = st.get("cards")
            if isinstance(cards, dict):
                return cards.get(pci) if pci else st
            return st if (not pci or st.get("pci") in (None, pci)) else None
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def read(self):
        for k, v in (("_proc", "/proc"), ("_busy_prev", {}), ("_fd_mem", None),
                     ("driver", None), ("zes", None), ("integrated", False), ("_pci", None)):
            if not hasattr(self, k):
                setattr(self, k, v)
        if not hasattr(self, "pci"):
            self.pci = os.path.basename(self.dev) if getattr(self, "dev", None) else ""
        return super().read()
