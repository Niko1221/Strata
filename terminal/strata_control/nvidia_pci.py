"""Join CUDA ordinals to NVIDIA monitor indices by PCI domain, bus, device and function."""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from typing import NamedTuple


class Card(NamedTuple):
    index: int  # nvidia-smi / NVML
    bus: str
    speed: int


def bus_id(value: str) -> str:
    match = re.fullmatch(r"(?:0000)?([0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7])", value.strip().lower())
    if not match:
        raise ValueError("invalid PCI address")
    return match[1]


def join_cards(smi: str, cuda: str) -> list[Card]:
    """Return cards in CUDA order. A partial or ambiguous join is unsafe (including MIG)."""
    inventory = {}
    for line in smi.splitlines():
        raw, address = line.split(",")
        key = bus_id(address)
        index = int(raw)
        if key in inventory or index in inventory.values() or index < 0:
            raise ValueError("ambiguous NVIDIA inventory")
        inventory[key] = index
    cards = []
    for line in cuda.splitlines():
        address, sm, clock = line.split()
        key = bus_id(address)
        if key not in inventory:
            raise ValueError("unmatched or duplicate CUDA PCI address")
        cards.append(Card(inventory.pop(key), key, int(sm) * int(clock)))
    return cards


def _cuda_devices():
    # Run only in a fresh process. CUDA latches its visibility when the driver initializes.
    lib = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    n = ctypes.c_int()
    if lib.cuInit(0) or lib.cuDeviceGetCount(ctypes.byref(n)):
        raise SystemExit(1)
    for ordinal in range(n.value):
        dev, sm, clock = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        pci = ctypes.create_string_buffer(32)
        if lib.cuDeviceGet(ctypes.byref(dev), ordinal) or lib.cuDeviceGetPCIBusId(pci, len(pci), dev):
            raise SystemExit(1)
        lib.cuDeviceGetAttribute(ctypes.byref(sm), 16, dev)
        lib.cuDeviceGetAttribute(ctypes.byref(clock), 13, dev)
        print(pci.value.decode("ascii"), sm.value, clock.value)


def probe(env: dict, timeout: float = 5) -> list[Card]:
    if env.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return []
    child = dict(os.environ)
    for name in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"):
        child.pop(name, None)
        if name in env:
            child[name] = env[name]
    opts = dict(stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                check=True, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits"], **opts)
        cuda = subprocess.run([sys.executable, "-I", os.path.abspath(__file__)], env=child, **opts)
        return join_cards(smi.stdout, cuda.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def mask(indices: list[int]) -> str:
    """Convert configured nvidia-smi indices to the engine's PCI_BUS_ID ordinals."""
    cards = probe({"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    by_index = {card.index: ordinal for ordinal, card in enumerate(cards)}
    if cards and all(i in by_index for i in indices):
        return ",".join(str(by_index[i]) for i in indices)
    return ",".join(map(str, indices))


def monitor_env(env: dict) -> dict:
    """Project the actual child visibility into monitor indices without changing the engine."""
    cards = probe(env)
    if not cards:
        return env
    return dict(env, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUDA_VISIBLE_DEVICES=",".join(str(card.index) for card in cards))


if __name__ == "__main__":
    _cuda_devices()
