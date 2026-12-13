"""Verify the requested physical expert count before any measured GEN."""
import re
import struct
import subprocess

TARGET = 6944
ARGUMENT = 6436


def capacity(profile, sizes, budget):
    """Projected profile prefix for a native pack, 256-byte alignment, no extra guard."""
    if len(sizes) != 40 or min(sizes) <= 0:
        raise ValueError("wrong layer geometry")
    if len(profile) < 24 + 40960 or struct.unpack_from("<4s5I", profile) != (
            b"STRP", 1, 40, 256, 10240, 10240):
        raise ValueError("unexpected placement header")
    pairs = list(struct.iter_unpack("<HH", profile[24:24+40960]))
    if set(pairs) != {(i, j) for i in range(40) for j in range(256)}:
        raise ValueError("invalid expert ranking")
    strides = [(n + 255) // 256 * 256 for n in sizes]
    reserve = budget * max(strides)
    for i, (layer, _) in enumerate(pairs):
        reserve -= strides[layer]
        if reserve < 0:
            return i
    return len(pairs)


def verify(text, arm, card):
    """Check the engine's stderr after READY and before the first GEN."""
    def matches(pattern):
        return re.findall(pattern, text.replace("\r\n", "\n"), flags=re.M)

    devices = matches(r"^strata generate: GPU (\d+): (.+?), compute capability (.+)$")
    caches = matches(r"^strata generate: expert cache (\d+) slots, ([0-9.]+) GiB of VRAM; policy is$")
    fills = matches(r"^strata generate: pre-filled (\d+) of (\d+) slots from the profile "
                    r"in ([0-9.]+) s .*slot 0 verified$")
    routes = matches(r"^K16 trial: trained=8 selected=16 normalization_prefix=(\d+)$")
    prefix = {"k8": 8, "k16": 16, "k16_alpha": 8}[arm]
    if devices != [("0", card["name"], card["cc"])]:
        raise ValueError("wrong GPU or compute capability")
    if len(caches) != 1 or int(caches[0][0]) != TARGET:
        raise ValueError(f"expected {TARGET} physical slots, observed {caches}")
    if len(fills) != 1 or tuple(map(int, fills[0][:2])) != (TARGET, TARGET):
        raise ValueError(f"expected full profile fill, observed {fills}")
    if routes != ([] if arm == "k8" else [str(prefix)]):
        raise ValueError("wrong selected expert mode")
    return dict(device_verified=True, expert_slots=TARGET, profile_filled=TARGET,
                vram_gib=float(caches[0][1]), fill_seconds=float(fills[0][2]),
                normalization_prefix=prefix, k16_banner=bool(routes))


def device(card):
    line = subprocess.check_output(
        ["nvidia-smi", f"--id={card['index']}", "--query-gpu=index,name,uuid,memory.free",
         "--format=csv,noheader,nounits"], timeout=8, text=True).strip()
    fields = [part.strip() for part in line.split(",")]
    if (len(fields) != 4 or fields[:2] != [str(card["index"]), card["name"]]
            or not re.fullmatch(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", fields[2])):
        raise RuntimeError("unexpected GPU")
    return fields[2], int(fields[3])


def available(cfg, expected_uuid=None):
    import psutil
    busy = any(c.status == "LISTEN" and c.laddr.port in cfg["idle_ports"]
               for c in psutil.net_connections("tcp"))
    uid, mem = device(cfg["device"])
    if expected_uuid is not None and expected_uuid != uid:
        raise RuntimeError("physical GPU changed")
    if busy or psutil.virtual_memory().available < 16384 * 1048576 or mem < 14000:
        raise RuntimeError("busy or insufficient RAM/VRAM")
    return uid
