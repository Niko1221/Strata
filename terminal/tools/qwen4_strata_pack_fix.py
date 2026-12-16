"""qwen4_strata_pack_fix.py PACKDIR [--q4s --strata FILE] - make the engine pack of a converted Qwen4 .strata GGUF (qwen4_strata_to_gguf.py) pass the engine's layout check.

Default mode (no --q4s flag; Mac Metal path, byte-identical):
The converted GGUF carries tiny placeholder expert tensors (the routed experts stay in the .strata and are read by the Metal window), so strata-prepare iq-pack writes
native_experts.txt with the placeholders' blob size (432 B).  The engine's layout loader checks each layer's blob against the size its formats make for
the compiled shape (Q4_K gate/up/down, 2048 x 512: 1,769,472 B) and wants the layers contiguous; this rewrites those two columns.  The offsets into
the GGUF stay as written (nothing reads them: check_experts_gguf accepts a GGUF with the key qwen4exp.strata_experts).

--q4s --strata <STRATA_FILE> mode (CUDA / HIP / SYCL main engine):
Reads all n_layers * 256 Section 3 entries directly from <STRATA_FILE> (no zstd needed) and writes <PACKDIR>/native_experts.txt in v6 format:
  # strata native experts v6 (n_expert 256)
  sk <layer> <expert> <gu_code> <dn_code> <dn_off> <body_bytes> 0
matching engine/include/strata/core/q4s_header.hpp and engine/src/kernels/cpu/expert_layout.cpp.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import os
import struct
from pathlib import Path

BLOB = 3 * 512 * (2048 // 256) * 144   # gate + up + down, Q4_K, 512 rows of 2048 values (down: 2048 rows of 512 values: the same bytes)
N_EXPERT_DEFAULT = 256


def read_strata_section3(strata_path: str | os.PathLike, n_expert: int = N_EXPERT_DEFAULT) -> list[tuple[int, int, int, int, int, int, int]]:
    """Read Section 3 (32-byte expert directory entries) straight from a .strata v1.x file without needing zstandard.

    Returns a list of (layer, expert, gu_code, dn_code, dn_off, body_bytes, flags) for every active entry.
    Handles 16 KiB Section 3 padding (trailing zero entries are ignored).
    """
    with open(strata_path, "rb") as f:
        hdr = f.read(4096)
        if len(hdr) < 0x20 + 6 * 64 or hdr[:8] != b"STRATA\x00\x01":
            raise ValueError(f"not a valid .strata file: {strata_path}")
        _flags, _profile, nsec = struct.unpack_from("<IHH", hdr, 8)
        if nsec <= 3:
            raise ValueError(f".strata file has no Section 3 (nsec={nsec}): {strata_path}")
        probe = struct.unpack_from("<Q", hdr, 0x10)[0]
        off = 0x20 if probe < 4096 else 0x10
        sec3_off = None
        sec3_len = None
        for i in range(nsec):
            fo, bl = struct.unpack_from("<QQ", hdr, off + i * 64)
            sid, _fl = struct.unpack_from("<II", hdr, off + i * 64 + 48)
            if sid != i:
                raise ValueError(f".strata section table mismatch at index {i} (sid={sid})")
            if sid == 3:
                sec3_off, sec3_len = fo, bl
        if sec3_off is None or sec3_len is None or sec3_len < 32:
            raise ValueError(f".strata Section 3 missing or empty: {strata_path}")
        f.seek(sec3_off)
        raw = f.read(sec3_len)
        if len(raw) != sec3_len:
            raise ValueError(f".strata Section 3 truncated ({len(raw)} < {sec3_len}): {strata_path}")

    n_slots = len(raw) // 32
    entries: list[tuple[int, int, int, int, int, int, int]] = []
    saw_padding = False
    for i in range(n_slots):
        eid, gu, dn, _cl, fl, _body_off, bb, dno, _a0, _a1 = struct.unpack_from("<HBBHHQIIII", raw, i * 32)
        if gu == 0 and dn == 0 and bb == 0:
            saw_padding = True
            continue
        if saw_padding:
            raise ValueError(f"unexpected non-zero Section 3 entry after padding at index {i}")
        if not (1 <= gu <= 8 and 1 <= dn <= 8):
            raise ValueError(f"Section 3 entry {i}: invalid S_K codes gu={gu} dn={dn}")
        if bb == 0 or dno >= bb:
            raise ValueError(f"Section 3 entry {i}: invalid sizes body_bytes={bb} dn_off={dno}")
        layer = i // n_expert
        expert = i % n_expert
        if eid != expert:
            raise ValueError(f"Section 3 entry {i}: expert id {eid} != expected {expert}")
        entries.append((layer, expert, gu, dn, dno, bb, fl))

    if not entries or len(entries) % n_expert != 0:
        raise ValueError(f"Section 3 active entry count ({len(entries)}) is not a positive multiple of {n_expert}")
    return entries


def write_q4s_native_experts(pack_dir: str | os.PathLike, strata_path: str | os.PathLike, n_expert: int = N_EXPERT_DEFAULT, sxd_off: int = 0) -> tuple[int, int]:
    """Write `<pack_dir>/native_experts.txt` in v6 Q4S per-expert format from `<strata_path>` Section 3.

    Returns (n_layers, n_entries).
    """
    entries = read_strata_section3(strata_path, n_expert=n_expert)
    n_layers = len(entries) // n_expert
    lines = [f"# strata native experts v6 (n_expert {n_expert})"]
    for layer, expert, gu, dn, dno, bb, _fl in entries:
        lines.append(f"sk {layer} {expert} {gu} {dn} {dno} {bb} {sxd_off}")
    pack_path = Path(pack_dir)
    pack_path.mkdir(parents=True, exist_ok=True)
    target = pack_path / "native_experts.txt"
    tmp = pack_path / "native_experts.txt.part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, target)
    return n_layers, len(entries)


def fix_metal_native_experts(pack_dir: str | os.PathLike) -> int:
    """Default Mac Metal path: byte-identical rewrite of placeholder blob offsets/sizes."""
    path = str(pack_dir).rstrip("/\\") + "/native_experts.txt"
    out = []
    n = 0
    for line in open(path, encoding="utf-8").read().split("\n"):
        if not line or line.startswith("#"):
            out.append(line)
            continue
        f = line.split()
        layer = int(f[0])
        f[3] = str(layer * 256 * BLOB)
        f[4] = str(BLOB)
        out.append(" ".join(f))
        n += 1
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fix native_experts.txt for converted Qwen4 .strata GGUFs.")
    ap.add_argument("packdir", help="Pack directory containing native_experts.txt")
    ap.add_argument("--q4s", action="store_true", help="Write native_experts.txt v6 (per-expert Q4S sk entries) from --strata")
    ap.add_argument("--strata", help="Source .strata file (required with --q4s)")
    ap.add_argument("--n-expert", type=int, default=N_EXPERT_DEFAULT, help="Experts per layer (default: 256)")
    args = ap.parse_args(argv)
    if args.q4s:
        if not args.strata:
            ap.error("--q4s requires --strata <STRATA_FILE>")
        n_layers, n_entries = write_q4s_native_experts(args.packdir, args.strata, n_expert=args.n_expert)
        print("native_experts.txt: v6 Q4S %d layers x %d experts (%d entries)" % (n_layers, args.n_expert, n_entries))
        return 0
    n = fix_metal_native_experts(args.packdir)
    print("native_experts.txt: %d layers set to blob %d" % (n, BLOB))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
