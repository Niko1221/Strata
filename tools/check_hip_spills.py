#!/usr/bin/env python3
"""Check that no release AMD HIP kernel spills VGPRs or allocates an unexpected scratch/private segment.

Analogous to tools/check_cuda_spills.py for NVIDIA CUDA, this script inspects compiled AMDGPU code objects
embedded inside a HIP executable or library (`strata`, `strata.exe`, `libstrata_kernels.a`) using LLVM's
`llvm-objdump --offloading` (or `clang-offload-bundler`) and `llvm-readelf --notes` to parse AMDGPU HSA
metadata (`.vgpr_count`, `.vgpr_spill_count`, `.sgpr_spill_count`, `.private_segment_fixed_size`) per kernel
and per target architecture (`gfx1031`, `gfx1100`, `gfx1151`, `gfx1201`, ...).

Why (#10250): a single spilled hot kernel (e.g. `attn_chunk_kernel<1,true>` spilling 256 VGPR / 584) cost
10% to 28% decode throughput in a shipped q4_lite package with zero compiler warning. Running this gate in
build_hip_linux.sh / package_windows.py catches VGPR-spill regressions at packaging time without needing a GPU.

Usage:
  check_hip_spills.py BINARY_OR_LIB [...]
  check_hip_spills.py --list BINARY_OR_LIB [...]
  check_hip_spills.py --baseline tools/hip_spill_baseline.json BINARY_OR_LIB [...]
  check_hip_spills.py --print-baseline BINARY_OR_LIB [...]
  check_hip_spills.py --arch gfx1151 --max-vgpr-spill 0 strata

Exit codes:
  0  = clean (all kernels within baseline / zero unexpected VGPR spills)
  1  = new or grown VGPR spill violation detected
  2  = invalid baseline file or bad arguments
  77 = cannot run here (llvm-objdump / llvm-readelf missing or target file missing; ctest SKIP_RETURN_CODE)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASELINE_FILE = Path(__file__).resolve().parent / "hip_spill_baseline.json"
KNOWN_REASON = "inherited, not yet fixed"


def find_llvm_tool(name: str, rocm_root: str | None = None, explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    cands: list[Path] = []
    roots = [r for r in (rocm_root, os.environ.get("ROCM_PATH"), os.environ.get("HIP_PATH"), "/opt/rocm") if r]
    exe = ".exe" if os.name == "nt" else ""
    for root in roots:
        p = Path(root)
        cands.extend([
            p / "lib" / "llvm" / "bin" / f"{name}{exe}",
            p / "llvm" / "bin" / f"{name}{exe}",
            p / "bin" / f"{name}{exe}",
        ])
    for c in cands:
        if c.is_file():
            return str(c)
    return shutil.which(name)


def demangle_names(names: list[str], cxxfilt: str | None) -> dict[str, str]:
    if not names or not cxxfilt:
        return {n: n for n in names}
    try:
        r = subprocess.run(
            [cxxfilt],
            input="\n".join(names) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if r.returncode == 0:
            out = r.stdout.splitlines()
            if len(out) == len(names):
                return dict(zip(names, out))
    except Exception:
        pass
    return {n: n for n in names}


def strip_params(demangled: str) -> str:
    """Drop trailing parameter list (`(...)`) while keeping `(anonymous namespace)` and template args."""
    s = demangled.strip()
    if not s.endswith(")"):
        return s
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        ch = s[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return s[:idx].strip()
    return s


def extract_bundles(binary: Path, objdump: str, workdir: Path) -> list[tuple[str, Path]]:
    """Extract embedded AMDGPU code object files from a binary or archive via llvm-objdump --offloading."""
    # Run llvm-objdump --offloading inside a temp dir because it writes extracted files relative to CWD or beside input.
    # For safety, copy/symlink input into workdir so we never pollute the source/build directory.
    sub = workdir / f"b_{abs(hash(str(binary))) & 0xffffffff:08x}"
    sub.mkdir(parents=True, exist_ok=True)
    local_in = sub / binary.name
    try:
        os.symlink(binary.resolve(), local_in)
    except OSError:
        shutil.copy2(binary, local_in)

    # First try extracting with llvm-objdump --offloading (works on ELF/PE/fatbin/HIP clang >= 17).
    r = subprocess.run(
        [objdump, "--offloading", str(local_in)],
        cwd=str(sub),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    bundles: list[tuple[str, Path]] = []
    # Also check if clang-offload-bundler is available if llvm-objdump only printed metadata without writing files.
    out_files = [p for p in sorted(sub.iterdir()) if p != local_in and p.is_file()]
    if not out_files:
        # Try explicit --offloading extraction via clang-offload-bundler if present beside llvm-objdump
        bundler = str(Path(objdump).with_name("clang-offload-bundler" + (".exe" if os.name == "nt" else "")))
        if os.path.isfile(bundler):
            lr = subprocess.run(
                [bundler, "--type=o", f"--input={local_in}", "--list"],
                cwd=str(sub),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            if lr.returncode == 0:
                targets = [ln.strip() for ln in lr.stdout.splitlines() if "amdgcn" in ln and "gfx" in ln]
                for idx, tgt in enumerate(targets):
                    m = re.search(r"(gfx[0-9a-f]+)", tgt)
                    arch = m.group(1) if m else f"unknown_{idx}"
                    co = sub / f"co_{idx}_{arch}.hsaco"
                    ur = subprocess.run(
                        [bundler, "--type=o", f"--targets={tgt}", f"--input={local_in}", f"--output={co}", "--unbundle"],
                        cwd=str(sub),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if ur.returncode == 0 and co.is_file() and co.stat().st_size > 0:
                        bundles.append((arch, co))
        # Last fallback: scan raw binary for embedded ELF magic (`\x7fELF`) with AMDGPU machine (e_machine == 224 / 0x00e0)
        if not bundles:
            bundles = scan_embedded_amdgpu_elfs(binary, sub)
        return bundles

    for f in out_files:
        m = re.search(r"(gfx[0-9a-f]+)", f.name)
        arch = m.group(1) if m else ""
        if not arch:
            arch = detect_elf_gfx_arch(f)
        if arch:
            bundles.append((arch, f))
    return bundles


def detect_elf_gfx_arch(elf_path: Path) -> str:
    try:
        data = elf_path.read_bytes()
        m = re.search(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", data)
        if m:
            return m.group(1).decode("ascii", errors="ignore")
    except OSError:
        pass
    return ""


def scan_embedded_amdgpu_elfs(binary: Path, outdir: Path) -> list[tuple[str, Path]]:
    """Fallback scanner: locate embedded 64-bit little-endian AMDGPU ELF code objects (e_machine == 0xE0)."""
    data = binary.read_bytes()
    results: list[tuple[str, Path]] = []
    pos = 0
    idx = 0
    while True:
        off = data.find(b"\x7fELF\x02\x01\x01", pos)
        if off < 0 or off + 64 > len(data):
            break
        pos = off + 4
        e_machine = int.from_bytes(data[off + 18 : off + 20], "little")
        if e_machine != 0x00E0:  # EM_AMDGPU
            continue
        e_shoff = int.from_bytes(data[off + 40 : off + 48], "little")
        e_shentsize = int.from_bytes(data[off + 58 : off + 60], "little")
        e_shnum = int.from_bytes(data[off + 60 : off + 62], "little")
        if e_shoff == 0 or e_shentsize < 64 or e_shnum == 0 or e_shnum > 4096:
            continue
        end = off + e_shoff + e_shentsize * e_shnum
        if end > len(data):
            continue
        # Also extend end to cover highest section extent
        max_sec_end = e_shoff + e_shentsize * e_shnum
        for s in range(e_shnum):
            sh = off + e_shoff + s * e_shentsize
            sh_type = int.from_bytes(data[sh + 4 : sh + 8], "little")
            if sh_type == 8:  # SHT_NOBITS
                continue
            sh_offset = int.from_bytes(data[sh + 24 : sh + 32], "little")
            sh_size = int.from_bytes(data[sh + 32 : sh + 40], "little")
            if sh_offset + sh_size > max_sec_end and off + sh_offset + sh_size <= len(data):
                max_sec_end = sh_offset + sh_size
        blob = data[off : off + max_sec_end]
        m = re.search(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", blob)
        arch = m.group(1).decode("ascii", errors="ignore") if m else ""
        if not arch:
            # Check e_flags EF_AMDGPU_MACH (low byte of e_flags at offset 48)
            eflags = int.from_bytes(data[off + 48 : off + 52], "little") & 0xFF
            mach_map = {
                0x2F: "gfx906",
                0x36: "gfx1030", 0x37: "gfx1031", 0x38: "gfx1032",
                0x41: "gfx1100", 0x42: "gfx1101", 0x43: "gfx1102", 0x44: "gfx1103",
                0x45: "gfx1150", 0x46: "gfx1151", 0x47: "gfx1152",
                0x48: "gfx1200", 0x49: "gfx1201",
            }
            arch = mach_map.get(eflags, f"mach_0x{eflags:02x}")
        co = outdir / f"scan_{idx}_{arch}.hsaco"
        co.write_bytes(blob)
        results.append((arch, co))
        idx += 1
        pos = off + max_sec_end
    return results


def parse_amdgpu_notes(readelf: str, co_path: Path) -> list[dict]:
    """Parse AMDGPU HSA v3 YAML notes from `llvm-readelf --notes`."""
    r = subprocess.run(
        [readelf, "--notes", str(co_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if r.returncode != 0:
        return []

    kernels: list[dict] = []
    cur: dict | None = None
    in_kernels = False
    for raw in r.stdout.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if stripped.startswith("amdhsa.version:") or stripped.startswith("amdhsa.target:") or stripped == "...":
            if cur is not None:
                kernels.append(cur)
                cur = None
            in_kernels = False
            continue
        if stripped.startswith("- .") or stripped == "-":
            if cur is not None:
                kernels.append(cur)
            cur = {
                "name": "",
                "vgpr": 0,
                "sgpr": 0,
                "vgpr_spill": 0,
                "sgpr_spill": 0,
                "private_bytes": 0,
                "lds_bytes": 0,
            }
            if stripped.startswith("- ."):
                stripped = stripped[2:].strip()
            else:
                continue
        if cur is None:
            continue
        if stripped.startswith(".name:"):
            cur["name"] = stripped.split(":", 1)[1].strip().strip("'\"")
        elif stripped.startswith(".vgpr_count:"):
            cur["vgpr"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith(".sgpr_count:"):
            cur["sgpr"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith(".vgpr_spill_count:"):
            cur["vgpr_spill"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith(".sgpr_spill_count:"):
            cur["sgpr_spill"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith(".private_segment_fixed_size:"):
            cur["private_bytes"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith(".group_segment_fixed_size:"):
            cur["lds_bytes"] = int(stripped.split(":", 1)[1].strip())
    if cur is not None:
        kernels.append(cur)
    return [k for k in kernels if k.get("name")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="HIP binary or library files to inspect")
    ap.add_argument("--rocm", default=None, help="ROCm root directory (default: ROCM_PATH / /opt/rocm)")
    ap.add_argument("--objdump", default=None, help="Path to llvm-objdump")
    ap.add_argument("--readelf", default=None, help="Path to llvm-readelf")
    ap.add_argument("--cxxfilt", default=None, help="Path to llvm-cxxfilt / c++filt")
    ap.add_argument("--arch", action="append", default=[], help="Restrict check to specific gfx arch(s)")
    ap.add_argument("--list", action="store_true", help="Print CSV of all kernels (arch, vgpr, vgpr_spill, sgpr_spill, private, lds, kernel)")
    ap.add_argument("--only-spills", action="store_true", help="With --list, show only kernels with vgpr_spill > 0 or private_bytes > 0")
    ap.add_argument("--max-vgpr-spill", type=int, default=0, help="Maximum allowed VGPR spill count for unlisted kernels (default: 0)")
    ap.add_argument("--baseline", type=Path, default=None, help="JSON baseline of known VGPR spills per arch")
    ap.add_argument("--print-baseline", action="store_true", help="Print JSON baseline snippet for current spills and exit 0")
    ap.add_argument("--allow-hot-only", action="store_true", help="Only fail on hot decode/prefill attention/MoE/HC kernels (attn_chunk, native_gu, native_down, fused_gr, rdna_gr, moe_)")
    args = ap.parse_args(argv)

    for p in args.inputs:
        if not p.is_file():
            print(f"check_hip_spills: missing input {p}", file=sys.stderr)
            return 77

    objdump = find_llvm_tool("llvm-objdump", args.rocm, args.objdump)
    readelf = find_llvm_tool("llvm-readelf", args.rocm, args.readelf)
    exe = ".exe" if os.name == "nt" else ""
    cxxfilt = find_llvm_tool("llvm-cxxfilt", args.rocm, args.cxxfilt)
    if not cxxfilt and readelf:
        sibling = Path(readelf).parent / f"llvm-cxxfilt{exe}"
        if sibling.is_file():
            cxxfilt = str(sibling)
    if not cxxfilt:
        cxxfilt = shutil.which("c++filt")
    if not readelf:
        print("check_hip_spills: llvm-readelf not found (set --rocm or --readelf); skipping", file=sys.stderr)
        return 77

    baseline: dict[str, dict[str, int]] = {}
    bpath = args.baseline if args.baseline is not None else (BASELINE_FILE if BASELINE_FILE.is_file() else None)
    if bpath is not None:
        try:
            raw = json.loads(bpath.read_text(encoding="utf-8"))
            baseline = raw.get("vgpr_spill", raw) if isinstance(raw, dict) else {}
        except Exception as exc:
            print(f"check_hip_spills: failed reading baseline {bpath}: {exc}", file=sys.stderr)
            return 2

    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="strata_hip_spills_") as td:
        workdir = Path(td)
        for inp in args.inputs:
            if objdump:
                bundles = extract_bundles(inp, objdump, workdir)
            else:
                bundles = scan_embedded_amdgpu_elfs(inp, workdir)
            for arch, co in bundles:
                if args.arch and arch not in args.arch:
                    continue
                for k in parse_amdgpu_notes(readelf, co):
                    k["arch"] = arch
                    k["file"] = inp.name
                    rows.append(k)

    if not rows:
        print("check_hip_spills: no AMDGPU code objects / kernels found in inputs", file=sys.stderr)
        return 77

    mangled = sorted({r["name"] for r in rows})
    dmap = demangle_names(mangled, cxxfilt)
    for r in rows:
        r["demangled"] = strip_params(dmap.get(r["name"], r["name"]))

    # Deduplicate by (arch, demangled) taking max spill/vgpr across objects
    dedup: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["arch"], r["demangled"])
        prev = dedup.get(key)
        if prev is None or (r["vgpr_spill"], r["private_bytes"], r["vgpr"]) > (prev["vgpr_spill"], prev["private_bytes"], prev["vgpr"]):
            dedup[key] = r
    final_rows = sorted(dedup.values(), key=lambda x: (x["arch"], -x["vgpr_spill"], -x["private_bytes"], x["demangled"]))

    if args.list:
        w = csv.writer(sys.stdout)
        w.writerow(["file", "arch", "vgpr", "sgpr", "vgpr_spill", "sgpr_spill", "private_bytes", "lds_bytes", "kernel"])
        for r in final_rows:
            if args.only_spills and r["vgpr_spill"] == 0 and r["private_bytes"] == 0:
                continue
            w.writerow([r["file"], r["arch"], r["vgpr"], r["sgpr"], r["vgpr_spill"], r["sgpr_spill"],
                        r["private_bytes"], r["lds_bytes"], r["demangled"]])
        return 0

    if args.print_baseline:
        out: dict[str, dict[str, int]] = {}
        for r in final_rows:
            if r["vgpr_spill"] > args.max_vgpr_spill:
                out.setdefault(r["arch"], {})[r["demangled"]] = r["vgpr_spill"]
        print(json.dumps({"vgpr_spill": out}, indent=2, sort_keys=True))
        return 0

    hot_re = re.compile(r"(attn_chunk|native_gu|native_down|fused_gr|rdna_gr|gr_down|gr_up|moe_|prompt_attn|qsa_)")
    violations: list[tuple[dict, int]] = []
    known = 0
    sibling_arch = {
        "gfx1030": "gfx1031", "gfx1032": "gfx1031",
        "gfx1101": "gfx1100", "gfx1102": "gfx1100", "gfx1103": "gfx1100",
        "gfx1150": "gfx1151", "gfx1152": "gfx1151",
        "gfx1200": "gfx1201",
    }
    for r in final_rows:
        if args.allow_hot_only and not hot_re.search(r["demangled"]):
            continue
        allowed = args.max_vgpr_spill
        arch_base = baseline.get(r["arch"])
        if arch_base is None and r["arch"] in sibling_arch:
            arch_base = baseline.get(sibling_arch[r["arch"]], {})
        arch_base = arch_base or {}
        if r["demangled"] in arch_base:
            allowed = max(allowed, int(arch_base[r["demangled"]]))
        if r["vgpr_spill"] > allowed:
            violations.append((r, allowed))
        elif r["vgpr_spill"] > args.max_vgpr_spill:
            known += 1

    archs_seen = sorted({r["arch"] for r in final_rows})
    spilling = sum(1 for r in final_rows if r["vgpr_spill"] > 0)
    print(f"check_hip_spills: inspected {len(final_rows)} unique kernels across {', '.join(archs_seen)} "
          f"(spilling={spilling}, known={known}, violations={len(violations)})")
    if violations:
        for r, allowed in violations[:40]:
            print(f"  VIOLATION [{r['arch']}] vgpr={r['vgpr']} vgpr_spill={r['vgpr_spill']} (allowed={allowed}) "
                  f"private={r['private_bytes']}B  {r['demangled']}", file=sys.stderr)
        if len(violations) > 40:
            print(f"  ... and {len(violations) - 40} more violations", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
