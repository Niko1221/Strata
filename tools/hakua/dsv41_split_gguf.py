"""Split DeepSeek-V4.1-Flash GGUF shards into trunk, Engram (n-gram), and MTP GGUF files.

Zero-copy inspection & streaming GGUF splitter that separates:
  - trunk GGUF: dense + MoE routed experts (excluding Engram & MTP tensors)
  - engram (n-gram) GGUF: engram_* / ngram / per_layer_token_embd tensors
  - mtp GGUF: nextn / mtp / blk.<L_mtp>.* tensors

Designed for AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF (IQ2_XXS
and other multi-shard DeepSeek-V4.1 GGUFs) so Engram (n-gram) and MTP layers can
be placed on separate tiers/drives or passed to Strata's dsv41 pack_gguf.py (--engram).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import struct
import sys
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("dsv41_split_gguf")

_CONTROL_TOOLS = Path(r"C:\Users\downl\AppData\Local\Programs\Strata\control\tools")
if _CONTROL_TOOLS.is_dir():
    sys.path.insert(0, str(_CONTROL_TOOLS))

_ENGRAM_RE = re.compile(r"(?:engram|ngram|per_layer_token_embd|ple_)", re.I)
_MTP_RE = re.compile(r"(?:^mtp\.|\.mtp\.|nextn|eh_proj|enorm|hnorm|shared_head)", re.I)
_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def classify_tensor(name: str, trunk_layers: int | None) -> str:
    """Classify a GGUF tensor into 'engram', 'mtp', or 'trunk'."""
    if _ENGRAM_RE.search(name):
        return "engram"
    if _MTP_RE.search(name):
        return "mtp"
    if trunk_layers is not None:
        m = _BLK_RE.match(name)
        if m and int(m.group(1)) >= trunk_layers:
            return "mtp"
    return "trunk"


def inspect_shards(shard_paths: list[Path], trunk_layers: int | None = None) -> dict[str, Any]:
    """Read GGUF headers across all shards and classify tensors into trunk/engram/mtp."""
    from dsv41.pack_gguf import Gguf, TYPES  # type: ignore[import-not-found]

    buckets: dict[str, list[dict[str, Any]]] = {"trunk": [], "engram": [], "mtp": []}
    bucket_bytes = {"trunk": 0, "engram": 0, "mtp": 0}
    inferred_trunk = trunk_layers

    parsed_shards = [Gguf(p) for p in shard_paths]
    if inferred_trunk is None and parsed_shards:
        kv = parsed_shards[0].kv
        block_count = kv.get("deepseek41.block_count") or kv.get("deepseek2.block_count")
        nextn = kv.get("deepseek41.nextn_predict_layers") or kv.get("deepseek2.nextn_predict_layers") or 0
        if isinstance(block_count, int):
            inferred_trunk = block_count - int(nextn)

    for g in parsed_shards:
        for name, typ, dims, rel_off in g.tensors:
            elems = 1
            for d in dims:
                elems *= int(d)
            if typ in TYPES:
                _, blk_vals, blk_bytes = TYPES[typ]
                nbytes = (elems // blk_vals) * blk_bytes
            else:
                # Fallback for metadata integer tensors (4 bytes/elem)
                nbytes = elems * 4
            kind = classify_tensor(name, inferred_trunk)
            buckets[kind].append(
                {
                    "name": name,
                    "type": typ,
                    "dims": dims,
                    "file": str(g.path),
                    "abs_offset": g.data_start + rel_off,
                    "bytes": nbytes,
                }
            )
            bucket_bytes[kind] += nbytes

    return {
        "shards": [str(p) for p in shard_paths],
        "trunk_layers": inferred_trunk,
        "counts": {k: len(v) for k, v in buckets.items()},
        "bytes": bucket_bytes,
        "gib": {k: round(v / (1024**3), 3) for k, v in bucket_bytes.items()},
        "tensors": buckets,
    }


def write_split_gguf(
    out_path: Path,
    source_kv: dict[str, Any],
    tensor_entries: list[dict[str, Any]],
    role: str,
    shard_remaining: dict[str, int] | None = None,
) -> Path:
    """Stream raw quantized tensor bytes from source shards into a standalone split GGUF."""
    if not tensor_entries:
        raise ValueError(f"No tensors classified for role '{role}'.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    align = int(source_kv.get("general.alignment", 32))

    # Minimal valid GGUF v3 header + essential metadata + raw tensor data stream
    kv_items: list[tuple[str, str]] = [
        ("general.architecture", str(source_kv.get("general.architecture", "deepseek41"))),
        ("general.name", f"{source_kv.get('general.name', 'DeepSeek-V4.1-Flash')}-{role}"),
        ("strata.split_role", role),
    ]

    header_buf = bytearray()
    header_buf.extend(b"GGUF")
    header_buf.extend(struct.pack("<IQQ", 3, len(tensor_entries), len(kv_items)))
    for k, v in kv_items:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        header_buf.extend(struct.pack("<Q", len(kb)))
        header_buf.extend(kb)
        header_buf.extend(struct.pack("<I", 8))  # GGUF_TYPE_STRING
        header_buf.extend(struct.pack("<Q", len(vb)))
        header_buf.extend(vb)

    # Compute relative aligned offsets in the output data section
    cur_off = 0
    for entry in tensor_entries:
        nb = entry["name"].encode("utf-8")
        dims = entry["dims"]
        header_buf.extend(struct.pack("<Q", len(nb)))
        header_buf.extend(nb)
        header_buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header_buf.extend(struct.pack("<Q", int(d)))
        header_buf.extend(struct.pack("<IQ", int(entry["type"]), cur_off))
        padded = ((int(entry["bytes"]) + align - 1) // align) * align
        cur_off += padded

    pad_header = ((len(header_buf) + align - 1) // align) * align - len(header_buf)
    header_buf.extend(b"\x00" * pad_header)

    tmp_path = out_path.with_suffix(".gguf.tmp")
    resume = tmp_path.exists() and tmp_path.stat().st_size >= len(header_buf)
    resume_offsets: dict[str, int] = {}
    if resume:
        from dsv41.pack_gguf import Gguf  # type: ignore[import-not-found]

        # The existing header IS the plan of the earlier run: its tensor table keeps the
        # order and offsets even when some source shards were already deleted.  Never
        # rewrite it - a fresh inspection sees fewer tensors than the header holds.
        _old = Gguf(tmp_path)
        resume_offsets = {name: _old.data_start + off for name, _typ, _dims, off in _old.tensors}
        LOGGER.info("Resuming %s from an existing %s (%d tensors in its header)",
                    out_path.name, tmp_path.name, len(resume_offsets))
    open_files: dict[str, Any] = {}
    try:
        with tmp_path.open("r+b" if resume else "wb") as out_f:
            cur = len(header_buf)
            if not resume:
                out_f.seek(0)
                out_f.write(header_buf)
            for entry in tensor_entries:
                fpath = entry["file"]
                padded = ((int(entry["bytes"]) + align - 1) // align) * align
                if resume and entry["name"] in resume_offsets:
                    write_at = resume_offsets[entry["name"]]
                elif resume:
                    LOGGER.warning("Resume: %s is not in the old header; skipped", entry["name"])
                    continue
                else:
                    write_at = cur
                if fpath not in open_files:
                    open_files[fpath] = open(fpath, "rb")
                src_f = open_files[fpath]
                src_f.seek(int(entry["abs_offset"]))
                remaining = int(entry["bytes"])
                out_f.seek(write_at)
                while remaining > 0:
                    chunk = src_f.read(min(remaining, 16 << 20))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {entry['name']} from {fpath}")
                    out_f.write(chunk)
                    remaining -= len(chunk)
                pad = padded - int(entry["bytes"])
                if pad:
                    out_f.write(b"\x00" * pad)
                cur += padded
                if shard_remaining is not None:
                    shard_remaining[fpath] -= 1
                    if shard_remaining[fpath] == 0:
                        open_files.pop(fpath).close()
                        Path(fpath).unlink()
                        LOGGER.info("Deleted consumed shard %s", fpath)
    finally:
        for fh in open_files.values():
            fh.close()

    tmp_path.replace(out_path)
    LOGGER.info("Wrote %s (%d tensors, %.2f GiB)", out_path, len(tensor_entries), out_path.stat().st_size / (1024**3))
    return out_path


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with DeepSeek-V4.1 GGUF shards")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for split GGUFs")
    parser.add_argument("--trunk-layers", type=int, default=None, help="Override trunk layer count (layers >= N -> mtp)")
    parser.add_argument("--roles", default="engram,mtp", help="Comma-separated roles to emit: engram,mtp,trunk")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect tensor classification and sizes")
    parser.add_argument("--only-shards", default=None, help="Comma-separated shard filename substrings to include")
    parser.add_argument(
        "--delete-consumed",
        action="store_true",
        help="Delete each source shard once every tensor in it has been written to a requested role output",
    )
    args = parser.parse_args()

    shards = sorted(p for p in args.input_dir.glob("*.gguf") if not p.name.endswith(".tmp"))
    if args.only_shards:
        wanted = [w.strip() for w in args.only_shards.split(",") if w.strip()]
        shards = [p for p in shards if any(w in p.name for w in wanted)]
    if not shards:
        LOGGER.error("No .gguf shards found in %s", args.input_dir)
        return 1

    info = inspect_shards(shards, trunk_layers=args.trunk_layers)
    LOGGER.info("Shards: %d | trunk_layers=%s", len(shards), info["trunk_layers"])
    LOGGER.info("Tensor counts: %s", info["counts"])
    LOGGER.info("Sizes (GiB): %s", info["gib"])

    if args.inspect_only or not args.out_dir:
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            manifest = args.out_dir / "split_manifest.json"
            manifest.write_text(
                json.dumps({k: v for k, v in info.items() if k != "tensors"}, indent=2) + "\n",
                encoding="utf-8",
            )
            LOGGER.info("Wrote manifest %s", manifest)
        return 0

    from dsv41.pack_gguf import Gguf  # type: ignore[import-not-found]

    # Prefer a DeepSeek metadata shard (avoid stamping 'dflash' from a sorted DSpark drafter shard).
    src_kv: dict[str, Any] = {}
    for sp in shards:
        kv = Gguf(sp).kv
        arch = str(kv.get("general.architecture", "")).lower()
        if arch in ("deepseek41", "deepseek2", "dsv41"):
            src_kv = kv
            break
        if not src_kv and arch != "dflash":
            src_kv = kv
    if not src_kv:
        src_kv = Gguf(shards[0]).kv
    roles = [r.strip().lower() for r in args.roles.split(",") if r.strip()]
    shard_roles: dict[str, set[str]] = {}
    for tensor_role, entries in info["tensors"].items():
        for entry in entries:
            shard_roles.setdefault(entry["file"], set()).add(tensor_role)

    shard_sizes = {s: Path(s).stat().st_size if Path(s).exists() else 0 for s in shard_roles}
    remaining = {s: len([e for r in roles for e in (info["tensors"].get(r) or []) if e["file"] == s]) for s in shard_roles}
    written: set[str] = set()
    for role in roles:
        entries = info["tensors"].get(role) or []
        if not entries:
            LOGGER.warning("Role '%s' has 0 tensors; skipping.", role)
            continue
        entries = sorted(entries, key=lambda e: (shard_sizes.get(e["file"], 0), e["file"]))
        write_split_gguf(
            args.out_dir / f"dsv41-{role}.gguf", src_kv, entries, role,
            shard_remaining=remaining if args.delete_consumed else None,
        )
        written.add(role)
        if args.delete_consumed:
            for shard, needed in shard_roles.items():
                if needed <= written and Path(shard).exists():
                    Path(shard).unlink()
                    LOGGER.info("Deleted consumed shard %s", shard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
