"""Split a NemoChonk GGUF into role GGUFs: dense, experts and shared.

Zero-copy inspection and streaming GGUF splitter for `nemochonk` files
(NemoChonk-Nano-95B-A7B, e.g. the MXFP4 OBLITERATUS shards) that separates:
  - dense:   attention / indexer / GDN, the embedding and the output head, every norm, the router,
             the shared experts, the latent MoE projections and the dense FFN
  - experts: the routed expert stacks (ffn_*_exps), so they can live on NVMe or another drive
             while the dense file stays with the engine
  - shared:  everything else (metadata tensors such as token maps)
  - mtp:     the next-token-prediction / NextN heads, by name (mtp.*, nextn, eh_proj, enorm, hnorm,
             shared_head) and by block index: a blk.N tensor at N >= the TRUNK block count
             (nemochonk.block_count - nemochonk.nextn_predict_layers) - the real NemoChonk MTP GGUF
             is blk.40.* of a 40-block trunk and declares block_count 41 with one NextN layer
  - dflash2: the draft / flash drafter (dflash, dspark, draft, markov_*, conf_proj, selector_,
             _conv_, fc.weight, enc.output_norm), and every tensor of a shard whose architecture is
             `dflash` or `dflash2`

The tensor names are the engine's NemoChonk layout table (engine/include/strata/core/family_layout.hpp:
layer_tensors / global_tensors), i.e. the published IQ1_S's tensor directory that src/nemochonk reads.
Headers are parsed with tools/dsv41/pack_gguf.py's Gguf class; tensor bytes are streamed 16 MiB at a
time into one GGUF per role with a minimal GGUF v3 header.  An existing <role>.gguf.tmp is resumed
from the manifest written beside it, so a shard consumed by an earlier run can be skipped.
"""
from __future__ import annotations

import argparse
import hashlib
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
LOGGER = logging.getLogger("nemochonk_split_gguf")

# The Gguf reader (and the ggml type table) live in this checkout's tools/dsv41; an installed control
# tools folder is the fallback when the script is run from a deployment without the repository.
_TOOLS_DIR = Path(__file__).resolve().parents[1]
if (_TOOLS_DIR / "dsv41" / "pack_gguf.py").is_file():
    sys.path.insert(0, str(_TOOLS_DIR))
_CONTROL_TOOLS = Path(r"C:\Users\downl\AppData\Local\Programs\Strata\control\tools")
if _CONTROL_TOOLS.is_dir():
    sys.path.append(str(_CONTROL_TOOLS))

ROLES: tuple[str, ...] = ("dense", "experts", "shared", "mtp", "dflash2")
CHUNK_BYTES = 16 << 20           # tensor bytes copied per read/write
GGUF_STRING = 8                 # GGUF metadata value type: string
GGUF_UINT32 = 4                 # GGUF metadata value type: uint32

# The routed expert stacks: ffn_up_exps / ffn_down_exps / ffn_gate_exps (one tensor a layer, every
# expert stacked inside).  The shared experts are spelled `shexp` and do not match.
_EXPERTS_RE = re.compile(r"_exps(?:\.|$)")

# The MTP (next-token-prediction / NextN) heads: the DSV41 splitter's _MTP_RE (dsv41_split_gguf.py):
# mtp.N.*, blk.N.mtp.*, and the NextN block's eh_proj / enorm / hnorm / shared_head tensors.
_MTP_RE = re.compile(r"(?:^mtp\.|\.mtp\.|nextn|eh_proj|enorm|hnorm|shared_head)", re.I)
_BLK_RE = re.compile(r"^blk\.(\d+)\.")

# The DFlash2 draft / flash drafter: explicit names (dflash, dspark, draft, markov_*, conf_proj,
# selector_*, *_conv_*, and the generic head tensors the DS41214 DSpark drafter used: fc.weight,
# enc.output_norm).  Checked before _MTP_RE, because a packed drafter's head tensors can sit under an
# mtp.N.* prefix (tools/dsv41/pack_gguf.py renames fc -> mtp.0.main_proj and markov_w1 ->
# mtp.N.markov_head.embed).  A whole shard of architecture `dflash` / `dflash2` is dflash2 too
# (_DFLASH2_ARCHS, applied in inspect_shards).
_DFLASH2_RE = re.compile(
    r"(?:dflash|dspark|draft|markov_|conf_proj|selector_|_conv_"
    r"|(?:^|\.)fc\.weight$|(?:^|\.)enc\.output_norm)",
    re.I,
)
_DFLASH2_ARCHS = ("dflash", "dflash2")

# The dense part, everything the engine touches for every token: attention projections, the
# sparse-attention indexer, the GDN mixer, the hyper-connections, the router (ffn_gate_inp and its
# exp_probs_b bias), the latent MoE projections, the shared experts, the dense FFN, the embedding,
# the output norm and head, and every norm the patterns above do not already name.
_DENSE_RE = re.compile(
    r"(?:^|\.)(?:attn_|indexer\.|ssm_|hc_|ffn_|exp_probs_b|token_embd|output)"
    r"|_norm\."
)

# ggml type -> (name, values a block, bytes a block) for the standard types pack_gguf.TYPES leaves
# out; the integer types carry the metadata tensors (token maps and the like).
_EXTRA_TYPES = {
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    9: ("Q8_1", 32, 36), 15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
}


def classify_tensor(name: str, block_count: int | None = None) -> str:
    """Classify a GGUF tensor name into one of ROLES.

    `block_count` is the TRUNK block count (nemochonk.block_count - nemochonk.nextn_predict_layers
    when the file declares NextN layers): a blk.N tensor at N >= block_count is the MTP block.  The
    real NemoChonk MTP GGUF holds blk.40.* of a 40-block trunk under ordinary names
    (blk.40.attn_q.weight, blk.40.ffn_down_exps.weight, ...), so the index rule runs before the
    experts / dense name rules.
    """
    if _DFLASH2_RE.search(name):
        return "dflash2"
    if block_count is not None and block_count > 0:
        m = _BLK_RE.match(name)
        if m and int(m.group(1)) >= block_count:
            return "mtp"
    if _MTP_RE.search(name):
        return "mtp"
    if _EXPERTS_RE.search(name):
        return "experts"
    if _DENSE_RE.search(name):
        return "dense"
    return "shared"


def tensor_nbytes(typ: int, dims: list[int] | tuple[int, ...]) -> int:
    """A tensor's data size in bytes from its ggml type id and dimensions."""
    from dsv41.pack_gguf import TYPES  # type: ignore[import-not-found]

    elems = 1
    for d in dims:
        elems *= int(d)
    spec = TYPES.get(typ) or _EXTRA_TYPES.get(typ)
    if spec is None:
        raise SystemExit("tensor type %d is unknown: cannot compute its size" % typ)
    _, blk_vals, blk_bytes = spec
    if elems % blk_vals:
        raise SystemExit("%d values is not a whole number of %d-value blocks (type %d)" % (elems, blk_vals, typ))
    return elems // blk_vals * blk_bytes


def _trunk_blocks(kv: dict[str, Any], fallback: int | None) -> int | None:
    """The trunk block count of one shard: block_count minus the NextN layers it declares."""
    block_count = kv.get("nemochonk.block_count", fallback)
    if not isinstance(block_count, int):
        return None
    nextn = kv.get("nemochonk.nextn_predict_layers", 0)
    return block_count - (nextn if isinstance(nextn, int) else 0)


def inspect_shards(shard_paths: list[Path]) -> dict[str, Any]:
    """Read GGUF headers across all shards and classify tensors into the roles."""
    from dsv41.pack_gguf import Gguf  # type: ignore[import-not-found]

    parsed = [Gguf(p) for p in shard_paths]
    # a shard may carry its own block_count (the MTP file declares 41 with one NextN layer); else the
    # first shard that has one stands for the model
    model_blocks = next(
        (int(g.kv["nemochonk.block_count"]) for g in parsed if isinstance(g.kv.get("nemochonk.block_count"), int)),
        None,
    )
    buckets: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLES}
    bucket_bytes = {role: 0 for role in ROLES}
    for g in parsed:
        drafter = g.kv.get("general.architecture") in _DFLASH2_ARCHS
        blocks = _trunk_blocks(g.kv, model_blocks)
        for name, typ, dims, rel_off in g.tensors:
            nbytes = tensor_nbytes(typ, dims)
            role = "dflash2" if drafter else classify_tensor(name, blocks)
            buckets[role].append(
                {
                    "name": name,
                    "type": int(typ),
                    "dims": [int(d) for d in dims],
                    "file": str(g.path),
                    "abs_offset": int(g.data_start + rel_off),
                    "bytes": nbytes,
                }
            )
            bucket_bytes[role] += nbytes
    return {
        "shards": [str(p) for p in shard_paths],
        "counts": {role: len(buckets[role]) for role in ROLES},
        "bytes": bucket_bytes,
        "gib": {role: round(bucket_bytes[role] / (1024**3), 3) for role in ROLES},
        "tensors": buckets,
    }


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _kv_string(key: str, value: str) -> bytes:
    kb, vb = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", GGUF_STRING, len(vb)) + vb


def _kv_uint32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", GGUF_UINT32, int(value))


def build_header(
    source_kv: dict[str, Any],
    tensor_entries: list[dict[str, Any]],
    role: str,
    align: int,
) -> bytes:
    """A minimal GGUF v3 header for one role: four metadata keys and the tensors' infos and offsets."""
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensor_entries), 4)
    buf += _kv_string("general.architecture", str(source_kv.get("general.architecture", "nemochonk")))
    buf += _kv_string("general.name", "%s-%s" % (source_kv.get("general.name", "NemoChonk"), role))
    # Explicit, so a reader of the split file aligns the data section exactly as it was written
    # (the source's alignment, which is what the offsets below use).
    buf += _kv_uint32("general.alignment", align)
    buf += _kv_string("strata.split_role", role)
    cur_off = 0
    for entry in tensor_entries:
        nb = entry["name"].encode("utf-8")
        dims = entry["dims"]
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", int(entry["type"]), cur_off)
        cur_off += _align_up(int(entry["bytes"]), align)
    buf += b"\x00" * (_align_up(len(buf), align) - len(buf))
    return bytes(buf)


def _manifest_path(tmp_path: Path) -> Path:
    return tmp_path.with_name(tmp_path.name + ".manifest.json")


def _write_manifest(
    path: Path,
    role: str,
    align: int,
    header: bytes,
    entries: list[dict[str, Any]],
) -> None:
    payload = {
        "version": 1,
        "role": role,
        "align": align,
        "header_bytes": len(header),
        "header_sha256": hashlib.sha256(header).hexdigest(),
        "tensors": [
            {
                "name": e["name"],
                "type": int(e["type"]),
                "dims": [int(d) for d in e["dims"]],
                "file": str(Path(e["file"]).resolve()),
                "abs_offset": int(e["abs_offset"]),
                "bytes": int(e["bytes"]),
            }
            for e in entries
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _resume_entries(
    tmp_path: Path,
    manifest_path: Path,
    role: str,
    align: int,
    source_kv: dict[str, Any],
    current_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The tensor plan of an interrupted run, checked against the manifest and the tensors at hand."""
    if not manifest_path.is_file():
        raise SystemExit(
            "%s exists but %s does not: delete the .tmp to restart" % (tmp_path, manifest_path.name)
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("role") != role or int(manifest.get("align", 32)) != align:
        raise SystemExit("%s: its manifest is for another role or alignment: delete the .tmp to restart" % tmp_path)
    entries: list[dict[str, Any]] = manifest.get("tensors") or []
    header = build_header(source_kv, entries, role, align)
    if len(header) != int(manifest.get("header_bytes", -1)) or hashlib.sha256(header).hexdigest() != manifest.get(
        "header_sha256"
    ):
        raise SystemExit("%s: its manifest does not match the source metadata now: delete the .tmp to restart" % tmp_path)
    if tmp_path.stat().st_size < len(header):
        raise SystemExit("%s is shorter than its header: delete the .tmp to restart" % tmp_path)
    with tmp_path.open("rb") as f:
        if f.read(len(header)) != header:
            raise SystemExit("%s: its header differs from the manifest's: delete the .tmp to restart" % tmp_path)

    current = {e["name"]: e for e in current_entries}
    planned = {e["name"] for e in entries}
    for e in entries:
        if not Path(e["file"]).exists():
            continue        # this shard was consumed in an earlier run; its region must already be in the tmp
        c = current.get(e["name"])
        if c is None or (
            int(c["type"]), tuple(int(d) for d in c["dims"]), int(c["abs_offset"]), int(c["bytes"])
        ) != (int(e["type"]), tuple(int(d) for d in e["dims"]), int(e["abs_offset"]), int(e["bytes"])):
            raise SystemExit(
                "%s: %s is not in the shards as the manifest records it: delete the .tmp to restart"
                % (tmp_path, e["name"])
            )
    missing = sorted(set(current) - planned)
    if missing:
        raise SystemExit(
            "%s does not hold %s: delete the .tmp to restart" % (tmp_path, ", ".join(missing[:3]))
        )
    return entries


def write_split_gguf(
    out_path: Path,
    source_kv: dict[str, Any],
    tensor_entries: list[dict[str, Any]],
    role: str,
    shard_remaining: dict[str, int] | None = None,
) -> Path:
    """Stream raw tensor bytes from source shards into one role's standalone split GGUF.

    `shard_remaining` (--delete-consumed) counts, a shard, the tensors still to be written from it;
    a shard is deleted when its count reaches zero, i.e. after every tensor in it was written.
    """
    align = int(source_kv.get("general.alignment", 32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gguf.tmp")
    manifest_path = _manifest_path(tmp_path)
    resume = tmp_path.exists()
    if resume:
        entries = _resume_entries(tmp_path, manifest_path, role, align, source_kv, list(tensor_entries))
        LOGGER.info("Resuming %s from an existing %s", out_path.name, tmp_path.name)
    else:
        entries = sorted(tensor_entries, key=lambda e: (e["file"], int(e["abs_offset"])))
        manifest_path.unlink(missing_ok=True)
    if not entries:
        raise ValueError("No tensors classified for role '%s'." % role)
    header = build_header(source_kv, entries, role, align)
    total = len(header) + sum(_align_up(int(e["bytes"]), align) for e in entries)
    if not resume:
        _write_manifest(manifest_path, role, align, header, entries)

    open_files: dict[str, Any] = {}
    try:
        with tmp_path.open("r+b" if resume else "wb") as out_f:
            out_f.seek(0)
            out_f.write(header)
            cur = len(header)
            for entry in entries:
                fpath = entry["file"]
                padded = _align_up(int(entry["bytes"]), align)
                if not Path(fpath).exists():
                    # --delete-consumed removed this shard in an earlier run: the region must be here.
                    if tmp_path.stat().st_size >= cur + padded:
                        cur += padded
                        continue
                    raise SystemExit(
                        "cannot resume %s: shard %s is gone and %s is not fully present in %s; "
                        "delete the .tmp to restart" % (out_path, fpath, entry["name"], tmp_path.name)
                    )
                if fpath not in open_files:
                    open_files[fpath] = open(fpath, "rb")
                src_f = open_files[fpath]
                src_f.seek(int(entry["abs_offset"]))
                remaining = int(entry["bytes"])
                out_f.seek(cur)
                while remaining > 0:
                    chunk = src_f.read(min(remaining, CHUNK_BYTES))
                    if not chunk:
                        raise EOFError("Unexpected EOF reading %s from %s" % (entry["name"], fpath))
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
            out_f.truncate(total)
    finally:
        for fh in open_files.values():
            fh.close()

    tmp_path.replace(out_path)
    manifest_path.unlink(missing_ok=True)
    LOGGER.info(
        "Wrote %s (%d tensors, %.2f GiB)", out_path, len(entries), out_path.stat().st_size / (1024**3)
    )
    return out_path


def metadata_kv(shards: list[Path]) -> dict[str, Any]:
    """KV metadata for split outputs: prefer a nemochonk trunk shard, not a DFlash-only drafter."""
    from dsv41.pack_gguf import Gguf  # type: ignore[import-not-found]

    src_kv: dict[str, Any] = {}
    for sp in shards:
        kv = Gguf(sp).kv
        arch = str(kv.get("general.architecture", "")).lower()
        if arch == "nemochonk":
            return kv
        if not src_kv and arch not in _DFLASH2_ARCHS:
            src_kv = kv
    return src_kv if src_kv else Gguf(shards[0]).kv


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with NemoChonk GGUF shards")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for the split GGUFs")
    parser.add_argument(
        "--roles",
        default=",".join(ROLES),
        help="Comma-separated roles to emit: %s (default all)" % ",".join(ROLES),
    )
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect tensor classification and sizes")
    parser.add_argument("--only-shards", default=None, help="Comma-separated shard filename substrings to include")
    parser.add_argument(
        "--delete-consumed",
        action="store_true",
        help="Delete each source shard once every tensor in it has been written to a requested role output",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="After inspect or split, print one JSON summary line on stdout (logs stay on stderr)",
    )
    args = parser.parse_args(argv)

    shards = sorted(p for p in args.input_dir.glob("*.gguf") if not p.name.endswith(".tmp"))
    if args.only_shards:
        wanted = [w.strip() for w in args.only_shards.split(",") if w.strip()]
        shards = [p for p in shards if any(w in p.name for w in wanted)]
    if not shards:
        LOGGER.error("No .gguf shards found in %s", args.input_dir)
        return 1

    info = inspect_shards(shards)
    LOGGER.info("Shards: %d", len(shards))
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
        if args.json:
            print(
                json.dumps(
                    {
                        "tool": "nemochonk_splitter",
                        "inspect_only": bool(args.inspect_only),
                        "counts": info["counts"],
                        "gib": info["gib"],
                        "shards": info["shards"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        return 0

    src_kv = metadata_kv(shards)
    roles = [r.strip().lower() for r in args.roles.split(",") if r.strip()]
    unknown = [r for r in roles if r not in ROLES]
    if unknown:
        parser.error("unknown role(s) %s; choose from %s" % (unknown, list(ROLES)))
    shard_roles: dict[str, set[str]] = {}
    for role_name, role_entries in info["tensors"].items():
        for entry in role_entries:
            shard_roles.setdefault(entry["file"], set()).add(role_name)
    # Count every tensor of a shard, not only the requested roles': a tensor of a role that is not
    # written leaves its shard unconsumed, so the shard (and that tensor) survives.
    remaining = {s: sum(1 for r in ROLES for e in info["tensors"][r] if e["file"] == s) for s in shard_roles}
    written: set[str] = set()
    for role in roles:
        entries = info["tensors"][role]
        out_path = args.out_dir / ("nemochonk-%s.gguf" % role)
        if not entries and not out_path.with_suffix(".gguf.tmp").exists():
            LOGGER.warning("Role '%s' has 0 tensors; skipping.", role)
            continue
        write_split_gguf(
            out_path,
            src_kv,
            entries,
            role,
            shard_remaining=remaining if args.delete_consumed else None,
        )
        written.add(role)
        if args.delete_consumed:
            for shard, needed in shard_roles.items():
                if needed <= written and Path(shard).exists():
                    Path(shard).unlink()
                    LOGGER.info("Deleted consumed shard %s", shard)
    if args.json:
        outputs = {
            role: str(args.out_dir / ("nemochonk-%s.gguf" % role))
            for role in roles
            if (args.out_dir / ("nemochonk-%s.gguf" % role)).is_file()
        }
        print(
            json.dumps(
                {
                    "tool": "nemochonk_splitter",
                    "roles": roles,
                    "written": sorted(written),
                    "outputs": outputs,
                    "counts": info["counts"],
                    "gib": info["gib"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
