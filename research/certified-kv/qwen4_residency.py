"""Opt-in Qwen4 Lite INT8 residency checks. Printing the plan changes no files."""

import argparse
import json
from pathlib import Path
import struct


CONTEXT, RESIDENT = 131072, 20480
LAYERS, CELLS, HEADS, DIM, GROUP = 10, 4, 2, 256, 64
TOP_K, WINDOW = 2048, 8
WIDTH = TOP_K + CELLS - 1
PAGE_BYTES = CELLS * HEADS * 2 * (DIM + 2 * (DIM // GROUP))


def bound(rows, *, blocked=False):
    """Upper bound on distinct pages in ONE layer and ONE resolve call.

    blocked requires at most 512 whole pages and two fragments per row.
    No assumption about overlap across queries in either mode.
    """
    if type(rows) is not int or not 1 <= rows <= WINDOW or type(blocked) is not bool:
        raise ValueError("expected 1 to 8 rows and an explicit Boolean grouping assumption")
    return rows * (TOP_K // CELLS + 2 if blocked else WIDTH)


def plan(*, resident=RESIDENT, rows=2, blocked=False):
    """Report payload and separate allocation terms in bytes, excluding alignment."""
    required = bound(rows, blocked=blocked)
    if type(resident) is not int or not 4096 <= resident < CONTEXT or resident % CELLS:
        raise ValueError("expected page-aligned cells within the streaming range")
    slots = resident // CELLS
    if slots < required:
        raise ValueError("resident slots cannot cover the declared worst case")
    before = LAYERS * (CONTEXT // CELLS) * PAGE_BYTES
    after = LAYERS * slots * PAGE_BYTES
    return dict(context=CONTEXT, resident=resident, slots=slots, int8_page_bytes=PAGE_BYTES,
                query_rows=rows, assumes_block_grouping=blocked, required_pages=required,
                gpu_payload_before=before, gpu_payload_after=after, saved_payload=before-after,
                host_payload_after=before, additional_map_arrays=LAYERS * (slots * 20 + 64),
                one_layer_staging_payload=before // LAYERS)


def count_pages(rows):
    """Check actual selected logical cells, including arbitrary order and duplicates."""
    bound(len(rows))
    pages = set()
    for row in rows:
        if not 1 <= len(row) <= WIDTH:
            raise ValueError("invalid row width")
        for cell in row:
            if type(cell) is not int or not 0 <= cell < CONTEXT:
                raise ValueError("invalid cell")
            pages.add(cell // CELLS)
    if len(pages) > RESIDENT // CELLS:
        raise ValueError("the selection exceeds this profile's slot capacity")
    return len(pages)


def manual_budget(ranked_bytes, target):
    """Invert the unguarded, single-device native profile allocator.

    Assumes the list covers the entire pack and free VRAM does not clip
    the requested budget. Always check effective slots in INFO as well.
    """
    if type(target) is not int or not 1 <= target <= len(ranked_bytes):
        raise ValueError("requested slot count outside the profile")
    if any(type(n) is not int or n <= 0 for n in ranked_bytes):
        raise ValueError("bad expert size")
    sizes = [(n + 255) // 256 * 256 for n in ranked_bytes]
    largest = max(sizes)
    used = sum(sizes[:target])
    units = (used + largest - 1) // largest
    if target < len(sizes) and units * largest >= used + sizes[target]:
        raise ValueError("no integer budget gives that exact slot count")
    return units


def budget_for_files(native_experts, placement, slots):
    """Read only the layer sizes and ranked pairs for this Q4 Lite pack."""
    lines = native_experts.read_text(encoding="utf-8").splitlines()
    if len(lines) != 41:
        raise ValueError("expected 40 trunk layers")
    layer_bytes = []
    for i, row in enumerate(lines[1:]):
        fields = row.split()
        if len(fields) != 8 or int(fields[0]) != i:
            raise ValueError("unexpected layer descriptor")
        layer_bytes.append(int(fields[4]))
    data = placement.read_bytes()
    if len(data) != 81944 or struct.unpack_from("<4s5I", data) != (b"STRP", 1, 40, 256, 10240, 10240):
        raise ValueError("expected a full Q4 Lite placement profile")
    pairs = list(struct.iter_unpack("<HH", data[24:24+4*10240]))
    if len(set(pairs)) != 10240 or any(l >= 40 or e >= 256 for l, e in pairs):
        raise ValueError("invalid profile permutation")
    return manual_budget([layer_bytes[l] for l, _ in pairs], slots)


def profile(cfg, *, expert_budget=None):
    """Return a copy for a pre-verified 40-layer Qwen4 Lite bridge. No file I/O.

    The caller must check model geometry, launcher overrides, free pinned RAM,
    actual resolve width/grouping and the native comparison on this machine.
    Optional expert_budget is measured in largest-blob units. Derive it
    from the effective slot count and actual placement with manual_budget.
    """
    plan()
    plan(rows=WINDOW, blocked=True)
    if cfg.get("args") != cfg.get("args_written"):
        raise ValueError("merge hand-edited arguments before changing the profile")
    if expert_budget is not None and (type(expert_budget) is not int or not 1 <= expert_budget <= 10240):
        raise ValueError("invalid expert budget")
    env = cfg.get("env")
    if not isinstance(env, dict) or any(
        k.upper().startswith("STRATA_KV_") and (k, v) != ("STRATA_KV_STAGE_OWN", "1")
        for k, v in env.items()
    ):
        raise ValueError("check existing KV environment overrides")
    result = dict(cfg, env=dict(env, STRATA_KV_STAGE_OWN="1"))
    for key in ("args", "args_written", "user_args"):
        args = cfg.get(key)
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("missing argument list")
        expected = {"--kv": "int8", "--max-context": str(CONTEXT), "--spec": "2",
                    "--gpu": "0", "--kv-resident": str(RESIDENT)}
        for flag, value in expected.items():
            if any(a.startswith(flag + "=") for a in args) or args.count(flag) > 1:
                raise ValueError("ambiguous argument " + flag)
            if flag in args:
                i = args.index(flag) + 1
                if args[i:i+1] != [value]:
                    raise ValueError("unexpected value for " + flag)
            elif key != "user_args" and flag != "--kv-resident":
                raise ValueError("missing " + flag)
        updated = args.copy()
        if expert_budget is not None:
            if updated.count("--expert-cache") != 1 or any(a.startswith("--expert-cache=") for a in updated):
                raise ValueError("one explicit expert cache setting per argument list required")
            i = updated.index("--expert-cache") + 1
            if updated[i:i+1] not in (["auto"], [str(expert_budget)]):
                raise ValueError("preserve the existing manual expert budget")
            updated[i] = str(expert_budget)
        if "--kv-resident" not in updated:
            updated.extend(["--kv-resident", str(RESIDENT)])
        result[key] = updated
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--blocked", action="store_true",
                        help="assume at most 512 full pages plus two fragments per row")
    parser.add_argument("--resident", type=int, default=RESIDENT)
    parser.add_argument("--expert-files", type=Path, nargs=2, metavar=("NATIVE_EXPERTS", "PLACEMENT"))
    parser.add_argument("--expert-slots", type=int, help="effective full-residency slots reported by INFO")
    args = parser.parse_args()
    report = plan(rows=args.rows, blocked=args.blocked, resident=args.resident)
    if (args.expert_files is None) != (args.expert_slots is None):
        parser.error("supply both --expert-files and --expert-slots")
    if args.expert_files:
        report["expert_cache_request"] = budget_for_files(*args.expert_files, args.expert_slots)
    print(json.dumps(report, indent=2))
