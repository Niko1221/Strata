"""Opt-in, persistent Qwen4 Lite startup placement. No model data is written."""

from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .qwen4_strp import decode_layout, encode_profile, layer_sizes


CACHE = "STRATA_QWEN4_PLACEMENT_CACHE"
SCHEMA = "q4-lite-rank-01-v1"
_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def _solve(*args):
    from .qwen4_knapsack import solve
    return solve(*args)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _option(args, flag, default=None):
    if args.count(flag) > 1 or any(a.startswith(flag + "=") for a in args):
        raise ValueError("ambiguous placement argument")
    if flag not in args:
        return default
    pos = args.index(flag) + 1
    if pos == len(args) or args[pos].startswith("--"):
        raise ValueError("missing placement argument")
    return args[pos]


def _fingerprint(path):
    # Large files stay mapped by the engine. Avoid streaming the entire GGUF
    # just to start a cached session. These are local invalidation hints.
    with path.open("rb") as f:
        s = os.fstat(f.fileno())
        if f.read(4) != b"GGUF":
            raise ValueError("expected GGUF")
        h = hashlib.sha256()
        for offset in sorted({0, max(0, s.st_size // 2 - 32768), max(0, s.st_size - 65536)}):
            f.seek(offset)
            h.update(f.read(65536))
    return (os.path.normcase(str(path)), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns,
            s.st_ctime_ns, h.hexdigest())


def _shards(path):
    match = _SHARD.match(path.name)
    if not match:
        return [_fingerprint(path)]
    prefix, part, total = match.groups()
    if not 1 <= int(part) <= int(total) <= 1024:
        raise ValueError("invalid shard range")
    return [_fingerprint(path.with_name(f"{prefix}-{i:05}-of-{total}{path.suffix}"))
            for i in range(1, int(total) + 1)]


def _model_identities(native, ple):
    identities = [_shards(native)]
    if ple is not None:
        # --ple-gguf opens only this file, even when it was shard 2 of another model.
        identities.append([_fingerprint(ple)])
    return identities


@contextmanager
def _locked(path):
    # One lock per key. The OS releases it on process exit, even on a crash.
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def _atomic(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".placement-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _valid(dest, meta, key):
    try:
        if meta.stat().st_size > 4096 or dest.stat().st_size != 81944:
            return False
        record = json.loads(meta.read_bytes())
        return (isinstance(record, dict) and record.get("schema") == SCHEMA and record.get("key") == key
                and record.get("profile_sha256") == _digest(dest.read_bytes()))
    except (OSError, ValueError):
        return False


def _prepare(args, env, cwd):
    root = Path(env[CACHE])
    if not root.is_absolute():
        raise ValueError("use an absolute cache directory")
    base = Path(cwd or ".")
    native = _option(args, "--native")
    profile = _option(args, "--expert-profile")
    pack = _option(args, "--pack")
    budget = _option(args, "--expert-cache", "auto")
    if not (native and pack and profile) or budget == "auto":
        return args, "skipped"
    # Only the measured single-GPU, zero extra guard layout is supported.
    if any(a in args for a in ("--ssd-experts", "--ram-experts-gb", "--expert-cache-per-layer",
                               "--layer-split", "--split-device", "--peer-device", "--remote-expert-opt",
                               "--expert-cache-device1", "--expert-cache-device2", "--expert-cache-device3",
                               "--expert-cache-remote-placement")):
        return args, "skipped"
    # The native --gpu option replaces inherited visibility before CUDA/HIP starts.
    if "--gpu" not in args and any("," in env.get(k, "") for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")):
        return args, "skipped"
    gpu = _option(args, "--gpu", "0")
    if not gpu.isdecimal() or env.get("STRATA_MMQ_DIRECT", "0") != "0":
        return args, "skipped"
    units = int(budget)
    gib = Decimal(_option(args, "--resident-budget-gib", "0"))
    if not gib.is_finite() or not 0 <= gib <= 65536 or not 0 < units <= 10240:
        raise ValueError("invalid budget")
    ram = int(gib * (1 << 30))
    file_rate = int(env.get("STRATA_QWEN4_FILE_MBPS", "87"))
    host_rate = int(env.get("STRATA_QWEN4_HOST_MBPS", "3300"))
    if not 0 < file_rate < host_rate:
        raise ValueError("invalid transfer rates")
    ranking = (base / profile).resolve(strict=True)
    save = _option(args, "--expert-profile-save")
    adaptive = bool(save and (base / save).resolve() == ranking)
    layout = (base / pack / "native_experts.txt").resolve(strict=True)
    native_path = (base / native).resolve(strict=True)
    ple = _option(args, "--ple-gguf")
    ple_path = (base / ple).resolve(strict=True) if ple else None
    if layout.stat().st_size > 1 << 20 or ranking.stat().st_size != 81944:
        return args, "skipped"
    descriptors = layout.read_bytes()
    seed = ranking.read_bytes()
    text = descriptors.decode("utf-8-sig")
    blobs = layer_sizes(text).values()
    if any(s % 256 for s in blobs):
        return args, "skipped"
    vram = units * max(blobs)
    # Freeze a self-updating seed only on first use. A separately supplied
    # static ranking is an input that can be intentionally replaced.
    settings = {flag: _option(args, flag) for flag in (
        "--kv", "--kv-resident", "--max-context", "--prefill", "--spec",
        "--vram-reserve-mib", "--ram-keep-gib", "--batch")}
    device = [gpu, env.get("CUDA_VISIBLE_DEVICES"), env.get("STRATA_KV_STAGE_OWN")]
    identities = _model_identities(native_path, ple_path)
    inputs = [SCHEMA, identities, _digest(descriptors), os.path.normcase(str(ranking)),
              "adaptive" if adaptive else _digest(seed), device, settings, vram, ram, file_rate, host_rate]
    key = _digest(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode())
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (key + ".bin")
    meta = root / (key + ".json")
    if dest.resolve() == ranking or (save and dest.resolve() == (base / save).resolve()):
        raise ValueError("placement must be separate from the input and learn target")
    with _locked(root / (key + ".lock")):
        if _valid(dest, meta, key):
            status = "hit"
        else:
            pairs, sizes = decode_layout(text, seed)
            tiers = _solve(sizes, vram, ram, file_rate, host_rate)
            if len(tiers) != 3 or sorted(i for t in tiers for i in t) != list(range(len(pairs))):
                raise ValueError("incomplete solver result")
            used = [sum(sizes[i] for i in t) for t in tiers]
            if used[0] > vram or used[1] > ram:
                raise ValueError("placement exceeds budget")
            if (identities != _model_identities(native_path, ple_path) or descriptors != layout.read_bytes()
                    or (not adaptive and seed != ranking.read_bytes())):
                raise ValueError("placement input changed during solve")
            output = encode_profile(pairs, tiers)
            record = dict(schema=SCHEMA, key=key, profile_sha256=_digest(output),
                          seed_sha256=_digest(seed), tier_bytes=used, tier_counts=list(map(len, tiers)),
                          budget_bytes=[vram, ram], rates_mbps=[file_rate, host_rate])
            _atomic(dest, output)
            _atomic(meta, json.dumps(record, sort_keys=True).encode())
            status = "solved"
    updated = list(args)
    updated[args.index("--expert-profile") + 1] = str(dest)
    return updated, status


def prepare(args, env, cwd=None):
    """Return a child-only argument list. A cache failure leaves the user's profile intact."""
    if not env.get(CACHE):
        return args, "disabled"
    try:
        return _prepare(args, env, cwd)
    except (OSError, ValueError, InvalidOperation, RuntimeError, ImportError, OverflowError):
        return args, "unavailable"
