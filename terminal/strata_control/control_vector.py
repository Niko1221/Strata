"""Launch-only control vectors. Never silently lose a group in a model adapter."""
import math
import re
from pathlib import Path
from strata_control import user_args as ua

SCALED = "--control-vector-scaled"
RANGE = "--control-vector-layer-range"
MODE = "--cvec-mode"
DIR = "--cvec-dir"
PLAIN = "--control-vector"
FLAGS = {SCALED, RANGE, MODE, DIR, PLAIN}


def split(args, *, dense=False):
    rest, vector, seen = [], [], {}
    for group in ua.groups(args):
        key = group[0]
        if not key.startswith(("--control-vector", "--cvec-")):
            rest.extend(group)
            continue
        if key not in FLAGS or key in seen or len(group) != (3 if key == RANGE else 2):
            raise ValueError(f"invalid or duplicate control vector argument: {key}")
        if any(not x or re.search(r"[\x00-\x1f\x7f]", x) for x in group):
            raise ValueError("invalid control vector value")
        seen[key] = group[1]
        if key == RANGE:
            lo, hi = group[1:]
            if not all(re.fullmatch(r"[0-9]+", x) for x in (lo, hi)) or not 1 <= int(lo) <= int(hi) <= 2147483647:
                raise ValueError("expected 1-based inclusive trunk layer range START END")
        if key == SCALED:
            for item in group[1].split(","):
                path, _, scale = item.rpartition(":")
                if not path or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", scale) or not math.isfinite(float(scale)) or abs(float(scale)) > 3.4028234663852886e38:
                    raise ValueError("expected FILE:SCALE with finite float32 scale")
        vector.extend(group)
    if vector:
        if (SCALED in seen) == (PLAIN in seen) or seen.get(MODE, "add") not in ("project", "add"):
            raise ValueError("control vector requires one source and add or project mode")
        if not re.fullmatch(r"per-layer|single:[1-9][0-9]*", seen.get(DIR, "per-layer")):
            raise ValueError("invalid --cvec-dir")
        if dense and (PLAIN in seen or "," in seen[SCALED] or seen.get(DIR, "per-layer") != "per-layer"):
            raise ValueError("dense requires one scaled per-layer vector")
    return rest, vector


def configure(cfg, vector):
    if not vector:
        return cfg
    rest, selected = split(vector, dense=cfg.get("arch") == "qwen38_dense")
    if rest or not selected:
        raise ValueError("invalid control vector preset")
    result = dict(cfg)
    for key in ("args", "user_args", "args_written"):
        if key in result:
            result[key] = split(result[key])[0]
    for key in ("args", "user_args"):
        result[key] = [*result.get(key, []), *selected]
    return result


def cli_vector(a):
    scaled = getattr(a, "control_vector_scaled", None)
    layers = getattr(a, "control_vector_layer_range", None)
    mode = getattr(a, "cvec_mode", None)
    if scaled is None and layers is None and mode is None:
        return []
    if not scaled:
        raise ValueError("--control-vector-scaled FILE:SCALE required")
    items = []
    for item in scaled.split(","):
        path, _, scale = item.rpartition(":")
        if not path:
            raise ValueError("expected FILE:SCALE")
        items.append(f"{Path(path).expanduser().resolve()}:{scale}")
    return split([SCALED, ",".join(items), *([RANGE, *layers] if layers else []), MODE, mode or "add"])[1]


def require_support(vector, help_text):
    if not vector:
        return
    words = set(help_text.split())
    mode = vector[vector.index(MODE)+1] if MODE in vector else "add"
    if not all(flag in words for flag in FLAGS.intersection(vector)) or not re.search(
            r"--cvec-mode\s+(?:add\|project|project\|add)(?=\s|$)", help_text):
        raise ValueError(f"selected engine does not advertise control vector {mode} support")


def confirm_loaded(vector, receipt):
    """The generic engine reports the inclusive range; reject silent clipping."""
    mode = vector[vector.index(MODE)+1] if MODE in vector else "add"
    match = re.fullmatch(r"(add|project):([0-9]+)-([0-9]+)(?::single[0-9]+)?", str(receipt))
    if not match or match[1] != mode:
        raise ValueError("engine did not confirm requested control vector mode")
    if RANGE in vector:
        i = vector.index(RANGE)
        if list(map(int, vector[i+1:i+3])) != [int(match[2]), int(match[3])]:
            raise ValueError("engine did not confirm inclusive trunk layer range")
