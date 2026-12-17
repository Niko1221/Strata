"""Owned dense runner contract; preview is never a successful native load."""
from __future__ import annotations

import hashlib
from pathlib import Path

ARCH = "qwen38_dense"
KV = ("auto", "f16", "k8v4", "spin8_k8v4", "f16_turbo2", "f16_turbo3", "f16_turbo4")
LANGUAGES = ("ja", "model-default")
CODECS = {"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ2_S", "IQ3_S", "IQ4_XS", "PQ2_0", "PTQ1_0"}

def preview(metadata: dict, files: int) -> tuple[dict | None, str | None]:
    if metadata.get("architecture") != "qwen35":
        return None, None
    dims = metadata.get("dense_dimensions", {})
    common = {"attention.head_count_kv": 4, "attention.key_length": 256, "attention.value_length": 256,
              "ssm.state_size": 128, "ssm.group_count": 16}
    profiles = {
        "q38-27b": dict(common, embedding_length=5120, feed_forward_length=17408,
                        **{"attention.head_count": 24, "ssm.time_step_rank": 48, "ssm.inner_size": 6144}),
        "q38-9b": dict(common, embedding_length=4096, feed_forward_length=12288,
                       **{"attention.head_count": 16, "ssm.time_step_rank": 32, "ssm.inner_size": 4096}),
    }
    layers = {"q38-27b": 64, "q38-9b": 32}
    if files != 1 or metadata.get("split"):
        return None, "dense native runner requires one unsplit GGUF"
    if dims.get("expert_count", 0) or metadata.get("expert_tensor_types"):
        return None, "dense native runner does not support experts"
    nextn = dims.get("nextn_predict_layers", 0)
    if nextn not in (0, 1):
        return None, "dense native runner requires zero or one declared MTP layer"
    profile = next((name for name, expected in profiles.items()
                    if dims.get("block_count") == layers[name] + nextn
                    and all(dims.get(k) == v for k, v in expected.items())), None)
    if profile is None:
        return None, "incompatible dense qwen35 geometry; requires a supported 27B or 9B trunk"
    unknown = set(metadata.get("tensor_types", {})) - CODECS
    if unknown:
        return None, "unsupported dense weight codecs: " + ", ".join(sorted(unknown))
    if metadata.get("tokenizer_model") != "gpt2" or not all(metadata.get(k) for k in ("tokenizer_tokens_present", "tokenizer_merges_present")):
        return None, "dense native requires original GPT-2 tokenizer metadata"
    return {"family": ARCH, "model": "local", "basis": "dense_qwen35_geometry", "geometry": profile,
            "expected_expert_types": [], "expected_tensor_count": metadata.get("tensor_count_scanned"),
            "native_load": "unverified"}, None

def _check(ok):
    if not ok:
        raise ValueError("invalid dense steering arguments or GGUF")


def _vector(data, width, last, start, end, scale):
    import math
    import struct
    pos = 0

    def take(n):
        nonlocal pos
        _check(pos + n <= len(data))
        pos += n
        return data[pos-n:pos]

    def num(n=4):
        return int.from_bytes(take(n), 'little')

    def text():
        n = num(8)
        _check(n <= 4096)
        return take(n).decode('utf8')

    _check(take(4) == b'GGUF' and num() in (2, 3))
    count, keys = num(8), num(8)
    _check(1 <= count <= last and keys <= 256)
    meta = {}
    sizes = {0:1, 1:1, 2:2, 3:2, 6:4, 7:1, 10:8, 11:8, 12:8}
    for _ in range(keys):
        key, kind = text(), num()
        _check(key not in meta and (kind in sizes or kind in (4, 5, 8)))
        meta[key] = text() if kind == 8 else num() if kind in (4, 5) else take(sizes[kind])
    _check(meta.get('general.architecture') == 'controlvector')
    align = meta.get('general.alignment', 32)
    _check(type(align) is int and 8 <= align <= 4096 and not align & (align-1))
    rows = {}
    allowed = {f'direction.{i}' for i in range(1, last+1)}
    for _ in range(count):
        key = text()
        _check(key in allowed and key not in rows and num() == 1 and num(8) == width and num() == 0)
        rows[key] = num(8)
    _check(all(f'direction.{i}' in rows for i in range(start, end+1)))
    base = (pos+align-1) // align * align
    previous = 0
    for offset in sorted(rows.values()):
        previous_end = offset + width*4
        _check(offset >= previous and offset % align == 0 and base + previous_end <= len(data))
        previous = previous_end
        norm = sum(x*x for x in struct.unpack_from(f'<{width}f', data, base+offset))
        _check(0 < norm <= 3.4028234663852886e38 and math.sqrt(norm)*abs(scale) <= 3.4028234663852886e38)


def _steering(cfg, model, tail):
    import re
    import struct
    from strata_control import models
    v = cfg.get('activation_steering')
    _check(isinstance(v, dict) and set(v) == {'enabled','path','mode','scale','start','end'} and v['enabled'] is True)
    _check(cfg.get('arch') == ARCH and cfg.get('native_runner') == ARCH and cfg.get('backend') == 'cuda' and not cfg.get('refusal_projection'))
    _check(len(tail) == 9 and tail[0] == '--control-vector-scaled' and tail[2] == '--control-vector-layer-range'
           and tail[5:] == ['--cvec-mode', v['mode'], '--cvec-dir', 'per-layer'] and v['mode'] in ('project', 'add'))
    raw, _, token = tail[1].rpartition(':')
    _check(re.fullmatch(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?', token))
    scale = float(token)
    _check(type(v['scale']) in (float, int) and scale == v['scale'] and 0 < abs(scale) <= 3.4028234663852886e38)
    _check(struct.unpack('<f', struct.pack('<f', scale))[0] != 0)
    start, end = v['start'], v['end']
    _check(type(start) is type(end) is int and 1 <= start <= end <= 64 and tail[3:5] == [str(start),str(end)])
    _check(isinstance(v['path'], str) and Path(v['path']) == Path(raw))
    try:
        for name in (raw, model):
            path = Path(name)
            _check(path.is_absolute() and path.suffix.lower() == '.gguf' and len(name) <= 4096
                   and not re.search(r'^[\\/]{2}|[,\x00-\x1f\x7f]', name) and ':' not in name[len(path.drive):]
                   and not path.is_symlink() and path.resolve(strict=True) == path and path.is_file())
        plan = models.plan_import(model)
        profile = (plan.get('candidate_selection') or {}).get('geometry')
        _check(not plan.get('issues') and profile in ('q38-9b', 'q38-27b'))
        width, last = (4096, 32) if profile == 'q38-9b' else (5120, 64)
        _check(end <= last)
        with Path(raw).open('rb') as stream:
            data = stream.read(8*1024*1024+1)
        _check(len(data) <= 8*1024*1024)
        if 'ui_steering_sha256' in cfg:
            _check(hashlib.sha256(data).hexdigest() == cfg['ui_steering_sha256'])
        _vector(data, width, last, start, end, scale)
    except (OSError, RuntimeError) as exc:
        raise ValueError('cannot validate dense steering GGUF') from exc


def arguments(cfg: dict) -> list[str]:
    """Validate argv and reconcile effective scalar reports after user-owned options.

    Without args_written, raw args are explicit. With it, unchanged generated
    options use scalar settings; hand edits and user_args keep their authority.
    Mutate the effective fields only after all validation, for normal writers.
    """
    from strata_control import user_args
    unsupported = ("cache_type_k", "cache_type_v", "q36_memory", "q36_run", "spin8_mode", "spin8_native_config",
                   "spin8_native_sha256", "layer_split", "replicas", "split_fallback", "slot_save_path", "gpu_layers",
                   "refusal_direction_removal", "ds_experts")
    for key in unsupported:
        if cfg.get(key) not in (None, "", False):
            raise ValueError(f"dense native does not support {key}")
    for key in ('args', 'args_written', 'user_args'):
        tokens = cfg.get(key, [])
        _check(isinstance(tokens, list) and all(isinstance(t, str) and t and not any(ord(c) < 32 or ord(c) == 127 for c in t) for t in tokens))
    # Host appends a generated bundle. Never capture it as a persistent user override.
    raw = cfg.get('args', [])
    from strata_control import control_vector as cv
    generated = 'ui_steering_sha256' in cfg or 'activation_steering' in cfg
    tail = raw[raw.index(cv.SCALED):] if generated and cv.SCALED in raw else []
    if not generated:
        cv.split(raw, dense=True)
        cv.split(cfg.get('user_args', []), dense=True)
    base = dict(cfg)
    if tail:
        base['args'] = raw[:-len(tail)]
        if 'args_written' in cfg:
            _check(cfg['args_written'] == raw)
            base['args_written'] = base['args']
    elif cfg.get('ui_steering_sha256'):
        raise ValueError('missing dense steering arguments')
    owned = (user_args.capture(base) if isinstance(base.get("args_written"), list)
             else user_args.merge(base.get("args", []), base.get("user_args", [])))
    args = user_args.merge(base.get("args", []), owned)
    args, manual = cv.split(args, dense=True)
    _check(not manual or not generated)
    explicit = {user_args.flag_of(group) for group in user_args.groups(owned)}
    accepted = {"--model", "--ctx-size", "--kv", "--spin8-view", "--spin8-profile", "--output-language"}
    values = {}
    if len(args) % 2:
        raise ValueError("dense native options require flag/value pairs")
    for flag, value in zip(args[::2], args[1::2]):
        if flag not in accepted or flag in values or not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
            raise ValueError("invalid, repeated or unsupported dense native option")
        values[flag] = value
    if not Path(values.get("--model", "")).is_absolute():
        raise ValueError("dense native requires an absolute --model GGUF path")
    context = values["--ctx-size"] if "--ctx-size" in explicit else cfg.get("max_context", values.get("--ctx-size", 4096))
    if isinstance(context, bool) or not str(context).isascii() or not str(context).isdecimal() or not 1 <= int(context) <= 262144:
        raise ValueError("dense native context must be 1..262144")
    values["--ctx-size"] = str(context)
    if "--kv" not in explicit:
        values["--kv"] = cfg.get("dense_kv", values.get("--kv", "auto"))
    if "--output-language" not in explicit:
        values["--output-language"] = cfg.get("output_language", values.get("--output-language", "ja"))
    if values["--kv"] not in KV or values["--output-language"] not in LANGUAGES:
        raise ValueError("invalid dense native KV or output language")
    if values.get("--spin8-view", "vector") not in ("vector", "plus", "minus"):
        raise ValueError("invalid dense native Spin8 view")
    if cfg.get("parallel", 1) != 1 or cfg.get("vision") or cfg.get("drafting", "off") != "off" or cfg.get("mtp", False):
        raise ValueError("dense native supports one text session with drafting off")
    if tail:
        _steering(cfg, values['--model'], tail)
    elif manual:
        # Keep explicit CLI ownership, but validate with the same GGUF and model checks as Host.
        _check(cv.RANGE in manual)
        path, _, scale = manual[manual.index(cv.SCALED)+1].rpartition(':')
        i = manual.index(cv.RANGE)
        mode = manual[manual.index(cv.MODE)+1] if cv.MODE in manual else 'add'
        v = dict(enabled=True, path=path, mode=mode, scale=float(scale),
                 start=int(manual[i+1]), end=int(manual[i+2]))
        canonical = [cv.SCALED, manual[manual.index(cv.SCALED)+1], *manual[i:i+3], cv.MODE, mode, cv.DIR, 'per-layer']
        _steering(dict(cfg, activation_steering=v), values['--model'], canonical)
        tail = manual
    cfg.update(max_context=int(context), dense_kv=values["--kv"], output_language=values["--output-language"])
    if owned:
        cfg["user_args"] = owned
    return [part for pair in values.items() for part in pair] + tail

def register(path: str, *, directory: Path | None = None, context: int | None = None, kv: str | None = None, language: str | None = None) -> dict:
    from strata_control import models
    from strata_cli.launch.runner import write_private
    plan = models.plan_import(path)
    if plan.get("issues") or (plan.get("candidate_selection") or {}).get("family") != ARCH:
        raise ValueError("not a plausible dense native model: " + "; ".join(plan.get("issues") or ["unsupported family"]))
    model = str(Path(plan["files"][0]["path"]).resolve())
    ident = "q38-dense-" + hashlib.sha256(model.encode("utf-8")).hexdigest()[:16]
    directory = directory or models.resolve_install()[0]
    target = directory / ("strata-" + ident + ".json")
    cfg = models._read(target)[1] if target.exists() or target.is_symlink() else {
        "arch": ARCH, "exe": "component:strata-engine", "native_runner": ARCH, "backend": "cuda",
        "model_name": Path(model).stem, "args": ["--model", model], "tokenizer": model,
        "output_language": "ja", "dense_kv": "auto", "max_context": 4096, "parallel": 1,
        "drafting": "off", "mtp": False, "split_engine": "off"}
    if cfg.get("arch") != ARCH:
        raise ValueError("registered dense model identity conflicts")
    for key, value in (("max_context", context), ("dense_kv", kv), ("output_language", language)):
        if value is not None:
            cfg[key] = value
    arguments(cfg)
    write_private(target, cfg)
    return {"model": ident, "config": str(target), "execution_compatibility": "unverified", "acquires": False}
