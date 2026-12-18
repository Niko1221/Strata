"""Bounded reads of GGUF headers. The Rust program strata-gguf (terminal/crates/strata-gguf) reads them; this module asks it and checks
the shape of every answer. Tensor payloads are never read, and no provenance is established.
"""

from __future__ import annotations

import dataclasses
import json
import os
import stat
from pathlib import Path

from strata_control import native_helpers
from strata_control.profiles import ProfileError

_METADATA = {"architecture": (str, type(None)), "projector_type": (str, type(None)), "tokenizer_model": (str, type(None)),
             "tokenizer_tokens_present": bool, "tokenizer_merges_present": bool, "tensor_count_reported": int,
             "tensor_count_scanned": int, "tensor_types": dict, "expert_tensor_types": dict, "header_bytes_scanned": int,
             "payload_bytes_required": int, "payload_extent_valid": bool}
_TENSOR = {"name": str, "shape": list, "type": int, "type_name": str, "offset": int, "bytes": (int, type(None))}
_IDENTITY = {"version": int, "architecture": (str, type(None)), "name": (str, type(None)), "basename": (str, type(None)),
             "projector": (str, type(None)), "file_type": (int, type(None)), "split_no": (int, type(None)),
             "split_count": (int, type(None)), "tensor_count": int, "tensor_names": list}


_TYPES = json.loads((Path(__file__).resolve().parents[1] / "data" / "ggml_types.json").read_text(encoding="utf-8"))["types"]
#: ggml type id -> name: data/ggml_types.json, the table bin/strata-gguf has built in
GGML_TYPES: dict[int, str] = {t["id"]: t["name"] for t in _TYPES}
#: the type ids whose name has a block geometry (the types a tensor's bytes can be counted in)
BLOCK_TYPES = frozenset(i for i, name in GGML_TYPES.items() if name in {t["name"] for t in _TYPES if "block" in t})


@dataclasses.dataclass(frozen=True)
class Tensor:
    """A tensor of a GGUF directory: `shape` ne0 first, `offset` from the start of the data, `bytes` None for a type without a block."""
    name: str
    shape: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int
    bytes: int | None


@dataclasses.dataclass(frozen=True)
class Directory:
    """What one GGUF v3 file's header says: where its data starts, its metadata (arrays left out) and its tensors."""
    data_start: int
    metadata: dict
    tensors: tuple[Tensor, ...]


def _typed(value: object, schema: dict) -> bool:
    """Exactly the schema's keys and types (bool is not taken for int)."""
    if not isinstance(value, dict) or set(value) != set(schema):
        return False
    return all(isinstance(value[key], kinds) and not (type(value[key]) is bool and kinds is not bool) for key, kinds in schema.items())


def _counts(value: object) -> bool:
    return isinstance(value, dict) and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in value.items())


def _valid_metadata(value: object) -> bool:
    return (_typed(value, _METADATA) and _counts(value["tensor_types"]) and _counts(value["expert_tensor_types"])
            and min(value["tensor_count_reported"], value["header_bytes_scanned"], value["payload_bytes_required"]) >= 0
            and value["tensor_count_scanned"] == value["tensor_count_reported"] and value["payload_extent_valid"] is True)


def _valid_name(value: object) -> bool:
    return _typed(value, {"name": (str, type(None))})


def _valid_tensor_types(value: object) -> bool:
    return _typed(value, {"tensors": dict}) and _counts(value["tensors"])


def _valid_directory(value: object) -> bool:
    def tensor(t):
        return (_typed(t, _TENSOR) and all(type(d) is int and d >= 0 for d in t["shape"])
                and min(t["type"], t["offset"], t["bytes"] or 0) >= 0)
    return (_typed(value, {"data_start": int, "metadata": dict, "tensors": list}) and value["data_start"] >= 0
            and all(isinstance(k, str) and (v is None or type(v) in (str, int, float, bool)) for k, v in value["metadata"].items())
            and all(tensor(t) for t in value["tensors"]))


def _valid_identity(value: object) -> bool:
    return (_typed(value, _IDENTITY) and value["tensor_count"] == len(value["tensor_names"])
            and all(isinstance(name, str) for name in value["tensor_names"]))


def _ask(command: str, path: Path, validate) -> dict:
    try:
        return native_helpers.call("gguf", command, [str(path)], validate=validate)
    except native_helpers.HelperError as exc:
        raise ProfileError(exc.message, 5) from None


def real_model_file(path: Path) -> Path:
    """The regular file a model path stands for. A model file the person picked can be a link (a Hugging Face cache snapshot, an
    Ollama blob, a shortcut to a bigger drive): it is followed here, once, and the target is what gets opened. Strata's own state files
    (run configs, profiles, runtime records) keep the strict no-link rule in their readers."""
    try:
        target = Path(os.path.realpath(path))
        info = target.stat()
    except OSError:
        if os.path.islink(path):
            raise ProfileError(f"{Path(path).name} is a link to a file that is not there", 5) from None
        raise ProfileError(f"{Path(path).name} is missing", 5) from None
    if not stat.S_ISREG(info.st_mode):
        raise ProfileError("GGUF shard must be a regular file", 5)
    return target


def general_name(path: Path) -> str | None:
    """The maker's name for the model (`general.name`) of one GGUF file, only to suggest a name for the person's own list; None when there is
    none or the header cannot be read. Never raises."""
    try:
        return _ask("general-name", real_model_file(Path(path)), _valid_name)["name"]
    except ProfileError:
        return None


def tensor_types(path: Path) -> dict[str, int]:
    """name -> GGML type of every tensor in one GGUF v3 shard's directory (a link to one is followed); the metadata values are skipped.
    For the Qwen3.6 loader check (strata_control/q36_types.py)."""
    return _ask("tensor-types", real_model_file(Path(path)), _valid_tensor_types)["tensors"]


def header_identity(path: Path) -> dict:
    """What a GGUF v2 or v3 file says about itself: version, architecture, name and basename, projector, file type, split index and count,
    and the name of every tensor (strata_control/model_scan.py)."""
    return _ask("identity", Path(path), _valid_identity)


def directory(path: Path) -> Directory:
    """The tensor directory of one GGUF v3 file (a link is followed) and its metadata but the arrays; not checked against the file's length.
    A file that cannot be read as one is a ProfileError (a ValueError) with the reason."""
    found = _ask("directory", Path(path), _valid_directory)
    return Directory(found["data_start"], found["metadata"],
                     tuple(Tensor(t["name"], tuple(t["shape"]), t["type"], t["type_name"], t["offset"], t["bytes"]) for t in found["tensors"]))


def inspect_metadata(path: Path) -> dict:
    """Only bounded compatibility signals from one regular GGUF v3 shard (a link to one is followed)."""
    return _ask("inspect", real_model_file(Path(path)), _valid_metadata)
