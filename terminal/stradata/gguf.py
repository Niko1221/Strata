"""A complete GGUF header reader: every metadata key, every tensor's name, shape and type.  The weights are never read.

The readers elsewhere in Strata read only the keys they need.  Stradata shows a model's own settings and uses them in the
endpoint, so this one keeps every key:

  * scalars and strings as they are;
  * arrays up to KEEP_ARRAY elements in full (the n-gram table's hash parameters, the EOS ids, tags, languages), longer
    ones (the 248,320 tokens and the merges of a tokenizer) as ArrayInfo(type, count) with no values;
  * every tensor info (name, shape, type, offset).

The helpers below turn the keys into what the endpoint needs: the chat template(s), the sampling defaults
(`general.sampling.*`, written by llama.cpp's converter since 2025), the context length, the file type, and whether the
file is a picture reader (mmproj), an n-gram (PLE) table, a draft layer or one shard of a split model.

Limits keep a damaged or hostile file from using all the memory: MAX_KEYS metadata keys, MAX_TENSORS tensors,
MAX_STRING bytes per string.
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAGIC = b"GGUF"
MAX_KEYS = 1 << 16
MAX_TENSORS = 1 << 20
MAX_STRING = 64 << 20              # a chat template or a long license text fits; a corrupt length does not
KEEP_ARRAY = 4096                  # arrays up to this many elements are kept in full
KEEP_STRING_ARRAY = 512

VALUE_TYPES = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool", 8: "string", 9: "array",
               10: "u64", 11: "i64", 12: "f64"}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_SCALAR_SIZE = {k: struct.calcsize(v) for k, v in _SCALAR.items()}

#: ggml tensor types (the ones llama.cpp and the forks Strata reads use)
TENSOR_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
                13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
                22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
                35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 42: "Q2_0", 43: "F8_E4M3"}

#: general.file_type (llama.cpp's LLAMA_FTYPE)
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
              13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS",
              21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
              30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE"}

#: llama.cpp's sampling keys -> the endpoint's request names
SAMPLING_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.temperature": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repetition_penalty",
    "general.sampling.repeat_penalty": "repetition_penalty",
    "general.sampling.penalty_last_n": "penalty_last_n",
    "general.sampling.penalty_present": "presence_penalty",
    "general.sampling.presence_penalty": "presence_penalty",
    "general.sampling.penalty_freq": "frequency_penalty",
    "general.sampling.frequency_penalty": "frequency_penalty",
    "general.sampling.seed": "seed",
}
#: sampling keys llama.cpp writes that the endpoint has no field for (shown, not used)
SAMPLING_INFO_ONLY = ("general.sampling.sequence", "general.sampling.xtc_probability", "general.sampling.xtc_threshold",
                      "general.sampling.mirostat", "general.sampling.mirostat_tau", "general.sampling.mirostat_eta")

PLE_TENSOR = re.compile(r"per_layer_token_embd|(^|\.)ple[._]|ngram|engram", re.I)
MTP_TENSOR = re.compile(r"(^|\.)mtp\.|nextn|eh_proj", re.I)


class GgufError(ValueError):
    pass


@dataclass(frozen=True)
class ArrayInfo:
    """An array too long to keep: its element type and length."""
    type: str
    count: int

    def __str__(self) -> str:
        return f"[{self.count:,} x {self.type}]"


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple
    type: str
    offset: int

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n


@dataclass
class GgufInfo:
    path: Path
    size: int
    version: int
    tensor_count: int
    kv: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)
    alignment: int = 32
    data_offset: int = 0

    # ---- plain facts
    def get(self, key: str, default=None):
        return self.kv.get(key, default)

    @property
    def arch(self) -> str:
        return str(self.kv.get("general.architecture") or "")

    @property
    def name(self) -> str:
        for key in ("general.name", "general.basename"):
            value = self.kv.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return self.path.stem

    @property
    def file_type(self) -> str | None:
        ft = self.kv.get("general.file_type")
        return FILE_TYPES.get(ft, f"type {ft}") if isinstance(ft, int) else None

    @property
    def split(self) -> tuple[int, int] | None:
        """(index from 0, count) of a split model's shard, None for a file that is not split."""
        count = self.kv.get("split.count")
        if isinstance(count, int) and count > 1:
            return int(self.kv.get("split.no") or 0), int(count)
        return None

    def arch_key(self, suffix: str, default=None):
        """`<architecture>.<suffix>` (context_length, block_count, ...)."""
        return self.kv.get(f"{self.arch}.{suffix}", default) if self.arch else default

    @property
    def context_length(self) -> int | None:
        value = self.arch_key("context_length")
        return int(value) if isinstance(value, int) and value > 0 else None

    @property
    def block_count(self) -> int | None:
        value = self.arch_key("block_count")
        return int(value) if isinstance(value, int) else None

    @property
    def expert_count(self) -> int | None:
        value = self.arch_key("expert_count")
        return int(value) if isinstance(value, int) else None

    # ---- what the endpoint uses
    @property
    def chat_template(self) -> str | None:
        value = self.kv.get("tokenizer.chat_template")
        return value if isinstance(value, str) and value.strip() else None

    @property
    def chat_templates(self) -> dict[str, str]:
        """Every template the file carries: "default" and the named ones (tokenizer.chat_template.<name>: tool_use, rag, ...)."""
        out = {}
        if self.chat_template:
            out["default"] = self.chat_template
        for key, value in self.kv.items():
            if key.startswith("tokenizer.chat_template.") and isinstance(value, str) and value.strip():
                out[key[len("tokenizer.chat_template."):]] = value
        return out

    def sampling(self) -> dict:
        """The sampling defaults the file carries, as the endpoint's request names ({} when it has none)."""
        out = {}
        for key, name in SAMPLING_KEYS.items():
            value = self.kv.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if name in ("top_k", "penalty_last_n", "seed"):
                out.setdefault(name, int(value))
            else:
                out.setdefault(name, round(float(value), 6))
        return out

    def sampling_info(self) -> dict:
        return {k[len("general.sampling."):]: self.kv[k] for k in SAMPLING_INFO_ONLY if k in self.kv}

    def special_tokens(self) -> dict:
        out = {}
        for key in ("bos_token_id", "eos_token_id", "eot_token_id", "eom_token_id", "padding_token_id", "unknown_token_id"):
            value = self.kv.get(f"tokenizer.ggml.{key}")
            if isinstance(value, int):
                out[key] = value
        for key in ("add_bos_token", "add_eos_token"):
            value = self.kv.get(f"tokenizer.ggml.{key}")
            if isinstance(value, bool):
                out[key] = value
        return out

    @property
    def vocab_size(self) -> int | None:
        tokens = self.kv.get("tokenizer.ggml.tokens")
        if isinstance(tokens, ArrayInfo):
            return tokens.count
        if isinstance(tokens, list):
            return len(tokens)
        return None

    # ---- what kind of file it is
    @property
    def is_mmproj(self) -> bool:
        return self.arch == "clip" or any(k.startswith("clip.") for k in self.kv) or self.path.name.lower().startswith("mmproj")

    @property
    def projector_type(self) -> str | None:
        for key in ("clip.projector_type", "clip.vision.projector_type"):
            value = self.kv.get(key)
            if isinstance(value, str):
                return value
        return None

    @property
    def has_vision_encoder(self) -> bool:
        value = self.kv.get("clip.has_vision_encoder")
        return bool(value) if isinstance(value, bool) else self.is_mmproj

    @property
    def is_ple_table(self) -> bool:
        """An n-gram / per-layer-embedding table: a file of one to four tensors, all of them PLE tensors."""
        names = [t.name for t in self.tensors]
        return 0 < len(names) <= 4 and all(PLE_TENSOR.search(n) for n in names)

    @property
    def is_mtp(self) -> bool:
        names = [t.name for t in self.tensors]
        return (0 < len(names) <= 96 and any(MTP_TENSOR.search(n) for n in names)) or self.arch.endswith("mtp")

    def role(self) -> str:
        """model | mmproj | ple | mtp: what the file is by its content."""
        if self.is_mmproj:
            return "mmproj"
        if self.is_ple_table:
            return "ple"
        if self.is_mtp:
            return "mtp"
        return "model"

    def tensor_bytes(self) -> int:
        return max(0, self.size - self.data_offset)

    def summary(self) -> dict:
        """The facts a person reads about the file (no large arrays)."""
        out = {"architecture": self.arch or None, "name": self.name, "file_type": self.file_type, "context_length": self.context_length,
               "blocks": self.block_count, "experts": self.expert_count, "tensors": self.tensor_count, "vocab": self.vocab_size,
               "chat_templates": sorted(self.chat_templates), "sampling": self.sampling()}
        for key in ("general.size_label", "general.quantized_by", "general.license", "general.finetune", "general.organization"):
            if isinstance(self.kv.get(key), str):
                out[key.split(".", 1)[1]] = self.kv[key]
        if self.is_mmproj:
            out["projector"] = self.projector_type
        return out


class _Reader:
    """A forward reader over a file with a 1 MiB buffer (the token list of a tokenizer is half a million small reads)."""

    CHUNK = 1 << 20

    def __init__(self, stream, size: int):
        self.f = stream
        self.size = size
        self.buf = b""
        self.pos = 0                       # position of buf[0] in the file
        self.i = 0                         # read position inside buf

    @property
    def tell(self) -> int:
        return self.pos + self.i

    def take(self, n: int) -> bytes:
        if n < 0 or self.tell + n > self.size:
            raise GgufError("the header runs past the end of the file")
        if self.i + n > len(self.buf):
            rest = self.buf[self.i:]
            self.pos += self.i
            self.buf = rest + self.f.read(max(self.CHUNK, n - len(rest)))
            self.i = 0
            if len(self.buf) < n:
                raise GgufError("the file ended inside the header")
        out = self.buf[self.i:self.i + n]
        self.i += n
        return out

    def skip(self, n: int) -> None:
        if n < 0 or self.tell + n > self.size:
            raise GgufError("the header runs past the end of the file")
        if self.i + n <= len(self.buf):
            self.i += n
            return
        target = self.tell + n
        self.f.seek(target)
        self.pos, self.buf, self.i = target, b"", 0

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self, keep: bool = True) -> str | None:
        n = self.u64()
        if n > MAX_STRING:
            raise GgufError(f"a string of {n:,} bytes in the header")
        if not keep:
            self.skip(n)
            return None
        return self.take(n).decode("utf-8", errors="replace")

    def scalar(self, kind: int):
        return struct.unpack(_SCALAR[kind], self.take(_SCALAR_SIZE[kind]))[0]

    def value(self, kind: int, key: str = ""):
        if kind in _SCALAR:
            return self.scalar(kind)
        if kind == 8:
            return self.string()
        if kind == 9:
            sub = self.u32()
            count = self.u64()
            if sub not in VALUE_TYPES:
                raise GgufError(f"{key}: an array of unknown type {sub}")
            if count > MAX_TENSORS * 4:
                raise GgufError(f"{key}: an array of {count:,} elements")
            if sub == 9:                                        # an array of arrays: each one keeps or summarises itself
                items = [self.value(9, key) for _ in range(count)]
                return items if count <= KEEP_ARRAY else ArrayInfo("array", count)
            if sub == 8:
                if count <= KEEP_STRING_ARRAY:
                    return [self.string() for _ in range(count)]
                for _ in range(count):
                    self.string(keep=False)
                return ArrayInfo("string", count)
            width = _SCALAR_SIZE[sub]
            if count <= KEEP_ARRAY:
                raw = self.take(width * count)
                return list(struct.unpack("<" + _SCALAR[sub][1] * count, raw)) if count else []
            self.skip(width * count)
            return ArrayInfo(VALUE_TYPES[sub], count)
        raise GgufError(f"{key}: a value of unknown type {kind}")


def read(path, *, tensors: bool = True) -> GgufInfo:
    """Read the header of one GGUF file.  GgufError (a ValueError) when it is not one or the header is damaged."""
    p = Path(path)
    with open(p, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        r = _Reader(stream, size)
        if r.take(4) != MAGIC:
            raise GgufError("not a GGUF file")
        version = r.u32()
        if version == 1:
            tensor_count, key_count = r.u32(), r.u32()
        elif version in (2, 3):
            tensor_count, key_count = r.u64(), r.u64()
        else:
            raise GgufError(f"GGUF version {version} is not known")
        if key_count > MAX_KEYS or tensor_count > MAX_TENSORS:
            raise GgufError("a header that is too large to read")
        kv: dict[str, Any] = {}
        for _ in range(key_count):
            key = r.string() or ""
            kind = r.u32()
            kv[key] = r.value(kind, key)
        info = GgufInfo(path=p, size=size, version=version, tensor_count=int(tensor_count), kv=kv)
        align = kv.get("general.alignment")
        info.alignment = int(align) if isinstance(align, int) and align > 0 else 32
        if tensors:
            for _ in range(tensor_count):
                name = r.string() or ""
                dims = r.u32()
                if dims > 8:
                    raise GgufError(f"tensor {name}: {dims} dimensions")
                shape = tuple(r.u64() for _ in range(dims))
                ttype = r.u32()
                offset = r.u64()
                info.tensors.append(TensorInfo(name, shape, TENSOR_TYPES.get(ttype, f"type{ttype}"), offset))
            end = r.tell
            info.data_offset = (end + info.alignment - 1) // info.alignment * info.alignment
    return info


def safe_read(path, *, tensors: bool = True) -> tuple[GgufInfo | None, str | None]:
    """(info, None) or (None, the reason in words)."""
    try:
        return read(path, tensors=tensors), None
    except (OSError, GgufError, struct.error, UnicodeError, MemoryError) as exc:
        return None, str(exc) or exc.__class__.__name__


def shard_name_parts(name: str) -> tuple[str, int, int] | None:
    """("base", number, count) of a split file's name (Model-00001-of-00002.gguf), None otherwise."""
    m = re.match(r"^(?P<base>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", name, re.I)
    if not m:
        return None
    return m.group("base"), int(m.group("no")), int(m.group("count"))
