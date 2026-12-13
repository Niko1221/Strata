"""Explicit binding to engine/dense/strata_dense.h, one sequence per handle."""
from __future__ import annotations

import ctypes as c
import math
import os
import re
from pathlib import Path

from .model import Model


class _Config(c.Structure):
    _fields_ = [(name, c.c_int32) for name in (
        "vocab", "dim", "layers", "ff", "heads", "kv_heads", "head_dim", "context", "device"
    )] + [("rms_eps", c.c_float), ("rope_base", c.c_float)]


def _bind(path: str | Path):
    binary = Path(path).resolve(strict=True)
    if not binary.is_file() or binary.name not in ("strata_dense.dll", "libstrata_dense.so", "libstrata_dense.dylib"):
        raise ValueError("Specify the Strata dense shared library explicitly")
    lib = c.CDLL(str(binary))
    ptr, text, i32, u32, u64 = c.c_void_p, c.c_char_p, c.c_int32, c.c_uint32, c.c_uint64
    lib.sd_abi_version.argtypes = []
    lib.sd_abi_version.restype = u32
    if lib.sd_abi_version() != 1:
        raise ValueError("Unsupported Strata dense ABI")
    signatures = {
        "sd_last_error": (text, []),
        "sd_has_cuda": (c.c_int, []),
        "sd_create": (ptr, [c.POINTER(_Config), text]),
        "sd_tensor": (c.c_int, [ptr, text, i32, i32, i32, u64, u64, u32]),
        "sd_ready": (c.c_int, [ptr]),
        "sd_step": (c.c_int, [ptr, i32, c.POINTER(c.c_float), i32]),
        "sd_reset": (c.c_int, [ptr]),
        "sd_destroy": (None, [ptr]),
    }
    for name, (result, args) in signatures.items():
        fun = getattr(lib, name)
        fun.argtypes = args
        fun.restype = result
    return lib


def _device(value: str) -> int:
    if value == "cpu":
        return -1
    if re.fullmatch(r"cuda:(0|[1-9][0-9]{0,2})", value):
        return int(value[5:])
    raise ValueError("Device must be cpu or cuda:N")


def _windows_available() -> tuple[int, int]:
    class MemoryStatus(c.Structure):
        _fields_ = [
            ("length", c.c_uint32), ("load", c.c_uint32), ("physical", c.c_uint64),
            ("available", c.c_uint64), ("commit_limit", c.c_uint64), ("commit_free", c.c_uint64),
            ("virtual", c.c_uint64), ("virtual_free", c.c_uint64), ("extended", c.c_uint64),
        ]

    status = MemoryStatus()
    status.length = c.sizeof(status)
    query = c.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [c.POINTER(MemoryStatus)]
    query.restype = c.c_int
    if not query(c.byref(status)):
        raise c.WinError(c.get_last_error())
    return status.available, status.commit_free


def _check_host(model: Model, context: int, gpu: int, available: tuple[int, int]):
    # Peak host allocations at sd_ready, including the staging buffer, Python
    # logits and allowance for native bookkeeping. Device allocations are
    # checked separately in the CUDA backend.
    need = (132 << 20) + 4 * model.vocab
    if gpu < 0:
        info = model.summary()
        work = 2 * model.dim + 2 * model.heads * model.head_dim + 2 * model.ff + model.vocab + context
        need += info["tensor_bytes"] + context * info["kv_bytes_per_token"] + 4 * work
    ram, commit = available
    if ram - need <= 3 << 30 or commit - need <= 4 << 30:
        raise MemoryError(f"Estimated host allocation of {need >> 20} MiB would breach the RAM or commit reserve")


class Engine:
    """Use a context manager. Each generate call starts with a fresh KV cache."""

    def __init__(self, model: Model, library: str | Path, *, context: int, device: str):
        if type(context) is not int or not 1 <= context <= model.max_context:
            raise ValueError(f"Context must be in 1..{model.max_context}")
        gpu = _device(device)
        model.unchanged()
        if os.name == "nt":
            _check_host(model, context, gpu, _windows_available())
        self.context = context
        self.vocab = model.vocab
        self._lib = _bind(library)
        if gpu >= 0 and self._lib.sd_has_cuda() != 1:
            raise RuntimeError("CUDA requested but unavailable in this build")
        cfg = _Config(model.vocab, model.dim, model.layers, model.ff, model.heads, model.kv_heads,
                      model.head_dim, context, gpu, model.rms_eps, model.rope_base)
        self._out = (c.c_float * model.vocab)()
        self._handle = self._lib.sd_create(c.byref(cfg), str(model.path).encode("utf-8"))
        if not self._handle:
            raise self._error()
        try:
            for t in model.tensors:
                if self._lib.sd_tensor(self._handle, t.name.encode("ascii"), t.kind, t.columns,
                                       t.rows, t.offset, t.nbytes, 0):
                    raise self._error()
            model.unchanged()
            if self._lib.sd_ready(self._handle):
                raise self._error()
            model.unchanged()
        except BaseException:
            self.close()
            raise

    def _error(self):
        message = self._lib.sd_last_error() or b"native operation failed"
        return RuntimeError(message.decode("utf-8", errors="replace"))

    def close(self):
        if self._handle:
            self._lib.sd_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _step(self, token: int):
        if self._lib.sd_step(self._handle, token, self._out, self.vocab):
            raise self._error()

    def generate(self, tokens: list[int], max_tokens: int, *, stop_ids=()) -> list[int]:
        if not self._handle:
            raise RuntimeError("Dense engine is closed")
        if not tokens or type(max_tokens) is not int or max_tokens < 1 or len(tokens) + max_tokens > self.context:
            raise ValueError("A nonempty prompt and positive output budget must fit the requested context")
        stop = set(stop_ids)
        if any(type(i) is not int or not 0 <= i < self.vocab for i in (*tokens, *stop)):
            raise ValueError("Prompt or stop token outside the model vocabulary")
        if self._lib.sd_reset(self._handle):
            raise self._error()
        for token in tokens:
            self._step(token)
        result = []
        for i in range(max_tokens):
            if not all(map(math.isfinite, self._out)):
                raise ArithmeticError("Non-finite native logits")
            token = max(range(self.vocab), key=self._out.__getitem__)
            if token in stop:
                break
            result.append(token)
            if i + 1 < max_tokens:
                self._step(token)
        return result
