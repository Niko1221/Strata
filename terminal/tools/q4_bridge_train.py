"""q4_bridge_train.py - offline calibration of a Strata Cache Bridge and the `.strata-bridge` exporter.

The C++ side (engine/include/strata/bridge/q4_cache_bridge.hpp) translates the live cache of one hybrid Gated DeltaNet +
QSA model into another's; this module fits the translator weights it loads (clean-room, after arXiv:2611.12062v1):

  Stage 1   closed-form ridge for the token-wise K/V maps W^K, W^V (inputs: the nu depth-matched source layers,
            un-rotated on their RoPE dims, joined with the target token embedding e_T(id)); a 2-pass alternating
            bilinear ridge for the GDN state maps (A, B) per (target layer, key head, target sub-head); a forward-KL fit of
            the indexer predictor P_l, c_l against the target's native block-score softmax (numpy gradient descent through
            mean4 -> weighted RMSNorm -> RoPE64, the engine's pooling).
  Stage 2   continuation forward-KL self-distillation: a generic Adam loop around a caller-supplied loss/gradient callback
            (the model forward passes live outside this file).
  Export    the `.strata-bridge` container, byte-compatible with the C++ loader (golden_bridge() reproduces the C++ test's
            golden file byte for byte).

numpy only; torch is not needed.  Usage:
  python q4_bridge_train.py golden OUT.strata-bridge     write the golden container
  python q4_bridge_train.py inspect FILE                 validate a container and list its tensors
  python q4_bridge_train.py demo OUT.strata-bridge       fit a small synthetic bridge end to end and export it
"""
from __future__ import annotations

import argparse
import dataclasses
import struct
import sys
import zlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ---- container constants (strata_bridge_file.hpp) ---------------------------------------------------------------------
MAGIC = b"STRATABR"
VERSION = 1
HEADER_BYTES = 512
ENTRY_BYTES = 160
ALIGN = 64
MAX_DIMS = 6
NAME_BYTES = 64
MODEL_ID_BYTES = 64
FLAG_L0_CODEBOOK = 1
DTYPE_F32, DTYPE_BF16 = 0, 1

H = dict(magic=0, version=8, header_bytes=12, entry_bytes=16, n_tensors=20, index_offset=24, data_offset=32,
         file_bytes=40, header_crc=48, flags=52, nu=56, replay_tail=60, src_model=64, dst_model=128, src_geometry=192,
         dst_geometry=320, alignment=448, token_dim=452, l0_dim=456)
H_RESERVED = 460
E = dict(name=0, dtype=64, ndim=68, shape=72, offset=120, nbytes=128, crc=136)
E_RESERVED = 140
GEOM_U32 = ("n_layers", "n_gdn", "n_qsa", "gdn_hk", "gdn_hv", "gdn_dk", "gdn_dv", "conv_channels", "conv_hist",
            "qsa_kv_heads", "qsa_head_dim", "rope_dims", "idx_dim", "idx_block", "d_embed", "vocab", "ple_hist",
            "qsa_interval")   # u32 at 4 * i, then rope_theta f64 at 72, norm_eps f64 at 80, zero to 128
GEOM_BYTES = 128


class BridgeFormatError(ValueError):
    """A container the loader refuses."""


@dataclass
class Geometry:
    n_layers: int = 0
    n_gdn: int = 0
    n_qsa: int = 0
    gdn_hk: int = 16
    gdn_hv: int = 0
    gdn_dk: int = 128
    gdn_dv: int = 128
    conv_channels: int = 0
    conv_hist: int = 3
    qsa_kv_heads: int = 2
    qsa_head_dim: int = 256
    rope_dims: int = 64
    idx_dim: int = 128
    idx_block: int = 4
    d_embed: int = 0
    vocab: int = 248320
    ple_hist: int = 9
    qsa_interval: int = 4
    rope_theta: float = 1e7
    norm_eps: float = 1e-6

    @property
    def vpk(self) -> int:
        return self.gdn_hv // self.gdn_hk if self.gdn_hk else 0

    @property
    def kv_width(self) -> int:
        return self.qsa_kv_heads * self.qsa_head_dim


def qwen4_35b_a3b() -> Geometry:
    return Geometry(n_layers=40, n_gdn=30, n_qsa=10, gdn_hv=32, conv_channels=2 * 16 * 128 + 32 * 128, d_embed=2048)


def qwen38_flash_next() -> Geometry:
    return Geometry(n_layers=48, n_gdn=36, n_qsa=12, gdn_hv=48, conv_channels=2 * 16 * 128 + 48 * 128, d_embed=2560)


def qwen36_35b_a3b() -> Geometry:
    return dataclasses.replace(qwen4_35b_a3b(), idx_dim=0, ple_hist=0)


@dataclass
class Tensor:
    name: str
    data: np.ndarray            # float32, any shape (1..6 dims)
    dtype: int = DTYPE_F32      # on-disk encoding


@dataclass
class BridgeFile:
    src: Geometry
    dst: Geometry
    src_model: str = ""
    dst_model: str = ""
    nu: int = 2
    replay_tail: int = 12
    token_dim: int = 0
    l0_dim: int = 0
    flags: int = 0
    version: int = VERSION
    tensors: list[Tensor] = field(default_factory=list)

    def find(self, name: str) -> Tensor | None:
        for t in self.tensors:
            if t.name == name:
                return t
        return None


# ---- BF16 -------------------------------------------------------------------------------------------------------------
def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)


def bf16_to_f32(h: np.ndarray) -> np.ndarray:
    return (h.astype(np.uint32) << 16).view(np.float32)


# ---- geometry record --------------------------------------------------------------------------------------------------
def _put_geometry(buf: bytearray, off: int, g: Geometry) -> None:
    for i, name in enumerate(GEOM_U32):
        struct.pack_into("<I", buf, off + 4 * i, int(getattr(g, name)))
    struct.pack_into("<d", buf, off + 72, float(g.rope_theta))
    struct.pack_into("<d", buf, off + 80, float(g.norm_eps))


def _get_geometry(b: bytes, off: int) -> Geometry:
    vals = {name: struct.unpack_from("<I", b, off + 4 * i)[0] for i, name in enumerate(GEOM_U32)}
    return Geometry(**vals, rope_theta=struct.unpack_from("<d", b, off + 72)[0],
                    norm_eps=struct.unpack_from("<d", b, off + 80)[0])


def _align(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


# ---- serialize / parse ------------------------------------------------------------------------------------------------
def serialize(bf: BridgeFile) -> bytes:
    src_id, dst_id = bf.src_model.encode(), bf.dst_model.encode()
    if len(src_id) >= MODEL_ID_BYTES or len(dst_id) >= MODEL_ID_BYTES:
        raise BridgeFormatError("model id longer than 63 bytes")
    n = len(bf.tensors)
    data_offset = _align(HEADER_BYTES + ENTRY_BYTES * n)
    offs, payloads, seen, cursor = [], [], set(), 0
    for t in bf.tensors:
        nm = t.name.encode()
        if not nm or len(nm) >= NAME_BYTES:
            raise BridgeFormatError(f"tensor name empty or >= 64 bytes: {t.name}")
        if t.name in seen:
            raise BridgeFormatError(f"duplicate tensor {t.name}")
        seen.add(t.name)
        a = np.asarray(t.data, dtype=np.float32)
        if a.ndim < 1 or a.ndim > MAX_DIMS or 0 in a.shape:
            raise BridgeFormatError(f"tensor {t.name}: ndim must be 1..6 with nonzero dims")
        if t.dtype == DTYPE_F32:
            p = np.ascontiguousarray(a).astype("<f4").tobytes()
        elif t.dtype == DTYPE_BF16:
            p = f32_to_bf16(a).astype("<u2").tobytes()
        else:
            raise BridgeFormatError(f"tensor {t.name}: bad dtype")
        cursor = _align(cursor)
        offs.append(cursor)
        payloads.append(p)
        cursor += len(p)
    file_bytes = data_offset + cursor
    buf = bytearray(file_bytes)
    buf[0:8] = MAGIC
    struct.pack_into("<IIII", buf, H["version"], bf.version, HEADER_BYTES, ENTRY_BYTES, n)
    struct.pack_into("<QQQ", buf, H["index_offset"], HEADER_BYTES, data_offset, file_bytes)
    struct.pack_into("<III", buf, H["flags"], bf.flags, bf.nu, bf.replay_tail)
    buf[H["src_model"]:H["src_model"] + len(src_id)] = src_id
    buf[H["dst_model"]:H["dst_model"] + len(dst_id)] = dst_id
    _put_geometry(buf, H["src_geometry"], bf.src)
    _put_geometry(buf, H["dst_geometry"], bf.dst)
    struct.pack_into("<III", buf, H["alignment"], ALIGN, bf.token_dim, bf.l0_dim)
    for i, (t, off, p) in enumerate(zip(bf.tensors, offs, payloads)):
        e = HEADER_BYTES + ENTRY_BYTES * i
        nm = t.name.encode()
        buf[e:e + len(nm)] = nm
        shape = np.asarray(t.data).shape
        struct.pack_into("<II", buf, e + E["dtype"], t.dtype, len(shape))
        for d, v in enumerate(shape):
            struct.pack_into("<Q", buf, e + E["shape"] + 8 * d, v)
        struct.pack_into("<QQI", buf, e + E["offset"], off, len(p), zlib.crc32(p))
        buf[data_offset + off:data_offset + off + len(p)] = p
    crc = zlib.crc32(bytes(buf[:HEADER_BYTES]))
    crc = zlib.crc32(bytes(buf[HEADER_BYTES:HEADER_BYTES + ENTRY_BYTES * n]), crc)
    struct.pack_into("<I", buf, H["header_crc"], crc)
    return bytes(buf)


def parse(b: bytes) -> BridgeFile:
    """Strict, as the C++ loader: refuses truncated, oversized, misaligned, mis-sized or corrupt files."""
    n = len(b)
    if n < HEADER_BYTES:
        raise BridgeFormatError("truncated: shorter than the 512-byte header")
    if b[0:8] != MAGIC:
        raise BridgeFormatError("not a .strata-bridge file (bad magic)")
    version, header_bytes, entry_bytes, nt = struct.unpack_from("<IIII", b, H["version"])
    if version == 0 or version > VERSION:
        raise BridgeFormatError(f"unsupported version {version}")
    if header_bytes != HEADER_BYTES or entry_bytes != ENTRY_BYTES:
        raise BridgeFormatError("header_bytes / entry_bytes mismatch")
    if struct.unpack_from("<I", b, H["alignment"])[0] != ALIGN:
        raise BridgeFormatError("alignment != 64")
    index_offset, data_offset, file_bytes = struct.unpack_from("<QQQ", b, H["index_offset"])
    if file_bytes != n:
        raise BridgeFormatError(f"{'truncated' if n < file_bytes else 'size mismatch'}: file has {n} bytes, header says {file_bytes}")
    if index_offset != HEADER_BYTES:
        raise BridgeFormatError("index_offset != 512")
    if data_offset < index_offset + ENTRY_BYTES * nt or data_offset % ALIGN or data_offset > file_bytes:
        raise BridgeFormatError("data_offset out of range or not 64-aligned")
    if any(b[H_RESERVED:HEADER_BYTES]):
        raise BridgeFormatError("reserved header bytes are not zero")
    for g in (H["src_geometry"], H["dst_geometry"]):
        if any(b[g + 88:g + GEOM_BYTES]):
            raise BridgeFormatError("reserved geometry bytes are not zero")
    head = bytearray(b[:HEADER_BYTES])
    struct.pack_into("<I", head, H["header_crc"], 0)
    crc = zlib.crc32(b[index_offset:index_offset + ENTRY_BYTES * nt], zlib.crc32(bytes(head)))
    if crc != struct.unpack_from("<I", b, H["header_crc"])[0]:
        raise BridgeFormatError("header checksum mismatch (corrupt header or index)")

    def read_id(off: int) -> str:
        raw = b[off:off + MODEL_ID_BYTES]
        if 0 not in raw:
            raise BridgeFormatError("model id not NUL-terminated")
        k = raw.index(0)
        if any(raw[k:]):
            raise BridgeFormatError("model id not NUL-padded")
        return raw[:k].decode()

    flags, nu, replay_tail = struct.unpack_from("<III", b, H["flags"])
    token_dim, l0_dim = struct.unpack_from("<II", b, H["token_dim"])
    bf = BridgeFile(src=_get_geometry(b, H["src_geometry"]), dst=_get_geometry(b, H["dst_geometry"]),
                    src_model=read_id(H["src_model"]), dst_model=read_id(H["dst_model"]), nu=nu, replay_tail=replay_tail,
                    token_dim=token_dim, l0_dim=l0_dim, flags=flags, version=version)
    data_bytes = file_bytes - data_offset
    seen, spans = set(), []
    for i in range(nt):
        e = index_offset + ENTRY_BYTES * i
        raw = b[e:e + NAME_BYTES]
        k = raw.index(0) if 0 in raw else NAME_BYTES
        if k == 0 or k == NAME_BYTES or any(raw[k:]):
            raise BridgeFormatError(f"entry {i}: bad name")
        name = raw[:k].decode()
        if name in seen:
            raise BridgeFormatError(f"duplicate tensor {name}")
        seen.add(name)
        dtype, ndim = struct.unpack_from("<II", b, e + E["dtype"])
        if dtype not in (DTYPE_F32, DTYPE_BF16):
            raise BridgeFormatError(f"{name}: unknown dtype {dtype}")
        if not 1 <= ndim <= MAX_DIMS:
            raise BridgeFormatError(f"{name}: ndim must be 1..6")
        dims = struct.unpack_from("<6Q", b, e + E["shape"])
        if any(d == 0 for d in dims[:ndim]) or any(dims[ndim:]):
            raise BridgeFormatError(f"{name}: bad dimension")
        shape = tuple(dims[:ndim])
        numel = int(np.prod(shape, dtype=np.uint64))
        off, nb, pcrc = struct.unpack_from("<QQI", b, e + E["offset"])
        if nb != numel * (2 if dtype == DTYPE_BF16 else 4):
            raise BridgeFormatError(f"{name}: nbytes disagrees with dtype and shape")
        if off % ALIGN:
            raise BridgeFormatError(f"{name}: payload not 64-aligned")
        if off > data_bytes or nb > data_bytes - off:
            raise BridgeFormatError(f"{name}: payload outside the file (truncated?)")
        if any(b[e + E_RESERVED:e + ENTRY_BYTES]):
            raise BridgeFormatError(f"{name}: reserved entry bytes are not zero")
        p = b[data_offset + off:data_offset + off + nb]
        if zlib.crc32(p) != pcrc:
            raise BridgeFormatError(f"{name}: payload checksum mismatch")
        spans.append((off, off + nb))
        if dtype == DTYPE_F32:
            a = np.frombuffer(p, dtype="<f4").astype(np.float32).reshape(shape)
        else:
            a = bf16_to_f32(np.frombuffer(p, dtype="<u2")).reshape(shape)
        bf.tensors.append(Tensor(name, a, dtype))
    spans.sort()
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        if b0 < a1:
            raise BridgeFormatError("tensor payloads overlap")
    return bf


def write_bridge(path: str, bf: BridgeFile) -> int:
    data = serialize(bf)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def load_bridge(path: str) -> BridgeFile:
    with open(path, "rb") as f:
        return parse(f.read())


# ---- layout rules shared with C++ -------------------------------------------------------------------------------------
def depth_matched_layers(l: int, n_dst: int, n_src: int, nu: int) -> list[int]:
    """The nu source layers closest to target layer l's relative depth (CacheBridge's rule, ties to the lower index)."""
    if not n_dst or not n_src or not nu:
        return []
    nu = min(nu, n_src)
    x = float(l + 1) * float(n_src) / float(n_dst) - 1.0
    x = min(max(x, 0.0), float(n_src - 1))
    return sorted(range(n_src), key=lambda s: abs(float(s) - x))[:nu]   # sorted() is stable: ties keep index order


def expected_tensors(bf: BridgeFile) -> list[tuple[str, tuple[int, ...]]]:
    S, D, tok = bf.src, bf.dst, bf.token_dim
    out = []
    for l in range(D.n_qsa):
        inp = bf.nu * S.kv_width + tok
        out += [(f"qsa.{l}.wk", (D.kv_width, inp)), (f"qsa.{l}.bk", (D.kv_width,)),
                (f"qsa.{l}.wv", (D.kv_width, inp)), (f"qsa.{l}.bv", (D.kv_width,))]
        if D.idx_dim:
            out += [(f"qsa.{l}.ixp", (D.idx_dim, D.kv_width + tok)), (f"qsa.{l}.ixc", (D.idx_dim,))]
    for l in range(D.n_gdn):
        out += [(f"gdn.{l}.a", (D.gdn_hk, D.vpk, S.vpk, D.gdn_dk, S.gdn_dk)),
                (f"gdn.{l}.b", (D.gdn_hk, D.vpk, S.vpk, S.gdn_dv, D.gdn_dv))]
    if bf.flags & FLAG_L0_CODEBOOK:
        out += [("l0.proj", (bf.l0_dim, S.kv_width)), ("l0.codebook", (D.vocab, bf.l0_dim))]
    return out


def validate_semantics(bf: BridgeFile) -> None:
    """The tensor set CacheBridge::init requires (names, shapes, finiteness, nothing extra)."""
    want = expected_tensors(bf)
    names = {n for n, _ in want}
    for name, shape in want:
        t = bf.find(name)
        if t is None:
            raise BridgeFormatError(f"missing tensor {name}")
        if tuple(np.asarray(t.data).shape) != tuple(shape):
            raise BridgeFormatError(f"tensor {name} has shape {np.asarray(t.data).shape}, want {shape}")
        if not np.all(np.isfinite(t.data)):
            raise BridgeFormatError(f"tensor {name} holds a non-finite value")
    for t in bf.tensors:
        if t.name not in names:
            raise BridgeFormatError(f"unexpected tensor {t.name}")
    if bf.token_dim not in (0, bf.dst.d_embed):
        raise BridgeFormatError("token_dim must be 0 or the target d_embed")


def _tiny_geometry(n_gdn: int, n_qsa: int, hv: int) -> Geometry:
    return Geometry(n_layers=n_gdn + n_qsa, n_gdn=n_gdn, n_qsa=n_qsa, gdn_hk=2, gdn_hv=hv, gdn_dk=4, gdn_dv=4,
                    conv_channels=2 * 2 * 4 + hv * 4, qsa_kv_heads=1, qsa_head_dim=8, rope_dims=4, idx_dim=4, d_embed=6,
                    vocab=10, ple_hist=0, rope_theta=1e4)


def golden_bridge() -> BridgeFile:
    """The C++ test's make_golden(): both sides must serialize it to identical bytes."""
    bf = BridgeFile(src=_tiny_geometry(6, 2, 4), dst=_tiny_geometry(9, 3, 6), src_model="golden-src",
                    dst_model="golden-dst", nu=2, replay_tail=12, token_dim=6, l0_dim=3, flags=FLAG_L0_CODEBOOK)
    for ti, (name, shape) in enumerate(expected_tensors(bf)):
        i = np.arange(int(np.prod(shape)), dtype=np.int64)
        vals = (((i * 7 + ti * 13) % 61) - 30).astype(np.float32) * np.float32(0.125)
        dtype = DTYPE_BF16 if name.endswith(".wk") or name.endswith(".wv") else DTYPE_F32
        bf.tensors.append(Tensor(name, vals.reshape(shape), dtype))
    return bf


GOLDEN_BYTES = 24312
GOLDEN_CRC32 = 0x3DC0A15F   # crc32 of the whole golden file, as test_q4_cache_bridge prints it


# ---- RoPE / indexer pooling (the engine's arithmetic, in numpy) --------------------------------------------------------
def rope_cos_sin(pos: np.ndarray, rope_dims: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """[n, rope_dims/2] cos / sin of pos * theta^(-2i/rope_dims), float64."""
    i = np.arange(rope_dims // 2, dtype=np.float64)
    ang = np.asarray(pos, dtype=np.float64)[:, None] * np.power(theta, -2.0 * i / rope_dims)[None, :]
    return np.cos(ang), np.sin(ang)


def rope_apply(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, rope_dims: int, inverse: bool = False) -> np.ndarray:
    """Rotate the leading rope_dims channels of x [n, ..., width] (NeoX halves); cos/sin [n, rope_dims/2]."""
    half = rope_dims // 2
    y = np.array(x, dtype=np.float64, copy=True)
    shp = (x.shape[0],) + (1,) * (x.ndim - 2) + (half,)
    c, s = cos.reshape(shp), sin.reshape(shp) * (-1.0 if inverse else 1.0)
    a, z = y[..., :half].copy(), y[..., half:rope_dims].copy()
    y[..., :half] = a * c - z * s
    y[..., half:rope_dims] = a * s + z * c
    return y


def f16_round(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def pool_indexer(raw: np.ndarray, gamma: np.ndarray, eps: float, rope_dims: int = 64, theta: float = 1e7,
                 pos_base: int = 0, block: int = 4, f16: bool = True) -> np.ndarray:
    """Completed pooled keys [T // block, idx]: mean of the block's (F16-rounded) raw keys, weighted RMSNorm, RoPE at
    pos_base + block * b (IxPooledBuilder / native_qsa_indexer)."""
    T = (raw.shape[0] // block) * block
    r = f16_round(raw[:T]) if f16 else np.asarray(raw[:T], dtype=np.float32)
    m = r.reshape(-1, block, r.shape[1]).astype(np.float64).mean(axis=1)
    n = gamma[None, :] * m / np.sqrt((m * m).mean(axis=1, keepdims=True) + eps)
    c, s = rope_cos_sin(pos_base + block * np.arange(m.shape[0]), rope_dims, theta)
    return rope_apply(n, c, s, rope_dims)


# ---- Stage 1: ridge -------------------------------------------------------------------------------------------------
def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Y ~ X W^T + b in closed form (centred, lam * I on the normal matrix).  X [n, d], Y [n, k] -> W [k, d], b [k]."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(G, Xc.T @ Yc).T
    return W, my - W @ mx


def qsa_inputs(src_unrot: list[np.ndarray], l: int, n_dst: int, nu: int, emb: np.ndarray | None) -> np.ndarray:
    """[K_s1 || K_s2 || ... || e_T(id)] rows for target QSA layer l (src_unrot: per source layer [T, kv], un-rotated)."""
    parts = [src_unrot[s] for s in depth_matched_layers(l, n_dst, len(src_unrot), nu)]
    if emb is not None:
        parts.append(emb)
    return np.concatenate(parts, axis=1)


def bilinear_ridge(S_src: np.ndarray, S_tgt: np.ndarray, passes: int = 2, lam: float = 1e-3,
                   history: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Y_n ~ sum_v A_v X_{n,v} B_v by alternating closed-form ridge, starting from B_v = I.
    S_src [N, V, rs, cs], S_tgt [N, rt, ct] -> A [V, rt, rs], B [V, cs, ct].  Each pass solves A, then B."""
    X = np.asarray(S_src, dtype=np.float64)
    Y = np.asarray(S_tgt, dtype=np.float64)
    N, V, rs, cs = X.shape
    _, rt, ct = Y.shape
    B = np.stack([np.eye(cs, ct) for _ in range(V)])
    A = np.zeros((V, rt, rs))
    for _ in range(passes):
        # A: Y_n = A_cat Z_n, Z_n = vstack_v X_{n,v} B_v  ->  A_cat = Y Z^T (Z Z^T + lam)^-1
        Zt = (X @ B[None]).reshape(N, V * rs, ct).transpose(1, 0, 2).reshape(V * rs, N * ct)
        Yt = Y.transpose(1, 0, 2).reshape(rt, N * ct)
        A = np.linalg.solve(Zt @ Zt.T + lam * np.eye(V * rs), Zt @ Yt.T).T.reshape(rt, V, rs).transpose(1, 0, 2)
        # B: Y_n = W_n B_cat, W_n = hstack_v A_v X_{n,v}  ->  B_cat = (W^T W + lam)^-1 W^T Y
        W = (A[None] @ X).transpose(0, 2, 1, 3).reshape(N * rt, V * cs)
        B = np.linalg.solve(W.T @ W + lam * np.eye(V * cs), W.T @ Y.reshape(N * rt, ct)).reshape(V, cs, ct)
        if history is not None:
            history.append(bilinear_rel_error(X, Y, A, B))
    return A.astype(np.float32), B.astype(np.float32)


def bilinear_apply(S_src: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A[None] @ S_src @ B[None]).sum(axis=1)


def bilinear_rel_error(S_src, S_tgt, A, B) -> float:
    P = bilinear_apply(np.asarray(S_src, dtype=np.float64), np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    return float(np.linalg.norm(P - S_tgt) / np.linalg.norm(S_tgt))


def fit_gdn_layer(src_states: np.ndarray, tgt_states: np.ndarray, passes: int = 2, lam: float = 1e-3):
    """Canonical states (key head qh, sub-head v): src [N, hk, vpk_s, dk, dv], tgt [N, hk, vpk_t, dk, dv] ->
    A [hk, vpk_t, vpk_s, dk_t, dk_s], B [hk, vpk_t, vpk_s, dv_s, dv_t] (the gdn.<l>.a / .b tensors)."""
    N, hk, vs, dks, dvs = src_states.shape
    _, _, vt, dkt, dvt = tgt_states.shape
    A = np.zeros((hk, vt, vs, dkt, dks), np.float32)
    B = np.zeros((hk, vt, vs, dvs, dvt), np.float32)
    for qh in range(hk):
        for u in range(vt):
            A[qh, u], B[qh, u] = bilinear_ridge(src_states[:, qh], tgt_states[:, qh, u], passes, lam)
    return A, B


def canonical_states(states: np.ndarray, hk: int, pairing: str) -> np.ndarray:
    """Physical value-head states [N, hv, dk, dv] -> canonical [N, hk, vpk, dk, dv].  pairing 'grouped' (.strata, qh =
    vh / vpk) or 'tiled' (GGUF, qh = vh % hk)."""
    N, hv = states.shape[:2]
    vpk = hv // hk
    if pairing == "grouped":
        return states.reshape(N, hk, vpk, *states.shape[2:])
    if pairing == "tiled":
        return states.reshape(N, vpk, hk, *states.shape[2:]).transpose(0, 2, 1, 3, 4)
    raise ValueError(pairing)


# ---- Stage 1: forward-KL indexer predictor ------------------------------------------------------------------------------
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class _Adam:
    def __init__(self, params: dict, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def indexer_kl(P: np.ndarray, c: np.ndarray, Xbar: np.ndarray, Q: np.ndarray, p_target: np.ndarray, gamma: np.ndarray,
               eps: float, cos: np.ndarray, sin: np.ndarray, rope_dims: int, tau: float, grad: bool = True):
    """Forward KL(p_target || softmax(Q . pooled(P, c) / tau)) and its gradient wrt P, c.
    Xbar [nb, d_in]: per-block mean of the predictor inputs (mean4 is linear, so pooling commutes with P);
    Q [nq, idx]: rotated queries; p_target [nq, nb]: the native block-score softmax; cos/sin [nb, rope/2] at the blocks."""
    m = Xbar @ P.T + c                                              # [nb, idx] block mean of the predicted raw keys
    ms = (m * m).mean(axis=1, keepdims=True) + eps
    r = 1.0 / np.sqrt(ms)
    nrm = gamma[None, :] * m * r                                    # weighted RMSNorm
    k = rope_apply(nrm, cos, sin, rope_dims)                        # pooled keys
    s = Q @ k.T / tau
    q = _softmax(s)
    kl = float(np.sum(p_target * (np.log(np.maximum(p_target, 1e-30)) - np.log(np.maximum(q, 1e-30)))) / Q.shape[0])
    if not grad:
        return kl, None, None
    gs = (q - p_target) / (tau * Q.shape[0])                        # d KL / d s
    gk = gs.T @ Q                                                   # [nb, idx]
    gn = rope_apply(gk, cos, sin, rope_dims, inverse=True)          # back through the rotation (orthogonal)
    gg = gn * gamma[None, :]
    D = m.shape[1]
    gm = r * gg - (r ** 3) * m * (gg * m).sum(axis=1, keepdims=True) / D
    return kl, gm.T @ Xbar, gm.sum(axis=0)


def kl_fit_indexer(X: np.ndarray, Q: np.ndarray, native_pooled: np.ndarray, gamma: np.ndarray, eps: float = 1e-6,
                   rope_dims: int = 64, theta: float = 1e7, pos_base: int = 0, tau: float = 1.0, P0: np.ndarray | None = None,
                   c0: np.ndarray | None = None, steps: int = 200, lr: float = 1e-2, seed: int = 0, block: int = 4):
    """Fit P_l, c_l so the predicted pooled keys reproduce the target's block-score distribution.
    X [T, d_in]: predictor inputs [K_hat_unrot || e_T(id)]; Q [nq, idx]: rotated target indexer queries;
    native_pooled [T // block, idx]: the target's own pooled keys.  Returns P, c, KL history."""
    nb = X.shape[0] // block
    Xbar = np.asarray(X[:nb * block], dtype=np.float64).reshape(nb, block, -1).mean(axis=1)
    cos, sin = rope_cos_sin(pos_base + block * np.arange(nb), rope_dims, theta)
    p_target = _softmax(Q @ np.asarray(native_pooled[:nb], dtype=np.float64).T / tau)
    rng = np.random.default_rng(seed)
    idx = native_pooled.shape[1]
    params = {"P": (np.array(P0, dtype=np.float64) if P0 is not None else rng.normal(0, 1 / np.sqrt(X.shape[1]), (idx, X.shape[1]))),
              "c": (np.array(c0, dtype=np.float64) if c0 is not None else np.zeros(idx))}
    opt = _Adam(params, lr)
    hist = []
    for _ in range(steps):
        kl, gP, gc = indexer_kl(params["P"], params["c"], Xbar, Q, p_target, gamma, eps, cos, sin, rope_dims, tau)
        hist.append(kl)
        opt.step(params, {"P": gP, "c": gc})
    hist.append(indexer_kl(params["P"], params["c"], Xbar, Q, p_target, gamma, eps, cos, sin, rope_dims, tau, grad=False)[0])
    return params["P"].astype(np.float32), params["c"].astype(np.float32), hist


# ---- Stage 2: continuation-KL hook --------------------------------------------------------------------------------------
LossAndGrad = Callable[[dict, int], tuple[float, dict]]


def stage2_continuation_kl(params: dict, loss_and_grad: LossAndGrad, steps: int = 1200, lr: float = 1e-4,
                           clip: float | None = 1.0, on_step: Callable[[int, float], None] | None = None):
    """Continuation forward-KL self-distillation around a callback.  loss_and_grad(params, step) runs the source model
    with the translated cache vs the target model natively on a batch and returns (KL, {name: dL/dparam}); this loop
    owns only the optimizer (Adam, global-norm clipping).  params is updated in place; returns the loss history."""
    work = {k: np.array(v, dtype=np.float64) for k, v in params.items()}
    opt = _Adam(work, lr)
    hist = []
    for step in range(steps):
        loss, grads = loss_and_grad(work, step)
        if clip is not None:
            gn = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if gn > clip:
                grads = {k: g * (clip / gn) for k, g in grads.items()}
        opt.step(work, grads)
        hist.append(float(loss))
        if on_step:
            on_step(step, float(loss))
    for k in params:
        params[k][...] = work[k].astype(np.asarray(params[k]).dtype)
    return hist


# ---- export -------------------------------------------------------------------------------------------------------------
def export_bridge(path: str | None, src: Geometry, dst: Geometry, qsa: list[dict], gdn: list[tuple[np.ndarray, np.ndarray]],
                  src_model: str, dst_model: str, nu: int = 2, token_dim: int = 0, replay_tail: int = 12,
                  l0: tuple[np.ndarray, np.ndarray] | None = None, weight_dtype: int = DTYPE_BF16) -> BridgeFile:
    """Pack fitted weights.  qsa[l]: dict wk, bk, wv, bv (+ ixp, ixc when the target has an indexer); gdn[l]: (A, B).
    Matrices (wk, wv, ixp, gdn a/b, l0) are written as weight_dtype, biases as F32.  Validated before writing."""
    bf = BridgeFile(src=src, dst=dst, src_model=src_model, dst_model=dst_model, nu=nu, replay_tail=replay_tail,
                    token_dim=token_dim)
    if l0 is not None:
        bf.flags |= FLAG_L0_CODEBOOK
        bf.l0_dim = int(l0[0].shape[0])
    for name, _ in expected_tensors(bf):
        kind, l, what = (name.split(".") + [""])[:3] if not name.startswith("l0.") else ("l0", 0, name[3:])
        if kind == "qsa":
            a = qsa[int(l)][what]
        elif kind == "gdn":
            a = gdn[int(l)][0 if what == "a" else 1]
        else:
            a = l0[0] if what == "proj" else l0[1]
        is_bias = what in ("bk", "bv", "ixc")
        bf.tensors.append(Tensor(name, np.asarray(a, dtype=np.float32), DTYPE_F32 if is_bias else weight_dtype))
    validate_semantics(bf)
    if path:
        write_bridge(path, bf)
    return bf


# ---- demo -----------------------------------------------------------------------------------------------------------------
def demo(path: str, seed: int = 0) -> BridgeFile:
    """A small synthetic bridge fitted end to end (Stage 1) and exported."""
    rng = np.random.default_rng(seed)
    S = Geometry(n_layers=8, n_gdn=6, n_qsa=2, gdn_hk=2, gdn_hv=4, gdn_dk=8, gdn_dv=8, conv_channels=2 * 2 * 8 + 4 * 8,
                 qsa_kv_heads=1, qsa_head_dim=32, rope_dims=8, idx_dim=16, d_embed=8, vocab=64, ple_hist=0)
    D = dataclasses.replace(S, n_layers=12, n_gdn=9, n_qsa=3, gdn_hv=6, conv_channels=2 * 2 * 8 + 6 * 8)
    T, tok = 512, D.d_embed
    E_tab = rng.normal(size=(D.vocab, tok))
    ids = rng.integers(0, D.vocab, T)
    emb = E_tab[ids]
    src = [rng.normal(size=(T, S.kv_width)) for _ in range(S.n_qsa)]
    qsa = []
    for l in range(D.n_qsa):
        X = qsa_inputs(src, l, D.n_qsa, 2, emb)
        Wt = rng.normal(size=(D.kv_width, X.shape[1])) / np.sqrt(X.shape[1])
        Kt = X @ Wt.T + 0.01 * rng.normal(size=(T, D.kv_width))
        Vt = X @ Wt[::-1].T
        wk, bk = ridge_fit(X, Kt)
        wv, bv = ridge_fit(X, Vt)
        Xi = np.concatenate([Kt, emb], axis=1)
        ixp, ixc = ridge_fit(Xi, Xi[:, :D.idx_dim])
        qsa.append(dict(wk=wk, bk=bk, wv=wv, bv=bv, ixp=ixp, ixc=ixc))
    gdn = []
    for l in range(D.n_gdn):
        Ss = rng.normal(size=(6, S.gdn_hk, S.vpk, S.gdn_dk, S.gdn_dv))
        St = Ss.sum(axis=2)[:, :, None].repeat(D.vpk, axis=2)
        gdn.append(fit_gdn_layer(Ss, St, passes=2))
    return export_bridge(path, S, D, qsa, gdn, "demo-src", "demo-dst", nu=2, token_dim=tok)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("golden").add_argument("out")
    sub.add_parser("inspect").add_argument("file")
    sub.add_parser("demo").add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "golden":
        n = write_bridge(a.out, golden_bridge())
        print(f"wrote {a.out} ({n} bytes, crc32 {zlib.crc32(serialize(golden_bridge())):08x})")
    elif a.cmd == "inspect":
        bf = load_bridge(a.file)
        validate_semantics(bf)
        print(f"OK {bf.src_model} -> {bf.dst_model}: {len(bf.tensors)} tensors, nu={bf.nu}, token_dim={bf.token_dim}, flags={bf.flags}")
        for t in bf.tensors:
            print(f"  {t.name:24s} {'bf16' if t.dtype else 'f32 '} {tuple(t.data.shape)}")
    else:
        bf = demo(a.out)
        print(f"wrote {a.out}: {len(bf.tensors)} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
