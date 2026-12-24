# engine/tests/glm54/gen_fixture.py
# Generates a tiny glm-loop GGUF fixture (structurally identical to GLM-5.4: absorbed MLA,
# DSA lightning indexer, looped block region with gates, sigmoid-MoE + shared expert) and
# computes the reference greedy continuation with a NumPy implementation of the same math.
#
#   python gen_fixture.py                # writes glm54_tiny.gguf + expected.json
#
# All tensors are F32 so the test isolates the architecture math; the quantization kernels
# have their own tests. The engine must reproduce the reference tokens exactly.
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
GGUF_PATH = HERE / "glm54_tiny.gguf"
EXPECT_PATH = HERE / "expected.json"
EXPECT_PLE_PATH = HERE / "expected_ple.json"

# ----------------------------------------------------------------- dimensions
V = 64          # vocab
E = 32          # n_embd
NH = 4          # attention heads
QL = 16         # q_lora_rank
KVL = 16        # kv_lora_rank
ROPE = 8        # rope width (per MLA head)
NOPE = 8        # qk_nope head dim  (qk_head = NOPE + ROPE = 16)
VH = 16         # v head dim
IH = 2          # indexer heads
IDIM = 8        # indexer head dim
TOPK = 6
NL = 6          # physical blocks
LOOP_START, LOOP_END = 2, 4   # blocks 2..3 run twice
SWA = 4
DENSE_LEAD = 1  # block 0 dense
NE = 8          # moe expert ffn
NEXP = 4        # experts
NUSED = 2
NSHARED = 1
DFF = 24        # dense ffn
CTX = 16
EPS = 1e-5

RNG = np.random.default_rng(20261224)


def randn(*shape, scale=0.4):
    return (RNG.standard_normal(shape) * scale).astype(np.float32)


def rmsnorm(x, w, eps=EPS):
    return x * w / np.sqrt(np.mean(np.square(x)) + eps)


def layernorm(x, w, b, eps=EPS):
    mu = x.mean()
    var = np.square(x - mu).mean()
    return (x - mu) / np.sqrt(var + eps) * w + b


def rope_interleave(vec, rope_dim, pos, base=10000.0):
    # pairs (2i, 2i+1), angle = pos * base^(-2i/rope_dim)  (GGUF "NORM" style)
    out = vec.copy()
    for i in range(rope_dim // 2):
        freq = base ** (-(2 * i) / rope_dim)
        ang = float(pos) * freq
        a, b = vec[2 * i], vec[2 * i + 1]
        out[2 * i] = a * np.cos(ang) - b * np.sin(ang)
        out[2 * i + 1] = a * np.sin(ang) + b * np.cos(ang)
    return out


class Block:
    def __init__(self, i: int):
        self.i = i
        self.attn_norm = randn(E)
        self.q_a = randn(E, QL)
        self.q_a_norm = randn(QL)
        self.q_b = randn(QL, NH * (NOPE + ROPE))
        self.kv_a = randn(E, KVL + ROPE)
        self.kv_a_norm = randn(KVL)
        self.k_b = randn(NOPE, KVL, NH)          # [nope, kv_lora, head]
        self.v_b = randn(KVL, VH, NH)            # [kv_lora, v_head, head]
        self.wo = randn(NH * VH, E)
        self.ffn_norm = randn(E)
        self.full_indexer = (i % 2 == 0)         # [1,0,1,0,1,0]
        if self.full_indexer:
            self.idx_qb = randn(QL, IH * IDIM)
            self.idx_k = randn(E, IDIM)
            self.idx_kn_w = randn(IDIM)
            self.idx_kn_b = randn(IDIM)
            self.idx_proj = randn(E, IH)
        if i < DENSE_LEAD:
            self.ffn_gate = randn(E, DFF)
            self.ffn_up = randn(E, DFF)
            self.ffn_down = randn(DFF, E)
        else:
            self.router = randn(E, NEXP)
            self.router_b = randn(NEXP)
            self.gate_exps = randn(E, NE, NEXP)
            self.up_exps = randn(E, NE, NEXP)
            self.down_exps = randn(NE, E, NEXP)
            self.sh_gate = randn(E, NE * NSHARED)
            self.sh_up = randn(E, NE * NSHARED)
            self.sh_down = randn(NE * NSHARED, E)


BLOCKS = [Block(i) for i in range(NL)]
GATE_W = [randn(E) for _ in range(2)]
GATE_B = [float(RNG.standard_normal()) for _ in range(2)]
TOK_EMB = randn(V, E)
OUT_NORM = randn(E)
OUT_W = randn(V, E)

# --------------------------------------------------------------- gguf writing
def w_bytes(name: str, arr: np.ndarray, ne: list[int]) -> bytes:
    assert arr.dtype == np.float32
    return name.encode() + struct.pack("<BII", 0, len(ne), *ne)


def build_gguf() -> None:
    kv = []
    kv.append(("general.architecture", ("str", "glm-loop")))
    kv.append(("general.name", ("str", "glm54-tiny")))
    for key, val in [
        ("block_count", NL), ("embedding_length", E), ("vocab_size", V),
        ("context_length", CTX),
        ("attention.head_count", NH), ("attention.head_count_kv", NH),
        ("attention.key_length", KVL + ROPE), ("attention.value_length", KVL),
        ("attention.key_length_mla", NOPE + ROPE), ("attention.value_length_mla", VH),
        ("attention.q_lora_rank", QL), ("attention.kv_lora_rank", KVL),
        ("attention.layer_norm_rms_epsilon", EPS),
        ("attention.sliding_window", SWA),
        ("attention.indexer.head_count", IH), ("attention.indexer.key_length", IDIM),
        ("attention.indexer.top_k", TOPK),
        ("rope.dimension_count", ROPE), ("rope.freq_base", 10000.0),
        ("loop.start", LOOP_START), ("loop.end", LOOP_END), ("loop.count", 2),
        ("expert_count", NEXP), ("expert_used_count", NUSED),
        ("expert_feed_forward_length", NE), ("expert_shared_count", NSHARED),
        ("expert_gating_func", 2), ("expert_weights_scale", 2.5),
        ("leading_dense_block_count", DENSE_LEAD), ("feed_forward_length", DFF),
        ("expert_weights_norm", 1),
    ]:
        if isinstance(val, str):
            kv.append((f"glm-loop.{key}", ("str", val)))
        elif isinstance(val, float):
            kv.append((f"glm-loop.{key}", ("f32", val)))
        elif isinstance(val, bool):
            kv.append((f"glm-loop.{key}", ("bool", 1 if val else 0)))
        else:
            kv.append((f"glm-loop.{key}", ("u32", val)))
    kv.append(("glm-loop.attention.indexer.types", ("arr_bool", [1, 0, 1, 0, 1, 0])))
    kv.append(("tokenizer.ggml.bos_token_id", ("u32", 0)))
    kv.append(("tokenizer.ggml.eos_token_id", ("u32", 1)))

    tensors: list[tuple[str, np.ndarray, list[int]]] = []
    # GGUF ne=[ne0, ne1, ...] with ne0 fastest: a [rows=out, cols=in] C-order array
    # with ne=[in, out] lands as W[out][in] row-major - exactly what gemv expects.
    tensors.append(("token_embd.weight", TOK_EMB.copy(), [E, V]))
    tensors.append(("output_norm.weight", OUT_NORM, [E]))
    tensors.append(("output.weight", OUT_W.copy(), [E, V]))
    for b in BLOCKS:
        p = f"blk.{b.i}."
        tensors.append((p + "attn_norm.weight", b.attn_norm, [E]))
        tensors.append((p + "attn_q_a.weight", b.q_a.T.copy(), [E, QL]))
        tensors.append((p + "attn_q_a_norm.weight", b.q_a_norm, [QL]))
        tensors.append((p + "attn_q_b.weight", b.q_b.T.copy(), [QL, NH * (NOPE + ROPE)]))
        tensors.append((p + "attn_kv_a_mqa.weight", b.kv_a.T.copy(), [E, KVL + ROPE]))
        tensors.append((p + "attn_kv_a_norm.weight", b.kv_a_norm, [KVL]))
        # GGUF element order is (i0 fastest): a per-head weight W[e][r][c] must be written
        # C-order as [head][row][col]; the numpy math arrays are [col, row, head] so
        # transpose(2,1,0) puts them in GGUF order.
        tensors.append((p + "attn_k_b.weight", b.k_b.transpose(2, 1, 0).copy(), [NOPE, KVL, NH]))
        tensors.append((p + "attn_v_b.weight", b.v_b.transpose(2, 1, 0).copy(), [KVL, VH, NH]))
        tensors.append((p + "attn_output.weight", b.wo.T.copy(), [NH * VH, E]))
        tensors.append((p + "ffn_norm.weight", b.ffn_norm, [E]))
        if b.full_indexer:
            tensors.append((p + "indexer.attn_q_b.weight", b.idx_qb.T.copy(), [QL, IH * IDIM]))
            tensors.append((p + "indexer.attn_k.weight", b.idx_k.T.copy(), [E, IDIM]))
            tensors.append((p + "indexer.k_norm.weight", b.idx_kn_w, [IDIM]))
            tensors.append((p + "indexer.k_norm.bias", b.idx_kn_b, [IDIM]))
            tensors.append((p + "indexer.proj.weight", b.idx_proj.T.copy(), [E, IH]))
        if b.i < DENSE_LEAD:
            tensors.append((p + "ffn_gate.weight", b.ffn_gate.T.copy(), [E, DFF]))
            tensors.append((p + "ffn_up.weight", b.ffn_up.T.copy(), [E, DFF]))
            tensors.append((p + "ffn_down.weight", b.ffn_down.T.copy(), [DFF, E]))
        else:
            tensors.append((p + "ffn_gate_inp.weight", b.router.T.copy(), [E, NEXP]))
            tensors.append((p + "exp_probs_b.bias", b.router_b, [NEXP]))
            tensors.append((p + "ffn_gate_exps.weight", b.gate_exps.transpose(2, 1, 0).copy(), [E, NE, NEXP]))
            tensors.append((p + "ffn_up_exps.weight", b.up_exps.transpose(2, 1, 0).copy(), [E, NE, NEXP]))
            tensors.append((p + "ffn_down_exps.weight", b.down_exps.transpose(2, 1, 0).copy(), [NE, E, NEXP]))
            tensors.append((p + "ffn_gate_shexp.weight", b.sh_gate.T.copy(), [E, NE]))
            tensors.append((p + "ffn_up_shexp.weight", b.sh_up.T.copy(), [E, NE]))
            tensors.append((p + "ffn_down_shexp.weight", b.sh_down.T.copy(), [NE, E]))
    for c in range(2):
        tensors.append((f"loop_gate_{c}.weight", GATE_W[c], [E, 1]))
        tensors.append((f"loop_gate_{c}.bias", np.array([GATE_B[c]], dtype=np.float32), [1]))

    ALIGN = 32
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(kv))

    def wstr(s: str) -> bytes:
        e = s.encode()
        return struct.pack("<Q", len(e)) + e

    def wval(t: str, v) -> bytes:
        if t == "str":
            return struct.pack("<I", 8) + wstr(v)
        if t == "u32":
            return struct.pack("<II", 4, v)
        if t == "f32":
            return struct.pack("<If", 6, v)
        if t == "bool":
            return struct.pack("<IB", 7, v)
        if t == "arr_bool":
            return struct.pack("<IIQ", 9, 7, len(v)) + bytes(v)
        raise ValueError(t)

    for key, (t, v) in kv:
        out += wstr(key) + wval(t, v)

    # tensor infos with offsets
    off = 0
    infos = bytearray()
    data = bytearray()
    for name, arr, ne in tensors:
        infos += wstr(name)
        infos += struct.pack("<I", len(ne))
        for d in ne:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", 0, off)  # F32
        n = int(np.prod(ne))
        raw = arr.astype(np.float32).tobytes()
        assert len(raw) == n * 4, (name, len(raw), n * 4)
        data += raw
        off += len(raw)
        pad = (-off) % ALIGN
        data += b"\0" * pad
        off += pad
    out += infos
    # the data section itself is 32-byte aligned (gguf_reader aligns data_start_)
    out += b"\0" * ((-len(out)) % ALIGN)
    out += data
    GGUF_PATH.write_bytes(out)
    print(f"wrote {GGUF_PATH} ({len(out)} bytes, {len(tensors)} tensors)")


# ------------------------------------------------------------ reference model
class Ref:
    """NumPy mirror of the engine's glm-loop math (fp32, same op order)."""

    def __init__(self):
        import os
        self.trace = os.environ.get("STRATA_GLM54_TRACE", "") == "1"
        self.k_base = [np.zeros((CTX, KVL + ROPE), dtype=np.float32) for _ in range(NL)]
        self.k_win = [np.zeros((SWA, KVL + ROPE), dtype=np.float32) for _ in range(NL)]
        self.k_idx = [np.zeros((CTX, IDIM), dtype=np.float32) for _ in range(NL)]
        self.prev_topk = None
        self.loop_topk = {}
        self.pos = -1

    def trace_vec(self, tag, visit, phys, second, x):
        if self.trace:
            print(f"TRACE {tag} visit={visit} phys={phys} second={1 if second else 0} "
                  f"sum={float(np.sum(x)):.8e} max={float(np.max(np.abs(x))):.8e}", file=sys.stderr)

    def forward(self, tok: int) -> np.ndarray:
        self.pos += 1
        pos = self.pos
        x = TOK_EMB[tok].astype(np.float32).copy()
        self.trace_vec("emb", -1, -1, False, x)
        width = LOOP_END - LOOP_START
        beta = [0.0, 0.0]
        for visit in range(NL + width):
            second = visit >= LOOP_END and visit < LOOP_END + width
            phys = visit - width if second else (visit if visit < LOOP_END else visit - width)
            b = BLOCKS[phys]
            if visit == LOOP_START or visit == LOOP_END:
                cycle = 1 if visit == LOOP_END else 0
                self.cycle_base = x.copy()
                beta[cycle] = 1.0 / (1.0 + np.exp(-(float(GATE_W[cycle] @ rmsnorm(x, np.ones(E), 1.19e-7)) + GATE_B[cycle])))
                if self.trace:
                    print(f"TRACE beta[{cycle}]={beta[cycle]:.8e}", file=sys.stderr)
            # attention
            h = rmsnorm(x, b.attn_norm)
            qr = rmsnorm(b.q_a.T @ h, b.q_a_norm)
            if not second and b.full_indexer:
                iq = b.idx_qb.T @ qr                        # [IH*IDIM]
                iq = iq.reshape(IH, IDIM)
                for hh in range(IH):
                    iq[hh] = rope_interleave(iq[hh], ROPE, pos)
                ik = b.idx_k.T @ h
                ikn = layernorm(ik, b.idx_kn_w, b.idx_kn_b)
                ikn = rope_interleave(ikn, ROPE, pos)
                self.k_idx[phys][pos] = ikn
                wproj = (b.idx_proj.T @ h) / np.sqrt(float(IDIM * IH))
                scores = np.zeros(pos + 1, dtype=np.float32)
                for p in range(pos + 1):
                    s = 0.0
                    for hh in range(IH):
                        s += wproj[hh] * float(iq[hh] @ self.k_idx[phys][p])
                    scores[p] = s
                n_sel = min(pos + 1, TOPK)
                if n_sel >= pos + 1:
                    sel = list(range(pos + 1))
                else:
                    sel = sorted(np.argsort(-scores)[:n_sel].tolist())
                self.prev_topk = sel
            elif not second:
                sel = self.prev_topk
            else:
                sel = self.loop_topk[phys]
            if not second and LOOP_START <= phys < LOOP_END:
                self.loop_topk[phys] = list(sel)
            qb = b.q_b.T @ qr                             # [NH*(NOPE+ROPE)]
            qb = qb.reshape(NH, NOPE + ROPE)
            qpe = np.stack([rope_interleave(qb[h, NOPE:], ROPE, pos) for h in range(NH)])
            if self.trace:
                print(f"TRACE mla-qr visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(qr)):.8e} max={float(np.max(np.abs(qr))):.8e}", file=sys.stderr)
                qb_roped = np.concatenate([qb[:, :NOPE], qpe], axis=1)
                print(f"TRACE mla-qb visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(qb_roped)):.8e} max={float(np.max(np.abs(qb_roped))):.8e}", file=sys.stderr)
                qabs_dbg = np.stack([b.k_b[:, :, hh].T @ qb[hh, :NOPE] for hh in range(NH)])
                print(f"TRACE mla-abs visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(qabs_dbg)):.8e} max={float(np.max(np.abs(qabs_dbg))):.8e}", file=sys.stderr)
            kva = b.kv_a.T @ h                            # [KVL+ROPE]
            krow = np.concatenate([kva[:KVL] * b.kv_a_norm / np.sqrt(np.mean(np.square(kva[:KVL])) + EPS),
                                   rope_interleave(kva[KVL:], ROPE, pos)])
            if self.trace:
                print(f"TRACE mla-kv visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(krow)):.8e} max={float(np.max(np.abs(krow))):.8e}", file=sys.stderr)
            if second:
                self.k_win[phys][pos % SWA] = krow
            else:
                self.k_base[phys][pos] = krow
            qabs = np.stack([b.k_b[:, :, hh].T @ qb[hh, :NOPE] for hh in range(NH)])  # [NH, KVL]
            qcur = np.concatenate([qabs, qpe], axis=1)    # [NH, KVL+ROPE]
            if second:
                win_start = max(0, pos - SWA + 1)
                rows = [(self.k_base[phys][p], 1.0) for p in sel]
                for p in range(win_start, pos + 1):
                    rows.append((self.k_win[phys][p % SWA], 1.0))
            else:
                rows = [(self.k_base[phys][p], 1.0) for p in sel]
            scale = 1.0 / np.sqrt(float(NOPE + ROPE))
            sc = np.array([scale * float(qcur[hh] @ k) for hh in range(NH) for k, _ in rows])
            sc = sc.reshape(NH, len(rows))
            sc = sc - sc.max(axis=1, keepdims=True)
            w = np.exp(sc)
            w = w / w.sum(axis=1, keepdims=True)
            cout = np.zeros((NH, KVL), dtype=np.float32)
            for hh in range(NH):
                acc = np.zeros(KVL, dtype=np.float32)
                for r, (k, _) in enumerate(rows):
                    acc += w[hh, r] * k[:KVL]
                cout[hh] = acc
            attn = np.concatenate([b.v_b[:, :, hh].T @ cout[hh] for hh in range(NH)])
            delta = b.wo.T @ attn
            if self.trace:
                print(f"TRACE mla-qcur visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(qcur)):.8e} max={float(np.max(np.abs(qcur))):.8e}", file=sys.stderr)
                print(f"TRACE mla-attnout visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(attn)):.8e} max={float(np.max(np.abs(attn))):.8e}", file=sys.stderr)
                print(f"TRACE mla-delta visit={pos} phys={phys} second={1 if second else 0} "
                      f"sum={float(np.sum(delta)):.8e} max={float(np.max(np.abs(delta))):.8e}", file=sys.stderr)
            x = x + delta
            # FFN
            ffn_in = rmsnorm(x, b.ffn_norm)
            if b.i < DENSE_LEAD:
                g = b.ffn_gate.T @ ffn_in
                ffn = b.ffn_down.T @ ((b.ffn_up.T @ ffn_in) * (g * (1.0 / (1.0 + np.exp(-g)))))
            else:
                logits_r = b.router.T @ ffn_in + b.router_b
                sig = 1.0 / (1.0 + np.exp(-logits_r))
                top = np.argsort(-sig)[:NUSED]
                wts = sig[top]
                wts = wts / wts.sum() * 2.5
                if self.trace:
                    print(f"TRACE moe pos={pos} phys={phys} experts=" +
                          " ".join(f"{int(e)}:{float(w):.6f}" for e, w in zip(top, wts)), file=sys.stderr)
                moe = np.zeros(E, dtype=np.float32)
                for e_i, wgt in zip(top, wts):
                    g = b.gate_exps[:, :, e_i].T @ ffn_in
                    up = b.up_exps[:, :, e_i].T @ ffn_in
                    moe += wgt * (b.down_exps[:, :, e_i].T @ (up * (g * (1.0 / (1.0 + np.exp(-g))))))
                gs = b.sh_gate.T @ ffn_in
                sh = b.sh_down.T @ ((b.sh_up.T @ ffn_in) * (gs * (1.0 / (1.0 + np.exp(-gs)))))
                ffn = moe + sh
            x = x + ffn
            if visit + 1 == LOOP_END or visit + 1 == LOOP_END + width:
                cycle = 0 if visit + 1 == LOOP_END else 1
                x = self.cycle_base + (x - self.cycle_base) * beta[cycle]
            self.trace_vec("visit-end", visit, phys, second, x)
            if second and self.trace:
                print(f"TRACE nsel phys={phys} count={len(self.loop_topk[phys])}", file=sys.stderr)
        x = rmsnorm(x, OUT_NORM)
        return OUT_W @ x


PLE_TABLE_CACHE = None


def build_ple_table() -> None:
    """A tiny table-only PLE GGUF (the strata-ple convention): n_embd = 2 heads x 16 dims."""
    global PLE_TABLE_CACHE
    rows = 1024
    head_dim = 16
    table = randn(rows, head_dim, scale=0.3)          # math shape [rows][head_dim]
    PLE_TABLE_CACHE = table.copy()
    mult = [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB]
    vocab = [600, 424]
    offs = [0, 600]
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, 1, 7)

    def wstr(sv: str) -> bytes:
        e = sv.encode()
        return struct.pack("<Q", len(e)) + e

    def wval(t: str, v) -> bytes:
        if t == "str":
            return struct.pack("<I", 8) + wstr(v)
        if t == "u32":
            return struct.pack("<II", 4, v)
        if t == "u64":
            return struct.pack("<IQ", 10, v)
        if t == "arr_u64":
            return struct.pack("<IIQ", 9, 10, len(v)) + b"".join(struct.pack("<Q", x) for x in v)
        raise ValueError(t)

    kvs = [
        ("general.architecture", ("str", "strata-ple")),
        ("strata-ple.ple.ngram_size", ("u32", 3)),
        ("strata-ple.ple.heads_per_ngram", ("u32", 1)),
        ("strata-ple.ple.layer_multipliers", ("arr_u64", mult)),
        ("strata-ple.ple.head_vocab_sizes", ("arr_u64", vocab)),
        ("strata-ple.ple.head_offsets", ("arr_u64", offs)),
        ("split.tensors.count", ("u32", 1)),
    ]
    for key, (t, v) in kvs:
        out += wstr(key) + wval(t, v)
    infos = bytearray()
    infos += wstr("per_layer_token_embd.weight")
    infos += struct.pack("<I", 2) + struct.pack("<QQ", head_dim, rows)
    infos += struct.pack("<IQ", 0, 0)  # F32, offset 0
    out += infos
    out += b"\0" * ((-len(out)) % 32)
    out += table.astype(np.float32).tobytes()
    (HERE / "glm54_ple_table.gguf").write_bytes(out)
    print(f"wrote {HERE / 'glm54_ple_table.gguf'} ({len(out)} bytes)")


class RefPLE(Ref):
    """Reference with the n-gram (PLE) sidecar: rows gathered + added at every layer entry."""

    def __init__(self, table: np.ndarray, mult: list[int], vocab: list[int], offs: list[int]):
        super().__init__()
        self.table = table
        self.mult = mult
        self.vocab = vocab
        self.offs = offs
        self.toks: list[int] = []

    def ple_vec(self, pos: int, tok: int) -> np.ndarray:
        while len(self.toks) <= pos:
            self.toks.append(-1)
        self.toks[pos] = tok
        cut = -1
        for p in range(pos):
            if self.toks[p] == 1:           # the fixture's eos id
                cut = p
                break
        mixv = [0, 0]
        for h in range(2):
            m = 0
            for s_i in range(3):
                p = pos - s_i
                t = -1 if (p < 0 or p <= cut) else (tok if s_i == 0 else self.toks[p])
                m ^= (t & 0xFFFFFFFFFFFFFFFF) * (self.mult[s_i] & 0xFFFFFFFFFFFFFFFF)
                m &= 0xFFFFFFFFFFFFFFFF
            mixv[h] = self.offs[h] + (m % self.vocab[h])
        return np.concatenate([self.table[mixv[0]], self.table[mixv[1]]]).astype(np.float32)

    def forward(self, tok: int) -> np.ndarray:
        self.pos += 1
        pos = self.pos
        x = TOK_EMB[tok].astype(np.float32).copy()
        ple = self.ple_vec(pos, tok)
        width = LOOP_END - LOOP_START
        beta = [0.0, 0.0]
        for visit in range(NL + width):
            second = visit >= LOOP_END and visit < LOOP_END + width
            phys = visit - width if second else (visit if visit < LOOP_END else visit - width)
            b = BLOCKS[phys]
            if not second:
                x = x + ple
            if visit == LOOP_START or visit == LOOP_END:
                cycle = 1 if visit == LOOP_END else 0
                self.cycle_base = x.copy()
                beta[cycle] = 1.0 / (1.0 + np.exp(-(float(GATE_W[cycle] @ rmsnorm(x, np.ones(E), 1.19e-7)) + GATE_B[cycle])))
            h = rmsnorm(x, b.attn_norm)
            qr = rmsnorm(b.q_a.T @ h, b.q_a_norm)
            if not second and b.full_indexer:
                iq = b.idx_qb.T @ qr
                iq = iq.reshape(IH, IDIM)
                for hh in range(IH):
                    iq[hh] = rope_interleave(iq[hh], ROPE, pos)
                ik = b.idx_k.T @ h
                ikn = layernorm(ik, b.idx_kn_w, b.idx_kn_b)
                ikn = rope_interleave(ikn, ROPE, pos)
                self.k_idx[phys][pos] = ikn
                wproj = (b.idx_proj.T @ h) / np.sqrt(float(IDIM * IH))
                scores = np.zeros(pos + 1, dtype=np.float32)
                for p in range(pos + 1):
                    s = 0.0
                    for hh in range(IH):
                        s += wproj[hh] * float(iq[hh] @ self.k_idx[phys][p])
                    scores[p] = s
                n_sel = min(pos + 1, TOPK)
                sel = list(range(pos + 1)) if n_sel >= pos + 1 else sorted(np.argsort(-scores)[:n_sel].tolist())
                self.prev_topk = sel
            elif not second:
                sel = self.prev_topk
            else:
                sel = self.loop_topk[phys]
            if not second and LOOP_START <= phys < LOOP_END:
                self.loop_topk[phys] = list(sel)
            qb = (b.q_b.T @ qr).reshape(NH, NOPE + ROPE)
            qpe = np.stack([rope_interleave(qb[h, NOPE:], ROPE, pos) for h in range(NH)])
            kva = b.kv_a.T @ h
            krow = np.concatenate([kva[:KVL] * b.kv_a_norm / np.sqrt(np.mean(np.square(kva[:KVL])) + EPS),
                                   rope_interleave(kva[KVL:], ROPE, pos)])
            if second:
                self.k_win[phys][pos % SWA] = krow
            else:
                self.k_base[phys][pos] = krow
            qabs = np.stack([b.k_b[:, :, hh].T @ qb[hh, :NOPE] for hh in range(NH)])
            qcur = np.concatenate([qabs, qpe], axis=1)
            if second:
                win_start = max(0, pos - SWA + 1)
                rows = [(self.k_base[phys][p], 1.0) for p in sel]
                for p in range(win_start, pos + 1):
                    rows.append((self.k_win[phys][p % SWA], 1.0))
            else:
                rows = [(self.k_base[phys][p], 1.0) for p in sel]
            scale = 1.0 / np.sqrt(float(NOPE + ROPE))
            sc = np.array([scale * float(qcur[hh] @ k) for hh in range(NH) for k, _ in rows])
            sc = sc.reshape(NH, len(rows))
            sc = sc - sc.max(axis=1, keepdims=True)
            w = np.exp(sc)
            w = w / w.sum(axis=1, keepdims=True)
            cout = np.zeros((NH, KVL), dtype=np.float32)
            for hh in range(NH):
                acc = np.zeros(KVL, dtype=np.float32)
                for r, (k, _) in enumerate(rows):
                    acc += w[hh, r] * k[:KVL]
                cout[hh] = acc
            attn = np.concatenate([b.v_b[:, :, hh].T @ cout[hh] for hh in range(NH)])
            delta = b.wo.T @ attn
            x = x + delta
            ffn_in = rmsnorm(x, b.ffn_norm)
            if b.i < DENSE_LEAD:
                g = b.ffn_gate.T @ ffn_in
                ffn = b.ffn_down.T @ ((b.ffn_up.T @ ffn_in) * (g * (1.0 / (1.0 + np.exp(-g)))))
            else:
                logits_r = b.router.T @ ffn_in + b.router_b
                sig = 1.0 / (1.0 + np.exp(-logits_r))
                top = np.argsort(-sig)[:NUSED]
                wts = sig[top]
                wts = wts / wts.sum() * 2.5
                moe = np.zeros(E, dtype=np.float32)
                for e_i, wgt in zip(top, wts):
                    g = b.gate_exps[:, :, e_i].T @ ffn_in
                    up = b.up_exps[:, :, e_i].T @ ffn_in
                    moe += wgt * (b.down_exps[:, :, e_i].T @ (up * (g * (1.0 / (1.0 + np.exp(-g))))))
                gs = b.sh_gate.T @ ffn_in
                sh = b.sh_down.T @ ((b.sh_up.T @ ffn_in) * (gs * (1.0 / (1.0 + np.exp(-gs)))))
                ffn = moe + sh
            x = x + ffn
            if visit + 1 == LOOP_END or visit + 1 == LOOP_END + width:
                cycle = 0 if visit + 1 == LOOP_END else 1
                x = self.cycle_base + (x - self.cycle_base) * beta[cycle]
        x = rmsnorm(x, OUT_NORM)
        return OUT_W @ x


def main() -> None:
    build_gguf()
    ref = Ref()
    prompt = [5, 11, 23, 3]
    logits = None
    tokens = []
    for t in prompt:
        logits = ref.forward(t)
    for step in range(6):
        nxt = int(np.argmax(logits))
        tokens.append(nxt)
        if step < 5:
            logits = ref.forward(nxt)
    EXPECT_PATH.write_text(json.dumps({"prompt": prompt, "tokens": tokens}, indent=1))
    print("expected greedy tokens:", tokens)

    build_ple_table()
    ref_ple = RefPLE(PLE_TABLE_CACHE, [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB],
                     [600, 424], [0, 600])
    lp = None
    for t in prompt:
        lp = ref_ple.forward(t)
    ptoks = []
    for step in range(6):
        nxt = int(np.argmax(lp))
        ptoks.append(nxt)
        if step < 5:
            lp = ref_ple.forward(nxt)
    EXPECT_PLE_PATH.write_text(json.dumps({"prompt": prompt, "tokens": ptoks}, indent=1))
    print("expected PLE greedy tokens:", ptoks)


if __name__ == "__main__":
    main()
