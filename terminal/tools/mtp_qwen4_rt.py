"""tools/mtp_qwen4_rt.py - the published Qwen4-35B-A3B MTP sidecar as a Strata drafter runtime.

The sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB) is a 41-block qwen4exp file: `blk.40.*` (a full attention
block with hyper-connections and a Q8_0 shared expert), `blk.40.nextn.*` (eh_proj / enorm / hnorm and the hc head),
`token_embd` and `output`.  The engine's drafter runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The two
are the same computation written differently:

  fc_embedding  = eh_proj[:, :N]      (the token-embedding half)      applied to enorm(e)
  fc_hidden     = eh_proj[:, N:]      (the hidden half)               applied per hc stream to hnorm(h)
  hyper_connection_mixer.*            <- nextn.hc_head_* (the low-rank head)
  attn_hyper_connection.*             <- hc_attn_* (down+inject fused in the sidecar)
  mlp_hyper_connection.*              <- hc_ffn_*
  self_attn.*                         <- attn_*
  mlp.shared_expert.*                 <- ffn_*_shexp

Dense tensors are Q8_0 (or F32/1-D norms, BF16 for the hyper-connection projections), matching what
tools/mtp_rt.py writes.  The routed experts are the sidecar's Q8_0 gate/up/down, sliced per expert into the native
`[gate rows | up rows | down rows]` blob - the engine's native expert kernels take Q8_0 unchanged.

    python tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt

Then run the engine with `--mtp mtp/rt --spec 4`.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType

QWEN4_NUL_TOKEN_ID = 188
_IQ4_NL_LUT = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
_IQ4_NL_MIDS = 0.5 * (_IQ4_NL_LUT[:-1] + _IQ4_NL_LUT[1:])


def q8_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q8_0).tobytes()


def q4_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q4_0).tobytes()


def iq4_nl(values: np.ndarray) -> bytes:
    """Quantize float32 values (multiple of 32) to GGML IQ4_NL (type 20, 18 B / 32 elems)."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 32)
    n = x.shape[0]
    idx = np.argmax(np.abs(x), axis=1)
    amax = x[np.arange(n), idx]
    d = np.where(amax != 0.0, amax / np.float32(-127.0), np.float32(0.0)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d != 0.0)
    q = np.searchsorted(_IQ4_NL_MIDS, x * inv_d[:, None]).astype(np.uint8)
    # One-step least-squares scale refinement (mirrors ggml quantize_row_iq4_nl_ref)
    w = _IQ4_NL_LUT[q]
    ww = np.sum(w * w, axis=1)
    xw = np.sum(x * w, axis=1)
    d = np.divide(xw, ww, out=d.copy(), where=ww > 0.0).astype(np.float32)
    d16 = d.astype("<f2")
    df = d16.astype(np.float32)
    inv_d = np.divide(np.float32(1.0), df, out=np.zeros_like(df), where=df != 0.0)
    q = np.searchsorted(_IQ4_NL_MIDS, x * inv_d[:, None]).astype(np.uint8)
    qs = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)
    out = np.empty((n, 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(n, 2)
    out[:, 2:] = qs
    return out.tobytes()


def build_draft_vocab(n_vocab: int, k: int, freq_path: Path | None = None) -> np.ndarray:
    """Build int32 sparse draft vocab of size <= k, always excluding Qwen4 NUL byte token 188."""
    target = max(0, min(int(k), max(0, int(n_vocab) - 1)))
    ids: list[int] = []
    seen: set[int] = {QWEN4_NUL_TOKEN_ID}
    if freq_path is not None:
        raw = freq_path.read_bytes()
        if freq_path.suffix.lower() == ".bin" and len(raw) >= 4 and len(raw) % 4 == 0:
            src = np.frombuffer(raw, dtype="<i4").tolist()
        else:
            src = [int(tok) for tok in raw.decode("utf-8", errors="ignore").split() if tok.lstrip("-").isdigit()]
        for tid in src:
            if 0 <= tid < n_vocab and tid not in seen:
                seen.add(tid)
                ids.append(tid)
                if len(ids) >= target:
                    break
    if len(ids) < target:
        # BPE merge-order fallback: lower token IDs correspond to highest-frequency merges.
        for tid in range(n_vocab):
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
                if len(ids) >= target:
                    break
    return np.asarray(ids, dtype="<i4")


def resolve_mall_options(a: argparse.Namespace) -> argparse.Namespace:
    if getattr(a, "halo_mall", False):
        a.strip_unused_embd = True
        if a.experts is None:
            a.experts = "iq4_nl"
        if a.draft_vocab_k <= 0:
            a.draft_vocab_k = 32768
    if a.experts is None:
        a.experts = "q8_0"
    return a


def bf16(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16).tobytes()


def f32(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()


class Out:
    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []
        self.off = 0
        self.f = open(path / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad)
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.path / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plus-one-norms", action="store_true",
                    help="GemmaRMSNorm weights are stored as w-1: add 1 before writing (the Flash-Next checkpoint's convention)")
    ap.add_argument("--strip-unused-embd", action="store_true",
                    help="Omit unused token_embd.weight and output.weight from dense.bin (saves ~1,037 MiB VRAM/MALL)")
    ap.add_argument("--experts", choices=("native", "q8_0", "q4_0", "iq4_nl"), default=None,
                    help="Routed expert quantization format for experts.bin (default: q8_0 / native pass-through)")
    ap.add_argument("--draft-vocab-k", type=int, default=0,
                    help="Emit draft_vocab.bin of K token IDs excluding Qwen4 NUL token 188 (0 = disabled)")
    ap.add_argument("--vocab-freq", type=Path, default=None,
                    help="Optional frequency-sorted token ID file (.bin int32 or whitespace text) for --draft-vocab-k")
    ap.add_argument("--halo-mall", action="store_true",
                    help="Strix Halo MALL preset (--strip-unused-embd --experts iq4_nl --draft-vocab-k 32768)")
    parsed = ap.parse_args()
    experts_explicit = parsed.experts is not None or parsed.halo_mall
    a = resolve_mall_options(parsed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}

    def vals(name: str) -> np.ndarray:
        t = T[name]
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def mat(name: str) -> np.ndarray:
        """numpy [out, in] float32."""
        t = T[name]
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, ne0)

    def raw_bytes(name: str) -> bytes:
        return np.ascontiguousarray(T[name].data).tobytes()

    def norm_values(name: str) -> np.ndarray:
        v = vals(name)
        return v + 1.0 if a.plus_one_norms else v

    o = Out(out)
    # ---- input branches: eh_proj -> fc_embedding | fc_hidden (columns 0..N-1 = embedding, N..2N-1 = hidden)
    eh = mat("blk.40.nextn.eh_proj.weight")
    n = 2048
    assert eh.shape == (n, 2 * n), eh.shape
    o.add("fc_embedding.weight", "q8_0", n, n, q8_0(eh[:, :n]))
    o.add("fc_hidden.weight", "q8_0", n, n, q8_0(eh[:, n:]))
    o.add("pre_fc_norm_embedding.weight", "f32", 1, n, f32(norm_values("blk.40.nextn.enorm.weight")))
    hn = norm_values("blk.40.nextn.hnorm.weight")
    o.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))

    # ---- the hc head (the mixer after the MTP block)
    hm = mat("blk.40.nextn.hc_head_down.weight")     # [hc_lr, hc_dim]
    hu = mat("blk.40.nextn.hc_head_up.weight")       # [hc_dim, hc_lr]
    o.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], bf16(hm))
    o.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], bf16(hu))
    hc_norm = norm_values("blk.40.nextn.hc_head_norm.weight")
    o.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, f32(hc_norm))

    # ---- attention / FFN hyper-connections: the sidecar fuses down+inject in one [hc_dim, hc_lr+hc] tensor
    def hc_pair(prefix: str, down_inject: str, up: str, norm: str) -> None:
        x = mat(down_inject)                          # [hc_lr + hc, hc_dim]
        lr = x.shape[0] - 4
        o.add(prefix + ".input_mix_weight_down.weight", "bf16", lr, x.shape[1], bf16(x[:lr]))
        o.add(prefix + ".block_inject_weight.weight", "bf16", 4, x.shape[1], bf16(x[lr:]))
        u = mat(up)
        o.add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], bf16(u))
        g = norm_values(norm)
        o.add(prefix + ".hc_norm.weight", "f32", 1, g.size, f32(g))

    hc_pair("attn_hyper_connection", "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight",
            "blk.40.hc_attn_norm.weight")
    hc_pair("mlp_hyper_connection", "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight",
            "blk.40.hc_ffn_norm.weight")

    def add_q8(src: str, dst: str) -> None:
        t = T[src]
        raw = raw_bytes(src) if int(t.tensor_type) == int(Q.Q8_0) else q8_0(mat(src))
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), raw)

    # ---- attention projections (Q8_0 in, Q8_0 out) and their norms
    for src, dst in (("blk.40.attn_q.weight", "self_attn.q_proj.weight"),
                     ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
                     ("blk.40.attn_v.weight", "self_attn.v_proj.weight"),
                     ("blk.40.attn_output.weight", "self_attn.o_proj.weight")):
        add_q8(src, dst)
    for src, dst in (("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"),
                     ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight")):
        g = norm_values(src)
        o.add(dst, "f32", 1, g.size, f32(g))

    # ---- the shared expert, its gate, and the router
    for src, dst in (("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                     ("blk.40.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")):
        add_q8(src, dst)
    # the runtime reads both of these through bf16(): the router scores and the shared-expert gate are BF16
    rg = mat("blk.40.ffn_gate_inp.weight")
    o.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    o.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, bf16(sg))

    # ---- embedding / head (omitted when --strip-unused-embd: core/mtp.cpp reads both from the main model)
    vocab_tensors = [src for src in ("token_embd.weight", "output.weight") if src in T]
    n_vocab = int(T["output.weight"].shape[1]) if "output.weight" in T else (
        int(T["token_embd.weight"].shape[1]) if "token_embd.weight" in T else 0)
    if not a.strip_unused_embd:
        for src in vocab_tensors:
            add_q8(src, src)

    dense_bytes = o.close()

    if a.draft_vocab_k > 0:
        dv = build_draft_vocab(n_vocab, a.draft_vocab_k, a.vocab_freq)
        (out / "draft_vocab.bin").write_bytes(dv.tobytes())

    # ---- routed experts: native pass-through or Q8_0 / Q4_0 / IQ4_NL [gate | up | down] blobs
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    if int(gt.tensor_type) != int(ut.tensor_type):
        raise SystemExit(f"gate/up expert types differ: {gt.tensor_type} vs {ut.tensor_type}")
    gu_type = int(gt.tensor_type)
    d_type = int(dt.tensor_type)
    ne = int(gt.shape[2])
    h, ff = int(gt.shape[0]), int(gt.shape[1])
    graw = np.ascontiguousarray(gt.data)
    uraw = np.ascontiguousarray(ut.data)
    draw = np.ascontiguousarray(dt.data)
    if graw.nbytes % (ne * ff) != 0 or uraw.nbytes != graw.nbytes or draw.nbytes % (ne * h) != 0:
        raise SystemExit("routed expert byte size does not divide evenly by tensor shape")
    src_gu_row = graw.nbytes // (ne * ff)
    src_d_row = draw.nbytes // (ne * h)
    gbytes = graw.reshape(ne, ff, src_gu_row)
    ubytes = uraw.reshape(ne, ff, src_gu_row)
    dbytes = draw.reshape(ne, h, src_d_row)
    passthrough = (
        a.experts == "native"
        or (not experts_explicit and (gu_type != int(Q.Q8_0) or d_type != int(Q.Q8_0)))
        or (a.experts == "q8_0" and gu_type == int(Q.Q8_0) and d_type == int(Q.Q8_0))
    )
    if passthrough:
        out_gu_type, out_d_type = gu_type, d_type
        exp_name = gt.tensor_type.name if gu_type == d_type else f"{gt.tensor_type.name}/{dt.tensor_type.name}"
        gu_row, d_row = src_gu_row, src_d_row
        blob = 2 * ff * gu_row + h * d_row
        with open(out / "experts.bin", "wb") as f:
            for e in range(ne):
                f.write(gbytes[e].tobytes())
                f.write(ubytes[e].tobytes())
                f.write(dbytes[e].tobytes())
    else:
        qmap = {"q8_0": (q8_0, int(Q.Q8_0), "Q8_0", 34), "q4_0": (q4_0, int(Q.Q4_0), "Q4_0", 18), "iq4_nl": (iq4_nl, int(Q.IQ4_NL), "IQ4_NL", 18)}
        qfn, out_qtype, exp_name, block_bytes = qmap[a.experts]
        out_gu_type = out_d_type = out_qtype
        gu_row = (h // 32) * block_bytes
        d_row = (ff // 32) * block_bytes
        blob = 2 * ff * gu_row + h * d_row
        with open(out / "experts.bin", "wb") as f:
            for e in range(ne):
                gf = gguf.quants.dequantize(gbytes[e].reshape(-1), gt.tensor_type).astype(np.float32)
                uf = gguf.quants.dequantize(ubytes[e].reshape(-1), ut.tensor_type).astype(np.float32)
                df = gguf.quants.dequantize(dbytes[e].reshape(-1), dt.tensor_type).astype(np.float32)
                f.write(qfn(gf))
                f.write(qfn(uf))
                f.write(qfn(df))
    (out / "experts.txt").write_text(
        "format native\n"
        f"gu_type {out_gu_type}\n"
        f"d_type {out_d_type}\n"
        f"n_expert {ne}\n"
        f"n_embd {h}\n"
        f"n_ff {ff}\n"
        f"blob_bytes {blob}\n",
        encoding="utf-8")
    vocab_note = f", draft_vocab.bin {a.draft_vocab_k} ids" if a.draft_vocab_k > 0 else ""
    print(f"wrote {out}: dense.bin {dense_bytes} B ({len(o.lines)} tensors), experts.bin {ne * blob} B "
          f"({ne} x {blob} B {exp_name}){vocab_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
