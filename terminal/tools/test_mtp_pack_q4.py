"""tools/test_mtp_pack_q4.py - the Qwen4 in-file MTP packer's contract, on a synthetic model GGUF (no GPU, no 36 GB file).

Builds a tiny qwen4exp model whose blk.<n> is a nextn block, runs tools/mtp_pack_q4.py on it, and checks the Metal
window's contract: the tensor names and shapes it reads, the raw-norm marker, the eh_proj input-half split (the half
that is easy to get wrong: its 2N inputs are the embedding and the hidden halves of ne0, not ne1), and the expert
blob's [gate rows | up rows] per-expert layout.

    python tools/test_mtp_pack_q4.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
import gguf_reader as GR  # noqa: E402
from mtp_pack import q2_0, q8_0  # noqa: E402

gguf = gguf_lib()

N, FF, NE, HC, HCLR = 128, 64, 4, 2, 32
HD = N * HC
Q = gguf.GGMLQuantizationType


def q8_bytes(x: np.ndarray) -> np.ndarray:
    """x (rows, ne0) float32 -> (rows, ne0/32*34) uint8, Q8_0, ggml's reference rounding."""
    return np.asarray(q8_0(x), dtype=np.uint8).reshape(x.shape[0], x.shape[1] // 32 * 34)


def write_model(path: Path) -> None:
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    for k, v in (("qwen4exp.embedding_length", N), ("qwen4exp.expert_feed_forward_length", FF),
                 ("qwen4exp.expert_count", NE), ("qwen4exp.hyper_connection.count", HC),
                 ("qwen4exp.hyper_connection.low_rank", HCLR), ("qwen4exp.block_count", 2),
                 ("qwen4exp.nextn_predict_layers", 1)):
        w.add_uint32(k, v)
    rng = np.random.default_rng(7)

    def q8(name, ne0, ne1, fill=None):
        x = np.full((ne1, ne0), fill, dtype=np.float32) if fill is not None else (rng.standard_normal((ne1, ne0)) * 0.1).astype(np.float32)
        b = q8_bytes(x)
        w.add_tensor(name, b.reshape(-1), raw_shape=list(b.shape), raw_dtype=Q.Q8_0)

    def f32(name, n, fill=None):
        v = np.full(n, fill, dtype=np.float32) if fill is not None else (rng.standard_normal(n) * 0.1).astype(np.float32)
        w.add_tensor(name, v)

    def f32_2d(name, ne0, ne1):
        w.add_tensor(name, (rng.standard_normal((ne1, ne0)) * 0.1).astype(np.float32))

    def bf16(name, ne0, ne1):
        v = (rng.standard_normal((ne1, ne0)) * 0.1).astype(np.float32)
        u = (v.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)      # uint8: the writer's quantized shape path
        w.add_tensor(name, u, raw_shape=[ne1, ne0 * 2], raw_dtype=Q.BF16)

    # eh_proj's two halves are constants so the split can be checked after a Q8_0 round trip
    eh = np.concatenate([np.full((N, N), 2.0, np.float32), np.full((N, N), -1.0, np.float32)], axis=1)  # (out N, in 2N)
    b = q8_bytes(eh)
    w.add_tensor("blk.1.nextn.eh_proj.weight", b.reshape(-1), raw_shape=list(b.shape), raw_dtype=Q.Q8_0)
    f32("blk.1.nextn.enorm.weight", N)
    f32("blk.1.nextn.hnorm.weight", HD)

    q8("blk.1.attn_q.weight", N, 2 * N)
    q8("blk.1.attn_k.weight", N, 32)
    q8("blk.1.attn_v.weight", N, 32)
    q8("blk.1.attn_output.weight", 2 * N, N)
    f32("blk.1.attn_q_norm.weight", 32)
    f32("blk.1.attn_k_norm.weight", 32)
    bf16("blk.1.indexer.q_proj.weight", N, 64)
    bf16("blk.1.indexer.k_proj.weight", N, 32)
    f32("blk.1.indexer.q_norm.weight", 32)
    f32("blk.1.indexer.k_norm.weight", 32)

    for src in ("hc_attn", "hc_ffn"):
        q8(f"blk.1.{src}_down_inject.weight", HD, HCLR + HC)     # ne0 = HD, ne1 = hc_lr + hc
        q8(f"blk.1.{src}_up.weight", HCLR, HD)
        f32(f"blk.1.{src}_norm.weight", HD)
    q8("blk.1.nextn.hc_head_down.weight", HD, HCLR)
    q8("blk.1.nextn.hc_head_up.weight", HCLR, HD)
    f32("blk.1.nextn.hc_head_norm.weight", HD)

    f32_2d("blk.1.ffn_gate_inp.weight", N, NE)
    f32("blk.1.ffn_gate_inp_shexp.weight", N)
    q8("blk.1.ffn_gate_shexp.weight", N, FF)
    q8("blk.1.ffn_up_shexp.weight", N, FF)
    q8("blk.1.ffn_down_shexp.weight", FF, N)

    # experts: gate rows are all +1, up rows all -1 (exactly representable in Q2_0) so the layout is checkable
    gate = np.ones((NE, FF, N), np.float32)
    up = np.full((NE, FF, N), -1.0, np.float32)
    down = np.ones((NE, N, FF), np.float32) * 0.5
    for name, vals in (("ffn_gate_exps.weight", gate), ("ffn_up_exps.weight", up), ("ffn_down_exps.weight", down)):
        inner = vals.shape[-1]
        parts = [np.asarray(q2_0(vals[e]), dtype=np.uint8).reshape(vals.shape[1], inner // 64, 18) for e in range(NE)]
        blob = np.concatenate(parts).reshape(-1)
        w.add_tensor(f"blk.1.{name}", blob, raw_shape=[NE, vals.shape[1], inner // 64 * 18], raw_dtype=Q.Q2_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def deq_q8(blob: np.ndarray, ne0: int) -> np.ndarray:
    rows, _ = blob.shape
    b = blob.reshape(rows, -1, 34)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, ne0)


def check(out: Path) -> list[str]:
    bad: list[str] = []
    r = gguf.GGUFReader(str(out))
    t = {x.name: x for x in r.tensors}
    meta = {k: v for k, v in GR.GGUFFile(out).metadata.items() if k.startswith("strata.mtp.")}

    want = {
        "mtp.fc_embedding.weight": [N, N], "mtp.fc_hidden.weight": [N, N],
        "mtp.pre_fc_norm_embedding.weight": [N], "mtp.pre_fc_norm_hidden.weight": [HD],
        "mtp.layers.0.self_attn.q_proj.weight": [N, 2 * N],
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [N, 96],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [HD, HCLR],
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [HD, HC],
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [HD],
        "mtp.hyper_connection_mixer.hc_norm.weight": [HD],
        "mtp.layers.0.mlp.gate.weight": [N, NE],
        "mtp.layers.0.mlp.shared_expert_gate.weight": [N, 1],
        "mtp.layers.0.mlp.experts.gate_up_proj": [N, 2 * FF, NE],
        "mtp.layers.0.mlp.experts.down_proj": [FF, N, NE],
    }
    for name, shape in want.items():
        if name not in t:
            bad.append(f"missing {name}")
        elif [int(x) for x in t[name].shape] != shape:
            bad.append(f"{name}: shape {[int(x) for x in t[name].shape]} != {shape}")
    if len(t) != 31:
        bad.append(f"{len(t)} tensors, expected 31")

    fold = meta.get("strata.mtp.norm_fold")
    if fold is None or int(fold) != 0:
        bad.append(f"strata.mtp.norm_fold = {fold}, expected 0 (raw norms)")

    # the eh_proj input-half split: fc_embedding ~ +2, fc_hidden ~ -1
    fe = deq_q8(np.asarray(t["mtp.fc_embedding.weight"].data, dtype=np.uint8), N)
    fh = deq_q8(np.asarray(t["mtp.fc_hidden.weight"].data, dtype=np.uint8), N)
    if abs(float(fe.mean()) - 2.0) > 0.05 or abs(float(fh.mean()) + 1.0) > 0.05:
        bad.append(f"eh_proj split: fc_embedding mean {fe.mean():.3f} (want 2), fc_hidden {fh.mean():.3f} (want -1)")

    # the expert blob: per expert, FF rows of gate (+1) then FF rows of up (-1)
    gu = np.asarray(t["mtp.layers.0.mlp.experts.gate_up_proj"].data, dtype=np.uint8).reshape(NE, 2 * FF, N // 64, 18)
    b = gu[0]
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)                      # (rows, blocks, 1)
    codes = np.stack([(b[:, :, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=3)         # (rows, blocks, 16, 4)
    rows = ((codes.reshape(2 * FF, N // 64, 64).astype(np.float32) - 1.0) * d).reshape(2 * FF, N)
    if abs(float(rows[:FF].mean()) - 1.0) > 0.05:
        bad.append(f"gate rows mean {rows[:FF].mean():.3f}, want +1")
    if abs(float(rows[FF:].mean()) + 1.0) > 0.05:
        bad.append(f"up rows mean {rows[FF:].mean():.3f}, want -1")
    return bad


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "model-00001-of-00001.gguf"
        write_model(src)
        sys.argv = ["mtp_pack_q4.py", "--gguf", str(src), "--out", str(d / "mtp")]
        import mtp_pack_q4
        if mtp_pack_q4.main() != 0:
            print("FAIL: the packer exited non-zero")
            return 1
        bad = check(d / "mtp" / "mtp-q2_0.gguf")
    for line in bad:
        print("FAIL:", line)
    print("ok" if not bad else f"{len(bad)} failure(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
