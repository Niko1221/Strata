"""tools/test_qwen4_mtp_rt.py - unit tests for Qwen4-35B-A3B MTP runtime packing."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import strata_quants as quants  # noqa: E402
import qwen4_mtp_rt as MTP_RT  # noqa: E402


# Small valid qwen4exp geometry divisible by 32 (Q8_0 / IQ4_NL / Q4_0 block size)
N, FF, NE, HC, LR, NH, NKV, HD = 64, 32, 4, 4, 32, 4, 2, 32
HC_DIM = HC * N
TRUNK = 2


def _make_q8(arr_f32: np.ndarray) -> np.ndarray:
    return quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), "Q8_0")


def write_synthetic_qwen4_mtp(path: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    meta = {
        "qwen4exp.block_count": TRUNK + 1,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": N,
        "qwen4exp.expert_feed_forward_length": FF,
        "qwen4exp.expert_shared_feed_forward_length": FF,
        "qwen4exp.expert_count": NE,
        "qwen4exp.expert_used_count": 2,
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": LR,
        "qwen4exp.attention.head_count": NH,
        "qwen4exp.attention.head_count_kv": NKV,
        "qwen4exp.attention.key_length": HD,
    }
    for k, v in meta.items():
        w.add_key_value(k, v, gguf.GGUFValueType.UINT32)

    b = f"blk.{TRUNK}."
    refs: dict[str, np.ndarray] = {}

    def add_f32(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        refs[name] = arr
        w.add_tensor(b + name, arr)

    def add_q8(name: str, arr: np.ndarray) -> None:
        q = _make_q8(arr)
        refs[name] = q
        w.add_tensor(b + name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    # Norms (already +1.0 shifted as emitted by llama.cpp qwen4exp converter)
    add_f32("nextn.enorm.weight", np.linspace(0.2, 1.8, N))
    add_f32("nextn.hnorm.weight", np.linspace(0.5, 2.5, HC_DIM))
    add_f32("hc_attn_norm.weight", np.linspace(0.8, 1.9, HC_DIM))
    add_f32("hc_ffn_norm.weight", np.linspace(0.9, 2.1, HC_DIM))
    add_f32("attn_q_norm.weight", np.linspace(1.1, 2.2, HD))
    add_f32("attn_k_norm.weight", np.linspace(1.2, 2.3, HD))
    add_f32("nextn.hc_head_norm.weight", np.linspace(1.5, 4.0, HC_DIM))

    # eh_proj = [fc_embedding | fc_hidden] along columns (dim=1)
    eh_f32 = rng.standard_normal((N, 2 * N)).astype(np.float32) * 0.25
    add_q8("nextn.eh_proj.weight", eh_f32)

    # Merged HC projections
    add_q8("hc_attn_down_inject.weight", rng.standard_normal((LR + HC, HC_DIM)).astype(np.float32) * 0.1)
    add_q8("hc_attn_up.weight", rng.standard_normal((HC_DIM, LR)).astype(np.float32) * 0.1)
    add_q8("hc_ffn_down_inject.weight", rng.standard_normal((LR + HC, HC_DIM)).astype(np.float32) * 0.1)
    add_q8("hc_ffn_up.weight", rng.standard_normal((HC_DIM, LR)).astype(np.float32) * 0.1)
    add_q8("nextn.hc_head_down.weight", rng.standard_normal((LR, HC_DIM)).astype(np.float32) * 0.1)
    add_q8("nextn.hc_head_up.weight", rng.standard_normal((HC_DIM, LR)).astype(np.float32) * 0.1)

    # Attention & shared expert
    add_q8("attn_q.weight", rng.standard_normal((NH * 2 * HD, N)).astype(np.float32) * 0.1)
    add_q8("attn_k.weight", rng.standard_normal((NKV * HD, N)).astype(np.float32) * 0.1)
    add_q8("attn_v.weight", rng.standard_normal((NKV * HD, N)).astype(np.float32) * 0.1)
    add_q8("attn_output.weight", rng.standard_normal((N, NH * HD)).astype(np.float32) * 0.1)
    add_f32("ffn_gate_inp.weight", rng.standard_normal((NE, N)).astype(np.float32) * 0.1)
    add_f32("ffn_gate_inp_shexp.weight", rng.standard_normal((N,)).astype(np.float32) * 0.1)
    add_q8("ffn_gate_shexp.weight", rng.standard_normal((FF, N)).astype(np.float32) * 0.1)
    add_q8("ffn_up_shexp.weight", rng.standard_normal((FF, N)).astype(np.float32) * 0.1)
    add_q8("ffn_down_shexp.weight", rng.standard_normal((N, FF)).astype(np.float32) * 0.1)

    # Routed experts [NE, rows, cols]
    add_q8("ffn_gate_exps.weight", rng.standard_normal((NE, FF, N)).astype(np.float32) * 0.1)
    add_q8("ffn_up_exps.weight", rng.standard_normal((NE, FF, N)).astype(np.float32) * 0.1)
    add_q8("ffn_down_exps.weight", rng.standard_normal((NE, N, FF)).astype(np.float32) * 0.1)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return refs




def _write_synthetic_qwen4_safetensors(path: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    tensors: dict[str, np.ndarray] = {}

    def bf16_round(arr: np.ndarray) -> np.ndarray:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def add(name: str, arr: np.ndarray) -> None:
        tensors[name] = bf16_round(arr)

    L0 = "mtp.layers.0."
    # Zero-centered HF norms (converter must add +1.0)
    add("mtp.pre_fc_norm_embedding.weight", np.linspace(-0.8, 0.8, N))
    add("mtp.pre_fc_norm_hidden.weight", np.linspace(-0.5, 1.5, HC_DIM))
    add(L0 + "attn_hyper_connection.hc_norm.weight", np.linspace(-0.2, 0.9, HC_DIM))
    add(L0 + "mlp_hyper_connection.hc_norm.weight", np.linspace(-0.1, 1.1, HC_DIM))
    add(L0 + "self_attn.q_norm.weight", np.linspace(0.1, 1.2, HD))
    add(L0 + "self_attn.k_norm.weight", np.linspace(0.2, 1.3, HD))
    add("mtp.hyper_connection_mixer.hc_norm.weight", np.linspace(0.5, 3.0, HC_DIM))
    add(L0 + "self_attn.indexer.q_layernorm.weight", np.linspace(-0.2, 0.4, 32))
    add(L0 + "self_attn.indexer.k_layernorm.weight", np.linspace(-0.3, 0.5, 32))

    add("mtp.fc_embedding.weight", rng.standard_normal((N, N)) * 0.1)
    add("mtp.fc_hidden.weight", rng.standard_normal((N, N)) * 0.1)
    add(L0 + "attn_hyper_connection.input_mix_weight_down.weight", rng.standard_normal((LR, HC_DIM)) * 0.1)
    add(L0 + "attn_hyper_connection.block_inject_weight.weight", rng.standard_normal((HC, HC_DIM)) * 0.1)
    add(L0 + "attn_hyper_connection.input_mix_weight_up.weight", rng.standard_normal((HC_DIM, LR)) * 0.1)
    add(L0 + "mlp_hyper_connection.input_mix_weight_down.weight", rng.standard_normal((LR, HC_DIM)) * 0.1)
    add(L0 + "mlp_hyper_connection.block_inject_weight.weight", rng.standard_normal((HC, HC_DIM)) * 0.1)
    add(L0 + "mlp_hyper_connection.input_mix_weight_up.weight", rng.standard_normal((HC_DIM, LR)) * 0.1)
    add("mtp.hyper_connection_mixer.input_mix_weight_down.weight", rng.standard_normal((LR, HC_DIM)) * 0.1)
    add("mtp.hyper_connection_mixer.input_mix_weight_up.weight", rng.standard_normal((HC_DIM, LR)) * 0.1)

    add(L0 + "self_attn.q_proj.weight", rng.standard_normal((NH * 2 * HD, N)) * 0.1)
    add(L0 + "self_attn.k_proj.weight", rng.standard_normal((NKV * HD, N)) * 0.1)
    add(L0 + "self_attn.v_proj.weight", rng.standard_normal((NKV * HD, N)) * 0.1)
    add(L0 + "self_attn.o_proj.weight", rng.standard_normal((N, NH * HD)) * 0.1)
    add(L0 + "self_attn.indexer.index_qk_proj.weight", rng.standard_normal((64, N)) * 0.1)

    add(L0 + "mlp.gate.weight", rng.standard_normal((NE, N)) * 0.1)
    add(L0 + "mlp.shared_expert_gate.weight", rng.standard_normal((1, N)) * 0.1)
    add(L0 + "mlp.shared_expert.gate_proj.weight", rng.standard_normal((FF, N)) * 0.1)
    add(L0 + "mlp.shared_expert.up_proj.weight", rng.standard_normal((FF, N)) * 0.1)
    add(L0 + "mlp.shared_expert.down_proj.weight", rng.standard_normal((N, FF)) * 0.1)

    add(L0 + "mlp.experts.gate_up_proj", rng.standard_normal((NE, 2 * FF, N)) * 0.1)
    add(L0 + "mlp.experts.down_proj", rng.standard_normal((NE, N, FF)) * 0.1)

    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name in sorted(tensors):
        arr = tensors[name]
        u16 = (arr.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        o0 = len(payload)
        payload.extend(u16)
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [o0, len(payload)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)
    return tensors

class Qwen4MtpRtTest(unittest.TestCase):
    def _parse_dense_txt(self, path: Path) -> dict[str, tuple[str, int, int, int, int]]:
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            name, kind, rows, cols, off, nbytes = line.split()
            out[name] = (kind, int(rows), int(cols), int(off), int(nbytes))
        return out

    def test_native_q8_exact_slices_and_norms(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mtp.gguf"
            out = Path(td) / "rt-native"
            refs = write_synthetic_qwen4_mtp(src)

            info = MTP_RT.build_mtp_rt(src, out, experts_fmt="native")
            self.assertEqual(info["trunk"], TRUNK)
            self.assertEqual(info["dense_tensors"], 26)
            self.assertEqual(info["gu_type"], MTP_RT.Q8_0_ID)
            self.assertEqual(info["d_type"], MTP_RT.Q8_0_ID)

            idx = self._parse_dense_txt(out / "dense.txt")
            blob = (out / "dense.bin").read_bytes()

            # 1. Exact Q8_0 column split of eh_proj into fc_embedding and fc_hidden (zero re-quant)
            half = (N // 32) * 34
            eh_raw = refs["nextn.eh_proj.weight"].view(np.uint8).reshape(N, 2 * half)
            kind, rows, cols, off, nb = idx["fc_embedding.weight"]
            self.assertEqual((kind, rows, cols), ("q8_0", N, N))
            self.assertEqual(off % 256, 0)
            self.assertEqual(blob[off:off + nb], np.ascontiguousarray(eh_raw[:, :half]).tobytes())

            kind, rows, cols, off, nb = idx["fc_hidden.weight"]
            self.assertEqual((kind, rows, cols), ("q8_0", N, N))
            self.assertEqual(blob[off:off + nb], np.ascontiguousarray(eh_raw[:, half:]).tobytes())

            # 2. RMSNorm values preserved directly (never double-shifted by +1.0)
            kind, rows, cols, off, nb = idx["pre_fc_norm_embedding.weight"]
            self.assertEqual((kind, rows, cols), ("f32", 1, N))
            got_enorm = np.frombuffer(blob[off:off + nb], dtype=np.float32)
            np.testing.assert_array_equal(got_enorm, refs["nextn.enorm.weight"])

            # 3. Merged hc_attn_down_inject split cleanly into down (LR) and inject (HC)
            hc_f32 = quants.dequantize(refs["hc_attn_down_inject.weight"], "Q8_0").reshape(LR + HC, HC_DIM)
            k_d, r_d, c_d, o_d, n_d = idx["attn_hyper_connection.input_mix_weight_down.weight"]
            k_i, r_i, c_i, o_i, n_i = idx["attn_hyper_connection.block_inject_weight.weight"]
            self.assertEqual((k_d, r_d, c_d), ("bf16", LR, HC_DIM))
            self.assertEqual((k_i, r_i, c_i), ("bf16", HC, HC_DIM))
            got_d = quants.dequantize(np.frombuffer(blob[o_d:o_d + n_d], dtype=np.uint8), "BF16").reshape(LR, HC_DIM)
            got_i = quants.dequantize(np.frombuffer(blob[o_i:o_i + n_i], dtype=np.uint8), "BF16").reshape(HC, HC_DIM)
            np.testing.assert_allclose(got_d, hc_f32[:LR], rtol=1e-2, atol=1e-3)
            np.testing.assert_allclose(got_i, hc_f32[LR:], rtol=1e-2, atol=1e-3)

            # 4. Native experts interleaved byte-for-byte as [gate | up | down] per expert
            exp_bin = (out / "experts.bin").read_bytes()
            gu_bytes = FF * (N // 32) * 34
            dn_bytes = N * (FF // 32) * 34
            blob_sz = 2 * gu_bytes + dn_bytes
            self.assertEqual(len(exp_bin), NE * blob_sz)
            g_raw = refs["ffn_gate_exps.weight"].view(np.uint8).reshape(NE, gu_bytes)
            u_raw = refs["ffn_up_exps.weight"].view(np.uint8).reshape(NE, gu_bytes)
            d_raw = refs["ffn_down_exps.weight"].view(np.uint8).reshape(NE, dn_bytes)
            for e in range(NE):
                chunk = exp_bin[e * blob_sz:(e + 1) * blob_sz]
                self.assertEqual(chunk, g_raw[e].tobytes() + u_raw[e].tobytes() + d_raw[e].tobytes())

    def test_iq4_nl_expert_pack_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mtp.gguf"
            out = Path(td) / "rt-iq4nl"
            write_synthetic_qwen4_mtp(src)

            info = MTP_RT.build_mtp_rt(src, out, experts_fmt="iq4_nl")
            self.assertEqual(info["gu_type"], MTP_RT.IQ4_NL_ID)
            self.assertEqual(info["d_type"], MTP_RT.IQ4_NL_ID)
            gu_row = (N // 32) * 18
            d_row = (FF // 32) * 18
            expected_blob = 2 * FF * gu_row + N * d_row
            self.assertEqual(info["blob_bytes"], expected_blob)
            self.assertEqual((out / "experts.bin").stat().st_size, NE * expected_blob)
            meta_txt = (out / "experts.txt").read_text(encoding="utf-8")
            self.assertIn("format native\n", meta_txt)
            self.assertIn(f"gu_type {MTP_RT.IQ4_NL_ID}\n", meta_txt)
            self.assertIn(f"n_expert {NE}\n", meta_txt)
            self.assertIn(f"n_embd {N}\n", meta_txt)
            self.assertIn(f"n_ff {FF}\n", meta_txt)
            self.assertIn(f"blob_bytes {expected_blob}\n", meta_txt)


    def test_safetensors_codemtp_norms_indexer_and_experts(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mtp.safetensors"
            out = Path(td) / "rt-sf-q8"
            refs = _write_synthetic_qwen4_safetensors(src)

            with self.assertRaises(ValueError):
                MTP_RT.build_mtp_rt_from_safetensors(src, out, experts_fmt="native")

            info = MTP_RT.build_mtp_rt_from_safetensors(src, out, experts_fmt="q8_0")
            self.assertEqual(info["dense_tensors"], 29)
            self.assertEqual(info["gu_type"], MTP_RT.Q8_0_ID)
            self.assertEqual(info["d_type"], MTP_RT.Q8_0_ID)

            idx = self._parse_dense_txt(out / "dense.txt")
            blob = (out / "dense.bin").read_bytes()

            # Gemma +1.0 RMSNorm offset applied to every 1-D norm (including indexer norms)
            for dst_name, sf_key in [
                ("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight"),
                ("self_attn.q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight"),
                ("self_attn.indexer.q_layernorm.weight", "mtp.layers.0.self_attn.indexer.q_layernorm.weight"),
            ]:
                kind, rows, cols, off, nb = idx[dst_name]
                self.assertEqual(kind, "f32")
                self.assertEqual(off % 256, 0)
                got = np.frombuffer(blob[off:off + nb], dtype=np.float32)
                np.testing.assert_allclose(got, refs[sf_key] + 1.0, rtol=0, atol=1e-6)

            # Routed experts split from [NE, 2*FF, N] gate_up_proj + [NE, N, FF] down_proj
            exp_bin = (out / "experts.bin").read_bytes()
            gu_bytes = FF * (N // 32) * 34
            dn_bytes = N * (FF // 32) * 34
            blob_sz = 2 * gu_bytes + dn_bytes
            self.assertEqual(len(exp_bin), NE * blob_sz)
            for e in range(NE):
                chunk = exp_bin[e * blob_sz:(e + 1) * blob_sz]
                g_got = quants.dequantize(np.frombuffer(chunk[:gu_bytes], dtype=np.uint8), "Q8_0").reshape(FF, N)
                u_got = quants.dequantize(np.frombuffer(chunk[gu_bytes:2 * gu_bytes], dtype=np.uint8), "Q8_0").reshape(FF, N)
                d_got = quants.dequantize(np.frombuffer(chunk[2 * gu_bytes:], dtype=np.uint8), "Q8_0").reshape(N, FF)
                np.testing.assert_allclose(g_got, refs["mtp.layers.0.mlp.experts.gate_up_proj"][e, :FF], rtol=2e-2, atol=5e-3)
                np.testing.assert_allclose(u_got, refs["mtp.layers.0.mlp.experts.gate_up_proj"][e, FF:], rtol=2e-2, atol=5e-3)
                np.testing.assert_allclose(d_got, refs["mtp.layers.0.mlp.experts.down_proj"][e], rtol=2e-2, atol=5e-3)

    def test_bf16_blk40_mtp_experts_quantize_to_q8_0(self):
        """Unsloth UD-Q8_K_XL stores blk.40 MTP experts as BF16 (type=30), which native_expert_supported rejects.
        Both qwen4_mtp_rt (experts_fmt='native') and qwen4_direct.write_mtp must quantize BF16 experts cleanly to Q8_0."""
        import qwen4_direct as QD
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ud-q8-k-xl.gguf"
            w = gguf.GGUFWriter(str(src), arch="qwen4exp")
            for k, v in {
                "qwen4exp.block_count": TRUNK + 1,
                "qwen4exp.nextn_predict_layers": 1,
                "qwen4exp.embedding_length": N,
                "qwen4exp.expert_feed_forward_length": FF,
                "qwen4exp.expert_shared_feed_forward_length": FF,
                "qwen4exp.expert_count": NE,
                "qwen4exp.expert_used_count": 2,
                "qwen4exp.hyper_connection.count": HC,
                "qwen4exp.hyper_connection.low_rank": LR,
                "qwen4exp.attention.head_count": NH,
                "qwen4exp.attention.head_count_kv": NKV,
                "qwen4exp.attention.key_length": HD,
            }.items():
                w.add_key_value(k, v, gguf.GGUFValueType.UINT32)
            b = f"blk.{TRUNK}."
            for name, shape in (
                ("nextn.enorm.weight", (N,)), ("nextn.hnorm.weight", (HC_DIM,)),
                ("hc_attn_norm.weight", (HC_DIM,)), ("hc_ffn_norm.weight", (HC_DIM,)),
                ("attn_q_norm.weight", (HD,)), ("attn_k_norm.weight", (HD,)),
                ("nextn.hc_head_norm.weight", (HC_DIM,)),
                ("ffn_gate_inp.weight", (NE, N)), ("ffn_gate_inp_shexp.weight", (N,)),
            ):
                w.add_tensor(b + name, np.ones(shape, dtype=np.float32))
            for name, shape in (
                ("nextn.eh_proj.weight", (N, 2 * N)),
                ("hc_attn_down_inject.weight", (LR + HC, HC_DIM)), ("hc_attn_up.weight", (HC_DIM, LR)),
                ("hc_ffn_down_inject.weight", (LR + HC, HC_DIM)), ("hc_ffn_up.weight", (HC_DIM, LR)),
                ("nextn.hc_head_down.weight", (LR, HC_DIM)), ("nextn.hc_head_up.weight", (HC_DIM, LR)),
                ("attn_q.weight", (NH * 2 * HD, N)), ("attn_k.weight", (NKV * HD, N)),
                ("attn_v.weight", (NKV * HD, N)), ("attn_output.weight", (N, NH * HD)),
                ("ffn_gate_shexp.weight", (FF, N)), ("ffn_up_shexp.weight", (FF, N)), ("ffn_down_shexp.weight", (N, FF)),
            ):
                w.add_tensor(b + name, _make_q8(rng.standard_normal(shape).astype(np.float32) * 0.1), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            g_f32 = rng.standard_normal((NE, FF, N)).astype(np.float32) * 0.2
            u_f32 = rng.standard_normal((NE, FF, N)).astype(np.float32) * 0.2
            d_f32 = rng.standard_normal((NE, N, FF)).astype(np.float32) * 0.2
            for name, arr in (("ffn_gate_exps.weight", g_f32), ("ffn_up_exps.weight", u_f32), ("ffn_down_exps.weight", d_f32)):
                bf16 = quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), "BF16")
                w.add_tensor(b + name, bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            # 1. Direct build_mtp_rt(..., experts_fmt='native') auto-promotes BF16 (type=30) -> Q8_0 (type=8)
            out_rt = Path(td) / "rt"
            info = MTP_RT.build_mtp_rt(src, out_rt, experts_fmt="native")
            self.assertEqual(info["gu_type"], MTP_RT.Q8_0_ID)
            self.assertEqual(info["d_type"], MTP_RT.Q8_0_ID)
            exp_txt = (out_rt / "experts.txt").read_text(encoding="utf-8")
            self.assertIn(f"gu_type {MTP_RT.Q8_0_ID}\n", exp_txt)
            self.assertIn(f"d_type {MTP_RT.Q8_0_ID}\n", exp_txt)
            exp_bin = (out_rt / "experts.bin").read_bytes()
            gu_bytes = FF * (N // 32) * 34
            dn_bytes = N * (FF // 32) * 34
            blob_sz = 2 * gu_bytes + dn_bytes
            self.assertEqual(len(exp_bin), NE * blob_sz)
            g0 = quants.dequantize(np.frombuffer(exp_bin[:gu_bytes], dtype=np.uint8), "Q8_0").reshape(FF, N)
            np.testing.assert_allclose(g0, g_f32[0], rtol=3e-2, atol=1e-2)

            # 2. qwen4_direct.write_mtp also produces Q8_0 experts.txt and valid experts.bin map + literal bytes
            out_direct = Path(td) / "direct-mtp"
            out_direct.mkdir()
            mm = np.memmap(src, dtype=np.uint8, mode="r")
            try:
                QD.write_mtp(src, mm, out_direct)
            finally:
                del mm
            d_txt = (out_direct / "experts.txt").read_text(encoding="utf-8")
            self.assertIn(f"gu_type {MTP_RT.Q8_0_ID}\n", d_txt)
            self.assertIn(f"d_type {MTP_RT.Q8_0_ID}\n", d_txt)
            self.assertTrue((out_direct / "experts.literal.bin").is_file())
            self.assertEqual((out_direct / "experts.literal.bin").stat().st_size, NE * blob_sz)


if __name__ == "__main__":
    unittest.main()
