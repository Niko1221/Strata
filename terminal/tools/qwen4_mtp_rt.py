"""tools/qwen4_mtp_rt.py - runtime pack for Qwen4-35B-A3B's MTP draft layer (`blk.<trunk>`).

Converts a llama.cpp / Unsloth qwen4exp MTP GGUF (either the standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
sidecar or shard 1 of the full model carrying `blk.<trunk>.*`) into the `rt/` directory read by
`engine/src/core/mtp.cpp` (`experts.bin`, `experts.txt`, `dense.bin`, `dense.txt`):

    python terminal/tools/qwen4_mtp_rt.py \
        --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf \
        --out  mtp-rt-iq4nl \
        --experts iq4_nl

Mathematical mapping (identical to `llama.cpp/conversion/qwen4exp.py` in reverse):
  * `nextn.eh_proj` [2*N, N] -> column split into `fc_embedding` [N, N] and `fc_hidden` [N, N]
    (exact byte-for-byte Q8_0 slice when the source tensor is Q8_0; zero re-quantization).
  * `nextn.hc_head_{norm,down,up}` -> `hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}`.
  * `hc_{attn,ffn}_down_inject` [HC*N, LR+HC] -> row split into `input_mix_weight_down` [LR, HC*N]
    and `block_inject_weight` [HC, HC*N].
  * RMSNorm weights in GGUF already carry the Gemma `+1.0` offset from conversion, so they are written
    directly as F32 without adding `+1.0` a second time.
  * Routed experts (`ffn_{gate,up,down}_exps`) are interleaved per expert in `NativeExpertLayout` order
    `[gate | up | down]` as raw `native` GGUF blocks or re-quantized to `iq4_nl` / `q4_0` / `q8_0`.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import json
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import strata_quants as quants  # noqa: E402
import mtp_pack as MTP_PACK  # noqa: E402


Q8_0_ID = int(gguf.GGMLQuantizationType.Q8_0)
Q4_0_ID = int(gguf.GGMLQuantizationType.Q4_0)
IQ4_NL_ID = int(gguf.GGMLQuantizationType.IQ4_NL)
FLOAT_EXPERT_TYPE_IDS = frozenset({
    int(gguf.GGMLQuantizationType.F32),
    int(gguf.GGMLQuantizationType.F16),
    int(gguf.GGMLQuantizationType.BF16),
})


def _dequant_f32(t, expected_shape: tuple[int, ...]) -> np.ndarray:
    tname = gguf.GGMLQuantizationType(int(t.tensor_type)).name
    raw = np.asarray(t.data)
    if tname == "F32":
        arr = raw.astype(np.float32, copy=False)
    else:
        arr = quants.dequantize(raw, tname).astype(np.float32, copy=False)
    if arr.size != int(np.prod(expected_shape)):
        raise ValueError(f"{t.name}: dequantized size {arr.size} != expected {expected_shape}")
    arr = arr.reshape(expected_shape)
    if not np.isfinite(arr).all():
        raise ValueError(f"{t.name}: non-finite values detected")
    return arr


def _to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    if not np.isfinite(arr_f32).all():
        raise ValueError("non-finite values in BF16 conversion")
    return quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), "BF16").tobytes()


def _to_q8_0_bytes(t, rows: int, cols: int) -> bytes:
    if cols % 32 != 0:
        raise ValueError(f"{t.name}: Q8_0 requires cols % 32 == 0, got {cols}")
    if int(t.tensor_type) == Q8_0_ID:
        raw = np.ascontiguousarray(np.asarray(t.data).view(np.uint8)).reshape(-1)
        expected = rows * (cols // 32) * 34
        if raw.size != expected:
            raise ValueError(f"{t.name}: Q8_0 raw size {raw.size} != {expected}")
        return raw.tobytes()
    arr = _dequant_f32(t, (rows, cols))
    return quants.quantize(arr, "Q8_0").tobytes()


def _split_eh_proj_q8_0(t, n_embd: int) -> tuple[bytes, bytes]:
    """Split [2*N, N] eh_proj (rows=N, cols=2*N) into fc_embedding [N, N] and fc_hidden [N, N]."""
    if n_embd % 32 != 0:
        raise ValueError(f"n_embd must be a multiple of 32 for Q8_0, got {n_embd}")
    if int(t.tensor_type) == Q8_0_ID:
        row_bytes = (2 * n_embd // 32) * 34
        half_bytes = (n_embd // 32) * 34
        raw = np.asarray(t.data).view(np.uint8).reshape(n_embd, row_bytes)
        fc_emb = np.ascontiguousarray(raw[:, :half_bytes]).tobytes()
        fc_hid = np.ascontiguousarray(raw[:, half_bytes:]).tobytes()
        return fc_emb, fc_hid
    arr = _dequant_f32(t, (n_embd, 2 * n_embd))
    fc_emb = quants.quantize(np.ascontiguousarray(arr[:, :n_embd]), "Q8_0").tobytes()
    fc_hid = quants.quantize(np.ascontiguousarray(arr[:, n_embd:]), "Q8_0").tobytes()
    return fc_emb, fc_hid


def _quant_matrix(arr_f32: np.ndarray, fmt: str) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if fmt == "iq4_nl":
        return MTP_PACK.iq4_nl(arr).tobytes()
    if fmt == "q4_0":
        return quants.quantize(arr, "Q4_0").tobytes()
    if fmt == "q8_0":
        return quants.quantize(arr, "Q8_0").tobytes()
    raise ValueError(f"unsupported expert format: {fmt}")


def _expert_type_id(fmt: str) -> int:
    return {"iq4_nl": IQ4_NL_ID, "q4_0": Q4_0_ID, "q8_0": Q8_0_ID}[fmt]


def build_mtp_rt(src_gguf: Path, out_dir: Path, experts_fmt: str = "iq4_nl") -> dict:
    r = gguf.GGUFReader(str(src_gguf))
    try:
        return _build_mtp_rt_from_reader(r, out_dir, experts_fmt=experts_fmt)
    finally:
        mm = getattr(getattr(r, "data", None), "_mmap", None)
        if mm is not None:
            mm.close()


def _build_mtp_rt_from_reader(r, out_dir: Path, experts_fmt: str = "iq4_nl") -> dict:
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"expected general.architecture='qwen4exp', got {arch!r}")

    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    if n_mtp < 1:
        raise ValueError(f"GGUF has no in-file MTP block (nextn_predict_layers={n_mtp})")
    trunk = block_count - n_mtp
    b = f"blk.{trunk}."

    N = int(meta[p + "embedding_length"])
    FF = int(meta[p + "expert_feed_forward_length"])
    FF_SH = int(meta.get(p + "expert_shared_feed_forward_length") or FF)
    NE = int(meta[p + "expert_count"])
    HC = int(meta[p + "hyper_connection.count"])
    LR = int(meta[p + "hyper_connection.low_rank"])
    NH = int(meta[p + "attention.head_count"])
    NKV = int(meta[p + "attention.head_count_kv"])
    HD = int(meta[p + "attention.key_length"])
    HC_DIM = HC * N

    tens = {t.name: t for t in r.tensors}

    def req(suffix: str):
        full = b + suffix
        if full not in tens:
            raise KeyError(f"missing required MTP tensor: {full}")
        return tens[full]

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dense weights (dense.bin + dense.txt)
    entries: list[tuple[str, str, int, int, bytes]] = []

    def add_norm(dst_name: str, suffix: str, size: int) -> None:
        arr = _dequant_f32(req(suffix), (size,))
        entries.append((dst_name, "f32", 1, size, np.ascontiguousarray(arr, dtype=np.float32).tobytes()))

    def add_q8(dst_name: str, suffix: str, rows: int, cols: int) -> None:
        entries.append((dst_name, "q8_0", rows, cols, _to_q8_0_bytes(req(suffix), rows, cols)))

    def add_bf16_pair(dst_prefix: str, src_prefix: str) -> None:
        merged = b + f"{src_prefix}_down_inject.weight"
        if merged in tens:
            arr = _dequant_f32(tens[merged], (LR + HC, HC_DIM))
            down = arr[:LR, :]
            inj = arr[LR:LR + HC, :]
        else:
            down = _dequant_f32(req(f"{src_prefix}_down.weight"), (LR, HC_DIM))
            inj = _dequant_f32(req(f"{src_prefix}_inject.weight"), (HC, HC_DIM))
        up = _dequant_f32(req(f"{src_prefix}_up.weight"), (HC_DIM, LR))
        entries.append((f"{dst_prefix}.input_mix_weight_down.weight", "bf16", LR, HC_DIM, _to_bf16_bytes(down)))
        entries.append((f"{dst_prefix}.block_inject_weight.weight", "bf16", HC, HC_DIM, _to_bf16_bytes(inj)))
        entries.append((f"{dst_prefix}.input_mix_weight_up.weight", "bf16", HC_DIM, LR, _to_bf16_bytes(up)))

    # Input norms + fc_embedding / fc_hidden from eh_proj
    add_norm("pre_fc_norm_embedding.weight", "nextn.enorm.weight", N)
    add_norm("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", HC_DIM)
    fc_emb_b, fc_hid_b = _split_eh_proj_q8_0(req("nextn.eh_proj.weight"), N)
    entries.append(("fc_embedding.weight", "q8_0", N, N, fc_emb_b))
    entries.append(("fc_hidden.weight", "q8_0", N, N, fc_hid_b))

    # Attention hyper-connection + QSA attention projections/norms
    add_norm("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", HC_DIM)
    add_bf16_pair("attn_hyper_connection", "hc_attn")
    add_q8("self_attn.q_proj.weight", "attn_q.weight", NH * 2 * HD, N)
    add_q8("self_attn.k_proj.weight", "attn_k.weight", NKV * HD, N)
    add_q8("self_attn.v_proj.weight", "attn_v.weight", NKV * HD, N)
    add_q8("self_attn.o_proj.weight", "attn_output.weight", N, NH * HD)
    add_norm("self_attn.q_norm.weight", "attn_q_norm.weight", HD)
    add_norm("self_attn.k_norm.weight", "attn_k_norm.weight", HD)

    # MLP hyper-connection + router + shared expert
    add_norm("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", HC_DIM)
    add_bf16_pair("mlp_hyper_connection", "hc_ffn")
    entries.append(("mlp.gate.weight", "bf16", NE, N, _to_bf16_bytes(_dequant_f32(req("ffn_gate_inp.weight"), (NE, N)))))
    entries.append((
        "mlp.shared_expert_gate.weight",
        "bf16",
        1,
        N,
        _to_bf16_bytes(_dequant_f32(req("ffn_gate_inp_shexp.weight"), (1, N))),
    ))
    add_q8("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", FF_SH, N)
    add_q8("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", FF_SH, N)
    add_q8("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", N, FF_SH)

    # Final hyper-connection mixer before LM head
    add_norm("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", HC_DIM)
    entries.append((
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "bf16",
        LR,
        HC_DIM,
        _to_bf16_bytes(_dequant_f32(req("nextn.hc_head_down.weight"), (LR, HC_DIM))),
    ))
    entries.append((
        "hyper_connection_mixer.input_mix_weight_up.weight",
        "bf16",
        HC_DIM,
        LR,
        _to_bf16_bytes(_dequant_f32(req("nextn.hc_head_up.weight"), (HC_DIM, LR))),
    ))

    dense_lines: list[str] = []
    off = 0
    with open(out_dir / "dense.bin", "wb") as f:
        for name, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            if pad:
                f.write(b"\0" * pad)
                off += pad
            f.write(raw)
            dense_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out_dir / "dense.txt").write_text("\n".join(dense_lines) + "\n", encoding="utf-8")

    # 2. Routed experts (experts.bin + experts.txt in NativeExpertLayout: [gate | up | down] per expert)
    gate_t = req("ffn_gate_exps.weight")
    up_t = req("ffn_up_exps.weight")
    down_t = req("ffn_down_exps.weight")
    src_g_type = int(gate_t.tensor_type)
    src_u_type = int(up_t.tensor_type)
    src_d_type = int(down_t.tensor_type)

    if experts_fmt == "native" and any(t in FLOAT_EXPERT_TYPE_IDS for t in (src_g_type, src_u_type, src_d_type)):
        # Engine native_expert_supported() rejects unquantized float experts (e.g. Unsloth UD-Q8_K_XL blk.40 BF16 type=30):
        # quantize float routed experts cleanly to Q8_0 (#4741).
        experts_fmt = "q8_0"

    if experts_fmt == "native":
        if src_g_type != src_u_type:
            raise ValueError(f"native experts require gate_type == up_type, got {src_g_type} vs {src_u_type}")
        gu_type, d_type = src_g_type, src_d_type
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        d_enum = gguf.GGMLQuantizationType(d_type)
        gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
        d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
        gu_row = (N // gu_blk) * gu_bsz
        d_row = (FF // d_blk) * d_bsz
        blob_bytes = 2 * FF * gu_row + N * d_row
        g_raw = np.asarray(gate_t.data).view(np.uint8).reshape(NE, FF * gu_row)
        u_raw = np.asarray(up_t.data).view(np.uint8).reshape(NE, FF * gu_row)
        d_raw = np.asarray(down_t.data).view(np.uint8).reshape(NE, N * d_row)
        with open(out_dir / "experts.bin", "wb") as f:
            for e in range(NE):
                blob = g_raw[e].tobytes() + u_raw[e].tobytes() + d_raw[e].tobytes()
                if len(blob) != blob_bytes:
                    raise ValueError(f"expert {e}: blob size {len(blob)} != {blob_bytes}")
                f.write(blob)
        exp_desc = f"native {gu_enum.name}/{d_enum.name}"
    else:
        gu_type = d_type = _expert_type_id(experts_fmt)
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
        if N % gu_blk != 0 or FF % gu_blk != 0:
            raise ValueError(f"dims ({N}, {FF}) not divisible by {gu_enum.name} block {gu_blk}")
        gu_row = (N // gu_blk) * gu_bsz
        d_row = (FF // gu_blk) * gu_bsz
        blob_bytes = 2 * FF * gu_row + N * d_row

        g_name = gguf.GGMLQuantizationType(src_g_type).name
        u_name = gguf.GGMLQuantizationType(src_u_type).name
        d_name = gguf.GGMLQuantizationType(src_d_type).name
        g_src = np.asarray(gate_t.data)
        u_src = np.asarray(up_t.data)
        d_src = np.asarray(down_t.data)
        with open(out_dir / "experts.bin", "wb") as f:
            for e in range(NE):
                ge = g_src[e].astype(np.float32, copy=False) if g_name == "F32" else quants.dequantize(g_src[e], g_name)
                ue = u_src[e].astype(np.float32, copy=False) if u_name == "F32" else quants.dequantize(u_src[e], u_name)
                de = d_src[e].astype(np.float32, copy=False) if d_name == "F32" else quants.dequantize(d_src[e], d_name)
                blob = (
                    _quant_matrix(ge.reshape(FF, N), experts_fmt)
                    + _quant_matrix(ue.reshape(FF, N), experts_fmt)
                    + _quant_matrix(de.reshape(N, FF), experts_fmt)
                )
                if len(blob) != blob_bytes:
                    raise ValueError(f"expert {e}: blob size {len(blob)} != {blob_bytes}")
                f.write(blob)
        exp_desc = f"native {gu_enum.name}/{gu_enum.name}"

    (out_dir / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {gu_type}\n"
        f"d_type {d_type}\n"
        f"n_expert {NE}\n"
        f"n_embd {N}\n"
        f"n_ff {FF}\n"
        f"blob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )

    return {
        "trunk": trunk,
        "dense_tensors": len(entries),
        "dense_bytes": off,
        "experts_bytes": NE * blob_bytes,
        "experts_desc": exp_desc,
        "gu_type": gu_type,
        "d_type": d_type,
        "blob_bytes": blob_bytes,
    }




def _load_safetensors_header(f) -> tuple[dict, int]:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _read_sf_f32(f, data_base: int, meta: dict, name: str) -> np.ndarray:
    dtype = meta["dtype"]
    shape = tuple(int(x) for x in meta["shape"])
    o0, o1 = meta["data_offsets"]
    f.seek(data_base + o0)
    raw = f.read(o1 - o0)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"{name}: unsupported safetensors dtype {dtype!r}")
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"{name}: element count {arr.size} != shape {shape}")
    arr = arr.reshape(shape)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: non-finite values detected")
    return arr


def build_mtp_rt_from_safetensors(
    src_sf: Path,
    out_dir: Path,
    experts_fmt: str = "q8_0",
    norm_offset: float = 1.0,
) -> dict:
    """Convert a HuggingFace Qwen4 MTP safetensors checkpoint (e.g. CodeMTP) to Strata rt/ format.

    HuggingFace Qwen4/Gemma-style RMSNorm weights are stored zero-centered (applied as `(1 + w)`),
    whereas Strata's runtime applies `w` directly; `norm_offset=1.0` adds `+1.0` to every 1-D norm.
    """
    if experts_fmt == "native":
        raise ValueError("--experts native is only supported for GGUF inputs; use q8_0, iq4_nl, or q4_0 for safetensors")

    with open(src_sf, "rb") as f:
        hdr, data_base = _load_safetensors_header(f)
        tens = {k: v for k, v in hdr.items() if k != "__metadata__"}

        def has(key: str) -> bool:
            return key in tens

        def load(key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
            if key not in tens:
                raise KeyError(f"missing required safetensors key: {key}")
            arr = _read_sf_f32(f, data_base, tens[key], key)
            if expected_shape is not None and arr.shape != expected_shape:
                raise ValueError(f"{key}: shape {arr.shape} != expected {expected_shape}")
            return arr

        # Infer exact geometry from checkpoint tensor shapes
        fc_emb = load("mtp.fc_embedding.weight")
        if fc_emb.ndim != 2 or fc_emb.shape[0] != fc_emb.shape[1]:
            raise ValueError(f"mtp.fc_embedding.weight: expected square [N, N], got {fc_emb.shape}")
        N = int(fc_emb.shape[0])
        hnorm_shape = tuple(int(x) for x in tens["mtp.pre_fc_norm_hidden.weight"]["shape"])
        HC_DIM = hnorm_shape[0]
        if HC_DIM % N != 0:
            raise ValueError(f"HC_DIM ({HC_DIM}) is not a multiple of N ({N})")
        HC = HC_DIM // N
        LR = int(tens["mtp.hyper_connection_mixer.input_mix_weight_down.weight"]["shape"][0])
        gate_shape = tuple(int(x) for x in tens["mtp.layers.0.mlp.gate.weight"]["shape"])
        NE = gate_shape[0]
        shexp_shape = tuple(int(x) for x in tens["mtp.layers.0.mlp.shared_expert.gate_proj.weight"]["shape"])
        FF_SH = shexp_shape[0]
        down_exps_shape = tuple(int(x) for x in tens["mtp.layers.0.mlp.experts.down_proj"]["shape"])
        if down_exps_shape[0] != NE or down_exps_shape[1] != N:
            raise ValueError(f"down_proj shape {down_exps_shape} inconsistent with NE={NE}, N={N}")
        FF = down_exps_shape[2]
        HD = int(tens["mtp.layers.0.self_attn.q_norm.weight"]["shape"][0])
        Q_OUT = int(tens["mtp.layers.0.self_attn.q_proj.weight"]["shape"][0])
        KV_OUT = int(tens["mtp.layers.0.self_attn.k_proj.weight"]["shape"][0])
        NH = Q_OUT // (2 * HD)
        NKV = KV_OUT // HD

        out_dir.mkdir(parents=True, exist_ok=True)
        entries: list[tuple[str, str, int, int, bytes]] = []

        def add_norm(dst_name: str, sf_key: str, size: int) -> None:
            arr = load(sf_key, (size,)) + np.float32(norm_offset)
            entries.append((dst_name, "f32", 1, size, np.ascontiguousarray(arr, dtype=np.float32).tobytes()))

        def add_bf16(dst_name: str, sf_key: str, rows: int, cols: int) -> None:
            arr = load(sf_key, (rows, cols))
            entries.append((dst_name, "bf16", rows, cols, _to_bf16_bytes(arr)))

        def add_q8(dst_name: str, sf_key: str, rows: int, cols: int) -> None:
            if cols % 32 != 0:
                raise ValueError(f"{sf_key}: Q8_0 requires cols % 32 == 0, got {cols}")
            arr = load(sf_key, (rows, cols))
            entries.append((dst_name, "q8_0", rows, cols, quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), "Q8_0").tobytes()))

        L0 = "mtp.layers.0."
        add_norm("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", N)
        add_norm("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", HC_DIM)
        entries.append(("fc_embedding.weight", "q8_0", N, N, quants.quantize(np.ascontiguousarray(fc_emb, dtype=np.float32), "Q8_0").tobytes()))
        add_q8("fc_hidden.weight", "mtp.fc_hidden.weight", N, N)

        add_norm("attn_hyper_connection.hc_norm.weight", L0 + "attn_hyper_connection.hc_norm.weight", HC_DIM)
        add_bf16("attn_hyper_connection.input_mix_weight_down.weight", L0 + "attn_hyper_connection.input_mix_weight_down.weight", LR, HC_DIM)
        add_bf16("attn_hyper_connection.block_inject_weight.weight", L0 + "attn_hyper_connection.block_inject_weight.weight", HC, HC_DIM)
        add_bf16("attn_hyper_connection.input_mix_weight_up.weight", L0 + "attn_hyper_connection.input_mix_weight_up.weight", HC_DIM, LR)

        add_q8("self_attn.q_proj.weight", L0 + "self_attn.q_proj.weight", NH * 2 * HD, N)
        add_q8("self_attn.k_proj.weight", L0 + "self_attn.k_proj.weight", NKV * HD, N)
        add_q8("self_attn.v_proj.weight", L0 + "self_attn.v_proj.weight", NKV * HD, N)
        add_q8("self_attn.o_proj.weight", L0 + "self_attn.o_proj.weight", N, NH * HD)
        add_norm("self_attn.q_norm.weight", L0 + "self_attn.q_norm.weight", HD)
        add_norm("self_attn.k_norm.weight", L0 + "self_attn.k_norm.weight", HD)

        # Optional QSA indexer weights (present on Qwen4-35B-A3B MTP heads)
        if has(L0 + "self_attn.indexer.index_qk_proj.weight"):
            idx_rows = int(tens[L0 + "self_attn.indexer.index_qk_proj.weight"]["shape"][0])
            idx_dim = int(tens[L0 + "self_attn.indexer.q_layernorm.weight"]["shape"][0])
            add_q8("self_attn.indexer.index_qk_proj.weight", L0 + "self_attn.indexer.index_qk_proj.weight", idx_rows, N)
            add_norm("self_attn.indexer.q_layernorm.weight", L0 + "self_attn.indexer.q_layernorm.weight", idx_dim)
            add_norm("self_attn.indexer.k_layernorm.weight", L0 + "self_attn.indexer.k_layernorm.weight", idx_dim)

        add_norm("mlp_hyper_connection.hc_norm.weight", L0 + "mlp_hyper_connection.hc_norm.weight", HC_DIM)
        add_bf16("mlp_hyper_connection.input_mix_weight_down.weight", L0 + "mlp_hyper_connection.input_mix_weight_down.weight", LR, HC_DIM)
        add_bf16("mlp_hyper_connection.block_inject_weight.weight", L0 + "mlp_hyper_connection.block_inject_weight.weight", HC, HC_DIM)
        add_bf16("mlp_hyper_connection.input_mix_weight_up.weight", L0 + "mlp_hyper_connection.input_mix_weight_up.weight", HC_DIM, LR)

        add_bf16("mlp.gate.weight", L0 + "mlp.gate.weight", NE, N)
        add_bf16("mlp.shared_expert_gate.weight", L0 + "mlp.shared_expert_gate.weight", 1, N)
        add_q8("mlp.shared_expert.gate_proj.weight", L0 + "mlp.shared_expert.gate_proj.weight", FF_SH, N)
        add_q8("mlp.shared_expert.up_proj.weight", L0 + "mlp.shared_expert.up_proj.weight", FF_SH, N)
        add_q8("mlp.shared_expert.down_proj.weight", L0 + "mlp.shared_expert.down_proj.weight", N, FF_SH)

        add_norm("hyper_connection_mixer.hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", HC_DIM)
        add_bf16("hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, HC_DIM)
        add_bf16("hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", HC_DIM, LR)

        # Stable deterministic ordering by tensor name (matches mtp-q8-rt / codemtp-q8-rt)
        entries.sort(key=lambda e: e[0])

        dense_lines: list[str] = []
        off = 0
        with open(out_dir / "dense.bin", "wb") as df:
            for name, kind, rows, cols, raw in entries:
                pad = (-off) % 256
                if pad:
                    df.write(b"\0" * pad)
                    off += pad
                df.write(raw)
                dense_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
                off += len(raw)
        (out_dir / "dense.txt").write_text("\n".join(dense_lines) + "\n", encoding="utf-8")

        gu_type = d_type = _expert_type_id(experts_fmt)
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
        if N % gu_blk != 0 or FF % gu_blk != 0:
            raise ValueError(f"dims ({N}, {FF}) not divisible by {gu_enum.name} block {gu_blk}")
        gu_row = (N // gu_blk) * gu_bsz
        d_row = (FF // gu_blk) * gu_bsz
        blob_bytes = 2 * FF * gu_row + N * d_row

        gu_all = load(L0 + "mlp.experts.gate_up_proj", (NE, 2 * FF, N))
        dn_all = load(L0 + "mlp.experts.down_proj", (NE, N, FF))
        with open(out_dir / "experts.bin", "wb") as ef:
            for e in range(NE):
                ge = gu_all[e, :FF, :]
                ue = gu_all[e, FF:, :]
                de = dn_all[e]
                blob = (
                    _quant_matrix(ge, experts_fmt)
                    + _quant_matrix(ue, experts_fmt)
                    + _quant_matrix(de, experts_fmt)
                )
                if len(blob) != blob_bytes:
                    raise ValueError(f"expert {e}: blob size {len(blob)} != {blob_bytes}")
                ef.write(blob)

    (out_dir / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {gu_type}\n"
        f"d_type {d_type}\n"
        f"n_expert {NE}\n"
        f"n_embd {N}\n"
        f"n_ff {FF}\n"
        f"blob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )

    return {
        "trunk": -1,
        "dense_tensors": len(entries),
        "dense_bytes": off,
        "experts_bytes": NE * blob_bytes,
        "experts_desc": f"native {gu_enum.name}/{gu_enum.name}",
        "gu_type": gu_type,
        "d_type": d_type,
        "blob_bytes": blob_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", help="Qwen4 MTP sidecar GGUF or model shard 1 containing blk.<trunk>.*")
    src.add_argument("--safetensors", help="HuggingFace Qwen4 MTP safetensors checkpoint (e.g. CodeMTP mtp-coding-head.safetensors)")
    ap.add_argument("--out", required=True, help="Output runtime directory for --mtp")
    ap.add_argument(
        "--experts",
        choices=("native", "iq4_nl", "q4_0", "q8_0"),
        default="iq4_nl",
        help="Routed expert storage format for experts.bin (default: iq4_nl; use q8_0 for lossless HF safetensors)",
    )
    ap.add_argument(
        "--norm-offset",
        type=float,
        default=1.0,
        help="RMSNorm weight offset added for --safetensors inputs (default: 1.0 for Qwen4/Gemma zero-centered norms)",
    )
    a = ap.parse_args(argv)
    if a.safetensors:
        info = build_mtp_rt_from_safetensors(
            Path(a.safetensors),
            Path(a.out),
            experts_fmt=a.experts,
            norm_offset=a.norm_offset,
        )
        src_desc = Path(a.safetensors).name
    else:
        info = build_mtp_rt(Path(a.gguf), Path(a.out), experts_fmt=a.experts)
        src_desc = f"blk.{info['trunk']}"
    print(
        f"wrote {a.out}: {src_desc} -> experts.bin {info['experts_bytes']} B [{info['experts_desc']}], "
        f"dense.bin {info['dense_bytes']} B ({info['dense_tensors']} tensors)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
