"""tools/qwen4_mtp_strata_rt.py - runtime pack for Qwen4-35B-A3B-MTP.strata on CUDA / HIP / SYCL main engine.

Converts `Qwen4-35B-A3B-MTP.strata` into the `<D>/mtp/rt/` directory read by `MtpDrafter::load`
(`engine/src/core/mtp.cpp`):
  * `dense.bin` + `dense.txt` (256-byte aligned dense weights: Q8_0 projections, BF16 mixers/router/gate,
    F32 RMSNorm weights with `+1.0` applied to the zero-centered weights stored in MTP.strata).
  * `experts.txt` referencing `format q4s` and `strata_file <abs path>` directly so zero duplicate
    `experts.bin` (~240 MB) is written on disk — `MtpDrafter::load` reads Section 3 & 4 straight
    from the `.strata` file.

Usage:
    python terminal/tools/qwen4_mtp_strata_rt.py \
        --strata Qwen4-35B-A3B-MTP.strata \
        --out    <D>/mtp/rt \
        [--manifest manifest.json] [--gguf-py DIR]
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _bf16_bytes(arr_f32: np.ndarray) -> bytes:
    """Round float32 array to BF16 (round-to-nearest-even) and return raw little-endian bytes."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("non-finite values in BF16 conversion")
    u = a.view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16).tobytes()


def _q8_0_bytes(arr_f32: np.ndarray, quants_mod) -> bytes:
    """Quantize a 2-D float32 matrix [rows, cols] (cols % 32 == 0) to GGML Q8_0 raw bytes."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] % 32 != 0:
        raise ValueError(f"Q8_0 requires 2-D [rows, cols] with cols % 32 == 0, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("non-finite values in Q8_0 conversion")
    return quants_mod.quantize(a, "Q8_0").tobytes()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def _strata_file_value(
    strata_path: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    relative: bool = False,
    relative_base: str | os.PathLike | None = None,
) -> str:
    """Path recorded in `experts.txt` (`strata_file`): relative POSIX path when requested and on the same drive (#13252), else absolute."""
    abs_strata = os.path.abspath(str(strata_path))
    if not relative:
        return abs_strata
    base = os.path.abspath(str(relative_base if relative_base is not None else out_dir))
    try:
        return os.path.relpath(abs_strata, base).replace("\\", "/")
    except ValueError:
        return abs_strata


def build_mtp_strata_rt(
    strata_path: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    manifest_path: str | os.PathLike | None = None,
    norm_offset: float = 1.0,
    relative: bool = False,
    relative_base: str | os.PathLike | None = None,
) -> dict:
    """Convert `Qwen4-35B-A3B-MTP.strata` into `<out_dir>/{dense.bin, dense.txt, experts.txt}`.

    MTP.strata trunk weights are plain BF16/F32 (un-rotated; no FWHT on dense weights), and all 1-D
    RMSNorm weights are stored zero-centered (applied as `1 + w` in `q4_mtp.cu` / `q4_glue.cu`),
    whereas `engine/src/core/mtp.cpp` multiplies by `w` directly; `norm_offset=1.0` adds `+1.0`.
    Routed experts stay in Section 3/4 of `strata_path` (`sxd_off = -1`) and are referenced via
    `experts.txt` (`format q4s`).
    """
    import qwen4_strata_reader as q4s
    import strata_quants as quants

    strata_abs = os.path.abspath(str(strata_path))
    prev_manifest = os.environ.get("Q4S_MANIFEST")
    if manifest_path is not None:
        os.environ["Q4S_MANIFEST"] = str(manifest_path)
    try:
        S = q4s.Strata(strata_abs)
    finally:
        if manifest_path is not None:
            if prev_manifest is None:
                os.environ.pop("Q4S_MANIFEST", None)
            else:
                os.environ["Q4S_MANIFEST"] = prev_manifest

    try:
        tens = S.tensors

        def has(key: str) -> bool:
            return key in tens

        def load(key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
            if key not in tens:
                raise KeyError(f"missing required MTP.strata tensor: {key}")
            arr = np.asarray(S.get(key), dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError(f"{key}: non-finite values detected")
            if expected_shape is not None:
                if arr.shape != expected_shape:
                    if arr.size == int(np.prod(expected_shape)):
                        arr = arr.reshape(expected_shape)
                    else:
                        raise ValueError(f"{key}: shape {arr.shape} != expected {expected_shape}")
            return arr

        # Infer exact geometry from MTP.strata trunk tensors + manifest
        L0 = "mtp.layers.0."
        fc_emb = load("mtp.fc_embedding.weight")
        if fc_emb.ndim != 2 or fc_emb.shape[0] != fc_emb.shape[1]:
            raise ValueError(f"mtp.fc_embedding.weight: expected square [N, N], got {fc_emb.shape}")
        N = int(fc_emb.shape[0])
        hnorm_shape = tuple(int(x) for x in tens["mtp.pre_fc_norm_hidden.weight"]["shape"])
        HC_DIM = int(np.prod(hnorm_shape))
        if HC_DIM % N != 0:
            raise ValueError(f"HC_DIM ({HC_DIM}) is not a multiple of N ({N})")
        HC = HC_DIM // N
        LR = int(tens["mtp.hyper_connection_mixer.input_mix_weight_down.weight"]["shape"][0])
        NE = int(tens[L0 + "mlp.gate.weight"]["shape"][0])
        FF_SH = int(tens[L0 + "mlp.shared_expert.gate_proj.weight"]["shape"][0])
        HD = int(tens[L0 + "self_attn.q_norm.weight"]["shape"][0])
        Q_OUT = int(tens[L0 + "self_attn.q_proj.weight"]["shape"][0])
        KV_OUT = int(tens[L0 + "self_attn.k_proj.weight"]["shape"][0])
        NH = Q_OUT // (2 * HD)
        NKV = KV_OUT // HD

        cfg = S.manifest.get("config") or S.manifest.get("model_config") or {}
        FF = int(cfg.get("moe_intermediate_size") or S.manifest.get("n_ff") or FF_SH)

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        entries: list[tuple[str, str, int, int, bytes]] = []

        def add_norm(dst_name: str, src_key: str, size: int) -> None:
            arr = load(src_key, (size,)) + np.float32(norm_offset)
            entries.append((dst_name, "f32", 1, size, np.ascontiguousarray(arr, dtype=np.float32).tobytes()))

        def add_bf16(dst_name: str, src_key: str, rows: int, cols: int) -> None:
            arr = load(src_key, (rows, cols))
            entries.append((dst_name, "bf16", rows, cols, _bf16_bytes(arr)))

        def add_q8(dst_name: str, src_key: str, rows: int, cols: int) -> None:
            arr = load(src_key, (rows, cols))
            entries.append((dst_name, "q8_0", rows, cols, _q8_0_bytes(arr, quants)))

        # Input norms + fc_embedding / fc_hidden
        add_norm("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", N)
        add_norm("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", HC_DIM)
        entries.append(("fc_embedding.weight", "q8_0", N, N, _q8_0_bytes(fc_emb, quants)))
        add_q8("fc_hidden.weight", "mtp.fc_hidden.weight", N, N)

        # Attention hyper-connection + QSA projections/norms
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

        # MLP hyper-connection + router + shared expert
        add_norm("mlp_hyper_connection.hc_norm.weight", L0 + "mlp_hyper_connection.hc_norm.weight", HC_DIM)
        add_bf16("mlp_hyper_connection.input_mix_weight_down.weight", L0 + "mlp_hyper_connection.input_mix_weight_down.weight", LR, HC_DIM)
        add_bf16("mlp_hyper_connection.block_inject_weight.weight", L0 + "mlp_hyper_connection.block_inject_weight.weight", HC, HC_DIM)
        add_bf16("mlp_hyper_connection.input_mix_weight_up.weight", L0 + "mlp_hyper_connection.input_mix_weight_up.weight", HC_DIM, LR)

        add_bf16("mlp.gate.weight", L0 + "mlp.gate.weight", NE, N)
        add_bf16("mlp.shared_expert_gate.weight", L0 + "mlp.shared_expert_gate.weight", 1, N)
        add_q8("mlp.shared_expert.gate_proj.weight", L0 + "mlp.shared_expert.gate_proj.weight", FF_SH, N)
        add_q8("mlp.shared_expert.up_proj.weight", L0 + "mlp.shared_expert.up_proj.weight", FF_SH, N)
        add_q8("mlp.shared_expert.down_proj.weight", L0 + "mlp.shared_expert.down_proj.weight", N, FF_SH)

        # Final hyper-connection mixer before LM head
        add_norm("hyper_connection_mixer.hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", HC_DIM)
        add_bf16("hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, HC_DIM)
        add_bf16("hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", HC_DIM, LR)

        # Deterministic sorted tensor ordering (matches qwen4_mtp_rt.py)
        entries.sort(key=lambda e: e[0])

        dense_buf = bytearray()
        dense_lines: list[str] = []
        off = 0
        for name, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            if pad:
                dense_buf.extend(b"\0" * pad)
                off += pad
            dense_buf.extend(raw)
            dense_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

        _atomic_write_bytes(out / "dense.bin", bytes(dense_buf))
        _atomic_write_text(out / "dense.txt", "\n".join(dense_lines) + "\n")

        # Routed experts live in Section 3/4 of MTP.strata: zero experts.bin duplication on disk
        strata_entry = _strata_file_value(strata_abs, out, relative=relative, relative_base=relative_base)
        experts_txt = (
            f"format q4s\n"
            f"n_expert {NE}\n"
            f"n_embd {N}\n"
            f"n_ff {FF}\n"
            f"strata_file {strata_entry}\n"
        )
        _atomic_write_text(out / "experts.txt", experts_txt)

        return {
            "dense_tensors": len(entries),
            "dense_bytes": off,
            "n_expert": NE,
            "n_embd": N,
            "n_ff": FF,
            "strata_file": strata_entry,
        }
    finally:
        if getattr(S, "mm", None) is not None:
            S.mm.close()
        if getattr(S, "f", None) is not None:
            S.f.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strata", required=True, help="Path to Qwen4-35B-A3B-MTP.strata")
    ap.add_argument("--out", required=True, help="Output runtime directory for --mtp (e.g. <D>/mtp/rt)")
    ap.add_argument("--manifest", help="Optional manifest JSON (when zstandard is not installed)")
    ap.add_argument("--gguf-py", help="Optional gguf-py directory")
    ap.add_argument(
        "--norm-offset",
        type=float,
        default=1.0,
        help="RMSNorm weight offset added to zero-centered MTP.strata norms (default: 1.0)",
    )
    ap.add_argument(
        "--relative-experts",
        action="store_true",
        help="store strata_file relative to the runtime directory (portable across Windows/WSL bind mounts, #13252)",
    )
    ap.add_argument(
        "--relative-base",
        default=None,
        help="base directory for --relative-experts when writing into a staging folder (default: --out)",
    )
    a = ap.parse_args(argv)
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    info = build_mtp_strata_rt(
        a.strata,
        a.out,
        manifest_path=a.manifest,
        norm_offset=a.norm_offset,
        relative=a.relative_experts,
        relative_base=a.relative_base,
    )
    print(
        f"wrote {a.out}: dense.bin {info['dense_bytes']} B ({info['dense_tensors']} tensors), "
        f"experts.txt format=q4s -> {info['strata_file']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
