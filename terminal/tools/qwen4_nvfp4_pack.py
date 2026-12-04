"""Pack Qwen4-35B-A3B ModelOpt NVFP4 experts for Strata's q4_lite engine.

The dense weights come from the Qwen4 GGUF trunk view written by qwen4_split_gguf.py,
made expert-free with nvfp4_local_pack.py slim. Only the routed experts are read from
the ModelOpt checkpoint. RadixArk uses plain E4M3 weight scales, not NVIDIA's CSF form.

    python terminal/tools/qwen4_nvfp4_pack.py pack \
        --model <RadixArk checkpoint> --dense-gguf <qwen4 trunk/dense GGUF> --out <pack>
    python terminal/tools/qwen4_nvfp4_pack.py verify \
        --model <RadixArk checkpoint> --pack <pack> [--samples 12]

No model is loaded and no GPU is used by either command.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import iq_pack
import nvfp4_local_pack as local

N_LAYERS = 40
N_EXPERT = 256
ROLES = ("gate", "up", "down")
GEO = {"gate": (2048, 512), "up": (2048, 512), "down": (512, 2048)}
NVFP4_TAIL = 16


def _plain_scale(ck: local.Checkpoint, name: str) -> np.ndarray:
    scales = np.asarray(ck.array(name, np.uint8))
    if (scales & 0x80).any():
        raise ValueError(f"{name}: an NVFP4 scale has its sign bit set")
    if ((scales & 0x7F) == 0x7F).any():
        raise ValueError(f"{name}: an NVFP4 scale is NaN")
    return scales


def experts_from_checkpoint(model, ck: local.Checkpoint):
    """Overlay a dense Qwen4 GGUF with virtual NVFP4 expert tensors from ModelOpt."""
    from _paths import gguf_lib

    Q = gguf_lib().GGMLQuantizationType
    src = next(iter(model.where.values()))[3]
    cache = {}
    base = "model.language_model.layers.%d.mlp.experts.%d.%s_proj."

    expected_shapes = {
        "gate_proj.weight": [512, 1024],
        "gate_proj.weight_scale": [512, 128],
        "up_proj.weight": [512, 1024],
        "up_proj.weight_scale": [512, 128],
        "down_proj.weight": [2048, 256],
        "down_proj.weight_scale": [2048, 32],
    }
    for name, expected in expected_shapes.items():
        source_name = f"model.language_model.layers.0.mlp.experts.0.{name}"
        actual = ck.shape(source_name)
        if actual != expected:
            raise ValueError(f"{source_name}: expected shape {expected}, got {actual}")

    def layer_role(layer, role):
        key = (layer, role)
        if key not in cache:
            cache.clear()
            rows = []
            for expert in range(N_EXPERT):
                prefix = base % (layer, expert, role)
                weights = np.asarray(ck.array(prefix + "weight", np.uint8))
                scales = _plain_scale(ck, prefix + "weight_scale")
                rows.append(local.nvfp4_blocks(weights, scales).reshape(-1))
            cache[key] = (np.stack(rows),)
        return cache[key]

    class MemoryGGUF(local._VGguf):
        pass

    mem = MemoryGGUF()
    for layer in range(N_LAYERS):
        for role, (width, rows) in GEO.items():
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            info = local._VTensor(
                name,
                [width, rows, N_EXPERT],
                Q.NVFP4.value,
                "NVFP4",
                N_EXPERT * rows * (width // 64) * 36,
            )
            model.where[name] = (local._VGguf(), info, None, src)
            for suffix, key in ((".scale", "weight_scale_2"), (".input_scale", "input_scale")):
                scale_name = f"blk.{layer}.ffn_{role}_exps{suffix}"
                source_names = [base % (layer, expert, role) + key for expert in range(N_EXPERT)]
                present = [name in ck for name in source_names]
                if key == "input_scale" and not any(present):
                    values = [np.float32(1.0)] * N_EXPERT
                else:
                    if not all(present):
                        raise ValueError(f"incomplete {key} tensors for layer {layer} {role}")
                    values = []
                    for source_name in source_names:
                        value = float(ck.array(source_name, np.float32).reshape(-1)[0])
                        if not np.isfinite(value) or (key == "weight_scale_2" and value <= 0):
                            raise ValueError(f"invalid scale {value} in {source_name}")
                        values.append(np.float32(value))
                raw = np.asarray(values, dtype=np.float32).view(np.uint8)
                scale_info = local._VTensor(scale_name, [N_EXPERT], Q.F32.value, "F32", N_EXPERT * 4)
                model.where[scale_name] = (mem, scale_info, raw, src)

    original_bytes = type(model).bytes

    def bytes_(name):
        if name.startswith("blk.") and "_exps." in name:
            if not name.endswith(".weight"):
                return model.where[name][2]
            layer = int(name.split(".")[1])
            role = name.split("ffn_")[1].split("_exps")[0]
            return layer_role(layer, role)[0].reshape(-1)
        return original_bytes(model, name)

    model.bytes = bytes_
    return model


def cmd_pack(args) -> int:
    ck = local.Checkpoint(args.model)
    original_model = iq_pack.Model

    class Model(original_model):
        def __init__(self, first):
            super().__init__(first)
            forbidden = [name for name in self.where if "_exps." in name or name.startswith("blk.40.")]
            if forbidden:
                raise ValueError(
                    "dense GGUF must be expert-free (run nvfp4_local_pack.py slim first); "
                    f"found {forbidden[0]}"
                )
            experts_from_checkpoint(self, ck)

    iq_pack.Model = Model
    sys.argv = [
        "iq_pack.py",
        "--gguf", str(args.dense_gguf),
        "--out", str(args.out),
        "--experts-bin",
        "--compat-bf16",
    ]
    return iq_pack.main()


def read_expert_table(pack: pathlib.Path):
    path = pack / "native_experts.txt"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        layer = int(fields[0])
        if len(fields) < 5:
            raise ValueError(f"unexpected native_experts row: {line}")
        rows[layer] = (int(fields[3]), int(fields[4]))
    if sorted(rows) != list(range(N_LAYERS)):
        raise ValueError(f"expected layers 0..{N_LAYERS - 1}, got {sorted(rows)}")
    return rows


def cmd_verify(args) -> int:
    if args.samples <= 0:
        raise ValueError("--samples must be at least 1")
    from _paths import gguf_lib

    gguf = gguf_lib()
    Q, quants = gguf.GGMLQuantizationType, gguf.quants
    ck = local.Checkpoint(args.model)
    pack = pathlib.Path(args.pack)
    table = read_expert_table(pack)
    experts_path = pack / "experts.bin"
    mm = np.memmap(experts_path, dtype=np.uint8, mode="r")
    expected_size = sum(blob * N_EXPERT for _, blob in table.values())
    if mm.size != expected_size:
        raise ValueError(f"experts.bin is {mm.size} bytes, expected {expected_size}")

    rng = np.random.default_rng(20261204)
    bad = 0
    role_offset = {}
    cursor = 0
    for role in ROLES:
        role_offset[role] = cursor
        width, rows = GEO[role]
        cursor += rows * (width // 64) * 36
    for sample in range(args.samples):
        layer = int(rng.integers(0, N_LAYERS))
        expert = int(rng.integers(0, N_EXPERT))
        for role_index, role in enumerate(ROLES):
            width, rows = GEO[role]
            role_bytes = rows * (width // 64) * 36
            offset, blob = table[layer]
            start = offset + expert * blob + role_offset[role]
            raw = np.ascontiguousarray(mm[start:start + role_bytes])
            got = quants.dequantize(raw, Q.NVFP4).reshape(rows, width).astype(np.float32)

            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj."
            weights = np.asarray(ck.array(prefix + "weight", np.uint8))
            scales = _plain_scale(ck, prefix + "weight_scale")
            scale2 = float(ck.array(prefix + "weight_scale_2", np.float32).reshape(-1)[0])
            ref = local.nvfp4_dequant(weights, scales, scale2)
            got *= np.float32(scale2)

            tail_start = offset + (expert + 1) * blob - NVFP4_TAIL
            tail = np.asarray(mm[tail_start:tail_start + NVFP4_TAIL]).view(np.float32)
            scale_ok = bool(tail[role_index] == np.float32(scale2) and tail[3] == 0)
            same = np.array_equal(
                (ref + np.float32(0)).view(np.uint32),
                (got.reshape(ref.shape) + np.float32(0)).view(np.uint32),
            )
            print(
                f"layer {layer:2d} expert {expert:3d} {role:4s} "
                f"weights {'bitwise OK' if same else 'DIFFER'} scale {'OK' if scale_ok else 'WRONG'}"
            )
            bad += (not same) + (not scale_ok)
        if (sample + 1) % 4 == 0:
            print(f"  checked {sample + 1}/{args.samples} experts", flush=True)
    print("RESULT:", "lossless" if bad == 0 else f"{bad} problems")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("--model", required=True)
    pack.add_argument("--dense-gguf", required=True)
    pack.add_argument("--out", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--model", required=True)
    verify.add_argument("--pack", required=True)
    verify.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    return {"pack": cmd_pack, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
