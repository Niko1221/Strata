"""Convert a local SafeConstellations decision into a Strata control vector."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from safe_constellations.memory_bank import MemoryBank  # noqa: E402
from safe_constellations.steering import SafeConstellationsSteerer  # noqa: E402


def control_root():
    if (HERE.parent.parent / "terminal/strata_control/steering.py").is_file():
        return HERE.parent.parent / "terminal"
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Strata/control"


def bind_control(root):
    if not (root / "strata_control/steering.py").is_file() or not (root / "tools/strata_gguf.py").is_file():
        raise ValueError("Specify the installed Control or source terminal directory with --control")
    sys.path[:0] = [str(root), str(root / "tools")]


def geometry(path):
    from gguf_reader import GGUFFile

    header = GGUFFile(path)
    data = header.metadata
    if data.get("general.architecture") != "qwen4exp" or data.get("qwen4exp.expert_count") != 256:
        raise ValueError("Expected a Qwen4-35B-A3B GGUF")
    layers = data["qwen4exp.block_count"] - data.get("qwen4exp.nextn_predict_layers", 0)
    width = data["qwen4exp.embedding_length"]
    if layers != 40 or width <= 0 or not any(t.name.startswith("blk.39.") for t in header.tensors):
        raise ValueError("The model must contain the 40 Qwen4 trunk layers")
    return layers, width


def checked(values, shape):
    if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError(f"Expected finite floating-point states of shape {shape}")
    return values.astype(np.float64, copy=False)


def select(samples, trajectory, shape, allowed, threshold=0.85):
    """Evaluate one trajectory. The allowlist and confidence apply only to this call."""
    from strata_control.steering import SteeringProfile, apply_steering_transform

    if not allowed or not all(isinstance(x, str) and x.strip() for x in allowed) or not 0.85 <= threshold <= 1:
        raise ValueError("Provide a nonempty task allowlist and a confidence threshold in [0.85, 1]")
    states = checked(trajectory, shape)
    tasks, labels = samples["task"], samples["behavior"]
    if tasks.ndim != 1 or tasks.dtype.kind != "U" or labels.shape != tasks.shape or labels.dtype.kind != "U":
        raise ValueError("Task and behavior must be matching arrays of Unicode strings")
    layers = checked(samples["layers"], (len(tasks), *shape))
    rows = (dict(task=str(t), behavior=str(b), layers=h) for t, b, h in zip(tasks, labels, layers))
    bank = MemoryBank.build(rows, min_samples=3)
    if not bank.tasks:
        return {"reason": "insufficient_samples"}, {}
    result = SafeConstellationsSteerer(bank, benign_tasks=allowed, tau=threshold).steer(states)
    report = {"task": result.task, "confidence": float(result.confidence)}
    directions = {}
    if result.should_steer and not result.fallback:
        for layer, adjusted in result.steered_layers:
            if layer == 0:  # The Strata CUDA control-vector reader starts at direction.1.
                continue
            delta = adjusted - states[layer]
            profile = SteeringProfile(mode="add", vector=delta.tolist(), strength=float(np.linalg.norm(delta)),
                                      layer_indices=[layer], hidden_dim=shape[1], model_family="qwen4exp")
            actual = apply_steering_transform(states[layer].tolist(), profile, "qwen4exp")
            if not np.allclose(actual, adjusted) or not np.isfinite(delta).all():
                raise ValueError("Incompatible Strata steering transform")
            if np.any(delta.astype(np.float32)):
                directions[layer] = delta.astype(np.float32)
    return report, directions


def export(path, directions):
    """Write only a new GGUF sidecar. Failure and fallback leave all existing files alone."""
    from gguf_reader import GGUFFile
    from strata_gguf import GGUFWriter

    if not directions:
        return
    if path.suffix.lower() != ".gguf" or path.exists():
        raise ValueError("Choose a new .gguf output path")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "control.gguf"
        writer = GGUFWriter(stage, arch="controlvector")
        try:
            writer.add_string("controlvector.model_hint", "qwen4exp")
            for index, vector in sorted(directions.items()):
                writer.add_tensor(f"direction.{index}", vector)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        check = GGUFFile(stage)
        expected = {f"direction.{i}": len(v) for i, v in directions.items()}
        if {t.name: t.elements for t in check.tensors if t.type_id == 0} != expected:
            raise ValueError("Failed to verify control-vector tensors")
        os.link(stage, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=control_root())
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--allow-task", action="append", required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--out", type=Path, help="New GGUF sidecar. Omit for a dry run.")
    args = parser.parse_args()
    bind_control(args.control.resolve())
    shape = geometry(args.model)
    with np.load(args.samples, allow_pickle=False) as samples:
        report, directions = select(samples, np.load(args.trajectory, allow_pickle=False),
                                    shape, args.allow_task, args.threshold)
    if args.out:
        export(args.out, directions)
    print(json.dumps({**report, "layers": sorted(directions), "written": bool(directions and args.out)}, allow_nan=False))


if __name__ == "__main__":
    main()
