"""Zero-PyTorch verification: load ds4_to_qwen4_ple_ridge.safetensors into Julietta 0.2.0 (CUDA)
and run Ridge PLE projection directly on RTX 5060 Ti."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import time

import julietta as jt
import numpy as np

ST_PATH = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\ds4_to_qwen4_ple_ridge.safetensors")


def load_safetensors_f32(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    with path.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        meta = hdr.pop("__metadata__", {})
        arrays: dict[str, np.ndarray] = {}
        for name, info in hdr.items():
            s, e = info["data_offsets"]
            fp.seek(data_start + s)
            raw = fp.read(e - s)
            shape = tuple(info["shape"])
            if info["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                arrays[name] = u32.view(np.float32).reshape(shape).copy()
            elif info["dtype"] == "F32":
                arrays[name] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        return meta, arrays


def main() -> int:
    meta, arrays = load_safetensors_f32(ST_PATH)
    dev = "cuda" if jt.cuda_available() else "cpu"
    w_np = arrays["ridge.weight"]  # (6144, 2048)
    b_np = arrays["ridge.bias"]    # (2048,)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((64, 6144), dtype=np.float32) * 0.1
    ref = x_np @ w_np + b_np

    x_jt = jt.tensor(x_np, device=dev)
    w_jt = jt.tensor(w_np, device=dev)
    b_jt = jt.tensor(b_np.reshape(1, 2048), device=dev)

    # Warmup + benchmark
    for _ in range(5):
        y_jt = x_jt @ w_jt + b_jt
    t0 = time.perf_counter()
    for _ in range(30):
        y_jt = x_jt @ w_jt + b_jt
    ms_per_tok = (time.perf_counter() - t0) * 1000.0 / (30 * 64)

    y_np = np.asarray(y_jt.cpu().numpy() if hasattr(y_jt, "cpu") else y_jt.tolist(), dtype=np.float32)
    max_abs_err = float(np.max(np.abs(y_np - ref)))
    assert max_abs_err < 1e-3, f"Julietta parity error too high: {max_abs_err}"

    print(
        f"JULIETTA_SAFETENSORS_OK ver={jt.__version__} dev={dev} tensors={len(arrays)} "
        f"kl_val={meta.get('kl_val')} max_abs_err={max_abs_err:.2e} "
        f"b64_ms_per_tok={ms_per_tok:.4f} ({1000.0/ms_per_tok:.0f} tok/s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
