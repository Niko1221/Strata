"""bin/strata-prepare mtp-rt takes the draft layer's sizes from its tensors, not Flash-Next's 2560 / 640 / 512.

A model of another shape (Qwen4-35B-A3B: hidden 2048, expert width 512, 256 experts) once failed on the Flash-Next
constants, so its BF16 MTP head could not become runtime files.  A tiny fake checkpoint of yet another shape (hidden
128, width 64, 4 experts) goes through mtp_pack.py (Q8_0 and Q2_0 experts) and strata-prepare mtp-rt; the runtime
files must describe and hold that shape.  No GPU, no download.

    python -m unittest tools.test_mtp_rt_shapes
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(ROOT))
from strata_control import native_helpers  # noqa: E402
H, FF, NE = 128, 64, 4


def fake_fetch(d: Path) -> None:
    """What tools/mtp_fetch.py fetch writes: one raw BF16 file per tensor and mtp-manifest.json."""
    rng = np.random.default_rng(7)
    tensors = {
        "mtp.layers.0.mlp.experts.gate_up_proj": [NE, 2 * FF, H],
        "mtp.layers.0.mlp.experts.down_proj": [NE, H, FF],
        "mtp.layers.0.self_attn.q_proj.weight": [2 * H, H],
        "mtp.layers.0.mlp.gate.weight": [NE, H],
        "mtp.pre_fc_norm_embedding.weight": [H],
    }
    (d / "tensors").mkdir()
    manifest = []
    for name, shape in tensors.items():
        f32 = (rng.standard_normal(int(np.prod(shape))) * 0.05).astype(np.float32)
        bf16 = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        rel = f"tensors/{name}.bin"
        (d / rel).write_bytes(bf16)
        manifest.append({"name": name, "dtype": "BF16", "shape": shape, "file": rel, "bytes": len(bf16),
                         "sha256": hashlib.sha256(bf16).hexdigest()})
    (d / "mtp-manifest.json").write_text(json.dumps(manifest))


def run(*args: str) -> None:
    subprocess.run(list(args), check=True, capture_output=True, text=True, cwd=ROOT)


class MtpRtShapes(unittest.TestCase):
    def pack_and_rt(self, experts: str, d: Path) -> Path:
        gguf = d / f"mtp-{experts}.gguf"
        rt = d / f"rt-{experts}"
        run(sys.executable, str(TOOLS / "mtp_pack.py"), "--src", str(d), "--experts", experts, "--out", str(gguf))
        run(str(native_helpers.program("prepare")), "mtp-rt", "--gguf", str(gguf), "--out", str(rt))
        return rt

    def test_native_q8_0_experts_take_the_files_shape(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            fake_fetch(d)
            rt = self.pack_and_rt("q8_0", d)
            meta = dict(line.split(" ", 1) for line in (rt / "experts.txt").read_text().splitlines())
            self.assertEqual((meta["n_expert"], meta["n_embd"], meta["n_ff"]), (str(NE), str(H), str(FF)))
            blob = 2 * FF * (H // 32 * 34) + H * (FF // 32 * 34)      # [gate | up | down] rows, Q8_0 blocks
            self.assertEqual(int(meta["blob_bytes"]), blob)
            self.assertEqual((rt / "experts.bin").stat().st_size, NE * blob)
            self.assertIn("q_proj.weight", (rt / "dense.txt").read_text())

    def test_q2_0_experts_take_the_files_shape(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            fake_fetch(d)
            rt = self.pack_and_rt("q2_0", d)
            self.assertFalse((rt / "experts.txt").exists())          # the S2 layout carries no experts.txt
            self.assertEqual((rt / "experts.bin").stat().st_size, NE * 3 * (H * FF * 18 // 64))


if __name__ == "__main__":
    unittest.main()
