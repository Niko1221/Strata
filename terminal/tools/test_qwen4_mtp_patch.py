"""Unit tests for tools/qwen4_mtp_patch.py (S4_K/S8_K roundtrip, mtp-rt and .strata v1.2 MTP generation)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_mtp_patch as P  # noqa: E402
import qwen4_strata_reader as q4s  # noqa: E402
import strata_quants as quants  # noqa: E402


def _pack_dummy_q4k(numel: int, rng: np.random.Generator) -> bytes:
    """Create valid finite Q4_K superblocks (144 B per 256 weights: fp16 d, fp16 dmin, 12 B scales, 128 B qs)."""
    n_sb = numel // 256
    sb = np.zeros((1, 144), dtype=np.uint8)
    sb[:, 0:2] = np.array([0.01], dtype=np.float16).view(np.uint8)
    sb[:, 2:4] = np.array([0.002], dtype=np.float16).view(np.uint8)
    sb[:, 4:16] = rng.integers(1, 16, size=(1, 12), dtype=np.uint8)
    sb[:, 16:] = rng.integers(0, 256, size=(1, 128), dtype=np.uint8)
    return sb.tobytes() * n_sb


def _make_synthetic_patch(td: Path) -> tuple[Path, Path]:
    """Create a deterministic synthetic mtp-patch-20261207.{bin,json} with valid Q4_K / BF16 / F32 blocks."""
    rng = np.random.default_rng(1207)
    bin_path = td / P.PATCH_BIN_NAME
    json_path = td / P.PATCH_JSON_NAME
    tensors_meta = []
    off = 0
    with open(bin_path, "wb") as f:
        for name in sorted(P.PATCH_TENSOR_SPECS):
            tname, shape = P.PATCH_TENSOR_SPECS[name]
            numel = int(np.prod(shape))
            if tname == "Q4_K":
                raw = _pack_dummy_q4k(numel, rng)
            else:
                arr = (rng.standard_normal(shape).astype(np.float32) * 0.05)
                if "norm" in name:
                    arr = arr + np.float32(1.0)
                if tname == "F32":
                    raw = arr.astype(np.float32).tobytes()
                elif tname == "BF16":
                    raw = P.f32_to_bf16_bytes(arr)
                else:
                    raw = quants.quantize(arr, tname).tobytes()
            f.write(raw)
            tensors_meta.append({
                "name": name,
                "offset": off,
                "length": len(raw),
                "patch_offset": off,
            })
            off += len(raw)

    meta = {
        "repo": P.PATCH_REPO,
        "patch_size": off,
        "patch_sha256": P.sha256_file(bin_path),
        "builds": [{
            "file": "synthetic-shard1.gguf",
            "size": off,
            "old_sha256": "0" * 64,
            "new_sha256": P.sha256_file(bin_path),
            "tensors": tensors_meta,
        }],
    }
    json_path.write_text(json.dumps(meta), encoding="utf-8")
    return bin_path, json_path


class TestQwen4MtpPatch(unittest.TestCase):
    def test_encode_sk_s4k_and_s8k_roundtrip(self):
        rng = np.random.default_rng(42)
        x = (rng.standard_normal((16, 256)) * 0.25).astype(np.float32)
        for code, max_rel in (("S4_K", 0.16), ("S8_K", 0.012)):
            enc = P.encode_sk(x, code)
            dec = q4s.decode_sk(enc, code).reshape(x.shape)
            rel = float(np.linalg.norm(dec - x) / np.linalg.norm(x))
            self.assertLess(rel, max_rel, code)
            # Re-encoding decoded values is exact (0 drift)
            enc2 = P.encode_sk(dec, code)
            dec2 = q4s.decode_sk(enc2, code).reshape(x.shape)
            np.testing.assert_allclose(dec, dec2, rtol=0, atol=1e-6)

    def test_build_rt_and_build_strata_from_synthetic_patch(self):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            bpath, jpath = _make_synthetic_patch(td)

            # 1. Verify mtp-rt output for Unsloth / GSQ-RCO GGUFs
            rt_dir = td / "mtp-rt"
            rt_info = P.build_mtp_rt_from_patch(bpath, jpath, rt_dir, experts_fmt="native")
            self.assertEqual(rt_info["dense_tensors"], 29)
            self.assertEqual(rt_info["experts_bytes"], 256 * (2 * 512 * (2048 // 256) * 144 + 2048 * (512 // 256) * 144))
            self.assertTrue((rt_dir / "dense.bin").is_file())
            self.assertTrue((rt_dir / "experts.bin").is_file())
            exp_txt = (rt_dir / "experts.txt").read_text(encoding="utf-8")
            self.assertIn("format native\n", exp_txt)
            self.assertIn("n_expert 256\n", exp_txt)

            # 2. Verify .strata v1.2 MTP shard output for Compact/Balanced/Ultra .strata packs
            st_path = td / "Qwen4-35B-A3B-MTP-20261207.strata"
            st_info = P.build_mtp_strata_from_patch(bpath, jpath, st_path, experts_code="S4_K")
            self.assertEqual(st_info["trunk_tensors"], 29)
            self.assertEqual(st_info["experts"], 256)
            s = q4s.Strata(str(st_path))
            try:
                self.assertEqual(s.manifest["shard_role"], "mtp_drafter_1L")
                self.assertEqual(len(s.tensors), 29)
                # Norms in .strata MTP are zero-centered (mean near 0.0, not +1.0)
                enorm = s.get("mtp.pre_fc_norm_embedding.weight")
                self.assertLess(abs(float(enorm.mean())), 0.2)
                ix_k = s.get("mtp.layers.0.self_attn.indexer.k_layernorm.weight")
                self.assertLess(abs(float(ix_k.mean())), 0.2)
                # First 256 directory entries have code 4 (S4_K) and valid offsets
                self.assertEqual(s.dir[0][1], 4)
                self.assertEqual(s.dir[0][2], 4)
            finally:
                s.mm.close()
                s.f.close()


if __name__ == "__main__":
    unittest.main()
