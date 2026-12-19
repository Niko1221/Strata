#!/usr/bin/env python3
"""Adversarial unit tests for Cayley-Transform RoPE Alignment + KL->0 Distillation + GGUF v3 Export."""

import os
import struct
import tempfile
import unittest
import numpy as np

from cayley_rope_julietta_distill import (
    rope_relative_phase_cayley_2x2,
    woodbury_cayley_apply_np,
    woodbury_cayley_matrix_np,
    export_gguf_v3,
    export_safetensors,
    distill_cayley_kl_zero,
)


class TestCayleyRoPEDistill(unittest.TestCase):
    def test_2x2_rope_cayley_strict_orthogonality(self) -> None:
        R = rope_relative_phase_cayley_2x2(
            dim=64, theta_src=10000.0, theta_dst=1000000.0, pos_ref=17.0,
            src_interleaved=True, dst_interleaved=False,
        ).astype(np.float64)
        err = np.max(np.abs(R.T @ R - np.eye(64)))
        det = np.linalg.det(R)
        self.assertLess(err, 1e-6)
        self.assertAlmostEqual(abs(det), 1.0, places=5)

    def test_woodbury_cayley_matches_dense_and_so_d(self) -> None:
        rng = np.random.default_rng(42)
        d, r, n = 128, 16, 32
        U = rng.standard_normal((d, r)) * 0.2
        V = rng.standard_normal((d, r)) * 0.2
        A = U @ V.T - V @ U.T
        self.assertLess(np.max(np.abs(A + A.T)), 1e-12)

        I = np.eye(d)
        Q_dense = (I - A) @ np.linalg.inv(I + A)
        Q_wood = woodbury_cayley_matrix_np(U, V)
        self.assertLess(np.max(np.abs(Q_dense - Q_wood)), 1e-11)
        self.assertLess(np.max(np.abs(Q_wood.T @ Q_wood - I)), 1e-11)
        self.assertAlmostEqual(np.linalg.det(Q_wood), 1.0, places=10)

        x = rng.standard_normal((n, d))
        y_apply = woodbury_cayley_apply_np(x, U, V)
        y_mat = x @ Q_wood.T
        self.assertLess(np.max(np.abs(y_apply - y_mat)), 1e-11)
        self.assertLess(np.max(np.abs(np.linalg.norm(y_apply, axis=1) - np.linalg.norm(x, axis=1))), 1e-11)

    def test_gguf_v3_and_safetensors_export_alignment(self) -> None:
        rng = np.random.default_rng(7)
        tensors = {
            "ridge.weight_fused_cayley": rng.standard_normal((32, 16)).astype(np.float32),
            "ridge.bias_fused_cayley": rng.standard_normal((16,)).astype(np.float32),
            "cayley.U": rng.standard_normal((16, 4)).astype(np.float32),
        }
        meta = {"general.architecture": "strata_ds4_to_qwen4_cayley_rope", "engram.cayley_rank": 4, "engram.final_val_kl": 0.0001}
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "test.gguf")
            sp = os.path.join(td, "test.safetensors")
            gsz = export_gguf_v3(gp, tensors, meta)
            ssz = export_safetensors(sp, tensors, {k: str(v) for k, v in meta.items()})
            self.assertGreater(gsz, 0)
            self.assertGreater(ssz, 0)
            with open(gp, "rb") as f:
                hdr = f.read(24)
            self.assertEqual(hdr[:4], b"GGUF")
            ver, nt, nkv = struct.unpack("<IQQ", hdr[4:24])
            self.assertEqual((ver, nt, nkv), (3, 3, 3))

    def test_freeze_ridge_cpu_distill_and_fused_parity(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in sandbox")
        rng = np.random.default_rng(123)
        X = rng.standard_normal((160, 48)).astype(np.float32)
        W_true = rng.standard_normal((48, 32)).astype(np.float32) * 0.2
        Y = np.tanh(X @ W_true) + 0.05 * rng.standard_normal((160, 32)).astype(np.float32)
        tensors, rep = distill_cayley_kl_zero(
            X[:128], Y[:128], X[128:], Y[128:],
            cayley_rank=8, mlp_hidden=32, max_epochs=8, batch_size=64,
            device_str="cpu", freeze_ridge=True, verbose=False,
        )
        self.assertLess(rep["cayley_ortho_max_err"], 1e-5)
        self.assertLess(rep["fused_parity_max_err"], 1e-4)
        self.assertLessEqual(rep["final_val_kl"], rep["init_val_kl"] + 1e-6)
        self.assertEqual(tensors["ridge.weight_fused_cayley"].shape, (48, 32))


if __name__ == "__main__":
    unittest.main()
