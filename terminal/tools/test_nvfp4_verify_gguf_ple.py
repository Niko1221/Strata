"""Tests for nvfp4_verify_gguf.py's PLE check: it reads the table types the engine reads (the FP8 table
ple_fp8_pack.py writes and the block types such as Q8_0), not only IQ4_NL, and still refuses a different table.
A tiny checkpoint and tiny GGUFs in a temporary folder - nothing is downloaded.

    python -m unittest terminal.tools.test_nvfp4_verify_gguf_ple
"""
from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch and safetensors are not installed here (the checkpoint is built with them)")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nvfp4_verify_gguf as V  # noqa: E402
from gguf import GGUFWriter, GGMLQuantizationType as Q, quants  # noqa: E402

ROWS, WIDTH, SCALE = 64, 160, 0.0002
NAME = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"


def checkpoint(folder: Path, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    fp8 = (torch.randn(ROWS, WIDTH, generator=g) * 100).to(torch.float8_e4m3fn)
    save_file({NAME: fp8, NAME.replace(".weight", ".weight_scale"): torch.tensor(SCALE, dtype=torch.bfloat16)},
              str(folder / "model.safetensors"))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        NAME: "model.safetensors", NAME.replace(".weight", ".weight_scale"): "model.safetensors"}}))
    return fp8


def ple_gguf(path: Path, fp8: torch.Tensor, kind: str) -> None:
    w = GGUFWriter(str(path), "ple")
    if kind == "fp8":
        w.add_string("strata.ple.format", "f8_e4m3")
        w.add_float32("strata.ple.scale", float(torch.tensor(SCALE, dtype=torch.bfloat16)))
        data = fp8.view(torch.int8).numpy()
        w.add_tensor("per_layer_token_embd.weight", data, raw_dtype=Q.I8)
    else:
        values = fp8.float().numpy() * SCALE
        w.add_tensor("per_layer_token_embd.weight", quants.quantize(values, Q.Q8_0), raw_dtype=Q.Q8_0)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


class PleCheck(unittest.TestCase):
    def run_check(self, kind: str, other_table: bool = False) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fp8 = checkpoint(d, 1)
            if other_table:
                other = d / "other"; other.mkdir(); fp8 = checkpoint(other, 2)
            ple_gguf(d / "ple.gguf", fp8, kind)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bad = V.check_ple(d, d / "ple.gguf", 16, random.Random(0))
            return bad, out.getvalue()

    def test_fp8_table_is_read_and_matches(self):
        bad, out = self.run_check("fp8")
        self.assertEqual(bad, 0, out)
        self.assertIn("cosine mean 1.0000", out)

    def test_block_type_table_is_read(self):
        bad, out = self.run_check("q8_0")
        self.assertEqual(bad, 0, out)

    def test_different_table_is_refused(self):
        bad, out = self.run_check("fp8", other_table=True)
        self.assertEqual(bad, 1, out)

    def _check_nvfp4x16_width(self, width: int) -> tuple[int, str]:
        assert width % 16 == 0
        n_groups = width // 16
        n_code_bytes = n_groups * 8
        row_bytes = n_groups * 9
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            g = torch.Generator().manual_seed(1)
            fp8 = (torch.randn(ROWS, width, generator=g) * 100).to(torch.float8_e4m3fn)
            save_file({NAME: fp8, NAME.replace(".weight", ".weight_scale"): torch.tensor(SCALE, dtype=torch.bfloat16)},
                      str(d / "model.safetensors"))
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                NAME: "model.safetensors", NAME.replace(".weight", ".weight_scale"): "model.safetensors"}}))
            values = fp8.float().numpy() * SCALE
            lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
            rows_u8 = np.zeros((ROWS, row_bytes), dtype=np.uint8)
            for r in range(ROWS):
                for b in range(n_groups):
                    blk = values[r, b * 16:(b + 1) * 16] / np.float32(SCALE)
                    sc = np.float32(np.max(np.abs(blk)) / 6.0) if np.max(np.abs(blk)) > 0 else np.float32(1.0)
                    sc_fp8 = torch.tensor(sc, dtype=torch.float8_e4m3fn)
                    sc_val = float(sc_fp8.float())
                    rows_u8[r, n_code_bytes + b] = int(sc_fp8.view(torch.uint8))
                    if sc_val > 0:
                        q = np.argmin(np.abs(blk[:, None] / sc_val - lut[None, :]), axis=1).astype(np.uint8)
                        rows_u8[r, b * 8:(b + 1) * 8] = q[0::2] | (q[1::2] << 4)
            w = GGUFWriter(str(d / "ple_nvfp4.gguf"), "ple")
            w.add_string("strata.ple.format", "nvfp4x16")
            w.add_float32("strata.ple.scale", float(torch.tensor(SCALE, dtype=torch.bfloat16)))
            w.add_tensor("per_layer_token_embd.weight", rows_u8.view(np.int8), raw_dtype=Q.I8)
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bad = V.check_ple(d, d / "ple_nvfp4.gguf", 16, random.Random(0))
            return bad, out.getvalue()

    def test_nvfp4x16_table_is_accepted(self):
        bad, out = self._check_nvfp4x16_width(160)
        self.assertEqual(bad, 0, out)

    def test_nvfp4x16_q4_lite_128_is_accepted(self):
        bad, out = self._check_nvfp4x16_width(128)
        self.assertEqual(bad, 0, out)

    def test_nvfp4x16_invalid_width_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fp8 = checkpoint(d, 1)
            del fp8
            bad_rows = np.zeros((ROWS, 73), dtype=np.uint8)
            w = GGUFWriter(str(d / "ple_bad.gguf"), "ple")
            w.add_string("strata.ple.format", "nvfp4x16")
            w.add_float32("strata.ple.scale", float(torch.tensor(SCALE, dtype=torch.bfloat16)))
            w.add_tensor("per_layer_token_embd.weight", bad_rows.view(np.int8), raw_dtype=Q.I8)
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            out = io.StringIO()
            with self.assertRaisesRegex(ValueError, "multiple of 9.*73"):
                with contextlib.redirect_stdout(out):
                    V.check_ple(d, d / "ple_bad.gguf", 16, random.Random(0))

    def test_infer_expert_grid_qwen4(self):
        class FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        T = {"blk.%d.ffn_gate_exps.weight" % i: FakeTensor([2048, 512, 256]) for i in range(40)}
        self.assertEqual(V._infer_expert_grid(T), (40, 256))

    def test_qwen4_moe_converter_registration(self):
        init_py = Path(__file__).resolve().parents[2] / "engine/third_party/strata-gguf-py/converter/conversion/__init__.py"
        text = init_py.read_text(encoding="utf-8")
        self.assertIn('"Qwen4MoeForCausalLM": "qwen4exp"', text)
        self.assertIn('"Qwen4MoeForConditionalGeneration": "qwen4exp"', text)


if __name__ == "__main__":
    unittest.main()
