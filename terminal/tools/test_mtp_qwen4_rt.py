"""tools/test_mtp_qwen4_rt.py - regression test for tools/mtp_qwen4_rt.py."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType


def _write_q8(writer, name: str, shape: tuple[int, ...]) -> None:
    arr = np.zeros(shape, dtype=np.float32)
    q = gguf.quants.quantize(arr, Q.Q8_0)
    writer.add_tensor(name, q, raw_dtype=Q.Q8_0)


def _write_f32(writer, name: str, shape: tuple[int, ...]) -> None:
    writer.add_tensor(name, np.ones(shape, dtype=np.float32))


def _write_synthetic_sidecar(path: Path) -> None:
    n = 2048
    ff, ne, hc, lr, hc_dim, nh, nkv, hd, vocab = 32, 2, 4, 32, 64, 2, 1, 32, 128
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")

    _write_q8(w, "blk.40.nextn.eh_proj.weight", (n, 2 * n))
    _write_f32(w, "blk.40.nextn.enorm.weight", (n,))
    _write_f32(w, "blk.40.nextn.hnorm.weight", (hc_dim,))

    _write_q8(w, "blk.40.nextn.hc_head_down.weight", (lr, hc_dim))
    _write_q8(w, "blk.40.nextn.hc_head_up.weight", (hc_dim, lr))
    _write_f32(w, "blk.40.nextn.hc_head_norm.weight", (hc_dim,))

    for p in ("hc_attn", "hc_ffn"):
        _write_q8(w, f"blk.40.{p}_down_inject.weight", (lr + hc, hc_dim))
        _write_q8(w, f"blk.40.{p}_up.weight", (hc_dim, lr))
        _write_f32(w, f"blk.40.{p}_norm.weight", (hc_dim,))

    _write_q8(w, "blk.40.attn_q.weight", (nh * 2 * hd, n))
    _write_q8(w, "blk.40.attn_k.weight", (nkv * hd, n))
    _write_q8(w, "blk.40.attn_v.weight", (nkv * hd, n))
    _write_q8(w, "blk.40.attn_output.weight", (n, nh * hd))
    _write_f32(w, "blk.40.attn_q_norm.weight", (hd,))
    _write_f32(w, "blk.40.attn_k_norm.weight", (hd,))

    _write_q8(w, "blk.40.ffn_gate_shexp.weight", (ff, n))
    _write_q8(w, "blk.40.ffn_up_shexp.weight", (ff, n))
    _write_q8(w, "blk.40.ffn_down_shexp.weight", (n, ff))
    _write_f32(w, "blk.40.ffn_gate_inp.weight", (ne, n))
    _write_f32(w, "blk.40.ffn_gate_inp_shexp.weight", (n,))

    # Present in the published sidecar, but read by the engine from the main model.
    _write_q8(w, "token_embd.weight", (vocab, n))
    _write_q8(w, "output.weight", (vocab, n))

    _write_q8(w, "blk.40.ffn_gate_exps.weight", (ne, ff, n))
    _write_q8(w, "blk.40.ffn_up_exps.weight", (ne, ff, n))
    _write_q8(w, "blk.40.ffn_down_exps.weight", (ne, n, ff))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class MtpQwen4RtTest(unittest.TestCase):
    def test_omits_unused_token_embd_and_output_weights(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sidecar.gguf"
            out = Path(td) / "rt"
            _write_synthetic_sidecar(src)

            res = subprocess.run(
                [sys.executable, str(HERE / "mtp_qwen4_rt.py"), "--gguf", str(src), "--out", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            lines = [ln.split() for ln in (out / "dense.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
            names = [parts[0] for parts in lines]
            self.assertEqual(len(names), 26)
            self.assertNotIn("token_embd.weight", names)
            self.assertNotIn("output.weight", names)

            last_off, last_bytes = int(lines[-1][4]), int(lines[-1][5])
            self.assertEqual((out / "dense.bin").stat().st_size, last_off + last_bytes)

            exp_txt = (out / "experts.txt").read_text(encoding="utf-8")
            self.assertIn("format native\n", exp_txt)
            self.assertIn("n_expert 2\n", exp_txt)


if __name__ == "__main__":
    unittest.main()
