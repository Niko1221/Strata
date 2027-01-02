"""Unit tests for tools/qwen4_mtp_strata_rt.py and tools/qwen4_strata_pack_fix.py (--q4s v6 vs Mac byte-identical)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import qwen4_mtp_strata_rt as mtp_strata_rt  # noqa: E402
import qwen4_strata_pack_fix as pack_fix  # noqa: E402
import strata_quants as quants  # noqa: E402


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def _write_synthetic_strata(
    out_path: Path,
    *,
    manifest_out: Path | None = None,
    trunk_tensors: dict[str, tuple[str, np.ndarray]] | None = None,
    n_layers: int = 1,
    n_expert: int = 8,
    codes_fn=None,
    pad_section3_to_16k: bool = True,
    extra_manifest: dict | None = None,
) -> Path:
    """Write a minimal valid .strata v1.1/v1.2 file (16 KiB layout, Section 0..5)."""
    PAGE = 16384
    trunk_tensors = trunk_tensors or {}
    # Section 1: trunk tensor payloads
    s1_buf = bytearray()
    manifest_tensors = []
    for name, (fmt, arr) in trunk_tensors.items():
        pad = (-len(s1_buf)) % 64
        if pad:
            s1_buf.extend(b"\0" * pad)
        off = len(s1_buf)
        if fmt == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif fmt == "BF16":
            raw = _f32_to_bf16_u16(arr).tobytes()
        else:
            raise ValueError(fmt)
        s1_buf.extend(raw)
        manifest_tensors.append({"name": name, "format": fmt, "shape": list(arr.shape), "offset": off, "bytes": len(raw)})

    # Section 3: 32-byte expert directory entries
    s3_buf = bytearray()
    s4_buf = bytearray()
    for l in range(n_layers):
        for e in range(n_expert):
            gu_code, dn_code, dn_off, body_bytes = codes_fn(l, e) if codes_fn else (7, 3, 2048, 4096)
            body_off = len(s4_buf)
            s4_buf.extend(b"\0" * 64)
            s3_buf.extend(struct.pack("<HBBHHQIIII", e, gu_code, dn_code, 0, 0, body_off, body_bytes, dn_off, 0, 0))
    if pad_section3_to_16k:
        pad3 = (-len(s3_buf)) % PAGE
        if pad3:
            s3_buf.extend(b"\0" * pad3)

    manifest = {
        "tier": "compact",
        "trunk_tensors": manifest_tensors,
        **(extra_manifest or {}),
    }
    man_json = json.dumps(manifest).encode("utf-8")
    if manifest_out is not None:
        manifest_out.write_bytes(man_json)
    try:
        import zstandard
        s0_bytes = zstandard.ZstdCompressor().compress(man_json)
    except ImportError:
        s0_bytes = man_json

    def align(n: int) -> int:
        return ((n + PAGE - 1) // PAGE) * PAGE

    # Layout sections after 16 KiB header: S1, S2 (empty), S3, S4, S5 (empty), S0 (manifest at end)
    off = PAGE
    s1_off = off
    off = align(s1_off + max(len(s1_buf), 1))
    s3_off = off
    off = align(s3_off + max(len(s3_buf), 1))
    s4_off = off
    off = align(s4_off + max(len(s4_buf), 1))
    s0_off = off
    total = s0_off + len(s0_bytes)

    secs = [
        (s0_off, len(s0_bytes)),  # S0 manifest
        (s1_off, len(s1_buf)),    # S1 trunk
        (0, 0),                   # S2
        (s3_off, len(s3_buf)),    # S3 expert dir
        (s4_off, len(s4_buf)),    # S4 expert bodies
        (0, 0),                   # S5
    ]

    hdr = bytearray(PAGE)
    hdr[0:8] = b"STRATA\x00\x01"
    struct.pack_into("<IHH", hdr, 8, 0, 0, len(secs))
    # 16 KiB layout: 0x10..0x1f is small (< 4096), table starts at 0x20
    struct.pack_into("<Q", hdr, 0x10, 0)
    for sid, (fo, bl) in enumerate(secs):
        struct.pack_into("<QQ32sIIQ", hdr, 0x20 + sid * 64, fo, bl, b"\0" * 32, sid, 0, 0)

    blob = bytearray(total)
    blob[0:PAGE] = hdr
    blob[s1_off:s1_off + len(s1_buf)] = s1_buf
    blob[s3_off:s3_off + len(s3_buf)] = s3_buf
    blob[s4_off:s4_off + len(s4_buf)] = s4_buf
    blob[s0_off:s0_off + len(s0_bytes)] = s0_bytes
    out_path.write_bytes(bytes(blob))
    return out_path


class TestMtpStrataRt(unittest.TestCase):
    def test_build_mtp_strata_rt_matches_mtp_cpp_contract(self):
        rng = np.random.default_rng(42)
        N, HC, LR = 64, 2, 8
        HC_DIM = HC * N
        NH, NKV, HD = 2, 1, 32
        NE, FF_SH, FF = 8, 32, 32
        IX_ROWS, IX_DIM = 32, 16
        L0 = "mtp.layers.0."

        def rmat(rows, cols):
            return (rng.standard_normal((rows, cols)) * 0.2).astype(np.float32)

        def rvec(n):
            return (rng.standard_normal((n,)) * 0.1).astype(np.float32)

        trunk = {
            "mtp.pre_fc_norm_embedding.weight": ("F32", rvec(N)),
            "mtp.pre_fc_norm_hidden.weight": ("F32", rvec(HC_DIM)),
            "mtp.fc_embedding.weight": ("BF16", rmat(N, N)),
            "mtp.fc_hidden.weight": ("BF16", rmat(N, N)),
            L0 + "attn_hyper_connection.hc_norm.weight": ("F32", rvec(HC_DIM)),
            L0 + "attn_hyper_connection.input_mix_weight_down.weight": ("BF16", rmat(LR, HC_DIM)),
            L0 + "attn_hyper_connection.block_inject_weight.weight": ("BF16", rmat(HC, HC_DIM)),
            L0 + "attn_hyper_connection.input_mix_weight_up.weight": ("BF16", rmat(HC_DIM, LR)),
            L0 + "self_attn.q_proj.weight": ("BF16", rmat(NH * 2 * HD, N)),
            L0 + "self_attn.k_proj.weight": ("BF16", rmat(NKV * HD, N)),
            L0 + "self_attn.v_proj.weight": ("BF16", rmat(NKV * HD, N)),
            L0 + "self_attn.o_proj.weight": ("BF16", rmat(N, NH * HD)),
            L0 + "self_attn.q_norm.weight": ("F32", rvec(HD)),
            L0 + "self_attn.k_norm.weight": ("F32", rvec(HD)),
            L0 + "self_attn.indexer.index_qk_proj.weight": ("BF16", rmat(IX_ROWS, N)),
            L0 + "self_attn.indexer.q_layernorm.weight": ("BF16", rvec(IX_DIM)),
            L0 + "self_attn.indexer.k_layernorm.weight": ("BF16", rvec(IX_DIM)),
            L0 + "mlp_hyper_connection.hc_norm.weight": ("F32", rvec(HC_DIM)),
            L0 + "mlp_hyper_connection.input_mix_weight_down.weight": ("BF16", rmat(LR, HC_DIM)),
            L0 + "mlp_hyper_connection.block_inject_weight.weight": ("BF16", rmat(HC, HC_DIM)),
            L0 + "mlp_hyper_connection.input_mix_weight_up.weight": ("BF16", rmat(HC_DIM, LR)),
            L0 + "mlp.gate.weight": ("BF16", rmat(NE, N)),
            L0 + "mlp.shared_expert_gate.weight": ("BF16", rvec(N)),  # 1-D vector reshaped cleanly to (1, N)
            L0 + "mlp.shared_expert.gate_proj.weight": ("BF16", rmat(FF_SH, N)),
            L0 + "mlp.shared_expert.up_proj.weight": ("BF16", rmat(FF_SH, N)),
            L0 + "mlp.shared_expert.down_proj.weight": ("BF16", rmat(N, FF_SH)),
            "mtp.hyper_connection_mixer.hc_norm.weight": ("F32", rvec(HC_DIM)),
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": ("BF16", rmat(LR, HC_DIM)),
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight": ("BF16", rmat(HC_DIM, LR)),
        }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            strata_path = tdp / "Qwen4-35B-A3B-MTP.strata"
            manifest_path = tdp / "manifest.json"
            out_dir = tdp / "mtp" / "rt"
            _write_synthetic_strata(
                strata_path,
                manifest_out=manifest_path,
                trunk_tensors=trunk,
                n_layers=1,
                n_expert=NE,
                extra_manifest={"shard_role": "mtp", "config": {"moe_intermediate_size": FF}},
            )

            info = mtp_strata_rt.build_mtp_strata_rt(strata_path, out_dir, manifest_path=manifest_path)
            self.assertEqual(info["dense_tensors"], 29)
            self.assertEqual((info["n_expert"], info["n_embd"], info["n_ff"]), (NE, N, FF))
            self.assertEqual(info["strata_file"], os.path.abspath(str(strata_path)))

            # Zero 240 MB experts.bin duplication on disk
            self.assertFalse((out_dir / "experts.bin").exists())
            self.assertTrue((out_dir / "dense.bin").is_file())
            self.assertTrue((out_dir / "dense.txt").is_file())
            self.assertTrue((out_dir / "experts.txt").is_file())

            # Check experts.txt exact keys & values
            exp_lines = (out_dir / "experts.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                exp_lines,
                [
                    "format q4s",
                    f"n_expert {NE}",
                    f"n_embd {N}",
                    f"n_ff {FF}",
                    f"strata_file {os.path.abspath(str(strata_path))}",
                ],
            )

            # Parse dense.txt and verify all MtpDrafter::load required Q8_0 tensors, alignments, and +1.0 norms
            dense_blob = (out_dir / "dense.bin").read_bytes()
            parsed = {}
            for line in (out_dir / "dense.txt").read_text(encoding="utf-8").splitlines():
                name, kind, rows, cols, off, nbytes = line.split()
                off_i, nb_i = int(off), int(nbytes)
                self.assertEqual(off_i % 256, 0, f"{name} not 256-byte aligned")
                self.assertLessEqual(off_i + nb_i, len(dense_blob))
                parsed[name] = (kind, int(rows), int(cols), dense_blob[off_i:off_i + nb_i])

            required_q8 = [
                "fc_embedding.weight",
                "fc_hidden.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj.weight",
            ]
            for name in required_q8:
                self.assertIn(name, parsed)
                kind, rows, cols, raw = parsed[name]
                self.assertEqual(kind, "q8_0", name)
                self.assertEqual(len(raw), rows * (cols // 32) * 34, name)

            # Verify Q8_0 dequantization accuracy on fc_embedding.weight
            kind, rows, cols, raw = parsed["fc_embedding.weight"]
            got = quants.dequantize(np.frombuffer(raw, dtype=np.uint8), "Q8_0").reshape(rows, cols)
            ref = (_f32_to_bf16_u16(trunk["mtp.fc_embedding.weight"][1]).astype(np.uint32) << 16).view(np.float32)
            self.assertLess(float(np.max(np.abs(got - ref))), 0.02)

            # Verify F32 norms have +1.0 offset applied (matching q4_mtp.cu / q4_glue.cu)
            for dst, src in (
                ("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight"),
                ("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight"),
                ("attn_hyper_connection.hc_norm.weight", L0 + "attn_hyper_connection.hc_norm.weight"),
                ("self_attn.q_norm.weight", L0 + "self_attn.q_norm.weight"),
                ("self_attn.k_norm.weight", L0 + "self_attn.k_norm.weight"),
                ("mlp_hyper_connection.hc_norm.weight", L0 + "mlp_hyper_connection.hc_norm.weight"),
                ("hyper_connection_mixer.hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"),
            ):
                kind, rows, cols, raw = parsed[dst]
                self.assertEqual((kind, rows), ("f32", 1), dst)
                vals = np.frombuffer(raw, dtype=np.float32)
                np.testing.assert_allclose(vals, trunk[src][1] + 1.0, atol=1e-6)

            # Verify BF16 shared_expert_gate reshaped to (1, N)
            self.assertEqual(parsed["mlp.shared_expert_gate.weight"][:3], ("bf16", 1, N))
            self.assertEqual(parsed["mlp.gate.weight"][:3], ("bf16", NE, N))


class TestPackFixQ4sAndMac(unittest.TestCase):
    def test_mac_default_invocation_is_byte_identical(self):
        original_in = (
            "# strata native experts v4 (n_expert 256)\n"
            "0 12 12 0 432 100 200 300\n"
            "1 12 12 110592 432 400 500 600\n"
        )
        expected = (
            "# strata native experts v4 (n_expert 256)\n"
            f"0 12 12 0 {pack_fix.BLOB} 100 200 300\n"
            f"1 12 12 {256 * pack_fix.BLOB} {pack_fix.BLOB} 400 500 600\n"
        )
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "pack"
            pack_dir.mkdir()
            ne_txt = pack_dir / "native_experts.txt"
            ne_txt.write_bytes(original_in.encode("utf-8"))
            done = subprocess.run(
                [sys.executable, str(TOOLS / "qwen4_strata_pack_fix.py"), str(pack_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(ne_txt.read_bytes(), expected.encode("utf-8"))
            self.assertIn(f"2 layers set to blob {pack_fix.BLOB}", done.stdout)

    def test_q4s_mode_writes_v6_per_expert_entries_without_zstd(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            strata = tdp / "Qwen4-35B-A3B-Compact.strata"
            pack_dir = tdp / "pack"
            pack_dir.mkdir()
            # 2 layers x 256 experts with mixed per-expert codes (1,1), (7,7), (3,4), (4,4)
            code_table = [(1, 1, 512000, 720896), (7, 7, 614400, 868352), (3, 4, 884736, 1392640), (4, 4, 1146880, 1654784)]
            _write_synthetic_strata(
                strata,
                n_layers=2,
                n_expert=256,
                codes_fn=lambda l, e: code_table[(l + e) % len(code_table)],
                pad_section3_to_16k=True,
            )
            done = subprocess.run(
                [sys.executable, str(TOOLS / "qwen4_strata_pack_fix.py"), str(pack_dir), "--q4s", "--strata", str(strata)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("v6 Q4S 2 layers x 256 experts (512 entries)", done.stdout)
            lines = (pack_dir / "native_experts.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "# strata native experts v6 (n_expert 256)")
            self.assertEqual(len(lines), 1 + 2 * 256)
            self.assertEqual(lines[1], "sk 0 0 1 1 512000 720896 0")
            self.assertEqual(lines[2], "sk 0 1 7 7 614400 868352 0")
            self.assertEqual(lines[3], "sk 0 2 3 4 884736 1392640 0")
            self.assertEqual(lines[4], "sk 0 3 4 4 1146880 1654784 0")
            self.assertEqual(lines[1 + 256], "sk 1 0 7 7 614400 868352 0")
            self.assertEqual(lines[-1], "sk 1 255 1 1 512000 720896 0")

    def test_relative_experts_stamps_portable_posix_path_in_experts_txt(self):
        """#13252: --relative-experts records strata_file relative to the final runtime directory."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            strata_path = tdp / "Qwen4-35B-A3B-MTP.strata"
            final_rt = tdp / "main" / "compact" / "mtp" / "rt"
            stage_rt = tdp / "main" / "compact" / ".mtp-stage" / "rt"
            self.assertEqual(
                mtp_strata_rt._strata_file_value(strata_path, stage_rt, relative=True, relative_base=final_rt),
                "../../../../Qwen4-35B-A3B-MTP.strata",
            )
            self.assertEqual(
                mtp_strata_rt._strata_file_value(strata_path, final_rt, relative=False),
                os.path.abspath(str(strata_path)),
            )


if __name__ == "__main__":
    unittest.main()
