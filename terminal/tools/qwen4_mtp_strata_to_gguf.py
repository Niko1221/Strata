"""qwen4_mtp_strata_to_gguf.py - Qwen4-35B-A3B-MTP.strata (the co-trained 1-layer drafter) -> the GGUF the Metal engine's draft layer reads (mtp-q2_0.gguf's
tensor names and layout), with the routed experts left in the .strata (key qwen4exp.strata_experts; tiny placeholder tensors for the two expert tensors).

The trunk of MTP.strata is plain BF16 / F32 (no FWHT domain), so this is a copy with the GGUF dimension order; the two indexer layer norms (BF16 in the
file) become F32 as the loader expects.  The routed experts (S2_E8P gate/up, S3_K down, FWHT-128 convention) are read by the window's q4m_moe kernels.

usage: qwen4_mtp_strata_to_gguf.py <dir with qwen4_strata_reader.py> <gguf-py dir> <MTP.strata> <out.gguf>      (Q4S_MANIFEST=<manifest json> when zstandard is missing)
"""
import os, sys
import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import qwen4_strata_reader as q4s
import gguf
gguf.GGUFWriter.ggml_pad = staticmethod(lambda x, n: ((int(x) + n - 1) // n) * n)   # numpy uint32 sizes wrapped tensor offsets at 4 GiB

S = q4s.Strata(sys.argv[3])
OUT = sys.argv[4]
w = gguf.GGUFWriter(OUT, arch="qwen4exp")
w.data_alignment = 16384
w.add_key_value("general.alignment", 16384, gguf.GGUFValueType.UINT32)   # the reader pads tensor data to this
w.add_key_value("qwen4exp.strata_experts", os.path.abspath(sys.argv[3]), gguf.GGUFValueType.STRING)
w.add_key_value("qwen4exp.mtp_tag", str(S.manifest.get("tag", "")), gguf.GGUFValueType.STRING)
keep = []
n_t = 0
for name, t in S.tensors.items():
    if not name.startswith("mtp."):
        continue
    fmt = t["format"]
    shp = tuple(t["shape"])
    if fmt == "BF16" and "layernorm" not in name:
        raw = np.ascontiguousarray(S.raw(name)).reshape(shp[:-1] + (shp[-1] * 2,)) if len(shp) > 1 else np.ascontiguousarray(S.raw(name))
        keep.append(raw)
        w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
    else:   # F32, and the BF16 indexer layer norms as F32
        a = np.ascontiguousarray(S.get(name), dtype=np.float32)
        keep.append(a)
        w.add_tensor(name, a)
    n_t += 1
for nm in ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"):
    z = np.zeros((1, 1, 144), dtype=np.uint8)
    keep.append(z)
    w.add_tensor(nm, z, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    n_t += 1
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote %s: %d tensors" % (OUT, n_t))
