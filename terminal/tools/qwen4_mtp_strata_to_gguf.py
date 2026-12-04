"""qwen4_mtp_strata_to_gguf.py - Qwen4-35B-A3B-MTP.strata (the co-trained 1-layer drafter) -> the GGUF the Metal engine's draft layer reads (mtp-q2_0.gguf's
tensor names and layout), with the routed experts left in the .strata (key qwen4exp.strata_experts; tiny placeholder tensors for the two expert tensors).

The trunk of MTP.strata is plain BF16 / F32 (no FWHT domain), so this is a copy with the GGUF dimension order; the two indexer layer norms (BF16 in the
file) become F32 as the loader expects.  The routed experts (S2_E8P gate/up, S3_K down, FWHT-128 convention) are read by the window's q4m_moe kernels.

usage: qwen4_mtp_strata_to_gguf.py --strata Qwen4-35B-A3B-MTP.strata --out mtp-q2_0.gguf [--manifest manifest.json] [--gguf-py DIR]
(the engine reads the file as <dir>/mtp-q2_0.gguf next to the rt folder given to --mtp)
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--strata", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--manifest")
ap.add_argument("--gguf-py")
A = ap.parse_args()
if A.manifest:
    os.environ["Q4S_MANIFEST"] = A.manifest
if A.gguf_py:
    sys.path.insert(0, A.gguf_py)
else:
    from _paths import add_gguf_py
    add_gguf_py()
import qwen4_strata_reader as q4s
import gguf
gguf.GGUFWriter.ggml_pad = staticmethod(lambda x, n: ((int(x) + n - 1) // n) * n)   # numpy uint32 sizes wrapped tensor offsets at 4 GiB

S = q4s.Strata(A.strata)
OUT = A.out
w = gguf.GGUFWriter(OUT, arch="qwen4exp")
w.data_alignment = 16384
w.add_key_value("general.alignment", 16384, gguf.GGUFValueType.UINT32)   # the reader pads tensor data to this
w.add_key_value("qwen4exp.strata_experts", os.path.abspath(A.strata), gguf.GGUFValueType.STRING)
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
