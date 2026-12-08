"""Writes data/golden_codec.bin: random valid superblocks of every Qwen4 expert code (1..8) with the float32 decode of the PYTHON GOLDEN.
  codes 2..8 and S1.5: tools/squant/codecs.py decode_sk (repo golden);  S2_E8P: the Ling hand-off pack golden ling32_squant_codecs_v11.py (decode_sk_gpu on the cpu device)
  and its E8P codebook (_build_e8p_codebook_256).  S1.5 is also decoded by the pack and the two must agree.
Format: 'Q4GOLD01' | e8p table 2048 B | 8 x ( i32 code, i32 n_sb, raw n_sb * sb_bytes, float32 [n_sb * 256] ).
Usage: python -I gen_golden.py <repo root> <ling pack python_golden_ref dir> <out file>   (needs numpy, torch, zstandard)"""
import importlib.util
import struct
import sys

import numpy as np

repo, packdir, out = sys.argv[1], sys.argv[2], sys.argv[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


rep = load("q4_repo_codecs", repo + "/tools/squant/codecs.py")
pack = load("q4_pack_codecs", packdir + "/ling32_squant_codecs_v11.py")
NAMES = {1: "S1.5", 2: "S2_K", 3: "S3_K", 4: "S4_K", 5: "S5_K", 6: "S6_K", 7: "S2_E8P", 8: "S8_K"}
SB = {1: 58, 2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}
rng = np.random.default_rng(20261204)
N = 64
o = open(out, "wb")
o.write(b"Q4GOLD01")
o.write(np.ascontiguousarray(pack.E8P_CODEBOOK_NP, dtype=np.uint8).tobytes())
for code in range(1, 9):
    sb = SB[code]
    raw = rng.integers(0, 256, size=(N, sb), dtype=np.uint8)
    D = rng.uniform(0.001, 0.5, size=N).astype(np.float16)
    raw[:, 0:2] = D.view(np.uint8).reshape(N, 2)
    if code == 1:
        raw[:, 6:] = rng.integers(0, 243, size=(N, 52), dtype=np.uint8)
    flat = np.ascontiguousarray(raw).reshape(-1)
    if code == 7:
        dec = pack.decode_sk_gpu(flat, "S2_E8P", "cpu").numpy().astype(np.float32)
    else:
        dec = rep.decode_sk(flat, NAMES[code]).astype(np.float32)
        if code == 1:
            d2 = pack.decode_sk_gpu(flat, "S1.5", "cpu").numpy().astype(np.float32)
            assert np.array_equal(dec.view(np.uint32), d2.view(np.uint32)), "repo and pack S1.5 decoders differ"
    o.write(struct.pack("<ii", code, N))
    o.write(flat.tobytes())
    o.write(dec.tobytes())
    print("code", code, NAMES[code], "n_sb", N, "max|w|", float(np.abs(dec).max()))
o.close()
