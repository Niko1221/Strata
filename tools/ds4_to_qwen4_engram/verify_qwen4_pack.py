import hashlib
import json
import os
import struct

pack = r"H:\Strata\models\huihui-qwen4-jp-iq4nl\pack"
out = r"H:\Strata\tools\ds4_to_qwen4_engram\out_real"
ds = r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\engram"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


pairs = [
    ("engram.bin", "engram_qwen4_dse1.bin"),
    ("qwen4_ngram_bridge.gguf", "qwen4_ngram_bridge.gguf"),
    ("ds4_to_qwen4_cayley_rope.gguf", "ds4_to_qwen4_cayley_rope.gguf"),
]
for dst_name, src_name in pairs:
    p_dst = os.path.join(pack, dst_name)
    p_src = os.path.join(out, src_name)
    sz_dst, sz_src = os.path.getsize(p_dst), os.path.getsize(p_src)
    assert sz_dst == sz_src, f"size mismatch {dst_name}: {sz_dst} != {sz_src}"
    h_dst, h_src = sha256_file(p_dst), sha256_file(p_src)
    assert h_dst == h_src, f"sha256 mismatch {dst_name}"
    print(f"PARITY_OK {dst_name} bytes={sz_dst} sha256={h_dst[:16]}...", flush=True)

with open(os.path.join(pack, "engram.bin"), "rb") as f:
    hdr = f.read(32)
magic = hdr[:4]
vals = struct.unpack("<7I", hdr[4:32])
assert magic == b"DSE1", f"bad magic {magic}"
assert vals[0] == 248320, f"bad vocab {vals[0]}"
print(f"DSE1_OK magic={magic.decode()} vocab={vals[0]} header={vals}", flush=True)

for fn in [
    "qwen4_ngram_bridge.gguf",
    "ds4_to_qwen4_cayley_rope.gguf",
    "dsv41-engram-main.gguf",
    "dsv41-engram.gguf",
]:
    p = os.path.join(pack, fn)
    with open(p, "rb") as f:
        gh = f.read(24)
    assert gh[:4] == b"GGUF", f"bad GGUF magic in {fn}: {gh[:4]}"
    ver, nt, nkv = struct.unpack("<IQQ", gh[4:24])
    print(f"GGUF_OK {fn} ver={ver} tensors={nt} kv={nkv} bytes={os.path.getsize(p)}", flush=True)

for fn in ["dsv41-engram-main.gguf", "dsv41-engram.gguf"]:
    assert os.path.samefile(os.path.join(pack, fn), os.path.join(ds, fn)), f"not hardlink: {fn}"
print("ZERO_COPY_HARDLINK_OK", flush=True)

with open(os.path.join(pack, "engram_manifest.json"), "r", encoding="utf-8") as f:
    m = json.load(f)
assert m["schema"] == "strata.qwen4_engram_zero_copy_manifest.v1"
print("ADVERSARIAL_PACK_VERIFY_OK", flush=True)
