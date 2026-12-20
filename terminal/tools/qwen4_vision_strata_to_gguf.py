"""qwen4_vision_strata_to_gguf.py - Qwen4-35B-A3B-Vision.strata (the owner's 27-layer vision tower, plain BF16 tensors with Hugging Face names) -> the mmproj
GGUF (qwen3vl_merger layout: v.blk.N.*, v.patch_embd.weight(.1), v.position_embd.weight, v.post_ln.*, mm.0.*, mm.2.*) that `strata-vision --mmproj` reads on every
backend, Metal included.  No Unsloth file is needed.

    python qwen4_vision_strata_to_gguf.py --strata Qwen4-35B-A3B-Vision.strata --out mmproj-Qwen4-35B-A3B-Vision.gguf
        [--manifest manifest.json]   (zstandard is read when installed; else the manifest's JSON)
        [--check-template mmproj-BF16.gguf]   compare keys, tensor names / shapes / types and tensor bytes with another mmproj and report

The Vision.strata has the tensors un-rotated (no FWHT domain) in the file's section 3, offsets in the manifest relative to it.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse, json, mmap, os, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--strata", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--manifest")
ap.add_argument("--check-template")
ap.add_argument("--gguf-py")
A = ap.parse_args()
if A.gguf_py:
    sys.path.insert(0, A.gguf_py)
else:
    from _paths import add_gguf_py
    add_gguf_py()
import gguf
gguf.GGUFWriter.ggml_pad = staticmethod(lambda x, n: ((int(x) + n - 1) // n) * n)   # numpy uint32 sizes wrapped tensor offsets at 4 GiB

f = open(A.strata, "rb")
mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
DAMAGED = "the picture file {} is damaged or was not downloaded completely ({}): delete it and its .done mark and run setup again, it is downloaded again"
if mm[:8] != b"STRATA\x00\x01":
    sys.exit("not a .strata file")
sec = {}
for i in range(6):
    fo, bl, _sha, sid, _fl, _rs = struct.unpack_from("<QQ32sIIQ", mm, 0x20 + i * 64)
    sec[sid] = (fo, bl)
    if fo + bl > len(mm):         # a header that points past the end of the file: the file was cut short
        sys.exit(DAMAGED.format(os.path.basename(A.strata), f"it is {len(mm):,} bytes, its header names {fo + bl:,}"))
try:
    if A.manifest:
        man = json.load(open(A.manifest))
    else:
        import zstandard
        fo, bl = sec[0]
        man = json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(mm[fo:fo + bl]))
except ImportError:
    raise
except Exception as e:     # a ValueError (json.JSONDecodeError), zstandard.ZstdError, a short slice: the table of a damaged file
    sys.exit(DAMAGED.format(os.path.basename(A.strata), f"its table cannot be read: {type(e).__name__}"))
vc = man["vision_config"]
if man.get("shard_role") != "vision_encoder" or int(vc["depth"]) != 27:
    sys.exit("not the Qwen4 vision tower")
base = sec[3][0]
T = {t["name"]: t for t in man["tensors"]}


def raw_bf16(name):
    t = T[name]
    assert t["dtype"] == "BF16"
    n = int(np.prod(t["shape"]))
    return np.frombuffer(mm, dtype=np.uint16, count=n, offset=base + int(t["offset"])).reshape(t["shape"])


def f32(name):
    return (raw_bf16(name).astype(np.uint32) << 16).view(np.float32)


W, H = int(vc["hidden_size"]), int(vc["num_heads"])
FF, OUT, PATCH, MERGE = int(vc["intermediate_size"]), int(vc["out_hidden_size"]), int(vc["patch_size"]), int(vc["spatial_merge_size"])
IMG = int(round(np.sqrt(int(vc["num_position_embeddings"])))) * PATCH
V = gguf.GGUFValueType
TMP_OUT = A.out + ".part"
w = gguf.GGUFWriter(TMP_OUT, arch="clip")
ents = [
    ("general.type", "mmproj", V.STRING, None),
    ("general.sampling.top_k", 20, V.INT32, None),
    ("general.sampling.top_p", float(np.float32(0.95)), V.FLOAT32, None),
    ("general.sampling.temp", 1.0, V.FLOAT32, None),
    ("general.name", "Qwen4-35B-A3B-Vision", V.STRING, None),
    ("general.size_label", "447M", V.STRING, None),
    ("general.license", "apache-2.0", V.STRING, None),
    ("general.file_type", 32, V.UINT32, None),
    ("clip.has_vision_encoder", True, V.BOOL, None),
    ("clip.vision.projection_dim", OUT, V.UINT32, None),
    ("clip.vision.image_size", IMG, V.UINT32, None),
    ("clip.vision.patch_size", PATCH, V.UINT32, None),
    ("clip.vision.embedding_length", W, V.UINT32, None),
    ("clip.vision.feed_forward_length", FF, V.UINT32, None),
    ("clip.vision.block_count", int(vc["depth"]), V.UINT32, None),
    ("clip.vision.attention.head_count", H, V.UINT32, None),
    ("clip.vision.image_mean", [0.5, 0.5, 0.5], V.ARRAY, V.FLOAT32),     # the Qwen vision preprocessor: (x / 255 - 0.5) / 0.5
    ("clip.vision.image_std", [0.5, 0.5, 0.5], V.ARRAY, V.FLOAT32),
    ("clip.projector_type", "qwen3vl_merger", V.STRING, None),
    ("clip.use_gelu", True, V.BOOL, None),                                # hidden_act gelu_pytorch_tanh
    ("clip.vision.spatial_merge_size", MERGE, V.UINT32, None),
    ("clip.vision.attention.layer_norm_epsilon", float(np.float32(1e-6)), V.FLOAT32, None),
    ("clip.vision.is_deepstack_layers", [i in set(vc.get("deepstack_visual_indexes", [])) for i in range(int(vc["depth"]))], V.ARRAY, V.BOOL),
    ("general.quantization_version", 2, V.UINT32, None),
]
for k, v, t, sub in ents:
    w.add_key_value(k, v, t, sub)

keep = []


def put_bf16(name, a):
    raw = np.ascontiguousarray(a).view(np.uint8).reshape(a.shape[:-1] + (a.shape[-1] * 2,))
    keep.append(raw)
    w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)


def put_f32(name, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    keep.append(a)
    w.add_tensor(name, a)


V0 = "model.visual."
pe = f32(V0 + "patch_embed.proj.weight")          # [W, 3, 2, 16, 16]
put_f32("v.patch_embd.weight", pe[:, :, 0])
put_f32("v.patch_embd.weight.1", pe[:, :, 1])
put_f32("v.patch_embd.bias", f32(V0 + "patch_embed.proj.bias"))
put_f32("v.position_embd.weight", f32(V0 + "pos_embed.weight"))
for i in range(int(vc["depth"])):
    p, q = "%sblocks.%d." % (V0, i), "v.blk.%d." % i
    for a, b in (("norm1", "ln1"), ("norm2", "ln2")):
        put_f32(q + b + ".weight", f32(p + a + ".weight"))
        put_f32(q + b + ".bias", f32(p + a + ".bias"))
    for a, b in (("attn.qkv", "attn_qkv"), ("attn.proj", "attn_out"), ("mlp.linear_fc1", "ffn_up"), ("mlp.linear_fc2", "ffn_down")):
        put_bf16(q + b + ".weight", raw_bf16(p + a + ".weight"))
        put_f32(q + b + ".bias", f32(p + a + ".bias"))
put_f32("v.post_ln.weight", f32(V0 + "merger.norm.weight"))
put_f32("v.post_ln.bias", f32(V0 + "merger.norm.bias"))
for a, b in (("linear_fc1", "mm.0"), ("linear_fc2", "mm.2")):
    put_bf16(b + ".weight", raw_bf16(V0 + "merger." + a + ".weight"))
    put_f32(b + ".bias", f32(V0 + "merger." + a + ".bias"))

try:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    os.replace(TMP_OUT, A.out)
except BaseException:
    try:
        w.close()
    except Exception:
        pass
    try:
        if os.path.exists(TMP_OUT):
            os.remove(TMP_OUT)
    except OSError:
        pass
    raise
finally:
    try:
        mm.close()
    except Exception:
        pass
    try:
        f.close()
    except Exception:
        pass
print("wrote %s: %d tensors" % (A.out, len(keep)))

if A.check_template:
    r1 = gguf.GGUFReader(A.out)
    r2 = gguf.GGUFReader(A.check_template)
    bad = []
    skip = ("general.quantized_by", "general.repo_url")
    for k, fd in r2.fields.items():
        if k.startswith("GGUF.") or k in skip:
            continue
        g = r1.fields.get(k)
        if g is None:
            bad.append("%s: missing" % k)
            continue
        a, b = g.contents(), fd.contents()
        a = a.tolist() if hasattr(a, "tolist") else a
        b = b.tolist() if hasattr(b, "tolist") else b
        if [t.name for t in g.types] != [t.name for t in fd.types]:
            bad.append("%s: type %s vs %s" % (k, [t.name for t in g.types], [t.name for t in fd.types]))
        if a != b and not (isinstance(a, float) and abs(a - b) < 1e-9):
            bad.append("%s: %r vs %r" % (k, a, b))
    for k in r1.fields:
        if not k.startswith("GGUF.") and k not in r2.fields:
            bad.append("%s: written, not in the template" % k)
    t1 = {t.name: t for t in r1.tensors}
    t2 = {t.name: t for t in r2.tensors}
    n_eq = 0
    for n, b in t2.items():
        a = t1.get(n)
        if a is None:
            bad.append("tensor %s: missing" % n)
            continue
        if a.tensor_type != b.tensor_type or [int(x) for x in a.shape] != [int(x) for x in b.shape]:
            bad.append("tensor %s: %s %s vs %s %s" % (n, a.tensor_type.name, list(a.shape), b.tensor_type.name, list(b.shape)))
            continue
        if np.array_equal(np.asarray(a.data).view(np.uint8), np.asarray(b.data).view(np.uint8)):
            n_eq += 1
        else:
            bad.append("tensor %s: bytes differ" % n)
    for n in t1:
        if n not in t2:
            bad.append("tensor %s: written, not in the template" % n)
    for line in bad[:40]:
        print("DIFFERENCE:", line)
    print("check: %d of %d tensors byte-identical, %d differences" % (n_eq, len(t2), len(bad)))
