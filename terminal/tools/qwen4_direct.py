"""tools/qwen4_direct.py - run a Qwen4-35B-A3B GGUF as it was downloaded, without a second copy of its weights.

The usual preparation writes a trunk view (15-40 GB, tools/qwen4_split_gguf.py), a pack (1.9 GB, tools/iq_pack.py) and a
draft layer folder (0.5 GB, tools/qwen4_mtp_rt.py).  Every byte of them comes from the model's shard 1.  This tool writes
the same pack and the same draft layer folder with MAPS in place of dense.bin and experts.bin: small text files that name
the byte range in shard 1 and its conversion (engine/include/strata/artifact/pack_file.hpp).  The engine reads the merged
tensors of shard 1 itself, so no trunk view is needed.  About 75 MB in all: the tokenizer, and the draft layer's Q4_K
projections, which the engine reads in another format.

    python tools/qwen4_direct.py --gguf model-00001-of-00002.gguf --out DIR

writes DIR/pack and DIR/mtp.  Then: --pack DIR/pack --native <shard 1> --mtp DIR/mtp (no --native-dense-gguf).

Every tensor is checked while it is written: the bytes its map line stands for must equal the bytes the usual tools write.
One that no map line can express goes, as bytes, into literal.bin beside the map.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None      # see iq_pack.py

import argparse
import dataclasses
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import iq_pack as P  # noqa: E402
import qwen4_mtp_rt as RT  # noqa: E402
from qwen4_split_gguf import merged_splits  # noqa: E402

MAGIC = "strata pack map v1"


def bf16_to_f16(raw: np.ndarray) -> bytes:
    f = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    with np.errstate(over="ignore"):
        return f.astype("<f2").tobytes()


def f32_to_bf16(raw: np.ndarray) -> bytes:
    return (raw.view("<u4") >> 16).astype("<u2").tobytes()


def q8_to_bf16(raw: np.ndarray) -> bytes:
    """The engine's arithmetic (PackFile::convert): fp16 scale x int8 as f32, rounded to nearest-even."""
    b = raw.reshape(-1, 34)
    d = b[:, :2].copy().view("<f2").astype(np.float32)
    u = (d * b[:, 2:].view(np.int8).astype(np.float32)).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


# conversion -> (bytes in, bytes out) of its smallest step, and the bytes it gives
CONV = {
    "copy": (1, 1, lambda raw: raw.tobytes()),
    "q8_0-bf16": (34, 64, q8_to_bf16),
    "f32-bf16": (4, 2, f32_to_bf16),
    "bf16-f16": (2, 2, bf16_to_f16),
}


class Map:
    """One mapped file: segments of `src` (a memmap of shard 1), or bytes in literal.bin when no conversion gives them."""

    def __init__(self, path: Path, src: Path, mm: np.ndarray):
        self.path, self.src, self.mm = path, src, mm
        self.size = 0
        self.segs: list[str] = []
        self.literal = bytearray()

    def add(self, dst: int, want: bytes, parts: list[tuple[int, int]]) -> None:
        """`want` at `dst`, made from the shard ranges `parts` (offset, bytes), joined."""
        self.size = max(self.size, dst + len(want))
        total = sum(n for _, n in parts)
        for conv, (ui, uo, fn) in CONV.items():
            if total % ui or total // ui * uo != len(want) or any(n % ui for _, n in parts):
                continue
            raw = np.concatenate([np.asarray(self.mm[o:o + n]) for o, n in parts])
            if fn(raw) != want:
                continue
            at = dst
            for o, n in parts:
                self.segs.append("seg %d %d 0 %d %s" % (at, n // ui * uo, o, conv))
                at += n // ui * uo
            return
        self.segs.append("seg %d %d 1 %d copy" % (dst, len(want), len(self.literal)))
        self.literal += want

    def write(self) -> None:
        import os
        lines = [MAGIC, "size %d" % self.size, "src %d %s" % (self.mm.size, self.src)]
        lit = self.path.with_name(self.path.stem + ".literal.bin")
        if self.literal:
            tmp_lit = lit.with_name(f"{lit.name}.tmp.{os.getpid()}")
            try:
                tmp_lit.write_bytes(self.literal)
                os.replace(tmp_lit, lit)
            except BaseException:
                tmp_lit.unlink(missing_ok=True)
                raise
            lines.append("src %d %s" % (len(self.literal), lit.name))
            print("%s: %.1f MB kept as bytes in %s (no map line gives them)" % (self.path.name, len(self.literal) / 1e6, lit.name))
        else:
            lit.unlink(missing_ok=True)
        payload = "\n".join(lines + self.segs) + "\n"
        tmp_map = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}")
        try:
            tmp_map.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(tmp_map, self.path)
        except BaseException:
            tmp_map.unlink(missing_ok=True)
            raise


def split_view(model: P.Model) -> None:
    """The merged tensors of `model` as their parts, in place (GgufFile::split_qwen4_merged does the same in the engine)."""
    meta = model.files[0].metadata
    splits = merged_splits(meta)
    trunk = int(meta["qwen4exp.block_count"]) - int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0)
    where = {}
    for name, (g, t, mm, p) in model.where.items():
        if name.startswith("blk.") and int(name.split(".")[1]) >= trunk:
            continue
        if name not in splits:
            where[name] = (g, t, mm, p)
            continue
        rows = int(t.shape[1])
        if rows != splits[name][-1][2]:
            raise ValueError(f"{name}: {rows} rows, its metadata says {splits[name][-1][2]}")
        row_bytes = t.expected_bytes() // rows
        for part, r0, r1 in splits[name]:
            where[part] = (g, dataclasses.replace(t, name=part, shape=[t.shape[0], r1 - r0], offset=t.offset + r0 * row_bytes), mm, p)
    model.where = where


def write_pack(model: P.Model, src: Path, mm, out: Path) -> int:
    got = P.expert_layout(model, src)
    if isinstance(got, str):
        print(got)
        return 1
    layout, text, _, _ = got
    if any(t.type_name == "NVFP4" for *_, ts in layout for t in ts) or "prism.hadamard.version" in model.files[0].metadata:
        print("this file needs a full pack (tools/iq_pack.py)")
        return 1
    stale_experts = out / "experts.bin"
    if stale_experts.exists():
        print(
            f"{stale_experts} already exists: the engine reads experts.bin instead of the GGUF. "
            "Delete it or use a fresh output directory before running qwen4_direct.py."
        )
        return 1
    (out / "native_experts.txt").unlink(missing_ok=True)      # the completion marker: written last
    dense = Map(out / "dense.bin", src, mm)
    rows, at, served = [], 0, 0
    for name, (g, t, _, p) in model.where.items():
        if P.is_expert(name) or name in P.NOT_IN_PACK:
            continue
        if len(t.shape) > 3 or p != src:
            print(f"{name}: not a tensor of at most three dimensions in {src.name}; use tools/iq_pack.py")
            return 1
        ne = [int(t.shape[i]) if i < len(t.shape) else 0 for i in range(3)]
        form = P.form_of(name)
        if t.type_name not in P.FLOAT and (form is None or (name == "blk.1.ple_key.weight" and t.type_name in P.NATIVE_PLE_KEY)):
            served += 1
            rows.append([name] + ["0"] * 6 + [str(n) for n in ne] + ["8", "0", "32"] + ["0"] * 7)
            continue
        raw = P.tensor_bytes(mm, g, t)
        conv = P.convert(name, t.type_name, raw, True)
        if isinstance(conv, str):
            print(conv)
            return 1
        kind, data, dst_bytes, _ = conv
        rows.append([name, "0", kind, str(at), str(len(data)), "0", str(dst_bytes)] + [str(n) for n in ne] + ["0", "0", "1"] + ["0"] * 7)
        dense.add(at, data, [(g.data_start + t.offset, raw.nbytes)])
        at += len(data) + (-len(data)) % P.ALIGN
    dense.size = at
    dense.write()
    P.write_index(out, rows, src, served, 0)
    subprocess.run([sys.executable, str(HERE / "strata_tokenizer.py"), "--gguf", str(src), "--out", str(out)], check=True)
    (out / "native_experts.txt").write_text(text, encoding="utf-8", newline="\n")
    return 0


def write_mtp(src: Path, mm, out: Path) -> None:
    """The draft layer folder: built by tools/qwen4_mtp_rt.py in a temporary folder, then mapped tensor by tensor."""
    g = P.G.GGUFFile(src)
    meta = g.metadata
    trunk = int(meta["qwen4exp.block_count"]) - int(meta["qwen4exp.nextn_predict_layers"])
    lr = int(meta["qwen4exp.hyper_connection.low_rank"])
    where = {t.name[len("blk.%d." % trunk):]: (g.data_start + t.offset, t.expected_bytes(), t)
             for t in g.tensors if t.name.startswith("blk.%d." % trunk)}

    def whole(name):
        return [where[name][:2]]

    def half(name, second):      # the columns of eh_proj: the token embedding's half, then the hidden state's
        off, n, t = where[name]
        rows = int(t.shape[1])
        h = n // rows // 2
        return [(off + r * 2 * h + (h if second else 0), h) for r in range(rows)]

    def cut(name, inject):       # a merged hc_*_down_inject: the down rows, then the inject rows
        off, n, t = where[name + "_down_inject.weight"]
        at = n // int(t.shape[1]) * lr
        return [(off + at, n - at)] if inject else [(off, at)]

    source = {
        "pre_fc_norm_embedding.weight": whole("nextn.enorm.weight"), "pre_fc_norm_hidden.weight": whole("nextn.hnorm.weight"),
        "fc_embedding.weight": half("nextn.eh_proj.weight", False), "fc_hidden.weight": half("nextn.eh_proj.weight", True),
        "mlp.gate.weight": whole("ffn_gate_inp.weight"), "mlp.shared_expert_gate.weight": whole("ffn_gate_inp_shexp.weight"),
        "hyper_connection_mixer.hc_norm.weight": whole("nextn.hc_head_norm.weight"),
        "hyper_connection_mixer.input_mix_weight_down.weight": whole("nextn.hc_head_down.weight"),
        "hyper_connection_mixer.input_mix_weight_up.weight": whole("nextn.hc_head_up.weight"),
    }
    for a, b in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output"), ("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm")):
        source[f"self_attn.{a}.weight"] = whole(b + ".weight")
    for r in ("gate", "up", "down"):
        source[f"mlp.shared_expert.{r}_proj.weight"] = whole(f"ffn_{r}_shexp.weight")
    for a, b in (("attn", "hc_attn"), ("mlp", "hc_ffn")):
        source[f"{a}_hyper_connection.hc_norm.weight"] = whole(b + "_norm.weight")
        source[f"{a}_hyper_connection.input_mix_weight_up.weight"] = whole(b + "_up.weight")
        if b + "_down_inject.weight" in where:
            source[f"{a}_hyper_connection.input_mix_weight_down.weight"] = cut(b, False)
            source[f"{a}_hyper_connection.block_inject_weight.weight"] = cut(b, True)
        else:
            source[f"{a}_hyper_connection.input_mix_weight_down.weight"] = whole(b + "_down.weight")
            source[f"{a}_hyper_connection.block_inject_weight.weight"] = whole(b + "_inject.weight")

    roles = [where[f"ffn_{r}_exps.weight"] for r in ("gate", "up", "down")]
    experts_fmt = "q8_0" if any(t.type_name in P.FLOAT for _, _, t in roles) else "native"
    with tempfile.TemporaryDirectory(dir=out.parent, ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        RT.build_mtp_rt(src, tmp, experts_fmt=experts_fmt)
        blob = (tmp / "dense.bin").read_bytes()
        dense = Map(out / "dense.bin", src, mm)
        for line in (tmp / "dense.txt").read_text(encoding="utf-8").splitlines():
            name, _, _, _, off, n = line.split()
            dense.add(int(off), blob[int(off):int(off) + int(n)], source[name])
        dense.size = len(blob)
        dense.write()
        want = np.fromfile(tmp / "experts.bin", dtype=np.uint8)
        experts = Map(out / "experts.bin", src, mm)
        n_expert = int(roles[0][2].shape[2])
        size = want.size // n_expert
        for e in range(n_expert):
            experts.add(e * size, want[e * size:(e + 1) * size].tobytes(),
                        [(off + e * (n // n_expert), n // n_expert) for off, n, _ in roles])
        experts.write()
        for f in ("dense.txt", "experts.txt"):
            shutil.copyfile(tmp / f, out / f)
    shutil.copyfile(HERE.parent / "data" / "draft_vocab.bin", out / "draft_vocab.bin")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1, as downloaded")
    ap.add_argument("--out", required=True, help="the folder for pack/ and mtp/")
    a = ap.parse_args()
    src = Path(a.gguf).absolute()        # not resolve(): a Hugging Face snapshot may be a link to a hash-named file
    out = Path(a.out).absolute()
    model = P.Model(src)
    meta = model.files[0].metadata
    if meta.get("general.architecture") != "qwen4exp" or not any(n.endswith(".attn_qkv_gate.weight") for n in model.where):
        print("this is not a Qwen4 GGUF with llama.cpp's merged tensors; pack it with tools/iq_pack.py")
        return 1
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    split_view(model)
    (out / "pack").mkdir(parents=True, exist_ok=True)
    rc = write_pack(model, src, mm, out / "pack")
    if rc:
        return rc
    if int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0) == 1:
        (out / "mtp").mkdir(exist_ok=True)
        write_mtp(src, mm, out / "mtp")
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print("wrote %s: %.1f MB; the weights stay in %s" % (out, total / 1e6, src.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
